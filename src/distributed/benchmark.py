"""完整起点分片的 CPU 推理和计时。所有程序启动、参考生成与校准均单独记录。"""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import tempfile
import threading
from time import perf_counter as now

import numpy as np
import torch
import torch.distributed as dist

from .inference import RECORD, assign, batches, load, scorer, sha, spatial, validate, workload

ARMS = ["S0", "D1", "P2", "D0", "S1", "D2", "S2"]
LIMITS = [1e-11, 1e-6, 1e-11, 1e-6]


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def memory(pid, name="VmRSS"):
    # Linux 的进程高水位包含此前作业。缺失时不把该数值解释为实际占用。
    for line in read(f"/proc/{pid}/status").splitlines():
        if line.startswith(name+":"):
            return int(line.split()[1])*1024
    return None


def cgroup(*names):
    for name in names:
        v = read(Path("/sys/fs/cgroup")/name)
        if v:
            return int(v) if v.isnumeric() else v
    return None


def nic():
    folder = Path("/sys/class/net")/os.getenv("GLOO_SOCKET_IFNAME", "unknown")/"statistics"
    return [int(read(folder/name) or -1) for name in ("rx_bytes", "tx_bytes")]


def make_reference(job, scale, oracle):
    start = now()
    for state, line in workload(job, scale).items():
        a = job[state]
        run = scorer(a, "ref")
        with (oracle/state).open("wb") as f:
            for i in batches(line[:, 0]):
                f.write(run(i, *spatial(a, i, "ref")).tobytes())
    return now()-start


def verify(path, reference, positions, line, n):
    """独立重建目的地序列，逐键逐值比对，不依赖结果顺序以外的额外元数据。"""
    oracle = np.memmap(reference, dtype=np.float64, mode="r", shape=(len(line), n))
    digest = hashlib.sha256()
    errs = np.zeros(4)
    with path.open("rb") as stream:
        for loc in batches(positions):
            raw = stream.read(len(loc)*(n-1)*RECORD.itemsize)
            digest.update(raw)
            v = np.frombuffer(raw, RECORD).reshape(len(loc), n-1)
            i, o = line[loc].T
            j = np.arange(n-1)+(np.arange(n-1) >= i[:, None])
            if not ((v["i"] == i[:, None]).all() and (v["j"] == j).all()):
                raise ValueError("Missing, misordered or duplicate OD keys")
            p, y = v["p"], v["y"]
            target = oracle[loc[:, None], j]
            if not (np.isfinite(p+y).all() and (p >= 0).all() and (y >= 0).all()):
                raise ValueError("Invalid probability or mass")
            errs = np.maximum(errs, [abs(p-target).max(), abs(y-target*o[:, None]).max(),
                                     abs(p.sum(1)-1).max(), abs(y.sum(1)-o).max()])
        if stream.read(1):
            raise ValueError("Extra records")
    if not (errs < LIMITS).all():
        raise ArithmeticError(f"Verification failed: {errs}")
    return errs, digest.hexdigest()


def task(rank, path, digest, scale, mode, split, fractions, oracle, tmp):
    """一次工作进程的任务。只驻留 16 行推理批次，不在内存中拼接输出矩阵。"""
    start = now()
    job = load(path, digest)
    data = workload(job, scale)
    schedule, count = 0., 0
    phase, proofs = {}, {}
    stages = dict(read=now()-start, prep=0., geo=0., score=0., output=0., verify=0.)
    errs = np.zeros(4)
    for state, line in data.items():
        tick = now()
        a = job[state]
        n = len(a["ids"])
        a0 = now()
        positions = assign(len(line), fractions[state], rank) if split else np.arange(len(line))
        part = line[positions]
        schedule += now()-a0
        phase[state] = -tick
        run = scorer(a, mode)
        dest = np.arange(n)
        file = tmp/(state+str(rank))
        stages["prep"] += now()-tick
        tick = now()
        with file.open("wb") as stream:
            for chunk in batches(part):
                i, o = chunk.T
                stages["output"] += now()-tick
                tick = now()
                c, q = spatial(a, i, mode)
                stages["geo"] += now()-tick
                tick = now()
                p = run(i, c, q)
                stages["score"] += now()-tick
                tick = now()
                keep = i[:, None] != dest
                out = np.empty((len(i), n-1), RECORD)
                out["i"] = i[:, None]
                out["j"] = np.broadcast_to(dest, p.shape)[keep].reshape(out.shape)
                out["p"] = p[keep].reshape(out.shape)
                out["y"] = out["p"]*o[:, None]
                stream.write(out.tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        stages["output"] += now()-tick
        tick = now()
        err, checksum = verify(file, oracle/state, positions, line, n)
        errs = np.maximum(errs, err)
        proofs[state] = [len(part), file.stat().st_size, checksum]
        count += len(part)*(n-1)
        stages["verify"] += now()-tick
        phase[state] += now()
    return dict(work_start=start, work_end=now(), stages=stages, phase=phase,
                schedule=schedule, threads=torch.get_num_threads(), keys=count,
                errors=errs.tolist(), proofs=proofs, hwm=memory("self", "VmHWM"))


def local_worker(pipe):
    """P2 的常驻第二进程。进程启动不计入任何单次作业。"""
    torch.set_num_threads(2)
    pipe.send(True)
    while True:
        args = pipe.recv()
        if args is None:
            return
        pipe.send(task(1, *args))


def clock(rank):
    """三次往返估计时钟差区间，假设测量窗口内漂移可忽略。"""
    bounds = []
    for _ in range(3):
        z = torch.zeros(1, dtype=torch.float64)
        if rank:
            dist.recv(z, 0)
            z.fill_(now())
            dist.send(z, 0)
        else:
            a = now()
            dist.send(z, 1)
            dist.recv(z, 1)
            b = now()
            bounds.append([a-z.item(), b-z.item()])
    if bounds:
        return [max(x for x, _ in bounds), min(y for _, y in bounds)]


def calibrate(job, path, digest, tmp, oracle):
    """仅 D2 使用校准比例。与基准推理计时分开，三轮三州同样本。"""
    dist.barrier()
    start = now()
    rows = []
    for j in range(3):
        scale = f"cal{j}"
        ref_time = make_reference(job, scale, oracle)
        row = task(0, path, digest, scale, "reuse", False, {}, oracle, tmp)
        row["oracle"] = ref_time
        rows.append(row)
    local = torch.tensor([[v["phase"][s] for s in job] for v in rows], dtype=torch.float64)
    buf = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(buf, local)
    cost = np.median(np.stack([v.numpy() for v in buf]), axis=1)
    fractions = dict(zip(job, (cost[1]/cost.sum(0)).tolist()))
    dist.barrier()
    return dict(rows=rows, cost=cost.tolist(), fraction=fractions, total=now()-start)


def execute(rank, path, digest, scale, arm, rep, host, oracle, tmp, seq, pipe, pid, fractions, count):
    """屏障和时钟校准在计时区间外。双端区间内仅发送 int64 任务号、6 个 FP64 回执字段。"""
    dual, pair = arm.startswith("D"), arm == "P2"
    active = dual or host == rank
    mode = "direct" if arm in ("D0", "S0") else "reuse"
    frac = fractions if arm == "D2" else dict.fromkeys(fractions, .5)
    cmd = torch.tensor([seq if rank == 0 or not dual else -1], dtype=torch.int64)
    reply = torch.zeros(6, dtype=torch.float64)
    row = dict(seq=seq, scale=scale, arm=arm, rep=rep, host=None if dual else host, active=active)
    torch.set_num_threads(4 if arm == "S2" else 2)
    if dist.is_initialized():
        offset = clock(rank)
        if rank == 0:
            row["offset"] = offset
    stop = threading.Event()
    samples = [0]*5

    def sample():
        while not stop.is_set():
            parent = memory(os.getpid()) or 0
            child = (memory(pid) or 0) if pair else 0
            current = cgroup("memory.current", "memory/memory.usage_in_bytes") or 0
            for k, v in enumerate((parent, child, parent+child, current)):
                samples[k] = max(samples[k], v)
            samples[4] += 1
            stop.wait(.01)

    if active:
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
    if dist.is_initialized():
        dist.barrier()
    if active:
        before = nic()
        start = now()
        if dual:
            dist.broadcast(cmd, 0)
        args = (path, digest, scale, mode, dual or pair, frac, oracle, tmp)
        if pair:
            pipe.send(args)
        own = task(rank if dual else 0, *args)
        if cmd.item() != seq:
            raise ValueError("Task ID mismatch")
        if dual and rank:
            reply[:] = torch.tensor([seq, own["keys"], *own["errors"]], dtype=torch.float64)
        tick = now()
        if dual:
            if rank:
                dist.send(reply, 0)
            else:
                dist.recv(reply, 1)
        if pair:
            row["child"] = pipe.recv()
        end = now()
        after = nic()
        stop.set()
        thread.join()
        row.update(own)
        row.update(start=start, init=own["work_start"]-start, wait=end-tick, elapsed=end-start,
                   rx_tx=[b-a if a >= 0 else None for a, b in zip(before, after)],
                   rss=samples if samples[0] else None,
                   cgroup_peak=cgroup("memory.peak", "memory/memory.max_usage_in_bytes"))
        if dual and not rank:
            if reply[0] != seq or reply[1]+own["keys"] != count:
                raise ValueError("Peer receipt mismatch")
            row["reply"] = reply.tolist()
        if not dual and own["keys"]+row.get("child", {}).get("keys", 0) != count:
            raise ValueError("Local key count mismatch")
    if dist.is_initialized():
        dist.barrier()
    return row


def order(arms, rep):
    if rep < 0:
        return arms
    if len(arms) == 7:
        ids = [0, 1, 6, 2, 5, 3, 4]
        return [arms[(k+rep) % 7] for k in ids] if rep < 7 else arms[::-1]
    return arms[rep % len(arms):]+arms[:rep % len(arms)]


def run(rank, path, out, mode, full):
    torch.set_num_threads(2)
    start = now()
    digest = sha(path.read_bytes())
    job = load(path, digest)
    validate(job)
    if full and [(len(a["ids"]), len(a["val"])) for a in job.values()] != [
            (4900, 433), (4199, 420), (5253, 518)]:
        raise ValueError("--full requires the three canonical state rosters and validation splits")
    arms = [a for a in ARMS if (full or a != "D2") and (mode != "local" or not a.startswith("D"))]
    scales = ["32", "256", "all", "stress"] if full else ["4", "all"]
    repeats = 8 if full else 2
    code = sha(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py"))))
    receipt = out/f"trials{rank}.json"
    if dist.is_initialized():
        # 比对输入、配置与程序版本，避免不同模型或调度计划进入配对计时。
        stamp = sha(f"{code}-{digest}-{mode}-{full}".encode())
        status = torch.tensor([int(receipt.exists()), *bytes.fromhex(stamp)], dtype=torch.int64)
        peers = [torch.empty_like(status) for _ in range(2)]
        dist.all_gather(peers, status)
        if any(p[0] for p in peers) or not torch.equal(*peers):
            raise ValueError("Use fresh output paths and identical inputs, code and flags on both ranks")
    elif receipt.exists():
        raise FileExistsError(receipt)
    meta = dict(rank=rank, mode=mode, full=full, arms=arms, scales=scales, repeats=repeats,
                sha=digest, code=code, torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), arch=platform.machine(), visible=os.cpu_count(),
                cpu=next((l.split(":")[-1].strip() for l in read("/proc/cpuinfo").splitlines()
                          if l.startswith("model name")), None),
                affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                limit=cgroup("memory.max", "memory/memory.limit_in_bytes"),
                pools={k: os.getenv(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
                weights={s: str(a["weights_sha"]) for s, a in job.items()},
                trials=[], refs={}, counts={}, initial_read=now()-start, complete=False)

    def save():
        tmp_path = receipt.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
        tmp_path.replace(receipt)

    ctx = mp.get_context("spawn")
    pipe, other = ctx.Pipe()
    child = ctx.Process(target=local_worker, args=(other,), daemon=True)
    child.start()
    other.close()
    if not pipe.recv():
        raise RuntimeError("P2 worker not ready")
    meta["pool_ready"] = now()-start
    fractions = dict.fromkeys(job, .5)
    try:
        for scale in scales:
            with tempfile.TemporaryDirectory() as temp:
                tmp = Path(temp)
                oracle = tmp/"oracle"
                oracle.mkdir()
                count = sum(len(v)*(len(job[s]["x"])-1) for s, v in workload(job, scale).items())
                meta["counts"][scale] = count

                def cycle(rep):
                    for arm in order(arms, rep):
                        host = 0 if mode == "local" else rep % 2
                        row = execute(rank, path, digest, scale, arm, rep, host, oracle,
                                      tmp, len(meta["trials"]), pipe, child.pid, fractions, count)
                        meta["trials"].append(row)

                if scale == scales[0]:
                    meta["warm_ref"] = make_reference(job, scale, oracle)
                    for rep in (-2, -1):
                        cycle(rep)
                    torch.set_num_threads(2)
                    if "D2" in arms:
                        meta["cal"] = calibrate(job, path, digest, tmp, oracle)
                        fractions = meta["cal"]["fraction"]
                    save()
                meta["refs"][scale] = make_reference(job, scale, oracle)
                for rep in range(repeats):
                    cycle(rep)
                    save()
    finally:
        if child.is_alive():
            pipe.send(None)
        child.join(15)
        if child.is_alive():
            child.terminate()
            child.join()
        pipe.close()
    if child.exitcode != 0:
        raise RuntimeError("P2 worker failed")
    meta.update(total=now()-start, child_exit=child.exitcode, complete=True)
    save()
