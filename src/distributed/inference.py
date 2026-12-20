"""SO-3 整行推理。所有路线由地理名册生成，输入包中不含逐路线观测。"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STATES = ("NY", "FL", "TX")
BATCH = 16
RECORD = np.dtype([("i", "<u2"), ("j", "<u2"), ("p", "<f8"), ("y", "<f8")])
SHAPES = {
    "center": (2,), "scale": (2,), "resp": (3, 3),
    "0.weight": (16, 7), "0.bias": (16,), "2.weight": (16, 16),
    "2.bias": (16,), "4.weight": (3, 16), "gate.weight": (3, 5), "gate.bias": (3,),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(job):
    """部署前检查形状与值域。分片索引使用两字节无符号整数。"""
    for state in STATES:
        a = job[state]
        n = len(a["ids"])
        shapes = dict(SHAPES, x=(n, 3), xy=(n, 2), poi=(n,), ids=(n,), val=(len(a["val"]), 2))
        if set(a) != set(shapes) | {"weights_sha"}:
            raise ValueError(f"Unexpected fields for {state}")
        for key, shape in shapes.items():
            v = a[key]
            dtype = np.int64 if key in ("ids", "val") else np.float64
            if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
                raise ValueError(f"Invalid {state} {key} (expected {shape}, {dtype})")
        if not 2 <= n <= 65535 or np.any(np.diff(a["ids"]) <= 0):
            raise ValueError(f"Invalid or unsorted IDs in {state}")
        if (a["scale"] <= 0).any() or a["poi"].min() < 0 or a["poi"].mean() <= 0:
            raise ValueError(f"Invalid environmental scale or POI counts in {state}")
        if np.any(np.abs(a["xy"]) > [90, 180]):
            raise ValueError(f"Invalid latitude or longitude in {state}")
        ids, mass = a["val"].T
        if (len(ids) < (4 if state == "TX" else 2) or np.any(np.diff(ids) <= 0)
                or ids[0] < 0 or ids[-1] >= n or np.any(mass < 0)):
            raise ValueError(f"Invalid validation origins in {state}")


def pack(data, weights, out):
    """复用训练端标准化；仅携带固定种子 42 的三州 SO-3 参数及推理输入。"""
    from src.models import geography, rows

    # 依据训练清单核对实际使用的地理输入与参数。推理打包不打开训练路线表。
    manifest = json.loads((weights / "manifest.json").read_text(encoding="utf8"))
    for filename in ("destinations.csv", "features.csv", "train_origins.csv"):
        if sha((data / filename).read_bytes()) != manifest["inputs"][filename]:
            raise ValueError(f"Training input changed: {filename}")
    train = {row["id"] for row in rows(data / "train_origins.csv")}
    totals = {}
    for row in rows(data / "val_origins.csv"):
        if row["id"] in train or row["id"] in totals:
            raise ValueError("Validation origin duplicated or already used in training")
        totals[row["id"]] = int(row["total"])
    job, payload = {}, {}
    for state in STATES:
        ids, xy, x, poi, _ = geography(data, state)
        model_path = weights / f"{state}_SO_42.npz"
        raw = model_path.read_bytes()
        if sha(raw) != manifest["weights"][model_path.name]:
            raise ValueError(f"Weight file changed: {model_path.name}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as model:
            a = {k: model[k].astype(np.float64) for k in SHAPES}
        a.update(ids=np.asarray(ids, dtype=np.int64), xy=np.asarray(xy, dtype=np.float64),
                 x=np.asarray(x, dtype=np.float64), poi=np.asarray(poi, dtype=np.float64),
                 val=np.array([(i, totals.pop(k)) for i, k in enumerate(ids) if k in totals],
                              dtype=np.int64), weights_sha=np.array(sha(raw)))
        job[state] = a
        payload.update({state+k: v for k, v in a.items()})
    if totals:
        raise ValueError("Unmatched validation origins")
    validate(job)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez(f, **payload)
    print(f"{out} SHA-256 {sha(out.read_bytes())}")


def load(path, digest):
    """每次作业从磁盘读包，核对与启动阶段相同的摘要。"""
    raw = Path(path).read_bytes()
    if sha(raw) != digest:
        raise ValueError("Input package changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return {s: {k[2:]: f[k] for k in f if k.startswith(s)} for s in STATES}


def workload(job, scale):
    if scale == "all":
        return {s: a["val"] for s, a in job.items()}
    if scale.startswith("cal"):
        # 校准只选地理行。三次抽样彼此独立，每次起点不重复。
        chosen = {}
        for s, a in job.items():
            pool = np.setdiff1d(np.arange(len(a["ids"])), a["val"][:, 0])
            i = np.random.default_rng(7820+int(scale[-1])).choice(pool, 96, replace=False)
            chosen[s] = np.column_stack((i, np.full(len(i), 100)))
        return chosen
    if scale == "stress":
        n = len(job["TX"]["ids"])
        return {"TX": np.column_stack((np.arange(n), np.full(n, 100)))}
    return {"TX": job["TX"]["val"][:int(scale)]}


def batches(a):
    for j in range(0, len(a), BATCH):
        yield a[j:j+BATCH]


def assign(n, fraction, rank):
    """按清单位置分配完整行。比例非 1/2 时按累计应得数取整。"""
    if fraction == 0.5:
        return np.arange(rank, n, 2)
    m = min(n-1, max(1, int(n*fraction+0.5)))
    return np.flatnonzero(np.diff((np.arange(n+1)*m+n//2)//n) == 1-rank)


def spatial(a, i, mode):
    """式（4）、（9）。先在原始球面距离上确定严格前缀，再截断对数距离。"""
    x, y = np.radians(a["xy"]).T
    u = (np.sin((x-x[i, None])/2)**2
         + np.cos(x)*np.cos(x[i, None])*np.sin((y-y[i, None])/2)**2)
    d = 12742.0176*np.arcsin(np.sqrt(np.clip(u, 0, 1)))
    self_key = np.arange(len(i)), i
    d[self_key] = np.inf
    poi = a["poi"]
    near = d < 10
    env = np.log1p(np.column_stack((near.sum(1), (near*poi).sum(1))))
    c = (env-a["center"])/a["scale"]

    def order():
        k = d.argsort(1, kind="stable")
        v = np.take_along_axis(d, k, 1)
        starts = np.where(np.diff(v, axis=1) != 0, np.arange(1, len(poi)), 0)
        # 同距组所有成员读取组首之前的统计量，首位的严格前缀为零。
        return k, np.maximum.accumulate(np.column_stack((np.zeros(len(i), int), starts)), 1)

    if mode == "ref":
        ranks, masses = [], []
        for row in d:
            k = row.argsort()
            r = np.searchsorted(row[k], row, side="left")
            ranks.append(r)
            masses.append(np.r_[0., poi[k].cumsum()][r])
        rank, mass = np.array(ranks), np.array(masses)
    else:
        k, r = order()
        rank = np.empty_like(d)
        np.put_along_axis(rank, k, r, 1)
        if mode == "direct":
            k, r = order()  # 对照方案为设施前缀独立排序。
        m = np.column_stack((np.zeros(len(i)), poi[k].cumsum(1)))
        mass = np.empty_like(d)
        np.put_along_axis(mass, k, np.take_along_axis(m, r, 1), 1)
    d[self_key] = 0.1  # 自身评分会屏蔽，避免 log(inf) 进入网络。
    q = np.stack((np.log(np.maximum(.1, d)/10), np.log1p(rank),
                  np.log1p(mass/poi.mean())), 2)
    return torch.from_numpy(c), torch.from_numpy(q)


def scorer(a, mode):
    """式（5）至（7）、（10）。只在固定权重和同州任务内缓存目的地首层投影。"""
    w = {k: torch.from_numpy(v) for k, v in a.items() if v.dtype == np.float64}
    x, A, b = w["x"], w["0.weight"], w["0.bias"]
    if mode == "reuse":
        dest = F.linear(x, A[:, 3:6], b)

    def predict(idx, c, q):
        i = torch.from_numpy(idx)
        ell = q[:, :, :1]
        if mode == "reuse":
            h = torch.addcmul(F.linear(x[i], A[:, :3])[:, None]+dest[None], ell, A[:, 6])
        else:
            z = torch.cat([x[i, None].expand(-1, len(x), 3), x[None].expand(len(i), -1, 3), ell], 2)
            h = F.linear(z, A, b)
        h = F.leaky_relu_(F.linear(F.leaky_relu_(h), w["2.weight"], w["2.bias"]))
        g = F.linear(torch.cat((x[i], c), 1), w["gate.weight"], w["gate.bias"])
        s = F.linear(h, w["4.weight"])+F.linear(q, w["resp"])
        s[torch.arange(len(i)), i] = -torch.inf
        if mode == "ref":
            # 参考实现直接拼接特征，在对数域做概率混合。
            return (s.log_softmax(1)+g.log_softmax(1)[:, None]).logsumexp(2).exp().numpy()
        p = s.transpose(1, 2).contiguous().softmax(2).transpose(1, 2)
        return torch.bmm(p, g.softmax(1)[:, :, None]).squeeze(2).numpy()
    return predict
