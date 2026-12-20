"""两进程同步启动。本机仅在回环接口通信，远程作业从环境获取已配置的集群参数。"""
from datetime import timedelta
import os
from pathlib import Path
import platform
import tempfile

import torch.distributed as dist
import torch.multiprocessing as mp

from .benchmark import run


def worker(rank, rendezvous, path, out, mode, full):
    if mode == "pair":
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if platform.system() == "Darwin" else "lo"
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(minutes=10))
    try:
        run(rank, path, out, mode, full)
    finally:
        dist.destroy_process_group()


def launch(path, out, mode, full):
    out.mkdir(exist_ok=True, parents=True)
    if mode == "local":
        run(0, path, out, mode, full)
        return
    if mode == "pair":
        with tempfile.TemporaryDirectory() as tmp:
            url = (Path(tmp).resolve()/"rendezvous").as_uri()
            mp.spawn(worker, args=(url, path, out, mode, full), nprocs=2, join=True)
    else:
        needed = {"RANK", "MASTER_ADDR", "MASTER_PORT", "GLOO_SOCKET_IFNAME"}
        if needed-set(os.environ) or os.environ["RANK"] not in ("0", "1"):
            raise ValueError("Set RANK (0/1), MASTER_ADDR, MASTER_PORT and GLOO_SOCKET_IFNAME")
        worker(int(os.environ["RANK"]), "env://", path, out, mode, full)
