"""从两端回执配对复算。按轮计算速度比后取中位数，排除预热与校准。"""
import csv
from itertools import product
import json

import numpy as np

from .benchmark import LIMITS, order
from .inference import RECORD


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(folder):
    def receipt(rank):
        obj = json.loads((folder/f"trials{rank}.json").read_text(encoding="utf8"))
        require(obj["rank"] == rank and obj["complete"] and obj["child_exit"] == 0,
                "Missing or incomplete receipt")
        return obj

    a = receipt(0)
    b = receipt(1) if a["mode"] != "local" else a
    for field in ("sha", "weights", "code", "full", "mode", "arms", "scales", "counts", "repeats"):
        require(a[field] == b[field], f"Mismatched {field}")
    schedule = [(s, rep, arm) for s in a["scales"]
                for rep in range(-2 if s == a["scales"][0] else 0, a["repeats"])
                for arm in order(a["arms"], rep)]
    require(len(schedule) == len(a["trials"]) == len(b["trials"]), "Incomplete schedule")
    jobs = {}
    for seq, (scale, rep, arm) in enumerate(schedule):
        x, y = a["trials"][seq], b["trials"][seq]
        host = None if arm.startswith("D") else (0 if a["mode"]=="local" else rep%2)
        for row in (x, y):
            require([row[k] for k in ("seq", "scale", "rep", "arm", "host")] ==
                    [seq, scale, rep, arm, host], "Mismatched work")
        if host is None:
            lead, workers = x, [x, y]
            require(x["reply"] == [seq, y["keys"], *y["errors"]], "Bad reply")
        else:
            lead = (x, y)[host]
            workers = [lead, lead["child"]] if arm == "P2" else [lead]
        count = a["counts"][scale]
        require(sum(w["keys"] for w in workers) == count, "Key count mismatch")
        require(sum(p[1] for w in workers for p in w["proofs"].values()) == count*RECORD.itemsize,
                "File size mismatch")
        require(lead["elapsed"] > 0, "Invalid timing")
        errors = np.max([w["errors"] for w in workers], axis=0)
        require((errors < LIMITS).all(), "Out-of-tolerance errors")
        if rep >= 0:
            jobs[scale, arm, rep] = (lead["elapsed"], errors)

    rows = []
    if a["full"] and b is not a:
        # 每个主机对应四次重复，分层穷举所有有放回抽样顺序。
        sample = np.array(list(product(range(4), repeat=8)), dtype=int)*2
        sample[:, 4:] += 1
    else:
        sample = None
    for scale in a["scales"]:
        count = a["counts"][scale]
        times = {arm: np.array([jobs[scale, arm, r][0] for r in range(a["repeats"])])
                 for arm in a["arms"]}
        for arm, elapsed in times.items():
            err = np.max([jobs[scale, arm, r][1] for r in range(a["repeats"])], axis=0)
            row = dict(mode=a["mode"], scale=scale, arm=arm, repeats=len(elapsed), keys=count,
                       median_s=np.median(elapsed), million_pairs_s=np.median(count/elapsed)/1e6,
                       max_p=err[0], max_flow=err[1], max_row_p=err[2], max_row_flow=err[3])
            for base in ("S0","S1","S2","P2","D0","D1"):
                if base not in times:
                    continue
                ratios = times[base]/elapsed
                row[base+"_over_arm"] = np.median(ratios)
                if sample is not None:
                    lo, hi = np.quantile(np.median(ratios[sample], axis=1), [.025, .975])
                    row[base+"_lo"], row[base+"_hi"] = lo, hi
            rows.append(row)
    file = folder/"summary.csv"
    with file.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{a['mode']}: {len(schedule)} jobs including warm-ups, all verified, {file}")
