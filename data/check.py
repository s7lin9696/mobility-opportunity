"""Offline integrity checks for the published aggregates. Does not require restricted inputs."""
from collections import Counter
import csv
import gzip
import hashlib

from geods import HASH, HERE, STATES, checked_bytes, check, integer, parts
from prepare import FIXED_TRAIN, SPLITS, checksum, partition


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise RuntimeError("Corrupted input was accepted")


def main():
    for name, digest in HASH["split"].items():
        checksum(HERE / name, digest)
    data = parts()
    check(sum(int(x["rows"]) for x in data) == 8681802, "Weekly row count")
    check(sum(int(x["bytes"]) for x in data) == 1097653853, "Weekly byte count")
    check(len({r["sha256"] for r in data}) == len(data), "Repeated shard")
    cells = list(csv.DictReader((HERE / "cells.csv").read_text().splitlines()))
    summary = list(csv.DictReader((HERE / "split.csv").read_text().splitlines()))
    check(len(summary) == 9 and len(cells) == 1173, "Unexpected spatial summary")
    for state in STATES.values():
        rows = [r for r in cells if r["state"] == state]
        grouped = {r["block"]: range(int(r["count"])) for r in rows}
        check(len(grouped) == len(rows), "Duplicate block")
        choices = partition(grouped, FIXED_TRAIN.get(state, set()))
        check(choices == {r["block"]: r["split"] for r in rows}, "Partition mismatch")
        total = sum(map(len, grouped.values()))
        for s in SPLITS:
            stats, = [r for r in summary if r["state"] == state and r["split"] == s]
            counts = [len(grouped[b]) for b in choices if choices[b] == s]
            check((len(counts), sum(counts)) == (int(stats["blocks"]), int(stats["origins"])),
                  "Group mismatch")
            n = sum(counts) * (total - 1)
            check(n == int(stats["pairs"]) ==
                  sum(int(stats[k]) for k in ("positive", "explicit_zero", "unpublished")),
                  "Candidate space mismatch")
    totals = Counter()
    for r in summary:
        totals.update({k: int(r[k]) for k in r if k not in ("state", "split", "share")})
    check((totals["origins"], totals["pairs"], totals["positive"], totals["flow"]) ==
          (14352, 69221258, 1935774, 391046975), "Study totals mismatch")
    # Negative cases use generated text only. No actual flows or identifiers.
    sample = b"synthetic\n"
    spec = dict(part="unit", bytes=len(sample), sha256=hashlib.sha256(sample).hexdigest(),
                git_blob=hashlib.sha1(f"blob {len(sample)}\0".encode()+sample).hexdigest())
    check(checked_bytes(gzip.compress(sample), spec) == sample, "Gzip round trip")
    reject(lambda: checked_bytes(sample[:-1], spec))
    reject(lambda: checked_bytes(b"X" + sample[1:], spec))
    check(integer("0.00") == 0, "Published zero lost")
    reject(lambda: integer("-1"))
    reject(lambda: integer("0.5"))
    print("Verified aggregate split from 1,173 cells, 69,221,258 candidates and shard manifest.")
    print("Raw observations and restricted covariates were not used.")


if __name__ == "__main__":
    main()
