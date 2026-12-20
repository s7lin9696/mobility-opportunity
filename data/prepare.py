"""Build the audited 2019-01-07 measurement inputs or verify an existing directory."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import math
from pathlib import Path
import random
import shutil
import struct
import tempfile
import zipfile

from geods import HERE, HASH, STATES, LABELS, check, collect, external

SPLITS = ("train", "val", "test")
# Five previously examined cells cannot serve as untouched evaluation areas.
FIXED_TRAIN = {"TX": {"0_39", "5_36", "-11_28", "-1_34", "-3_45"}}


def checksum(path, expected):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    check(h.hexdigest() == expected, "SHA-256 mismatch: " + path.name)


def write(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def dbf(buf):
    """Read just the five tract attributes, ignoring boundary geometry."""
    count, head, width = struct.unpack_from("<IHH", buf, 4)
    columns = {}
    start = 1
    for j in range(32, head - 1, 32):
        name = buf[j:j + 11].split(b"\0")[0].decode("ascii")
        length = buf[j + 16]
        columns[name] = slice(start, start + length)
        start += length
    check(start == width, "Invalid DBF schema")
    for i in range(count):
        row = buf[head + i*width:head + (i + 1)*width]
        check(len(row) == width and row[:1] == b" ", "Incomplete or deleted DBF row")
        yield [row[columns[k]].decode("ascii").strip() for k in
               ("GEOID", "ALAND", "AWATER", "INTPTLAT", "INTPTLON")]


def attributes(path):
    if path.is_dir():
        for code in STATES:
            stem = f"tl_2019_{code}_tract"
            file = path / (stem + ".dbf")
            if file.exists():
                buf = file.read_bytes()
            else:
                with zipfile.ZipFile(path / (stem + ".zip")) as z:
                    buf = z.read(stem + ".dbf")
            for row in dbf(buf):
                check(row[0].startswith(code), "Unexpected state in DBF file")
                yield row
    else:
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                yield [r[k] for k in ("GEOID", "land_m2", "water_m2", "lat", "lon")]


def geography(path):
    records = {code: {} for code in STATES}
    for k, land, water, lat, lon in attributes(path):
        state = records[k[:2]]
        check(k.isdigit() and len(k) == 11 and k not in state, "Invalid or duplicate tract")
        state[k] = (int(land), int(water), Decimal(lat), Decimal(lon))
    result = {}
    for code, group in records.items():
        h = sha256()
        for k, (a, b, lat, lon) in sorted(group.items()):
            check(Decimal(f"{lat:.7f}") == lat and Decimal(f"{lon:.7f}") == lon,
                  "Unexpected coordinate precision")
            h.update(f"{k},{a},{b},{lat:.7f},{lon:.7f}\n".encode())
            result[k] = (STATES[code], a, str(float(lat)), str(float(lon)))
        check(h.hexdigest() == HASH["geography"][code], "Different tract version: " + code)
    return result


def project(lat, lon):
    """NAD83 to EPSG:5070, GRS80 ellipsoid; input in degrees, output in metres."""
    e = math.sqrt(2 / 298.257222101 - 1 / 298.257222101**2)

    def q(a):
        t = math.sin(math.radians(a))
        return (1-e*e) * (t/(1-(e*t)**2) + math.atanh(e*t)/e)

    def m2(a):
        x = math.radians(a)
        return math.cos(x)**2 / (1 - (e*math.sin(x))**2)

    n = (m2(29.5) - m2(45.5)) / (q(45.5) - q(29.5))
    c = m2(29.5) + n*q(29.5)

    def rho(a):
        return 6378137 * math.sqrt(c - n*q(a)) / n

    angle = n * math.radians(lon + 96)
    return rho(lat) * math.sin(angle), rho(23) - rho(lat) * math.cos(angle)


def partition(blocks, forced):
    """Stratify intact blocks by tract count; never inspect flows or model scores."""
    check(forced <= set(blocks), "Incompatible calibration blocks")
    bands = defaultdict(list)
    for b in sorted(blocks):
        if b not in forced:
            bands[min(4, int(math.log2(len(blocks[b]))))].append(b)
    total = sum(map(len, blocks.values()))
    best = math.inf
    rng = random.Random(20261220)
    # Shuffle in place, visiting strata in order of first appearance.
    for _ in range(600):
        m = {b: 0 for b in forced}
        for group in bands.values():
            rng.shuffle(group)
            v, t = round(len(group)*.1), round(len(group)*.3)
            for j, b in enumerate(group):
                m[b] = 1 if j < v else 2 if j < t else 0
        counts = Counter()
        for b, s in m.items():
            counts[s] += len(blocks[b])
        cost = sum((counts[k]/total - p)**2 for k, p in enumerate((.7, .1, .2)))
        if cost < best:
            best, choice = cost, m
    return {b: SPLITS[k] for b, k in choice.items()}


def layout(geo, out):
    cells, grid, assign = [], {}, {}
    for state in sorted(STATES.values()):
        blocks = defaultdict(list)
        for k, (st, area, lat, lon) in geo.items():
            if area > 0 and st == state:
                x, y = project(float(lat), float(lon))
                grid[k] = f"{math.floor(x/25000)}_{math.floor(y/25000)}"
                blocks[grid[k]].append(k)
        mapping = partition(blocks, FIXED_TRAIN.get(state, set()))
        for b in sorted(blocks):
            cells.append((state, b, mapping[b], len(blocks[b])))
            for k in blocks[b]:
                assign[k] = mapping[b]
    write(out / "cells.csv", "state block split count", cells)
    checksum(out / "cells.csv", HASH["split"]["cells.csv"])
    return grid, assign


def labels(folder, state):
    path = folder / (state + ".csv")
    src = path.open("rb") if path.exists() else gzip.open(folder / (state + ".csv.gz"), "rb")
    with src:
        check(next(src) == LABELS.encode(), "Wrong state header")
        digest = sha256()
        last = b""
        for line in src:
            check(line[:23] > last, "Duplicate or unordered state table")
            last = line[:23]
            digest.update(line)
            i, j, v = line.decode("ascii").strip().split(",")
            check(len(i) == len(j) == 11 and i != j and v.isdigit() and
                  STATES[i[:2]] == STATES[j[:2]] == state, "Invalid state pair")
            yield i, j, int(v), line
        check(digest.hexdigest() == HASH["week"][state], "State source mismatch: " + state)


def build(folder, geo, features, out):
    evidence = out / "evidence"
    evidence.mkdir()
    grid, assign = layout(geo, evidence)
    totals, roster, summary = Counter(), [], []
    with ExitStack() as stack:
        target = {s: stack.enter_context((out / (s + ".csv")).open("xb")) for s in SPLITS}
        for stream in target.values():
            stream.write(LABELS.encode())
        for state in sorted(STATES.values()):
            eligible = sorted(k for k in grid if geo[k][0] == state)
            positive, zero = Counter(), Counter()
            for i, j, v, line in labels(folder, state):
                if not geo[i][1] or not geo[j][1]:
                    check(v == 0, "Positive flow on excluded water tract")
                    continue
                group = assign[i]
                target[group].write(line)
                totals[i] += v
                (positive if v else zero)[group] += 1
            for k in eligible:
                roster.append([k, state, *geo[k][2:], grid[k], assign[k], totals[k]])
            for s in SPLITS:
                ids = [i for i in eligible if assign[i] == s]
                n, pairs = len(ids), len(ids) * (len(eligible) - 1)
                summary.append([state, s, len({grid[i] for i in ids}), n, n/len(eligible),
                                sum(totals[i] > 0 for i in ids), pairs, positive[s], zero[s],
                                pairs - positive[s] - zero[s], sum(totals[i] for i in ids)])
    write(evidence / "split.csv",
          "state split blocks origins share positive_origins pairs positive explicit_zero unpublished flow", summary)
    checksum(evidence / "split.csv", HASH["split"]["split.csv"])
    write(out / "roster.csv", "id state lat lon block split total", roster)
    write(out / "destinations.csv", "id state lat lon", [r[:4] for r in roster])
    for s in SPLITS:
        write(out / (s+"_origins.csv"), "id total", [(r[0], r[-1]) for r in roster if r[-2] == s])
    if features:
        shutil.copyfile(features, out / "features.csv")
    verify(out, partial=not features)


def verify(path, partial=False):
    for name, digest in HASH["generated"].items():
        if name == "features.csv" and partial:
            continue
        checksum(path / name, digest)
    for name, digest in HASH["split"].items():
        checksum(HERE / name, digest)
    print("8/9 match. Features absent; not model-ready." if partial else
          "9/9 model data files verified, plus both published split summaries.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify")
    v.add_argument("folder", type=Path)
    b = sub.add_parser("build")
    f = b.add_mutually_exclusive_group(required=True)
    f.add_argument("--week", type=Path, help="20 GeoDS originals")
    f.add_argument("--states", type=Path, help="Previously verified extractions")
    b.add_argument("--geography", required=True, type=Path, help="Directory of 2019 TIGER ZIPs or geographic CSV")
    b.add_argument("--features", type=Path, help="If omitted, rebuild geography and labels only")
    b.add_argument("--out", required=True, type=Path, help="New private directory")
    a = p.parse_args()
    if a.command == "verify":
        return verify(a.folder)
    if a.features:
        checksum(a.features, HASH["generated"]["features.csv"])
    geo = geography(a.geography)
    final = external(a.out)
    check(not final.exists(), "Choose a new output directory")
    final.parent.mkdir(parents=True, exist_ok=True)
    # Expose the final directory only after full validation.
    with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
        temp = Path(tmp)
        if a.week:
            collect(a.week, temp)
        work = temp / "output"
        work.mkdir()
        build(a.states or temp, geo, a.features, work)
        work.rename(final)


if __name__ == "__main__":
    main()
