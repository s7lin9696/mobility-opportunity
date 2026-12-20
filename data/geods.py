"""Recover the pinned week. No raw observations are bundled with this software."""
import argparse
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
HASH = json.loads((HERE / "fingerprints.json").read_bytes())
STATES = {"12": "FL", "36": "NY", "48": "TX"}
REV = "a9f91700a1298c5ff8d0553e15327cc5b3ad8baa"
PREFIX = "weekly_ct2ct_2019_01_07_"
BASE = f"https://raw.githubusercontent.com/GeoDS/COVID19USFlows-WeeklyFlows-Ct2019/{REV}/weekly_flows/ct2ct/2019_01_07/"
DATE = "01/07/19 - 01/13/19"
FIELDS = "geoid_o geoid_d lng_o lat_o lng_d lat_d date_range visitor_flows pop_flows".split()
LABELS = "origin,destination,pop_flows\n"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def external(path):
    """Keep derived records out of this repository, including symlink aliases."""
    check(HERE.parent not in path.resolve().parents and path.resolve() != HERE.parent,
          "Choose an output directory outside the repository.")
    return path


def parts():
    rows = list(csv.DictReader((HERE / "geods.csv").read_text().splitlines()))
    check([int(r["part"]) for r in rows] == list(range(20)), "Invalid manifest")
    return rows


def checked_bytes(blob, row):
    data = gzip.decompress(blob) if blob.startswith(b"\x1f\x8b") else blob
    error = "Wrong size or digest for part " + row["part"]
    check(len(data) == int(row["bytes"]) and sha256(data).hexdigest() == row["sha256"], error)
    h = sha1(f"blob {len(data)}\0".encode())
    h.update(data)
    check(h.hexdigest() == row["git_blob"], error)
    return data


def source(root, row, fetch=False):
    part = row["part"]
    name = PREFIX + part + ".csv"
    for candidate in (name, name + ".gz", part + ".csv", part + ".csv.gz"):
        path = root / candidate
        if path.is_file():
            return checked_bytes(path.read_bytes(), row)
    if not fetch:
        raise FileNotFoundError(name)
    with urlopen(BASE + name, timeout=120) as response:
        data = checked_bytes(response.read(int(row["bytes"]) + 1), row)
    with (root / name).open("xb") as f:
        f.write(data)
    return data


def integer(text):
    whole, _, fraction = text.partition(".")
    check(whole.isdigit() and not fraction.strip("0"), "Expected non-negative integer flow")
    return int(whole)


def collect(root, out):
    """Detect duplicates across *all* shards before any state or land filter."""
    seen, owners = set(), {}
    kept = {st: {} for st in STATES.values()}
    for row in parts():
        part = int(row["part"])
        reader = csv.reader(io.TextIOWrapper(io.BytesIO(source(root, row)), encoding="ascii"))
        check(next(reader) == FIELDS, f"Unexpected schema for part {part}")
        count = 0
        for origin, dest, _, _, _, _, date, _, pop in reader:
            if (date != DATE or len(origin) != 11 or len(dest) != 11
                    or not origin.isdigit() or not dest.isdigit()):
                raise ValueError(f"Date or GEOID mismatch in part {part}")
            # Both identifiers have fixed width. The concatenation is injective.
            key = int(origin + dest)
            if key in seen:
                raise ValueError(f"Duplicate ordered pair in part {part}")
            seen.add(key)
            if owners.setdefault(origin, part) != part:
                owners[origin] = -1
            amount = integer(pop)
            state = STATES.get(origin[:2])
            if state and origin != dest and origin[:2] == dest[:2]:
                kept[state][key] = amount
            count += 1
        check(count == int(row["rows"]), f"Row count mismatch for part {part}")
        print(f"{part + 1:2}/20  {count:,} rows", flush=True)
    check((len(seen), len(owners), sum(x == -1 for x in owners.values())) ==
          (8681802, 73539, 19), "Week-level audit failed")
    del seen, owners
    for state, obs in kept.items():
        h = sha256()
        with (out / (state + ".csv")).open("xb") as f:
            f.write(LABELS.encode())
            for key in sorted(obs):
                ids = f"{key:022d}"
                line = f"{ids[:11]},{ids[11:]},{obs[key]}\n".encode()
                h.update(line)
                f.write(line)
        check(h.hexdigest() == HASH["week"][state], f"Unexpected {state} selection")
    print("20 verified parts, 8,681,802 unique pairs, 19 origins spanning parts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Private folder for 20 GeoDS CSVs")
    p.add_argument("--download", action="store_true", help="Fetch missing objects from GeoDS")
    p.add_argument("--extract", type=Path, help="New private directory for sorted state files")
    a = p.parse_args()
    if a.download:
        external(a.folder).mkdir(parents=True, exist_ok=True)
        for item in parts():
            source(a.folder, item, fetch=True)
            print("Verified part", item["part"], flush=True)
    if a.extract:
        external(a.extract).mkdir(parents=True, exist_ok=False)
        collect(a.folder, a.extract)
    elif not a.download:
        p.error("Select --download and/or --extract")
