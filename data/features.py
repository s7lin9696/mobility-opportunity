"""Reconstruct the model input from independently obtained historical attributes."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen

from geods import HASH, STATES, check, external
from prepare import checksum, geography, write

CATEGORIES = {"education", "health", "retail", "food", "transport"}
SERVICE = "https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/US_Census_Households/FeatureServer/2"
# Census SF1 technical documentation, New York geography errata.
RENUMBER = {"36053" + before: "36053" + after for before, after in zip(
    "940101 940102 940103 940200 940300 940401 940403 940600 940700".split(),
    "030101 030102 030103 030200 030300 030401 030403 030600 030402".split())}
RENUMBER.update({"36065940000": "36065024800", "36065940100": "36065024700",
                 "36065940200": "36065024900"})


def census2010():
    """Request attributes only, in deterministic pages; reject changes to the snapshot."""
    for code in STATES:
        for offset in range(0, 8000, 2000):
            query = urlencode(dict(where=f"STATE='{code}'", outFields="GEOID10,TOTPOP10",
                                   returnGeometry="false", orderByFields="GEOID10",
                                   resultOffset=offset, resultRecordCount=2000, f="json"))
            with urlopen(SERVICE + "/query?" + query, timeout=90) as response:
                result = json.load(response)
            check(result.get("features"), "No census data. Supply --population.")
            for record in result["features"]:
                a = record["attributes"]
                yield a["GEOID10"], int(a["TOTPOP10"])
            if not result.get("exceededTransferLimit"):
                break


def population(source, geo, work):
    if not source:
        source = work / "population.csv"
        write(source, "id pop", sorted(census2010()))
    checksum(source, HASH["input"]["population.csv"])
    with source.open() as f:
        origin = {r["id"]: int(r["pop"]) for r in csv.DictReader(f)}
    pop = {RENUMBER.get(k, k): v for k, v in origin.items()}
    # Oneida: a transfer of 41 residents in addition to the tract renumbering.
    pop["36065023000"] -= 41
    pop["36065024900"] += 41
    check(set(pop) == {k for k in geo if geo[k][1] > 0} and min(pop.values()) >= 0
          and sum(pop.values()) == sum(origin.values()), "Invalid population crosswalk")
    corrected = work / "pop2010_corrected.csv"
    write(corrected, "id pop", sorted(pop.items()))
    checksum(corrected, HASH["input"][corrected.name])
    return pop


def rows(folder, name):
    found = list(folder.rglob(name))
    check(len(found) == 1, "Expected exactly one " + name)
    checksum(found[0], HASH["input"][name])
    with found[0].open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def read_osm(folder, geo):
    amounts, roads = {}, {}
    for st in STATES.values():
        ids = {i for i, item in geo.items() if item[0] == st}
        sites = defaultdict(dict)
        for r in rows(folder, st + "_facility.csv"):
            i, category, typ, n = r["GEOID"], r["class"], r["kind"], int(r["n"])
            check(i in ids and n >= 0 and (category, typ) not in sites[i],
                  "Missing key, negative count or duplicate facility category")
            sites[i][category, typ] = n
        check(set(sites) == ids, "Facility coverage mismatch")
        for i, counts in sites.items():
            check(set(counts) == {(k, t) for k in CATEGORIES for t in ("place_point", "building")},
                  "Incomplete facility categories")
            # Buildings and place points cannot be added without possible double counting.
            amounts[i] = sum(counts[k, "place_point"] for k in CATEGORIES)
        for r in rows(folder, st + "_road.csv"):
            i = r["GEOID"]
            lengths = [float(r[field]) for field in ("main_m", "residential_m", "other_m")]
            check(i in ids and i not in roads and all(math.isfinite(x) and x >= 0 for x in lengths),
                  "Road key or length mismatch")
            roads[i] = math.fsum(lengths)
    check(set(roads) == set(geo), "Road coverage mismatch")
    return amounts, roads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geography", type=Path, required=True)
    p.add_argument("--osm", type=Path, required=True, help="Folder containing the six historical CSVs")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--population", type=Path, help="Raw 2010 id,pop CSV, before crosswalk")
    group.add_argument("--fetch-population", action="store_true", help="Query the Census mirror")
    p.add_argument("--out", type=Path, required=True, help="New private features.csv")
    a = p.parse_args()
    external(a.out).parent.mkdir(parents=True, exist_ok=True)
    check(not a.out.exists(), "Choose a new output file")
    geo = geography(a.geography)
    poi, road = read_osm(a.osm, geo)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as folder:
        work = Path(folder)
        pop = population(a.population, geo, work)
        dest = work / "features.csv"
        write(dest, "id pop poi road", ((i, pop.get(i, ""), poi[i], road[i]) for i in sorted(geo)))
        checksum(dest, HASH["generated"]["features.csv"])
        dest.rename(a.out)
    print("Six historical tables, population crosswalk and final feature table verified.")


if __name__ == "__main__":
    main()
