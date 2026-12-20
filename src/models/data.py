"""Input roles, geographic transforms and a deterministic miniature dataset."""
import csv
from pathlib import Path

import numpy as np
from pyproj import Transformer


STATES = ('NY', 'FL', 'TX')


def rows(file):
    with Path(file).open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def keyed(file):
    index = {}
    for r in rows(file):
        if r['id'] in index:
            raise ValueError(f"duplicate id in {file.name}")
        index[r['id']] = r
    return index


def geography(root, st):
    """Return sorted ids, (lat,lon), standardized attributes, raw POI and a reserved slot."""
    root = Path(root)
    dest = keyed(root/'destinations.csv')
    ids = sorted(k for k, r in dest.items() if r['state'] == st)
    features = keyed(root/'features.csv')
    fit = keyed(root/'train_origins.csv')
    xy = np.array([[float(dest[k][c]) for c in ('lat', 'lon')] for k in ids])
    raw = np.array([[float(features[k][c]) for c in ('pop', 'poi', 'road')] for k in ids])
    if not ids or not np.isfinite(xy).all() or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError(f'{st}: invalid coordinates or attributes')
    z = np.log1p(raw)
    u = z[[k in fit for k in ids]]  # Includes zero-outflow training tracts.
    if not len(u) or (u.std(0) == 0).any() or not raw[:, 1].mean():
        raise ValueError(f'{st}: degenerate geographic features')
    return ids, xy, (z-u.mean(0))/u.std(0), raw[:, 1], None


def blocks(xy):
    x, y = Transformer.from_crs(4269, 5070, always_xy=True).transform(xy[:, 1], xy[:, 0])
    return np.array([f'{int(a//25000)}_{int(b//25000)}' for a, b in zip(x, y)])


def origins(root, split, ids):
    mass = keyed(root/f'{split}_origins.csv')
    idx = np.array([j for j, k in enumerate(ids) if k in mass], dtype=int)
    totals = np.array([int(mass[ids[j]]['total']) for j in idx], dtype=np.float64)
    if not len(idx) or (totals < 0).any() or totals.sum() == 0:
        raise ValueError(f'invalid {split} totals')
    return idx, totals


def targets(root, split, ids, idx, totals):
    """Labels for one split. Validate reported zeros as well as positive flows."""
    col = {k: j for j, k in enumerate(ids)}
    row = {ids[j]: r for r, j in enumerate(idx)}
    y = np.zeros((len(idx), len(ids)), dtype=np.float64)
    seen = np.zeros_like(y, dtype=bool)
    with (root/f'{split}.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        if next(reader) != ['origin', 'destination', 'pop_flows']:
            raise ValueError('unexpected OD columns')
        for a, b, n in reader:
            if a not in col:
                continue
            r, j = row[a], col[b]
            if seen[r, j] or a == b or int(n) < 0:
                raise ValueError(f'invalid OD key {a},{b}')
            y[r, j], seen[r, j] = int(n), True
    np.testing.assert_array_equal(y.sum(1), totals)
    return y


def batches(ids, size=32):
    for j in range(0, len(ids), size):
        yield ids[j:j+size]


def distance(xy, idx):
    lat, lon = np.radians(xy).T
    h = np.sin((lat-lat[idx, None])/2)**2 + np.cos(lat)*np.cos(lat[idx, None])*np.sin((lon-lon[idx, None])/2)**2
    return 12742.0176*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def descriptors(d, poi):
    near = d < 10
    return np.log1p(np.stack([near.sum(1), (near*poi).sum(1)], 1))


def exposure(d, idx, poi):
    """Training features. Rank ties use the prefix before the first tied destination."""
    d[np.arange(len(idx)), idx] = np.inf
    env = descriptors(d, poi)
    order = d.argsort(1, kind='stable')
    v = np.take_along_axis(d, order, 1)
    first = np.column_stack([np.ones(len(idx), bool), v[:, 1:] != v[:, :-1]])
    start = np.maximum.accumulate(first*np.arange(len(poi)), 1)
    before = np.column_stack([np.zeros(len(idx)), poi[order].cumsum(1)[:, :-1]])
    prefix = np.take_along_axis(before, start, 1)
    q = np.empty((len(idx), 3, len(poi)), np.float32)
    # The finite diagonal is a placeholder; the network masks its score.
    d[np.arange(len(idx)), idx] = .1
    q[:, 0] = np.log(np.maximum(.1, d)/10)
    np.put_along_axis(q[:, 1], order, np.log1p(start), 1)
    np.put_along_axis(q[:, 2], order, np.log1p(prefix/poi.mean()), 1)
    return env, q


def synthetic(out):
    """Eight separated 25 km cells per state, six tracts per cell. No empirical data."""
    out.mkdir(parents=True, exist_ok=False)
    tables = {'destinations': [['id', 'state', 'lat', 'lon']], 'features': [['id', 'pop', 'poi', 'road']]}
    for split in ['train', 'val', 'test']:
        tables[split+'_origins'] = [['id', 'total']]
        tables[split] = [['origin', 'destination', 'pop_flows']]
    project = Transformer.from_crs(5070, 4269, always_xy=True)
    rng = np.random.default_rng(42)
    for st, code, x, y in [('NY', 36, 70, 91), ('FL', 12, 55, 29), ('TX', 48, -8, 40)]:
        ids = [f'{code}{i+1:09d}' for i in range(48)]
        for j, k in enumerate(ids):
            cell, place = divmod(j, 6)
            lon, lat = project.transform(25000*(x+cell) + 2500 + 3600*place, 25000*y+3000+rng.uniform(0, 16000))
            tables['destinations'].append([k, st, lat, lon])
            tables['features'].append([k, j*121, (7*j+1) % 31, int(rng.integers(10, 100000))])
            split = 'train' if cell < 5 else 'val' if cell == 5 else 'test'
            flows = [0, 0, 0] if j in (0, 30, 36) else [int(rng.integers(1, 20)), 3, 0]
            tables[split+'_origins'].append([k, sum(flows)])
            for step, n in zip((1, 5, 16), flows):
                tables[split].append([k, ids[(j+step) % len(ids)], n])
    for name, table in tables.items():
        with (out/(name+'.csv')).open('x', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerows(table)
