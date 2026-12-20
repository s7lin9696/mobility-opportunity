"""Independent float64 prediction, then evaluation with route labels."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from .data import batches, blocks, descriptors, distance, geography, origins, targets
from .fit import BASELINES, digest, fits


def transform(d, poi):
    """Reference spatial transform with left search, independent of training's tie scan."""
    valid = np.isfinite(d)
    q = np.zeros(d.shape+(3,))
    q[..., 0] = np.log(np.maximum(.1, np.where(valid, d, 10.))/10.)
    for j, row in enumerate(d):
        k = row.argsort()
        start = np.searchsorted(row[k], row, side='left')
        q[j, :, 1] = np.log1p(start)
        q[j, :, 2] = np.log1p(np.r_[0., poi[k].cumsum()][start]/poi.mean())
    q[~valid] = 0
    return q


def predict(mode, w, i, d, q, c, x):
    """Log probabilities from geography alone. No OD labels or totals in this API."""
    idx = torch.from_numpy(i)
    mask = idx[:, None] == torch.arange(len(x))
    if mode == 'MFG':
        b = w['beta']
        s = torch.from_numpy(np.log(np.maximum(.1, d)))*b[0]+x@b[1:]
        return s.masked_fill(mask, -torch.inf).log_softmax(1)

    # Direct endpoint concatenation is intentionally independent of training's reuse path.
    z = [x[idx, None].expand(-1, len(x), 3), x[None].expand(len(i), -1, 3), q[:, :, :1]]
    if mode == 'Context':
        z.append(c[:, None].expand(-1, len(x), 2))
    h = torch.cat(z, -1)
    for k in ['0', '2']:
        h = F.leaky_relu_(F.linear(h, w[k+'.weight'], w[k+'.bias']), .01)
    raw = F.linear(h, w['4.weight'], w.get('4.bias'))
    if mode in BASELINES:
        s = raw[:, :, 0]
        if mode in ('Rank', 'Joint'):
            s = s+w['coef'][1]*q[:, :, 1]
        if mode == 'Joint':
            s = s+w['coef'][0]*c[:, 0, None]*q[:, :, 0]
        return s.masked_fill(mask, -torch.inf).log_softmax(1)

    raw = raw+F.linear(q, w['resp'])
    if mode == 'Context':
        return raw[:, :, 0].masked_fill(mask, -torch.inf).log_softmax(1)
    g = F.linear(torch.cat((x[idx], c), 1), w['gate.weight'], w['gate.bias'])
    if mode == 'Score':
        score = torch.bmm(raw, g.softmax(1)[:, :, None]).squeeze(2)
        return score.masked_fill(mask, -torch.inf).log_softmax(1)
    heads = raw.masked_fill(mask[:, :, None], -torch.inf).log_softmax(1)
    return (heads+g.log_softmax(1)[:, None, :]).logsumexp(2)


def write(path, cols, records):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(cols.split())
        w.writerows(records)


def inspect(p, idx, total):
    if not (p[np.arange(len(idx)), idx] == 0).all() or (p > 0).sum() != p.size-len(idx):
        raise ValueError('invalid support')
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-11, rtol=0)
    np.testing.assert_allclose((p*total[:, None]).sum(1), total, atol=1e-6, rtol=0)


def metrics(p, total, y):
    flow = p*total[:, None]
    logp = np.log(p, where=p > 0, out=np.zeros_like(p))
    return np.stack([np.minimum(y, flow).sum(1), (flow*(y > 0)).sum(1),
                     -(y*logp).sum(1), -(p*logp).sum(1)], 1)


def split_indices(data, split, ids, cell):
    """Validate spatial separation without opening any OD table."""
    used = set()
    for name in ['train', 'val']+(['test'] if split == 'test' else []):
        idx, totals = origins(data, name, ids)
        groups = set(cell[idx])
        if used.intersection(groups):
            raise ValueError('overlapping spatial blocks')
        used.update(groups)
        if name == 'train':
            fit = idx[totals > 0]
    return fit, idx, totals


def predict_state(data, out, weights, state, split, models, seeds, locked):
    ids, xy, x, poi, _ = geography(data, state)
    cell = blocks(xy)
    fit, idx, total = split_indices(data, split, ids, cell)

    def nonself(i):
        d = distance(xy, i)
        d[np.arange(len(i)), i] = np.inf
        return d

    gfit = np.vstack([descriptors(nonself(i), poi) for i in batches(fit, 24)])
    center, scale = gfit.mean(0), gfit.std(0)
    if (scale == 0).any():
        raise ValueError('constant neighborhood descriptor')
    features = []
    n10 = np.empty(len(idx), dtype=int)
    for u in batches(np.arange(len(idx)), 24):
        i = idx[u]
        d = nonself(i)
        n10[u] = (d < 10).sum(1)
        c = torch.from_numpy((descriptors(d, poi)-center)/scale)
        q = torch.from_numpy(transform(d, poi))
        features.append((u, i, d, q, c))
    write(out/f'{state}_origins.csv', 'id block n10 total',
          ([ids[j], cell[j], n10[r], int(total[r])] for r, j in enumerate(idx)))
    write(out/f'{state}_destinations.csv', 'id', ([k] for k in ids))
    saved = {}
    for mode, seed in fits(models, seeds):
        path = weights/f'{state}_{mode}_{seed}.npz'
        if digest(path) != locked[path.name]:
            raise ValueError('checkpoint changed')
        with np.load(path, allow_pickle=False) as z:
            w = {k: torch.from_numpy(z[k].astype('float64')) for k in z.files}
        if 'center' in w:
            np.testing.assert_allclose(w['center'].numpy(), center, atol=1e-12, rtol=0)
            np.testing.assert_allclose(w['scale'].numpy(), scale, atol=1e-12, rtol=0)
        mat = np.empty((len(idx), len(ids)))
        for u, i, d, q, c in features:
            mat[u] = predict(mode, w, i, d, q, c, torch.from_numpy(x)).exp().numpy()
        inspect(mat, idx, total)
        model = 'SO3' if mode == 'SO' else mode
        path = out/'predictions'/f'{state}_{model}_{seed}.npy'
        np.save(path, mat, allow_pickle=False)
        saved[model, seed] = path
    return ids, cell, idx, total, n10, saved


def aggregate(records):
    """Pool origins before averaging seeds. Each row is a positive-outflow origin."""
    result = defaultdict(list)
    for r in records:
        for key in (r[0], 'pooled'):
            result[key, r[5], r[6]].append([r[4], *r[7:]])
    for key, values in result.items():
        o, overlap, positive, nll, entropy = np.asarray(values).T
        yield [*key, len(o), int(o.sum()), overlap.sum()/o.sum(), (overlap/o).mean(),
               nll.sum()/o.sum(), positive.sum()/o.sum(), entropy@o/o.sum()]


def score_all(data, split, out, forecast):
    records, counts = [], []
    for state, (ids, cell, idx, total, n10, saved) in forecast.items():
        y = targets(data, split, ids, idx, total)
        counts += [[state, k, n] for k, n in sorted(Counter(cell[idx]).items())]
        for (model, seed), path in saved.items():
            p = np.load(path, mmap_mode='r', allow_pickle=False)
            inspect(p, idx, total)
            m = metrics(p, total, y)
            for r in np.flatnonzero(total > 0):
                j = idx[r]
                records.append([state, ids[j], cell[j], n10[r], int(total[r]), model, seed, *m[r]])
    write(out/'rows.csv', 'state id block n10 total model seed overlap positive nllsum entropy', records)
    write(out/'blocks.csv', 'state block n', counts)
    scores = list(aggregate(records))
    columns = 'n mass cpc macro nll positive_share entropy'
    write(out/'scores.csv', 'state model seed '+columns, scores)
    pooled = defaultdict(list)
    for state, model, seed, *values in scores:
        if state == 'pooled':
            pooled[model].append(values)
    write(out/'means.csv', 'model '+columns, ([m, *np.mean(v, axis=0)] for m, v in pooled.items()))


@torch.inference_mode()
def run(data, out, states, models, seeds, weights, split, score):
    torch.set_num_threads(3)
    manifest = json.loads((weights/'manifest.json').read_text())
    for name in ['destinations.csv', 'features.csv', 'train_origins.csv']:
        if digest(data/name) != manifest['inputs'][name]:
            raise ValueError(f'changed training inputs: {name}')
    out.mkdir(exist_ok=False, parents=True)
    (out/'predictions').mkdir()
    forecast = {}
    for state in states:
        forecast[state] = predict_state(data, out, weights, state, split, models, seeds, manifest['weights'])
    # No validation or test OD labels are read until every requested model has written predictions.
    if score:
        score_all(data, split, out, forecast)
