"""Rebuild SO-3 distance bands and gate weights without any route labels."""
import argparse
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import STATES, batches, blocks, descriptors, distance, geography
from .evaluate import split_indices, transform, write
from .fit import SEEDS, digest

METRICS = ('p_lt10', 'p_10_25', 'p_ge25', 'gate')


def profiles(data, state, params, split):
    """Return five-band probabilities, expected log distance and gates by seed."""
    ids, xy, x, poi, _ = geography(data, state)
    cell = blocks(xy)
    _, idx, mass = split_indices(data, split, ids, cell)
    x = torch.from_numpy(x)
    output = {s: [] for s in SEEDS}
    near = []
    for i in batches(idx, 16):
        d = distance(xy, i)
        d[np.arange(len(i)), i] = np.inf
        near.append((d < 10).sum(1))
        band = np.searchsorted([5, 10, 25, 100], d, side='right')
        q = torch.from_numpy(transform(d, poi))
        env = torch.from_numpy(descriptors(d, poi))
        origin = x[torch.from_numpy(i)]
        for seed, w in params.items():
            # Equation (10). The expert axis is last; normalize over destinations.
            a = w['0.weight']
            h = (F.linear(origin, a[:, :3])[:, None]
                 + F.linear(x, a[:, 3:6], w['0.bias'])[None]+q[:, :, :1]*a[:, 6])
            h = F.leaky_relu(F.linear(F.leaky_relu(h, .01), w['2.weight'], w['2.bias']), .01)
            raw = F.linear(h, w['4.weight'])+F.linear(q, w['resp'])
            raw[torch.arange(len(i)), torch.from_numpy(i), :] = -torch.inf
            p = raw.softmax(1).numpy()
            c = (env-w['center'])/w['scale']
            gate = F.linear(torch.cat((origin, c), 1), w['gate.weight'], w['gate.bias']).softmax(1)
            if (p[np.arange(len(i)), i] != 0).any():
                raise ValueError('self probability must be zero')
            dist = np.stack([np.einsum('ijk,ij->ik', p, band == j) for j in range(5)], axis=2)
            np.testing.assert_allclose(dist.sum(2), 1., atol=1e-11, rtol=0)
            ell = (p*q[:, :, :1].numpy()).sum(1)
            output[seed].append(np.concatenate([dist, gate.numpy()[:, :, None], ell[:, :, None]], axis=2))
    raw = {s: np.concatenate(output[s]) for s in SEEDS}
    return dict(mass=mass, near=np.concatenate(near), cell=cell[idx], raw=raw)


def alignment(validation):
    """Choose a seed medoid, order its heads by log distance and match the other seeds."""
    raw, mass = validation['raw'], validation['mass']
    weight = mass/mass.sum()
    choices = np.array(list(permutations(range(3))))

    def costs(a, b):
        # Each TV compares five distance bands; average over experts, then origins.
        return np.array([np.sum(weight*.5*abs(a-b[:, perm]).sum(2).mean(1)) for perm in choices])

    pair = np.zeros((3, 3))
    dist = [raw[s][:, :, :5] for s in SEEDS]
    for j, k in combinations(range(3), 2):
        pair[j, k] = pair[k, j] = min(costs(dist[j], dist[k]))
    ref = SEEDS[pair.sum(0).argmin()]
    avg_log = (weight[:, None]*raw[ref][:, :, 6]).sum(0)
    ref_order = avg_log.argsort(kind='stable')
    reference = raw[ref][:, ref_order, :5]
    order = {s: choices[costs(reference, v).argmin()] for s, v in zip(SEEDS, dist)}
    order[ref] = ref_order
    return ref, order


def aligned_values(raw, order):
    """Shape: origin × seed × display slot × metric. Gates are not applied to p."""
    z = np.stack([raw[s][:, order[s], :] for s in SEEDS], axis=1)
    return np.stack([z[..., 0]+z[..., 1], z[..., 2], z[..., 3]+z[..., 4], z[..., 5]], axis=-1)


def groups(n):
    return {'all': n >= 0, '0': n == 0, '1-10': (n > 0) & (n <= 10),
            '11-50': (n > 10) & (n <= 50), '51-100': (n > 50) & (n <= 100),
            '101+': n > 100, '0-10': n <= 10, '11+': n > 10}


def summarize(states, out):
    """Use the same 5,000 paired spatial draws for every metric and expert."""
    rng = np.random.default_rng(20261220)
    samples = {}
    for st in STATES:
        labs, idx = np.unique(states[st]['cell'], return_inverse=True)
        n = len(labs)
        samples[st] = rng.multinomial(n, np.ones(n)/n, size=5000), idx
    seeds, bands = [], []
    for scope in (*STATES, 'ALL'):
        subset = STATES if scope == 'ALL' else [scope]
        mass, near, values = [np.concatenate([states[st][k] for st in subset])
                              for k in ('mass', 'near', 'values')]
        for group, mask in groups(near).items():
            total = mass*mask
            n = np.count_nonzero(total)
            if not n:
                continue
            means = np.einsum('i,iskm->skm', total/total.sum(), values, optimize=False)
            for j, seed in enumerate(SEEDS):
                for slot in range(3):
                    seeds.append([scope, group, seed, slot+1, n, *means[j, slot]])
            if scope != 'ALL' and group != 'all':
                continue
            # The resampling unit is a whole spatial block. Keep zero-mass blocks.
            flat = values.mean(1).reshape(len(mass), -1)
            mat = np.column_stack([total, total[:, None]*flat])
            draws = np.zeros((5000, mat.shape[1]))
            start = 0
            for st in subset:
                multipliers, idx = samples[st]
                block = np.zeros((multipliers.shape[1], mat.shape[1]))
                np.add.at(block, idx, mat[start:start+len(idx)])
                start += len(idx)
                draws += np.einsum('ij,jk->ik', multipliers, block, optimize=False)
            draws = draws[draws[:, 0] > 0]
            if not len(draws):
                raise ValueError('no positive-mass draws')
            boot = (draws[:, 1:]/draws[:, :1]).reshape(-1, 3, 4)
            for slot in range(3):
                for j, key in enumerate(METRICS):
                    point = means[:, slot, j]
                    lo, hi = np.quantile(boot[:, slot, j], [.025, .975])
                    bands.append(['fit', scope, 'SO3', group, n, slot+1, key,
                                  point.mean(), point.std(ddof=1), lo, hi, len(draws)])

    def formatted(records):
        for row in records:
            yield [format(v, '.12g') if isinstance(v, float) else v for v in row]

    write(out/'expert_seeds.csv', 'state group seed slot n '+' '.join(METRICS), formatted(seeds))
    write(out/'bands.csv', 'stage state model group n slot metric mean sd q025 q975 usable', formatted(bands))


@torch.inference_mode()
def run(data, weights, split, out):
    if split not in ('val', 'test'):
        raise ValueError('expected val or test')
    torch.set_num_threads(3)
    manifest = json.loads((weights/'manifest.json').read_text())
    for name in ['destinations.csv', 'features.csv', 'train_origins.csv']:
        if digest(data/name) != manifest['inputs'][name]:
            raise ValueError(f'changed input: {name}')
    params, orders, validation, mapping = {}, {}, {}, []
    for st in STATES:
        params[st] = {}
        for seed in SEEDS:
            path = weights/f'{st}_SO_{seed}.npz'
            if digest(path) != manifest['weights'][path.name]:
                raise ValueError('checkpoint changed')
            with np.load(path, allow_pickle=False) as w:
                params[st][seed] = {k: torch.from_numpy(w[k].astype(float)) for k in w.files}
        validation[st] = profiles(data, st, params[st], 'val')
        ref, orders[st] = alignment(validation[st])
        mapping.extend([st, seed, ref, *orders[st][seed]] for seed in SEEDS)
    # Persist all mappings before even reading the test origin list.
    out.mkdir(parents=True, exist_ok=False)
    write(out/'alignment.csv', 'state seed medoid slot1 slot2 slot3', mapping)
    states = {}
    for st in STATES:
        state = validation[st] if split == 'val' else profiles(data, st, params[st], 'test')
        state['values'] = aligned_values(state.pop('raw'), orders[st])
        states[st] = state
    summarize(states, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    run(**vars(parser.parse_args()))
