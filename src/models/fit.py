"""Fit fixed-budget models on training origins only (CPU)."""
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import batches, distance, exposure, geography, origins, targets

SEEDS = (42, 314, 2718)
MODELS = ('MFG', 'DG', 'Rank', 'Joint', 'Context', 'Score', 'SO2', 'SO')
SCHEDULE = (.01,)*4 + (.003,)*2 + (.001,)*2
BASELINES = ('DG', 'Rank', 'Joint')


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fits(models, seeds):
    for mode in models:
        for seed in ((0,) if mode == 'MFG' else seeds):
            yield mode, seed


class Training:
    def __init__(self, root, state):
        ids, self.xy, self.x, self.poi, _ = geography(root, state)
        self.n = len(ids)
        self.state = state
        idx, totals = origins(root, 'train', ids)
        y = targets(root, 'train', ids, idx, totals)
        good = totals > 0
        self.idx = idx[good]
        self.mass = totals[good]
        self.y = y[good]  # rows index positive training origins; columns index all tracts.

    def prepare(self):
        self.q = np.empty((len(self.idx), 3, self.n), dtype=np.float32)
        c = np.empty((len(self.idx), 2))
        for batch in batches(np.arange(len(self.idx))):
            i = self.idx[batch]
            c[batch], self.q[batch] = exposure(distance(self.xy, i), i, self.poi)
        self.center, self.scale = c.mean(0), c.std(0)
        if np.any(self.scale == 0):
            raise ValueError('constant neighborhood descriptor')
        self.c = torch.tensor((c-self.center)/self.scale, dtype=torch.float32)
        self.inputs = torch.tensor(self.x, dtype=torch.float32)
        self.target = torch.tensor(self.y, dtype=torch.float32)


def mfg(a):
    """Damped Newton maximization of conditional log likelihood, distance slope <= 0."""
    features = [np.log(np.maximum(.1, distance(a.xy, a.idx))), *a.x.T]
    target = np.array([(a.y*x).sum() for x in features])
    beta = np.array([-1.5, 0., 0., 0.])

    def objective(v, derivatives=False):
        s = v[0]*features[0]+sum(k*w for k, w in zip(v[1:], features[1:]))
        row = np.arange(len(a.idx))
        s[row, a.idx] = -np.inf
        lp = s-s.max(1, keepdims=True)
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        key = (a.idx+1) % a.n
        log_z = s[row, key]-lp[row, key]
        loss = np.sum(log_z*a.mass)-np.sum(target*v)
        if not derivatives:
            return loss
        prob = np.exp(lp)
        mu = np.array([(prob*x).sum(1) for x in features])
        grad = (mu*a.mass).sum(1)-target
        hessian = np.zeros((4, 4))
        for j in range(4):
            for k in range(j+1):
                exy = (prob*features[j]*features[k]).sum(1)
                hessian[j, k] = hessian[k, j] = np.sum((exy-mu[j]*mu[k])*a.mass)
        return loss, grad, hessian

    history = []
    for iteration in range(10):
        loss, grad, hessian = objective(beta, True)
        history.append(dict(iteration=iteration, train_nll=loss/a.mass.sum()))
        if max(abs(grad))/a.mass.sum() < 1e-7:
            break
        step = np.linalg.solve(hessian+np.eye(4)*1e-6, grad)
        for k in range(15):
            nxt = beta-step/2**k
            if nxt[0] <= 0 and objective(nxt) < loss:
                beta = nxt
                break
        else:
            break
    return dict(beta=beta), history


class Network(nn.Module):
    """The first projection separates origins, destinations and log distance."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        single = mode == 'Context'
        in_dim, width = (9, 17) if single else (7, 16)
        heads = {'SO': 3, 'Score': 3, 'SO2': 2}.get(mode, 1)
        self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.LeakyReLU(.01),
                                 nn.Linear(16, width), nn.LeakyReLU(.01),
                                 nn.Linear(width, heads, bias=mode in BASELINES))
        if mode in BASELINES:
            self.coef = nn.Parameter(torch.zeros(2))
        else:
            anchors = {1: [[-.8, -.1, 0.]],
                       2: [[-1.6, 0., 0.], [-.25, 0., 0.]],
                       3: [[-1.6, 0., 0.], [-.6, -.35, 0.], [-.25, 0., 0.]]}
            self.resp = nn.Parameter(torch.tensor(anchors[heads]))
            self.gate = nn.Linear(5, heads)  # Context reserves these keys but never uses the gate.
            if not single:
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)

    def forward(self, a, batch):
        i = torch.from_numpy(a.idx[batch])
        q = torch.from_numpy(a.q[batch])
        x, c = a.inputs, a.c[batch]
        w = self.net[0].weight
        origin = F.linear(x[i], w[:, :3])
        if self.mode == 'Context':
            origin = origin + F.linear(c, w[:, 7:])
        dest = F.linear(x, w[:, 3:6], self.net[0].bias)
        h = origin[:, None]+dest[None]+q[:, 0, :, None]*w[:, 6]
        for layer in list(self.net.children())[1:]:
            h = layer(h)
        if self.mode in BASELINES:
            s = h.squeeze(-1)
            if self.mode == 'Joint':
                s = s+self.coef[0]*c[:, 0, None]*q[:, 0]
            if self.mode in ('Joint', 'Rank'):
                s = s+self.coef[1]*q[:, 1]
            return s.scatter(1, i[:, None], -torch.inf), None
        raw = h.transpose(1, 2).contiguous()+self.resp@q
        # Keep the excluded score finite for score mixing, never a target.
        raw = raw.scatter(2, i[:, None, None].expand(-1, raw.size(1), 1), -1e20)
        gate = None if self.mode == 'Context' else self.gate(torch.cat((x[i], c), 1))
        return raw, gate

    def loss(self, a, batch):
        s, g = self(a, batch)
        y = a.target[batch]
        if self.mode in BASELINES:
            return -(y*s.log_softmax(1).masked_fill(y == 0, 0)).sum()
        if self.mode == 'Score':
            return -((s*g.softmax(1)[:, :, None]).sum(1).log_softmax(1)*y).sum()
        # Each head normalizes against ALL destinations. Only the last sum is sparse.
        r, j = torch.where(y > 0)
        if self.mode == 'Context':
            g = s.new_zeros(len(batch), 1)
        terms = s[r, :, j]+(g.log_softmax(1)-s.logsumexp(2))[r]
        return -(terms.logsumexp(1)*y[r, j]).sum()

    def weights(self, a):
        arrays = {k: v.numpy() for k, v in self.net.state_dict().items()}
        if self.mode in BASELINES:
            return dict(coef=self.coef.detach().numpy(), **arrays)
        gate = {'gate.'+k: v.numpy() for k, v in self.gate.state_dict().items()}
        return dict(center=a.center, scale=a.scale, resp=self.resp.detach().numpy(), **arrays, **gate)


def neural(a, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Network(mode)
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    history = []
    for epoch, lr in enumerate(SCHEDULE, 1):
        opt.param_groups[0]['lr'] = lr
        total = 0.
        for batch in batches(rng.permutation(len(a.idx))):
            loss = net.loss(a, batch)
            opt.zero_grad()
            (loss/(32*a.mass.mean())).backward()  # Same denominator for the final short batch.
            opt.step()
            total += loss.item()
        history.append(dict(epoch=epoch, lr=lr, train_nll=total/a.mass.sum()))
    return net.weights(a), history


def train(data, out, states, models, seeds):
    out.mkdir(exist_ok=False, parents=True)
    files = ('destinations.csv', 'features.csv', 'train_origins.csv', 'train.csv')
    manifest = dict(inputs={f: digest(data/f) for f in files}, weights={})
    for state in states:
        a = Training(data, state)
        if any(mode != 'MFG' for mode in models):
            a.prepare()
        for mode, seed in fits(models, seeds):
            torch.set_num_threads(2 if mode == 'Context' else 3)
            weights, history = mfg(a) if mode == 'MFG' else neural(a, mode, seed)
            stem = out/f'{state}_{mode}_{seed}'
            path = stem.with_suffix('.npz')
            np.savez(path, **weights)
            manifest['weights'][path.name] = digest(path)
            stem.with_suffix('.json').write_text(json.dumps(history, indent=2, allow_nan=False)+'\n')
            print(stem.name, 'train NLL', history[-1]['train_nll'], flush=True)
        del a
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
