"""Unit, information-boundary and end-to-end checks on generated geography only."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from src.models.data import STATES, exposure, rows, synthetic
from src.models.evaluate import inspect, run, transform
from src.models.fit import MODELS, SEEDS, Network, Training, train


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root/'data'
        synthetic(self.data)

    def test_ties_and_self(self):
        d = np.array([[0., 2., 5., 5., 10., 0.]])
        poi = np.array([99., 4., 6., 7., 3., 1.])
        c, q = exposure(d.copy(), np.array([0]), poi)
        np.testing.assert_allclose(np.expm1(c), [[4, 18]])  # excludes self and 10 km
        np.testing.assert_allclose(np.exp(q[0, 1, 1:]), [2, 3, 3, 5, 1], atol=1e-6)
        np.testing.assert_allclose(np.expm1(q[0, 2, 1:])*poi.mean(), [1, 5, 5, 18, 0], atol=1e-6)
        d[0, 0] = np.inf
        np.testing.assert_allclose(q[0, :, 1:].T, transform(d, poi)[0, 1:], atol=1e-6)

    def test_sparse_loss_and_gradient(self):
        a = Training(self.data, 'TX')
        a.prepare()
        batch = np.arange(7)
        torch.manual_seed(42)
        net = Network('SO')
        # Compare the sparse final mixture against the full dense distribution.
        s, g = net(a, batch)
        dense_logp = (s.log_softmax(2)+g.log_softmax(1)[:, :, None]).logsumexp(1)
        dense = -(dense_logp*a.target[batch]).sum()
        sparse = net.loss(a, batch)
        torch.testing.assert_close(dense, sparse)
        left = torch.autograd.grad(dense, net.parameters())
        right = torch.autograd.grad(sparse, net.parameters())
        for x, y in zip(left, right):
            torch.testing.assert_close(x, y, atol=3e-5, rtol=2e-5)

    def test_all_models_and_label_isolation(self):
        weights = self.root/'weights'
        # Hide both held-out sets, including their totals, during training.
        holdout = [f for f in self.data.iterdir() if f.name.startswith(('val', 'test'))]
        for f in holdout:
            f.rename(self.root/f.name)
        with redirect_stdout(StringIO()):
            train(self.data, weights, STATES, MODELS, SEEDS)
        self.assertEqual(len(list(weights.glob('*.npz'))), 66)
        for f in holdout:
            if 'origins' in f.name:
                (self.root/f.name).rename(f)
        (self.data/'train.csv').rename(self.root/'train.csv')
        pred = self.root/'predict'
        run(self.data, pred, STATES, MODELS, SEEDS, weights, 'test', False)
        self.assertFalse((pred/'rows.csv').exists())
        (self.root/'test.csv').rename(self.data/'test.csv')
        out = self.root/'evaluated'
        run(self.data, out, STATES, MODELS, SEEDS, weights, 'test', True)
        self.assertEqual(len(list(rows(out/'means.csv'))), 8)
        self.assertEqual(len(list(rows(out/'rows.csv'))), 33*22)
        for path in (out/'predictions').glob('*.npy'):
            self.assertEqual(path.read_bytes(), (pred/'predictions'/path.name).read_bytes())
            p = np.load(path, allow_pickle=False)
            self.assertEqual(p.shape, (12, 48))
            inspect(p, np.arange(36, 48), np.ones(12))
        a = np.load(out/'predictions'/'TX_SO3_42.npy', allow_pickle=False)
        b = np.load(out/'predictions'/'TX_Score_42.npy', allow_pickle=False)
        self.assertFalse(np.allclose(a, b))
        with (weights/'TX_SO_42.npz').open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            run(self.data, self.root/'tampered', ['TX'], ['SO'], [42], weights, 'test', False)


if __name__ == '__main__':
    unittest.main()
