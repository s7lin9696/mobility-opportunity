"""SO-3 expert matching is determined before the test origin list is read."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from src.models.data import STATES, rows, synthetic
from src.models.experts import alignment, run
from src.models.fit import SEEDS, train


class ExpertTests(unittest.TestCase):
    def test_matching_permuted_heads(self):
        base = np.zeros((2, 3, 7))
        base[:, :, :3] = np.eye(3)
        base[:, :, 6] = [1., 2., 3.]
        raw = {42: base[:, [2, 0, 1]], 314: base, 2718: base[:, [1, 2, 0]]}
        ref, order = alignment(dict(raw=raw, mass=np.array([1, 2])))
        self.assertEqual(ref, 42)  # all costs tied after matching
        for seed in SEEDS:
            np.testing.assert_array_equal(raw[seed][:, order[seed]], base)

    def test_no_route_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, weights = root/'data', root/'weights'
            synthetic(data)
            for split in ('val', 'test'):
                (data/f'{split}.csv').rename(root/f'{split}.csv')
            with redirect_stdout(StringIO()):
                train(data, weights, STATES, ['SO'], SEEDS)
            (data/'train.csv').rename(root/'train.csv')
            (data/'test_origins.csv').rename(root/'test_origins.csv')
            run(data, weights, 'val', root/'validation')
            (root/'test_origins.csv').rename(data/'test_origins.csv')
            run(data, weights, 'test', root/'holdout')
            self.assertEqual((root/'validation/alignment.csv').read_bytes(),
                             (root/'holdout/alignment.csv').read_bytes())
            result = [r for r in rows(root/'holdout/bands.csv')
                      if r['state'] == 'ALL' and r['group'] == 'all']
            self.assertEqual(len(result), 12)
            self.assertTrue(all(int(r['n']) == 33 and int(r['usable']) == 5000 for r in result))
            gates = sum(float(r['mean']) for r in result if r['metric'] == 'gate')
            self.assertAlmostEqual(gates, 1.)
            for slot in '123':
                bands = sum(float(r['mean']) for r in result
                            if r['slot'] == slot and r['metric'].startswith('p_'))
                self.assertAlmostEqual(bands, 1.)


if __name__ == '__main__':
    unittest.main()
