"""Offline checks. No public datasets, network sockets or trained weights needed."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.distributed.benchmark import make_reference, order, task, verify, ARMS
from src.distributed.inference import (
    RECORD, SHAPES, STATES, assign, load, scorer, sha, spatial, validate,
)


def example():
    rng = np.random.default_rng(99)
    a = {k: rng.normal(size=shape)/10 for k, shape in SHAPES.items()}
    a.update(x=rng.normal(size=(6, 3)), ids=np.arange(6),
             xy=np.array([[0., 0.], [0., .01], [0., .05], [0., -.05], [0., .2], [0., .0002]]),
             poi=np.array([10., 4., 7., 9., 11., 2.]), center=np.zeros(2), scale=np.ones(2),
             val=np.array([[0, 0], [1, 30], [3, 100], [4, 60]], dtype=np.int64),
             weights_sha=np.array("synthetic"))
    return a


class DistributedTest(unittest.TestCase):
    def test_ties_and_mask(self):
        a = example()
        i = np.array([0, 1])
        c, q = spatial(a, i, "reuse")
        # 自身 10 个设施不计入。索引 2、3 等距，两者都只看到索引 1 和 5。
        np.testing.assert_allclose(c[0].numpy(), np.log1p([4, 22]))
        np.testing.assert_allclose(q[0, [2, 3], 1].numpy(), np.log([3, 3]))
        np.testing.assert_allclose(q[0, [2, 3], 2].numpy(), np.log1p([6/a["poi"].mean()]*2))
        self.assertAlmostEqual(q[0, 5, 0].item(), np.log(.1/10))
        ref = scorer(a, "ref")(i, *spatial(a, i, "ref"))
        for mode in ("direct", "reuse"):
            p = scorer(a, mode)(i, *spatial(a, i, mode))
            np.testing.assert_allclose(p, ref, rtol=0, atol=1e-13)
            np.testing.assert_array_equal(p[np.arange(2), i], 0.)
            np.testing.assert_allclose(p.sum(1), np.ones(2), rtol=0, atol=1e-13)

    def test_partition_and_schedule(self):
        self.assertEqual(RECORD.itemsize, 20)
        for n in (2, 3, 32, 433, 5253):
            for f in (.2, .5, .6, .98):
                x, y = (assign(n, f, rank) for rank in (0, 1))
                np.testing.assert_array_equal(np.sort(np.r_[x, y]), np.arange(n))
                if f == .5:
                    np.testing.assert_array_equal(x, np.arange(0, n, 2))
        for rep in range(8):
            self.assertCountEqual(order(ARMS, rep), ARMS)
        self.assertEqual(order(ARMS, 7), ARMS[::-1])

    def test_shards_and_tampering(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle = root/"oracle"
            oracle.mkdir()
            path = root/"job.npz"
            np.savez(path, **{s+k: v for s in STATES for k, v in example().items()})
            digest = sha(path.read_bytes())
            job = load(path, digest)
            validate(job)
            make_reference(job, "all", oracle)
            shards = [task(rank, path, digest, "all", "reuse", True,
                           dict.fromkeys(STATES, .5), oracle, root) for rank in (0, 1)]
            self.assertEqual(sum(s["keys"] for s in shards), 60)
            file = root/"NY0"
            records = np.fromfile(file, dtype=RECORD)
            self.assertEqual(records["y"][:5].sum(), 0.)
            for key in ("j", "y"):
                corrupted = records.copy()
                corrupted[key][0] += 1
                corrupted.tofile(file)
                with self.assertRaises((ValueError, ArithmeticError)):
                    verify(file, oracle/"NY", np.array([0, 2]), job["NY"]["val"], 6)
            with self.assertRaises(ValueError):
                load(path, "wrong-digest")


if __name__ == "__main__":
    unittest.main()
