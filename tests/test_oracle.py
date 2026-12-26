import json
import unittest
from importlib.util import find_spec

if find_spec("numpy") is not None:
    import numpy as np

    from prefillscope.oracle import TinyDecoder, _rotate, verify


@unittest.skipUnless(find_spec("numpy"), "optional NumPy dependency is missing")
class OracleTests(unittest.TestCase):
    def test_verify_and_control(self):
        result = verify()
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["max_abs_error"], result["tolerance"])
        self.assertGreater(result["negative_control_error"], 1e-4)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_future_tokens_cannot_change_earlier_logits(self):
        model = TinyDecoder()
        a, _ = model.forward([2, 5, 6, 7, 10])
        b, _ = model.forward([2, 5, 6, 15, 1])
        np.testing.assert_allclose(a[:3], b[:3], atol=1e-10, rtol=0)
        self.assertGreater(np.max(np.abs(a[3:] - b[3:])), 1e-4)

    def test_branches_share_a_readonly_prefix(self):
        model = TinyDecoder()
        prefix = [11, 7, 4, 10]
        _, root = model.forward(prefix)
        with self.assertRaises(ValueError):
            root[0].keys[0, 0, 0] = 0
        for suffix in ([1], [1, 8, 3], [7, 6]):
            expected, _ = model.forward(prefix + suffix)
            actual, branch = model.forward(suffix, root)
            np.testing.assert_allclose(actual, expected[len(prefix):], atol=1e-10, rtol=0)
            for old, new in zip(root, branch):
                self.assertEqual(old.keys.shape[1], len(prefix))
                self.assertEqual(new.keys.shape[1], len(prefix + suffix))
                np.testing.assert_array_equal(old.keys, new.keys[:, :len(prefix)])
                np.testing.assert_array_equal(old.values, new.values[:, :len(prefix)])

    def test_mixed_prefill_and_decode_partitions(self):
        for seed in range(3):
            model = TinyDecoder(seed)
            ids = np.random.default_rng(seed).integers(model.vocab, size=31)
            expected, full = model.forward(ids)
            cache = ()
            logits = []
            for chunk in np.split(ids, [1, 7, 8, 12, 22, 30]):
                batch, cache = model.forward(chunk, cache)
                logits.append(batch)
            np.testing.assert_allclose(np.vstack(logits), expected, rtol=0, atol=1e-10)
            for actual, target in zip(cache, full):
                np.testing.assert_allclose(actual.keys, target.keys, rtol=0, atol=1e-10)
                np.testing.assert_allclose(actual.values, target.values, rtol=0, atol=1e-10)

    def test_rope_position_offset(self):
        x = np.zeros((1, 1, 8))
        x[0, 0, 0] = 1
        np.testing.assert_array_equal(_rotate(x, 0), x)
        np.testing.assert_allclose(_rotate(x, 5)[0, 0, :2], [np.cos(5), np.sin(5)])

    def test_invalid_inputs(self):
        model = TinyDecoder()
        for bad in ([], [-1], [model.vocab], [1.0], [[1]], [True]):
            with self.assertRaises(ValueError):
                model.forward(bad)
        _, one = model.forward([1])
        _, two = model.forward([1, 2])
        for bad in (one[:1], (one[0], two[1])):
            with self.assertRaises(ValueError):
                model.forward([5], bad)
