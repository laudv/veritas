"""Multiclass queries against a brute force: the margin query of
MULTI_MAX_MAX_OUTPUT_DIFF, and the queries that decompose into one search
per other class (veritas.contrast_searches)."""

import unittest

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import veritas
from veritas import Config, HeuristicType, StopReason

NUM_CLASSES = 4
SEEDS = range(10)


def model(seed):
    """A small random 4-class RF on 2 features."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (300, 2))
    y = rng.integers(0, NUM_CLASSES, 300)
    rf = RandomForestClassifier(n_estimators=6, max_depth=3,
                                random_state=seed).fit(X, y)
    return veritas.get_addtree(rf, silent=True)


def brute_force(at):
    """The per-class outputs at the midpoints of the threshold grid (plus a
    point beyond each end), one row per point."""
    splits = at.get_splits()
    grids = []
    for f in range(2):
        t = sorted(splits.get(f, []))
        grids.append([t[0] - 1] + [(a + b) / 2 for a, b in zip(t, t[1:])]
                     + [t[-1] + 1] if t else [0.5])
    points = np.array(np.meshgrid(*grids)).reshape(2, -1).T
    return at.eval(points)


def run(search):
    """Run to optimality; return the optimum (None if not optimal)."""
    while not search.is_optimal():
        if search.steps(100) == StopReason.NO_MORE_OPEN:
            break
    return search.get_solution(0).output if search.is_optimal() else None


def run_contrast(at, heuristic):
    """The optimum of each contrast search, by other class."""
    searches = veritas.contrast_searches(Config(heuristic), at)
    return {c: run(s) for c, s in searches.items()}


class TestMulticlass(unittest.TestCase):
    def test_margin(self):
        """MULTI_MAX_MAX: max_x f_0(x) - max_{c >= 1} f_c(x)."""
        for seed in SEEDS:
            with self.subTest(seed=seed):
                at = model(seed)
                ys = brute_force(at)
                expected = (ys[:, 0] - ys[:, 1:].max(axis=1)).max()
                search = Config(HeuristicType.MULTI_MAX_MAX_OUTPUT_DIFF).get_search(at)
                self.assertAlmostEqual(run(search), expected)

    def test_contrast_max_min(self):
        """max_x f_0(x) - min_{c >= 1} f_c(x): the largest optimum of the
        maximizing contrast searches."""
        for seed in SEEDS:
            with self.subTest(seed=seed):
                at = model(seed)
                ys = brute_force(at)
                expected = (ys[:, 0] - ys[:, 1:].min(axis=1)).max()
                opts = run_contrast(at, HeuristicType.MAX_INCREMENTAL_OUTPUT)
                self.assertEqual(sorted(opts), [1, 2, 3])
                self.assertAlmostEqual(max(opts.values()), expected)

    def test_contrast_min_max(self):
        """min_x f_0(x) - max_{c >= 1} f_c(x): the smallest optimum of the
        minimizing contrast searches."""
        for seed in SEEDS:
            with self.subTest(seed=seed):
                at = model(seed)
                ys = brute_force(at)
                expected = (ys[:, 0] - ys[:, 1:].max(axis=1)).min()
                opts = run_contrast(at, HeuristicType.MIN_INCREMENTAL_OUTPUT)
                self.assertEqual(sorted(opts), [1, 2, 3])
                self.assertAlmostEqual(min(opts.values()), expected)

    def test_contrast_searches_invalid(self):
        """A single-class ensemble, or a class out of range."""
        at = model(0)
        config = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        with self.assertRaises(ValueError):
            veritas.contrast_searches(config, at.make_singleclass(0))
        with self.assertRaises(ValueError):
            veritas.contrast_searches(config, at, cls=NUM_CLASSES)


if __name__ == "__main__":
    unittest.main()
