"""Tests for derived features: Config.get_search(at, prune_box,
derived_features). Feature `d.feat_id` of every input is `d.at.eval(x)`, and
the search optimizes the main ensemble on the inputs extended with the
derived features.

The ground truth is a brute force over the cells of the input space: the
whole pipeline is constant between consecutive split thresholds on the input
features, so one point per cell covers every output."""

import itertools
import unittest

import numpy as np
import veritas
from veritas import Config, DerivedFeature, HeuristicType, Interval, StopReason

try:
    import xgboost as xgb
except ModuleNotFoundError:
    xgb = None

ALL_HEURISTICS = [
    (HeuristicType.MAX_OUTPUT, False),
    (HeuristicType.MIN_OUTPUT, False),
    (HeuristicType.MAX_INCREMENTAL_OUTPUT, False),
    (HeuristicType.MIN_INCREMENTAL_OUTPUT, False),
    (HeuristicType.MAX_INCREMENTAL_OUTPUT, True),
    (HeuristicType.MIN_INCREMENTAL_OUTPUT, True),
]


def is_max(h):
    return "MAX" in str(h)


def train_xgb(cls, X, y, n_estimators, max_depth, seed):
    m = cls(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.3, random_state=seed, tree_method="hist")
    m.fit(X, y)
    return veritas.get_addtree(m, silent=True)


def cell_points(ats, num_inputs, box):
    """One point per cell of the split thresholds of `ats` on the input
    features, restricted to `box` ({feat_id: (lo, hi)}, lo inclusive)."""
    axes = []
    for f in range(num_inputs):
        ts = sorted(set().union(*(at.get_splits().get(f, []) for at in ats)))
        bounds = [-np.inf] + ts + [np.inf]
        lo, hi = box.get(f, (-np.inf, np.inf))
        pts = []
        for a, b in zip(bounds, bounds[1:]):
            a, b = max(a, lo), min(b, hi)
            if a < b:
                pts.append(a if np.isfinite(a) else (b - 1.0 if np.isfinite(b) else 0.0))
        axes.append(pts)
    return np.array(list(itertools.product(*axes)))


def pipeline(main, derived, X_inputs):
    """Main ensemble output and full feature matrix; `derived` is a list of
    (AddTree, feat_id) in topological order."""
    num_cols = max([X_inputs.shape[1]] + [f + 1 for _, f in derived])
    X = np.zeros((X_inputs.shape[0], num_cols))
    X[:, : X_inputs.shape[1]] = X_inputs
    for at, f in derived:
        X[:, f] = at.eval(X[:, : at.get_maximum_feat_id() + 1]).ravel()
    return main.eval(X[:, : main.get_maximum_feat_id() + 1]).ravel(), X


def brute_force(main, derived, num_inputs, box):
    """(max, min) of the pipeline over the inputs in `box`. A constraint on
    a derived feature in `box` filters the inputs."""
    X_inputs = cell_points([main] + [at for at, _ in derived], num_inputs, box)
    out, X = pipeline(main, derived, X_inputs)
    keep = np.ones(len(out), dtype=bool)
    for _, f in derived:
        if f in box:
            keep &= (X[:, f] >= box[f][0]) & (X[:, f] < box[f][1])
    return out[keep].max(), out[keep].min()


def prune_box(box, num_features):
    return [Interval(*box[f]) if f in box else Interval() for f in range(num_features)]


def run_search(main, derived, h, box=None, num_features=0, partial=False, **conf):
    c = Config(h)
    c.focal_eps = 1.0  # best-first: the first solution is the optimum
    c.partial_expansion = partial
    for k, v in conf.items():
        setattr(c, k, v)
    pb = prune_box(box or {}, num_features)
    s = c.get_search(main, pb, [DerivedFeature(at, f) for at, f in derived])
    r = s.steps(100_000)
    while r == StopReason.NONE:
        r = s.steps(100_000)
    return s, r


def solution_point(sol, num_inputs):
    """A point in the input part of a solution box."""
    box = sol.box()
    x = np.zeros(num_inputs)
    for f in range(num_inputs):
        ival = box.get(f, Interval())
        if np.isfinite(ival.lo):
            x[f] = ival.lo
        elif np.isfinite(ival.hi):
            x[f] = ival.hi - 1.0
    return x


@unittest.skipIf(xgb is None, "xgboost not installed")
class TestDerivedFeaturesBMI(unittest.TestCase):
    """A diabetes risk model that uses a derived feature, BMI =
    weight / height^2. BMI is not a tree ensemble, so the pipeline
    replaces it by an ensemble trained to approximate it from height and
    weight, which makes the whole pipeline verifiable.

    Without the BMI ensemble, the search treats BMI as a free input and
    answers with people whose BMI does not match their height and weight."""

    AGE, HEIGHT, WEIGHT, BMI = 0, 1, 2, 3

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        n = 5000
        age = rng.uniform(20, 80, n)
        height = rng.normal(172, 10, n).clip(145, 205)  # cm
        bmi = rng.lognormal(np.log(26), 0.18, n).clip(15, 50)
        weight = bmi * (height / 100) ** 2  # kg
        X = np.column_stack([age, height, weight])
        X = X.astype(np.float32).astype(np.float64)  # XGBoost uses float32
        bmi = X[:, 2] / (X[:, 1] / 100) ** 2

        cls.E = train_xgb(xgb.XGBRegressor, X, bmi, 30, 4, 0)
        bmi_hat = cls.E.eval(X).ravel()
        logit = -7 + 0.22 * (bmi - 18) + 0.05 * (age - 20)
        y = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
        cls.M = train_xgb(xgb.XGBClassifier, np.column_stack([X, bmi_hat]), y, 40, 3, 0)
        cls.derived = [(cls.E, cls.BMI)]

    def check_query(self, box):
        true_max, _ = brute_force(self.M, self.derived, 3, box)
        for h in (HeuristicType.MAX_OUTPUT, HeuristicType.MAX_INCREMENTAL_OUTPUT):
            s, r = run_search(self.M, self.derived, h, box, 4)
            self.assertEqual(r, StopReason.OPTIMAL)
            sol = s.get_solution(0)
            self.assertAlmostEqual(sol.output, true_max, places=9)

            # The solution box is realizable: any input in it has its BMI
            # in the box, and the pipeline's output is the solution's.
            x = solution_point(sol, 3)
            out, X = pipeline(self.M, self.derived, x[None, :])
            self.assertAlmostEqual(out[0], sol.output, places=9)
            ival = sol.box()[self.BMI]
            self.assertTrue(ival.lo <= X[0, self.BMI] < ival.hi)

            # Without the BMI ensemble, the search answers with a BMI that
            # the person in the box cannot have.
            s_naive, _ = run_search(self.M, [], h, box, 4)
            sol_naive = s_naive.get_solution(0)
            self.assertGreater(sol_naive.output, true_max)
            _, X = pipeline(self.M, self.derived, solution_point(sol_naive, 3)[None, :])
            ival = sol_naive.box()[self.BMI]
            self.assertFalse(ival.lo <= X[0, self.BMI] < ival.hi)
        return true_max

    def test_inputs_bounded(self):
        """Highest risk of a 30-40 year old, 170-190 cm tall, under 75 kg."""
        self.check_query({self.AGE: (30, 40), self.HEIGHT: (170, 190), self.WEIGHT: (-np.inf, 75)})

    def test_derived_feature_bounded(self):
        """Highest risk of someone under 40 with a normal BMI (< 25)."""
        self.check_query({self.AGE: (-np.inf, 40), self.BMI: (-np.inf, 25)})

    def test_no_counterexample(self):
        """Verify that nobody under 40 with a normal BMI gets a predicted
        risk above 10%: no state at least that good is kept, so the search
        ends without solutions. Without the BMI ensemble, it reports a false
        counterexample."""
        box = {self.AGE: (-np.inf, 40), self.BMI: (-np.inf, 25)}
        threshold = np.log(0.1 / 0.9)  # p = 10%
        true_max, _ = brute_force(self.M, self.derived, 3, box)
        self.assertLess(true_max, threshold)
        for h in (HeuristicType.MAX_OUTPUT, HeuristicType.MAX_INCREMENTAL_OUTPUT):
            s, r = run_search(self.M, self.derived, h, box, 4, ignore_state_when_worse_than=threshold)
            self.assertEqual(r, StopReason.NO_MORE_OPEN)
            self.assertEqual(s.num_solutions(), 0)
            s, r = run_search(self.M, [], h, box, 4, ignore_state_when_worse_than=threshold)
            self.assertGreater(s.num_solutions(), 0)


@unittest.skipIf(xgb is None, "xgboost not installed")
class TestDerivedFeaturesRandom(unittest.TestCase):
    """Random models against the brute force, for every heuristic. E1 reads
    the inputs 0 and 1; in the chain case, E2 reads input 2 and e1."""

    NUM_INPUTS = 3
    E1, E2 = 3, 4

    def models(self, seed, chain):
        rng = np.random.default_rng(seed)
        n = 400
        X = rng.uniform(0, 1, size=(n, self.NUM_INPUTS)).astype(np.float32).astype(np.float64)
        E1 = train_xgb(xgb.XGBRegressor, X[:, :2], X[:, 0] / (0.2 + X[:, 1]), 6, 3, seed)
        derived = [(E1, self.E1)]
        _, Xall = pipeline(E1, derived, X)  # main is a placeholder here
        if chain:
            Xpad = np.zeros((n, self.E1 + 1))
            Xpad[:, 2:] = Xall[:, 2 : self.E1 + 1]
            E2 = train_xgb(xgb.XGBRegressor, Xpad, Xpad[:, 2] * Xpad[:, 3], 6, 3, seed + 1)
            derived.append((E2, self.E2))
        _, Xall = pipeline(E1, derived, X)
        y = np.sin(3 * Xall[:, self.E1]) - Xall[:, 2] + rng.normal(0, 0.1, n)
        if chain:
            y += Xall[:, self.E2]
        M = train_xgb(xgb.XGBRegressor, Xall, y, 10, 3, seed + 2)
        return M, derived

    def test_brute_force(self):
        for seed in range(8):
            for chain in (False, True):
                M, derived = self.models(seed, chain)
                true_max, true_min = brute_force(M, derived, self.NUM_INPUTS, {})
                steps = {}
                for h, partial in ALL_HEURISTICS:
                    with self.subTest(seed=seed, chain=chain, h=h, partial=partial):
                        s, r = run_search(M, derived, h, partial=partial)
                        self.assertEqual(r, StopReason.OPTIMAL)
                        expected = true_max if is_max(h) else true_min
                        self.assertAlmostEqual(s.get_solution(0).output, expected, places=9)
                        steps[(h, partial)] = s.stats.num_steps
                # Basic and Incremental expand the same states.
                self.assertEqual(
                    steps[(HeuristicType.MAX_OUTPUT, False)], steps[(HeuristicType.MAX_INCREMENTAL_OUTPUT, False)]
                )
                self.assertEqual(
                    steps[(HeuristicType.MIN_OUTPUT, False)], steps[(HeuristicType.MIN_INCREMENTAL_OUTPUT, False)]
                )

    def test_lockstep(self):
        """Basic and Incremental compute the same bounds, so with derived
        features too they must expand the same states: compare them after
        every step, with best-first and focal search, with and without an
        ignore threshold (Incremental's early cutoff). The chain case splits
        on derived-feature trees whose root paths constrain a feature twice.
        States whose bounds tie may be popped in a different order (see
        check_lockstep and compare_lockstep in test_search.cpp).

        A child that Incremental cuts off is never propagated, so it is
        counted as ignored where Basic may count it as derived-infeasible:
        only the sum of the two counts must match."""
        num_cut_off = 0
        for seed in range(4):
            for chain in (False, True):
                M, derived = self.models(seed, chain)
                true_max, true_min = brute_force(M, derived, self.NUM_INPUTS, {})
                for d in ("max", "min"):
                    hb, hp = (
                        (HeuristicType.MAX_OUTPUT, HeuristicType.MAX_INCREMENTAL_OUTPUT)
                        if d == "max"
                        else (HeuristicType.MIN_OUTPUT, HeuristicType.MIN_INCREMENTAL_OUTPUT)
                    )
                    opt = true_max if d == "max" else true_min
                    for eps in (1.0, 0.8):
                        for frac in (None, 0.5):
                            with self.subTest(seed=seed, chain=chain, d=d, eps=eps, frac=frac):
                                num_cut_off += self.check_lockstep(M, derived, hb, hp, eps, frac, opt)
        self.assertGreater(num_cut_off, 0)

    @staticmethod
    def lockstep_search(M, derived, h, eps, threshold):
        c = Config(h)
        c.focal_eps = eps
        c.stop_when_optimal = False
        c.stop_when_num_solutions_exceeds = 50
        if threshold is not None:
            c.ignore_state_when_worse_than = threshold
        return c.get_search(M, [], [DerivedFeature(at, f) for at, f in derived])

    def check_lockstep(self, M, derived, hb, hp, eps, frac, opt):
        threshold = None
        if frac is not None:
            root = self.lockstep_search(M, derived, hb, eps, None).current_bounds().top_of_open
            threshold = opt - frac * (root - opt)
        sb = self.lockstep_search(M, derived, hb, eps, threshold)
        sp = self.lockstep_search(M, derived, hp, eps, threshold)
        # Incremental sums gscore in a different order; atleast is -inf or inf
        # before the first solution.
        close = lambda a, b: a == b or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
        # The bound of the state popped next must match after every step;
        # the counts only when neither search is inside a tie group (the
        # next state's bound differs from the popped one's): Incremental's
        # bounds differ from Basic's in the last bits, so it may pop tied
        # states in another order. A search that stops inside a tie group
        # waits for the other one.
        NONE = StopReason.NONE
        rb = rp = NONE
        step = 0
        while (rb == NONE or rp == NONE) and step < 5000:
            b0, p0 = sb.current_bounds(), sp.current_bounds()
            both_running = rb == NONE and rp == NONE
            if rb == NONE:
                rb = sb.step()
            if rp == NONE:
                rp = sp.step()
            step += 1
            bb, bp = sb.current_bounds(), sp.current_bounds()
            tb, tp = sb.stats, sp.stats
            state = (
                f"step {step}: {rb} vs {rp}, top {bb.top_of_open} vs "
                f"{bp.top_of_open}, sols {sb.num_solutions()} vs {sp.num_solutions()}"
            )
            if both_running:
                self.assertTrue(close(b0.top_of_open, p0.top_of_open), state)
            in_tie = (rb == NONE and close(bb.top_of_open, b0.top_of_open)) or (
                rp == NONE and close(bp.top_of_open, p0.top_of_open)
            )
            if not in_tie:
                self.assertEqual(rb, rp, state)
                self.assertTrue(close(bb.atleast, bp.atleast), state)
                self.assertEqual(sb.num_solutions(), sp.num_solutions(), state)
                self.assertEqual(tb.num_heuristic_rejects, tp.num_heuristic_rejects, state)
                self.assertEqual(
                    tb.num_states_ignored + tb.num_derived_infeasible, tp.num_states_ignored + tp.num_derived_infeasible, state
                )
            self.assertEqual(tb.num_states_cut_off, 0)
        self.assertEqual(rb, rp)
        self.assertEqual(sb.num_solutions(), sp.num_solutions())
        self.assertGreater(sb.num_solutions(), 0)
        for i in range(sb.num_solutions()):
            self.assertTrue(close(sb.get_solution(i).output, sp.get_solution(i).output))
        return sp.stats.num_states_cut_off

    def test_prune_box(self):
        """A prune box on an input and on both derived features."""
        M, derived = self.models(3, True)
        _, X = pipeline(M, derived, cell_points([M] + [at for at, _ in derived], self.NUM_INPUTS, {}))
        box = {
            0: (0.2, 0.7),
            self.E1: tuple(np.quantile(X[:, self.E1], [0.2, 0.6])),
            self.E2: (-np.inf, np.quantile(X[:, self.E2], 0.5)),
        }
        true_max, true_min = brute_force(M, derived, self.NUM_INPUTS, box)
        for h, partial in ALL_HEURISTICS:
            with self.subTest(h=h, partial=partial):
                s, _ = run_search(M, derived, h, box, self.E2 + 1, partial=partial)
                expected = true_max if is_max(h) else true_min
                self.assertAlmostEqual(s.get_solution(0).output, expected, places=9)


class TestDerivedFeaturesSmall(unittest.TestCase):
    """Hand-built ensembles. Input 0 is x; feature 1 is e = E(x)."""

    @staticmethod
    def stump(feat_id, split, left, right, base=0.0):
        at = veritas.AddTree(1, veritas.AddTreeType.REGR)
        at.set_base_score(0, base)
        t = at.add_tree()
        t.split(t.root(), feat_id, split)
        t.set_leaf_value(t.left(t.root()), 0, left)
        t.set_leaf_value(t.right(t.root()), 0, right)
        return at

    def test_realizability(self):
        # E(x) = 1 if x < 5 else 3. M rewards e >= 2 and x < 5, which no
        # input satisfies: the optimum is max(M(x < 5, e = 1), M(x >= 5, e = 3)).
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(1, 2.0, 0.0, 10.0)
        t = M.add_tree()
        t.split(t.root(), 0, 5.0)
        t.set_leaf_value(t.left(t.root()), 0, 100.0)
        t.set_leaf_value(t.right(t.root()), 0, 0.0)
        for h in (HeuristicType.MAX_OUTPUT, HeuristicType.MAX_INCREMENTAL_OUTPUT):
            s, _ = run_search(M, [(E, 1)], h)
            self.assertEqual(s.get_solution(0).output, 100.0)  # x < 5, e = 1
            s, _ = run_search(M, [], h)
            self.assertEqual(s.get_solution(0).output, 110.0)  # e free

    def test_closest_example(self):
        """get_closest_example skips the derived feature in a solution box
        and returns an input with the solution's output."""
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(1, 2.0, 0.0, 10.0)
        s, _ = run_search(M, [(E, 1)], HeuristicType.MAX_OUTPUT)
        sol = s.get_solution(0)
        self.assertIn(1, sol.box())
        x = veritas.get_closest_example(sol, np.array([0.0]), 1e-5)
        self.assertEqual(x.shape, (1,))
        e = E.eval(x.reshape(1, -1))[0, 0]
        self.assertEqual(M.eval(np.array([[x[0], e]]))[0, 0], sol.output)

    def test_infeasible_prune_box(self):
        """E's outputs lie in [1, 3]: a prune box with e >= 4 is empty."""
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(1, 4.0, 0.0, 10.0)
        for h in (HeuristicType.MAX_OUTPUT, HeuristicType.MAX_INCREMENTAL_OUTPUT):
            s, r = run_search(M, [(E, 1)], h, {1: (4.0, np.inf)}, 2)
            self.assertEqual(r, StopReason.NO_MORE_OPEN)
            self.assertEqual(s.num_solutions(), 0)
            self.assertEqual(s.stats.num_derived_infeasible, 1)

    def test_unread_feature(self):
        """A derived feature whose feature nothing reads changes nothing."""
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(0, 2.0, 0.0, 10.0)
        s0, _ = run_search(M, [], HeuristicType.MAX_INCREMENTAL_OUTPUT)
        s1, _ = run_search(M, [(E, 7)], HeuristicType.MAX_INCREMENTAL_OUTPUT)
        self.assertEqual(s0.get_solution(0).output, s1.get_solution(0).output)
        self.assertEqual(s0.stats.num_steps, s1.stats.num_steps)

    def test_unconstrained_derived_feature(self):
        """The search accepts an unconstrained prune box interval for a
        derived feature that no tree splits on, also as the last entry of
        the prune box, e.g. a derived feature whose constraint is switched
        off: the same search as without the entry."""
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(0, 2.0, 0.0, 10.0)
        config = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        s0 = config.get_search(M, [Interval()], [DerivedFeature(E, 1)])
        s1 = config.get_search(M, [Interval(), Interval()], [DerivedFeature(E, 1)])
        s0.steps(100)
        s1.steps(100)
        self.assertEqual(s1.get_solution(0).output, s0.get_solution(0).output)
        self.assertEqual(s1.get_solution(0).box(), s0.get_solution(0).box())
        self.assertEqual(s1.stats.num_steps, s0.stats.num_steps)

    def test_invalid(self):
        E = self.stump(0, 5.0, 1.0, 3.0)
        M = self.stump(1, 2.0, 0.0, 10.0)
        config = Config(HeuristicType.MAX_OUTPUT)
        cyclic = self.stump(1, 2.0, 0.0, 1.0)  # e = E(e)
        with self.assertRaisesRegex(RuntimeError, "depends on itself"):
            config.get_search(M, [], [DerivedFeature(cyclic, 1)])
        with self.assertRaisesRegex(RuntimeError, "two derived features define"):
            config.get_search(M, [], [DerivedFeature(E, 1), DerivedFeature(E, 1)])
        multi = veritas.AddTree(2, veritas.AddTreeType.REGR)
        multi.add_tree()
        with self.assertRaisesRegex(RuntimeError, "one leaf value"):
            config.get_search(M, [], [DerivedFeature(multi, 1)])


if __name__ == "__main__":
    unittest.main()
