"""Use cases for derived features in which a second model, or a rule, reads
or constrains the output of another model. Each test is an example query,
checked against a brute force.

The models are hand-built and small, for an applicant with two input
features, age (feature 0) and income (feature 1):

- M, a risk score (higher is riskier): 1 to 7;
- P, an approval policy with a threshold that depends on the age group: it
  approves (P = 1) if age < 20 and risk < 5, or if age >= 20 and risk < 6;
- E, a stage-2 price model that reads age and the risk score;
- G, an expected-profit model on age and income.

A derived feature `DerivedFeature(at, f)` makes feature f equal to
`at.eval(x)`. The main ensemble may split on it, other derived features may
read it, and the prune box may constrain it (which filters the inputs).

TestUsesToday: queries that work with today's API. A query that constrains
the objective M itself, or that lets another model read M's output while M
is the objective, adds M a second time, as a derived feature (the "copy of
M"). That is correct, but the search does not use the copy's interval to
bound M's score: the open score of a state stays M's g + h, even where the
copy's interval guarantees a lower value. test_today_bound_ignores_constraint
records this.

TestUsesNotYetSupported: queries that need features that do not exist yet.
These tests are skipped; each documents the intended API and the expected
result, so that it can be enabled when the feature lands:

- `objective_feat_id=k`: the main ensemble also defines feature k, without
  a copy. The engine can then cap the open score by k's interval in the
  state's box: `min(g + h, the upper end of k's interval)` when maximizing.
  The cap applies from the root when the prune box constrains k directly
  (M < c). A cap that comes from another model's splits on k (the policy P)
  only applies once the search expands P's trees, which today happens only
  after all of M's trees are resolved, when the cap no longer helps; it
  would need P's trees expanded earlier, or a backward propagation from
  P = 1 to k's interval (see TODO.md, derived features).
- A clipped objective, `min(M(x), cap(age))`: an objective that is an
  expression over M and other features. A derived feature cannot express it:
  a tree that reads k outputs a constant per cell of k's thresholds, not k.
- `contrast_searches(..., derived_features=[...])`.
"""

import unittest

import numpy as np
from veritas import AddTree, AddTreeType, Config, DerivedFeature, HeuristicType, Interval

from tests.test_derived_features import brute_force, run_search

AGE, INCOME = 0, 1  # input features
RISK, APPROVED = 2, 3  # derived features: RISK = M(x), APPROVED = P(age, RISK)

MAX_HEURISTICS = [
    (HeuristicType.MAX_OUTPUT, False),
    (HeuristicType.MAX_INCREMENTAL_OUTPUT, False),
    (HeuristicType.MAX_INCREMENTAL_OUTPUT, True),  # partial expansion
]


def build(*trees, base=0.0):
    """An AddTree with one tree per argument, each a nested tuple:
    (feat_id, split_value, left, right) for an internal node (left: feature
    < split_value), a number for a leaf."""
    at = AddTree(1, AddTreeType.REGR)
    at.set_base_score(0, base)
    for spec in trees:
        t = at.add_tree()

        def grow(node, spec, t=t):
            if isinstance(spec, tuple):
                feat_id, split_value, left, right = spec
                t.split(node, feat_id, split_value)
                grow(t.left(node), left)
                grow(t.right(node), right)
            else:
                t.set_leaf_value(node, 0, spec)

        grow(t.root(), spec)
    return at


# Risk score: young applicants and low incomes are riskier. Outputs 1 to 7.
M = build(
    (AGE, 25, (INCOME, 30, 4, 2), (INCOME, 50, 3, 1)),
    (INCOME, 20, 3, (AGE, 40, 2, 0)),
)

# Approval policy with an age-dependent risk threshold: approve (1) if
# age < 20 and risk < 5, or if age >= 20 and risk < 6.
P = build(
    (AGE, 20, (RISK, 5, 1, 0), (RISK, 6, 1, 0)),
)

# Stage-2 price, from age and the risk score.
E = build(
    (RISK, 4, (AGE, 30, 10, 12), 15),
    (RISK, 6, 0, 5),
)

# Expected profit, from age and income.
G = build(
    (INCOME, 50, (AGE, 40, 2, 3), 8),
    (AGE, 25, 4, 1),
)


def approved(box=None):
    """The prune box {feat_id: (lo, hi)} with the constraint P = 1."""
    return {**(box or {}), APPROVED: (0.5, np.inf)}


class TestUsesToday(unittest.TestCase):
    def check(self, main, derived, box, num_features, expected, **conf):
        for h, partial in MAX_HEURISTICS:
            with self.subTest(heuristic=h, partial=partial):
                s, _ = run_search(main, derived, h, box, num_features, partial, **conf)
                self.assertTrue(s.is_optimal())
                self.assertEqual(s.get_solution(0).output, expected)

    def test_constraint_from_another_model(self):
        """The most profitable applicant whose risk is below 4: maximize G
        subject to M(x) < 4. M is only a constraint, so it is an ordinary
        derived feature. The most profitable applicants overall (young, high
        income, profit 12) have risk 4."""
        derived = [(M, RISK)]
        box = {RISK: (-np.inf, 4.0)}
        expected, _ = brute_force(G, derived, 2, box)
        self.assertEqual(expected, 9.0)
        unconstrained, _ = brute_force(G, [], 2, {})
        self.assertEqual(unconstrained, 12.0)
        self.check(G, derived, box, RISK + 1, expected)

    def test_stacked_models(self):
        """The highest stage-2 price: maximize E(age, M(x)). The objective E
        reads the output of the stage-1 model M."""
        derived = [(M, RISK)]
        expected, _ = brute_force(E, derived, 2, {})
        self.assertEqual(expected, 20.0)
        self.check(E, derived, {}, RISK + 1, expected)

    def test_riskiest_approved_applicant(self):
        """The riskiest applicant the policy approves, overall and per age
        group: maximize M subject to P(age, M(x)) = 1. The policy reads the
        objective's output, so M is added again as a derived feature (the
        copy of M), which P reads."""
        derived = [(M, RISK), (P, APPROVED)]
        for group, box, cap in [
            ("all", {}, 6.0),
            ("age < 20", {AGE: (-np.inf, 20.0)}, 5.0),
            ("age >= 20", {AGE: (20.0, np.inf)}, 6.0),
        ]:
            with self.subTest(group=group):
                expected, _ = brute_force(M, derived, 2, approved(box))
                self.assertLess(expected, cap)
                self.check(M, derived, approved(box), APPROVED + 1, expected)
        self.assertEqual(brute_force(M, derived, 2, approved())[0], 5.0)
        self.assertEqual(brute_force(M, derived, 2, approved({AGE: (-np.inf, 20.0)}))[0], 4.0)
        self.assertEqual(brute_force(M, [], 2, {})[0], 7.0)

    def test_closest_rejected_score(self):
        """How close a rejected input gets to a decision threshold of 7:
        maximize M subject to M(x) < 7. A constraint on the objective itself
        needs the copy of M; ignore_state_when_worse_than only expresses the
        other side (M >= t)."""
        derived = [(M, RISK)]
        box = {RISK: (-np.inf, 7.0)}
        expected, _ = brute_force(M, derived, 2, box)
        self.assertEqual(expected, 6.0)
        self.check(M, derived, box, RISK + 1, expected)

    def test_two_sided_constraint(self):
        """The highest score in [4, 6): the lower end is
        ignore_state_when_worse_than (with the early cutoff), the upper end
        a prune box on the copy of M."""
        derived = [(M, RISK)]
        box = {RISK: (-np.inf, 6.0)}
        expected, _ = brute_force(M, derived, 2, box)
        self.assertEqual(expected, 5.0)
        self.check(M, derived, box, RISK + 1, expected, ignore_state_when_worse_than=4.0)

    def test_today_bound_ignores_constraint(self):
        """Records today's limitation, not a requirement: with M(x) < 5 on the
        copy of M, the root's bound is still M's unconstrained maximum 7,
        although no input in the prune box scores 5 or more. The optimum is
        4. With objective_feat_id and the cap, see
        TestUsesNotYetSupported.test_cap_from_prune_box."""
        derived = [(M, RISK)]
        box = {RISK: (-np.inf, 5.0)}
        self.assertEqual(brute_force(M, derived, 2, box)[0], 4.0)
        c = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        pb = [Interval(), Interval(), Interval(-np.inf, 5.0)]
        s = c.get_search(M, pb, [DerivedFeature(M, RISK)])
        self.assertEqual(s.current_bounds().top_of_open, 7.0)


class TestUsesNotYetSupported(unittest.TestCase):
    @unittest.skip("not supported yet: objective_feat_id (the main ensemble defines a feature)")
    def test_objective_feat_id(self):
        """test_riskiest_approved_applicant without the copy of M: the main
        ensemble M defines feature RISK, and P reads it. Same answers; one
        fewer ensemble to bound per child."""
        c = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        c.focal_eps = 1.0
        pb = [Interval()] * APPROVED + [Interval(0.5, np.inf)]
        s = c.get_search(M, pb, [DerivedFeature(P, APPROVED)], objective_feat_id=RISK)
        s.steps(10_000)
        self.assertTrue(s.is_optimal())
        self.assertEqual(s.get_solution(0).output, 5.0)

    @unittest.skip("not supported yet: objective_feat_id and the cap of the open score")
    def test_cap_from_prune_box(self):
        """With objective_feat_id, a prune box constraint on the objective's
        own feature caps the open score from the root: for M(x) < 5, the
        open score is min(g + h, 5), so the root's bound is at most 5, where
        today it is M's unconstrained maximum 7 (see
        TestUsesToday.test_today_bound_ignores_constraint). The cap does not
        change the optimum, only the search order and the reported bound."""
        c = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        c.focal_eps = 1.0
        pb = [Interval(), Interval(), Interval(-np.inf, 5.0)]
        s = c.get_search(M, pb, [], objective_feat_id=RISK)
        self.assertLessEqual(s.current_bounds().top_of_open, 5.0)
        s.steps(10_000)
        self.assertTrue(s.is_optimal())
        self.assertEqual(s.get_solution(0).output, 4.0)

    @unittest.skip("not supported yet: caps from another model's splits on the objective")
    def test_cap_from_policy(self):
        """The age-dependent caps of P on the objective: once the search knows
        an applicant is approved and under 20, M is below 5 in that box, and
        below 6 for 20 and older. With objective_feat_id these caps can bound
        the open score, but only after P's tree is expanded on that box, and
        today P's trees are expanded only after M's trees are resolved, when
        the cap no longer helps. This test asks for the useful version: after
        the first expansions, no state on open has an open score above 6.
        It needs P's trees expanded early (when P's bound straddles the
        threshold of P = 1), or a backward propagation from P's interval to
        RISK's interval."""
        c = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        c.focal_eps = 1.0
        pb = [Interval()] * APPROVED + [Interval(0.5, np.inf)]
        s = c.get_search(M, pb, [DerivedFeature(P, APPROVED)], objective_feat_id=RISK)
        s.steps(3)
        self.assertLessEqual(s.current_bounds().top_of_open, 6.0)

    @unittest.skip("not supported yet: an objective that is an expression, min(M(x), cap(age))")
    def test_clipped_objective(self):
        """The highest score after an age-dependent clip: maximize
        min(M(x), cap(age)), with cap 3 under 20 and 5 otherwise. This is a
        different query from a constraint (test_riskiest_approved_applicant
        drops the inputs above the cap; a clip keeps them at the cap). A
        derived feature cannot express min(M, cap): a tree that reads RISK
        outputs one constant per cell of RISK's thresholds, not RISK itself.
        The API below is a placeholder."""
        cap = build((AGE, 20, 3, 5))
        X = np.array([[a, i] for a in (19, 20, 25, 40) for i in (19, 20, 30, 50)], dtype=float)
        expected = np.minimum(M.eval(X).ravel(), cap.eval(X).ravel()).max()
        self.assertEqual(expected, 5.0)
        c = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
        s = c.get_search(M, [], [], objective_clip=cap)  # placeholder API
        s.steps(10_000)
        self.assertEqual(s.get_solution(0).output, expected)

    @unittest.skip("not supported yet: contrast_searches(..., derived_features=)")
    def test_contrast_searches_with_derived_features(self):
        """contrast_searches runs one search per class on
        `at.contrast_classes(cls, c)`; with derived_features it would pass
        them to every search, e.g. to ask which class can beat class 0 for
        approved applicants only."""
        import veritas

        multi = AddTree(2, AddTreeType.REGR)
        t = multi.add_tree()
        t.split(t.root(), INCOME, 30)
        t.set_leaf_value(t.left(t.root()), 0, 1.0)
        t.set_leaf_value(t.left(t.root()), 1, 2.0)
        t.set_leaf_value(t.right(t.root()), 0, 3.0)
        t.set_leaf_value(t.right(t.root()), 1, 0.0)
        pb = [Interval()] * APPROVED + [Interval(0.5, np.inf)]
        searches = veritas.contrast_searches(
            Config(HeuristicType.MAX_INCREMENTAL_OUTPUT),
            multi,
            pb,
            derived_features=[DerivedFeature(M, RISK), DerivedFeature(P, APPROVED)],
        )
        self.assertEqual(set(searches), {1})


if __name__ == "__main__":
    unittest.main()
