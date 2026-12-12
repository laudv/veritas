"""Node ids of trees that are copied or transformed.

`Tree.split(id, ...)` gives the two new children the next free node ids, so a
tree's node ids depend on the order in which its nodes were split. Functions
that copy a tree rebuild it node by node and assign ids in their own traversal
order. Users who keep node ids of the original tree (e.g., the leaf ids returned
by `Search.get_solution_nodes`) expect them to refer to the same nodes in the
copy.

Each test builds the same tree in two split orders:

- `preorder`: depth-first, left before right. This is the order used by the
  converters (xgb, lgbm, sklearn, groot).
- `bfs`: breadth-first. A hand-built tree can have this order.

and checks that the copy has the same node id at every position in the tree.

Not covered: `prune` gives new node ids, and JSON (and pickle, which uses JSON)
stores no node ids; see `test_json`.
"""

import pickle
import unittest
import warnings

import numpy as np

from veritas import AddTree, AddTreeType, Config, FeatMap, HeuristicType, StopReason

# Leaf values by path from the root ('l' = left, 'r' = right). Distinct and
# nonzero so no tree is dropped as all-zero and no leaf is confused with another.
LEAF_VALUES = {
    "lll": 3.0,
    "llr": -5.0,
    "lr": 7.0,
    "rl": -11.0,
    "rr": 13.0,
}

# Splits by path: (feat_id, split_value).
SPLITS = {
    "": (0, 1.0),
    "l": (1, 1.0),
    "r": (2, 1.0),
    "ll": (0, 0.0),
}

# Split orders, as lists of paths.
SPLIT_ORDERS = {
    # node ids: ""=0, l=1, r=2, ll=3, lll=5, llr=6, lr=4, rl=7, rr=8
    "preorder": ["", "l", "ll", "r"],
    # node ids: ""=0, l=1, r=2, ll=3, lll=7, llr=8, lr=4, rl=5, rr=6
    "bfs": ["", "l", "r", "ll"],
}


def node_at(t, path):
    n = t.root()
    for d in path:
        n = t.left(n) if d == "l" else t.right(n)
    return n


def build_tree(at, order, leaf_values):
    """Add a tree to `at`, split in the order named `order`; `leaf_values(path)`
    gives the list of leaf values of the leaf at `path`."""
    t = at.add_tree()
    for path in SPLIT_ORDERS[order]:
        feat_id, split_value = SPLITS[path]
        t.split(node_at(t, path), feat_id, split_value)
    for path in LEAF_VALUES:
        for c, v in enumerate(leaf_values(path)):
            t.set_leaf_value(node_at(t, path), c, v)
    return t


def singleclass_at(order):
    at = AddTree(1, AddTreeType.REGR)
    at.set_base_score(0, 0.5)
    build_tree(at, order, lambda p: [LEAF_VALUES[p]])
    return at


def multiclass_at(order, num_leaf_values=3):
    at = AddTree(num_leaf_values, AddTreeType.REGR)
    build_tree(at, order, lambda p: [(c + 1) * LEAF_VALUES[p] for c in range(num_leaf_values)])
    return at


def node_ids_by_path(t, n=None, path=""):
    """Map path -> node id for every node in the tree."""
    if n is None:
        n = t.root()
    ids = {path: n}
    if t.is_internal(n):
        ids.update(node_ids_by_path(t, t.left(n), path + "l"))
        ids.update(node_ids_by_path(t, t.right(n), path + "r"))
    return ids


class TestNodeIds(unittest.TestCase):
    def assertSameNodeIds(self, t_orig, t_copy):
        self.assertEqual(node_ids_by_path(t_orig), node_ids_by_path(t_copy))

    # The tree is built as intended, and the two orders give different ids.
    def test_split_orders_differ(self):
        ids = {o: node_ids_by_path(singleclass_at(o)[0]) for o in SPLIT_ORDERS}
        self.assertEqual(set(ids["preorder"]), set(ids["bfs"]))
        self.assertNotEqual(ids["preorder"], ids["bfs"])
        self.assertEqual(ids["preorder"]["lll"], 5)
        self.assertEqual(ids["bfs"]["lll"], 7)

    # Copies that keep the node ids.

    def test_copy(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                self.assertSameNodeIds(at[0], at.copy()[0])

    def test_add_tree_treeref(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                at2 = AddTree(1, AddTreeType.REGR)
                at2.add_tree(at[0])
                self.assertSameNodeIds(at[0], at2[0])

    def test_add_trees(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                at2 = AddTree(1, AddTreeType.REGR)
                at2.add_trees(at)
                self.assertSameNodeIds(at[0], at2[0])

    def test_neutralize_negative_leaf_values(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                self.assertSameNodeIds(at[0], at.neutralize_negative_leaf_values()[0])

    def test_swap_class(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = multiclass_at(order)
                at2 = at.copy()
                at2.swap_class(2)
                self.assertSameNodeIds(at[0], at2[0])

    # Copies that rebuild the tree.

    def test_negate_leaf_values(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                self.assertSameNodeIds(at[0], at.negate_leaf_values()[0])

    def test_concat_negated(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at0 = singleclass_at(order)
                at1 = singleclass_at(order)
                at = at0.concat_negated(at1)
                self.assertEqual(len(at), 2)
                self.assertSameNodeIds(at0[0], at[0])
                self.assertSameNodeIds(at1[0], at[1])

    def test_make_multiclass(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                self.assertSameNodeIds(at[0], at.make_multiclass(1, 3)[0])

    def test_add_trees_class(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = singleclass_at(order)
                at2 = AddTree(3, AddTreeType.REGR)
                at2.add_trees(at, 1)
                self.assertSameNodeIds(at[0], at2[0])

    def test_make_singleclass(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = multiclass_at(order)
                self.assertSameNodeIds(at[0], at.make_singleclass(1)[0])

    def test_contrast_classes(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                at = multiclass_at(order)
                self.assertSameNodeIds(at[0], at.contrast_classes(2, 0)[0])

    # Transforms that change the splits.

    def test_featmap_transform(self):
        for order in SPLIT_ORDERS:
            for instance in [0, 1]:
                with self.subTest(order=order, instance=instance):
                    at = singleclass_at(order)
                    fm = FeatMap(3)
                    self.assertSameNodeIds(at[0], fm.transform(at, instance)[0])

    # Leaf ids reported by the search.

    def test_search_solution_nodes(self):
        # The search runs on an internal copy of the AddTree. The leaf ids it
        # reports should be leaf ids of the given AddTree: the leaf that a point
        # in the solution's box ends up in.
        for order in SPLIT_ORDERS:
            for heuristic in [HeuristicType.MAX_OUTPUT, HeuristicType.MIN_OUTPUT]:
                with self.subTest(order=order, heuristic=heuristic):
                    at = singleclass_at(order)
                    config = Config(heuristic)
                    config.stop_when_optimal = False  # enumerate all 5 leaves
                    search = config.get_search(at)
                    done = StopReason.NONE
                    while done == StopReason.NONE:
                        done = search.steps(100)
                    self.assertEqual(done, StopReason.NO_MORE_OPEN)
                    self.assertEqual(search.num_solutions(), 5)
                    for i in range(search.num_solutions()):
                        sol = search.get_solution(i)
                        x = point_in_box(sol.box(), num_features=3)
                        leaf = at[0].eval_node(x, at[0].root())[0]
                        self.assertEqual(search.get_solution_nodes(i), [leaf])

    # Writing to JSON keeps no node ids: reading gives left-first preorder ids.
    # Writing warns when that changes the node ids.

    def test_has_preorder_node_ids(self):
        self.assertTrue(singleclass_at("preorder").has_preorder_node_ids())
        self.assertFalse(singleclass_at("bfs").has_preorder_node_ids())

    def assertRoundTrip(self, order, round_trip):
        at = singleclass_at(order)
        if order == "preorder":
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                at2 = round_trip(at)
            self.assertSameNodeIds(at[0], at2[0])
        else:
            with self.assertWarnsRegex(UserWarning, "node ids"):
                at2 = round_trip(at)
            self.assertNotEqual(node_ids_by_path(at[0]), node_ids_by_path(at2[0]))
            self.assertSameNodeIds(singleclass_at("preorder")[0], at2[0])
        self.assertTrue(at2.has_preorder_node_ids())
        x = np.array([[a, b, c] for a in [-0.5, 0.5, 1.5] for b in [0.5, 1.5] for c in [0.5, 1.5]])
        self.assertTrue(np.array_equal(at.eval(x), at2.eval(x)))

    def test_json(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                self.assertRoundTrip(order, lambda at: AddTree.from_json(at.to_json()))

    def test_pickle(self):
        for order in SPLIT_ORDERS:
            with self.subTest(order=order):
                self.assertRoundTrip(order, lambda at: pickle.loads(pickle.dumps(at)))


def point_in_box(box, num_features):
    """A point inside the box; unconstrained features are 0.5."""
    x = np.full((1, num_features), 0.5)
    for feat_id, ival in box.items():
        lo = ival.lo if np.isfinite(ival.lo) else ival.hi - 1.0
        x[0, feat_id] = lo
    return x


if __name__ == "__main__":
    unittest.main()
