[![PyPi Version](https://img.shields.io/pypi/v/dtai-veritas)](https://pypi.org/project/dtai-veritas/)

# Versatile Verification of Tree Ensembles with VERITAS

[Veritas in action blog post](https://dtai.cs.kuleuven.be/sports/blog/versatile-verification-of-soccer-analytics-models/)

**Veritas** is a versatile verification tool for tree ensembles. You can use
Veritas to generate _adversarial examples_, check _robustness_, find _dominant
attributes_ or simply ask _domain specific questions_ about your model.

## Installation

Install from PyPI:

```sh
pip install dtai-veritas
```

From source:

```sh
# Clone this repository
git clone https://github.com/laudv/veritas.git
cd veritas
git submodule init && git submodule update
pip install .
```

Veritas should work on Linux (GCC), Mac (LLVM), and Windows (MSVC). If you encounter issues, feel free to contact me or open an issue.

To pull the latest updates from Github, simply `git pull` the changes and reinstall using `pip`: `pip install --force-reinstall .`.

### Developer Installation

```sh
# clone this repository
git clone https://github.com/laudv/veritas.git
cd veritas
git submodule init && git submodule update

# Install the build backend first (required for --no-build-isolation below)
pip install "scikit-build-core>=0.10"

# editable install; C++ changes trigger an automatic rebuild on next import
pip install --no-build-isolation --editable .
```

The `veritas`'s Python sources are picked up from `src/python/veritas`. Editing
a C++ source under `src/cpp` or `src/bindings` triggers a rebuild the next time
you `import veritas`.

`--no-build-isolation` tells pip to build the extension using the packages
already installed in your current environment instead of a temporary, isolated
one. It's required for the editable-rebuild-on-import behavior above: that
mechanism reruns CMake using this environment's Python at import time, so the
initial install has to use this same environment too (an isolated build
environment gets deleted once the install finishes).

To manually trigger a rebuild instead (e.g. to see full compiler output/errors
directly), build the CMake directory scikit-build-core created under `build/`
(one per Python/platform combination, e.g. `build/cp312-cp312-linux_x86_64`):

```sh
cmake --build build/cp312-cp312-linux_x86_64
# or, when using Make:
make -C build/cp312-cp312-linux_x86_64
```

CMake's Python discovery (`find_package(Python3 ...)`) resolves against
whichever `python3` is first on `PATH`. Activate your virtual environment
before running `cmake` directly (e.g. for a from-scratch manual build, see
below), or it will pick up the system Python instead. This only matters for
manual CMake invocations — `pip install` always builds against the interpreter
running `pip` itself, regardless of `PATH`.

### Running the tests

Python tests (from the repository root):

```sh
pytest tests/
```

To run all python tests, install the test dependencies first (using `pip install -e ".[test]"`). Some tests exercise optional integrations (XGBoost, LightGBM, scikit-learn, Gurobi, z3) and are skipped automatically if the corresponding package isn't installed.

Alternatively, you can run the test suite against different combinations of supported Python versions and learner versions (xgboost, lightgbm, scikit-learn) using `nox`:

```sh
# Install nox
pip install nox

# Run all test configurations
nox

# Run a specific session (e.g. tests_xgboost)
nox -s "tests_xgboost"

# Run a specific version combination (forcing a specific Python version if needed):
nox -s "tests_xgboost(xgboost='3.2.0')" --force-python 3.12
```

C++ tests use a separate CMake configuration
(`-DVERITAS_BUILD_CPPTESTS=ON -DVERITAS_BUILD_PYBINDINGS=OFF`). The test
binary looks up its data files with paths relative to the repository root
(e.g. `../tests/models/...`), so the build directory must sit exactly one
level below the repository root:

```sh
mkdir manual_build_cpp && cd manual_build_cpp
cmake -DCMAKE_BUILD_TYPE=Release -DVERITAS_BUILD_CPPTESTS=ON -DVERITAS_BUILD_PYBINDINGS=OFF ..
make -j
ctest --output-on-failure
```

### Building a release wheel with cibuildwheel

CI builds release wheels with [`cibuildwheel`](https://cibuildwheel.pypa.io/),
which builds the extension in an isolated container/environment per target
Python version and platform, so you can reproduce a CI wheel build locally
(requires Docker on Linux):

```sh
pip install cibuildwheel
cibuildwheel --output-dir wheelhouse
```

This uses the `[tool.cibuildwheel]` settings in `pyproject.toml`: after
building each wheel, it installs it into a fresh venv along with
`test-requires` (the optional integrations exercised by the test suite) and
runs `test-command`, which is `cd {project} && pytest tests` — the same
test suite as above, but run against the actual built wheel rather than an
editable install. Restrict this to a single target while
iterating with e.g. `CIBW_BUILD="cp312-manylinux_x86_64" cibuildwheel
--output-dir wheelhouse`.

## Example

You can convert an existing ensemble using the `veritas.get_addtree` function for XGBoost, LightGBM and scikit-learn.

Here's an example of a model trained by XGBoost that has been converted to Veritas' own tree ensemble representation.

```python
import veritas
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier

(X, Y) = make_moons(100, random_state=0)

clf = RandomForestClassifier(max_depth=4, random_state=0, n_estimators=3)
clf.fit(X, Y)

# Convert the RandomForestClassifier model to a Veritas tree ensemble
at_rf = veritas.get_addtree(clf)

print(at_rf)
for tree in at_rf:
    print(tree)
```

The output is an AddTree consisting of 3 trees, as was defined in the XGBClassifier.

```
SKLEARN: RF classifier with 1 classes
AddTree with 3 trees and base_scores [-1.5]
Node(id=0, split=[F0 < -0.0160258], sz=9, left=1, right=2)
├─ Leaf(id=1, sz=1, value=[0])
├─ Node(id=2, split=[F1 < 0.549055], sz=7, left=3, right=4)
│  ├─ Node(id=3, split=[F0 < 0.915447], sz=5, left=5, right=6)
│  │  ├─ Leaf(id=5, sz=1, value=[1])
│  │  ├─ Node(id=6, split=[F1 < 0.128637], sz=3, left=7, right=8)
│  │  │  ├─ Leaf(id=7, sz=1, value=[1])
│  │  │  └─ Leaf(id=8, sz=1, value=[0.428571])
│  └─ Leaf(id=4, sz=1, value=[0])

Node(id=0, split=[F1 < 0.522767], sz=9, left=1, right=2)
├─ Node(id=1, split=[F1 < -0.0227675], sz=7, left=3, right=4)
│  ├─ Leaf(id=3, sz=1, value=[1])
│  ├─ Node(id=4, split=[F1 < 0.495359], sz=5, left=5, right=6)
│  │  ├─ Node(id=5, split=[F1 < 0.463324], sz=3, left=7, right=8)
│  │  │  ├─ Leaf(id=7, sz=1, value=[0.535714])
│  │  │  └─ Leaf(id=8, sz=1, value=[0])
│  │  └─ Leaf(id=6, sz=1, value=[1])
└─ Leaf(id=2, sz=1, value=[0])

Node(id=0, split=[F1 < 0.522767], sz=13, left=1, right=2)
├─ Node(id=1, split=[F1 < 0.311975], sz=11, left=3, right=4)
│  ├─ Node(id=3, split=[F1 < -0.0227675], sz=5, left=5, right=6)
│  │  ├─ Leaf(id=5, sz=1, value=[1])
│  │  ├─ Node(id=6, split=[F1 < 0.00464122], sz=3, left=7, right=8)
│  │  │  ├─ Leaf(id=7, sz=1, value=[0])
│  │  │  └─ Leaf(id=8, sz=1, value=[0.933333])
│  ├─ Node(id=4, split=[F1 < 0.495359], sz=5, left=9, right=10)
│  │  ├─ Node(id=9, split=[F0 < 1.44638], sz=3, left=11, right=12)
│  │  │  ├─ Leaf(id=11, sz=1, value=[0.222222])
│  │  │  └─ Leaf(id=12, sz=1, value=[1])
│  │  └─ Leaf(id=10, sz=1, value=[1])
└─ Leaf(id=2, sz=1, value=[0])

```

## Search

Veritas searches the input space for the inputs that maximize or minimize
the output of an ensemble. A `Search` splits the input space into boxes,
the regions in which every tree reaches the same leaf, and expands the
most promising box first. Take this ensemble of two trees:

```python
import numpy as np
from veritas import *

# Manually create a two-tree ensemble
#
#       F0 < 2                     F0 < 3
#       /    \                     /    \
#   F0 < 1   F0 < 3     +     F1 < 5     F1 < 0
#   /   \     /   \           /   \       /    \
#  3     4   5     6         30   40     50     F2
#                                             /    \
#                                            70    80

at = AddTree(1, AddTreeType.REGR)  # Empty regression ensemble, 1 value per leaf
t = at.add_tree()
t.split(t.root(), 0, 2)  # split(node_id, feature_id, split_value)
t.split(t.left(t.root()), 0, 1)
t.split(t.right(t.root()), 0, 3)
t.set_leaf_value(t.left(t.left(t.root())), 3)
t.set_leaf_value(t.right(t.left(t.root())), 4)
t.set_leaf_value(t.left(t.right(t.root())), 5)
t.set_leaf_value(t.right(t.right(t.root())), 6)

t = at.add_tree()
t.split(t.root(), 0, 3)
t.split(t.left(t.root()), 1, 5)
t.split(t.right(t.root()), 1, 0)
t.split(t.right(t.right(t.root())), 2)  # Boolean split (ie < 1.0)
t.set_leaf_value(t.left(t.left(t.root())), 30)
t.set_leaf_value(t.right(t.left(t.root())), 40)
t.set_leaf_value(t.left(t.right(t.root())), 50)
t.set_leaf_value(t.left(t.right(t.right(t.root()))), 70)
t.set_leaf_value(t.right(t.right(t.right(t.root()))), 80)

# Print the trees (including the node-ids)
print(f"{at}\n")
print(at[0])
print(at[1])
```

```
AddTree with 2 trees and base_scores [0]

Node(id=0, split=[F0 < 2], sz=7, left=1, right=2)
├─ Node(id=1, split=[F0 < 1], sz=3, left=3, right=4)
│  ├─ Leaf(id=3, sz=1, value=[3])
│  └─ Leaf(id=4, sz=1, value=[4])
├─ Node(id=2, split=[F0 < 3], sz=3, left=5, right=6)
│  ├─ Leaf(id=5, sz=1, value=[5])
│  └─ Leaf(id=6, sz=1, value=[6])

Node(id=0, split=[F0 < 3], sz=9, left=1, right=2)
├─ Node(id=1, split=[F1 < 5], sz=3, left=3, right=4)
│  ├─ Leaf(id=3, sz=1, value=[30])
│  └─ Leaf(id=4, sz=1, value=[40])
├─ Node(id=2, split=[F1 < 0], sz=5, left=5, right=6)
│  ├─ Leaf(id=5, sz=1, value=[50])
│  ├─ Node(id=6, split=[F2 < 0.5], sz=3, left=7, right=8)
│  │  ├─ Leaf(id=7, sz=1, value=[70])
│  │  └─ Leaf(id=8, sz=1, value=[80])

```

### Finding the maximum

```python
# What is the maximum of the ensemble?
config = Config(HeuristicType.MAX_OUTPUT)
s = config.get_search(at)

s.steps(100)

print("Global maximum")
if s.num_solutions() > 0:
    sol = s.get_solution(0)
    print("- current best solution:", sol.output, "->", "optimal" if s.is_optimal() else "suboptimal", "solution")
    print("- feature value ranges", sol.box())
    sol_nodes = s.get_solution_nodes(0)
    print(
        "  which lead to leaf nodes",
        sol_nodes,
        "with leaf values",
        [at[i].get_leaf_value(n, 0) for i, n in enumerate(sol_nodes)],
    )
```

```
Global maximum
- current best solution: 86.0 -> optimal solution
- feature value ranges {0: Interval(>=3), 1: Interval(>=0), 2: Interval(>=0.5)}
  which lead to leaf nodes [6, 8] with leaf values [6.0, 80.0]
```

`s.get_solution(i)` returns the solutions found so far, best first.
`sol.box()` gives the intervals of the features for which the trees reach
the leaves `s.get_solution_nodes(i)`: every input in the box has output
`sol.output`. A feature missing from the box does not change the output.
`s.is_optimal()` tells whether the best solution is the optimum.

### Constraining the inputs

A prune box restricts the search to the inputs inside it: a list of
`(feat_id, Interval)` pairs, sorted by feature id. Robustness checks use
the same mechanism, with a box around the example.

```python
# If feature0 is between 3 and 5, what is the minimum possible output?
prune_box = [(0, Interval(3, 5))]  # (feat_id, domain) list, sorted by feat_id

config = Config(HeuristicType.MIN_OUTPUT)
s = config.get_search(at, prune_box)

s.steps(100)

print("Minimum with feature0 in [3, 5]")
if s.num_solutions() > 0:
    sol = s.get_solution(0)
    print("- current best solution:", sol.output, "->", "optimal" if s.is_optimal() else "suboptimal", "solution")
    print("- feature value ranges", sol.box())
    sol_nodes = s.get_solution_nodes(0)
    print(
        "  which lead to leaf nodes",
        sol_nodes,
        "with leaf values",
        [at[i].get_leaf_value(n, 0) for i, n in enumerate(sol_nodes)],
    )
```

```
Minimum with feature0 in [3, 5]
- current best solution: 56.0 -> optimal solution
- feature value ranges {0: Interval(3,5), 1: Interval(<0)}
  which lead to leaf nodes [6, 5] with leaf values [6.0, 50.0]
```

### Choosing a heuristic

- `MAX_OUTPUT` / `MIN_OUTPUT`: the basic heuristic. It recomputes the bound
  of every tree for every state.
- `MAX_INCREMENTAL_OUTPUT` / `MIN_INCREMENTAL_OUTPUT`: the same bounds,
  computed from the parent state for only the trees that changed. Faster,
  and needed for `Config.partial_expansion`. Ties between states may be
  broken in another order than with `MAX_OUTPUT` / `MIN_OUTPUT`; the
  optimum is the same.
- `MULTI_MAX_MAX_OUTPUT_DIFF`: for a multiclass ensemble, the largest
  margin `max_x f_0(x) - max_{c >= 1} f_c(x)`. Queries that decompose per
  class, such as `max_x f_0(x) - min_{c >= 1} f_c(x)`, run one ordinary
  search per class with `veritas.contrast_searches`.

### Derived features

A derived feature is a feature defined as the output of another ensemble:
`DerivedFeature(E, feat_id)` makes feature `feat_id` equal to `E(x)`. The
main ensemble may split on it, and the prune box may constrain it, which
restricts the search to the inputs for which `E(x)` lies in that interval.

```python
# A derived feature: feature 3 is the output of another ensemble E. What is
# the maximum of `at` for the inputs with E(x) >= 0.5?
E = AddTree(1, AddTreeType.REGR)
t = E.add_tree()
t.split(t.root(), 0, 3)  # E(x) = 1 if feature0 < 3, else 0
t.set_leaf_value(t.left(t.root()), 1)
t.set_leaf_value(t.right(t.root()), 0)

prune_box = [(3, Interval.from_lo(0.5))]  # E(x) >= 0.5
config = Config(HeuristicType.MAX_INCREMENTAL_OUTPUT)
s = config.get_search(at, prune_box, derived_features=[DerivedFeature(E, 3)])
s.steps(100)

sol = s.get_solution(0)
print("Maximum with E(x) >= 0.5:", sol.output, "optimal:", s.is_optimal())
print("- feature value ranges", sol.box())
```

```
Maximum with E(x) >= 0.5: 45.0 optimal: True
- feature value ranges {0: Interval(2,3), 1: Interval(>=5), 3: Interval(>=0.5)}
```

## Cite Veritas

> Versatile Verification of Tree Ensembles.
> Laurens Devos, Wannes Meert, and Jesse Davis.
> ICML 2021
> http://proceedings.mlr.press/v139/devos21a.html

> Robustness Verification of Multiclass Tree Ensembles.
> Laurens Devos, Lorenzo Cascioli, and Jesse Davis.
> AAAI 2024
