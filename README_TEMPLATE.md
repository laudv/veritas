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

!code PART get_addtree_example!

The output is an AddTree consisting of 3 trees, as was defined in the XGBClassifier.

!output PART get_addtree_example!

## Search

Veritas searches the input space for the inputs that maximize or minimize
the output of an ensemble. A `Search` splits the input space into boxes,
the regions in which every tree reaches the same leaf, and expands the
most promising box first. Take this ensemble of two trees:

!code PART example_at!

!output PART example_at!

### Finding the maximum

!code PART max_output!

!output PART max_output!

`s.get_solution(i)` returns the solutions found so far, best first.
`sol.box()` gives the intervals of the features for which the trees reach
the leaves `s.get_solution_nodes(i)`: every input in the box has output
`sol.output`. A feature missing from the box does not change the output.
`s.is_optimal()` tells whether the best solution is the optimum.

### Constraining the inputs

A prune box restricts the search to the inputs inside it: a list of
`(feat_id, Interval)` pairs. Robustness checks use
the same mechanism, with a box around the example.

!code PART min_output_constrained!

!output PART min_output_constrained!

### Choosing a heuristic

- `MAX_OUTPUT` / `MIN_OUTPUT`: the basic heuristic. It recomputes the bound
  of every tree for every state.
- `MAX_INCREMENTAL_OUTPUT` / `MIN_INCREMENTAL_OUTPUT`: the same bounds,
  computed from the parent state for only the trees that changed. Faster,
  and needed for `Config.partial_expansion` and
  `Config.expansion_tree_choice`. Ties between states may be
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

!code PART derived_feature!

!output PART derived_feature!

## Cite Veritas

> Versatile Verification of Tree Ensembles.
> Laurens Devos, Wannes Meert, and Jesse Davis.
> ICML 2021
> http://proceedings.mlr.press/v139/devos21a.html

> Robustness Verification of Multiclass Tree Ensembles.
> Laurens Devos, Lorenzo Cascioli, and Jesse Davis.
> AAAI 2024
