## \file util.py
# \defgroup python Python classes and functions
# \brief An overview of all class and functions defined in Python.

import numpy as np

from veritas import Solution


## \ingroup python
# \brief Generate a concrete instance.
#
# Generate a instance from a box (either a list of domains, one for each
# feature, a list of (feat_id, dom) pairs, or a dict) or from a
# GraphSearch::solution.
#
# Take `example = np.zeros(num_attributes)` if you just want an example.
#
# Box features that the example does not have are skipped: the derived
# features of a search (DerivedFeature), whose value follows from the
# example's own features.
#
# \param eps A value above a domain moves to `hi - eps` (hi is exclusive),
#            or to the midpoint of a domain narrower than eps.
# \param featmap Mapping of feature ids, see FeatMap
def get_closest_example(solution_or_box, example, eps, featmap=None):
    num_attributes = len(example)

    if featmap is None:
        featmap = {i: [i] for i in range(num_attributes)}
    else:
        featmap = featmap.get_indices_map()

    closest = example.copy()

    if isinstance(solution_or_box, Solution):
        box = solution_or_box.box()
    elif isinstance(solution_or_box, list):
        if isinstance(solution_or_box[0], tuple):
            box = {x[0]: x[1] for x in solution_or_box}
        else:
            box = {i: x for i, x in enumerate(solution_or_box)}
    elif isinstance(solution_or_box, dict):
        box = solution_or_box
    else:
        raise ValueError("invalid first argument")

    for index, dom in box.items():
        if index not in featmap:
            continue  # a derived feature: not part of the example
        for feat_id in featmap[index]:
            x = example[feat_id]
            if dom.lo <= x and x < dom.hi:
                continue  # keep the value x

            dist_lo = abs(dom.lo - x)
            dist_hi = abs(x - dom.hi)
            if dist_lo > dist_hi:
                # hi is exclusive: eps below it, or the midpoint of an
                # interval narrower than eps
                if dom.hi - eps >= dom.lo:
                    closest[feat_id] = dom.hi - eps
                else:
                    closest[feat_id] = 0.5 * (dom.lo + dom.hi)
            else:
                closest[feat_id] = dom.lo

            # print(f"dom {feat_id}:", dom, x, "->", closest[feat_id])

    return closest


def transform_data_for_missing(X):
    """Appends boolean missingness indicators for each feature in X.

    Replaces NaNs in original features with 0.0.
    """
    X_arr = np.array(X)
    X_clean = np.nan_to_num(X_arr, nan=0.0)
    X_missing = np.isnan(X_arr).astype(X_arr.dtype)
    if X_arr.ndim == 1:
        return np.concatenate([X_clean, X_missing])
    else:
        return np.hstack([X_clean, X_missing])


# PYTHON BINDINGS DOCS

## \ingroup python
# \class Domain
# \brief Bindings to C++ veritas::Domain class.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<Domain>
# \until ; // Domain

## \ingroup python
# \class DomainPair
# \brief Bindings to C++ veritas::DomainPair struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<DomainPair>
# \until ; // DomainPair

## \ingroup python
# \class LtSplit
# \brief Bindings to C++ veritas::LtSplit struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<LtSplit>
# \until ; // LtSplit

## \ingroup python
# \class Tree
# \brief Bindings to C++ veritas::Tree struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<TreeRef>
# \until ; // TreeRef

## \ingroup python
# \class AddTree
# \brief Bindings to C++ veritas::AddTree struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<AddTree
# \until ; // AddTree

## \ingroup python
# \class FeatMap
# \brief Bindings to C++ veritas::FeatMap struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<FeatMap>
# \until ; // FeatMap

## \ingroup python
# \class GraphOutputSearch
# \brief Bindings to C++ veritas::GraphOutputSearch class.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<GraphOutputSearch>
# \until ; // GraphOutputSearch

## \ingroup python
# \class GraphRobustnessSearch
# \brief Bindings to C++ veritas::GraphRobustnessSearch struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<GraphRobustnessSearch>
# \until ; // GraphRobustnessSearch

## \ingroup python
# \class Snapshot
# \brief Bindings to C++ veritas::Snapshot struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<Snapshot>
# \until ; // Snapshot

## \ingroup python
# \class Solution
# \brief Bindings to C++ veritas::Solution struct.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<Solution>
# \until ; // Solution

## \ingroup python
# \class Search
# \brief Bindings to C++ veritas::Search class.
#
# In `bindings.cpp`:
# \dontinclude[lineno] bindings.cpp
# \skipline py::class_<VSearch>
# \until ; // VSearch
