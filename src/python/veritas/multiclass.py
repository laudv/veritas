# Copyright 2026 DTAI Research Group - KU Leuven.
# License: Apache License 2.0
# Author: Laurens Devos

"""Multiclass queries that decompose into one search per other class."""


def contrast_searches(config, at, prune_box=None, cls=0):
    """One search per class `c != cls`, on `at.contrast_classes(cls, c)`.

    The ensemble of each search outputs `f_cls(x) - f_c(x)`. A query over
    the other classes that decomposes into one query per class is answered
    by the best of these searches:

    - `max_x f_cls(x) - min_{c != cls} f_c(x)`: the largest optimum of the
      searches, with a maximizing `config.heuristic`;
    - `min_x f_cls(x) - max_{c != cls} f_c(x)`: the smallest optimum of the
      searches, with a minimizing `config.heuristic`.

    The margin `max_x f_cls(x) - max_{c != cls} f_c(x)` does not decompose;
    use HeuristicType.MULTI_MAX_MAX_OUTPUT_DIFF (with `at.swap_class(cls)`
    if `cls != 0`).

    :param config: the Config of every search; its heuristic must be a
        single-output heuristic, such as MAX_INCREMENTAL_OUTPUT.
    :param at: an AddTree with one leaf value per class.
    :param prune_box: the prune box of every search.
    :param cls: the class whose output the other classes are subtracted from.
    :returns: a dict from class `c` to its Search.
    """
    num_classes = at.num_leaf_values()
    if num_classes < 2:
        raise ValueError("contrast_searches needs a multiclass AddTree")
    if not 0 <= cls < num_classes:
        raise ValueError(f"cls {cls} is not a class of the AddTree")
    if prune_box is None:
        prune_box = []
    return {c: config.get_search(at.contrast_classes(cls, c), prune_box)
            for c in range(num_classes) if c != cls}
