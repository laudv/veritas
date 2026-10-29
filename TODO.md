
- [ ] add a lightgbm & catboost conversion function and test
- [x] cibuildwheel warning: Warning: cibuildwheel: Invalid skip selector:
  'pp*'. This selector matches a group that wasn't enabled. Enable it using the
  `enable` option or remove this selector. This selector will have no effect. 

## C++ structure simplification

- [x] Delete `src/cpp/heuristics.hpp` — dead code, includes nonexistent
  `domain.hpp`, references a vanished `Search<Heuristic>`/`VSearch`
  architecture superseded by `fp_search.cpp`. Not referenced by
  CMakeLists.txt, any `.cpp`, or any test.
- [x] Split `fp_search.cpp` (~1100 lines) into heuristic policy vs. search
  engine mechanics, e.g. `heuristics.cpp` (OutputState + the six heuristic
  structs) and `search_engine.cpp` (SolutionImpl + SearchImpl).
- [x] Replace the hand-maintained `HeuristicType` switch in
  `Config::get_search`/`reuse_heuristic` (fp_search.cpp) with a single
  dispatch mechanism (factory table / macro-generated switch /
  std::variant+visitor) so adding a heuristic requires touching one place
  instead of four (get_search switch, reuse_heuristic switch, bindings enum,
  formerly heuristics.hpp).
- [ ] Break up `Config` (fp_search.hpp:47-133) into sub-structs by concern:
  memory/allocation tuning, stopping criteria, heuristic-specific knobs
  (e.g. `multi_ignore_state_when_class0_worse_than` shouldn't exist outside
  multiclass configs).
- [ ] Fix `Search`/`SearchImpl` ownership: `shared_ptr<Search>` and the
  virtual destructor exist only to satisfy pybind11 lifetime needs
  (fp_search.hpp:213 comment). Confine that to the bindings layer (adapter)
  and let core C++ use `unique_ptr` semantics.
- [ ] Give `NodeId`/`FeatId` distinct types instead of both being plain
  `int` (basics.hpp) — currently nothing stops swapping them at a call site.
- [ ] Establish a consistent error-handling convention: a small exception
  hierarchy (build on `BlockStoreOOM`) instead of ad hoc
  `throw std::runtime_error("...")`, and a clear naming convention
  distinguishing debug-only `VERITAS_SANITY_CHECKS` asserts from always-on
  input validation.
- [ ] Remove stray `std::cout` debug print in `Search`'s constructor before
  the config-error throw (fp_search.cpp:576-578).
- [ ] Remove commented-out dead functions left from incomplete refactors:
  `limit_depth`, `leaf_value_variance` in tree.cpp/addtree.hpp.

## Correctness bugs

- [x] Fix silent `FpT` (unsigned short, 16-bit) rank overflow in `FpMap`
  (fp.hpp). `FpMap::transform(FeatId, FloatT)` (fp.hpp:99-109) and
  `FpMap::transform(FeatId, const Interval&)` (fp.hpp:120-151) cast a
  threshold's position in `splits_[fid]` to `FpT` with no bounds check —
  if a feature accumulates more than 65535 distinct thresholds across the
  ensemble, the cast truncates modulo 65536 and produces a wrong rank
  instead of an error. In the interval case the overflow-guard
  (`if (hi > vs.size()) hi = Limits<FpT>::max;`, fp.hpp:145-146) runs
  *after* `hi` has already wrapped, so it can't catch the case it exists
  for. Add a hard `throw` in `FpMap::finalize()` when
  `splits_[fid].size() > Limits<FpT>::max` for any feature, and add a
  regression test in test_fp.cpp covering the overflow boundary.

## Performance

- [x] `update_scores` (heuristics.hpp:156-192 `OutputHeuristic`,
  heuristics.hpp:371-446 `MultiOutputHeuristic`) recomputes best/worst-leaf
  bounds for *all* T trees from scratch on every new search state, called
  once per leaf from `construct_and_push_state_` (fp_search.cpp:300) -- so a
  single `expand_()` call costs O(T*L) per new state and up to O(T*L^2) per
  `step_()`, none of it incremental over the parent state's already-computed
  per-tree bounds. This is the dominant cost of `Search::step_()`, the
  hottest function in the tool.

  Design (settled after discussion, see below for the rejected alternative):
  for each tree, cache the id of its "frontier" node -- the deepest node
  such that every point still consistent with the box is guaranteed to pass
  through it, i.e. the first split (walking down from root, following
  box-forced branches) whose own interval still straddles its threshold.
  If the frontier is a leaf, the tree is fully resolved (contributes to
  `gscore`, never needs revisiting again -- box refinement is monotonic, so
  a resolved tree stays resolved). If internal, the tree is still open and
  contributes its cached best/worst-reachable bound to `hscore`.

  On each new state, for every non-merged tree: check whether the
  refinement (which only touches the small, ancestor-path-sized set of
  features refined by this specific leaf merge) touched the *specific*
  feature tested at that tree's cached frontier, and if so whether it
  actually crossed the frontier's threshold. Both checks are O(1) (integer
  comparisons in FpT rank space, no tree walk). Only if the threshold was
  actually crossed do you walk from the old frontier into the newly-forced
  child (using `LeafIter` started at the frontier, not the root -- shaves
  the root-to-frontier depth off the walk, a real but secondary win)
  until hitting a leaf or the next frontier.

  This is deliberately *not* triggered by "did any feature this tree uses
  change" (see rejected alternative below) -- it's tied to the one specific
  (feature, threshold) pair that is *currently* the live decision for that
  particular tree, so it stays sparse even when a few important features
  are used by most trees in the ensemble (different trees' frontiers sit on
  different thresholds for the same feature at any given time).

  Known soundness-preserving gap: a refinement on a feature used *below*
  the current frontier (not at it) can leave the cached bound stale-loose
  without being detected by this check. This cannot cause an incorrect
  result -- box refinement is monotonic, so a stale bound computed from a
  strictly larger box remains a valid over-approximation -- it just means
  slightly less pruning until that tree's own frontier eventually moves and
  forces a real recompute. If exact (non-stale) triggering is wanted later,
  precompute once per tree (at load time, not per state) a
  "features used in this node's subtree" annotation per node and check
  intersection with the refined feature set instead of just the frontier's
  own feature -- still O(1) per check, no per-state cost.

  Rejected alternative: a `feature_id -> [trees using it]` (or
  `(feature_id, threshold_rank) -> [trees]`) inverted index. Rejected
  because dirtiness would be triggered by *global* feature usage rather
  than the *current, local* decision point per tree -- for ensembles where
  a handful of important features are used by most trees (common in
  practice), the dirty set degenerates to ~T on most refinements, buying
  nothing over the naive full rescan while adding a real index-maintenance
  cost. The frontier design avoids this because it never needs a global
  index at all.

  Implement as a new, separate heuristic (e.g. `IncrementalOutputHeuristic`)
  with its own `State` type, rather than modifying `OutputHeuristic` in
  place -- see the dedicated subsection below for why and how this fits the
  existing `SearchImpl<Heuristic>`/`visit_heuristic` architecture.
- [ ] (Lower priority, secondary to the above) Box construction per new leaf
  copies the whole parent box and refines it via a linear
  `find_if`+`vector::insert` per ancestor split (fp_search.cpp:282-303,
  box.hpp:70-95) -- O(depth*B) per new state. Worth revisiting only after
  the O(T*L) rescan above is fixed, since it's dwarfed by that cost today.
- [ ] (Lowest priority) `pop_from_focal_` (fp_search.cpp:332-389) rebuilds
  the bounded focal-list heap from scratch every `step_()`
  (`focal_.clear()` + rebuild via push_heap/pop_heap, up to
  O(max_focal_size log max_focal_size) per step) with no work amortized
  across steps. Bounded and ensemble-size-independent, so it only matters
  once the O(T*L) rescan is no longer dominant.

### `IncrementalOutputHeuristic` (frontier-caching heuristic, implementation shape)

Implemented: `MAX_INCREMENTAL_OUTPUT`/`MIN_INCREMENTAL_OUTPUT` (heuristics.hpp,
`IncrementalOutputHeuristic` + `IncrementalOutputState` + `find_frontier`),
wired into `visit_heuristic`/`Config`/bindings exactly as planned.
`SearchImpl`/the search engine required zero changes beyond widening
`update_scores`'s call signature (see below) -- confirms the duck-typed
`Heuristic::State` interface (`.box`, `.next_tree`, `.open_score()`,
`.focal_score()`, `.is_valid_state()`) was already sufficient.
`update_scores` also needed a `const State& parent, NodeId leaf_id` variant
(for the incremental path to know what changed) alongside the original
3-arg from-scratch version (still used for the root state); the existing
`OutputHeuristic`/`MultiOutputHeuristic` got a trivial one-line forwarding
overload each, behavior-neutral (confirmed by the full existing test suite
passing unmodified).

Verified correct: `test_incremental_simple`/`test_incremental_consistency`
(test_search.cpp) run `MAX_OUTPUT`/`MIN_OUTPUT` and their `_INCREMENTAL_`
counterparts to completion and assert identical solution sets -- matched
exactly (count, order, values) on both synthetic trees and real models
(1515 and 7130 solutions respectively on `xgb-img-multiclass.json`/
`rf-img-multiclass.json`, singleclass).

Verified worthwhile: benchmarked `MAX_OUTPUT` vs `MAX_INCREMENTAL_OUTPUT` on
sklearn RandomForests of increasing size (same steps budget, wall-clock
compared) -- speedup grows with ensemble size as expected from the O(T) vs
O(T*L) analysis: **2.5x at 50 trees, 3.2x at 200, 3.9x at 500, 6.2x at 1000**
trees (depth 6-8). On the small 20-25 tree test fixtures the constant
overhead of the extra arena/bookkeeping roughly cancels the savings --
expected, since those ensembles are too small for the O(T*L) rescan to
dominate in the first place.

- [x] New heuristic type, own `State` struct.
- [x] Arena-backed per-tree cache, owned by the heuristic
  (`IncrementalOutputHeuristic::cache_store_`), not `Search`. Memory
  accounting is a deliberate v1 simplification: its own independent budget
  (up to `config.max_memory`, not a shared total with the box arena) --
  unifying this into one true combined cap is still an open follow-up.
- [x] `next_tree` selection: O(T) scan over cached bound scalars.
- [x] Slotted into `visit_heuristic`/`Config`/bindings.
- [x] Scoped to plain max/min output only, as planned --
  `CountingOutputHeuristic`/`MultiOutputHeuristic` incremental variants
  remain unimplemented (see below).
- [x] Validated empirically -- see above.
- [ ] Longer-term: given the benchmark results (real, growing win with
  ensemble size, zero solution-set drift observed), decide whether to
  retire/deprecate the recompute-from-scratch `Basic`/`Counting` heuristics
  in favor of incremental variants, or keep both. Also still open:
  `CountingOutputHeuristic`/`MultiOutputHeuristic` incremental variants
  (`MultiOutputHeuristic`'s bound is a per-class vector, needs separate
  design attention), the exact-trigger subtree-feature-set enhancement
  (frontier-only triggering is sound but not tight -- see soundness note
  above in the main item), and unifying the two arenas' memory budgets.

## Multi-ensemble search (exploratory, CASE1: feature engineering)

Extend `Search` to consider supporting ensembles over the same attribute
set alongside the main ensemble, starting with the "feature engineering"
case: a supporting ensemble whose output IS an engineered attribute value
that the main ensemble also splits on. Design discussion: the box/FpMap
layer already generalizes to multiple ensembles for free (boxes are
per-feature-id, ensemble-agnostic); the real work is in bound propagation,
not in the state representation.

- [ ] Extend `FpMap` construction to pool split thresholds from a
  feature-engineering (FE) ensemble in addition to the main `AddTree` +
  prune box, so the FE ensemble's splits and the main ensemble's splits on
  the engineered feature share one consistent rank space.
- [ ] Add a bound computation for the FE ensemble reusing the existing
  per-tree best/worst-reachable-leaf machinery (`OutputHeuristic`'s
  `LeafIter`-based scan in heuristics.hpp), but computing both directions
  (min and max achievable output) rather than one, and *not* accumulating
  into `gscore`/`hscore` -- it only produces a bound on the engineered
  feature's own box dimension.
- [ ] Change the FE-ensemble bound from a pass/fail validity check into an
  actual `refine_box`-style intersection with the box's current interval
  for the engineered feature. This is the key mechanism: because
  main-ensemble reachable-leaf computation reads box intervals blindly
  (LeafIter has no notion of where an interval's tightness came from),
  intersecting the FE bound into the box automatically tightens `hscore`
  for any main-ensemble tree that splits on that feature on the next
  `update_scores` call -- no changes needed on the main-ensemble side.
  An empty resulting interval means the state is infeasible (discard, same
  path as the existing `is_valid_state()`/`hscore == inf` check).
- [ ] Fix `is_solution_()`: a state must not be accepted as solved based on
  main-ensemble resolution (`next_tree == -1`) alone. The FE bound used for
  pruning is an admissible over-approximation (same as `hscore`) and is
  only exact once every FE-ensemble tree is resolved to a single reachable
  leaf. Without this, the search can emit "solutions" whose engineered
  feature value is only loosely (not actually) realizable -- the
  "uninformative solution" failure mode. Require FE-ensemble resolution (or
  bound collapse into the stated interval) before accepting a solution.
- [ ] Design the branching signal for actively choosing to expand an FE
  tree as `next_tree` (as opposed to only lazily resolving it at
  solution-acceptance time): only worth a step if the FE ensemble's
  *current* achievable-output bound straddles a split threshold that some
  still-unresolved main-ensemble tree tests on the engineered feature --
  otherwise tightening the FE bound further can't change any main-tree's
  reachable-leaf set. Work out how to compute "relevant thresholds" per
  engineered feature cheaply and fold this into the existing `next_tree`
  candidate scoring (`best_of_best` in `OutputHeuristic::update_scores`).
- [ ] Add a dependency-based dirty-check: only recompute an FE ensemble's
  bound for a new state when the refinement that created it actually
  touched a basis feature that ensemble reads (or the engineered feature
  itself); skip recomputation otherwise. Needed to keep this affordable --
  every additional ensemble considered this way adds directly to the
  existing O(T*L) `update_scores` bottleneck (see Performance section
  above), so this and the incremental-bound-maintenance fix are linked, not
  independent.
- [ ] Scope the first prototype narrowly: single FE ensemble, box
  refinement + `is_solution_` fix only, no active branching (Tier 2) yet --
  validate the mechanism end to end before tackling the branching-signal
  design above.
- [ ] Revisit CASE2 (constraint-encoding supporting ensembles) once CASE1
  lands -- expected to differ mainly in what "resolved" means (predicate
  satisfaction vs. bound realizability) and in solution semantics (gating
  vs. contributing a value), but reuse the same box-propagation mechanism.
