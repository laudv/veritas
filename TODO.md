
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
- [ ] Break up `Config` (search.hpp) into sub-structs by concern:
  memory/allocation tuning, stopping criteria, heuristic-specific knobs
  (e.g. `multi_ignore_state_when_class0_worse_than` shouldn't exist outside
  multiclass configs).
- [ ] Fix `Search`/`SearchImpl` ownership: `shared_ptr<Search>` and the
  virtual destructor exist only to satisfy pybind11 lifetime needs
  (`~Search` comment in search.hpp). Confine that to the bindings layer (adapter)
  and let core C++ use `unique_ptr` semantics.
- [ ] Give `NodeId`/`FeatId` distinct types instead of both being plain
  `int` (basics.hpp) — currently nothing stops swapping them at a call site.
- [ ] Establish a consistent error-handling convention: a small exception
  hierarchy (build on `BlockStoreOOM`) instead of ad hoc
  `throw std::runtime_error("...")`, and a clear naming convention
  distinguishing debug-only `VERITAS_SANITY_CHECKS` asserts from always-on
  input validation.
- [ ] Remove stray `std::cout` debug print in `Search`'s constructor before
  the config-error throw (`config.max_memory << " vs "`, search.cpp).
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

- [x] `update_scores` of `OutputHeuristic` recomputes the best/worst
  reachable leaf of *all* T trees from scratch for every new search state
  (O(T*L) per state), which dominates `Search::step_()`.

  Fixed by `PointerOutputHeuristic` (`MAX_POINTER_OUTPUT`/
  `MIN_POINTER_OUTPUT`, heuristics.hpp). Per tree, the leaves are sorted
  best-first; a state stores per tree only a pointer k into that order (all
  leaves before k unreachable, leaf k reachable), so the bound is the value
  of leaf k. Boxes only shrink along a search path, so k only moves forward:
  a child starts from its parent's k and skips leaves whose box (precomputed
  Fp rank intervals) no longer overlaps the child's box. The trees that can
  lose leaves are found with per-feature node lists sorted by Fp rank: a
  refinement of lo_f/hi_f crosses a contiguous rank range. A tree is
  resolved iff the state's box is contained in leaf k's box. The bounds are
  exact (the same as `BasicOutputHeuristic`'s); gscore is summed in
  resolution order, so it can differ from Basic's in the last bits.

  Pointers are 8 bit when all trees have at most 255 leaves, otherwise
  16 bit (`Config::get_search`); the maximum value marks a resolved tree.
  Per-state memory: T bytes (8 bit), stored by `SearchImpl` as the
  heuristic's per-state payload next to the boxes, under the same
  `config.max_memory` budget.

  Measured (500 trees, 2 GB max_memory, 10 s timeout): 0.8-1.0 us/step vs
  22-32 us/step for `MAX_OUTPUT`, 10-31x faster to the optimum, same step
  counts as `MAX_OUTPUT` on all finished runs. On instances that are not
  solved, the search now stops on OUT_OF_MEMORY (~4.3M states) instead of
  on time (~0.3-0.45M states).

  Rejected alternatives: per-tree "frontier" caching (bounds become loose
  when a refinement cuts below the frontier), per-state bitmasks of
  reachable leaves (exact, but T*ceil(L/64) words per state, too much memory
  for deep trees), and storing only the pointers that changed relative to
  the parent state (more bookkeeping, worse worst case).
- [ ] Open for `IncrementalOutputHeuristic`: a `MultiOutputHeuristic`
  variant (the multi-output bound is a per-class
  vector, needs a per-class leaf order).
- [x] (Superseded in v1 step 4: the engine runs the expansion,
  `SearchImpl::expand_`, and heuristics only score; see the file docs of
  fp_search.cpp and heuristics.hpp.) State expansion is part of the
  heuristic interface: every heuristic
  has an `expand(at, prune_box, parent, sink)` that generates the children
  of a state, and `SearchImpl::ChildSink` stores their boxes and pushes them
  (see `expand_from_box`, heuristics.hpp). Basic/Multi use
  `expand_from_box` (LeafIter + `update_scores` from the box, as before).
  `PointerOutputHeuristic::expand`: the expanded
  tree resolves to the child's leaf directly instead of `advance` scanning
  its sorted leaves for every child, and the child's box and flatbox are
  refined with the leaf's precomputed per-feature constraints instead of its
  root path (once instead of twice). The leaves are still found with a
  `LeafIter`; a node-to-sorted-leaf table maps them to the pointer
  structure. Same states in the same order as before (lockstep tests).

  Measured (RF 500 trees depth 8, `bench_time_to_optimal.py`, now part of
  benchmarks/optimization, 6 s timeout):
  12-20% less time to OUT_OF_MEMORY at radius 0.02, 10-24% more steps per
  6 s at radius 0.2; XGBoost depth 6: up to 21% more steps on the instances
  at ~2 us/step.

  Rejected: finding the children by scanning the expanded tree's sorted
  leaves from its pointer. It tests every remaining leaf where the
  `LeafIter` only visits overlapping subtrees, and was slower than before
  for MIN at radius 0.2 (5-13% fewer steps).
- [x] (Now the optional `child_bound` member, used by
  `SearchImpl::expand_`; `make_box` became `SearchImpl::store_child_`.)
  Early cutoff with `ignore_state_when_worse_than`. The child of leaf j
  has an open score of at best `parent_open - v_k + v_j` (v_k: the expanded
  tree's bound in the parent; the other trees' bounds only get worse), so
  `PointerOutputHeuristic::expand` asks `sink.ignore(bound)` before
  computing the child's scores and box. This does not need best-first
  order: the check is per leaf, in LeafIter order, so the search and the
  ignored counts are unchanged (`test_pointer_cutoff`). For all
  heuristics, `ChildSink` now builds a child's box in a scratch buffer
  (`make_box`) and stores it, and the payload, only if the child is pushed
  to open: ignored and failed children no longer use memory.

  Measured (pointer, 500 trees, radius 0.1, 5 s, threshold `pred + frac *
  (root_bound - pred)`): RF frac 0.9: 6-16% more steps, 8-22% less memory
  per step; XGBoost frac 0.5: up to 25% more steps and 30% less memory per
  step. No effect when the threshold is easily met (few states ignored) or
  when the root is already pruned.
- [x] Partial expansion, `Config::partial_expansion` (pointer heuristics
  only, off by default; `PointerOutputHeuristic::expand_partial`). Only the
  children of the best overlapping leaves (ties included) of the expanded
  tree T are generated, found by scanning T's sorted leaves from its
  pointer; the parent goes back on open as a residual with T's pointer
  advanced to the next overlapping leaf. Design points:
  - The residual keeps `next_tree = T`. Letting it switch trees split boxes
    that still contain T's excluded leaves: loose bounds and up to 1.9M
    empty children per run.
  - The residual reuses the parent's stored box and payload; T's pointer is
    overwritten in place (`BlockStore::mutable_data`, via
    `ChildSink::payload_data`) and its hscore updated in O(1). Storing a new
    payload per residual made partial expansion use more memory than full
    expansion. `test_memory_partial`: run to completion, both use exactly
    the same store memory.

  Measured (pointer, 500 trees, 2 GB): best-first search (`focal_eps = 1`,
  XGBoost radius 0.1): 10-32% less memory, 2.4-3.8x the steps, about the
  same time. Focal search (`focal_eps = 0.8`, RF radius 0.02): no memory
  gain (the same states are generated, OUT_OF_MEMORY after 5.45M instead of
  3.63M steps), and one instance needs 26x the steps to the optimum: the
  residuals of shallow states keep loose bounds, and focal search rarely
  picks them. Useful for best-first search only, by these (proof-like)
  measurements; re-measure with the anytime metrics of
  benchmarks/optimization (see below) before restricting it.
- [x] (Retracted) The RF instances above (radius 0.02) that run
  OUT_OF_MEMORY with focal search (`focal_eps = 0.8`, 3.6M steps) but are
  proven optimal by best-first search in under 120 steps are not a band
  problem: the benchmark asked for an optimality proof, while focal search
  had found solutions within 1.5-3.2% of the bound (it allows 20%). A band
  relative to the bound is the right target for regression outputs with a
  meaningful zero. Benchmark focal search by the gap over time, not by the
  time to a proof.
- [ ] Some XGBoost instances (depth 6, 500 trees, radius 0.1) run at
  100-250 us/step with `MAX/MIN_INCREMENTAL_OUTPUT` (then
  `MAX/MIN_POINTER_OUTPUT`; same before and after the above).
  Instrumented, two independent costs:
  - `pop_from_focal_`: 500-2100 open states visited per step, 55-215
    us/step. Fixed: `max_focal_size` bounded the focal *frontier*, which
    grows by at most one per visit, so the cap triggered only after at
    least `max_focal_size` visits, or never (walking the whole band). It now
    bounds the visits (`stats.num_focal_visits`, `test_focal_visits`):
    158 -> 71 us/step on the worst instance; anytime gaps unchanged. With
    the default 1000, a wide band still costs ~1000 visits per step;
    `max_focal_size = 10` brings these steps down to 3-30 us.
  - Expanding shallow states: 20-90 us per expansion when the parent has
    100-180 unresolved trees (vs 2-4 us for deep states, 490+/500
    resolved). Per child, 170-270 trees are touched (most already
    resolved, 35-110 advanced), plus `finalize_state` and the payload copy
    are O(T). Boosted trees reuse thresholds on the same few features, so
    a refinement crosses nodes in most trees.
- [x] Additive focal band, `Config::focal_delta` (`test_focal_delta`). The
  relative band `|b| * (1 - focal_eps)` needs an output with a meaningful
  zero; classifier log-odds and multiclass logit differences have none (the
  band collapses near 0 and means different things at different logits). A
  multiplicative tolerance r on the odds is an additive slack ln(r) on the
  log-odds, so `focal_delta = ln(r)` keeps the "relative" intent. Until the
  optimum is found, every solution is within `focal_delta` of it.

  Measured (binary XGBoost classifier, 500 trees depth 6, max/min log-odds
  in a box, radius 0.1 and 0.3, 6 instances each): relative bands
  (`focal_eps` 0.8, and 0.2 as in robustness.py) never get within ln 2 of
  the bound in 5-8 s on most instances, and eps 0.2 finds poor solutions
  (e.g. 1.67 vs optimum 3.97). `focal_delta = ln 2` gets within ln 2 on
  all, finds the optimal solution, but its bound stalls; `ln 1.2` proves
  optimality on all (with `max_focal_size = 50`; at 1000, steps cost
  50-75 us). But plain best-first search (`focal_eps = 1`) proves the
  optimum 1.5-3x faster on all of these instances: they are not hard enough
  to show the benefit of focal search.
- [ ] Benchmark focal search for what it is for: *finding* a good-enough
  concrete solution fast (e.g. an adversarial example: any solution that
  crosses the threshold, or one within a tolerance of the optimum, as early
  as possible), as opposed to *verifying* (the exact optimum, or that no
  adversarial example exists), which needs the bound to come down and is
  best-first search's job. The measurements above used proof-like metrics
  (time to optimality, gap between best solution and bound) and so favoured
  best-first search. `bench_find.py` (now part of benchmarks/optimization)
  measured, per setting, the time to the first solution, to the first
  solution within a tolerance of the true optimum (from a separate
  best-first run, not the bound), to the first solution crossing a
  threshold (`pred + frac * (opt - pred)`, and the sign flip for
  classifiers), and the loss of the best solution at the time budget.
  benchmarks/optimization records the improvements of the best solution
  over time, from which compare.py derives the time to the first solution
  and to a solution within a tolerance of the best output of all runs. Then
  revisit the defaults (`focal_eps = 0.8`, `max_focal_size = 1000`) and
  robustness.py's `focal_eps = 0.2`, and whether classifier searches should
  default to `focal_delta`.

  First results (binary XGBoost classifier, 500 trees, radius 0.3, 6
  instances, 5 s): best-first's first solution is the optimum, after
  0.06-1.02 s. The band width sets the trade-off, not its form: wide bands
  (`focal_eps` 0.8 at log-odds 15-23 is 3-5 wide, `focal_delta` 8) cross the
  `frac = 0.5` threshold in 0.01-0.7 s (up to 10-60x faster on MIN, 1-4x on
  MAX), but end 1-4.5 log-odds from the optimum; `focal_eps = 0.2` (12-18
  wide) finds solutions in 5-26 ms that are 10-15 log-odds off and on MIN
  never cross the threshold; `focal_delta` 2 or less behaves like
  best-first. These instances are too easy for best-first to show much:
  next, larger ensembles or radii where best-first takes much longer.
- [ ] Optional stopping criterion: stop when the best solution is within the
  focal band (`focal_eps` or `focal_delta`) of the bound, which makes the
  focal guarantee directly usable. This is a third mode between finding and
  verifying: good enough, with a certificate (it needs the bound, so it
  costs like verifying).
- [ ] Better secondary (focal) score. Today: the number of resolved trees
  (depth). The counting heuristic (removed) added
  `1 + count(leaf) / num_solutions` per resolved tree for leaves used in
  earlier solutions. Ties already go to the best bound
  (focal visits open best-bound first and keeps the first of equal scores).
  The score never affects the guarantee: any state in the band qualifies,
  the score only picks one. It is computed once per state (stored in
  `fscore`) and read per visit. The search knows only the ensemble and the
  prune box, no "original input": a score may only use bounds, counts and
  boxes. Two candidates, to compare against depth with
  benchmarks/optimization:
  - Learned error correction (Explicit Estimation Search style): score
    `f - e * u`, with u the number of unresolved trees and e the average
    bound lost per resolved tree, learned online (from parent vs child `f`
    at each expansion, divided by the trees resolved, and from solutions).
    O(1) per state, fits in `fscore`. Interpolates between best-first within
    the band (e -> 0) and today's depth score (large e), with e learned per
    instance instead of tuned. A single global average ignores that trees
    lose different amounts of bound; a per-tree average costs O(T) memory
    overall, not per state. (Estimating the unresolved trees by a statistic
    of their reachable leaves instead, e.g. the mean, would bring back the
    O(T*L) per-state cost the incremental heuristic removed.)
  - Concrete probe (primal heuristic, as in branch-and-bound): evaluate the
    ensemble at one point p in the state's box; the score is that
    achievable value. Resolved trees' leaves contain the whole box, so this
    equals g plus, per unresolved tree, the leaf containing p (O(depth) per
    unresolved tree; incrementally only trees whose leaf for p changes). It
    also yields a concrete point that is a real incumbent immediately (what
    an adversarial query wants), before any state is fully resolved. Choice
    of p: by default the middle of each feature's Fp rank range in the box
    (always finite, also for unbounded intervals; the real value is a point
    between the two thresholds of that rank), optionally a user-supplied
    reference point projected onto the box (never required). Any p in the
    box gives a valid achievable value; the choice only affects how good
    the probe is. Could be computed for only some states to save cost.
- [x] `push_solution_` kept the solution list sorted by insertion sort, which
  is quadratic: focal search finds solutions in roughly improving order.
  Now sorted lazily (sorted prefix + merge on access).
- [ ] (Lower priority) Box construction per kept child
  (`SearchImpl::store_child_`) copies the whole parent box and refines it
  with a linear `get_or_insert` (find + `vector::insert`) per entry of
  `box_.changes()` (box.hpp) -- O(changes*B) per stored state. With the
  O(T*L) rescan fixed, measure whether this now matters.
- [ ] (Lowest priority) `pop_from_focal_` (search.cpp) rebuilds the
  bounded focal-list heap from scratch every `step_()` (`focal_.clear()` +
  rebuild via push_heap/pop_heap, up to O(max_focal_size log max_focal_size)
  per step) with no work amortized across steps. Bounded and
  ensemble-size-independent; measure now that the O(T*L) rescan is fixed.

## Multi-ensemble search (exploratory, CASE1: feature engineering)

Extend `Search` to consider supporting ensembles over the same attribute
set alongside the main ensemble, starting with the "feature engineering"
case: a supporting ensemble whose output IS an engineered attribute value
that the main ensemble also splits on. Design discussion: the box/FpMap
layer already generalizes to multiple ensembles for free (boxes are
per-feature-id, ensemble-agnostic); the real work is in bound propagation,
not in the state representation.

Prototype implemented (derived_features.hpp, tests/test_derived_features.py;
called FE ensembles before v1 step 6): several derived features, which may
read each other (a DAG), with every heuristic, including the incremental
heuristics with partial expansion. Python: `Config.get_search(at, prune_box,
derived_features=[DerivedFeature(at_i, feat_id_i)])`. Correct against a brute force on random models and on a BMI
example, where the search without the BMI ensemble answers with people whose
BMI does not match their height and weight.

- [x] Extend `FpMap` construction to pool split thresholds from a
  feature-engineering (FE) ensemble in addition to the main `AddTree` +
  prune box, so the FE ensemble's splits and the main ensemble's splits on
  the engineered feature share one consistent rank space.
- [x] Add a bound computation for the FE ensemble reusing the existing
  per-tree best/worst-reachable-leaf machinery (`OutputHeuristic`'s
  `LeafIter`-based scan in heuristics.hpp), but computing both directions
  (min and max achievable output) rather than one, and *not* accumulating
  into `gscore`/`hscore` -- it only produces a bound on the engineered
  feature's own box dimension.
- [x] Change the FE-ensemble bound from a pass/fail validity check into an
  actual `refine_box`-style intersection with the box's current interval
  for the engineered feature. This is the key mechanism: because
  main-ensemble reachable-leaf computation reads box intervals blindly
  (LeafIter has no notion of where an interval's tightness came from),
  intersecting the FE bound into the box automatically tightens `hscore`
  for any main-ensemble tree that splits on that feature on the next
  `update_scores` call -- no changes needed on the main-ensemble side.
  An empty resulting interval means the state is infeasible (discard, same
  path as the existing `is_valid_state()`/`hscore == inf` check).
- [x] Fix the heuristic's `is_solution()`: a state must not be accepted as
  solved based on main-ensemble resolution (`next_tree == -1`) alone. The
  FE bound used for pruning is an admissible over-approximation (same as
  `hscore`) and is only exact once every FE-ensemble tree is resolved to a
  single reachable leaf. Without this, the search can emit "solutions"
  whose engineered feature value is only loosely (not actually) realizable
  -- the "uninformative solution" failure mode. Require FE-ensemble
  resolution (or bound collapse into the stated interval) before accepting
  a solution. Done through `next_tree`: a state whose main trees are
  resolved but whose box is not realizable gets an FE tree as `next_tree`
  (FeatureEnsembles::branch_tree), so `is_solution()` stays
  `next_tree == -1`.
- [ ] Design the branching signal for actively choosing to expand an FE
  tree as `next_tree` (as opposed to only lazily resolving it at
  solution-acceptance time): only worth a step if the FE ensemble's
  *current* achievable-output bound straddles a split threshold that some
  still-unresolved main-ensemble tree tests on the engineered feature --
  otherwise tightening the FE bound further can't change any main-tree's
  reachable-leaf set. Work out how to compute "relevant thresholds" per
  engineered feature cheaply and fold this into the existing `next_tree`
  candidate scoring (`best_of_best` in `OutputHeuristic::update_scores`).
  Continued in "Choosing derived-feature trees early" below, which learns
  the choice during the search; the test above is a cheap filter for it.
- [x] Add a dependency-based dirty-check: only recompute an FE ensemble's
  bound for a new state when the refinement that created it actually
  touched a basis feature that ensemble reads (or the engineered feature
  itself); skip recomputation otherwise. Needed to keep this affordable --
  every additional ensemble considered this way adds directly to the
  existing O(T*L) `update_scores` bottleneck (see Performance section
  above), so this and the incremental-bound-maintenance fix are linked, not
  independent. Coarse version done: per changed feature, not per crossed
  threshold.
- [x] Scope the first prototype narrowly: single FE ensemble, box
  refinement + `is_solution()` fix only, no active branching (Tier 2) yet --
  validate the mechanism end to end before tackling the branching-signal
  design above.
- [ ] Incremental derived-feature bounds: step 5 of "Choosing derived-feature
  trees early" below.
- [ ] Use cases that need new features: tests/test_derived_feature_uses.py
  lists queries that work today (a copy of the main ensemble as a derived
  feature) and, as skipped tests, those that do not: `objective_feat_id`
  (the main ensemble defines a feature, and its interval caps the open
  score), caps from another model's splits on the objective (needs its
  trees expanded early, or backward propagation), a clipped objective
  `min(M(x), cap(age))`, and `contrast_searches(derived_features=)`.
- [ ] Not tested with the multiclass heuristic (MULTI_MAX_MAX_OUTPUT_DIFF):
  tests/test_derived_features.py covers basic and incremental only. The
  engine does the expansion, propagation and realizability for every
  heuristic (search.cpp), so the multiclass heuristic shares that code,
  but its scoring of boxes refined by derived features is unchecked
  against a brute force.
- [ ] Revisit CASE2 (constraint-encoding supporting ensembles) once CASE1
  lands -- expected to differ mainly in what "resolved" means (predicate
  satisfaction vs. bound realizability) and in solution semantics (gating
  vs. contributing a value), but reuse the same box-propagation mechanism.

## Choosing derived-feature trees early

Today `SearchImpl::expansion_tree_` picks a main tree as long as one is
unresolved, and a derived-feature tree only after that. Goal: a better
choice, with the derived-feature trees as candidates from the start. The
target is the general case, where a second model reads or constrains the
output of the main ensemble M (`test_cap_from_policy` in
tests/test_derived_feature_uses.py), not only multiclass queries.

What we know (December 2026; 140 targeted multiclass queries on XGBoost
models with one output per tree, 30 s): expanding the ensemble with the
smallest upper bound ("tightest bound") is not good enough.

- Unsat: 1.25x fewer steps on average, but 1.1x slower. Most queries do not
  change, a few need up to 48x fewer steps.
- Sat: with best-first search it solves 51 of 79 queries, against 75 with
  main trees first. With focal search (`focal_eps` 0.2, `max_focal_size` 32)
  it is 62 against 76, and nearly all of the difference is one dataset,
  sensorless. There, about 80% of the steps (best-first) go to derived-feature
  trees, often without pruning anything.

Steps 1-4 in order, one reviewed commit per step that changes the code.
Step 5 can be done at any time.

- [ ] 1. Test queries, rerun after every change, with both best-first and
  focal search. No frozen query sets: each benchmark takes the first
  correctly classified test rows of models trained by benchmarks/models.py.
  - [x] Multiclass (benchmarks/multiclass, method derived): maximize `f_t`,
    with `f_t - f_c > 0` for every other class c as derived features: no
    threshold on the objective. Earlier (formulation A, frozen 140
    queries): derived-feature trees are useless on sensorless and help a lot
    on e.g. pendigits 0->5.
  - [x] Counterfactuals (benchmarks/counterfactuals): flip the binary
    model's class within delta of x, with an isolation forest as the derived
    feature that requires x' to be at least as normal as x. Its trees split
    on the inputs at thresholds of their own, unlike the contrasts of the
    multiclass queries.
  - [ ] Record the results of today's code for both.
  - C (after step 2): maximize M such that a second model P, which reads
    M's output, gives a required answer. P is trained on the input
    features plus M's output.

  Done when the results of today's code are recorded for both.
- [ ] 2. `objective_feat_id`: M's output becomes a feature that other models
  can read, without a copy of M. The upper end of its interval in a state's
  box caps the state's open score. Without the cap, expanding P's trees has
  no visible effect on the bound, so no rule can learn that it helps.

  Done when `test_objective_feat_id` and `test_cap_from_prune_box` pass.
- [ ] 3. Is there anything to gain? Measure with lookahead, in a prototype
  only: try several trees on a popped state, score all their children, and
  expand the tree that leaves the least work (few children, with bounds well
  below the parent's). Too slow to ship, but it shows what a good choice
  could achieve. Compare main trees only with main and derived-feature trees.

  Go if the derived-feature trees clearly save steps on the multiclass,
  counterfactual and C queries; otherwise stop here.
- [ ] 4. Learn from the search itself (pseudocosts): after each expansion the
  children's bounds are known, so record how well it worked, and prefer what
  worked well.
  - One record per ensemble, not per tree: a multiclass query has about 200
    main trees and up to 1800 derived-feature trees, too many to try. Refine
    this only if it turns out to be too coarse.
  - Choose the ensemble with the best record, and now and then a random one.
    That costs little: expanding any unresolved tree is correct and makes
    progress, where a lookahead trial is thrown away. Fixed seed, so that
    runs are reproducible.
  - Choose the tree within the ensemble by gap times mean drop, as for the
    main trees (`ExpansionTreeChoice::GAP_TIMES_MEAN`).
  - To decide: how to turn the children's bounds into one number, with and
    without a threshold on the objective.

  Done when it gets a good part of the gain of step 3, is faster in time, and
  solves about as many sat queries as main trees first (sensorless);
  `test_cap_from_policy` passes.
- [ ] 5. Cheaper derived-feature bounds: when a child changes a feature that a
  derived feature reads, `DerivedFeatures::bound` walks all trees of that
  ensemble again, for every child.
  - When a state is popped, walk the trees once and remember the smallest
    and largest reachable leaf value of each tree.
  - For a child, walk only the trees with a split that its box crossed.
  - Sum the values in the same order as now: `bound` relies on that order to
    be exact, and the steps stay identical.

  This stores nothing extra per state. Done when the steps are unchanged and
  the time goes down.
