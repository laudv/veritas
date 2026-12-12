"""Time to optimum: MAX/MIN_OUTPUT vs MAX/MIN_INCREMENTAL_OUTPUT.

Models are sklearn RFs (`--model rf`) or XGBoost regressors (`--model xgb`).
Task: find the max (min) ensemble output within an L-inf box of the given radius
around a test point. Each search runs until is_optimal(), until it stops for
another reason (out of memory, no more open states), or until the timeout.
Prints one CSV row per (ensemble size, direction, point, heuristic).
`same_opt` compares each run's optimum with the basic heuristic's.

Usage:
    python benchmarks/bench_time_to_optimal.py \
        --sizes 50,200,500,1000 --radius 0.02 --timeout 20
"""
import argparse
import time

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor

import veritas
from veritas import Config, HeuristicType, Interval, StopReason

# The first heuristic per direction is the baseline for `same_opt`.
HEURISTICS = {
    "max": {"basic": HeuristicType.MAX_OUTPUT,
            "incremental": HeuristicType.MAX_INCREMENTAL_OUTPUT},
    "min": {"basic": HeuristicType.MIN_OUTPUT,
            "incremental": HeuristicType.MIN_INCREMENTAL_OUTPUT},
}


def run(at, prune_box, h, timeout, max_memory):
    config = Config(h)
    config.max_memory = max_memory
    s = config.get_search(at, prune_box)
    t0 = time.perf_counter()
    reason = StopReason.NONE
    while not s.is_optimal():
        reason = s.steps(100)
        if reason in (StopReason.NO_MORE_OPEN, StopReason.OUT_OF_MEMORY):
            break
        if time.perf_counter() - t0 > timeout:
            reason = StopReason.OUT_OF_TIME
            break
    t = time.perf_counter() - t0
    opt = s.get_solution(0).output if s.num_solutions() > 0 else float("nan")
    status = "opt" if s.is_optimal() else str(reason).split(".")[-1]
    return dict(time=t, steps=s.stats.num_steps, optimal=s.is_optimal(),
                status=status, output=opt)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="50,200,500,1000",
                        help="comma-separated numbers of trees")
    parser.add_argument("--model", choices=["rf", "xgb"], default="rf")
    parser.add_argument("--depth", type=int, default=None,
                        help="max tree depth (default: 8 for rf, 6 for xgb)")
    parser.add_argument("--points", type=int, default=5,
                        help="number of test points per ensemble size")
    parser.add_argument("--radius", type=float, default=0.02)
    parser.add_argument("--timeout", type=float, default=20.0,
                        help="seconds per search")
    parser.add_argument("--max-memory-gb", type=float, default=2.0)
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    depth = args.depth or (8 if args.model == "rf" else 6)
    max_memory = int(args.max_memory_gb * 1024**3)

    X, y = make_friedman1(n_samples=5000, n_features=10, noise=1.0,
                          random_state=0)
    rng = np.random.default_rng(1)
    points = X[rng.choice(len(X), args.points, replace=False)]

    print("trees,dir,point,heuristic,time,steps,us_per_step,status,same_opt",
          flush=True)
    for n in sizes:
        if args.model == "rf":
            model = RandomForestRegressor(n_estimators=n, max_depth=depth,
                                          n_jobs=-1, random_state=0).fit(X, y)
        else:
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=n, max_depth=depth,
                                 learning_rate=0.1, random_state=0).fit(X, y)
        at = veritas.get_addtree(model, silent=True)
        for d, hs in HEURISTICS.items():
            for p, x in enumerate(points):
                box = [(i, Interval(v - args.radius, v + args.radius))
                       for i, v in enumerate(x)]
                base = None
                for name, h in hs.items():
                    r = run(at, box, h, args.timeout, max_memory)
                    if base is None:
                        base = r
                    same = (base["optimal"] and r["optimal"]
                            and abs(base["output"] - r["output"]) < 1e-6)
                    print(f"{n},{d},{p},{name},{r['time']:.3f},{r['steps']},"
                          f"{1e6 * r['time'] / max(r['steps'], 1):.0f},"
                          f"{r['status']},{same}", flush=True)


if __name__ == "__main__":
    main()
