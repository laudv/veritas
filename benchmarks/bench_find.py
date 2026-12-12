"""Find a good-enough solution: plain best-first vs focal search settings.

Focal search is for *finding* a good-enough concrete solution fast (e.g. an
adversarial example), not for proving optimality. This benchmark measures,
per search setting, how fast solutions of a given quality appear, without
looking at the search's own bound:

- t_first: time to the first solution.
- t_tol<x>: time to the first solution within tolerance x of the optimum
  (relative to |optimum| for regression, additive in log-odds for the
  classifier: x = ln(r) is a factor r on the odds).
- t_thr: time to the first solution that crosses the threshold
  pred + frac * (opt - pred), i.e. moves the output from the point's
  prediction `frac` of the way to the optimum.
- t_flip (classifier only): time to the first solution with the opposite
  sign of the log-odds of the point, if the optimum has that sign.
- loss: how much worse than the optimum the best solution is at the end of
  the run (same unit as the tolerances).

The optimum comes from a separate best-first run per instance. `ref_proven`
says whether it proved optimality within --ref-timeout; if not, the targets
use its best solution, and `opt` and the loss use the best solution of all
runs. Times are Solution.time: seconds since
the search was created. Models are trained on make_friedman1 data: sklearn
RF and XGBoost regressors, or an XGBoost binary classifier (log-odds) on
y > median(y).

A setting is a comma-separated list of key=value pairs: eps (focal_eps),
delta (focal_delta), N (max_focal_size), partial (partial_expansion, 0/1).
"eps=1" is plain best-first search.

Usage:
    python benchmarks/bench_find.py --model xgbc --radius 0.3 --timeout 5 \\
        --settings eps=1 eps=0.8 eps=0.2 delta=0.693 delta=0.693,N=50
"""
import argparse
import math
import time

import numpy as np
from sklearn.datasets import make_friedman1

import veritas
from veritas import Config, HeuristicType, Interval, StopReason

H = {"max": HeuristicType.MAX_INCREMENTAL_OUTPUT,
     "min": HeuristicType.MIN_INCREMENTAL_OUTPUT}

SETTING_KEYS = {"eps": ("focal_eps", float),
                "delta": ("focal_delta", float),
                "N": ("max_focal_size", int),
                "partial": ("partial_expansion", lambda v: bool(int(v)))}

DEFAULT_SETTINGS = {
    "rf": ["eps=1", "eps=0.8", "eps=0.8,N=50", "eps=0.95"],
    "xgb": ["eps=1", "eps=0.8", "eps=0.8,N=50", "eps=0.95"],
    "xgbc": ["eps=1", "eps=0.8", "eps=0.2", f"delta={math.log(2):.4f}",
             f"delta={math.log(2):.4f},N=50", f"delta={math.log(1.2):.4f},N=50"],
}
DEFAULT_TOLS = {
    "rf": [0.05, 0.01],             # relative to |optimum|
    "xgb": [0.05, 0.01],
    "xgbc": [math.log(2), math.log(1.2)],  # additive in log-odds
}


def parse_setting(text):
    opts = {}
    for item in text.split(","):
        key, value = item.split("=")
        attr, conv = SETTING_KEYS[key]
        opts[attr] = conv(value)
    return opts


def get_model(name, trees, X, y):
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=trees, max_depth=8,
                                     n_jobs=-1, random_state=0).fit(X, y)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=trees, max_depth=6, learning_rate=0.1,
                            random_state=0).fit(X, y)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=trees, max_depth=6, learning_rate=0.1,
                         random_state=0).fit(X, (y > np.median(y)).astype(int))


def better(direction, a, b):
    """a is at least as good as b."""
    return a >= b if direction == "max" else a <= b


class Run:
    """One search, polled every `chunk` steps.

    A target is first met in some chunk: all solutions that meet it were
    found in that chunk, and they are a prefix of the best-first sorted
    solution list, so the minimum Solution.time over that prefix is the
    exact time it was first met.
    """

    def __init__(self, at, box, direction, opts, max_memory):
        config = Config(H[direction])
        config.max_memory = max_memory
        for attr, value in opts.items():
            setattr(config, attr, value)
        self.direction = direction
        self.search = config.get_search(at, box)
        self.targets = {}   # name -> target output
        self.found = {}     # name -> time

    def add_target(self, name, target):
        self.targets[name] = target
        self.found[name] = float("nan")

    def _check_targets(self):
        s = self.search
        n = s.num_solutions()
        if n == 0:
            return
        best = s.get_solution(0).output
        for name, target in self.targets.items():
            if not math.isnan(self.found[name]) or not better(self.direction, best, target):
                continue
            t = math.inf
            for i in range(n):
                sol = s.get_solution(i)
                if not better(self.direction, sol.output, target):
                    break
                t = min(t, sol.time)
            self.found[name] = t

    def run(self, timeout, chunk):
        s = self.search
        t0 = time.perf_counter()
        while True:
            reason = s.steps(chunk)
            self._check_targets()
            if s.is_optimal() or reason in (StopReason.NO_MORE_OPEN,
                                            StopReason.OUT_OF_MEMORY):
                break
            if time.perf_counter() - t0 > timeout:
                reason = StopReason.OUT_OF_TIME
                break
        self.time = time.perf_counter() - t0
        self.status = "opt" if s.is_optimal() else str(reason).split(".")[-1]
        self.best = s.get_solution(0).output if s.num_solutions() > 0 else math.nan
        return self


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["rf", "xgb", "xgbc"], default="xgbc")
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--radius", type=float, default=0.3)
    parser.add_argument("--points", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="seconds per measured run")
    parser.add_argument("--ref-timeout", type=float, default=30.0,
                        help="seconds for the best-first reference run")
    parser.add_argument("--frac", type=float, default=0.5,
                        help="threshold: pred + frac * (opt - pred)")
    parser.add_argument("--settings", nargs="+", default=None)
    parser.add_argument("--tols", type=float, nargs="+", default=None)
    parser.add_argument("--chunk", type=int, default=20,
                        help="steps between polls")
    parser.add_argument("--max-memory-gb", type=float, default=2.0)
    args = parser.parse_args()

    settings = args.settings or DEFAULT_SETTINGS[args.model]
    tols = args.tols or DEFAULT_TOLS[args.model]
    relative = args.model != "xgbc"
    max_memory = int(args.max_memory_gb * 1024**3)

    X, y = make_friedman1(n_samples=5000, n_features=10, noise=1.0,
                          random_state=0)
    rng = np.random.default_rng(1)
    points = X[rng.choice(len(X), args.points, replace=False)]
    at = veritas.get_addtree(get_model(args.model, args.trees, X, y), silent=True)

    def tol_target(direction, opt, tol):
        slack = tol * abs(opt) if relative else tol
        return opt - slack if direction == "max" else opt + slack

    def loss(direction, opt, value):
        diff = opt - value if direction == "max" else value - opt
        return diff / abs(opt) if relative else diff

    print("model,dir,point,setting,status,steps,us_per_step,pred,opt,ref_proven,"
          "t_first," + ",".join(f"t_tol{t:.3g}" for t in tols)
          + ",t_thr,t_flip,loss", flush=True)
    for direction in ["max", "min"]:
        for pi, x in enumerate(points):
            box = [(i, Interval(v - args.radius, v + args.radius))
                   for i, v in enumerate(x)]
            pred = float(np.asarray(at.eval(x.reshape(1, -1))).ravel()[0])

            # The targets need the optimum: run the reference first.
            ref = Run(at, box, direction, {"focal_eps": 1.0}, max_memory)
            ref.run(args.ref_timeout, chunk=1000)
            opt, proven = ref.best, ref.status == "opt"
            del ref.search

            measured = []
            for st in settings:
                r = Run(at, box, direction, parse_setting(st), max_memory)
                r.add_target("first", -math.inf if direction == "max" else math.inf)
                for tol in tols:
                    r.add_target(f"tol{tol}", tol_target(direction, opt, tol))
                r.add_target("thr", pred + args.frac * (opt - pred))
                flips = (args.model == "xgbc" and pred != 0
                         and (opt < 0) != (pred < 0))
                if flips:
                    r.add_target("flip", 0.0)
                r.run(args.timeout, args.chunk)
                measured.append((st, r))

            if not proven:
                bests = [r.best for _, r in measured if not math.isnan(r.best)]
                if bests:
                    opt = max(bests + [opt]) if direction == "max" else min(bests + [opt])

            for st, r in measured:
                steps = r.search.stats.num_steps
                cols = [r.found["first"]] + [r.found[f"tol{t}"] for t in tols] \
                    + [r.found["thr"], r.found.get("flip", math.nan),
                       loss(direction, opt, r.best)]
                print(f"{args.model},{direction},{pi},\"{st}\",{r.status},{steps},"
                      f"{1e6 * r.time / max(steps, 1):.2f},{pred:.4f},{opt:.4f},"
                      f"{int(proven)}," + ",".join(f"{c:.4f}" for c in cols),
                      flush=True)
                del r.search


if __name__ == "__main__":
    main()
