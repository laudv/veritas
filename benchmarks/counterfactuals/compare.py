"""Compare counterfactual runs (outputs of run.py), per dataset.

    R=build/counterfactuals/results/normality-1.025
    python benchmarks/counterfactuals/compare.py clf="$R/v1inc-clf-best-*.jsonl" \\
        iforest="$R/v1inc-if-best-*.jsonl"

Each argument is NAME=GLOB[,GLOB...]; compare runs of one normality
factor (make_commands.py's normality-<factor> folders). The queries (dataset, example)
present in every run are compared; the first run is the base. Per dataset
and run (see common.answers_table):

- n: queries; sat, unsat, oom, timeout: the answers within the last
  checkpoint;
- <=<s>s: the share of queries answered (sat or unsat) within each
  checkpoint;
- t_med: the median time of the answered queries;
- vs base: the base's time over this run's, summed over the queries both
  answered (> 1: faster than the base);
- wrong: queries whose answer contradicts another run's (sat vs unsat), or
  whose sat example is not a counterfactual (not verified).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402  (benchmarks/common.py)
import run  # noqa: E402

KEY = ["dataset", "example"]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    print("\n".join(common.answers_table(common.load_runs(sys.argv[1:], run.load_results, KEY), KEY, "dataset")))
