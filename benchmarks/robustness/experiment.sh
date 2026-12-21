#!/bin/bash
# Run an experiment on the remote machine: write its results to fast scratch
# storage, then copy them to the network store.
#
#     benchmarks/robustness/experiment.sh BENCHMARK NAME [options] [-- make_commands options]
#
# BENCHMARK is robustness or multiclass; NAME names the run's files. Options:
#
#     --jobs N          parallel jobs (default: the number of physical cores)
#     --results DIR     results folder below BENCHMARK/ (default: results),
#                       e.g. results/focal for the focal sweep
#     --dry-run         write the commands file and stop
#
# Everything after -- goes to benchmarks/BENCHMARK/make_commands.py, except
# --results, which this script sets. Example, the focal sweep:
#
#     benchmarks/robustness/experiment.sh robustness focal --results results/focal \
#         -- --configs focal-sweep --budgets 0.5,2,10 --datasets mnist,f-mnist,mnist2v6,webspam
#
# Reads two environment variables, checked before anything runs:
#
#     PINAC_SCRATCH  fast local storage: the jobs write here (required)
#     PINAC_STORE    the network drive: the run is copied here when it ends
#                    (optional: if unset, a message says so and the results
#                    stay in PINAC_SCRATCH)
#
# Both are laid out like build/: the run writes
#
#     $PINAC_SCRATCH/BENCHMARK/commands-NAME.txt
#     $PINAC_SCRATCH/BENCHMARK/joblog-NAME.txt
#     $PINAC_SCRATCH/BENCHMARK/DIR/...            (make_commands.py's files)
#
# and then copies $PINAC_SCRATCH/BENCHMARK/ to $PINAC_STORE/BENCHMARK/, also
# when some jobs failed; remote.sh --pull fetches from there. The copy adds
# and overwrites files but deletes none, in the store or in scratch. Running
# the same NAME again resumes: parallel --resume skips the jobs in the
# joblog. The query benchmark (--queries-ref) reads its reference run from
# scratch; copy it there from the store first if scratch was cleared.
#
# The jobs run from the repository root, with the versions in build/versions
# and the models in build/BENCHMARK/models of this checkout.
set -euo pipefail

usage() {
    sed -n '2,44p' "$0"
    exit 1
}

die() {
    echo "error: $*" >&2
    exit 1
}

[ $# -ge 2 ] || usage
BENCH=$1
NAME=$2
shift 2
case $BENCH in
    robustness | multiclass) ;;
    *) die "BENCHMARK must be robustness or multiclass, got '$BENCH'" ;;
esac
case $NAME in
    "" | -* | */*) die "NAME must be a plain name, got '$NAME'" ;;
esac

JOBS=
SUBDIR=results
DRY_RUN=0
while [ $# -gt 0 ]; do
    case $1 in
        --jobs) [ $# -ge 2 ] || usage; JOBS=$2; shift 2 ;;
        --results) [ $# -ge 2 ] || usage; SUBDIR=${2%/}; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --) shift; break ;;
        *) usage ;;
    esac
done
for arg in "$@"; do
    case $arg in
        --results | --results=*) die "set the results folder with this script's --results, before --" ;;
    esac
done

# Check the environment before any job runs.
[ -n "${PINAC_SCRATCH:-}" ] || die "PINAC_SCRATCH is not set (fast local storage for the results)"
SCRATCH=${PINAC_SCRATCH%/}/$BENCH
mkdir -p "$SCRATCH" || die "cannot create $SCRATCH"
DIRS=("$SCRATCH")
if [ -n "${PINAC_STORE:-}" ]; then
    STORE=${PINAC_STORE%/}/$BENCH
    [ -d "$PINAC_STORE" ] || die "PINAC_STORE=$PINAC_STORE is not a directory"
    mkdir -p "$STORE" || die "cannot create $STORE"
    DIRS+=("$STORE")
    command -v rsync > /dev/null || die "rsync is not installed"
else
    STORE=
    echo "note: PINAC_STORE is not set: the results will not be copied to the network drive and stay in $SCRATCH" >&2
fi
for dir in "${DIRS[@]}"; do
    probe=$(mktemp "$dir/.write-test.XXXXXX") || die "cannot write to $dir"
    rm -f "$probe"
done
command -v parallel > /dev/null || die "GNU parallel is not installed"

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"
PYTHON=${PYTHON:-python}
if [ -z "$JOBS" ]; then
    JOBS=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
fi

COMMANDS=$SCRATCH/commands-$NAME.txt
JOBLOG=$SCRATCH/joblog-$NAME.txt
"$PYTHON" "benchmarks/$BENCH/make_commands.py" --results "$SCRATCH/$SUBDIR" "$@" > "$COMMANDS"
echo "$(wc -l < "$COMMANDS") jobs in $COMMANDS; results in $SCRATCH/$SUBDIR"
if [ "$DRY_RUN" = 1 ]; then
    exit 0
fi

echo "running with $JOBS jobs; joblog $JOBLOG"
status=0
parallel --jobs "$JOBS" --joblog "$JOBLOG" --resume < "$COMMANDS" || status=$?
if [ "$status" != 0 ]; then
    echo "warning: parallel exited with $status (failed jobs, see $JOBLOG); copying the results anyway" >&2
fi

if [ -z "$STORE" ]; then
    echo "note: PINAC_STORE is not set: no copy; the results stay in $SCRATCH" >&2
    exit "$status"
fi
echo "copying $SCRATCH/ to $STORE/"
rsync -a "$SCRATCH/" "$STORE/" || die "copy to $STORE failed; the results are still in $SCRATCH"
echo "done: $STORE"
exit "$status"
