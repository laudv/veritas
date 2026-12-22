#!/bin/bash
# Copy the repository to a remote machine and fetch the results, with rsync.
#
#     benchmarks/remote.sh --push [--dry-run]
#     benchmarks/remote.sh --pull [--dry-run]
#
# The remote location comes from the environment variable PINAC, an rsync
# destination of the form [user@]host:path, e.g.
#
#     export PINAC=me@server.example.org:repos/veritas
#
# The remote path must be a clone of the GitHub repository, made once with
#
#     git clone --recurse-submodules https://github.com/laudv/veritas.git
#
# --push  uploads the working tree over that clone: sources and the
#         benchmark scripts (the models are trained on the remote with
#         benchmarks/models.py, in $PINAC_SCRATCH/models). The .git
#         folders and the submodules in lib/ stay local: the clone has its own history, from which
#         build_version.sh exports revisions (git fetch there for newer
#         commits), and its own submodules (git submodule update there if a
#         commit changes them). Build outputs, virtual environments (venv,
#         .venv, .nox), the 2021 data and pickles (tests/data,
#         tests/experiments; already converted) and local files (paper/,
#         scratch/, .claude/, CLAUDE.md) stay local too.
# --pull  downloads the results and the job logs of the benchmarks into
#         build/BENCHMARK/results and build/BENCHMARK/*joblog*.txt, for
#         BENCHMARK robustness, multiclass, counterfactuals and
#         optimization. On the remote host they are read from the folder
#         PINAC_STORE, where experiment.sh copies them, laid out like
#         build/ (BENCHMARK/results, joblogs). Set PINAC_STORE here to the same
#         path as on the remote (--pull stops if it is not set), or to
#         <remote path>/build to pull from the clone.
#
# Neither direction deletes files at the destination.
set -euo pipefail

usage() {
    sed -n '2,35p' "$0"
    exit 1
}

[ $# -ge 1 ] || usage
MODE=$1
shift
RSYNC_OPTS=(-az --info=stats1,progress2)
for arg in "$@"; do
    case $arg in
        --dry-run) RSYNC_OPTS+=(--dry-run -v) ;;
        *) usage ;;
    esac
done

if [ -z "${PINAC:-}" ]; then
    echo "error: set PINAC to the remote location, e.g. export PINAC=user@host:path/to/veritas" >&2
    exit 1
fi
case $PINAC in
    *:*) ;;
    *) echo "error: PINAC must be [user@]host:path, got '$PINAC'" >&2; exit 1 ;;
esac
REMOTE=${PINAC%/}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)

case $MODE in
    --push)
        host=${REMOTE%%:*}
        path=${REMOTE#*:}
        if ! ssh "$host" test -d "${path:-.}/.git"; then
            echo "error: $REMOTE is not a git clone; clone the repository there first" >&2
            exit 1
        fi
        if [ -z "$(git -C "$ROOT" branch -r --contains HEAD)" ]; then
            echo "warning: HEAD is not on any remote branch; build_version.sh on the remote cannot build it" >&2
        fi
        rsync "${RSYNC_OPTS[@]}" \
            --filter='- .git' \
            --filter='- /lib/' \
            --filter='- /build/' \
            --filter='- /build_*/' \
            --filter='- /manual_build*/' \
            --filter='- /_skbuild/' \
            --filter='- /paper/' \
            --filter='- /dist/' \
            --filter='- /compile_commands.json' \
            --filter='- /tests/data/' \
            --filter='- /tests/experiments/' \
            --filter='- /scratch/' \
            --filter='- /.claude/' \
            --filter='- /CLAUDE.md' \
            --filter='- venv/' \
            --filter='- .venv/' \
            --filter='- .nox/' \
            --filter='- __pycache__/' \
            --filter='- *.egg-info/' \
            --filter='- *.so' \
            --filter='- .cache/' \
            "$ROOT/" "$REMOTE/"
        ;;
    --pull)
        if [ -z "${PINAC_STORE:-}" ]; then
            echo "error: set PINAC_STORE to the results folder on the remote host, as set there for experiment.sh" >&2
            exit 1
        fi
        RESULTS=${PINAC_STORE%/}
        mkdir -p "$ROOT/build"
        rsync "${RSYNC_OPTS[@]}" \
            --filter='+ /robustness/' \
            --filter='+ /robustness/results/***' \
            --filter='+ /robustness/*joblog*.txt' \
            --filter='+ /multiclass/' \
            --filter='+ /multiclass/results/***' \
            --filter='+ /multiclass/*joblog*.txt' \
            --filter='+ /counterfactuals/' \
            --filter='+ /counterfactuals/results/***' \
            --filter='+ /counterfactuals/*joblog*.txt' \
            --filter='+ /optimization/' \
            --filter='+ /optimization/results/***' \
            --filter='+ /optimization/*joblog*.txt' \
            --filter='- *' \
            "${REMOTE%%:*}:$RESULTS/" "$ROOT/build/"
        ;;
    *) usage ;;
esac
