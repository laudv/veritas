#!/bin/bash
# Build the Python package of a git revision of Veritas into its own folder,
# so that benchmarks can run against several versions side by side.
#
#     benchmarks/robustness/build_version.sh NAME REVISION
#
# Builds REVISION (a tag, branch or commit, e.g. v0.3.1 or HEAD) in Release
# mode into build/versions/NAME. Run a benchmark against it with
#
#     PYTHONPATH=build/versions/NAME/pkg python benchmarks/robustness/...
#
# Uncommitted changes are not included: commit them, or build the working
# tree with `pip install`. Needs cmake, ninja and the repo's submodules.
set -euo pipefail
if [ $# -ne 2 ]; then
    echo "usage: $0 NAME REVISION" >&2
    exit 1
fi
NAME=$1
REV=$2
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PY=${PYTHON:-$(command -v python3)}
OUT=$ROOT/build/versions/$NAME
rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/build" "$OUT/pkg"
git -C "$ROOT" archive "$REV" | tar -x -C "$OUT/src"
# git archive leaves the submodules empty: use the checked-out ones
for sub in "$ROOT"/lib/*/; do
    name=$(basename "$sub")
    rm -rf "$OUT/src/lib/$name"
    ln -s "$sub" "$OUT/src/lib/$name"
done
cmake -S "$OUT/src" -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$PY" -DPYBIND11_PYTHON_EXECUTABLE_LAST="$PY" > "$OUT/cmake.log"
cmake --build "$OUT/build" --target veritas_core > "$OUT/build.log"
cp -r "$OUT/src/src/python/veritas" "$OUT/pkg/"
cp "$OUT"/build/veritas_core*.so "$OUT/pkg/veritas/"
git -C "$ROOT" rev-parse "$REV" > "$OUT/REVISION"
echo "built $NAME ($REV, $(cut -c1-7 "$OUT/REVISION")) in $OUT/pkg"
