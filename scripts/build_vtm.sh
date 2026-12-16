#!/usr/bin/env bash
# Build the VVC reference software VTM-23.5 (EncoderApp / DecoderApp) for the VVC Intra baseline.
# Needs git, cmake (>= 3.13) and a C++17 compiler (g++ / clang++).  Output: third_party/vtm/{EncoderApp,DecoderApp,encoder_intra_vtm.cfg}
# (or $BCSG_VTM_DIR).  Usage: bash scripts/build_vtm.sh [jobs]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${BCSG_VTM_DIR:-$PWD/third_party/vtm}; SRC=${VTM_SRC:-$PWD/third_party/VVCSoftware_VTM}; TAG=VTM-23.5
mkdir -p "$OUT" "$(dirname "$SRC")"
[[ -d "$SRC" ]] || git clone --depth 1 --branch "$TAG" https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM.git "$SRC"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release ${CMAKE_EXTRA:-}
cmake --build "$SRC/build" -j "${1:-8}" --target EncoderApp DecoderApp
cp "$SRC"/bin/*/release/EncoderApp "$SRC"/bin/*/release/DecoderApp "$OUT"/ 2>/dev/null || cp "$SRC"/bin/*/*/*/release/{EncoderApp,DecoderApp} "$OUT"/
cp "$SRC/cfg/encoder_intra_vtm.cfg" "$OUT"/
"$OUT/EncoderApp" --version 2>/dev/null | head -3 || true
echo "VTM installed in $OUT (export BCSG_VTM_DIR=$OUT if not the default)"
