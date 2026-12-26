#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

CXX="${CXX:-g++}"
TRACE_FLAGS=(-O3 -std=c++17 -shared -fPIC)
FLAGS=(-O3 -std=c++17 -shared -fPIC)

# Enable OpenMP when supported by the compiler.
OMP_DESC="off"
if printf 'int main() { return 0; }\n' | "$CXX" -x c++ -fopenmp - -o /dev/null 2>/dev/null; then
  FLAGS+=(-fopenmp)
  OMP_DESC="on"
fi

# On x86-64, let -march=native enable AVX-512F/BW only when supported by the host CPU.
# Set BIFOCAL_PORTABLE=1 to skip -march=native and build portable scalar kernels.
SIMD_DESC="portable"
ARCH="$(uname -m)"
if [[ "${BIFOCAL_PORTABLE:-0}" != "1" && ( "$ARCH" == "x86_64" || "$ARCH" == "amd64" ) ]]; then
  FLAGS+=(-march=native)
  DEFINES="$("$CXX" -march=native -dM -E - </dev/null 2>/dev/null || true)"
  if printf '%s\n' "$DEFINES" | grep -q '__AVX512F__' && printf '%s\n' "$DEFINES" | grep -q '__AVX512BW__'; then
    SIMD_DESC="native+avx512"
  else
    SIMD_DESC="native"
  fi
fi

"$CXX" "${FLAGS[@]}" sw_batch.cpp -o libbifocal_sw_batch.so
"$CXX" "${TRACE_FLAGS[@]}" sw_traceback.cpp -o libbifocal_sw_traceback.so
"$CXX" "${FLAGS[@]}" prefilter.cpp -o libbifocal_prefilter.so

echo "[Bifocal] Built C++ libraries in $DIR (arch=$ARCH, omp=$OMP_DESC, simd=$SIMD_DESC)."
