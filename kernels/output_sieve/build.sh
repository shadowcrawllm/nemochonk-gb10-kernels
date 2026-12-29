#!/bin/bash
# Builds the output sieve. Usage: build.sh [K:M]   default 32:1536 (what we run); 0:3072 needs no directions file.
# OUT = target folder (default: here), NVCC = compiler, ARCH = target (default 121a, see PORTING.md).
SRC=$(cd "$(dirname "$0")" && pwd) || exit 1; F=${1:-32:1536}; OUT=${OUT:-$SRC}; ARCH=${ARCH:-121a}
"${NVCC:-nvcc}" -O3 -std=c++17 -shared -Xcompiler -fPIC -gencode "arch=compute_$ARCH,code=sm_$ARCH" -DGX_K="${F%%:*}" -DGX_M="${F##*:}" -DGX_ENG=1 \
  -o "$OUT/_sieb_C.so" "$SRC/output_sieve.cu" && echo "built $OUT/_sieb_C.so ($F)"
