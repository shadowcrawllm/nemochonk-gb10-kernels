#!/bin/bash
# Builds the output sieve. Usage: build.sh [K:M]   default 32:1536 (what we run). 0:3072 needs no directions file.
cd "$(dirname "$0")" || exit 1; F=${1:-32:1536}
"${NVCC:-nvcc}" -O3 -std=c++17 -shared -Xcompiler -fPIC -gencode arch=compute_121a,code=sm_121a -DGX_K="${F%%:*}" -DGX_M="${F##*:}" -DGX_ENG=1 -o _sieb_C.so output_sieve.cu && echo "built $PWD/_sieb_C.so ($F)"
