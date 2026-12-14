#!/bin/bash
# Build cubins for both targets (run on a Linux box with nvcc >= 12.9 (needed for sm_120a)). Strict: no --use_fast_math.
set -e; cd "$(dirname "$0")"
nvcc -O3 -cubin -arch=sm_80 -o kernels/fi_sm80.cubin kernels/fi_kernels.cu -Xptxas -v 2> kernels/ptxas_sm80.txt
nvcc -O3 -cubin -gencode arch=compute_120a,code=sm_120a -o kernels/fi_sm120a.cubin kernels/fi_kernels.cu -Xptxas -v 2> kernels/ptxas_sm120a.txt
grep -E "spill|Used [0-9]+ registers" kernels/ptxas_sm80.txt | head -40
echo "cubins ok"
