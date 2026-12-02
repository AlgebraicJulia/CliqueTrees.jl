#!/bin/bash
#SBATCH --job-name=glasso-kernels
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Factorization throughput: CliqueTrees vs CHOLMOD on the estimates.

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
P=$ROOT/problems
export JULIA_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd "$ROOT/CliqueTrees.jl/glasso"

for pr in grid2-316/polish2-p16 juba40k/polish3-p16 hcircuit/polish-p16 grid3-37/polish3-p16 cluster-50k/polish3-p16 bayer01/polish-p16; do
    julia --project=. bench/kernels.jl "$P/${pr%%/*}" "$P/$pr"
done
