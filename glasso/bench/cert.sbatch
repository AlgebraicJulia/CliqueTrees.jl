#!/bin/bash
#SBATCH --job-name=glasso-cert
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-6
#
# Certified polish, with and without per-round band solves.

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(chain grid2 grid3 cluster ffr7 cryg10000 epb1)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=$SLURM_CPUS_PER_TASK

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T

cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/cert-t$T" --tol 1e-7 --polish
julia --project=. bench/run_ours.jl "$DIR" "$DIR/certnobs-t$T" --tol 1e-7 --polish --no-band-solves
julia --project=. bench/check.jl "$DIR" "$DIR/cert-t$T" "$DIR/certnobs-t$T"
