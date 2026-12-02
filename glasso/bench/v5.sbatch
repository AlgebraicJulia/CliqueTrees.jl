#!/bin/bash
#SBATCH --job-name=glasso-v5
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-4
#
# Band certificate (no second covariance pass), with and without per-round
# band screening.

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2-224 grid2-316 juba40k hcircuit epb1)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=16
export JULIA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/v5-p$T" --polish
julia --project=. bench/run_ours.jl "$DIR" "$DIR/v5nb-p$T" --polish --no-band-solves
julia --project=. bench/check.jl "$DIR" "$DIR/v5-p$T" "$DIR/v5nb-p$T"
