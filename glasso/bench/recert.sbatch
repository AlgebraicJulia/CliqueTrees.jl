#!/bin/bash
#SBATCH --job-name=glasso-recert
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2
#
# Polished solver only, on problems already generated (certificate rework).

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2-224 grid2-316 juba40k)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=16

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T

cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish2-p$T" --polish
julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish2bt-p$T" --polish --band-tight-only
julia --project=. bench/check.jl "$DIR" "$DIR/polish2-p$T" "$DIR/polish2bt-p$T"
