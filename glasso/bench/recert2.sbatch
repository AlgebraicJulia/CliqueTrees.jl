#!/bin/bash
#SBATCH --job-name=glasso-recert2
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-3
#
# Polished solver only, on problems already generated (certificate rework).

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid3-37 cluster-50k grid2-224 juba40k)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=16

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T

cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish3-p$T" --polish
julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish3bt-p$T" --polish --band-tight-only
julia --project=. bench/check.jl "$DIR" "$DIR/polish3-p$T" "$DIR/polish3bt-p$T"
