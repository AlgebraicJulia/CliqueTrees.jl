#!/bin/bash
#SBATCH --job-name=glasso-v6
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-7
#
# Relaxed supernodes: plain and exact (no per-round band screening, band
# certificate). Fill-heavy problems also get the exact solver without
# relaxation under the same settings, for comparison.

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2-224 grid2-316 juba40k hcircuit epb1 grid3-37 cluster-50k bayer01)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
DIR=$ROOT/problems/$NAME
T=16
export JULIA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/plainrelax-p$T" --relax
julia --project=. bench/run_ours.jl "$DIR" "$DIR/v6-p$T" --polish --no-band-solves --relax
RES=("$DIR/plainrelax-p$T" "$DIR/v6-p$T")

case $NAME in
    grid3-37|cluster-50k|bayer01)
        julia --project=. bench/run_ours.jl "$DIR" "$DIR/v6norelax-p$T" --polish --no-band-solves
        RES+=("$DIR/v6norelax-p$T");;
esac

julia --project=. bench/check.jl "$DIR" "${RES[@]}"
