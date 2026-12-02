#!/bin/bash
#SBATCH --job-name=glasso-v8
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
# Paired comparison on the same node: box-constrained dual vs the
# sign-correction loop (both: relaxed supernodes, band certificate).

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2-224 grid2-316 juba40k hcircuit epb1 grid3-37 cluster-50k bayer01)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=16
export JULIA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
cd "$ROOT/CliqueTrees.jl/glasso"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/box8-p$T" --box
julia --project=. bench/run_ours.jl "$DIR" "$DIR/loop8-p$T" --polish
julia --project=. bench/check.jl "$DIR" "$DIR/box8-p$T" "$DIR/loop8-p$T"
