#!/bin/bash
#SBATCH --job-name=glasso-polish
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-5

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2 cryg10000 ffr7 epb1 cluster grid3)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
T=$SLURM_CPUS_PER_TASK

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T

cd "$ROOT/CliqueTrees.jl/glasso"

until [ -f "$DIR/meta.toml" ]; do sleep 60; done

julia --project=. bench/polish.jl "$DIR"
julia --project=. bench/polish.jl "$DIR" --flip
