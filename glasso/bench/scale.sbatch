#!/bin/bash
#SBATCH --job-name=glasso-scale
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --partition=hpg-milan
#SBATCH --mem=200gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-6
#
# Scaling study, n ≈ 5×10⁴ – 10⁵: one exclusive node per problem, 16 threads
# per solver. SQUIC (default tolerance only) is capped at 2 hours.

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
PROBLEMS=(
    "grid2-224 grid2 224"
    "grid2-316 grid2 316"
    "grid3-37 grid3 37"
    "cluster-50k cluster 50000 250 5"
    "juba40k suitesparse Rommes juba40k"
    "bayer01 suitesparse Grund bayer01"
    "hcircuit suitesparse Hamm hcircuit"
)

read -r NAME SPEC <<< "${PROBLEMS[$SLURM_ARRAY_TASK_ID]}"
DIR=$ROOT/problems/$NAME
T=16
TAG=x$T

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T
export OMP_NUM_THREADS=$T
export SQUIC_LIB_PATH=$ROOT/libSQUIC/precompiled/x86_64-Linux
PY=$ROOT/pyenv/bin/python

cd "$ROOT/CliqueTrees.jl/glasso"
echo "== $NAME ($SPEC) on $(hostname)"

[ -f "$DIR/meta.toml" ] || JULIA_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 julia --project=. bench/gen.jl "$DIR" $SPEC
cat "$DIR/meta.toml"

taskset -c 0-$((T - 1)) julia --project=. bench/run_ours.jl "$DIR" "$DIR/ours-$TAG"
taskset -c 0-$((T - 1)) julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish-$TAG" --polish
timeout 7200 taskset -c 0-$((T - 1)) $PY bench/run_squic.py "$DIR" "$DIR/squic-default-$TAG" --tol 1e-3 || echo "SQUIC did not finish"

RES=("$DIR/ours-$TAG" "$DIR/polish-$TAG")
[ -f "$DIR/squic-default-$TAG/result.toml" ] && RES+=("$DIR/squic-default-$TAG")
julia --project=. -t 64 bench/check.jl "$DIR" "${RES[@]}"
