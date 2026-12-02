#!/bin/bash
#SBATCH --job-name=glasso-clean
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --partition=hpg-milan
#SBATCH --mem=64gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#
# Clean timing run: one exclusive node, every solver on every problem
# sequentially, 16 threads each.

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
T=16
TAG=x$T

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T
export OMP_NUM_THREADS=$T
export SQUIC_LIB_PATH=$ROOT/libSQUIC/precompiled/x86_64-Linux
PY=$ROOT/pyenv/bin/python

cd "$ROOT/CliqueTrees.jl/glasso"
lscpu | grep -E "Model name|^CPU\(s\)"

for NAME in chain grid2 cryg10000 ffr7 grid3 cluster epb1; do
    DIR=$ROOT/problems/$NAME
    echo "== $NAME"
    taskset -c 0-$((T - 1)) julia --project=. bench/run_ours.jl "$DIR" "$DIR/ours-$TAG"
    taskset -c 0-$((T - 1)) julia --project=. bench/run_ours.jl "$DIR" "$DIR/polish-$TAG" --polish
    taskset -c 0-$((T - 1)) $PY bench/run_squic.py "$DIR" "$DIR/squic-default-$TAG" --tol 1e-3
    taskset -c 0-$((T - 1)) $PY bench/run_squic.py "$DIR" "$DIR/squic-tight-$TAG" --tol 1e-7 --tol-inv 1e-7
    julia --project=. -t 32 bench/check.jl "$DIR" "$DIR/ours-$TAG" "$DIR/polish-$TAG" "$DIR/squic-default-$TAG" "$DIR/squic-tight-$TAG"
done
