#!/bin/bash
#SBATCH --job-name=glasso-h2h2
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96gb
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-13
#
# Multithreaded head-to-head, all solvers back to back on the same node:
# Sojoudi (plain), box (uncertified), SQUIC 1e-3 (default tolerance).
# Accuracy is scored afterwards (not timed).

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2 cryg10000 ffr7 epb1 grid3 cluster grid2-224 grid2-316 juba40k hcircuit grid3-37 cluster-50k bayer01 chain)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
DIR=$ROOT/problems/$NAME
T=16
export JULIA_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T OMP_NUM_THREADS=$T
export SQUIC_LIB_PATH=$ROOT/libSQUIC/precompiled/x86_64-Linux
PY=$ROOT/pyenv/bin/python
cd "$ROOT/CliqueTrees.jl/glasso"
echo "== $NAME on $(hostname)"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/h2-plain"
julia --project=. bench/run_ours.jl "$DIR" "$DIR/h2-box" --box
timeout 14400 $PY bench/run_squic.py "$DIR" "$DIR/h2-squic3" --tol 1e-3 || echo "SQUIC 1e-3 did not finish"

RES=()
for r in h2-plain h2-box h2-squic3; do
    [ -f "$DIR/$r/result.toml" ] && RES+=("$DIR/$r")
done
julia --project=. bench/check.jl "$DIR" "${RES[@]}"
