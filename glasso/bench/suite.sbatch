#!/bin/bash
#SBATCH --job-name=glasso-bench
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-6
#
# One problem per array task; each solver gets the same cores.

set -euo pipefail

ROOT=/blue/fairbanksj/rsamuelson/lasso
HERE=$ROOT/CliqueTrees.jl/glasso
PROBLEMS=(
    "chain chain 10000"
    "grid2 grid2 100"
    "grid3 grid3 22"
    "cluster cluster 10000 50 5"
    "ffr7 suitesparse VDOL freeFlyingRobot_7"
    "cryg10000 suitesparse Bai cryg10000"
    "epb1 suitesparse Averous epb1"
)

read -r NAME SPEC <<< "${PROBLEMS[$SLURM_ARRAY_TASK_ID]}"
DIR=$ROOT/problems/$NAME
T=$SLURM_CPUS_PER_TASK

export JULIA_NUM_THREADS=$T
export OPENBLAS_NUM_THREADS=$T
export OMP_NUM_THREADS=$T
export SQUIC_LIB_PATH=$ROOT/libSQUIC/precompiled/x86_64-Linux
PY=$ROOT/pyenv/bin/python

cd "$HERE"
echo "== $NAME ($SPEC) on $(hostname), $T threads"

[ -f "$DIR/meta.toml" ] || julia --project=. bench/gen.jl "$DIR" $SPEC
cat "$DIR/meta.toml"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/ours-t$T" --tol 1e-7
$PY bench/run_squic.py "$DIR" "$DIR/squic-default-t$T" --tol 1e-3
$PY bench/run_squic.py "$DIR" "$DIR/squic-tight-t$T" --tol 1e-7 --tol-inv 1e-7

julia --project=. bench/check.jl "$DIR" "$DIR/ours-t$T" "$DIR/squic-default-t$T" "$DIR/squic-tight-t$T"
