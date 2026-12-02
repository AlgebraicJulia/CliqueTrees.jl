#!/bin/bash
#SBATCH --job-name=glasso-single
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=48gb
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-7
#
# Single-threaded comparison: Sojoudi (plain), box (uncertified), SQUIC at
# tolerance 1e-3 and 1e-7. Accuracy is scored afterwards (not timed).

set -euo pipefail
ROOT=/blue/fairbanksj/rsamuelson/lasso
NAMES=(grid2 cryg10000 ffr7 epb1 grid3 cluster juba40k grid2-224)
DIR=$ROOT/problems/${NAMES[$SLURM_ARRAY_TASK_ID]}
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SQUIC_LIB_PATH=$ROOT/libSQUIC/precompiled/x86_64-Linux
PY=$ROOT/pyenv/bin/python
cd "$ROOT/CliqueTrees.jl/glasso"
echo "== ${NAMES[$SLURM_ARRAY_TASK_ID]} on $(hostname)"

julia --project=. bench/run_ours.jl "$DIR" "$DIR/s1-plain"
julia --project=. bench/run_ours.jl "$DIR" "$DIR/s1-box" --box
timeout 14400 $PY bench/run_squic.py "$DIR" "$DIR/s1-squic3" --tol 1e-3 || echo "SQUIC 1e-3 did not finish"
timeout 14400 $PY bench/run_squic.py "$DIR" "$DIR/s1-squic7" --tol 1e-7 --tol-inv 1e-7 || echo "SQUIC 1e-7 did not finish"

RES=()
for r in s1-plain s1-box s1-squic3 s1-squic7; do
    [ -f "$DIR/$r/result.toml" ] && RES+=("$DIR/$r")
done
julia --project=. bench/check.jl "$DIR" "${RES[@]}"
