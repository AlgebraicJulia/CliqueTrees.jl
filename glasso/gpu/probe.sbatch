#!/bin/bash
#SBATCH --job-name=glasso-gpuprobe
#SBATCH --account=fairbanksj
#SBATCH --qos=fairbanksj
#SBATCH --partition=hpg-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd /blue/fairbanksj/rsamuelson/lasso/CliqueTrees.jl/glasso
nvidia-smi --query-gpu=name,memory.total --format=csv
julia --project=gpu gpu/probe.jl
