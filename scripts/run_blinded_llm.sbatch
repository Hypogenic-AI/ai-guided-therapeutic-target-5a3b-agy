#!/bin/bash
#SBATCH --job-name=blinded_llm
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --exclude=g003
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export HF_HOME="$PWD/datasets/hf_cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME"

echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ) | PWD: $PWD"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "Step 1: Testing torch+transformers import..."
"$PWD/.venv/bin/python" -u -c "import time; t=time.time(); import torch; print(f'torch {torch.__version__} cuda={torch.cuda.is_available()} in {time.time()-t:.1f}s', flush=True); import transformers; print(f'transformers {transformers.__version__} in {time.time()-t:.1f}s', flush=True)"
echo "Step 2: Running src/run_blinded_llm.py..."
"$PWD/.venv/bin/python" -u src/run_blinded_llm.py
echo "Finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
