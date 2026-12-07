#!/bin/bash
#SBATCH --job-name=full_ablations_agy
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
source .venv/bin/activate

echo "=== 1. STRICT PROTOCOL VERIFICATION ==="
python src/verify_protocol.py
cat results/protocol_verification.json

echo "=== 2. FULL MODALITY ABLATIONS & LLM HEAD-TO-HEAD ==="
python src/run_iterations_and_ablations.py

echo "=== 3. UPDATED results/metrics.json ==="
cat results/metrics.json
