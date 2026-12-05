#!/bin/bash
#SBATCH --job-name=diag_xfer_pairs
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
source .venv/bin/activate

python scripts/diagnose_transfer_and_pairs.py
