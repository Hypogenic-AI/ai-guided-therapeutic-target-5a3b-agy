#!/bin/bash
#SBATCH --job-name=build_features
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ) | PWD: $PWD"
"$PWD/.venv/bin/python" -u src/build_features.py
echo "Finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
