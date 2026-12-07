#!/bin/bash
#SBATCH --job-name=blinded_agy_llm
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
ls -d /home/chenhao/.gemini/antigravity-cli || { echo "ERROR: /home/chenhao/.gemini/antigravity-cli not mounted on $(hostname)"; exit 127; }
command -v /net/spaces/scratch/chenhao/bin/agy || exit 127
export PYTHONUNBUFFERED=1
source .venv/bin/activate

python src/run_blinded_llm.py --batch-size 25 --workers 6 --retries 3 --timeout 210 --effort low
