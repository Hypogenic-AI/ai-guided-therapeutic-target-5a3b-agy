#!/bin/bash
#SBATCH --job-name=smoke_agy_llm
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
ls -d /home/chenhao/.gemini/antigravity-cli || { echo "ERROR: /home/chenhao/.gemini/antigravity-cli not mounted on $(hostname)"; exit 127; }
command -v /net/spaces/scratch/chenhao/bin/agy || exit 127
export PYTHONUNBUFFERED=1
source .venv/bin/activate

echo "=== Tiny connectivity ping (1-line prompt) ==="
time /net/spaces/scratch/chenhao/bin/agy --output-format text --dangerously-skip-permissions --disable-slash-commands --effort low --print-timeout 60s -p "Reply with only: OK"

echo "=== 25-gene smoke batch (effort=low) ==="
python src/run_blinded_llm.py --smoke 25 --batch-size 25 --workers 1 --effort low --timeout 180
