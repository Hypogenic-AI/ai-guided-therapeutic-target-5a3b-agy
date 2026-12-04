#!/bin/bash
#SBATCH --job-name=step_a_scoring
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

echo "=== 1. Update Domain-Invariant Cross-Disease Transfer Metrics & Bootstrap ==="
python scripts/update_transfer_metrics.py

echo "=== 2. Score & Export All Prospective Candidate Tables (Offline Mode) ==="
python src/generate_dossiers.py --offline

echo "=== 3. Verify DANDELIONdev2 Python Stage 2 Port Parity ==="
python - <<'PY'
import json
from pathlib import Path
from src.dandelion_port import verify_toy_example_parity
res = verify_toy_example_parity(Path("code/DANDELIONdev2/data/toy_gene_example.rda"))
Path("results/dandelion_port_parity.json").write_text(json.dumps(res, indent=2))
print("DANDELION port parity:", json.dumps({k: v for k, v in res.items() if k != "top_mdact_pairs"}, indent=2))
PY
