#!/bin/bash
#SBATCH --job-name=step_a2_dossiers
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

echo "=== 1. Sync autoresearch_iterations.json with updated transfer metrics ==="
python - <<'PY'
import json
from pathlib import Path
abl = json.loads(Path("results/ablation_results.json").read_text())
f = abl["ablations"]["full_ai_guided"]
auto = json.loads(Path("results/autoresearch_iterations.json").read_text())
auto[-1]["metrics"].update({
    "cross_disease_transfer_auprc": f["cross_disease_transfer_auprc"],
    "transfer_asthma_to_atopic_dermatitis_auprc": f["transfer_asthma_to_atopic_dermatitis_auprc"],
    "transfer_asthma_to_atopic_dermatitis_auroc": f["transfer_asthma_to_atopic_dermatitis_auroc"],
    "transfer_atopic_dermatitis_to_asthma_auprc": f["transfer_atopic_dermatitis_to_asthma_auprc"],
    "transfer_atopic_dermatitis_to_asthma_auroc": f["transfer_atopic_dermatitis_to_asthma_auroc"],
})
Path("results/autoresearch_iterations.json").write_text(json.dumps(auto, indent=2))
print("Updated autoresearch_iterations.json iter 5 transfer_auprc =", round(f["cross_disease_transfer_auprc"], 4))
PY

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
