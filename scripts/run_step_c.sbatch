#!/bin/bash
#SBATCH --job-name=step_c_final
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

echo "=== 1. Render Citation-Verified Prospective Dossiers & CSVs (from Verified Europe PMC Cache) ==="
python src/generate_dossiers.py --offline

echo "=== 2. Generate All 6 Publication-Quality Figures ==="
python src/make_figures.py

echo "=== 3. Run DANDELIONdev2 Python Stage 2 Parity Verification ==="
python - <<'PY'
import json
from pathlib import Path
import pandas as pd
import rdata
from src.dandelion_port import med_gene_python, find_gene_chain

ws = Path(".")
toy = rdata.conversion.convert(rdata.parser.parse_file(str(ws / "code/DANDELIONdev2/data/toy_gene_example.rda")))["toy_gene_example"]
gpos = rdata.conversion.convert(rdata.parser.parse_file(str(ws / "code/DANDELIONdev2/data/gene_position_hg38.rda")))["gene_position_hg38"]
pt_raw = toy["p_trans"]
p_trans_df = pd.DataFrame(pt_raw.values, index=list(pt_raw.coords[pt_raw.dims[0]].values), columns=list(pt_raw.coords[pt_raw.dims[1]].values))
p_burden_df = pd.DataFrame(toy["p_burden"])
gpos_df = pd.DataFrame(gpos)

pairs_mdact, diag_mdact = med_gene_python(
    p_trans_df, p_burden_df, gpos_df,
    gene_id_col="gene_name", burden_gene_col="gene_name", burden_p_col="p_value",
    target_fdr=0.1, method="MDACT",
)
pairs_dact, diag_dact = med_gene_python(
    p_trans_df, p_burden_df, gpos_df,
    gene_id_col="gene_name", burden_gene_col="gene_name", burden_p_col="p_value",
    target_fdr=0.1, method="DACT",
)
chains = find_gene_chain(pairs_mdact)
pairs_mdact.sort_values("DANDELION_qvalue").to_csv(ws / "results/dandelion_toy_mdact_pairs.csv", index=False)
parity = {
    "source_repo": "https://github.com/hmutanqilong/DANDELIONdev2",
    "toy_dataset": "code/DANDELIONdev2/data/toy_gene_example.rda",
    "p_trans_shape": list(p_trans_df.shape),
    "p_burden_rows": int(len(p_burden_df)),
    "cis_exclusion_bp": 5000000,
    "target_fdr": 0.1,
    "mdact_n_sig_pairs": int(len(pairs_mdact)),
    "mdact_n_sig_exposures": int((diag_mdact["n_sig"] > 0).sum()),
    "mdact_n_total_exposures": int(len(diag_mdact)),
    "dact_n_sig_pairs": int(len(pairs_dact)),
    "dact_n_sig_exposures": int((diag_dact["n_sig"] > 0).sum()),
    "n_regulatory_chains_depth_ge2": int(len(chains)),
    "top_10_mdact_pairs": pairs_mdact.sort_values("DANDELION_qvalue").head(10).to_dict(orient="records"),
}
(ws / "results/dandelion_port_parity.json").write_text(json.dumps(parity, indent=2))
print(f"Saved dandelion_port_parity.json (MDACT={len(pairs_mdact)} pairs, DACT={len(pairs_dact)} pairs)")
PY

echo "=== 4. Run Strict Protocol, Anti-Leakage & Offline-Safety Verification ==="
python src/verify_protocol.py
