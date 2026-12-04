#!/bin/bash
#SBATCH --job-name=final_suite
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ) | PWD: $PWD"

echo "=== STEP 1: Full Modality Ablations & Paired Bootstrap Tests (Iteration 5 Full AI-Guided) ==="
"$PWD/.venv/bin/python" -u src/run_iterations_and_ablations.py

echo "=== STEP 2: Assemble 5-Iteration AutoResearch Progression Summary ==="
"$PWD/.venv/bin/python" -u -c "
import json
from pathlib import Path

i1 = json.loads(Path('results/iter1_benchmark.json').read_text())
i234 = json.loads(Path('results/iters234_benchmark.json').read_text())
abl = json.loads(Path('results/ablation_results.json').read_text())['ablations']

progression = [
    {'iteration': 0, 'label': 'Ref Baseline', 'metrics': i1['baseline']},
    {'iteration': 1, 'label': 'Iter 1: Multi-Omic v1', 'metrics': i1['v1_multiomic_plus_lit']},
    {'iteration': 2, 'label': 'Iter 2: Xfer + DPG + LGB/XGB', 'metrics': i234['iter2_xfer_dpg_lgb_xgb']},
    {'iteration': 3, 'label': 'Iter 3: Dir Bio-Polarity', 'metrics': i234['iter3_dir_bio_interactions']},
    {'iteration': 4, 'label': 'Iter 4: 2-Hop Bridge Synergy', 'metrics': i234['iter4_synergy_2hop_bridge']},
    {'iteration': 5, 'label': 'Iter 5: + Blinded GPU LLM', 'metrics': abl['full_ai_guided']},
]
Path('results/autoresearch_iterations.json').write_text(json.dumps(progression, indent=2))
print('Saved results/autoresearch_iterations.json', flush=True)
"

echo "=== STEP 3: Generate Prospective Mechanistic Dossiers & Verify Europe PMC Citations ==="
"$PWD/.venv/bin/python" -u src/generate_dossiers.py

echo "=== STEP 4: Generate Publication-Quality Visualizations ==="
"$PWD/.venv/bin/python" -u src/make_figures.py

echo "=== STEP 5: Strict Anti-Leakage, Offline-Safety & Protocol Verification ==="
"$PWD/.venv/bin/python" -u src/verify_protocol.py

echo "=== STEP 6: Save DANDELIONdev2 Python Port Parity Artifact ==="
"$PWD/.venv/bin/python" -u -c "
import json, rdata
import pandas as pd
from pathlib import Path
from src.dandelion_port import med_gene_python, find_gene_chain

ws = Path('.')
toy = rdata.conversion.convert(rdata.parser.parse_file(str(ws / 'code/DANDELIONdev2/data/toy_gene_example.rda')))['toy_gene_example']
gpos = rdata.conversion.convert(rdata.parser.parse_file(str(ws / 'code/DANDELIONdev2/data/gene_position_hg38.rda')))['gene_position_hg38']
pt_raw = toy['p_trans']
p_trans_df = pd.DataFrame(pt_raw.values, index=list(pt_raw.coords[pt_raw.dims[0]].values), columns=list(pt_raw.coords[pt_raw.dims[1]].values))
p_burden_df = pd.DataFrame(toy['p_burden'])
gpos_df = pd.DataFrame(gpos)
p_m, d_m = med_gene_python(p_trans_df, p_burden_df, gpos_df, target_fdr=0.1, method='MDACT')
p_d, d_d = med_gene_python(p_trans_df, p_burden_df, gpos_df, target_fdr=0.1, method='DACT')
p_m.to_csv(ws / 'results/dandelion_toy_mdact_pairs.csv', index=False)
out = {
    'fixture': 'code/DANDELIONdev2/data/toy_gene_example.rda',
    'p_trans_shape': list(p_trans_df.shape),
    'p_burden_shape': list(p_burden_df.shape),
    'mdact_sig_pairs': int(len(p_m)),
    'mdact_sig_exposures': int((d_m['n_sig'] > 0).sum()),
    'dact_sig_pairs': int(len(p_d)),
    'dact_sig_exposures': int((d_d['n_sig'] > 0).sum()),
    'chains_depth_ge2': int(len(find_gene_chain(p_m))),
    'top5_mdact_pairs': p_m.sort_values('DANDELION_qvalue').head(5).to_dict(orient='records'),
}
(ws / 'results/dandelion_port_parity.json').write_text(json.dumps(out, indent=2))
print('Saved results/dandelion_port_parity.json', flush=True)
"

echo "All final suite stages completed cleanly at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
