#!/bin/bash
#SBATCH --job-name=iters234
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ) | PWD: $PWD"
"$PWD/.venv/bin/python" -u -c "
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()))
from src import prioritizer as pri
from src.local_eval import build_benchmark_data, evaluate_module

bench = build_benchmark_data(seed=42)
iter1 = json.loads(Path('results/iter1_benchmark.json').read_text())

results = {
    'iter0_baseline': iter1['baseline'],
    'iter1_v1': iter1['v1_multiomic_plus_lit'],
}

configs = [
    ('iter2_xfer_dpg_lgb_xgb', {
        'mode': 'full', 'use_literature': True, 'use_llm': False,
        'use_cross_disease_genetics': True, 'drop_cross_on_transfer': True,
        'drop_dpg_from_supervised': True, 'target_model': 'ensemble_v4',
        'dir_model': 'ensemble_v1', 'pair_model': 'ensemble_v1',
    }),
    ('iter3_dir_bio_interactions', {
        'mode': 'full', 'use_literature': True, 'use_llm': False,
        'use_cross_disease_genetics': True, 'drop_cross_on_transfer': True,
        'drop_dpg_from_supervised': True, 'target_model': 'ensemble_v4',
        'dir_model': 'ensemble_v4', 'pair_model': 'ensemble_v1',
    }),
    ('iter4_synergy_2hop_bridge', {
        'mode': 'full', 'use_literature': True, 'use_llm': False,
        'use_cross_disease_genetics': True, 'drop_cross_on_transfer': True,
        'drop_dpg_from_supervised': True, 'target_model': 'ensemble_v4',
        'dir_model': 'ensemble_v4', 'pair_model': 'ensemble_v4',
    }),
    ('iter4_nolit_pure_multiomic', {
        'mode': 'full', 'use_literature': False, 'use_llm': False,
        'use_cross_disease_genetics': True, 'drop_cross_on_transfer': True,
        'drop_dpg_from_supervised': True, 'target_model': 'ensemble_v4',
        'dir_model': 'ensemble_v4', 'pair_model': 'ensemble_v4',
    }),
]

for name, cfg in configs:
    t0 = time.time()
    pri.ACTIVE_CONFIG.update(cfg)
    r = evaluate_module(pri, bench, seed=42, run_extra_splits=True)
    rc = {k: v for k, v in r.items() if k != 'oof'}
    results[name] = rc
    print(f'[{name:28s}] tgt={rc[\"single_target_auprc\"]:.4f} (A={rc[\"asthma_target_auprc\"]:.4f}, AD={rc[\"atopic_dermatitis_target_auprc\"]:.4f}) | xfer={rc[\"cross_disease_transfer_auprc\"]:.4f} (A->AD={rc[\"transfer_asthma_to_atopic_dermatitis_auprc\"]:.4f}, AD->A={rc[\"transfer_atopic_dermatitis_to_asthma_auprc\"]:.4f}) | dir={rc[\"modulation_direction_balanced_accuracy\"]:.4f} | pair={rc[\"synergy_pair_auprc\"]:.4f} | dpg_ctrl={rc[\"dpg_positive_control_mean_percentile\"]:.3f} ({time.time()-t0:.1f}s)', flush=True)
    print(f'   controls pct={rc[\"dpg_positive_controls\"]} dir={rc[\"dpg_control_directions\"]}', flush=True)

Path('results/iters234_benchmark.json').write_text(json.dumps(results, indent=2))
print('Saved results/iters234_benchmark.json', flush=True)
"
echo "Finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
