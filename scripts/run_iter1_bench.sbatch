#!/bin/bash
#SBATCH --job-name=iter1_bench
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | Date: $(date -u +%Y-%m-%dT%H:%M:%SZ) | PWD: $PWD"

echo "=== 1. DANDELIONdev2 Python Port Parity Check ==="
"$PWD/.venv/bin/python" -u src/dandelion_port.py

echo "=== 2. Iteration 1 Leak-Free Benchmark (Baseline vs Prioritizer v1 pre-LLM) ==="
"$PWD/.venv/bin/python" -u -c "
import json, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path('.').resolve()))
from src.local_eval import build_benchmark_data, evaluate_module, load_module_from_path

t0 = time.time()
bench = build_benchmark_data(seed=42)
for dis in ('asthma', 'atopic_dermatitis'):
    d = bench['diseases'][dis]
    print(f'{dis}: universe={len(d[\"universe\"])}, pos={len(d[\"pos_genes\"])}, dir={len(d[\"dir_labels\"])}, pos_pairs={d[\"n_pos_pairs\"]}, neg_pairs={d[\"n_neg_pairs\"]}', flush=True)

base_mod = load_module_from_path('multiomic_baseline', Path('baselines/multiomic_baseline.py'))
res_base = evaluate_module(base_mod, bench, seed=42, run_extra_splits=True)
print('\n--- BASELINE (baselines/multiomic_baseline.py) ---', flush=True)
print(json.dumps({k: v for k, v in res_base.items() if k != 'oof'}, indent=2), flush=True)

pri_mod = load_module_from_path('prioritizer_v1', Path('src/prioritizer.py'))
pri_mod.ACTIVE_CONFIG['use_literature'] = False
pri_mod.ACTIVE_CONFIG['use_llm'] = False
res_nolit = evaluate_module(pri_mod, bench, seed=42, run_extra_splits=True)
print('\n--- PRIORITIZER v1 (NO literature, NO LLM — Pure Multi-Omic) ---', flush=True)
print(json.dumps({k: v for k, v in res_nolit.items() if k != 'oof'}, indent=2), flush=True)

pri_mod.ACTIVE_CONFIG['use_literature'] = True
pri_mod.ACTIVE_CONFIG['use_llm'] = False
res_full_prellm = evaluate_module(pri_mod, bench, seed=42, run_extra_splits=True)
print('\n--- PRIORITIZER v1 (Multi-Omic + Literature, pre-LLM) ---', flush=True)
print(json.dumps({k: v for k, v in res_full_prellm.items() if k != 'oof'}, indent=2), flush=True)

out = {
    'baseline': {k: v for k, v in res_base.items() if k != 'oof'},
    'v1_pure_multiomic': {k: v for k, v in res_nolit.items() if k != 'oof'},
    'v1_multiomic_plus_lit': {k: v for k, v in res_full_prellm.items() if k != 'oof'},
    'elapsed_sec': round(time.time() - t0, 2),
}
Path('results/iter1_benchmark.json').write_text(json.dumps(out, indent=2))
print(f'\nSaved results/iter1_benchmark.json in {out[\"elapsed_sec\"]}s', flush=True)
"
echo "Finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
