"""Ultra-fast (~90s) 5-seed TD finalist sweep for smooth-RBF + L2-LR + light-ET + unsup_v2."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_pairs_v3 import build_extra_cache, extract_pair_blocks
from scripts.ablate_pairs_v4_focused import _CACHE_V4, _worker, fmt, make_unsup_v2b
from src.local_eval import build_benchmark_data


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    bench = build_benchmark_data(seed=42)
    extra = build_extra_cache()

    for dis in ("asthma", "atopic_dermatitis"):
        for bkey in ("pair_labels", "hard_clin_pair_labels_10x", "hard_clin_pair_labels_20x", "hard_pool_pair_labels_10x"):
            plbl = bench["diseases"][dis][bkey]
            pairs = sorted(plbl.keys())
            y = np.array([plbl[p] for p in pairs], dtype=int)
            blocks = extract_pair_blocks(dis, pairs, extra)
            blocks["u_v2b"] = make_unsup_v2b(blocks)
            _CACHE_V4[(dis, bkey)] = (pairs, y, blocks)
    print(f"Pre-extracted blocks in {time.time() - t0:.1f}s (workers={n_workers}).\n", flush=True)

    td5 = (17, 37, 57, 77, 97)
    fs = "F4_all_new"

    specs: List[Tuple[str, str, dict]] = [
        # Bandwidth check standalone
        ("V5_svc_C2.0_g025", fs, {"kind": "single_svc", "C_svc": 2.0, "gamma": 0.25, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_svc_C2.0_g035", fs, {"kind": "single_svc", "C_svc": 2.0, "gamma": 0.35, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_svc_C2.0_g050", fs, {"kind": "single_svc", "C_svc": 2.0, "gamma": 0.50, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_svc_C2.0_g070", fs, {"kind": "single_svc", "C_svc": 2.0, "gamma": 0.70, "alpha": 0.35, "u_ver": "v2"}),
        # Smooth-RBF primary + LR + unsup_v2 (no trees)
        ("V5_lr25_g035_75_u08", fs, {"w_lr": 0.25, "w_svc": 0.75, "w_et": 0.0, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.35, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_lr25_g050_75_u08", fs, {"w_lr": 0.25, "w_svc": 0.75, "w_et": 0.0, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_lr20_g050_80_u10", fs, {"w_lr": 0.20, "w_svc": 0.80, "w_et": 0.0, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "alpha": 0.35, "u_ver": "v2"}),
        ("V5_lr20_g035_80_u10", fs, {"w_lr": 0.20, "w_svc": 0.80, "w_et": 0.0, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.35, "alpha": 0.35, "u_ver": "v2"}),
        # Multi-bandwidth smooth RBF (g035 + g070 or g050 + scale) + LR + light ET + unsup_v2
        ("V5_lr20_g050_55_gSc_15_et10_u08", fs, {"w_lr": 0.20, "w_svc": 0.55, "w_svc2": 0.15, "w_et": 0.10, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "C_svc2": 2.0, "gamma2": 1.0, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g035_55_gSc_15_et10_u08", fs, {"w_lr": 0.20, "w_svc": 0.55, "w_svc2": 0.15, "w_et": 0.10, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.35, "C_svc2": 2.0, "gamma2": 1.0, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g050_65_et15_u08", fs, {"w_lr": 0.20, "w_svc": 0.65, "w_et": 0.15, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g035_65_et15_u08", fs, {"w_lr": 0.20, "w_svc": 0.65, "w_et": 0.15, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.35, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g050_65_et15_u10_a50", fs, {"w_lr": 0.20, "w_svc": 0.65, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "alpha": 0.50, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g035_65_et15_u10_a50", fs, {"w_lr": 0.20, "w_svc": 0.65, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.35, "alpha": 0.50, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr25_g050_60_et15_u10", fs, {"w_lr": 0.25, "w_svc": 0.60, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "gamma": 0.50, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
        ("V5_lr20_g050_65_et15_u10_F6", "F6_floor_only_marg", {"w_lr": 0.20, "w_svc": 0.65, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.0, "gamma": 0.50, "alpha": 0.35, "n_et": 260, "u_ver": "v2"}),
    ]

    print("=== V5 SMOOTH-RBF FINALIST 5-SEED TD SWEEP ===", flush=True)
    tasks = [(nm, fset, cfg, td5) for nm, fset, cfg in specs]
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for nm, r in ex.map(_worker, tasks):
            results[nm] = r
            print("  " + fmt(nm, r), flush=True)

    print("\n=== RANKED BY mean_comp (5-seed TD) ===", flush=True)
    for nm, r in sorted(results.items(), key=lambda kv: kv[1]["mean_comp"], reverse=True)[:8]:
        print("  " + fmt(nm, r), flush=True)

    out_path = WS / "results" / "synergy_ablation_v5.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Done] Saved v5 sweep to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
