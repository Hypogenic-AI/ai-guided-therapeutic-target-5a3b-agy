"""Final Slurm verification: strict protocol checks, batch-independence, full local_eval, and metrics update."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src.local_eval import (
    build_benchmark_data,
    evaluate_module,
    evaluate_synergy_only,
    load_module_from_path,
)


def main() -> None:
    t0 = time.time()

    # 1. Strict protocol verification (subprocess for clean importlib + socket monkeypatch)
    print("=== 1. RUNNING src/verify_protocol.py ===", flush=True)
    subprocess.run([sys.executable, str(WS / "src" / "verify_protocol.py")], check=True)
    proto = json.loads((WS / "results" / "protocol_verification.json").read_text())
    assert proto.get("status") == "ALL_CHECKS_PASSED", f"Protocol check failed: {proto}"
    print(f"Protocol verification: {proto}\n", flush=True)

    # 2. Load prioritizer & verify batch-independence, exact pair symmetry, and single-fold runtime
    print("=== 2. BATCH-INDEPENDENCE, SYMMETRY & RUNTIME CHECKS ===", flush=True)
    bench = build_benchmark_data(seed=42)
    pri = load_module_from_path("prioritizer", WS / "src" / "prioritizer.py")

    t_c0 = time.time()
    pri._load_pair_cache()
    print(f"  Cold _load_pair_cache() time: {time.time() - t_c0:.3f}s", flush=True)

    for dis in ("asthma", "atopic_dermatitis"):
        hplbl = bench["diseases"][dis]["hard_clin_pair_labels_20x"]
        hpairs = sorted(hplbl.keys())
        n_tr = int(0.8 * len(hpairs))
        tr_p = {hpairs[i]: int(hplbl[hpairs[i]]) for i in range(n_tr)}
        te_p = hpairs[n_tr:]

        # First call (includes cold BFS cache population)
        t1 = time.time()
        batch_preds = pri.score_target_pairs(dis, te_p, train_pair_labels=tr_p)
        dt_cold_bfs = time.time() - t1

        # Second call (steady-state warm fold timing)
        t2 = time.time()
        batch_preds2 = pri.score_target_pairs(dis, te_p, train_pair_labels=tr_p)
        dt_warm = time.time() - t2
        print(
            f"  [{dis}] Single-fold timing (train={len(tr_p)}, test={len(te_p)}): "
            f"first={dt_cold_bfs:.3f}s, steady-state={dt_warm:.3f}s",
            flush=True,
        )
        assert batch_preds == batch_preds2, "Non-deterministic repeat call!"
        assert dt_warm < 2.0, f"Steady-state single-fold timing too slow ({dt_warm:.3f}s >= 2.0s)"

        # Batch-independence check: scoring 1 pair alone == scoring it in full batch
        p0 = te_p[0]
        p0_rev = (p0[1], p0[0])
        single_pred = pri.score_target_pairs(dis, [p0], train_pair_labels=tr_p)
        rev_pred = pri.score_target_pairs(dis, [p0_rev], train_pair_labels=tr_p)
        diff_batch = abs(batch_preds[p0] - single_pred[p0])
        diff_sym = abs(single_pred[p0] - rev_pred[p0_rev])
        print(f"  [{dis}] Batch-independence |diff|={diff_batch:.3e}, Symmetry |diff|={diff_sym:.3e}", flush=True)
        assert diff_batch < 1e-12, f"Not batch-independent: {diff_batch}"
        assert diff_sym < 1e-12, f"Not pair-order invariant: {diff_sym}"

    # 3. Full local_eval (all 4 tasks) & zero-regression audit against prior results/metrics.json
    print("\n=== 3. FULL local_eval.py EVALUATION & ZERO-REGRESSION AUDIT ===", flush=True)
    old_metrics_path = WS / "results" / "metrics.json"
    old_metrics = json.loads(old_metrics_path.read_text()) if old_metrics_path.exists() else {}

    t_ev = time.time()
    full_res = evaluate_module(pri, bench, seed=42, run_extra_splits=True)
    print(f"Full evaluate_module finished in {time.time() - t_ev:.1f}s.", flush=True)

    # Verify ZERO regression on all untouched tasks (single-target, transfer, modulation direction)
    check_map = [
        ("asthma_target_auprc", "asthma_target_auprc"),
        ("atopic_dermatitis_target_auprc", "ad_target_auprc"),
        ("cross_disease_transfer_auprc", "cross_disease_transfer_auprc"),
        ("cross_disease_transfer_union_auprc", "cross_disease_transfer_union_auprc"),
        ("cross_disease_transfer_genome_auprc", "cross_disease_transfer_genome_auprc"),
        ("transfer_tr_union_te_union_auprc", "transfer_tr_union_te_union_auprc"),
        ("transfer_tr_genome_te_genome_auprc", "transfer_tr_genome_te_genome_auprc"),
        ("transfer_all_9regimes_mean_auprc", "transfer_all_9regimes_mean_auprc"),
        ("modulation_direction_balanced_accuracy", "modulation_direction_balanced_accuracy"),
        ("dpg_positive_control_mean_percentile", "dpg_positive_control_mean_percentile"),
    ]
    print("\n--- Zero-Regression Audit (New vs Previous results/metrics.json) ---", flush=True)
    for new_k, old_k in check_map:
        nv = float(full_res[new_k])
        ov = float(old_metrics[old_k]) if old_k in old_metrics else float("nan")
        delta = nv - ov if np.isfinite(ov) else 0.0
        print(f"  {old_k:42s}: new={nv:.6f}  old={ov:.6f}  delta={delta:+.3e}", flush=True)
        if np.isfinite(ov):
            assert abs(delta) < 1e-12, f"UNEXPECTED REGRESSION/DRIFT in {old_k}: {delta}"

    # 4. Multi-seed synergy stress tests (exact comparison to synergy_baseline_v2.json)
    print("\n=== 4. MULTI-SEED PER-DISEASE SYNERGY STRESS TESTS ===", flush=True)
    t_syn = time.time()
    syn_res = evaluate_synergy_only(pri, bench, seed=42)
    print(f"evaluate_synergy_only finished in {time.time() - t_syn:.1f}s.", flush=True)

    base_path = WS / "results" / "synergy_baseline_v2.json"
    base_res = json.loads(base_path.read_text()) if base_path.exists() else {}

    header = f"{'Metric':30s} | {'Asthma (Δ)':>18s} | {'AtopicD (Δ)':>18s} | {'Mean (Δ)':>18s}"
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)
    rows = [
        "easy_univ_5x_strat_auprc",
        "easy_univ_5x_td5_auprc",
        "hard_clin10x_strat_auprc",
        "hard_clin10x_td_auprc",
        "hard_clin10x_td5_auprc",
        "hard_clin20x_strat_auprc",
        "hard_clin20x_td_auprc",
        "hard_clin20x_td5_auprc",
        "hard_pool10x_strat_auprc",
        "hard_pool10x_td_auprc",
        "hard_pool10x_td5_auprc",
        "hard_composite_auprc",
        "hard_composite_td5_auprc",
    ]
    for suf in rows:
        parts = []
        for pref in ("asthma", "atopic_dermatitis", "mean"):
            k = f"{pref}_{suf}"
            nv = syn_res.get(k, float("nan"))
            bv = base_res.get(k, float("nan"))
            dv = nv - bv if np.isfinite(bv) else 0.0
            parts.append(f"{nv:.4f} ({dv:+.4f})")
        print(f"{suf:30s} | {parts[0]:>18s} | {parts[1]:>18s} | {parts[2]:>18s}", flush=True)

    # 5. Update results/metrics.json and save results/synergy_final_v6.json
    (WS / "results" / "synergy_final_v6.json").write_text(json.dumps(syn_res, indent=2))

    updated_metrics = dict(old_metrics)
    updated_metrics.update({
        "asthma_target_auprc": float(full_res["asthma_target_auprc"]),
        "ad_target_auprc": float(full_res["atopic_dermatitis_target_auprc"]),
        "synergy_pair_auprc": float(full_res["synergy_pair_auprc"]),
        "synergy_hard_clin10x_auprc": float(full_res["synergy_hard_clin10x_auprc"]),
        "synergy_hard_clin10x_td_auprc": float(full_res["synergy_hard_clin10x_td_auprc"]),
        "synergy_hard_clin20x_auprc": float(full_res["synergy_hard_clin20x_auprc"]),
        "synergy_hard_clin20x_td_auprc": float(full_res["synergy_hard_clin20x_td_auprc"]),
        "synergy_hard_pool10x_auprc": float(full_res["synergy_hard_pool10x_auprc"]),
        "synergy_hard_pool10x_td_auprc": float(full_res["synergy_hard_pool10x_td_auprc"]),
        "synergy_hard_composite_auprc": float(full_res["synergy_hard_composite_auprc"]),
        "synergy_hard_composite_td5_auprc": float(syn_res["mean_hard_composite_td5_auprc"]),
        "asthma_synergy_hard_clin20x_td5_auprc": float(syn_res["asthma_hard_clin20x_td5_auprc"]),
        "ad_synergy_hard_clin20x_td5_auprc": float(syn_res["atopic_dermatitis_hard_clin20x_td5_auprc"]),
        "synergy_hard_clin20x_td5_auprc": float(syn_res["mean_hard_clin20x_td5_auprc"]),
        "synergy_hard_clin10x_td5_auprc": float(syn_res["mean_hard_clin10x_td5_auprc"]),
        "synergy_hard_pool10x_td5_auprc": float(syn_res["mean_hard_pool10x_td5_auprc"]),
    })
    old_metrics_path.write_text(json.dumps(updated_metrics, indent=2) + "\n")
    print(f"\nUpdated {old_metrics_path} and saved results/synergy_final_v6.json (total {time.time() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
