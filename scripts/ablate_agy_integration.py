"""
Slurm ablation script:
1. Exact head-to-head drop-in comparison: no-LLM vs Qwen2.5-7B vs agy (latest frontier)
   across single-target, cross-disease transfer, modulation direction, synergy pairs (v6),
   and held-out DPG controls (SLC27A3, SCD, CHRM3).
2. Leak-free integration ablations for agy continuous priority & p_inhibit features
   in score_targets, predict_modulation_direction, and score_target_pairs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data, evaluate_module, evaluate_synergy_only

FEAT_DIR = WS / "artifacts" / "features"


def reload_with_llm_parquet(parquet_name: str | None) -> None:
    """Reload pri._CACHE using a specific llm parquet file (in-memory only, no disk writes)."""
    pri._CACHE.clear()
    orig_read = pd.read_parquet
    if parquet_name is None:
        pri.ACTIVE_CONFIG["use_llm"] = False
        pri._load_feature_store()
        return
    target_path = FEAT_DIR / parquet_name
    def patched_read(path, *args, **kwargs):
        if Path(path).name == "llm_blinded_features.parquet":
            return orig_read(target_path, *args, **kwargs)
        return orig_read(path, *args, **kwargs)
    pd.read_parquet = patched_read  # type: ignore[assignment]
    try:
        pri.ACTIVE_CONFIG["use_llm"] = True
        pri._load_feature_store()
    finally:
        pd.read_parquet = orig_read  # type: ignore[assignment]


def eval_snapshot(label: str, bench: dict, eval_syn5: bool = False) -> dict:
    t0 = time.time()
    res = evaluate_module(pri, bench, seed=42, run_extra_splits=False)
    rec = {
        "label": label,
        "single_target_auprc": res["single_target_auprc"],
        "asthma_target_auprc": res["asthma_target_auprc"],
        "ad_target_auprc": res["atopic_dermatitis_target_auprc"],
        "cross_disease_transfer_auprc": res["cross_disease_transfer_auprc"],
        "cross_disease_transfer_union_auprc": res["cross_disease_transfer_union_auprc"],
        "cross_disease_transfer_genome_auprc": res["cross_disease_transfer_genome_auprc"],
        "dir_bacc": res["modulation_direction_balanced_accuracy"],
        "asthma_dir_bacc": res["asthma_dir_balanced_accuracy"],
        "ad_dir_bacc": res["atopic_dermatitis_dir_balanced_accuracy"],
        "synergy_pair_auprc": res["synergy_pair_auprc"],
        "dpg_ctrl_mean_pct": res["dpg_positive_control_mean_percentile"],
        "dpg_ctrls": res["dpg_positive_controls"],
        "dpg_dirs": res["dpg_control_directions"],
    }
    if eval_syn5:
        syn = evaluate_synergy_only(pri, bench, seed=42)
        rec["syn_hard_comp_td5"] = syn["mean_hard_composite_td5_auprc"]
        rec["syn_clin20x_td5"] = syn["mean_hard_clin20x_td5_auprc"]
        rec["syn_clin10x_td5"] = syn["mean_hard_clin10x_td5_auprc"]
        rec["syn_pool10x_td5"] = syn["mean_hard_pool10x_td5_auprc"]
    el = time.time() - t0
    cd = rec["dpg_dirs"]
    cp = rec["dpg_ctrls"]
    syn_s = f" | syn_td5={rec['syn_hard_comp_td5']:.4f}" if eval_syn5 else ""
    print(
        f"[{label:28s}] targ={rec['single_target_auprc']:.4f} (A={rec['asthma_target_auprc']:.4f}, AD={rec['ad_target_auprc']:.4f}) | "
        f"xfer={rec['cross_disease_transfer_auprc']:.4f} | "
        f"dir={rec['dir_bacc']:.4f} (A={rec['asthma_dir_bacc']:.4f}, AD={rec['ad_dir_bacc']:.4f}) | "
        f"pair={rec['synergy_pair_auprc']:.4f}{syn_s} | "
        f"DPG={rec['dpg_ctrl_mean_pct']:.3f} (SLC={cp['SLC27A3']:.2f}/{cd['SLC27A3']:.2f}, "
        f"SCD={cp['SCD']:.2f}/{cd['SCD']:.2f}, CHRM3={cp['CHRM3']:.2f}/{cd['CHRM3']:.2f}) ({el:.1f}s)",
        flush=True,
    )
    return rec


def main() -> None:
    bench = build_benchmark_data(seed=42)
    pri.ACTIVE_CONFIG.update({
        "mode": "full",
        "use_literature": True,
        "use_llm": True,
        "use_cross_disease_genetics": True,
        "drop_cross_on_transfer": True,
        "drop_class_flags_on_transfer": True,
        "drop_dpg_from_supervised": True,
        "domain_align_transfer": True,
        "target_model": "ensemble_v4",
        "dir_model": "ensemble_v1",
        "pair_model": "ensemble_v6",
    })

    results = []
    print("=== 1. DROP-IN HEAD-TO-HEAD (WITH LIT) ===", flush=True)
    reload_with_llm_parquet(None)
    results.append(eval_snapshot("dropin_lit_no_llm", bench, eval_syn5=True))

    reload_with_llm_parquet("llm_blinded_features_qwen25_7b.parquet")
    results.append(eval_snapshot("dropin_lit_qwen25_7b", bench, eval_syn5=True))

    reload_with_llm_parquet("llm_blinded_features.parquet")
    results.append(eval_snapshot("dropin_lit_agy_frontier", bench, eval_syn5=True))

    print("\n=== 2. DROP-IN HEAD-TO-HEAD (NO LIT) ===", flush=True)
    pri.ACTIVE_CONFIG["use_literature"] = False
    reload_with_llm_parquet(None)
    results.append(eval_snapshot("dropin_nolit_no_llm", bench, eval_syn5=False))

    reload_with_llm_parquet("llm_blinded_features_qwen25_7b.parquet")
    results.append(eval_snapshot("dropin_nolit_qwen25_7b", bench, eval_syn5=False))

    reload_with_llm_parquet("llm_blinded_features.parquet")
    results.append(eval_snapshot("dropin_nolit_agy_frontier", bench, eval_syn5=False))

    # 3. Inspect raw agy vs supervised direction errors & unsupervised prior quality
    print("\n=== 3. DIRECTION MODEL DIAGNOSTICS WITH AGY ===", flush=True)
    pri.ACTIVE_CONFIG["use_literature"] = True
    reload_with_llm_parquet("llm_blinded_features.parquet")
    from sklearn.metrics import balanced_accuracy_score
    for dis in ("asthma", "atopic_dermatitis"):
        dlbl = bench["diseases"][dis]["dir_labels"]
        genes = sorted(dlbl.keys())
        y = np.array([dlbl[g] for g in genes], dtype=int)
        df = pri._CACHE["tables"][dis]
        has_l = df.loc[genes, "llm_has_pred"].to_numpy() > 0
        p_llm = df.loc[genes, "llm_p_inhibit"].to_numpy()
        p_prior = pri._unsupervised_direction_prior(dis, genes)
        print(
            f"  [{dis:17s}] n={len(genes)} | llm_cov={has_l.mean():.3f} | "
            f"raw_llm_bacc(cov)={balanced_accuracy_score(y[has_l], (p_llm[has_l]>=0.5).astype(int)):.4f} | "
            f"unsup_prior_bacc={balanced_accuracy_score(y, (p_prior>=0.5).astype(int)):.4f}",
            flush=True,
        )

    # Also test dir_model="ensemble_v4" (already in prioritizer.py!) with agy
    pri.ACTIVE_CONFIG["dir_model"] = "ensemble_v4"
    results.append(eval_snapshot("agy_dir_ensemble_v4", bench, eval_syn5=False))

    # Test stronger LLM weight in unsupervised direction prior + clean llm_p_inhibit_logit
    pri.ACTIVE_CONFIG["dir_model"] = "ensemble_v1"
    orig_prior_fn = pri._unsupervised_direction_prior

    for w_llm in (1.25, 1.50, 1.85, 2.20):
        def make_prior(w: float):
            def custom_prior(disease: str, genes):
                pri._load_feature_store()
                g2i = pri._CACHE["gene_to_idx"]
                c2i = pri._CACHE["col_to_idx"]
                mat = pri._CACHE["mats"][disease]
                use_llm = bool(pri.ACTIVE_CONFIG.get("use_llm", True))
                def get(gi: int, col: str) -> float:
                    return float(mat[gi, c2i[col]]) if col in c2i else 0.0
                probs = np.full(len(genes), 0.65, dtype=float)
                for r, g in enumerate(genes):
                    gi = g2i.get(str(g))
                    if gi is None:
                        continue
                    logit = 0.40
                    logit += 1.5 * get(gi, "ev_lof_net_dir")
                    if get(gi, "is_dpg") > 0:
                        logit -= 1.0 * np.clip(get(gi, "dpg_burden_log_or"), -1.5, 1.5)
                    logit += 0.40 * np.tanh(get(gi, "geo_signed_meta_t") / 2.5)
                    logit += 0.35 * np.tanh(get(gi, "geo_lfc_primary"))
                    if get(gi, "pw_gas") > 0: logit -= 1.8
                    if get(gi, "pw_gaq") > 0: logit += 1.4
                    if get(gi, "tc_nuclear_receptor") > 0 or get(gi, "pw_nuclear_receptor") > 0: logit -= 1.4
                    if get(gi, "tc_ion_channel") > 0 or get(gi, "pw_potassium_channel") > 0: logit -= 0.6
                    if get(gi, "tc_kinase") > 0 or get(gi, "tc_protease") > 0 or get(gi, "tc_hydrolase") > 0: logit += 1.2
                    if get(gi, "pw_interleukin") > 0 or get(gi, "pw_il4_il13") > 0 or get(gi, "pw_cytokine") > 0 or get(gi, "tc_cytokine_like") > 0: logit += 1.0
                    if get(gi, "loc_secreted") > 0: logit += 0.5
                    if get(gi, "pw_keratinization") > 0: logit -= 0.8
                    if use_llm and get(gi, "llm_has_pred") > 0:
                        p_llm = float(np.clip(get(gi, "llm_p_inhibit"), 0.05, 0.95))
                        logit += w * np.log(p_llm / (1.0 - p_llm))
                    probs[r] = 1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 8.0)))
                return probs
            return custom_prior

        pri._unsupervised_direction_prior = make_prior(w_llm)  # type: ignore[assignment]
        # Evaluate direction + controls + synergy quickly
        res = evaluate_module(pri, bench, seed=42, run_extra_splits=False)
        cd = res["dpg_control_directions"]
        print(
            f"[prior_w_llm={w_llm:.2f} (v1)] dir={res['modulation_direction_balanced_accuracy']:.4f} "
            f"(A={res['asthma_dir_balanced_accuracy']:.4f}, AD={res['atopic_dermatitis_dir_balanced_accuracy']:.4f}) | "
            f"pair={res['synergy_pair_auprc']:.4f} | "
            f"SLC={cd['SLC27A3']:.3f}, SCD={cd['SCD']:.3f}, CHRM3={cd['CHRM3']:.3f}",
            flush=True,
        )

    pri._unsupervised_direction_prior = orig_prior_fn  # type: ignore[assignment]
    (WS / "results" / "agy_integration_ablation.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results/agy_integration_ablation.json", flush=True)


if __name__ == "__main__":
    main()
