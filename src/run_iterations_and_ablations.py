"""
Comprehensive Modality Ablation Suite, Statistical Bootstrap Testing,
and Cross-Disease Score Export for Asthma & Atopic Dermatitis.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from statsmodels.stats.multitest import multipletests

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import (
    HELD_OUT_CONTROLS,
    bootstrap_ci,
    build_benchmark_data,
    evaluate_module,
    load_module_from_path,
    paired_bootstrap_test,
)

RES_DIR = WS / "results"
FEAT_DIR = WS / "artifacts" / "features"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_ablation_variant(name: str, cfg: dict, bench: dict, run_extra: bool = False) -> dict:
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
        "pair_model": "ensemble_v5",
    })
    pri.ACTIVE_CONFIG.update(cfg)
    t0 = time.time()
    res = evaluate_module(pri, bench, seed=42, run_extra_splits=run_extra)
    extra_str = ""
    if "synergy_hard_pool10x_td_auprc" in res:
        extra_str = (
            f" | xfer_u={res['cross_disease_transfer_union_auprc']:.4f}"
            f" | hard_clin10x={res['synergy_hard_clin10x_auprc']:.4f}/td={res['synergy_hard_clin10x_td_auprc']:.4f}"
            f" | hard_pool10x={res['synergy_hard_pool10x_auprc']:.4f}/td={res['synergy_hard_pool10x_td_auprc']:.4f}"
        )
    print(
        f"[{name:24s}] target_ap={res['single_target_auprc']:.4f} "
        f"(A={res['asthma_target_auprc']:.4f}, AD={res['atopic_dermatitis_target_auprc']:.4f}) | "
        f"xfer={res['cross_disease_transfer_auprc']:.4f} (u={res['cross_disease_transfer_union_auprc']:.4f}, g={res['cross_disease_transfer_genome_auprc']:.4f}) | "
        f"dir_bacc={res['modulation_direction_balanced_accuracy']:.4f} | "
        f"pair_ap={res['synergy_pair_auprc']:.4f} | "
        f"dpg_ctrl={res['dpg_positive_control_mean_percentile']:.3f}{extra_str} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def main():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("RUNNING SYSTEMATIC MODALITY ABLATIONS & PAIRED BOOTSTRAP TESTS", flush=True)
    print("=" * 80, flush=True)

    bench = build_benchmark_data(seed=42)
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")
    res_base = evaluate_module(base_mod, bench, seed=42, run_extra_splits=True)
    print(
        f"[{'baseline_ref':24s}] target_ap={res_base['single_target_auprc']:.4f} "
        f"(A={res_base['asthma_target_auprc']:.4f}, AD={res_base['atopic_dermatitis_target_auprc']:.4f}) | "
        f"xfer={res_base['cross_disease_transfer_auprc']:.4f} | "
        f"dir_bacc={res_base['modulation_direction_balanced_accuracy']:.4f} | "
        f"pair_ap={res_base['synergy_pair_auprc']:.4f} | "
        f"dpg_ctrl={res_base['dpg_positive_control_mean_percentile']:.3f}",
        flush=True,
    )

    all_res = {"baseline_ref": res_base}

    # Single-modality & full ablation variants
    variants = [
        ("gwas_only", {"mode": "genetics_only", "use_literature": False, "use_llm": False}),
        ("expression_only", {"mode": "expression_only", "use_literature": False, "use_llm": False}),
        ("network_only", {"mode": "network_only", "use_literature": False, "use_llm": False}),
        ("multiomic_nolit", {"mode": "full", "use_literature": False, "use_llm": False}),
        ("multiomic_nolit_llm", {"mode": "full", "use_literature": False, "use_llm": True}),
        ("multiomic_lit_nollm", {"mode": "full", "use_literature": True, "use_llm": False}),
        ("full_ai_guided", {"mode": "full", "use_literature": True, "use_llm": True}),
    ]

    for vname, vcfg in variants:
        all_res[vname] = run_ablation_variant(
            vname, vcfg, bench, run_extra=(vname in ("multiomic_nolit", "multiomic_nolit_llm", "full_ai_guided"))
        )

    # Fast unsupervised pair-only baselines (additive, Cheng s_AB, Reactome pathway — no redundant target/dir fits!)
    for pname, pmode in [("pair_additive", "additive_only"), ("pair_cheng_sab", "cheng_sab_only"), ("pair_pathway", "pathway_only")]:
        pri.ACTIVE_CONFIG.update({"mode": pmode, "use_literature": False, "use_llm": False})
        prec = {}
        aps = []
        for dis in ("asthma", "atopic_dermatitis"):
            plbl = bench["diseases"][dis]["pair_labels"]
            pairs = sorted(plbl.keys())
            y_p = np.array([plbl[p] for p in pairs], dtype=int)
            preds = pri.score_target_pairs(dis, pairs, train_pair_labels=None)
            s_p = np.array([preds[p] for p in pairs], dtype=float)
            ap = float(average_precision_score(y_p, s_p))
            prec[f"{dis}_synergy_pair_auprc"] = ap
            aps.append(ap)
        prec["synergy_pair_auprc"] = float(np.mean(aps))
        all_res[pname] = prec
        print(f"[{pname:24s}] pair_ap={prec['synergy_pair_auprc']:.4f} (A={prec['asthma_synergy_pair_auprc']:.4f}, AD={prec['atopic_dermatitis_synergy_pair_auprc']:.4f})", flush=True)

    # Simple direction baselines (majority inhibit & GEO log2FC sign)
    feat_a = pd.read_parquet(FEAT_DIR / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(FEAT_DIR / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")
    maj_rec = {"asthma_dir_balanced_accuracy": 0.5, "atopic_dermatitis_dir_balanced_accuracy": 0.5, "modulation_direction_balanced_accuracy": 0.5}
    geo_dir_rec = {}
    for dis, fdf in [("asthma", feat_a), ("atopic_dermatitis", feat_ad)]:
        dlbl = bench["diseases"][dis]["dir_labels"]
        genes = sorted(dlbl.keys())
        y = np.array([dlbl[g] for g in genes], dtype=int)
        yhat = (fdf.loc[genes, "geo_lfc_primary"].to_numpy() >= 0.0).astype(int)
        geo_dir_rec[f"{dis}_dir_balanced_accuracy"] = float(balanced_accuracy_score(y, yhat))
    geo_dir_rec["modulation_direction_balanced_accuracy"] = 0.5 * (
        geo_dir_rec["asthma_dir_balanced_accuracy"] + geo_dir_rec["atopic_dermatitis_dir_balanced_accuracy"]
    )
    all_res["majority_inhibit"] = maj_rec
    all_res["geo_sign_only"] = geo_dir_rec

    # Paired 1000-resample bootstrap CIs & significance tests (Full AI-Guided vs Reference Baseline and vs Pure Multi-Omic)
    print("\n--- Computing 1,000-resample Paired Bootstrap CIs & Hypothesis Tests ---", flush=True)
    full_oof = all_res["full_ai_guided"]["oof"]
    base_oof = all_res["baseline_ref"]["oof"]
    nolit_oof = all_res["multiomic_nolit"]["oof"]

    def bacc_fn(y, p):
        return float(balanced_accuracy_score(y, (p >= 0.5).astype(int)))

    boot_summary = {"cis": {}, "paired_tests_vs_baseline": {}, "paired_tests_nolit_vs_baseline": {}}
    test_specs = [
        ("target_asthma", average_precision_score),
        ("target_atopic_dermatitis", average_precision_score),
        ("transfer_asthma_to_atopic_dermatitis", average_precision_score),
        ("transfer_atopic_dermatitis_to_asthma", average_precision_score),
        ("dir_asthma", bacc_fn),
        ("dir_atopic_dermatitis", bacc_fn),
        ("pair_asthma", average_precision_score),
        ("pair_atopic_dermatitis", average_precision_score),
    ]
    pvals_full, pvals_nolit = [], []
    for key, fn in test_specs:
        y, s_full = full_oof[key]
        _, s_base = base_oof[key]
        _, s_nolit = nolit_oof[key]
        boot_summary["cis"][key] = {
            "full_ai_guided": bootstrap_ci(y, s_full, fn, n_boot=1000, seed=42),
            "multiomic_nolit": bootstrap_ci(y, s_nolit, fn, n_boot=1000, seed=42),
            "baseline_ref": bootstrap_ci(y, s_base, fn, n_boot=1000, seed=42),
        }
        t_full = paired_bootstrap_test(y, s_full, s_base, fn, n_boot=1000, seed=42)
        t_nolit = paired_bootstrap_test(y, s_nolit, s_base, fn, n_boot=1000, seed=42)
        boot_summary["paired_tests_vs_baseline"][key] = t_full
        boot_summary["paired_tests_nolit_vs_baseline"][key] = t_nolit
        pvals_full.append(t_full["p_value"])
        pvals_nolit.append(t_nolit["p_value"])

    _, q_full, _, _ = multipletests(pvals_full, method="fdr_bh")
    _, q_nolit, _, _ = multipletests(pvals_nolit, method="fdr_bh")
    for (key, _), qf, qn in zip(test_specs, q_full, q_nolit):
        boot_summary["paired_tests_vs_baseline"][key]["fdr_q"] = float(qf)
        boot_summary["paired_tests_nolit_vs_baseline"][key]["fdr_q"] = float(qn)

    clean_abls = {k: {mk: mv for mk, mv in v.items() if mk != "oof"} for k, v in all_res.items()}
    ablation_payload = {
        "ablations": clean_abls,
        "bootstrap": boot_summary,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (RES_DIR / "ablation_results.json").write_text(json.dumps(ablation_payload, indent=2))

    # Save compact metrics.json matching expected output fields
    f = clean_abls["full_ai_guided"]
    metrics_out = {
        "asthma_target_auprc": f["asthma_target_auprc"],
        "ad_target_auprc": f["atopic_dermatitis_target_auprc"],
        "cross_disease_transfer_auprc": f["cross_disease_transfer_auprc"],
        "cross_disease_transfer_union_auprc": f["cross_disease_transfer_union_auprc"],
        "cross_disease_transfer_genome_auprc": f["cross_disease_transfer_genome_auprc"],
        "transfer_asthma_to_ad_auprc": f["transfer_asthma_to_atopic_dermatitis_auprc"],
        "transfer_ad_to_asthma_auprc": f["transfer_atopic_dermatitis_to_asthma_auprc"],
        "transfer_union_asthma_to_ad_auprc": f["transfer_union_asthma_to_atopic_dermatitis_auprc"],
        "transfer_union_ad_to_asthma_auprc": f["transfer_union_atopic_dermatitis_to_asthma_auprc"],
        "transfer_genome_asthma_to_ad_auprc": f["transfer_genome_asthma_to_atopic_dermatitis_auprc"],
        "transfer_genome_ad_to_asthma_auprc": f["transfer_genome_atopic_dermatitis_to_asthma_auprc"],
        "transfer_tr_union_te_union_auprc": f.get("transfer_tr_union_te_union_auprc"),
        "transfer_tr_genome_te_genome_auprc": f.get("transfer_tr_genome_te_genome_auprc"),
        "transfer_tr_genome_te_union_auprc": f.get("transfer_tr_genome_te_union_auprc"),
        "transfer_all_9regimes_mean_auprc": f.get("transfer_all_9regimes_mean_auprc"),
        "modulation_direction_accuracy": 0.5 * (f["asthma_dir_accuracy"] + f["atopic_dermatitis_dir_accuracy"]),
        "modulation_direction_balanced_accuracy": f["modulation_direction_balanced_accuracy"],
        "synergy_pair_auprc": f["synergy_pair_auprc"],
        "synergy_hard_clin10x_auprc": f.get("synergy_hard_clin10x_auprc"),
        "synergy_hard_clin10x_td_auprc": f.get("synergy_hard_clin10x_td_auprc"),
        "synergy_hard_pool10x_auprc": f.get("synergy_hard_pool10x_auprc"),
        "synergy_hard_pool10x_td_auprc": f.get("synergy_hard_pool10x_td_auprc"),
        "dpg_positive_control_mean_percentile": f["dpg_positive_control_mean_percentile"],
        "dpg_positive_controls": f["dpg_positive_controls"],
        "dpg_control_directions": f["dpg_control_directions"],
    }
    (RES_DIR / "metrics.json").write_text(json.dumps(metrics_out, indent=2))

    # Export full Asthma vs AD cross-disease scores for Fig 5
    pri.ACTIVE_CONFIG.update({"mode": "full", "use_literature": True, "use_llm": True})
    info_df = pd.read_parquet(FEAT_DIR / "gene_info.parquet").set_index("ensembl_id")
    shared_genes = sorted(set(bench["diseases"]["asthma"]["universe"]) & set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    tr_a = {g: v for g, v in bench["diseases"]["asthma"]["labels"].items() if g not in HELD_OUT_CONTROLS.values()}
    tr_ad = bench["diseases"]["atopic_dermatitis"]["labels"]
    sc_a = pri.score_targets("asthma", shared_genes, train_labels=tr_a, source_disease="asthma")
    sc_ad = pri.score_targets("atopic_dermatitis", shared_genes, train_labels=tr_ad, source_disease="atopic_dermatitis")
    cd_df = pd.DataFrame({
        "ensembl_id": shared_genes,
        "symbol": [str(info_df.loc[g, "dpg_symbol"] or info_df.loc[g, "symbol"]) for g in shared_genes],
        "is_dpg": [bool(feat_a.loc[g, "is_dpg"] > 0) for g in shared_genes],
        "asthma_score": [sc_a[g] for g in shared_genes],
        "ad_score": [sc_ad[g] for g in shared_genes],
    })
    cd_df.to_parquet(RES_DIR / "cross_disease_scores.parquet", index=False)
    print(f"\n[Done] Ablations, bootstrap tests, metrics.json, and cross_disease_scores.parquet saved in {ablation_payload['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
