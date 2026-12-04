"""Fast updater for domain-invariant cross-disease transfer metrics & paired bootstrap tests."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import (
    bootstrap_ci,
    build_benchmark_data,
    load_module_from_path,
    paired_bootstrap_test,
)

RES_DIR = WS / "results"


def eval_transfer(mod, bench: dict):
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    res = {}
    oof = {}
    aps = []
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        src_info = bench["diseases"][src]
        tgt_info = bench["diseases"][tgt]
        tr_lbl = dict(src_info["labels"])
        te_genes = [g for g in tgt_info["universe"] if g not in overlap_pos]
        y_te = np.array([tgt_info["labels"][g] for g in te_genes], dtype=int)
        preds = mod.score_targets(tgt, te_genes, train_labels=tr_lbl, source_disease=src)
        s_te = np.array([preds[g] for g in te_genes], dtype=float)
        ap = float(average_precision_score(y_te, s_te))
        au = float(roc_auc_score(y_te, s_te))
        res[f"transfer_{src}_to_{tgt}_auprc"] = ap
        res[f"transfer_{src}_to_{tgt}_auroc"] = au
        oof[f"transfer_{src}_to_{tgt}"] = (y_te, s_te)
        aps.append(ap)
    res["cross_disease_transfer_auprc"] = float(np.mean(aps))
    return res, oof


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")
    abl = json.loads((RES_DIR / "ablation_results.json").read_text())

    _, base_oof = eval_transfer(base_mod, bench)

    variants = [
        ("gwas_only", {"mode": "genetics_only", "use_literature": False, "use_llm": False}),
        ("expression_only", {"mode": "expression_only", "use_literature": False, "use_llm": False}),
        ("network_only", {"mode": "network_only", "use_literature": False, "use_llm": False}),
        ("multiomic_nolit", {"mode": "full", "use_literature": False, "use_llm": False}),
        ("multiomic_nolit_llm", {"mode": "full", "use_literature": False, "use_llm": True}),
        ("multiomic_lit_nollm", {"mode": "full", "use_literature": True, "use_llm": False}),
        ("full_ai_guided", {"mode": "full", "use_literature": True, "use_llm": True}),
    ]

    oofs = {}
    for vname, vcfg in variants:
        pri.ACTIVE_CONFIG.update({
            "mode": "full",
            "use_literature": True,
            "use_llm": True,
            "use_cross_disease_genetics": True,
            "drop_cross_on_transfer": True,
            "drop_class_flags_on_transfer": True,
            "drop_dpg_from_supervised": True,
            "domain_align_transfer": False,
            "target_model": "ensemble_v4",
            "dir_model": "ensemble_v1",
            "pair_model": "ensemble_v4",
        })
        pri.ACTIVE_CONFIG.update(vcfg)
        xfer, x_oof = eval_transfer(pri, bench)
        abl["ablations"][vname].update(xfer)
        if vname in ("multiomic_nolit", "full_ai_guided"):
            oofs[vname] = x_oof
        print(
            f"[{vname:22s}] xfer={xfer['cross_disease_transfer_auprc']:.4f} "
            f"(A->AD={xfer['transfer_asthma_to_atopic_dermatitis_auprc']:.4f}, "
            f"AD->A={xfer['transfer_atopic_dermatitis_to_asthma_auprc']:.4f})",
            flush=True,
        )

    boot = abl["bootstrap"]
    for key in ("transfer_asthma_to_atopic_dermatitis", "transfer_atopic_dermatitis_to_asthma"):
        y, s_full = oofs["full_ai_guided"][key]
        _, s_nolit = oofs["multiomic_nolit"][key]
        _, s_base = base_oof[key]
        boot["cis"][key] = {
            "full_ai_guided": bootstrap_ci(y, s_full, average_precision_score, n_boot=1000, seed=42),
            "multiomic_nolit": bootstrap_ci(y, s_nolit, average_precision_score, n_boot=1000, seed=42),
            "baseline_ref": bootstrap_ci(y, s_base, average_precision_score, n_boot=1000, seed=42),
        }
        boot["paired_tests_vs_baseline"][key] = paired_bootstrap_test(
            y, s_full, s_base, average_precision_score, n_boot=1000, seed=42
        )
        boot["paired_tests_nolit_vs_baseline"][key] = paired_bootstrap_test(
            y, s_nolit, s_base, average_precision_score, n_boot=1000, seed=42
        )

    # Recompute BH-FDR across all 8 tests
    test_keys = list(boot["paired_tests_vs_baseline"].keys())
    p_full = [boot["paired_tests_vs_baseline"][k]["p_value"] for k in test_keys]
    p_nolit = [boot["paired_tests_nolit_vs_baseline"][k]["p_value"] for k in test_keys]
    _, q_full, _, _ = multipletests(p_full, method="fdr_bh")
    _, q_nolit, _, _ = multipletests(p_nolit, method="fdr_bh")
    for k, qf, qn in zip(test_keys, q_full, q_nolit):
        boot["paired_tests_vs_baseline"][k]["fdr_q"] = float(qf)
        boot["paired_tests_nolit_vs_baseline"][k]["fdr_q"] = float(qn)

    (RES_DIR / "ablation_results.json").write_text(json.dumps(abl, indent=2))

    # Update metrics.json
    f = abl["ablations"]["full_ai_guided"]
    metrics = json.loads((RES_DIR / "metrics.json").read_text())
    metrics["cross_disease_transfer_auprc"] = f["cross_disease_transfer_auprc"]
    metrics["transfer_asthma_to_ad_auprc"] = f["transfer_asthma_to_atopic_dermatitis_auprc"]
    metrics["transfer_ad_to_asthma_auprc"] = f["transfer_atopic_dermatitis_to_asthma_auprc"]
    (RES_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Update autoresearch_iterations.json
    auto = json.loads((RES_DIR / "autoresearch_iterations.json").read_text())
    auto[-1]["metrics"].update({
        "cross_disease_transfer_auprc": f["cross_disease_transfer_auprc"],
        "transfer_asthma_to_atopic_dermatitis_auprc": f["transfer_asthma_to_atopic_dermatitis_auprc"],
        "transfer_asthma_to_atopic_dermatitis_auroc": f["transfer_asthma_to_atopic_dermatitis_auroc"],
        "transfer_atopic_dermatitis_to_asthma_auprc": f["transfer_atopic_dermatitis_to_asthma_auprc"],
        "transfer_atopic_dermatitis_to_asthma_auroc": f["transfer_atopic_dermatitis_to_asthma_auroc"],
    })
    (RES_DIR / "autoresearch_iterations.json").write_text(json.dumps(auto, indent=2))

    print(f"[Done] Updated cross-disease transfer metrics & bootstrap tests in {time.time()-t0:.1f}s.", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
