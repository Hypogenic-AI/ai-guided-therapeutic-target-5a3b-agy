"""Diagnostic analysis of cross-disease transfer false positives, Asthma vs AD feature shifts,
and hard-matched synergistic target-pair performance (runs on DSI Slurm)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data, load_module_from_path


def eval_transfer_detailed(mod, bench: dict, label: str):
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]
    gene_info = pd.read_parquet(WS / "artifacts" / "features" / "gene_info.parquet").set_index("ensembl_id")
    feat_a = pd.read_parquet(WS / "artifacts" / "features" / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(WS / "artifacts" / "features" / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")

    print(f"\n=== TRANSFER DIAGNOSTICS: {label} ===", flush=True)
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        src_info = bench["diseases"][src]
        tgt_info = bench["diseases"][tgt]
        src_only = src_info["pos_genes"] - overlap_pos
        tgt_only = tgt_info["pos_genes"] - overlap_pos
        tr_lbl = dict(src_info["labels"])

        for scope_name, pool in [
            ("tgt_univ", tgt_info["universe"]),
            ("union_univ", union_univ),
            ("full_genome", all_genome),
        ]:
            te = [g for g in pool if g not in overlap_pos]
            y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
            preds = mod.score_targets(tgt, te, train_labels=tr_lbl, source_disease=src)
            s = np.array([preds[g] for g in te], dtype=float)
            ap = float(average_precision_score(y, s))
            au = float(roc_auc_score(y, s))
            top50 = np.argsort(s)[::-1][:50]
            fp50_src = float(np.mean([te[i] in src_only for i in top50]))
            tp50 = int(np.sum(y[top50] == 1))
            print(
                f"  {src:17s}->{tgt:17s} [{scope_name:11s}] n={len(te):5d} pos={int(y.sum()):3d} | "
                f"AUPRC={ap:.4f} AUROC={au:.4f} | top50: TP={tp50:2d}, src_only_FP_rate={fp50_src:.3f}",
                flush=True,
            )
            if scope_name == "union_univ" and label == "current_prioritizer":
                # Print top-15 predictions to see what causes false positives
                print(f"    Top-15 predictions ({src}->{tgt}, union_univ):", flush=True)
                tgt_f = feat_ad if tgt == "atopic_dermatitis" else feat_a
                for rank, idx in enumerate(top50[:15], 1):
                    g = te[idx]
                    sym = str(gene_info.loc[g, "symbol"]) if g in gene_info.index else g
                    tag = "TP" if y[idx] == 1 else ("SRC_ONLY_FP" if g in src_only else "OTHER_FP")
                    lit = float(tgt_f.loc[g, "ds_europepmc"]) if g in tgt_f.index else 0.0
                    gen = float(tgt_f.loc[g, "own_genetic_sum"]) if g in tgt_f.index else 0.0
                    rwr = float(tgt_f.loc[g, "rwr_genetic_log"]) if g in tgt_f.index else 0.0
                    tr = float(tgt_f.loc[g, "intrinsic_any_tract_score"]) if g in tgt_f.index else 0.0
                    geo = float(tgt_f.loc[g, "geo_abs_tstat_primary"]) if g in tgt_f.index else 0.0
                    in_tgt_u = int(g in set(tgt_info["universe"]))
                    print(
                        f"      #{rank:2d} {sym:10s} ({tag:11s}) score={s[idx]:.4f} in_tgt_u={in_tgt_u} "
                        f"gen={gen:.2f} lit={lit:.2f} rwr={rwr:.2f} geo={geo:.2f} tract={tr:.2f}",
                        flush=True,
                    )
        # Check how many tgt_only positives are in src_info['labels'] as 0!
        tgt_only_in_src_neg = sum(1 for g in tgt_only if tr_lbl.get(g, -1) == 0)
        src_only_in_tgt_univ = sum(1 for g in src_only if g in set(tgt_info["universe"]))
        print(
            f"  [Info] {src}->{tgt}: tgt_only={len(tgt_only)} ({tgt_only_in_src_neg} labeled 0 in src train), "
            f"src_only={len(src_only)} ({src_only_in_tgt_univ} in tgt_univ)",
            flush=True,
        )


def inspect_feature_shifts():
    pri._load_feature_store()
    df_a = pri._CACHE["tables"]["asthma"]
    df_ad = pri._CACHE["tables"]["atopic_dermatitis"]
    cols_check = [
        "ds_gwas_credible_sets", "ds_gene_burden", "ds_impc", "ds_europepmc",
        "own_genetic_sum", "ev_gwas_count_log", "ev_gwas_max_neglog10p",
        "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
        "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
        "rwr_genetic_log", "rwr_geo_log", "rwr_lit_log", "guney_prox_z",
        "pw_loo_genetic_max", "pw_loo_geo_max", "pw_loo_lit_max",
        "llm_has_pred", "llm_priority", "intrinsic_any_tract_score",
    ]
    print("\n=== ASTHMA VS AD FEATURE DISTRIBUTION SHIFTS (all 20,830 genes) ===", flush=True)
    for c in cols_check:
        va = df_a[c].to_numpy(dtype=float)
        vd = df_ad[c].to_numpy(dtype=float)
        print(
            f"  {c:30s} | A: mean={va.mean():.3f} sd={va.std():.3f} nz={np.mean(va!=0):.3f} q99={np.quantile(va,0.99):.3f} | "
            f"AD: mean={vd.mean():.3f} sd={vd.std():.3f} nz={np.mean(vd!=0):.3f} q99={np.quantile(vd,0.99):.3f}",
            flush=True,
        )


def eval_pairs_detailed(mod, bench: dict, label: str):
    print(f"\n=== PAIR BENCHMARK DIAGNOSTICS: {label} ===", flush=True)
    for key, desc in [
        ("pair_labels", "easy_univ_5x"),
        ("hard_clin_pair_labels_5x", "hard_clin_5x"),
        ("hard_clin_pair_labels_10x", "hard_clin_10x"),
        ("hard_pool_pair_labels_10x", "hard_pool_10x"),
    ]:
        aps_cv, aps_td = [], []
        per_dis = []
        for dis in ("asthma", "atopic_dermatitis"):
            plbl = bench["diseases"][dis][key]
            pairs = sorted(plbl.keys())
            y = np.array([plbl[p] for p in pairs], dtype=int)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(pairs), dtype=float)
            for tr, te in skf.split(np.arange(len(pairs)), y):
                tr_p = {pairs[i]: int(y[i]) for i in tr}
                preds = mod.score_target_pairs(dis, [pairs[i] for i in te], train_pair_labels=tr_p)
                for i in te:
                    oof[i] = float(preds[pairs[i]])
            ap_cv = float(average_precision_score(y, oof))
            aps_cv.append(ap_cv)

            all_g = sorted({g for p in pairs for g in p})
            rng_td = np.random.default_rng(42 + 17)
            g_fold = {g: int(f) for g, f in zip(all_g, rng_td.integers(0, 5, size=len(all_g)))}
            oof_td = np.full(len(pairs), np.nan, dtype=float)
            for f in range(5):
                te_idx = [i for i, (a, b) in enumerate(pairs) if min(g_fold[a], g_fold[b]) == f]
                te_g = {g for i in te_idx for g in pairs[i]}
                tr_p = {pairs[i]: int(y[i]) for i in range(len(pairs)) if pairs[i][0] not in te_g and pairs[i][1] not in te_g}
                if te_idx and len(set(tr_p.values())) >= 2:
                    preds = mod.score_target_pairs(dis, [pairs[i] for i in te_idx], train_pair_labels=tr_p)
                    for i in te_idx:
                        oof_td[i] = float(preds[pairs[i]])
            val = np.isfinite(oof_td)
            ap_td = float(average_precision_score(y[val], oof_td[val]))
            aps_td.append(ap_td)
            per_dis.append(f"{dis[:3]}=({ap_cv:.4f}/td={ap_td:.4f}, n={len(pairs)}, pos={int(y.sum())})")
        print(
            f"  [{desc:13s}] mean_CV={np.mean(aps_cv):.4f} mean_TD={np.mean(aps_td):.4f} | " + " | ".join(per_dis),
            flush=True,
        )


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")

    inspect_feature_shifts()
    eval_transfer_detailed(base_mod, bench, "baseline_ref")
    eval_transfer_detailed(pri, bench, "current_prioritizer")
    eval_pairs_detailed(base_mod, bench, "baseline_ref")
    eval_pairs_detailed(pri, bench, "current_prioritizer")
    print(f"\n[Done] Diagnostics finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
