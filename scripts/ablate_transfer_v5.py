"""Transfer v5: Inspect top-15 of baseline_ref & best ET, run systematic feature-group
leave-one-out / add-one-in ablation, and test compact razor-sharp 18-35 feature sets
with tuned ET/RF/HGB/LR across tgt_univ, union_univ, full_genome, and union_tr."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data, load_module_from_path

GROUPS: Dict[str, List[str]] = {
    "base_ot_ds": [
        "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
    ],
    "ext_gen": [
        "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
        "ev_gwas_count_log", "ev_gwas_max_score", "ev_impc_max_score", "ev_burden_max_score",
    ],
    "base_meta": [
        "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
        "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
        "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
        "prio_tissueSpecificity", "prio_celltypeSpecificity",
    ],
    "ext_tract": [
        "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
        "tract_sm_med_quality_pocket", "tract_ab_go_cc_high_conf",
        "prio_tissueDistribution", "prio_celltypeDistribution",
    ],
    "net_gen": [
        "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max", "guney_prox_z",
        "pw_loo_genetic_max", "pw_loo_genetic_mean",
    ],
    "geo": [
        "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log",
        "geo_abs_tstat_secondary", "rwr_geo_log", "pw_loo_geo_max",
    ],
    "hpa": [
        "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
        "hpa_type2_immune_mean", "hpa_innate_myeloid_mean", "hpa_tissue_tau", "hpa_celltype_tau",
    ],
    "inter": [
        "genetic_x_tract", "rwr_x_tract", "geo_x_tract", "pw_gen_x_tract", "allergic_expr_x_tract",
    ],
    "lit_full": [
        "ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract",
    ],
    "lit_lite": [
        "ds_europepmc", "rwr_lit_log", "pw_loo_lit_max",
    ],
    "llm_prio": [
        "llm_priority",
    ],
    "broad_mem_loc": [
        "loc_secreted", "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
    ],
}

INVERT_COLS = {"guney_prox_z", "gnomad_lof_oe"}
BINARY_COLS = {
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_sm_med_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "loc_secreted", "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
}


def build_views():
    pri._load_feature_store()
    mats = pri._CACHE["mats"]
    mats_z = pri._CACHE["mats_z"]
    all_cols = pri._CACHE["all_cols"]
    mats_tail, mats_spz = {}, {}
    for dis, m in mats.items():
        n, d = m.shape
        out_t = np.zeros_like(m, dtype=np.float64)
        out_s = np.zeros_like(m, dtype=np.float64)
        for j, cname in enumerate(all_cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_s[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))
            out_t[:, j] = np.where(col > 0.0, tv, 0.0) if (cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS) else tv
            if cmin >= -1e-12 and z_frac >= 0.20 and cname not in INVERT_COLS:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    out_s[nz, j] = 0.5 + 2.0 * (stats.rankdata(col[nz]) / float(n_nz))
                elif n_nz == 1:
                    out_s[nz, j] = 1.5
            else:
                out_s[:, j] = mats_z[dis][:, j]
        mats_tail[dis] = out_t
        mats_spz[dis] = out_s
    return {"raw": mats, "genome_z": mats_z, "tail_log10": mats_tail, "sparse_pct_z": mats_spz}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    views = build_views()
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]
    gene_info = pd.read_parquet(WS / "artifacts" / "features" / "gene_info.parquet").set_index("ensembl_id")

    # 1. Inspect baseline_ref top-12 on union_univ!
    print("=== 1. BASELINE_REF TOP-12 INSPECTION (union_univ) ===", flush=True)
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        src_info = bench["diseases"][src]
        tgt_info = bench["diseases"][tgt]
        src_only = src_info["pos_genes"] - overlap_pos
        te = [g for g in union_univ if g not in overlap_pos]
        y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
        preds = base_mod.score_targets(tgt, te, train_labels=dict(src_info["labels"]), source_disease=src)
        s = np.array([preds[g] for g in te], dtype=float)
        top12 = np.argsort(s)[::-1][:12]
        print(f"  baseline_ref {src}->{tgt}: AUPRC={average_precision_score(y, s):.4f} AUROC={roc_auc_score(y, s):.4f}", flush=True)
        for rk_i, idx in enumerate(top12, 1):
            g = te[idx]
            sym = str(gene_info.loc[g, "symbol"]) if g in gene_info.index else g
            tg = "TP" if y[idx] == 1 else ("SRC_ONLY_FP" if g in src_only else "OTHER_FP")
            m_t = views["raw"][tgt][g2i[g]]
            print(
                f"    #{rk_i:2d} {sym:10s} ({tg:11s}) sc={s[idx]:.4f} "
                f"gwas={m_t[c2i['ds_gwas_credible_sets']]:.2f} impc={m_t[c2i['ds_impc']]:.2f} "
                f"lit={m_t[c2i['ds_europepmc']]:.2f} tract={m_t[c2i['intrinsic_any_tract_score']]:.2f} "
                f"tspec={m_t[c2i['prio_tissueSpecificity']]:.2f}",
                flush=True,
            )

    def eval_fs(label, gnames, view_name, model_fn, train_scope="src_univ"):
        cols = []
        for gn in gnames:
            for c in GROUPS[gn]:
                if c in c2i and c not in cols:
                    cols.append(c)
        c_idx = np.array([c2i[c] for c in cols], dtype=int)
        out = {}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only = src_info["pos_genes"] - overlap_pos
            if train_scope == "src_univ":
                tr_genes = sorted(src_info["labels"].keys())
                y_tr = np.array([int(src_info["labels"][g]) for g in tr_genes], dtype=int)
            else:
                tr_genes = list(union_univ)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_genes], dtype=int)
            te_all = [g for g in all_genome if g not in overlap_pos]
            gi_tr = np.array([g2i[g] for g in tr_genes], dtype=int)
            gi_te = np.array([g2i[g] for g in te_all], dtype=int)
            X_tr = views[view_name][src][gi_tr][:, c_idx]
            X_te = views[view_name][tgt][gi_te][:, c_idx]
            scores = model_fn(X_tr, y_tr, X_te)
            smap = dict(zip(te_all, scores))
            tag = "a2ad" if src == "asthma" else "ad2a"
            for scope, pool in [("tgt", tgt_info["universe"]), ("union", union_univ), ("genome", all_genome)]:
                te = [g for g in pool if g not in overlap_pos]
                y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
                s = np.array([smap[g] for g in te], dtype=float)
                out[f"{tag}_{scope}_ap"] = float(average_precision_score(y, s))
                out[f"{tag}_{scope}_au"] = float(roc_auc_score(y, s))
                if scope == "union":
                    top50 = np.argsort(s)[::-1][:50]
                    out[f"{tag}_fp50"] = float(np.mean([te[i] in src_only for i in top50]))
        for sc in ("tgt", "union", "genome"):
            out[f"mean_{sc}_ap"] = 0.5 * (out[f"a2ad_{sc}_ap"] + out[f"ad2a_{sc}_ap"])
            out[f"mean_{sc}_au"] = 0.5 * (out[f"a2ad_{sc}_au"] + out[f"ad2a_{sc}_au"])
        print(
            f"{label:44s} (d={len(cols):2d}) | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} | au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def mk_lr(C=0.05):
        def fn(Xtr, ytr, Xte):
            sc = StandardScaler()
            return LogisticRegression(C=C, max_iter=800, random_state=42).fit(
                np.clip(sc.fit_transform(Xtr), -6, 6), ytr
            ).predict_proba(np.clip(sc.transform(Xte), -6, 6))[:, 1]
        return fn

    def mk_et(d=5, ml=12, mf="sqrt", cw=None):
        def fn(Xtr, ytr, Xte):
            return ExtraTreesClassifier(
                n_estimators=260, max_depth=d, min_samples_leaf=ml, max_features=mf,
                class_weight=cw, random_state=42, n_jobs=1,
            ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return fn

    def mk_hgb(d=3, leaves=8, ml=30, l2=25.0):
        def fn(Xtr, ytr, Xte):
            return HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.03, max_depth=d, max_leaf_nodes=leaves,
                min_samples_leaf=ml, l2_regularization=l2, max_features=0.65, random_state=42,
            ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return fn

    print("\n=== 2. PROGRESSIVE FEATURE-GROUP ADDITION (LR C=0.05 & ET d=5 ml=12 on tail_log10) ===", flush=True)
    combos = [
        ("G0: base16 (exact baseline cols)", ["base_ot_ds", "base_meta"]),
        ("G1: base16 + ext_tract", ["base_ot_ds", "base_meta", "ext_tract"]),
        ("G2: base16 + ext_tract + net_gen", ["base_ot_ds", "base_meta", "ext_tract", "net_gen"]),
        ("G3: G2 + lit_lite", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_lite"]),
        ("G4: G2 + lit_full", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full"]),
        ("G5: G2 + ext_gen", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "ext_gen"]),
        ("G6: G2 + geo", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "geo"]),
        ("G7: G2 + hpa", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "hpa"]),
        ("G8: G2 + inter", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "inter"]),
        ("G9: G2 + broad_mem_loc", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "broad_mem_loc"]),
        ("G10: G2 + lit_full + broad_mem_loc", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full", "broad_mem_loc"]),
        ("G11: G2 + lit_full + llm_prio", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full", "llm_prio"]),
        ("G12: G2 + lit_full + inter + broad_mem", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full", "inter", "broad_mem_loc"]),
        ("G13: G12 + hpa (NO geo)", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full", "inter", "broad_mem_loc", "hpa"]),
        ("G14: G12 + geo (NO hpa)", ["base_ot_ds", "base_meta", "ext_tract", "net_gen", "lit_full", "inter", "broad_mem_loc", "geo"]),
        ("G15: ALL groups", ["base_ot_ds", "ext_gen", "base_meta", "ext_tract", "net_gen", "geo", "hpa", "inter", "lit_full", "llm_prio", "broad_mem_loc"]),
    ]
    for name, gns in combos:
        eval_fs(f"{name}|LR", gns, "tail_log10", mk_lr(0.05))
        eval_fs(f"{name}|ET", gns, "tail_log10", mk_et(5, 12))

    print("\n=== 3. CHECK SAME COMBOS ON raw AND sparse_pct_z (ET d=5 ml=12) ===", flush=True)
    for name, gns in [combos[0], combos[2], combos[3], combos[4], combos[9], combos[10], combos[12], combos[13]]:
        eval_fs(f"RAW|{name}|ET", gns, "raw", mk_et(5, 12))
        eval_fs(f"SPZ|{name}|ET", gns, "sparse_pct_z", mk_et(5, 12))

    print(f"\n[Done] Transfer v5 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
