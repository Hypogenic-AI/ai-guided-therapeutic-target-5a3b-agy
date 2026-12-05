"""Transfer v6 (final selection): Test winning compact domain-invariant feature sets combining
ext_gen + inter + broad_mem_loc + llm_prio (with and without lit/hpa/geo), plus dual-view
(Full Multi-Modal + Lit-Free Multi-Omic) aligned probability/geometric ensembles."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

CORE_NOLIT = [
    # Disease-conditioned genetic / functional evidence
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_max_score", "ev_impc_max_score", "ev_burden_max_score",
    # Disease-conditioned network propagation & LOO pathway enrichment
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max", "guney_prox_z",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    # Compact intrinsic druggability, constraint & broad membrane/secreted localization (NO loc_mitochondria!)
    "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "prio_tissueDistribution", "prio_celltypeDistribution",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_sm_med_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
    "loc_secreted", "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
    # Disease-evidence x tractability interactions
    "genetic_x_tract", "rwr_x_tract", "geo_x_tract", "pw_gen_x_tract", "allergic_expr_x_tract",
    # Blinded LLM priority (without llm_has_pred)
    "llm_priority",
]

HPA_COMPACT = [
    "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
    "hpa_type2_immune_mean", "hpa_innate_myeloid_mean", "hpa_tissue_tau", "hpa_celltype_tau",
]
GEO_COMPACT = [
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "rwr_geo_log", "pw_loo_geo_max",
]
LIT_FULL = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract"]
LIT_LITE = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max"]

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

    def get_X(view_name, dis, genes, cols):
        c_idx = np.array([c2i[c] for c in cols if c in c2i], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return views[view_name][dis][gi][:, c_idx]

    def eval_predictor(label, pred_fn, train_scope="src_univ"):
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
            scores = pred_fn(src, tgt, tr_genes, y_tr, te_all)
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
            f"{label:48s} | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} | au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def fit_branch(src, tgt, tr_g, y_tr, te_g, cols, vn, kind="et_hgb_lr", et_d=6, et_l=10):
        Xtr = get_X(vn, src, tr_g, cols)
        Xte = get_X(vn, tgt, te_g, cols)
        if kind == "et":
            return ExtraTreesClassifier(n_estimators=300, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
        if kind == "et_rf":
            p1 = ExtraTreesClassifier(n_estimators=300, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            p2 = RandomForestClassifier(n_estimators=260, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            return 0.65 * p1 + 0.35 * p2
        if kind == "et_hgb_lr":
            p1 = ExtraTreesClassifier(n_estimators=300, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            p2 = HistGradientBoostingClassifier(max_iter=110, learning_rate=0.03, max_depth=2, max_leaf_nodes=6, min_samples_leaf=35, l2_regularization=30.0, max_features=0.65, random_state=42).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            sc = StandardScaler()
            p3 = LogisticRegression(C=0.015, max_iter=800, random_state=42).fit(np.clip(sc.fit_transform(Xtr), -6, 6), y_tr).predict_proba(np.clip(sc.transform(Xte), -6, 6))[:, 1]
            return 0.55 * p1 + 0.25 * p2 + 0.20 * p3
        if kind == "et_hgb_lr_geom":
            p1 = ExtraTreesClassifier(n_estimators=300, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            p2 = HistGradientBoostingClassifier(max_iter=110, learning_rate=0.03, max_depth=2, max_leaf_nodes=6, min_samples_leaf=35, l2_regularization=30.0, max_features=0.65, random_state=42).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
            sc = StandardScaler()
            p3 = LogisticRegression(C=0.015, max_iter=800, random_state=42).fit(np.clip(sc.fit_transform(Xtr), -6, 6), y_tr).predict_proba(np.clip(sc.transform(Xte), -6, 6))[:, 1]
            return np.exp(0.55 * np.log(np.clip(p1, 1e-4, 1.0)) + 0.25 * np.log(np.clip(p2, 1e-4, 1.0)) + 0.20 * np.log(np.clip(p3, 1e-4, 1.0)))
        raise ValueError(kind)

    sets = {
        "S1_core_nolit": CORE_NOLIT,
        "S2_core_litfull": CORE_NOLIT + LIT_FULL,
        "S3_core_litlite": CORE_NOLIT + LIT_LITE,
        "S4_core_hpa_nolit": CORE_NOLIT + HPA_COMPACT,
        "S5_core_hpa_litfull": CORE_NOLIT + HPA_COMPACT + LIT_FULL,
        "S6_core_hpa_geo_nolit": CORE_NOLIT + HPA_COMPACT + GEO_COMPACT,
        "S7_core_hpa_geo_litfull": CORE_NOLIT + HPA_COMPACT + GEO_COMPACT + LIT_FULL,
    }

    print("=== 1. SINGLE-VIEW FEATURE SETS ON tail_log10 (ET d=6 l=10 & ET+HGB+LR) ===", flush=True)
    for sname, scols in sets.items():
        eval_predictor(f"{sname}|tail|et_d6", lambda s, t, tg, y, eg, c=scols: fit_branch(s, t, tg, y, eg, c, "tail_log10", "et", 6, 10))
        eval_predictor(f"{sname}|tail|et_hgb_lr", lambda s, t, tg, y, eg, c=scols: fit_branch(s, t, tg, y, eg, c, "tail_log10", "et_hgb_lr", 6, 10))
        eval_predictor(f"{sname}|tail|et_hgb_lr_geom", lambda s, t, tg, y, eg, c=scols: fit_branch(s, t, tg, y, eg, c, "tail_log10", "et_hgb_lr_geom", 6, 10))

    print("\n=== 2. DUAL-VIEW (FULL + LIT-FREE) BLENDS ON tail_log10 ===", flush=True)
    for base_name, full_cols, nolit_cols in [
        ("S2+S1 (core)", sets["S2_core_litfull"], sets["S1_core_nolit"]),
        ("S5+S4 (core+hpa)", sets["S5_core_hpa_litfull"], sets["S4_core_hpa_nolit"]),
        ("S7+S6 (core+hpa+geo)", sets["S7_core_hpa_geo_litfull"], sets["S6_core_hpa_geo_nolit"]),
    ]:
        for kind in ("et", "et_hgb_lr", "et_hgb_lr_geom"):
            for w_full in (0.50, 0.65):
                def mk_dual(fc, nc, k, wf, blend_geom=False):
                    def fn(s, t, tg, y, eg):
                        pf = fit_branch(s, t, tg, y, eg, fc, "tail_log10", k, 6, 10)
                        pn = fit_branch(s, t, tg, y, eg, nc, "tail_log10", k, 6, 10)
                        if blend_geom:
                            return np.exp(wf * np.log(np.clip(pf, 1e-4, 1.0)) + (1.0 - wf) * np.log(np.clip(pn, 1e-4, 1.0)))
                        return wf * pf + (1.0 - wf) * pn
                    return fn
                eval_predictor(f"DUAL {base_name}|{kind}|wf={w_full:.2f}|prob", mk_dual(full_cols, nolit_cols, kind, w_full, False))
                eval_predictor(f"DUAL {base_name}|{kind}|wf={w_full:.2f}|geom", mk_dual(full_cols, nolit_cols, kind, w_full, True))

    print("\n=== 3. DUAL-ALIGNMENT (tail_log10 + raw/spz) & UNION_TR CHECK ===", flush=True)
    for base_name, full_cols, nolit_cols in [
        ("S2+S1 (core)", sets["S2_core_litfull"], sets["S1_core_nolit"]),
        ("S5+S4 (core+hpa)", sets["S5_core_hpa_litfull"], sets["S4_core_hpa_nolit"]),
    ]:
        def mk_multi_view(fc, nc, vn2="raw"):
            def fn(s, t, tg, y, eg):
                p1 = fit_branch(s, t, tg, y, eg, fc, "tail_log10", "et_hgb_lr", 6, 10)
                p2 = fit_branch(s, t, tg, y, eg, nc, "tail_log10", "et_hgb_lr", 6, 10)
                p3 = fit_branch(s, t, tg, y, eg, fc, vn2, "et", 6, 10)
                return np.exp(0.40 * np.log(np.clip(p1, 1e-4, 1.0)) + 0.35 * np.log(np.clip(p2, 1e-4, 1.0)) + 0.25 * np.log(np.clip(p3, 1e-4, 1.0)))
            return fn
        eval_predictor(f"MV {base_name}|tail+raw|src_tr", mk_multi_view(full_cols, nolit_cols, "raw"), "src_univ")
        eval_predictor(f"MV {base_name}|tail+raw|UNION_TR", mk_multi_view(full_cols, nolit_cols, "raw"), "union_univ")
        eval_predictor(f"MV {base_name}|tail+spz|src_tr", mk_multi_view(full_cols, nolit_cols, "sparse_pct_z"), "src_univ")
        eval_predictor(f"MV {base_name}|tail+spz|UNION_TR", mk_multi_view(full_cols, nolit_cols, "sparse_pct_z"), "union_univ")

    print(f"\n[Done] Transfer v6 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
