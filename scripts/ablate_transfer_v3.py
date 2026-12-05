"""Transfer v3 ablation: test symmetric within-disease empirical -log10(1 - p) tail-quantile
alignment (genome_tail_log10) vs sparse_pct_z vs genome_z, plus ET/RF/HGB/LR ensembles,
prio_tissueSpecificity/celltypeSpecificity, and strict literature/LLM ablations (DSI Slurm)."""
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

TRANSFER_CORE_V3 = [
    # Disease-conditioned genetic / functional evidence
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_max_score", "ev_gwas_sum_log",
    "ev_impc_max_score", "ev_burden_max_score",
    # Disease-conditioned transcriptomics & aligned target-tissue HPA
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
    "hpa_type2_immune_mean", "hpa_innate_myeloid_mean", "hpa_tissue_tau", "hpa_celltype_tau",
    # Disease-conditioned network propagation & LOO pathway enrichment
    "rwr_genetic_log", "rwr_geo_log", "nbr_gen_mean", "nbr_gen_max",
    "guney_prox_z", "pw_loo_genetic_max", "pw_loo_genetic_mean", "pw_loo_geo_max",
    # Compact intrinsic druggability & constraint (matching baseline's tissue/celltype specificity)
    "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
    "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
    # Disease-evidence x tractability interactions
    "genetic_x_tract", "rwr_x_tract", "geo_x_tract", "pw_gen_x_tract", "allergic_expr_x_tract",
]

LIT_COLS_XFER = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract"]
LLM_COLS_XFER = ["llm_priority"]

# Columns where smaller/negative values mean stronger signal (invert before upper-tail log10!)
INVERT_COLS = {"guney_prox_z", "gnomad_lof_oe"}
# Binary/indicator columns kept as 0/1 (no tail stretch)
BINARY_COLS = {
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
}


def build_alignment_views():
    pri._load_feature_store()
    mats = pri._CACHE["mats"]
    mats_z = pri._CACHE["mats_z"]
    all_cols = pri._CACHE["all_cols"]

    mats_tail: Dict[str, np.ndarray] = {}
    mats_tail_z: Dict[str, np.ndarray] = {}
    mats_spz: Dict[str, np.ndarray] = {}

    for dis, m in mats.items():
        n, d = m.shape
        out_tail = np.zeros_like(m, dtype=np.float64)
        out_spz = np.zeros_like(m, dtype=np.float64)
        for j, cname in enumerate(all_cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_tail[:, j] = col
                out_spz[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            # 1) Symmetric empirical -log10(1 - p_genome) upper-tail score!
            #    For sparse non-negative columns: exact 0 stays 0.0; positive values get -log10(1 - rank_genome / (n+1))
            #    So top-1% in Asthma == 2.0 and top-1% in AD == 2.0 symmetrically!
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tail_val = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))
            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS:
                out_tail[:, j] = np.where(col > 0.0, tail_val, 0.0)
            else:
                out_tail[:, j] = tail_val

            # 2) Original sparse_pct_z for comparison
            if cmin >= -1e-12 and z_frac >= 0.20 and cname not in INVERT_COLS:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    r_nz = stats.rankdata(col[nz]) / float(n_nz)
                    out_spz[nz, j] = 0.5 + 2.0 * r_nz
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
            else:
                out_spz[:, j] = mats_z[dis][:, j]

        mats_tail[dis] = out_tail
        # Also z-normalized tail (same mean=0, sd=1 genome-wide across diseases)
        mu = out_tail.mean(axis=0, keepdims=True)
        sd = out_tail.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        mats_tail_z[dis] = np.clip((out_tail - mu) / sd, -6.0, 6.0)
        mats_spz[dis] = out_spz

    # Also build clean disease-only interaction features computed AFTER tail-quantile alignment!
    # E.g. tail_gen * tract, tail_rwr * tract, tail_lit * tract, tail_pw_gen * tract, tail_pw_lit * tract, tail_rwr_lit * tract
    c2i = pri._CACHE["col_to_idx"]
    tail_inter = {}
    for dis in ("asthma", "atopic_dermatitis"):
        mt = mats_tail[dis]
        tr = mats[dis][:, c2i["intrinsic_any_tract_score"]]
        tr_soft = 0.20 + tr
        tail_inter[dis] = np.column_stack([
            mt[:, c2i["own_genetic_sum"]] * tr_soft,
            mt[:, c2i["rwr_genetic_log"]] * tr_soft,
            mt[:, c2i["pw_loo_genetic_max"]] * tr_soft,
            mt[:, c2i["geo_abs_tstat_primary"]] * tr_soft,
            mt[:, c2i["ds_europepmc"]] * tr_soft,
            mt[:, c2i["rwr_lit_log"]] * tr_soft,
            mt[:, c2i["pw_loo_lit_max"]] * tr_soft,
        ])
    return {"raw": mats, "genome_z": mats_z, "tail_log10": mats_tail, "tail_z": mats_tail_z, "sparse_pct_z": mats_spz}, tail_inter


def eval_cfg(bench, views, tail_inter, view_name, cols, add_tail_inter, model_fn, label, train_scope="src_univ"):
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    c_idx = np.array([c2i[c] for c in cols if c in c2i], dtype=int)
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]

    use_lit = "ds_europepmc" in cols
    inter_cols = [0, 1, 2, 3, 4, 5, 6] if use_lit else [0, 1, 2, 3]

    def get_X(dis, genes):
        gi = np.array([g2i[g] for g in genes], dtype=int)
        X = views[view_name][dis][gi][:, c_idx]
        if add_tail_inter:
            X = np.hstack([X, tail_inter[dis][gi][:, inter_cols]])
        return X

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
        X_tr = get_X(src, tr_genes)
        X_te = get_X(tgt, te_all)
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
        f"{label:48s} | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
        f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
        f"genome={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
        f"au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
        flush=True,
    )
    return out


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    views, tail_inter = build_alignment_views()

    def mk_lr(C=0.02):
        def fn(Xtr, ytr, Xte):
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Xt_te = np.clip(sc.transform(Xte), -6, 6)
            m = LogisticRegression(C=C, max_iter=800, random_state=42).fit(Xt_tr, ytr)
            return m.predict_proba(Xt_te)[:, 1]
        return fn

    def mk_et(depth=6, min_leaf=8, n_est=300):
        def fn(Xtr, ytr, Xte):
            m = ExtraTreesClassifier(
                n_estimators=n_est, max_depth=depth, min_samples_leaf=min_leaf,
                max_features="sqrt", random_state=42, n_jobs=1,
            ).fit(Xtr, ytr)
            return m.predict_proba(Xte)[:, 1]
        return fn

    def mk_rf(depth=6, min_leaf=8, n_est=300):
        def fn(Xtr, ytr, Xte):
            m = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, min_samples_leaf=min_leaf,
                max_features="sqrt", random_state=42, n_jobs=1,
            ).fit(Xtr, ytr)
            return m.predict_proba(Xte)[:, 1]
        return fn

    def mk_hgb(depth=3, leaves=8, min_leaf=30, l2=25.0):
        def fn(Xtr, ytr, Xte):
            m = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.03, max_depth=depth, max_leaf_nodes=leaves,
                min_samples_leaf=min_leaf, l2_regularization=l2, max_features=0.65, random_state=42,
            ).fit(Xtr, ytr)
            return m.predict_proba(Xte)[:, 1]
        return fn

    def mk_ens(w_et, w_rf, w_hgb, w_lr, et_d=6, et_l=8, C=0.02, space="prob"):
        def fn(Xtr, ytr, Xte):
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Xt_te = np.clip(sc.transform(Xte), -6, 6)
            parts = []
            if w_et > 0:
                p = ExtraTreesClassifier(n_estimators=300, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                parts.append((w_et, p))
            if w_rf > 0:
                p = RandomForestClassifier(n_estimators=260, max_depth=et_d, min_samples_leaf=et_l, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                parts.append((w_rf, p))
            if w_hgb > 0:
                p = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.03, max_depth=3, max_leaf_nodes=8, min_samples_leaf=30, l2_regularization=25.0, max_features=0.65, random_state=42).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                parts.append((w_hgb, p))
            if w_lr > 0:
                p = LogisticRegression(C=C, max_iter=800, random_state=42).fit(Xt_tr, ytr).predict_proba(Xt_te)[:, 1]
                parts.append((w_lr, p))
            if space == "prob":
                return sum(w * p for w, p in parts)
            elif space == "geom":
                # Geometric mean of probabilities (soft conjunction, avoids logit explosion!)
                logp = sum(w * np.log(np.clip(p, 1e-4, 1.0)) for w, p in parts)
                return np.exp(logp)
            else:
                def tl(q):
                    qc = np.clip(q, 0.005, 0.995)
                    return np.log(qc / (1.0 - qc))
                lb = sum(w * tl(p) for w, p in parts)
                return 1.0 / (1.0 + np.exp(-lb))
        return fn

    cols_full = TRANSFER_CORE_V3 + LIT_COLS_XFER + LLM_COLS_XFER
    cols_nollm = TRANSFER_CORE_V3 + LIT_COLS_XFER
    cols_nolit = TRANSFER_CORE_V3 + LLM_COLS_XFER
    cols_base = TRANSFER_CORE_V3

    print("=== 1. SYMMETRIC TAIL_LOG10 VS OTHER ALIGNMENTS (full_cols + tail_inter) ===", flush=True)
    for vn in ("tail_log10", "tail_z", "sparse_pct_z", "genome_z", "raw"):
        for mname, mfn in [
            ("lr_0.02", mk_lr(0.02)),
            ("et_d5_l12", mk_et(5, 12)),
            ("et_d6_l8", mk_et(6, 8)),
            ("et_d8_l6", mk_et(8, 6)),
            ("rf_d6_l8", mk_rf(6, 8)),
            ("hgb_d3_l30", mk_hgb(3, 8, 30, 25.0)),
        ]:
            eval_cfg(bench, views, tail_inter, vn, cols_full, True, mfn, f"{vn:12s}|+ti|{mname}")

    print("\n=== 2. WITHOUT TAIL_INTER VS WITH TAIL_INTER ON tail_log10 ===", flush=True)
    for add_ti in (False, True):
        for fs_name, cols in [("full", cols_full), ("nollm", cols_nollm), ("nolit", cols_nolit), ("base", cols_base)]:
            for mname, mfn in [
                ("et_d6_l8", mk_et(6, 8)),
                ("ens_et45_rf30_hgb25_prob", mk_ens(0.45, 0.30, 0.25, 0.0, 6, 8, space="prob")),
                ("ens_et45_rf30_hgb25_geom", mk_ens(0.45, 0.30, 0.25, 0.0, 6, 8, space="geom")),
                ("ens_et40_rf25_hgb20_lr15_prob", mk_ens(0.40, 0.25, 0.20, 0.15, 6, 8, C=0.01, space="prob")),
                ("ens_et40_rf25_hgb20_lr15_geom", mk_ens(0.40, 0.25, 0.20, 0.15, 6, 8, C=0.01, space="geom")),
            ]:
                eval_cfg(bench, views, tail_inter, "tail_log10", cols, add_ti, mfn, f"tail|ti={int(add_ti)}|{fs_name:5s}|{mname}")

    print("\n=== 3. ROBUSTNESS CHECK UNDER UNION_UNIV TRAINING LABELS ===", flush=True)
    for vn in ("tail_log10", "sparse_pct_z"):
        for mname, mfn in [
            ("et_d6_l8", mk_et(6, 8)),
            ("ens_et45_rf30_hgb25_prob", mk_ens(0.45, 0.30, 0.25, 0.0, 6, 8, space="prob")),
            ("ens_et40_rf25_hgb20_lr15_geom", mk_ens(0.40, 0.25, 0.20, 0.15, 6, 8, C=0.01, space="geom")),
        ]:
            eval_cfg(bench, views, tail_inter, vn, cols_full, True, mfn, f"UNION_TR|{vn[:8]}|{mname}", train_scope="union_univ")

    print(f"\n[Done] Transfer v3 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
