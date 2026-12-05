"""Transfer v9 Diagnostic: Inspect collider bias / negative weights, top-30 FPs,
and systematic feature-group + transform (raw vs tail vs rg) + monotonicity ablations
across target_univ, union_univ, and full_genome (and src_univ vs union_univ training)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_transfer_v8_factorized import (
    BLOCK_A_EXPR,
    BLOCK_A_FULL,
    BLOCK_A_GEN,
    BLOCK_A_GEO_ONLY,
    BLOCK_A_LIT,
    BLOCK_A_NET,
    BLOCK_B_MIN8,
    BLOCK_C_FULL,
    build_transfer_views,
)
from src import prioritizer as pri
from src.local_eval import build_benchmark_data, load_module_from_path


def fit_nn_lr(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, nonneg_mask: np.ndarray, reg: float = 20.0) -> np.ndarray:
    """L2-regularized LogisticRegression with non-negative constraints on disease-evidence features."""
    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    Xte_s = np.clip(sc.transform(Xte), -6.0, 6.0)
    d = Xtr_s.shape[1]

    def loss_and_grad(params):
        b = params[0]
        w = params[1:]
        z = np.clip(b + Xtr_s @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Binary cross-entropy + 0.5 * reg * ||w||^2
        loss = -np.sum(ytr * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - ytr) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        loss += 0.5 * reg * float(np.sum(w * w))
        diff = p - ytr
        gb = float(np.sum(diff))
        gw = Xtr_s.T @ diff + reg * w
        return loss, np.concatenate([[gb], gw])

    bounds = [(None, None)] + [(0.0, None) if nonneg_mask[j] else (None, None) for j in range(d)]
    init = np.zeros(d + 1, dtype=np.float64)
    init[0] = np.log(max(ytr.mean(), 1e-4) / max(1.0 - ytr.mean(), 1e-4))
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    b, w = res.x[0], res.x[1:]
    z_te = np.clip(b + Xte_s @ w, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z_te))


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_transfer_views()
    pri._load_feature_store()
    all_cols = pri._CACHE["all_cols"]
    base_c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    base_mats = pri._CACHE["mats"]
    base_tail = pri._CACHE["mats_tail"]
    base_spz = pri._CACHE["mats_spz"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]
    gene_info = pd.read_parquet(WS / "artifacts" / "features" / "gene_info.parquet").set_index("ensembl_id")

    # 1. Diagnose collider bias / learned LR weights in src_univ vs union_univ
    print("=== 1. COLLIDER BIAS DIAGNOSTIC: LEARNED LR WEIGHTS ON BLOCK A + B_MIN8 (tail vs raw) ===", flush=True)
    diag_cols = [
        "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
        "dt_genetic_association", "own_genetic_sum", "ev_gwas_count_log", "ev_expr_max_score",
        "rwr_genetic_log", "nbr_gen_max", "guney_prox_z", "pw_loo_genetic_max",
        "geo_abs_tstat_primary", "rwr_geo_log", "pw_loo_geo_max",
        "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
        "ds_europepmc", "dt_literature", "ds_uniprot_literature", "rwr_lit_log", "nbr_lit_max", "pw_loo_lit_max",
        "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
        "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket", "gnomad_pLI", "gnomad_lof_oe",
    ]
    for src in ("asthma", "atopic_dermatitis"):
        src_info = bench["diseases"][src]
        tr_g = sorted(src_info["labels"].keys())
        y_tr = np.array([int(src_info["labels"][g]) for g in tr_g], dtype=int)
        gi = np.array([g2i[g] for g in tr_g], dtype=int)
        ci = np.array([store["c2i"][c] for c in diag_cols], dtype=int)
        for vn in ("raw", "tail", "rg"):
            X = store["views"][vn][src][gi][:, ci]
            sc = StandardScaler()
            Xs = np.clip(sc.fit_transform(X), -6, 6)
            lr = LogisticRegression(C=0.03, max_iter=800, random_state=42).fit(Xs, y_tr)
            w = lr.coef_[0]
            neg_feats = [(diag_cols[j], round(float(w[j]), 3)) for j in np.argsort(w)[:8]]
            pos_feats = [(diag_cols[j], round(float(w[j]), 3)) for j in np.argsort(w)[::-1][:8]]
            print(f"[{src:17s} | {vn:4s}] TOP POS: {pos_feats}", flush=True)
            print(f"[{src:17s} | {vn:4s}] TOP NEG: {neg_feats}", flush=True)

    # 2. Check positive vs negative univariate AUROC of each column in src_univ vs union_univ vs tgt_univ!
    print("\n=== 2. UNIVARIATE AUROC OF FEATURES ON NON-OVERLAPPING TARGETS (target_univ vs union_univ) ===", flush=True)
    check_cols = sorted(set(
        pri.TRANSFER_CORE_NOLIT_COLS + pri.TRANSFER_HPA_GEO_COLS + pri.TRANSFER_LIT_COLS + diag_cols
    ) & set(all_cols))
    rows = []
    for c in check_cols:
        j = base_c2i[c]
        rec = {"col": c}
        for tgt in ("atopic_dermatitis", "asthma"):
            tgt_info = bench["diseases"][tgt]
            tag = "ad" if tgt == "atopic_dermatitis" else "a"
            for scope, pool in [("tgt", tgt_info["universe"]), ("uni", union_univ)]:
                te = [g for g in pool if g not in overlap_pos]
                y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
                v = np.array([base_mats[tgt][g2i[g], j] for g in te], dtype=float)
                rec[f"{tag}_{scope}_au"] = float(roc_auc_score(y, v)) if np.std(v) > 1e-12 else 0.5
                rec[f"{tag}_{scope}_ap"] = float(average_precision_score(y, v)) if np.std(v) > 1e-12 else 0.0
        rec["mean_uni_au"] = 0.5 * (rec["ad_uni_au"] + rec["a_uni_au"])
        rec["mean_uni_ap"] = 0.5 * (rec["ad_uni_ap"] + rec["a_uni_ap"])
        rows.append(rec)
    df_uni = pd.DataFrame(rows).sort_values("mean_uni_ap", ascending=False)
    print(df_uni.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    # 3. Inspect WHY BASELINE_REF beats E2_LR on union_univ: exact feature & transform bridge!
    print("\n=== 3. BRIDGE FROM BASELINE_REF TO FULL TRANSFER FEATURES ===", flush=True)
    def get_X_base(vn: str, dis: str, genes: Sequence[str], cols: Sequence[str]) -> np.ndarray:
        ci = np.array([base_c2i[c] for c in cols if c in base_c2i], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        m = base_mats[dis] if vn == "raw" else (base_tail[dis] if vn == "tail" else base_spz[dis])
        return m[gi][:, ci]

    def eval_pred(label: str, pred_fn, train_scope: str = "src_univ"):
        out = {}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only = src_info["pos_genes"] - overlap_pos
            if train_scope == "src_univ":
                tr_g = sorted(src_info["labels"].keys())
                y_tr = np.array([int(src_info["labels"][g]) for g in tr_g], dtype=int)
            else:
                tr_g = list(union_univ)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_g], dtype=int)
            te_all = [g for g in all_genome if g not in overlap_pos]
            scores = pred_fn(src, tgt, tr_g, y_tr, te_all)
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
        print(
            f"{label:52s} | "
            f"tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"uni={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_u=({out['a2ad_union_au']:.3f}/{out['ad2a_union_au']:.3f}) | "
            f"fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    BASE_DS = ["ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas"]
    BASE_META = [
        "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
        "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
        "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
        "prio_tissueSpecificity", "prio_celltypeSpecificity",
    ]
    META_RICH = BASE_META + [
        "prio_tissueDistribution", "prio_celltypeDistribution",
        "tract_sm_med_quality_pocket", "tract_ab_go_cc_high_conf",
        "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
        "loc_secreted", "loc_plasma_membrane",
    ]
    GEN_CLEAN = [
        "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
        "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
        "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_max_score", "ev_impc_max_score", "ev_burden_max_score",
    ]
    NET_CLEAN = [
        "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max", "guney_prox_z", "pw_loo_genetic_max", "pw_loo_genetic_mean",
    ]
    LIT_CLEAN = ["ds_europepmc", "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract"]
    INTER_CLEAN = ["genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "geo_x_tract"]
    GEO_CLEAN = ["geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary", "rwr_geo_log", "pw_loo_geo_max"]

    def lr_fn(cols, vn="raw", C=0.2, nonneg_cols=None, reg_nn=20.0):
        def fn(s, t, tg, y, eg):
            Xtr = get_X_base(vn, s, tg, cols)
            Xte = get_X_base(vn, t, eg, cols)
            if nonneg_cols is not None:
                nn_mask = np.array([c in nonneg_cols for c in cols], dtype=bool)
                return fit_nn_lr(Xtr, y, Xte, nn_mask, reg=reg_nn)
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Xt_te = np.clip(sc.transform(Xte), -6, 6)
            return LogisticRegression(C=C, max_iter=800, random_state=42).fit(Xt_tr, y).predict_proba(Xt_te)[:, 1]
        return fn

    def et_fn(cols, vn="tail", d=6, ml=10):
        def fn(s, t, tg, y, eg):
            Xtr = get_X_base(vn, s, tg, cols)
            Xte = get_X_base(vn, t, eg, cols)
            return ExtraTreesClassifier(n_estimators=320, max_depth=d, min_samples_leaf=ml, max_features="sqrt", random_state=42, n_jobs=1).fit(Xtr, y).predict_proba(Xte)[:, 1]
        return fn

    def hgb_fn(cols, vn="tail", d=3, lv=8, ml=25, l2=20.0, mono_cols=None):
        def fn(s, t, tg, y, eg):
            Xtr = get_X_base(vn, s, tg, cols)
            Xte = get_X_base(vn, t, eg, cols)
            mc = [1 if c in mono_cols else 0 for c in cols] if mono_cols is not None else None
            return HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
                min_samples_leaf=ml, l2_regularization=l2, max_features=0.60,
                monotonic_cst=mc, random_state=42,
            ).fit(Xtr, y).predict_proba(Xte)[:, 1]
        return fn

    ev_pos_set = set(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + GEO_CLEAN + BASE_DS) - {"ds_expression_atlas"}

    # Bridge experiments
    eval_pred("LR|BASE_DS+BASE_META|raw|C=0.2", lr_fn(BASE_DS + BASE_META, "raw", 0.2))
    eval_pred("LR|BASE_DS+BASE_META|tail|C=0.2", lr_fn(BASE_DS + BASE_META, "tail", 0.2))
    eval_pred("LR|BASE_DS(no_expr)+BASE_META|raw|C=0.2", lr_fn([c for c in BASE_DS if c != "ds_expression_atlas"] + BASE_META, "raw", 0.2))
    eval_pred("LR|BASE_DS+BASE_META+LIT3|raw|C=0.05", lr_fn(BASE_DS + BASE_META + pri.TRANSFER_LIT_COLS, "raw", 0.05))
    eval_pred("LR|GEN_CLEAN+BASE_META|raw|C=0.05", lr_fn(GEN_CLEAN + BASE_META, "raw", 0.05))
    eval_pred("LR|GEN+NET+BASE_META|raw|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + BASE_META, "raw", 0.05))
    eval_pred("LR|GEN+NET+LIT+BASE_META|raw|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + BASE_META, "raw", 0.05))
    eval_pred("LR|GEN+NET+LIT+INTER+BASE_META|raw|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "raw", 0.05))
    eval_pred("LR|GEN+NET+LIT+INTER+BASE_META|tail|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "tail", 0.05))
    eval_pred("LR|GEN+NET+LIT+INTER+META_RICH|raw|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "raw", 0.05))
    eval_pred("LR|GEN+NET+LIT+INTER+META_RICH|tail|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail", 0.05))
    eval_pred("LR|GEN+NET+LIT+INTER+GEO+META_RICH|raw|C=0.05", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + GEO_CLEAN + META_RICH, "raw", 0.05))

    print("\n=== 4. NON-NEGATIVE EVIDENCE CONSTRAINED LR & MONOTONE HGB (ANTI-COLLIDER!) ===", flush=True)
    eval_pred("NN_LR|GEN+NET+LIT+INTER+BASE_META|raw|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "raw", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|GEN+NET+LIT+INTER+BASE_META|tail|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|GEN+NET+LIT+INTER+META_RICH|raw|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "raw", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|GEN+NET+LIT+INTER+META_RICH|tail|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|GEN+NET+LIT+INTER+GEO+META_RICH|tail|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + GEO_CLEAN + META_RICH, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|PURE_EV(GEN+NET+LIT+GEO)|tail|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + GEO_CLEAN, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|PURE_EV(GEN+NET+LIT+GEO)|raw|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + GEO_CLEAN, "raw", nonneg_cols=ev_pos_set, reg_nn=20.0))
    eval_pred("NN_LR|PURE_EV(GEN+NET+LIT)|tail|reg=20", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0))

    eval_pred("MONO_HGB|GEN+NET+LIT+INTER+META_RICH|tail", hgb_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail", mono_cols=ev_pos_set))
    eval_pred("MONO_HGB|GEN+NET+LIT+INTER+BASE_META|tail", hgb_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "tail", mono_cols=ev_pos_set))
    eval_pred("MONO_HGB|PURE_EV(GEN+NET+LIT+GEO)|tail", hgb_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + GEO_CLEAN, "tail", mono_cols=ev_pos_set))
    eval_pred("ET|GEN+NET+LIT+INTER+META_RICH|tail", et_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail"))
    eval_pred("ET|GEN+NET+LIT+INTER+BASE_META|tail", et_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + BASE_META, "tail"))
    eval_pred("ET|GEN+NET+LIT+INTER+META_RICH|raw", et_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "raw"))

    # Also test same on union_univ training!
    print("\n=== 5. UNION_UNIV TRAINING CHECK ON KEY ANTI-COLLIDER MODELS ===", flush=True)
    eval_pred("NN_LR|GEN+NET+LIT+INTER+META_RICH|tail|uni_tr", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail", nonneg_cols=ev_pos_set, reg_nn=20.0), "union_univ")
    eval_pred("NN_LR|GEN+NET+LIT+INTER+META_RICH|raw|uni_tr", lr_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "raw", nonneg_cols=ev_pos_set, reg_nn=20.0), "union_univ")
    eval_pred("MONO_HGB|GEN+NET+LIT+INTER+META_RICH|tail|uni_tr", hgb_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail", mono_cols=ev_pos_set), "union_univ")
    eval_pred("ET|GEN+NET+LIT+INTER+META_RICH|tail|uni_tr", et_fn(GEN_CLEAN + NET_CLEAN + LIT_CLEAN + INTER_CLEAN + META_RICH, "tail"), "union_univ")

    print(f"\n[Done] Transfer v9 diagnostic finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
