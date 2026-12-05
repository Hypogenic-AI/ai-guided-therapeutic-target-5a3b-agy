"""Deep diagnostic & ablation v2 for zero-shot cross-disease transfer:
1. Check univariate AUPRC & LR coefficient signs (diagnosing Berkson's collider bias).
2. Test biological monotonicity constraints (HGB monotonic_cst), ExtraTrees, RandomForest,
   sign-consistent linear/MLP models, and target-disease evidence x tractability gating.
3. Evaluate under BOTH src_univ train_labels AND union_univ train_labels across tgt/union/genome scopes."""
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

# Domain-invariant transfer features with biological monotonicity signs (+1 = higher implies higher priority, -1 = lower, 0 = unconstrained)
TRANSFER_SPECS = [
    # Disease-conditioned genetic/functional evidence
    ("ds_gwas_credible_sets", 1),
    ("ds_gene_burden", 1),
    ("ds_eva", 1),
    ("ds_impc", 1),
    ("ds_expression_atlas", 1),
    ("dt_genetic_association", 1),
    ("dt_animal_model", 1),
    ("own_genetic_sum", 1),
    ("ev_gwas_count_log", 1),
    ("ev_gwas_max_score", 1),
    ("ev_gwas_sum_log", 1),
    ("ev_impc_max_score", 1),
    ("ev_burden_max_score", 1),
    # Disease-conditioned transcriptomics & aligned HPA
    ("geo_abs_tstat_primary", 1),
    ("geo_abs_lfc_primary", 1),
    ("geo_nlp_log", 1),
    ("geo_abs_tstat_secondary", 1),
    ("hpa_target_epithelium_mean", 0),
    ("hpa_target_tissue", 0),
    ("hpa_allergic_enrichment_ratio", 1),
    ("hpa_type2_immune_mean", 0),
    ("hpa_innate_myeloid_mean", 0),
    ("hpa_tissue_tau", 1),
    ("hpa_celltype_tau", 1),
    # Disease-conditioned network propagation & LOO pathway enrichment
    ("rwr_genetic_log", 1),
    ("rwr_geo_log", 1),
    ("nbr_gen_mean", 1),
    ("nbr_gen_max", 1),
    ("guney_prox_z", -1),
    ("pw_loo_genetic_max", 1),
    ("pw_loo_genetic_mean", 1),
    ("pw_loo_geo_max", 1),
    # Compact intrinsic druggability & constraint
    ("gnomad_pLI", 0),
    ("gnomad_lof_oe", 0),
    ("gnomad_mis_z", 0),
    ("prio_isInMembrane", 1),
    ("prio_isSecreted", 1),
    ("prio_hasPocket", 1),
    ("tract_sm_druggable_family", 1),
    ("tract_sm_high_quality_pocket", 1),
    ("tract_ab_uniprot_sigp_or_tmhmm", 1),
    ("intrinsic_sm_score", 1),
    ("intrinsic_ab_score", 1),
    ("intrinsic_any_tract_score", 1),
    # Evidence x tractability interactions
    ("genetic_x_tract", 1),
    ("rwr_x_tract", 1),
    ("geo_x_tract", 1),
    ("pw_gen_x_tract", 1),
    ("allergic_expr_x_tract", 1),
    # Target-disease literature
    ("ds_europepmc", 1),
    ("rwr_lit_log", 1),
    ("pw_loo_lit_max", 1),
    ("lit_x_genetic", 1),
    ("lit_x_tract", 1),
    # Blinded LLM (without llm_has_pred)
    ("llm_priority", 1),
]


def build_aligned_mats():
    pri._load_feature_store()
    mats = pri._CACHE["mats"]
    mats_z = pri._CACHE["mats_z"]
    mats_spz = {}
    for dis, m in mats.items():
        n, d = m.shape
        out = np.zeros_like(m, dtype=np.float64)
        for j in range(d):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            z_frac = float(np.mean(col == 0.0))
            if float(np.min(col)) >= -1e-12 and z_frac >= 0.20:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    r_nz = stats.rankdata(col[nz]) / float(n_nz)
                    out[nz, j] = 0.5 + 2.0 * r_nz
                elif n_nz == 1:
                    out[nz, j] = 1.5
            else:
                out[:, j] = mats_z[dis][:, j]
        mats_spz[dis] = out
    return mats, mats_z, mats_spz


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    mats, mats_z, mats_spz = build_aligned_mats()
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]

    # 1. Univariate AUPRC on union_univ & LR coefficient signs (diagnosing Berkson's paradox)
    print("=== 1. UNIVARIATE AUPRC (union_univ) & LR COEFFICIENTS (src_univ train) ===", flush=True)
    cols_all = [c for c, _ in TRANSFER_SPECS if c in c2i]
    c_idx_all = np.array([c2i[c] for c in cols_all], dtype=int)

    # Fit LR on asthma_univ and ad_univ to inspect signs
    coefs = {}
    for dis in ("asthma", "atopic_dermatitis"):
        tr_g = sorted(bench["diseases"][dis]["labels"].keys())
        y_tr = np.array([bench["diseases"][dis]["labels"][g] for g in tr_g], dtype=int)
        X_tr = np.array([mats_z[dis][g2i[g], c_idx_all] for g in tr_g], dtype=float)
        X_tr = np.clip(StandardScaler().fit_transform(X_tr), -6, 6)
        lr = LogisticRegression(C=0.02, max_iter=800, random_state=42).fit(X_tr, y_tr)
        coefs[dis] = lr.coef_[0]

    te_u = [g for g in union_univ if g not in overlap_pos]
    y_ad_u = np.array([1 if g in bench["diseases"]["atopic_dermatitis"]["pos_genes"] else 0 for g in te_u], dtype=int)
    y_as_u = np.array([1 if g in bench["diseases"]["asthma"]["pos_genes"] else 0 for g in te_u], dtype=int)
    idx_u = np.array([g2i[g] for g in te_u], dtype=int)

    rows_uni = []
    for k, (col, sgn) in enumerate([(c, s) for c, s in TRANSFER_SPECS if c in c2i]):
        j = c2i[col]
        va_ad = mats["atopic_dermatitis"][idx_u, j] * (-1.0 if sgn == -1 else 1.0)
        va_as = mats["asthma"][idx_u, j] * (-1.0 if sgn == -1 else 1.0)
        ap_ad = float(average_precision_score(y_ad_u, va_ad))
        ap_as = float(average_precision_score(y_as_u, va_as))
        rows_uni.append((0.5 * (ap_ad + ap_as), col, ap_ad, ap_as, coefs["asthma"][k], coefs["atopic_dermatitis"][k], sgn))
    rows_uni.sort(reverse=True)
    for mean_ap, col, ap_ad, ap_as, ca, cad, sgn in rows_uni[:35]:
        print(f"  {col:32s} | uni_union={mean_ap:.4f} (AD={ap_ad:.4f}, A={ap_as:.4f}) | LR_coef=(A:{ca:+.3f}, AD:{cad:+.3f}) | exp_sgn={sgn:+d}", flush=True)

    # Also check engineered target-disease multiplicative evidence x tractability features!
    print("\n=== 2. ENGINEERED TARGET-DISEASE EVIDENCE x TRACTABILITY UNIVARIATE CHECK ===", flush=True)
    eng_cache = {}
    for dis in ("asthma", "atopic_dermatitis"):
        m = mats[dis]
        tract = m[:, c2i["intrinsic_any_tract_score"]]
        lit = m[:, c2i["ds_europepmc"]]
        rwr_lit = m[:, c2i["rwr_lit_log"]]
        pw_lit = m[:, c2i["pw_loo_lit_max"]]
        gen = m[:, c2i["own_genetic_sum"]]
        rwr_gen = m[:, c2i["rwr_genetic_log"]]
        pw_gen = m[:, c2i["pw_loo_genetic_max"]]
        geo = m[:, c2i["geo_abs_tstat_primary"]]
        llm = np.maximum(0.0, m[:, c2i["llm_priority"]] - 0.5)
        # Non-zero-preserving rank percentiles in [0, 1]
        def nz_pct(v):
            out = np.zeros_like(v, dtype=float)
            nz = v > 0
            if nz.sum() > 1:
                out[nz] = 0.25 + 0.75 * (stats.rankdata(v[nz]) / float(nz.sum()))
            return out
        lit_p = nz_pct(lit)
        rwr_lit_p = nz_pct(rwr_lit)
        pw_lit_p = nz_pct(pw_lit)
        gen_p = nz_pct(gen)
        rwr_gen_p = nz_pct(rwr_gen)
        pw_gen_p = nz_pct(pw_gen)
        geo_p = nz_pct(geo)
        # Strict target-disease composite evidence (zero when gene has NO target-disease evidence!)
        dis_ev_nolit = 0.35 * gen_p + 0.30 * rwr_gen_p + 0.20 * pw_gen_p + 0.15 * geo_p
        dis_ev_full = 0.30 * lit_p + 0.20 * rwr_lit_p + 0.12 * pw_lit_p + 0.16 * gen_p + 0.12 * rwr_gen_p + 0.06 * pw_gen_p + 0.04 * geo_p
        # Interaction with druggability (soft floor 0.15 so novel non-tractable genes aren't zeroed completely)
        eng_cache[dis] = np.column_stack([
            rwr_lit * tract,
            pw_lit * tract,
            dis_ev_nolit,
            dis_ev_nolit * (0.15 + tract),
            dis_ev_full,
            dis_ev_full * (0.15 + tract),
            lit_p * (0.15 + tract),
            rwr_gen_p * (0.15 + tract),
            pw_gen_p * (0.15 + tract),
            llm * (0.15 + tract),
        ])
    eng_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "dis_ev_nolit", "dis_ev_nolit_x_tract",
        "dis_ev_full", "dis_ev_full_x_tract", "lit_p_x_tract", "rwr_gen_p_x_tract", "pw_gen_p_x_tract", "llm_x_tract_c",
    ]
    for k, ename in enumerate(eng_names):
        ap_ad = float(average_precision_score(y_ad_u, eng_cache["atopic_dermatitis"][idx_u, k]))
        ap_as = float(average_precision_score(y_as_u, eng_cache["asthma"][idx_u, k]))
        au_ad = float(roc_auc_score(y_ad_u, eng_cache["atopic_dermatitis"][idx_u, k]))
        au_as = float(roc_auc_score(y_as_u, eng_cache["asthma"][idx_u, k]))
        print(f"  {ename:24s} | uni_union={0.5*(ap_ad+ap_as):.4f} (AD={ap_ad:.4f}, A={ap_as:.4f}) | AUROC=(AD={au_ad:.4f}, A={au_as:.4f})", flush=True)

    # 3. Test models with Monotonic HGB, ExtraTrees, RandomForest, and engineered target-disease interactions
    print("\n=== 3. TRANSFER MODELS (src_univ train AND union_univ train) ===", flush=True)

    def eval_transfer_model(name: str, align_dict, use_eng: bool, use_lit: bool, use_llm: bool, model_fn, train_scope: str = "src_univ"):
        specs = [(c, s) for c, s in TRANSFER_SPECS if c in c2i]
        if not use_lit:
            specs = [(c, s) for c, s in specs if c not in ("ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract")]
        if not use_llm:
            specs = [(c, s) for c, s in specs if c != "llm_priority"]
        c_idx = np.array([c2i[c] for c, _ in specs], dtype=int)
        mono = [s for _, s in specs]
        if use_eng:
            eng_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8] if use_lit else [2, 3, 7, 8]
            if use_llm:
                eng_idx = eng_idx + [9]
            mono = mono + [1] * len(eng_idx)
        else:
            eng_idx = []

        def get_X(dis, genes):
            gi = np.array([g2i[g] for g in genes], dtype=int)
            X = align_dict[dis][gi][:, c_idx]
            if eng_idx:
                X = np.hstack([X, eng_cache[dis][gi][:, eng_idx]])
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
            scores = model_fn(X_tr, y_tr, X_te, mono, tgt, te_all)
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
            f"  {name:46s} | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"genome={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def mk_mono_hgb(depth=2, leaves=6, min_leaf=40, l2=30.0, lr=0.03, iters=140):
        def fn(X_tr, y_tr, X_te, mono, tgt, te_all):
            m = HistGradientBoostingClassifier(
                max_iter=iters, learning_rate=lr, max_depth=depth, max_leaf_nodes=leaves,
                min_samples_leaf=min_leaf, l2_regularization=l2, max_features=0.70,
                monotonic_cst=mono, random_state=42,
            )
            m.fit(X_tr, y_tr)
            return m.predict_proba(X_te)[:, 1]
        return fn

    def mk_et(depth=5, min_leaf=12):
        def fn(X_tr, y_tr, X_te, mono, tgt, te_all):
            m = ExtraTreesClassifier(
                n_estimators=260, max_depth=depth, min_samples_leaf=min_leaf,
                max_features="sqrt", random_state=42, n_jobs=1,
            )
            m.fit(X_tr, y_tr)
            return m.predict_proba(X_te)[:, 1]
        return fn

    def mk_rf(depth=5, min_leaf=12):
        def fn(X_tr, y_tr, X_te, mono, tgt, te_all):
            m = RandomForestClassifier(
                n_estimators=260, max_depth=depth, min_samples_leaf=min_leaf,
                max_features="sqrt", random_state=42, n_jobs=1,
            )
            m.fit(X_tr, y_tr)
            return m.predict_proba(X_te)[:, 1]
        return fn

    def mk_pos_lr(C=0.02):
        """Standardized LR with positive-only sign clipping on monotonic +1 features to prevent collider sign flips."""
        def fn(X_tr, y_tr, X_te, mono, tgt, te_all):
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(X_tr), -6, 6)
            Xt_te = np.clip(sc.transform(X_te), -6, 6)
            lr = LogisticRegression(C=C, max_iter=800, random_state=42).fit(Xt_tr, y_tr)
            w = lr.coef_[0].copy()
            for j, s in enumerate(mono):
                if s == 1 and w[j] < 0:
                    w[j] = 0.0
                elif s == -1 and w[j] > 0:
                    w[j] = 0.0
            logits = Xt_te @ w + lr.intercept_[0]
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -12, 12)))
        return fn

    def mk_blend(w_hgb, w_et, w_rf, w_plr, w_ev=0.0, use_lit=True):
        def fn(X_tr, y_tr, X_te, mono, tgt, te_all):
            p = np.zeros(len(X_te), dtype=float)
            if w_hgb > 0:
                p += w_hgb * mk_mono_hgb(depth=3, leaves=8, min_leaf=30, l2=25.0)(X_tr, y_tr, X_te, mono, tgt, te_all)
            if w_et > 0:
                p += w_et * mk_et(depth=6, min_leaf=10)(X_tr, y_tr, X_te, mono, tgt, te_all)
            if w_rf > 0:
                p += w_rf * mk_rf(depth=6, min_leaf=10)(X_tr, y_tr, X_te, mono, tgt, te_all)
            if w_plr > 0:
                p += w_plr * mk_pos_lr(C=0.015)(X_tr, y_tr, X_te, mono, tgt, te_all)
            if w_ev > 0:
                gi = np.array([g2i[g] for g in te_all], dtype=int)
                ev = eng_cache[tgt][gi, 5 if use_lit else 3]  # dis_ev_full_x_tract or dis_ev_nolit_x_tract
                p = (1.0 - w_ev) * p + w_ev * (ev ** 2)
            return p
        return fn

    for am_name, am in [("sparse_pct_z", mats_spz), ("genome_z", mats_z)]:
        print(f"\n--- Alignment: {am_name} (src_univ train) ---", flush=True)
        eval_transfer_model(f"{am_name}|eng|mono_hgb_d2", am, True, True, True, mk_mono_hgb(2, 6, 40, 30.0))
        eval_transfer_model(f"{am_name}|eng|mono_hgb_d3", am, True, True, True, mk_mono_hgb(3, 8, 30, 25.0))
        eval_transfer_model(f"{am_name}|eng|et_d5_l12", am, True, True, True, mk_et(5, 12))
        eval_transfer_model(f"{am_name}|eng|et_d6_l10", am, True, True, True, mk_et(6, 10))
        eval_transfer_model(f"{am_name}|eng|rf_d5_l12", am, True, True, True, mk_rf(5, 12))
        eval_transfer_model(f"{am_name}|eng|rf_d6_l10", am, True, True, True, mk_rf(6, 10))
        eval_transfer_model(f"{am_name}|eng|pos_lr_0.015", am, True, True, True, mk_pos_lr(0.015))
        eval_transfer_model(f"{am_name}|eng|blend_hgb35_et35_rf30", am, True, True, True, mk_blend(0.35, 0.35, 0.30, 0.0, 0.0))
        eval_transfer_model(f"{am_name}|eng|blend_hgb30_et30_rf25_plr15", am, True, True, True, mk_blend(0.30, 0.30, 0.25, 0.15, 0.0))
        eval_transfer_model(f"{am_name}|eng|blend_hgb30_et30_rf25_plr15_ev15", am, True, True, True, mk_blend(0.30, 0.30, 0.25, 0.15, 0.15))
        eval_transfer_model(f"{am_name}|eng|blend_hgb30_et30_rf25_plr15_ev25", am, True, True, True, mk_blend(0.30, 0.30, 0.25, 0.15, 0.25))
        eval_transfer_model(f"{am_name}|eng_nolit|blend_hgb30_et30_rf25_plr15_ev15", am, True, False, True, mk_blend(0.30, 0.30, 0.25, 0.15, 0.15, use_lit=False))
        eval_transfer_model(f"{am_name}|eng_nollm|blend_hgb30_et30_rf25_plr15_ev15", am, True, True, False, mk_blend(0.30, 0.30, 0.25, 0.15, 0.15))
        # Check robustness under union_univ training labels too!
        eval_transfer_model(f"{am_name}|UNION_TR|blend_hgb30_et30_rf25_plr15_ev15", am, True, True, True, mk_blend(0.30, 0.30, 0.25, 0.15, 0.15), train_scope="union_univ")

    print(f"\n[Done] Transfer v2 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
