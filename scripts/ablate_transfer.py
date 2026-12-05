"""Systematic ablation of zero-shot cross-disease transfer feature sets, distribution alignment,
and low-variance probability-space ensembles on tgt_univ, union_univ, and full_genome (DSI Slurm)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

# Core domain-invariant transfer whitelist (zero static gene-identity fingerprints)
TRANSFER_CORE = [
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
    # Compact intrinsic druggability & constraint
    "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
    "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
    # Disease-evidence x tractability interactions
    "genetic_x_tract", "rwr_x_tract", "geo_x_tract", "pw_gen_x_tract",
]

# Tighter version dropping static gnomAD/HPA immune/tau to test whether they leak source-only FPs
TRANSFER_ULTRA_CLEAN = [
    c for c in TRANSFER_CORE
    if c not in ("gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z", "hpa_type2_immune_mean", "hpa_innate_myeloid_mean", "hpa_tissue_tau", "hpa_celltype_tau")
]

LIT_FULL = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract"]
LIT_GATED = ["lit_x_genetic", "lit_x_tract"]
LIT_CORE = ["ds_europepmc", "lit_x_genetic", "lit_x_tract"]
LLM_PRIO = ["llm_priority"]


def build_aligned_matrices() -> Dict[str, Dict[str, np.ndarray]]:
    pri._load_feature_store()
    mats = pri._CACHE["mats"]
    mats_z = pri._CACHE["mats_z"]
    # Build sparsity-preserving within-disease alignment:
    # - For non-negative sparse columns (>=20% zeros, min>=0): 0 stays 0; non-zeros mapped to rank percentile in (0, 1] scaled by 3.0 (or z-aligned non-zero rank)
    # - For dense or signed columns: clipped genome-wide z-score (mats_z)
    mats_spz: Dict[str, np.ndarray] = {}
    mats_rg: Dict[str, np.ndarray] = {}
    for dis, m in mats.items():
        n, d = m.shape
        out_spz = np.zeros_like(m, dtype=np.float64)
        out_rg = np.zeros_like(m, dtype=np.float64)
        for j in range(d):
            col = m[:, j]
            sd = float(np.std(col))
            if sd < 1e-10:
                continue
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            if cmin >= -1e-12 and z_frac >= 0.20:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    r_nz = stats.rankdata(col[nz]) / float(n_nz)
                    # Sparsity-preserving: 0 -> 0, positive -> [0.5, 2.5] reflecting within-disease non-zero percentile
                    out_spz[nz, j] = 0.5 + 2.0 * r_nz
                    # Rank-normal on non-zeros shifted positive
                    out_rg[nz, j] = np.clip(stats.norm.ppf(np.clip(0.5 + 0.495 * r_nz, 0.501, 0.999)), 0.0, 4.0)
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
                    out_rg[nz, j] = 1.5
            else:
                out_spz[:, j] = mats_z[dis][:, j]
                rk = (stats.rankdata(col) - 0.5) / float(n)
                out_rg[:, j] = np.clip(stats.norm.ppf(np.clip(rk, 1e-4, 1.0 - 1e-4)), -4.0, 4.0)
        mats_spz[dis] = out_spz
        mats_rg[dis] = out_rg
    return {"raw": mats, "genome_z": mats_z, "sparse_pct_z": mats_spz, "sparse_rank_gauss": mats_rg}


def run_single_config(
    bench: dict,
    aligned_mats: Dict[str, Dict[str, np.ndarray]],
    cols: List[str],
    align_mode: str,
    model_spec: str,
    w_unsup: float = 0.0,
    unsup_key: str = "all",
    blend_space: str = "prob",
) -> Dict[str, float]:
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    c_idx = np.array([c2i[c] for c in cols if c in c2i], dtype=int)

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]

    res = {}
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        src_info = bench["diseases"][src]
        tgt_info = bench["diseases"][tgt]
        src_only = src_info["pos_genes"] - overlap_pos

        tr_genes = sorted(src_info["labels"].keys())
        y_tr = np.array([int(src_info["labels"][g]) for g in tr_genes], dtype=int)
        m_src = aligned_mats[align_mode][src]
        m_tgt = aligned_mats[align_mode][tgt]
        X_tr = np.array([m_src[g2i[g], c_idx] for g in tr_genes], dtype=np.float64)

        # Predict on full_genome once, then slice for tgt_univ / union_univ / full_genome (exact pointwise equivalence!)
        te_all = [g for g in all_genome if g not in overlap_pos]
        X_te_all = np.array([m_tgt[g2i[g], c_idx] for g in te_all], dtype=np.float64)

        if align_mode == "raw":
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(X_tr), -6.0, 6.0)
            Xt_te = np.clip(sc.transform(X_te_all), -6.0, 6.0)
            Xtree_tr, Xtree_te = X_tr, X_te_all
        else:
            # Standardized per-disease aligned features for BOTH linear and tree models
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(X_tr), -6.0, 6.0)
            Xt_te = np.clip(sc.transform(X_te_all), -6.0, 6.0)
            Xtree_tr, Xtree_te = X_tr, X_te_all

        if model_spec.startswith("lr_"):
            C_val = float(model_spec.split("_")[1])
            lr = LogisticRegression(C=C_val, max_iter=800, random_state=42)
            lr.fit(Xt_tr, y_tr)
            p_sup = lr.predict_proba(Xt_te)[:, 1]
        elif model_spec == "hgb_shallow":
            hgb = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.03, max_depth=2, max_leaf_nodes=6,
                min_samples_leaf=40, l2_regularization=30.0, max_features=0.70, random_state=42,
            )
            hgb.fit(Xtree_tr, y_tr)
            p_sup = hgb.predict_proba(Xtree_te)[:, 1]
        elif model_spec == "et_shallow":
            et = ExtraTreesClassifier(
                n_estimators=260, max_depth=4, min_samples_leaf=15,
                max_features="sqrt", random_state=42, n_jobs=1,
            )
            et.fit(Xtree_tr, y_tr)
            p_sup = et.predict_proba(Xtree_te)[:, 1]
        elif model_spec.startswith("ens_"):
            # ens_<C>_<wlr>_<whgb>_<wet>
            parts = model_spec.split("_")
            C_val = float(parts[1])
            w_lr, w_hgb, w_et = float(parts[2]), float(parts[3]), float(parts[4])
            lr = LogisticRegression(C=C_val, max_iter=800, random_state=42)
            lr.fit(Xt_tr, y_tr)
            p_lr = lr.predict_proba(Xt_te)[:, 1]

            hgb = HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.03, max_depth=2, max_leaf_nodes=6,
                min_samples_leaf=40, l2_regularization=30.0, max_features=0.70, random_state=42,
            )
            hgb.fit(Xtree_tr, y_tr)
            p_hgb = hgb.predict_proba(Xtree_te)[:, 1]

            if w_et > 0:
                et = ExtraTreesClassifier(
                    n_estimators=240, max_depth=4, min_samples_leaf=15,
                    max_features="sqrt", random_state=42, n_jobs=1,
                )
                et.fit(Xtree_tr, y_tr)
                p_et = et.predict_proba(Xtree_te)[:, 1]
            else:
                p_et = np.zeros_like(p_lr)

            if blend_space == "prob":
                p_sup = w_lr * p_lr + w_hgb * p_hgb + w_et * p_et
            elif blend_space == "rank_genome":
                r_lr = stats.rankdata(p_lr) / len(p_lr)
                r_hgb = stats.rankdata(p_hgb) / len(p_hgb)
                r_et = stats.rankdata(p_et) / len(p_et) if w_et > 0 else np.zeros_like(r_lr)
                p_sup = w_lr * r_lr + w_hgb * r_hgb + w_et * r_et
            else:  # tempered logit
                def tlog(p):
                    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                    return np.log(pc / (1.0 - pc))
                lb = w_lr * tlog(p_lr) + w_hgb * tlog(p_hgb) + (w_et * tlog(p_et) if w_et > 0 else 0.0)
                p_sup = 1.0 / (1.0 + np.exp(-np.clip(lb, -10.0, 10.0)))
        else:
            raise ValueError(model_spec)

        if w_unsup > 0:
            u_vec = pri._CACHE["unsup_scores"][tgt][unsup_key]
            u_te = np.array([float(u_vec[g2i[g]]) for g in te_all], dtype=float)
            if blend_space == "rank_genome":
                score_all = (1.0 - w_unsup) * p_sup + w_unsup * u_te
            else:
                # Calibrate unsupervised rank-percentile gently into probability scale via power transform u^4
                # so top-end precision matches supervised probabilities without diluting top ranks
                score_all = (1.0 - w_unsup) * p_sup + w_unsup * (u_te ** 4)
        else:
            score_all = p_sup

        score_map = dict(zip(te_all, score_all))
        tag = "a2ad" if src == "asthma" else "ad2a"
        for scope, pool in [("tgt", tgt_info["universe"]), ("union", union_univ), ("genome", all_genome)]:
            te = [g for g in pool if g not in overlap_pos]
            y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
            s = np.array([score_map[g] for g in te], dtype=float)
            res[f"{tag}_{scope}_ap"] = float(average_precision_score(y, s))
            res[f"{tag}_{scope}_au"] = float(roc_auc_score(y, s))
            if scope == "union":
                top50 = np.argsort(s)[::-1][:50]
                res[f"{tag}_union_fp50"] = float(np.mean([te[i] in src_only for i in top50]))

    for scope in ("tgt", "union", "genome"):
        res[f"mean_{scope}_ap"] = 0.5 * (res[f"a2ad_{scope}_ap"] + res[f"ad2a_{scope}_ap"])
        res[f"mean_{scope}_au"] = 0.5 * (res[f"a2ad_{scope}_au"] + res[f"ad2a_{scope}_au"])
    return res


def fmt(name: str, r: Dict[str, float]) -> str:
    return (
        f"{name:44s} | tgt={r['mean_tgt_ap']:.4f} ({r['a2ad_tgt_ap']:.4f}/{r['ad2a_tgt_ap']:.4f}) | "
        f"union={r['mean_union_ap']:.4f} ({r['a2ad_union_ap']:.4f}/{r['ad2a_union_ap']:.4f}) | "
        f"genome={r['mean_genome_ap']:.4f} ({r['a2ad_genome_ap']:.4f}/{r['ad2a_genome_ap']:.4f}) | "
        f"au_u={r['mean_union_au']:.4f} | fp50=({r['a2ad_union_fp50']:.2f}/{r['ad2a_union_fp50']:.2f})"
    )


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    aligned = build_aligned_matrices()

    print("=== 1. FEATURE SUBSET & LITERATURE/LLM ABLATION (genome_z, LR C=0.02) ===", flush=True)
    feat_sets = {
        "core_nolit_nollm": TRANSFER_CORE,
        "core_lit_gated_nollm": TRANSFER_CORE + LIT_GATED,
        "core_lit_core_nollm": TRANSFER_CORE + LIT_CORE,
        "core_lit_full_nollm": TRANSFER_CORE + LIT_FULL,
        "core_nolit_llm": TRANSFER_CORE + LLM_PRIO,
        "core_lit_gated_llm": TRANSFER_CORE + LIT_GATED + LLM_PRIO,
        "core_lit_core_llm": TRANSFER_CORE + LIT_CORE + LLM_PRIO,
        "core_lit_full_llm": TRANSFER_CORE + LIT_FULL + LLM_PRIO,
        "ultraclean_nolit_nollm": TRANSFER_ULTRA_CLEAN,
        "ultraclean_lit_core_nollm": TRANSFER_ULTRA_CLEAN + LIT_CORE,
        "ultraclean_lit_full_nollm": TRANSFER_ULTRA_CLEAN + LIT_FULL,
        "ultraclean_lit_full_llm": TRANSFER_ULTRA_CLEAN + LIT_FULL + LLM_PRIO,
        "ultraclean_lit_gated_llm": TRANSFER_ULTRA_CLEAN + LIT_GATED + LLM_PRIO,
    }
    best_fs_name, best_fs_score = "", -1.0
    for name, cols in feat_sets.items():
        r = run_single_config(bench, aligned, cols, "genome_z", "lr_0.02")
        print(fmt(name, r), flush=True)
        sc = 0.45 * r["mean_union_ap"] + 0.35 * r["mean_genome_ap"] + 0.20 * r["mean_tgt_ap"]
        if sc > best_fs_score:
            best_fs_score = sc
            best_fs_name = name

    print(f"\nBest feature set on LR: {best_fs_name} (cols={len(feat_sets[best_fs_name])})", flush=True)
    # Also test top 3 feature sets across alignment modes
    top_fsets = [best_fs_name]
    for cand in ("core_lit_full_llm", "core_lit_full_nollm", "ultraclean_lit_full_llm", "core_lit_core_llm"):
        if cand not in top_fsets:
            top_fsets.append(cand)

    print("\n=== 2. ALIGNMENT MODE COMPARISON (LR C=0.02 & HGB shallow) ===", flush=True)
    for fs in top_fsets[:3]:
        cols = feat_sets[fs]
        for am in ("raw", "genome_z", "sparse_pct_z", "sparse_rank_gauss"):
            for ms in ("lr_0.02", "hgb_shallow", "et_shallow"):
                r = run_single_config(bench, aligned, cols, am, ms)
                print(fmt(f"{fs[:18]}|{am[:10]}|{ms}", r), flush=True)

    print("\n=== 3. REGULARIZATION & ENSEMBLE BLENDING GRID ===", flush=True)
    for fs in top_fsets[:2]:
        cols = feat_sets[fs]
        for am in ("genome_z", "sparse_pct_z", "sparse_rank_gauss"):
            for ms in (
                "lr_0.005", "lr_0.01", "lr_0.02", "lr_0.05",
                "ens_0.01_0.55_0.30_0.15",
                "ens_0.01_0.60_0.40_0.0",
                "ens_0.02_0.50_0.35_0.15",
                "ens_0.02_0.60_0.40_0.0",
                "ens_0.005_0.55_0.30_0.15",
            ):
                for bs in ("prob",):
                    for wu in (0.0, 0.15):
                        r = run_single_config(bench, aligned, cols, am, ms, w_unsup=wu, unsup_key="all", blend_space=bs)
                        print(fmt(f"{fs[:12]}|{am[:8]}|{ms}|u{wu:.2f}", r), flush=True)

    print(f"\n[Done] Transfer ablation finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
