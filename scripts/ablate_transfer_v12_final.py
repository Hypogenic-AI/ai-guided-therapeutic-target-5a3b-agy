"""Transfer v12: Focused selection & 4-training-scope / 3-test-universe stress test of
spz + spz_d_tail on NL_G16 / LL_G16 / LF_G16 across ET, HGB, RF, MLP, LR, and Pure-Evidence Gate,
plus use_literature=False validation."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

A_NET_GEO = [
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]
A_GEN_EXTRA = [
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_nlp_log", "ev_gwas_max_score",
    "ev_impc_max_score", "ev_burden_max_score",
]
A_LIT_LITE = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max"]
A_LIT_FULL = ["ds_europepmc", "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max", "pw_loo_lit_max", "lit_x_genetic"]

B_CLEAN_12 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "gnomad_pLI", "gnomad_mis_z",
]
B_CLEAN_16 = B_CLEAN_12 + [
    "hpa_tissue_tau", "hpa_celltype_tau", "loc_plasma_membrane", "loc_multipass_mem",
]
B_CLEAN_19 = B_CLEAN_16 + [
    "prio_hasPocket", "tract_sm_med_quality_pocket", "loc_singlepass_mem",
]

C_NOLIT = [
    "genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "nbr_gen_x_tract",
    "geo_x_tract", "rwr_geo_x_tract", "pw_geo_x_tract",
    "allergic_expr_x_tract",
]
C_LIT_LITE = ["lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract"]
C_LIT_FULL = ["lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract"]

BINARY_COLS = {
    "prio_isInMembrane", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_sm_med_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
}
INVERT_COLS = {"gnomad_lof_oe"}


def build_v12_views() -> Dict[str, object]:
    pri._load_feature_store()
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    req_base = sorted(
        (set(A_NET_GEO) | set(A_GEN_EXTRA) | set(A_LIT_FULL) | set(B_CLEAN_19) | set(C_NOLIT) | set(C_LIT_FULL))
        - set(derived_names)
    )
    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}

    views: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in ("spz", "spz_d_tail", "tail")}

    for dis in ("asthma", "atopic_dermatitis"):
        bm = bmats[dis]
        n = bm.shape[0]
        tract = bm[:, bc2i["intrinsic_any_tract_score"]]
        derived = np.column_stack([
            bm[:, bc2i["rwr_lit_log"]] * tract,
            bm[:, bc2i["pw_loo_lit_max"]] * tract,
            bm[:, bc2i["nbr_lit_max"]] * tract,
            bm[:, bc2i["nbr_gen_max"]] * tract,
            bm[:, bc2i["pw_loo_geo_max"]] * tract,
            bm[:, bc2i["rwr_geo_log"]] * tract,
        ])
        m = np.hstack([bm[:, [bc2i[c] for c in req_base]], derived]).astype(np.float64)
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)

        mu = m.mean(axis=0, keepdims=True)
        sd = m.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)

        out_t = np.zeros_like(m)
        out_spz = np.zeros_like(m)
        out_spzdt = np.zeros_like(m)

        for j, cname in enumerate(cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_spz[:, j] = col
                out_spzdt[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))

            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS:
                nz = col > 0.0
                out_t[:, j] = np.where(nz, tv, 0.0)
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    rk_nz = stats.rankdata(col[nz], method="average") / float(n_nz + 1)
                    spz_v = 0.5 + 2.0 * rk_nz
                    out_spz[nz, j] = spz_v
                    out_spzdt[nz, j] = spz_v
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
                    out_spzdt[nz, j] = 1.5
            else:
                out_t[:, j] = tv
                out_spz[:, j] = mz[:, j]
                out_spzdt[:, j] = tv

        views["tail"][dis] = out_t
        views["spz"][dis] = out_spz
        views["spz_d_tail"][dis] = out_spzdt

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v12_views()
    c2i: Dict[str, int] = store["c2i"]
    g2i: Dict[str, int] = store["g2i"]
    views = store["views"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]

    sub10_train = {}
    for dis in ("asthma", "atopic_dermatitis"):
        rng = np.random.default_rng(42 if dis == "asthma" else 43)
        pos = sorted(bench["diseases"][dis]["pos_genes"])
        negs = sorted(set(union_univ) - bench["diseases"][dis]["pos_genes"])
        chosen_negs = sorted(rng.choice(negs, size=min(len(negs), 10 * len(pos)), replace=False).tolist())
        sub10_train[dis] = (pos + chosen_negs, np.array([1] * len(pos) + [0] * len(chosen_negs), dtype=int))

    def get_X(vn: str, dis: str, genes: Sequence[str], cols: Sequence[str]) -> np.ndarray:
        ci = np.array([c2i[c] for c in cols], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return views[vn][dis][gi][:, ci]

    def eval_pred(label: str, pred_fn, train_scope: str = "src_univ"):
        out = {}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only = src_info["pos_genes"] - overlap_pos
            if train_scope == "src_univ":
                tr_g = sorted(src_info["labels"].keys())
                y_tr = np.array([int(src_info["labels"][g]) for g in tr_g], dtype=int)
            elif train_scope == "union_univ":
                tr_g = list(union_univ)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_g], dtype=int)
            elif train_scope == "genome":
                tr_g = list(all_genome)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_g], dtype=int)
            elif train_scope == "sub10x":
                tr_g, y_tr = sub10_train[src]
            else:
                raise ValueError(train_scope)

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
            f"{label:56s} | "
            f"tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"uni={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_t=({out['a2ad_tgt_au']:.3f}/{out['ad2a_tgt_au']:.3f}) | "
            f"fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def fit_et(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, ml=10, mf="sqrt", seed=42):
        ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml_eff, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_rf(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, ml=10, mf="sqrt", seed=42):
        ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return RandomForestClassifier(
            n_estimators=260, max_depth=d, min_samples_leaf=ml_eff, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz_d_tail", d=3, lv=8, ml=25, l2=20.0, mf=0.55, seed=42):
        ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml_eff, l2_regularization=l2, max_features=mf, random_state=seed,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    NL_G12 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_12 + C_NOLIT
    NL_G16 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_16 + C_NOLIT
    NL_G19 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_19 + C_NOLIT
    LL_G16 = NL_G16 + A_LIT_LITE + C_LIT_LITE
    LF_G16 = NL_G16 + A_LIT_FULL + C_LIT_FULL
    LF_G19 = NL_G19 + A_LIT_FULL + C_LIT_FULL
    EV_ALL = A_NET_GEO + A_GEN_EXTRA + A_LIT_FULL

    print("=== 0. CURRENT PRIORITIZER ACROSS ALL 4 TRAINING SCOPES ===", flush=True)
    def wrap_pri(s, t, tg, y, eg):
        d = pri.score_targets(t, eg, dict(zip(tg, y.tolist())), s)
        return np.array([d[g] for g in eg], dtype=float)
    for sc in ("src_univ", "union_univ", "genome", "sub10x"):
        eval_pred(f"CURRENT_PRIORITIZER|{sc}", wrap_pri, sc)

    print("\n=== 1. SINGLE-MODEL DIAGNOSTIC ON spz_d_tail vs spz (NL_G12/16/19, LL_G16, LF_G16/19) ===", flush=True)
    for sname, cols in [("NL_G12", NL_G12), ("NL_G16", NL_G16), ("NL_G19", NL_G19), ("LL_G16", LL_G16), ("LF_G16", LF_G16), ("LF_G19", LF_G19)]:
        for vn in ("spz", "spz_d_tail"):
            eval_pred(f"ET|{sname}|{vn}", lambda s, t, tg, y, eg, c=cols, v=vn: fit_et(s, t, tg, y, eg, c, v))
            eval_pred(f"HGB|{sname}|{vn}", lambda s, t, tg, y, eg, c=cols, v=vn: fit_hgb(s, t, tg, y, eg, c, v))

    print("\n=== 2. CANDIDATE PRODUCTION ENSEMBLES ACROSS ALL 4 TRAINING SCOPES ===", flush=True)
    def mk_cand(name: str):
        def fn(s, t, tg, y, eg):
            if name == "C1_NLG16_LFG16_ET_HGB_SPZDT":
                # 5 diverse experts across spz_d_tail & spz, ET + HGB + RF, nolit + full
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 42)
                p5 = fit_hgb(s, t, tg, y, eg, LF_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                return np.exp(
                    0.26 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.22 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.24 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p5, 1e-4, 1.0))
                )
            if name == "C2_NLG16_LLG16_LFG16_ET_HGB":
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LL_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 7)
                p5 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p6 = fit_hgb(s, t, tg, y, eg, LL_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                return np.exp(
                    0.24 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.20 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p5, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p6, 1e-4, 1.0))
                )
            if name == "C3_NLG16_HEAVY_ET_HGB":
                # Stronger weight on NL_G16 (beats both directions on union/genome!) + LF_G16 spz_d_tail
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p5 = fit_hgb(s, t, tg, y, eg, LF_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                return np.exp(
                    0.32 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.26 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.20 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p5, 1e-4, 1.0))
                )
            if name == "C4_C3_PLUS_EVGATE10":
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p5 = fit_hgb(s, t, tg, y, eg, LF_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                p_ev = fit_et(s, t, tg, y, eg, EV_ALL, "tail", 6, 10, "sqrt", 7)
                return np.exp(
                    0.29 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.23 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.18 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.11 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.09 * np.log(np.clip(p5, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_ev, 1e-4, 1.0))
                )
            if name == "C5_C3_PROB_BLEND":
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p5 = fit_hgb(s, t, tg, y, eg, LF_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                return 0.32 * p1 + 0.26 * p2 + 0.20 * p3 + 0.12 * p4 + 0.10 * p5
            if name == "C6_NLG19_LFG19_C3":
                p1 = fit_et(s, t, tg, y, eg, NL_G19, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G19, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G19, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G19, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p5 = fit_hgb(s, t, tg, y, eg, LF_G19, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                return np.exp(
                    0.32 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.26 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.20 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p5, 1e-4, 1.0))
                )
            if name == "C7_NOLIT_BRANCH_NLG16":
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 42)
                p4 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 137)
                p5 = fit_rf(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 7)
                return np.exp(
                    0.34 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.30 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p5, 1e-4, 1.0))
                )
            if name == "C8_ET_HGB_RF_NLG16_LFG16":
                p1 = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 2024)
                p4 = fit_et(s, t, tg, y, eg, LF_G16, "spz", 6, 10, "sqrt", 7)
                p5 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 42)
                p6 = fit_hgb(s, t, tg, y, eg, LF_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 137)
                p7 = fit_rf(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
                return np.exp(
                    0.26 * np.log(np.clip(p1, 1e-4, 1.0))
                    + 0.22 * np.log(np.clip(p2, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p3, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p4, 1e-4, 1.0))
                    + 0.11 * np.log(np.clip(p5, 1e-4, 1.0))
                    + 0.09 * np.log(np.clip(p6, 1e-4, 1.0))
                    + 0.08 * np.log(np.clip(p7, 1e-4, 1.0))
                )
            raise ValueError(name)
        return fn

    for cname in (
        "C1_NLG16_LFG16_ET_HGB_SPZDT",
        "C2_NLG16_LLG16_LFG16_ET_HGB",
        "C3_NLG16_HEAVY_ET_HGB",
        "C4_C3_PLUS_EVGATE10",
        "C5_C3_PROB_BLEND",
        "C6_NLG19_LFG19_C3",
        "C7_NOLIT_BRANCH_NLG16",
        "C8_ET_HGB_RF_NLG16_LFG16",
    ):
        fn = mk_cand(cname)
        for tr_sc in ("src_univ", "union_univ", "genome", "sub10x"):
            eval_pred(f"{cname}|{tr_sc}", fn, tr_sc)

    print(f"\n[Done] Transfer v12 sweep finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
