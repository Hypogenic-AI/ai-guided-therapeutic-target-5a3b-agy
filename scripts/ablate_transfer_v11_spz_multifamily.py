"""Transfer v11: Deep exploration of conditional non-zero alignment (spz / spz_tail / spz_rg)
across clean sign-consistent feature blocks, all model families (ET, RF, HGB, LR, MLP),
and evidence-factorized multi-family ensembles evaluated on 3 test universes (tgt, union, genome)
and 4 training scopes (src_univ, union_univ, genome, sub10x)."""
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

# Feature Blocks (strictly single-disease, sign-consistent across Asthma & AD)
A_NET_GEO = [
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_abs_tstat_secondary",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]
A_GEN_EXTRA = [
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_max_score", "ev_impc_max_score",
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

C_NOLIT = [
    "genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "nbr_gen_x_tract",
    "geo_x_tract", "rwr_geo_x_tract", "pw_geo_x_tract",
    "allergic_expr_x_tract",
]
C_LIT_LITE = ["lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract"]
C_LIT_FULL = ["lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract"]

BINARY_COLS = {
    "prio_isInMembrane", "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "loc_plasma_membrane", "loc_multipass_mem",
}
INVERT_COLS = {"gnomad_lof_oe"}


def build_v11_views() -> Dict[str, object]:
    pri._load_feature_store()
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    req_base = sorted(
        (set(A_NET_GEO) | set(A_GEN_EXTRA) | set(A_LIT_FULL) | set(B_CLEAN_16) | set(C_NOLIT) | set(C_LIT_FULL))
        - set(derived_names)
    )
    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}

    views: Dict[str, Dict[str, np.ndarray]] = {
        k: {} for k in ("raw", "z", "tail", "spz", "spz_tail", "spz_d_tail", "spz_rg")
    }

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
        views["raw"][dis] = m

        mu = m.mean(axis=0, keepdims=True)
        sd = m.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)
        views["z"][dis] = mz

        out_t = np.zeros_like(m)
        out_spz = np.zeros_like(m)
        out_spzt = np.zeros_like(m)
        out_spzdt = np.zeros_like(m)
        out_spzrg = np.zeros_like(m)

        for j, cname in enumerate(cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_spz[:, j] = col
                out_spzt[:, j] = col
                out_spzdt[:, j] = col
                out_spzrg[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))
            gv = np.clip(stats.norm.ppf(np.clip(rk, 1.0 / (n + 1), 1.0 - 1.0 / (n + 1))), -4.5, 4.5)

            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS:
                nz = col > 0.0
                out_t[:, j] = np.where(nz, tv, 0.0)
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    rk_nz = stats.rankdata(col[nz], method="average") / float(n_nz + 1)
                    spz_v = 0.5 + 2.0 * rk_nz
                    spzt_v = 0.25 + (-np.log10(np.clip(1.0 - rk_nz, 1.0 / (n_nz + 1), 1.0)))
                    spzrg_v = 0.5 + np.clip(stats.norm.ppf(0.5 + 0.5 * rk_nz), 0.0, 4.0)
                    out_spz[nz, j] = spz_v
                    out_spzt[nz, j] = spzt_v
                    out_spzdt[nz, j] = spz_v
                    out_spzrg[nz, j] = spzrg_v
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
                    out_spzt[nz, j] = 0.55
                    out_spzdt[nz, j] = 1.5
                    out_spzrg[nz, j] = 1.2
            else:
                out_t[:, j] = tv
                out_spz[:, j] = mz[:, j]
                out_spzt[:, j] = mz[:, j]
                out_spzdt[:, j] = tv
                out_spzrg[:, j] = gv

        views["tail"][dis] = out_t
        views["spz"][dis] = out_spz
        views["spz_tail"][dis] = out_spzt
        views["spz_d_tail"][dis] = out_spzdt
        views["spz_rg"][dis] = out_spzrg

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v11_views()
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

    def fit_et(s, t, tg, y, eg, cols, vn="spz", d=6, ml=10, mf="sqrt", seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_rf(s, t, tg, y, eg, cols, vn="spz", d=6, ml=10, mf="sqrt", seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return RandomForestClassifier(
            n_estimators=260, max_depth=d, min_samples_leaf=ml, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz", d=3, lv=8, ml=25, l2=20.0, mf=0.55, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml, l2_regularization=l2, max_features=mf, random_state=seed,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_lr(s, t, tg, y, eg, cols, vn="spz", C=0.03):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        sc = StandardScaler()
        return LogisticRegression(C=C, max_iter=800, random_state=42).fit(
            np.clip(sc.fit_transform(Xtr), -6, 6), y
        ).predict_proba(np.clip(sc.transform(Xte), -6, 6))[:, 1]

    def fit_mlp(s, t, tg, y, eg, cols, vn="spz", alpha=3.0, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(Xtr), -6, 6)
        Xt_te = np.clip(sc.transform(Xte), -6, 6)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            clf = MLPClassifier(
                hidden_layer_sizes=(48, 24), activation="relu", alpha=alpha,
                batch_size=min(256, max(32, len(y) // 4)), learning_rate_init=1e-3,
                max_iter=65, random_state=seed,
            ).fit(Xt_tr, y)
            return clf.predict_proba(Xt_te)[:, 1]

    S_NL_12 = A_NET_GEO + B_CLEAN_12 + C_NOLIT
    S_NL_16 = A_NET_GEO + B_CLEAN_16 + C_NOLIT
    S_NL_G12 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_12 + C_NOLIT
    S_NL_G16 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_16 + C_NOLIT
    S_LL_12 = A_NET_GEO + A_LIT_LITE + B_CLEAN_12 + C_NOLIT + C_LIT_LITE
    S_LL_16 = A_NET_GEO + A_LIT_LITE + B_CLEAN_16 + C_NOLIT + C_LIT_LITE
    S_LF_12 = A_NET_GEO + A_LIT_FULL + B_CLEAN_12 + C_NOLIT + C_LIT_FULL
    S_LF_16 = A_NET_GEO + A_LIT_FULL + B_CLEAN_16 + C_NOLIT + C_LIT_FULL
    S_LF_G16 = A_NET_GEO + A_GEN_EXTRA + A_LIT_FULL + B_CLEAN_16 + C_NOLIT + C_LIT_FULL

    print("=== 1. ALIGNMENT VIEW COMPARISON (spz vs spz_tail vs spz_d_tail vs spz_rg vs z) ===", flush=True)
    for sname, cols in [("NL_12", S_NL_12), ("LL_12", S_LL_12), ("LF_16", S_LF_16)]:
        for vn in ("spz", "spz_tail", "spz_d_tail", "spz_rg", "z"):
            eval_pred(f"ET|{sname}|{vn}", lambda s, t, tg, y, eg, c=cols, v=vn: fit_et(s, t, tg, y, eg, c, v))

    print("\n=== 2. MODEL FAMILIES ON spz & spz_tail (ET, RF, HGB, LR, MLP) ===", flush=True)
    for sname, cols in [("NL_12", S_NL_12), ("NL_16", S_NL_16), ("NL_G16", S_NL_G16), ("LL_12", S_LL_12), ("LL_16", S_LL_16), ("LF_12", S_LF_12), ("LF_16", S_LF_16), ("LF_G16", S_LF_G16)]:
        eval_pred(f"ET_spz|{sname}", lambda s, t, tg, y, eg, c=cols: fit_et(s, t, tg, y, eg, c, "spz"))
        eval_pred(f"RF_spz|{sname}", lambda s, t, tg, y, eg, c=cols: fit_rf(s, t, tg, y, eg, c, "spz"))
        eval_pred(f"HGB_spz|{sname}", lambda s, t, tg, y, eg, c=cols: fit_hgb(s, t, tg, y, eg, c, "spz", 3, 8, 25, 20.0, 0.55))
        eval_pred(f"LR_spz|{sname}|C=0.03", lambda s, t, tg, y, eg, c=cols: fit_lr(s, t, tg, y, eg, c, "spz", 0.03))
        eval_pred(f"MLP_spz|{sname}", lambda s, t, tg, y, eg, c=cols: fit_mlp(s, t, tg, y, eg, c, "spz", 3.0))

    print("\n=== 3. PURE DISEASE-EVIDENCE EXPERTS ON spz & spz_tail (ZERO STATIC) ===", flush=True)
    for ename, cols in [("A_NET_GEO+LIT", A_NET_GEO + A_LIT_FULL), ("A_ALL_NOSTATIC", A_NET_GEO + A_GEN_EXTRA + A_LIT_FULL), ("A_NET_GEO_ONLY", A_NET_GEO)]:
        for vn in ("spz", "spz_tail", "tail"):
            eval_pred(f"EV_ET|{ename}|{vn}", lambda s, t, tg, y, eg, c=cols, v=vn: fit_et(s, t, tg, y, eg, c, v))
        eval_pred(f"EV_HGB|{ename}|spz", lambda s, t, tg, y, eg, c=cols: fit_hgb(s, t, tg, y, eg, c, "spz", 3, 8, 25, 20.0, 0.55))
        eval_pred(f"EV_LR|{ename}|spz", lambda s, t, tg, y, eg, c=cols: fit_lr(s, t, tg, y, eg, c, "spz", 0.03))

    print("\n=== 4. ET DEPTH / LEAF / MAX_FEATURES ON spz ===", flush=True)
    for sname, cols in [("NL_12", S_NL_12), ("LL_16", S_LL_16), ("LF_16", S_LF_16)]:
        for d, ml, mf in [(5, 12, "sqrt"), (6, 8, "sqrt"), (7, 8, "sqrt"), (8, 6, "sqrt"), (6, 10, 0.35), (7, 6, 0.35)]:
            eval_pred(f"ET_spz|{sname}|d{d}_l{ml}_f{mf}", lambda s, t, tg, y, eg, c=cols, dd=d, mll=ml, mff=mf: fit_et(s, t, tg, y, eg, c, "spz", dd, mll, mff))

    print("\n=== 5. MULTI-FAMILY & MULTI-VIEW SPZ ENSEMBLES ACROSS 4 TRAINING SCOPES ===", flush=True)
    def mk_spz_ens(kind: str):
        def fn(s, t, tg, y, eg):
            if kind == "E1_ET_MULTI_SPZ":
                # Pure ET across NL_12, NL_16, LL_16, LF_16 (spz + spz_tail)
                p1 = fit_et(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 42)
                p2 = fit_et(s, t, tg, y, eg, S_NL_16, "spz", 6, 10, "sqrt", 137)
                p3 = fit_et(s, t, tg, y, eg, S_LL_16, "spz", 6, 10, "sqrt", 2024)
                p4 = fit_et(s, t, tg, y, eg, S_LF_16, "spz_tail", 6, 10, "sqrt", 7)
                return np.exp(0.30 * np.log(np.clip(p1, 1e-4, 1)) + 0.25 * np.log(np.clip(p2, 1e-4, 1)) + 0.25 * np.log(np.clip(p3, 1e-4, 1)) + 0.20 * np.log(np.clip(p4, 1e-4, 1)))

            if kind == "E2_ET_RF_HGB_LR_SPZ":
                p_nl = fit_et(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 42)
                p_ll = fit_et(s, t, tg, y, eg, S_LL_16, "spz", 6, 10, "sqrt", 137)
                p_rf = fit_rf(s, t, tg, y, eg, S_NL_16, "spz", 6, 10, "sqrt", 42)
                p_hgb = fit_hgb(s, t, tg, y, eg, S_LF_16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p_lr = fit_lr(s, t, tg, y, eg, S_LL_16, "spz", 0.03)
                return np.exp(
                    0.30 * np.log(np.clip(p_nl, 1e-4, 1))
                    + 0.25 * np.log(np.clip(p_ll, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_rf, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_hgb, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_lr, 1e-4, 1))
                )

            if kind == "E3_ET_RF_HGB_EVGATE_SPZ":
                p_ev = fit_et(s, t, tg, y, eg, A_NET_GEO + A_LIT_FULL, "spz", 6, 10, "sqrt", 42)
                p_nl = fit_et(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 137)
                p_ll = fit_et(s, t, tg, y, eg, S_LL_16, "spz", 6, 10, "sqrt", 2024)
                p_rf = fit_rf(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 42)
                p_hgb = fit_hgb(s, t, tg, y, eg, S_LL_16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p_lr = fit_lr(s, t, tg, y, eg, S_LL_12, "spz", 0.03)
                return np.exp(
                    0.15 * np.log(np.clip(p_ev, 1e-4, 1))
                    + 0.28 * np.log(np.clip(p_nl, 1e-4, 1))
                    + 0.22 * np.log(np.clip(p_ll, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_rf, 1e-4, 1))
                    + 0.10 * np.log(np.clip(p_hgb, 1e-4, 1))
                    + 0.10 * np.log(np.clip(p_lr, 1e-4, 1))
                )

            if kind == "E4_ET_RF_HGB_SPZ_TAIL":
                p_nl_s = fit_et(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 42)
                p_nl_t = fit_et(s, t, tg, y, eg, S_NL_16, "spz_tail", 6, 10, "sqrt", 137)
                p_lf_s = fit_et(s, t, tg, y, eg, S_LF_16, "spz", 6, 10, "sqrt", 2024)
                p_rf_s = fit_rf(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 7)
                p_hgb_s = fit_hgb(s, t, tg, y, eg, S_LF_16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                return np.exp(
                    0.30 * np.log(np.clip(p_nl_s, 1e-4, 1))
                    + 0.20 * np.log(np.clip(p_nl_t, 1e-4, 1))
                    + 0.22 * np.log(np.clip(p_lf_s, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_rf_s, 1e-4, 1))
                    + 0.13 * np.log(np.clip(p_hgb_s, 1e-4, 1))
                )

            if kind == "E5_ET_RF_MLP_HGB_SPZ":
                p_nl = fit_et(s, t, tg, y, eg, S_NL_12, "spz", 6, 10, "sqrt", 42)
                p_lf = fit_et(s, t, tg, y, eg, S_LF_16, "spz", 6, 10, "sqrt", 137)
                p_rf = fit_rf(s, t, tg, y, eg, S_NL_16, "spz", 6, 10, "sqrt", 42)
                p_hgb = fit_hgb(s, t, tg, y, eg, S_LF_16, "spz", 3, 8, 25, 20.0, 0.55, 42)
                p_mlp = fit_mlp(s, t, tg, y, eg, S_LL_16, "spz", 3.0, 42)
                return np.exp(
                    0.28 * np.log(np.clip(p_nl, 1e-4, 1))
                    + 0.24 * np.log(np.clip(p_lf, 1e-4, 1))
                    + 0.18 * np.log(np.clip(p_rf, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_hgb, 1e-4, 1))
                    + 0.15 * np.log(np.clip(p_mlp, 1e-4, 1))
                )
            raise ValueError(kind)
        return fn

    for ek in ("E1_ET_MULTI_SPZ", "E2_ET_RF_HGB_LR_SPZ", "E3_ET_RF_HGB_EVGATE_SPZ", "E4_ET_RF_HGB_SPZ_TAIL", "E5_ET_RF_MLP_HGB_SPZ"):
        fn = mk_spz_ens(ek)
        for tr_sc in ("src_univ", "union_univ", "genome", "sub10x"):
            eval_pred(f"{ek}|{tr_sc}", fn, tr_sc)

    print(f"\n[Done] Transfer v11 sweep finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
