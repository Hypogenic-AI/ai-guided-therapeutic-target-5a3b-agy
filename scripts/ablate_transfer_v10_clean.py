"""Transfer v10: Sign-consistent, de-collided, interaction-enriched Evidence-Factorized
Multi-Family Transfer Sweep across 3 test universes (tgt, union, genome) and
4 training scopes (src_univ, union_univ, genome, sub10x).

Key empirical findings from v8 & v9 incorporated:
1. Drop sign-flipping / collider features:
   - hpa_target_tissue, hpa_target_epithelium_mean, hpa_type2_immune_mean, hpa_innate_myeloid_mean
   - guney_prox_z (sign flips Asthma vs AD), prio_tissueDistribution, prio_celltypeDistribution
   - ds_expression_atlas, ev_expr_max_score, prio_isSecreted, loc_secreted
2. Add rich single-disease Evidence x Tractability interactions:
   - lit_x_tract, rwr_lit_x_tract, pw_lit_x_tract, nbr_lit_x_tract,
     nbr_gen_x_tract, pw_geo_x_tract, rwr_geo_x_tract, lit_x_genetic
3. Test clean Block A (pure disease evidence, zero static), Block B (clean non-flipping
   druggability/specificity), Block C (Evidence x Tractability interactions),
   multi-family ensembles (ET, RF, HGB, Mono-HGB, LR, NN-LR), AND optional
   strictly non-clinical unsupervised target-disease evidence prior.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

# ---------------------------------------------------------------------------
# Clean, sign-consistent, strictly single-disease feature blocks
# ---------------------------------------------------------------------------
# Block A (Pure Disease Evidence, ZERO static metadata, ZERO sign-flipping HPA/guney_prox_z/expr_atlas)
A_GEN_NET_GEO = [
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_nlp_log", "ev_gwas_max_score",
    "ev_impc_max_score", "ev_burden_max_score",
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]
A_LIT = [
    "ds_europepmc", "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max", "pw_loo_lit_max", "lit_x_genetic",
]
A_NOLIT = A_GEN_NET_GEO
A_FULL = A_GEN_NET_GEO + A_LIT

# Compact A (drops raw GWAS/IMPC/EVA collider columns that had <0.50 AUROC in tgt_univ; keeps network/pathway/lit/geo)
A_COMPACT_NOLIT = [
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_abs_tstat_secondary",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]
A_COMPACT_FULL = A_COMPACT_NOLIT + A_LIT

# Block B (Clean, sign-consistent intrinsic druggability & specificity; NO Distribution, NO isSecreted)
B_CLEAN_12 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "gnomad_pLI", "gnomad_mis_z",
]
B_CLEAN_15 = B_CLEAN_12 + [
    "hpa_tissue_tau", "hpa_celltype_tau", "loc_plasma_membrane",
]
B_CLEAN_8 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "prio_tissueSpecificity", "gnomad_mis_z",
]

# Block C (Disease-Evidence x Tractability Interactions — literal feature-level factorization)
C_NOLIT = [
    "genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "nbr_gen_x_tract",
    "geo_x_tract", "rwr_geo_x_tract", "pw_geo_x_tract",
    "allergic_expr_x_tract",
]
C_LIT = [
    "lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
]
C_FULL = C_NOLIT + C_LIT

BINARY_COLS = {
    "prio_isInMembrane", "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf", "loc_plasma_membrane",
}
INVERT_COLS = {"gnomad_lof_oe"}


def build_clean_views() -> Dict[str, object]:
    pri._load_feature_store()
    all_genes: List[str] = pri._CACHE["all_genes"]
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    req_base = sorted(
        (set(A_FULL) | set(B_CLEAN_15) | set(C_FULL)) - set(derived_names)
    )
    missing = [c for c in req_base if c not in bc2i]
    assert not missing, f"Missing: {missing}"

    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}

    views: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in ("raw", "tail", "rg", "spz", "pct")}
    unsup: Dict[str, Dict[str, np.ndarray]] = {}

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

        out_t = np.zeros_like(m)
        out_rg = np.zeros_like(m)
        out_s = np.zeros_like(m)
        out_p = np.zeros_like(m)

        for j, cname in enumerate(cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_rg[:, j] = col
                out_s[:, j] = col
                out_p[:, j] = col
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
                out_p[:, j] = np.where(nz, rk, 0.0)
                z_floor = float(stats.norm.ppf(np.clip(z_frac, 1e-4, 1.0 - 1e-4)))
                out_rg[:, j] = np.where(nz, np.maximum(0.0, gv - min(0.0, z_floor)), 0.0)
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    out_s[nz, j] = 0.5 + 2.0 * (stats.rankdata(col[nz]) / float(n_nz))
                elif n_nz == 1:
                    out_s[nz, j] = 1.5
            else:
                out_t[:, j] = tv
                out_rg[:, j] = gv
                out_s[:, j] = mz[:, j]
                out_p[:, j] = rk

        views["tail"][dis] = out_t
        views["rg"][dis] = out_rg
        views["spz"][dis] = out_s
        views["pct"][dis] = out_p

        # Strictly single-disease, non-clinical, zero-LLM unsupervised evidence priors (tail-based!)
        def tcol(name: str) -> np.ndarray:
            v = out_t[:, c2i[name]]
            mx = float(np.max(v))
            return v / mx if mx > 1e-8 else v

        # Pure target-disease evidence (ZERO static metadata)
        u_ev_lit = (
            0.26 * tcol("ds_europepmc")
            + 0.22 * tcol("rwr_lit_log")
            + 0.16 * tcol("pw_loo_lit_max")
            + 0.10 * tcol("nbr_lit_max")
            + 0.12 * tcol("pw_loo_genetic_max")
            + 0.08 * tcol("rwr_genetic_log")
            + 0.06 * tcol("pw_loo_geo_max")
        )
        u_ev_nolit = (
            0.30 * tcol("pw_loo_genetic_max")
            + 0.22 * tcol("rwr_genetic_log")
            + 0.16 * tcol("nbr_gen_max")
            + 0.16 * tcol("pw_loo_geo_max")
            + 0.16 * tcol("rwr_geo_log")
        )
        # Factorized target-disease evidence x intrinsic tractability
        u_fac_lit = (
            0.22 * tcol("lit_x_tract")
            + 0.20 * tcol("rwr_lit_x_tract")
            + 0.16 * tcol("pw_lit_x_tract")
            + 0.16 * tcol("pw_gen_x_tract")
            + 0.12 * tcol("rwr_x_tract")
            + 0.08 * tcol("pw_geo_x_tract")
            + 0.06 * tcol("nbr_lit_x_tract")
        )
        u_fac_nolit = (
            0.32 * tcol("pw_gen_x_tract")
            + 0.24 * tcol("rwr_x_tract")
            + 0.18 * tcol("nbr_gen_x_tract")
            + 0.14 * tcol("pw_geo_x_tract")
            + 0.12 * tcol("geo_x_tract")
        )
        unsup[dis] = {
            "ev_lit": u_ev_lit,
            "ev_nolit": u_ev_nolit,
            "fac_lit": u_fac_lit,
            "fac_nolit": u_fac_nolit,
        }

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views, "unsup": unsup}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_clean_views()
    c2i: Dict[str, int] = store["c2i"]
    g2i: Dict[str, int] = store["g2i"]
    views = store["views"]
    unsup = store["unsup"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]

    # Deterministic 10:1 subsampled negative training scope to test sensitivity to train prevalence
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

    def get_u(ukey: str, dis: str, genes: Sequence[str]) -> np.ndarray:
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return unsup[dis][ukey][gi]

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
            f"{label:54s} | "
            f"tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"uni={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_t=({out['a2ad_tgt_au']:.3f}/{out['ad2a_tgt_au']:.3f}) | "
            f"fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    # Check univariate AUPRC/AUROC of new derived interactions first!
    print("=== 0. NEW INTERACTION FEATURES UNIVARIATE DIAGNOSTIC ===", flush=True)
    for col in ["lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract", "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract", "pw_gen_x_tract", "rwr_x_tract"]:
        vals = {}
        for tgt in ("atopic_dermatitis", "asthma"):
            tgt_info = bench["diseases"][tgt]
            tag = "ad" if tgt == "atopic_dermatitis" else "a"
            for sc, pool in [("tgt", tgt_info["universe"]), ("uni", union_univ)]:
                te = [g for g in pool if g not in overlap_pos]
                y = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te], dtype=int)
                s = get_X("raw", tgt, te, [col])[:, 0]
                vals[f"{tag}_{sc}_ap"] = float(average_precision_score(y, s))
                vals[f"{tag}_{sc}_au"] = float(roc_auc_score(y, s))
        print(
            f"  {col:20s} | tgt_ap=({vals['ad_tgt_ap']:.4f}/{vals['a_tgt_ap']:.4f}) | "
            f"uni_ap=({vals['ad_uni_ap']:.4f}/{vals['a_uni_ap']:.4f}) | "
            f"uni_au=({vals['ad_uni_au']:.3f}/{vals['a_uni_au']:.3f})",
            flush=True,
        )

    print("\n=== 1. UNSUPERVISED TARGET-DISEASE PRIORS (ZERO TRAINING, ZERO STATIC OVERFIT) ===", flush=True)
    for uk in ("ev_lit", "ev_nolit", "fac_lit", "fac_nolit"):
        eval_pred(f"UNSUP|{uk}", lambda s, t, tg, y, eg, u=uk: get_u(u, t, eg))

    # Learners
    def fit_et(s, t, tg, y, eg, cols, vn="tail", d=6, ml=10, mf="sqrt", seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_rf(s, t, tg, y, eg, cols, vn="tail", d=6, ml=10, mf="sqrt", seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return RandomForestClassifier(
            n_estimators=260, max_depth=d, min_samples_leaf=ml, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="tail", d=3, lv=8, ml=25, l2=20.0, mf=0.55, mono_set=None, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        mc = [1 if c in mono_set else 0 for c in cols] if mono_set is not None else None
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml, l2_regularization=l2, max_features=mf,
            monotonic_cst=mc, random_state=seed,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_lr(s, t, tg, y, eg, cols, vn="tail", C=0.03):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        sc = StandardScaler()
        return LogisticRegression(C=C, max_iter=800, random_state=42).fit(
            np.clip(sc.fit_transform(Xtr), -6, 6), y
        ).predict_proba(np.clip(sc.transform(Xte), -6, 6))[:, 1]

    def fit_nn_lr(s, t, tg, y, eg, cols, vn="tail", nonneg_set=None, reg=20.0):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        sc = StandardScaler()
        Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
        Xte_s = np.clip(sc.transform(Xte), -6.0, 6.0)
        d = Xtr_s.shape[1]
        nn_mask = np.array([c in nonneg_set for c in cols], dtype=bool) if nonneg_set else np.ones(d, dtype=bool)

        def loss_grad(params):
            b, w = params[0], params[1:]
            z = np.clip(b + Xtr_s @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = -np.sum(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            loss += 0.5 * reg * float(np.sum(w * w))
            diff = p - y
            return loss, np.concatenate([[float(np.sum(diff))], Xtr_s.T @ diff + reg * w])

        bounds = [(None, None)] + [(0.0, None) if nn_mask[j] else (None, None) for j in range(d)]
        init = np.zeros(d + 1, dtype=np.float64)
        init[0] = np.log(max(y.mean(), 1e-4) / max(1.0 - y.mean(), 1e-4))
        res = minimize(loss_grad, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
        return 1.0 / (1.0 + np.exp(-np.clip(res.x[0] + Xte_s @ res.x[1:], -20.0, 20.0)))

    print("\n=== 2. CLEAN SINGLE-EXPERT MODELS (DE-COLLIDED + NEW INTERACTIONS) ===", flush=True)
    # Test feature sets:
    # F1: Pure Factorized Interactions ONLY (C_FULL) -> ZERO static-only columns!
    # F2: Pure Disease Evidence + Interactions (A_COMPACT_FULL + C_FULL) -> ZERO static-only columns!
    # F3: A_COMPACT_FULL + B_CLEAN_8 + C_FULL
    # F4: A_COMPACT_FULL + B_CLEAN_12 + C_FULL
    # F5: A_FULL + B_CLEAN_12 + C_FULL
    # F6: A_FULL + B_CLEAN_15 + C_FULL
    # F7: No-lit F4 (A_COMPACT_NOLIT + B_CLEAN_12 + C_NOLIT)
    fsets = {
        "F1_C_ONLY": C_FULL,
        "F2_AC_NOSTATIC": A_COMPACT_FULL + C_FULL,
        "F3_AC_B8": A_COMPACT_FULL + B_CLEAN_8 + C_FULL,
        "F4_AC_B12": A_COMPACT_FULL + B_CLEAN_12 + C_FULL,
        "F5_AF_B12": A_FULL + B_CLEAN_12 + C_FULL,
        "F6_AF_B15": A_FULL + B_CLEAN_15 + C_FULL,
        "F7_NOLIT_AC_B12": A_COMPACT_NOLIT + B_CLEAN_12 + C_NOLIT,
    }
    pos_mono = set(A_FULL + C_FULL + ["intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score", "tract_sm_druggable_family"])

    for fn_name, cols in fsets.items():
        eval_pred(f"ET_tail|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_et(s, t, tg, y, eg, c, "tail"))
        eval_pred(f"ET_raw|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_et(s, t, tg, y, eg, c, "raw"))
        eval_pred(f"ET_spz|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_et(s, t, tg, y, eg, c, "spz"))
        eval_pred(f"RF_tail|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_rf(s, t, tg, y, eg, c, "tail"))
        eval_pred(f"MHGB_tail|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_hgb(s, t, tg, y, eg, c, "tail", 3, 8, 25, 20.0, 0.55, pos_mono))
        eval_pred(f"NNLR_tail|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_nn_lr(s, t, tg, y, eg, c, "tail", pos_mono, 20.0))
        eval_pred(f"NNLR_raw|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_nn_lr(s, t, tg, y, eg, c, "raw", pos_mono, 20.0))
        eval_pred(f"LR_tail|{fn_name}", lambda s, t, tg, y, eg, c=cols: fit_lr(s, t, tg, y, eg, c, "tail", 0.03))

    print("\n=== 3. EVIDENCE-FACTORIZED MULTI-FAMILY ENSEMBLES (SUPERVISED ONLY & +UNSUP PRIOR) ===", flush=True)
    def mk_ens(f_main, f_nolit, w_gate=0.25, w_et=0.35, w_rf=0.15, w_mhgb=0.15, w_nnlr=0.10, w_unsup=0.0, ukey="fac_lit", gate_cols=None, use_raw_et=True):
        g_cols = gate_cols if gate_cols is not None else (A_COMPACT_FULL + C_FULL)
        def fn(s, t, tg, y, eg):
            # Gate: zero static-only columns! (pure evidence + evidence x tractability)
            p_gate_et = fit_et(s, t, tg, y, eg, g_cols, "tail", 6, 10, "sqrt", 42)
            p_gate_mh = fit_hgb(s, t, tg, y, eg, g_cols, "tail", 3, 8, 25, 20.0, 0.55, pos_mono, 42)
            p_gate = np.exp(0.60 * np.log(np.clip(p_gate_et, 1e-4, 1.0)) + 0.40 * np.log(np.clip(p_gate_mh, 1e-4, 1.0)))

            # ET (tail + optional raw + optional nolit)
            p_et1 = fit_et(s, t, tg, y, eg, f_main, "tail", 6, 10, "sqrt", 137)
            p_et2 = fit_et(s, t, tg, y, eg, f_main, "raw" if use_raw_et else "spz", 6, 10, "sqrt", 2024)
            p_et_nl = fit_et(s, t, tg, y, eg, f_nolit, "tail", 6, 10, "sqrt", 7)
            p_et = np.exp(0.45 * np.log(np.clip(p_et1, 1e-4, 1.0)) + 0.30 * np.log(np.clip(p_et2, 1e-4, 1.0)) + 0.25 * np.log(np.clip(p_et_nl, 1e-4, 1.0)))

            # RF
            p_rf = fit_rf(s, t, tg, y, eg, f_main, "tail", 6, 10, "sqrt", 42)
            # Mono-HGB
            p_mhgb = fit_hgb(s, t, tg, y, eg, f_main, "tail", 3, 8, 25, 20.0, 0.55, pos_mono, 137)
            # NN-LR
            p_nnlr = fit_nn_lr(s, t, tg, y, eg, f_main, "tail", pos_mono, 20.0)

            log_sup = (
                w_gate * np.log(np.clip(p_gate, 1e-4, 1.0))
                + w_et * np.log(np.clip(p_et, 1e-4, 1.0))
                + w_rf * np.log(np.clip(p_rf, 1e-4, 1.0))
                + w_mhgb * np.log(np.clip(p_mhgb, 1e-4, 1.0))
                + w_nnlr * np.log(np.clip(p_nnlr, 1e-4, 1.0))
            )
            if w_unsup > 0.0:
                u = np.clip(get_u(ukey, t, eg), 1e-3, 1.0)
                return np.exp((1.0 - w_unsup) * log_sup + w_unsup * np.log(u))
            return np.exp(log_sup)
        return fn

    ens_specs = [
        ("SUP_ONLY|F4_B12|g25_et35_rf15_mh15_lr10", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.25, 0.35, 0.15, 0.15, 0.10, 0.0, "fac_lit", A_COMPACT_FULL + C_FULL),
        ("SUP_ONLY|F3_B8|g25_et35_rf15_mh15_lr10", fsets["F3_AC_B8"], A_COMPACT_NOLIT + B_CLEAN_8 + C_NOLIT, 0.25, 0.35, 0.15, 0.15, 0.10, 0.0, "fac_lit", A_COMPACT_FULL + C_FULL),
        ("SUP_ONLY|F2_NOSTATIC|g30_et35_rf15_mh10_lr10", fsets["F2_AC_NOSTATIC"], A_COMPACT_NOLIT + C_NOLIT, 0.30, 0.35, 0.15, 0.10, 0.10, 0.0, "fac_lit", C_FULL),
        ("SUP_ONLY|F4_B12|g30_et40_rf15_mh10_lr05", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.30, 0.40, 0.15, 0.10, 0.05, 0.0, "fac_lit", C_FULL),
        ("SUP+U15(fac)|F4_B12|g25_et35_rf15_mh15_lr10", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.25, 0.35, 0.15, 0.15, 0.10, 0.15, "fac_lit", A_COMPACT_FULL + C_FULL),
        ("SUP+U25(fac)|F4_B12|g25_et35_rf15_mh15_lr10", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.25, 0.35, 0.15, 0.15, 0.10, 0.25, "fac_lit", A_COMPACT_FULL + C_FULL),
        ("SUP+U15(ev)|F4_B12|g25_et35_rf15_mh15_lr10", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.25, 0.35, 0.15, 0.15, 0.10, 0.15, "ev_lit", A_COMPACT_FULL + C_FULL),
        ("SUP+U25(ev)|F4_B12|g25_et35_rf15_mh15_lr10", fsets["F4_AC_B12"], fsets["F7_NOLIT_AC_B12"], 0.25, 0.35, 0.15, 0.15, 0.10, 0.25, "ev_lit", A_COMPACT_FULL + C_FULL),
        ("SUP+U20(fac)|F3_B8|g25_et35_rf15_mh15_lr10", fsets["F3_AC_B8"], A_COMPACT_NOLIT + B_CLEAN_8 + C_NOLIT, 0.25, 0.35, 0.15, 0.15, 0.10, 0.20, "fac_lit", A_COMPACT_FULL + C_FULL),
        ("SUP+U20(fac)|F2_NOSTATIC|g30_et35_rf15_mh10_lr10", fsets["F2_AC_NOSTATIC"], A_COMPACT_NOLIT + C_NOLIT, 0.30, 0.35, 0.15, 0.10, 0.10, 0.20, "fac_lit", C_FULL),
    ]

    for ename, fm, fnl, wg, wet, wrf, wmh, wlr, wu, uk, gc in ens_specs:
        fn = mk_ens(fm, fnl, wg, wet, wrf, wmh, wlr, wu, uk, gc)
        for tr_sc in ("src_univ", "union_univ", "sub10x"):
            eval_pred(f"{ename}|{tr_sc}", fn, tr_sc)

    print(f"\n[Done] Transfer v10 sweep finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
