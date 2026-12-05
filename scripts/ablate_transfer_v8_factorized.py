"""Transfer v8: Systematic ablation of Evidence-Factorized, Pruned-Static Multi-Family
Transfer Ensemble across target_univ, union_univ, and full_genome test universes, and
across src_univ, union_univ, and genome training scopes.

Strictly offline, zero clinical/ChEMBL columns, zero other_* cross-disease columns,
zero llm_* columns.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data, load_module_from_path

# Block A: Pure Target-Disease Evidence (ZERO static metadata)
BLOCK_A_GEN = [
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_nlp_log", "ev_gwas_max_score",
    "ev_impc_max_score", "ev_burden_max_score", "ev_expr_max_score",
]
BLOCK_A_NET = [
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max", "guney_prox_z", "guney_dist_nearest",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]
BLOCK_A_EXPR = [
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
]
BLOCK_A_GEO_ONLY = [
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
]
BLOCK_A_LIT = [
    "ds_europepmc", "dt_literature", "ds_uniprot_literature",
    "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max", "pw_loo_lit_max", "lit_x_genetic",
]

BLOCK_A_NOLIT = BLOCK_A_GEN + BLOCK_A_NET + BLOCK_A_EXPR
BLOCK_A_FULL = BLOCK_A_NOLIT + BLOCK_A_LIT
BLOCK_A_NOHPA_FULL = BLOCK_A_GEN + BLOCK_A_NET + BLOCK_A_GEO_ONLY + BLOCK_A_LIT

# Block B: Pruned, Class-Neutral Intrinsic Druggability
BLOCK_B_MIN8 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "gnomad_pLI", "gnomad_lof_oe",
]
BLOCK_B_NEUTRAL5 = [
    "intrinsic_any_tract_score", "any_mem_or_sec", "prio_hasPocket",
    "gnomad_pLI", "gnomad_lof_oe",
]
BLOCK_B_NEUTRAL4 = [
    "intrinsic_any_tract_score", "any_mem_or_sec", "gnomad_pLI", "gnomad_lof_oe",
]
BLOCK_B_TRACT1 = ["intrinsic_any_tract_score"]

# Block C: Disease-Evidence x Tractability Interactions
BLOCK_C_NOLIT = [
    "genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "nbr_gen_x_tract",
    "geo_x_tract", "allergic_expr_x_tract",
]
BLOCK_C_LIT = [
    "lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
]
BLOCK_C_FULL = BLOCK_C_NOLIT + BLOCK_C_LIT

INVERT_COLS = {"guney_prox_z", "guney_dist_nearest", "gnomad_lof_oe"}
BINARY_COLS = {
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket", "any_mem_or_sec",
}


def build_transfer_views() -> Dict[str, object]:
    pri._load_feature_store()
    all_genes: List[str] = pri._CACHE["all_genes"]
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    base_cols: List[str] = pri._CACHE["all_cols"]
    base_c2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    base_mats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    # Collect union of all transfer columns
    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "any_mem_or_sec",
    ]
    req_base = sorted(
        (set(BLOCK_A_FULL) | set(BLOCK_B_MIN8) | set(BLOCK_C_FULL)) - set(derived_names)
    )
    missing = [c for c in req_base if c not in base_c2i]
    assert not missing, f"Missing base columns: {missing}"

    xfer_cols = req_base + derived_names
    xfer_c2i = {c: i for i, c in enumerate(xfer_cols)}

    raw_mats: Dict[str, np.ndarray] = {}
    tail_mats: Dict[str, np.ndarray] = {}
    rg_mats: Dict[str, np.ndarray] = {}
    rg_half_mats: Dict[str, np.ndarray] = {}
    spz_mats: Dict[str, np.ndarray] = {}
    z_mats: Dict[str, np.ndarray] = {}

    for dis in ("asthma", "atopic_dermatitis"):
        bm = base_mats[dis]
        n = bm.shape[0]
        base_idx = [base_c2i[c] for c in req_base]
        tract = bm[:, base_c2i["intrinsic_any_tract_score"]]
        derived_cols = np.column_stack([
            bm[:, base_c2i["rwr_lit_log"]] * tract,
            bm[:, base_c2i["pw_loo_lit_max"]] * tract,
            bm[:, base_c2i["nbr_lit_max"]] * tract,
            bm[:, base_c2i["nbr_gen_max"]] * tract,
            np.maximum(bm[:, base_c2i["prio_isInMembrane"]], bm[:, base_c2i["prio_isSecreted"]]),
        ])
        m = np.hstack([bm[:, base_idx], derived_cols]).astype(np.float64)
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
        raw_mats[dis] = m

        mu = m.mean(axis=0, keepdims=True)
        sd = m.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)
        z_mats[dis] = mz

        out_t = np.zeros_like(m)
        out_rg = np.zeros_like(m)
        out_rgh = np.zeros_like(m)
        out_s = np.zeros_like(m)

        for j, cname in enumerate(xfer_cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_rg[:, j] = col
                out_rgh[:, j] = col
                out_s[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))
            gv = np.clip(stats.norm.ppf(np.clip(rk, 1.0 / (n + 1), 1.0 - 1.0 / (n + 1))), -4.5, 4.5)

            is_sparse_nonneg = (cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS)
            if is_sparse_nonneg:
                nz = col > 0.0
                out_t[:, j] = np.where(nz, tv, 0.0)
                # For rg on sparse non-neg, shift so non-zeros are >= 0 and exact zeros stay 0.0
                # If z_frac >= 0.5, norm.ppf(rk[nz]) > 0 naturally; if 0.15 <= z_frac < 0.5,
                # shift by -norm.ppf(z_frac) so non-zeros start at 0+ smoothly.
                z_floor = float(stats.norm.ppf(np.clip(z_frac, 1e-4, 1.0 - 1e-4)))
                rg_pos = np.maximum(0.0, gv - min(0.0, z_floor))
                out_rg[:, j] = np.where(nz, rg_pos, 0.0)

                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    rk_nz = stats.rankdata(col[nz], method="average") / float(n_nz + 1)
                    out_rgh[nz, j] = np.clip(stats.norm.ppf(0.5 + 0.5 * rk_nz), 0.0, 4.5)
                    out_s[nz, j] = 0.5 + 2.0 * (stats.rankdata(col[nz]) / float(n_nz))
                elif n_nz == 1:
                    out_rgh[nz, j] = 1.0
                    out_s[nz, j] = 1.5
            else:
                out_t[:, j] = tv
                out_rg[:, j] = gv
                out_rgh[:, j] = gv
                out_s[:, j] = mz[:, j]

        tail_mats[dis] = out_t
        rg_mats[dis] = out_rg
        rg_half_mats[dis] = out_rgh
        spz_mats[dis] = out_s

    return {
        "cols": xfer_cols,
        "c2i": xfer_c2i,
        "g2i": g2i,
        "all_genes": all_genes,
        "views": {
            "raw": raw_mats,
            "z": z_mats,
            "tail": tail_mats,
            "rg": rg_mats,
            "rgh": rg_half_mats,
            "spz": spz_mats,
        },
    }


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_transfer_views()
    c2i: Dict[str, int] = store["c2i"]
    g2i: Dict[str, int] = store["g2i"]
    views: Dict[str, Dict[str, np.ndarray]] = store["views"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]

    def get_X(vn: str, dis: str, genes: Sequence[str], cols: Sequence[str]) -> np.ndarray:
        ci = np.array([c2i[c] for c in cols], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return views[vn][dis][gi][:, ci]

    def eval_pred(label: str, pred_fn, train_scope: str = "src_univ") -> Dict[str, float]:
        out: Dict[str, float] = {}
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
                if scope in ("union", "genome"):
                    top50 = np.argsort(s)[::-1][:50]
                    out[f"{tag}_{scope}_fp50"] = float(np.mean([te[i] in src_only for i in top50]))
        for sc in ("tgt", "union", "genome"):
            out[f"mean_{sc}_ap"] = 0.5 * (out[f"a2ad_{sc}_ap"] + out[f"ad2a_{sc}_ap"])
            out[f"mean_{sc}_au"] = 0.5 * (out[f"a2ad_{sc}_au"] + out[f"ad2a_{sc}_au"])
        print(
            f"{label:50s} | "
            f"tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"uni={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_t=({out['a2ad_tgt_au']:.3f}/{out['ad2a_tgt_au']:.3f}) | "
            f"fp50=({out['a2ad_union_fp50']:.2f}/{out['ad2a_union_fp50']:.2f})",
            flush=True,
        )
        return out

    # Reference baselines
    print("=== 0. CURRENT BASELINES ===", flush=True)
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")
    def _wrap_mod(mod):
        def fn(s, t, tg, y, eg):
            preds = mod.score_targets(t, eg, dict(zip(tg, y.tolist())), s)
            return np.array([preds[g] for g in eg], dtype=float)
        return fn

    eval_pred("BASELINE_REF (multiomic_baseline.py)", _wrap_mod(base_mod))
    eval_pred("CURRENT_PRIORITIZER (src_univ)", _wrap_mod(pri), "src_univ")
    eval_pred("CURRENT_PRIORITIZER (union_univ)", _wrap_mod(pri), "union_univ")

    # Helper learners
    def fit_lr(s, t, tg, y, eg, cols, vn="rg", C=0.03, cw=None):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        sc = StandardScaler()
        Xt_tr = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
        Xt_te = np.clip(sc.transform(Xte), -6.0, 6.0)
        clf = LogisticRegression(C=C, class_weight=cw, max_iter=800, random_state=42)
        clf.fit(Xt_tr, y)
        return clf.predict_proba(Xt_te)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="tail", d=3, leaves=8, ml=25, l2=20.0, mf=0.55, max_iter=120, lr=0.035, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=lr, max_depth=d, max_leaf_nodes=leaves,
            min_samples_leaf=ml, l2_regularization=l2, max_features=mf, random_state=seed,
        )
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1]

    def fit_et(s, t, tg, y, eg, cols, vn="tail", d=6, ml=10, mf="sqrt", seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml, max_features=mf,
            random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1]

    print("\n=== 1. EXPERT 1: PURE DISEASE-EVIDENCE GATE (BLOCK A ONLY, ZERO STATIC) ===", flush=True)
    for cname, cols in [("A_FULL", BLOCK_A_FULL), ("A_NOHPA", BLOCK_A_NOHPA_FULL), ("A_NOLIT", BLOCK_A_NOLIT)]:
        for vn in ("rg", "rgh", "tail"):
            for C in (0.01, 0.03, 0.08):
                eval_pred(f"E1_LR|{cname}|{vn}|C={C}", lambda s, t, tg, y, eg, c=cols, v=vn, cc=C: fit_lr(s, t, tg, y, eg, c, v, cc))
        eval_pred(f"E1_HGB|{cname}|tail|d3_l8_ml25_l2=20", lambda s, t, tg, y, eg, c=cols: fit_hgb(s, t, tg, y, eg, c, "tail", 3, 8, 25, 20.0, 0.55))
        eval_pred(f"E1_ET|{cname}|tail|d6_ml10", lambda s, t, tg, y, eg, c=cols: fit_et(s, t, tg, y, eg, c, "tail", 6, 10))

    print("\n=== 2. EXPERT 2: JOINT ADDITIVE LINEAR (BLOCK A + B + C) ===", flush=True)
    for bname, bcols in [
        ("B_MIN8", BLOCK_B_MIN8),
        ("B_NEUT5", BLOCK_B_NEUTRAL5),
        ("B_NEUT4", BLOCK_B_NEUTRAL4),
        ("B_TR1", BLOCK_B_TRACT1),
    ]:
        jcols = BLOCK_A_FULL + bcols + BLOCK_C_FULL
        for vn in ("rg", "rgh", "tail", "spz"):
            for C in (0.008, 0.02, 0.05):
                eval_pred(f"E2_LR|A+{bname}+C|{vn}|C={C}", lambda s, t, tg, y, eg, c=jcols, v=vn, cc=C: fit_lr(s, t, tg, y, eg, c, v, cc))

    print("\n=== 3. EXPERT 3 & 4: JOINT HGB & PRUNED-STATIC ET ===", flush=True)
    for bname, bcols in [("B_MIN8", BLOCK_B_MIN8), ("B_NEUT4", BLOCK_B_NEUTRAL4), ("B_TR1", BLOCK_B_TRACT1)]:
        jcols = BLOCK_A_FULL + bcols + BLOCK_C_FULL
        jcols_nolit = BLOCK_A_NOLIT + bcols + BLOCK_C_NOLIT
        for (d, lv, ml, l2) in [(2, 6, 30, 25.0), (3, 8, 25, 20.0), (3, 10, 20, 15.0)]:
            eval_pred(
                f"E3_HGB|A+{bname}+C|tail|d{d}_lv{lv}_ml{ml}_l2={int(l2)}",
                lambda s, t, tg, y, eg, c=jcols, dd=d, ll=lv, m=ml, r=l2: fit_hgb(s, t, tg, y, eg, c, "tail", dd, ll, m, r, 0.55),
            )
        eval_pred(f"E4_ET_FULL|A+{bname}+C|tail", lambda s, t, tg, y, eg, c=jcols: fit_et(s, t, tg, y, eg, c, "tail", 6, 10))
        eval_pred(f"E4_ET_NOLIT|A+{bname}+C|tail", lambda s, t, tg, y, eg, c=jcols_nolit: fit_et(s, t, tg, y, eg, c, "tail", 6, 10))
        eval_pred(f"E4_ET_FULL|A+{bname}+C|rg", lambda s, t, tg, y, eg, c=jcols: fit_et(s, t, tg, y, eg, c, "rg", 6, 10))

    print("\n=== 4. EVIDENCE-FACTORIZED MULTI-FAMILY ENSEMBLES ===", flush=True)
    def mk_factorized(bcols, vn_lin="rg", C_ev=0.03, C_lin=0.02, weights=(0.30, 0.30, 0.20, 0.20), combine="geom", add_nolit_et=True, ev_hgb_w=0.35, nohpa=False):
        a_full = BLOCK_A_NOHPA_FULL if nohpa else BLOCK_A_FULL
        a_nolit = (BLOCK_A_GEN + BLOCK_A_NET + BLOCK_A_GEO_ONLY) if nohpa else BLOCK_A_NOLIT
        j_full = a_full + bcols + BLOCK_C_FULL
        j_nolit = a_nolit + bcols + BLOCK_C_NOLIT

        def fn(s, t, tg, y, eg):
            # Expert 1: Pure disease-evidence gate (ZERO static)
            p_ev_lr = fit_lr(s, t, tg, y, eg, a_full, vn_lin, C_ev)
            if ev_hgb_w > 0:
                p_ev_hgb = fit_hgb(s, t, tg, y, eg, a_full, "tail", 3, 8, 25, 20.0, 0.55, seed=42)
                p_ev = np.exp((1.0 - ev_hgb_w) * np.log(np.clip(p_ev_lr, 1e-4, 1.0)) + ev_hgb_w * np.log(np.clip(p_ev_hgb, 1e-4, 1.0)))
            else:
                p_ev = p_ev_lr

            # Expert 2: Joint additive top-tail linear
            p_lin = fit_lr(s, t, tg, y, eg, j_full, vn_lin, C_lin)

            # Expert 3: Joint regularized HGB
            p_hgb = fit_hgb(s, t, tg, y, eg, j_full, "tail", 3, 8, 25, 20.0, 0.55, seed=137)

            # Expert 4: Pruned-static ET (full + optional lit-free)
            p_et_full = fit_et(s, t, tg, y, eg, j_full, "tail", 6, 10, "sqrt", seed=42)
            if add_nolit_et:
                p_et_nl = fit_et(s, t, tg, y, eg, j_nolit, "tail", 6, 10, "sqrt", seed=137)
                p_et = np.exp(0.60 * np.log(np.clip(p_et_full, 1e-4, 1.0)) + 0.40 * np.log(np.clip(p_et_nl, 1e-4, 1.0)))
            else:
                p_et = p_et_full

            w1, w2, w3, w4 = weights
            if combine == "geom":
                return np.exp(
                    w1 * np.log(np.clip(p_ev, 1e-4, 1.0))
                    + w2 * np.log(np.clip(p_lin, 1e-4, 1.0))
                    + w3 * np.log(np.clip(p_hgb, 1e-4, 1.0))
                    + w4 * np.log(np.clip(p_et, 1e-4, 1.0))
                )
            elif combine == "logit":
                def lg(p):
                    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                    return np.log(pc / (1.0 - pc))
                z = w1 * lg(p_ev) + w2 * lg(p_lin) + w3 * lg(p_hgb) + w4 * lg(p_et)
                return 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))
            elif combine == "prob":
                return w1 * p_ev + w2 * p_lin + w3 * p_hgb + w4 * p_et
            raise ValueError(combine)
        return fn

    configs = [
        ("FAC|B_MIN8|rg|w=30/30/20/20|geom", BLOCK_B_MIN8, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rg|w=30/30/20/20|geom", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_TR1|rg|w=30/30/20/20|geom", BLOCK_B_TRACT1, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|tail|w=30/30/20/20|geom", BLOCK_B_NEUTRAL4, "tail", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rgh|w=30/30/20/20|geom", BLOCK_B_NEUTRAL4, "rgh", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rg|w=40/30/15/15|geom", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.40, 0.30, 0.15, 0.15), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rg|w=25/40/20/15|geom", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.25, 0.40, 0.20, 0.15), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rg|w=35/35/15/15|geom", BLOCK_B_NEUTRAL4, "rg", 0.02, 0.02, (0.35, 0.35, 0.15, 0.15), "geom", True, 0.30, False),
        ("FAC|B_NEUT4|rg|w=30/30/20/20|logit", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "logit", True, 0.35, False),
        ("FAC|B_NEUT4|rg|w=30/30/20/20|prob", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "prob", True, 0.35, False),
        ("FAC|B_MIN8|tail|w=30/30/20/20|geom", BLOCK_B_MIN8, "tail", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, False),
        ("FAC|B_NEUT4|rg|NOHPA|w=30/30/20/20|geom", BLOCK_B_NEUTRAL4, "rg", 0.03, 0.02, (0.30, 0.30, 0.20, 0.20), "geom", True, 0.35, True),
    ]

    for cfg in configs:
        name, bcols, vn_lin, c_ev, c_lin, wts, comb, add_nl, ev_hw, nohpa = cfg
        fn = mk_factorized(bcols, vn_lin, c_ev, c_lin, wts, comb, add_nl, ev_hw, nohpa)
        eval_pred(f"{name}|src_tr", fn, "src_univ")
        eval_pred(f"{name}|uni_tr", fn, "union_univ")

    print(f"\n[Done] Transfer v8 sweep finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
