"""
Transfer v14: Systematic ablation of De-Fingerprinted, Evidence-Factorized,
Multi-Family Zero-Shot Cross-Disease Transfer Ensemble across ALL
(train_universe in {src_assoc, union, full_genome, sub10x}) x
(test_universe in {tgt_assoc, union, full_genome}) regimes.

Runs strictly on DSI Slurm. Uses only leak-free precomputed feature tables.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, special, stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

# --- Feature Blocks ---
EV_NL = list(pri.TRANSFER_DISEASE_NOLIT_COLS)
EV_NL_GUNEY = EV_NL + ["guney_dist_nearest"]
EV_NL_HPA = EV_NL + ["hpa_allergic_enrichment_ratio"]
EV_NL_BOTH = EV_NL + ["guney_dist_nearest", "hpa_allergic_enrichment_ratio"]

LIT_LITE = list(pri.TRANSFER_DISEASE_LIT_LITE_COLS)  # ds_europepmc, rwr_lit_log, pw_loo_lit_max
LIT_FULL = list(pri.TRANSFER_DISEASE_LIT_FULL_COLS)

TRACT_COARSE10 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "loc_plasma_membrane", "loc_multipass_mem",
]
TRACT_ULTRA7 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "prio_isInMembrane",
]
TRACT_FULL16 = list(pri.TRANSFER_TRACT_CLEAN_COLS)

INTER_NL = list(pri.TRANSFER_INTER_NOLIT_COLS)
INTER_NL_NOHPA = [c for c in INTER_NL if c != "allergic_expr_x_tract"]
INTER_LL = list(pri.TRANSFER_INTER_LIT_LITE_COLS)

BINARY_COLS = set(pri._TRANSFER_BINARY_COLS)
INVERT_COLS = {"guney_prox_z", "guney_dist_nearest", "gnomad_lof_oe"}


def build_v14_views() -> Dict[str, object]:
    pri._load_feature_store()
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    req_base = sorted(
        (
            set(EV_NL_BOTH)
            | set(LIT_FULL)
            | set(TRACT_FULL16)
            | set(INTER_NL)
            | set(INTER_LL)
        )
        - set(derived_names)
    )
    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}

    views: Dict[str, Dict[str, np.ndarray]] = {
        k: {} for k in ("tail", "tail_z", "spz", "spz_d_tail", "spz_d_tail_z")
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

        # Genome-wide z-standardized versions of tail and spz_d_tail (invariant to train_universe!)
        t_mu = out_t.mean(axis=0, keepdims=True)
        t_sd = np.where(out_t.std(axis=0, keepdims=True) > 1e-8, out_t.std(axis=0, keepdims=True), 1.0)
        out_tz = np.clip((out_t - t_mu) / t_sd, -6.0, 6.0)

        s_mu = out_spzdt.mean(axis=0, keepdims=True)
        s_sd = np.where(out_spzdt.std(axis=0, keepdims=True) > 1e-8, out_spzdt.std(axis=0, keepdims=True), 1.0)
        out_spzdt_z = np.clip((out_spzdt - s_mu) / s_sd, -6.0, 6.0)

        views["tail"][dis] = out_t
        views["tail_z"][dis] = out_tz
        views["spz"][dis] = out_spz
        views["spz_d_tail"][dis] = out_spzdt
        views["spz_d_tail_z"][dis] = out_spzdt_z

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views}


def fit_nonneg_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    C: float = 0.03,
    balanced: bool = False,
) -> np.ndarray:
    """L2-regularized Logistic Regression with w >= 0 constraint (monotonic positive evidence)."""
    n, d = X_tr.shape
    y = y_tr.astype(np.float64)
    if balanced:
        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        sw = np.where(y == 1.0, 0.5 * n / n_pos, 0.5 * n / n_neg)
    else:
        sw = np.ones(n, dtype=np.float64)
    lam = 1.0 / max(C, 1e-6)

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = X_tr @ w + b
        # Stable softplus: log(1 + exp(z)) - y*z
        loss_vec = np.logaddexp(0.0, z) - y * z
        loss = float(np.dot(sw, loss_vec)) + 0.5 * lam * float(np.dot(w, w))
        p = special.expit(z)
        diff = sw * (p - y)
        grad_w = X_tr.T @ diff + lam * w
        grad_b = float(np.sum(diff))
        return loss, np.append(grad_w, grad_b)

    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    init = np.zeros(d + 1, dtype=np.float64)
    init[d] = np.log(p0 / (1.0 - p0))
    bounds = [(0.0, None)] * d + [(None, None)]
    res = optimize.minimize(
        obj_and_grad, init, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 400}
    )
    w = res.x[:d]
    b = res.x[d]
    return special.expit(X_te @ w + b)


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v14_views()
    c2i: Dict[str, int] = store["c2i"]
    g2i: Dict[str, int] = store["g2i"]
    views = store["views"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]
    te_all = [g for g in all_genome if g not in overlap_pos]

    # Build 4 training scopes
    train_sets: Dict[Tuple[str, str], Tuple[List[str], np.ndarray]] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        dinfo = bench["diseases"][dis]
        tg_src = sorted(dinfo["labels"].keys())
        train_sets[(dis, "src_assoc")] = (tg_src, np.array([int(dinfo["labels"][g]) for g in tg_src], dtype=int))
        train_sets[(dis, "union")] = (
            list(union_univ),
            np.array([1 if g in dinfo["pos_genes"] else 0 for g in union_univ], dtype=int),
        )
        train_sets[(dis, "full_genome")] = (
            list(all_genome),
            np.array([1 if g in dinfo["pos_genes"] else 0 for g in all_genome], dtype=int),
        )
        rng = np.random.default_rng(42 if dis == "asthma" else 43)
        pos = sorted(dinfo["pos_genes"])
        negs = sorted(set(union_univ) - dinfo["pos_genes"])
        ch = sorted(rng.choice(negs, size=min(len(negs), 10 * len(pos)), replace=False).tolist())
        train_sets[(dis, "sub10x")] = (pos + ch, np.array([1] * len(pos) + [0] * len(ch), dtype=int))

    # Precompute test universe masks on te_all for ultra-fast evaluation
    eval_masks: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    te_idx_map = {g: i for i, g in enumerate(te_all)}
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        src_only = bench["diseases"][src]["pos_genes"] - overlap_pos
        tgt_pos = bench["diseases"][tgt]["pos_genes"]
        pools = {
            "tgt_assoc": [g for g in bench["diseases"][tgt]["universe"] if g not in overlap_pos],
            "union": [g for g in union_univ if g not in overlap_pos],
            "full_genome": te_all,
        }
        for scope, pool in pools.items():
            idx = np.array([te_idx_map[g] for g in pool], dtype=int)
            y = np.array([1 if g in tgt_pos else 0 for g in pool], dtype=int)
            is_src_only = np.array([1 if g in src_only else 0 for g in pool], dtype=int)
            eval_masks[(src, scope)] = (idx, y, is_src_only)

    def get_X(vn: str, dis: str, genes: Sequence[str], cols: Sequence[str]) -> np.ndarray:
        ci = np.array([c2i[c] for c in cols], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return views[vn][dis][gi][:, ci]

    def score_preds_dict(preds_by_dir: Dict[str, np.ndarray]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for src, tag in [("asthma", "a2ad"), ("atopic_dermatitis", "ad2a")]:
            s_all = preds_by_dir[tag]
            for scope in ("tgt_assoc", "union", "full_genome"):
                idx, y, is_so = eval_masks[(src, scope)]
                s = s_all[idx]
                out[f"{tag}_{scope}_ap"] = float(average_precision_score(y, s))
                out[f"{tag}_{scope}_au"] = float(roc_auc_score(y, s))
                if scope == "union":
                    top50 = np.argsort(s)[::-1][:50]
                    out[f"{tag}_fp50"] = float(np.mean(is_so[top50]))
        for scope in ("tgt_assoc", "union", "full_genome"):
            out[f"mean_{scope}_ap"] = 0.5 * (out[f"a2ad_{scope}_ap"] + out[f"ad2a_{scope}_ap"])
        return out

    def summarize_4scopes(label: str, by_scope: Dict[str, Dict[str, float]], verbose: bool = True) -> Dict[str, float]:
        # Key multi-regime summary
        s_src = by_scope["src_assoc"]
        s_uni = by_scope["union"]
        s_gen = by_scope["full_genome"]
        s_sub = by_scope["sub10x"]
        m9_all = float(np.mean([
            by_scope[tr][f"mean_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("tgt_assoc", "union", "full_genome")
        ]))
        m6_hard = float(np.mean([
            by_scope[tr][f"mean_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        m6_ad2a = float(np.mean([
            by_scope[tr][f"ad2a_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        m6_a2ad = float(np.mean([
            by_scope[tr][f"a2ad_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        fp_max = max(
            s_src["a2ad_fp50"], s_src["ad2a_fp50"],
            s_gen["a2ad_fp50"], s_gen["ad2a_fp50"],
        )
        rec = {
            "label": label,
            "m9_all": m9_all,
            "m6_hard": m6_hard,
            "m6_a2ad": m6_a2ad,
            "m6_ad2a": m6_ad2a,
            "src_tgt": s_src["mean_tgt_assoc_ap"],
            "src_uni": s_src["mean_union_ap"],
            "src_gen": s_src["mean_full_genome_ap"],
            "src_uni_a2ad": s_src["a2ad_union_ap"],
            "src_uni_ad2a": s_src["ad2a_union_ap"],
            "uni_uni": s_uni["mean_union_ap"],
            "gen_gen": s_gen["mean_full_genome_ap"],
            "gen_uni_a2ad": s_gen["a2ad_union_ap"],
            "gen_uni_ad2a": s_gen["ad2a_union_ap"],
            "sub_uni": s_sub["mean_union_ap"],
            "fp_src": (s_src["a2ad_fp50"], s_src["ad2a_fp50"]),
            "fp_gen": (s_gen["a2ad_fp50"], s_gen["ad2a_fp50"]),
            "fp_max": fp_max,
        }
        if verbose:
            print(
                f"{label:44s} | "
                f"m6h={m6_hard:.4f} (A2AD={m6_a2ad:.4f}/AD2A={m6_ad2a:.4f}) | "
                f"src(t={s_src['mean_tgt_assoc_ap']:.4f},u={s_src['mean_union_ap']:.4f}[{s_src['a2ad_union_ap']:.4f}/{s_src['ad2a_union_ap']:.4f}],g={s_src['mean_full_genome_ap']:.4f}) | "
                f"u2u={s_uni['mean_union_ap']:.4f} g2g={s_gen['mean_full_genome_ap']:.4f}[{s_gen['a2ad_full_genome_ap']:.4f}/{s_gen['ad2a_full_genome_ap']:.4f}] sub={s_sub['mean_union_ap']:.4f} | "
                f"fp=({s_src['a2ad_fp50']:.2f}/{s_src['ad2a_fp50']:.2f}|{s_gen['a2ad_fp50']:.2f}/{s_gen['ad2a_fp50']:.2f})",
                flush=True,
            )
        return rec

    def run_4scopes(label: str, pred_fn: Callable) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
        raw_preds: Dict[str, Dict[str, np.ndarray]] = {}
        by_scope: Dict[str, Dict[str, float]] = {}
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            pdir = {}
            for src, tgt, tag in [("asthma", "atopic_dermatitis", "a2ad"), ("atopic_dermatitis", "asthma", "ad2a")]:
                tg, y = train_sets[(src, tr_sc)]
                pdir[tag] = pred_fn(src, tgt, tg, y, te_all)
            raw_preds[tr_sc] = pdir
            by_scope[tr_sc] = score_preds_dict(pdir)
        rec = summarize_4scopes(label, by_scope, verbose=True)
        return raw_preds, rec

    # --- Model fitters ---
    def fit_et(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, ml=10, mf="sqrt", cw=None, adaptive=False, seed=42):
        if adaptive:
            n_pos = int(np.sum(y == 1))
            ml_eff = max(8, min(40, int(round(len(y) / max(n_pos * 1.5, 1.0)))))
            ml_eff = min(ml_eff, max(1, len(y) // 4))
        else:
            ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml_eff,
            max_features=mf, class_weight=cw, random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz_d_tail", d=3, lv=8, ml=25, l2=20.0, mf=0.55, adaptive=False, seed=42):
        if adaptive:
            n_pos = int(np.sum(y == 1))
            ml_eff = max(15, min(60, int(round(len(y) / max(n_pos * 1.0, 1.0)))))
            ml_eff = min(ml_eff, max(1, len(y) // 4))
        else:
            ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml_eff, l2_regularization=l2, max_features=mf,
            early_stopping=False, random_state=seed,
        )
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1]

    def fit_lr(s, t, tg, y, eg, cols, vn="tail", C=0.03, cw=None, train_scale=False, nonneg=False):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        if train_scale:
            sc = StandardScaler()
            Xtr = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
            Xte = np.clip(sc.transform(Xte), -6.0, 6.0)
        if nonneg:
            return fit_nonneg_logreg(Xtr, y, Xte, C=C, balanced=(cw == "balanced"))
        clf = LogisticRegression(C=C, class_weight=cw, max_iter=800, random_state=42)
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1]

    # --- 0. Current production baseline ---
    print("=" * 120)
    print("PHASE 0: CURRENT PRODUCTION _score_targets_transfer (use_lit=True vs use_lit=False)")
    print("=" * 120)
    for use_lit in (True, False):
        pri.ACTIVE_CONFIG.update({"mode": "full", "use_literature": use_lit, "domain_align_transfer": True})
        def wrap_cur(s, t, tg, y, eg):
            d = pri.score_targets(t, eg, dict(zip(tg, y.tolist())), s)
            return np.array([d[g] for g in eg], dtype=float)
        run_4scopes(f"CURRENT_PROD|use_lit={use_lit}", wrap_cur)
    pri.ACTIVE_CONFIG.update({"mode": "full", "use_literature": True, "domain_align_transfer": True})

    # Feature sets
    NL_C10 = EV_NL + TRACT_COARSE10 + INTER_NL
    NL_C10_NOHPA = EV_NL + TRACT_COARSE10 + INTER_NL_NOHPA
    NL_U7 = EV_NL + TRACT_ULTRA7 + INTER_NL
    NL_F16 = EV_NL + TRACT_FULL16 + INTER_NL
    LL_C10 = NL_C10 + LIT_LITE + INTER_LL
    LL_F16 = NL_F16 + LIT_LITE + INTER_LL
    EV_LL = EV_NL + LIT_LITE
    EV_ALL = EV_NL + LIT_FULL

    # --- 1. Phase 1: Pure Disease-Evidence & Feature-Set Ablation ---
    print("\n" + "=" * 120)
    print("PHASE 1: PURE DISEASE-EVIDENCE (ZERO-STATIC) & COARSE vs FULL TRACTABILITY ABLATION")
    print("=" * 120)
    expert_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    def cache_run(name: str, fn: Callable):
        rp, _ = run_4scopes(name, fn)
        expert_cache[name] = rp

    # Pure disease-evidence experts (zero static metadata)
    cache_run("ET|EV_NL|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL, "tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|EV_NL|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL, "spz_d_tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|EV_NL_GUNEY|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL_GUNEY, "tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|EV_NL_HPA|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL_HPA, "tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|EV_LL|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_LL, "tail", 6, 10, "sqrt", None, False, 99))
    cache_run("ET|EV_ALL|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_ALL, "tail", 6, 10, "sqrt", None, False, 99))
    cache_run("HGB|EV_NL|tail", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, EV_NL, "tail", 3, 8, 25, 20.0, 0.55, False, 42))
    cache_run("HGB|EV_NL|spz_dt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, EV_NL, "spz_d_tail", 3, 8, 25, 20.0, 0.55, False, 42))
    cache_run("HGB|EV_LL|tail", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, EV_LL, "tail", 3, 8, 25, 20.0, 0.55, False, 99))

    # Joint experts: Coarse-10 vs Ultra-7 vs Full-16 (no-lit and lite-lit, across tail / spz_dt / spz)
    cache_run("ET|NL_C10|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_C10|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "tail", 6, 10, "sqrt", None, False, 137))
    cache_run("ET|NL_C10_NOHPA|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_NOHPA, "spz_d_tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_U7|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_U7, "spz_d_tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_F16|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_F16, "spz_d_tail", 6, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_F16|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_F16, "tail", 6, 10, "sqrt", None, False, 137))

    cache_run("HGB|NL_C10|spz_dt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, 25, 20.0, 0.55, False, 42))
    cache_run("HGB|NL_C10|tail", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "tail", 3, 8, 25, 20.0, 0.55, False, 137))
    cache_run("HGB|NL_U7|spz_dt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_U7, "spz_d_tail", 3, 8, 25, 20.0, 0.55, False, 42))
    cache_run("HGB|NL_F16|spz_dt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_F16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, False, 42))

    # Literature-bearing experts: tail & spz_dt vs old spz
    cache_run("ET|LL_C10|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_d_tail", 6, 10, "sqrt", None, False, 2024))
    cache_run("ET|LL_C10|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "tail", 6, 10, "sqrt", None, False, 2024))
    cache_run("ET|LL_F16|spz", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_F16, "spz", 6, 10, "sqrt", None, False, 2024))
    cache_run("ET|LL_F16|spz_dt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_F16, "spz_d_tail", 6, 10, "sqrt", None, False, 2024))
    cache_run("HGB|LL_C10|spz_dt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, LL_C10, "spz_d_tail", 3, 8, 25, 20.0, 0.55, False, 137))
    cache_run("HGB|LL_C10|tail", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, LL_C10, "tail", 3, 8, 25, 20.0, 0.55, False, 137))
    cache_run("HGB|LL_F16|spz", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, LL_F16, "spz", 3, 8, 25, 20.0, 0.55, False, 137))

    # Coarse tractability prior alone
    cache_run("ET|TRACT_C10|tail", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, TRACT_COARSE10, "tail", 4, 15, "sqrt", None, False, 42))
    cache_run("LR|TRACT_C10|tail", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, TRACT_COARSE10, "tail", C=0.05))

    # --- 2. Phase 2: Regularized Linear & Non-Negative Linear Experts ---
    print("\n" + "=" * 120)
    print("PHASE 2: REGULARIZED L2 & NON-NEGATIVE LOGISTIC REGRESSION EXPERTS")
    print("=" * 120)
    for C in (0.01, 0.03, 0.08, 0.2):
        cache_run(f"LR|EV_NL|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, EV_NL, "tail", C=c))
        cache_run(f"LR|NL_C10|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, NL_C10, "tail", C=c))
        cache_run(f"LR|LL_C10|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, LL_C10, "tail", C=c))
    # Also test tail_z, spz_d_tail, balanced, train_scale, and non-negative monotonic LR
    cache_run("LR|EV_NL|tail_z|C=0.01", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, EV_NL, "tail_z", C=0.01))
    cache_run("LR|EV_NL|spz_dt|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, EV_NL, "spz_d_tail", C=0.03))
    cache_run("LR|NL_C10|spz_dt|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "spz_d_tail", C=0.03))
    cache_run("LR|NL_C10|tail_z|C=0.01", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "tail_z", C=0.01))
    cache_run("LR|NL_C10|tail|C=0.03|bal", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "tail", C=0.03, cw="balanced"))
    cache_run("LR|NL_C10|tail|C=0.03|trsc", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "tail", C=0.03, train_scale=True))
    cache_run("LR|NL_F16|tail|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_F16, "tail", C=0.03))
    cache_run("LR|EV_LL|tail|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, EV_LL, "tail", C=0.03))

    for C in (0.01, 0.03, 0.08):
        cache_run(f"NNLR|EV_NL|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, EV_NL, "tail", C=c, nonneg=True))
        cache_run(f"NNLR|NL_C10|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, NL_C10, "tail", C=c, nonneg=True))
        cache_run(f"NNLR|LL_C10|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, LL_C10, "tail", C=c, nonneg=True))
        cache_run(f"NNLR|EV_LL|tail|C={C}", lambda s, t, tg, y, eg, c=C: fit_lr(s, t, tg, y, eg, EV_LL, "tail", C=c, nonneg=True))
    cache_run("NNLR|NL_C10|spz_dt|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "spz_d_tail", C=0.03, nonneg=True))
    cache_run("NNLR|EV_NL|spz_dt|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, EV_NL, "spz_d_tail", C=0.03, nonneg=True))

    # --- 3. Phase 3: Adaptive Tree Regularization ---
    print("\n" + "=" * 120)
    print("PHASE 3: TREE DEPTH / ADAPTIVE MIN_SAMPLES_LEAF ABLATION")
    print("=" * 120)
    cache_run("ET|NL_C10|spz_dt|d5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 5, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_C10|spz_dt|d4", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 4, 10, "sqrt", None, False, 42))
    cache_run("ET|NL_C10|spz_dt|adapt", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, 10, "sqrt", None, True, 42))
    cache_run("ET|NL_C10|spz_dt|bal", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, 10, "sqrt", "balanced", False, 42))
    cache_run("HGB|NL_C10|spz_dt|adapt", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, 25, 20.0, 0.55, True, 42))
    cache_run("HGB|NL_C10|spz_dt|d2", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 2, 4, 25, 20.0, 0.55, False, 42))

    # --- 4. Phase 4: Fast PoE Blend Sweep over Cached Experts ---
    print("\n" + "=" * 120)
    print("PHASE 4: PRODUCT-OF-EXPERTS (PoE) FACTORIZED ENSEMBLE SWEEP")
    print("=" * 120)

    def eval_blend(name: str, weights: List[Tuple[str, float]], mode: str = "logp") -> Dict[str, float]:
        by_scope: Dict[str, Dict[str, float]] = {}
        wsum = sum(w for _, w in weights)
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            pdir = {}
            for tag in ("a2ad", "ad2a"):
                if mode == "logp":
                    acc = np.zeros(len(te_all), dtype=np.float64)
                    for ename, w in weights:
                        acc += (w / wsum) * np.log(np.clip(expert_cache[ename][tr_sc][tag], 1e-4, 1.0))
                    pdir[tag] = np.exp(acc)
                elif mode == "logit":
                    acc = np.zeros(len(te_all), dtype=np.float64)
                    for ename, w in weights:
                        p = np.clip(expert_cache[ename][tr_sc][tag], 1e-4, 1.0 - 1e-4)
                        acc += (w / wsum) * np.log(p / (1.0 - p))
                    pdir[tag] = special.expit(acc)
                elif mode == "prob":
                    acc = np.zeros(len(te_all), dtype=np.float64)
                    for ename, w in weights:
                        acc += (w / wsum) * expert_cache[ename][tr_sc][tag]
                    pdir[tag] = acc
                else:
                    raise ValueError(mode)
            by_scope[tr_sc] = score_preds_dict(pdir)
        return summarize_4scopes(name, by_scope, verbose=True)

    # 4A: Pure PoE Evidence Weight Sweep (no lit)
    print("\n--- 4A. Pure Disease-Evidence PoE Weight Sweep (Literature-Free, Coarse-10 vs Full-16) ---")
    for w_ev in (0.00, 0.15, 0.25, 0.35, 0.45):
        w_j = 1.0 - w_ev
        eval_blend(
            f"PoE_NL_C10_TreeOnly|wev={w_ev:.2f}",
            [
                ("ET|NL_C10|spz_dt", 0.45 * w_j),
                ("ET|NL_C10|tail", 0.25 * w_j),
                ("HGB|NL_C10|spz_dt", 0.30 * w_j),
                ("ET|EV_NL|tail", 0.60 * w_ev),
                ("HGB|EV_NL|tail", 0.40 * w_ev),
            ],
        )
    for w_ev in (0.00, 0.20, 0.35):
        w_j = 1.0 - w_ev
        eval_blend(
            f"PoE_NL_F16_TreeOnly|wev={w_ev:.2f}",
            [
                ("ET|NL_F16|spz_dt", 0.45 * w_j),
                ("ET|NL_F16|tail", 0.25 * w_j),
                ("HGB|NL_F16|spz_dt", 0.30 * w_j),
                ("ET|EV_NL|tail", 0.60 * w_ev),
                ("HGB|EV_NL|tail", 0.40 * w_ev),
            ],
        )

    # 4B: Adding Smooth Linear / Non-Negative Linear Experts
    print("\n--- 4B. Adding Regularized Linear (LR / NNLR) Experts (Literature-Free, Coarse-10) ---")
    for lr_key_ev, lr_key_nl, tag in [
        ("LR|EV_NL|tail|C=0.03", "LR|NL_C10|tail|C=0.03", "LR03"),
        ("LR|EV_NL|tail|C=0.01", "LR|NL_C10|tail|C=0.01", "LR01"),
        ("NNLR|EV_NL|tail|C=0.03", "NNLR|NL_C10|tail|C=0.03", "NNLR03"),
        ("NNLR|EV_NL|tail|C=0.01", "NNLR|NL_C10|tail|C=0.01", "NNLR01"),
        ("NNLR|EV_NL|tail|C=0.08", "NNLR|NL_C10|tail|C=0.08", "NNLR08"),
    ]:
        for w_lr in (0.15, 0.25, 0.35, 0.45):
            w_t = 1.0 - w_lr
            eval_blend(
                f"PoE_NL_C10+{tag}|wlr={w_lr:.2f}",
                [
                    ("ET|NL_C10|spz_dt", 0.32 * w_t),
                    ("ET|NL_C10|tail", 0.18 * w_t),
                    ("HGB|NL_C10|spz_dt", 0.22 * w_t),
                    ("ET|EV_NL|tail", 0.16 * w_t),
                    ("HGB|EV_NL|tail", 0.12 * w_t),
                    (lr_key_nl, 0.55 * w_lr),
                    (lr_key_ev, 0.45 * w_lr),
                ],
            )

    # 4C: Explicit Factorized P(ev)^a * P(tract)^b * P(joint)^c
    print("\n--- 4C. Explicit Factorized P_ev * P_tract * P_joint ---")
    for w_ev, w_tr, w_j in [(0.50, 0.20, 0.30), (0.45, 0.15, 0.40), (0.60, 0.25, 0.15), (0.40, 0.10, 0.50)]:
        eval_blend(
            f"Factored_C10|ev={w_ev:.2f}_tr={w_tr:.2f}_j={w_j:.2f}",
            [
                ("ET|EV_NL|tail", 0.35 * w_ev),
                ("HGB|EV_NL|tail", 0.25 * w_ev),
                ("NNLR|EV_NL|tail|C=0.03", 0.40 * w_ev),
                ("ET|TRACT_C10|tail", 0.50 * w_tr),
                ("LR|TRACT_C10|tail", 0.50 * w_tr),
                ("ET|NL_C10|spz_dt", 0.40 * w_j),
                ("HGB|NL_C10|spz_dt", 0.25 * w_j),
                ("NNLR|NL_C10|tail|C=0.03", 0.35 * w_j),
            ],
        )

    # 4D: Literature Weight Sweep (0.00 to 0.25) with De-biased Tail Alignment
    print("\n--- 4D. Bounded Literature Weight Sweep (0.00 to 0.25) on De-Fingerprinted PoE ---")
    for w_lit in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        w_nl = 1.0 - w_lit
        eval_blend(
            f"PoE_C10_NNLR_LitSweep|wlit={w_lit:.2f}",
            [
                ("ET|NL_C10|spz_dt", 0.24 * w_nl),
                ("ET|NL_C10|tail", 0.14 * w_nl),
                ("HGB|NL_C10|spz_dt", 0.16 * w_nl),
                ("ET|EV_NL|tail", 0.14 * w_nl),
                ("HGB|EV_NL|tail", 0.08 * w_nl),
                ("NNLR|NL_C10|tail|C=0.03", 0.14 * w_nl),
                ("NNLR|EV_NL|tail|C=0.03", 0.10 * w_nl),
                ("ET|LL_C10|tail", 0.35 * w_lit),
                ("HGB|LL_C10|tail", 0.25 * w_lit),
                ("NNLR|LL_C10|tail|C=0.03", 0.25 * w_lit),
                ("NNLR|EV_LL|tail|C=0.03", 0.15 * w_lit),
            ],
        )

    # 4E: Blend Mode Comparison (logp vs logit vs prob)
    print("\n--- 4E. Combination Space Comparison (logp vs logit vs prob) ---")
    test_w = [
        ("ET|NL_C10|spz_dt", 0.22),
        ("ET|NL_C10|tail", 0.12),
        ("HGB|NL_C10|spz_dt", 0.14),
        ("ET|EV_NL|tail", 0.12),
        ("HGB|EV_NL|tail", 0.08),
        ("NNLR|NL_C10|tail|C=0.03", 0.12),
        ("NNLR|EV_NL|tail|C=0.03", 0.10),
        ("ET|LL_C10|tail", 0.04),
        ("HGB|LL_C10|tail", 0.03),
        ("NNLR|LL_C10|tail|C=0.03", 0.03),
    ]
    for bmode in ("logp", "logit", "prob"):
        eval_blend(f"BlendMode|{bmode}|wlit=0.10", test_w, mode=bmode)

    print(f"\n[Done] Transfer v14 sweep completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
