"""Fast, focused Stage 2 ablation for score_target_pairs building on v3 findings:
  - StandardScaler+clip beat Quantile/Yeo-Johnson by +0.024 on hard-neg composite.
  - All 3 new feature blocks (deg_ppi + ic_pw + dir_mod) helped both Asthma & AD.
  - SVC(kernel='rbf') + L2-LR + unsup_v2 strongly outperformed heavy tree ensembles.

Runs in ~2-4 minutes on 8 CPUs with full 5-seed TD verification on finalists.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_pairs_v3 import (
    _inductive_std,
    _logit,
    assemble_features,
    build_extra_cache,
    compute_hub_weights,
    extract_pair_blocks,
)
from src.local_eval import build_benchmark_data

_CACHE_V4: Dict[Tuple[str, str], Tuple[List[Tuple[str, str]], np.ndarray, Dict[str, np.ndarray]]] = {}


def make_unsup_v2b(blocks: Dict[str, np.ndarray]) -> np.ndarray:
    """Balanced degree-corrected relational prior combining IC-Reactome, PPI diffusion/PMI, RWR bridge & bio floor."""
    Xb = blocks["X_base"]
    Bp = blocks["B_deg_ppi"]  # [a_norm_1hop, cn_pmi, cn_z, cn_cm_pmi, rwr_bridge_w, rwr_bridge_u]
    Bi = blocks["B_ic_pw"]    # [pw_ic_cos, pw_ic_jacc, pw_resnik, pw_lin, pw_ic_mean_sh, pw_ov_ic_pen, pw_ic_conv_div]
    Bn = blocks["B_nolit_marg"]  # [u_nolit_min, u_nolit_diff]

    a1_norm = np.clip(Bp[:, 0] * 6.0, 0.0, 1.0)
    cn_pmi_pos = np.clip(Bp[:, 3], 0.0, 5.0) / 5.0
    rwr_br_norm = np.clip(Bp[:, 4], 0.0, 3.0) / 3.0
    diff2_norm = np.clip(Xb[:, 17] * 4.0, 0.0, 1.0)
    inv_d = Xb[:, 12]
    ppi_cos_pos = np.maximum(0.0, Xb[:, 20])
    pw_svd_pos = np.maximum(0.0, Xb[:, 31])
    pw_flag_cos = Xb[:, 52]

    return (
        0.15 * Bi[:, 0]       # pw_ic_cos
        + 0.13 * Bi[:, 2]     # pw_resnik
        + 0.10 * Bi[:, 3]     # pw_lin
        + 0.10 * Bi[:, 5]     # pw_ov_ic_pen
        + 0.08 * pw_svd_pos
        + 0.07 * pw_flag_cos
        + 0.07 * a1_norm
        + 0.07 * diff2_norm
        + 0.06 * cn_pmi_pos
        + 0.06 * rwr_br_norm
        + 0.06 * inv_d
        + 0.05 * ppi_cos_pos
    )


def fit_predict_v4(
    X_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_pairs: Sequence[Tuple[str, str]],
    X_te: np.ndarray,
    u_te: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    if cfg.get("kind") == "unsup_only":
        return u_te

    include_u = cfg.get("include_u", True)
    Xtr_f = np.column_stack([X_tr, u_tr]) if include_u else X_tr
    Xte_f = np.column_stack([X_te, u_te]) if include_u else X_te

    sc = StandardScaler()
    Z_tr = np.clip(sc.fit_transform(Xtr_f), -6.0, 6.0)
    Z_te = np.clip(sc.transform(Xte_f), -6.0, 6.0)

    # Hub-star debiasing + optional mild positive upweighting
    alpha = float(cfg.get("alpha", 0.35))
    pos_mult = float(cfg.get("pos_mult", 1.0))
    sw = compute_hub_weights(tr_pairs, y_tr, alpha)
    if pos_mult != 1.0:
        if sw is None:
            sw = np.ones(len(y_tr), dtype=np.float64)
        sw = np.where(y_tr == 1, sw * pos_mult, sw)

    n_tr, n_feat = Z_tr.shape

    if cfg.get("kind") == "single_svc":
        g_spec = cfg.get("gamma", "scale")
        gamma = (float(g_spec) / max(n_feat, 1)) if isinstance(g_spec, (int, float)) else g_spec
        svc = SVC(kernel="rbf", C=float(cfg.get("C_svc", 2.0)), gamma=gamma)
        svc.fit(Z_tr, y_tr, sample_weight=sw)
        return svc.decision_function(Z_te)

    # Smooth-logit ensemble: LR + SVC_RBF (+ optional SVC_smooth + optional shallow ET + optional shallow HGB)
    w_lr = float(cfg.get("w_lr", 0.30))
    w_svc = float(cfg.get("w_svc", 0.50))
    w_svc2 = float(cfg.get("w_svc2", 0.0))
    w_et = float(cfg.get("w_et", 0.20))
    w_hgb = float(cfg.get("w_hgb", 0.0))
    w_u = float(cfg.get("w_u", 0.08))
    blend = str(cfg.get("blend", "std_logit"))

    parts: List[Tuple[float, np.ndarray, np.ndarray]] = []

    if w_lr > 0:
        lr = LogisticRegression(C=float(cfg.get("C_lr", 0.06)), max_iter=800, random_state=42)
        lr.fit(Z_tr, y_tr, sample_weight=sw)
        if blend == "prob":
            parts.append((w_lr, lr.predict_proba(Z_tr)[:, 1], lr.predict_proba(Z_te)[:, 1]))
        else:
            parts.append((w_lr, lr.decision_function(Z_tr), lr.decision_function(Z_te)))

    if w_svc > 0:
        g_spec = cfg.get("gamma", "scale")
        gamma = (float(g_spec) / max(n_feat, 1)) if isinstance(g_spec, (int, float)) else g_spec
        svc = SVC(kernel="rbf", C=float(cfg.get("C_svc", 2.0)), gamma=gamma)
        svc.fit(Z_tr, y_tr, sample_weight=sw)
        d_tr = svc.decision_function(Z_tr)
        d_te = svc.decision_function(Z_te)
        if blend == "prob":
            d_tr = 1.0 / (1.0 + np.exp(-np.clip(d_tr, -10.0, 10.0)))
            d_te = 1.0 / (1.0 + np.exp(-np.clip(d_te, -10.0, 10.0)))
        parts.append((w_svc, d_tr, d_te))

    if w_svc2 > 0:
        gamma2 = float(cfg.get("gamma2", 0.5)) / max(n_feat, 1)
        svc2 = SVC(kernel="rbf", C=float(cfg.get("C_svc2", 3.0)), gamma=gamma2)
        svc2.fit(Z_tr, y_tr, sample_weight=sw)
        d_tr2 = svc2.decision_function(Z_tr)
        d_te2 = svc2.decision_function(Z_te)
        if blend == "prob":
            d_tr2 = 1.0 / (1.0 + np.exp(-np.clip(d_tr2, -10.0, 10.0)))
            d_te2 = 1.0 / (1.0 + np.exp(-np.clip(d_te2, -10.0, 10.0)))
        parts.append((w_svc2, d_tr2, d_te2))

    if w_et > 0:
        ml_et = min(int(cfg.get("et_min_leaf", 10)), max(1, n_tr // 4))
        et = ExtraTreesClassifier(
            n_estimators=int(cfg.get("n_et", 220)),
            max_depth=int(cfg.get("et_depth", 4)),
            min_samples_leaf=ml_et,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
        et.fit(Xtr_f, y_tr, sample_weight=sw)
        p_tr = et.predict_proba(Xtr_f)[:, 1]
        p_te = et.predict_proba(Xte_f)[:, 1]
        if blend == "prob":
            parts.append((w_et, p_tr, p_te))
        else:
            parts.append((w_et, _logit(p_tr), _logit(p_te)))

    if w_hgb > 0:
        ml_h = min(int(cfg.get("hgb_min_leaf", 15)), max(2, n_tr // 3))
        hgb = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.04, max_depth=2, max_leaf_nodes=4,
            min_samples_leaf=ml_h, l2_regularization=25.0, max_features=0.55, random_state=42,
        )
        hgb.fit(Xtr_f, y_tr, sample_weight=sw)
        p_tr = hgb.predict_proba(Xtr_f)[:, 1]
        p_te = hgb.predict_proba(Xte_f)[:, 1]
        if blend == "prob":
            parts.append((w_hgb, p_tr, p_te))
        else:
            parts.append((w_hgb, _logit(p_tr), _logit(p_te)))

    out_s = np.zeros(len(X_te), dtype=np.float64)
    for w, s_tr, s_te in parts:
        if blend == "std_logit":
            out_s += w * _inductive_std(s_tr, s_te)
        else:
            out_s += w * s_te

    if w_u > 0:
        if blend == "std_logit":
            out_s = (1.0 - w_u) * out_s + w_u * _inductive_std(u_tr, u_te)
        else:
            out_s = (1.0 - w_u) * out_s + w_u * u_te
    return out_s


def _worker(args: Tuple[str, str, dict, Tuple[int, ...]]) -> Tuple[str, Dict[str, float]]:
    name, fset, cfg, td_seeds = args
    u_ver = cfg.get("u_ver", "v2")
    res: Dict[str, float] = {}
    bench_specs = [
        ("pair_labels", "easy5x", False),
        ("hard_clin_pair_labels_10x", "clin10x", True),
        ("hard_clin_pair_labels_20x", "clin20x", True),
        ("hard_pool_pair_labels_10x", "pool10x", True),
    ]
    for dis in ("asthma", "atopic_dermatitis"):
        dtag = "ast" if dis == "asthma" else "ad"
        for bkey, bshort, do_td in bench_specs:
            pairs, y, blocks = _CACHE_V4[(dis, bkey)]
            X, u_def = assemble_features(blocks, fset)
            u = blocks["u_v2b"] if u_ver == "v2b" else u_def

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(pairs), dtype=float)
            for tr, te in skf.split(np.arange(len(pairs)), y):
                oof[te] = fit_predict_v4(X[tr], u[tr], y[tr], [pairs[i] for i in tr], X[te], u[te], cfg)
            res[f"{dtag}_{bshort}_st"] = float(average_precision_score(y, oof))

            if do_td:
                all_g = sorted({g for p in pairs for g in p})
                td_aps = []
                for s_off in td_seeds:
                    rng_td = np.random.default_rng(42 + s_off)
                    g_fold = {g: int(f) for g, f in zip(all_g, rng_td.integers(0, 5, size=len(all_g)))}
                    oof_td = np.full(len(pairs), np.nan, dtype=float)
                    for f in range(5):
                        te_idx = [i for i, (a, b) in enumerate(pairs) if min(g_fold[a], g_fold[b]) == f]
                        te_g = {g for i in te_idx for g in pairs[i]}
                        tr_idx = [i for i in range(len(pairs)) if pairs[i][0] not in te_g and pairs[i][1] not in te_g]
                        if te_idx and len(set(y[tr_idx])) >= 2:
                            oof_td[te_idx] = fit_predict_v4(
                                X[tr_idx], u[tr_idx], y[tr_idx], [pairs[i] for i in tr_idx], X[te_idx], u[te_idx], cfg
                            )
                    val = np.isfinite(oof_td)
                    if val.sum() > 20 and len(set(y[val])) >= 2:
                        ap_s = float(average_precision_score(y[val], oof_td[val]))
                        td_aps.append(ap_s)
                        if s_off == 17:
                            res[f"{dtag}_{bshort}_td1"] = ap_s
                res[f"{dtag}_{bshort}_td"] = float(np.mean(td_aps))

        res[f"{dtag}_comp"] = float(np.mean([
            res[f"{dtag}_clin10x_td"],
            res[f"{dtag}_clin20x_td"],
            res[f"{dtag}_pool10x_td"],
            res[f"{dtag}_clin10x_st"],
            res[f"{dtag}_pool10x_st"],
        ]))
        res[f"{dtag}_td_mean"] = float(np.mean([
            res[f"{dtag}_clin10x_td"],
            res[f"{dtag}_clin20x_td"],
            res[f"{dtag}_pool10x_td"],
        ]))

    # Cross-disease pair transfer sanity check (Asthma <-> AD on non-overlapping hard_clin10x pairs)
    x_aps = []
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        p_s, y_s, b_s = _CACHE_V4[(src, "hard_clin_pair_labels_10x")]
        p_t, y_t, b_t = _CACHE_V4[(tgt, "hard_clin_pair_labels_10x")]
        X_s, u_s = assemble_features(b_s, fset)
        X_t, u_t = assemble_features(b_t, fset)
        if u_ver == "v2b":
            u_s, u_t = b_s["u_v2b"], b_t["u_v2b"]
        s_set = set(p_s)
        keep_t = [i for i, p in enumerate(p_t) if p not in s_set]
        preds = fit_predict_v4(X_s, u_s, y_s, p_s, X_t[keep_t], u_t[keep_t], cfg)
        x_aps.append(float(average_precision_score(y_t[keep_t], preds)))
    res["xdis"] = float(np.mean(x_aps))

    for k in ("easy5x_st", "clin10x_st", "clin10x_td", "clin20x_td", "pool10x_st", "pool10x_td", "comp", "td_mean"):
        res[f"mean_{k}"] = 0.5 * (res[f"ast_{k}"] + res[f"ad_{k}"])
    return name, res


def fmt(name: str, r: Dict[str, float]) -> str:
    return (
        f"{name:32s} | comp={r['mean_comp']:.4f}(A:{r['ast_comp']:.4f} AD:{r['ad_comp']:.4f}) | "
        f"td={r['mean_td_mean']:.4f}(A:{r['ast_td_mean']:.4f} AD:{r['ad_td_mean']:.4f}) | "
        f"c20td={r['mean_clin20x_td']:.4f}(AD:{r['ad_clin20x_td']:.4f}) c10td={r['mean_clin10x_td']:.4f} "
        f"p10td={r['mean_pool10x_td']:.4f} | c10st={r['mean_clin10x_st']:.4f} xdis={r['xdis']:.4f}"
    )


def run_batch(tasks: List[Tuple[str, str, dict, Tuple[int, ...]]], n_workers: int) -> Dict[str, Dict[str, float]]:
    out = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, r in ex.map(_worker, tasks):
            out[name] = r
            print("  " + fmt(name, r), flush=True)
    return out


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    bench = build_benchmark_data(seed=42)
    extra = build_extra_cache()

    t_f0 = time.time()
    for dis in ("asthma", "atopic_dermatitis"):
        for bkey in ("pair_labels", "hard_clin_pair_labels_10x", "hard_clin_pair_labels_20x", "hard_pool_pair_labels_10x"):
            plbl = bench["diseases"][dis][bkey]
            pairs = sorted(plbl.keys())
            y = np.array([plbl[p] for p in pairs], dtype=int)
            blocks = extract_pair_blocks(dis, pairs, extra)
            blocks["u_v2b"] = make_unsup_v2b(blocks)
            _CACHE_V4[(dis, bkey)] = (pairs, y, blocks)
    print(f"Pre-extracted blocks in {time.time() - t_f0:.2f}s (workers={n_workers}).\n", flush=True)

    td3 = (17, 37, 57)
    td5 = (17, 37, 57, 77, 97)
    all_res: Dict[str, Dict[str, float]] = {}
    reg: Dict[str, Tuple[str, dict]] = {}

    # === PART A: Feature set + unsup prior comparison under smooth SVC+LR ===
    print("=== PART A: FEATURE SET & UNSUP PRIOR ABLATION (SVC C=2 + LR C=0.06, std_logit) ===", flush=True)
    base_sm = {"w_lr": 0.35, "w_svc": 0.55, "w_et": 0.10, "w_hgb": 0.0, "w_u": 0.08, "C_lr": 0.06, "C_svc": 2.0, "alpha": 0.35}
    tasks_a = [
        ("A_unsup_v2", "F4_all_new", {"kind": "unsup_only", "u_ver": "v2"}, td3),
        ("A_unsup_v2b", "F4_all_new", {"kind": "unsup_only", "u_ver": "v2b"}, td3),
        ("A_F0_base", "F0_base", dict(base_sm, u_ver="v2"), td3),
        ("A_F4_all_new_u2", "F4_all_new", dict(base_sm, u_ver="v2"), td3),
        ("A_F4_all_new_u2b", "F4_all_new", dict(base_sm, u_ver="v2b"), td3),
        ("A_F5_compact_nolit", "F5_compact_nolit_marg", dict(base_sm, u_ver="v2b"), td3),
        ("A_F6_floor_only", "F6_floor_only_marg", dict(base_sm, u_ver="v2b"), td3),
        ("A_F7_zero_marg", "F7_zero_marg", dict(base_sm, u_ver="v2b"), td3),
        ("A_F8_no_lit_marg", "F8_no_lit_marg", dict(base_sm, u_ver="v2b"), td3),
    ]
    for nm, fs, c, _ in tasks_a:
        reg[nm] = (fs, c)
    res_a = run_batch(tasks_a, n_workers)
    all_res.update(res_a)

    # Select top 2 feature sets by comp (excluding unsup_only)
    fs_cands = [k for k in res_a if not k.startswith("A_unsup") and k != "A_F0_base"]
    best_a = max(fs_cands, key=lambda k: res_a[k]["mean_comp"])
    best_fs, best_u = reg[best_a][0], reg[best_a][1].get("u_ver", "v2b")
    # Also track best compact/zero-marg feature set
    compact_cands = ["A_F5_compact_nolit", "A_F6_floor_only", "A_F7_zero_marg", "A_F8_no_lit_marg"]
    best_compact_k = max(compact_cands, key=lambda k: res_a[k]["mean_comp"])
    best_compact_fs = reg[best_compact_k][0]
    print(f"\n>>> Part A winner: {best_a} (fs={best_fs}, u={best_u}, comp={res_a[best_a]['mean_comp']:.4f}); best pruned-marg: {best_compact_k} ({res_a[best_compact_k]['mean_comp']:.4f})\n", flush=True)

    # === PART B: SVC_RBF C / gamma / pos_mult / alpha sweep ===
    print(f"=== PART B: SVC_RBF + HUB-DEBIASING SWEEP (on {best_fs}) ===", flush=True)
    tasks_b = []
    for C_s in (1.5, 2.0, 3.0, 4.0, 6.0):
        c = {"kind": "single_svc", "C_svc": C_s, "gamma": "scale", "alpha": 0.35, "u_ver": best_u}
        nm = f"B_svc_C{C_s:.1f}_gScale"
        tasks_b.append((nm, best_fs, c, td3))
        reg[nm] = (best_fs, c)
    for C_s in (2.0, 3.0, 4.0):
        c = {"kind": "single_svc", "C_svc": C_s, "gamma": 0.5, "alpha": 0.35, "u_ver": best_u}
        nm = f"B_svc_C{C_s:.1f}_g05"
        tasks_b.append((nm, best_fs, c, td3))
        reg[nm] = (best_fs, c)
    for pm in (1.5, 2.5, 4.0):
        c = {"kind": "single_svc", "C_svc": 2.0, "gamma": "scale", "alpha": 0.35, "pos_mult": pm, "u_ver": best_u}
        nm = f"B_svc_C2.0_pm{pm:.1f}"
        tasks_b.append((nm, best_fs, c, td3))
        reg[nm] = (best_fs, c)
    for a_v in (0.0, 0.20, 0.35, 0.50):
        c = {"kind": "single_svc", "C_svc": 3.0, "gamma": "scale", "alpha": a_v, "u_ver": best_u}
        nm = f"B_svc_C3.0_a{int(a_v*100):02d}"
        tasks_b.append((nm, best_fs, c, td3))
        reg[nm] = (best_fs, c)
    res_b = run_batch(tasks_b, n_workers)
    all_res.update(res_b)

    # === PART C: Smooth-Logit Ensemble Architecture Sweep ===
    print(f"\n=== PART C: ENSEMBLE ARCHITECTURE SWEEP (on {best_fs} & {best_compact_fs}) ===", flush=True)
    ens_specs = [
        ("C01_lr35_svc65_u00", {"w_lr": 0.35, "w_svc": 0.65, "w_et": 0.00, "w_u": 0.00, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C02_lr35_svc65_u05", {"w_lr": 0.35, "w_svc": 0.65, "w_et": 0.00, "w_u": 0.05, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C03_lr35_svc65_u10", {"w_lr": 0.35, "w_svc": 0.65, "w_et": 0.00, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C04_lr35_svc65_u15", {"w_lr": 0.35, "w_svc": 0.65, "w_et": 0.00, "w_u": 0.15, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C05_lr30_svc55_et15_u05", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.05, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C06_lr30_svc55_et15_u10", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C07_lr25_svc60_et15_u10", {"w_lr": 0.25, "w_svc": 0.60, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 3.0, "alpha": 0.35}),
        ("C08_lr25_svc40_s2_25_et10_u10", {"w_lr": 0.25, "w_svc": 0.40, "w_svc2": 0.25, "w_et": 0.10, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "C_svc2": 3.0, "gamma2": 0.5, "alpha": 0.35}),
        ("C09_lr30_svc40_s2_30_u10", {"w_lr": 0.30, "w_svc": 0.40, "w_svc2": 0.30, "w_et": 0.00, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "C_svc2": 3.0, "gamma2": 0.5, "alpha": 0.35}),
        ("C10_lr30_svc40_s2_30_u15", {"w_lr": 0.30, "w_svc": 0.40, "w_svc2": 0.30, "w_et": 0.00, "w_u": 0.15, "C_lr": 0.06, "C_svc": 2.5, "C_svc2": 3.0, "gamma2": 0.5, "alpha": 0.35}),
        ("C11_lr25_svc45_et15_hgb15_u10", {"w_lr": 0.25, "w_svc": 0.45, "w_et": 0.15, "w_hgb": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C12_lr30_svc55_et15_u10_a50", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.50}),
        ("C13_lr30_svc55_et15_u10_a00", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.00}),
        ("C14_lr30_svc55_et15_u10_pm15", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35, "pos_mult": 1.5}),
        ("C15_lr30_svc55_et15_rawlogit", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35, "blend": "raw_logit"}),
        ("C16_lr30_svc55_et15_prob", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35, "blend": "prob"}),
        ("C17_lr30_svc55_et15_nou", {"w_lr": 0.30, "w_svc": 0.55, "w_et": 0.15, "w_u": 0.10, "include_u": False, "C_lr": 0.06, "C_svc": 2.5, "alpha": 0.35}),
        ("C18_lr25_svc40_s2_25_et10_C4", {"w_lr": 0.25, "w_svc": 0.40, "w_svc2": 0.25, "w_et": 0.10, "w_u": 0.10, "C_lr": 0.08, "C_svc": 3.5, "C_svc2": 4.0, "gamma2": 0.5, "alpha": 0.35}),
    ]
    tasks_c = []
    fset_pair = [best_fs] + ([best_compact_fs] if best_compact_fs != best_fs else [])
    for fs in fset_pair:
        ftag = "full" if fs == best_fs else "prun"
        for en, ep in ens_specs:
            cfg = dict(ep, u_ver=best_u)
            key = f"C_{ftag}_{en}"
            tasks_c.append((key, fs, cfg, td3))
            reg[key] = (fs, cfg)
    res_c = run_batch(tasks_c, n_workers)
    all_res.update(res_c)

    # === PART D: Full 5-seed TD verification of Top 8 Finalists ===
    print("\n=== PART D: FULL 5-SEED TD VERIFICATION OF TOP 8 FINALISTS ===", flush=True)
    ranked_comp = sorted(all_res.items(), key=lambda kv: kv[1]["mean_comp"], reverse=True)
    ranked_td = sorted(all_res.items(), key=lambda kv: kv[1]["mean_td_mean"], reverse=True)
    finalists = []
    for k, _ in ranked_comp[:5] + ranked_td[:4]:
        if k not in finalists and not k.startswith("A_unsup"):
            finalists.append(k)
    tasks_d = [(f"FIN5_{k}", reg[k][0], dict(reg[k][1], n_et=260), td5) for k in finalists]
    res_d = run_batch(tasks_d, n_workers)
    all_res.update(res_d)

    out_path = WS / "results" / "synergy_ablation_v4.json"
    out_path.write_text(json.dumps({"results": all_res, "finalists": finalists}, indent=2))
    print(f"\n[Done] Saved v4 focused ablation to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
