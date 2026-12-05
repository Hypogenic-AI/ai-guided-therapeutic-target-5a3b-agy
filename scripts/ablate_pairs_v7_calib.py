"""60-second check verifying prevalence-invariant class-balanced logit standardization vs pooled std."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_pairs_v3 import _inductive_std, _logit, assemble_features, build_extra_cache, compute_hub_weights, extract_pair_blocks
from scripts.ablate_pairs_v4_focused import fmt
from src.local_eval import build_benchmark_data

_CACHE_V7: Dict[Tuple[str, str], Tuple[List[Tuple[str, str]], np.ndarray, Dict[str, np.ndarray]]] = {}


def _calib_std(tr_raw: np.ndarray, y_tr: np.ndarray, te_raw: np.ndarray, mode: str, bound: str = "none") -> np.ndarray:
    if mode == "pooled":
        z = _inductive_std(tr_raw, te_raw)
    elif mode == "class_mid":
        neg = tr_raw[y_tr == 0]
        pos = tr_raw[y_tr == 1]
        mu0 = float(np.mean(neg))
        mu1 = float(np.mean(pos))
        sd0 = float(np.std(neg))
        sep = max(0.5 * abs(mu1 - mu0), sd0, 1e-6)
        z = (te_raw - 0.5 * (mu0 + mu1)) / sep
    elif mode == "neg_bg":
        neg = tr_raw[y_tr == 0]
        mu0 = float(np.mean(neg))
        sd0 = float(np.std(neg))
        z = (te_raw - mu0) / max(sd0, 1e-6)
    elif mode == "raw":
        z = te_raw
    else:
        raise ValueError(mode)
    if bound == "tanh3":
        return 3.0 * np.tanh(z / 3.0)
    if bound == "clip3":
        return np.clip(z, -3.0, 3.0)
    return z


def fit_predict_v7(
    X_tr: np.ndarray, u_tr: np.ndarray, y_tr: np.ndarray, tr_pairs: Sequence[Tuple[str, str]],
    X_te: np.ndarray, u_te: np.ndarray, cfg: dict,
) -> np.ndarray:
    Xtr_f = np.column_stack([X_tr, u_tr])
    Xte_f = np.column_stack([X_te, u_te])
    sc = StandardScaler()
    Z_tr = np.clip(sc.fit_transform(Xtr_f), -6.0, 6.0)
    Z_te = np.clip(sc.transform(Xte_f), -6.0, 6.0)

    sw = compute_hub_weights(tr_pairs, y_tr, float(cfg.get("alpha", 0.35)))
    n_tr, n_feat = Z_tr.shape
    mode = cfg["calib"]
    b_lr = cfg.get("b_lr", "none")

    out_s = np.zeros(len(X_te), dtype=np.float64)

    w_s1 = float(cfg.get("w_s1", 0.50))
    if w_s1 > 0:
        g1 = float(cfg.get("g1", 0.50)) / max(n_feat, 1)
        s1 = SVC(kernel="rbf", C=float(cfg.get("C1", 2.0)), gamma=g1).fit(Z_tr, y_tr, sample_weight=sw)
        out_s += w_s1 * _calib_std(s1.decision_function(Z_tr), y_tr, s1.decision_function(Z_te), mode)

    w_s2 = float(cfg.get("w_s2", 0.25))
    if w_s2 > 0:
        g2 = float(cfg.get("g2", 0.35)) / max(n_feat, 1)
        s2 = SVC(kernel="rbf", C=float(cfg.get("C2", 2.0)), gamma=g2).fit(Z_tr, y_tr, sample_weight=sw)
        out_s += w_s2 * _calib_std(s2.decision_function(Z_tr), y_tr, s2.decision_function(Z_te), mode)

    w_lr = float(cfg.get("w_lr", 0.15))
    if w_lr > 0:
        lr = LogisticRegression(C=float(cfg.get("C_lr", 0.05)), max_iter=800, random_state=42).fit(Z_tr, y_tr, sample_weight=sw)
        out_s += w_lr * _calib_std(lr.decision_function(Z_tr), y_tr, lr.decision_function(Z_te), mode, bound=b_lr)

    w_et = float(cfg.get("w_et", 0.10))
    if w_et > 0:
        ml = min(int(cfg.get("et_leaf", 10)), max(1, n_tr // 4))
        et = ExtraTreesClassifier(
            n_estimators=240, max_depth=int(cfg.get("et_depth", 4)), min_samples_leaf=ml,
            max_features="sqrt", random_state=42, n_jobs=1,
        ).fit(Xtr_f, y_tr, sample_weight=sw)
        out_s += w_et * _calib_std(_logit(et.predict_proba(Xtr_f)[:, 1]), y_tr, _logit(et.predict_proba(Xte_f)[:, 1]), mode)

    w_u = float(cfg.get("w_u", 0.05))
    if w_u > 0:
        out_s = (1.0 - w_u) * out_s + w_u * _calib_std(u_tr, y_tr, u_te, mode)
    return out_s


def _worker(args: Tuple[str, dict]) -> Tuple[str, Dict[str, float]]:
    name, cfg = args
    td5 = (17, 37, 57, 77, 97)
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
            pairs, y, blocks = _CACHE_V7[(dis, bkey)]
            X, u = assemble_features(blocks, "F4_all_new")
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(pairs), dtype=float)
            for tr, te in skf.split(np.arange(len(pairs)), y):
                oof[te] = fit_predict_v7(X[tr], u[tr], y[tr], [pairs[i] for i in tr], X[te], u[te], cfg)
            res[f"{dtag}_{bshort}_st"] = float(average_precision_score(y, oof))

            if do_td:
                all_g = sorted({g for p in pairs for g in p})
                td_aps = []
                for s_off in td5:
                    rng_td = np.random.default_rng(42 + s_off)
                    g_fold = {g: int(f) for g, f in zip(all_g, rng_td.integers(0, 5, size=len(all_g)))}
                    oof_td = np.full(len(pairs), np.nan, dtype=float)
                    for f in range(5):
                        te_idx = [i for i, (a, b) in enumerate(pairs) if min(g_fold[a], g_fold[b]) == f]
                        te_g = {g for i in te_idx for g in pairs[i]}
                        tr_idx = [i for i in range(len(pairs)) if pairs[i][0] not in te_g and pairs[i][1] not in te_g]
                        if te_idx and len(set(y[tr_idx])) >= 2:
                            oof_td[te_idx] = fit_predict_v7(
                                X[tr_idx], u[tr_idx], y[tr_idx], [pairs[i] for i in tr_idx], X[te_idx], u[te_idx], cfg
                            )
                    val = np.isfinite(oof_td)
                    if val.sum() > 20 and len(set(y[val])) >= 2:
                        td_aps.append(float(average_precision_score(y[val], oof_td[val])))
                res[f"{dtag}_{bshort}_td"] = float(np.mean(td_aps))

        res[f"{dtag}_comp"] = float(np.mean([
            res[f"{dtag}_clin10x_td"], res[f"{dtag}_clin20x_td"], res[f"{dtag}_pool10x_td"],
            res[f"{dtag}_clin10x_st"], res[f"{dtag}_pool10x_st"],
        ]))
        res[f"{dtag}_td_mean"] = float(np.mean([
            res[f"{dtag}_clin10x_td"], res[f"{dtag}_clin20x_td"], res[f"{dtag}_pool10x_td"],
        ]))

    x_aps = []
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        p_s, y_s, b_s = _CACHE_V7[(src, "hard_clin_pair_labels_10x")]
        p_t, y_t, b_t = _CACHE_V7[(tgt, "hard_clin_pair_labels_10x")]
        X_s, u_s = assemble_features(b_s, "F4_all_new")
        X_t, u_t = assemble_features(b_t, "F4_all_new")
        s_set = set(p_s)
        keep_t = [i for i, p in enumerate(p_t) if p not in s_set]
        preds = fit_predict_v7(X_s, u_s, y_s, p_s, X_t[keep_t], u_t[keep_t], cfg)
        x_aps.append(float(average_precision_score(y_t[keep_t], preds)))
    res["xdis"] = float(np.mean(x_aps))

    for k in ("easy5x_st", "clin10x_st", "clin10x_td", "clin20x_td", "pool10x_st", "pool10x_td", "comp", "td_mean"):
        res[f"mean_{k}"] = 0.5 * (res[f"ast_{k}"] + res[f"ad_{k}"])
    return name, res


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    bench = build_benchmark_data(seed=42)
    extra = build_extra_cache()

    for dis in ("asthma", "atopic_dermatitis"):
        for bkey in ("pair_labels", "hard_clin_pair_labels_10x", "hard_clin_pair_labels_20x", "hard_pool_pair_labels_10x"):
            plbl = bench["diseases"][dis][bkey]
            pairs = sorted(plbl.keys())
            y = np.array([plbl[p] for p in pairs], dtype=int)
            _CACHE_V7[(dis, bkey)] = (pairs, y, extract_pair_blocks(dis, pairs, extra))

    base_ens = {"w_s1": 0.50, "w_s2": 0.30, "w_lr": 0.10, "w_et": 0.10, "w_u": 0.05, "alpha": 0.35}
    specs: List[Tuple[str, dict]] = [
        ("V7_pooled_ens", dict(base_ens, calib="pooled")),
        ("V7_classmid_ens_u05", dict(base_ens, calib="class_mid")),
        ("V7_classmid_ens_u08", dict(base_ens, calib="class_mid", w_u=0.08)),
        ("V7_classmid_ens_u05_a50", dict(base_ens, calib="class_mid", alpha=0.50)),
        ("V7_classmid_ens_u05_th", dict(base_ens, calib="class_mid", b_lr="tanh3")),
        ("V7_classmid_lr15_et10_u05", {"w_s1": 0.45, "w_s2": 0.30, "w_lr": 0.15, "w_et": 0.10, "w_u": 0.05, "alpha": 0.50, "calib": "class_mid", "b_lr": "tanh3"}),
        ("V7_classmid_s50_55_s35_45_u05", {"w_s1": 0.55, "w_s2": 0.45, "w_lr": 0.0, "w_et": 0.0, "w_u": 0.05, "alpha": 0.35, "calib": "class_mid"}),
        ("V7_negbg_ens_u05", dict(base_ens, calib="neg_bg")),
        ("V7_classmid_lr20_s50_50_s35_20_et10", {"w_s1": 0.50, "w_s2": 0.20, "w_lr": 0.20, "w_et": 0.10, "w_u": 0.05, "alpha": 0.50, "calib": "class_mid", "b_lr": "tanh3"}),
    ]
    print("=== V7 PREVALENCE-INVARIANT CLASS-MIDPOINT STANDARDIZATION CHECK (5-seed TD) ===", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for nm, r in ex.map(_worker, specs):
            results[nm] = r
            print("  " + fmt(nm, r), flush=True)

    out_path = WS / "results" / "synergy_ablation_v7.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[Done] Saved v7 check to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
