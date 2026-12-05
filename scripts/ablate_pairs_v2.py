"""Fast pair v2 refinement: test compact_v2 (with min(u_lit)), compact_nolit, minimal_marg,
and LR-weighted probability-space ensembles on easy, hard-matched, TD, and cross-disease pairs."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_pairs import extract_pair_features_v2, precompute_extra_pair_structures
from src.local_eval import build_benchmark_data


def fit_predict(X_tr, u_tr, y_tr, X_te, u_te, cfg: dict) -> np.ndarray:
    Xtr = np.column_stack([X_tr, u_tr])
    Xte = np.column_stack([X_te, u_te])
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    Xt_te = np.clip(sc.transform(Xte), -6.0, 6.0)

    lr = LogisticRegression(C=cfg["C"], max_iter=800, random_state=42).fit(Xt_tr, y_tr)
    p_lr = lr.predict_proba(Xt_te)[:, 1]
    et = ExtraTreesClassifier(
        n_estimators=220, max_depth=5, min_samples_leaf=6, max_features="sqrt", random_state=42, n_jobs=1
    ).fit(Xtr, y_tr)
    p_et = et.predict_proba(Xte)[:, 1]
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=6, max_features="sqrt", random_state=42, n_jobs=1
    ).fit(Xtr, y_tr)
    p_rf = rf.predict_proba(Xte)[:, 1]
    hgb = HistGradientBoostingClassifier(
        max_iter=85, learning_rate=0.04, max_depth=3, max_leaf_nodes=6,
        min_samples_leaf=10, l2_regularization=12.0, max_features=0.55, random_state=42,
    ).fit(Xtr, y_tr)
    p_hgb = hgb.predict_proba(Xte)[:, 1]

    w_lr, w_et, w_rf, w_hgb = cfg["weights"]
    if cfg.get("space", "prob") == "prob":
        p = w_lr * p_lr + w_et * p_et + w_rf * p_rf + w_hgb * p_hgb
    else:
        p = np.exp(
            w_lr * np.log(np.clip(p_lr, 1e-4, 1.0))
            + w_et * np.log(np.clip(p_et, 1e-4, 1.0))
            + w_rf * np.log(np.clip(p_rf, 1e-4, 1.0))
            + w_hgb * np.log(np.clip(p_hgb, 1e-4, 1.0))
        )
    wu = cfg.get("w_u", 0.0)
    return (1.0 - wu) * p + wu * u_te if wu > 0 else p


def eval_cfg(feat_cache: dict, cfg: dict):
    out = {}
    for key, short in [
        ("pair_labels", "easy5x"),
        ("hard_clin_pair_labels_5x", "clin5x"),
        ("hard_clin_pair_labels_10x", "clin10x"),
        ("hard_pool_pair_labels_10x", "pool10x"),
    ]:
        cvs, tds = [], []
        for dis in ("asthma", "atopic_dermatitis"):
            pairs, y, X, u = feat_cache[(dis, key)]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(pairs), dtype=float)
            for tr, te in skf.split(np.arange(len(pairs)), y):
                oof[te] = fit_predict(X[tr], u[tr], y[tr], X[te], u[te], cfg)
            cvs.append(float(average_precision_score(y, oof)))

            all_g = sorted({g for p in pairs for g in p})
            rng_td = np.random.default_rng(42 + 17)
            g_fold = {g: int(f) for g, f in zip(all_g, rng_td.integers(0, 5, size=len(all_g)))}
            oof_td = np.full(len(pairs), np.nan, dtype=float)
            for f in range(5):
                te_idx = [i for i, (a, b) in enumerate(pairs) if min(g_fold[a], g_fold[b]) == f]
                te_g = {g for i in te_idx for g in pairs[i]}
                tr_idx = [i for i in range(len(pairs)) if pairs[i][0] not in te_g and pairs[i][1] not in te_g]
                if te_idx and len(set(y[tr_idx])) >= 2:
                    oof_td[te_idx] = fit_predict(X[tr_idx], u[tr_idx], y[tr_idx], X[te_idx], u[te_idx], cfg)
            val = np.isfinite(oof_td)
            tds.append(float(average_precision_score(y[val], oof_td[val])))
        out[f"{short}_cv"] = float(np.mean(cvs))
        out[f"{short}_td"] = float(np.mean(tds))

    x_aps = []
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        p_s, y_s, X_s, u_s = feat_cache[(src, "hard_clin_pair_labels_10x")]
        p_t, y_t, X_t, u_t = feat_cache[(tgt, "hard_clin_pair_labels_10x")]
        s_set = set(p_s)
        keep_t = [i for i, p in enumerate(p_t) if p not in s_set]
        preds = fit_predict(X_s, u_s, y_s, X_t[keep_t], u_t[keep_t], cfg)
        x_aps.append(float(average_precision_score(y_t[keep_t], preds)))
    out["xdis"] = float(np.mean(x_aps))
    return out


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    extra = precompute_extra_pair_structures()

    configs = [
        ("prob_C05_40_25_20_15_u00", {"C": 0.05, "weights": (0.40, 0.25, 0.20, 0.15), "space": "prob", "w_u": 0.0}),
        ("prob_C05_40_25_20_15_u08", {"C": 0.05, "weights": (0.40, 0.25, 0.20, 0.15), "space": "prob", "w_u": 0.08}),
        ("prob_C08_35_25_20_20_u00", {"C": 0.08, "weights": (0.35, 0.25, 0.20, 0.20), "space": "prob", "w_u": 0.0}),
        ("prob_C08_40_25_20_15_u08", {"C": 0.08, "weights": (0.40, 0.25, 0.20, 0.15), "space": "prob", "w_u": 0.08}),
        ("prob_C03_45_25_15_15_u05", {"C": 0.03, "weights": (0.45, 0.25, 0.15, 0.15), "space": "prob", "w_u": 0.05}),
        ("geom_C05_40_25_20_15_u00", {"C": 0.05, "weights": (0.40, 0.25, 0.20, 0.15), "space": "geom", "w_u": 0.0}),
        ("geom_C08_35_25_20_20_u05", {"C": 0.08, "weights": (0.35, 0.25, 0.20, 0.20), "space": "geom", "w_u": 0.05}),
    ]

    for variant in ("compact_v2", "compact_nolit", "minimal_marg"):
        feat_cache = {}
        for dis in ("asthma", "atopic_dermatitis"):
            for key in ("pair_labels", "hard_clin_pair_labels_5x", "hard_clin_pair_labels_10x", "hard_pool_pair_labels_10x"):
                plbl = bench["diseases"][dis][key]
                pairs = sorted(plbl.keys())
                y = np.array([plbl[p] for p in pairs], dtype=int)
                X, u = extract_pair_features_v2(dis, pairs, extra, variant=variant)
                feat_cache[(dis, key)] = (pairs, y, X, u)
        nf = feat_cache[("asthma", "pair_labels")][2].shape[1]
        print(f"\n=== {variant} (n_features={nf}) ===", flush=True)
        for cname, cfg in configs:
            r = eval_cfg(feat_cache, cfg)
            print(
                f"  {cname:26s} | easy5x=({r['easy5x_cv']:.4f}/{r['easy5x_td']:.4f}) | "
                f"clin5x=({r['clin5x_cv']:.4f}/{r['clin5x_td']:.4f}) | "
                f"clin10x=({r['clin10x_cv']:.4f}/{r['clin10x_td']:.4f}) | "
                f"pool10x=({r['pool10x_cv']:.4f}/{r['pool10x_td']:.4f}) | xdis={r['xdis']:.4f}",
                flush=True,
            )

    print(f"\n[Done] Pair v2 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
