"""
Transfer v16: Focused refinement of the breakthrough De-Fingerprinted Adaptive-Leaf
Soft/Full-Balanced Multi-Family Transfer Ensemble (RF + ET + unweighted HGB + LR + EV-gate + bounded LL)
with prior-normalized probability / power-mean / multiplicative-PoE blending across ALL
4 training scopes (src_assoc, union, full_genome, sub10x) x 3 test universes (tgt_assoc, union, full_genome).

Runs strictly on DSI Slurm.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import special, stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

EV_NL = list(pri.TRANSFER_DISEASE_NOLIT_COLS)
LIT_LITE = list(pri.TRANSFER_DISEASE_LIT_LITE_COLS)
LIT_FULL = list(pri.TRANSFER_DISEASE_LIT_FULL_COLS)

TRACT_COARSE10 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "loc_plasma_membrane", "loc_multipass_mem",
]
INTER_NL = list(pri.TRANSFER_INTER_NOLIT_COLS)
INTER_LL = list(pri.TRANSFER_INTER_LIT_LITE_COLS)

BINARY_COLS = set(pri._TRANSFER_BINARY_COLS)
INVERT_COLS = {"guney_prox_z", "guney_dist_nearest", "gnomad_lof_oe"}


def build_v16_views() -> Dict[str, object]:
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
            set(EV_NL)
            | {"guney_dist_nearest", "hpa_allergic_enrichment_ratio"}
            | set(LIT_FULL)
            | set(TRACT_COARSE10)
            | set(INTER_NL)
            | set(INTER_LL)
        )
        - set(derived_names)
    )
    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}

    views: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in ("spz", "spz_d_tail")}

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
        sd = np.where(m.std(axis=0, keepdims=True) > 1e-8, m.std(axis=0, keepdims=True), 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)

        out_spz = np.zeros_like(m)
        out_spzdt = np.zeros_like(m)

        for j, cname in enumerate(cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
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
                out_spz[:, j] = mz[:, j]
                out_spzdt[:, j] = tv

        views["spz"][dis] = out_spz
        views["spz_d_tail"][dis] = out_spzdt

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v16_views()
    c2i: Dict[str, int] = store["c2i"]
    g2i: Dict[str, int] = store["g2i"]
    views = store["views"]

    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome = bench["all_genome_genes"]
    te_all = [g for g in all_genome if g not in overlap_pos]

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

    def summarize_4scopes(label: str, by_scope: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        s_src = by_scope["src_assoc"]
        s_uni = by_scope["union"]
        s_gen = by_scope["full_genome"]
        s_sub = by_scope["sub10x"]
        m9 = float(np.mean([
            by_scope[tr][f"mean_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("tgt_assoc", "union", "full_genome")
        ]))
        m6h = float(np.mean([
            by_scope[tr][f"mean_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        m6_a2ad = float(np.mean([
            by_scope[tr][f"a2ad_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        m6_ad2a = float(np.mean([
            by_scope[tr][f"ad2a_{te}_ap"]
            for tr in ("src_assoc", "union", "full_genome")
            for te in ("union", "full_genome")
        ]))
        print(
            f"{label:48s} | "
            f"m6h={m6h:.4f} ({m6_a2ad:.4f}/{m6_ad2a:.4f}) m9={m9:.4f} | "
            f"src(t={s_src['mean_tgt_assoc_ap']:.4f},u={s_src['mean_union_ap']:.4f}[{s_src['a2ad_union_ap']:.4f}/{s_src['ad2a_union_ap']:.4f}]) | "
            f"u2u={s_uni['mean_union_ap']:.4f} g2g={s_gen['mean_full_genome_ap']:.4f}[{s_gen['a2ad_full_genome_ap']:.4f}/{s_gen['ad2a_full_genome_ap']:.4f}] sub={s_sub['mean_union_ap']:.4f} | "
            f"fp=({s_src['a2ad_fp50']:.2f}/{s_src['ad2a_fp50']:.2f}|{s_gen['a2ad_fp50']:.2f}/{s_gen['ad2a_fp50']:.2f})",
            flush=True,
        )
        return {"label": label, "m6h": m6h, "m9": m9, "a2ad": m6_a2ad, "ad2a": m6_ad2a}

    expert_cache: Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, float]]]] = {}

    def run_and_cache(label: str, pred_fn: Callable):
        raw_preds: Dict[str, Dict[str, Tuple[np.ndarray, float]]] = {}
        by_scope: Dict[str, Dict[str, float]] = {}
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            pdir = {}
            sdir = {}
            for src, tgt, tag in [("asthma", "atopic_dermatitis", "a2ad"), ("atopic_dermatitis", "asthma", "ad2a")]:
                tg, y = train_sets[(src, tr_sc)]
                probs, pi_eff = pred_fn(src, tgt, tg, y, te_all)
                pdir[tag] = (probs, pi_eff)
                sdir[tag] = probs
            raw_preds[tr_sc] = pdir
            by_scope[tr_sc] = score_preds_dict(sdir)
        summarize_4scopes(label, by_scope)
        expert_cache[label] = raw_preds

    def make_sw(y: np.ndarray, alpha: float) -> Tuple[np.ndarray | None, float]:
        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        if alpha <= 0.0:
            return None, n_pos / float(len(y))
        ratio = n_neg / float(n_pos)
        w_pos = ratio ** alpha
        sw = np.where(y == 1, w_pos, 1.0).astype(np.float64)
        pi_eff = (n_pos * w_pos) / (n_pos * w_pos + n_neg)
        return sw, float(pi_eff)

    def adapt_leaf(y: np.ndarray, lo: int = 10, hi: int = 45, div: float = 1.5) -> int:
        n_pos = max(1, int(np.sum(y == 1)))
        ml = max(lo, min(hi, int(round(len(y) / max(n_pos * div, 1.0)))))
        return min(ml, max(1, len(y) // 4))

    def fit_rf(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, alpha=0.75, n_est=320, seed=42):
        sw, pi_eff = make_sw(y, alpha)
        ml_eff = adapt_leaf(y, lo=10, hi=45, div=1.5)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = RandomForestClassifier(
            n_estimators=n_est, max_depth=d, min_samples_leaf=ml_eff,
            max_features="sqrt", random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_et(s, t, tg, y, eg, cols, vn="spz_d_tail", d=8, alpha=0.5, n_est=320, seed=42):
        sw, pi_eff = make_sw(y, alpha)
        ml_eff = adapt_leaf(y, lo=10, hi=45, div=1.5)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = ExtraTreesClassifier(
            n_estimators=n_est, max_depth=d, min_samples_leaf=ml_eff,
            max_features="sqrt", random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz_d_tail", d=3, lv=8, l2=25.0, alpha=0.0, seed=42):
        sw, pi_eff = make_sw(y, alpha)
        ml_eff = adapt_leaf(y, lo=20, hi=65, div=1.0)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml_eff, l2_regularization=l2, max_features=0.55,
            early_stopping=False, random_state=seed,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_lr(s, t, tg, y, eg, cols, vn="spz_d_tail", C=0.05):
        pi_eff = float(np.mean(y == 1))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = LogisticRegression(C=C, max_iter=800, random_state=42)
        clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    NL_C10 = EV_NL + TRACT_COARSE10 + INTER_NL
    NL_C10_HPA = EV_NL + ["hpa_allergic_enrichment_ratio"] + TRACT_COARSE10 + INTER_NL
    NL_C10_G = EV_NL + ["guney_dist_nearest"] + TRACT_COARSE10 + INTER_NL
    LL_C10 = NL_C10 + LIT_LITE + INTER_LL
    INTER_ONLY = INTER_NL + TRACT_COARSE10

    print("=" * 135)
    print("PHASE 1: HIGH-LEVERAGE RF / ET / HGB / EV / LR EXPERTS ON DE-FINGERPRINTED NL_C10 & LL_C10")
    print("=" * 135)

    # RF on NL_C10 across depth & balancing & view
    for d in (6, 7, 8):
        for a in (0.5, 0.75, 1.0):
            run_and_cache(f"RF|NL_C10|spz_dt|d{d}|a{a}", lambda s, t, tg, y, eg, dd=d, aa=a: fit_rf(s, t, tg, y, eg, NL_C10, "spz_d_tail", dd, aa, 320, 42))
    run_and_cache("RF|NL_C10|spz|d6|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz", 6, 0.75, 320, 137))
    run_and_cache("RF|NL_C10|spz|d7|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz", 7, 0.75, 320, 137))
    run_and_cache("RF|NL_C10|spz|d8|a1.0", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz", 8, 1.0, 320, 137))
    run_and_cache("RF|NL_C10_HPA|spz_dt|d7|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10_HPA, "spz_d_tail", 7, 0.75, 320, 42))
    run_and_cache("RF|NL_C10_G|spz_dt|d7|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10_G, "spz_d_tail", 7, 0.75, 320, 42))

    # ET on NL_C10 across depth & balancing & view
    for d in (6, 8, 9):
        for a in (0.5, 0.75):
            run_and_cache(f"ET|NL_C10|spz_dt|d{d}|a{a}", lambda s, t, tg, y, eg, dd=d, aa=a: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", dd, aa, 320, 42))
    run_and_cache("ET|NL_C10|spz_dt|d8|a1.0", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 8, 1.0, 320, 42))
    run_and_cache("ET|NL_C10|spz|d7|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz", 7, 0.5, 320, 137))
    run_and_cache("ET|NL_C10|spz|d8|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz", 8, 0.5, 320, 137))
    run_and_cache("ET|NL_C10|spz|d8|a0.75", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz", 8, 0.75, 320, 137))
    run_and_cache("ET|NL_C10_HPA|spz_dt|d8|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_HPA, "spz_d_tail", 8, 0.5, 320, 42))

    # Unweighted HGB on NL_C10 & LL_C10
    run_and_cache("HGB|NL_C10|spz_dt|l2=25|a0.0", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, 25.0, 0.0, 42))
    run_and_cache("HGB|NL_C10|spz|l2=25|a0.0", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz", 3, 8, 25.0, 0.0, 137))
    run_and_cache("HGB|LL_C10|spz_dt|l2=25|a0.0", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, LL_C10, "spz_d_tail", 3, 8, 25.0, 0.0, 42))

    # RF & ET on LL_C10 (Literature-Lite)
    run_and_cache("RF|LL_C10|spz_dt|d6|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, LL_C10, "spz_d_tail", 6, 0.75, 320, 2024))
    run_and_cache("RF|LL_C10|spz_dt|d7|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, LL_C10, "spz_d_tail", 7, 0.75, 320, 2024))
    run_and_cache("RF|LL_C10|spz_dt|d7|a1.0", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, LL_C10, "spz_d_tail", 7, 1.0, 320, 2024))
    run_and_cache("RF|LL_C10|spz|d7|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, LL_C10, "spz", 7, 0.75, 320, 99))
    run_and_cache("ET|LL_C10|spz_dt|d8|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_d_tail", 8, 0.5, 320, 2024))
    run_and_cache("ET|LL_C10|spz_dt|d8|a0.75", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_d_tail", 8, 0.75, 320, 2024))
    run_and_cache("ET|LL_C10|spz|d8|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz", 8, 0.5, 320, 99))

    # Pure disease-evidence (zero-static) experts & smooth LR
    run_and_cache("RF|EV_NL|spz_dt|d6|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, EV_NL, "spz_d_tail", 6, 0.75, 320, 7))
    run_and_cache("ET|EV_NL|spz_dt|d7|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL, "spz_d_tail", 7, 0.5, 320, 7))
    run_and_cache("HGB|EV_NL|spz_dt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, EV_NL, "spz_d_tail", 3, 8, 20.0, 0.5, 7))
    run_and_cache("RF|EV_LL|spz_dt|d6|a0.75", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, EV_NL + LIT_LITE, "spz_d_tail", 6, 0.75, 320, 77))
    run_and_cache("LR|INTER_ONLY|spz_dt|C=0.05", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, INTER_ONLY, "spz_d_tail", 0.05))
    run_and_cache("LR|NL_C10|spz_dt|C=0.03", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "spz_d_tail", 0.03))

    # --- PHASE 2: ENSEMBLE ARCHITECTURE SWEEP ---
    print("\n" + "=" * 135)
    print("PHASE 2: MULTI-FAMILY ENSEMBLE BLENDS (prob_lr, sqrt_lr, logp, multiplicative EV-gate, bounded LL)")
    print("=" * 135)

    def eval_blend(
        name: str,
        weights: List[Tuple[str, float]],
        mode: str = "prob_lr",
        ev_gate: Tuple[str, float] | None = None,
    ) -> Dict[str, float]:
        by_scope: Dict[str, Dict[str, float]] = {}
        wsum = sum(w for _, w in weights)
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            sdir = {}
            for tag in ("a2ad", "ad2a"):
                acc = np.zeros(len(te_all), dtype=np.float64)
                for ename, w in weights:
                    p, pi_eff = expert_cache[ename][tr_sc][tag]
                    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                    lr_val = pc / max(pi_eff, 1e-4)
                    if mode == "prob_lr":
                        acc += (w / wsum) * lr_val
                    elif mode == "sqrt_lr":
                        acc += (w / wsum) * np.sqrt(lr_val)
                    elif mode == "log_lr":
                        acc += (w / wsum) * np.log(lr_val)
                    elif mode == "raw_prob":
                        acc += (w / wsum) * pc
                    else:
                        raise ValueError(mode)
                score = np.exp(acc) if mode == "log_lr" else (acc ** 2 if mode == "sqrt_lr" else acc)
                if ev_gate is not None:
                    ev_name, beta = ev_gate
                    pev, piev = expert_cache[ev_name][tr_sc][tag]
                    score = score * ((np.clip(pev, 1e-4, 1.0) / max(piev, 1e-4)) ** beta)
                sdir[tag] = score
            by_scope[tr_sc] = score_preds_dict(sdir)
        return summarize_4scopes(name, by_scope)

    # Strong RF+ET NL_C10 backbone
    nl_backbone = [
        ("RF|NL_C10|spz_dt|d7|a0.75", 0.25),
        ("RF|NL_C10|spz_dt|d6|a1.0", 0.20),
        ("RF|NL_C10|spz|d7|a0.75", 0.15),
        ("ET|NL_C10|spz_dt|d8|a0.5", 0.20),
        ("ET|NL_C10|spz|d8|a0.5", 0.20),
    ]
    print("\n--- 2A. Strong NL_C10 Backbone (RF + ET) across blend modes ---")
    for bm in ("prob_lr", "sqrt_lr", "log_lr", "raw_prob"):
        eval_blend(f"NL_Backbone|{bm}", nl_backbone, mode=bm)

    print("\n--- 2B. Adding unweighted HGB and smooth LR to NL_Backbone ---")
    for bm in ("prob_lr", "sqrt_lr", "log_lr"):
        eval_blend(
            f"NL_Backbone+HGB10|{bm}",
            [(k, w * 0.90) for k, w in nl_backbone] + [("HGB|NL_C10|spz_dt|l2=25|a0.0", 0.10)],
            mode=bm,
        )
        eval_blend(
            f"NL_Backbone+LR08|{bm}",
            [(k, w * 0.92) for k, w in nl_backbone] + [("LR|INTER_ONLY|spz_dt|C=0.05", 0.08)],
            mode=bm,
        )
        eval_blend(
            f"NL_Backbone+HGB08+LR06|{bm}",
            [(k, w * 0.86) for k, w in nl_backbone]
            + [("HGB|NL_C10|spz_dt|l2=25|a0.0", 0.08), ("LR|INTER_ONLY|spz_dt|C=0.05", 0.06)],
            mode=bm,
        )

    print("\n--- 2C. Multiplicative Pure Disease-Evidence PoE Gate (beta = 0.00 to 0.20) ---")
    for ev_key in ("RF|EV_NL|spz_dt|d6|a0.75", "ET|EV_NL|spz_dt|d7|a0.5", "HGB|EV_NL|spz_dt|a0.5"):
        for beta in (0.05, 0.10, 0.15, 0.20):
            eval_blend(
                f"NL_Backbone*{ev_key.split('|')[0]}_EV|b={beta:.2f}",
                nl_backbone,
                mode="prob_lr",
                ev_gate=(ev_key, beta),
            )

    print("\n--- 2D. Bounded Literature-Lite Sweep (wlit = 0.00 to 0.30) on Strong RF+ET Backbone ---")
    ll_block = [
        ("RF|LL_C10|spz_dt|d7|a0.75", 0.45),
        ("RF|LL_C10|spz|d7|a0.75", 0.20),
        ("ET|LL_C10|spz_dt|d8|a0.5", 0.35),
    ]
    for bm in ("prob_lr", "sqrt_lr", "log_lr"):
        for wlit in (0.00, 0.08, 0.15, 0.20, 0.25, 0.30):
            wts = [(k, w * (1.0 - wlit)) for k, w in nl_backbone] + [(k, w * wlit) for k, w in ll_block]
            eval_blend(f"NL+LL|wlit={wlit:.2f}|{bm}", wts, mode=bm)

    print("\n--- 2E. Complete De-Fingerprinted PoE Multi-Family Candidates (RF + ET + HGB + LR + EV + bounded LL) ---")
    for wlit in (0.12, 0.18, 0.22):
        for beta in (0.00, 0.06, 0.10):
            for bm in ("prob_lr", "sqrt_lr"):
                wts = (
                    [(k, w * (1.0 - wlit - 0.10)) for k, w in nl_backbone]
                    + [("HGB|NL_C10|spz_dt|l2=25|a0.0", 0.06), ("LR|INTER_ONLY|spz_dt|C=0.05", 0.04)]
                    + [(k, w * wlit) for k, w in ll_block]
                )
                evg = ("RF|EV_NL|spz_dt|d6|a0.75", beta) if beta > 0 else None
                eval_blend(f"FullCand|wlit={wlit:.2f}|evb={beta:.2f}|{bm}", wts, mode=bm, ev_gate=evg)

    print(f"\n[Done] Transfer v16 sweep completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
