"""
Transfer v15: Breakthrough sweep building on v14 discoveries:
  1. De-fingerprinted Coarse-10 static tractability (NL_C10) + optional guney_dist_nearest & hpa_allergic
  2. New spz_tail view: conditional non-zero upper-tail (-log10(1 - rank_nz)) + dense upper-tail
  3. Adaptive min_samples_leaf + soft/balanced class weighting across ET, RF, HGB, MLP, LR/NNLR
  4. Smooth tail-extrapolating models on interaction-focused features (LR/NNLR on INTER_NL, regularized MLP)
  5. Prior-adjusted log-odds (log Bayes Factor) vs logp vs prob PoE blending
  6. Bounded literature weight sweep (0.00 - 0.25) and pure disease-evidence PoE gate sweep (0.00 - 0.30)

Evaluated strictly across all 4 training scopes (src_assoc, union, full_genome, sub10x) x
3 test universes (tgt_assoc, union, full_genome). Runs strictly on DSI Slurm.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, special, stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

EV_NL = list(pri.TRANSFER_DISEASE_NOLIT_COLS)
EV_NL_GUNEY = EV_NL + ["guney_dist_nearest"]
EV_NL_HPA = EV_NL + ["hpa_allergic_enrichment_ratio"]
EV_NL_BOTH = EV_NL + ["guney_dist_nearest", "hpa_allergic_enrichment_ratio"]

LIT_LITE = list(pri.TRANSFER_DISEASE_LIT_LITE_COLS)
LIT_FULL = list(pri.TRANSFER_DISEASE_LIT_FULL_COLS)

TRACT_COARSE10 = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "loc_plasma_membrane", "loc_multipass_mem",
]
TRACT_FULL16 = list(pri.TRANSFER_TRACT_CLEAN_COLS)

INTER_NL = list(pri.TRANSFER_INTER_NOLIT_COLS)
INTER_NL_GUNEY = INTER_NL + ["guney_x_tract"]
INTER_LL = list(pri.TRANSFER_INTER_LIT_LITE_COLS)

BINARY_COLS = set(pri._TRANSFER_BINARY_COLS)
INVERT_COLS = {"guney_prox_z", "guney_dist_nearest", "gnomad_lof_oe"}


def build_v15_views() -> Dict[str, object]:
    pri._load_feature_store()
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
        "guney_x_tract",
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
        k: {} for k in ("spz", "spz_d_tail", "spz_tail", "tail")
    }

    for dis in ("asthma", "atopic_dermatitis"):
        bm = bmats[dis]
        n = bm.shape[0]
        tract = bm[:, bc2i["intrinsic_any_tract_score"]]
        # Inverted guney_dist_nearest: closer to disease module -> larger positive score
        gdist = bm[:, bc2i["guney_dist_nearest"]]
        g_inv = np.maximum(0.0, float(np.max(gdist)) - gdist)
        derived = np.column_stack([
            bm[:, bc2i["rwr_lit_log"]] * tract,
            bm[:, bc2i["pw_loo_lit_max"]] * tract,
            bm[:, bc2i["nbr_lit_max"]] * tract,
            bm[:, bc2i["nbr_gen_max"]] * tract,
            bm[:, bc2i["pw_loo_geo_max"]] * tract,
            bm[:, bc2i["rwr_geo_log"]] * tract,
            g_inv * tract,
        ])
        m = np.hstack([bm[:, [bc2i[c] for c in req_base]], derived]).astype(np.float64)
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)

        mu = m.mean(axis=0, keepdims=True)
        sd = np.where(m.std(axis=0, keepdims=True) > 1e-8, m.std(axis=0, keepdims=True), 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)

        out_t = np.zeros_like(m)
        out_spz = np.zeros_like(m)
        out_spzdt = np.zeros_like(m)
        out_spztail = np.zeros_like(m)

        for j, cname in enumerate(cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_t[:, j] = col
                out_spz[:, j] = col
                out_spzdt[:, j] = col
                out_spztail[:, j] = col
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
                    spzt_v = 0.5 + (-np.log10(np.clip(1.0 - rk_nz, 1.0 / (n_nz + 1), 1.0)))
                    out_spz[nz, j] = spz_v
                    out_spzdt[nz, j] = spz_v
                    out_spztail[nz, j] = spzt_v
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
                    out_spzdt[nz, j] = 1.5
                    out_spztail[nz, j] = 1.5
            else:
                out_t[:, j] = tv
                out_spz[:, j] = mz[:, j]
                out_spzdt[:, j] = tv
                out_spztail[:, j] = tv

        views["tail"][dis] = out_t
        views["spz"][dis] = out_spz
        views["spz_d_tail"][dis] = out_spzdt
        views["spz_tail"][dis] = out_spztail

    return {"cols": cols, "c2i": c2i, "g2i": g2i, "views": views}


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v15_views()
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

    def summarize_4scopes(label: str, by_scope: Dict[str, Dict[str, float]], verbose: bool = True) -> Dict[str, float]:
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
        if verbose:
            print(
                f"{label:48s} | "
                f"m6h={m6_hard:.4f} ({m6_a2ad:.4f}/{m6_ad2a:.4f}) m9={m9_all:.4f} | "
                f"src(t={s_src['mean_tgt_assoc_ap']:.4f},u={s_src['mean_union_ap']:.4f}[{s_src['a2ad_union_ap']:.4f}/{s_src['ad2a_union_ap']:.4f}]) | "
                f"u2u={s_uni['mean_union_ap']:.4f} g2g={s_gen['mean_full_genome_ap']:.4f}[{s_gen['a2ad_full_genome_ap']:.4f}/{s_gen['ad2a_full_genome_ap']:.4f}] sub={s_sub['mean_union_ap']:.4f} | "
                f"fp=({s_src['a2ad_fp50']:.2f}/{s_src['ad2a_fp50']:.2f}|{s_gen['a2ad_fp50']:.2f}/{s_gen['ad2a_fp50']:.2f})",
                flush=True,
            )
        return {"label": label, "m6h": m6_hard, "m9": m9_all, "a2ad": m6_a2ad, "ad2a": m6_ad2a}

    expert_cache: Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, float]]]] = {}

    def run_and_cache(label: str, pred_fn: Callable):
        # pred_fn returns (probs, pi_eff)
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
        summarize_4scopes(label, by_scope, verbose=True)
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

    def adapt_leaf(y: np.ndarray, base: int = 12, lo: int = 12, hi: int = 45, div: float = 1.5) -> int:
        n_pos = max(1, int(np.sum(y == 1)))
        ml = max(lo, min(hi, int(round(len(y) / max(n_pos * div, 1.0)))))
        return min(ml, max(1, len(y) // 4))

    def fit_et(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, ml_mode="adapt", alpha=0.0, mf="sqrt", seed=42):
        sw, pi_eff = make_sw(y, alpha)
        if ml_mode == "fixed10":
            ml_eff = min(10, max(1, len(y) // 4))
        elif ml_mode == "adapt":
            ml_eff = adapt_leaf(y, lo=10, hi=45, div=1.5)
        elif ml_mode == "adapt15":
            ml_eff = adapt_leaf(y, lo=15, hi=50, div=1.5)
        elif ml_mode == "adapt_bal":
            # With sample weights, min_samples_leaf in sklearn applies to unweighted sample count unless min_weight_fraction_leaf is used
            ml_eff = adapt_leaf(y, lo=12, hi=45, div=1.5)
        else:
            raise ValueError(ml_mode)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml_eff,
            max_features=mf, random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_rf(s, t, tg, y, eg, cols, vn="spz_d_tail", d=6, ml_mode="adapt", alpha=0.0, mf="sqrt", seed=42):
        sw, pi_eff = make_sw(y, alpha)
        ml_eff = adapt_leaf(y, lo=10, hi=45, div=1.5) if ml_mode == "adapt" else min(10, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = RandomForestClassifier(
            n_estimators=280, max_depth=d, min_samples_leaf=ml_eff,
            max_features=mf, random_state=seed, n_jobs=1,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz_d_tail", d=3, lv=8, ml_mode="fixed25", l2=20.0, alpha=0.0, mf=0.55, seed=42):
        sw, pi_eff = make_sw(y, alpha)
        ml_eff = adapt_leaf(y, lo=20, hi=65, div=1.0) if ml_mode == "adapt" else min(25, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml_eff, l2_regularization=l2, max_features=mf,
            early_stopping=False, random_state=seed,
        )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_lr(s, t, tg, y, eg, cols, vn="spz_tail", C=0.03, alpha=0.0):
        sw, pi_eff = make_sw(y, alpha)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        clf = LogisticRegression(C=C, max_iter=800, random_state=42)
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    def fit_mlp(s, t, tg, y, eg, cols, vn="spz_d_tail", h=(32, 16), reg=5.0, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        pi_eff = float(np.mean(y == 1))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            clf = MLPClassifier(
                hidden_layer_sizes=h, activation="relu", alpha=reg,
                batch_size=min(256, max(32, len(y) // 4)),
                learning_rate_init=0.003, max_iter=120, early_stopping=False, random_state=seed,
            )
            clf.fit(Xtr, y)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    NL_C10 = EV_NL + TRACT_COARSE10 + INTER_NL
    NL_C10_GUNEY = EV_NL_GUNEY + TRACT_COARSE10 + INTER_NL_GUNEY
    NL_C10_BOTH = EV_NL_BOTH + TRACT_COARSE10 + INTER_NL_GUNEY
    LL_C10 = NL_C10 + LIT_LITE + INTER_LL
    LL_C10_BOTH = NL_C10_BOTH + LIT_LITE + INTER_LL
    INTER_ONLY = INTER_NL + TRACT_COARSE10
    INTER_LL_ONLY = INTER_NL + INTER_LL + TRACT_COARSE10

    print("=" * 130)
    print("PHASE 1: SINGLE EXPERTS — ADAPTIVE LEAF, SOFT/FULL BALANCING, spz_tail, AND CANDIDATE FEATURES")
    print("=" * 130)

    # ExtraTrees sweep on NL_C10
    run_and_cache("ET|NL_C10|spz_dt|adapt|a0.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 0.0, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt|a0.75|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 0.75, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt|a1.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 1.0, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt15|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt15", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt|a0.5|d7", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 7, "adapt", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_dt|adapt|a0.5|d8", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_d_tail", 8, "adapt", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10|spz_tail|adapt|a0.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_tail", 6, "adapt", 0.0, "sqrt", 137))
    run_and_cache("ET|NL_C10|spz_tail|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_tail", 6, "adapt", 0.5, "sqrt", 137))
    run_and_cache("ET|NL_C10|spz_tail|adapt|a1.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz_tail", 6, "adapt", 1.0, "sqrt", 137))
    run_and_cache("ET|NL_C10|spz|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10, "spz", 6, "adapt", 0.5, "sqrt", 2024))

    # Candidate features: guney_dist_nearest + hpa_allergic
    run_and_cache("ET|NL_C10_GUNEY|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_GUNEY, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_BOTH, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 42))
    run_and_cache("ET|NL_C10_BOTH|spz_tail|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_BOTH, "spz_tail", 6, "adapt", 0.5, "sqrt", 137))
    run_and_cache("ET|NL_C10_BOTH|spz_dt|adapt|a0.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_BOTH, "spz_d_tail", 6, "adapt", 0.0, "sqrt", 42))
    run_and_cache("ET|NL_C10_BOTH|spz_dt|adapt|a1.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, NL_C10_BOTH, "spz_d_tail", 6, "adapt", 1.0, "sqrt", 42))

    # RandomForest on NL_C10
    run_and_cache("RF|NL_C10|spz_dt|adapt|a0.0|d6", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 0.0, "sqrt", 42))
    run_and_cache("RF|NL_C10|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 42))
    run_and_cache("RF|NL_C10|spz_dt|adapt|a1.0|d6", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10, "spz_d_tail", 6, "adapt", 1.0, "sqrt", 42))
    run_and_cache("RF|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_rf(s, t, tg, y, eg, NL_C10_BOTH, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 42))

    # HistGradientBoosting with soft/full balancing + adapt
    run_and_cache("HGB|NL_C10|spz_dt|adapt|a0.0", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, "adapt", 20.0, 0.0, 0.55, 42))
    run_and_cache("HGB|NL_C10|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, "adapt", 20.0, 0.5, 0.55, 42))
    run_and_cache("HGB|NL_C10|spz_dt|adapt|a1.0", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_d_tail", 3, 8, "adapt", 20.0, 1.0, 0.55, 42))
    run_and_cache("HGB|NL_C10|spz_tail|adapt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10, "spz_tail", 3, 8, "adapt", 20.0, 0.5, 0.55, 137))
    run_and_cache("HGB|NL_C10_BOTH|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, NL_C10_BOTH, "spz_d_tail", 3, 8, "adapt", 20.0, 0.5, 0.55, 42))

    # Literature-Lite on Coarse-10 with adapt & soft/full balancing
    run_and_cache("ET|LL_C10|spz_dt|adapt|a0.0|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_d_tail", 6, "adapt", 0.0, "sqrt", 2024))
    run_and_cache("ET|LL_C10|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 2024))
    run_and_cache("ET|LL_C10|spz_tail|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10, "spz_tail", 6, "adapt", 0.5, "sqrt", 2024))
    run_and_cache("ET|LL_C10_BOTH|spz_dt|adapt|a0.5|d6", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, LL_C10_BOTH, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 2024))
    run_and_cache("HGB|LL_C10|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, LL_C10, "spz_d_tail", 3, 8, "adapt", 20.0, 0.5, 0.55, 137))

    # Pure disease-evidence (zero-static) experts with adapt & balancing
    run_and_cache("ET|EV_NL|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 7))
    run_and_cache("ET|EV_NL_BOTH|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL_BOTH, "spz_d_tail", 6, "adapt", 0.5, "sqrt", 7))
    run_and_cache("ET|EV_NL|spz_tail|adapt|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL, "spz_tail", 6, "adapt", 0.5, "sqrt", 7))
    run_and_cache("ET|EV_LL|spz_tail|adapt|a0.5", lambda s, t, tg, y, eg: fit_et(s, t, tg, y, eg, EV_NL + LIT_LITE, "spz_tail", 6, "adapt", 0.5, "sqrt", 99))
    run_and_cache("HGB|EV_NL|spz_dt|adapt|a0.5", lambda s, t, tg, y, eg: fit_hgb(s, t, tg, y, eg, EV_NL, "spz_d_tail", 3, 8, "adapt", 20.0, 0.5, 0.55, 7))

    # Smooth tail-extrapolating models: LR on spz_tail & interaction-only + regularized MLP
    run_and_cache("LR|NL_C10|spz_tail|C=0.03|a0.0", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "spz_tail", 0.03, 0.0))
    run_and_cache("LR|NL_C10|spz_tail|C=0.03|a0.5", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, NL_C10, "spz_tail", 0.03, 0.5))
    run_and_cache("LR|INTER_ONLY|spz_tail|C=0.05|a0.0", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, INTER_ONLY, "spz_tail", 0.05, 0.0))
    run_and_cache("LR|INTER_ONLY|spz_tail|C=0.05|a0.5", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, INTER_ONLY, "spz_tail", 0.05, 0.5))
    run_and_cache("LR|INTER_ONLY|spz_dt|C=0.05|a0.0", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, INTER_ONLY, "spz_d_tail", 0.05, 0.0))
    run_and_cache("LR|INTER_LL|spz_tail|C=0.05|a0.0", lambda s, t, tg, y, eg: fit_lr(s, t, tg, y, eg, INTER_LL_ONLY, "spz_tail", 0.05, 0.0))
    run_and_cache("MLP|NL_C10|spz_dt|reg5", lambda s, t, tg, y, eg: fit_mlp(s, t, tg, y, eg, NL_C10, "spz_d_tail", (32, 16), 5.0, 42))
    run_and_cache("MLP|NL_C10|spz_tail|reg5", lambda s, t, tg, y, eg: fit_mlp(s, t, tg, y, eg, NL_C10, "spz_tail", (32, 16), 5.0, 42))
    run_and_cache("MLP|NL_C10_BOTH|spz_tail|reg8", lambda s, t, tg, y, eg: fit_mlp(s, t, tg, y, eg, NL_C10_BOTH, "spz_tail", (32, 16), 8.0, 42))

    # --- PHASE 2: ENSEMBLE & BLENDING RULE SWEEP ---
    print("\n" + "=" * 130)
    print("PHASE 2: MULTI-FAMILY ENSEMBLE, PRIOR-ADJUSTED LOG-BF vs LOGP vs PROB, EV-GATE & LIT WEIGHT SWEEPS")
    print("=" * 130)

    def eval_blend(name: str, weights: List[Tuple[str, float]], mode: str = "logbf") -> Dict[str, float]:
        by_scope: Dict[str, Dict[str, float]] = {}
        wsum = sum(w for _, w in weights)
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            sdir = {}
            for tag in ("a2ad", "ad2a"):
                acc = np.zeros(len(te_all), dtype=np.float64)
                for ename, w in weights:
                    p, pi_eff = expert_cache[ename][tr_sc][tag]
                    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                    if mode == "logbf":
                        prior_logit = np.log(np.clip(pi_eff, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - pi_eff, 1e-4, 1.0 - 1e-4))
                        acc += (w / wsum) * (np.log(pc / (1.0 - pc)) - prior_logit)
                    elif mode == "logp":
                        acc += (w / wsum) * np.log(pc)
                    elif mode == "log_lr":
                        # log(p / pi_eff)
                        acc += (w / wsum) * np.log(pc / max(pi_eff, 1e-4))
                    elif mode == "prob_lr":
                        # p / pi_eff
                        acc += (w / wsum) * (pc / max(pi_eff, 1e-4))
                    else:
                        raise ValueError(mode)
                sdir[tag] = special.expit(acc) if mode == "logbf" else (np.exp(acc) if mode in ("logp", "log_lr") else acc)
            by_scope[tr_sc] = score_preds_dict(sdir)
        return summarize_4scopes(name, by_scope, verbose=True)

    # 2A: Compare blending spaces on core NL_C10 multi-family ensemble
    core_nl = [
        ("ET|NL_C10|spz_dt|adapt|a0.5|d6", 0.30),
        ("ET|NL_C10|spz_tail|adapt|a0.5|d6", 0.25),
        ("ET|NL_C10|spz_dt|adapt|a0.0|d6", 0.15),
        ("RF|NL_C10|spz_dt|adapt|a0.5|d6", 0.15),
        ("HGB|NL_C10|spz_dt|adapt|a0.5", 0.15),
    ]
    print("\n--- 2A. Blending Modes on Core NL_C10 (No Lit, No EV gate) ---")
    for bm in ("logbf", "logp", "log_lr", "prob_lr"):
        eval_blend(f"CoreNL_C10|{bm}", core_nl, mode=bm)

    # 2B: NL_C10 vs NL_C10_BOTH
    core_both = [
        ("ET|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.30),
        ("ET|NL_C10_BOTH|spz_tail|adapt|a0.5|d6", 0.25),
        ("ET|NL_C10_BOTH|spz_dt|adapt|a0.0|d6", 0.15),
        ("RF|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.15),
        ("HGB|NL_C10_BOTH|spz_dt|adapt|a0.5", 0.15),
    ]
    print("\n--- 2B. NL_C10_BOTH (+guney_dist_nearest +hpa_allergic) ---")
    for bm in ("logbf", "logp", "log_lr"):
        eval_blend(f"CoreNL_BOTH|{bm}", core_both, mode=bm)

    # 2C: Adding Smooth Tail Models (LR / MLP)
    print("\n--- 2C. Adding Smooth Tail Models (LR_INTER / MLP) ---")
    for sm_name, sm_key in [
        ("LR_INTER_spzt", "LR|INTER_ONLY|spz_tail|C=0.05|a0.0"),
        ("LR_INTER_a05", "LR|INTER_ONLY|spz_tail|C=0.05|a0.5"),
        ("MLP_spzdt", "MLP|NL_C10|spz_dt|reg5"),
        ("MLP_spzt", "MLP|NL_C10|spz_tail|reg5"),
        ("MLP_BOTH", "MLP|NL_C10_BOTH|spz_tail|reg8"),
    ]:
        for w_sm in (0.05, 0.10, 0.15, 0.25):
            eval_blend(
                f"CoreNL+{sm_name}|w={w_sm:.2f}|logbf",
                [(k, w * (1.0 - w_sm)) for k, w in core_nl] + [(sm_key, w_sm)],
                mode="logbf",
            )

    # 2D: Pure Disease-Evidence PoE Gate Weight Sweep (with adapt + a0.5!)
    print("\n--- 2D. Pure Disease-Evidence PoE Gate Sweep (adapt + a0.5, logbf vs logp) ---")
    for w_ev in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        w_j = 1.0 - w_ev
        wts = (
            [(k, w * w_j) for k, w in core_nl]
            + [("ET|EV_NL|spz_dt|adapt|a0.5", 0.55 * w_ev), ("ET|EV_NL|spz_tail|adapt|a0.5", 0.45 * w_ev)]
        )
        eval_blend(f"CoreNL+EV_NL|wev={w_ev:.2f}|logbf", wts, mode="logbf")
        eval_blend(f"CoreNL+EV_NL|wev={w_ev:.2f}|logp", wts, mode="logp")

    # 2E: Bounded Literature Weight Sweep (0.00 to 0.25) on Strong CoreNL
    print("\n--- 2E. Bounded Literature Weight Sweep (0.00 to 0.25) ---")
    for w_lit in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        w_nl = 1.0 - w_lit
        wts = (
            [(k, w * w_nl) for k, w in core_nl]
            + [
                ("ET|LL_C10|spz_dt|adapt|a0.5|d6", 0.40 * w_lit),
                ("ET|LL_C10|spz_tail|adapt|a0.5|d6", 0.35 * w_lit),
                ("HGB|LL_C10|spz_dt|adapt|a0.5", 0.25 * w_lit),
            ]
        )
        eval_blend(f"CoreNL+LL_C10|wlit={w_lit:.2f}|logbf", wts, mode="logbf")
        eval_blend(f"CoreNL+LL_C10|wlit={w_lit:.2f}|logp", wts, mode="logp")

    # 2F: Full Combined Multi-Family Candidates (ET + RF + HGB + MLP/LR + EV_NL + bounded LL)
    print("\n--- 2F. Full Combined Multi-Family Candidates ---")
    cands = {
        "M1_NL_ET_RF_HGB_EV08_logbf": [
            ("ET|NL_C10|spz_dt|adapt|a0.5|d6", 0.26),
            ("ET|NL_C10|spz_tail|adapt|a0.5|d6", 0.22),
            ("ET|NL_C10|spz_dt|adapt|a1.0|d6", 0.12),
            ("RF|NL_C10|spz_dt|adapt|a0.5|d6", 0.16),
            ("HGB|NL_C10|spz_dt|adapt|a0.5", 0.16),
            ("ET|EV_NL|spz_dt|adapt|a0.5", 0.08),
        ],
        "M2_BOTH_ET_RF_HGB_EV08_logbf": [
            ("ET|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.26),
            ("ET|NL_C10_BOTH|spz_tail|adapt|a0.5|d6", 0.22),
            ("ET|NL_C10_BOTH|spz_dt|adapt|a1.0|d6", 0.12),
            ("RF|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.16),
            ("HGB|NL_C10_BOTH|spz_dt|adapt|a0.5", 0.16),
            ("ET|EV_NL_BOTH|spz_dt|adapt|a0.5", 0.08),
        ],
        "M3_M1+LL12_logbf": [
            ("ET|NL_C10|spz_dt|adapt|a0.5|d6", 0.23),
            ("ET|NL_C10|spz_tail|adapt|a0.5|d6", 0.20),
            ("ET|NL_C10|spz_dt|adapt|a1.0|d6", 0.10),
            ("RF|NL_C10|spz_dt|adapt|a0.5|d6", 0.14),
            ("HGB|NL_C10|spz_dt|adapt|a0.5", 0.13),
            ("ET|EV_NL|spz_dt|adapt|a0.5", 0.08),
            ("ET|LL_C10|spz_dt|adapt|a0.5|d6", 0.07),
            ("ET|LL_C10|spz_tail|adapt|a0.5|d6", 0.05),
        ],
        "M4_M2+LL12_MLP08_logbf": [
            ("ET|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.22),
            ("ET|NL_C10_BOTH|spz_tail|adapt|a0.5|d6", 0.18),
            ("ET|NL_C10_BOTH|spz_dt|adapt|a1.0|d6", 0.10),
            ("RF|NL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.13),
            ("HGB|NL_C10_BOTH|spz_dt|adapt|a0.5", 0.12),
            ("MLP|NL_C10_BOTH|spz_tail|reg8", 0.08),
            ("ET|EV_NL_BOTH|spz_dt|adapt|a0.5", 0.07),
            ("ET|LL_C10_BOTH|spz_dt|adapt|a0.5|d6", 0.10),
        ],
        "M5_M1+LL12_LR08_logbf": [
            ("ET|NL_C10|spz_dt|adapt|a0.5|d6", 0.22),
            ("ET|NL_C10|spz_tail|adapt|a0.5|d6", 0.18),
            ("ET|NL_C10|spz_dt|adapt|a1.0|d6", 0.10),
            ("RF|NL_C10|spz_dt|adapt|a0.5|d6", 0.13),
            ("HGB|NL_C10|spz_dt|adapt|a0.5", 0.12),
            ("LR|INTER_ONLY|spz_tail|C=0.05|a0.5", 0.08),
            ("ET|EV_NL|spz_dt|adapt|a0.5", 0.07),
            ("ET|LL_C10|spz_dt|adapt|a0.5|d6", 0.10),
        ],
    }
    for cname, cwts in cands.items():
        eval_blend(cname, cwts, mode="logbf")
        eval_blend(cname.replace("_logbf", "_logp"), cwts, mode="logp")

    print(f"\n[Done] Transfer v15 sweep completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
