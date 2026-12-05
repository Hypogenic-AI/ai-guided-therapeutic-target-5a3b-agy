"""Transfer v7 (final polish): Tune ET/RF/HGB depth, min_leaf, max_features, class_weight,
and multi-view (Lit-Free + Lit-Lite + HPA/GEO) probability/geometric ensembles across
src_univ and union_univ training scopes and tgt/union/genome test scopes."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_transfer_v6_final import (
    CORE_NOLIT,
    GEO_COMPACT,
    HPA_COMPACT,
    LIT_FULL,
    LIT_LITE,
    build_views,
)
from src import prioritizer as pri
from src.local_eval import build_benchmark_data


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    views = build_views()
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]

    def get_X(vn, dis, genes, cols):
        c_idx = np.array([c2i[c] for c in cols if c in c2i], dtype=int)
        gi = np.array([g2i[g] for g in genes], dtype=int)
        return views[vn][dis][gi][:, c_idx]

    def eval_pred(label, pred_fn, train_scope="src_univ"):
        out = {}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only = src_info["pos_genes"] - overlap_pos
            if train_scope == "src_univ":
                tr_g = sorted(src_info["labels"].keys())
                y_tr = np.array([int(src_info["labels"][g]) for g in tr_g], dtype=int)
            else:
                tr_g = list(union_univ)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_g], dtype=int)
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
            out[f"mean_{sc}_au"] = 0.5 * (out[f"a2ad_{sc}_au"] + out[f"ad2a_{sc}_au"])
        print(
            f"{label:48s} | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} | au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    S1 = CORE_NOLIT
    S3 = CORE_NOLIT + LIT_LITE
    S6 = CORE_NOLIT + HPA_COMPACT + GEO_COMPACT
    S8 = CORE_NOLIT + HPA_COMPACT + GEO_COMPACT + LIT_LITE

    def fit_et(s, t, tg, y, eg, cols, vn="tail_log10", d=6, ml=10, mf="sqrt", cw=None, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml, max_features=mf,
            class_weight=cw, random_state=seed, n_jobs=1,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_rf(s, t, tg, y, eg, cols, vn="tail_log10", d=6, ml=10, mf="sqrt", cw=None, seed=42):
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return RandomForestClassifier(
            n_estimators=260, max_depth=d, min_samples_leaf=ml, max_features=mf,
            class_weight=cw, random_state=seed, n_jobs=1,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    print("=== 1. ET HYPERPARAMETER SWEEP ON S1 (nolit) & S3 (litlite) & S8 (full_lite) ===", flush=True)
    for sname, cols in [("S1_nolit", S1), ("S3_litlite", S3), ("S6_hg_nolit", S6), ("S8_hg_litlite", S8)]:
        for d, ml, mf, cw in [
            (5, 12, "sqrt", None),
            (6, 10, "sqrt", None),
            (7, 8, "sqrt", None),
            (6, 10, 0.35, None),
            (6, 10, "sqrt", "balanced_subsample"),
            (5, 14, "sqrt", "balanced_subsample"),
        ]:
            cw_s = "bal" if cw else "raw"
            eval_pred(f"{sname}|d{d}_l{ml}_f{mf}_{cw_s}", lambda s, t, tg, y, eg, c=cols, dd=d, mll=ml, mff=mf, cww=cw: fit_et(s, t, tg, y, eg, c, "tail_log10", dd, mll, mff, cww))

    print("\n=== 2. MULTI-VIEW REGULARIZED ENSEMBLES (src_univ & UNION_TR) ===", flush=True)
    def mk_ens_a(vn1="tail_log10", vn2="raw", cw=None, use_rf=True):
        def fn(s, t, tg, y, eg):
            p_nl_1 = fit_et(s, t, tg, y, eg, S1, vn1, 6, 10, "sqrt", cw, 42)
            p_hg_1 = fit_et(s, t, tg, y, eg, S6, vn1, 6, 10, "sqrt", cw, 137)
            p_lt_1 = fit_et(s, t, tg, y, eg, S3, vn1, 6, 10, "sqrt", cw, 2024)
            p_lt_2 = fit_et(s, t, tg, y, eg, S3, vn2, 6, 10, "sqrt", cw, 7)
            if use_rf:
                p_rf_1 = fit_rf(s, t, tg, y, eg, S8, vn1, 6, 10, "sqrt", cw, 42)
                return 0.25 * p_nl_1 + 0.25 * p_hg_1 + 0.25 * p_lt_1 + 0.15 * p_lt_2 + 0.10 * p_rf_1
            return 0.30 * p_nl_1 + 0.25 * p_hg_1 + 0.25 * p_lt_1 + 0.20 * p_lt_2
        return fn

    def mk_ens_b(vn1="tail_log10", vn2="raw", cw=None):
        """Geometric mean across Lit-Free (S1, S6) and Lit-Lite (S3, S8)."""
        def fn(s, t, tg, y, eg):
            p1 = fit_et(s, t, tg, y, eg, S1, vn1, 6, 10, "sqrt", cw, 42)
            p2 = fit_et(s, t, tg, y, eg, S6, vn1, 6, 10, "sqrt", cw, 137)
            p3 = fit_et(s, t, tg, y, eg, S3, vn1, 6, 10, "sqrt", cw, 2024)
            p4 = fit_et(s, t, tg, y, eg, S3, vn2, 6, 10, "sqrt", cw, 7)
            return np.exp(
                0.30 * np.log(np.clip(p1, 1e-4, 1.0))
                + 0.25 * np.log(np.clip(p2, 1e-4, 1.0))
                + 0.25 * np.log(np.clip(p3, 1e-4, 1.0))
                + 0.20 * np.log(np.clip(p4, 1e-4, 1.0))
            )
        return fn

    def mk_ens_c(cw=None):
        """Compact 3-model prob ensemble: S1(tail) + S6(tail) + S8(tail) + S1(raw) + HGB(S8, tail)."""
        def fn(s, t, tg, y, eg):
            p1 = fit_et(s, t, tg, y, eg, S1, "tail_log10", 6, 10, "sqrt", cw, 42)
            p2 = fit_et(s, t, tg, y, eg, S6, "tail_log10", 6, 10, "sqrt", cw, 137)
            p3 = fit_et(s, t, tg, y, eg, S8, "tail_log10", 6, 10, "sqrt", cw, 2024)
            p4 = fit_et(s, t, tg, y, eg, S1, "raw", 6, 10, "sqrt", cw, 7)
            Xtr, Xte = get_X("tail_log10", s, tg, S8), get_X("tail_log10", t, eg, S8)
            p5 = HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.03, max_depth=2, max_leaf_nodes=6,
                min_samples_leaf=40, l2_regularization=30.0, max_features=0.65, random_state=42,
            ).fit(Xtr, y).predict_proba(Xte)[:, 1]
            return 0.28 * p1 + 0.22 * p2 + 0.25 * p3 + 0.15 * p4 + 0.10 * p5
        return fn

    for scope in ("src_univ", "union_univ"):
        eval_pred(f"ENS_A prob tail+raw cw=None|{scope}", mk_ens_a("tail_log10", "raw", None, False), scope)
        eval_pred(f"ENS_A+RF prob tail+raw cw=None|{scope}", mk_ens_a("tail_log10", "raw", None, True), scope)
        eval_pred(f"ENS_A prob tail+spz cw=None|{scope}", mk_ens_a("tail_log10", "sparse_pct_z", None, False), scope)
        eval_pred(f"ENS_B geom tail+raw cw=None|{scope}", mk_ens_b("tail_log10", "raw", None), scope)
        eval_pred(f"ENS_B geom tail+spz cw=None|{scope}", mk_ens_b("tail_log10", "sparse_pct_z", None), scope)
        eval_pred(f"ENS_C prob +HGB cw=None|{scope}", mk_ens_c(None), scope)
        eval_pred(f"ENS_A prob tail+raw cw=bal|{scope}", mk_ens_a("tail_log10", "raw", "balanced_subsample", False), scope)
        eval_pred(f"ENS_B geom tail+raw cw=bal|{scope}", mk_ens_b("tail_log10", "raw", "balanced_subsample"), scope)

    print(f"\n[Done] Transfer v7 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
