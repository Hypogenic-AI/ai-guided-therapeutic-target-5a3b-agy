"""Transfer v13 (final polish): Swap HGB|LF_G16 (0.0788) -> HGB|LL_G16|spz (0.1010) and compare
EVGATE weight (0.0, 0.06, 0.10) & LL/LF balance across all 4 training scopes and 3 test universes."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from scripts.ablate_transfer_v12_final import (
    A_GEN_EXTRA,
    A_LIT_FULL,
    A_LIT_LITE,
    A_NET_GEO,
    B_CLEAN_16,
    C_LIT_FULL,
    C_LIT_LITE,
    C_NOLIT,
    build_v12_views,
)
from src.local_eval import build_benchmark_data


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    store = build_v12_views()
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
            f"{label:48s} | "
            f"tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"uni={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"gen={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_t=({out['a2ad_tgt_au']:.3f}/{out['ad2a_tgt_au']:.3f}) | "
            f"fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def fit_et(s, t, tg, y, eg, cols, vn="spz", d=6, ml=10, mf="sqrt", seed=42):
        ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return ExtraTreesClassifier(
            n_estimators=320, max_depth=d, min_samples_leaf=ml_eff, max_features=mf, random_state=seed, n_jobs=1
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    def fit_hgb(s, t, tg, y, eg, cols, vn="spz", d=3, lv=8, ml=25, l2=20.0, mf=0.55, seed=42):
        ml_eff = min(ml, max(1, len(y) // 4))
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.035, max_depth=d, max_leaf_nodes=lv,
            min_samples_leaf=ml_eff, l2_regularization=l2, max_features=mf, random_state=seed,
        ).fit(Xtr, y).predict_proba(Xte)[:, 1]

    NL_G16 = A_NET_GEO + A_GEN_EXTRA + B_CLEAN_16 + C_NOLIT
    LL_G16 = NL_G16 + A_LIT_LITE + C_LIT_LITE
    LF_G16 = NL_G16 + A_LIT_FULL + C_LIT_FULL
    EV_ALL = A_NET_GEO + A_GEN_EXTRA + A_LIT_FULL
    EV_NL = A_NET_GEO + A_GEN_EXTRA

    def mk_polish(name: str):
        def fn(s, t, tg, y, eg):
            p_nl_et_dt = fit_et(s, t, tg, y, eg, NL_G16, "spz_d_tail", 6, 10, "sqrt", 42)
            p_nl_et_sp = fit_et(s, t, tg, y, eg, NL_G16, "spz", 6, 10, "sqrt", 137)
            p_nl_hgb = fit_hgb(s, t, tg, y, eg, NL_G16, "spz_d_tail", 3, 8, 25, 20.0, 0.55, 42)

            if name == "P0_NOLIT_CLEAN":
                p_nl_hgb2 = fit_hgb(s, t, tg, y, eg, NL_G16, "spz", 3, 8, 25, 20.0, 0.55, 137)
                p_ev_nl = fit_et(s, t, tg, y, eg, EV_NL, "tail", 6, 10, "sqrt", 7)
                return np.exp(
                    0.34 * np.log(np.clip(p_nl_et_dt, 1e-4, 1.0))
                    + 0.30 * np.log(np.clip(p_nl_et_sp, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p_nl_hgb, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p_nl_hgb2, 1e-4, 1.0))
                    + 0.06 * np.log(np.clip(p_ev_nl, 1e-4, 1.0))
                )

            p_ll_et_sp = fit_et(s, t, tg, y, eg, LL_G16, "spz", 6, 10, "sqrt", 2024)
            p_ll_hgb_sp = fit_hgb(s, t, tg, y, eg, LL_G16, "spz", 3, 8, 25, 20.0, 0.55, 137)
            p_lf_et_dt = fit_et(s, t, tg, y, eg, LF_G16, "spz_d_tail", 6, 10, "sqrt", 7)

            if name == "P1_NL_LL_NOEV":
                return np.exp(
                    0.26 * np.log(np.clip(p_nl_et_dt, 1e-4, 1.0))
                    + 0.24 * np.log(np.clip(p_nl_et_sp, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p_nl_hgb, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p_ll_et_sp, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_ll_hgb_sp, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_lf_et_dt, 1e-4, 1.0))
                )
            p_ev = fit_et(s, t, tg, y, eg, EV_ALL, "tail", 6, 10, "sqrt", 99)
            if name == "P2_NL_LL_EV06":
                return np.exp(
                    0.24 * np.log(np.clip(p_nl_et_dt, 1e-4, 1.0))
                    + 0.22 * np.log(np.clip(p_nl_et_sp, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p_nl_hgb, 1e-4, 1.0))
                    + 0.15 * np.log(np.clip(p_ll_et_sp, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_ll_hgb_sp, 1e-4, 1.0))
                    + 0.09 * np.log(np.clip(p_lf_et_dt, 1e-4, 1.0))
                    + 0.06 * np.log(np.clip(p_ev, 1e-4, 1.0))
                )
            if name == "P3_NL_LL_EV10":
                return np.exp(
                    0.23 * np.log(np.clip(p_nl_et_dt, 1e-4, 1.0))
                    + 0.21 * np.log(np.clip(p_nl_et_sp, 1e-4, 1.0))
                    + 0.13 * np.log(np.clip(p_nl_hgb, 1e-4, 1.0))
                    + 0.14 * np.log(np.clip(p_ll_et_sp, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_ll_hgb_sp, 1e-4, 1.0))
                    + 0.09 * np.log(np.clip(p_lf_et_dt, 1e-4, 1.0))
                    + 0.10 * np.log(np.clip(p_ev, 1e-4, 1.0))
                )
            if name == "P4_NL_LL_ONLY_EV06":
                # Drop LF_G16 completely — only NL_G16 + LL_G16 + EV06 (faster & cleaner!)
                return np.exp(
                    0.26 * np.log(np.clip(p_nl_et_dt, 1e-4, 1.0))
                    + 0.24 * np.log(np.clip(p_nl_et_sp, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p_nl_hgb, 1e-4, 1.0))
                    + 0.16 * np.log(np.clip(p_ll_et_sp, 1e-4, 1.0))
                    + 0.12 * np.log(np.clip(p_ll_hgb_sp, 1e-4, 1.0))
                    + 0.06 * np.log(np.clip(p_ev, 1e-4, 1.0))
                )
            raise ValueError(name)
        return fn

    for pname in ("P1_NL_LL_NOEV", "P2_NL_LL_EV06", "P3_NL_LL_EV10", "P4_NL_LL_ONLY_EV06", "P0_NOLIT_CLEAN"):
        fn = mk_polish(pname)
        for tr_sc in ("src_univ", "union_univ", "genome", "sub10x"):
            eval_pred(f"{pname}|{tr_sc}", fn, tr_sc)

    print(f"\n[Done] Transfer v13 polish finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
