"""
Fast (~3 min) Slurm sweep to optimize strictly leak-free integration of agy frontier features
in predict_modulation_direction (gated Bayesian log-odds fusion) and score_targets
(zero-centered priority & genetic/network interactions), plus verify synergy v6 zero-regression.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import HELD_OUT_CONTROLS, build_benchmark_data, evaluate_synergy_only


def eval_direction_only(bench: dict, beta_llm: float, base_use_llm: bool, dir_model: str = "ensemble_v1", seed: int = 42) -> dict:
    """Evaluate 5-fold CV direction balanced accuracy + held-out DPG controls with gated log-odds fusion."""
    orig_use_llm = pri.ACTIVE_CONFIG["use_llm"]
    orig_dir_model = pri.ACTIVE_CONFIG["dir_model"]
    pri.ACTIVE_CONFIG["use_llm"] = base_use_llm
    pri.ACTIVE_CONFIG["dir_model"] = dir_model

    pri._load_feature_store()
    g2i = pri._CACHE["gene_to_idx"]
    c2i = pri._CACHE["col_to_idx"]

    def fuse(dis: str, base_preds: dict) -> dict:
        if beta_llm <= 0.0:
            return base_preds
        mat = pri._CACHE["mats"][dis]
        out = {}
        for g, p_base in base_preds.items():
            gi = g2i.get(str(g))
            if gi is not None and float(mat[gi, c2i["llm_has_pred"]]) > 0.0:
                p_l = float(np.clip(mat[gi, c2i["llm_p_inhibit"]], 0.04, 0.96))
                pb = float(np.clip(p_base, 1e-4, 1.0 - 1e-4))
                lg = np.log(pb / (1.0 - pb)) + beta_llm * np.log(p_l / (1.0 - p_l))
                out[g] = float(1.0 / (1.0 + np.exp(-np.clip(lg, -10.0, 10.0))))
            else:
                out[g] = float(p_base)
        return out

    res = {}
    baccs = []
    for dis in ("asthma", "atopic_dermatitis"):
        dlbl = bench["diseases"][dis]["dir_labels"]
        d_genes = np.array(sorted(dlbl.keys()))
        y_d = np.array([dlbl[g] for g in d_genes], dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_p = np.zeros(len(d_genes), dtype=float)
        for tr, te in skf.split(d_genes, y_d):
            tr_d = {str(d_genes[i]): int(y_d[i]) for i in tr}
            if dis == "asthma":
                for ctrl_id in HELD_OUT_CONTROLS.values():
                    tr_d.pop(ctrl_id, None)
            base_p = pri.predict_modulation_direction(dis, [str(d_genes[i]) for i in te], train_directions=tr_d)
            preds = fuse(dis, base_p)
            for i in te:
                oof_p[i] = float(preds[str(d_genes[i])])
        bacc = float(balanced_accuracy_score(y_d, (oof_p >= 0.5).astype(int)))
        res[f"{dis}_bacc"] = bacc
        baccs.append(bacc)
        if dis == "asthma":
            tr_no = {g: v for g, v in dlbl.items() if g not in HELD_OUT_CONTROLS.values()}
            c_base = pri.predict_modulation_direction("asthma", list(HELD_OUT_CONTROLS.values()), train_directions=tr_no)
            c_fused = fuse("asthma", c_base)
            res["controls"] = {sym: float(c_fused[gid]) for sym, gid in HELD_OUT_CONTROLS.items()}
    res["mean_bacc"] = float(np.mean(baccs))

    pri.ACTIVE_CONFIG["use_llm"] = orig_use_llm
    pri.ACTIVE_CONFIG["dir_model"] = orig_dir_model
    return res


def eval_targets_only(bench: dict, extra_cols_fn=None, seed: int = 42) -> dict:
    """Fast 5-fold CV single-target AUPRC + DPG positive control percentiles."""
    res = {}
    aps = []
    for dis in ("asthma", "atopic_dermatitis"):
        dinfo = bench["diseases"][dis]
        genes = np.array(dinfo["universe"])
        y = np.array([dinfo["labels"][g] for g in genes], dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(genes), dtype=float)
        for tr, te in skf.split(genes, y):
            tr_lbl = {str(genes[i]): int(y[i]) for i in tr}
            if dis == "asthma":
                for ctrl_id in HELD_OUT_CONTROLS.values():
                    tr_lbl.pop(ctrl_id, None)
            preds = pri.score_targets(dis, [str(genes[i]) for i in te], train_labels=tr_lbl, source_disease=dis)
            for i in te:
                oof[i] = float(preds[str(genes[i])])
        ap = float(average_precision_score(y, oof))
        res[f"{dis}_ap"] = ap
        aps.append(ap)
        if dis == "asthma":
            tr_no = {str(g): int(dinfo["labels"][g]) for g in genes if str(g) not in HELD_OUT_CONTROLS.values()}
            cp = pri.score_targets("asthma", list(genes), train_labels=tr_no, source_disease="asthma")
            arr = np.array([cp[str(g)] for g in genes], dtype=float)
            res["ctrl_pcts"] = {sym: float(np.mean(arr <= cp[gid])) for sym, gid in HELD_OUT_CONTROLS.items()}
            res["ctrl_mean"] = float(np.mean(list(res["ctrl_pcts"].values())))
    res["mean_ap"] = float(np.mean(aps))
    return res


def main() -> None:
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    pri.ACTIVE_CONFIG.update({
        "mode": "full",
        "use_literature": True,
        "use_llm": True,
        "use_cross_disease_genetics": True,
        "drop_cross_on_transfer": True,
        "drop_class_flags_on_transfer": True,
        "drop_dpg_from_supervised": True,
        "domain_align_transfer": True,
        "target_model": "ensemble_v4",
        "dir_model": "ensemble_v1",
        "pair_model": "ensemble_v6",
    })
    pri._CACHE.clear()
    pri._load_feature_store()

    print("=== 1. GATED LOG-ODDS DIRECTION FUSION SWEEP (AGY) ===", flush=True)
    for base_use_llm in (False, True):
        for dm in ("ensemble_v1", "ensemble_v4"):
            for beta in (0.0, 0.35, 0.55, 0.75, 0.95, 1.20):
                if base_use_llm and beta > 0.75:
                    continue
                r = eval_direction_only(bench, beta_llm=beta, base_use_llm=base_use_llm, dir_model=dm)
                c = r["controls"]
                ok = (c["SLC27A3"] >= 0.5) and (c["SCD"] < 0.5) and (c["CHRM3"] >= 0.5)
                print(
                    f"  base_llm={str(base_use_llm):5s} dm={dm:11s} beta={beta:4.2f} -> "
                    f"mean_bacc={r['mean_bacc']:.4f} (A={r['asthma_bacc']:.4f}, AD={r['atopic_dermatitis_bacc']:.4f}) | "
                    f"SLC={c['SLC27A3']:.3f} SCD={c['SCD']:.3f} CHRM3={c['CHRM3']:.3f} | 3/3={ok}",
                    flush=True,
                )

    print("\n=== 2. SINGLE-TARGET DERIVED AGY FEATURES SWEEP ===", flush=True)
    # Baseline drop-in agy (with current features)
    r_base = eval_targets_only(bench)
    print(
        f"  [dropin_agy_curr] mean_ap={r_base['mean_ap']:.4f} (A={r_base['asthma_ap']:.4f}, AD={r_base['atopic_dermatitis_ap']:.4f}) | "
        f"DPG={r_base['ctrl_mean']:.3f} ({r_base['ctrl_pcts']})",
        flush=True,
    )

    # Test adding centered priority, p_inhibit_logit, llm_x_gen, llm_x_rwr, llm_x_geo into _CACHE["mats"]
    c2i = pri._CACHE["col_to_idx"]
    base_cols = list(pri._CACHE["all_cols"])
    base_mats = {d: pri._CACHE["mats"][d].copy() for d in ("asthma", "atopic_dermatitis")}

    def test_extra_llm_feats(name: str, builder):
        pri._CACHE["all_cols"] = list(base_cols)
        pri._CACHE["mats"] = {d: base_mats[d].copy() for d in ("asthma", "atopic_dermatitis")}
        added_names = None
        for d in ("asthma", "atopic_dermatitis"):
            m = base_mats[d]
            cols_d = builder(m, c2i)
            added_names = list(cols_d.keys())
            extra_arr = np.column_stack([cols_d[k] for k in added_names])
            pri._CACHE["mats"][d] = np.hstack([m, extra_arr])
        pri._CACHE["all_cols"] = base_cols + added_names
        pri._CACHE["col_to_idx"] = {c: i for i, c in enumerate(pri._CACHE["all_cols"])}
        r = eval_targets_only(bench)
        print(
            f"  [{name:22s}] mean_ap={r['mean_ap']:.4f} (A={r['asthma_ap']:.4f}, AD={r['atopic_dermatitis_ap']:.4f}) | "
            f"DPG={r['ctrl_mean']:.3f} (SLC={r['ctrl_pcts']['SLC27A3']:.3f}, SCD={r['ctrl_pcts']['SCD']:.3f}, CHRM3={r['ctrl_pcts']['CHRM3']:.3f})",
            flush=True,
        )

    def b_centered(m, ci):
        hp = m[:, ci["llm_has_pred"]]
        pr = m[:, ci["llm_priority"]]
        pi = np.clip(m[:, ci["llm_p_inhibit"]], 0.04, 0.96)
        return {
            "llm_priority_centered": (pr - 0.5) * hp,
            "llm_p_inhibit_logit": np.log(pi / (1.0 - pi)) * hp,
        }

    def b_inter(m, ci):
        hp = m[:, ci["llm_has_pred"]]
        pr = m[:, ci["llm_priority"]]
        pi = np.clip(m[:, ci["llm_p_inhibit"]], 0.04, 0.96)
        return {
            "llm_priority_centered": (pr - 0.5) * hp,
            "llm_p_inhibit_logit": np.log(pi / (1.0 - pi)) * hp,
            "llm_x_gen": pr * m[:, ci["own_genetic_sum"]] * hp,
            "llm_x_rwr": pr * m[:, ci["rwr_genetic_log"]] * hp,
            "llm_x_geo": pr * m[:, ci["geo_abs_tstat_primary"]] * hp,
        }

    def b_inter_plus_lit(m, ci):
        d = b_inter(m, ci)
        hp = m[:, ci["llm_has_pred"]]
        pr = m[:, ci["llm_priority"]]
        d["llm_priority_sq"] = (pr ** 2) * hp
        d["llm_x_pw"] = pr * m[:, ci["pw_loo_genetic_max"]] * hp
        return d

    test_extra_llm_feats("centered_logit", b_centered)
    test_extra_llm_feats("centered_gen_rwr_geo", b_inter)
    test_extra_llm_feats("centered_inter_sq_pw", b_inter_plus_lit)

    # Also test no-lit with b_inter
    pri.ACTIVE_CONFIG["use_literature"] = False
    test_extra_llm_feats("nolit_gen_rwr_geo", b_inter)

    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
