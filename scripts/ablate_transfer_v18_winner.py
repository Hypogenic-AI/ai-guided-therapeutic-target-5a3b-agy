"""
Transfer v18: Fast paired 5-seed verification of top de-fingerprinted RF+ET PoE architectures
(sharing per-seed base expert fits for exact paired comparison and ~3-min total runtime).

Evaluates across ALL 4 training scopes (src_assoc, union, full_genome, sub10x) x
3 test universes (tgt_assoc, union, full_genome), plus runtime per single call.
Runs strictly on DSI Slurm.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

EV_NL = list(pri.TRANSFER_DISEASE_NOLIT_COLS)
EV_NL_G = EV_NL + ["guney_dist_nearest"]
LIT_LITE = list(pri.TRANSFER_DISEASE_LIT_LITE_COLS)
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


def build_views() -> Dict[str, object]:
    pri._load_feature_store()
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]
    bc2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    bmats: Dict[str, np.ndarray] = pri._CACHE["mats"]

    derived_names = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    req_base = sorted(
        (set(EV_NL_G) | set(LIT_LITE) | set(TRACT_COARSE10) | set(INTER_NL) | set(INTER_LL) | {"nbr_lit_max"})
        - set(derived_names)
    )
    cols = req_base + derived_names
    c2i = {c: i for i, c in enumerate(cols)}
    views: Dict[str, Dict[str, np.ndarray]] = {"spz": {}, "spz_d_tail": {}}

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
    store = build_views()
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

    def make_sw(y: np.ndarray, alpha: float) -> Tuple[np.ndarray | None, float]:
        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        if alpha <= 0.0:
            return None, n_pos / float(len(y))
        w_pos = (n_neg / float(n_pos)) ** alpha
        sw = np.where(y == 1, w_pos, 1.0).astype(np.float64)
        pi_eff = (n_pos * w_pos) / (n_pos * w_pos + n_neg)
        return sw, float(pi_eff)

    def adapt_leaf(y: np.ndarray) -> int:
        n_pos = max(1, int(np.sum(y == 1)))
        ml = max(10, min(45, int(round(len(y) / max(n_pos * 1.5, 1.0)))))
        return min(ml, max(1, len(y) // 4))

    def fit_tree(kind: str, s: str, t: str, tg: List[str], y: np.ndarray, eg: List[str], cols: List[str],
                 vn: str, d: int, alpha: float, n_est: int, seed: int) -> Tuple[np.ndarray, float]:
        sw, pi_eff = make_sw(y, alpha)
        ml = adapt_leaf(y)
        Xtr, Xte = get_X(vn, s, tg, cols), get_X(vn, t, eg, cols)
        if kind == "RF":
            clf = RandomForestClassifier(
                n_estimators=n_est, max_depth=d, min_samples_leaf=ml,
                max_features="sqrt", random_state=seed, n_jobs=1,
            )
        else:
            clf = ExtraTreesClassifier(
                n_estimators=n_est, max_depth=d, min_samples_leaf=ml,
                max_features="sqrt", random_state=seed, n_jobs=1,
            )
        clf.fit(Xtr, y, sample_weight=sw)
        return clf.predict_proba(Xte)[:, 1], pi_eff

    NL_C10 = EV_NL + TRACT_COARSE10 + INTER_NL
    NL_C10_G = EV_NL_G + TRACT_COARSE10 + INTER_NL
    LL_C10 = NL_C10 + LIT_LITE + INTER_LL
    LL_C10_G = NL_C10_G + LIT_LITE + INTER_LL

    # Shared base experts (240 trees each -> fast & clean!)
    EXPERTS = {
        "rf_nl_dt_d8":  ("RF", NL_C10,   "spz_d_tail", 8, 0.75, 240, 42),
        "rf_nl_dt_d6":  ("RF", NL_C10,   "spz_d_tail", 6, 1.00, 240, 137),
        "rf_nl_sp_d7":  ("RF", NL_C10,   "spz",        7, 0.75, 240, 2024),
        "et_nl_dt_d8":  ("ET", NL_C10,   "spz_d_tail", 8, 0.50, 280, 42),
        "et_nl_sp_d8":  ("ET", NL_C10,   "spz",        8, 0.50, 280, 137),
        "et_nl_sp_d7":  ("ET", NL_C10,   "spz",        7, 0.50, 280, 77),
        "rf_ll_dt_d7":  ("RF", LL_C10,   "spz_d_tail", 7, 0.75, 240, 55),
        "et_ll_dt_d8":  ("ET", LL_C10,   "spz_d_tail", 8, 0.50, 280, 99),
        "et_ev_dt_d7":  ("ET", EV_NL,    "spz_d_tail", 7, 0.50, 240, 7),
        "rf_nlg_dt_d8": ("RF", NL_C10_G, "spz_d_tail", 8, 0.75, 240, 42),
        "rf_nlg_dt_d6": ("RF", NL_C10_G, "spz_d_tail", 6, 1.00, 240, 137),
        "rf_nlg_sp_d7": ("RF", NL_C10_G, "spz",        7, 0.75, 240, 2024),
        "et_nlg_dt_d8": ("ET", NL_C10_G, "spz_d_tail", 8, 0.50, 280, 42),
        "et_nlg_sp_d8": ("ET", NL_C10_G, "spz",        8, 0.50, 280, 137),
        "rf_llg_dt_d7": ("RF", LL_C10_G, "spz_d_tail", 7, 0.75, 240, 55),
        "et_llg_dt_d8": ("ET", LL_C10_G, "spz_d_tail", 8, 0.50, 280, 99),
    }

    SEEDS = (0, 100, 200, 300, 400)
    # Cache: cache[seed_off][tr_sc][tag][ename] = (p, pi_eff)
    cache: Dict[int, Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, float]]]]] = {}
    t_fit_start = time.time()
    for s_off in SEEDS:
        cache[s_off] = {}
        for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
            cache[s_off][tr_sc] = {}
            for src, tgt, tag in [("asthma", "atopic_dermatitis", "a2ad"), ("atopic_dermatitis", "asthma", "ad2a")]:
                tg, y = train_sets[(src, tr_sc)]
                cache[s_off][tr_sc][tag] = {}
                for ename, (kind, cols, vn, d, alpha, n_est, bseed) in EXPERTS.items():
                    cache[s_off][tr_sc][tag][ename] = fit_tree(
                        kind, src, tgt, tg, y, te_all, cols, vn, d, alpha, n_est, bseed + s_off
                    )
        print(f"Fitted seed_offset={s_off} in {time.time() - t_fit_start:.1f}s total", flush=True)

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

    BLENDS = {
        "W1_NL_C10_5exp_loglr": [
            ("rf_nl_dt_d8", 0.24), ("rf_nl_dt_d6", 0.18), ("rf_nl_sp_d7", 0.18),
            ("et_nl_dt_d8", 0.20), ("et_nl_sp_d8", 0.20),
        ],
        "W1b_NL_C10_d7et_5exp": [
            ("rf_nl_dt_d8", 0.24), ("rf_nl_dt_d6", 0.18), ("rf_nl_sp_d7", 0.18),
            ("et_nl_dt_d8", 0.20), ("et_nl_sp_d7", 0.20),
        ],
        "W2_NL_C10_LL08_7exp": [
            ("rf_nl_dt_d8", 0.22), ("rf_nl_dt_d6", 0.17), ("rf_nl_sp_d7", 0.17),
            ("et_nl_dt_d8", 0.18), ("et_nl_sp_d8", 0.18),
            ("rf_ll_dt_d7", 0.04), ("et_ll_dt_d8", 0.04),
        ],
        "W2b_NL_C10_d7et_LL08": [
            ("rf_nl_dt_d8", 0.22), ("rf_nl_dt_d6", 0.17), ("rf_nl_sp_d7", 0.17),
            ("et_nl_dt_d8", 0.18), ("et_nl_sp_d7", 0.18),
            ("rf_ll_dt_d7", 0.04), ("et_ll_dt_d8", 0.04),
        ],
        "W3_NL_C10_LL08_EV03": [
            ("rf_nl_dt_d8", 0.21), ("rf_nl_dt_d6", 0.16), ("rf_nl_sp_d7", 0.16),
            ("et_nl_dt_d8", 0.18), ("et_nl_sp_d8", 0.18),
            ("rf_ll_dt_d7", 0.04), ("et_ll_dt_d8", 0.04),
            ("et_ev_dt_d7", 0.03),
        ],
        "W3b_NL_C10_EV03_nolit": [
            ("rf_nl_dt_d8", 0.23), ("rf_nl_dt_d6", 0.18), ("rf_nl_sp_d7", 0.18),
            ("et_nl_dt_d8", 0.19), ("et_nl_sp_d8", 0.19),
            ("et_ev_dt_d7", 0.03),
        ],
        "W4_NL_C10G_LL08_7exp": [
            ("rf_nlg_dt_d8", 0.22), ("rf_nlg_dt_d6", 0.17), ("rf_nlg_sp_d7", 0.17),
            ("et_nlg_dt_d8", 0.18), ("et_nlg_sp_d8", 0.18),
            ("rf_llg_dt_d7", 0.04), ("et_llg_dt_d8", 0.04),
        ],
        "W4b_NL_C10G_5exp_nolit": [
            ("rf_nlg_dt_d8", 0.24), ("rf_nlg_dt_d6", 0.18), ("rf_nlg_sp_d7", 0.18),
            ("et_nlg_dt_d8", 0.20), ("et_nlg_sp_d8", 0.20),
        ],
        "W5_NL_C10_LL12_7exp": [
            ("rf_nl_dt_d8", 0.21), ("rf_nl_dt_d6", 0.16), ("rf_nl_sp_d7", 0.16),
            ("et_nl_dt_d8", 0.18), ("et_nl_sp_d8", 0.17),
            ("rf_ll_dt_d7", 0.06), ("et_ll_dt_d8", 0.06),
        ],
        "W6_NL_C10_LL08_EV05": [
            ("rf_nl_dt_d8", 0.21), ("rf_nl_dt_d6", 0.15), ("rf_nl_sp_d7", 0.15),
            ("et_nl_dt_d8", 0.18), ("et_nl_sp_d8", 0.18),
            ("rf_ll_dt_d7", 0.04), ("et_ll_dt_d8", 0.04),
            ("et_ev_dt_d7", 0.05),
        ],
    }

    print("\n" + "=" * 140)
    print("5-SEED PAIRED MULTI-REGIME COMPARISON OF TOP CANDIDATES (log_lr PoE)")
    print("=" * 140)
    for bname, wlist in BLENDS.items():
        wsum = sum(w for _, w in wlist)
        m6h_s, m9_s, a2ad_s, ad2a_s = [], [], [], []
        st_s, su_s, uu_s, gg_s, sub_s = [], [], [], [], []
        fp_sa, fp_sad, fp_ga, fp_gad = [], [], [], []
        s0_scopes = None
        for s_off in SEEDS:
            by_scope = {}
            for tr_sc in ("src_assoc", "union", "full_genome", "sub10x"):
                sdir = {}
                for tag in ("a2ad", "ad2a"):
                    acc = np.zeros(len(te_all), dtype=np.float64)
                    for ename, w in wlist:
                        p, pi_eff = cache[s_off][tr_sc][tag][ename]
                        acc += (w / wsum) * np.log(np.clip(p, 1e-4, 1.0) / max(pi_eff, 1e-4))
                    sdir[tag] = np.exp(acc)
                by_scope[tr_sc] = score_preds_dict(sdir)
            if s0_scopes is None:
                s0_scopes = by_scope
            m9_s.append(float(np.mean([
                by_scope[tr][f"mean_{te}_ap"] for tr in ("src_assoc", "union", "full_genome") for te in ("tgt_assoc", "union", "full_genome")
            ])))
            m6h_s.append(float(np.mean([
                by_scope[tr][f"mean_{te}_ap"] for tr in ("src_assoc", "union", "full_genome") for te in ("union", "full_genome")
            ])))
            a2ad_s.append(float(np.mean([
                by_scope[tr][f"a2ad_{te}_ap"] for tr in ("src_assoc", "union", "full_genome") for te in ("union", "full_genome")
            ])))
            ad2a_s.append(float(np.mean([
                by_scope[tr][f"ad2a_{te}_ap"] for tr in ("src_assoc", "union", "full_genome") for te in ("union", "full_genome")
            ])))
            st_s.append(by_scope["src_assoc"]["mean_tgt_assoc_ap"])
            su_s.append(by_scope["src_assoc"]["mean_union_ap"])
            uu_s.append(by_scope["union"]["mean_union_ap"])
            gg_s.append(by_scope["full_genome"]["mean_full_genome_ap"])
            sub_s.append(by_scope["sub10x"]["mean_union_ap"])
            fp_sa.append(by_scope["src_assoc"]["a2ad_fp50"])
            fp_sad.append(by_scope["src_assoc"]["ad2a_fp50"])
            fp_ga.append(by_scope["full_genome"]["a2ad_fp50"])
            fp_gad.append(by_scope["full_genome"]["ad2a_fp50"])

        print(
            f"{bname:24s} | m6h={np.mean(m6h_s):.4f}±{np.std(m6h_s):.4f} "
            f"(A2AD={np.mean(a2ad_s):.4f}/AD2A={np.mean(ad2a_s):.4f}) | m9={np.mean(m9_s):.4f} | "
            f"src(t={np.mean(st_s):.4f},u={np.mean(su_s):.4f}) u2u={np.mean(uu_s):.4f} g2g={np.mean(gg_s):.4f} sub={np.mean(sub_s):.4f} | "
            f"fp=({np.mean(fp_sa):.2f}/{np.mean(fp_sad):.2f}|{np.mean(fp_ga):.2f}/{np.mean(fp_gad):.2f})",
            flush=True,
        )
        assert s0_scopes is not None
        for tr_sc in ("src_assoc", "union", "full_genome"):
            b = s0_scopes[tr_sc]
            print(
                f"   seed0 {tr_sc:11s} -> "
                f"tgt={b['mean_tgt_assoc_ap']:.4f}({b['a2ad_tgt_assoc_ap']:.4f}/{b['ad2a_tgt_assoc_ap']:.4f}) | "
                f"uni={b['mean_union_ap']:.4f}({b['a2ad_union_ap']:.4f}/{b['ad2a_union_ap']:.4f}) | "
                f"gen={b['mean_full_genome_ap']:.4f}({b['a2ad_full_genome_ap']:.4f}/{b['ad2a_full_genome_ap']:.4f}) | "
                f"au_u=({b['a2ad_union_au']:.3f}/{b['ad2a_union_au']:.3f}) fp=({b['a2ad_fp50']:.2f}/{b['ad2a_fp50']:.2f})",
                flush=True,
            )

    print(f"\n[Done] Transfer v18 paired 5-seed check completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
