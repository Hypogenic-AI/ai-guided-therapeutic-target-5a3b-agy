"""Fast, parallel offline ablation & hyperparameter sweep for score_target_pairs.

Evaluates on per-disease hard-negative stress tests (Asthma, AD, Mean):
  - hard_clin10x_td (multi-seed TD)
  - hard_clin20x_td (multi-seed TD)
  - hard_pool10x_td (multi-seed TD)
  - hard_clin10x_strat
  - hard_pool10x_strat
  - easy_univ_5x_strat
Primary selection metric: mean of hard-negative TD + stratified AUPRCs,
with explicit per-disease Asthma and Atopic Dermatitis breakdown.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler
from sklearn.svm import SVC

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src.local_eval import build_benchmark_data
from src import prioritizer as pri

_GLOBAL_CACHE: Dict[Tuple[str, str], Tuple[List[Tuple[str, str]], np.ndarray, Dict[str, np.ndarray]]] = {}


def build_extra_cache() -> Dict[str, object]:
    """Precompute lightweight sparse matrices for degree-corrected PPI & IC-weighted Reactome (<0.2s)."""
    pri._load_pair_cache()
    npz = np.load(pri.FEAT_DIR / "pair_graph_cache.npz", allow_pickle=True)
    p_genes = [str(g) for g in npz["genes"]]
    n = len(p_genes)

    adj: sparse.csr_matrix = pri._CACHE["adj"]  # type: ignore[assignment]
    deg_arr: np.ndarray = pri._CACHE["deg_arr"]  # type: ignore[assignment]
    adj_bin = (adj > 0).astype(np.float32).tocsr()
    two_m = float(adj.nnz)
    sum_deg2 = float(np.sum(deg_arr.astype(np.float64) ** 2))
    inv_deg = np.where(deg_arr > 0, 1.0 / np.maximum(deg_arr, 1.0), 0.0).astype(np.float32)

    # Disease RWR-weighted 2-hop bridge matrices (scaled by n so mean RWR = 1.0)
    rwr_scaled: Dict[str, np.ndarray] = {}
    adj_rwr_left: Dict[str, sparse.csr_matrix] = {}
    adj_bin_rwr_left: Dict[str, sparse.csr_matrix] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        rwr = npz[f"rwr_gen_{dis}"].astype(np.float32)
        scale = float(n) if float(rwr.sum()) > 0 else 1.0
        rs = (rwr * scale).astype(np.float32)
        rwr_scaled[dis] = rs
        w_node = (rs * inv_deg).astype(np.float32)
        adj_rwr_left[dis] = (adj @ sparse.diags(w_node)).tocsr()
        adj_bin_rwr_left[dis] = (adj_bin @ sparse.diags(w_node)).tocsr()

    # IC-weighted Reactome matrices
    pw_sizes = npz["pw_sizes"].astype(np.float32)
    ic_p = (-np.log(np.clip(pw_sizes / float(n), 1e-9, 1.0))).astype(np.float32)
    max_ic_global = float(np.max(ic_p)) if len(ic_p) else 1.0

    pw_mat = sparse.csr_matrix(
        (npz["pw_data"].astype(np.float32), npz["pw_indices"], npz["pw_indptr"]),
        shape=(n, len(pw_sizes)),
    )
    pw_bin = (pw_mat > 0).astype(np.float32).tocsr()
    pw_ic = (pw_bin @ sparse.diags(ic_p)).tocsr()
    pw_ic_sum = np.asarray(pw_ic.sum(axis=1)).ravel().astype(np.float32)
    pw_ic_max = np.asarray(pw_ic.max(axis=1).toarray()).ravel().astype(np.float32)
    pw_ic_l2 = np.sqrt(np.asarray(pw_ic.multiply(pw_ic).sum(axis=1)).ravel()).astype(np.float32)
    pw_ic_norm = (
        sparse.diags(np.where(pw_ic_l2 > 0, 1.0 / np.maximum(pw_ic_l2, 1e-8), 0.0)) @ pw_ic
    ).tocsr()

    return {
        "adj_bin": adj_bin,
        "two_m": two_m,
        "sum_deg2": sum_deg2,
        "rwr_scaled": rwr_scaled,
        "adj_rwr_left": adj_rwr_left,
        "adj_bin_rwr_left": adj_bin_rwr_left,
        "ic_p": ic_p,
        "max_ic_global": max_ic_global,
        "pw_bin": pw_bin,
        "pw_ic": pw_ic,
        "pw_ic_sum": pw_ic_sum,
        "pw_ic_max": pw_ic_max,
        "pw_ic_norm": pw_ic_norm,
    }


def extract_pair_blocks(
    disease: str, pairs: Sequence[Tuple[str, str]], extra: Dict[str, object]
) -> Dict[str, np.ndarray]:
    """Extract existing 66 features + new vectorized relational/IC/bio blocks + unsup_v1/v2."""
    X_base, u_v1 = pri._pair_feature_matrix(disease, pairs)
    dis = pri._normalize_disease(disease)
    p_g2i: Dict[str, int] = pri._CACHE["p_g2i"]  # type: ignore[assignment]
    g2i: Dict[str, int] = pri._CACHE["gene_to_idx"]  # type: ignore[assignment]
    c2i: Dict[str, int] = pri._CACHE["col_to_idx"]  # type: ignore[assignment]
    mat: np.ndarray = pri._CACHE["mats"][dis]  # type: ignore[index]
    unsup = pri._CACHE["unsup_scores"][dis]  # type: ignore[index]

    adj_norm: sparse.csr_matrix = pri._CACHE["adj_norm"]  # type: ignore[assignment]
    deg_arr: np.ndarray = pri._CACHE["deg_arr"]  # type: ignore[assignment]
    hpa_comp: np.ndarray = pri._CACHE["hpa_comp"]  # type: ignore[assignment]

    adj_bin: sparse.csr_matrix = extra["adj_bin"]  # type: ignore[assignment]
    two_m: float = float(extra["two_m"])
    sum_deg2: float = float(extra["sum_deg2"])
    rwr_scaled: np.ndarray = extra["rwr_scaled"][dis]  # type: ignore[index]
    adj_rwr_left: sparse.csr_matrix = extra["adj_rwr_left"][dis]  # type: ignore[index]
    adj_bin_rwr_left: sparse.csr_matrix = extra["adj_bin_rwr_left"][dis]  # type: ignore[index]
    pw_bin: sparse.csr_matrix = extra["pw_bin"]  # type: ignore[assignment]
    pw_ic: sparse.csr_matrix = extra["pw_ic"]  # type: ignore[assignment]
    pw_ic_sum: np.ndarray = extra["pw_ic_sum"]  # type: ignore[assignment]
    pw_ic_max: np.ndarray = extra["pw_ic_max"]  # type: ignore[assignment]
    pw_ic_norm: sparse.csr_matrix = extra["pw_ic_norm"]  # type: ignore[assignment]
    max_ic_global: float = float(extra["max_ic_global"])

    n_p = len(pairs)
    ia_list = [p_g2i.get(str(ga)) for ga, _ in pairs]
    ib_list = [p_g2i.get(str(gb)) for _, gb in pairs]
    valid_pos = [k for k, (ia, ib) in enumerate(zip(ia_list, ib_list)) if ia is not None and ib is not None]

    # Block 1: Degree-corrected PPI & disease-RWR bridging (6 features)
    a_norm_1hop = np.zeros(n_p, dtype=np.float64)
    cn_pmi = np.zeros(n_p, dtype=np.float64)
    cn_z = np.zeros(n_p, dtype=np.float64)
    cn_cm_pmi = np.zeros(n_p, dtype=np.float64)
    rwr_bridge_w = np.zeros(n_p, dtype=np.float64)
    rwr_bridge_u = np.zeros(n_p, dtype=np.float64)

    # Block 2: IC-weighted Reactome specificity (7 features)
    pw_ic_cos = np.zeros(n_p, dtype=np.float64)
    pw_ic_jacc = np.zeros(n_p, dtype=np.float64)
    pw_resnik = np.zeros(n_p, dtype=np.float64)
    pw_lin = np.zeros(n_p, dtype=np.float64)
    pw_ic_mean_sh = np.zeros(n_p, dtype=np.float64)
    pw_ov_ic_pen = np.zeros(n_p, dtype=np.float64)
    pw_ic_conv_div = np.zeros(n_p, dtype=np.float64)

    if valid_pos:
        ia_v = np.array([min(ia_list[k], ib_list[k]) for k in valid_pos], dtype=np.int32)
        ib_v = np.array([max(ia_list[k], ib_list[k]) for k in valid_pos], dtype=np.int32)

        a_norm_1hop[valid_pos] = np.asarray(adj_norm[ia_v, ib_v]).ravel()
        shared_cnt = np.asarray(adj_bin[ia_v].multiply(adj_bin[ib_v]).sum(axis=1)).ravel().astype(np.float64)
        da_deg = deg_arr[ia_v].astype(np.float64)
        db_deg = deg_arr[ib_v].astype(np.float64)
        exp_simple = (da_deg * db_deg) / max(two_m, 1.0)
        exp_cm = (da_deg * db_deg * sum_deg2) / max(two_m * two_m, 1.0)
        cn_pmi[valid_pos] = np.log((shared_cnt + 0.5) / (exp_simple + 0.5))
        cn_z[valid_pos] = np.clip((shared_cnt - exp_simple) / np.sqrt(exp_simple + 1.0), -10.0, 25.0)
        cn_cm_pmi[valid_pos] = np.log((shared_cnt + 0.5) / (exp_cm + 0.5))

        adj: sparse.csr_matrix = pri._CACHE["adj"]  # type: ignore[assignment]
        rwr_bw = np.asarray(adj_rwr_left[ia_v].multiply(adj[ib_v]).sum(axis=1)).ravel()
        rwr_bu = np.asarray(adj_bin_rwr_left[ia_v].multiply(adj_bin[ib_v]).sum(axis=1)).ravel()
        rwr_bridge_w[valid_pos] = np.log1p(np.maximum(0.0, rwr_bw))
        rwr_bridge_u[valid_pos] = np.log1p(np.maximum(0.0, rwr_bu))

        pw_ic_cos[valid_pos] = np.asarray(pw_ic_norm[ia_v].multiply(pw_ic_norm[ib_v]).sum(axis=1)).ravel()
        sh_mat = pw_bin[ia_v].multiply(pw_ic[ib_v])
        sh_sum = np.asarray(sh_mat.sum(axis=1)).ravel().astype(np.float64)
        sh_cnt = np.asarray((sh_mat > 0).sum(axis=1)).ravel().astype(np.float64)
        sh_max = np.asarray(sh_mat.max(axis=1).toarray()).ravel().astype(np.float64)
        denom_j = pw_ic_sum[ia_v].astype(np.float64) + pw_ic_sum[ib_v].astype(np.float64) - sh_sum
        denom_l = pw_ic_max[ia_v].astype(np.float64) + pw_ic_max[ib_v].astype(np.float64)

        pw_ic_jacc[valid_pos] = np.where(denom_j > 1e-8, sh_sum / np.maximum(denom_j, 1e-8), 0.0)
        pw_resnik[valid_pos] = sh_max / max(max_ic_global, 1e-8)
        pw_lin[valid_pos] = np.where(denom_l > 1e-8, 2.0 * sh_max / np.maximum(denom_l, 1e-8), 0.0)
        pw_ic_mean_sh[valid_pos] = np.where(sh_cnt > 0, (sh_sum / np.maximum(sh_cnt, 1.0)) / max(max_ic_global, 1e-8), 0.0)

        pw_ov_all_v = X_base[valid_pos, 28]
        sp_jacc_v = X_base[valid_pos, 35]
        pw_ov_ic_pen[valid_pos] = pw_ov_all_v * pw_resnik[valid_pos]
        pw_ic_conv_div[valid_pos] = pw_resnik[valid_pos] * (1.0 - sp_jacc_v)

    # Block 3: Unsupervised direction & modality / expression compatibility (9 features)
    uniq_genes = sorted({g for p in pairs for g in p})
    dir_prior_map = dict(zip(uniq_genes, pri._unsupervised_direction_prior(dis, uniq_genes)))
    epi_col = 0 if dis == "asthma" else 1
    idx_lfc = c2i["geo_lfc_primary"]
    idx_abs_lfc = c2i["geo_abs_lfc_primary"]
    idx_sm = c2i["intrinsic_sm_score"]
    idx_ab = c2i["intrinsic_ab_score"]

    p_both_act = np.zeros(n_p, dtype=np.float64)
    opp_x_epi_imm = np.zeros(n_p, dtype=np.float64)
    opp_x_comp_gain = np.zeros(n_p, dtype=np.float64)
    bar_act_x_imm_inh = np.zeros(n_p, dtype=np.float64)
    geo_min_abs_lfc = np.zeros(n_p, dtype=np.float64)
    geo_lfc_prod = np.zeros(n_p, dtype=np.float64)
    rwr_geom = np.zeros(n_p, dtype=np.float64)
    sm_x_ab_max = np.zeros(n_p, dtype=np.float64)
    sm_x_ab_sum = np.zeros(n_p, dtype=np.float64)
    u_nolit_min = np.zeros(n_p, dtype=np.float64)
    u_nolit_diff = np.zeros(n_p, dtype=np.float64)

    for k, (ga, gb) in enumerate(pairs):
        sa, sb = str(ga), str(gb)
        da = dir_prior_map.get(sa, 0.5)
        db = dir_prior_map.get(sb, 0.5)
        p_opp = da * (1.0 - db) + (1.0 - da) * db
        p_both_act[k] = (1.0 - da) * (1.0 - db)

        opp_x_epi_imm[k] = p_opp * X_base[k, 41]
        opp_x_comp_gain[k] = p_opp * X_base[k, 39]

        ia, ib = ia_list[k], ib_list[k]
        if ia is not None and ib is not None:
            ca, cb = hpa_comp[ia], hpa_comp[ib]
            epi_a, epi_b = float(ca[epi_col]), float(cb[epi_col])
            imm_a = float(max(ca[2], ca[3], ca[4]))
            imm_b = float(max(cb[2], cb[3], cb[4]))
            bar_act_x_imm_inh[k] = (1.0 - da) * epi_a * db * imm_b + (1.0 - db) * epi_b * da * imm_a
            ra, rb = float(rwr_scaled[ia]), float(rwr_scaled[ib])
            rwr_geom[k] = float(np.log1p(np.sqrt(max(0.0, ra) * max(0.0, rb))))

        ga_i, gb_i = g2i.get(sa), g2i.get(sb)
        if ga_i is not None and gb_i is not None:
            lfc_a, lfc_b = float(mat[ga_i, idx_lfc]), float(mat[gb_i, idx_lfc])
            al_a, al_b = float(mat[ga_i, idx_abs_lfc]), float(mat[gb_i, idx_abs_lfc])
            geo_min_abs_lfc[k] = min(al_a, al_b)
            geo_lfc_prod[k] = lfc_a * lfc_b
            sm_a, sm_b = float(mat[ga_i, idx_sm]), float(mat[gb_i, idx_sm])
            ab_a, ab_b = float(mat[ga_i, idx_ab]), float(mat[gb_i, idx_ab])
            sm_x_ab_max[k] = max(sm_a * ab_b, ab_a * sm_b)
            sm_x_ab_sum[k] = sm_a * ab_b + ab_a * sm_b
            un_a, un_b = float(unsup["all_nolit"][ga_i]), float(unsup["all_nolit"][gb_i])
            u_nolit_min[k] = min(un_a, un_b)
            u_nolit_diff[k] = abs(un_a - un_b)

    B_deg_ppi = np.column_stack([a_norm_1hop, cn_pmi, cn_z, cn_cm_pmi, rwr_bridge_w, rwr_bridge_u])
    B_ic_pw = np.column_stack([pw_ic_cos, pw_ic_jacc, pw_resnik, pw_lin, pw_ic_mean_sh, pw_ov_ic_pen, pw_ic_conv_div])
    B_dir_mod = np.column_stack([
        p_both_act, opp_x_epi_imm, opp_x_comp_gain, bar_act_x_imm_inh,
        geo_min_abs_lfc, geo_lfc_prod, rwr_geom, sm_x_ab_max, sm_x_ab_sum,
    ])
    B_nolit_marg = np.column_stack([u_nolit_min, u_nolit_diff])

    cn_pmi_pos = np.clip(cn_cm_pmi, 0.0, 5.0) / 5.0
    rwr_br_norm = np.clip(rwr_bridge_w, 0.0, 3.0) / 3.0
    diff2_norm = np.clip(X_base[:, 17] * 4.0, 0.0, 1.0)
    a1_norm = np.clip(a_norm_1hop * 6.0, 0.0, 1.0)
    pw_flag_cos = X_base[:, 52]
    pw_svd_pos = np.maximum(0.0, X_base[:, 31])
    u_v2 = (
        0.16 * pw_ic_cos
        + 0.14 * pw_resnik
        + 0.12 * pw_lin
        + 0.10 * pw_ov_ic_pen
        + 0.08 * pw_svd_pos
        + 0.08 * pw_flag_cos
        + 0.08 * a1_norm
        + 0.08 * diff2_norm
        + 0.08 * cn_pmi_pos
        + 0.08 * rwr_br_norm
    )

    return {
        "X_base": X_base,
        "B_deg_ppi": np.nan_to_num(B_deg_ppi, nan=0.0, posinf=0.0, neginf=0.0),
        "B_ic_pw": np.nan_to_num(B_ic_pw, nan=0.0, posinf=0.0, neginf=0.0),
        "B_dir_mod": np.nan_to_num(B_dir_mod, nan=0.0, posinf=0.0, neginf=0.0),
        "B_nolit_marg": np.nan_to_num(B_nolit_marg, nan=0.0, posinf=0.0, neginf=0.0),
        "u_v1": u_v1,
        "u_v2": u_v2,
    }


def assemble_features(blocks: Dict[str, np.ndarray], fset: str) -> Tuple[np.ndarray, np.ndarray]:
    Xb = blocks["X_base"]
    X_rel = Xb[:, 11:]
    X_marg11 = Xb[:, :11]
    u1, u2 = blocks["u_v1"], blocks["u_v2"]

    if fset == "F0_base":
        return Xb, u1
    if fset == "F1_deg_ppi":
        return np.hstack([Xb, blocks["B_deg_ppi"]]), u2
    if fset == "F2_ic_pw":
        return np.hstack([Xb, blocks["B_ic_pw"]]), u2
    if fset == "F3_dir_mod":
        return np.hstack([Xb, blocks["B_dir_mod"]]), u2
    if fset == "F4_all_new":
        return np.hstack([Xb, blocks["B_deg_ppi"], blocks["B_ic_pw"], blocks["B_dir_mod"]]), u2
    if fset == "F5_compact_nolit_marg":
        m_sub = np.hstack([blocks["B_nolit_marg"], X_marg11[:, [3, 6, 9]]])
        return np.hstack([m_sub, X_rel, blocks["B_deg_ppi"], blocks["B_ic_pw"], blocks["B_dir_mod"]]), u2
    if fset == "F6_floor_only_marg":
        m_sub = X_marg11[:, [0, 2, 3, 6]]
        return np.hstack([m_sub, X_rel, blocks["B_deg_ppi"], blocks["B_ic_pw"], blocks["B_dir_mod"]]), u2
    if fset == "F7_zero_marg":
        return np.hstack([X_rel, blocks["B_deg_ppi"], blocks["B_ic_pw"], blocks["B_dir_mod"]]), u2
    if fset == "F8_no_lit_marg":
        m_sub = np.hstack([blocks["B_nolit_marg"], X_marg11[:, 3:10]])
        return np.hstack([m_sub, X_rel, blocks["B_deg_ppi"], blocks["B_ic_pw"], blocks["B_dir_mod"]]), u2
    raise ValueError(f"Unknown fset: {fset}")


def compute_hub_weights(
    train_pairs: Sequence[Tuple[str, str]], y_train: np.ndarray, alpha: float
) -> Optional[np.ndarray]:
    if alpha <= 0.0:
        return None
    pos_cnt: Counter = Counter()
    for (a, b), y in zip(train_pairs, y_train):
        if y == 1:
            pos_cnt[a] += 1
            pos_cnt[b] += 1
    sw = np.ones(len(y_train), dtype=np.float64)
    pos_w = []
    pos_idx = []
    for i, ((a, b), y) in enumerate(zip(train_pairs, y_train)):
        if y == 1:
            ca = max(pos_cnt[a], 1)
            cb = max(pos_cnt[b], 1)
            w = float((ca * cb) ** (-alpha))
            pos_w.append(w)
            pos_idx.append(i)
    if pos_w:
        mean_pw = float(np.mean(pos_w))
        if mean_pw > 1e-12:
            for idx, w in zip(pos_idx, pos_w):
                sw[idx] = w / mean_pw
    return sw


def transform_features(X_tr: np.ndarray, X_te: np.ndarray, prep: str) -> Tuple[np.ndarray, np.ndarray]:
    if prep == "std":
        sc = StandardScaler()
        return np.clip(sc.fit_transform(X_tr), -6.0, 6.0), np.clip(sc.transform(X_te), -6.0, 6.0)
    if prep == "quantile":
        n_q = max(5, min(100, X_tr.shape[0]))
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=n_q, random_state=42)
        sc = StandardScaler()
        Z_tr = sc.fit_transform(np.clip(qt.fit_transform(X_tr), -5.0, 5.0))
        Z_te = sc.transform(np.clip(qt.transform(X_te), -5.0, 5.0))
        return np.clip(Z_tr, -5.0, 5.0), np.clip(Z_te, -5.0, 5.0)
    if prep == "yeo":
        std = np.std(X_tr, axis=0)
        keep = std > 1e-8
        Z_tr = np.zeros_like(X_tr, dtype=np.float64)
        Z_te = np.zeros_like(X_te, dtype=np.float64)
        if np.any(keep):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pt = PowerTransformer(method="yeo-johnson", standardize=True)
                Z_tr[:, keep] = np.clip(pt.fit_transform(X_tr[:, keep]), -6.0, 6.0)
                Z_te[:, keep] = np.clip(pt.transform(X_te[:, keep]), -6.0, 6.0)
        return Z_tr, Z_te
    raise ValueError(f"Unknown prep: {prep}")


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _inductive_std(tr_raw: np.ndarray, te_raw: np.ndarray) -> np.ndarray:
    mu = float(np.mean(tr_raw))
    sd = float(np.std(tr_raw))
    if sd < 1e-6 or not np.isfinite(sd):
        return np.zeros_like(te_raw, dtype=np.float64)
    return (te_raw - mu) / sd


def fit_predict_model(
    X_tr: np.ndarray,
    u_tr: np.ndarray,
    y_tr: np.ndarray,
    tr_pairs: Sequence[Tuple[str, str]],
    X_te: np.ndarray,
    u_te: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    kind = cfg["kind"]
    if kind == "unsup_only":
        return u_te

    include_u = cfg.get("include_u", True)
    if include_u:
        Xtr_full = np.column_stack([X_tr, u_tr])
        Xte_full = np.column_stack([X_te, u_te])
    else:
        Xtr_full = X_tr
        Xte_full = X_te

    prep = cfg.get("prep", "std")
    Z_tr, Z_te = transform_features(Xtr_full, Xte_full, prep)
    sw = compute_hub_weights(tr_pairs, y_tr, float(cfg.get("alpha", 0.0)))
    n_tr = len(y_tr)
    n_et = int(cfg.get("n_et", 180))

    if kind == "current_v5":
        min_leaf_tree = min(6, max(1, n_tr // 4))
        min_leaf_hgb = min(10, max(2, n_tr // 3))
        lr = LogisticRegression(C=0.06, max_iter=800, random_state=42).fit(Z_tr, y_tr, sample_weight=sw)
        et = ExtraTreesClassifier(
            n_estimators=260, max_depth=5, min_samples_leaf=min_leaf_tree,
            max_features="sqrt", random_state=42, n_jobs=1,
        ).fit(Xtr_full, y_tr, sample_weight=sw)
        rf = RandomForestClassifier(
            n_estimators=220, max_depth=5, min_samples_leaf=min_leaf_tree,
            max_features="sqrt", random_state=42, n_jobs=1,
        ).fit(Xtr_full, y_tr, sample_weight=sw)
        hgb = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.04, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=min_leaf_hgb, l2_regularization=12.0, max_features=0.55, random_state=42,
        ).fit(Xtr_full, y_tr, sample_weight=sw)
        p_ens = (
            0.40 * lr.predict_proba(Z_te)[:, 1]
            + 0.25 * et.predict_proba(Xte_full)[:, 1]
            + 0.20 * rf.predict_proba(Xte_full)[:, 1]
            + 0.15 * hgb.predict_proba(Xte_full)[:, 1]
        )
        return 0.94 * p_ens + 0.06 * u_te

    cw = cfg.get("class_weight", None)

    if kind == "single_lr":
        lr = LogisticRegression(C=cfg.get("C", 0.05), class_weight=cw, max_iter=800, random_state=42)
        lr.fit(Z_tr, y_tr, sample_weight=sw)
        return lr.decision_function(Z_te)

    if kind == "single_enet":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            lr = LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=cfg.get("l1_ratio", 0.25),
                C=cfg.get("C", 0.08), class_weight=cw, max_iter=500, random_state=42,
            )
            lr.fit(Z_tr, y_tr, sample_weight=sw)
        return lr.decision_function(Z_te)

    if kind == "single_svc":
        svc = SVC(kernel="rbf", C=cfg.get("C_svc", 1.0), gamma=cfg.get("gamma", "scale"), class_weight=cw)
        svc.fit(Z_tr, y_tr, sample_weight=sw)
        return svc.decision_function(Z_te)

    if kind == "single_nystroem":
        n_comp = min(cfg.get("n_comp", 120), max(5, n_tr - 1))
        gamma_val = 1.0 / max(Z_tr.shape[1], 1)
        nys = Nystroem(kernel="rbf", gamma=gamma_val, n_components=n_comp, random_state=42)
        K_tr = nys.fit_transform(Z_tr)
        K_te = nys.transform(Z_te)
        lr = LogisticRegression(C=cfg.get("C_nys", 0.25), class_weight=cw, max_iter=800, random_state=42)
        lr.fit(K_tr, y_tr, sample_weight=sw)
        return lr.decision_function(K_te)

    if kind == "single_et":
        ml = min(cfg.get("min_leaf", 12), max(1, n_tr // 4))
        et = ExtraTreesClassifier(
            n_estimators=n_et, max_depth=cfg.get("max_depth", 4), min_samples_leaf=ml,
            max_features="sqrt", class_weight=cw, random_state=42, n_jobs=1,
        )
        et.fit(Xtr_full, y_tr, sample_weight=sw)
        return _logit(et.predict_proba(Xte_full)[:, 1])

    if kind == "single_hgb":
        ml = min(cfg.get("min_leaf", 15), max(2, n_tr // 3))
        hgb = HistGradientBoostingClassifier(
            max_iter=cfg.get("max_iter", 80), learning_rate=0.04,
            max_depth=cfg.get("max_depth", 2), max_leaf_nodes=cfg.get("max_leaf", 4),
            min_samples_leaf=ml, l2_regularization=cfg.get("l2", 25.0),
            max_features=0.55, random_state=42,
        )
        hgb.fit(Xtr_full, y_tr, sample_weight=sw)
        return _logit(hgb.predict_proba(Xte_full)[:, 1])

    if kind == "smooth_ens":
        w_lr, w_rbf, w_et, w_hgb = cfg["weights"]
        w_u = float(cfg.get("w_u", 0.05))
        blend_mode = cfg.get("blend", "std_logit")

        scores_te: List[Tuple[float, np.ndarray, np.ndarray]] = []

        if w_lr > 0:
            lr = LogisticRegression(C=cfg.get("C_lr", 0.05), class_weight=cw, max_iter=800, random_state=42)
            lr.fit(Z_tr, y_tr, sample_weight=sw)
            if blend_mode == "prob":
                scores_te.append((w_lr, lr.predict_proba(Z_tr)[:, 1], lr.predict_proba(Z_te)[:, 1]))
            else:
                scores_te.append((w_lr, lr.decision_function(Z_tr), lr.decision_function(Z_te)))

        if w_rbf > 0:
            rbf_type = cfg.get("rbf_type", "svc")
            if rbf_type == "svc":
                svc = SVC(kernel="rbf", C=cfg.get("C_svc", 1.0), gamma=cfg.get("gamma", "scale"), class_weight=cw)
                svc.fit(Z_tr, y_tr, sample_weight=sw)
                d_tr = svc.decision_function(Z_tr)
                d_te = svc.decision_function(Z_te)
                if blend_mode == "prob":
                    d_tr = 1.0 / (1.0 + np.exp(-np.clip(d_tr, -10.0, 10.0)))
                    d_te = 1.0 / (1.0 + np.exp(-np.clip(d_te, -10.0, 10.0)))
                scores_te.append((w_rbf, d_tr, d_te))
            else:
                n_comp = min(cfg.get("n_comp", 120), max(5, n_tr - 1))
                gamma_val = 1.0 / max(Z_tr.shape[1], 1)
                nys = Nystroem(kernel="rbf", gamma=gamma_val, n_components=n_comp, random_state=42)
                K_tr = nys.fit_transform(Z_tr)
                K_te = nys.transform(Z_te)
                lr_k = LogisticRegression(C=cfg.get("C_nys", 0.25), class_weight=cw, max_iter=800, random_state=42)
                lr_k.fit(K_tr, y_tr, sample_weight=sw)
                if blend_mode == "prob":
                    scores_te.append((w_rbf, lr_k.predict_proba(K_tr)[:, 1], lr_k.predict_proba(K_te)[:, 1]))
                else:
                    scores_te.append((w_rbf, lr_k.decision_function(K_tr), lr_k.decision_function(K_te)))

        tree_Xtr = Z_tr if cfg.get("trees_on_Z", False) else Xtr_full
        tree_Xte = Z_te if cfg.get("trees_on_Z", False) else Xte_full

        if w_et > 0:
            ml_et = min(cfg.get("et_min_leaf", 12), max(1, n_tr // 4))
            et = ExtraTreesClassifier(
                n_estimators=n_et, max_depth=cfg.get("et_depth", 4), min_samples_leaf=ml_et,
                max_features="sqrt", class_weight=cw, random_state=42, n_jobs=1,
            )
            et.fit(tree_Xtr, y_tr, sample_weight=sw)
            p_tr = et.predict_proba(tree_Xtr)[:, 1]
            p_te = et.predict_proba(tree_Xte)[:, 1]
            if blend_mode == "prob":
                scores_te.append((w_et, p_tr, p_te))
            else:
                scores_te.append((w_et, _logit(p_tr), _logit(p_te)))

        if w_hgb > 0:
            ml_h = min(cfg.get("hgb_min_leaf", 15), max(2, n_tr // 3))
            hgb = HistGradientBoostingClassifier(
                max_iter=cfg.get("hgb_iter", 80), learning_rate=0.04,
                max_depth=cfg.get("hgb_depth", 2), max_leaf_nodes=cfg.get("hgb_leaves", 4),
                min_samples_leaf=ml_h, l2_regularization=cfg.get("hgb_l2", 25.0),
                max_features=0.55, random_state=42,
            )
            hgb.fit(tree_Xtr, y_tr, sample_weight=sw)
            p_tr = hgb.predict_proba(tree_Xtr)[:, 1]
            p_te = hgb.predict_proba(tree_Xte)[:, 1]
            if blend_mode == "prob":
                scores_te.append((w_hgb, p_tr, p_te))
            else:
                scores_te.append((w_hgb, _logit(p_tr), _logit(p_te)))

        out_s = np.zeros(len(X_te), dtype=np.float64)
        for w, s_tr, s_te in scores_te:
            if blend_mode == "std_logit":
                out_s += w * _inductive_std(s_tr, s_te)
            else:
                out_s += w * s_te

        if w_u > 0:
            if blend_mode == "std_logit":
                out_s = (1.0 - w_u) * out_s + w_u * _inductive_std(u_tr, u_te)
            else:
                out_s = (1.0 - w_u) * out_s + w_u * u_te
        return out_s

    raise ValueError(f"Unknown model kind: {kind}")


def _eval_worker(args: Tuple[str, str, dict, Tuple[int, ...]]) -> Tuple[str, Dict[str, float]]:
    name, fset, cfg, td_seeds = args
    raw_cache = _GLOBAL_CACHE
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
            pairs, y, blocks = raw_cache[(dis, bkey)]
            X, u = assemble_features(blocks, fset)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(pairs), dtype=float)
            for tr, te in skf.split(np.arange(len(pairs)), y):
                tr_p = [pairs[i] for i in tr]
                oof[te] = fit_predict_model(X[tr], u[tr], y[tr], tr_p, X[te], u[te], cfg)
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
                            tr_p = [pairs[i] for i in tr_idx]
                            oof_td[te_idx] = fit_predict_model(X[tr_idx], u[tr_idx], y[tr_idx], tr_p, X[te_idx], u[te_idx], cfg)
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

    for k in ("easy5x_st", "clin10x_st", "clin10x_td", "clin20x_td", "pool10x_st", "pool10x_td", "comp", "td_mean"):
        res[f"mean_{k}"] = 0.5 * (res[f"ast_{k}"] + res[f"ad_{k}"])
    return name, res


def fmt_row(name: str, r: Dict[str, float]) -> str:
    return (
        f"{name:34s} | comp={r['mean_comp']:.4f} (A:{r['ast_comp']:.4f} AD:{r['ad_comp']:.4f}) | "
        f"td={r['mean_td_mean']:.4f} (A:{r['ast_td_mean']:.4f} AD:{r['ad_td_mean']:.4f}) | "
        f"c20td={r['mean_clin20x_td']:.4f}(AD:{r['ad_clin20x_td']:.4f}) c10td={r['mean_clin10x_td']:.4f} p10td={r['mean_pool10x_td']:.4f} | "
        f"c10st={r['mean_clin10x_st']:.4f} e5st={r['mean_easy5x_st']:.4f}"
    )


def run_batch(
    tasks: List[Tuple[str, str, dict, Tuple[int, ...]]], n_workers: int
) -> Dict[str, Dict[str, float]]:
    out = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, r in ex.map(_eval_worker, tasks):
            out[name] = r
            print("  " + fmt_row(name, r), flush=True)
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
            _GLOBAL_CACHE[(dis, bkey)] = (pairs, y, blocks)
    print(f"Pre-extracted all pair feature blocks in {time.time() - t_f0:.2f}s (workers={n_workers}).\n", flush=True)

    td3 = (17, 37, 57)
    td5 = (17, 37, 57, 77, 97)
    all_results: Dict[str, Dict[str, float]] = {}
    cfg_registry: Dict[str, Tuple[str, dict]] = {}

    # === STAGE 1: Feature Block & Marginal Ablation ===
    print("=== STAGE 1: FEATURE BLOCK & MARGINAL ABLATION (3-seed TD) ===", flush=True)
    cfg_v5 = {"kind": "current_v5", "prep": "std", "alpha": 0.0}
    cfg_init_sm = {
        "kind": "smooth_ens", "prep": "quantile", "alpha": 0.20,
        "weights": (0.35, 0.30, 0.20, 0.15), "C_lr": 0.05, "C_svc": 1.0,
        "et_depth": 4, "et_min_leaf": 12, "hgb_depth": 2, "hgb_leaves": 4, "hgb_min_leaf": 15, "hgb_l2": 25.0,
        "blend": "std_logit", "w_u": 0.05,
    }
    fsets = [
        "F0_base", "F1_deg_ppi", "F2_ic_pw", "F3_dir_mod", "F4_all_new",
        "F5_compact_nolit_marg", "F6_floor_only_marg", "F7_zero_marg", "F8_no_lit_marg",
    ]
    tasks1 = []
    for fs in fsets:
        tasks1.append((f"S1_v5_{fs}", fs, cfg_v5, td3))
        cfg_registry[f"S1_v5_{fs}"] = (fs, cfg_v5)
    for fs in fsets:
        tasks1.append((f"S1_sm_{fs}", fs, cfg_init_sm, td3))
        cfg_registry[f"S1_sm_{fs}"] = (fs, cfg_init_sm)
    all_results.update(run_batch(tasks1, n_workers))

    top_fsets = sorted(fsets, key=lambda f: all_results[f"S1_sm_{f}"]["mean_comp"], reverse=True)[:3]
    best_fs = top_fsets[0]
    print(f"\n>>> Top 3 feature sets from Stage 1: {top_fsets} (best={best_fs}, comp={all_results[f'S1_sm_{best_fs}']['mean_comp']:.4f})\n", flush=True)

    # === STAGE 2: Outlier Compression + Hub-Star Debiasing Alpha Sweep ===
    print(f"=== STAGE 2: PREPROCESSING & HUB-STAR ALPHA SWEEP (on {best_fs}) ===", flush=True)
    tasks2 = []
    for prep in ("std", "quantile", "yeo"):
        for alpha in (0.0, 0.20, 0.35, 0.50):
            cfg = dict(cfg_init_sm, prep=prep, alpha=alpha)
            key = f"S2_{prep}_a{int(alpha*100):02d}"
            tasks2.append((key, best_fs, cfg, td3))
            cfg_registry[key] = (best_fs, cfg)
    res2 = run_batch(tasks2, n_workers)
    all_results.update(res2)

    best_s2_key = max(res2.keys(), key=lambda k: res2[k]["mean_comp"])
    best_prep = cfg_registry[best_s2_key][1]["prep"]
    best_alpha = cfg_registry[best_s2_key][1]["alpha"]
    print(f"\n>>> Best Stage 2: {best_s2_key} -> prep={best_prep}, alpha={best_alpha} (comp={res2[best_s2_key]['mean_comp']:.4f})\n", flush=True)

    # === STAGE 3: Base Learner Standalone Comparison ===
    print(f"=== STAGE 3: INDIVIDUAL BASE LEARNERS (on {best_fs}, prep={best_prep}, alpha={best_alpha}) ===", flush=True)
    singles = [
        ("unsup_v2", {"kind": "unsup_only"}),
        ("LR_C002", {"kind": "single_lr", "prep": best_prep, "alpha": best_alpha, "C": 0.02}),
        ("LR_C005", {"kind": "single_lr", "prep": best_prep, "alpha": best_alpha, "C": 0.05}),
        ("LR_C010", {"kind": "single_lr", "prep": best_prep, "alpha": best_alpha, "C": 0.10}),
        ("LR_C005_bal", {"kind": "single_lr", "prep": best_prep, "alpha": best_alpha, "C": 0.05, "class_weight": "balanced"}),
        ("ENet_C008", {"kind": "single_enet", "prep": best_prep, "alpha": best_alpha, "C": 0.08, "l1_ratio": 0.25}),
        ("SVC_C05", {"kind": "single_svc", "prep": best_prep, "alpha": best_alpha, "C_svc": 0.5}),
        ("SVC_C10", {"kind": "single_svc", "prep": best_prep, "alpha": best_alpha, "C_svc": 1.0}),
        ("SVC_C20", {"kind": "single_svc", "prep": best_prep, "alpha": best_alpha, "C_svc": 2.0}),
        ("SVC_C10_bal", {"kind": "single_svc", "prep": best_prep, "alpha": best_alpha, "C_svc": 1.0, "class_weight": "balanced"}),
        ("Nys_C025", {"kind": "single_nystroem", "prep": best_prep, "alpha": best_alpha, "C_nys": 0.25}),
        ("Nys_C050", {"kind": "single_nystroem", "prep": best_prep, "alpha": best_alpha, "C_nys": 0.50}),
        ("ET_d3_l12", {"kind": "single_et", "prep": best_prep, "alpha": best_alpha, "max_depth": 3, "min_leaf": 12}),
        ("ET_d4_l12", {"kind": "single_et", "prep": best_prep, "alpha": best_alpha, "max_depth": 4, "min_leaf": 12}),
        ("ET_d4_l15", {"kind": "single_et", "prep": best_prep, "alpha": best_alpha, "max_depth": 4, "min_leaf": 15}),
        ("HGB_d2_l15_L25", {"kind": "single_hgb", "prep": best_prep, "alpha": best_alpha, "max_depth": 2, "max_leaf": 4, "min_leaf": 15, "l2": 25.0}),
        ("HGB_d2_l15_L30", {"kind": "single_hgb", "prep": best_prep, "alpha": best_alpha, "max_depth": 2, "max_leaf": 5, "min_leaf": 15, "l2": 30.0}),
    ]
    tasks3 = [(f"S3_{sn}", best_fs, sc, td3) for sn, sc in singles]
    for sn, sc in singles:
        cfg_registry[f"S3_{sn}"] = (best_fs, sc)
    all_results.update(run_batch(tasks3, n_workers))

    # === STAGE 4: Ensemble Architecture & Blend Sweep (on top 2 feature sets) ===
    print(f"\n=== STAGE 4: ENSEMBLE ARCHITECTURE & BLEND SWEEP (top 2 fsets: {top_fsets[:2]}) ===", flush=True)
    ens_grid = [
        ("E1_std_35_30_20_15_u00", {"weights": (0.35, 0.30, 0.20, 0.15), "blend": "std_logit", "w_u": 0.00, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E2_std_35_30_20_15_u05", {"weights": (0.35, 0.30, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E3_std_35_30_20_15_u10", {"weights": (0.35, 0.30, 0.20, 0.15), "blend": "std_logit", "w_u": 0.10, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E4_std_35_30_20_15_u15", {"weights": (0.35, 0.30, 0.20, 0.15), "blend": "std_logit", "w_u": 0.15, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E5_std_30_35_20_15_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E6_std_25_40_20_15_u05", {"weights": (0.25, 0.40, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E7_std_40_25_20_15_u05", {"weights": (0.40, 0.25, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E8_std_30_30_25_15_u05", {"weights": (0.30, 0.30, 0.25, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E9_std_30_30_20_20_u05", {"weights": (0.30, 0.30, 0.20, 0.20), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E10_std_svcC05_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 0.5}),
        ("E11_std_svcC20_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 2.0}),
        ("E12_std_bal_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0, "class_weight": "balanced"}),
        ("E13_std_nys_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "nystroem", "C_lr": 0.05, "C_nys": 0.25}),
        ("E14_rawlogit_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "raw_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E15_prob_u05", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "prob", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E16_std_40_40_20_00_u05", {"weights": (0.40, 0.40, 0.20, 0.00), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E17_std_25_35_15_25_u05", {"weights": (0.25, 0.35, 0.15, 0.25), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E18_std_30_35_20_15_a00", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0, "alpha": 0.0}),
        ("E19_std_30_35_20_15_et3", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0, "et_depth": 3, "et_min_leaf": 10}),
        ("E20_std_30_35_20_15_lrC02", {"weights": (0.30, 0.35, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.02, "C_svc": 1.0}),
        ("E21_std_45_35_10_10_u05", {"weights": (0.45, 0.35, 0.10, 0.10), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E22_std_40_40_10_10_u10", {"weights": (0.40, 0.40, 0.10, 0.10), "blend": "std_logit", "w_u": 0.10, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E23_std_35_35_15_15_nou", {"weights": (0.35, 0.35, 0.15, 0.15), "blend": "std_logit", "w_u": 0.05, "include_u": False, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
        ("E24_std_20_45_20_15_u05", {"weights": (0.20, 0.45, 0.20, 0.15), "blend": "std_logit", "w_u": 0.05, "rbf_type": "svc", "C_lr": 0.05, "C_svc": 1.0}),
    ]
    tasks4 = []
    for fs in top_fsets[:2]:
        for ename, epart in ens_grid:
            cfg = {
                "kind": "smooth_ens", "prep": best_prep, "alpha": best_alpha,
                "et_depth": 4, "et_min_leaf": 12,
                "hgb_depth": 2, "hgb_leaves": 4, "hgb_min_leaf": 15, "hgb_l2": 25.0,
            }
            cfg.update(epart)
            key = f"S4_{fs}_{ename}"
            tasks4.append((key, fs, cfg, td3))
            cfg_registry[key] = (fs, cfg)
    all_results.update(run_batch(tasks4, n_workers))

    # === STAGE 5: Full 5-seed TD verification of baseline + top 8 finalists ===
    print("\n=== STAGE 5: FULL 5-SEED TD VERIFICATION (baseline vs top 8 finalists, n_et=260) ===", flush=True)
    ranked_comp = sorted(all_results.items(), key=lambda kv: kv[1]["mean_comp"], reverse=True)
    ranked_td = sorted(all_results.items(), key=lambda kv: kv[1]["mean_td_mean"], reverse=True)
    finalists = ["S1_v5_F0_base"]
    for k, _ in ranked_comp[:6] + ranked_td[:4]:
        if k not in finalists:
            finalists.append(k)
    tasks5 = []
    for k in finalists:
        fs, cfg = cfg_registry[k]
        cfg_full = dict(cfg, n_et=260)
        tasks5.append((f"FINAL5_{k}", fs, cfg_full, td5))
    res5 = run_batch(tasks5, n_workers)
    all_results.update(res5)

    out_path = WS / "results" / "synergy_ablation_v3.json"
    out_path.write_text(json.dumps({"results": all_results, "top_fsets": top_fsets, "best_s2": best_s2_key}, indent=2))
    print(f"\nSaved all ablation results to {out_path} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
