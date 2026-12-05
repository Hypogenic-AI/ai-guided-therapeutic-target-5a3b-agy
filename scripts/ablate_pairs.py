"""Systematic ablation of compact order-invariant relational pair features and calibrated
probability-space small-sample ensembles on easy, hard-matched, target-disjoint, and
cross-disease pair benchmarks (DSI Slurm)."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse, stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data


def precompute_extra_pair_structures() -> Dict[str, object]:
    pri._load_pair_cache()
    adj: sparse.csr_matrix = pri._CACHE["adj"]
    deg_arr: np.ndarray = pri._CACHE["deg_arr"]
    inv_deg = np.where(deg_arr > 0, 1.0 / np.maximum(deg_arr, 1.0), 0.0).astype(np.float32)
    adj_ra_left = (adj @ sparse.diags(inv_deg)).tocsr()  # row i has w_{iu}/deg(u); dot with adj[j] = sum_u w_{iu} w_{ju}/deg(u)

    # Precompute normalized flag vectors per gene (for 25 curated pw_*, 23 tc_*, 10 loc_*, 6 llm_axis_*)
    all_cols: List[str] = pri._CACHE["all_cols"]
    c2i: Dict[str, int] = pri._CACHE["col_to_idx"]
    mat_a: np.ndarray = pri._CACHE["mats"]["asthma"]  # static flags are identical across asthma & AD

    pw_flag_idx = [c2i[c] for c in all_cols if c.startswith("pw_") and not c.startswith("pw_loo_")]
    tc_flag_idx = [c2i[c] for c in all_cols if c.startswith("tc_")]
    loc_flag_idx = [c2i[c] for c in all_cols if c.startswith("loc_")]
    llm_ax_idx = [c2i[c] for c in all_cols if c.startswith("llm_axis_")]

    def norm_rows(X: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return np.where(nrm > 1e-8, X / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)

    pw_flag_norm = norm_rows(mat_a[:, pw_flag_idx])
    tc_flag_norm = norm_rows(mat_a[:, tc_flag_idx])
    loc_flag_norm = norm_rows(mat_a[:, loc_flag_idx])

    # Disease-specific LLM axis norms
    llm_ax_norm = {
        dis: norm_rows(pri._CACHE["mats"][dis][:, llm_ax_idx])
        for dis in ("asthma", "atopic_dermatitis")
    }
    return {
        "adj_ra_left": adj_ra_left,
        "pw_flag_norm": pw_flag_norm,
        "tc_flag_norm": tc_flag_norm,
        "loc_flag_norm": loc_flag_norm,
        "llm_ax_norm": llm_ax_norm,
    }


def extract_pair_features_v2(
    disease: str,
    pairs: Sequence[Tuple[str, str]],
    extra: Dict[str, object],
    variant: str = "compact_v2",
) -> Tuple[np.ndarray, np.ndarray]:
    dis = pri._normalize_disease(disease)
    p_g2i = pri._CACHE["p_g2i"]
    g2i = pri._CACHE["gene_to_idx"]
    c2i = pri._CACHE["col_to_idx"]
    mat = pri._CACHE["mats"][dis]
    unsup = pri._CACHE["unsup_scores"][dis]
    use_lit = True
    use_llm = True

    adj = pri._CACHE["adj"]
    adj_norm = pri._CACHE["adj_norm"]
    adj_ra_left = extra["adj_ra_left"]
    adj_sets = pri._CACHE["adj_sets"]
    inv_log_deg = pri._CACHE["inv_log_deg"]
    ppi_norm = pri._CACHE["ppi_norm"]
    pw_norm = pri._CACHE["pw_norm"]
    pw_tfidf = pri._CACHE["pw_tfidf_norm"]
    pw_all = pri._CACHE["pw_all_sets"]
    pw_broad = pri._CACHE["pw_broad_sets"]
    pw_spec = pri._CACHE["pw_spec_sets"]
    spec_pw_members = pri._CACHE["spec_pw_members"]
    hpa_comp = pri._CACHE["hpa_comp"]
    hpa_comp_norm = pri._CACHE["hpa_comp_norm"]
    hpa_mon = pri._CACHE["hpa_mon"]
    hpa_mon_norm = pri._CACHE["hpa_mon_norm"]
    guney_z = pri._CACHE["guney_z"][dis]
    geo_pz = pri._CACHE["geo_pz"][dis]

    pw_flag_norm = extra["pw_flag_norm"]
    tc_flag_norm = extra["tc_flag_norm"]
    loc_flag_norm = extra["loc_flag_norm"]
    llm_ax_norm = extra["llm_ax_norm"][dis]

    uniq_genes = sorted({g for p in pairs for g in p})
    dir_prior_map = dict(zip(uniq_genes, pri._unsupervised_direction_prior(dis, uniq_genes)))
    epi_col = 0 if dis == "asthma" else 1

    def mget(gi, col):
        if gi is None or col not in c2i:
            return 0.0
        return float(mat[gi, c2i[col]])

    ia_list = [p_g2i.get(str(ga)) for ga, _ in pairs]
    ib_list = [p_g2i.get(str(gb)) for _, gb in pairs]
    valid_pos = [k for k, (ia, ib) in enumerate(zip(ia_list, ib_list)) if ia is not None and ib is not None]
    w_ab_vec = np.zeros(len(pairs), dtype=float)
    diff2_vec = np.zeros(len(pairs), dtype=float)
    ra_w_vec = np.zeros(len(pairs), dtype=float)
    pw_tfidf_vec = np.zeros(len(pairs), dtype=float)
    if valid_pos:
        ia_v = np.array([ia_list[k] for k in valid_pos], dtype=np.int32)
        ib_v = np.array([ib_list[k] for k in valid_pos], dtype=np.int32)
        w_ab_vec[valid_pos] = np.asarray(adj[ia_v, ib_v]).ravel()
        diff2_vec[valid_pos] = np.asarray(adj_norm[ia_v].multiply(adj_norm[ib_v]).sum(axis=1)).ravel()
        ra_w_vec[valid_pos] = np.asarray(adj_ra_left[ia_v].multiply(adj[ib_v]).sum(axis=1)).ravel()
        pw_tfidf_vec[valid_pos] = np.asarray(pw_tfidf[ia_v].multiply(pw_tfidf[ib_v]).sum(axis=1)).ravel()

    rows = []
    unsup_pair = np.zeros(len(pairs), dtype=float)

    for idx_p, (ga, gb) in enumerate(pairs):
        sa, sb = str(ga), str(gb)
        ia, ib = ia_list[idx_p], ib_list[idx_p]
        ga_i, gb_i = g2i.get(sa), g2i.get(sb)

        u_all_a = float(unsup["all"][ga_i]) if ga_i is not None else 0.0
        u_all_b = float(unsup["all"][gb_i]) if gb_i is not None else 0.0
        u_gen_a = float(unsup["gen"][ga_i]) if ga_i is not None else 0.0
        u_gen_b = float(unsup["gen"][gb_i]) if gb_i is not None else 0.0
        u_geo_a = float(unsup["geo"][ga_i]) if ga_i is not None else 0.0
        u_geo_b = float(unsup["geo"][gb_i]) if gb_i is not None else 0.0
        u_tr_a = float(unsup["tract"][ga_i]) if ga_i is not None else 0.0
        u_tr_b = float(unsup["tract"][gb_i]) if gb_i is not None else 0.0
        u_lit_a = float(unsup["lit"][ga_i]) if (use_lit and ga_i is not None) else 0.0
        u_lit_b = float(unsup["lit"][gb_i]) if (use_lit and gb_i is not None) else 0.0

        # PPI relational features
        if ia is not None and ib is not None:
            w_ab = float(w_ab_vec[idx_p])
            d_ab = float(pri._bfs_distances_from(ia, cutoff=5).get(ib, 6))
            inv_d = 1.0 / (1.0 + d_ab) if d_ab < 6 else 0.0
            na_set, nb_set = adj_sets[ia], adj_sets[ib]
            common_nbrs = na_set & nb_set
            cn = len(common_nbrs)
            un = len(na_set | nb_set)
            ppi_jacc = float(cn) / float(un) if un > 0 else 0.0
            cn_log = float(np.log1p(cn))
            adamic_adar = float(np.log1p(sum(inv_log_deg[u] for u in common_nbrs))) if common_nbrs else 0.0
            ra_w_log = float(np.log1p(max(0.0, ra_w_vec[idx_p])))
            diff_2hop = float(diff2_vec[idx_p])
            diff_2hop_direct = diff_2hop * (1.0 + w_ab)
            br_a = float(len(na_set & spec_pw_members[ib])) / max(float(len(na_set)), 1.0)
            br_b = float(len(nb_set & spec_pw_members[ia])) / max(float(len(nb_set)), 1.0)
            pw_bridge = 0.5 * (br_a + br_b)
            ppi_cos = float(np.dot(ppi_norm[ia], ppi_norm[ib]))
            ppi_l2 = float(np.linalg.norm(ppi_norm[ia] - ppi_norm[ib]))
            s_ab = pri._cheng_module_separation(ia, ib)
            za, zb = float(guney_z[ia]), float(guney_z[ib])
            comp_exp_ind = float((za < 0.0) and (zb < 0.0) and (s_ab >= 0.0))
            comp_exp_cont = float((-0.5 * (za + zb)) * (1.0 / (1.0 + np.exp(-2.0 * s_ab))))
        else:
            w_ab = inv_d = ppi_jacc = cn_log = adamic_adar = ra_w_log = diff_2hop = diff_2hop_direct = pw_bridge = ppi_cos = 0.0
            ppi_l2 = 1.4142
            comp_exp_ind = comp_exp_cont = 0.0
            s_ab = 2.0
            za = zb = 0.0

        # Pathway relational features (including Szymkiewicz-Simpson asymmetric overlap!)
        if ia is not None and ib is not None:
            pa_all, pb_all = pw_all[ia], pw_all[ib]
            inter_all = len(pa_all & pb_all)
            union_all = len(pa_all | pb_all)
            min_all = min(len(pa_all), len(pb_all))
            pw_jacc = float(inter_all) / float(union_all) if union_all > 0 else 0.0
            pw_dice = (2.0 * inter_all) / float(len(pa_all) + len(pb_all)) if (len(pa_all) + len(pb_all)) > 0 else 0.0
            pw_ov_all = float(inter_all) / float(min_all) if min_all > 0 else 0.0
            pw_inter_log = float(np.log1p(inter_all))
            pw_tfidf_cos = float(pw_tfidf_vec[idx_p])
            pw_svd_cos = float(np.dot(pw_norm[ia], pw_norm[ib]))

            pa_br, pb_br = pw_broad[ia], pw_broad[ib]
            pa_sp, pb_sp = pw_spec[ia], pw_spec[ib]
            br_inter = len(pa_br & pb_br)
            min_br = min(len(pa_br), len(pb_br))
            pw_ov_broad = float(br_inter) / float(min_br) if min_br > 0 else 0.0

            sp_inter = len(pa_sp & pb_sp)
            sp_union = len(pa_sp | pb_sp)
            min_sp = min(len(pa_sp), len(pb_sp))
            sp_jacc = float(sp_inter) / float(sp_union) if sp_union > 0 else 0.0
            pw_ov_spec = float(sp_inter) / float(min_sp) if min_sp > 0 else 0.0
            conv_div = float(np.log1p(br_inter)) * (1.0 - sp_jacc)
        else:
            pw_jacc = pw_dice = pw_ov_all = pw_inter_log = pw_tfidf_cos = pw_svd_cos = 0.0
            pw_ov_broad = sp_jacc = pw_ov_spec = conv_div = 0.0
            br_inter = sp_inter = 0

        # HPA compartment complementarity
        if ia is not None and ib is not None:
            ca, cb = hpa_comp[ia], hpa_comp[ib]
            comp_cos = float(np.dot(hpa_comp_norm[ia], hpa_comp_norm[ib]))
            comp_union_gain = float(np.mean(np.maximum(ca, cb)) - 0.5 * (np.mean(ca) + np.mean(cb)))
            mon_cos = float(np.dot(hpa_mon_norm[ia], hpa_mon_norm[ib]))
            epi_a, epi_b = float(ca[epi_col]), float(cb[epi_col])
            t2_a, t2_b = float(ca[2]), float(cb[2])
            inn_a, inn_b = float(ca[3]), float(cb[3])
            adp_a, adp_b = float(ca[4]), float(cb[4])
            sm_a, sm_b = float(ca[5]), float(cb[5])
            imm_a, imm_b = max(t2_a, inn_a, adp_a), max(t2_b, inn_b, adp_b)
            epi_x_imm = epi_a * imm_b + epi_b * imm_a
            sm_x_imm = sm_a * imm_b + sm_b * imm_a
            inn_x_adp = inn_a * adp_b + inn_b * adp_a
            epi_x_t2 = epi_a * t2_b + epi_b * t2_a
        else:
            comp_cos = comp_union_gain = mon_cos = epi_x_imm = sm_x_imm = inn_x_adp = epi_x_t2 = 0.0

        # Patient-level GEO co-expression
        if ia is not None and ib is not None and ia in geo_pz and ib in geo_pz:
            za_p, zb_p = geo_pz[ia], geo_pz[ib]
            if float(np.std(za_p)) > 1e-5 and float(np.std(zb_p)) > 1e-5:
                r_pat = float(np.corrcoef(za_p, zb_p)[0, 1])
                if not np.isfinite(r_pat):
                    r_pat = 0.0
            else:
                r_pat = 0.0
            cov_a = float(np.mean(np.abs(za_p) > 1.5))
            cov_b = float(np.mean(np.abs(zb_p) > 1.5))
            cov_u = float(np.mean((np.abs(za_p) > 1.5) | (np.abs(zb_p) > 1.5)))
            inc_cov = cov_u - max(cov_a, cov_b)
        else:
            r_pat = cov_u = inc_cov = 0.0

        # Direction complementarity
        da, db = dir_prior_map.get(sa, 0.5), dir_prior_map.get(sb, 0.5)
        both_inh = da * db
        inh_x_act = da * (1.0 - db) + (1.0 - da) * db
        dir_diff = abs(da - db)

        # Signaling-module, target-class, localization & LLM-axis complementarity
        if ga_i is not None and gb_i is not None:
            pw_flag_cos = float(np.dot(pw_flag_norm[ga_i], pw_flag_norm[gb_i]))
            tc_flag_cos = float(np.dot(tc_flag_norm[ga_i], tc_flag_norm[gb_i]))
            loc_flag_cos = float(np.dot(loc_flag_norm[ga_i], loc_flag_norm[gb_i]))
            has_llm_both = (mget(ga_i, "llm_has_pred") > 0) and (mget(gb_i, "llm_has_pred") > 0)
            if use_llm and has_llm_both:
                ax_dot = float(np.dot(llm_ax_norm[ga_i], llm_ax_norm[gb_i]))
                llm_same_ax = float(ax_dot > 0.5)
                llm_cross_ax = float(ax_dot <= 0.5)
            else:
                llm_same_ax = llm_cross_ax = 0.0
        else:
            pw_flag_cos = tc_flag_cos = loc_flag_cos = llm_same_ax = llm_cross_ax = 0.0

        ext_a = max(mget(ga_i, "loc_secreted"), mget(ga_i, "loc_plasma_membrane"), mget(ga_i, "prio_isInMembrane"), mget(ga_i, "prio_isSecreted"))
        ext_b = max(mget(gb_i, "loc_secreted"), mget(gb_i, "loc_plasma_membrane"), mget(gb_i, "prio_isInMembrane"), mget(gb_i, "prio_isSecreted"))
        intra_a = max(mget(ga_i, "loc_cytoplasm"), mget(ga_i, "loc_nucleus"), mget(ga_i, "loc_er"), mget(ga_i, "loc_golgi"))
        intra_b = max(mget(gb_i, "loc_cytoplasm"), mget(gb_i, "loc_nucleus"), mget(gb_i, "loc_er"), mget(gb_i, "loc_golgi"))
        ext_x_intra = ext_a * intra_b + ext_b * intra_a

        gpcr_a, gpcr_b = mget(ga_i, "tc_gpcr"), mget(gb_i, "tc_gpcr")
        nr_a, nr_b = mget(ga_i, "tc_nuclear_receptor"), mget(gb_i, "tc_nuclear_receptor")
        kin_a, kin_b = mget(ga_i, "tc_kinase"), mget(gb_i, "tc_kinase")
        cyt_a = max(mget(ga_i, "pw_interleukin"), mget(ga_i, "pw_cytokine"), mget(ga_i, "tc_cytokine_like"))
        cyt_b = max(mget(gb_i, "pw_interleukin"), mget(gb_i, "pw_cytokine"), mget(gb_i, "tc_cytokine_like"))
        gas_a, gas_b = mget(ga_i, "pw_gas"), mget(gb_i, "pw_gas")
        gaq_a, gaq_b = mget(ga_i, "pw_gaq"), mget(gb_i, "pw_gaq")

        cyt_x_kin = cyt_a * kin_b + cyt_b * kin_a
        cyt_x_nr = cyt_a * nr_b + cyt_b * nr_a
        kin_x_nr = kin_a * nr_b + kin_b * nr_a
        gas_x_gaq = gas_a * gaq_b + gas_b * gaq_a
        gpcr_x_nr = gpcr_a * nr_b + gpcr_b * nr_a

        rel_feats = [
            # PPI & network geometry (15)
            w_ab, inv_d, ppi_jacc, cn_log, adamic_adar, ra_w_log,
            diff_2hop, diff_2hop_direct, pw_bridge, ppi_cos, ppi_l2,
            s_ab, min(za, zb), comp_exp_ind, comp_exp_cont,
            # Pathway convergence & overlap (11)
            pw_jacc, pw_dice, pw_ov_all, pw_inter_log, pw_tfidf_cos, pw_svd_cos,
            float(np.log1p(br_inter)), pw_ov_broad, float(np.log1p(sp_inter)), sp_jacc, pw_ov_spec, conv_div,
            # HPA compartment complementarity (7)
            comp_cos, comp_union_gain, mon_cos, epi_x_imm, sm_x_imm, inn_x_adp, epi_x_t2,
            # Co-expression & direction (6)
            r_pat, abs(r_pat), cov_u, inc_cov, both_inh, inh_x_act, dir_diff,
            # Signaling-module, target-class, localization & LLM-axis complementarity (14)
            pw_flag_cos, tc_flag_cos, loc_flag_cos, ext_x_intra,
            gpcr_a * gpcr_b, gpcr_x_nr, cyt_a * cyt_b, kin_a * kin_b,
            cyt_x_kin, cyt_x_nr, kin_x_nr, gas_x_gaq,
            llm_same_ax, llm_cross_ax,
        ]

        marg_compact = [
            min(u_all_a, u_all_b), 0.5 * (u_all_a + u_all_b), abs(u_all_a - u_all_b),
            min(u_gen_a, u_gen_b), 0.5 * (u_gen_a + u_gen_b), abs(u_gen_a - u_gen_b),
            min(u_tr_a, u_tr_b), 0.5 * (u_tr_a + u_tr_b), abs(u_tr_a - u_tr_b),
            min(u_geo_a, u_geo_b),
            min(u_lit_a, u_lit_b),
        ]
        marg_minimal = [
            min(u_all_a, u_all_b), 0.5 * (u_all_a + u_all_b),
            min(u_gen_a, u_gen_b),
            min(u_tr_a, u_tr_b),
        ]

        if variant == "rel_only":
            feat_row = rel_feats
        elif variant == "minimal_marg":
            feat_row = marg_minimal + rel_feats
        elif variant == "compact_v2":
            feat_row = marg_compact + rel_feats
        elif variant == "compact_nolit":
            feat_row = marg_compact[:-1] + rel_feats
        else:
            raise ValueError(variant)

        rows.append(feat_row)
        unsup_pair[idx_p] = (
            0.16 * min(u_all_a, u_all_b)
            + 0.14 * pw_tfidf_cos
            + 0.12 * pw_ov_all
            + 0.10 * max(0.0, pw_svd_cos)
            + 0.08 * pw_flag_cos
            + 0.08 * inv_d
            + 0.08 * max(0.0, ppi_cos)
            + 0.07 * min(1.0, ra_w_log)
            + 0.06 * min(1.0, diff_2hop_direct * 4.0)
            + 0.06 * min(1.0, conv_div)
            + 0.05 * min(1.0, pw_bridge * 3.0)
        )

    X = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, unsup_pair


def fit_predict_pair(X_tr, u_tr, y_tr, X_te, u_te, model_kind: str, w_u: float = 0.0) -> np.ndarray:
    Xtr = np.column_stack([X_tr, u_tr])
    Xte = np.column_stack([X_te, u_te])
    sc = StandardScaler()
    Xt_tr = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    Xt_te = np.clip(sc.transform(Xte), -6.0, 6.0)

    if model_kind == "unsup_only":
        return u_te
    if model_kind.startswith("lr_"):
        C_val = float(model_kind.split("_")[1])
        lr = LogisticRegression(C=C_val, max_iter=800, random_state=42)
        lr.fit(Xt_tr, y_tr)
        p = lr.predict_proba(Xt_te)[:, 1]
    elif model_kind.startswith("prob_ens_"):
        C_val = float(model_kind.split("_")[2])
        lr = LogisticRegression(C=C_val, max_iter=800, random_state=42)
        lr.fit(Xt_tr, y_tr)
        p_lr = lr.predict_proba(Xt_te)[:, 1]

        et = ExtraTreesClassifier(
            n_estimators=260, max_depth=5, min_samples_leaf=6,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        et.fit(Xtr, y_tr)
        p_et = et.predict_proba(Xte)[:, 1]

        rf = RandomForestClassifier(
            n_estimators=220, max_depth=5, min_samples_leaf=6,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        rf.fit(Xtr, y_tr)
        p_rf = rf.predict_proba(Xte)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.04, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=10, l2_regularization=12.0, max_features=0.55, random_state=42,
        )
        hgb.fit(Xtr, y_tr)
        p_hgb = hgb.predict_proba(Xte)[:, 1]

        p = 0.30 * p_lr + 0.28 * p_et + 0.22 * p_rf + 0.20 * p_hgb
    elif model_kind.startswith("tlogit_ens_"):
        C_val = float(model_kind.split("_")[2])
        lr = LogisticRegression(C=C_val, max_iter=800, random_state=42)
        lr.fit(Xt_tr, y_tr)
        p_lr = lr.predict_proba(Xt_te)[:, 1]
        et = ExtraTreesClassifier(
            n_estimators=260, max_depth=5, min_samples_leaf=6,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        et.fit(Xtr, y_tr)
        p_et = et.predict_proba(Xte)[:, 1]
        rf = RandomForestClassifier(
            n_estimators=220, max_depth=5, min_samples_leaf=6,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        rf.fit(Xtr, y_tr)
        p_rf = rf.predict_proba(Xte)[:, 1]
        hgb = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.04, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=10, l2_regularization=12.0, max_features=0.55, random_state=42,
        )
        hgb.fit(Xtr, y_tr)
        p_hgb = hgb.predict_proba(Xte)[:, 1]
        def tl(q):
            qc = np.clip(q, 0.01, 0.99)
            return np.log(qc / (1.0 - qc))
        lb = 0.30 * tl(p_lr) + 0.28 * tl(p_et) + 0.22 * tl(p_rf) + 0.20 * tl(p_hgb)
        p = 1.0 / (1.0 + np.exp(-lb))
    else:
        raise ValueError(model_kind)

    if w_u > 0:
        return (1.0 - w_u) * p + w_u * u_te
    return p


def evaluate_pair_config(bench: dict, feat_cache: dict, model_kind: str, w_u: float = 0.0) -> Dict[str, float]:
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
                oof[te] = fit_predict_pair(X[tr], u[tr], y[tr], X[te], u[te], model_kind, w_u)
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
                    oof_td[te_idx] = fit_predict_pair(X[tr_idx], u[tr_idx], y[tr_idx], X[te_idx], u[te_idx], model_kind, w_u)
            val = np.isfinite(oof_td)
            tds.append(float(average_precision_score(y[val], oof_td[val])))
        out[f"{short}_cv"] = float(np.mean(cvs))
        out[f"{short}_td"] = float(np.mean(tds))

    # Cross-disease pair transfer on hard_clin_10x (zero shared pairs, tests pure relational generalization!)
    x_aps = []
    for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
        p_s, y_s, X_s, u_s = feat_cache[(src, "hard_clin_pair_labels_10x")]
        p_t, y_t, X_t, u_t = feat_cache[(tgt, "hard_clin_pair_labels_10x")]
        s_set = set(p_s)
        keep_t = [i for i, p in enumerate(p_t) if p not in s_set]
        preds = fit_predict_pair(X_s, u_s, y_s, X_t[keep_t], u_t[keep_t], model_kind, w_u)
        x_aps.append(float(average_precision_score(y_t[keep_t], preds)))
    out["xdis_clin10x"] = float(np.mean(x_aps))
    return out


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    extra = precompute_extra_pair_structures()

    for variant in ("rel_only", "minimal_marg", "compact_nolit", "compact_v2"):
        feat_cache = {}
        for dis in ("asthma", "atopic_dermatitis"):
            for key in ("pair_labels", "hard_clin_pair_labels_5x", "hard_clin_pair_labels_10x", "hard_pool_pair_labels_10x"):
                plbl = bench["diseases"][dis][key]
                pairs = sorted(plbl.keys())
                y = np.array([plbl[p] for p in pairs], dtype=int)
                X, u = extract_pair_features_v2(dis, pairs, extra, variant=variant)
                feat_cache[(dis, key)] = (pairs, y, X, u)
        n_feat = feat_cache[("asthma", "pair_labels")][2].shape[1]
        print(f"\n=== FEATURE VARIANT: {variant} (n_features={n_feat}) ===", flush=True)
        for mk, wu in [
            ("unsup_only", 0.0),
            ("lr_0.02", 0.0),
            ("lr_0.05", 0.0),
            ("lr_0.10", 0.0),
            ("prob_ens_0.05", 0.0),
            ("prob_ens_0.05", 0.15),
            ("prob_ens_0.05", 0.25),
            ("prob_ens_0.10", 0.0),
            ("prob_ens_0.10", 0.15),
            ("tlogit_ens_0.05", 0.0),
            ("tlogit_ens_0.05", 0.15),
        ]:
            r = evaluate_pair_config(bench, feat_cache, mk, wu)
            print(
                f"  {mk:16s} w_u={wu:.2f} | easy5x=({r['easy5x_cv']:.4f}/{r['easy5x_td']:.4f}) | "
                f"clin5x=({r['clin5x_cv']:.4f}/{r['clin5x_td']:.4f}) | "
                f"clin10x=({r['clin10x_cv']:.4f}/{r['clin10x_td']:.4f}) | "
                f"pool10x=({r['pool10x_cv']:.4f}/{r['pool10x_td']:.4f}) | xdis={r['xdis_clin10x']:.4f}",
                flush=True,
            )

    print(f"\n[Done] Pair ablation finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
