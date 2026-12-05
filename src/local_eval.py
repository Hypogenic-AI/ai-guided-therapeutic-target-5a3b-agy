"""
Local leak-free evaluation harness for benchmarking baselines, ablations, and
iterative improvements of src/prioritizer.py.

IMPORTANT:
  - This file is strictly an EVALUATION harness and is NEVER imported by
    src/prioritizer.py or src/build_features.py.
  - All clinical target labels and combination trial pairs are loaded ONLY here
    to construct held-out evaluation folds and compute out-of-fold metrics.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

WS = Path(__file__).resolve().parent.parent
OT_DIR = WS / "datasets" / "open_targets"
CT_DIR = WS / "datasets" / "clinical_trials"
FEAT_DIR = WS / "artifacts" / "features"

HELD_OUT_CONTROLS = {
    "SLC27A3": "ENSG00000143554",
    "SCD": "ENSG00000099194",
    "CHRM3": "ENSG00000133019",
}

INHIBIT_ACTIONS = {
    "INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR",
    "INVERSE AGONIST", "DEGRADER", "ANTISENSE INHIBITOR", "DISRUPTING AGENT",
}
ACTIVATE_ACTIONS = {
    "AGONIST", "OPENER", "POSITIVE ALLOSTERIC MODULATOR", "POSITIVE MODULATOR",
    "ACTIVATOR", "PARTIAL AGONIST", "RELEASING AGENT",
}


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_benchmark_data(seed: int = 42) -> Dict[str, object]:
    """Construct clean, reproducible local benchmark labels for Asthma and AD."""
    rng = np.random.default_rng(seed)
    gene_info = pd.read_parquet(FEAT_DIR / "gene_info.parquet").set_index("ensembl_id")
    feat_a = pd.read_parquet(FEAT_DIR / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(FEAT_DIR / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")

    data: Dict[str, object] = {"diseases": {}}

    # Load clinical candidates for both diseases
    clin_dfs = {}
    for dis in ("asthma", "atopic_dermatitis"):
        clin_dfs[dis] = pd.read_parquet(OT_DIR / f"{dis}_clinical_candidates.parquet")

    # Build drug_name -> set(ensembl_id) map across both diseases for ClinicalTrials combination parsing
    drug_to_targets: Dict[str, set] = {}
    for dis, cdf in clin_dfs.items():
        for dname, grp in cdf.dropna(subset=["drug_name", "target_ensembl_id"]).groupby("drug_name"):
            key = str(dname).strip().lower()
            tset = set(grp["target_ensembl_id"].astype(str))
            if 1 <= len(tset) <= 4:
                drug_to_targets.setdefault(key, set()).update(tset)

    # Also add standard well-known brand/synonym tokens present in ClinicalTrials.gov
    syn_aliases = {
        "budesonide": "budesonide", "fluticasone": "fluticasone propionate", "beclomethasone": "beclomethasone",
        "mometasone": "mometasone", "ciclesonide": "ciclesonide", "prednisone": "prednisone",
        "formoterol": "formoterol", "salmeterol": "salmeterol", "albuterol": "albuterol", "salbutamol": "albuterol",
        "vilanterol": "vilanterol", "indacaterol": "indacaterol", "tiotropium": "tiotropium",
        "umeclidinium": "umeclidinium", "glycopyrrolate": "glycopyrrolate", "glycopyrronium": "glycopyrrolate",
        "ipratropium": "ipratropium", "montelukast": "montelukast", "dupilumab": "dupilumab",
        "omalizumab": "omalizumab", "mepolizumab": "mepolizumab", "benralizumab": "benralizumab",
        "tezepelumab": "tezepelumab", "lebrikizumab": "lebrikizumab", "tralokinumab": "tralokinumab",
        "upadacitinib": "upadacitinib", "abrocitinib": "abrocitinib", "baricitinib": "baricitinib",
        "ruxolitinib": "ruxolitinib", "tofacitinib": "tofacitinib", "crisaborole": "crisaborole",
        "roflumilast": "roflumilast", "tacrolimus": "tacrolimus", "pimecrolimus": "pimecrolimus",
        "cyclosporine": "cyclosporine", "methotrexate": "methotrexate", "azithromycin": "azithromycin",
        "theophylline": "theophylline", "cetirizine": "cetirizine", "loratadine": "loratadine",
        "fexofenadine": "fexofenadine", "hydrocortisone": "hydrocortisone", "triamcinolone": "triamcinolone",
        "betamethasone": "betamethasone", "clobetasol": "clobetasol", "desonide": "desonide",
        "nemolizumab": "nemolizumab", "amlitelimab": "amlitelimab", "rocatinlimab": "rocatinlimab",
        "itepekimab": "itepekimab", "astegolimab": "astegolimab", "tozorakimab": "tozorakimab",
    }
    # Map lowercase tokens to matching drug_to_targets keys
    token_to_targets: Dict[str, set] = {}
    for tok, canon in syn_aliases.items():
        matched = set()
        for k, tset in drug_to_targets.items():
            if tok in k or canon in k:
                matched.update(tset)
        if 1 <= len(matched) <= 4:
            token_to_targets[tok] = matched
    for k, tset in drug_to_targets.items():
        if len(k) >= 5 and 1 <= len(tset) <= 4:
            token_to_targets.setdefault(k, tset)

    ct_df = pd.read_csv(CT_DIR / "asthma_ad_combination_trials.csv")

    for dis in ("asthma", "atopic_dermatitis"):
        assoc = pd.read_parquet(OT_DIR / f"{dis}_associated_targets.parquet")
        feat = feat_a if dis == "asthma" else feat_ad
        cdf = clin_dfs[dis]

        # Candidate gene universe for single-target evaluation: associated targets + 30 DPGs (all present in feat)
        dpg_ids = set(feat.index[feat["is_dpg"] > 0])
        universe = sorted((set(assoc["ensembl_id"].astype(str)) | dpg_ids) & set(feat.index))
        pos_genes = set(cdf["target_ensembl_id"].dropna().astype(str)) & set(universe)
        labels = {g: (1 if g in pos_genes else 0) for g in universe}

        # Earliest trial year per positive gene (for temporal split)
        yr_map = cdf.dropna(subset=["target_ensembl_id", "earliest_trial_year"]).groupby("target_ensembl_id")["earliest_trial_year"].min().to_dict()
        chroms = {g: str(gene_info.loc[g, "chromosome"]) if g in gene_info.index else "UNK" for g in universe}

        # Pure single-MOA direction labels (1=inhibit, 0=activate)
        sub_dir = cdf.dropna(subset=["target_ensembl_id", "action_type"]).copy()
        sub_dir["d_lbl"] = sub_dir["action_type"].map(lambda x: 1 if x in INHIBIT_ACTIONS else (0 if x in ACTIVATE_ACTIONS else -1))
        sub_dir = sub_dir[sub_dir["d_lbl"] >= 0]
        gdir = sub_dir.groupby("target_ensembl_id")["d_lbl"].agg(["mean", "count"])
        pure = gdir[(gdir["mean"] == 1.0) | (gdir["mean"] == 0.0)]
        dir_labels = {str(g): int(round(row["mean"])) for g, row in pure.iterrows() if str(g) in feat.index}

        # Curated synergistic / co-targeted positive pairs from BOTH:
        #   (a) ClinicalTrials.gov combination/dual trials
        #   (b) Multi-target / bispecific clinical drugs (2 <= n_targets <= 5)
        pos_pairs = set()
        # (a) ClinicalTrials.gov
        sub_ct = ct_df[ct_df["query_disease"] == dis]
        for _, row in sub_ct.iterrows():
            txt = f"{row.get('title', '')} {row.get('interventions', '')}".lower()
            found_drugs = []
            for tok, tset in token_to_targets.items():
                if re.search(rf"\b{re.escape(tok)}\b", txt):
                    found_drugs.append((tok, tset))
            # Add cross-drug pairs
            for i in range(len(found_drugs)):
                for j in range(i + 1, len(found_drugs)):
                    for ta in found_drugs[i][1]:
                        for tb in found_drugs[j][1]:
                            if ta != tb and ta in feat.index and tb in feat.index:
                                pos_pairs.add(tuple(sorted((ta, tb))))

        # (b) Multi-target / bispecific clinical drugs (exclude overly promiscuous >5 targets)
        for did, grp in cdf.dropna(subset=["drug_id", "target_ensembl_id"]).groupby("drug_id"):
            tlist = sorted({str(t) for t in grp["target_ensembl_id"] if str(t) in feat.index})
            if 2 <= len(tlist) <= 5:
                for ta, tb in itertools.combinations(tlist, 2):
                    pos_pairs.add((ta, tb))

        pos_pairs_list = sorted(pos_pairs)

        # Build degree- and tractability-matched negative pairs (5 negatives per positive)
        # Pool of candidate genes: genes in universe with positive intrinsic tractability or PPI degree > 0
        cand_pool = [
            g for g in universe
            if (float(feat.loc[g, "intrinsic_any_tract_score"]) > 0 or float(feat.loc[g, "ppi_deg400_log"]) > 0)
        ]
        # Stratify candidate genes into (deg_bin, tract_bin) buckets
        deg_vals = feat.loc[cand_pool, "ppi_deg400_log"].to_numpy()
        tr_vals = feat.loc[cand_pool, "intrinsic_any_tract_score"].to_numpy()
        deg_q = np.quantile(deg_vals, [0.33, 0.67])
        tr_q = np.quantile(tr_vals, [0.5])

        def bucket_of(g: str) -> Tuple[int, int]:
            dv = float(feat.loc[g, "ppi_deg400_log"])
            tv = float(feat.loc[g, "intrinsic_any_tract_score"])
            return (int(np.searchsorted(deg_q, dv)), int(np.searchsorted(tr_q, tv)))

        buckets: Dict[Tuple[int, int], List[str]] = {}
        for g in cand_pool:
            buckets.setdefault(bucket_of(g), []).append(g)

        neg_pairs = set()
        target_n_neg = 5 * len(pos_pairs_list)
        attempts = 0
        while len(neg_pairs) < target_n_neg and attempts < target_n_neg * 25:
            attempts += 1
            pa, pb = pos_pairs_list[int(rng.integers(0, len(pos_pairs_list)))]
            ba, bb = bucket_of(pa), bucket_of(pb)
            pool_a = buckets.get(ba, cand_pool)
            pool_b = buckets.get(bb, cand_pool)
            ga = pool_a[int(rng.integers(0, len(pool_a)))]
            gb = pool_b[int(rng.integers(0, len(pool_b)))]
            if ga == gb:
                continue
            pair = tuple(sorted((ga, gb)))
            if pair not in pos_pairs and pair not in neg_pairs:
                neg_pairs.add(pair)

        pair_labels = {p: 1 for p in pos_pairs_list}
        for p in sorted(neg_pairs):
            pair_labels[p] = 0

        # Build hard-matched negative pairs from:
        #   (1) Clinical-target pool (pos_genes, degree-matched) at 5:1 and 10:1
        #   (2) Clinical + top-300 non-clinical associated pool (degree-matched) at 10:1
        def _sample_degree_matched_negs(pool_genes: List[str], ratio: int, local_rng: np.random.Generator) -> Dict[Tuple[str, str], int]:
            p_deg = feat.loc[pool_genes, "ppi_deg400_log"].to_numpy()
            dq = np.quantile(p_deg, [0.33, 0.67]) if len(p_deg) >= 6 else np.array([0.0, 1.0])

            def dbucket(g: str) -> int:
                return int(np.searchsorted(dq, float(feat.loc[g, "ppi_deg400_log"])))

            dbuckets: Dict[int, List[str]] = {}
            for g in pool_genes:
                dbuckets.setdefault(dbucket(g), []).append(g)

            hard_negs = set()
            n_target = ratio * len(pos_pairs_list)
            att = 0
            while len(hard_negs) < n_target and att < n_target * 40:
                att += 1
                pa, pb = pos_pairs_list[int(local_rng.integers(0, len(pos_pairs_list)))]
                ba, bb = dbucket(pa), dbucket(pb)
                la = dbuckets.get(ba, pool_genes)
                lb = dbuckets.get(bb, pool_genes)
                ga = la[int(local_rng.integers(0, len(la)))]
                gb = lb[int(local_rng.integers(0, len(lb)))]
                if ga == gb:
                    continue
                pair = tuple(sorted((ga, gb)))
                if pair not in pos_pairs and pair not in hard_negs:
                    hard_negs.add(pair)
            out_lbl = {p: 1 for p in pos_pairs_list}
            for p in sorted(hard_negs):
                out_lbl[p] = 0
            return out_lbl

        clin_pool = sorted(pos_genes)
        # Top-300 non-clinical associated targets by simple multi-omic evidence rank + clinical targets
        u_df = feat.loc[universe]
        ev_score = (
            u_df["own_genetic_sum"].rank(pct=True)
            + u_df["rwr_genetic_log"].rank(pct=True)
            + u_df["intrinsic_any_tract_score"].rank(pct=True)
            + u_df["ds_europepmc"].rank(pct=True)
        )
        top_assoc = list(ev_score.sort_values(ascending=False).head(300).index)
        clin_top_pool = sorted(set(clin_pool) | set(top_assoc))

        hard_clin_5x = _sample_degree_matched_negs(clin_pool, 5, np.random.default_rng(seed + 101))
        hard_clin_10x = _sample_degree_matched_negs(clin_pool, 10, np.random.default_rng(seed + 202))
        hard_clin_20x = _sample_degree_matched_negs(clin_pool, 20, np.random.default_rng(seed + 404))
        hard_pool_10x = _sample_degree_matched_negs(clin_top_pool, 10, np.random.default_rng(seed + 303))

        data["diseases"][dis] = {
            "universe": universe,
            "labels": labels,
            "pos_genes": pos_genes,
            "yr_map": yr_map,
            "chroms": chroms,
            "dir_labels": dir_labels,
            "pair_labels": pair_labels,
            "hard_clin_pair_labels_5x": hard_clin_5x,
            "hard_clin_pair_labels_10x": hard_clin_10x,
            "hard_clin_pair_labels_20x": hard_clin_20x,
            "hard_pool_pair_labels_10x": hard_pool_10x,
            "n_pos_pairs": len(pos_pairs_list),
            "n_neg_pairs": len(neg_pairs),
        }

    data["all_genome_genes"] = sorted(set(feat_a.index) & set(feat_ad.index))
    return data


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> float:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.sum(y_true[top_idx] == 1)) / float(n_pos)


def enrichment_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> float:
    base = float(np.mean(y_true))
    if base <= 0:
        return 0.0
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[top_idx])) / base


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_score))
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        vals.append(float(metric_fn(y_true[idx], y_score[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi)}


def paired_bootstrap_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired stratified bootstrap test for H1: metric(A) != metric(B)."""
    rng = np.random.default_rng(seed)
    delta_point = float(metric_fn(y_true, score_a) - metric_fn(y_true, score_b))
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        deltas.append(float(metric_fn(y_true[idx], score_a[idx]) - metric_fn(y_true[idx], score_b[idx])))
    arr = np.asarray(deltas, dtype=float)
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"delta": delta_point, "ci_lo": float(lo), "ci_hi": float(hi), "p_value": p_two}


def evaluate_module(mod, bench: Dict[str, object], seed: int = 42, run_extra_splits: bool = True) -> Dict[str, object]:
    """Run full leak-free evaluation of a prioritizer module conforming to scoring/interface.md."""
    out: Dict[str, object] = {"oof": {}}

    # 1. Single-target 5-fold Stratified CV (Asthma & AD)
    for dis in ("asthma", "atopic_dermatitis"):
        dinfo = bench["diseases"][dis]
        genes = np.array(dinfo["universe"])
        y = np.array([dinfo["labels"][g] for g in genes], dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(genes), dtype=float)
        for tr, te in skf.split(genes, y):
            tr_lbl = {str(genes[i]): int(y[i]) for i in tr}
            # Ensure held-out DPG controls are NEVER in train_labels for asthma
            if dis == "asthma":
                for ctrl_id in HELD_OUT_CONTROLS.values():
                    tr_lbl.pop(ctrl_id, None)
            preds = mod.score_targets(dis, [str(genes[i]) for i in te], train_labels=tr_lbl, source_disease=dis)
            for i in te:
                oof[i] = float(preds[str(genes[i])])

        out[f"{dis}_target_auprc"] = float(average_precision_score(y, oof))
        out[f"{dis}_target_auroc"] = float(roc_auc_score(y, oof))
        out[f"{dis}_recall_at_50"] = recall_at_k(y, oof, 50)
        out[f"{dis}_enrichment_at_50"] = enrichment_at_k(y, oof, 50)
        out["oof"][f"target_{dis}"] = (y, oof)

        # Held-out DPG positive controls percentile rank (full asthma universe, controls excluded from train)
        if dis == "asthma":
            tr_no_ctrl = {str(g): int(dinfo["labels"][g]) for g in genes if str(g) not in HELD_OUT_CONTROLS.values()}
            # Score full universe via OOF for non-controls and held-out model for controls
            ctrl_preds = mod.score_targets("asthma", list(genes), train_labels=tr_no_ctrl, source_disease="asthma")
            all_scores = np.array([ctrl_preds[str(g)] for g in genes], dtype=float)
            ctrl_pcts = {}
            for sym, gid in HELD_OUT_CONTROLS.items():
                sc = ctrl_preds[gid]
                pct = float(np.mean(all_scores <= sc))
                ctrl_pcts[sym] = pct
            out["dpg_positive_controls"] = ctrl_pcts
            out["dpg_positive_control_mean_percentile"] = float(np.mean(list(ctrl_pcts.values())))

        if run_extra_splits:
            # Chromosome-grouped 5-fold CV (prevents cis-locus leakage!)
            groups = np.array([dinfo["chroms"][g] for g in genes])
            gkf = GroupKFold(n_splits=5)
            oof_chr = np.zeros(len(genes), dtype=float)
            for tr, te in gkf.split(genes, y, groups):
                tr_lbl = {str(genes[i]): int(y[i]) for i in tr}
                preds = mod.score_targets(dis, [str(genes[i]) for i in te], train_labels=tr_lbl, source_disease=dis)
                for i in te:
                    oof_chr[i] = float(preds[str(genes[i])])
            out[f"{dis}_chr_group_auprc"] = float(average_precision_score(y, oof_chr))

            # Temporal split: train on targets with earliest_trial_year < 2018 (plus negatives), test on >= 2018 vs negatives
            yr_map = dinfo["yr_map"]
            late_pos = {g for g in dinfo["pos_genes"] if yr_map.get(g, 2000) >= 2018}
            early_pos = dinfo["pos_genes"] - late_pos
            if len(late_pos) >= 8:
                tr_temp = {g: (1 if g in early_pos else 0) for g in genes if g not in late_pos}
                te_genes = [g for g in genes if g not in early_pos]
                y_te = np.array([1 if g in late_pos else 0 for g in te_genes], dtype=int)
                p_te = mod.score_targets(dis, te_genes, train_labels=tr_temp, source_disease=dis)
                s_te = np.array([p_te[g] for g in te_genes], dtype=float)
                out[f"{dis}_temporal_2018_auprc"] = float(average_precision_score(y_te, s_te))

    out["single_target_auprc"] = 0.5 * (out["asthma_target_auprc"] + out["atopic_dermatitis_target_auprc"])

    # 2. Zero-shot Cross-Disease Transfer (strictly non-overlapping targets!)
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_universe = sorted(
        set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"])
    )
    all_genome_genes = bench["all_genome_genes"]
    xfer_auprcs = []
    xfer_union_auprcs = []
    xfer_genome_auprcs = []

    train_universes_to_eval = ["src_assoc", "union", "full_genome"] if run_extra_splits else ["src_assoc"]
    test_universes = ("tgt_assoc", "union", "full_genome")
    transfer_matrix: Dict[str, Dict[str, Dict[str, float]]] = {}

    for tr_u in train_universes_to_eval:
        transfer_matrix[tr_u] = {te_u: {} for te_u in test_universes}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only_pos = src_info["pos_genes"] - overlap_pos
            dir_tag = "asthma_to_ad" if src == "asthma" else "ad_to_asthma"

            if tr_u == "src_assoc":
                tr_lbl = dict(src_info["labels"])
            elif tr_u == "union":
                tr_lbl = {g: (1 if g in src_info["pos_genes"] else 0) for g in union_universe}
            elif tr_u == "full_genome":
                tr_lbl = {g: (1 if g in src_info["pos_genes"] else 0) for g in all_genome_genes}
            else:
                raise ValueError(f"Unknown train_universe: {tr_u}")

            test_pools = {
                "tgt_assoc": [g for g in tgt_info["universe"] if g not in overlap_pos],
                "union": [g for g in union_universe if g not in overlap_pos],
                "full_genome": [g for g in all_genome_genes if g not in overlap_pos],
            }

            for te_u in test_universes:
                te_genes = test_pools[te_u]
                y_te = np.array([1 if g in tgt_info["pos_genes"] else 0 for g in te_genes], dtype=int)
                preds = mod.score_targets(tgt, te_genes, train_labels=tr_lbl, source_disease=src)
                s_te = np.array([preds[g] for g in te_genes], dtype=float)
                ap = float(average_precision_score(y_te, s_te))
                au = float(roc_auc_score(y_te, s_te))
                top50_idx = np.argsort(s_te)[::-1][:50]
                src_only_fp50 = float(np.mean([te_genes[i] in src_only_pos for i in top50_idx]))

                cell = transfer_matrix[tr_u][te_u]
                cell[f"{dir_tag}_auprc"] = ap
                cell[f"{dir_tag}_auroc"] = au
                cell[f"{dir_tag}_top50_src_only_fp_rate"] = src_only_fp50

                # Preserve exact legacy top-level keys for default train_universe == "src_assoc"
                if tr_u == "src_assoc":
                    if te_u == "tgt_assoc":
                        out[f"transfer_{src}_to_{tgt}_auprc"] = ap
                        out[f"transfer_{src}_to_{tgt}_auroc"] = au
                        out[f"transfer_{src}_to_{tgt}_top50_src_only_fp_rate"] = src_only_fp50
                        out["oof"][f"transfer_{src}_to_{tgt}"] = (y_te, s_te)
                        xfer_auprcs.append(ap)
                    elif te_u == "union":
                        out[f"transfer_union_{src}_to_{tgt}_auprc"] = ap
                        out[f"transfer_union_{src}_to_{tgt}_auroc"] = au
                        out[f"transfer_union_{src}_to_{tgt}_top50_src_only_fp_rate"] = src_only_fp50
                        out["oof"][f"transfer_union_{src}_to_{tgt}"] = (y_te, s_te)
                        xfer_union_auprcs.append(ap)
                    elif te_u == "full_genome":
                        out[f"transfer_genome_{src}_to_{tgt}_auprc"] = ap
                        out[f"transfer_genome_{src}_to_{tgt}_auroc"] = au
                        out[f"transfer_genome_{src}_to_{tgt}_top50_src_only_fp_rate"] = src_only_fp50
                        out["oof"][f"transfer_genome_{src}_to_{tgt}"] = (y_te, s_te)
                        xfer_genome_auprcs.append(ap)

        for te_u in test_universes:
            cell = transfer_matrix[tr_u][te_u]
            cell["mean_auprc"] = 0.5 * (cell["asthma_to_ad_auprc"] + cell["ad_to_asthma_auprc"])
            cell["mean_auroc"] = 0.5 * (cell["asthma_to_ad_auroc"] + cell["ad_to_asthma_auroc"])
            cell["mean_top50_src_only_fp_rate"] = 0.5 * (
                cell["asthma_to_ad_top50_src_only_fp_rate"] + cell["ad_to_asthma_top50_src_only_fp_rate"]
            )

    out["cross_disease_transfer_auprc"] = float(np.mean(xfer_auprcs))
    out["cross_disease_transfer_union_auprc"] = float(np.mean(xfer_union_auprcs))
    out["cross_disease_transfer_genome_auprc"] = float(np.mean(xfer_genome_auprcs))
    out["transfer_multi_universe"] = transfer_matrix
    if run_extra_splits:
        out["transfer_tr_union_te_union_auprc"] = transfer_matrix["union"]["union"]["mean_auprc"]
        out["transfer_tr_genome_te_genome_auprc"] = transfer_matrix["full_genome"]["full_genome"]["mean_auprc"]
        out["transfer_tr_genome_te_union_auprc"] = transfer_matrix["full_genome"]["union"]["mean_auprc"]
        out["transfer_all_9regimes_mean_auprc"] = float(
            np.mean([transfer_matrix[tr_u][te_u]["mean_auprc"] for tr_u in train_universes_to_eval for te_u in test_universes])
        )

    # 3. Modulation Direction 5-fold Stratified CV (Balanced Accuracy at threshold 0.5!)
    dir_baccs = []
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
            preds = mod.predict_modulation_direction(dis, [str(d_genes[i]) for i in te], train_directions=tr_d)
            for i in te:
                oof_p[i] = float(preds[str(d_genes[i])])
        y_hat = (oof_p >= 0.5).astype(int)
        bacc = float(balanced_accuracy_score(y_d, y_hat))
        acc = float(np.mean(y_d == y_hat))
        mf1 = float(f1_score(y_d, y_hat, average="macro"))
        au = float(roc_auc_score(y_d, oof_p))
        out[f"{dis}_dir_balanced_accuracy"] = bacc
        out[f"{dis}_dir_accuracy"] = acc
        out[f"{dis}_dir_macro_f1"] = mf1
        out[f"{dis}_dir_auroc"] = au
        out["oof"][f"dir_{dis}"] = (y_d, oof_p)
        dir_baccs.append(bacc)

        if dis == "asthma":
            tr_d_no_ctrl = {g: v for g, v in dlbl.items() if g not in HELD_OUT_CONTROLS.values()}
            c_preds = mod.predict_modulation_direction("asthma", list(HELD_OUT_CONTROLS.values()), train_directions=tr_d_no_ctrl)
            out["dpg_control_directions"] = {sym: float(c_preds[gid]) for sym, gid in HELD_OUT_CONTROLS.items()}
    out["modulation_direction_balanced_accuracy"] = float(np.mean(dir_baccs))

    # 4. Synergistic Target-Pair Recovery (5-fold Stratified CV + Target-Disjoint CV!)
    pair_auprcs = []
    for dis in ("asthma", "atopic_dermatitis"):
        plbl = bench["diseases"][dis]["pair_labels"]
        pairs = sorted(plbl.keys())
        y_p = np.array([plbl[p] for p in pairs], dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_s = np.zeros(len(pairs), dtype=float)
        for tr, te in skf.split(np.arange(len(pairs)), y_p):
            tr_p = {pairs[i]: int(y_p[i]) for i in tr}
            te_pairs = [pairs[i] for i in te]
            preds = mod.score_target_pairs(dis, te_pairs, train_pair_labels=tr_p)
            for i in te:
                oof_s[i] = float(preds[pairs[i]])
        ap = float(average_precision_score(y_p, oof_s))
        au = float(roc_auc_score(y_p, oof_s))
        en25 = enrichment_at_k(y_p, oof_s, 25)
        out[f"{dis}_synergy_pair_auprc"] = ap
        out[f"{dis}_synergy_pair_auroc"] = au
        out[f"{dis}_synergy_enrichment_at_25"] = en25
        out["oof"][f"pair_{dis}"] = (y_p, oof_s)
        pair_auprcs.append(ap)

        if run_extra_splits:
            # Strict target-disjoint 5-fold CV: assign every unique gene to 1 of 5 folds;
            # a test pair is evaluated using ONLY train pairs sharing ZERO genes with the test pair!
            all_p_genes = sorted({g for p in pairs for g in p})
            rng_td = np.random.default_rng(seed + 17)
            g_fold = {g: int(f) for g, f in zip(all_p_genes, rng_td.integers(0, 5, size=len(all_p_genes)))}
            oof_td = np.full(len(pairs), np.nan, dtype=float)
            for f in range(5):
                # Test pairs: at least one gene in fold f; Train pairs: NEITHER gene in fold f
                te_idx = [i for i, (a, b) in enumerate(pairs) if g_fold[a] == f and g_fold[b] == f or (g_fold[a] == f and g_fold[b] > f) or (g_fold[b] == f and g_fold[a] > f)]
                # Cleaner: test fold = pairs with min(g_fold[a], g_fold[b]) == f; train = pairs with ZERO gene overlap with any test pair gene
                te_idx = [i for i, (a, b) in enumerate(pairs) if min(g_fold[a], g_fold[b]) == f]
                te_genes_set = {g for i in te_idx for g in pairs[i]}
                tr_p = {pairs[i]: int(y_p[i]) for i in range(len(pairs)) if pairs[i][0] not in te_genes_set and pairs[i][1] not in te_genes_set}
                if te_idx and len(set(tr_p.values())) >= 2:
                    preds = mod.score_target_pairs(dis, [pairs[i] for i in te_idx], train_pair_labels=tr_p)
                    for i in te_idx:
                        oof_td[i] = float(preds[pairs[i]])
            valid_td = np.isfinite(oof_td)
            if valid_td.sum() > 20 and len(set(y_p[valid_td])) >= 2:
                out[f"{dis}_synergy_target_disjoint_auprc"] = float(average_precision_score(y_p[valid_td], oof_td[valid_td]))

            # Hard-matched negative pair benchmarks (clinical-target pool 5x/10x/20x & clinical+top300 pool 10x)
            for hkey, hprefix in [
                ("hard_clin_pair_labels_5x", "hard_clin5x"),
                ("hard_clin_pair_labels_10x", "hard_clin10x"),
                ("hard_clin_pair_labels_20x", "hard_clin20x"),
                ("hard_pool_pair_labels_10x", "hard_pool10x"),
            ]:
                hplbl = bench["diseases"][dis][hkey]
                hpairs = sorted(hplbl.keys())
                hy = np.array([hplbl[p] for p in hpairs], dtype=int)
                hskf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                hoof = np.zeros(len(hpairs), dtype=float)
                for tr, te in hskf.split(np.arange(len(hpairs)), hy):
                    tr_p = {hpairs[i]: int(hy[i]) for i in tr}
                    preds = mod.score_target_pairs(dis, [hpairs[i] for i in te], train_pair_labels=tr_p)
                    for i in te:
                        hoof[i] = float(preds[hpairs[i]])
                out[f"{dis}_synergy_{hprefix}_auprc"] = float(average_precision_score(hy, hoof))
                out[f"{dis}_synergy_{hprefix}_auroc"] = float(roc_auc_score(hy, hoof))

                # Strict target-disjoint 5-fold CV on hard-matched pairs
                hall_g = sorted({g for p in hpairs for g in p})
                hrng_td = np.random.default_rng(seed + 17)
                hg_fold = {g: int(f) for g, f in zip(hall_g, hrng_td.integers(0, 5, size=len(hall_g)))}
                hoof_td = np.full(len(hpairs), np.nan, dtype=float)
                for f in range(5):
                    te_idx = [i for i, (a, b) in enumerate(hpairs) if min(hg_fold[a], hg_fold[b]) == f]
                    te_gset = {g for i in te_idx for g in hpairs[i]}
                    tr_p = {
                        hpairs[i]: int(hy[i])
                        for i in range(len(hpairs))
                        if hpairs[i][0] not in te_gset and hpairs[i][1] not in te_gset
                    }
                    if te_idx and len(set(tr_p.values())) >= 2:
                        preds = mod.score_target_pairs(dis, [hpairs[i] for i in te_idx], train_pair_labels=tr_p)
                        for i in te_idx:
                            hoof_td[i] = float(preds[hpairs[i]])
                hvalid = np.isfinite(hoof_td)
                if hvalid.sum() > 20 and len(set(hy[hvalid])) >= 2:
                    out[f"{dis}_synergy_{hprefix}_td_auprc"] = float(average_precision_score(hy[hvalid], hoof_td[hvalid]))
                    out[f"{dis}_synergy_{hprefix}_td_auroc"] = float(roc_auc_score(hy[hvalid], hoof_td[hvalid]))

    out["synergy_pair_auprc"] = float(np.mean(pair_auprcs))
    if run_extra_splits:
        if "asthma_synergy_target_disjoint_auprc" in out and "atopic_dermatitis_synergy_target_disjoint_auprc" in out:
            out["synergy_easy_univ_5x_td_auprc"] = 0.5 * (
                out["asthma_synergy_target_disjoint_auprc"] + out["atopic_dermatitis_synergy_target_disjoint_auprc"]
            )
        for hprefix in ("hard_clin5x", "hard_clin10x", "hard_clin20x", "hard_pool10x"):
            out[f"synergy_{hprefix}_auprc"] = 0.5 * (
                out[f"asthma_synergy_{hprefix}_auprc"] + out[f"atopic_dermatitis_synergy_{hprefix}_auprc"]
            )
            if f"asthma_synergy_{hprefix}_td_auprc" in out and f"atopic_dermatitis_synergy_{hprefix}_td_auprc" in out:
                out[f"synergy_{hprefix}_td_auprc"] = 0.5 * (
                    out[f"asthma_synergy_{hprefix}_td_auprc"] + out[f"atopic_dermatitis_synergy_{hprefix}_td_auprc"]
                )
        # Composite hard-negative selection criterion (mean of TD + stratified across hard_clin10x, hard_clin20x, hard_pool10x)
        sel_keys = [
            "synergy_hard_clin10x_td_auprc",
            "synergy_hard_clin20x_td_auprc",
            "synergy_hard_pool10x_td_auprc",
            "synergy_hard_clin10x_auprc",
            "synergy_hard_pool10x_auprc",
        ]
        if all(k in out for k in sel_keys):
            out["synergy_hard_composite_auprc"] = float(np.mean([out[k] for k in sel_keys]))
            for dis in ("asthma", "atopic_dermatitis"):
                d_keys = [
                    f"{dis}_synergy_hard_clin10x_td_auprc",
                    f"{dis}_synergy_hard_clin20x_td_auprc",
                    f"{dis}_synergy_hard_pool10x_td_auprc",
                    f"{dis}_synergy_hard_clin10x_auprc",
                    f"{dis}_synergy_hard_pool10x_auprc",
                ]
                out[f"{dis}_synergy_hard_composite_auprc"] = float(np.mean([out[k] for k in d_keys]))
    return out


def evaluate_synergy_only(
    mod,
    bench: Dict[str, object],
    seed: int = 42,
    td_seeds: Tuple[int, ...] = (17, 37, 57, 77, 97),
) -> Dict[str, object]:
    """Fast per-disease hard-negative synergy benchmark suite (stratified + single-seed & multi-seed TD)."""
    out: Dict[str, object] = {}
    bench_specs = [
        ("pair_labels", "easy_univ_5x"),
        ("hard_clin_pair_labels_10x", "hard_clin10x"),
        ("hard_clin_pair_labels_20x", "hard_clin20x"),
        ("hard_pool_pair_labels_10x", "hard_pool10x"),
    ]
    for dis in ("asthma", "atopic_dermatitis"):
        for hkey, hprefix in bench_specs:
            hplbl = bench["diseases"][dis][hkey]
            hpairs = sorted(hplbl.keys())
            hy = np.array([hplbl[p] for p in hpairs], dtype=int)

            # 5-fold Stratified CV
            hskf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            hoof = np.zeros(len(hpairs), dtype=float)
            for tr, te in hskf.split(np.arange(len(hpairs)), hy):
                tr_p = {hpairs[i]: int(hy[i]) for i in tr}
                preds = mod.score_target_pairs(dis, [hpairs[i] for i in te], train_pair_labels=tr_p)
                for i in te:
                    hoof[i] = float(preds[hpairs[i]])
            out[f"{dis}_{hprefix}_strat_auprc"] = float(average_precision_score(hy, hoof))
            out[f"{dis}_{hprefix}_strat_auroc"] = float(roc_auc_score(hy, hoof))

            # Target-disjoint 5-fold CV (seed+17 exact match to evaluate_module + multi-seed mean)
            hall_g = sorted({g for p in hpairs for g in p})
            td_aps = []
            td_aus = []
            for s_off in td_seeds:
                hrng_td = np.random.default_rng(seed + s_off)
                hg_fold = {g: int(f) for g, f in zip(hall_g, hrng_td.integers(0, 5, size=len(hall_g)))}
                hoof_td = np.full(len(hpairs), np.nan, dtype=float)
                for f in range(5):
                    te_idx = [i for i, (a, b) in enumerate(hpairs) if min(hg_fold[a], hg_fold[b]) == f]
                    te_gset = {g for i in te_idx for g in hpairs[i]}
                    tr_p = {
                        hpairs[i]: int(hy[i])
                        for i in range(len(hpairs))
                        if hpairs[i][0] not in te_gset and hpairs[i][1] not in te_gset
                    }
                    if te_idx and len(set(tr_p.values())) >= 2:
                        preds = mod.score_target_pairs(dis, [hpairs[i] for i in te_idx], train_pair_labels=tr_p)
                        for i in te_idx:
                            hoof_td[i] = float(preds[hpairs[i]])
                hvalid = np.isfinite(hoof_td)
                if hvalid.sum() > 20 and len(set(hy[hvalid])) >= 2:
                    ap_s = float(average_precision_score(hy[hvalid], hoof_td[hvalid]))
                    au_s = float(roc_auc_score(hy[hvalid], hoof_td[hvalid]))
                    td_aps.append(ap_s)
                    td_aus.append(au_s)
                    if s_off == 17:
                        out[f"{dis}_{hprefix}_td_auprc"] = ap_s
                        out[f"{dis}_{hprefix}_td_auroc"] = au_s
            if td_aps:
                out[f"{dis}_{hprefix}_td5_auprc"] = float(np.mean(td_aps))
                out[f"{dis}_{hprefix}_td5_auroc"] = float(np.mean(td_aus))

    for _, hprefix in bench_specs:
        for suf in ("strat_auprc", "strat_auroc", "td_auprc", "td_auroc", "td5_auprc", "td5_auroc"):
            ak = f"asthma_{hprefix}_{suf}"
            dk = f"atopic_dermatitis_{hprefix}_{suf}"
            if ak in out and dk in out:
                out[f"mean_{hprefix}_{suf}"] = 0.5 * (out[ak] + out[dk])

    # Primary selection composite: mean of hard_clin10x_td, hard_clin20x_td, hard_pool10x_td, hard_clin10x_strat, hard_pool10x_strat
    for pref in ("asthma", "atopic_dermatitis", "mean"):
        comp_1s = [
            out[f"{pref}_hard_clin10x_td_auprc"],
            out[f"{pref}_hard_clin20x_td_auprc"],
            out[f"{pref}_hard_pool10x_td_auprc"],
            out[f"{pref}_hard_clin10x_strat_auprc"],
            out[f"{pref}_hard_pool10x_strat_auprc"],
        ]
        comp_5s = [
            out[f"{pref}_hard_clin10x_td5_auprc"],
            out[f"{pref}_hard_clin20x_td5_auprc"],
            out[f"{pref}_hard_pool10x_td5_auprc"],
            out[f"{pref}_hard_clin10x_strat_auprc"],
            out[f"{pref}_hard_pool10x_strat_auprc"],
        ]
        out[f"{pref}_hard_composite_auprc"] = float(np.mean(comp_1s))
        out[f"{pref}_hard_composite_td5_auprc"] = float(np.mean(comp_5s))
    return out


if __name__ == "__main__":
    bench = build_benchmark_data()
    for dis in ("asthma", "atopic_dermatitis"):
        d = bench["diseases"][dis]
        print(f"{dis}: universe={len(d['universe'])}, pos_targets={len(d['pos_genes'])}, dir_targets={len(d['dir_labels'])}, pos_pairs={d['n_pos_pairs']}, neg_pairs={d['n_neg_pairs']}")
    base_mod = load_module_from_path("multiomic_baseline", WS / "baselines" / "multiomic_baseline.py")
    res = evaluate_module(base_mod, bench)
    res_clean = {k: v for k, v in res.items() if k != "oof"}
    print("\n=== REFERENCE BASELINE (baselines/multiomic_baseline.py) ===")
    print(json.dumps(res_clean, indent=2))
