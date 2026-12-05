"""Transfer v4: Verify Open Targets selection-collider (P(y=1 | nonclin_OT == 0) ~ 1.0 in src_univ)
and evaluate automatic leak-free de-colliding (fitting transfer strictly on train_labels with
src_nonclin_ot > 0 when collider bias is detected) across alignments, feature sets, and models."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri
from src.local_eval import build_benchmark_data

TRANSFER_CORE = [
    # Disease-conditioned genetic / functional evidence
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_expression_atlas",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_max_score", "ev_gwas_sum_log",
    "ev_impc_max_score", "ev_burden_max_score",
    # Disease-conditioned transcriptomics & aligned target-tissue HPA
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "hpa_target_epithelium_mean", "hpa_target_tissue", "hpa_allergic_enrichment_ratio",
    "hpa_type2_immune_mean", "hpa_innate_myeloid_mean", "hpa_tissue_tau", "hpa_celltype_tau",
    # Disease-conditioned network propagation & LOO pathway enrichment
    "rwr_genetic_log", "rwr_geo_log", "nbr_gen_mean", "nbr_gen_max",
    "guney_prox_z", "pw_loo_genetic_max", "pw_loo_genetic_mean", "pw_loo_geo_max",
    # Compact intrinsic druggability & constraint
    "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z",
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
    "intrinsic_sm_score", "intrinsic_ab_score", "intrinsic_any_tract_score",
    # Disease-evidence x tractability interactions
    "genetic_x_tract", "rwr_x_tract", "geo_x_tract", "pw_gen_x_tract", "allergic_expr_x_tract",
]
LIT_FULL = ["ds_europepmc", "rwr_lit_log", "pw_loo_lit_max", "lit_x_genetic", "lit_x_tract"]
LIT_CORE = ["ds_europepmc", "lit_x_genetic", "lit_x_tract"]
LLM_PRIO = ["llm_priority"]

# Purely non-clinical Open Targets datasource columns that determine table membership
OT_NONCLIN_COLS = [
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
    "ds_expression_atlas", "ds_uniprot_literature", "ds_genomics_england",
    "ds_europepmc", "dt_genetic_association", "dt_animal_model",
    "dt_rna_expression", "dt_genetic_literature", "dt_literature",
]

INVERT_COLS = {"guney_prox_z", "gnomad_lof_oe"}
BINARY_COLS = {
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_ab_uniprot_sigp_or_tmhmm",
}


def build_views():
    pri._load_feature_store()
    mats = pri._CACHE["mats"]
    mats_z = pri._CACHE["mats_z"]
    all_cols = pri._CACHE["all_cols"]
    c2i = pri._CACHE["col_to_idx"]
    ot_idx = [c2i[c] for c in OT_NONCLIN_COLS if c in c2i]

    has_ot_nonclin = {}
    mats_tail = {}
    mats_spz = {}
    for dis, m in mats.items():
        has_ot_nonclin[dis] = (m[:, ot_idx].sum(axis=1) > 1e-12)
        n, d = m.shape
        out_tail = np.zeros_like(m, dtype=np.float64)
        out_spz = np.zeros_like(m, dtype=np.float64)
        for j, cname in enumerate(all_cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in BINARY_COLS:
                out_tail[:, j] = col
                out_spz[:, j] = col
                continue
            v = -col if cname in INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n + 1), 1.0))
            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in INVERT_COLS:
                out_tail[:, j] = np.where(col > 0.0, tv, 0.0)
            else:
                out_tail[:, j] = tv

            if cmin >= -1e-12 and z_frac >= 0.20 and cname not in INVERT_COLS:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    out_spz[nz, j] = 0.5 + 2.0 * (stats.rankdata(col[nz]) / float(n_nz))
                elif n_nz == 1:
                    out_spz[nz, j] = 1.5
            else:
                out_spz[:, j] = mats_z[dis][:, j]
        mats_tail[dis] = out_tail
        mats_spz[dis] = out_spz
    return {"raw": mats, "genome_z": mats_z, "tail_log10": mats_tail, "sparse_pct_z": mats_spz}, has_ot_nonclin


def main():
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    views, has_ot = build_views()
    c2i = pri._CACHE["col_to_idx"]
    g2i = pri._CACHE["gene_to_idx"]
    overlap_pos = bench["diseases"]["asthma"]["pos_genes"] & bench["diseases"]["atopic_dermatitis"]["pos_genes"]
    union_univ = sorted(set(bench["diseases"]["asthma"]["universe"]) | set(bench["diseases"]["atopic_dermatitis"]["universe"]))
    all_genome = bench["all_genome_genes"]
    gene_info = pd.read_parquet(WS / "artifacts" / "features" / "gene_info.parquet").set_index("ensembl_id")

    print("=== 1. PROOF OF OPEN TARGETS SELECTION COLLIDER IN src_univ ===", flush=True)
    for dis in ("asthma", "atopic_dermatitis"):
        lbl = bench["diseases"][dis]["labels"]
        gs = sorted(lbl.keys())
        y = np.array([lbl[g] for g in gs], dtype=int)
        ho = np.array([has_ot[dis][g2i[g]] for g in gs], dtype=bool)
        z_pos = int(np.sum((~ho) & (y == 1)))
        z_neg = int(np.sum((~ho) & (y == 0)))
        p_at_z = z_pos / max(z_pos + z_neg, 1)
        print(
            f"  {dis:17s} | total={len(y):5d} pos={y.sum():3d} (base={y.mean():.4f}) | "
            f"nonclin_OT==0: pos={z_pos:3d}, neg={z_neg:4d} => P(y=1|nonclin_OT==0)={p_at_z:.4f}!!",
            flush=True,
        )

    def run_eval(
        label: str,
        view_name: str,
        cols: List[str],
        model_fn,
        decollide_mode: str = "auto",
        train_scope: str = "src_univ",
        show_top: bool = False,
    ):
        c_idx = np.array([c2i[c] for c in cols if c in c2i], dtype=int)
        out = {}
        for src, tgt in [("asthma", "atopic_dermatitis"), ("atopic_dermatitis", "asthma")]:
            src_info = bench["diseases"][src]
            tgt_info = bench["diseases"][tgt]
            src_only = src_info["pos_genes"] - overlap_pos
            if train_scope == "src_univ":
                tr_genes = sorted(src_info["labels"].keys())
                y_tr = np.array([int(src_info["labels"][g]) for g in tr_genes], dtype=int)
            else:
                tr_genes = list(union_univ)
                y_tr = np.array([1 if g in src_info["pos_genes"] else 0 for g in tr_genes], dtype=int)

            ho_tr = np.array([has_ot[src][g2i[g]] for g in tr_genes], dtype=bool)
            n_zero = int(np.sum(~ho_tr))
            p_zero = float(np.mean(y_tr[~ho_tr])) if n_zero > 0 else 0.0
            base_r = float(np.mean(y_tr))
            # Automatic leak-free collider detection: if nonclin_OT==0 has >2x base positive rate (and >=5 samples),
            # the training universe is truncated on overall_score > 0; drop zero-nonclin rows to remove the collider!
            if decollide_mode == "always" or (decollide_mode == "auto" and n_zero >= 5 and p_zero > 2.0 * base_r):
                keep_m = ho_tr
                tr_genes_fit = [g for g, k in zip(tr_genes, keep_m) if k]
                y_tr_fit = y_tr[keep_m]
            else:
                tr_genes_fit = tr_genes
                y_tr_fit = y_tr

            te_all = [g for g in all_genome if g not in overlap_pos]
            gi_tr = np.array([g2i[g] for g in tr_genes_fit], dtype=int)
            gi_te = np.array([g2i[g] for g in te_all], dtype=int)
            X_tr = views[view_name][src][gi_tr][:, c_idx]
            X_te = views[view_name][tgt][gi_te][:, c_idx]

            scores = model_fn(X_tr, y_tr_fit, X_te)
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
                    if show_top:
                        print(f"    Top-12 ({src}->{tgt}, union_univ) [{label}]:", flush=True)
                        for rk_i, idx in enumerate(top50[:12], 1):
                            g = te[idx]
                            sym = str(gene_info.loc[g, "symbol"]) if g in gene_info.index else g
                            tg = "TP" if y[idx] == 1 else ("SRC_ONLY_FP" if g in src_only else "OTHER_FP")
                            m_t = views["raw"][tgt][g2i[g]]
                            print(
                                f"      #{rk_i:2d} {sym:10s} ({tg:11s}) sc={s[idx]:.4f} "
                                f"gen={m_t[c2i['own_genetic_sum']]:.2f} lit={m_t[c2i['ds_europepmc']]:.2f} "
                                f"rwr={m_t[c2i['rwr_genetic_log']]:.2f} tract={m_t[c2i['intrinsic_any_tract_score']]:.2f}",
                                flush=True,
                            )
        for sc in ("tgt", "union", "genome"):
            out[f"mean_{sc}_ap"] = 0.5 * (out[f"a2ad_{sc}_ap"] + out[f"ad2a_{sc}_ap"])
            out[f"mean_{sc}_au"] = 0.5 * (out[f"a2ad_{sc}_au"] + out[f"ad2a_{sc}_au"])
        print(
            f"{label:48s} | tgt={out['mean_tgt_ap']:.4f} ({out['a2ad_tgt_ap']:.4f}/{out['ad2a_tgt_ap']:.4f}) | "
            f"union={out['mean_union_ap']:.4f} ({out['a2ad_union_ap']:.4f}/{out['ad2a_union_ap']:.4f}) | "
            f"genome={out['mean_genome_ap']:.4f} ({out['a2ad_genome_ap']:.4f}/{out['ad2a_genome_ap']:.4f}) | "
            f"au_u={out['mean_union_au']:.4f} | fp50=({out['a2ad_fp50']:.2f}/{out['ad2a_fp50']:.2f})",
            flush=True,
        )
        return out

    def mk_lr(C=0.01):
        def fn(Xtr, ytr, Xte):
            sc = StandardScaler()
            Xt_tr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Xt_te = np.clip(sc.transform(Xte), -6, 6)
            return LogisticRegression(C=C, max_iter=800, random_state=42).fit(Xt_tr, ytr).predict_proba(Xt_te)[:, 1]
        return fn

    def mk_hgb(d=2, leaves=6, ml=40, l2=30.0):
        def fn(Xtr, ytr, Xte):
            return HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.03, max_depth=d, max_leaf_nodes=leaves,
                min_samples_leaf=ml, l2_regularization=l2, max_features=0.65, random_state=42,
            ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return fn

    def mk_et(d=5, ml=12):
        def fn(Xtr, ytr, Xte):
            return ExtraTreesClassifier(
                n_estimators=260, max_depth=d, min_samples_leaf=ml,
                max_features="sqrt", random_state=42, n_jobs=1,
            ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return fn

    def mk_rf(d=5, ml=12):
        def fn(Xtr, ytr, Xte):
            return RandomForestClassifier(
                n_estimators=260, max_depth=d, min_samples_leaf=ml,
                max_features="sqrt", random_state=42, n_jobs=1,
            ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        return fn

    def mk_ens(w_lr, w_hgb, w_et, w_rf, C=0.01, space="prob"):
        def fn(Xtr, ytr, Xte):
            parts = []
            if w_lr > 0:
                parts.append((w_lr, mk_lr(C)(Xtr, ytr, Xte)))
            if w_hgb > 0:
                parts.append((w_hgb, mk_hgb(2, 6, 40, 30.0)(Xtr, ytr, Xte)))
            if w_et > 0:
                parts.append((w_et, mk_et(5, 12)(Xtr, ytr, Xte)))
            if w_rf > 0:
                parts.append((w_rf, mk_rf(5, 12)(Xtr, ytr, Xte)))
            if space == "prob":
                return sum(w * p for w, p in parts)
            elif space == "geom":
                return np.exp(sum(w * np.log(np.clip(p, 1e-4, 1.0)) for w, p in parts))
            else:
                def tl(q):
                    qc = np.clip(q, 0.005, 0.995)
                    return np.log(qc / (1.0 - qc))
                return 1.0 / (1.0 + np.exp(-sum(w * tl(p) for w, p in parts)))
        return fn

    cols_full = TRANSFER_CORE + LIT_FULL + LLM_PRIO
    cols_nollm = TRANSFER_CORE + LIT_FULL
    cols_litcore = TRANSFER_CORE + LIT_CORE + LLM_PRIO
    cols_nolit = TRANSFER_CORE + LLM_PRIO

    print("\n=== 2. EFFECT OF AUTOMATIC DE-COLLIDING (BEFORE vs AFTER) ===", flush=True)
    for dec in ("none", "auto"):
        for vn in ("tail_log10", "genome_z", "sparse_pct_z", "raw"):
            run_eval(f"dec={dec:4s}|{vn:10s}|lr_0.01", vn, cols_full, mk_lr(0.01), decollide_mode=dec)
            run_eval(f"dec={dec:4s}|{vn:10s}|hgb_d2", vn, cols_full, mk_hgb(2, 6, 40, 30.0), decollide_mode=dec)
            run_eval(f"dec={dec:4s}|{vn:10s}|et_d5", vn, cols_full, mk_et(5, 12), decollide_mode=dec)

    print("\n=== 3. DE-COLLIDED FEATURE & ENSEMBLE GRID ===", flush=True)
    for vn in ("tail_log10", "genome_z", "sparse_pct_z"):
        for fname, fcols in [("full", cols_full), ("nollm", cols_nollm), ("litcore", cols_litcore), ("nolit", cols_nolit)]:
            run_eval(f"auto|{vn:10s}|{fname:7s}|ens_prob_30_30_25_15", vn, fcols, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="prob"))
            run_eval(f"auto|{vn:10s}|{fname:7s}|ens_geom_30_30_25_15", vn, fcols, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="geom"))
            run_eval(f"auto|{vn:10s}|{fname:7s}|ens_prob_45_35_20_00", vn, fcols, mk_ens(0.45, 0.35, 0.20, 0.00, C=0.01, space="prob"))
            run_eval(f"auto|{vn:10s}|{fname:7s}|ens_geom_20_30_30_20", vn, fcols, mk_ens(0.20, 0.30, 0.30, 0.20, C=0.01, space="geom"))

    print("\n=== 4. UNION_TR ROBUSTNESS & TOP-12 INSPECTION ===", flush=True)
    run_eval("auto|tail_log10|full|ens_geom_30_30_25_15", "tail_log10", cols_full, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="geom"), show_top=True)
    run_eval("UNION_TR|auto|tail|full|ens_geom_30_30_25_15", "tail_log10", cols_full, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="geom"), train_scope="union_univ")
    run_eval("UNION_TR|always|tail|full|ens_geom_30_30_25_15", "tail_log10", cols_full, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="geom"), decollide_mode="always", train_scope="union_univ")
    run_eval("UNION_TR|auto|genome_z|full|ens_prob_30_30_25_15", "genome_z", cols_full, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="prob"), train_scope="union_univ")
    run_eval("UNION_TR|always|genome_z|full|ens_prob_30_30_25_15", "genome_z", cols_full, mk_ens(0.30, 0.30, 0.25, 0.15, C=0.01, space="prob"), decollide_mode="always", train_scope="union_univ")

    print(f"\n[Done] Transfer v4 finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
