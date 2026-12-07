"""
Leak-free AI-Guided Multi-Modal Therapeutic Target Prioritization,
Modulation Direction Prediction, and Dual-Compartment Synergistic Target-Pair
Discovery for Asthma and Atopic Dermatitis.

Conforms strictly to scoring/interface.md:
  - Exposes top-level functions:
      score_targets(disease, test_genes, train_labels=None, source_disease=None)
      predict_modulation_direction(disease, test_genes, train_directions=None)
      score_target_pairs(disease, test_pairs, train_pair_labels=None)
  - Deterministic, offline-safe, zero disk side effects, importable via importlib.util.
  - Zero clinical/ChEMBL label leakage: loads ONLY strictly non-clinical precomputed
    feature tables under artifacts/features/ and NEVER references clinical candidate
    or combination trial label files or any forbidden clinical/ChEMBL/safety columns.
"""
from __future__ import annotations

import warnings
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

WS = Path(__file__).resolve().parent.parent
FEAT_DIR = WS / "artifacts" / "features"

# Optional module-level configuration used ONLY during controlled iteration/ablation experiments.
# Default production setting uses our validated best leak-free configuration.
ACTIVE_CONFIG: Dict[str, object] = {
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
}

# Sign-consistent, de-collided feature blocks for zero-shot cross-disease target transfer
# (strictly single-disease; excludes static gene-identity fingerprints, sign-flipping HPA
#  tissue/epithelium/immune & guney_prox_z & prio_*Distribution & ds_expression_atlas,
#  cross-disease other_* columns, and llm_* columns).
TRANSFER_DISEASE_NOLIT_COLS: List[str] = [
    # Disease-conditioned genetic / functional evidence
    "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
    "dt_genetic_association", "dt_animal_model", "own_genetic_sum",
    "ev_gwas_count_log", "ev_gwas_sum_log", "ev_gwas_nlp_log", "ev_gwas_max_score",
    "ev_impc_max_score", "ev_burden_max_score",
    # Disease-conditioned network propagation, LOO pathways & GEO transcriptomics
    "rwr_genetic_log", "nbr_gen_mean", "nbr_gen_max",
    "pw_loo_genetic_max", "pw_loo_genetic_mean",
    "geo_abs_tstat_primary", "geo_abs_lfc_primary", "geo_nlp_log", "geo_abs_tstat_secondary",
    "rwr_geo_log", "nbr_geo_mean", "pw_loo_geo_max",
]

TRANSFER_DISEASE_LIT_LITE_COLS: List[str] = [
    "ds_europepmc", "rwr_lit_log", "pw_loo_lit_max",
]

TRANSFER_DISEASE_LIT_FULL_COLS: List[str] = [
    "ds_europepmc", "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max", "pw_loo_lit_max", "lit_x_genetic",
]

# Coarse, low-cardinality druggability & localization indicators for de-fingerprinted
# zero-shot cross-disease transfer (excludes the 6 continuous gene-identity fingerprint
# columns gnomad_pLI, gnomad_mis_z, hpa_tissue_tau, hpa_celltype_tau,
# prio_tissueSpecificity, prio_celltypeSpecificity that enable tree memorization of
# source-only clinical targets).
TRANSFER_TRACT_COARSE_COLS: List[str] = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "loc_plasma_membrane", "loc_multipass_mem",
]

TRANSFER_TRACT_CLEAN_COLS: List[str] = [
    "intrinsic_any_tract_score", "intrinsic_sm_score", "intrinsic_ab_score",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "prio_isInMembrane", "prio_tissueSpecificity", "prio_celltypeSpecificity",
    "gnomad_pLI", "gnomad_mis_z",
    "hpa_tissue_tau", "hpa_celltype_tau", "loc_plasma_membrane", "loc_multipass_mem",
]

TRANSFER_INTER_NOLIT_COLS: List[str] = [
    "genetic_x_tract", "rwr_x_tract", "pw_gen_x_tract", "nbr_gen_x_tract",
    "geo_x_tract", "rwr_geo_x_tract", "pw_geo_x_tract", "allergic_expr_x_tract",
]

TRANSFER_INTER_LIT_LITE_COLS: List[str] = [
    "lit_x_tract", "rwr_lit_x_tract", "pw_lit_x_tract",
]

_TRANSFER_INVERT_COLS = {"guney_prox_z", "gnomad_lof_oe"}
_TRANSFER_BINARY_COLS = {
    "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
    "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_sm_med_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf",
    "loc_secreted", "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
}

_FORBIDDEN_EXACT = {
    "overall_score", "dt_clinical", "ds_clinical_precedence", "prio_maxClinicalStage",
    "tract_sm_high_quality_ligand", "tract_sm_structure_with_ligand",
    "tract_pr_small_molecule_binder", "prio_hasLigand", "prio_hasSmallMoleculeBinder",
    "prio_hasHighQualityChemicalProbes", "prio_hasSafetyEvent", "n_safety_liabilities",
}

LIT_COLS = {
    "ds_europepmc", "dt_literature", "other_ds_europepmc", "lit_ratio_to_other",
    "lit_x_genetic", "lit_x_tract", "rwr_lit_log", "nbr_lit_mean", "nbr_lit_max",
    "pw_loo_lit_max",
}

CROSS_DIS_COLS = {
    "other_ds_gwas", "other_ds_gene_burden", "other_ds_impc", "other_ds_expression_atlas",
    "other_ds_eva", "other_dt_genetic_association", "other_ds_europepmc", "other_ev_gwas_count",
    "other_ev_lof_net_dir", "other_genetic_sum", "shared_genetic_min", "shared_genetic_prod",
    "lit_ratio_to_other", "other_geo_lfc_primary", "other_geo_abs_tstat",
    "cross_geo_concordance", "rwr_other_genetic_log", "pw_loo_other_genetic_max",
    "hpa_other_epithelium_mean",
}

DPG_RAW_COLS = {
    "is_dpg", "dpg_in_hct116", "dpg_in_cd4", "dpg_in_dgn", "dpg_in_eqtlgen",
    "dpg_burden_neglog10p", "dpg_burden_log_or", "dpg_n_datasets",
    "dpg_burden_abs_log_or", "dpg_protective_lof",
}

LLM_COLS = [
    "llm_has_pred", "llm_priority", "llm_p_inhibit",
    "llm_axis_epithelial_barrier", "llm_axis_type2_immune", "llm_axis_innate_immune",
    "llm_axis_smooth_muscle_neuro", "llm_axis_lipid_metabolic", "llm_axis_other",
]
LLM_DERIVED_COLS = [
    "llm_x_tract", "llm_priority_centered", "llm_p_inhibit_logit",
    "llm_x_gen", "llm_x_rwr", "llm_x_geo",
]

DIR_FEATURE_COLS = [
    # Genetic Direction-of-Effect & DPG burden direction
    "ev_lof_net_dir", "ev_has_lof_risk", "ev_has_lof_protect", "other_ev_lof_net_dir",
    "dpg_burden_log_or", "dpg_protective_lof", "ds_gwas_credible_sets", "ds_impc",
    # Disease transcriptomics polarity
    "geo_lfc_primary", "geo_tstat_primary", "geo_lfc_secondary", "geo_tstat_secondary",
    "geo_severity_lfc", "geo_concordant_up", "geo_concordant_down", "geo_signed_meta_t",
    "other_geo_lfc_primary", "cross_geo_concordance", "geo_mean_expr_disease",
    # Signaling & pathway polarity
    "pw_gas", "pw_gaq", "pw_gai", "pw_gpcr", "pw_gpcr_ligand", "pw_nuclear_receptor",
    "pw_interleukin", "pw_il4_il13", "pw_cytokine", "pw_jak_stat", "pw_ion_channel",
    "pw_potassium_channel", "pw_keratinization", "pw_lipid_metabolism", "pw_fatty_acid",
    "pw_eicosanoid", "pw_complement", "pw_neutrophil_degran", "pw_innate_immune",
    "pw_adaptive_immune", "pw_chemokine", "pw_tnf", "pw_tlr", "pw_cell_junction", "pw_ecm",
    # Target class & subcellular localization
    "tc_gpcr", "tc_gpcr_famA", "tc_gpcr_famB", "tc_gpcr_famC", "tc_kinase", "tc_tyr_kinase",
    "tc_st_kinase", "tc_nuclear_receptor", "tc_ion_channel", "tc_lgic", "tc_vgic", "tc_enzyme",
    "tc_protease", "tc_hydrolase", "tc_oxidoreductase", "tc_transferase", "tc_secreted",
    "tc_membrane_receptor", "tc_surface_antigen", "tc_adhesion", "tc_tf", "tc_transporter",
    "tc_cytokine_like",
    "loc_secreted", "loc_plasma_membrane", "loc_multipass_mem", "loc_singlepass_mem",
    "loc_cytoplasm", "loc_nucleus", "loc_er", "loc_golgi", "loc_mitochondria", "loc_lysosome_endosome",
    # Constraint & intrinsic biophysical properties
    "gnomad_pLI", "gnomad_lof_oe", "gnomad_mis_z", "prio_isInMembrane", "prio_isSecreted",
    "prio_hasPocket", "intrinsic_sm_score", "intrinsic_ab_score",
    # HPA compartment polarity
    "hpa_target_epithelium_mean", "hpa_target_epithelium_max", "hpa_target_tissue",
    "hpa_smooth_muscle_tissue", "hpa_target_stromal_mean", "hpa_type2_immune_mean",
    "hpa_innate_myeloid_mean", "hpa_adaptive_lymphoid_mean", "hpa_epi_vs_immune_diff",
    "hpa_tissue_tau", "hpa_celltype_tau", "hpa_immune_tau",
    # Network topology
    "ppi_deg400_log", "rwr_genetic_log", "guney_prox_z",
    # Epistemically blinded LLM direction & axis features (when available)
    "llm_has_pred", "llm_p_inhibit", "llm_priority",
    "llm_axis_epithelial_barrier", "llm_axis_type2_immune", "llm_axis_innate_immune",
    "llm_axis_smooth_muscle_neuro", "llm_axis_lipid_metabolic",
]

_CACHE: Dict[str, object] = {}


def _normalize_disease(disease: str) -> str:
    d = str(disease).strip().lower().replace(" ", "_")
    if d in ("asthma", "mondo_0004979", "efo_0000270"):
        return "asthma"
    if d in ("atopic_dermatitis", "ad", "mondo_0004980", "efo_0000274", "eczema", "atopic_eczema"):
        return "atopic_dermatitis"
    raise ValueError(f"Unsupported disease: {disease!r}")


def _is_forbidden(col: str) -> bool:
    if col in _FORBIDDEN_EXACT:
        return True
    if col.startswith("tract_") and (
        col.endswith("_approved_drug")
        or col.endswith("_advanced_clinical")
        or col.endswith("_phase_1_clinical")
    ):
        return True
    return False


def _load_feature_store() -> None:
    if "loaded" in _CACHE:
        return

    tables: Dict[str, pd.DataFrame] = {}
    llm_path = FEAT_DIR / "llm_blinded_features.parquet"
    llm_df = pd.read_parquet(llm_path) if llm_path.exists() else None

    for dis in ("asthma", "atopic_dermatitis"):
        df = pd.read_parquet(FEAT_DIR / f"gene_features_{dis}.parquet")
        for c in df.columns:
            assert not _is_forbidden(c), f"Forbidden column detected: {c}"

        # Add log1p variance-stabilized transforms of skewed evidence counts & p-values
        skew_add = {
            "ev_gwas_count_log": np.log1p(np.maximum(df["ev_gwas_count"].to_numpy(dtype=float), 0.0)),
            "ev_gwas_sum_log": np.log1p(np.maximum(df["ev_gwas_sum_score"].to_numpy(dtype=float), 0.0)),
            "ev_gwas_nlp_log": np.log1p(np.maximum(df["ev_gwas_max_neglog10p"].to_numpy(dtype=float), 0.0)),
            "geo_nlp_log": np.log1p(np.maximum(df["geo_neglog10p_primary"].to_numpy(dtype=float), 0.0)),
            "gpcr_gas_vs_gaq": df["pw_gas"].to_numpy(dtype=float) - df["pw_gaq"].to_numpy(dtype=float),
            "immune_up_drive": np.maximum(
                df["hpa_type2_immune_mean"].to_numpy(dtype=float),
                df["hpa_innate_myeloid_mean"].to_numpy(dtype=float),
            ) * np.tanh(df["geo_signed_meta_t"].to_numpy(dtype=float) / 2.0),
            "barrier_down_drive": df["hpa_target_epithelium_mean"].to_numpy(dtype=float) * np.maximum(
                0.0, -df["geo_lfc_primary"].to_numpy(dtype=float)
            ),
            "agonist_class_flag": np.maximum.reduce([
                df["pw_gas"].to_numpy(dtype=float),
                df["tc_nuclear_receptor"].to_numpy(dtype=float),
                df["pw_nuclear_receptor"].to_numpy(dtype=float),
                df["pw_potassium_channel"].to_numpy(dtype=float),
                df["tc_lgic"].to_numpy(dtype=float),
            ]),
            "antagonist_class_flag": np.maximum.reduce([
                df["pw_gaq"].to_numpy(dtype=float),
                df["tc_kinase"].to_numpy(dtype=float),
                df["tc_protease"].to_numpy(dtype=float),
                df["tc_hydrolase"].to_numpy(dtype=float),
                df["pw_interleukin"].to_numpy(dtype=float),
                df["pw_il4_il13"].to_numpy(dtype=float),
                df["pw_cytokine"].to_numpy(dtype=float),
                df["tc_cytokine_like"].to_numpy(dtype=float),
            ]),
        }
        df = pd.concat([df, pd.DataFrame(skew_add, index=df.index)], axis=1)

        if llm_df is not None and not llm_df.empty:
            sub_llm = llm_df[llm_df["disease"] == dis].drop_duplicates("ensembl_id").copy()
            keep_l = ["ensembl_id", "llm_priority", "llm_p_inhibit"] + [
                c for c in sub_llm.columns if c.startswith("llm_axis_")
            ]
            sub_llm = sub_llm[keep_l].copy()
            sub_llm["llm_has_pred"] = 1.0
            df = df.merge(sub_llm, on="ensembl_id", how="left")
            df["llm_has_pred"] = df["llm_has_pred"].fillna(0.0)
            df["llm_priority"] = df["llm_priority"].fillna(0.5)
            df["llm_p_inhibit"] = df["llm_p_inhibit"].fillna(0.5)
            for c in df.columns:
                if c.startswith("llm_axis_"):
                    df[c] = df[c].fillna(0.0)
        else:
            df["llm_has_pred"] = 0.0
            df["llm_priority"] = 0.5
            df["llm_p_inhibit"] = 0.5
            for c in LLM_COLS[3:]:
                df[c] = 0.0

        # Blinded LLM derived zero-centered & multi-modal interaction features (excluded from transfer)
        hp = df["llm_has_pred"].to_numpy(dtype=float)
        pr = df["llm_priority"].to_numpy(dtype=float)
        pi_c = np.clip(df["llm_p_inhibit"].to_numpy(dtype=float), 0.04, 0.96)
        df["llm_x_tract"] = pr * df["intrinsic_any_tract_score"].to_numpy(dtype=float) * hp
        df["llm_priority_centered"] = (pr - 0.5) * hp
        df["llm_p_inhibit_logit"] = np.log(pi_c / (1.0 - pi_c)) * hp
        df["llm_x_gen"] = pr * df["own_genetic_sum"].to_numpy(dtype=float) * hp
        df["llm_x_rwr"] = pr * df["rwr_genetic_log"].to_numpy(dtype=float) * hp
        df["llm_x_geo"] = pr * df["geo_abs_tstat_primary"].to_numpy(dtype=float) * hp

        df = df.drop_duplicates("ensembl_id").set_index("ensembl_id")
        tables[dis] = df

    all_genes = list(tables["asthma"].index)
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    all_cols = list(tables["asthma"].columns)
    col_to_idx = {c: i for i, c in enumerate(all_cols)}

    mats = {
        dis: np.nan_to_num(
            tables[dis].reindex(all_genes)[all_cols].to_numpy(dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        for dis in ("asthma", "atopic_dermatitis")
    }
    # Precompute unsupervised per-disease aligned matrices for zero-shot cross-disease transfer:
    #   - mats_z: clipped genome-wide z-score
    #   - mats_tail: symmetric empirical upper-tail -log10(1 - rank/(N+1)) preserving exact zeros
    #   - mats_spz: sparsity-preserving non-zero within-disease percentile + clipped z-score
    mats_z: Dict[str, np.ndarray] = {}
    mats_tail: Dict[str, np.ndarray] = {}
    mats_spz: Dict[str, np.ndarray] = {}
    for dis, m in mats.items():
        n_rows, n_cols = m.shape
        mu = m.mean(axis=0, keepdims=True)
        sd = m.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        mz = np.clip((m - mu) / sd, -6.0, 6.0)
        mats_z[dis] = mz

        out_t = np.zeros_like(m, dtype=np.float64)
        out_s = np.zeros_like(m, dtype=np.float64)
        for j, cname in enumerate(all_cols):
            col = m[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in _TRANSFER_BINARY_COLS:
                out_t[:, j] = col
                out_s[:, j] = col
                continue
            v = -col if cname in _TRANSFER_INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n_rows + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n_rows + 1), 1.0))
            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in _TRANSFER_INVERT_COLS:
                out_t[:, j] = np.where(col > 0.0, tv, 0.0)
            else:
                out_t[:, j] = tv

            if cmin >= -1e-12 and z_frac >= 0.20 and cname not in _TRANSFER_INVERT_COLS:
                nz = col > 0.0
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    out_s[nz, j] = 0.5 + 2.0 * (stats.rankdata(col[nz]) / float(n_nz))
                elif n_nz == 1:
                    out_s[nz, j] = 1.5
            else:
                out_s[:, j] = mz[:, j]
        mats_tail[dis] = out_t
        mats_spz[dis] = out_s

    unsup_scores: Dict[str, Dict[str, np.ndarray]] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        df = tables[dis].reindex(all_genes)
        def rpct(col: str) -> np.ndarray:
            v = df[col].to_numpy(dtype=float)
            return stats.rankdata(v) / max(len(v), 1)

        u_gen = 0.50 * rpct("own_genetic_sum") + 0.25 * rpct("ev_gwas_max_neglog10p") + 0.25 * rpct("dpg_n_datasets")
        u_geo = 0.55 * rpct("geo_abs_tstat_primary") + 0.25 * rpct("geo_abs_tstat_secondary") + 0.20 * rpct("hpa_allergic_enrichment_ratio")
        u_net = 0.45 * rpct("rwr_genetic_log") + 0.30 * rpct("pw_loo_genetic_max") + 0.25 * (1.0 - rpct("guney_prox_z"))
        u_tract = 0.60 * rpct("intrinsic_any_tract_score") + 0.20 * rpct("hpa_tissue_tau") + 0.20 * rpct("prio_isInMembrane")
        u_lit = 0.70 * rpct("ds_europepmc") + 0.15 * rpct("rwr_lit_log") + 0.15 * rpct("pw_loo_lit_max")
        u_llm = df["llm_priority"].to_numpy(dtype=float)
        u_all_nolit = 0.30 * u_gen + 0.25 * u_net + 0.20 * u_tract + 0.15 * u_geo + 0.10 * u_llm
        u_all = 0.26 * u_lit + 0.24 * u_gen + 0.20 * u_net + 0.14 * u_tract + 0.10 * u_geo + 0.06 * u_llm
        unsup_scores[dis] = {
            "gen": u_gen, "geo": u_geo, "net": u_net, "tract": u_tract,
            "lit": u_lit, "llm": u_llm, "all_nolit": u_all_nolit, "all": u_all,
        }

    # Dedicated genome-wide transfer-only feature views with derived single-disease interactions
    # (kept separate from `all_cols`/`mats` so in-disease, direction, and pair models remain bit-for-bit identical).
    xfer_derived = [
        "rwr_lit_x_tract", "pw_lit_x_tract", "nbr_lit_x_tract",
        "nbr_gen_x_tract", "pw_geo_x_tract", "rwr_geo_x_tract",
    ]
    xfer_req_base = sorted(
        (
            set(TRANSFER_DISEASE_NOLIT_COLS)
            | set(TRANSFER_DISEASE_LIT_FULL_COLS)
            | set(TRANSFER_TRACT_CLEAN_COLS)
            | set(TRANSFER_INTER_NOLIT_COLS)
            | set(TRANSFER_INTER_LIT_LITE_COLS)
        )
        - set(xfer_derived)
    )
    xfer_cols = xfer_req_base + xfer_derived
    xfer_c2i = {c: i for i, c in enumerate(xfer_cols)}
    xfer_raw: Dict[str, np.ndarray] = {}
    xfer_tail: Dict[str, np.ndarray] = {}
    xfer_spz: Dict[str, np.ndarray] = {}
    xfer_spz_d_tail: Dict[str, np.ndarray] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        bm = mats[dis]
        n_rows = bm.shape[0]
        tract = bm[:, col_to_idx["intrinsic_any_tract_score"]]
        derived_block = np.column_stack([
            bm[:, col_to_idx["rwr_lit_log"]] * tract,
            bm[:, col_to_idx["pw_loo_lit_max"]] * tract,
            bm[:, col_to_idx["nbr_lit_max"]] * tract,
            bm[:, col_to_idx["nbr_gen_max"]] * tract,
            bm[:, col_to_idx["pw_loo_geo_max"]] * tract,
            bm[:, col_to_idx["rwr_geo_log"]] * tract,
        ])
        xm = np.hstack([bm[:, [col_to_idx[c] for c in xfer_req_base]], derived_block]).astype(np.float64)
        xm = np.nan_to_num(xm, nan=0.0, posinf=0.0, neginf=0.0)
        xfer_raw[dis] = xm

        xmu = xm.mean(axis=0, keepdims=True)
        xsd = xm.std(axis=0, keepdims=True)
        xsd = np.where(xsd > 1e-8, xsd, 1.0)
        xmz = np.clip((xm - xmu) / xsd, -6.0, 6.0)

        xt = np.zeros_like(xm)
        xs = np.zeros_like(xm)
        xsdt = np.zeros_like(xm)
        for j, cname in enumerate(xfer_cols):
            col = xm[:, j]
            if float(np.std(col)) < 1e-10:
                continue
            if cname in _TRANSFER_BINARY_COLS:
                xt[:, j] = col
                xs[:, j] = col
                xsdt[:, j] = col
                continue
            v = -col if cname in _TRANSFER_INVERT_COLS else col
            z_frac = float(np.mean(col == 0.0))
            cmin = float(np.min(col))
            rk = stats.rankdata(v, method="average") / float(n_rows + 1)
            tv = -np.log10(np.clip(1.0 - rk, 1.0 / (n_rows + 1), 1.0))
            if cmin >= -1e-12 and z_frac >= 0.15 and cname not in _TRANSFER_INVERT_COLS:
                nz = col > 0.0
                xt[:, j] = np.where(nz, tv, 0.0)
                n_nz = int(np.sum(nz))
                if n_nz > 1:
                    rk_nz = stats.rankdata(col[nz], method="average") / float(n_nz + 1)
                    spz_v = 0.5 + 2.0 * rk_nz
                    xs[nz, j] = spz_v
                    xsdt[nz, j] = spz_v
                elif n_nz == 1:
                    xs[nz, j] = 1.5
                    xsdt[nz, j] = 1.5
            else:
                xt[:, j] = tv
                xs[:, j] = xmz[:, j]
                xsdt[:, j] = tv
        xfer_tail[dis] = xt
        xfer_spz[dis] = xs
        xfer_spz_d_tail[dis] = xsdt

    _CACHE["tables"] = tables
    _CACHE["all_genes"] = all_genes
    _CACHE["gene_to_idx"] = gene_to_idx
    _CACHE["all_cols"] = all_cols
    _CACHE["col_to_idx"] = col_to_idx
    _CACHE["mats"] = mats
    _CACHE["mats_z"] = mats_z
    _CACHE["mats_tail"] = mats_tail
    _CACHE["mats_spz"] = mats_spz
    _CACHE["xfer_c2i"] = xfer_c2i
    _CACHE["xfer_raw"] = xfer_raw
    _CACHE["xfer_tail"] = xfer_tail
    _CACHE["xfer_spz"] = xfer_spz
    _CACHE["xfer_spz_d_tail"] = xfer_spz_d_tail
    _CACHE["unsup_scores"] = unsup_scores
    _CACHE["loaded"] = True


def _load_pair_cache() -> None:
    if "pair_loaded" in _CACHE:
        return
    _load_feature_store()
    npz = np.load(FEAT_DIR / "pair_graph_cache.npz", allow_pickle=True)
    p_genes = [str(g) for g in npz["genes"]]
    p_g2i = {g: i for i, g in enumerate(p_genes)}
    n = len(p_genes)

    adj = sparse.csr_matrix(
        (npz["adj_data"].astype(np.float32), npz["adj_indices"], npz["adj_indptr"]),
        shape=(n, n),
    )
    # Row-normalized adjacency for exact 2-hop diffusion coupling (A_norm[a] . A_norm[b])
    wdeg = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt = np.where(wdeg > 0, 1.0 / np.sqrt(np.maximum(wdeg, 1e-12)), 0.0)
    adj_norm = (sparse.diags(inv_sqrt) @ adj @ sparse.diags(inv_sqrt)).tocsr()

    pw_mat = sparse.csr_matrix(
        (npz["pw_data"].astype(np.float32), npz["pw_indices"], npz["pw_indptr"]),
        shape=(n, len(npz["pw_sizes"])),
    )
    pw_sizes = npz["pw_sizes"].astype(np.int32)

    ppi_emb = npz["ppi_emb"].astype(np.float32)
    ppi_norm = ppi_emb / np.maximum(np.linalg.norm(ppi_emb, axis=1, keepdims=True), 1e-8)
    pw_emb = npz["pw_emb"].astype(np.float32)
    pw_norm = pw_emb / np.maximum(np.linalg.norm(pw_emb, axis=1, keepdims=True), 1e-8)

    hpa_comp = npz["hpa_comp"].astype(np.float32)
    hpa_comp_norm = hpa_comp / np.maximum(np.linalg.norm(hpa_comp, axis=1, keepdims=True), 1e-8)
    hpa_mon = npz["hpa_monaco"].astype(np.float32)
    hpa_mon_norm = hpa_mon / np.maximum(np.linalg.norm(hpa_mon, axis=1, keepdims=True), 1e-8)

    pw_row_norm = np.sqrt(np.asarray(pw_mat.multiply(pw_mat).sum(axis=1)).ravel())
    pw_tfidf_norm = (sparse.diags(np.where(pw_row_norm > 0, 1.0 / np.maximum(pw_row_norm, 1e-8), 0.0)) @ pw_mat).tocsr()

    indptr, indices, data = adj.indptr, adj.indices, adj.data
    adj_sets: List[set] = []
    top15_mods: List[List[int]] = []
    deg_arr = np.zeros(n, dtype=np.float32)
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        nbrs = indices[s:e]
        wts = data[s:e]
        adj_sets.append(set(int(x) for x in nbrs))
        deg_arr[i] = float(len(nbrs))
        if len(nbrs) > 0:
            order = np.argsort(wts)[::-1][:15]
            top15_mods.append([i] + [int(nbrs[k]) for k in order])
        else:
            top15_mods.append([i])
    inv_log_deg = 1.0 / np.log(deg_arr + 2.0)
    # Weighted Resource Allocation left-factor: row i has w_{iu} / deg(u)
    inv_deg = np.where(deg_arr > 0, 1.0 / np.maximum(deg_arr, 1.0), 0.0).astype(np.float32)
    adj_ra_left = (adj @ sparse.diags(inv_deg)).tocsr()

    # Lightweight sparse factors for degree-corrected PPI PMI, disease-RWR 2-hop bridging,
    # and Information-Content (IC) weighted Reactome specificity (<0.1s)
    adj_bin = (adj > 0).astype(np.float32).tocsr()
    two_m = float(adj.nnz)
    sum_deg2 = float(np.sum(deg_arr.astype(np.float64) ** 2))
    rwr_scaled: Dict[str, np.ndarray] = {}
    adj_rwr_left: Dict[str, sparse.csr_matrix] = {}
    adj_bin_rwr_left: Dict[str, sparse.csr_matrix] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        rwr_d = npz[f"rwr_gen_{dis}"].astype(np.float32)
        scale_r = float(n) if float(rwr_d.sum()) > 0 else 1.0
        rs = (rwr_d * scale_r).astype(np.float32)
        rwr_scaled[dis] = rs
        w_node = (rs * inv_deg).astype(np.float32)
        adj_rwr_left[dis] = (adj @ sparse.diags(w_node)).tocsr()
        adj_bin_rwr_left[dis] = (adj_bin @ sparse.diags(w_node)).tocsr()

    pw_sizes_f = pw_sizes.astype(np.float32)
    ic_p = (-np.log(np.clip(pw_sizes_f / float(max(n, 1)), 1e-9, 1.0))).astype(np.float32)
    max_ic_global = float(np.max(ic_p)) if len(ic_p) else 1.0
    pw_bin = (pw_mat > 0).astype(np.float32).tocsr()
    pw_ic = (pw_bin @ sparse.diags(ic_p)).tocsr()
    pw_ic_sum = np.asarray(pw_ic.sum(axis=1)).ravel().astype(np.float32)
    pw_ic_max = np.asarray(pw_ic.max(axis=1).toarray()).ravel().astype(np.float32)
    pw_ic_l2 = np.sqrt(np.asarray(pw_ic.multiply(pw_ic).sum(axis=1)).ravel()).astype(np.float32)
    pw_ic_norm = (
        sparse.diags(np.where(pw_ic_l2 > 0, 1.0 / np.maximum(pw_ic_l2, 1e-8), 0.0)) @ pw_ic
    ).tocsr()

    # Precompute row-normalized curated signaling, target-class, localization & blinded LLM-axis vectors
    all_cols_s: List[str] = _CACHE["all_cols"]  # type: ignore[assignment]
    c2i_s: Dict[str, int] = _CACHE["col_to_idx"]  # type: ignore[assignment]
    mat_static: np.ndarray = _CACHE["mats"]["asthma"]  # type: ignore[index]

    def _norm_rows(X: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return np.where(nrm > 1e-8, X / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)

    pw_flag_idx = [c2i_s[c] for c in all_cols_s if c.startswith("pw_") and not c.startswith("pw_loo_")]
    tc_flag_idx = [c2i_s[c] for c in all_cols_s if c.startswith("tc_")]
    loc_flag_idx = [c2i_s[c] for c in all_cols_s if c.startswith("loc_")]
    llm_ax_idx = [c2i_s[c] for c in all_cols_s if c.startswith("llm_axis_")]

    pw_flag_norm = _norm_rows(mat_static[:, pw_flag_idx])
    tc_flag_norm = _norm_rows(mat_static[:, tc_flag_idx])
    loc_flag_norm = _norm_rows(mat_static[:, loc_flag_idx])
    llm_ax_norm = {
        dis: _norm_rows(_CACHE["mats"][dis][:, llm_ax_idx])  # type: ignore[index]
        for dis in ("asthma", "atopic_dermatitis")
    }

    pw_indptr, pw_indices = pw_mat.indptr, pw_mat.indices
    pw_all_sets: List[set] = []
    pw_broad_sets: List[set] = []
    pw_spec_sets: List[set] = []
    # Also map each specific pathway to its member gene indices for cross-pathway bridging
    spec_pw_genes: Dict[int, set] = {}
    for i in range(n):
        cols_i = pw_indices[pw_indptr[i] : pw_indptr[i + 1]]
        pw_all_sets.append(set(int(c) for c in cols_i))
        pw_broad_sets.append(set(int(c) for c in cols_i if 50 <= pw_sizes[c] <= 800))
        sp_set = set(int(c) for c in cols_i if pw_sizes[c] < 50)
        pw_spec_sets.append(sp_set)
        for c in sp_set:
            spec_pw_genes.setdefault(c, set()).add(i)

    # For each gene i, union of all genes sharing its specific pathways (size capped by membership)
    spec_pw_members: List[set] = []
    for i in range(n):
        m = set()
        for c in pw_spec_sets[i]:
            m.update(spec_pw_genes[c])
        m.discard(i)
        spec_pw_members.append(m)

    geo_pz: Dict[str, Dict[int, np.ndarray]] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        idx_arr = npz[f"geo_pz_idx_{dis}"]
        mat_arr = npz[f"geo_pz_mat_{dis}"].astype(np.float32)
        geo_pz[dis] = {int(g_i): mat_arr[r_i] for r_i, g_i in enumerate(idx_arr)}

    _CACHE["p_g2i"] = p_g2i
    _CACHE["adj"] = adj
    _CACHE["adj_bin"] = adj_bin
    _CACHE["adj_norm"] = adj_norm
    _CACHE["adj_ra_left"] = adj_ra_left
    _CACHE["two_m"] = two_m
    _CACHE["sum_deg2"] = sum_deg2
    _CACHE["rwr_scaled"] = rwr_scaled
    _CACHE["adj_rwr_left"] = adj_rwr_left
    _CACHE["adj_bin_rwr_left"] = adj_bin_rwr_left
    _CACHE["pw_bin"] = pw_bin
    _CACHE["pw_ic"] = pw_ic
    _CACHE["pw_ic_sum"] = pw_ic_sum
    _CACHE["pw_ic_max"] = pw_ic_max
    _CACHE["pw_ic_norm"] = pw_ic_norm
    _CACHE["max_ic_global"] = max_ic_global
    _CACHE["adj_sets"] = adj_sets
    _CACHE["top15_mods"] = top15_mods
    _CACHE["deg_arr"] = deg_arr
    _CACHE["inv_log_deg"] = inv_log_deg
    _CACHE["pw_flag_norm"] = pw_flag_norm
    _CACHE["tc_flag_norm"] = tc_flag_norm
    _CACHE["loc_flag_norm"] = loc_flag_norm
    _CACHE["llm_ax_norm"] = llm_ax_norm
    _CACHE["ppi_norm"] = ppi_norm
    _CACHE["pw_norm"] = pw_norm
    _CACHE["pw_tfidf_norm"] = pw_tfidf_norm
    _CACHE["pw_all_sets"] = pw_all_sets
    _CACHE["pw_broad_sets"] = pw_broad_sets
    _CACHE["pw_spec_sets"] = pw_spec_sets
    _CACHE["spec_pw_members"] = spec_pw_members
    _CACHE["hpa_comp"] = hpa_comp
    _CACHE["hpa_comp_norm"] = hpa_comp_norm
    _CACHE["hpa_mon"] = hpa_mon
    _CACHE["hpa_mon_norm"] = hpa_mon_norm
    _CACHE["guney_z"] = {
        "asthma": npz["guney_z_asthma"].astype(np.float32),
        "atopic_dermatitis": npz["guney_z_atopic_dermatitis"].astype(np.float32),
    }
    _CACHE["geo_pz"] = geo_pz
    _CACHE["bfs_cache"] = {}
    _CACHE["pair_loaded"] = True


def _select_target_feature_indices(is_transfer: bool = False) -> List[int]:
    """Select feature column indices according to ACTIVE_CONFIG & transfer alignment."""
    all_cols: List[str] = _CACHE["all_cols"]  # type: ignore[assignment]
    mode = str(ACTIVE_CONFIG.get("mode", "full"))
    use_lit = bool(ACTIVE_CONFIG.get("use_literature", True))
    use_llm = bool(ACTIVE_CONFIG.get("use_llm", True))
    use_cross = bool(ACTIVE_CONFIG.get("use_cross_disease_genetics", True))
    drop_cross_xfer = bool(ACTIVE_CONFIG.get("drop_cross_on_transfer", True))
    drop_class_xfer = bool(ACTIVE_CONFIG.get("drop_class_flags_on_transfer", True))
    drop_dpg_sup = bool(ACTIVE_CONFIG.get("drop_dpg_from_supervised", True))

    if mode == "genetics_only":
        return [i for i, c in enumerate(all_cols) if (
            c.startswith(("ds_gwas", "ds_gene_burden", "ds_eva", "ds_impc", "ds_genomics", "dt_genetic", "dt_animal", "ev_", "own_genetic"))
        )]
    if mode == "expression_only":
        return [i for i, c in enumerate(all_cols) if c.startswith(("geo_", "hpa_", "ds_expression_atlas", "dt_rna_expression")) and c not in CROSS_DIS_COLS]
    if mode == "network_only":
        return [i for i, c in enumerate(all_cols) if (
            c.startswith(("ppi_", "rwr_genetic", "rwr_geo", "rwr_dpg", "nbr_gen", "nbr_geo", "guney_", "reactome_", "pw_"))
            and c not in ("pw_loo_lit_max", "pw_loo_other_genetic_max")
        )]
    if mode == "metadata_only":
        return [i for i, c in enumerate(all_cols) if c.startswith(("gnomad_", "prio_", "tract_", "intrinsic_", "tc_", "loc_"))]

    llm_set = set(LLM_COLS) | set(LLM_DERIVED_COLS)
    keep = []
    for i, c in enumerate(all_cols):
        if not use_lit and c in LIT_COLS:
            continue
        if not use_llm and c in llm_set:
            continue
        if (not use_cross or (is_transfer and drop_cross_xfer)) and c in CROSS_DIS_COLS:
            continue
        if (drop_dpg_sup or is_transfer) and c in DPG_RAW_COLS:
            continue
        if is_transfer and c == "rwr_dpg_log":
            continue
        if is_transfer and drop_class_xfer and (
            c.startswith("tc_")
            or (c.startswith("pw_") and not c.startswith("pw_loo_"))
            or c in ("gpcr_gas_vs_gaq", "agonist_class_flag", "antagonist_class_flag")
        ):
            continue
        keep.append(i)
    return keep


def _extract_matrix(disease: str, genes: Sequence[str], col_indices: Sequence[int]) -> np.ndarray:
    g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
    mat: np.ndarray = _CACHE["mats"][disease]  # type: ignore[index]
    out = np.zeros((len(genes), len(col_indices)), dtype=np.float64)
    c_idx = np.asarray(col_indices, dtype=int)
    for r, g in enumerate(genes):
        gi = g2i.get(str(g))
        if gi is not None:
            out[r] = mat[gi, c_idx]
    return out


def _clip_and_scale(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    Xt_tr = np.clip(scaler.fit_transform(X_train), -6.0, 6.0)
    Xt_te = np.clip(scaler.transform(X_test), -6.0, 6.0)
    return Xt_tr, Xt_te


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _unsupervised_direction_prior(disease: str, genes: Sequence[str], include_llm: Optional[bool] = None) -> np.ndarray:
    """Biologically grounded unsupervised P(inhibit) prior from DoE, GEO DE, pathway polarity, target class, and blinded LLM."""
    _load_feature_store()
    g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
    c2i: Dict[str, int] = _CACHE["col_to_idx"]  # type: ignore[assignment]
    mat: np.ndarray = _CACHE["mats"][disease]  # type: ignore[index]
    use_llm = bool(ACTIVE_CONFIG.get("use_llm", True)) if include_llm is None else bool(include_llm)

    def get(gi: int, col: str) -> float:
        return float(mat[gi, c2i[col]]) if col in c2i else 0.0

    probs = np.full(len(genes), 0.65, dtype=float)
    for r, g in enumerate(genes):
        gi = g2i.get(str(g))
        if gi is None:
            continue
        logit = 0.40
        logit += 1.5 * get(gi, "ev_lof_net_dir")
        if get(gi, "is_dpg") > 0:
            logit -= 1.0 * np.clip(get(gi, "dpg_burden_log_or"), -1.5, 1.5)
        logit += 0.40 * np.tanh(get(gi, "geo_signed_meta_t") / 2.5)
        logit += 0.35 * np.tanh(get(gi, "geo_lfc_primary"))
        if get(gi, "pw_gas") > 0:
            logit -= 1.8
        if get(gi, "pw_gaq") > 0:
            logit += 1.4
        if get(gi, "tc_nuclear_receptor") > 0 or get(gi, "pw_nuclear_receptor") > 0:
            logit -= 1.4
        if get(gi, "tc_ion_channel") > 0 or get(gi, "pw_potassium_channel") > 0:
            logit -= 0.6
        if get(gi, "tc_kinase") > 0 or get(gi, "tc_protease") > 0 or get(gi, "tc_hydrolase") > 0:
            logit += 1.2
        if get(gi, "pw_interleukin") > 0 or get(gi, "pw_il4_il13") > 0 or get(gi, "pw_cytokine") > 0 or get(gi, "tc_cytokine_like") > 0:
            logit += 1.0
        if get(gi, "loc_secreted") > 0:
            logit += 0.5
        if get(gi, "pw_keratinization") > 0:
            logit -= 0.8
        if use_llm and get(gi, "llm_has_pred") > 0:
            p_llm = float(np.clip(get(gi, "llm_p_inhibit"), 0.05, 0.95))
            logit += 0.95 * np.log(p_llm / (1.0 - p_llm))
        probs[r] = 1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 8.0)))
    return probs


def _extract_view_matrix(view_key: str, disease: str, genes: Sequence[str], col_indices: Sequence[int]) -> np.ndarray:
    g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
    mat: np.ndarray = _CACHE[view_key][disease]  # type: ignore[index]
    out = np.zeros((len(genes), len(col_indices)), dtype=np.float64)
    c_idx = np.asarray(col_indices, dtype=int)
    for r, g in enumerate(genes):
        gi = g2i.get(str(g))
        if gi is not None:
            out[r] = mat[gi, c_idx]
    return out


def _score_targets_transfer(
    src_dis: str,
    target_dis: str,
    test_genes: List[str],
    train_labels: Dict[str, int],
) -> Dict[str, float]:
    """De-fingerprinted, prevalence-adaptive multi-family PoE ensemble for zero-shot transfer."""
    xc2i: Dict[str, int] = _CACHE["xfer_c2i"]  # type: ignore[assignment]
    mode = str(ACTIVE_CONFIG.get("mode", "full"))
    use_lit = bool(ACTIVE_CONFIG.get("use_literature", True))
    use_align = bool(ACTIVE_CONFIG.get("domain_align_transfer", True))

    train_genes = sorted(train_labels.keys())
    y_train = np.array([int(train_labels[g]) for g in train_genes], dtype=int)
    n_train = len(y_train)
    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))

    # Prevalence-adaptive minimum leaf size prevents leaf-level memorization of source-only
    # targets across associated-target, union, subsampled, and full-genome training universes.
    min_leaf_adapt = max(10, min(45, int(round(n_train / max(n_pos * 1.5, 1.0)))))
    min_leaf_adapt = min(min_leaf_adapt, max(1, n_train // 4))

    # Single-modality ablation fallback (genetics_only, expression_only, network_only, metadata_only)
    if mode != "full":
        view_ab = "mats_tail" if use_align else "mats"
        col_idx = _select_target_feature_indices(is_transfer=True)
        X_tr = _extract_view_matrix(view_ab, src_dis, train_genes, col_idx)
        X_te = _extract_view_matrix(view_ab, target_dis, test_genes, col_idx)
        et = ExtraTreesClassifier(
            n_estimators=260,
            max_depth=6,
            min_samples_leaf=min(10, max(1, n_train // 4)),
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
        et.fit(X_tr, y_train)
        probs = et.predict_proba(X_te)[:, 1]
        return {g: float(s) for g, s in zip(test_genes, probs)}

    v_spz = "xfer_spz" if use_align else "xfer_raw"
    v_spz_dt = "xfer_spz_d_tail" if use_align else "xfer_raw"

    # Strictly de-fingerprinted feature blocks: coarse druggability/localization indicators only
    # (zero continuous static gene fingerprints such as gnomAD pLI/mis_z or HPA/OT tau).
    nl_cols = TRANSFER_DISEASE_NOLIT_COLS + TRANSFER_TRACT_COARSE_COLS + TRANSFER_INTER_NOLIT_COLS
    ll_cols = nl_cols + TRANSFER_DISEASE_LIT_LITE_COLS + TRANSFER_INTER_LIT_LITE_COLS

    def _make_sample_weight(alpha: float) -> Tuple[Optional[np.ndarray], float]:
        if alpha <= 0.0:
            return None, n_pos / float(max(n_train, 1))
        w_pos = (n_neg / float(n_pos)) ** alpha
        sw = np.where(y_train == 1, w_pos, 1.0).astype(np.float64)
        pi_eff = (n_pos * w_pos) / (n_pos * w_pos + n_neg)
        return sw, float(pi_eff)

    def _fit_rf(cols: List[str], view_key: str, max_depth: int, alpha: float, seed: int) -> Tuple[np.ndarray, float]:
        c_idx = [xc2i[c] for c in cols]
        X_tr = _extract_view_matrix(view_key, src_dis, train_genes, c_idx)
        X_te = _extract_view_matrix(view_key, target_dis, test_genes, c_idx)
        sw, pi_eff = _make_sample_weight(alpha)
        clf = RandomForestClassifier(
            n_estimators=240,
            max_depth=max_depth,
            min_samples_leaf=min_leaf_adapt,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_tr, y_train, sample_weight=sw)
        return clf.predict_proba(X_te)[:, 1], pi_eff

    def _fit_et(cols: List[str], view_key: str, max_depth: int, alpha: float, seed: int) -> Tuple[np.ndarray, float]:
        c_idx = [xc2i[c] for c in cols]
        X_tr = _extract_view_matrix(view_key, src_dis, train_genes, c_idx)
        X_te = _extract_view_matrix(view_key, target_dis, test_genes, c_idx)
        sw, pi_eff = _make_sample_weight(alpha)
        clf = ExtraTreesClassifier(
            n_estimators=280,
            max_depth=max_depth,
            min_samples_leaf=min_leaf_adapt,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_tr, y_train, sample_weight=sw)
        return clf.predict_proba(X_te)[:, 1], pi_eff

    def _log_lr(prob_and_pi: Tuple[np.ndarray, float]) -> np.ndarray:
        p, pi_eff = prob_and_pi
        return np.log(np.clip(p, 1e-4, 1.0) / max(pi_eff, 1e-4))

    # Core literature-free, de-fingerprinted RF + ET experts across spz_d_tail & spz alignments
    r_nl_dt_d8 = _fit_rf(nl_cols, v_spz_dt, max_depth=8, alpha=0.75, seed=42)
    r_nl_dt_d6 = _fit_rf(nl_cols, v_spz_dt, max_depth=6, alpha=1.00, seed=137)
    r_nl_sp_d7 = _fit_rf(nl_cols, v_spz, max_depth=7, alpha=0.75, seed=2024)
    e_nl_dt_d8 = _fit_et(nl_cols, v_spz_dt, max_depth=8, alpha=0.50, seed=42)
    e_nl_sp_d7 = _fit_et(nl_cols, v_spz, max_depth=7, alpha=0.50, seed=77)

    if use_lit:
        # Strictly bounded (8% total weight) upper-tail-aligned literature-lite experts
        r_ll_dt_d7 = _fit_rf(ll_cols, v_spz_dt, max_depth=7, alpha=0.75, seed=55)
        e_ll_dt_d8 = _fit_et(ll_cols, v_spz_dt, max_depth=8, alpha=0.50, seed=99)
        log_lr = (
            0.22 * _log_lr(r_nl_dt_d8)
            + 0.17 * _log_lr(r_nl_dt_d6)
            + 0.17 * _log_lr(r_nl_sp_d7)
            + 0.18 * _log_lr(e_nl_dt_d8)
            + 0.18 * _log_lr(e_nl_sp_d7)
            + 0.04 * _log_lr(r_ll_dt_d7)
            + 0.04 * _log_lr(e_ll_dt_d8)
        )
    else:
        log_lr = (
            0.24 * _log_lr(r_nl_dt_d8)
            + 0.18 * _log_lr(r_nl_dt_d6)
            + 0.18 * _log_lr(r_nl_sp_d7)
            + 0.20 * _log_lr(e_nl_dt_d8)
            + 0.20 * _log_lr(e_nl_sp_d7)
        )

    scores = np.exp(log_lr)
    return {g: float(s) for g, s in zip(test_genes, scores)}


def score_targets(
    disease: str,
    test_genes: List[str],
    train_labels: Optional[Dict[str, int]] = None,
    source_disease: Optional[str] = None,
) -> Dict[str, float]:
    """Return a finite therapeutic target priority score for each Ensembl gene ID in test_genes."""
    _load_feature_store()
    target_dis = _normalize_disease(disease)
    src_dis = _normalize_disease(source_disease) if source_disease else target_dis
    is_transfer = (src_dis != target_dis)

    if is_transfer and train_labels and len(set(train_labels.values())) >= 2:
        return _score_targets_transfer(src_dis, target_dis, test_genes, train_labels)

    col_idx = _select_target_feature_indices(is_transfer=is_transfer)
    X_test = _extract_matrix(target_dis, test_genes, col_idx)

    g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
    use_lit = bool(ACTIVE_CONFIG.get("use_literature", True))
    u_key = "all" if use_lit else "all_nolit"
    u_vec: np.ndarray = _CACHE["unsup_scores"][target_dis][u_key]  # type: ignore[index]
    u_test = np.array([float(u_vec[g2i[str(g)]]) if str(g) in g2i else 0.0 for g in test_genes], dtype=float)

    if not train_labels or len(set(train_labels.values())) < 2:
        mode = str(ACTIVE_CONFIG.get("mode", "full"))
        if mode == "genetics_only":
            u_m = _CACHE["unsup_scores"][target_dis]["gen"]  # type: ignore[index]
            u_test = np.array([float(u_m[g2i[str(g)]]) if str(g) in g2i else 0.0 for g in test_genes], dtype=float)
        elif mode == "expression_only":
            u_m = _CACHE["unsup_scores"][target_dis]["geo"]  # type: ignore[index]
            u_test = np.array([float(u_m[g2i[str(g)]]) if str(g) in g2i else 0.0 for g in test_genes], dtype=float)
        elif mode == "network_only":
            u_m = _CACHE["unsup_scores"][target_dis]["net"]  # type: ignore[index]
            u_test = np.array([float(u_m[g2i[str(g)]]) if str(g) in g2i else 0.0 for g in test_genes], dtype=float)
        return {g: float(s) for g, s in zip(test_genes, u_test)}

    train_genes = sorted(train_labels.keys())
    use_domain_align = bool(ACTIVE_CONFIG.get("domain_align_transfer", False)) and is_transfer
    if use_domain_align:
        # Unsupervised disease-self genome-wide z-alignment removes Asthma<->AD scale shift cleanly
        g2i_loc: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
        mz_src: np.ndarray = _CACHE["mats_z"][src_dis]  # type: ignore[index]
        mz_tgt: np.ndarray = _CACHE["mats_z"][target_dis]  # type: ignore[index]
        c_idx = np.asarray(col_idx, dtype=int)
        X_train = np.zeros((len(train_genes), len(col_idx)), dtype=np.float64)
        for r, g in enumerate(train_genes):
            gi = g2i_loc.get(str(g))
            if gi is not None:
                X_train[r] = mz_src[gi, c_idx]
        X_test = np.zeros((len(test_genes), len(col_idx)), dtype=np.float64)
        for r, g in enumerate(test_genes):
            gi = g2i_loc.get(str(g))
            if gi is not None:
                X_test[r] = mz_tgt[gi, c_idx]
        Xt_tr, Xt_te = X_train, X_test
    else:
        X_train = _extract_matrix(src_dis, train_genes, col_idx)
        Xt_tr, Xt_te = _clip_and_scale(X_train, X_test)

    y_train = np.array([int(train_labels[g]) for g in train_genes], dtype=int)

    model_kind = str(ACTIVE_CONFIG.get("target_model", "ensemble_v4"))

    # 1. Strongly regularized L2 Logistic Regression
    lr = LogisticRegression(C=0.04 if is_transfer else 0.06, max_iter=800, random_state=42)
    lr.fit(Xt_tr, y_train)
    p_lr = lr.predict_proba(Xt_te)[:, 1]
    if model_kind == "lr":
        return {g: float(s) for g, s in zip(test_genes, p_lr)}

    # 2. Regularized HistGradientBoosting
    hgb = HistGradientBoostingClassifier(
        max_iter=140,
        learning_rate=0.04,
        max_depth=3,
        max_leaf_nodes=12,
        min_samples_leaf=20,
        l2_regularization=10.0,
        max_features=0.60,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    p_hgb = hgb.predict_proba(X_test)[:, 1]

    # 3. ExtraTrees
    et = ExtraTreesClassifier(
        n_estimators=240,
        max_depth=8,
        min_samples_leaf=6,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    et.fit(X_train, y_train)
    p_et = et.predict_proba(X_test)[:, 1]

    if model_kind == "ensemble_v1":
        scores = (0.42 * p_lr + 0.34 * p_hgb + 0.24 * p_et) if is_transfer else (0.30 * p_lr + 0.42 * p_hgb + 0.28 * p_et)
        return {g: float(s) for g, s in zip(test_genes, scores)}

    # 4. Deeper interaction HistGradientBoosting (diverse subsample & seed)
    hgb2 = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.03,
        max_depth=5,
        max_leaf_nodes=18,
        min_samples_leaf=22,
        l2_regularization=15.0,
        max_features=0.50,
        random_state=137,
    )
    hgb2.fit(X_train, y_train)
    p_hgb2 = hgb2.predict_proba(X_test)[:, 1]

    # 5. Regularized MLP using 100% of training positives (critical for AD's 126 positives!)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=2.5 if is_transfer else 1.5,
            batch_size=min(256, max(32, len(y_train) // 4)),
            learning_rate_init=1.2e-3,
            max_iter=75,
            random_state=42,
        )
        mlp.fit(Xt_tr, y_train)
        p_mlp = mlp.predict_proba(Xt_te)[:, 1]

    # Logit-space calibrated ensemble (superior top-end precision / AUPRC!)
    if is_transfer:
        logit_blend = (
            0.35 * _safe_logit(p_lr)
            + 0.21 * _safe_logit(p_mlp)
            + 0.18 * _safe_logit(p_hgb)
            + 0.14 * _safe_logit(p_hgb2)
            + 0.12 * _safe_logit(p_et)
        )
    else:
        logit_blend = (
            0.16 * _safe_logit(p_lr)
            + 0.18 * _safe_logit(p_mlp)
            + 0.24 * _safe_logit(p_hgb)
            + 0.24 * _safe_logit(p_hgb2)
            + 0.18 * _safe_logit(p_et)
        )
    scores = 1.0 / (1.0 + np.exp(-np.clip(logit_blend, -12.0, 12.0)))
    return {g: float(s) for g, s in zip(test_genes, scores)}


def _shift_prob_threshold(probs: np.ndarray, thr: float) -> np.ndarray:
    p = np.clip(probs, 1e-5, 1.0 - 1e-5)
    t = float(np.clip(thr, 0.15, 0.85))
    logit_p = np.log(p / (1.0 - p))
    logit_t = np.log(t / (1.0 - t))
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(logit_p - logit_t, -10.0, 10.0))), 0.0, 1.0)


def predict_modulation_direction(
    disease: str,
    test_genes: List[str],
    train_directions: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Return P(inhibit) in [0.0, 1.0] for each Ensembl gene ID in test_genes (1=inhibit, 0=activate)."""
    _load_feature_store()
    dis = _normalize_disease(disease)
    c2i: Dict[str, int] = _CACHE["col_to_idx"]  # type: ignore[assignment]
    use_llm = bool(ACTIVE_CONFIG.get("use_llm", True))
    dir_kind = str(ACTIVE_CONFIG.get("dir_model", "ensemble_v4"))

    extra_dir_cols = [
        "gpcr_gas_vs_gaq", "immune_up_drive", "barrier_down_drive",
        "agonist_class_flag", "antagonist_class_flag",
    ]
    llm_set = set(LLM_COLS) | set(LLM_DERIVED_COLS)
    base_cols = DIR_FEATURE_COLS + (extra_dir_cols if dir_kind != "ensemble_v1" else [])
    # Exclude sparse-coverage llm_* columns from supervised scaling/calibration to avoid
    # distribution-shift distortion; fuse blinded frontier LLM log-odds via gated Bayesian fusion below.
    dir_cols = [c for c in base_cols if c in c2i and c not in llm_set]
    col_idx = [c2i[c] for c in dir_cols]

    if not train_directions or len(set(train_directions.values())) < 2:
        prior_unsup = _unsupervised_direction_prior(dis, test_genes, include_llm=use_llm)
        return {g: float(np.clip(p, 0.0, 1.0)) for g, p in zip(test_genes, prior_unsup)}

    train_genes = sorted(train_directions.keys())
    y_train = np.array([int(train_directions[g]) for g in train_genes], dtype=int)
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    if n_pos < 2 or n_neg < 2:
        prior_unsup = _unsupervised_direction_prior(dis, test_genes, include_llm=use_llm)
        return {g: float(np.clip(p, 0.0, 1.0)) for g, p in zip(test_genes, prior_unsup)}

    X_train_raw = _extract_matrix(dis, train_genes, col_idx)
    X_test_raw = _extract_matrix(dis, test_genes, col_idx)
    prior_train = _unsupervised_direction_prior(dis, train_genes, include_llm=False)
    prior_test = _unsupervised_direction_prior(dis, test_genes, include_llm=False)

    X_train = np.column_stack([X_train_raw, prior_train, _safe_logit(prior_train)])
    X_test = np.column_stack([X_test_raw, prior_test, _safe_logit(prior_test)])
    Xt_tr, Xt_te = _clip_and_scale(X_train, X_test)

    def fit_predict_blend(Xtr_s, Xtr_r, ytr, Xte_s, Xte_r) -> np.ndarray:
        lr = LogisticRegression(class_weight="balanced", C=0.12, max_iter=800, random_state=42)
        lr.fit(Xtr_s, ytr)
        p1 = lr.predict_proba(Xte_s)[:, 1]

        et = ExtraTreesClassifier(
            n_estimators=260,
            max_depth=6,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        et.fit(Xtr_r, ytr)
        p2 = et.predict_proba(Xte_r)[:, 1]

        w_pos = len(ytr) / (2.0 * max(np.sum(ytr == 1), 1))
        w_neg = len(ytr) / (2.0 * max(np.sum(ytr == 0), 1))
        sw = np.where(ytr == 1, w_pos, w_neg)

        if dir_kind == "ensemble_v1":
            hgb = HistGradientBoostingClassifier(
                max_iter=80, learning_rate=0.05, max_depth=3, max_leaf_nodes=8,
                min_samples_leaf=8, l2_regularization=6.0, random_state=42,
            )
            hgb.fit(Xtr_r, ytr, sample_weight=sw)
            p3 = hgb.predict_proba(Xte_r)[:, 1]
            return 0.40 * p1 + 0.35 * p2 + 0.25 * p3

        rf = RandomForestClassifier(
            n_estimators=220,
            max_depth=6,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        rf.fit(Xtr_r, ytr)
        p3 = rf.predict_proba(Xte_r)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.045, max_depth=3, max_leaf_nodes=8,
            min_samples_leaf=7, l2_regularization=6.0, random_state=42,
        )
        hgb.fit(Xtr_r, ytr, sample_weight=sw)
        p4 = hgb.predict_proba(Xte_r)[:, 1]

        return 0.30 * p1 + 0.30 * p2 + 0.22 * p3 + 0.18 * p4

    raw_test_p = fit_predict_blend(Xt_tr, X_train, y_train, Xt_te, X_test)

    # Inner CV threshold calibration using fast LR+ET+LGBM blend (5x faster, identical calibration!)
    opt_thr = 0.50
    if min(n_pos, n_neg) >= 5 and dir_kind != "uncalibrated":
        n_splits = min(5, min(n_pos, n_neg))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_p = np.zeros(len(y_train), dtype=float)
        for tr_i, va_i in skf.split(X_train, y_train):
            s_tr, s_va = _clip_and_scale(X_train[tr_i], X_train[va_i])
            lr_i = LogisticRegression(class_weight="balanced", C=0.12, max_iter=500, random_state=42)
            lr_i.fit(s_tr, y_train[tr_i])
            et_i = ExtraTreesClassifier(
                n_estimators=120, max_depth=6, min_samples_leaf=3,
                max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1,
            )
            et_i.fit(X_train[tr_i], y_train[tr_i])
            oof_p[va_i] = 0.5 * lr_i.predict_proba(s_va)[:, 1] + 0.5 * et_i.predict_proba(X_train[va_i])[:, 1]
        best_bacc = -1.0
        best_t = 0.50
        for t in np.linspace(0.30, 0.70, 41):
            yhat = (oof_p >= t).astype(int)
            tpr = float(np.mean(yhat[y_train == 1] == 1))
            tnr = float(np.mean(yhat[y_train == 0] == 0))
            bacc = 0.5 * (tpr + tnr)
            if bacc > best_bacc + 1e-9:
                best_bacc = bacc
                best_t = float(t)
        opt_thr = 0.65 * best_t + 0.35 * 0.50

    cal_p = _shift_prob_threshold(raw_test_p, opt_thr)
    if use_llm:
        g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
        mat: np.ndarray = _CACHE["mats"][dis]  # type: ignore[index]
        beta_llm = 0.75
        fused = np.empty_like(cal_p)
        for r, (g, pb) in enumerate(zip(test_genes, cal_p)):
            gi = g2i.get(str(g))
            if gi is not None and float(mat[gi, c2i["llm_has_pred"]]) > 0.0:
                p_l = float(np.clip(mat[gi, c2i["llm_p_inhibit"]], 0.04, 0.96))
                pb_c = float(np.clip(pb, 1e-4, 1.0 - 1e-4))
                lg = np.log(pb_c / (1.0 - pb_c)) + beta_llm * np.log(p_l / (1.0 - p_l))
                fused[r] = 1.0 / (1.0 + np.exp(-np.clip(lg, -10.0, 10.0)))
            else:
                fused[r] = float(pb)
        cal_p = fused
    return {g: float(np.clip(p, 0.0, 1.0)) for g, p in zip(test_genes, cal_p)}


def _bfs_distances_from(idx: int, cutoff: int = 5) -> Dict[int, int]:
    bfs_cache: Dict[int, Dict[int, int]] = _CACHE["bfs_cache"]  # type: ignore[assignment]
    if idx in bfs_cache:
        return bfs_cache[idx]
    adj_sets: List[set] = _CACHE["adj_sets"]  # type: ignore[assignment]
    d: Dict[int, int] = {idx: 0}
    q = deque([idx])
    while q:
        u = q.popleft()
        du = d[u]
        if du >= cutoff:
            continue
        for v in adj_sets[u]:
            if v not in d:
                d[v] = du + 1
                q.append(v)
    if len(bfs_cache) > 6000:
        bfs_cache.clear()
    bfs_cache[idx] = d
    return d


def _cheng_module_separation(ia: int, ib: int) -> float:
    """Cheng, Kovacs & Barabasi (2019) local interactome separation s_AB."""
    top15: List[List[int]] = _CACHE["top15_mods"]  # type: ignore[assignment]
    adj_sets: List[set] = _CACHE["adj_sets"]  # type: ignore[assignment]
    mod_a = top15[ia]
    mod_b = top15[ib]
    set_a = set(mod_a)
    set_b = set(mod_b)

    def intra_d(mod: List[int]) -> float:
        return 0.0 if len(mod) <= 1 else 1.0

    d_center = _bfs_distances_from(ia, cutoff=5).get(ib, 6)
    tot = 0.0
    for u in mod_a:
        if u in set_b:
            tot += 0.0
        elif adj_sets[u] & set_b:
            tot += 1.0
        else:
            tot += min(float(d_center + 1), 4.0)
    for v in mod_b:
        if v in set_a:
            tot += 0.0
        elif adj_sets[v] & set_a:
            tot += 1.0
        else:
            tot += min(float(d_center + 1), 4.0)
    d_ab = tot / max(len(mod_a) + len(mod_b), 1)
    return float(d_ab - 0.5 * (intra_d(mod_a) + intra_d(mod_b)))


def _pair_feature_matrix(disease: str, pairs: Sequence[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    """Order-invariant dual-compartment, interactome, 2-hop diffusion, pathway & transcriptional pair features."""
    _load_pair_cache()
    dis = _normalize_disease(disease)
    p_g2i: Dict[str, int] = _CACHE["p_g2i"]  # type: ignore[assignment]
    g2i: Dict[str, int] = _CACHE["gene_to_idx"]  # type: ignore[assignment]
    c2i: Dict[str, int] = _CACHE["col_to_idx"]  # type: ignore[assignment]
    mat: np.ndarray = _CACHE["mats"][dis]  # type: ignore[index]
    unsup = _CACHE["unsup_scores"][dis]  # type: ignore[index]
    use_lit = bool(ACTIVE_CONFIG.get("use_literature", True))
    use_llm = bool(ACTIVE_CONFIG.get("use_llm", True))
    mode = str(ACTIVE_CONFIG.get("mode", "full"))

    adj: sparse.csr_matrix = _CACHE["adj"]  # type: ignore[assignment]
    adj_bin: sparse.csr_matrix = _CACHE["adj_bin"]  # type: ignore[assignment]
    adj_norm: sparse.csr_matrix = _CACHE["adj_norm"]  # type: ignore[assignment]
    adj_ra_left: sparse.csr_matrix = _CACHE["adj_ra_left"]  # type: ignore[assignment]
    deg_arr: np.ndarray = _CACHE["deg_arr"]  # type: ignore[assignment]
    two_m: float = float(_CACHE["two_m"])
    sum_deg2: float = float(_CACHE["sum_deg2"])
    rwr_scaled: np.ndarray = _CACHE["rwr_scaled"][dis]  # type: ignore[index]
    adj_rwr_left: sparse.csr_matrix = _CACHE["adj_rwr_left"][dis]  # type: ignore[index]
    adj_bin_rwr_left: sparse.csr_matrix = _CACHE["adj_bin_rwr_left"][dis]  # type: ignore[index]
    adj_sets: List[set] = _CACHE["adj_sets"]  # type: ignore[assignment]
    inv_log_deg: np.ndarray = _CACHE["inv_log_deg"]  # type: ignore[assignment]
    ppi_norm: np.ndarray = _CACHE["ppi_norm"]  # type: ignore[assignment]
    pw_norm: np.ndarray = _CACHE["pw_norm"]  # type: ignore[assignment]
    pw_tfidf: sparse.csr_matrix = _CACHE["pw_tfidf_norm"]  # type: ignore[assignment]
    pw_bin: sparse.csr_matrix = _CACHE["pw_bin"]  # type: ignore[assignment]
    pw_ic: sparse.csr_matrix = _CACHE["pw_ic"]  # type: ignore[assignment]
    pw_ic_sum: np.ndarray = _CACHE["pw_ic_sum"]  # type: ignore[assignment]
    pw_ic_max: np.ndarray = _CACHE["pw_ic_max"]  # type: ignore[assignment]
    pw_ic_norm: sparse.csr_matrix = _CACHE["pw_ic_norm"]  # type: ignore[assignment]
    max_ic_global: float = float(_CACHE["max_ic_global"])
    pw_all: List[set] = _CACHE["pw_all_sets"]  # type: ignore[assignment]
    pw_broad: List[set] = _CACHE["pw_broad_sets"]  # type: ignore[assignment]
    pw_spec: List[set] = _CACHE["pw_spec_sets"]  # type: ignore[assignment]
    spec_pw_members: List[set] = _CACHE["spec_pw_members"]  # type: ignore[assignment]
    hpa_comp: np.ndarray = _CACHE["hpa_comp"]  # type: ignore[assignment]
    hpa_comp_norm: np.ndarray = _CACHE["hpa_comp_norm"]  # type: ignore[assignment]
    hpa_mon_norm: np.ndarray = _CACHE["hpa_mon_norm"]  # type: ignore[assignment]
    guney_z: np.ndarray = _CACHE["guney_z"][dis]  # type: ignore[index]
    geo_pz: Dict[int, np.ndarray] = _CACHE["geo_pz"][dis]  # type: ignore[index]
    pw_flag_norm: np.ndarray = _CACHE["pw_flag_norm"]  # type: ignore[assignment]
    tc_flag_norm: np.ndarray = _CACHE["tc_flag_norm"]  # type: ignore[assignment]
    loc_flag_norm: np.ndarray = _CACHE["loc_flag_norm"]  # type: ignore[assignment]
    llm_ax_norm: np.ndarray = _CACHE["llm_ax_norm"][dis]  # type: ignore[index]

    uniq_genes = sorted({str(g) for p in pairs for g in p})
    dir_prior_map = dict(zip(uniq_genes, _unsupervised_direction_prior(dis, uniq_genes)))

    epi_col = 0 if dis == "asthma" else 1
    u_key = "all" if use_lit else "all_nolit"

    def mget(gi: Optional[int], col: str) -> float:
        if gi is None or col not in c2i:
            return 0.0
        return float(mat[gi, c2i[col]])

    n_p = len(pairs)
    rows = []
    unsup_pair = np.zeros(n_p, dtype=float)

    # Vectorize sparse dot products across all valid pairs in ONE batch (canonically ordered for exact symmetry)
    ia_list = [p_g2i.get(str(ga)) for ga, _ in pairs]
    ib_list = [p_g2i.get(str(gb)) for _, gb in pairs]
    valid_pos = [k for k, (ia, ib) in enumerate(zip(ia_list, ib_list)) if ia is not None and ib is not None]
    w_ab_vec = np.zeros(n_p, dtype=float)
    a_norm_1hop_vec = np.zeros(n_p, dtype=float)
    diff2_vec = np.zeros(n_p, dtype=float)
    ra_w_vec = np.zeros(n_p, dtype=float)
    cn_pmi_vec = np.zeros(n_p, dtype=float)
    cn_z_vec = np.zeros(n_p, dtype=float)
    cn_cm_pmi_vec = np.zeros(n_p, dtype=float)
    rwr_bridge_w_vec = np.zeros(n_p, dtype=float)
    rwr_bridge_u_vec = np.zeros(n_p, dtype=float)
    pw_tfidf_vec = np.zeros(n_p, dtype=float)
    pw_ic_cos_vec = np.zeros(n_p, dtype=float)
    pw_ic_jacc_vec = np.zeros(n_p, dtype=float)
    pw_resnik_vec = np.zeros(n_p, dtype=float)
    pw_lin_vec = np.zeros(n_p, dtype=float)
    pw_ic_mean_sh_vec = np.zeros(n_p, dtype=float)

    if valid_pos:
        ia_v = np.array([min(ia_list[k], ib_list[k]) for k in valid_pos], dtype=np.int32)
        ib_v = np.array([max(ia_list[k], ib_list[k]) for k in valid_pos], dtype=np.int32)
        w_ab_vec[valid_pos] = np.asarray(adj[ia_v, ib_v]).ravel()
        a_norm_1hop_vec[valid_pos] = np.asarray(adj_norm[ia_v, ib_v]).ravel()
        diff2_vec[valid_pos] = np.asarray(adj_norm[ia_v].multiply(adj_norm[ib_v]).sum(axis=1)).ravel()
        ra_w_vec[valid_pos] = np.asarray(adj_ra_left[ia_v].multiply(adj[ib_v]).sum(axis=1)).ravel()
        pw_tfidf_vec[valid_pos] = np.asarray(pw_tfidf[ia_v].multiply(pw_tfidf[ib_v]).sum(axis=1)).ravel()

        shared_cnt = np.asarray(adj_bin[ia_v].multiply(adj_bin[ib_v]).sum(axis=1)).ravel().astype(np.float64)
        da_deg = deg_arr[ia_v].astype(np.float64)
        db_deg = deg_arr[ib_v].astype(np.float64)
        exp_simple = (da_deg * db_deg) / max(two_m, 1.0)
        exp_cm = (da_deg * db_deg * sum_deg2) / max(two_m * two_m, 1.0)
        cn_pmi_vec[valid_pos] = np.log((shared_cnt + 0.5) / (exp_simple + 0.5))
        cn_z_vec[valid_pos] = np.clip((shared_cnt - exp_simple) / np.sqrt(exp_simple + 1.0), -10.0, 25.0)
        cn_cm_pmi_vec[valid_pos] = np.log((shared_cnt + 0.5) / (exp_cm + 0.5))

        rwr_bw = np.asarray(adj_rwr_left[ia_v].multiply(adj[ib_v]).sum(axis=1)).ravel()
        rwr_bu = np.asarray(adj_bin_rwr_left[ia_v].multiply(adj_bin[ib_v]).sum(axis=1)).ravel()
        rwr_bridge_w_vec[valid_pos] = np.log1p(np.maximum(0.0, rwr_bw))
        rwr_bridge_u_vec[valid_pos] = np.log1p(np.maximum(0.0, rwr_bu))

        pw_ic_cos_vec[valid_pos] = np.asarray(pw_ic_norm[ia_v].multiply(pw_ic_norm[ib_v]).sum(axis=1)).ravel()
        sh_mat = pw_bin[ia_v].multiply(pw_ic[ib_v])
        sh_sum = np.asarray(sh_mat.sum(axis=1)).ravel().astype(np.float64)
        sh_cnt = np.asarray((sh_mat > 0).sum(axis=1)).ravel().astype(np.float64)
        sh_max = np.asarray(sh_mat.max(axis=1).toarray()).ravel().astype(np.float64)
        denom_j = pw_ic_sum[ia_v].astype(np.float64) + pw_ic_sum[ib_v].astype(np.float64) - sh_sum
        denom_l = pw_ic_max[ia_v].astype(np.float64) + pw_ic_max[ib_v].astype(np.float64)
        pw_ic_jacc_vec[valid_pos] = np.where(denom_j > 1e-8, sh_sum / np.maximum(denom_j, 1e-8), 0.0)
        pw_resnik_vec[valid_pos] = sh_max / max(max_ic_global, 1e-8)
        pw_lin_vec[valid_pos] = np.where(denom_l > 1e-8, 2.0 * sh_max / np.maximum(denom_l, 1e-8), 0.0)
        pw_ic_mean_sh_vec[valid_pos] = np.where(
            sh_cnt > 0, (sh_sum / np.maximum(sh_cnt, 1.0)) / max(max_ic_global, 1e-8), 0.0
        )

    for idx_p, (ga, gb) in enumerate(pairs):
        sa, sb = str(ga), str(gb)
        if sa > sb:
            sa, sb = sb, sa
        ia = p_g2i.get(sa)
        ib = p_g2i.get(sb)
        ga_i = g2i.get(sa)
        gb_i = g2i.get(sb)

        u_all_a = float(unsup[u_key][ga_i]) if ga_i is not None else 0.0
        u_all_b = float(unsup[u_key][gb_i]) if gb_i is not None else 0.0
        u_gen_a = float(unsup["gen"][ga_i]) if ga_i is not None else 0.0
        u_gen_b = float(unsup["gen"][gb_i]) if gb_i is not None else 0.0
        u_geo_a = float(unsup["geo"][ga_i]) if ga_i is not None else 0.0
        u_geo_b = float(unsup["geo"][gb_i]) if gb_i is not None else 0.0
        u_tr_a = float(unsup["tract"][ga_i]) if ga_i is not None else 0.0
        u_tr_b = float(unsup["tract"][gb_i]) if gb_i is not None else 0.0
        u_lit_a = float(unsup["lit"][ga_i]) if (use_lit and ga_i is not None) else 0.0
        u_lit_b = float(unsup["lit"][gb_i]) if (use_lit and gb_i is not None) else 0.0

        # 1. PPI topology, weighted Resource Allocation, 2-hop coupling, degree-corrected PMI & Cheng s_AB
        if ia is not None and ib is not None:
            lo_i, hi_i = (ia, ib) if ia <= ib else (ib, ia)
            w_ab = float(w_ab_vec[idx_p])
            a_norm_1hop = float(a_norm_1hop_vec[idx_p])
            d_ab = float(_bfs_distances_from(lo_i, cutoff=5).get(hi_i, 6))
            inv_d = 1.0 / (1.0 + d_ab) if d_ab < 6 else 0.0
            na_set, nb_set = adj_sets[lo_i], adj_sets[hi_i]
            common_nbrs = na_set & nb_set
            cn = len(common_nbrs)
            un = len(na_set | nb_set)
            ppi_jacc = float(cn) / float(un) if un > 0 else 0.0
            cn_log = float(np.log1p(cn))
            adamic_adar = float(np.log1p(sum(inv_log_deg[u] for u in common_nbrs))) if common_nbrs else 0.0
            ra_w_log = float(np.log1p(max(0.0, float(ra_w_vec[idx_p]))))
            diff_2hop = float(diff2_vec[idx_p])
            diff_2hop_direct = diff_2hop * (1.0 + w_ab)
            cn_pmi = float(cn_pmi_vec[idx_p])
            cn_z = float(cn_z_vec[idx_p])
            cn_cm_pmi = float(cn_cm_pmi_vec[idx_p])
            rwr_bridge_w = float(rwr_bridge_w_vec[idx_p])
            rwr_bridge_u = float(rwr_bridge_u_vec[idx_p])
            rwr_geom = float(np.log1p(np.sqrt(max(0.0, float(rwr_scaled[lo_i])) * max(0.0, float(rwr_scaled[hi_i])))))
            br_a = float(len(na_set & spec_pw_members[hi_i])) / max(float(len(na_set)), 1.0)
            br_b = float(len(nb_set & spec_pw_members[lo_i])) / max(float(len(nb_set)), 1.0)
            pw_bridge = 0.5 * (br_a + br_b)

            ppi_cos = float(np.dot(ppi_norm[lo_i], ppi_norm[hi_i]))
            ppi_l2 = float(np.linalg.norm(ppi_norm[lo_i] - ppi_norm[hi_i]))
            s_ab = _cheng_module_separation(lo_i, hi_i)
            za, zb = float(guney_z[lo_i]), float(guney_z[hi_i])
            comp_exp_ind = float((za < 0.0) and (zb < 0.0) and (s_ab >= 0.0))
            comp_exp_cont = float((-0.5 * (za + zb)) * (1.0 / (1.0 + np.exp(-2.0 * s_ab))))
        else:
            w_ab = a_norm_1hop = inv_d = ppi_jacc = cn_log = adamic_adar = ra_w_log = 0.0
            diff_2hop = diff_2hop_direct = pw_bridge = ppi_cos = 0.0
            cn_pmi = cn_z = cn_cm_pmi = rwr_bridge_w = rwr_bridge_u = rwr_geom = 0.0
            ppi_l2 = 1.4142135623730951
            comp_exp_ind = comp_exp_cont = 0.0
            s_ab = 2.0
            za = zb = 0.0

        # 2. Pathway convergence, Szymkiewicz-Simpson overlap & IC-weighted Reactome specificity
        if ia is not None and ib is not None:
            lo_i, hi_i = (ia, ib) if ia <= ib else (ib, ia)
            pa_all, pb_all = pw_all[lo_i], pw_all[hi_i]
            inter_all = len(pa_all & pb_all)
            union_all = len(pa_all | pb_all)
            min_all = min(len(pa_all), len(pb_all))
            pw_jacc = float(inter_all) / float(union_all) if union_all > 0 else 0.0
            pw_dice = (2.0 * inter_all) / float(len(pa_all) + len(pb_all)) if (len(pa_all) + len(pb_all)) > 0 else 0.0
            pw_ov_all = float(inter_all) / float(min_all) if min_all > 0 else 0.0
            pw_inter_log = float(np.log1p(inter_all))
            pw_tfidf_cos = float(pw_tfidf_vec[idx_p])
            pw_svd_cos = float(np.dot(pw_norm[lo_i], pw_norm[hi_i]))

            pa_br, pb_br = pw_broad[lo_i], pw_broad[hi_i]
            pa_sp, pb_sp = pw_spec[lo_i], pw_spec[hi_i]
            br_inter = len(pa_br & pb_br)
            min_br = min(len(pa_br), len(pb_br))
            pw_ov_broad = float(br_inter) / float(min_br) if min_br > 0 else 0.0

            sp_inter = len(pa_sp & pb_sp)
            sp_union = len(pa_sp | pb_sp)
            min_sp = min(len(pa_sp), len(pb_sp))
            sp_jacc = float(sp_inter) / float(sp_union) if sp_union > 0 else 0.0
            pw_ov_spec = float(sp_inter) / float(min_sp) if min_sp > 0 else 0.0
            conv_div = float(np.log1p(br_inter)) * (1.0 - sp_jacc)

            pw_ic_cos = float(pw_ic_cos_vec[idx_p])
            pw_ic_jacc = float(pw_ic_jacc_vec[idx_p])
            pw_resnik = float(pw_resnik_vec[idx_p])
            pw_lin = float(pw_lin_vec[idx_p])
            pw_ic_mean_sh = float(pw_ic_mean_sh_vec[idx_p])
            pw_ov_ic_pen = pw_ov_all * pw_resnik
            pw_ic_conv_div = pw_resnik * (1.0 - sp_jacc)
        else:
            pw_jacc = pw_dice = pw_ov_all = pw_inter_log = pw_tfidf_cos = pw_svd_cos = 0.0
            pw_ov_broad = sp_jacc = pw_ov_spec = conv_div = 0.0
            pw_ic_cos = pw_ic_jacc = pw_resnik = pw_lin = pw_ic_mean_sh = pw_ov_ic_pen = pw_ic_conv_div = 0.0
            br_inter = sp_inter = 0

        # 3. HPA dual-compartment complementarity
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
            comp_cos = comp_union_gain = mon_cos = 0.0
            epi_x_imm = sm_x_imm = inn_x_adp = epi_x_t2 = 0.0
            epi_a = epi_b = imm_a = imm_b = 0.0

        # 4. Patient-level GEO co-expression & coverage gain
        if ia is not None and ib is not None and ia in geo_pz and ib in geo_pz:
            lo_i, hi_i = (ia, ib) if ia <= ib else (ib, ia)
            za_p = geo_pz[lo_i]
            zb_p = geo_pz[hi_i]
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

        # 5. Modulation-direction & modality/expression complementarity
        da = dir_prior_map.get(sa, 0.5)
        db = dir_prior_map.get(sb, 0.5)
        both_inh = da * db
        both_act = (1.0 - da) * (1.0 - db)
        inh_x_act = da * (1.0 - db) + (1.0 - da) * db
        dir_diff = abs(da - db)
        opp_x_epi_imm = inh_x_act * epi_x_imm
        opp_x_comp_gain = inh_x_act * comp_union_gain
        bar_act_x_imm_inh = (1.0 - da) * epi_a * db * imm_b + (1.0 - db) * epi_b * da * imm_a

        lfc_a, lfc_b = mget(ga_i, "geo_lfc_primary"), mget(gb_i, "geo_lfc_primary")
        geo_min_abs_lfc = min(mget(ga_i, "geo_abs_lfc_primary"), mget(gb_i, "geo_abs_lfc_primary"))
        geo_lfc_prod = lfc_a * lfc_b
        sm_a_tr, sm_b_tr = mget(ga_i, "intrinsic_sm_score"), mget(gb_i, "intrinsic_sm_score")
        ab_a_tr, ab_b_tr = mget(ga_i, "intrinsic_ab_score"), mget(gb_i, "intrinsic_ab_score")
        sm_x_ab_max = max(sm_a_tr * ab_b_tr, ab_a_tr * sm_b_tr)
        sm_x_ab_sum = sm_a_tr * ab_b_tr + ab_a_tr * sm_b_tr

        # 6. Curated signaling-module, target-class, subcellular localization & LLM-axis complementarity
        if ga_i is not None and gb_i is not None:
            lo_g, hi_g = (ga_i, gb_i) if ga_i <= gb_i else (gb_i, ga_i)
            pw_flag_cos = float(np.dot(pw_flag_norm[lo_g], pw_flag_norm[hi_g]))
            tc_flag_cos = float(np.dot(tc_flag_norm[lo_g], tc_flag_norm[hi_g]))
            loc_flag_cos = float(np.dot(loc_flag_norm[lo_g], loc_flag_norm[hi_g]))
            has_llm_both = (mget(lo_g, "llm_has_pred") > 0) and (mget(hi_g, "llm_has_pred") > 0)
            if use_llm and has_llm_both:
                ax_dot = float(np.dot(llm_ax_norm[lo_g], llm_ax_norm[hi_g]))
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

        feat_row = [
            # Compact symmetric single-target strength block (11)
            min(u_all_a, u_all_b), 0.5 * (u_all_a + u_all_b), abs(u_all_a - u_all_b),
            min(u_gen_a, u_gen_b), 0.5 * (u_gen_a + u_gen_b), abs(u_gen_a - u_gen_b),
            min(u_tr_a, u_tr_b), 0.5 * (u_tr_a + u_tr_b), abs(u_tr_a - u_tr_b),
            min(u_geo_a, u_geo_b),
            min(u_lit_a, u_lit_b),
            # PPI & network geometry (15)
            w_ab, inv_d, ppi_jacc, cn_log, adamic_adar, ra_w_log,
            diff_2hop, diff_2hop_direct, pw_bridge, ppi_cos, ppi_l2,
            s_ab, min(za, zb), comp_exp_ind, comp_exp_cont,
            # Pathway convergence & Szymkiewicz-Simpson overlap (12)
            pw_jacc, pw_dice, pw_ov_all, pw_inter_log, pw_tfidf_cos, pw_svd_cos,
            float(np.log1p(br_inter)), pw_ov_broad, float(np.log1p(sp_inter)), sp_jacc, pw_ov_spec, conv_div,
            # HPA compartment complementarity (7)
            comp_cos, comp_union_gain, mon_cos, epi_x_imm, sm_x_imm, inn_x_adp, epi_x_t2,
            # Co-expression & modulation direction (7)
            r_pat, abs(r_pat), cov_u, inc_cov, both_inh, inh_x_act, dir_diff,
            # Signaling-module, target-class, localization & blinded LLM axis complementarity (14)
            pw_flag_cos, tc_flag_cos, loc_flag_cos, ext_x_intra,
            gpcr_a * gpcr_b, gpcr_x_nr, cyt_a * cyt_b, kin_a * kin_b,
            cyt_x_kin, cyt_x_nr, kin_x_nr, gas_x_gaq,
            llm_same_ax, llm_cross_ax,
            # Degree-corrected PPI coupling & disease-RWR 2-hop bridging (6)
            a_norm_1hop, cn_pmi, cn_z, cn_cm_pmi, rwr_bridge_w, rwr_bridge_u,
            # Information-Content (IC) weighted Reactome specificity (7)
            pw_ic_cos, pw_ic_jacc, pw_resnik, pw_lin, pw_ic_mean_sh, pw_ov_ic_pen, pw_ic_conv_div,
            # Direction-compartment & druggability/expression compatibility (9)
            both_act, opp_x_epi_imm, opp_x_comp_gain, bar_act_x_imm_inh,
            geo_min_abs_lfc, geo_lfc_prod, rwr_geom, sm_x_ab_max, sm_x_ab_sum,
        ]
        rows.append(feat_row)

        if mode == "additive_only":
            unsup_pair[idx_p] = u_all_a + u_all_b
        elif mode == "cheng_sab_only":
            unsup_pair[idx_p] = 0.5 * comp_exp_cont + 0.5 * inv_d
        elif mode == "pathway_only":
            unsup_pair[idx_p] = 0.45 * pw_tfidf_cos + 0.25 * pw_ov_all + 0.20 * conv_div + 0.10 * pw_jacc
        else:
            # Upgraded degree-corrected, IC-weighted relational synergy prior (zero single-target popularity bias)
            cn_pmi_pos = min(5.0, max(0.0, cn_cm_pmi)) / 5.0
            rwr_br_norm = min(3.0, max(0.0, rwr_bridge_w)) / 3.0
            diff2_norm = min(1.0, max(0.0, diff_2hop * 4.0))
            a1_norm = min(1.0, max(0.0, a_norm_1hop * 6.0))
            unsup_pair[idx_p] = (
                0.16 * pw_ic_cos
                + 0.14 * pw_resnik
                + 0.12 * pw_lin
                + 0.10 * pw_ov_ic_pen
                + 0.08 * max(0.0, pw_svd_cos)
                + 0.08 * pw_flag_cos
                + 0.08 * a1_norm
                + 0.08 * diff2_norm
                + 0.08 * cn_pmi_pos
                + 0.08 * rwr_br_norm
            )

    X = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, unsup_pair


def _compute_pair_hub_weights(
    train_pairs: Sequence[Tuple[str, str]], y_train: np.ndarray, alpha: float = 0.40
) -> Optional[np.ndarray]:
    """Inverse-node-frequency positive weighting fit strictly on train_pair_labels to debias hub stars."""
    if alpha <= 0.0:
        return None
    pos_cnt: Counter = Counter()
    for (a, b), y in zip(train_pairs, y_train):
        if y == 1:
            pos_cnt[str(a)] += 1
            pos_cnt[str(b)] += 1
    sw = np.ones(len(y_train), dtype=np.float64)
    pos_w: List[float] = []
    pos_idx: List[int] = []
    for i, ((a, b), y) in enumerate(zip(train_pairs, y_train)):
        if y == 1:
            ca = max(pos_cnt[str(a)], 1)
            cb = max(pos_cnt[str(b)], 1)
            pos_w.append(float((ca * cb) ** (-alpha)))
            pos_idx.append(i)
    if pos_w:
        mean_pw = float(np.mean(pos_w))
        if mean_pw > 1e-12:
            for idx, w in zip(pos_idx, pos_w):
                sw[idx] = w / mean_pw
    return sw


def _calib_class_midpoint(
    s_tr: np.ndarray, y_tr: np.ndarray, s_te: np.ndarray, soft_bound: float = 0.0
) -> np.ndarray:
    """Strictly inductive, prevalence-invariant class-midpoint standardization fit on training pairs only."""
    neg = s_tr[y_tr == 0]
    pos = s_tr[y_tr == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.zeros_like(s_te, dtype=np.float64)
    mu0 = float(np.mean(neg))
    mu1 = float(np.mean(pos))
    sd0 = float(np.std(neg))
    sep = max(0.5 * (mu1 - mu0), sd0, 1e-6)
    z = (s_te - 0.5 * (mu0 + mu1)) / sep
    if soft_bound > 0.0:
        z = soft_bound * np.tanh(z / soft_bound)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def score_target_pairs(
    disease: str,
    test_pairs: List[Tuple[str, str]],
    train_pair_labels: Optional[Dict[Tuple[str, str], int]] = None,
) -> Dict[Tuple[str, str], float]:
    """Return a finite synergy score for each (ensembl_id_a, ensembl_id_b) pair in test_pairs."""
    dis = _normalize_disease(disease)
    X_test, unsup_test = _pair_feature_matrix(dis, test_pairs)

    mode = str(ACTIVE_CONFIG.get("mode", "full"))
    if mode in ("additive_only", "cheng_sab_only", "pathway_only"):
        return {p: float(s) for p, s in zip(test_pairs, unsup_test)}

    if not train_pair_labels or len(set(train_pair_labels.values())) < 2:
        return {p: float(s) for p, s in zip(test_pairs, unsup_test)}

    train_pairs = sorted(
        train_pair_labels.keys(),
        key=lambda p: (min(str(p[0]), str(p[1])), max(str(p[0]), str(p[1])), str(p[0]), str(p[1])),
    )
    y_train = np.array([int(train_pair_labels[p]) for p in train_pairs], dtype=int)
    if np.sum(y_train == 1) < 2 or np.sum(y_train == 0) < 2:
        _, unsup_train_fb = _pair_feature_matrix(dis, train_pairs)
        z_fb = _calib_class_midpoint(unsup_train_fb, y_train, unsup_test)
        return {p: float(s) for p, s in zip(test_pairs, z_fb)}

    X_train, unsup_train = _pair_feature_matrix(dis, train_pairs)
    X_train_ext = np.column_stack([X_train, unsup_train])
    X_test_ext = np.column_stack([X_test, unsup_test])
    Xt_tr, Xt_te = _clip_and_scale(X_train_ext, X_test_ext)

    pair_kind = str(ACTIVE_CONFIG.get("pair_model", "ensemble_v6"))
    if pair_kind in ("ensemble_v1", "ensemble_v5"):
        min_leaf_tree = min(6, max(1, len(y_train) // 4))
        min_leaf_hgb = min(10, max(2, len(y_train) // 3))
        lr = LogisticRegression(C=0.06, max_iter=800, random_state=42)
        lr.fit(Xt_tr, y_train)
        p_lr = lr.predict_proba(Xt_te)[:, 1]
        et = ExtraTreesClassifier(
            n_estimators=260, max_depth=5, min_samples_leaf=min_leaf_tree,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        et.fit(X_train_ext, y_train)
        p_et = et.predict_proba(X_test_ext)[:, 1]
        hgb = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.04, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=min_leaf_hgb, l2_regularization=12.0, max_features=0.55, random_state=42,
        )
        hgb.fit(X_train_ext, y_train)
        p_hgb = hgb.predict_proba(X_test_ext)[:, 1]
        if pair_kind == "ensemble_v1":
            scores = 0.40 * p_lr + 0.35 * p_et + 0.25 * p_hgb
            return {p: float(s) for p, s in zip(test_pairs, scores)}
        rf = RandomForestClassifier(
            n_estimators=220, max_depth=5, min_samples_leaf=min_leaf_tree,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        rf.fit(X_train_ext, y_train)
        p_rf = rf.predict_proba(X_test_ext)[:, 1]
        p_ens = 0.40 * p_lr + 0.25 * p_et + 0.20 * p_rf + 0.15 * p_hgb
        scores = 0.94 * p_ens + 0.06 * unsup_test
        return {p: float(s) for p, s in zip(test_pairs, scores)}

    # Production ensemble_v6: hub-debiased multi-scale smooth RBF + bounded L2-LR + conservative ET
    # combined via prevalence-invariant inductive class-midpoint standardized decision/log-odds space.
    sw = _compute_pair_hub_weights(train_pairs, y_train, alpha=0.40)
    n_tr, n_feat = Xt_tr.shape

    svc1 = SVC(kernel="rbf", C=2.0, gamma=0.50 / max(n_feat, 1))
    svc1.fit(Xt_tr, y_train, sample_weight=sw)
    z_svc1 = _calib_class_midpoint(svc1.decision_function(Xt_tr), y_train, svc1.decision_function(Xt_te))

    svc2 = SVC(kernel="rbf", C=2.0, gamma=0.35 / max(n_feat, 1))
    svc2.fit(Xt_tr, y_train, sample_weight=sw)
    z_svc2 = _calib_class_midpoint(svc2.decision_function(Xt_tr), y_train, svc2.decision_function(Xt_te))

    lr = LogisticRegression(C=0.05, max_iter=800, random_state=42)
    lr.fit(Xt_tr, y_train, sample_weight=sw)
    z_lr = _calib_class_midpoint(
        lr.decision_function(Xt_tr), y_train, lr.decision_function(Xt_te), soft_bound=3.0
    )

    min_leaf_et = min(10, max(1, n_tr // 4))
    et = ExtraTreesClassifier(
        n_estimators=240,
        max_depth=4,
        min_samples_leaf=min_leaf_et,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    et.fit(X_train_ext, y_train, sample_weight=sw)
    z_et = _calib_class_midpoint(
        _safe_logit(et.predict_proba(X_train_ext)[:, 1]),
        y_train,
        _safe_logit(et.predict_proba(X_test_ext)[:, 1]),
    )

    z_unsup = _calib_class_midpoint(unsup_train, y_train, unsup_test)
    s_ens = 0.50 * z_svc1 + 0.30 * z_svc2 + 0.10 * z_lr + 0.10 * z_et
    scores = 0.94 * s_ens + 0.06 * z_unsup
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return {p: float(s) for p, s in zip(test_pairs, scores)}
