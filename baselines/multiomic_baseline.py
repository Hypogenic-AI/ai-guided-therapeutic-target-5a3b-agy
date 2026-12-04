"""
Leak-free non-AI reference baseline for Asthma & Atopic Dermatitis target
prioritization, direction-of-modulation prediction, and target-pair synergy.

Uses ONLY strictly non-clinical, non-ChEMBL features:
  - Open Targets non-clinical genetic/functional datasource scores
    (gwas_credible_sets, gene_burden, eva, impc, expression_atlas)
  - Intrinsic protein/biological properties from targets_metadata.parquet
    (gnomAD constraint, membrane/secreted localization, structural pocket,
    druggable family homology, tissue/cell-type specificity, coarse target class)
  - STRING v12.0 physical PPI shortest-path proximity (score >= 400)
  - Reactome human pathway Jaccard overlap

Strictly excludes clinical-precedence, ChEMBL ligand/probe, clinical-stage,
overall_score, clinical_candidates, and combination-trial files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parent.parent

NON_CLINICAL_DS_COLS = [
    "ds_gwas_credible_sets",
    "ds_gene_burden",
    "ds_eva",
    "ds_impc",
    "ds_expression_atlas",
]

INTRINSIC_META_COLS = [
    "gnomad_pLI",
    "gnomad_lof_oe",
    "gnomad_mis_z",
    "prio_isInMembrane",
    "prio_isSecreted",
    "prio_hasPocket",
    "tract_sm_druggable_family",
    "tract_sm_high_quality_pocket",
    "tract_ab_uniprot_sigp_or_tmhmm",
    "prio_tissueSpecificity",
    "prio_celltypeSpecificity",
]

_CACHE: Dict[str, object] = {}


def _normalize_disease(disease: str) -> str:
    d = disease.strip().lower().replace(" ", "_")
    if d in ("asthma", "mondo_0004979"):
        return "asthma"
    if d in ("atopic_dermatitis", "ad", "mondo_0004980", "eczema"):
        return "atopic_dermatitis"
    raise ValueError(f"Unsupported disease: {disease!r}")


def _load_tables():
    if "loaded" in _CACHE:
        return
    ot_dir = WS / "datasets" / "open_targets"
    assoc = {
        "asthma": pd.read_parquet(ot_dir / "asthma_associated_targets.parquet")
        .drop_duplicates("ensembl_id")
        .set_index("ensembl_id"),
        "atopic_dermatitis": pd.read_parquet(
            ot_dir / "atopic_dermatitis_associated_targets.parquet"
        )
        .drop_duplicates("ensembl_id")
        .set_index("ensembl_id"),
    }
    tm = (
        pd.read_parquet(ot_dir / "targets_metadata.parquet")
        .drop_duplicates("ensembl_id")
        .set_index("ensembl_id")
    )
    # Precompute intrinsic metadata numeric dict for fast lookup
    meta_vec: Dict[str, np.ndarray] = {}
    dir_vec: Dict[str, np.ndarray] = {}
    sym_to_ens: Dict[str, str] = {}
    for gid, row in tm.iterrows():
        sym = row.get("symbol")
        if pd.notna(sym):
            sym_to_ens[str(sym)] = str(gid)
        mvals = [
            float(row[c]) if c in tm.columns and pd.notna(row[c]) else 0.0
            for c in INTRINSIC_META_COLS
        ]
        meta_vec[str(gid)] = np.asarray(mvals, dtype=float)

        tc = str(row.get("target_classes", "") or "").lower()
        dvals = [
            float(row["gnomad_pLI"]) if pd.notna(row.get("gnomad_pLI")) else 0.0,
            float(row["gnomad_lof_oe"]) if pd.notna(row.get("gnomad_lof_oe")) else 1.0,
            float(row["prio_isInMembrane"]) if pd.notna(row.get("prio_isInMembrane")) else 0.0,
            float(row["prio_isSecreted"]) if pd.notna(row.get("prio_isSecreted")) else 0.0,
            1.0 if "enzyme" in tc else 0.0,
            1.0 if "kinase" in tc else 0.0,
            1.0 if ("g protein-coupled" in tc or "family a" in tc) else 0.0,
            1.0 if "nuclear receptor" in tc else 0.0,
            1.0 if "ion channel" in tc else 0.0,
            1.0 if "cytokine" in tc else 0.0,
        ]
        dir_vec[str(gid)] = np.asarray(dvals, dtype=float)

    ds_vec: Dict[str, Dict[str, np.ndarray]] = {}
    for dname, df in assoc.items():
        dmap: Dict[str, np.ndarray] = {}
        for gid, row in df.iterrows():
            vals = [
                float(row[c]) if c in df.columns and pd.notna(row[c]) else 0.0
                for c in NON_CLINICAL_DS_COLS
            ]
            dmap[str(gid)] = np.asarray(vals, dtype=float)
        ds_vec[dname] = dmap

    _CACHE["ds_vec"] = ds_vec
    _CACHE["meta_vec"] = meta_vec
    _CACHE["dir_vec"] = dir_vec
    _CACHE["sym_to_ens"] = sym_to_ens
    _CACHE["loaded"] = True


def _load_network_and_pathways():
    if "net_loaded" in _CACHE:
        return
    _load_tables()
    sym_to_ens: Dict[str, str] = _CACHE["sym_to_ens"]  # type: ignore[assignment]

    info = pd.read_csv(
        WS / "datasets" / "string" / "9606.protein.info.v12.0.txt.gz",
        sep="\t",
        usecols=["#string_protein_id", "preferred_name"],
    )
    prot_to_ens = {
        p: sym_to_ens[s]
        for p, s in zip(info["#string_protein_id"], info["preferred_name"])
        if s in sym_to_ens
    }
    links = pd.read_csv(
        WS / "datasets" / "string" / "9606.protein.physical.links.v12.0.txt.gz",
        sep=" ",
    )
    links = links[links["combined_score"] >= 400]
    G = nx.Graph()
    for p1, p2, sc in zip(
        links["protein1"], links["protein2"], links["combined_score"]
    ):
        e1 = prot_to_ens.get(p1)
        e2 = prot_to_ens.get(p2)
        if e1 and e2 and e1 != e2:
            G.add_edge(e1, e2, weight=float(sc) / 1000.0)

    react = pd.read_csv(
        WS / "datasets" / "reactome" / "Homo_sapiens_Ensembl2Reactome.tsv.gz",
        sep="\t",
        usecols=["ensembl_gene_id", "reactome_id"],
    )
    gene_to_pw = react.groupby("ensembl_gene_id")["reactome_id"].apply(set).to_dict()

    _CACHE["ppi"] = G
    _CACHE["gene_to_pw"] = gene_to_pw
    _CACHE["dist_cache"] = {}
    _CACHE["net_loaded"] = True


def _target_features(disease: str, genes: List[str]) -> np.ndarray:
    _load_tables()
    d = _normalize_disease(disease)
    ds_map: Dict[str, np.ndarray] = _CACHE["ds_vec"][d]  # type: ignore[index]
    meta_map: Dict[str, np.ndarray] = _CACHE["meta_vec"]  # type: ignore[assignment]
    z_ds = np.zeros(len(NON_CLINICAL_DS_COLS), dtype=float)
    z_meta = np.zeros(len(INTRINSIC_META_COLS), dtype=float)
    rows = [
        np.concatenate([ds_map.get(g, z_ds), meta_map.get(g, z_meta)])
        for g in genes
    ]
    return np.vstack(rows) if rows else np.zeros((0, len(z_ds) + len(z_meta)))


def score_targets(
    disease: str,
    test_genes: List[str],
    train_labels: Optional[Dict[str, int]] = None,
    source_disease: Optional[str] = None,
) -> Dict[str, float]:
    """Score candidate Ensembl gene IDs for target prioritization."""
    target_dis = _normalize_disease(disease)
    src_dis = _normalize_disease(source_disease) if source_disease else target_dis
    X_test = _target_features(target_dis, test_genes)

    if train_labels and len(set(train_labels.values())) >= 2:
        train_genes = sorted(train_labels.keys())
        X_train = _target_features(src_dis, train_genes)
        y_train = np.array([int(train_labels[g]) for g in train_genes], dtype=int)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=500, random_state=42),
        )
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
    else:
        # Unsupervised fallback: sum of non-clinical genetic/functional scores
        probs = X_test[:, : len(NON_CLINICAL_DS_COLS)].sum(axis=1)

    return {g: float(s) for g, s in zip(test_genes, probs)}


def predict_modulation_direction(
    disease: str,
    test_genes: List[str],
    train_directions: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Predict P(inhibit) in [0, 1] for each candidate Ensembl gene ID."""
    _load_tables()
    _normalize_disease(disease)
    dir_map: Dict[str, np.ndarray] = _CACHE["dir_vec"]  # type: ignore[assignment]
    z = np.zeros(10, dtype=float)

    X_test = np.vstack([dir_map.get(g, z) for g in test_genes]) if test_genes else np.zeros((0, 10))
    if train_directions and len(set(train_directions.values())) >= 2:
        train_genes = sorted(train_directions.keys())
        X_train = np.vstack([dir_map.get(g, z) for g in train_genes])
        y_train = np.array([int(train_directions[g]) for g in train_genes], dtype=int)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", C=0.5, max_iter=500, random_state=42
            ),
        )
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
    else:
        probs = np.full(len(test_genes), 0.5, dtype=float)

    return {g: float(np.clip(p, 0.0, 1.0)) for g, p in zip(test_genes, probs)}


def _pair_distance(G: nx.Graph, dist_cache: Dict[str, Dict[str, int]], a: str, b: str) -> float:
    if a not in G or b not in G:
        return 0.0
    if a not in dist_cache:
        dist_cache[a] = nx.single_source_shortest_path_length(G, a, cutoff=6)
    d = dist_cache[a].get(b)
    return 1.0 / (1.0 + float(d)) if d is not None else 0.0


def _pair_features(disease: str, pairs: List[Tuple[str, str]]) -> np.ndarray:
    _load_network_and_pathways()
    d = _normalize_disease(disease)
    ds_map: Dict[str, np.ndarray] = _CACHE["ds_vec"][d]  # type: ignore[index]
    G: nx.Graph = _CACHE["ppi"]  # type: ignore[assignment]
    gene_to_pw: Dict[str, set] = _CACHE["gene_to_pw"]  # type: ignore[assignment]
    dist_cache: Dict[str, Dict[str, int]] = _CACHE["dist_cache"]  # type: ignore[assignment]
    z = np.zeros(len(NON_CLINICAL_DS_COLS), dtype=float)

    rows = []
    for a, b in pairs:
        ga = float(ds_map.get(a, z)[:3].sum())
        gb = float(ds_map.get(b, z)[:3].sum())
        ppi_prox = _pair_distance(G, dist_cache, a, b)
        pa = gene_to_pw.get(a, set())
        pb = gene_to_pw.get(b, set())
        union_n = len(pa | pb)
        jac = float(len(pa & pb)) / float(union_n) if union_n > 0 else 0.0
        rows.append([ga + gb, ppi_prox, jac])
    return np.asarray(rows, dtype=float) if rows else np.zeros((0, 3))


def score_target_pairs(
    disease: str,
    test_pairs: List[Tuple[str, str]],
    train_pair_labels: Optional[Dict[Tuple[str, str], int]] = None,
) -> Dict[Tuple[str, str], float]:
    """Score candidate (ensembl_id_a, ensembl_id_b) pairs for therapeutic synergy."""
    d = _normalize_disease(disease)
    X_test = _pair_features(d, test_pairs)

    if train_pair_labels and len(set(train_pair_labels.values())) >= 2:
        train_pairs = sorted(train_pair_labels.keys())
        X_train = _pair_features(d, train_pairs)
        y_train = np.array([int(train_pair_labels[p]) for p in train_pairs], dtype=int)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=500, random_state=42),
        )
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
    else:
        # Unsupervised fallback: PPI proximity + Reactome Jaccard
        probs = 0.5 * X_test[:, 1] + 0.5 * X_test[:, 2]

    return {p: float(s) for p, s in zip(test_pairs, probs)}
