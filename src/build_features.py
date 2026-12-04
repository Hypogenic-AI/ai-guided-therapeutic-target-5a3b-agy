"""
Build strictly leak-free, disease-aligned multi-omic feature tables for Asthma
(MONDO_0004979) and Atopic Dermatitis (MONDO_0004980).

Strict anti-leakage guarantees:
  1. Never reads clinical target or trial label files:
       - asthma_clinical_candidates.*
       - atopic_dermatitis_clinical_candidates.*
       - asthma_ad_combination_trials.csv
       - anything under data/.test/ or scoring/
  2. Hard-drops and asserts absence of all forbidden clinical/ChEMBL/safety columns:
       overall_score, dt_clinical, ds_clinical_precedence, prio_maxClinicalStage,
       tract_*_approved_drug, tract_*_advanced_clinical, tract_*_phase_1_clinical,
       tract_sm_high_quality_ligand, tract_sm_structure_with_ligand,
       tract_pr_small_molecule_binder, prio_hasLigand, prio_hasSmallMoleculeBinder,
       prio_hasHighQualityChemicalProbes, prio_hasSafetyEvent, n_safety_liabilities.
  3. Eliminates coverage bias in targets_metadata.parquet by fetching non-clinical
     metadata for all remaining genes in union(asthma_assoc, ad_assoc, DPGs) from
     Open Targets GraphQL API v4.
  4. Excludes held-out positive-control DPGs (SLC27A3, SCD, CHRM3) from DPG
     network propagation seeds so their ranking remains uncontaminated.
"""
from __future__ import annotations

import gzip
import json
import os
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import requests
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD

WS = Path(__file__).resolve().parent.parent
OT_DIR = WS / "datasets" / "open_targets"
GEO_DIR = WS / "datasets" / "geo"
HPA_DIR = WS / "datasets" / "hpa"
STRING_DIR = WS / "datasets" / "string"
REACTOME_DIR = WS / "datasets" / "reactome"
LOCAL_DIR = WS / "datasets" / "local"
OUT_DIR = WS / "artifacts" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

HELD_OUT_DPG_CONTROLS = {
    "ENSG00000143554",  # SLC27A3
    "ENSG00000099194",  # SCD
    "ENSG00000133019",  # CHRM3
}

FORBIDDEN_EXACT = {
    "overall_score",
    "dt_clinical",
    "ds_clinical_precedence",
    "prio_maxClinicalStage",
    "tract_sm_high_quality_ligand",
    "tract_sm_structure_with_ligand",
    "tract_pr_small_molecule_binder",
    "prio_hasLigand",
    "prio_hasSmallMoleculeBinder",
    "prio_hasHighQualityChemicalProbes",
    "prio_hasSafetyEvent",
    "n_safety_liabilities",
}


def is_forbidden_col(col: str) -> bool:
    if col in FORBIDDEN_EXACT:
        return True
    if col.startswith("tract_") and (
        col.endswith("_approved_drug")
        or col.endswith("_advanced_clinical")
        or col.endswith("_phase_1_clinical")
    ):
        return True
    return False


def drop_forbidden_cols(df: pd.DataFrame) -> pd.DataFrame:
    bad = [c for c in df.columns if is_forbidden_col(c)]
    return df.drop(columns=bad) if bad else df


def fetch_missing_ot_metadata(missing_ids: List[str], batch_size: int = 200) -> pd.DataFrame:
    """Fetch strictly non-clinical target metadata from Open Targets GraphQL API v4."""
    api_url = "https://api.platform.opentargets.org/api/v4/graphql"
    query = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id
        approvedSymbol
        biotype
        genomicLocation { chromosome }
        geneticConstraint { constraintType score oe oeLower oeUpper exp obs }
        tractability { label modality value }
        subcellularLocations { location source }
        targetClass { label level }
        prioritisation { items { key value } }
      }
    }
    """
    out = []
    ids = list(dict.fromkeys([x for x in missing_ids if pd.notna(x) and str(x).startswith("ENSG")]))
    print(f"[OT Meta] Fetching non-clinical metadata for {len(ids)} additional genes...")
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        ok = False
        for attempt in range(4):
            try:
                r = requests.post(api_url, json={"query": query, "variables": {"ids": batch}}, timeout=45)
                r.raise_for_status()
                data = r.json()
                if "errors" in data:
                    raise RuntimeError(str(data["errors"]))
                targets = data["data"]["targets"]
                ok = True
                break
            except Exception as e:
                print(f"  batch {i} attempt {attempt+1} error: {e}")
                time.sleep(2 * (attempt + 1))
        if not ok:
            print(f"  WARNING: skipping batch {i} after retries")
            continue
        for t in targets:
            rec = {
                "ensembl_id": t["id"],
                "symbol": t["approvedSymbol"],
                "biotype": t["biotype"],
                "chromosome": (t.get("genomicLocation") or {}).get("chromosome"),
                "subcellular_locations": "|".join(
                    sorted({s["location"] for s in (t.get("subcellularLocations") or []) if s.get("location")})
                ),
                "target_classes": "|".join(
                    sorted({c["label"] for c in (t.get("targetClass") or []) if c.get("label")})
                ),
            }
            for gc in (t.get("geneticConstraint") or []):
                ct = gc.get("constraintType")
                if ct == "lof":
                    rec["gnomad_pLI"] = gc.get("score")
                    rec["gnomad_lof_oe"] = gc.get("oe")
                    rec["gnomad_lof_oe_upper"] = gc.get("oeUpper")
                elif ct == "mis":
                    rec["gnomad_mis_z"] = gc.get("score")
                    rec["gnomad_mis_oe"] = gc.get("oe")
            for tr in (t.get("tractability") or []):
                if tr.get("value"):
                    key = f"tract_{tr['modality']}_{tr['label']}".replace(" ", "_").replace("-", "_").lower()
                    if not is_forbidden_col(key):
                        rec[key] = 1.0
            for pr in ((t.get("prioritisation") or {}).get("items") or []):
                key = f"prio_{pr['key']}"
                if not is_forbidden_col(key):
                    rec[key] = pr.get("value")
            out.append(rec)
    return pd.DataFrame(out)


def load_or_complete_metadata(target_universe: List[str]) -> pd.DataFrame:
    """Return unbiased non-clinical target metadata covering all union Open Targets + DPG genes."""
    full_path = OT_DIR / "targets_metadata_full.parquet"
    if full_path.exists():
        tm = pd.read_parquet(full_path)
        tm = drop_forbidden_cols(tm).drop_duplicates("ensembl_id")
        print(f"[OT Meta] Loaded cached {full_path.name}: {tm.shape}")
        return tm

    base_tm = pd.read_parquet(OT_DIR / "targets_metadata.parquet")
    base_tm = drop_forbidden_cols(base_tm).drop_duplicates("ensembl_id")
    existing = set(base_tm["ensembl_id"])
    missing = sorted(set(target_universe) - existing)
    if missing:
        extra = fetch_missing_ot_metadata(missing)
        if not extra.empty:
            tm = pd.concat([base_tm, drop_forbidden_cols(extra)], ignore_index=True)
            tm = tm.drop_duplicates("ensembl_id", keep="first")
        else:
            tm = base_tm
    else:
        tm = base_tm
    tm = drop_forbidden_cols(tm)
    tm.to_parquet(full_path, index=False)
    print(f"[OT Meta] Saved complete unbiased metadata {full_path.name}: {tm.shape}")
    return tm


def load_chromosomes() -> Dict[str, str]:
    """Load chromosome mapping from DANDELIONdev2 gene_position_hg38.rda (metadata only, for locus CV)."""
    chrom_map: Dict[str, str] = {}
    rda_path = WS / "code" / "DANDELIONdev2" / "data" / "gene_position_hg38.rda"
    if rda_path.exists():
        try:
            import rdata
            parsed = rdata.parser.parse_file(str(rda_path))
            converted = rdata.conversion.convert(parsed)
            df = list(converted.values())[0]
            cols = [c.lower() for c in df.columns]
            df.columns = cols
            id_col = next((c for c in cols if "ensembl" in c or "gene_id" in c or c == "id"), cols[0])
            chr_col = next((c for c in cols if "chr" in c), cols[1])
            for gid, ch in zip(df[id_col].astype(str), df[chr_col].astype(str)):
                gid_clean = gid.split(".")[0]
                chrom_map[gid_clean] = ch.replace("chr", "")
        except Exception as e:
            print(f"[Chrom] Warning loading hg38 rda: {e}")
    return chrom_map


def parse_geo_series_matrix_meta(path: Path) -> Tuple[List[str], Dict[str, List[str]]]:
    """Extract sample accessions and metadata rows from a GEO series_matrix.txt.gz."""
    meta: Dict[str, List[str]] = defaultdict(list)
    accessions: List[str] = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                accessions = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta["title"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                meta["source"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                if vals and ":" in vals[0]:
                    k = vals[0].split(":")[0].strip().lower()
                    meta[f"char_{k}"] = vals
                else:
                    meta[f"char_{len(meta)}"] = vals
            elif line.startswith("!series_matrix_table_begin"):
                break
    return accessions, meta


def compute_welch_de(expr: np.ndarray, idx_case: np.ndarray, idx_ctrl: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized log2FC, Welch t-statistic, and -log10(p) across genes (rows)."""
    x1 = expr[:, idx_case]
    x0 = expr[:, idx_ctrl]
    m1 = np.nanmean(x1, axis=1)
    m0 = np.nanmean(x0, axis=1)
    lfc = m1 - m0
    v1 = np.nanvar(x1, axis=1, ddof=1)
    v0 = np.nanvar(x0, axis=1, ddof=1)
    n1 = np.sum(np.isfinite(x1), axis=1).astype(float)
    n0 = np.sum(np.isfinite(x0), axis=1).astype(float)
    se = np.sqrt(np.maximum(v1 / np.maximum(n1, 1.0) + v0 / np.maximum(n0, 1.0), 1e-12))
    tstat = np.where((n1 >= 2) & (n0 >= 2), lfc / se, 0.0)
    # Welch-Satterthwaite df
    num = (v1 / np.maximum(n1, 1.0) + v0 / np.maximum(n0, 1.0)) ** 2
    den = (v1 / np.maximum(n1, 1.0)) ** 2 / np.maximum(n1 - 1.0, 1.0) + (v0 / np.maximum(n0, 1.0)) ** 2 / np.maximum(n0 - 1.0, 1.0)
    df = np.clip(np.where(den > 0, num / den, n1 + n0 - 2.0), 1.0, 500.0)
    pvals = 2.0 * stats.t.sf(np.abs(tstat), df=df)
    neglog10p = -np.log10(np.clip(pvals, 1e-300, 1.0))
    return np.nan_to_num(lfc, 0.0), np.nan_to_num(tstat, 0.0), np.nan_to_num(neglog10p, 0.0)


def log2_cpm(counts: np.ndarray) -> np.ndarray:
    """Compute log2(CPM + 1) from raw gene counts (genes x samples)."""
    lib = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
    cpm = counts / lib * 1e6
    return np.log2(cpm + 1.0)


def fetch_entrez_to_ensembl(entrez_ids: List[str]) -> Dict[str, str]:
    """Map Entrez Gene IDs (for GSE67472 GPL16311) to Ensembl IDs via MyGene.info API with local cache."""
    cache_path = GEO_DIR / "entrez_to_ensembl_cache.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    mapping: Dict[str, str] = {}
    url = "https://mygene.info/v3/gene"
    ids = [str(x) for x in sorted(set(entrez_ids)) if str(x).isdigit()]
    print(f"[GEO] Resolving {len(ids)} Entrez IDs for GSE67472 via MyGene.info...")
    for i in range(0, len(ids), 1000):
        batch = ids[i : i + 1000]
        try:
            r = requests.post(
                url,
                data={"ids": ",".join(batch), "fields": "ensembl.gene,symbol", "species": "human"},
                timeout=30,
            )
            if r.status_code != 200:
                continue
            for item in r.json():
                q = str(item.get("query", ""))
                ens = item.get("ensembl")
                if isinstance(ens, list):
                    gid = ens[0].get("gene") if ens else None
                elif isinstance(ens, dict):
                    gid = ens.get("gene")
                else:
                    gid = None
                if gid and str(gid).startswith("ENSG"):
                    mapping[q] = str(gid)
        except Exception as e:
            print(f"  MyGene batch {i} warning: {e}")
    if mapping:
        cache_path.write_text(json.dumps(mapping))
    print(f"[GEO] Resolved {len(mapping)} Entrez -> Ensembl mappings")
    return mapping


def process_geo_cohorts(sym_to_ens: Dict[str, str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Tuple[List[str], np.ndarray]]]:
    """Process real NCBI GEO Asthma and AD cohorts into Ensembl-indexed DE tables and patient z-matrices."""
    patient_z: Dict[str, Tuple[List[str], np.ndarray]] = {}

    # 1. Asthma Primary: GSE158752 (IMSA bronchial epithelial RNA-seq, N=67)
    print("[GEO] Processing GSE158752 (Asthma IMSA BEC RNA-seq)...")
    g158 = pd.read_csv(GEO_DIR / "GSE158752_IMSA_BEC_normDESeq2_Combat.txt.gz", sep="\t")
    gene_col = g158.columns[0]
    samples_158 = list(g158.columns[1:])
    idx_h = np.array([i for i, s in enumerate(samples_158) if s.endswith("_H")], dtype=int)
    idx_m = np.array([i for i, s in enumerate(samples_158) if s.endswith("_M")], dtype=int)
    idx_s = np.array([i for i, s in enumerate(samples_158) if s.endswith("_S")], dtype=int)
    idx_all_a = np.concatenate([idx_m, idx_s])
    mat_158 = g158.iloc[:, 1:].to_numpy(dtype=float)

    lfc_sh, t_sh, nlp_sh = compute_welch_de(mat_158, idx_s, idx_h)
    lfc_ah, t_ah, nlp_ah = compute_welch_de(mat_158, idx_all_a, idx_h)
    lfc_sm, _, _ = compute_welch_de(mat_158, idx_s, idx_m)
    mean_a = np.nanmean(mat_158[:, idx_all_a], axis=1)
    sd_a = np.nanstd(mat_158[:, idx_all_a], axis=1)

    ens_158 = [sym_to_ens.get(str(s), sym_to_ens.get(str(s).upper())) for s in g158[gene_col]]
    df_158 = pd.DataFrame({
        "ensembl_id": ens_158,
        "geo_lfc_primary": lfc_sh,
        "geo_tstat_primary": t_sh,
        "geo_neglog10p_primary": nlp_sh,
        "geo_lfc_all": lfc_ah,
        "geo_tstat_all": t_ah,
        "geo_severity_lfc": lfc_sm,
        "geo_mean_expr_disease": mean_a,
        "geo_sd_expr_disease": sd_a,
    }).dropna(subset=["ensembl_id"])
    # Keep row with max |tstat| per ensembl_id
    df_158["abs_t"] = df_158["geo_tstat_primary"].abs()
    df_158 = df_158.sort_values("abs_t", ascending=False).drop_duplicates("ensembl_id").drop(columns=["abs_t"])

    # Patient-level z-matrix for GSE158752 asthma samples vs healthy controls
    h_mean = np.nanmean(mat_158[:, idx_h], axis=1, keepdims=True)
    h_sd = np.maximum(np.nanstd(mat_158[:, idx_h], axis=1, ddof=1, keepdims=True), 0.15)
    z_158 = np.clip((mat_158[:, idx_all_a] - h_mean) / h_sd, -10.0, 10.0)
    z_df_158 = pd.DataFrame(z_158, index=ens_158)
    z_df_158 = z_df_158[z_df_158.index.notna()]
    z_df_158 = z_df_158[~z_df_158.index.duplicated(keep="first")]
    patient_z["asthma"] = (list(z_df_158.index), z_df_158.to_numpy(dtype=np.float32))
    print(f"  GSE158752 mapped: {len(df_158)} genes (H={len(idx_h)}, M={len(idx_m)}, S={len(idx_s)})")

    # 2. Asthma Secondary: GSE67472 (UCSF airway epithelium microarray, N=105, GPL16311 BrainArray Entrez)
    print("[GEO] Processing GSE67472 (Asthma UCSF airway epithelium)...")
    acc_67, meta_67 = parse_geo_series_matrix_meta(GEO_DIR / "GSE67472_series_matrix.txt.gz")
    src_67 = meta_67.get("source", [])
    idx_67_a = np.array([i for i, s in enumerate(src_67) if "asthma" in s.lower()], dtype=int)
    idx_67_th2h = np.array([i for i, s in enumerate(src_67) if "th2 high" in s.lower()], dtype=int)
    idx_67_h = np.array([i for i, s in enumerate(src_67) if "healthy" in s.lower()], dtype=int)
    # Read matrix table
    rows_67 = []
    probes_67 = []
    with gzip.open(GEO_DIR / "GSE67472_series_matrix.txt.gz", "rt", errors="ignore") as f:
        in_tbl = False
        header_seen = False
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_tbl:
                if not header_seen:
                    header_seen = True
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) > 1:
                    probes_67.append(parts[0].strip('"').replace("_at", ""))
                    rows_67.append([float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]])
    mat_67 = np.asarray(rows_67, dtype=float)
    entrez_map = fetch_entrez_to_ensembl(probes_67)
    lfc_67, t_67, _ = compute_welch_de(mat_67, idx_67_a, idx_67_h)
    lfc_67_th2, t_67_th2, _ = compute_welch_de(mat_67, idx_67_th2h, idx_67_h) if len(idx_67_th2h) >= 3 else (lfc_67, t_67, np.zeros_like(lfc_67))
    ens_67 = [entrez_map.get(p) for p in probes_67]
    df_67 = pd.DataFrame({
        "ensembl_id": ens_67,
        "geo_lfc_secondary": lfc_67_th2,
        "geo_tstat_secondary": t_67_th2,
        "geo_lfc_secondary_all": lfc_67,
    }).dropna(subset=["ensembl_id"])
    df_67["abs_t"] = df_67["geo_tstat_secondary"].abs()
    df_67 = df_67.sort_values("abs_t", ascending=False).drop_duplicates("ensembl_id").drop(columns=["abs_t"])
    print(f"  GSE67472 mapped: {len(df_67)} genes (Asthma={len(idx_67_a)}, Th2high={len(idx_67_th2h)}, Healthy={len(idx_67_h)})")

    geo_asthma = df_158.merge(df_67, on="ensembl_id", how="outer")

    # 3. AD Primary: GSE121212 (Tsoi skin RNA-seq, N=147)
    print("[GEO] Processing GSE121212 (AD Tsoi skin RNA-seq)...")
    g121 = pd.read_csv(GEO_DIR / "GSE121212_readcount.txt.gz", sep="\t")
    cols_121 = list(g121.columns)
    # First column may be index or unnamed gene column
    if g121.index.dtype == object and not str(cols_121[0]).startswith(("AD_", "CTRL_", "PSO_")):
        genes_121 = g121.iloc[:, 0].astype(str).tolist()
        samples_121 = cols_121[1:]
        counts_121 = g121.iloc[:, 1:].to_numpy(dtype=float)
    elif g121.index.dtype == object:
        genes_121 = g121.index.astype(str).tolist()
        samples_121 = cols_121
        counts_121 = g121.to_numpy(dtype=float)
    else:
        genes_121 = g121.iloc[:, 0].astype(str).tolist()
        samples_121 = cols_121[1:]
        counts_121 = g121.iloc[:, 1:].to_numpy(dtype=float)

    lcpm_121 = log2_cpm(counts_121)
    idx_ad_les = np.array([i for i, s in enumerate(samples_121) if s.startswith("AD_") and "non-lesional" not in s.lower() and "lesion" in s.lower()], dtype=int)
    idx_ad_nl = np.array([i for i, s in enumerate(samples_121) if s.startswith("AD_") and "non-lesional" in s.lower()], dtype=int)
    idx_ctrl = np.array([i for i, s in enumerate(samples_121) if s.startswith("CTRL_")], dtype=int)

    lfc_ad_h, t_ad_h, nlp_ad_h = compute_welch_de(lcpm_121, idx_ad_les, idx_ctrl)
    lfc_ad_nl, _, _ = compute_welch_de(lcpm_121, idx_ad_les, idx_ad_nl)
    mean_ad = np.nanmean(lcpm_121[:, idx_ad_les], axis=1)
    sd_ad = np.nanstd(lcpm_121[:, idx_ad_les], axis=1)

    ens_121 = [sym_to_ens.get(str(s), sym_to_ens.get(str(s).upper())) for s in genes_121]
    df_121 = pd.DataFrame({
        "ensembl_id": ens_121,
        "geo_lfc_primary": lfc_ad_h,
        "geo_tstat_primary": t_ad_h,
        "geo_neglog10p_primary": nlp_ad_h,
        "geo_severity_lfc": lfc_ad_nl,
        "geo_mean_expr_disease": mean_ad,
        "geo_sd_expr_disease": sd_ad,
    }).dropna(subset=["ensembl_id"])
    df_121["abs_t"] = df_121["geo_tstat_primary"].abs()
    df_121 = df_121.sort_values("abs_t", ascending=False).drop_duplicates("ensembl_id").drop(columns=["abs_t"])

    # Patient z-matrix for AD lesional vs CTRL
    c_mean = np.nanmean(lcpm_121[:, idx_ctrl], axis=1, keepdims=True)
    c_sd = np.maximum(np.nanstd(lcpm_121[:, idx_ctrl], axis=1, ddof=1, keepdims=True), 0.25)
    z_121 = np.clip((lcpm_121[:, idx_ad_les] - c_mean) / c_sd, -10.0, 10.0)
    z_df_121 = pd.DataFrame(z_121, index=ens_121)
    z_df_121 = z_df_121[z_df_121.index.notna()]
    z_df_121 = z_df_121[~z_df_121.index.duplicated(keep="first")]
    patient_z["atopic_dermatitis"] = (list(z_df_121.index), z_df_121.to_numpy(dtype=np.float32))
    print(f"  GSE121212 mapped: {len(df_121)} genes (AD_les={len(idx_ad_les)}, AD_nl={len(idx_ad_nl)}, CTRL={len(idx_ctrl)})")

    # 4. AD Secondary: GSE157194 (Paired AD skin RNA-seq, N=166, direct Ensembl IDs!)
    print("[GEO] Processing GSE157194 (AD paired skin RNA-seq)...")
    g157 = pd.read_csv(GEO_DIR / "GSE157194_Raw_gene_counts_matrix.txt.gz", sep="\t")
    genes_157 = g157.iloc[:, 0].astype(str).str.split(".").str[0].tolist()
    samples_157 = list(g157.columns[1:])
    lcpm_157 = log2_cpm(g157.iloc[:, 1:].to_numpy(dtype=float))
    idx_al = np.array([i for i, s in enumerate(samples_157) if "_AL_" in s], dtype=int)
    idx_an = np.array([i for i, s in enumerate(samples_157) if "_AN_" in s], dtype=int)
    lfc_157, t_157, _ = compute_welch_de(lcpm_157, idx_al, idx_an)
    df_157 = pd.DataFrame({
        "ensembl_id": genes_157,
        "geo_lfc_secondary": lfc_157,
        "geo_tstat_secondary": t_157,
    }).drop_duplicates("ensembl_id")
    print(f"  GSE157194 mapped: {len(df_157)} genes (AL={len(idx_al)}, AN={len(idx_an)})")

    geo_ad = df_121.merge(df_157, on="ensembl_id", how="outer")

    # Add unified derived columns to both
    for df in (geo_asthma, geo_ad):
        for c in ["geo_lfc_primary", "geo_tstat_primary", "geo_neglog10p_primary", "geo_lfc_secondary", "geo_tstat_secondary", "geo_severity_lfc", "geo_mean_expr_disease", "geo_sd_expr_disease"]:
            if c not in df.columns:
                df[c] = 0.0
            df[c] = df[c].fillna(0.0)
        df["geo_abs_lfc_primary"] = df["geo_lfc_primary"].abs()
        df["geo_abs_tstat_primary"] = df["geo_tstat_primary"].abs()
        df["geo_abs_lfc_secondary"] = df["geo_lfc_secondary"].abs()
        df["geo_abs_tstat_secondary"] = df["geo_tstat_secondary"].abs()
        df["geo_concordant_up"] = ((df["geo_lfc_primary"] > 0.25) & (df["geo_lfc_secondary"] > 0.15)).astype(float)
        df["geo_concordant_down"] = ((df["geo_lfc_primary"] < -0.25) & (df["geo_lfc_secondary"] < -0.15)).astype(float)
        df["geo_signed_meta_t"] = 0.65 * df["geo_tstat_primary"] + 0.35 * df["geo_tstat_secondary"]

    return geo_asthma, geo_ad, patient_z


def yanai_tau(mat: np.ndarray) -> np.ndarray:
    """Compute Yanai tissue/cell-type specificity index tau in [0, 1] on log1p expression matrix (genes x types)."""
    x = np.log1p(np.maximum(mat, 0.0))
    mx = np.max(x, axis=1, keepdims=True)
    n = x.shape[1]
    ratio = np.where(mx > 0, x / np.maximum(mx, 1e-12), 0.0)
    tau = np.sum(1.0 - ratio, axis=1) / max(n - 1, 1)
    return np.where(mx[:, 0] > 0, tau, 0.0)


def process_hpa() -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], pd.DataFrame, pd.DataFrame]:
    """Process HPA 155 single-cell, 30 Monaco immune, 15 DICE, and 51 consensus tissue atlases."""
    print("[HPA] Processing single-cell, immune, and tissue atlases...")
    with zipfile.ZipFile(HPA_DIR / "rna_single_cell_type.tsv.zip") as z:
        sc = pd.read_csv(z.open(z.namelist()[0]), sep="\t")
    with zipfile.ZipFile(HPA_DIR / "rna_immune_cell_monaco.tsv.zip") as z:
        mon = pd.read_csv(z.open(z.namelist()[0]), sep="\t")
    with zipfile.ZipFile(HPA_DIR / "rna_tissue_consensus.tsv.zip") as z:
        tis = pd.read_csv(z.open(z.namelist()[0]), sep="\t")

    hpa_sym_to_ens = dict(zip(sc["Gene name"].astype(str), sc["Gene"].astype(str)))

    sc_piv = sc.pivot_table(index="Gene", columns="Cell type", values="nCPM", aggfunc="mean").fillna(0.0)
    mon_piv = mon.pivot_table(index="Gene", columns="Immune cell", values="nTPM", aggfunc="mean").fillna(0.0)
    tis_piv = tis.pivot_table(index="Gene", columns="Tissue", values="nTPM", aggfunc="mean").fillna(0.0)

    all_genes = sorted(set(sc_piv.index) | set(mon_piv.index) | set(tis_piv.index))
    sc_piv = sc_piv.reindex(all_genes).fillna(0.0)
    mon_piv = mon_piv.reindex(all_genes).fillna(0.0)
    tis_piv = tis_piv.reindex(all_genes).fillna(0.0)

    sc_log = np.log1p(sc_piv.to_numpy(dtype=float))
    mon_log = np.log1p(mon_piv.to_numpy(dtype=float))
    tis_log = np.log1p(tis_piv.to_numpy(dtype=float))

    sc_cols = list(sc_piv.columns)
    mon_cols = list(mon_piv.columns)
    tis_cols = list(tis_piv.columns)

    def grp_stats(mat: np.ndarray, cols: List[str], names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        idx = [cols.index(n) for n in names if n in cols]
        if not idx:
            return np.zeros(mat.shape[0]), np.zeros(mat.shape[0])
        sub = mat[:, idx]
        return sub.mean(axis=1), sub.max(axis=1)

    airway_epi = [
        "alveolar cells type 1", "alveolar cells type 2", "respiratory basal cells",
        "respiratory ciliated cells", "respiratory deuterosomal cells", "respiratory ionocytes",
        "respiratory secretory cells", "submucosal glandular cells", "transitional alveolar cells",
        "tuft cells", "goblet cells",
    ]
    skin_epi = ["basal keratinocytes", "suprabasal keratinocytes", "melanocytes"]
    type2_sc = ["mast cells", "basophils", "innate lymphoid cells"]
    type2_mon = ["Memory CD4 T-cell Th2", "basophil"]
    innate_sc = ["macrophages", "monocytes", "neutrophils", "cdcs", "pdcs"]
    innate_mon = ["classical monocyte", "intermediate monocyte", "non-classical monocyte", "myeloid DC", "plasmacytoid DC", "neutrophil"]
    adaptive_sc = ["t-cells", "b-cells", "nk-cells", "plasma cells"]
    adaptive_mon = ["Memory CD4 T-cell Th1", "Memory CD4 T-cell Th17", "Memory CD4 T-cell Th1/Th17", "Memory CD4 T-cell TFH", "T-reg", "Central memory CD8 T-cell", "Effector memory CD8 T-cell", "NK-cell"]
    stromal_sc = ["smooth muscle cells", "vascular smooth muscle cells", "fibroblasts", "vascular endothelial cells", "lymphatic endothelial cells", "pericytes"]
    lymph_tis = ["spleen", "lymph node", "bone marrow", "tonsil", "thymus"]

    air_mean, air_max = grp_stats(sc_log, sc_cols, airway_epi)
    skin_mean, skin_max = grp_stats(sc_log, sc_cols, skin_epi)
    t2_sc_m, t2_sc_x = grp_stats(sc_log, sc_cols, type2_sc)
    t2_mn_m, t2_mn_x = grp_stats(mon_log, mon_cols, type2_mon)
    t2_mean = 0.5 * (t2_sc_m + t2_mn_m)
    t2_max = np.maximum(t2_sc_x, t2_mn_x)

    inn_sc_m, inn_sc_x = grp_stats(sc_log, sc_cols, innate_sc)
    inn_mn_m, inn_mn_x = grp_stats(mon_log, mon_cols, innate_mon)
    inn_mean = 0.5 * (inn_sc_m + inn_mn_m)
    inn_max = np.maximum(inn_sc_x, inn_mn_x)

    adp_sc_m, adp_sc_x = grp_stats(sc_log, sc_cols, adaptive_sc)
    adp_mn_m, adp_mn_x = grp_stats(mon_log, mon_cols, adaptive_mon)
    adp_mean = 0.5 * (adp_sc_m + adp_mn_m)
    adp_max = np.maximum(adp_sc_x, adp_mn_x)

    str_mean, str_max = grp_stats(sc_log, sc_cols, stromal_sc)
    lym_tis_m, _ = grp_stats(tis_log, tis_cols, lymph_tis)
    lung_tis, _ = grp_stats(tis_log, tis_cols, ["lung"])
    skin_tis, _ = grp_stats(tis_log, tis_cols, ["skin"])
    sm_tis, _ = grp_stats(tis_log, tis_cols, ["smooth muscle"])

    tau_sc = yanai_tau(sc_piv.to_numpy(dtype=float))
    tau_mon = yanai_tau(mon_piv.to_numpy(dtype=float))
    tau_tis = yanai_tau(tis_piv.to_numpy(dtype=float))
    glob_mean = sc_log.mean(axis=1)
    glob_max = sc_log.max(axis=1)

    imm_max = np.maximum.reduce([t2_max, inn_max, adp_max])

    hpa_by_dis: Dict[str, pd.DataFrame] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        epi_m, epi_x = (air_mean, air_max) if dis == "asthma" else (skin_mean, skin_max)
        tgt_tis = lung_tis if dis == "asthma" else skin_tis
        oth_epi = skin_mean if dis == "asthma" else air_mean
        allergic_mean = 0.25 * (epi_m + t2_mean + inn_mean + adp_mean)
        df = pd.DataFrame({
            "ensembl_id": all_genes,
            "hpa_target_epithelium_mean": epi_m,
            "hpa_target_epithelium_max": epi_x,
            "hpa_other_epithelium_mean": oth_epi,
            "hpa_target_tissue": tgt_tis,
            "hpa_smooth_muscle_tissue": sm_tis,
            "hpa_target_stromal_mean": str_mean,
            "hpa_target_stromal_max": str_max,
            "hpa_type2_immune_mean": t2_mean,
            "hpa_type2_immune_max": t2_max,
            "hpa_innate_myeloid_mean": inn_mean,
            "hpa_innate_myeloid_max": inn_max,
            "hpa_adaptive_lymphoid_mean": adp_mean,
            "hpa_adaptive_lymphoid_max": adp_max,
            "hpa_lymphoid_tissue_mean": lym_tis_m,
            "hpa_immune_max": imm_max,
            "hpa_epi_vs_immune_diff": epi_m - np.maximum(t2_mean, np.maximum(inn_mean, adp_mean)),
            "hpa_allergic_enrichment_ratio": (allergic_mean + 0.05) / (glob_mean + 0.05),
            "hpa_tissue_tau": tau_tis,
            "hpa_celltype_tau": tau_sc,
            "hpa_immune_tau": tau_mon,
            "hpa_global_mean_expr": glob_mean,
            "hpa_global_max_expr": glob_max,
        })
        hpa_by_dis[dis] = df

    # Compartment matrix for pair complementarity (airway_epi, skin_epi, type2, innate, adaptive, stromal)
    comp_df = pd.DataFrame({
        "airway_epi": air_mean,
        "skin_epi": skin_mean,
        "type2_imm": t2_mean,
        "innate_imm": inn_mean,
        "adaptive_imm": adp_mean,
        "stromal_sm": str_mean,
    }, index=all_genes)
    mon_log_df = pd.DataFrame(mon_log, index=all_genes, columns=mon_cols)
    print(f"  HPA processed: {len(all_genes)} genes across 155 sc + 30 Monaco + 51 tissues")
    return hpa_by_dis, hpa_sym_to_ens, comp_df, mon_log_df


def run_rwr(adj_norm: sparse.csr_matrix, seed_vec: np.ndarray, alpha: float = 0.5, n_iter: int = 35) -> np.ndarray:
    """Deterministic Random Walk with Restart (Personalized PageRank) on symmetric normalized adjacency."""
    s_sum = seed_vec.sum()
    if s_sum <= 0:
        return np.zeros_like(seed_vec)
    p0 = seed_vec / s_sum
    p = p0.copy()
    for _ in range(n_iter):
        p = (1.0 - alpha) * adj_norm.dot(p) + alpha * p0
    return p


def process_string_and_reactome(
    all_genes: List[str],
    sym_to_ens: Dict[str, str],
    non_clin_gen_scores: Dict[str, Dict[str, float]],
    geo_abs_t: Dict[str, Dict[str, float]],
    lit_scores: Dict[str, Dict[str, float]],
    dpg_non_ctrl_seeds: Dict[str, float],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, object]]:
    """Build STRING v12.0 physical PPI & Reactome features, RWR diffusion, Guney z-proximity, and SVD embeddings."""
    print("[Network] Loading STRING v12.0 physical PPI and Reactome pathways...")
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes = len(all_genes)

    info = pd.read_csv(
        STRING_DIR / "9606.protein.info.v12.0.txt.gz",
        sep="\t",
        usecols=["#string_protein_id", "preferred_name"],
    )
    prot_to_ens: Dict[str, str] = {}
    for p, s in zip(info["#string_protein_id"], info["preferred_name"]):
        s_str = str(s)
        e = sym_to_ens.get(s_str) or sym_to_ens.get(s_str.upper())
        if e and e in gene_to_idx:
            prot_to_ens[str(p)] = e

    links = pd.read_csv(STRING_DIR / "9606.protein.physical.links.v12.0.txt.gz", sep=" ")
    links400 = links[links["combined_score"] >= 400]

    rows, cols, vals = [], [], []
    deg400 = np.zeros(n_genes, dtype=float)
    deg700 = np.zeros(n_genes, dtype=float)
    G400 = nx.Graph()
    top_neighbors: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

    for p1, p2, sc in zip(links400["protein1"], links400["protein2"], links400["combined_score"]):
        e1 = prot_to_ens.get(str(p1))
        e2 = prot_to_ens.get(str(p2))
        if e1 and e2 and e1 != e2:
            i1 = gene_to_idx[e1]
            i2 = gene_to_idx[e2]
            w = float(sc) / 1000.0
            rows.append(i1)
            cols.append(i2)
            vals.append(w)
            G400.add_edge(i1, i2, weight=w)
            top_neighbors[i1].append((i2, w))
            if sc >= 700:
                deg700[i1] += 1.0

    # Build sparse symmetric adjacency
    adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n_genes, n_genes)).tocsr()
    adj = adj.maximum(adj.T)
    deg400 = np.asarray((adj > 0).sum(axis=1)).ravel().astype(float)
    wdeg = np.asarray(adj.sum(axis=1)).ravel().astype(float)
    inv_sqrt = np.where(wdeg > 0, 1.0 / np.sqrt(np.maximum(wdeg, 1e-12)), 0.0)
    D_inv = sparse.diags(inv_sqrt)
    adj_norm = (D_inv @ adj @ D_inv).tocsr()

    # Global clustering & PageRank
    clust_dict = nx.clustering(G400)
    clust = np.array([clust_dict.get(i, 0.0) for i in range(n_genes)], dtype=float)
    pr_vec = run_rwr(adj_norm, np.ones(n_genes, dtype=float), alpha=0.15, n_iter=35)

    # TruncatedSVD 48-dim on STRING normalized adjacency
    print("[Network] Computing 48-dim STRING TruncatedSVD embeddings...")
    svd_ppi = TruncatedSVD(n_components=48, random_state=SEED)
    ppi_emb = svd_ppi.fit_transform(adj_norm).astype(np.float32)

    # DPG RWR (strictly excluding SLC27A3, SCD, CHRM3!)
    dpg_seed_vec = np.zeros(n_genes, dtype=float)
    for g, w in dpg_non_ctrl_seeds.items():
        if g in gene_to_idx:
            dpg_seed_vec[gene_to_idx[g]] = w
    rwr_dpg = run_rwr(adj_norm, dpg_seed_vec, alpha=0.5)

    # Reactome pathways
    print("[Reactome] Building pathway enrichment, TF-IDF SVD, and biological flags...")
    react = pd.read_csv(REACTOME_DIR / "Homo_sapiens_Ensembl2Reactome.tsv.gz", sep="\t")
    react = react[react["ensembl_gene_id"].isin(gene_to_idx)].drop_duplicates(["ensembl_gene_id", "reactome_id"])
    pw_sizes = react.groupby("reactome_id")["ensembl_gene_id"].nunique().to_dict()
    pw_names = react.drop_duplicates("reactome_id").set_index("reactome_id")["pathway_name"].to_dict()

    pw_list = sorted(pw_sizes.keys())
    pw_to_idx = {p: i for i, p in enumerate(pw_list)}
    r_rows = [gene_to_idx[g] for g in react["ensembl_gene_id"]]
    r_cols = [pw_to_idx[p] for p in react["reactome_id"]]
    # TF-IDF weights: inverse log pathway size so specific pathways have higher weight
    idf = np.array([np.log((n_genes + 1.0) / (pw_sizes[p] + 1.0)) for p in pw_list], dtype=float)
    r_vals = [idf[c] for c in r_cols]
    pw_mat = sparse.coo_matrix((r_vals, (r_rows, r_cols)), shape=(n_genes, len(pw_list))).tocsr()
    pw_bin = (pw_mat > 0).astype(float).tocsr()

    # 32-dim Reactome TF-IDF SVD embeddings
    svd_pw = TruncatedSVD(n_components=32, random_state=SEED)
    pw_emb = svd_pw.fit_transform(pw_mat).astype(np.float32)

    n_pw = np.asarray(pw_bin.sum(axis=1)).ravel()
    gene_to_pws: Dict[str, List[str]] = react.groupby("ensembl_gene_id")["reactome_id"].apply(list).to_dict()
    min_pw_sz = np.array([
        min((pw_sizes[p] for p in gene_to_pws.get(g, [])), default=n_genes)
        for g in all_genes
    ], dtype=float)

    # Curated biological Reactome pathway flags (critical for single-target AND modulation direction!)
    pw_flag_specs = {
        "pw_interleukin": lambda nm: "signaling by interleukins" in nm or "interleukin-" in nm,
        "pw_il4_il13": lambda nm: "interleukin-4 and interleukin-13" in nm,
        "pw_cytokine": lambda nm: "cytokine signaling in immune system" in nm or "cytokine" in nm,
        "pw_jak_stat": lambda nm: "jak-stat" in nm or "stat3" in nm or "stat6" in nm,
        "pw_gpcr": lambda nm: "signaling by gpcr" in nm or "gpcr downstream" in nm,
        "pw_gpcr_ligand": lambda nm: "gpcr ligand binding" in nm,
        "pw_gas": lambda nm: "g alpha (s) signalling" in nm,
        "pw_gaq": lambda nm: "g alpha (q) signalling" in nm,
        "pw_gai": lambda nm: "g alpha (i) signalling" in nm,
        "pw_nuclear_receptor": lambda nm: "nuclear receptor" in nm,
        "pw_keratinization": lambda nm: "keratinization" in nm or "keratinocytes" in nm or "cornified envelope" in nm,
        "pw_lipid_metabolism": lambda nm: "metabolism of lipids" in nm or "phospholipid" in nm,
        "pw_fatty_acid": lambda nm: "fatty acid" in nm,
        "pw_eicosanoid": lambda nm: "eicosanoid" in nm or "leukotriene" in nm or "prostaglandin" in nm,
        "pw_complement": lambda nm: "complement cascade" in nm,
        "pw_ion_channel": lambda nm: "ion channel" in nm,
        "pw_potassium_channel": lambda nm: "potassium channel" in nm,
        "pw_neutrophil_degran": lambda nm: "neutrophil degranulation" in nm,
        "pw_innate_immune": lambda nm: "innate immune system" in nm,
        "pw_adaptive_immune": lambda nm: "adaptive immune system" in nm,
        "pw_chemokine": lambda nm: "chemokine" in nm,
        "pw_tnf": lambda nm: "tnf signaling" in nm or "tnfr" in nm,
        "pw_tlr": lambda nm: "toll-like receptor" in nm,
        "pw_cell_junction": lambda nm: "cell junction" in nm or "tight junction" in nm,
        "pw_ecm": lambda nm: "extracellular matrix" in nm,
    }
    pw_flags = {}
    for fname, fn in pw_flag_specs.items():
        matched_cols = [pw_to_idx[p] for p, nm in pw_names.items() if fn(str(nm).lower())]
        if matched_cols:
            pw_flags[fname] = (np.asarray(pw_bin[:, matched_cols].sum(axis=1)).ravel() > 0).astype(float)
        else:
            pw_flags[fname] = np.zeros(n_genes, dtype=float)

    # Helper for leave-one-out pathway enrichment (using pathways of size 5..600)
    mid_pw_mask = np.array([5 <= pw_sizes[p] <= 600 for p in pw_list], dtype=bool)
    pw_mid = pw_bin[:, mid_pw_mask].tocsr()
    pw_mid_sizes = np.asarray(pw_mid.sum(axis=0)).ravel()

    def loo_pw_enrichment(score_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pw_sum = pw_mid.T.dot(score_vec)  # (n_mid_pw,)
        # For each gene i in pathway j: (pw_sum[j] - score_vec[i]) / (pw_mid_sizes[j] - 1)
        max_out = np.zeros(n_genes, dtype=float)
        mean_out = np.zeros(n_genes, dtype=float)
        indptr, indices = pw_mid.indptr, pw_mid.indices
        for i in range(n_genes):
            cols_i = indices[indptr[i] : indptr[i + 1]]
            if len(cols_i) == 0:
                continue
            vals_i = (pw_sum[cols_i] - score_vec[i]) / np.maximum(pw_mid_sizes[cols_i] - 1.0, 1.0)
            max_out[i] = float(np.max(vals_i))
            mean_out[i] = float(np.mean(vals_i))
        return max_out, mean_out

    # Guney et al. (2016) degree-binned shortest-path proximity z-score to top-100 genetic seeds
    deg_bins = np.digitize(deg400, [1, 3, 6, 12, 25, 50, 100, 250])

    def guney_proximity_z(seed_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        valid_seeds = [s for s in seed_indices if s in G400]
        if not valid_seeds:
            return np.full(n_genes, 6.0), np.zeros(n_genes)
        # Multi-source unweighted BFS (cutoff=5) for nearest seed distance
        from collections import deque
        d_min: Dict[int, int] = {s: 0 for s in valid_seeds}
        q = deque(valid_seeds)
        while q:
            u = q.popleft()
            du = d_min[u]
            if du >= 5:
                continue
            for v in G400.neighbors(u):
                if v not in d_min:
                    d_min[v] = du + 1
                    q.append(v)
        dist_nearest = np.array([float(d_min.get(i, 6.0)) for i in range(n_genes)], dtype=float)
        # Average distance across top 40 seeds
        top40 = valid_seeds[:40]
        dist_sum = np.zeros(n_genes, dtype=float)
        for s in top40:
            sp = nx.single_source_shortest_path_length(G400, s, cutoff=5)
            for i in range(n_genes):
                dist_sum[i] += float(sp.get(i, 6.0))
        dist_mean = dist_sum / max(len(top40), 1)
        # Degree-binned z-score (more negative = closer to disease module than degree-matched nodes!)
        z = np.zeros(n_genes, dtype=float)
        for b in np.unique(deg_bins):
            mask = (deg_bins == b) & (deg400 > 0)
            if mask.sum() > 5:
                mu = dist_mean[mask].mean()
                sd = max(dist_mean[mask].std(), 1e-4)
                z[mask] = (dist_mean[mask] - mu) / sd
        return dist_nearest, z

    # Disease-specific network features
    net_by_dis: Dict[str, pd.DataFrame] = {}
    disease_module_z: Dict[str, np.ndarray] = {}
    rwr_gen_store: Dict[str, np.ndarray] = {}

    for dis in ("asthma", "atopic_dermatitis"):
        other = "atopic_dermatitis" if dis == "asthma" else "asthma"
        gen_vec = np.array([non_clin_gen_scores[dis].get(g, 0.0) for g in all_genes], dtype=float)
        oth_gen_vec = np.array([non_clin_gen_scores[other].get(g, 0.0) for g in all_genes], dtype=float)
        geo_vec = np.array([geo_abs_t[dis].get(g, 0.0) for g in all_genes], dtype=float)
        lit_vec = np.array([lit_scores[dis].get(g, 0.0) for g in all_genes], dtype=float)

        rwr_gen = run_rwr(adj_norm, gen_vec, alpha=0.5)
        rwr_oth = run_rwr(adj_norm, oth_gen_vec, alpha=0.5)
        # Top 300 GEO seeds
        top_geo_idx = np.argsort(geo_vec)[-300:]
        geo_seed = np.zeros(n_genes, dtype=float)
        geo_seed[top_geo_idx] = geo_vec[top_geo_idx]
        rwr_geo = run_rwr(adj_norm, geo_seed, alpha=0.5)
        rwr_lit = run_rwr(adj_norm, lit_vec, alpha=0.5)

        rwr_gen_store[dis] = rwr_gen

        # 1-hop weighted neighbor averages (strictly excluding self, since diag(adj)==0)
        wdeg_safe = np.maximum(wdeg, 1e-12)
        nbr_gen_mean = adj.dot(gen_vec) / wdeg_safe
        nbr_geo_mean = adj.dot(geo_vec) / wdeg_safe
        nbr_lit_mean = adj.dot(lit_vec) / wdeg_safe
        # 1-hop max neighbor genetic score
        nbr_gen_max = np.zeros(n_genes, dtype=float)
        nbr_lit_max = np.zeros(n_genes, dtype=float)
        indptr, indices = adj.indptr, adj.indices
        for i in range(n_genes):
            nb = indices[indptr[i] : indptr[i + 1]]
            if len(nb) > 0:
                nbr_gen_max[i] = float(np.max(gen_vec[nb]))
                nbr_lit_max[i] = float(np.max(lit_vec[nb]))

        # Guney proximity to top-100 non-clinical genetic seeds
        top_gen_seeds = [int(i) for i in np.argsort(gen_vec)[::-1][:100] if gen_vec[i] > 0]
        d_near, guney_z = guney_proximity_z(top_gen_seeds)
        disease_module_z[dis] = guney_z.astype(np.float32)

        # Leave-one-out Reactome enrichment
        pw_gen_max, pw_gen_mean = loo_pw_enrichment(gen_vec)
        pw_geo_max, _ = loo_pw_enrichment(geo_vec)
        pw_lit_max, _ = loo_pw_enrichment(lit_vec)
        pw_oth_max, _ = loo_pw_enrichment(oth_gen_vec)

        d_dict = {
            "ensembl_id": all_genes,
            "ppi_deg400_log": np.log1p(deg400),
            "ppi_deg700_log": np.log1p(deg700),
            "ppi_wdeg_log": np.log1p(wdeg),
            "ppi_clustering": clust,
            "ppi_pagerank_log": np.log1p(pr_vec * 1e4),
            "rwr_genetic_log": np.log1p(rwr_gen * 1e4),
            "rwr_other_genetic_log": np.log1p(rwr_oth * 1e4),
            "rwr_geo_log": np.log1p(rwr_geo * 1e4),
            "rwr_lit_log": np.log1p(rwr_lit * 1e4),
            "rwr_dpg_log": np.log1p(rwr_dpg * 1e4),
            "nbr_gen_mean": nbr_gen_mean,
            "nbr_gen_max": nbr_gen_max,
            "nbr_geo_mean": nbr_geo_mean,
            "nbr_lit_mean": nbr_lit_mean,
            "nbr_lit_max": nbr_lit_max,
            "guney_dist_nearest": d_near,
            "guney_prox_z": guney_z,
            "reactome_n_pathways_log": np.log1p(n_pw),
            "reactome_min_pw_size_log": np.log1p(min_pw_sz),
            "pw_loo_genetic_max": pw_gen_max,
            "pw_loo_genetic_mean": pw_gen_mean,
            "pw_loo_geo_max": pw_geo_max,
            "pw_loo_lit_max": pw_lit_max,
            "pw_loo_other_genetic_max": pw_oth_max,
        }
        d_dict.update(pw_flags)
        net_by_dis[dis] = pd.DataFrame(d_dict)

    # Prepare compact top-25 physical neighbor list + Reactome specific/broad pathway sets for pair scoring
    # Store sparse CSR arrays for STRING adj and Reactome pw_bin + pathway sizes
    pair_cache = {
        "genes": np.array(all_genes, dtype=object),
        "ppi_emb": ppi_emb,
        "pw_emb": pw_emb,
        "adj_data": adj.data.astype(np.float32),
        "adj_indices": adj.indices.astype(np.int32),
        "adj_indptr": adj.indptr.astype(np.int32),
        "pw_data": pw_mat.data.astype(np.float32),
        "pw_indices": pw_mat.indices.astype(np.int32),
        "pw_indptr": pw_mat.indptr.astype(np.int32),
        "pw_sizes": np.array([pw_sizes[p] for p in pw_list], dtype=np.int32),
        "guney_z_asthma": disease_module_z["asthma"],
        "guney_z_atopic_dermatitis": disease_module_z["atopic_dermatitis"],
        "rwr_gen_asthma": rwr_gen_store["asthma"].astype(np.float32),
        "rwr_gen_atopic_dermatitis": rwr_gen_store["atopic_dermatitis"].astype(np.float32),
    }

    # Build top specific Reactome pathway names per gene for dossiers & LLM prompts
    top_pw_names: Dict[str, str] = {}
    for g, pws in gene_to_pws.items():
        pws_sorted = sorted(pws, key=lambda p: pw_sizes.get(p, 99999))[:4]
        top_pw_names[g] = "; ".join(str(pw_names.get(p, "")) for p in pws_sorted)
    pair_cache["top_pw_names"] = top_pw_names
    print(f"  Network & Reactome features built for {n_genes} genes (PPI edges={adj.nnz//2}, pathways={len(pw_list)})")
    return net_by_dis, pair_cache


def extract_evidences_features(dis: str) -> pd.DataFrame:
    """Aggregate fine-grained Open Targets non-clinical genetic/functional evidences."""
    ev = pd.read_parquet(OT_DIR / f"{dis}_genetic_functional_evidences.parquet")
    # Ensure zero clinical datasources
    ev = ev[~ev["datasource_id"].isin(["chembl", "clinical_precedence", "europepmc"])].copy()
    # Compute -log10(p) from p_mantissa * 10^p_exponent
    pm = ev["p_mantissa"].fillna(1.0).clip(lower=1e-12)
    pe = ev["p_exponent"].fillna(0.0)
    ev["neglog10p"] = np.where(ev["p_exponent"].notna(), np.clip(-(np.log10(pm) + pe), 0.0, 300.0), 0.0)
    ev["log_n"] = np.log1p(ev["study_sample_size"].fillna(0.0).clip(lower=0.0))

    rows = []
    for gid, grp in ev.groupby("ensembl_id"):
        gwas = grp[grp["datasource_id"] == "gwas_credible_sets"]
        impc = grp[grp["datasource_id"] == "impc"]
        expr = grp[grp["datasource_id"] == "expression_atlas"]
        burd = grp[grp["datasource_id"] == "gene_burden"]
        eva = grp[grp["datasource_id"] == "eva"]

        lof_risk = int(((grp["direction_on_target"] == "LoF") & (grp["direction_on_trait"] == "risk")).sum())
        lof_prot = int(((grp["direction_on_target"] == "LoF") & (grp["direction_on_trait"] == "protect")).sum())
        # Positive = LoF protective -> INHIBIT; negative = LoF risk -> ACTIVATE
        lof_net = float(lof_prot - lof_risk) / float(lof_prot + lof_risk + 1)

        rows.append({
            "ensembl_id": str(gid),
            "ev_gwas_count": float(len(gwas)),
            "ev_gwas_max_score": float(gwas["score"].max()) if len(gwas) else 0.0,
            "ev_gwas_mean_score": float(gwas["score"].mean()) if len(gwas) else 0.0,
            "ev_gwas_sum_score": float(gwas["score"].sum()) if len(gwas) else 0.0,
            "ev_gwas_max_neglog10p": float(gwas["neglog10p"].max()) if len(gwas) else 0.0,
            "ev_gwas_max_log_n": float(gwas["log_n"].max()) if len(gwas) else 0.0,
            "ev_impc_count": float(len(impc)),
            "ev_impc_max_score": float(impc["score"].max()) if len(impc) else 0.0,
            "ev_expr_count": float(len(expr)),
            "ev_expr_max_score": float(expr["score"].max()) if len(expr) else 0.0,
            "ev_burden_count": float(len(burd)),
            "ev_burden_max_score": float(burd["score"].max()) if len(burd) else 0.0,
            "ev_eva_count": float(len(eva)),
            "ev_lof_risk_count": float(lof_risk),
            "ev_lof_protect_count": float(lof_prot),
            "ev_lof_net_dir": lof_net,
            "ev_has_lof_risk": float(lof_risk > 0),
            "ev_has_lof_protect": float(lof_prot > 0),
        })
    return pd.DataFrame(rows)


def parse_intrinsic_metadata(tm: pd.DataFrame, all_genes: List[str]) -> pd.DataFrame:
    """Build strictly non-clinical, non-ChEMBL intrinsic protein & tractability feature matrix."""
    tm = drop_forbidden_cols(tm).drop_duplicates("ensembl_id").set_index("ensembl_id")

    numeric_cols = [
        "gnomad_pLI", "gnomad_lof_oe", "gnomad_lof_oe_upper", "gnomad_mis_z", "gnomad_mis_oe",
        "prio_geneticConstraint", "prio_isInMembrane", "prio_isSecreted", "prio_hasPocket",
        "prio_mouseKOScore", "prio_mouseOrthologMaxIdentityPercentage", "prio_paralogMaxIdentityPercentage",
        "prio_tissueSpecificity", "prio_tissueDistribution", "prio_celltypeSpecificity",
        "prio_celltypeDistribution", "prio_geneEssentiality", "prio_isCancerDriverGene",
    ]
    binary_tract_cols = [
        "tract_sm_druggable_family", "tract_sm_high_quality_pocket", "tract_sm_med_quality_pocket",
        "tract_ab_uniprot_sigp_or_tmhmm", "tract_ab_go_cc_high_conf", "tract_ab_go_cc_med_conf",
        "tract_ab_uniprot_loc_high_conf", "tract_ab_uniprot_loc_med_conf", "tract_ab_human_protein_atlas_loc",
        "tract_pr_database_ubiquitination", "tract_pr_half_life_data", "tract_pr_uniprot_ubiquitination",
        "tract_pr_literature",
    ]
    # Double-check none are forbidden
    for c in numeric_cols + binary_tract_cols:
        assert not is_forbidden_col(c), f"Forbidden column leaked: {c}"

    # Compute medians over existing metadata so missing genes are imputed neutrally (no coverage artifact!)
    medians = {}
    for c in numeric_cols:
        if c in tm.columns:
            ser = pd.to_numeric(tm[c], errors="coerce")
            med = float(ser.dropna().median()) if ser.notna().any() else 0.0
        else:
            med = 0.0
        medians[c] = med

    sub = tm.reindex(all_genes)
    out = pd.DataFrame({"ensembl_id": all_genes})
    for c in numeric_cols:
        if c in sub.columns:
            out[c] = pd.to_numeric(sub[c], errors="coerce").fillna(medians[c]).to_numpy(dtype=float)
        else:
            out[c] = medians[c]
    for c in binary_tract_cols:
        if c in sub.columns:
            out[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        else:
            out[c] = 0.0

    # Composite intrinsic (non-ChEMBL) tractability scores
    out["intrinsic_sm_score"] = (
        0.4 * out["tract_sm_druggable_family"]
        + 0.35 * out["tract_sm_high_quality_pocket"]
        + 0.15 * out["tract_sm_med_quality_pocket"]
        + 0.10 * (out["prio_hasPocket"] > 0).astype(float)
    )
    out["intrinsic_ab_score"] = (
        0.30 * out["tract_ab_uniprot_sigp_or_tmhmm"]
        + 0.25 * out["tract_ab_uniprot_loc_high_conf"]
        + 0.20 * out["tract_ab_go_cc_high_conf"]
        + 0.15 * out["tract_ab_human_protein_atlas_loc"]
        + 0.10 * (out["prio_isSecreted"] > 0).astype(float)
    )
    out["intrinsic_any_tract_score"] = np.maximum(out["intrinsic_sm_score"], out["intrinsic_ab_score"])

    # Fine-grained target classes
    tc_series = sub["target_classes"].fillna("").astype(str).str.lower() if "target_classes" in sub.columns else pd.Series([""] * len(all_genes), index=all_genes)
    tc_specs = {
        "tc_gpcr": lambda s: "g protein-coupled" in s,
        "tc_gpcr_famA": lambda s: "family a g protein-coupled" in s,
        "tc_gpcr_famB": lambda s: "family b g protein-coupled" in s,
        "tc_gpcr_famC": lambda s: "family c g protein-coupled" in s,
        "tc_kinase": lambda s: "kinase" in s,
        "tc_tyr_kinase": lambda s: "tyrosine" in s and "kinase" in s,
        "tc_st_kinase": lambda s: "serine/threonine" in s and "kinase" in s,
        "tc_nuclear_receptor": lambda s: "nuclear receptor" in s,
        "tc_ion_channel": lambda s: "ion channel" in s,
        "tc_lgic": lambda s: "ligand-gated ion channel" in s,
        "tc_vgic": lambda s: "voltage-gated ion channel" in s,
        "tc_enzyme": lambda s: "enzyme" in s,
        "tc_protease": lambda s: "protease" in s,
        "tc_hydrolase": lambda s: "hydrolase" in s or "phosphodiesterase" in s,
        "tc_oxidoreductase": lambda s: "oxidoreductase" in s,
        "tc_transferase": lambda s: "transferase" in s,
        "tc_secreted": lambda s: "secreted protein" in s,
        "tc_membrane_receptor": lambda s: "membrane receptor" in s,
        "tc_surface_antigen": lambda s: "surface antigen" in s,
        "tc_adhesion": lambda s: "adhesion" in s,
        "tc_tf": lambda s: "transcription factor" in s,
        "tc_transporter": lambda s: "transporter" in s or "electrochemical transporter" in s,
        "tc_cytokine_like": lambda s: "cytokine" in s or "interleukin" in s or "chemokine" in s,
    }
    for k, fn in tc_specs.items():
        out[k] = tc_series.map(fn).astype(float).to_numpy()

    # Subcellular locations
    loc_series = sub["subcellular_locations"].fillna("").astype(str).str.lower() if "subcellular_locations" in sub.columns else pd.Series([""] * len(all_genes), index=all_genes)
    loc_specs = {
        "loc_secreted": lambda s: "secreted" in s or "extracellular" in s,
        "loc_plasma_membrane": lambda s: "cell membrane" in s or "plasma membrane" in s,
        "loc_multipass_mem": lambda s: "multi-pass" in s,
        "loc_singlepass_mem": lambda s: "single-pass" in s,
        "loc_cytoplasm": lambda s: "cytoplasm" in s or "cytosol" in s,
        "loc_nucleus": lambda s: "nucleus" in s or "nucleoplasm" in s,
        "loc_er": lambda s: "endoplasmic reticulum" in s,
        "loc_golgi": lambda s: "golgi" in s,
        "loc_mitochondria": lambda s: "mitochondr" in s,
        "loc_lysosome_endosome": lambda s: "lysosom" in s or "endosom" in s,
    }
    for k, fn in loc_specs.items():
        out[k] = loc_series.map(fn).astype(float).to_numpy()

    return out


def main():
    t0 = time.time()
    print("=" * 80)
    print("BUILDING STRICTLY LEAK-FREE MULTI-MODAL FEATURE STORE (ASTHMA & AD)")
    print("=" * 80)

    # 1. Load staged 30 Asthma DPGs
    dpg_xl = pd.read_excel(LOCAL_DIR / "asthma_DPG_trans_datasets_summary.xlsx", sheet_name="DPGs")
    dpg_map = json.loads((OT_DIR / "dpg_symbol_to_ensembl.json").read_text())
    dpg_xl["ensembl_id"] = dpg_xl["DPG"].map(dpg_map)
    assert dpg_xl["ensembl_id"].notna().all(), "Unmapped DPGs found!"
    assert len(dpg_xl) == 30, f"Expected 30 DPGs, got {len(dpg_xl)}"

    dpg_df = pd.DataFrame({
        "ensembl_id": dpg_xl["ensembl_id"].astype(str),
        "is_dpg": 1.0,
        "dpg_in_hct116": dpg_xl["HCT116"].notna().astype(float),
        "dpg_in_cd4": dpg_xl["Primary_CD4"].notna().astype(float),
        "dpg_in_dgn": dpg_xl["DGN"].notna().astype(float),
        "dpg_in_eqtlgen": dpg_xl["eQTLGen"].notna().astype(float),
        "dpg_burden_neglog10p": -np.log10(dpg_xl["burden_pvalue"].clip(lower=1e-300)),
        "dpg_burden_log_or": np.log(dpg_xl["burden_OR"].clip(lower=1e-4)),
    })
    dpg_df["dpg_n_datasets"] = (
        dpg_df["dpg_in_hct116"] + dpg_df["dpg_in_cd4"] + dpg_df["dpg_in_dgn"] + dpg_df["dpg_in_eqtlgen"]
    )
    dpg_df["dpg_burden_abs_log_or"] = dpg_df["dpg_burden_log_or"].abs()
    dpg_df["dpg_protective_lof"] = (dpg_df["dpg_burden_log_or"] < 0).astype(float)

    # Non-control DPG seeds for network diffusion (strictly excluding SLC27A3, SCD, CHRM3!)
    dpg_non_ctrl_seeds = {
        row["ensembl_id"]: float(row["dpg_n_datasets"])
        for _, row in dpg_df.iterrows()
        if row["ensembl_id"] not in HELD_OUT_DPG_CONTROLS
    }
    assert len(dpg_non_ctrl_seeds) == 27

    # 2. Load Open Targets non-clinical association tables (strictly drop forbidden cols immediately!)
    assoc_raw = {}
    for dis in ("asthma", "atopic_dermatitis"):
        df = pd.read_parquet(OT_DIR / f"{dis}_associated_targets.parquet")
        df = drop_forbidden_cols(df).drop_duplicates("ensembl_id")
        assoc_raw[dis] = df
        print(f"[OT Assoc] {dis}: {df.shape}")

    # 3. Process HPA first so we have the full ~20,151 human protein-coding gene universe + symbol mapping
    hpa_by_dis, hpa_sym_to_ens, comp_df, mon_log_df = process_hpa()

    # Build complete union of genes across HPA + Open Targets Asthma/AD + 30 DPGs
    ot_union = sorted(
        set(assoc_raw["asthma"]["ensembl_id"])
        | set(assoc_raw["atopic_dermatitis"]["ensembl_id"])
        | set(dpg_df["ensembl_id"])
    )
    # Complete unbiased metadata for all OT union genes (eliminating coverage bias!)
    tm_full = load_or_complete_metadata(ot_union)

    all_genes = sorted(set(ot_union) | set(hpa_by_dis["asthma"]["ensembl_id"]) | set(tm_full["ensembl_id"]))
    print(f"[Universe] Total unified human gene universe: {len(all_genes)} Ensembl IDs")

    # Authoritative symbol -> Ensembl mapping (exact approved symbols first, preventing SCD->SLC22A5 bug!)
    sym_to_ens: Dict[str, str] = {}
    sym_to_ens.update(hpa_sym_to_ens)
    for dis in ("asthma", "atopic_dermatitis"):
        for gid, sym in zip(assoc_raw[dis]["ensembl_id"], assoc_raw[dis]["symbol"]):
            if pd.notna(sym):
                sym_to_ens[str(sym)] = str(gid)
    for gid, sym in zip(tm_full["ensembl_id"], tm_full["symbol"]):
        if pd.notna(sym):
            sym_to_ens[str(sym)] = str(gid)
    # Enforce exact DPG mapping (including C15orf48, FAM105A, SCD!)
    for sym, gid in dpg_map.items():
        sym_to_ens[sym] = gid
    assert sym_to_ens["SCD"] == "ENSG00000099194"

    # 4. Process GEO cohorts (real NCBI GEO RNA-seq & microarray)
    geo_asthma, geo_ad, patient_z = process_geo_cohorts(sym_to_ens)
    geo_by_dis = {"asthma": geo_asthma, "atopic_dermatitis": geo_ad}

    # 5. Extract Open Targets fine-grained non-clinical genetic/functional evidences
    ev_by_dis = {dis: extract_evidences_features(dis) for dis in ("asthma", "atopic_dermatitis")}

    # 6. Build non-clinical score dicts for STRING RWR and Reactome LOO enrichment
    non_clin_gen_scores: Dict[str, Dict[str, float]] = {}
    lit_scores: Dict[str, Dict[str, float]] = {}
    geo_abs_t: Dict[str, Dict[str, float]] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        df = assoc_raw[dis]
        gcols = [c for c in ["ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc", "ds_genomics_england"] if c in df.columns]
        gsum = df[gcols].fillna(0.0).sum(axis=1)
        non_clin_gen_scores[dis] = dict(zip(df["ensembl_id"], gsum.astype(float)))
        lit_scores[dis] = dict(zip(df["ensembl_id"], df["ds_europepmc"].fillna(0.0).astype(float)))
        gdf = geo_by_dis[dis]
        geo_abs_t[dis] = dict(zip(gdf["ensembl_id"], gdf["geo_abs_tstat_primary"].fillna(0.0).astype(float)))

    # 7. Process STRING v12.0 physical PPI & Reactome pathways
    net_by_dis, pair_cache = process_string_and_reactome(
        all_genes, sym_to_ens, non_clin_gen_scores, geo_abs_t, lit_scores, dpg_non_ctrl_seeds
    )

    # 8. Parse unbiased intrinsic metadata
    meta_feats = parse_intrinsic_metadata(tm_full, all_genes)

    # 9. Assemble disease-aligned feature tables (IDENTICAL schema for Asthma & AD!)
    assoc_cols = [
        "ds_gwas_credible_sets", "ds_gene_burden", "ds_eva", "ds_impc",
        "ds_expression_atlas", "ds_uniprot_literature", "ds_genomics_england",
        "dt_genetic_association", "dt_animal_model", "dt_rna_expression",
        "dt_genetic_literature", "ds_europepmc", "dt_literature",
    ]
    base_assoc: Dict[str, pd.DataFrame] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        df = assoc_raw[dis].set_index("ensembl_id").reindex(all_genes)
        sub = pd.DataFrame({"ensembl_id": all_genes})
        for c in assoc_cols:
            sub[c] = df[c].astype(float).fillna(0.0).to_numpy() if c in df.columns else 0.0
        base_assoc[dis] = sub

    final_tables: Dict[str, pd.DataFrame] = {}
    for dis in ("asthma", "atopic_dermatitis"):
        other = "atopic_dermatitis" if dis == "asthma" else "asthma"
        df = base_assoc[dis].copy()

        # Merge own fine-grained evidences
        df = df.merge(ev_by_dis[dis], on="ensembl_id", how="left")
        for c in ev_by_dis[dis].columns:
            if c != "ensembl_id":
                df[c] = df[c].fillna(0.0)

        # Merge cross-disease non-clinical genetics & literature (allergic pleiotropy axis)
        oth_a = base_assoc[other][["ensembl_id", "ds_gwas_credible_sets", "ds_gene_burden", "ds_impc", "ds_expression_atlas", "ds_eva", "dt_genetic_association", "ds_europepmc"]].rename(
            columns={
                "ds_gwas_credible_sets": "other_ds_gwas",
                "ds_gene_burden": "other_ds_gene_burden",
                "ds_impc": "other_ds_impc",
                "ds_expression_atlas": "other_ds_expression_atlas",
                "ds_eva": "other_ds_eva",
                "dt_genetic_association": "other_dt_genetic_association",
                "ds_europepmc": "other_ds_europepmc",
            }
        )
        df = df.merge(oth_a, on="ensembl_id", how="left")
        oth_ev = ev_by_dis[other][["ensembl_id", "ev_gwas_count", "ev_lof_net_dir"]].rename(
            columns={"ev_gwas_count": "other_ev_gwas_count", "ev_lof_net_dir": "other_ev_lof_net_dir"}
        )
        df = df.merge(oth_ev, on="ensembl_id", how="left").fillna(0.0)

        # Shared allergic genetic interactions
        df["own_genetic_sum"] = df["ds_gwas_credible_sets"] + df["ds_gene_burden"] + df["ds_impc"] + df["ds_eva"] + df["ds_genomics_england"]
        df["other_genetic_sum"] = df["other_ds_gwas"] + df["other_ds_gene_burden"] + df["other_ds_impc"] + df["other_ds_eva"]
        df["shared_genetic_min"] = np.minimum(df["own_genetic_sum"], df["other_genetic_sum"])
        df["shared_genetic_prod"] = df["own_genetic_sum"] * df["other_genetic_sum"]
        df["lit_x_genetic"] = df["ds_europepmc"] * df["own_genetic_sum"]
        df["lit_ratio_to_other"] = (df["ds_europepmc"] + 0.01) / (df["other_ds_europepmc"] + 0.01)

        # Merge staged 30 asthma DPG features (for AD, scale down gently as cross-disease trans-allergic prior via same columns)
        df = df.merge(dpg_df, on="ensembl_id", how="left")
        for c in dpg_df.columns:
            if c != "ensembl_id":
                df[c] = df[c].fillna(0.0)

        # Merge GEO own & cross-disease transcriptomics
        geo_own_cols = [
            "ensembl_id", "geo_lfc_primary", "geo_abs_lfc_primary", "geo_tstat_primary",
            "geo_abs_tstat_primary", "geo_neglog10p_primary", "geo_lfc_secondary",
            "geo_abs_lfc_secondary", "geo_tstat_secondary", "geo_abs_tstat_secondary",
            "geo_severity_lfc", "geo_concordant_up", "geo_concordant_down",
            "geo_signed_meta_t", "geo_mean_expr_disease", "geo_sd_expr_disease",
        ]
        df = df.merge(geo_by_dis[dis][geo_own_cols], on="ensembl_id", how="left")
        geo_oth = geo_by_dis[other][["ensembl_id", "geo_lfc_primary", "geo_abs_tstat_primary"]].rename(
            columns={"geo_lfc_primary": "other_geo_lfc_primary", "geo_abs_tstat_primary": "other_geo_abs_tstat"}
        )
        df = df.merge(geo_oth, on="ensembl_id", how="left").fillna(0.0)
        df["cross_geo_concordance"] = np.sign(df["geo_lfc_primary"] * df["other_geo_lfc_primary"]) * np.minimum(
            df["geo_abs_lfc_primary"], df["other_geo_lfc_primary"].abs()
        )

        # Merge HPA disease-aligned single-cell & immune features
        df = df.merge(hpa_by_dis[dis], on="ensembl_id", how="left").fillna(0.0)

        # Merge STRING v12.0 physical PPI & Reactome features
        df = df.merge(net_by_dis[dis], on="ensembl_id", how="left").fillna(0.0)

        # Merge unbiased intrinsic protein metadata
        df = df.merge(meta_feats, on="ensembl_id", how="left").fillna(0.0)

        # Cross-modality interaction terms (biologically grounded!)
        df["genetic_x_tract"] = df["own_genetic_sum"] * df["intrinsic_any_tract_score"]
        df["rwr_x_tract"] = df["rwr_genetic_log"] * df["intrinsic_any_tract_score"]
        df["geo_x_tract"] = np.log1p(df["geo_abs_tstat_primary"]) * df["intrinsic_any_tract_score"]
        df["lit_x_tract"] = df["ds_europepmc"] * df["intrinsic_any_tract_score"]
        df["allergic_expr_x_tract"] = df["hpa_allergic_enrichment_ratio"] * df["intrinsic_any_tract_score"]
        df["pw_gen_x_tract"] = df["pw_loo_genetic_max"] * df["intrinsic_any_tract_score"]

        # STRICT ANTI-LEAKAGE ASSERTION
        bad_cols = [c for c in df.columns if is_forbidden_col(c)]
        assert not bad_cols, f"FATAL: forbidden columns found in {dis}: {bad_cols}"
        # Assert finite values
        num_cols = [c for c in df.columns if c != "ensembl_id"]
        vals = df[num_cols].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals)), f"Non-finite values in {dis} feature matrix!"

        out_path = OUT_DIR / f"gene_features_{dis}.parquet"
        df.to_parquet(out_path, index=False)
        final_tables[dis] = df
        print(f"[Saved] {out_path.name}: shape={df.shape}")

    # Verify identical column order between Asthma & AD (essential for zero-shot cross-disease transfer!)
    assert list(final_tables["asthma"].columns) == list(final_tables["atopic_dermatitis"].columns), \
        "Column mismatch between asthma and atopic_dermatitis!"

    # 10. Save compact gene metadata table for dossiers & LLM prompts (no clinical/ChEMBL cols!)
    chrom_map = load_chromosomes()
    ens_to_sym: Dict[str, str] = {}
    for s, e in hpa_sym_to_ens.items():
        ens_to_sym[e] = s
    for dis in ("asthma", "atopic_dermatitis"):
        for e, s in zip(assoc_raw[dis]["ensembl_id"], assoc_raw[dis]["symbol"]):
            if pd.notna(s):
                ens_to_sym[str(e)] = str(s)
    tm_idx = tm_full.set_index("ensembl_id")
    for e, s in zip(tm_full["ensembl_id"], tm_full["symbol"]):
        if pd.notna(s):
            ens_to_sym[str(e)] = str(s)
    # Add DPG original label too
    ens_to_dpg_sym = {gid: sym for sym, gid in dpg_map.items()}
    top_pw_names = pair_cache.pop("top_pw_names")

    info_rows = []
    for g in all_genes:
        ch = chrom_map.get(g)
        if not ch and g in tm_idx.index and "chromosome" in tm_idx.columns and pd.notna(tm_idx.loc[g, "chromosome"]):
            ch = str(tm_idx.loc[g, "chromosome"])
        tc = str(tm_idx.loc[g, "target_classes"]) if g in tm_idx.index and pd.notna(tm_idx.loc[g, "target_classes"]) else ""
        loc = str(tm_idx.loc[g, "subcellular_locations"]) if g in tm_idx.index and pd.notna(tm_idx.loc[g, "subcellular_locations"]) else ""
        bt = str(tm_idx.loc[g, "biotype"]) if g in tm_idx.index and pd.notna(tm_idx.loc[g, "biotype"]) else ""
        info_rows.append({
            "ensembl_id": g,
            "symbol": ens_to_sym.get(g, g),
            "dpg_symbol": ens_to_dpg_sym.get(g, ""),
            "chromosome": ch or "UNK",
            "biotype": bt,
            "target_classes": tc,
            "subcellular_locations": loc,
            "top_reactome_pathways": top_pw_names.get(g, ""),
        })
    gene_info = pd.DataFrame(info_rows)
    gene_info.to_parquet(OUT_DIR / "gene_info.parquet", index=False)
    print(f"[Saved] gene_info.parquet: {gene_info.shape}")

    # 11. Save compact pair graph & compartment cache (strictly aligned to all_genes)
    comp_arr = comp_df.reindex(all_genes).fillna(0.0).to_numpy(dtype=np.float32)
    mon_arr = mon_log_df.reindex(all_genes).fillna(0.0).to_numpy(dtype=np.float32)
    pair_cache["hpa_comp"] = comp_arr
    pair_cache["hpa_monaco"] = mon_arr

    # Align patient z-matrices to all_genes indices (store only non-zero/present genes + index map for compactness)
    for dis in ("asthma", "atopic_dermatitis"):
        p_genes, p_mat = patient_z[dis]
        gene_to_idx = {g: i for i, g in enumerate(all_genes)}
        valid_pairs = [(gene_to_idx[g], row_i) for row_i, g in enumerate(p_genes) if g in gene_to_idx]
        g_idx = np.array([vp[0] for vp in valid_pairs], dtype=np.int32)
        sub_mat = p_mat[[vp[1] for vp in valid_pairs], :].astype(np.float16)
        pair_cache[f"geo_pz_idx_{dis}"] = g_idx
        pair_cache[f"geo_pz_mat_{dis}"] = sub_mat

    np.savez_compressed(OUT_DIR / "pair_graph_cache.npz", **pair_cache)
    npz_mb = (OUT_DIR / "pair_graph_cache.npz").stat().st_size / (1024 * 1024)
    print(f"[Saved] pair_graph_cache.npz: {npz_mb:.2f} MB")

    # 12. Save audit summary
    audit = {
        "n_genes": len(all_genes),
        "n_features": len(final_tables["asthma"].columns) - 1,
        "feature_columns": [c for c in final_tables["asthma"].columns if c != "ensembl_id"],
        "forbidden_columns_present": 0,
        "held_out_dpg_controls_excluded_from_seeds": sorted(HELD_OUT_DPG_CONTROLS),
        "dpg_coverage_asthma": int((final_tables["asthma"]["is_dpg"] > 0).sum()),
        "geo_asthma_primary_nonzero": int((final_tables["asthma"]["geo_abs_tstat_primary"] > 0).sum()),
        "geo_asthma_secondary_nonzero": int((final_tables["asthma"]["geo_abs_tstat_secondary"] > 0).sum()),
        "geo_ad_primary_nonzero": int((final_tables["atopic_dermatitis"]["geo_abs_tstat_primary"] > 0).sum()),
        "geo_ad_secondary_nonzero": int((final_tables["atopic_dermatitis"]["geo_abs_tstat_secondary"] > 0).sum()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "feature_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[Done] Feature build completed in {audit['elapsed_sec']}s | {audit['n_genes']} genes x {audit['n_features']} features.")


if __name__ == "__main__":
    main()
