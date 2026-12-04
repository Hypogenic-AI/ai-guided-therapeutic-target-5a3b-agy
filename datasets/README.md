# Research Datasets

This directory contains the staged local dataset (`datasets/local/`) and all downloaded public multi-modal genomics, interactome, single-cell, functional transcriptomics, and clinical benchmark datasets for **Asthma (`MONDO_0004979`)** and **Atopic Dermatitis / Atopic Eczema (`MONDO_0004980`)**. Large downloaded files are excluded from git via `datasets/.gitignore` while all download scripts, small samples, and `datasets/local/` remain tracked.

---

## 1. Staged Local Dataset: Asthma Disease-Proximal Genes (DPGs)

- **Path**: `datasets/local/asthma_DPG_trans_datasets_summary.xlsx` *(already staged; DO NOT substitute)*
- **Size**: 8.2 KB; 3 sheets (`DPGs`: 30 rows × 8 cols; `Dataset_summary`: 4 rows × 3 cols; `Notes`: 17 rows × 2 cols)
- **Content**: Union of **30 unique asthma DPGs** pooled across 4 trans-regulatory datasets:
  - `HCT116` (15 DPGs), `Primary_CD4` (4 DPGs: `ATP2A3`, `C15orf48`, `CISH`, `TAF6L`), `DGN` (16 DPGs), `eQTLGen` (13 DPGs).
  - Three genes (`ATP2A3`, `CISH`, `TAF6L`) appear across all 4 datasets.
  - Matched against UK Biobank WES M3.1 rare-variant burden statistics (18,803 genes tested; Bonferroni threshold $2.66 \times 10^{-6}$; 0/30 pass Bonferroni alone, burden $p \in [4.0 \times 10^{-6}, 2.76 \times 10^{-3}]$, burden OR $\in [0.405, 4.849]$).
- **Mandatory Evaluation Protocol**:
  - **Hold out `SLC27A3`, `SCD`, and `CHRM3` as uncontaminated positive controls** for Aim 1 target prioritization, direction-of-modulation evaluation (`SLC27A3` -> inhibit, `SCD` -> activate, `CHRM3` -> approved clinical antagonist despite WES OR=1.63), and DPG-anchored synergy discovery.
- **Verified HGNC/Ensembl Mapping** (`datasets/open_targets/dpg_symbol_to_ensembl.json`):
  - All 30/30 DPGs mapped and verified against exact HGNC approved symbols, including two official aliases: `C15orf48 -> COXFA4L3 (ENSG00000166920)` and `FAM105A -> OTULINL (ENSG00000145569)`.
  - **Important disambiguation**: `SCD` maps to `ENSG00000099194` (stearoyl-CoA desaturase), NOT `SLC22A5` (which shares "SCD" as a disease synonym for systemic carnitine deficiency).
- **Loading**:
  ```python
  import pandas as pd
  dpgs = pd.read_excel("datasets/local/asthma_DPG_trans_datasets_summary.xlsx", sheet_name="DPGs")
  ```

---

## 2. Open Targets Platform v4 (Asthma & Atopic Dermatitis)

- **Source**: Open Targets Platform GraphQL API v4 (`https://api.platform.opentargets.org/api/v4/graphql`)
- **Location**: `datasets/open_targets/`
- **Download / Reproduction Instructions**:
  ```bash
  .venv/bin/python datasets/open_targets/fetch_open_targets.py
  ```
- **Files & Validated Sizes**:
  - `asthma_associated_targets.parquet` (7,772 targets × 21 cols): Per-datasource scores for `MONDO_0004979` (`ds_gwas_credible_sets`, `ds_gene_burden`, `ds_eva`, `ds_impc`, `ds_expression_atlas`, `ds_europepmc`, `ds_clinical_precedence`, etc.).
  - `atopic_dermatitis_associated_targets.parquet` (4,526 targets × 20 cols): Per-datasource scores for `MONDO_0004980`.
  - `asthma_clinical_candidates.parquet` / `.csv` (699 rows; **413 unique drugs**, **247 unique targets**: 34 Approved, 42 Phase 3, 147 Phase 2, 19 Phase 1): Includes `action_type` (204 inhibitory vs. 52 activating targets), `mechanism_of_action`, `earliest_trial_year` (temporal splits!), and `stop_reasons`.
  - `atopic_dermatitis_clinical_candidates.parquet` / `.csv` (328 rows; **230 unique drugs**, **126 unique targets**: 28 Approved, 18 Phase 3, 52 Phase 2, 37 Phase 1): Includes `action_type` (86 inhibitory vs. 37 activating targets). **76 targets are shared between Asthma and AD** (Jaccard = 0.256), supporting cross-disease transfer evaluation.
  - `asthma_genetic_functional_evidences.parquet` (13,152 records; 1,648 GWAS credible-set targets, 1,643 Expression Atlas targets, 87 IMPC, 7 gene burden; 180 with explicit `direction_on_target`).
  - `atopic_dermatitis_genetic_functional_evidences.parquet` (5,166 records; 849 GWAS credible-set targets, 940 Expression Atlas, 405 IMPC, 5 gene burden; 594 with explicit `direction_on_target`).
  - `targets_metadata.parquet` (5,882 unique targets × 56 cols): gnomAD `pLI`/`LOEUF`/`mis_z`, small-molecule/antibody/PROTAC tractability, safety liability counts, subcellular locations, target classes, and Open Targets prioritisation factors.
  - `dpg_symbol_to_ensembl.json`: Verified symbol-to-Ensembl mapping for all 30 DPGs.
  - Sample files: `asthma_associated_targets_sample.csv`, `atopic_dermatitis_associated_targets_sample.csv`, `targets_metadata_sample.csv`.
- **Leak-Free Warning**: ALWAYS drop `overall_score`, `dt_clinical`, and `ds_clinical_precedence` from input features when predicting clinical targets! Also track `ds_europepmc` separately to audit literature bias.

---

## 3. NCBI GEO Functional Genomics Cohorts (Asthma & Atopic Dermatitis)

- **Source**: NCBI GEO FTP (`https://ftp.ncbi.nlm.nih.gov/geo/series/...`)
- **Location**: `datasets/geo/`
- **Download Instructions**:
  ```bash
  mkdir -p datasets/geo
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE158nnn/GSE158752/suppl/GSE158752_IMSA_BEC_normDESeq2_Combat.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE158nnn/GSE158752/matrix/GSE158752_series_matrix.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE67nnn/GSE67472/matrix/GSE67472_series_matrix.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/suppl/GSE121212_readcount.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121212/matrix/GSE121212_series_matrix.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157194/suppl/GSE157194_Raw_gene_counts_matrix.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157194/matrix/GSE157194_series_matrix.txt.gz
  wget -P datasets/geo https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32924/matrix/GSE32924_series_matrix.txt.gz
  ```
- **Validated Cohorts**:
  1. **`GSE158752` (Asthma — IMSA Bronchial Epithelial RNA-seq, 6.18 MB)**: DESeq2+ComBat normalized expression, 24,321 genes × 67 samples (`H`: 17 healthy, `M`: 25 mild/moderate asthma, `S`: 25 severe asthma). Exact validation cohort from Salamone et al. (2026) *Cell*; confirmed `SLC27A3` upregulation in severe asthma (`8.57` vs `8.17`) and `POSTN` upregulation (`11.24` vs `10.18`).
  2. **`GSE67472` (Asthma — UCSF Airway Epithelial Microarray, 10.94 MB)**: $N=105$ airway epithelial brushings (asthma vs. healthy controls, Th2-high/low endotypes).
  3. **`GSE121212` (Atopic Dermatitis — Tsoi et al. Human Skin RNA-seq, 5.62 MB)**: 31,364 genes × 147 samples (38 `CTRL_healthy`, 27 AD lesional [`_lesional`/`_lesion`], 27 `AD_non-lesional`, 55 psoriasis). Confirmed `IL13` (19.5 vs 0.7), `CCL17` (131.0 vs 10.8), `FLG` downregulation (187.8k vs 302.7k), and `SLC27A3` upregulation (381.5 vs 313.3).
  4. **`GSE157194` (Atopic Dermatitis — Paired Skin RNA-seq, 6.30 MB)**: 43,223 Ensembl genes × 166 samples (86 `AL` lesional, 80 `AN` non-lesional).
  5. **`GSE32924` (Atopic Dermatitis — Suarez-Farinas Skin Microarray, 6.03 MB)**: AD lesional, non-lesional, and normal skin.

---

## 4. Human Protein Atlas (HPA) Single-Cell & Immune-Cell Expression Atlases

- **Source**: Human Protein Atlas (`https://www.proteinatlas.org/download/tsv/...`)
- **Location**: `datasets/hpa/`
- **Download Instructions**:
  ```bash
  mkdir -p datasets/hpa
  wget -P datasets/hpa https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip
  wget -P datasets/hpa https://www.proteinatlas.org/download/tsv/rna_immune_cell_monaco.tsv.zip
  wget -P datasets/hpa https://www.proteinatlas.org/download/tsv/rna_immune_cell_schmiedel.tsv.zip
  wget -P datasets/hpa https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip
  ```
- **Validated Contents**:
  - `rna_single_cell_type.tsv.zip` (16.43 MB): 20,151 genes × **155 single-cell types** (including alveolar type 1/2 cells, ciliated cells, club cells, basal keratinocytes, suprabasal keratinocytes, Langerhans cells, macrophages, T cells, B cells, NK cells, mast cells, endothelial cells, fibroblasts). 30/30 DPGs present (counting HGNC aliases).
  - `rna_immune_cell_monaco.tsv.zip` (4.97 MB): 20,151 genes × **30 immune subsets** (Th1, Th2, Th17, Treg, eosinophils, basophils, neutrophils, monocytes, dendritic cells, NK cells).
  - `rna_immune_cell_schmiedel.tsv.zip` (1.64 MB): 19,869 genes × **15 DICE immune cell subsets** (naive/stimulated CD4+ T, Th2, Th1, Th17, Treg, monocytes, NK).
  - `rna_tissue_consensus.tsv.zip` (5.29 MB): 20,151 genes × **51 human tissues** (lung, skin, blood, spleen, lymph node, etc.) for tissue selectivity & safety assessment.

---

## 5. Human Physical PPI Network (STRING v12.0) & Reactome Pathways

- **Source**: STRING v12.0 (`https://stringdb-downloads.org/download/...`) and Reactome (`https://reactome.org/download/current/Ensembl2Reactome_All_Levels.txt`)
- **Location**: `datasets/string/` and `datasets/reactome/`
- **Download Instructions**:
  ```bash
  mkdir -p datasets/string datasets/reactome
  wget -P datasets/string https://stringdb-downloads.org/download/protein.physical.links.v12.0/9606.protein.physical.links.v12.0.txt.gz
  wget -P datasets/string https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
  wget -O - https://reactome.org/download/current/Ensembl2Reactome_All_Levels.txt \
    | awk -F'\t' 'BEGIN{print "ensembl_gene_id\treactome_id\turl\tpathway_name\tevidence_code\tspecies"} /^ENSG/ && $6=="Homo sapiens"' \
    | gzip > datasets/reactome/Homo_sapiens_Ensembl2Reactome.tsv.gz
  ```
- **Validated Contents**:
  - `9606.protein.physical.links.v12.0.txt.gz` (8.95 MB): 1,477,610 human physical PPI edges (421,334 with `combined_score >= 400`; 173,038 with `combined_score >= 700`).
  - `9606.protein.info.v12.0.txt.gz` (1.97 MB): 19,699 human proteins mapped to gene symbols (30/30 DPGs present using `OTULINL` alias for `FAM105A`).
  - `Homo_sapiens_Ensembl2Reactome.tsv.gz` (2.61 MB): 181,219 human gene-pathway mappings across 13,193 genes and **2,843 Reactome pathways** (for complementary immune/epithelial pathway decomposition in Aim 2).

---

## 6. ClinicalTrials.gov v2 Asthma & AD Combination Therapy Benchmark

- **Source**: ClinicalTrials.gov REST API v2 (`https://clinicaltrials.gov/api/v2/studies`)
- **Location**: `datasets/clinical_trials/asthma_ad_combination_trials.csv`
- **Validated Contents**: 176 Phase 1–4 combination/dual/bispecific/add-on clinical trials across Asthma (86 trials: 16 Phase 4, 26 Phase 3, 25 Phase 2/2-3) and Atopic Dermatitis (90 trials: 6 Phase 4, 22 Phase 3, 45 Phase 2), directly usable alongside Open Targets `clinical_candidates` multi-target mechanisms and approved FDA/EMA combinations (ICS+LABA, LABA+LAMA, dual biologics/bispecifics like IL-13+TSLP, IL-4R+IL-33, IL-13+OX40L) to build a leak-free combination benchmark for Aim 2.
