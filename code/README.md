# Cloned Code Repositories

This directory contains the user-mandated repository (`DANDELIONdev2`) and three supporting baseline/methodology repositories directly relevant to leak-free target prioritization, network-based drug combination synergy, and cross-disease knowledge-graph transfer.

---

## 1. DANDELIONdev2 *(User-Specified Mandatory Repository)*

- **URL**: `https://github.com/hmutanqilong/DANDELIONdev2`
- **Location**: `code/DANDELIONdev2/`
- **Authors**: Qilong Tan, Jinghui Li, Peixin Tian (Liu Lab, University of Chicago)
- **License**: GPL-3
- **Purpose**: Updated R package (v0.2.0) integrating **Stage 1 GBAT** (`run_gbat()`, cvBLUP cis-genetic expression prediction + inter-chromosomal trans testing) and **Stage 2 DANDELION mediation** (`dandelion()`, `med_gene()`, `calc_pair()`, `annotation_snp()`, `annotation_gene()`, `find_gene_chain()`, `update_fdr()`) in both `SNP` and `GENE` peripheral modes with both legacy **DACT** and calibrated **M-DACT** (HDMT null proportion estimation + composite-null CDF calibration).
- **Environment Note**: R (>= 4.4.1) is **not installed locally** in this workspace. As instructed in the research specification, required Stage 2 DANDELION logic (DACT / M-DACT composite-null mediation testing, 5 Mb cis-exclusion filtering, per-exposure Storey/BH q-values, locus collapsing, and `find_gene_chain()` regulatory path extraction) can be ported directly to Python from the R/C++ source files below.
- **Verified Python Data Interop**: Using the installed `rdata` package in `.venv`, all `.rda` fixtures in `code/DANDELIONdev2/data/` load directly in Python:
  - `toy_gene_example.rda`: `p_trans` (5,000 × 50 matrix) + `p_burden` (18,105 × 2 DataFrame)
  - `toy_snp_example.rda`: SNP-mode example fixture
  - `gene_position_hg38.rda`: 18,901 × 7 hg38 gene coordinates
  - `gene_position_hg19.rda`: hg19 gene coordinates
- **Key Source Files for Python Porting**:
  - `R/main_function.R`: `med_gene()` and `calc_pair()` (Stage 2 mediation scan, 5 Mb cis-exclusion, DACT/MDACT dispatch)
  - `R/mdact.R` & `src/mdact_core.cpp`: Analytic M-DACT composite-null CDF (`mdact_f00`, `mdact_marginal`, monotone upper-envelope repair)
  - `R/helper_function.R`: DACT z-score & empirical null calibration (`Efron`-style `locfdr`/median-MAD null estimation), input validation
  - `R/pipeline_function.R`: `annotation_snp()`, `annotation_gene()`, locus collapsing (`loci_window = 5e5`), `find_gene_chain()`
  - `R/update_fdr.R`: Re-thresholding saved mediation fits without recomputing DACT/MDACT
  - `validation/run_asthma_regression.R` & `validation/GENE_validation_report.md`: Reference validation benchmarks for asthma

---

## 2. Epistemic Blinding *(LLM Contamination Auditing Protocol)*

- **URL**: `https://github.com/mcuccarese/epistemic-blinding`
- **Location**: `code/epistemic-blinding/`
- **Paper**: Cuccarese (2026), *Epistemic Blinding: An Inference-Time Protocol for Auditing Prior Contamination in LLM-Assisted Analysis* (`arXiv:2604.06013`)
- **Purpose**: Config-driven, model-agnostic inference-time protocol (`scripts/blind.py`, `scripts/deblind.py`, `scripts/compare.py`) that replaces entity identifiers (e.g., gene symbols `SLC27A3`, `SCD`, `CHRM3`, `IL4R`) with deterministic anonymous codes (`Gene_001`, ...) and measures A/B rank shift, set overlap, Kendall $\tau$, and fame bias against unblinded controls.
- **Dependencies**: Pure Python (`pandas`, `pyyaml` — easily installed in `.venv`).
- **Usage in Our Experiments**: Directly supports leak-free AI-guided mechanistic reasoning and auditing whether LLM-assisted target ranking or direction-of-modulation predictions rely on provided multi-modal genomic data vs. memorized parametric priors on famous targets or held-out controls (`SLC27A3`, `SCD`, `CHRM3`).

---

## 3. Network Proximity Toolbox *(Interactome Baseline)*

- **URL**: `https://github.com/emreg00/toolbox`
- **Location**: `code/network-proximity-toolbox/`
- **Paper**: Guney et al. (2016), *Nature Communications* (`10.1038/ncomms10331`); foundational proximity implementation extended in Cheng, Kovács & Barabási (2019), *Nature Communications* (`10.1038/s41467-019-09186-x`).
- **Purpose**: Reference Python implementation of degree-preserving shortest-path network proximity ($d(X, Y)$ and degree-binned random permutation $z$-score) and interactome module separation ($s_{AB}$).
- **Key Files**: `wrappers.py` (`calculate_proximity`, `calculate_closest_distance`, `get_random_nodes`), `network_utilities.py`.
- **Note**: Original scripts include some Python 2 idioms; treat as mathematical/algorithmic reference when implementing fast vectorized Python 3 / `networkx` proximity ($z_{AD}, z_{BD}$) and Cheng et al. (2019) complementary exposure separation ($s_{AB} = \langle d_{AB} \rangle - \frac{\langle d_{AA} \rangle + \langle d_{BB} \rangle}{2}$) baselines on STRING v12 (`datasets/string/`).

---

## 4. TxGNN *(Zero-Shot Knowledge-Graph Drug Repurposing Baseline)*

- **URL**: `https://github.com/mims-harvard/TxGNN`
- **Location**: `code/TxGNN/`
- **Paper**: Huang et al. (2024), *Nature Medicine* (`10.1038/s41591-024-03233-x`)
- **Purpose**: Reference implementation of a heterogeneous biomedical knowledge-graph GNN with metric learning and multi-hop explainable paths for zero-shot cross-disease therapeutic transfer.
- **Key Files**: `txgnn/TxGNN.py`, `txgnn/model.py`, `txgnn/TxData.py`.
- **Dependencies**: PyTorch + DGL (optional heavy GPU dependency); included as architectural reference for heterogeneous graph message passing and zero-shot cross-disease evaluation splits (Asthma $\leftrightarrow$ Atopic Dermatitis).
