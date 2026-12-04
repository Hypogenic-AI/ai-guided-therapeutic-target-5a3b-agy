# Code Walkthrough: AI-Guided Therapeutic Target Prioritization & Synergistic Combination Discovery

## 1. Repository & Pipeline Overview

All experiment code resides in `src/` and Slurm job wrappers reside in `scripts/`. Every heavy computation, feature extraction, LLM inference, ablation benchmark, and dossier generation runs on the DSI Slurm cluster (`sbatch --chdir="$PWD"`), with job logs and metadata archived under `dsi-slurm-artifacts/<JOB_ID>/`.

```text
Raw Staged & Public Multi-Modal Data (datasets/)
  ├─ datasets/local/asthma_DPG_trans_datasets_summary.xlsx  (30 asthma DPGs + UKB WES M3.1)
  ├─ datasets/open_targets/                                 (non-clinical GWAS/IMPC/DoE + unbiased metadata)
  ├─ datasets/geo/                                          (GSE158752, GSE67472, GSE121212, GSE157194)
  ├─ datasets/hpa/                                          (155 single-cell, 30 Monaco immune, 51 tissues)
  ├─ datasets/string/ & datasets/reactome/                  (physical PPI v12.0 + 2,843 Reactome pathways)
  └─ code/DANDELIONdev2/                                    (Stage 2 DACT/M-DACT + toy_gene_example.rda)
        │
        ▼  [Slurm CPU: src/build_features.py]
artifacts/features/
  ├─ gene_features_asthma.parquet                           (20,830 × 218 strictly leak-free features)
  ├─ gene_features_atopic_dermatitis.parquet                (20,830 × 218 identical aligned schema)
  ├─ gene_info.parquet                                      (symbols, chromosomes, target classes, pathways)
  └─ pair_graph_cache.npz                                   (9.26 MB: STRING/Reactome SVD, HPA, GEO z-scores)
        │
        ▼  [Slurm H200 GPU: src/run_blinded_llm.py]
artifacts/features/llm_blinded_features.parquet             (2,444 Gene_XXXX blinded Qwen2.5-7B-Instruct profiles)
results/epistemic_blinding_audit.{json,csv}                 (Cuccarese 2026 A/B fame contamination audit)
        │
        ▼  [Primary Artifact: src/prioritizer.py]
  ├─ score_targets(disease, test_genes, train_labels, source_disease)
  ├─ predict_modulation_direction(disease, test_genes, train_directions)
  └─ score_target_pairs(disease, test_pairs, train_pair_labels)
        │
        ▼  [Slurm CPU: scripts/run_final_suite.sbatch]
  ├─ src/run_iterations_and_ablations.py  -> results/ablation_results.json, results/metrics.json
  ├─ src/generate_dossiers.py             -> results/dpg30_mechanistic_ranking.csv, novel_targets_*.csv,
  │                                          synergy_pairs_*.csv, prospective_dossiers.md
  ├─ src/make_figures.py                  -> figures/fig1..fig6.png
  ├─ src/dandelion_port.py                -> results/dandelion_port_parity.json
  └─ src/verify_protocol.py               -> results/protocol_verification.json
```

---

## 2. Core Modules

### `src/build_features.py`
Constructs the unified 20,830-gene × 218-feature disease-aligned feature store for Asthma (`MONDO_0004979`) and Atopic Dermatitis (`MONDO_0004980`):
- **Eliminates metadata coverage bias**: Fetches non-clinical metadata for the 3,121 Open Targets genes missing from the initial `targets_metadata.parquet` into `datasets/open_targets/targets_metadata_full.parquet` (9,003 genes) and applies genome-wide median imputation.
- **Strict anti-leakage assertions**: Never reads clinical candidate or combination trial files; drops and asserts 0 forbidden clinical/ChEMBL/safety columns.
- **Uncontaminated DPG diffusion**: Computes STRING Random Walk with Restart (`rwr_dpg_log`) using only the 27 non-control DPGs, holding out `SLC27A3`, `SCD`, and `CHRM3`.
- **Real GEO processing**: Computes Welch differential expression ($\log_2\text{FC}$, $t$-stat, $-\log_{10}p$, severity/lesional gradients) and patient-level $z$-score matrices across `GSE158752`, `GSE67472` (18,190 Entrez→Ensembl mappings via MyGene), `GSE121212`, and `GSE157194`.

### `src/run_blinded_llm.py`
Implements the Cuccarese (2026) Epistemic Blinding protocol using real open-weights `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, greedy decoding `do_sample=False`) on an NVIDIA H200 NVL GPU:
- Anonymizes all 2,444 unsupervised leak-free candidate genes (1,222 Asthma + 1,222 AD, including all 30 DPGs) as opaque codes (`Gene_0001`–`Gene_1222`).
- Feeds only strictly non-clinical biological dossiers and extracts structured JSON (`priority`, `p_inhibit`, `axis`, `rationale`).
- Runs an A/B unblinded audit on 150 genes (all 30 DPGs + 60 Asthma + 60 AD) measuring Kendall's $\tau$, Spearman $\rho$, Top-10 Jaccard overlap, mean score shift, and modulation-direction flip rate.

### `src/prioritizer.py` *(Primary Deliverable conforming to `scoring/interface.md`)*
Deterministic, offline-safe, zero-side-effect module importable via `importlib.util`:
- **`score_targets`**: Logit-calibrated 5-model ensemble (`LogisticRegression`, shallow `HistGradientBoostingClassifier`, deep `HistGradientBoostingClassifier`, `ExtraTreesClassifier`, and L2-regularized `MLPClassifier`). Automatically drops `CROSS_DIS_COLS` and applies unsupervised disease-self genome-wide $z$-alignment during zero-shot cross-disease transfer (`source_disease != disease`), and excludes raw `DPG_RAW_COLS` from clinical-label fitting so novel DPGs are never penalized.
- **`predict_modulation_direction`**: Class-balanced ensemble (`LogisticRegression` + `ExtraTreesClassifier` + weighted `HistGradientBoostingClassifier`) over curated genetic DoE, GEO expression polarity, G$\alpha_s$/G$\alpha_q$/nuclear-receptor/cytokine pathway flags, fine-grained target classes, HPA compartment polarity, and blinded LLM `llm_p_inhibit`, with inner-CV balanced-accuracy threshold calibration mapped monotonically to 0.50.
- **`score_target_pairs`**: Vectorized, strictly order-invariant ($f(A,B)=f(B,A)$) dual-compartment synergy ensemble combining symmetric single-target relevance, exact Cheng et al. (2019) $s_{AB}$ Complementary Exposure, Guney proximity $z$, 2-hop normalized STRING diffusion coupling, Adamic-Adar index, cross-pathway STRING bridging, hierarchical Reactome convergence–divergence, HPA epithelial–immune compartment complementarity, GEO patient incremental coverage, and direction-of-modulation pairing.

### `src/dandelion_port.py`
Faithful Python port of `DANDELIONdev2` Stage 2 (`mdact_core.cpp`, `mdact.R`, `main_function.R`, `pipeline_function.R`) implementing exact analytic composite-null M-DACT CDF (`mdact_f00`, vectorized `mdact_marginal`), monotone upper-envelope repair, HDMT null proportion estimation, 5 Mb cis-exclusion, per-exposure FDR, and `find_gene_chain()`, verified against `toy_gene_example.rda`.

### `src/local_eval.py` & `src/run_iterations_and_ablations.py`
Strictly separated evaluation harness (never imported by `src/prioritizer.py`) implementing 5-fold stratified CV, chromosome-grouped CV, temporal ($\ge 2018$) splits, zero-shot non-overlapping cross-disease transfer, held-out DPG positive-control ranking, balanced-accuracy direction evaluation, matched-negative and target-disjoint synergy pair evaluation, and 1,000-resample paired bootstrap tests with BH-FDR correction.

### `src/generate_dossiers.py`, `src/make_figures.py`, & `src/verify_protocol.py`
- `src/generate_dossiers.py` queries Europe PMC REST API programmatically to verify real PMIDs/DOIs for all 30 DPGs, top 20 novel Asthma/AD targets, and top 15 Asthma/AD synergistic pairs, writing structured CSVs and `results/prospective_dossiers.md`.
- `src/make_figures.py` renders all 6 publication-quality PNGs under `figures/`.
- `src/verify_protocol.py` runs AST/schema anti-leakage audits, socket-blocked offline execution, `importlib.util` loading, exact determinism, pair symmetry, finite bounds, and zero disk side-effect assertions.

---

## 3. Reproducing the Full Pipeline on DSI Slurm

```bash
# 1. Build leak-free multi-modal feature store (Slurm CPU, ~1 min)
bash scripts/run_slurm_job.sh scripts/build_features.sbatch "Build feature store" 15

# 2. Run epistemically blinded GPU LLM reasoning & A/B audit (Slurm H200/A100 GPU, ~10 min)
bash scripts/run_slurm_job.sh scripts/run_blinded_llm.sbatch "Blinded GPU LLM audit" 20

# 3. Run full ablations, paired bootstrap, dossiers, figures, DANDELION port & verification (Slurm CPU, ~12 min)
bash scripts/run_slurm_job.sh scripts/run_final_suite.sbatch "Final evaluation and dossier suite" 20
```
