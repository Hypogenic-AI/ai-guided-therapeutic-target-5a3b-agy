# Research Plan: AI-Guided Therapeutic Target Prioritization and Synergistic Combination Discovery for Asthma and Atopic Dermatitis

## Motivation & Novelty Assessment

### Why This Research Matters
Clinical drug discovery suffers ~90% attrition, primarily due to lack of efficacy (~50–60%) and target-related safety liabilities. Although human genetic evidence increases Phase I-to-approval relative success by 2.6-fold overall and >3-fold in respiratory diseases (Minikel et al., 2024), translating GWAS loci, rare-variant burden tests, and trans-regulatory disease-proximal genes (DPGs) into actionable therapeutics remains bottlenecked by three unresolved decisions: (1) pinpointing true causal effector targets across complex inflammatory tissues, (2) determining the therapeutic **direction of modulation** (inhibition vs. activation), and (3) identifying **synergistic two-target combinations** across complementary immune and epithelial pathways for allergic diseases such as asthma and atopic dermatitis (AD), where monotherapy biologics leave many patients partially controlled.

### Gap in Existing Work
Based on our synthesis in [literature_review.md](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy/literature_review.md), four critical gaps remain:
1. **Disconnection between trans-regulatory DPGs and translational target prioritization**: Existing cis-GWAS (L2G) and WES burden rankers miss constrained trans-regulated disease drivers (12/30 asthma DPGs from Salamone et al., 2026 are absent from Open Targets asthma associations, and 0/30 pass UKB WES Bonferroni alone).
2. **Under-modeled Direction of Modulation (Inhibit vs. Activate)**: Most prioritization pipelines optimize binary association only, yet opposite-direction modulation on the same metabolic axis yields opposite in vivo effects (`SLC27A3` protective LoF / severe-asthma upregulated -> **inhibit** vs. `SCD` pathogenic LoF / downregulated -> **activate**), while receptor pharmacology (`CHRM3` antagonist despite WES OR = 1.63) shows genetic OR alone is insufficient without signaling-pathway, expression, and mechanistic context.
3. **Weak synergy discovery outside oncology**: Existing non-oncology combination prediction relies on simple additive scores or PPI network proximity ($s_{AB}$, Cheng et al., 2019; AUC ~0.59), lacking dual-compartment immune–epithelial complementarity, hierarchical Reactome pathway convergence-divergence, patient-level transcriptional complementarity, and DPG-anchored synergy.
4. **Unaudited LLM contamination**: Unblinded LLMs silently blend memorized target fame with supplied evidence (Cuccarese, 2026); rigorous inference-time **Epistemic Blinding** is required to separate true mechanistic reasoning from parametric leakage.

### Our Novel Contribution
We build and rigorously evaluate an **auditable, strictly leak-free multi-omic + AI mechanistic reasoning framework** (`src/prioritizer.py`) spanning both **Asthma (`MONDO_0004979`)** and **Atopic Dermatitis (`MONDO_0004980`)**:
1. **Disease-Aligned Multi-Modal Representation for Zero-Shot Cross-Disease Transfer**: Harmonizes Open Targets non-clinical genetics/DoE, complete unbiased intrinsic protein/tractability metadata (eliminating selection-coverage artifacts), 5 real NCBI GEO cohorts (`GSE158752`, `GSE67472`, `GSE121212`, `GSE157194`, `GSE32924`), HPA 155 single-cell + 30 Monaco immune + 15 DICE + 51 tissue atlases, STRING v12.0 physical PPI diffusion (RWR + Guney proximity $z$-score), Reactome hierarchical pathways, and staged DANDELION 30 asthma DPGs into disease-invariant slots enabling Asthma $\leftrightarrow$ AD zero-shot transfer.
2. **Direction-Aware Modulation Classifier**: Integrates genetic Direction-of-Effect (LoF risk/protect), disease-vs-healthy GEO $\log_2\text{FC}$ polarity, GPCR G$\alpha_s$/G$\alpha_q$/G$\alpha_i$ & nuclear receptor / cytokine / barrier pathway semantics, fine-grained target classes, and class-balanced threshold-calibrated ensemble modeling.
3. **Dual-Compartment Pathway & Interactome Synergy Model**: Combines exact Cheng et al. (2019) Complementary Exposure ($z_{AD}, z_{BD}, s_{AB}$), STRING RWR diffusion coupling & spectral embeddings, Reactome TF-IDF & hierarchical convergence-divergence, HPA epithelial–immune compartment complementarity, GEO patient-level incremental dysregulation coverage, and direction-of-modulation pairing compatibility.
4. **Epistemically Blinded Real GPU LLM Reasoning (`Qwen/Qwen2.5-7B-Instruct`) + Verifiable Literature Dossiers**: Uses real open-weights LLM inference on DSI Slurm GPUs under Cuccarese (2026) `Gene_0001` anonymization (with A/B blinded vs. unblinded contamination audit), paired with programmatic Europe PMC API verification of PMIDs/DOIs for all 30 asthma DPGs, top novel asthma/AD targets, and top synergistic target pairs, plus a verified Python port of `DANDELIONdev2` Stage 2 (DACT/M-DACT + `find_gene_chain()`).

### Experiment Justification
- **Experiment 1 (Unbiased Feature Construction & Data Audit)**: Eliminates coverage bias in `targets_metadata.parquet` by fetching complete non-clinical metadata for all 8,994 union targets, computes real GEO differential expression & patient co-expression across 4–5 cohorts, extracts HPA cell-type compartments, computes STRING RWR/proximity/embeddings and Reactome features, and verifies zero leakage via automated assertions.
- **Experiment 2 (Aim 1a: Single-Target Prioritization, Ablations & Cross-Disease Transfer)**: Tests whether multi-modal integration + blinded LLM reasoning outperforms single-modality baselines (GWAS L2G, WES burden, GEO DE, STRING RWR, `baselines/multiomic_baseline.py`) on stratified CV, locus/chromosome-grouped CV, temporal splits, Asthma $\leftrightarrow$ AD zero-shot transfer, and held-out positive controls (`SLC27A3`, `SCD`, `CHRM3`), explicitly ablating every modality (including with vs. without `ds_europepmc`).
- **Experiment 3 (Aim 1b: Direction-of-Modulation Classification)**: Tests whether combining expression polarity, genetic DoE, G$\alpha_s$/G$\alpha_q$/pathway semantics, target class, and blinded LLM reasoning outperforms majority-class, GEO-sign, genetic-OR, and baseline classifiers on balanced accuracy and exact held-out control direction (`SLC27A3`=Inhibit, `SCD`=Activate, `CHRM3`=Inhibit).
- **Experiment 4 (Aim 2: Dual-Compartment Synergistic Target-Pair Discovery)**: Evaluates order-invariant synergy modeling against additive, multiplicative, PPI proximity / Cheng $s_{AB}$, Reactome Jaccard, and `baselines/multiomic_baseline.py` on curated Asthma & AD clinically co-targeted pairs vs. degree- and druggability-matched negative pairs under both stratified and strict target-disjoint CV + Asthma $\leftrightarrow$ AD transfer.
- **Experiment 5 (Aim 3: Epistemically Blinded LLM Audit, DANDELIONdev2 Python Port & Prospective Hypothesis Dossiers)**: Quantifies LLM prior contamination (blinded vs. unblinded Kendall $\tau$ and top-K shift), verifies the Python Stage 2 DACT/M-DACT port against `toy_gene_example.rda`, and generates verifiable Europe-PMC-cited mechanistic dossiers for all 30 DPGs, top 20 novel Asthma/AD targets, and top 15 Asthma/AD synergistic pairs.

---

## Research Question
Can an auditable, strictly leak-free framework integrating trans-regulatory DPGs, human genetics (GWAS/WES/DoE), multi-cohort GEO transcriptomics, HPA single-cell/immune atlases, STRING v12 physical PPI & Reactome topology, and epistemically blinded AI mechanistic reasoning:
1. Outperform single-modality and statistical fusion baselines in leak-free single-target prioritization, zero-shot cross-disease transfer (Asthma $\leftrightarrow$ AD), and held-out positive-control ranking (`SLC27A3`, `SCD`, `CHRM3`)?
2. Accurately predict therapeutic direction of modulation (inhibit vs. activate) on held-out clinical targets and opposite-direction metabolic controls?
3. Outperform additive, network-proximity ($s_{AB}$), and pathway-overlap baselines at recovering synergistic target pairs against matched negative pairs, while generating experimentally actionable, literature-verified mechanistic dossiers?

## Hypothesis Decomposition
- **H1a (Multimodal Single-Target Superiority)**: Integrating genetics + GEO DE + HPA single-cell + STRING RWR + Reactome + unbiased intrinsic metadata + blinded LLM reasoning achieves significantly higher out-of-fold AUPRC than any single modality and `baselines/multiomic_baseline.py` (paired bootstrap $p < 0.05$).
- **H1b (Cross-Disease Transferability)**: Disease-aligned semantic feature slots enable positive zero-shot transfer (Asthma $\to$ AD and AD $\to$ Asthma) on non-overlapping clinical targets, outperforming baseline transfer.
- **H1c (Direction of Modulation)**: Combining disease expression sign, genetic DoE, signaling pathway polarity (e.g., G$\alpha_s$ vs. G$\alpha_q$/cytokine), target class, and blinded LLM reasoning yields higher balanced accuracy than static baseline features alone.
- **H2 (Dual-Compartment Synergy)**: Combining symmetric single-target strength, Cheng Complementary Exposure ($z_{AD}, z_{BD}, s_{AB}$), RWR coupling, hierarchical Reactome convergence-divergence, HPA epithelial–immune complementarity, and GEO incremental patient coverage outperforms additive, $s_{AB}$, and baseline models under both matched-negative and target-disjoint CV.
- **H3 (Epistemic Blinding Audit)**: Anonymizing gene identities (`Gene_0001`) reveals measurable fame bias in unblinded LLM rankings while retaining predictive biological reasoning from structured multi-omic profiles.

## Direction Budget (Committed Top 3 of 6)
Per [resources.md](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy/resources.md) §7:
- **KEEP D1 (20/20)**: Leak-free multimodal single-target prioritization & direction-of-modulation modeling (Asthma & AD + cross-disease transfer).
- **KEEP D2 (20/20)**: Dual-compartment pathway & interactome synergistic target-pair discovery + Asthma $\leftrightarrow$ AD transfer + DPG-anchored synergy.
- **KEEP D3 (18/20)**: Epistemically blinded real GPU LLM mechanistic reasoning (`Qwen/Qwen2.5-7B-Instruct`) + A/B contamination audit + Europe-PMC-verified DPG/target/pair dossiers (plus lightweight Python Stage 2 `DANDELIONdev2` port).
- **PRUNED**: D4 (raw UKB/dbGaP Stage 1 GBAT — controlled access/no R, 11/20), D5 (from-scratch PyTorch/DGL TxGNN on PrimeKG — heavy overhead/graph leakage risk, 12/20), D6 (multi-GB raw `.h5ad` re-clustering — redundant with HPA 155-cell + 5 GEO cohorts, 11/20).

## Proposed Methodology

### Strict Anti-Leakage & `scoring/interface.md` Protocol Adherence
- `src/prioritizer.py` will conform **exactly** to [scoring/interface.md](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy/scoring/interface.md):
  - Top-level functions: `score_targets`, `predict_modulation_direction`, `score_target_pairs`.
  - Deterministic, offline-safe, zero side effects on disk, importable via `importlib.util`.
  - **Hard-banned files inside `src/prioritizer.py` and its precomputed feature tables**: `asthma_clinical_candidates.*`, `atopic_dermatitis_clinical_candidates.*`, `asthma_ad_combination_trials.csv`, and anything under `data/.test/` or `scoring/`.
  - **Hard-banned columns**: `overall_score`, `dt_clinical`, `ds_clinical_precedence`, `prio_maxClinicalStage`, `tract_*_approved_drug`, `tract_*_advanced_clinical`, `tract_*_phase_1_clinical`, `tract_sm_high_quality_ligand`, `tract_sm_structure_with_ligand`, `tract_pr_small_molecule_binder`, `prio_hasLigand`, `prio_hasSmallMoleculeBinder`, `prio_hasHighQualityChemicalProbes`, `prio_hasSafetyEvent`, `n_safety_liabilities`.
  - **Positive controls held out**: `SLC27A3` (`ENSG00000143554`), `SCD` (`ENSG00000099194`), `CHRM3` (`ENSG00000133019`) are never used to fit supervised DPG weights or DPG network seeds during validation.
  - **Note on `scoring/interface.md` ambiguity**: `scoring/interface.md` allows `ds_europepmc` and `dt_literature` (not in the banned list), whereas `baselines/multiomic_baseline.py` omitted them. We will explicitly ablate **without `ds_europepmc`** vs. **with `ds_europepmc`** in local experiments to measure pure multi-omic vs. literature contributions, and retain only rigorously verified leak-free features in `src/prioritizer.py`.

### Experimental Steps (All Compute on DSI Slurm)
1. **Step 1 — Complete Unbiased Metadata & Multi-Modal Feature Engineering (Slurm CPU job)**:
   - Fetch missing non-clinical Open Targets metadata for the remaining ~3,112 genes in `union(asthma_assoc, ad_assoc)` into `datasets/open_targets/targets_metadata_full.parquet` (eliminating the `targets_metadata.parquet` selection-coverage artifact).
   - Process GEO cohorts (`GSE158752`, `GSE67472` with Affy GPL570 probe mapping if available, `GSE121212`, `GSE157194`, `GSE32924`) to compute gene-level differential expression ($\log_2\text{FC}$, Welch/paired $t$-stat, $p$-value, severity/lesional gradients) and compact patient-level z-score matrices for pair complementarity.
   - Aggregate HPA 155 single-cell types, 30 Monaco immune subsets, 15 DICE subsets, and 51 consensus tissues into disease-aligned compartment scores and Yanai $\tau$ specificity indices.
   - Build STRING v12.0 physical PPI graph (`>=400`, `>=700`), compute Personalized PageRank / RWR from strictly non-clinical disease genetic seeds & GEO seeds, Guney proximity $z$-scores, Cheng local modules, and 64-dim spectral/SVD embeddings for PPI + Reactome.
   - Compute Reactome leave-one-out pathway genetic/expression enrichment, TF-IDF vectors, hierarchical pathway depth, and biological pathway flags (G$\alpha_s$/G$\alpha_q$/G$\alpha_i$, cytokines, nuclear receptors, barrier, lipid metabolism).
   - Integrate staged 30 asthma DPGs (`datasets/local/asthma_DPG_trans_datasets_summary.xlsx`) with verified Ensembl mapping.
   - Save compact leak-free feature store (`artifacts/features/gene_features_asthma.parquet`, `gene_features_atopic_dermatitis.parquet`, `pair_graph_cache.npz`).
2. **Step 2 — Real GPU LLM Epistemically Blinded Mechanistic Reasoning (Slurm GPU job, 1× GPU on `general`)**:
   - Run `Qwen/Qwen2.5-7B-Instruct` in `bfloat16` batched inference on DSI GPU over anonymized (`Gene_0001`) strictly non-clinical structured biological profiles for: (i) all 30 asthma DPGs (both blinded and unblinded for Cuccarese A/B contamination audit) and (ii) a leak-free unsupervised union pool of ~2,000 candidate genes across Asthma & AD (selected purely by non-clinical genetics + GEO DE + druggable class, zero clinical info).
   - Save precomputed blinded mechanistic features (`artifacts/features/llm_blinded_features.parquet`) and A/B audit results (`results/epistemic_blinding_audit.json`).
3. **Step 3 — Iterative Model Development & Local Leak-Free Benchmarking (Slurm CPU job, 5 systematic iterations)**:
   - Implement clean local benchmark harness (`src/local_eval.py`) using Open Targets clinical labels (`asthma_clinical_candidates.parquet`, `atopic_dermatitis_clinical_candidates.parquet`) and ClinicalTrials.gov/Open Targets multi-target combinations (`asthma_ad_combination_trials.csv`) strictly inside evaluation (NEVER imported by `src/prioritizer.py`!).
   - Evaluate: (a) 5-fold stratified & chromosome/locus-grouped CV + temporal split for `score_targets`; (b) zero-shot Asthma $\leftrightarrow$ AD transfer on non-overlapping targets; (c) 5-fold CV for `predict_modulation_direction` (balanced accuracy, macro-F1, held-out controls); (d) 5-fold stratified & target-disjoint CV for `score_target_pairs` against degree- and druggability-matched negative pairs + Asthma $\leftrightarrow$ AD pair transfer.
   - Run 5 structured iterations refining feature engineering, regularization, ensembling (L2 LogisticRegression + HistGradientBoosting + ExtraTrees/LightGBM + MLP/Ridge), balanced threshold calibration, and blinded LLM feature integration.
   - Run full modality ablations with 1,000-resample paired bootstrap 95% CIs and Wilcoxon/paired permutation $p$-values.
4. **Step 4 — `DANDELIONdev2` Stage 2 Python Port & Parity Verification (Slurm CPU job)**:
   - Implement `src/dandelion_port.py` porting 5 Mb cis-exclusion, DACT, analytic M-DACT CDF + monotone upper-envelope repair, per-exposure q-value, and `find_gene_chain()` directly from `code/DANDELIONdev2/R/`.
   - Validate on `code/DANDELIONdev2/data/toy_gene_example.rda` and `toy_snp_example.rda` via `rdata`.
5. **Step 5 — Prospective Mechanistic Hypothesis Dossiers & Verifiable Europe PMC Literature + Visualizations (Slurm CPU job)**:
   - Programmatically query Europe PMC REST API for real PMIDs/DOIs supporting all 30 asthma DPGs, top 20 novel Asthma targets, top 20 novel AD targets, top 15 Asthma synergistic pairs (including DPG-anchored pairs), and top 15 AD synergistic pairs.
   - Export structured CSV deliverables (`results/dpg30_mechanistic_ranking.csv`, `results/novel_targets_asthma.csv`, `results/novel_targets_ad.csv`, `results/synergy_pairs_asthma.csv`, `results/synergy_pairs_ad.csv`), prospective markdown dossiers (`results/prospective_dossiers.md`), and publication-quality figures (`figures/`).
6. **Step 6 — Final Protocol Verification & Documentation**:
   - Run an automated Slurm verification test importing `src/prioritizer.py` via `importlib.util`, verifying exact signatures, finite outputs, determinism across repeated calls, offline safety (no network/banned file reads via AST + runtime audit), and zero clinical/ChEMBL column usage.
   - Write comprehensive [REPORT.md](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy/REPORT.md) and [README.md](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy/README.md) (strictly respecting scoring-mode rules: never claiming official private-fold scorer metrics, focusing on scientific methodology, ablations, prospective dossiers, verified literature, and biological insights).

### Baselines
- **Single-target**: (1) GWAS L2G only (`ds_gwas_credible_sets`), (2) UKB WES burden p-value (on DPGs / Open Targets `ds_gene_burden`), (3) GEO differential expression $|\log_2\text{FC}|$ only, (4) STRING PPI RWR/proximity only, (5) `baselines/multiomic_baseline.py` (16-feature LogisticRegression).
- **Direction of modulation**: (1) Majority class (Inhibit), (2) GEO $\log_2\text{FC}$ sign, (3) Genetic DoE / WES OR sign, (4) `baselines/multiomic_baseline.py`.
- **Synergy pairs**: (1) Additive single-target score, (2) Multiplicative single-target score, (3) Cheng et al. (2019) Complementary Exposure ($z_{AD}, z_{BD}, s_{AB}$) / PPI shortest-path proximity, (4) Reactome pathway Jaccard, (5) `baselines/multiomic_baseline.py`.

### Statistical Analysis Plan
- Paired 1,000-resample stratified bootstrap 95% confidence intervals for AUPRC, AUROC, Balanced Accuracy, and Enrichment@K; paired bootstrap difference tests ($\Delta$ metric and two-sided $p$-value, $\alpha = 0.05$, Benjamini-Hochberg FDR across ablations).
- Epistemic blinding audit: Kendall's $\tau$ rank correlation, Spearman $\rho$, top-10/top-20 Jaccard overlap, and Wilcoxon signed-rank test on blinded vs. unblinded LLM scores.

## Timeline and Milestones (Target: ~90–100 min within 120 min limit)
- **Phase 0–1 (Planning & Setup)**: 10 min
- **Phase 2 (Metadata completion + Multi-modal Feature Pipeline on Slurm)**: 20 min
- **Phase 3 (Real GPU LLM Blinded Mechanistic Reasoning on Slurm)**: 15 min
- **Phase 4 (5-Iteration Modeling, Ablations, DANDELION Port on Slurm)**: 25 min
- **Phase 5 (Europe PMC Verification, Prospective Dossiers, Figures on Slurm)**: 15 min
- **Phase 6 (Strict Verification, `REPORT.md`, `README.md`, `STATE.md`)**: 15 min

## Potential Challenges & Contingencies
- **Compute node `/home` or network quirks**: Keep `.venv` and HuggingFace cache (`HF_HOME=$PWD/datasets/hf_cache`) inside the shared `/net/...` workspace (and git-ignored under `datasets/`). If a GPU node fails or HuggingFace download stalls, fall back cleanly to a smaller/faster instruct model (`Qwen/Qwen2.5-3B-Instruct`) or verify queue availability before submitting.
- **GEO microarray probe IDs (`GSE67472`, `GSE32924`)**: RNA-seq cohorts (`GSE158752`, `GSE121212`, `GSE157194`) already have direct gene symbols/Ensembl IDs; for Affymetrix microarrays (`GSE67472`, `GSE32924`), fetch the lightweight GPL570 probe-to-symbol table from NCBI GEO/MyGene once during setup, or rely primarily on the three clean RNA-seq cohorts if probe mapping is incomplete.
- **Small sample size for combination pairs**: Use strong regularization, compact order-invariant biological features, and target-disjoint CV so pair models do not memorize node identities.

## Success Criteria
1. `src/prioritizer.py` passes every protocol, determinism, offline-safety, and strict anti-leakage check in `scoring/interface.md`.
2. Outperforms `baselines/multiomic_baseline.py` and all single-modality baselines across all four task families (single-target AUPRC, zero-shot cross-disease transfer AUPRC, modulation-direction balanced accuracy, and synergy-pair AUPRC) in leak-free internal CV with bootstrap statistical validation.
3. Held-out positive controls (`SLC27A3`, `SCD`, `CHRM3`) are prioritized cleanly without training contamination, with opposite modulation directions (`SLC27A3`=Inhibit, `SCD`=Activate, `CHRM3`=Inhibit) accurately explained.
4. All 30 asthma DPGs, top novel asthma/AD single targets, and top synergistic target pairs are delivered with verified real Europe PMC PMIDs/DOIs, modulation directions, cell-type specificity, and concrete experimental validation assays.
