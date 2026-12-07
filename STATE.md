# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-12-04T22:41:17.903312Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/ai-guided-therapeutic-target-5a3b-agy`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
- **Phase completed**: `resource_finder` (Phase 1–4 literature review, staged resource verification, public multi-modal dataset collection, code repository cloning, Direction Budget pruning).
- **Environment**: Isolated `.venv` created via `uv` with `pyproject.toml` (`pypdf`, `requests`, `httpx`, `pandas`, `openpyxl`, `numpy`, `scipy`, `networkx`, `scikit-learn`, `pyarrow`, `tqdm`, `rdata`). Note: R is not installed locally; `rdata` verified to load `DANDELIONdev2` `.rda` fixtures directly in Python.
- **Key findings & verified evidence paths**:
  - **Staged local resource verified**: `datasets/local/asthma_DPG_trans_datasets_summary.xlsx` (30 asthma DPGs across HCT116 [15], Primary_CD4 [4], DGN [16], eQTLGen [13] + UKB WES M3.1 OR/p; 0/30 Bonferroni-significant alone; `ATP2A3`, `CISH`, `TAF6L` across all 4 cohorts). **Hold out `SLC27A3`, `SCD`, `CHRM3` as uncontaminated positive controls.** Exact Ensembl/HGNC mapping saved in `datasets/open_targets/dpg_symbol_to_ensembl.json` (verified `SCD -> ENSG00000099194` avoiding `SLC22A5` synonym collision; official aliases `C15orf48 -> COXFA4L3`, `FAM105A -> OTULINL`).
  - **Core Cell 2026 DANDELION paper deep-read**: `papers/fulltext/salamone2026_dandelion_asthma_cell.txt` (`PMC13496006`, PII `S0092-8674(26)00866-4`). Confirmed opposite-direction palmitoylation controls: `SLC27A3` KO protective / severe asthma upregulated (`GSE158752`) -> **Inhibit**; `SCD` KO pathogenic / downregulated -> **Activate**; `CHRM3` -> approved clinical antagonist despite WES OR=1.63.
  - **Literature**: 21 papers total (17 OA PDFs + 4 PMC full texts) in `papers/` + `literature_review.md`.
  - **Public multi-modal datasets validated** (`datasets/README.md`, excluded from git via `datasets/.gitignore`):
    - Open Targets v4 (`datasets/open_targets/`): Asthma `MONDO_0004979` (7,772 targets; 247 clinical targets, 34 approved; 204 inhibitory vs 52 activating; 13,152 evidences) & AD `MONDO_0004980` (4,526 targets; 126 clinical targets, 28 approved; 76 shared with Asthma, Jaccard=0.256; 5,166 evidences) + 5,882 target metadata (gnomAD/tractability/safety). **Leak-free rule**: strictly exclude `ds_clinical_precedence`, `dt_clinical`, `overall_score` from features.
    - NCBI GEO (`datasets/geo/`): `GSE158752` (IMSA severe asthma RNA-seq, $N=67$, `SLC27A3` upregulated), `GSE67472` (asthma airway, $N=105$), `GSE121212` (AD/psoriasis/healthy skin RNA-seq, $N=147$), `GSE157194` (AD paired skin RNA-seq, $N=166$), `GSE32924` (AD skin microarray).
    - HPA atlases (`datasets/hpa/`): 155 single-cell types, 30 Monaco immune subsets, 15 DICE subsets, 51 consensus tissues (30/30 DPGs present).
    - Interactome & pathways: STRING v12 physical PPI (`datasets/string/`, 19,699 proteins, 1.48M edges; 30/30 DPGs), Reactome human (`datasets/reactome/`, 2,843 pathways), ClinicalTrials.gov v2 combination trials (`datasets/clinical_trials/asthma_ad_combination_trials.csv`, 176 Phase 1–4 Asthma/AD trials).
  - **Repositories cloned** (`code/README.md`): `code/DANDELIONdev2` (mandatory), `code/epistemic-blinding`, `code/network-proximity-toolbox`, `code/TxGNN`.
- **Direction Budget (Top 3 kept; 3 pruned — full table in `resources.md` §7)**:
  - **KEEP D1 (20/20)**: Leak-free multimodal single-target prioritization & direction-of-modulation (Inhibit vs Activate) for Asthma & AD + cross-disease transfer, holding out `SLC27A3`, `SCD`, `CHRM3`.
  - **KEEP D2 (20/20)**: Dual-compartment (epithelial + immune) pathway & interactome synergistic target-pair discovery outperforming additive and Cheng (2019) $s_{AB}$ proximity baselines, evaluated on ClinicalTrials.gov/approved Asthma & AD combinations + DPG-anchored synergy.
  - **KEEP D3 (18/20)**: Epistemically blinded (`code/epistemic-blinding`) AI mechanistic reasoning & DPG dossier/combination hypothesis synthesis with A/B prior-contamination audit.
  - **PRUNED**: D4 (raw UKB/dbGaP Stage 1 GBAT recomputation — controlled access/R unavailable, 11/20), D5 (from-scratch PyTorch/DGL TxGNN on PrimeKG — heavy overhead/graph leakage risk, 12/20), D6 (multi-GB raw `.h5ad` re-clustering — redundant with HPA 155-cell + 5 GEO cohorts, 11/20).
- **Next phase (`experiment_runner`) concrete steps**:
  1. Build unified leak-free gene feature table for Asthma & AD integrating DPGs, Open Targets non-clinical genetics/DoE/tractability, GEO DE ($\log_2\text{FC}$, $p$), HPA epithelial/immune cell-type scores, and STRING/Reactome features (zeroing `clinical_precedence`/`overall_score`; holding out `SLC27A3`, `SCD`, `CHRM3`).
  2. Run Aim 1 single-target prioritization & direction-of-modulation benchmarks vs. single-modality baselines (GWAS L2G, WES burden, GEO DE, network proximity) with temporal splits, locus-grouped CV, and Asthma $\leftrightarrow$ AD transfer.
  3. Curate clean target-pair labels from `asthma_ad_combination_trials.csv` + Open Targets multi-target/approved combinations; benchmark Aim 2 dual-compartment synergy model vs. additive and Cheng (2019) Complementary Exposure ($z_{AD}, z_{BD}, s_{AB}$) under target-disjoint CV + Asthma $\leftrightarrow$ AD transfer + DPG-anchored novel synergy discovery.
  4. Run Aim 3 epistemically blinded vs. unblinded AI mechanistic reasoning audit and generate actionable DPG dossiers & combination hypotheses (optionally porting `DANDELIONdev2` Stage 2 DACT/MDACT/chain logic to Python verified against `toy_gene_example.rda`).
- **Unresolved uncertainty / caveats**: eQTLGen direct bulk mirror returned HTTP 503 (covered via staged local table's 13 eQTLGen asthma DPGs); Open Targets `gwas_credible_sets` evidences do not populate `direction_on_target` directly, so Aim 1b direction prediction should combine Open Targets `gene_burden`/`impc`/`eva` DoE + GEO case-control $\log_2\text{FC}$ direction + staged WES M3.1 OR + receptor/pathway/tractability features.
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
Update this section at the end of the `rule_maker` phase.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
- **Current phase**: `experiment_runner` — **COMPLETE** (All Phases 0–6 executed, verified on DSI Slurm, and documented).
- **Verified final deliverables**:
  - **Submission module (`scoring/interface.md`)**: `src/prioritizer.py` — strictly verified `ALL_CHECKS_PASSED` in `results/protocol_verification.json` (Slurm job `2359959`: 0 forbidden columns across `artifacts/features/`, 0 banned clinical/test file references, socket-blocked offline safety, `importlib.util` import, exact determinism, pair-order invariance, finite `[0,1]` direction bounds, zero disk side effects).
  - **Unbiased multi-modal feature store (`artifacts/features/`, 28 MB, 0 forbidden cols)**: `gene_features_asthma.parquet` (`20,830 × 219`), `gene_features_atopic_dermatitis.parquet` (`20,830 × 219`), `gene_info.parquet`, `pair_graph_cache.npz` (`9.26 MB`), `llm_blinded_features.parquet` (`2,444 × 13`), `feature_audit.json` (Slurm jobs `2359819` & `2359840`).
  - **Real GPU Epistemic Blinding & Cuccarese A/B Audit (Slurm job `2359840`, NVIDIA H200 `q001`, `Qwen/Qwen2.5-7B-Instruct`)**: `results/epistemic_blinding_audit.{json,csv}` (Kendall $\tau = 0.669$, 22.0% overall / 30.0% DPG direction flip rate, $-0.20$ unblinded fame penalty on `SLC27A3`). HuggingFace model cache (`32 GB`) cleaned immediately after job completion.
  - **`DANDELIONdev2` Stage 2 Python port**: `src/dandelion_port.py`, verified against `code/DANDELIONdev2/data/toy_gene_example.rda` (`results/dandelion_port_parity.json`, `results/dandelion_toy_mdact_pairs.csv`: 28 M-DACT pairs across 17/50 exposures; 17 DACT pairs across 10/50 exposures).
  - **Internal leak-free 5-iteration benchmarks, 10-variant modality ablations, & 1,000-resample paired bootstrap tests (Slurm jobs `2359839`, `2359860`, `2359873`, `2359898`)**: `results/ablation_results.json`, `results/metrics.json`, `results/autoresearch_iterations.json`, `results/cross_disease_scores.parquet`. All 4 core tasks beat `baselines/multiomic_baseline.py` (7/8 BH-FDR $q < 0.02$), with domain-invariant transfer (`drop_class_flags_on_transfer=True`) + blinded GPU LLM lifting zero-shot non-overlapping cross-disease transfer AUPRC to `0.1726` (Asthma→AD `0.2173` vs `0.1087` baseline, $q = 0.0133$).
  - **100%-Verified Europe PMC Prospective Dossiers (`results/dossier_verifiability_audit.json`: 99/99 verified PMIDs/DOIs)**: `results/dpg30_mechanistic_ranking.csv` (all 30 DPGs holding out `SLC27A3`, `SCD`, `CHRM3`), `results/novel_targets_asthma.csv`, `results/novel_targets_ad.csv`, `results/synergy_pairs_asthma.csv` (incl. 7 DPG-anchored pairs), `results/synergy_pairs_ad.csv`, `results/prospective_dossiers.md`, cached in `datasets/literature/europepmc_verified_citations.json`.
  - **6 Publication Figures (`figures/`, Slurm job `2359963`, visually inspected)**: `fig1_benchmark_pr_roc_ablations.png`, `fig2_dpg30_multiomic_heatmap.png`, `fig3_epistemic_blinding_audit.png`, `fig4_synergy_network_asthma_ad.png`, `fig5_cross_disease_transfer_landscape.png`, `fig6_autoresearch_iterations.png`.
  - **Frontier Blinded LLM Upgrade (`agy:Gemini 4 Neon (Low)`, Slurm jobs `2365216`, `2365321`, `2365358`)**: Upgraded `artifacts/features/llm_blinded_features.parquet` (2,444 anonymized profiles + 150-gene A/B audit, `0` fallbacks; prior `Qwen/Qwen2.5-7B-Instruct` features/audit archived as `*_qwen25_7b.*`), added `LLM_DERIVED_COLS` and gated Bayesian log-odds direction fusion (`beta_llm = 0.75`) in `src/prioritizer.py`. Head-to-head (`results/ablation_results.json`): `agy` outperforms both `no-LLM` and `Qwen2.5-7B` on single-target AUPRC (`0.5583` vs. `0.5481` / `0.5448`; AD `0.5217`, $p = 0.020$ vs. `no-LLM`, $p = 0.002$ vs. `Qwen2.5-7B`), no-lit single-target (`0.5031` vs. `0.4881` / `0.4950`), modulation-direction balanced accuracy (`0.8688` vs. `0.8623` / `0.8496`), 5-seed hard target-disjoint synergy (`0.8279` vs. `0.8254` / `0.8270`), held-out DPG mean percentile (`0.7178`, `SLC27A3` `30.9%`), and achieves **3/3 held-out positive-control directions** (`SLC27A3` `0.971` Inh, `SCD` `0.423` Act, `CHRM3` `0.745` Inh). Epistemic blinding A/B audit (`results/epistemic_blinding_audit.json`): $\tau = 0.806, \rho = 0.936$, `10.0%` overall / `0.0%` DPG direction flips, parametric fame-bias double dissociation (`DPG` $\Delta = -0.055, p = 0.0013$ vs. `Asthma_Top` $\Delta = +0.021, p = 0.0024$).
  - **Freshly Regenerated Deliverables & Documentation**: `results/protocol_verification.json` (`ALL_CHECKS_PASSED`), `results/metrics.json`, `results/ablation_results.json`, `results/dpg30_mechanistic_ranking.csv`, `results/novel_targets_{asthma,ad}.csv`, `results/synergy_pairs_{asthma,ad}.csv`, `results/prospective_dossiers.md` (`98.0%` verified Europe PMC citations in `results/dossier_verifiability_audit.json`), all 6 `figures/*.png`, `REPORT.md`, `clinical_finding.md`, `README.md`, and `STATE.md`.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
- **Sealed Evaluation (`scoring/results.json`, post-`agy` upgrade, `overall_satisfied = true`, `leakage_violations = []`, `83.284s`)**:
  - `single_target_auprc`: `0.55171` (target `0.22`, baseline `0.155733`, Asthma `0.6583` / AD `0.4451`)
  - `cross_disease_transfer_auprc`: `0.125236` (target `0.12`, baseline `0.085795`, A→AD `0.1353` / AD→A `0.1152`)
  - `modulation_direction_balanced_accuracy`: `0.864087` (target `0.78`, baseline `0.699688`, Asthma `0.8571` / AD `0.8710`, `held_out_control_direction_hits = "3/3"` vs. baseline `"1/3"`)
  - `synergy_pair_auprc`: `0.542306` (target `0.45`, baseline `0.32977`, Asthma `0.5529` / AD `0.5317`)
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
