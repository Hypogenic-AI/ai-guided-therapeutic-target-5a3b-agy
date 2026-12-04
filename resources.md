# Resources Catalog & Direction Budget

## 1. Summary

This catalog documents all verified local resources, downloaded papers, public multi-modal genomics datasets, and cloned code repositories assembled for **AI-Guided Therapeutic Target Prioritization and Synergistic Combination Discovery for Asthma and Atopic Dermatitis**. All downloads have been integrity-checked and validated against our staged local asthma DPG table and HGNC/Ensembl identifiers.

---

## 2. Staged Local Resources *(Mandated — Verified Intact)*

| Resource | Path | Size / Structure | Usage & Constraints |
|----------|------|------------------|---------------------|
| **Asthma DPG Trans-Regulatory Table** | `datasets/local/asthma_DPG_trans_datasets_summary.xlsx` | 8.2 KB; 3 sheets (`DPGs`: 30×8, `Dataset_summary`: 4×3, `Notes`: 17×2) | Primary table of **30 asthma DPGs** across 4 trans-regulatory datasets (`HCT116`: 15, `Primary_CD4`: 4, `DGN`: 16, `eQTLGen`: 13) with UKB WES M3.1 burden $p$-values & ORs. **Hold out `SLC27A3`, `SCD`, `CHRM3` as uncontaminated positive controls.** Verified 30/30 Ensembl IDs in `datasets/open_targets/dpg_symbol_to_ensembl.json` (aliases: `C15orf48->COXFA4L3`, `FAM105A->OTULINL`; disambiguated `SCD->ENSG00000099194`). |

---

## 3. Papers & Full-Text Articles

Total gathered: **17 PDFs + 4 NCBI PMC full-text XML-extracted articles (21 papers total)**. See `papers/README.md` for complete bibliographic details.

| Paper | Authors | Year | File | Key Role |
|-------|---------|------|------|----------|
| Trans-regulatory gene mapping prioritizes disease drivers in asthma (*Cell*, PII `S0092-8674(26)00866-4`) | Salamone, Tian, Qi, Tan, ..., Liu, Nóbrega, Liu | 2026 | `papers/fulltext/salamone2026_dandelion_asthma_cell.txt` | **User-specified core paper (deep read)**: DANDELION method, asthma DPGs, CRISPR & mouse validation (`SLC27A3`, `SCD`), IMSA `GSE158752` |
| Refining the impact of genetic evidence on clinical success (*Nature*) | Minikel, Painter, Dong, Nelson | 2024 | `papers/minikel2024_genetic_evidence_clinical_success.pdf` | 2.6× clinical RS from genetics (>3× respiratory), L2G share scaling, `CHRM3` symptom-target insight |
| Open Targets Platform: facilitating therapeutic hypotheses building (*NAR*) | Buniello, Süveges, ..., Ochoa | 2025 | `papers/fulltext/buniello2025_open_targets_platform.txt` | Direction of Effect (DoE), Target Prioritisation (tractability/safety), LLM literature summarization |
| Network-based prediction of drug combinations (*Nature Comms*) | Cheng, Kovács, Barabási | 2019 | `papers/cheng2019_network_drug_combinations.pdf` | Complementary Exposure ($z_{AD}<0, z_{BD}<0, s_{AB}\ge 0$) network synergy baseline |
| Network-based in silico drug efficacy screening (*Nature Comms*) | Guney, Menche, Vidal, Barabási | 2016 | `papers/guney2016_network_drug_efficacy.pdf` | Degree-preserving interactome proximity $z$-score baseline |
| Open Targets Genetics L2G (*Nature Genetics*) | Mountjoy et al. | 2021 | `papers/mountjoy2021_open_targets_l2g.pdf` | GWAS credible-set causal gene prioritization baseline |
| GBAT: gene-based trans-eQTL mapping (*Genome Biology*) | Liu et al. | 2020 | `papers/liu2020_gbat_trans_eqtl.pdf` | Stage 1 of `DANDELIONdev2` (cvBLUP trans mapping) |
| DACT causal mediation test (*JASA*) | Liu et al. | 2022 | `papers/fulltext/liu2022_dact_mediation.txt` | Stage 2 DANDELION composite-null mediation math |
| eQTLGen cis- and trans-eQTLs (*Nature Genetics*) | Võsa et al. | 2021 | `papers/vosa2021_eqtlgen_trans_eqtl.pdf` | Blood trans-eQTL resource ($N=31,684$) |
| UK Biobank 454,787 WES (*Nature*) | Backman et al. | 2021 | `papers/backman2021_ukb_exome_sequencing.pdf` | UKB WES M3.1 rare-variant burden source |
| Multi-ancestry AD GWAS (*Nature Comms*) | Budu-Aggrey et al. | 2023 | `papers/budu_aggrey2023_atopic_dermatitis_gwas.pdf` | AD genetics & systemic immune overlap with asthma |
| Asthma immune-pathway GWAS (*Nature Comms*) | Han et al. | 2020 | `papers/han2020_asthma_ukb_gwas.pdf` | UKB+TAGC asthma GWAS & asthma-AD genetic correlation |
| Human Lung Cell Atlas (*Nature Medicine*) | Sikkema et al. | 2023 | `papers/sikkema2023_human_lung_cell_atlas.pdf` | Single-cell lung reference used for DPG cell-type mapping |
| Inflammatory skin disease single-cell atlas (*Science*) | Reynolds et al. | 2021 | `papers/fulltext/reynolds2021_ad_skin_singlecell.txt` | AD skin single-cell biology (keratinocytes + immune) |
| Multimodal gene prioritization in asthma (*medRxiv*) | Huang, Ragsac, ..., Amariuta | 2026 | `papers/huang2026_multimodal_asthma_prioritization.pdf` | Nonlinear GWAS + bulk/sc-eQTL asthma prioritization |
| Emerging biologic therapies in AD (*Drugs*) | Alvarenga, Bieber, Torres | 2024 | `papers/alvarenga2024_biologics_atopic_dermatitis.pdf` | Clinical AD biologic & dual-target landscape |
| TxGNN zero-shot drug repurposing (*Nature Medicine*) | Huang, Chandak, ..., Zitnik | 2024 | `papers/huang2024_txgnn_drug_repurposing.pdf` | Zero-shot KG cross-disease transfer baseline |
| Epistemic Blinding (`arXiv:2604.06013`) | Cuccarese | 2026 | `papers/arxiv2604_06013_epistemic_blinding_llm_contamination.pdf` | Inference-time blinding protocol to audit LLM prior contamination |
| G2DR target prioritization (`arXiv:2603.20346`) | Muneeb & Ascher | 2026 | `papers/arxiv2603_20346_g2dr_target_prioritization.pdf` | Genotype-first target ranking & directionality filtering |
| Proteogenomic clinical success (*medRxiv*) | Karim et al. | 2026 | `papers/karim2026_proteogenomic_clinical_success.pdf` | Proteogenomic directionality & clinical success |
| Evidence-based KBs from full-text literature (`arXiv:2603.28325`) | — | 2026 | `papers/arxiv2603_28325_literature_biomedical_reasoning.pdf` | Grounded biomedical reasoning from literature |

---

## 4. Datasets

Total: **1 staged local dataset + 6 public multi-modal dataset collections (20 verified data files)**. See `datasets/README.md` for full download & reproduction instructions.

| Dataset | Source | Scale & Key Metrics | Location | Primary Role |
|---------|--------|---------------------|----------|--------------|
| **Staged Asthma DPGs** | Local staged Excel | 30 DPGs × 4 trans datasets + UKB WES M3.1 OR/p | `datasets/local/asthma_DPG_trans_datasets_summary.xlsx` | Aim 1 DPG features, held-out controls (`SLC27A3`, `SCD`, `CHRM3`), Aim 2 DPG-anchored synergy |
| **Open Targets Platform v4 (Asthma & AD)** | Open Targets GraphQL API v4 | Asthma (`MONDO_0004979`): 7,772 targets, 247 clinical targets (34 approved), 13,152 evidences; AD (`MONDO_0004980`): 4,526 targets, 126 clinical targets (28 approved; 76 shared), 5,166 evidences; 5,882 target metadata (56 cols) | `datasets/open_targets/` | Leak-free genetic/functional features, clinical target labels, **direction of modulation (`action_type`)**, temporal splits, tractability/safety |
| **NCBI GEO Asthma & AD Transcriptomics** | NCBI GEO FTP | `GSE158752` (IMSA severe asthma RNA-seq, $N=67$), `GSE67472` (asthma airway, $N=105$), `GSE121212` (AD skin RNA-seq, $N=147$), `GSE157194` (AD paired skin RNA-seq, $N=166$), `GSE32924` (AD skin, microarray) | `datasets/geo/` | Disease-specific differential expression ($\log_2\text{FC}$, $p$-value, direction), co-expression, cross-disease transcriptional concordance |
| **HPA Single-Cell & Immune Atlases** | Human Protein Atlas v24+ | 20,151 genes × 155 single-cell types (AT2, ciliated, club, basal, keratinocytes, Langerhans, macrophages, T/NK/mast), 30 Monaco immune subsets (Th2, eosinophils, basophils), 15 DICE subsets, 51 consensus tissues | `datasets/hpa/` | Cell-type-specific expression (epithelial vs. immune axes), cell-type complementarity in Aim 2, tissue selectivity/safety |
| **STRING v12.0 Physical PPI** | STRING v12.0 | 19,699 proteins, 1,477,610 physical edges (421,334 score $\ge 400$; 173,038 score $\ge 700$); 30/30 DPGs mapped | `datasets/string/` | Network proximity ($z_{AD}$), Cheng et al. (2019) complementary separation ($s_{AB}$), network propagation/diffusion |
| **Reactome Human Pathways** | Reactome | 181,219 human Ensembl–pathway pairs; 13,193 genes across 2,843 pathways | `datasets/reactome/` | Complementary vs. convergent immune/epithelial pathway features & mechanistic interpretation |
| **ClinicalTrials.gov v2 Combinations** | ClinicalTrials.gov REST API v2 | 176 Phase 1–4 combination/dual/bispecific trials (86 Asthma, 90 AD) | `datasets/clinical_trials/asthma_ad_combination_trials.csv` | Aim 2 clinical drug/target combination validation benchmark |

---

## 5. Code Repositories

Total: **1 mandatory user-specified repository + 3 supporting baseline repositories**. See `code/README.md` for details.

| Repository | URL | Location | Role |
|------------|-----|----------|------|
| **DANDELIONdev2** *(Mandatory)* | `https://github.com/hmutanqilong/DANDELIONdev2` | `code/DANDELIONdev2/` | Reference Stage 1 GBAT + Stage 2 DANDELION (DACT/MDACT, annotation, `find_gene_chain`); `.rda` fixtures verified readable in Python via `rdata`; port Stage 2 logic to Python as needed (no local R) |
| **Epistemic Blinding** | `https://github.com/mcuccarese/epistemic-blinding` | `code/epistemic-blinding/` | Inference-time entity anonymization (`Gene_001`) + A/B fame-bias audit for leak-free AI/LLM reasoning |
| **Network Proximity Toolbox** | `https://github.com/emreg00/toolbox` | `code/network-proximity-toolbox/` | Reference Guney (2016) / Barabási-lab network proximity $z$-score baseline |
| **TxGNN** | `https://github.com/mims-harvard/TxGNN` | `code/TxGNN/` | Reference zero-shot KG drug repurposing architecture & cross-disease split design |

---

## 6. Resource Gathering Notes & Workarounds

- **Paper-finder fallback**: Local `paper-finder` service at `localhost:8000` was not running; used official OpenAlex API, arXiv API, direct open-access publisher PDFs (Nature/Springer/medRxiv), and official NCBI E-utilities PMC XML (`efetch`) for PMC articles behind web WAFs (including complete full text of Salamone et al. 2026 *Cell* `PMC13496006` and Buniello et al. 2025 *NAR* `PMC11701534`).
- **Critical gene-ID validation catch**: Naive symbol resolution mapped `SCD` to `SLC22A5` (via disease acronym synonym "Systemic Carnitine Deficiency"). Fixed by requiring exact `approvedSymbol` matching (`SCD -> ENSG00000099194`) and explicitly documenting official HGNC aliases (`C15orf48 -> COXFA4L3`, `FAM105A -> OTULINL`).
- **eQTLGen bulk file 503**: Direct Molgenis trans-eQTL bulk mirror returned HTTP 503 during probing; however, eQTLGen asthma DPGs are already incorporated directly in the staged local table (`datasets/local/asthma_DPG_trans_datasets_summary.xlsx`, 13 eQTLGen DPGs), and `DANDELIONdev2` ships `toy_gene_example.rda` & `toy_snp_example.rda` for Stage 2 Python port verification.
- **Single-cell storage optimization**: Full multi-GB HLCA `.h5ad` was avoided in favor of compact, genome-wide HPA 155-cell-type single-cell (`16.4 MB`) + Monaco 30-immune-subset (`5.0 MB`) + DICE 15-immune-subset (`1.6 MB`) atlases, preserving full airway epithelial (AT2, ciliated, club, basal), skin (keratinocytes, Langerhans), and Th2/eosinophil/basophil resolution while running in seconds.

---

## 7. Direction Budget (Phase 1 Enumeration & Pruning)

To focus experimentation on the highest-yield hypotheses within the compute/time budget, we enumerated 6 plausible research directions and scored each on a 1–5 scale across **Literature Evidence**, **Hypothesis Relevance**, **Expected Information Gain**, and **Implementation Feasibility** (max 20):

| # | Research Direction | Lit. Evid. | Hyp. Rel. | Info Gain | Feasib. | Total | Decision |
|---|--------------------|------------|-----------|-----------|---------|-------|----------|
| **D1** | **Leak-Free Multimodal Single-Target Prioritization & Direction-of-Modulation Modeling (Asthma & AD + Cross-Disease Transfer)**: Integrate DANDELION DPGs, Open Targets non-clinical genetics (GWAS L2G, WES burden, IMPC), 5 GEO DE cohorts, HPA 155-cell/immune atlases, STRING v12 network diffusion, and gnomAD/tractability under strict leak-free splits (dropping `clinical_precedence`, temporal & locus-grouped CV, Asthma $\leftrightarrow$ AD transfer, holding out `SLC27A3`, `SCD`, `CHRM3`), paired with a dedicated **Direction-of-Modulation classifier** (Inhibit vs. Activate) combining genetic LoF direction, GEO DE direction, Open Targets DoE, and receptor/pathway features. | 5 | 5 | 5 | 5 | **20/20** | **KEEP (Rank 1)** |
| **D2** | **Dual-Compartment Pathway & Interactome Synergistic Target-Pair Discovery (Aim 2)**: Go beyond Cheng et al. (2019) PPI Complementary Exposure ($z_{AD}<0, z_{BD}<0, s_{AB}\ge 0$) and additive single-target baselines by modeling **immune–epithelial cell-type complementarity** (HPA single-cell/Th2 + epithelial axes), **Reactome pathway divergence/convergence**, **transcriptional anti-redundancy** (GEO co-expression/residual disease coverage), **direction-of-modulation compatibility**, and **DPG-anchored trans-regulatory synergy**; evaluate under strict target-disjoint CV against 176 ClinicalTrials.gov Asthma/AD combination trials + approved dual therapies, plus cross-disease transfer (Asthma $\leftrightarrow$ AD). | 5 | 5 | 5 | 5 | **20/20** | **KEEP (Rank 2)** |
| **D3** | **Epistemically Blinded AI Mechanistic Reasoning & DPG Dossier Generation**: Implement an auditable AI reasoning layer grounded in structured multi-modal evidence dossiers (DPG trans-networks, GEO DE, HPA cell-type specificity, STRING/Reactome links, Open Targets DoE) using **Epistemic Blinding** (`code/epistemic-blinding`: `Gene_001` anonymization vs. unblinded A/B audit) to test whether mechanistic reasoning improves direction-of-modulation accuracy (especially subtle cases like `SLC27A3`/`SCD`/`CHRM3`) and generates experimentally actionable combination hypotheses without parametric memorization leakage. | 4 | 5 | 5 | 4 | **18/20** | **KEEP (Rank 3)** |
| D4 | *Full End-to-End Stage 1 GBAT Genotype-to-Trans-eQTL Recomputation from dbGaP/UKB Raw Genotypes* | 4 | 3 | 3 | 1 | 11/20 | **PRUNED** — Raw individual-level UKB/dbGaP genotypes require controlled-access institutional approval and R/PLINK compute; staged DPGs already provide the authoritative pooled trans-regulatory output across 4 cohorts. (Only lightweight Python porting of Stage 2 DACT/M-DACT from `DANDELIONdev2` is needed if testing mediation scoring.) |
| D5 | *Training a Full Deep Heterogeneous GNN (TxGNN / DGL) from Scratch on PrimeKG* | 4 | 3 | 3 | 2 | 12/20 | **PRUNED** — Heavy PyTorch/DGL overhead and known risk of drug-indication graph leakage across closely related allergic diseases; interpretable graph features (personalized PageRank/RWR, shortest-path proximity $z$, separation $s_{AB}$, node2vec/spectral embeddings on STRING + Reactome) yield cleaner, leak-free baselines and higher biological interpretability. |
| D6 | *Raw Multi-Gigabyte Single-Cell `.h5ad` Re-clustering & De Novo Trajectory Inference (Full HLCA + Skin Atlases)* | 4 | 3 | 2 | 2 | 11/20 | **PRUNED** — Downloading and re-clustering 15+ GB `.h5ad` files adds heavy I/O overhead without improving gene-level target prioritization over our validated HPA 155-cell-type + Monaco 30-immune-subset + DICE atlases combined with 5 disease-vs-healthy GEO bulk RNA-seq cohorts. |

**Committed Top-3 Research Directions**: **D1** (Leak-Free Multimodal Target Prioritization & Direction of Modulation), **D2** (Dual-Compartment Pathway & Interactome Synergistic Pair Discovery + Asthma$\leftrightarrow$AD Transfer), and **D3** (Epistemically Blinded AI Mechanistic Reasoning & Actionable Dossier/Combination Synthesis).
