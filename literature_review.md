# Literature Review: AI-Guided Therapeutic Target Prioritization and Synergistic Combination Discovery for Asthma and Atopic Dermatitis

## 1. Research Area Overview

Drug discovery remains bottlenecked by ~90% clinical attrition, driven primarily by lack of efficacy (~50–60%) and target-related safety liabilities (Buniello et al., 2025; Minikel et al., 2024). Retrospective analyses across >29,000 target–indication pairs establish that human genetic evidence increases Phase I-to-approval relative success (RS) by **2.6-fold** overall and **>3-fold in respiratory diseases** (Minikel et al., 2024). Yet standard GWAS and rare-variant whole-exome sequencing (WES) face complementary blind spots: GWAS variants mostly map to common, small-effect **disease-distal** loci rather than central disease effectors, while WES burden tests remain underpowered for highly constrained genes (Salamone et al., 2026; Backman et al., 2021).

Meanwhile, allergic inflammatory diseases—specifically **asthma** and **atopic dermatitis (AD)**—share substantial polygenic heritability, overlapping Type 2 immune axes (`IL4R`, `IL13`, `TSLP`, `IL33`, `STAT6`, `JAK1`/`TYK2`), and epithelial barrier defects (`FLG`, `POSTN`, airway/skin barrier remodeling), yet monotherapy biologics achieve complete disease control in only a subset of patients (Ferreira et al., 2017; Budu-Aggrey et al., 2023; Alvarenga et al., 2024). Translating multi-modal human genetics into both (i) **direction-aware single-target prioritization** (inhibition vs. activation) and (ii) **mechanistically synergistic target combinations** requires integrating trans-regulatory disease-proximal gene (DPG) mapping, cell-type-specific functional genomics, interactome topology, and auditable, leak-free AI reasoning.

---

## 2. Key Papers

### 2.1 Trans-Regulatory Disease-Proximal Genes (DANDELION Ecosystem)

#### 1. Trans-regulatory gene mapping prioritizes disease drivers in asthma (Salamone et al., 2026, *Cell*) *(User-Specified Core Paper)*
- **Authors**: I. M. Salamone, P. Tian, Z. Qi, ..., Q. Tan, ..., X. He, D. Vercelli, C. Ober, H. Lin, Z. Liu, M. A. Nóbrega, X. Liu (PMCID: `PMC13496006`, DOI: `10.1016/j.cell.2026.07.034`)
- **Key Contribution**: Introduces **DANDELION**, a mediation-inspired framework combining trans-regulatory associations ($X \to M$) from disease-relevant tissues with UK Biobank WES burden statistics ($M \to Y$; Backman et al. 2021 M3.1 mask: pLoF + deleterious missense, MAF < 1%) via the Divide-Aggregate Composite-null Test (**DACT**; Liu et al., 2022) at per-exposure FDR (5% eQTLGen, 10% DGN).
- **Methodology & Key Results**:
  - Applied to asthma (UKB WES: 61,807 cases, 313,658 controls), conventional WES burden detects only 2 Bonferroni-significant genes (`FLG`, `IL33`), whereas DANDELION nominates 21 DPGs from DGN ($N=913$, GBAT) + eQTLGen ($N=31,684$, SNP-mode) — expanded to **30 pooled DPGs** across HCT116, Primary CD4+ Perturb-seq, DGN, and eQTLGen in our staged dataset (`datasets/local/asthma_DPG_trans_datasets_summary.xlsx`).
  - **Experimental Validation**: In arrayed CRISPR screens in 16HBE bronchial epithelial cells, **71.4% (10/14)** of DPGs altered epithelial barrier integrity (TEER) vs. 56.7% fine-mapped GWAS genes, 14% distal genes, and 11.1% random controls. In primary human Th2 pooled CRISPR screens, **42.1% (8/19)** of DPGs altered IL-13 production vs. 23.3% GWAS genes (top protective depletion: `SLC27A3`, `TAP1`; top pathogenic enrichment: `SMPD4`).
  - **Opposite-Direction Mechanistic Proof**: Two DPGs act oppositely on protein palmitoylation substrate availability (palmitoyl-CoA): `SLC27A3` (acyl-CoA synthetase + fatty acid transporter; UKB WES OR = 0.872, upregulated in severe asthma bronchial brushings `GSE158752`) promotes arachidonic acid uptake and STAT3 palmitoylation/phosphorylation—its knockout **protects** against eosinophilia and airway remodeling in *Alternaria* mice (**inhibit**). Conversely, `SCD` (stearoyl-CoA desaturase; pLI = 1, UKB WES OR = 1.370, downregulated in asthmatic bronchial epithelium) depletes palmitoyl-CoA—`Scd1-/-` **exacerbates** allergic airway inflammation (**activate/restore**).
  - **Trans Subnetworks & Cell Types**: `IKZF1` co-regulates `FAM105A` (`OTULINL`), `SLC27A3`, and `ATP2A3`; the `PKN3` atopic asthma locus trans-regulates `SCD` and `MMP8`. In HLCA (Sikkema et al., 2023), DPGs peak in alveolar type 2 (AT2), secretory, and basal epithelial cells alongside macrophages, T cells, and NK cells.
- **Code Available**: `code/DANDELIONdev2` (updated v0.2.0 R/C++ package adding Stage 1 GBAT + calibrated M-DACT via HDMT + `find_gene_chain()`).
- **Relevance**: Provides our primary staged DPG dataset, our three held-out positive controls (`SLC27A3`, `SCD`, `CHRM3`), and direct motivation for predicting both target priority and **direction of modulation** from multi-modal evidence.

#### 2. GBAT (Liu et al., 2020, *Genome Biology*) & DACT (Liu et al., 2022, *JASA*) & eQTLGen (Võsa et al., 2021, *Nature Genetics*) & UKB WES (Backman et al., 2021, *Nature*)
- **Key Contributions**: Provide the statistical building blocks of DANDELION: cross-validated BLUP cis-expression prediction for gene-based trans-eQTL mapping (GBAT), composite-null mediation testing (DACT/M-DACT), blood trans-eQTL summary statistics ($N=31,684$, eQTLGen), and exome-wide rare-variant burden statistics across 454,787 UK Biobank participants (Backman et al., 2021).

### 2.2 Genetic Evidence, Open Targets & Direction of Modulation

#### 3. Refining the impact of genetic evidence on clinical success (Minikel et al., 2024, *Nature*)
- **Authors**: E. V. Minikel, J. L. Painter, C. C. Dong, M. R. Nelson
- **Key Findings**: Across 29,476 monotherapy target–indication pairs, germline genetic support yields RS = **2.6×** (OMIM RS = 3.7×; respiratory RS > 3×). Crucially, RS increases monotonically with **causal-gene assignment confidence** (Open Targets L2G share) rather than variant effect size, MAF, or discovery year. Distinguishes disease-modifying targets (high genetic support, few similar indications) from broad symptom-managing targets like **`CHRM3`** (low GWAS support, many approved indications — explaining why `CHRM3` is a crucial stress test alongside `SLC27A3` and `SCD`!).

#### 4. Open Targets Platform: facilitating therapeutic hypotheses building (Buniello et al., 2025, *NAR*) & L2G (Mountjoy et al., 2021, *Nature Genetics*)
- **Key Findings**: Introduces systematic **Direction of Effect (DoE)** assessments (2.3M assessments across 8 sources mapping LoF/GoF × Risk/Protect -> Inhibitor vs. Agonist), a **Target Prioritisation** framework (precedence, tractability, doability, safety/gnomAD/DepMap), and LLM-assisted literature summarization. Mountjoy et al. (2021) introduce the Locus-to-Gene (L2G) gradient-boosted causal gene model from GWAS credible sets + QTL colocalization.

#### 5. G2DR (Muneeb & Ascher, 2026, *Briefings in Bioinformatics* / `arXiv:2603.20346`) & Proteogenomic Clinical Success (Karim et al., 2026, *medRxiv*)
- **Key Findings**: G2DR demonstrates genetics-first multi-modal target prioritization (imputed expression + STRING network + druggability + **directionality filtering**) evaluated under leak-free cross-validation (ROC-AUC 0.775, PR-AUC 0.475). Karim et al. (2026) quantify the incremental predictive value and direction concordance of cis-pQTLs for clinical target approval.

### 2.3 Network Medicine & Synergistic Drug Combinations

#### 6. Network-based prediction of drug combinations (Cheng, Kovács & Barabási, 2019, *Nature Communications*) & Network Proximity (Guney et al., 2016, *Nature Communications*)
- **Key Findings**: Classifies all drug-pair–disease configurations in the human PPI interactome into 6 topological classes using drug–disease proximity $z_{AD}, z_{BD}$ (Guney et al., 2016) and drug–drug separation $s_{AB} = \langle d_{AB} \rangle - \frac{\langle d_{AA} \rangle + \langle d_{BB} \rangle}{2}$. Proves that **only Complementary Exposure ($z_{AD} < 0$, $z_{BD} < 0$, $s_{AB} \ge 0$)** significantly enriches clinically efficacious drug combinations ($P < 10^{-4}$), whereas **Overlapping Exposure ($s_{AB} < 0$)** yields no efficacy gain over monotherapy and significantly increases adverse drug interactions ($P < 10^{-4}$). However, simple network proximity achieves modest ranking accuracy on its own (AUC = 0.589), leaving major room for improvement by integrating genetics, direction of modulation, cell-type complementarity (immune + epithelial), and pathway convergence.

### 2.4 Asthma & Atopic Dermatitis Genetics, Single-Cell Atlases & Multimodal AI

#### 7. Shared Allergic Genetics & Multi-Ancestry GWAS (Ferreira et al., 2017, *Nature Genetics*; Han et al., 2020, *Nature Comms*; Budu-Aggrey et al., 2023, *Nature Comms*; Huang et al., 2026, *medRxiv*)
- **Key Findings**: Asthma and AD exhibit high genetic correlation with shared immune regulatory loci (IL4/IL13/STAT6/TSLP/FLG/IKZF1/CD200R1/TYK2). Budu-Aggrey et al. (2023) map 91 AD loci highlighting systemic immune regulation alongside epidermal barrier dysfunction. Huang et al. (2026) integrate asthma GWAS + GTEx + OneK1K single-cell eQTLs and show nonlinear multimodal models outperform single-modality baselines (+0.041 to +0.118 AUC).

#### 8. Single-Cell Atlases & Clinical Landscape (Sikkema et al., 2023, *Nature Medicine* HLCA; Reynolds et al., 2021, *Science* AD Skin Atlas; Alvarenga et al., 2024, *Drugs*)
- **Key Findings**: HLCA (>2.4M lung cells) and Reynolds et al. (inflammatory skin atlas) establish that both asthma and AD are dual-compartment diseases involving **epithelial barrier/alarmin cells** (AT2/secretory/basal airway epithelium; basal/suprabasal keratinocytes) coupled to **immune effector programs** (Th2, ILC2, macrophages, mast cells, eosinophils). Emerging AD/asthma clinical pipelines actively pursue dual-pathway targeting (e.g., IL-13 + TSLP bispecific lunsekimig, IL-4R + IL-33, IL-13 + OX40L, JAK1 + PDE4).

#### 9. AI/LLM Reasoning & Leak-Free Auditing (Huang et al., 2024, *Nature Medicine* TxGNN; Cuccarese, 2026, `arXiv:2604.06013`)
- **Key Findings**: TxGNN demonstrates zero-shot cross-disease repurposing on heterogeneous biomedical knowledge graphs. Crucially, Cuccarese (2026) proves that unblinded LLMs silently mix parametric fame priors with supplied features (shifting 16% of top-20 oncology targets) and introduces **Epistemic Blinding** (`Gene_001` anonymization + A/B audit) to enforce genuine data-driven reasoning.

---

## 3. Common Methodologies, Standard Baselines & Evaluation Metrics

| Task | Standard Baselines | Primary Evaluation Metrics | Leak-Free Safeguards |
|------|-------------------|---------------------------|----------------------|
| **Aim 1a: Single-Target Prioritization** | (1) GWAS L2G only; (2) WES burden only; (3) GEO DE $|\log_2\text{FC}|$ only; (4) Network proximity $z$-score (Guney 2016); (5) Open Targets genetic-only score; (6) Linear vs. GBDT/RF multimodal fusion | AUROC, AUPRC (PR-AUC), Enrichment / Recall@K ($K=20, 50, 100$), Relative Success across phases (Phase 1 -> Approval), held-out control rank (`SLC27A3`, `SCD`, `CHRM3`) | **Strict removal** of `ds_clinical_precedence`, `dt_clinical`, `overall_score`, and clinical drug targets from features; temporal split by `earliest_trial_year`; locus/chromosome-block CV; epistemic blinding for LLM reasoning |
| **Aim 1b: Direction of Modulation (Inhibit vs. Activate)** | (1) Majority class (Inhibit); (2) Genetic LoF OR sign alone (`OR<1` -> inhibit, `OR>1` -> activate); (3) GEO DE sign alone (upregulated -> inhibit); (4) Open Targets DoE rule baseline | Balanced Accuracy, Macro-F1, AUROC, Matthews Correlation Coefficient (MCC), exact accuracy on held-out controls (`SLC27A3`=Inhibit, `SCD`=Activate, `CHRM3`=Inhibit) | Hold out drug `action_type` completely; evaluate on single-MOA approved & clinical drugs (Asthma: 204 Inhibit / 52 Activate; AD: 86 Inhibit / 37 Activate) |
| **Aim 2: Synergistic Target Pair Discovery & Cross-Disease Transfer** | (1) Additive single-target score ($S_A + S_B$); (2) Multiplicative ($S_A \cdot S_B$); (3) Cheng et al. (2019) Complementary Exposure ($z_{AD}<0, z_{BD}<0, s_{AB} \ge 0$); (4) Pathway overlap / Jaccard baseline | Pair-level AUROC, AUPRC, Precision@K / Hits@K against clinically tested & approved Asthma/AD combinations; cross-disease transfer (train Asthma -> test AD & vice versa); DPG-anchored synergy plausibility | Target-disjoint / drug-disjoint CV splits (prevent pair leakage when target A appears in both train and test!); exclude clinical co-occurrence from features |

---

## 4. Gaps & Opportunities

1. **Disconnection between trans-regulatory DPGs and translational target prioritization**: Existing prioritization frameworks rely almost exclusively on cis-GWAS (L2G) and rare-variant burden, missing constrained trans-regulated drivers (`SLC27A3`, `SCD`, `ATP2A3`, `CISH`, `TAF6L` — 12/30 asthma DPGs are completely absent from Open Targets asthma associations!).
2. **Neglect of Direction of Modulation (Inhibition vs. Activation)**: Most target ranking papers optimize binary target-disease association, ignoring modulation direction—yet inhibiting a protective-LoF vs. pathogenic-LoF gene (`SLC27A3` vs. `SCD`) produces diametrically opposite in vivo outcomes, and receptor pharmacology (`CHRM3`) shows genetic direction alone can be misleading without expression/cell-type/mechanistic context.
3. **Lack of genetics- and cell-type-grounded synergy discovery in inflammatory diseases**: Drug synergy ML has overwhelmingly focused on oncology cell-line viability screens (DrugComb), whereas non-oncology allergic disease combinations rely on intuition or simple PPI proximity ($s_{AB}$, AUC ~0.59). Integrating **dual-compartment complementarity (epithelial barrier + immune effector)**, Reactome pathway convergence, direction-of-modulation compatibility, and trans-DPG anchoring directly fills this gap.
4. **Unaudited LLM contamination**: Prior AI-guided target discovery works rarely separate genuine multi-modal data reasoning from memorized training knowledge. Applying **Epistemic Blinding** (Cuccarese, 2026) and holding out `SLC27A3`, `SCD`, and `CHRM3` enables rigorous, auditably leak-free AI mechanistic reasoning.

---

## 5. Recommendations for Experiment Design

1. **Datasets**: Anchor on `datasets/local/asthma_DPG_trans_datasets_summary.xlsx` (holding out `SLC27A3`, `SCD`, `CHRM3`) integrated with our verified Open Targets v4 non-clinical features + clinical labels/action types (`MONDO_0004979` Asthma & `MONDO_0004980` AD), 5 real NCBI GEO cohorts (`GSE158752`, `GSE67472`, `GSE121212`, `GSE157194`, `GSE32924`), HPA 155-cell-type single-cell + 30-subset immune atlases, STRING v12 physical PPIs, Reactome human pathways, and 176 ClinicalTrials.gov combination trials.
2. **Leak-Free Discipline**: Strictly zero out `ds_clinical_precedence`, `dt_clinical`, `overall_score`, and (in a sensitivity ablation) `ds_europepmc`. Use chromosome/locus-grouped CV, temporal splits (`earliest_trial_year`), and cross-disease Asthma $\leftrightarrow$ AD zero-shot evaluation.
3. **Porting DANDELIONdev2 Stage 2 to Python**: Because R is unavailable locally, port `med_gene` / `DACT` / `MDACT` / `find_gene_chain` cleanly to Python using `code/DANDELIONdev2/R/mdact.R` and `main_function.R` if running additional trans-mediation analyses (verified `rdata` loads `toy_gene_example.rda` directly for unit-test parity!).
