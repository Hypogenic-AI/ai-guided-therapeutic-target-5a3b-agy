# Downloaded Papers & Full-Text Articles

This directory contains 17 downloaded open-access research PDFs and 4 full-text PMC articles (retrieved via official NCBI E-utilities XML when publisher PDFs were behind institutional/WAF gates) covering all pillars of the research topic: trans-regulatory DPG mapping (DANDELION/GBAT/DACT), human genetic evidence and direction-of-effect target prioritization (Open Targets, Minikel 2024, G2DR), network-based drug combination synergy (Cheng 2019, Guney 2016), asthma & atopic dermatitis genetics and single-cell atlases (HLCA, Reynolds 2021, Budu-Aggrey 2023), and AI/LLM-guided target discovery & leak-free epistemic blinding.

## Core User-Specified Paper (Deep Read)

1. **[Trans-regulatory gene mapping prioritizes disease drivers in asthma](fulltext/salamone2026_dandelion_asthma_cell.txt)** *(Full-text PMC13496006)*
   - **Authors**: Isabella M. Salamone, Peixin Tian, Zining Qi, Jiaqi Zhao, Li Zhang, Qilong Tan, Jinghui Li, ..., Xin He, Donata Vercelli, Carol Ober, Hening Lin, Zhonghua Liu, Marcelo A. Nóbrega, Xuanyao Liu
   - **Year / Venue**: 2026, *Cell* (`10.1016/j.cell.2026.07.034`, PMID: 42580338, PMCID: PMC13496006, PII: `S0092-8674(26)00866-4`)
   - **Why relevant**: Primary foundational paper introducing **DANDELION**, identifying asthma Disease-Proximal Genes (DPGs) from trans-eQTLs (DGN, eQTLGen, CD4+ Perturb-seq) + UKB WES M3.1 burden, and validating `SLC27A3` (KO protective -> inhibit) and `SCD` (KO pathogenic -> activate) in 16HBE epithelial cells, primary Th2 cells, and *Alternaria alternata* mouse asthma models via protein palmitoylation (STAT3) and arachidonic acid uptake. Also validates `SLC27A3` upregulation in severe asthma bronchial brushings (`GSE158752`, IMSA cohort).

## Trans-Regulatory Genetics & Mediation Methods

2. **[GBAT: a gene-based association test for robust detection of trans-gene regulation](liu2020_gbat_trans_eqtl.pdf)**
   - **Authors**: Xuanyao Liu, Joel Mefford, Andrew Dahl, Yuan He, et al.
   - **Year / Venue**: 2020, *Genome Biology* (`10.1186/s13059-020-02120-1`)
   - **Why relevant**: Stage 1 of `DANDELIONdev2` — cross-validated BLUP (cvBLUP) cis-genetic expression prediction and inter-chromosomal trans-eQTL testing (used on DGN whole blood).

3. **[Large-Scale Hypothesis Testing for Causal Mediation Effects with Applications in Genome-wide Epigenetic Studies (DACT)](fulltext/liu2022_dact_mediation.txt)** *(Full-text PMC9385159)*
   - **Authors**: Zhonghua Liu, Jincheng Shen, Richard Barfield, Joel Schwartz, Andrea A. Baccarelli, Xihong Lin
   - **Year / Venue**: 2022, *Journal of the American Statistical Association* (`10.1080/01621459.2021.1914634`)
   - **Why relevant**: Statistical foundation of Stage 2 DANDELION (Divide-Aggregate Composite-null Test, DACT) combining trans-regulatory $p$-values and WES burden $p$-values under a composite null.

4. **[Large-scale cis- and trans-eQTL analyses identify thousands of genetic loci and polygenic scores that regulate blood gene expression (eQTLGen)](vosa2021_eqtlgen_trans_eqtl.pdf)**
   - **Authors**: Urmo Võsa, Annique Claringbould, Harm-Jan Westra, Marc Jan Bonder, Patrick Deelen, ..., Lude Franke
   - **Year / Venue**: 2021, *Nature Genetics* (`10.1038/s41588-021-00913-z`)
   - **Why relevant**: Largest blood trans-eQTL meta-analysis ($N=31,684$) supplying SNP-mode DANDELION trans-regulatory signals.

5. **[Exome sequencing and analysis of 454,787 UK Biobank participants](backman2021_ukb_exome_sequencing.pdf)**
   - **Authors**: Joshua D. Backman, Alexander H. Li, Anthony Marcketta, ..., Aris Baras
   - **Year / Venue**: 2021, *Nature* (`10.1038/s41586-021-04103-z`)
   - **Why relevant**: Source of the UK Biobank WES M3.1 rare-variant burden statistics (pLoF + deleterious missense, MAF < 1%) used in DANDELION and the staged local asthma DPG table.

## Human Genetics for Drug Target Prioritization & Direction of Modulation

6. **[Refining the impact of genetic evidence on clinical success](minikel2024_genetic_evidence_clinical_success.pdf)**
   - **Authors**: Eric Vallabh Minikel, Jeffery L. Painter, Coco Chengliang Dong, Matthew R. Nelson
   - **Year / Venue**: 2024, *Nature* (`10.1038/s41586-024-07316-0`)
   - **Why relevant**: Quantifies 2.6x higher Phase I-to-launch relative success (RS) for genetically supported targets (respiratory RS > 3), shows RS scales with causal-gene confidence (L2G share) rather than effect size/MAF, and contrasts disease-modifying vs. broad symptom-managing targets (explicitly highlighting `CHRM3`).

7. **[Open Targets Platform: facilitating therapeutic hypotheses building in drug discovery](fulltext/buniello2025_open_targets_platform.txt)** *(Full-text PMC11701534)*
   - **Authors**: Annalisa Buniello, Dániel Süveges, Carlos Cruz-Castillo, ..., Ellen M. McDonagh, David Ochoa
   - **Year / Venue**: 2025, *Nucleic Acids Research* (`10.1093/nar/gkae1128`)
   - **Why relevant**: Introduces Direction of Effect (DoE: LoF/GoF x risk/protect across 8 evidence sources), Target Prioritisation (precedence, tractability, doability, safety), and LLM literature summarization in Open Targets Platform.

8. **[An open approach to systematically prioritize causal variants and genes at all published human GWAS trait-associated loci (Open Targets Genetics L2G)](mountjoy2021_open_targets_l2g.pdf)**
   - **Authors**: Edward Mountjoy, Ellen M. Schmidt, Miguel Carmona, Jeremy Schwartzentruber, ..., Ian Dunham
   - **Year / Venue**: 2021, *Nature Genetics* (`10.1038/s41588-021-00945-5`)
   - **Why relevant**: Locus-to-Gene (L2G) ML model linking GWAS credible sets to causal genes; primary GWAS genetic baseline in Open Targets.

9. **[G2DR: A Genotype-First Framework for Genetics-Informed Target Prioritization and Drug Repurposing](arxiv2603_20346_g2dr_target_prioritization.pdf)**
   - **Authors**: Muhammad Muneeb, David B. Ascher
   - **Year / Venue**: 2026, *Briefings in Bioinformatics* / `arXiv:2603.20346`
   - **Why relevant**: Recent genetics-first target prioritization pipeline combining imputed expression, STRING hubness, druggability, and directionality filtering against Open Targets/ChEMBL.

10. **[Impact of proteogenomic evidence on clinical success](karim2026_proteogenomic_clinical_success.pdf)**
    - **Authors**: Mohd Anisul Karim, Abhay Hukku, Bruno Ariano, Emily Rose Holzinger, et al.
    - **Year / Venue**: 2026, *medRxiv* (`10.64898/2026.02.23.26346731`)
    - **Why relevant**: Evaluates cis-pQTL / proteogenomic genetic evidence and directionality concordance for clinical target success.

## Synergistic Drug Combination Discovery & Network Medicine

11. **[Network-based prediction of drug combinations](cheng2019_network_drug_combinations.pdf)**
    - **Authors**: Feixiong Cheng, István A. Kovács, Albert-László Barabási
    - **Year / Venue**: 2019, *Nature Communications* (`10.1038/s41467-019-09186-x`)
    - **Why relevant**: Defines the 6 topological drug-drug-disease classes and proves that **Complementary Exposure** ($z_{AD} < 0$, $z_{BD} < 0$, $s_{AB} \ge 0$) uniquely predicts clinically efficacious drug combinations while Overlapping Exposure ($s_{AB} < 0$) predicts adverse interactions. Core network-proximity baseline for Aim 2.

12. **[Network-based in silico drug efficacy screening](guney2016_network_drug_efficacy.pdf)**
    - **Authors**: Emre Guney, Jörg Menche, Marc Vidal, Albert-László Barabási
    - **Year / Venue**: 2016, *Nature Communications* (`10.1038/ncomms10331`)
    - **Why relevant**: Introduces degree-preserving shortest-path network proximity $z$-score between drug targets and disease modules (`code/network-proximity-toolbox`).

## Asthma & Atopic Dermatitis Genetics, Single-Cell Atlases & Biologics

13. **[European and multi-ancestry genome-wide association meta-analysis of atopic dermatitis highlights importance of systemic immune regulation](budu_aggrey2023_atopic_dermatitis_gwas.pdf)**
    - **Authors**: Ashley Budu-Aggrey, Anna Kilanowski, Maria K. Sobczyk, ..., Lavinia Paternoster
    - **Year / Venue**: 2023, *Nature Communications* (`10.1038/s41467-023-41180-2`)
    - **Why relevant**: Largest multi-ancestry AD GWAS meta-analysis (81 EUR + 10 non-EUR loci), quantifying genetic architecture and overlap with asthma/allergic traits.

14. **[Genome-wide analysis highlights contribution of immune system pathways to the genetic architecture of asthma](han2020_asthma_ukb_gwas.pdf)**
    - **Authors**: Younghun Han, Qiongshi Lu, ..., Christopher I. Amos
    - **Year / Venue**: 2020, *Nature Communications* (`10.1038/s41467-020-15649-3`)
    - **Why relevant**: Large-scale UKB + TAGC asthma GWAS ($N > 400,000$) demonstrating immune-system pathway convergence and strong genetic correlation with eczema/atopic dermatitis.

15. **[An integrated cell atlas of the lung in health and disease (HLCA)](sikkema2023_human_lung_cell_atlas.pdf)**
    - **Authors**: Lisa Sikkema, Ciro Ramírez-Suástegui, Daniel C. Strobl, ..., Fabian J. Theis, Martijn C. Nawijn
    - **Year / Venue**: 2023, *Nature Medicine* (`10.1038/s41591-023-02327-2`)
    - **Why relevant**: Reference Human Lung Cell Atlas (>2.4M cells) used in Salamone et al. (2026) to localize asthma DPG expression across epithelial (AT2, secretory, basal) and immune compartments.

16. **[Developmental cell programs are co-opted in inflammatory skin disease](fulltext/reynolds2021_ad_skin_singlecell.txt)** *(Full-text PMC7611557)*
    - **Authors**: Gary Reynolds, Péter Végh, James Fletcher, ..., Muzlifah Haniffa
    - **Year / Venue**: 2021, *Science* (`10.1126/science.aba6500`)
    - **Why relevant**: Landmark human atopic dermatitis & psoriasis skin single-cell atlas identifying keratinocyte, macrophage, innate lymphoid, and vascular endothelial disease programs.

17. **[Multimodal gene prioritization reveals nonlinear regulatory architecture in childhood-onset asthma](huang2026_multimodal_asthma_prioritization.pdf)**
    - **Authors**: Nan Huang, Michelle F. Ragsac, Xiaoyu Gui, Kelan G. Tantisira, Tiffany Amariuta
    - **Year / Venue**: 2026, *medRxiv* (`10.64898/2026.07.14.26357983`)
    - **Why relevant**: Integrates GWAS + GTEx + OneK1K single-cell eQTLs for asthma, proving nonlinear cross-modal models outperform single-modality baselines.

18. **[Emerging Biologic Therapies for the Treatment of Atopic Dermatitis](alvarenga2024_biologics_atopic_dermatitis.pdf)**
    - **Authors**: José Miguel Alvarenga, Thomas Bieber, Tiago Torres
    - **Year / Venue**: 2024, *Drugs* (`10.1007/s40265-024-02095-4`)
    - **Why relevant**: Clinical landscape of AD biologic and dual/combination targets (IL-4R, IL-13, IL-31RA, OX40/OX40L, TSLP, IL-33/ST2, JAK1/TYK2).

## AI/LLM-Guided Reasoning & Leak-Free Auditing

19. **[A foundation model for clinician-centered drug repurposing (TxGNN)](huang2024_txgnn_drug_repurposing.pdf)**
    - **Authors**: Kexin Huang, Payal Chandak, Qianwen Wang, ..., Marinka Zitnik
    - **Year / Venue**: 2024, *Nature Medicine* (`10.1038/s41591-024-03233-x`)
    - **Why relevant**: Zero-shot heterogeneous knowledge-graph GNN baseline for cross-disease drug/target transfer (`code/TxGNN`).

20. **[Epistemic Blinding: An Inference-Time Protocol for Auditing Prior Contamination in LLM-Assisted Analysis](arxiv2604_06013_epistemic_blinding_llm_contamination.pdf)**
    - **Authors**: Michael F. Cuccarese
    - **Year / Venue**: 2026, `arXiv:2604.06013`
    - **Why relevant**: Provides a direct inference-time protocol (`code/epistemic-blinding`) to audit and prevent LLM fame/memorization leakage during target prioritization and mechanistic reasoning.

21. **[Building evidence-based knowledge bases from full-text literature for disease-specific biomedical reasoning](arxiv2603_28325_literature_biomedical_reasoning.pdf)**
    - **Authors**: (See PDF)
    - **Year / Venue**: 2026, `arXiv:2603.28325`
    - **Why relevant**: Structured evidence extraction from biomedical literature for grounded, hallucination-resistant AI mechanistic reasoning.
