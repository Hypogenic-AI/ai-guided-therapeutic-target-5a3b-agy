# Biological & Translational Summary of Therapeutic Targets, Synergistic Combinations, and Validation Roadmap

**Scope:** Asthma (Aim 1) and Atopic Dermatitis (Aim 2)  
**Companion Artifacts:** [`REPORT.md`](REPORT.md) · [`results/prospective_dossiers.md`](results/prospective_dossiers.md) · [`results/dpg30_mechanistic_ranking.csv`](results/dpg30_mechanistic_ranking.csv) · [`results/novel_targets_asthma.csv`](results/novel_targets_asthma.csv) · [`results/novel_targets_ad.csv`](results/novel_targets_ad.csv) · [`results/synergy_pairs_asthma.csv`](results/synergy_pairs_asthma.csv) · [`results/synergy_pairs_ad.csv`](results/synergy_pairs_ad.csv) · [`paper_draft/main.pdf`](paper_draft/main.pdf)

---

## 1. Executive Summary for Biology Researchers

This document translates our computational multi-omic and AI-guided target-discovery results into a biology-first briefing designed for experimental triage (human-expert checkpoint). All computational scores were generated **strictly without clinical-drug or ChEMBL input features** (zero target-label leakage), holding out `SLC27A3`, `SCD` (validated asthma disease-proximal genes from Salamone et al., *Cell* 2026), and `CHRM3` (approved LAMA bronchodilator target) as uncontaminated asthma positive controls.

### Core Biological Takeaways
1. **Four Convergent Mechanistic Axes Across the 30 Asthma DANDELION DPGs:**
   - **Type-2 / Cytokine & Immune Signaling:** `ATP2A3` (#1, 4/4 trans cohorts), `CISH` (#3, 4/4 cohorts), `KLRK1` / NKG2D (#10, mAb-tractable), `NRROS` / LRRC33 (#18, latent TGF-$\beta$1 surface anchor, GWAS L2G `0.86`).
   - **Lipid & Immunometabolic Remodeling (extending validated `SLC27A3` & `SCD`):** `SMPD4` (#6, 3/4 cohorts, neutral sphingomyelinase-3 in ceramide/sphingolipid metabolism), `C15orf48` / `COXFA4L3` (#7, Primary CD4+ T-cell DPG, mitochondrial Complex IV immunometabolic switch), and `UQCR11` (#16, Complex III, WES OR `4.17`).
   - **Chromatin, RNA-Stress & Myeloid Remodeling:** `TAF6L` (#2, 4/4 cohorts, strongest UKB WES burden $p = 4.3 \times 10^{-6}$, OR `1.49`), `PRKRA` (#4, 3/4 cohorts, PKR dsRNA stress activator), and `MMP8` (#5, 97.9th genome-wide percentile, neutrophil collagenase strongly upregulated in asthma airway epithelium `+0.70`, highly druggable).
   - **Airway Epithelial Barrier Restoration (Activation Candidate):** `LRIG1` (#14, strongly suppressed in severe asthma bronchial epithelium $\log_2\text{FC} = -0.50, t = -6.44$; EGFR/MET negative regulator).
2. **Atopic Dermatitis (AD) Shares a Type-2 Core with Asthma ($\rho = 0.811$) While Resolving Skin-Specific Barrier & Pruritus Targets:**
   - **Epidermal Barrier Restoration (Activate):** `PPARA` (#5, strongly suppressed in lesional AD skin $t = -4.25$, high small-molecule tractability `SM=0.85`).
   - **Cutaneous Pruritus & Keratinocyte Protease Axis (Inhibit):** `F2RL1` / PAR2 (#11, skin $t = -7.41$), `TRPA1` (#7, nociceptor itch channel), `TRPC5` (#8), and `NMUR1` (#13, ILC2 neuromedin-U receptor).
   - **Cutaneous Immune & Myeloid Inflammation (Inhibit):** `IL4` (#1, positive Type-2 anchor), `FCER2` / CD23 (#3), `PIK3CG` (#9, myeloid PI3K$\gamma$, skin $+0.55, t = +3.86$, `SM=0.85`), `IL18R1` (#15, GWAS `0.70`), `IL17F` (#16, GWAS `0.73`), `VCAM1` (#17, skin $+1.23, t = +7.05$), plus cholinergic anti-inflammatory `CHRNA7` (#2, **Activate**).
3. **Dual-Compartment Synergistic Combinations Pair Immune Suppression with Epithelial Barrier or Smooth-Muscle Control:**
   - **Asthma (DPG-anchored):** `CISH + TSLP` (Type-2 cytokine feedback + epithelial alarmin), `LRIG1 (Activate) + KIT (Inhibit)` (opposite-direction airway barrier restoration + mast-cell blockade), `JAK2 + CISH`, and `GLP1R (Activate) + CHRM3` or `GNG10 (Inhibit)`.
   - **AD:** `NR1H3 (Activate) + RXRB (Activate)` and `RARG (Activate) + RXRB (Activate)` (nuclear-receptor heterodimers restoring epidermal lipid barrier), `JAK2/JAK3 + IL5` (dual-compartment immune blockade), and `OPRM1 + TACR1` (opioid + NK1 neuro-immune pruritus blockade).
4. **Why Epistemic Blinding & Human Checkpoints Matter:**
   - Hiding gene symbols during LLM scoring revealed a **$-0.20$ "fame penalty"** on `SLC27A3` when the real symbol was shown (`0.75` blinded vs. `0.55` unblinded), because `SLC27A3`'s asthma role was discovered after the model's pre-training cutoff.
   - Section 5 below flags specific automated predictions (including `SCD`, `CISH`, `IL10`/`IL2`, `CYSLTR2`, and tissue-restricted ion channels) where **biological domain judgment should override or verify the raw model call** before committing to wet-lab assays.

---

## 2. Aim 1: Prioritized Asthma Targets

### 2.1 Top Actionable Asthma DANDELION DPGs (from the 30-Gene Staged Cohort)

All 30 DPGs in `asthma_DPG_trans_datasets_summary.xlsx` fall below exome-wide Bonferroni significance in UKB WES burden alone ($p_{\text{thresh}} = 2.66 \times 10^{-6}$), illustrating how trans-regulatory mediation rescues sub-threshold genetic drivers. Below are the highest-priority non-control DPGs alongside the 3 held-out positive controls (`★`):

| DPG Rank | Gene | Trans Cohorts (`/4`) | UKB WES Burden OR ($p$) | GW Pct | Model Direction ($P_{\text{inh}}$) | Airway BEC $\log_2\text{FC}$ (`GSE158752`) | Dominant Compartment & Biological Mechanism | Suggested Modality |
|---:|---|---:|---|---:|---|---:|---|---|
| **1** | **ATP2A3** | **4/4** (`HCT116`, `CD4`, `DGN`, `eQTLGen`) | 1.17 ($2.9 \times 10^{-5}$) | 91.5% | Inhibit (0.83) *(verify direction; see §5)* | +0.05 | Type-2 immune; SERCA3 ER $\text{Ca}^{2+}$ ATPase regulating cytosolic $\text{Ca}^{2+}$ signaling and Golgi NOTCH processing | Small molecule / PROTAC / siRNA |
| **2** | **TAF6L** | **4/4** | **1.49** ($4.3 \times 10^{-6}$) | 87.7% | Inhibit (0.72) *(verify vs. LoF OR>1)* | +0.04 | Stromal / immune; PCAF/STAGA histone acetyltransferase subunit (chromatin remodeling) | PROTAC / ASO / CRISPR validation |
| **3** | **CISH** | **4/4** | **1.57** ($9.8 \times 10^{-5}$) | 80.3% | Inhibit (0.91) *(**test both KO & OE**; see §5)* | **+0.41** | Type-2 immune; SOCS-family IL-7/IL-4/STAT5 negative feedback hub (strong PPI RWR `0.94`) | Small-molecule PPI modulator / genetic tool |
| **4** | **PRKRA** | **3/4** | 1.09 ($2.7 \times 10^{-4}$) | 85.1% | Inhibit (0.84) | -0.17 ($t=-3.80$) | Airway / stromal; PACT/PKR dsRNA innate stress-response activator & miRNA/siRNA processing | Small-molecule PKR-axis inhibitor / siRNA |
| **5** | **MMP8** | 2/4 (`DGN`, `eQTLGen`) | 1.16 ($5.8 \times 10^{-4}$) | **97.9%** | **Inhibit** (0.87) | **+0.70** ($t=+2.43$) | Innate myeloid; neutrophil collagenase / ECM remodeling (`Ab=0.85, SM=0.40`, high druggability) | mAb / selective metalloprotease inhibitor |
| **6** | **SMPD4** | **3/4** | 1.17 ($1.2 \times 10^{-4}$) | 74.3% | Inhibit (0.83) *(verify vs. LoF OR>1)* | +0.00 | Adaptive lymphoid / lipid; neutral sphingomyelinase-3 (ceramide/sphingolipid axis echoing `SLC27A3`/`SCD`) | Small-molecule inhibitor / genetic KO |
| **7** | **C15orf48** (`COXFA4L3`) | 1/4 (`Primary_CD4`) | 1.16 ($2.3 \times 10^{-5}$) | 91.8% | **Inhibit** (0.78) | **+0.51** | Innate myeloid / CD4+; inflammation-induced mitochondrial Complex IV subunit (immunometabolic switch) | siRNA / ASO / metabolic probe |
| **8★** | **CHRM3** *(Control)* | 1/4 (`eQTLGen`) | 1.63 ($1.1 \times 10^{-3}$) | **98.2%** | **Inhibit ✓** (0.64; LLM `0.95`) | -0.66 | Airway smooth muscle; $\text{G}\alpha_q$ muscarinic M3 receptor (**clinically approved LAMA target**, e.g., tiotropium) | Small-molecule antagonist (validated) |
| **10** | **KLRK1** (`NKG2D`) | 1/4 (`HCT116`) | 1.76 ($3.4 \times 10^{-4}$) | 88.7% | **Inhibit** (0.62; LLM `0.85`) | **+0.37** | Adaptive lymphoid; activating NK/CD8+ stress receptor (`Ab=0.90`, directly mAb-tractable) | Neutralizing mAb / ligand trap |
| **14** | **LRIG1** | 1/4 (`HCT116`) | 1.09 ($2.0 \times 10^{-3}$) | 60.6% | **Activate** (0.23) | **-0.50** ($t=-6.44$) | Airway epithelium; EGFR/MET negative regulator & epithelial stem/barrier homeostasis | CRISPRa / mRNA / pathway stabilizer |
| **17★** | **SCD** *(Control)* | 1/4 (`DGN`) | 1.37 ($2.1 \times 10^{-3}$) | **86.0%** | **Activate** *(blinded LLM `0.45` ✓; model `0.67`)* | +0.16 | Airway epithelium; stearoyl-CoA desaturase (fatty acid desaturation / palmitoylation balance; *Cell* 2026) | Metabolic activator / lipid modulation |
| **18** | **NRROS** (`LRRC33`) | 1/4 (`eQTLGen`) | 1.43 ($4.4 \times 10^{-4}$) | 70.2% | **Inhibit** (0.83; LLM `0.95`) | **+0.48** | Type-2 / myeloid; cell-surface anchor presenting latent TGF-$\beta$1 (`GWAS L2G=0.86`, `Ab=0.55`) | Neutralizing mAb |
| **22★** | **SLC27A3** *(Control)* | 2/4 (`DGN`, `eQTLGen`) | **0.87** ($7.7 \times 10^{-5}$, protective LoF) | 20.9% *(blinded LLM 0.75)* | **Inhibit ✓** (0.88) | **+0.40** ($t=+4.96$) | Fatty acyl-CoA synthetase regulating protein palmitoylation & airway inflammation (*Cell* 2026) | Small-molecule inhibitor / ASO (validated) |

*Additional notable DPGs for secondary follow-up:* `PPP1CA` (#11, phosphatase, BEC $+0.13, t=+2.67$, RSV/innate pathways), `TAP1` (#12, MHC-I antigen processing, protective-leaning LoF OR `0.90`, BEC $+0.40$), `GNG10` (#13, myeloid $\text{G}\beta\gamma$ subunit, high WES OR `4.85`, anchors top synergy pairs), `FAM105A` / `OTULINL` (#15, 3/4 cohorts, GWAS L2G `0.96`), `UQCR11` (#16, 97.7th GW pct, WES OR `4.17`), and `UBIAD1` (#28, strong protective LoF OR `0.40`, vitamin K / redox metabolism).

### 2.2 Top Genome-Wide Novel Asthma Targets (Biologically Curated Highlights from Top 20)

Filtering the top 20 genome-wide novel asthma candidates (`results/novel_targets_asthma.csv`) for strong human-genetic or airway-tissue grounding highlights:
- **`IL6R`** (#7, **Inhibit**, GWAS L2G `0.92`, `Ab=0.85`): IL-6 receptor axis — high translational relevance for **T2-low / severe neutrophilic asthma** (tocilizumab/sarilumab repurposing class).
- **`TNFRSF8` (CD30)** (#12, **Inhibit**, GWAS L2G `0.96`, `Ab=0.90`, BEC `+0.35`): TNF-receptor superfamily member linked to activated Th2/myeloid signaling with high antibody tractability.
- **`IL21`** (#19, **Inhibit**, GWAS L2G `0.65`, `Ab=0.85`, BEC `+0.53`): Drives B-cell IgE class-switching and Th2/Tfh amplification.
- **`TBXA2R`** (#10, **Inhibit**, IMPC `0.37`, `SM=0.40, Ab=0.65`): Thromboxane A2 GPCR mediating airway smooth-muscle bronchoconstriction and vascular hyperresponsiveness.
- **`P2RY1`** (#18, **Inhibit**, BEC `+0.58, t=+5.96`, `Ab=0.75, SM=0.40`): Purinergic ADP receptor on myeloid/airway cells linked to allergen-induced danger signaling.
- **`IDO1`** (#16, **Inhibit**, BEC `+1.32, t=+2.51`, `SM=0.85`): Indoleamine 2,3-dioxygenase 1, strongly induced in asthmatic airways (note: also examine immunoregulatory role carefully in Stage 1).
- **`DRD1`** (#13, **Activate**, BEC `-0.79, t=-3.57`, `SM=0.40`): $\text{G}\alpha_s$-coupled dopamine D1 receptor in airway smooth muscle (cAMP-mediated bronchodilation hypothesis).
- **`CYSLTR2`** (#5, BEC `+0.79, t=+2.65`, `SM=0.40`): Cysteinyl leukotriene receptor 2 — **biologically favors Inhibition** (model borderline `P_inh=0.48`; see §5).

---

## 3. Aim 2: Prioritized Atopic Dermatitis (AD) Targets

Across the top 20 genome-wide AD predictions (`results/novel_targets_ad.csv`), three tissue-grounded therapeutic clusters stand out:

1. **Epidermal Barrier Restoration (Agonism / Activation):**
   - **`PPARA`** (#5, **Activate**, $P_{\text{inh}}=0.06$, AD lesional skin $\log_2\text{FC} = -0.50, t = -4.25$, `SM=0.85`): Nuclear receptor governing keratinocyte differentiation, ceramide/lipid lamellae synthesis, and anti-inflammatory barrier repair; directly testable with selective PPAR$\alpha$ small-molecule agonists.
   - **`CHRNA7`** (#2, **Activate**, $P_{\text{inh}}=0.32$, skin $-0.11, t=-2.40$): $\alpha7$-nicotinic acetylcholine receptor mediating the cholinergic anti-inflammatory reflex in cutaneous immune cells.
2. **Cutaneous Neuro-Immune Pruritus & Keratinocyte Protease Axis (Inhibition):**
   - **`F2RL1` (PAR2)** (#11, **Inhibit**, $P_{\text{inh}}=0.78$, keratinocyte compartment, AD skin $t = -7.41$, `Ab=0.65, SM=0.40`): Protease-activated receptor 2 — canonical driver of TSLP release, barrier breakdown, and non-histaminergic itch in AD skin.
   - **`TRPA1`** (#7, **Inhibit**, $P_{\text{inh}}=0.83$, skin `+0.21, t=+2.35`) & **`TRPC5`** (#8, **Inhibit**, $P_{\text{inh}}=0.80$): Sensory-neuron / stromal TRP channels driving itch-scratch cycles and neurogenic inflammation.
   - **`NMUR1`** (#13, **Inhibit**, $P_{\text{inh}}=0.66$): Neuromedin-U receptor 1 on ILC2s linking cutaneous sensory neurons directly to rapid Type-2 cytokine (IL-5/IL-13) bursts.
3. **Cutaneous Type-2, Th17, Myeloid & Endothelial Inflammation (Inhibition):**
   - **`IL4`** (#1, **Inhibit**, GWAS `0.61` — rediscovers core validated AD axis), **`FCER2` (CD23)** (#3, **Inhibit**, skin `+0.26, t=+2.96`, IgE amplification), **`IL6`** (#4, **Inhibit**, GWAS `0.32`, skin `+0.24, t=+3.06`), **`PIK3CG`** (#9, **Inhibit**, myeloid PI3K$\gamma$, skin **`+0.55, t=+3.86`**, `SM=0.85`), **`IL18R1`** (#15, **Inhibit**, GWAS `0.70`), **`IL17F`** (#16, **Inhibit**, GWAS `0.73`), and **`VCAM1`** (#17, **Inhibit**, skin **`+1.23, t=+7.05`**, leukocyte recruitment).

---

## 4. Synergistic Target Combinations (Aim 1C & Aim 2B)

Our network-and-pathway synergy framework (`Ensemble-v6`, achieving `0.8270` hard target-disjoint AUPRC across 5 seeds) specifically rewards **complementary exposure** (distinct disease modules, $s_{AB} \ge 0$ with $z < 0$) and **dual-compartment coverage** (e.g., immune + epithelial/stromal) alongside proximal convergent pathways.

### 4.1 Priority Asthma Target Pairs (`results/synergy_pairs_asthma.csv`)

| Pair | Directions | DPG-Anchored? | Synergy Score | Compartments & Mechanism |
|---|---|---|---:|---|
| **`CISH` + `TSLP`** | Inhibit* + Inhibit | **Yes** (`CISH`) | 0.651 | **Dual-compartment complementary exposure** ($s_{AB}=+1.09, d_{\text{PPI}}=2$): pairs 4-cohort Type-2 immune DPG `CISH` with upstream epithelial alarmin `TSLP` (tezepelumab axis). *(Confirm `CISH` direction in Stage 1.)* |
| **`LRIG1` + `KIT`** | **Activate + Inhibit** | **Yes** (`LRIG1`) | 0.327 | **Opposite-direction barrier + mast-cell synergy** ($s_{AB}=+0.38, d_{\text{PPI}}=2$): restores suppressed airway epithelial homeostasis (`LRIG1`) while depleting/blocking mast-cell `KIT`. |
| **`JAK2` + `CISH`** | Inhibit + Inhibit* | **Yes** (`CISH`) | 0.560 | Direct 1-hop cytokine/STAT signaling hub (`d_PPI=1`) bridging myeloid `JAK2` and Type-2 `CISH`. |
| **`GLP1R` + `CHRM3`** | **Activate + Inhibit** | **Yes** (`CHRM3`) | 0.645 | Metabolic/airway anti-inflammatory GLP-1R agonism paired with muscarinic M3 bronchodilation (high repurposing feasibility for obese/metabolic asthma). |
| **`GLP1R` + `GNG10`** | **Activate + Inhibit** | **Yes** (`GNG10`) | 0.720 | Dual-compartment stromal GLP-1R agonism + myeloid $\text{G}\beta\gamma$ DPG `GNG10` (WES OR `4.85`). |
| **`JAK2` + `KIT`** | Inhibit + Inhibit | No | 0.845 | Dual-compartment complementary exposure ($s_{AB}=+0.22$): myeloid cytokine signaling + mast-cell effector axis. |
| **`JAK2` + `IL6`** | Inhibit + Inhibit | No | 0.850 | Myeloid + stromal convergent blockade tailored to **T2-low / corticosteroid-resistant severe asthma**. |
| **`IL5` + `CSF2`** / **`IL4` + `IL13`** | Inhibit + Inhibit | No | 0.961 / 0.938 | Positive biological benchmarks: eosinophil/GM-CSF co-suppression (#1) and dual IL-4/IL-13 blockade (#2, rediscovering dupilumab mechanism). |

### 4.2 Priority Atopic Dermatitis Target Pairs (`results/synergy_pairs_ad.csv`)

| Pair | Directions | Synergy Score | Compartments & Mechanism |
|---|---|---:|---|
| **`NR1H3` (LXR$\alpha$) + `RXRB`** | **Activate + Activate** | **0.973** | Permissive nuclear-receptor heterodimer co-activation driving epidermal lipid synthesis, ceramide production, and keratinocyte barrier repair. |
| **`RARG` + `RXRB`** | **Activate + Activate** | 0.864 | Dual-compartment retinoic-acid / RXR heterodimer promoting epidermal differentiation and barrier remodeling. |
| **`JAK2` / `JAK3` + `IL5`** | Inhibit + Inhibit | 0.916 / 0.921 | Dual-compartment cutaneous myeloid/lymphoid JAK blockade paired with eosinophilic Type-2 IL-5 neutralization. |
| **`OPRM1` + `TACR1` (NK1R)** | Inhibit + Inhibit | 0.859 | **Neuro-immune pruritus combination:** dual $\mu$-opioid + substance-P/NK1 receptor antagonism targeting intractable AD itch and neurogenic inflammation. |
| **`ADRA2A`/`ADRA2C` + `ADORA2B`** | **Activate + Inhibit** | 0.915 / 0.913 | Dual-compartment stromal $\alpha_2$-adrenergic agonism + keratinocyte adenosine A2B receptor blockade. |
| **`IL4R` + `IL13`** | Inhibit + Inhibit | 0.955 | Positive biological benchmark rediscovering dual IL-4R$\alpha$/IL-13 cutaneous pathway suppression. |

---

## 5. Human-Checkpoint Biological Caveats (Important Before Wet-Lab Commitment)

Because this framework intentionally operates without clinical-drug leakage and combines statistical priors with a 7B open-weights LLM (`Qwen2.5-7B-Instruct`), a domain biologist should apply **four explicit curation filters** when selecting experiments:

1. **Modulation-Direction Inversions Driven by Class Priors vs. Genetic LoF Direction:**
   - **`SCD` (Asthma DPG #17):** Pathogenic UKB LoF burden ($\text{OR} = 1.37$) and the blinded LLM (`p_inhibit=0.45`) correctly point to **Activate** (consistent with *Cell* 2026), but the supervised enzyme-class prior overrode the final score to Inhibit (`0.67`).
   - **`CISH` (Asthma DPG #3):** `CISH` is a canonical SOCS-family **negative** regulator of STAT5/cytokine signaling, and its UKB WES LoF $\text{OR} = 1.57$ suggests *loss* of CISH increases asthma risk. Its high `Inhibit` score (`0.91`) reflects airway upregulation (`+0.41`) and cytokine-hub proximity. **Action:** Test **both CRISPR KO and overexpression/stabilization** in Stage 1 primary CD4+ Th2 cells before locking direction.
   - **`ATP2A3` (#1), `TAF6L` (#2), `SMPD4` (#6):** All three also have UKB WES burden $\text{OR} > 1$ (`1.17`, `1.49`, `1.17`). While LoF vs. missense/burden direction in M3.1 can be mixed, Stage 1 genetic perturbation should check whether knockdown worsens or rescues inflammatory phenotypes.
   - **`IL10` & `IL2` (Novel lists):** Both are classic regulatory/anti-inflammatory cytokines whose tissue upregulation is frequently compensatory; raw `Inhibit` predictions are likely class-prior artifacts (`IL2`'s blinded LLM rationale explicitly noted *"Treg development; likely protective, favoring activation"*).
   - **`CYSLTR2` (Asthma #5) & `F2RL3` (Asthma #1):** Both are pro-inflammatory/vasoactive GPCRs with borderline `P_inh` (`0.48`, `0.44`) that fell just below the 0.50 cutoff into "Activate"; biologically, **antagonism/inhibition** is the primary hypothesis to test.
2. **Deprioritize Tissue-Restricted / Druggability-Prior Artifacts in the Genome-Wide Lists:**
   - Genes such as `GRIN2C`/`GRIN2D` (CNS NMDA subunits), `CATSPER1` (sperm channel), `ATP1A4` (testis-restricted ATPase), and `OPN5` (neuropsin) entered the top 20 largely through ion-channel/GPCR druggability priors and GEO expression noise rather than human genetics (`GWAS L2G = 0`). Deprioritize these in favor of genetically anchored and tissue-expressed targets (`ATP2A3`, `TAF6L`, `CISH`, `MMP8`, `SMPD4`, `C15orf48`, `KLRK1`, `LRIG1`, `NRROS`, `IL6R`, `TNFRSF8`, `PPARA`, `F2RL1`, `TRPA1`, `PIK3CG`, `NMUR1`).
3. **Why `SLC27A3` Ranks Lower on Genome-Wide Clinical Prioritization (20.9th pct) Yet High on Mechanistic Evidence:**
   - Supervised clinical-target classifiers strongly favor historically drugged extracellular/GPCR/kinase classes (`intrinsic_sm`, `intrinsic_ab`), penalizing novel intracellular metabolic enzymes (`SLC27A3` has `SM=0.0`). Rely on the **DPG multi-modal composite (`dpg30_mechanistic_ranking.csv`)** rather than raw genome-wide clinical probability alone when triaging intracellular trans-DPGs.
4. **Literature Citation Granularity:**
   - Programmatic Europe PMC queries guarantee 100% real PMIDs/DOIs, but for under-studied DPGs (`TAF6L`, `TVP23A`, `CDC16`, `UQCR11`), top-cited matches represent general cellular/molecular background rather than direct asthma perturbation papers — underscoring their novelty and the need for primary-cell screening.

---

## 6. Two-Stage Experimental Validation Roadmap

Designed for iterative human-in-the-loop validation (Prof. Lin's experimental checkpoints feeding back into the AI model):

### Stage 1: Primary Human Cell-Type, Mechanism & Direction Validation (Months 1–6)

| Panel | Human Cellular Model & Challenge | Candidate Targets & Perturbations | Primary Functional Readouts | Go/No-Go Gate for Stage 2 |
|---|---|---|---|---|
| **1A. Asthma Airway Epithelium & Barrier** | 16HBE & primary human ALI bronchial epithelium + HDM / *Alternaria* (or IL-13) | **Inhibit (CRISPR KO/siRNA/tool cmpd):** `MMP8`, `C15orf48`, `PRKRA`, `UQCR11`<br>**Activate (CRISPRa/OE):** `LRIG1` | TEER barrier integrity, `MUC5AC` mucin secretion, epithelial alarmins (IL-33, TSLP, IL-25), viability | ≥30% rescue of TEER or alarmin/mucin readout without cytotoxicity; concordant effect in ≥2 donors |
| **1B. Asthma Type-2 Immune & Lipid/Metabolic Axis** | Primary human CD4+ Th2 / ILC2 / myeloid co-culture (benchmarked vs. `SLC27A3` KO & `SCD`) | **Inhibit / mAb / KO:** `ATP2A3`, `SMPD4`, `KLRK1` (mAb), `NRROS` (mAb), `TAF6L`, `IL6R`, `TNFRSF8`<br>**Bidirectional KO + OE:** `CISH` *(resolve direction)* | IL-4/IL-5/IL-13 secretion, STAT5/STAT6 phosphorylation, intracellular $\text{Ca}^{2+}$ (`ATP2A3`), sphingolipid/palmitoylation flux (`SMPD4`), active TGF-$\beta$1 (`NRROS`) | Confirmed direction of modulation + ≥30% suppression of Type-2/inflammatory output + clear mechanistic biomarker |
| **1C. AD Epidermal Barrier & Neuro-Immune Pruritus** | IL-4/IL-13-stimulated 3D human epidermal equivalents (NHEK) + CLA+ T-cell / DRG sensory-neuron co-culture | **Activate (small-molecule agonist):** `PPARA`, `CHRNA7`<br>**Inhibit (antagonist/KO):** `F2RL1` (PAR2), `TRPA1`, `PIK3CG`, `NMUR1`, `FCER2` | TEER, filaggrin (`FLG`) & loricrin (`LOR`) restoration, ceramide profile, TSLP/CCL17/IL-31 release, sensory-neuron $\text{Ca}^{2+}$ itch response | Barrier restoration (`FLG`/TEER) or ≥30% suppression of TSLP/IL-31/pruritogenic signaling |

### Stage 2: Synergy Quantification (Bliss/Loewe Matrices) & In Vivo Preclinical Validation (Months 6–18)

1. **In Vitro 6×6 Dose-Response Synergy Matrices (Primary Human Co-Cultures):**
   - **Asthma (ALI bronchial epithelium + Th2 / mast-cell co-culture):**
     - *Novel DPG-anchored pairs:* `CISH` (Stage-1-confirmed direction) + `TSLP` (Inhibit); `LRIG1` (Activate) + `KIT` (Inhibit); `JAK2` (Inhibit) + `CISH`; `GLP1R` (Activate) + `CHRM3` (Inhibit) or `GNG10` (Inhibit).
     - *T2-low / comparator pairs:* `JAK2` (Inhibit) + `IL6` (Inhibit); positive benchmark `IL4` + `IL13` (Inhibit).
     - *Synergy criterion:* Positive Bliss excess ($\Delta\text{Bliss} > +0.10$) and/or Loewe combination index ($\text{CI} < 0.8$) across ≥3 contiguous dose points without additive cytotoxicity.
   - **Atopic Dermatitis (3D epidermal equivalent + CLA+ T-cell / sensory co-culture):**
     - *Barrier heterodimer:* `NR1H3` (Activate) + `RXRB` (Activate); `RARG` (Activate) + `RXRB` (Activate).
     - *Immune & neuro-immune itch:* `JAK2` or `JAK3` (Inhibit) + `IL5` (Inhibit); `OPRM1` (Inhibit) + `TACR1` (Inhibit); positive benchmark `IL4R` + `IL13` (Inhibit).
2. **In Vivo Preclinical Proof-of-Concept (Sub-Therapeutic Combination Dosing):**
   - **Asthma:** HDM / *Alternaria* murine allergic asthma model measuring BAL eosinophils/neutrophils, methacholine airway hyperresponsiveness (AHR), PAS+ mucus metaplasia, and lung cytokines — benchmarked against standard-of-care (inhaled corticosteroid, anti-IL-4R$\alpha$, anti-TSLP).
   - **Atopic Dermatitis:** MC903 (or oxazolone) murine AD model measuring ear thickness, transepidermal water loss (TEWL), dermal eosinophil/mast-cell infiltration, epidermal hyperplasia, and scratching bouts — benchmarked against anti-IL-4R$\alpha$ / topical JAKi.
3. **Closed-Loop Feedback to the AI Discovery Framework:**
   - Record all Stage 1/2 outcomes (validated hits, negative results, direction reversals such as `CISH`/`SCD`, and empirical Bliss/Loewe synergy matrices) as structured feedback to recalibrate genetic-LoF direction weighting, intracellular DPG druggability priors, and cross-disease asthma ↔ AD transfer models.
