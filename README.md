# AI-Guided Therapeutic Target Prioritization & Synergistic Combination Discovery (Asthma & Atopic Dermatitis)

A leak-free, epistemically blinded multi-modal machine learning and mechanistic hypothesis-generation framework for **Asthma** (`MONDO_0004979`, Aim 1) and **Atopic Dermatitis** (`MONDO_0004980`, Aim 2), building directly on the DANDELION (*Cell*, 2026) trans-regulatory Disease-Proximal Gene (DPG) cohort (`datasets/local/asthma_DPG_trans_datasets_summary.xlsx`).

## Key Deliverables

- **Research Report:** [`REPORT.md`](REPORT.md) — full methodology, internal leak-free modality ablations, Cuccarese (2026) epistemic blinding contamination audit, prospective biological dossiers, limitations, and wet-lab experimental checkpoints.
- **Core Submission Module (Strict `scoring/interface.md` Contract):** [`src/prioritizer.py`](src/prioritizer.py) — offline-safe, deterministic, zero-leakage implementation of `score_targets`, `predict_modulation_direction`, and `score_target_pairs` (verified `ALL_CHECKS_PASSED` in [`results/protocol_verification.json`](results/protocol_verification.json)).
- **Code Walkthrough & Design Plan:** [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md) and [`planning.md`](planning.md).
- **Prospective Mechanistic Hypothesis Dossiers (100% Verified Europe PMC PMIDs/DOIs):**
  - Compiled Dossier Report: [`results/prospective_dossiers.md`](results/prospective_dossiers.md)
  - All 30 Staged Asthma DPGs Re-Ranking (`SLC27A3`, `SCD`, `CHRM3` held out): [`results/dpg30_mechanistic_ranking.csv`](results/dpg30_mechanistic_ranking.csv)
  - Top 20 Prospective Novel Targets: [`results/novel_targets_asthma.csv`](results/novel_targets_asthma.csv), [`results/novel_targets_ad.csv`](results/novel_targets_ad.csv)
  - Top 15 Prospective Synergistic Pairs (incl. 7 DPG-anchored Asthma pairs): [`results/synergy_pairs_asthma.csv`](results/synergy_pairs_asthma.csv), [`results/synergy_pairs_ad.csv`](results/synergy_pairs_ad.csv)
- **Faithful Python Port of `DANDELIONdev2` Stage 2 Mediation:** [`src/dandelion_port.py`](src/dandelion_port.py) & parity audit [`results/dandelion_port_parity.json`](results/dandelion_port_parity.json).
- **Epistemic Blinding GPU LLM Audit (`Qwen/Qwen2.5-7B-Instruct` on NVIDIA H200):** [`results/epistemic_blinding_audit.json`](results/epistemic_blinding_audit.json) & [`results/epistemic_blinding_audit.csv`](results/epistemic_blinding_audit.csv).
- **Publication Figures (`figures/`):**
  - `fig1_benchmark_pr_roc_ablations.png` — 4-task internal leak-free benchmarks & modality ablations
  - `fig2_dpg30_multiomic_heatmap.png` — 30 Asthma DPGs multi-modal mechanistic heatmap
  - `fig3_epistemic_blinding_audit.png` — Cuccarese A/B contamination audit & `SLC27A3` fame penalty
  - `fig4_synergy_network_asthma_ad.png` — Dual-compartment synergistic target-pair networks (Asthma & AD)
  - `fig5_cross_disease_transfer_landscape.png` — Asthma vs. AD priority landscape ($\rho = 0.811$)
  - `fig6_autoresearch_iterations.png` — 5-iteration AutoResearch progression

## Repository Structure

```text
├── src/
│   ├── prioritizer.py               # Offline-safe, leak-free scoring module (scoring/interface.md)
│   ├── build_features.py            # Unbiased 20,830 x 219 multi-modal feature store builder
│   ├── run_blinded_llm.py           # GPU Qwen2.5-7B-Instruct epistemic blinding & A/B audit
│   ├── dandelion_port.py            # Python port of DANDELIONdev2 Stage 2 DACT/M-DACT & chains
│   ├── local_eval.py                # Internal leak-free CV, transfer, & paired bootstrap harness
│   ├── run_iterations_and_ablations.py  # 10-variant modality ablation suite
│   ├── generate_dossiers.py         # Prospective DPG, novel target, and synergy dossier generator
│   ├── make_figures.py              # Publication-grade 6-figure generator
│   └── verify_protocol.py           # Strict anti-leakage, offline-safety, & determinism audit
├── scripts/                         # DSI Slurm .sbatch scripts, run_slurm_job.sh, Europe PMC fetcher
├── artifacts/features/              # Compact leak-free parquet feature tables & pair_graph_cache.npz
├── results/                         # All CSV/JSON/MD deliverables & verification audits
├── figures/                         # All 6 PNG figures (300 dpi)
├── dsi-slurm-artifacts/             # Archived Slurm job logs & job.json provenance bundles
└── datasets/                        # Git-ignored public datasets & staged local Excel table
```

## Reproducing on DSI Slurm

All compute workloads execute via DSI Slurm (`sbatch --chdir="$PWD"`, `account=general_group`, `partition=general`):

```bash
# 1. Build unbiased leak-free multi-modal feature store (CPU, ~55s)
bash scripts/run_slurm_job.sh scripts/build_features.sbatch "Build leak-free feature store" 10

# 2. Run epistemically blinded GPU LLM inference & A/B audit (1x GPU, ~10m on H200)
bash scripts/run_slurm_job.sh scripts/run_blinded_llm.sbatch "Blinded Qwen2.5-7B-Instruct inference" 20

# 3. Run full modality ablations, bootstrap tests, dossiers, figures, & protocol verification
bash scripts/run_slurm_job.sh scripts/run_step_c.sbatch "Final dossiers, 6 figures, DANDELION parity, protocol verification" 10
```
