# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/prioritizer.py` | Leak-free target prioritization, modulation direction, and synergistic target-pair scoring module | yes |

## Entry points

### `src/prioritizer.py`

Must define three top-level functions:

```python
def score_targets(
    disease: str,
    test_genes: list[str],
    train_labels: dict[str, int] | None = None,
    source_disease: str | None = None,
) -> dict[str, float]:
    """Return a finite therapeutic target priority score for each Ensembl gene ID in test_genes."""
```

- `disease`: target disease string (`"asthma"` or `"atopic_dermatitis"`).
- `test_genes`: non-empty list of human Ensembl gene IDs (e.g. `"ENSG00000077238"`).
- `train_labels`: optional mapping `{ensembl_gene_id: 0 | 1}` of training labels for the fold or source disease. When provided, any supervised fitting must use only `train_labels` (never external clinical target label files). Unsupervised or mechanistic scorers may ignore `train_labels` or blend with it.
- `source_disease`: optional disease string (`"asthma"` or `"atopic_dermatitis"`) indicating the disease context of `train_labels`. Defaults to `disease` when `None`. When `source_disease != disease`, this represents zero-shot cross-disease transfer from `source_disease` to `disease`.
- Returns: `dict[str, float]` containing every gene in `test_genes` mapped to a finite real-valued priority score (higher means higher therapeutic target priority).

```python
def predict_modulation_direction(
    disease: str,
    test_genes: list[str],
    train_directions: dict[str, int] | None = None,
) -> dict[str, float]:
    """Return P(inhibit) in [0.0, 1.0] for each Ensembl gene ID in test_genes (1=inhibit, 0=activate)."""
```

- `disease`: target disease string (`"asthma"` or `"atopic_dermatitis"`).
- `test_genes`: non-empty list of human Ensembl gene IDs.
- `train_directions`: optional mapping `{ensembl_gene_id: 0 | 1}` where `1` denotes inhibition/antagonism/blockade and `0` denotes activation/agonism/opening. When provided, any supervised fitting must use only `train_directions`.
- Returns: `dict[str, float]` containing every gene in `test_genes` mapped to a finite probability in `[0.0, 1.0]` representing `P(inhibit)` (values `>= 0.5` predict inhibition; values `< 0.5` predict activation).

```python
def score_target_pairs(
    disease: str,
    test_pairs: list[tuple[str, str]],
    train_pair_labels: dict[tuple[str, str], int] | None = None,
) -> dict[tuple[str, str], float]:
    """Return a finite synergy score for each (ensembl_id_a, ensembl_id_b) pair in test_pairs."""
```

- `disease`: target disease string (`"asthma"` or `"atopic_dermatitis"`).
- `test_pairs`: non-empty list of 2-tuples `(ensembl_id_a, ensembl_id_b)` of human Ensembl gene IDs.
- `train_pair_labels`: optional mapping `{(ensembl_id_a, ensembl_id_b): 0 | 1}` of training pair labels (`1` = synergistic/co-targeted pair, `0` = negative pair). When provided, any supervised fitting must use only `train_pair_labels`.
- Returns: `dict[tuple[str, str], float]` containing every pair in `test_pairs` mapped to a finite real-valued synergy score (higher means higher predicted therapeutic synergy).

#### Strict anti-leakage and runtime invariants

- **No clinical or ChEMBL label leakage**: `src/prioritizer.py` (and any precomputed feature or mechanistic reasoning tables it loads) must NOT load or reference clinical target/trial label files (`asthma_clinical_candidates.*`, `atopic_dermatitis_clinical_candidates.*`, `asthma_ad_combination_trials.csv`) and must NOT use clinical-stage or ChEMBL-drug/ligand columns as input features (`overall_score`, `dt_clinical`, `ds_clinical_precedence`, `prio_maxClinicalStage`, `tract_*_approved_drug`, `tract_*_advanced_clinical`, `tract_*_phase_1_clinical`, `tract_sm_high_quality_ligand`, `tract_sm_structure_with_ligand`, `tract_pr_small_molecule_binder`, `prio_hasLigand`, `prio_hasSmallMoleculeBinder`, `prio_hasHighQualityChemicalProbes`, `prio_hasSafetyEvent`, `n_safety_liabilities`).
- **Deterministic and offline-safe**: All three entry points must be deterministic given their inputs, make no external network or LLM API calls during execution (any literature or AI-guided mechanistic features must be precomputed during the experiment run and loaded from local workspace files), and have no side effects on disk.
- Must be importable via `importlib.util` without command-line arguments.

## Invocation

The scorer will import `src/prioritizer.py` via `importlib.util` and call
`score_targets`, `predict_modulation_direction`, and `score_target_pairs`
repeatedly on private held-out folds for asthma and atopic dermatitis
(both in-disease and cross-disease zero-shot transfer).

## What is measured (context only — do not tune)

- **single_target_auprc** (direction: max, mean leak-free out-of-fold AUPRC across asthma and atopic dermatitis for recovering held-out clinical therapeutic targets).
- **cross_disease_transfer_auprc** (direction: max, mean leak-free zero-shot cross-disease AUPRC transferring from asthma to atopic dermatitis and from atopic dermatitis to asthma on non-overlapping targets).
- **modulation_direction_balanced_accuracy** (direction: max, mean leak-free out-of-fold balanced accuracy across asthma and atopic dermatitis for predicting therapeutic modulation direction: inhibit vs. activate).
- **synergy_pair_auprc** (direction: max, mean leak-free out-of-fold AUPRC across asthma and atopic dermatitis for recovering synergistic target pairs against matched negative pairs).

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
