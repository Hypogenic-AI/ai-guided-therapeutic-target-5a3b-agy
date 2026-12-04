"""
Automated strict protocol, anti-leakage, offline-safety, and determinism verifier
for src/prioritizer.py against scoring/interface.md.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import socket
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parent.parent
PRI_PATH = WS / "src" / "prioritizer.py"
FEAT_DIR = WS / "artifacts" / "features"

BANNED_FILE_STRINGS = [
    "asthma_clinical_candidates",
    "atopic_dermatitis_clinical_candidates",
    "asthma_ad_combination_trials",
    "data/.test",
    "scoring/eval",
    "scoring/targets",
]

FORBIDDEN_EXACT = {
    "overall_score", "dt_clinical", "ds_clinical_precedence", "prio_maxClinicalStage",
    "tract_sm_high_quality_ligand", "tract_sm_structure_with_ligand",
    "tract_pr_small_molecule_binder", "prio_hasLigand", "prio_hasSmallMoleculeBinder",
    "prio_hasHighQualityChemicalProbes", "prio_hasSafetyEvent", "n_safety_liabilities",
}


def is_forbidden_col(col: str) -> bool:
    if col in FORBIDDEN_EXACT:
        return True
    if col.startswith("tract_") and (
        col.endswith("_approved_drug")
        or col.endswith("_advanced_clinical")
        or col.endswith("_phase_1_clinical")
    ):
        return True
    return False


def main():
    print("=" * 80)
    print("STRICT PROTOCOL & ANTI-LEAKAGE VERIFICATION OF src/prioritizer.py")
    print("=" * 80)

    # 1. Source-code check for banned file references
    src_text = PRI_PATH.read_text()
    for bad in BANNED_FILE_STRINGS:
        assert bad not in src_text, f"FAIL: banned reference {bad!r} found in src/prioritizer.py!"
    tree = ast.parse(src_text)
    top_funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for req in ("score_targets", "predict_modulation_direction", "score_target_pairs"):
        assert req in top_funcs, f"FAIL: missing required top-level function {req}"
    print("[PASS] Source-code anti-leakage & required top-level signatures verified.")

    # 2. Precomputed feature tables audit
    for pq in sorted(FEAT_DIR.glob("*.parquet")):
        df = pd.read_parquet(pq)
        bad_cols = [c for c in df.columns if is_forbidden_col(c)]
        assert not bad_cols, f"FAIL: forbidden columns {bad_cols} found in {pq.name}!"
    print(f"[PASS] All parquet files in {FEAT_DIR.relative_to(WS)} contain 0 forbidden columns.")

    # 3. Offline-safety monkey-patch + importlib.util load
    orig_connect = socket.socket.connect
    def blocked_connect(*args, **kwargs):
        raise RuntimeError("External network access forbidden during prioritizer execution!")
    socket.socket.connect = blocked_connect  # type: ignore[assignment]

    try:
        spec = importlib.util.spec_from_file_location("prioritizer_under_test", str(PRI_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Snapshot workspace files to assert zero disk side effects
        before_files = sorted(str(p) for p in (WS / "artifacts").rglob("*"))

        # Test genes (real Ensembl IDs + unseen edge-case gene)
        test_genes = [
            "ENSG00000077238",  # IL4R
            "ENSG00000143554",  # SLC27A3
            "ENSG00000099194",  # SCD
            "ENSG00000133019",  # CHRM3
            "ENSG00000074370",  # ATP2A3
            "ENSG99999999999",  # synthetic unseen gene
        ]
        synth_train = {
            "ENSG00000169194": 1, "ENSG00000145777": 1, "ENSG00000137033": 1,
            "ENSG00000169252": 1, "ENSG00000113580": 1, "ENSG00000163513": 1,
            "ENSG00000121410": 0, "ENSG00000175899": 0, "ENSG00000166535": 0,
            "ENSG00000128274": 0, "ENSG00000094914": 0, "ENSG00000081760": 0,
        }
        synth_dir = {
            "ENSG00000169194": 1, "ENSG00000145777": 1, "ENSG00000137033": 1,
            "ENSG00000169252": 0, "ENSG00000113580": 0, "ENSG00000163513": 1,
            "ENSG00000114737": 1, "ENSG00000118113": 1, "ENSG00000136699": 0,
            "ENSG00000162227": 0, "ENSG00000168394": 1, "ENSG00000172531": 0,
        }
        test_pairs = [
            ("ENSG00000077238", "ENSG00000143554"),
            ("ENSG00000143554", "ENSG00000077238"),  # reversed for symmetry check!
            ("ENSG00000099194", "ENSG00000133019"),
            ("ENSG00000074370", "ENSG99999999999"),
        ]
        synth_pairs = {
            ("ENSG00000169194", "ENSG00000145777"): 1,
            ("ENSG00000137033", "ENSG00000169252"): 1,
            ("ENSG00000113580", "ENSG00000169252"): 1,
            ("ENSG00000163513", "ENSG00000145777"): 1,
            ("ENSG00000121410", "ENSG00000175899"): 0,
            ("ENSG00000166535", "ENSG00000128274"): 0,
            ("ENSG00000094914", "ENSG00000081760"): 0,
            ("ENSG00000121410", "ENSG00000081760"): 0,
        }

        for dis in ("asthma", "atopic_dermatitis"):
            other = "atopic_dermatitis" if dis == "asthma" else "asthma"
            # Unsupervised & supervised & cross-disease score_targets
            s1 = mod.score_targets(dis, test_genes, train_labels=None)
            s2 = mod.score_targets(dis, test_genes, train_labels=synth_train, source_disease=dis)
            s2_rep = mod.score_targets(dis, test_genes, train_labels=synth_train, source_disease=dis)
            s3 = mod.score_targets(dis, test_genes, train_labels=synth_train, source_disease=other)
            for res in (s1, s2, s3):
                assert isinstance(res, dict) and set(res.keys()) == set(test_genes)
                assert all(isinstance(v, float) and math.isfinite(v) for v in res.values())
            assert s2 == s2_rep, f"Non-deterministic score_targets for {dis}!"

            # Direction prediction
            d1 = mod.predict_modulation_direction(dis, test_genes, train_directions=None)
            d2 = mod.predict_modulation_direction(dis, test_genes, train_directions=synth_dir)
            d2_rep = mod.predict_modulation_direction(dis, test_genes, train_directions=synth_dir)
            for res in (d1, d2):
                assert isinstance(res, dict) and set(res.keys()) == set(test_genes)
                assert all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in res.values())
            assert d2 == d2_rep, f"Non-deterministic predict_modulation_direction for {dis}!"

            # Pair scoring
            p1 = mod.score_target_pairs(dis, test_pairs, train_pair_labels=None)
            p2 = mod.score_target_pairs(dis, test_pairs, train_pair_labels=synth_pairs)
            p2_rep = mod.score_target_pairs(dis, test_pairs, train_pair_labels=synth_pairs)
            for res in (p1, p2):
                assert isinstance(res, dict) and set(res.keys()) == set(test_pairs)
                assert all(isinstance(v, float) and math.isfinite(v) for v in res.values())
                # Symmetry check
                assert abs(res[test_pairs[0]] - res[test_pairs[1]]) < 1e-12, "Pair score not order-invariant!"
            assert p2 == p2_rep, f"Non-deterministic score_target_pairs for {dis}!"

        after_files = sorted(str(p) for p in (WS / "artifacts").rglob("*"))
        assert before_files == after_files, "Disk side effects detected during execution!"
        print("[PASS] Offline safety, importlib.util loading, exact schemas, finite bounds, order invariance, determinism, and zero disk side effects verified!")
    finally:
        socket.socket.connect = orig_connect  # type: ignore[assignment]

    report = {"status": "ALL_CHECKS_PASSED", "checked_module": str(PRI_PATH.relative_to(WS))}
    (WS / "results" / "protocol_verification.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
