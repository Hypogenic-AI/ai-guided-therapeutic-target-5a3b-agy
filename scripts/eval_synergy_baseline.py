"""Baseline per-disease hard-negative synergy evaluation + hub/error diagnostics."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src.local_eval import build_benchmark_data, evaluate_synergy_only, load_module_from_path


def main() -> None:
    t0 = time.time()
    bench = build_benchmark_data(seed=42)
    pri = load_module_from_path("prioritizer", WS / "src" / "prioritizer.py")

    # Warmup cache
    t_load0 = time.time()
    pri._load_pair_cache()
    print(f"Cache load time: {time.time() - t_load0:.2f}s", flush=True)

    # Diagnostic: positive node degree distribution in pos_pairs
    for dis in ("asthma", "atopic_dermatitis"):
        plbl = bench["diseases"][dis]["hard_clin_pair_labels_10x"]
        pos_p = [p for p, y in plbl.items() if y == 1]
        neg_p = [p for p, y in plbl.items() if y == 0]
        pos_cnt = Counter(g for p in pos_p for g in p)
        neg_cnt = Counter(g for p in neg_p for g in p)
        top5 = pos_cnt.most_common(8)
        print(
            f"\n[{dis}] pos_pairs={len(pos_p)}, neg_clin10x={len(neg_p)}, "
            f"unique_pos_genes={len(pos_cnt)}, max_pos_deg={top5[0][1] if top5 else 0}",
            flush=True,
        )
        print(f"  Top-8 positive pair hub counts: {[(g, c, neg_cnt.get(g, 0)) for g, c in top5]}", flush=True)

    t_ev0 = time.time()
    res = evaluate_synergy_only(pri, bench, seed=42)
    ev_sec = time.time() - t_ev0
    print(f"\nSynergy benchmark runtime: {ev_sec:.2f}s", flush=True)

    print("\n=== BASELINE (current src/prioritizer.py) SYNERGY STRESS TESTS ===", flush=True)
    header = f"{'Metric':32s} | {'Asthma':>9s} | {'AtopicD':>9s} | {'Mean':>9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    rows = [
        ("easy_univ_5x_strat_auprc", "easy_univ_5x_strat_auprc"),
        ("easy_univ_5x_td_auprc", "easy_univ_5x_td_auprc"),
        ("easy_univ_5x_td5_auprc", "easy_univ_5x_td5_auprc"),
        ("hard_clin10x_strat_auprc", "hard_clin10x_strat_auprc"),
        ("hard_clin10x_td_auprc", "hard_clin10x_td_auprc"),
        ("hard_clin10x_td5_auprc", "hard_clin10x_td5_auprc"),
        ("hard_clin20x_strat_auprc", "hard_clin20x_strat_auprc"),
        ("hard_clin20x_td_auprc", "hard_clin20x_td_auprc"),
        ("hard_clin20x_td5_auprc", "hard_clin20x_td5_auprc"),
        ("hard_pool10x_strat_auprc", "hard_pool10x_strat_auprc"),
        ("hard_pool10x_td_auprc", "hard_pool10x_td_auprc"),
        ("hard_pool10x_td5_auprc", "hard_pool10x_td5_auprc"),
        ("hard_composite_auprc", "hard_composite_auprc"),
        ("hard_composite_td5_auprc", "hard_composite_td5_auprc"),
    ]
    for label, suf in rows:
        a = res.get(f"asthma_{suf}", float("nan"))
        d = res.get(f"atopic_dermatitis_{suf}", float("nan"))
        m = res.get(f"mean_{suf}", float("nan"))
        print(f"{label:32s} | {a:9.4f} | {d:9.4f} | {m:9.4f}", flush=True)

    # Single-fold timing check on hard_clin20x
    for dis in ("asthma", "atopic_dermatitis"):
        hplbl = bench["diseases"][dis]["hard_clin_pair_labels_20x"]
        hpairs = sorted(hplbl.keys())
        n_tr = int(0.8 * len(hpairs))
        tr_p = {hpairs[i]: int(hplbl[hpairs[i]]) for i in range(n_tr)}
        te_p = hpairs[n_tr:]
        t1 = time.time()
        _ = pri.score_target_pairs(dis, te_p, train_pair_labels=tr_p)
        print(f"Single-fold timing ({dis}, train={len(tr_p)}, test={len(te_p)}): {time.time() - t1:.3f}s", flush=True)

    out_path = WS / "results" / "synergy_baseline_v2.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved baseline to {out_path} (total {time.time() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
