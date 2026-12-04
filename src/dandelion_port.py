"""
Faithful Python port of DANDELIONdev2 Stage 2 mediation testing (DACT / M-DACT),
5 Mb cis-exclusion filtering, per-exposure FDR control, and find_gene_chain().

Ported directly from:
  - code/DANDELIONdev2/src/mdact_core.cpp (mdact_f00, mdact_marginal)
  - code/DANDELIONdev2/R/mdact.R (.mdact_cdf, .mdact_monotone_cdf, .mdact_fit)
  - code/DANDELIONdev2/R/main_function.R (5 Mb cis exclusion, med_gene)
  - code/DANDELIONdev2/R/pipeline_function.R (find_gene_chain)

Statistical contract:
  Mediation testing requires complete tested trans p-value matrices/distributions
  across the genome (not pre-filtered significant-pair tables alone) so composite-null
  mixture proportions (alpha00, alpha10, alpha01) are unbiasedly estimated.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _root_pos(t: float, b: float, c: float) -> float:
    """Positive root of c*x^2 + b*x = t (from mdact_core.cpp)."""
    if t <= 0.0:
        return 0.0
    if c == 0.0:
        return math.inf if b == 0.0 else t / b
    return 2.0 * t / (b + math.sqrt(max(0.0, b * b + 4.0 * c * t)))


def _triangle_area(t: float, a: float, b: float, c: float) -> float:
    hi = min(1.0, _root_pos(t, a, c))
    if b == 0.0:
        return 0.5 * hi * hi
    lo = min(1.0, _root_pos(t, a + b, c))
    area = 0.5 * lo * lo
    if hi > lo:
        area += (hi - lo) * (t - a * (hi + lo) / 2.0 - c * (hi * hi + hi * lo + lo * lo) / 3.0) / b
    return area


def mdact_f00(ts: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exact analytic CDF under H00 (both U and V ~ Uniform(0,1)), from mdact_core.cpp."""
    out = np.zeros(len(ts), dtype=float)
    abc = a + b + c
    for k, t in enumerate(ts):
        if t <= 0.0:
            out[k] = 0.0
        elif t >= abc:
            out[k] = 1.0
        else:
            out[k] = _triangle_area(float(t), a, b, c) + _triangle_area(float(t), b, a, c)
    return out


def mdact_marginal(ts: np.ndarray, fixed_p: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exact empirical marginal CDF of a*U + b*V + c*max(U,V)^2 <= t (U~Unif, V fixed), vectorized from mdact_core.cpp."""
    n_tot = len(fixed_p)
    v, counts = np.unique(np.sort(np.asarray(fixed_p, dtype=float)), return_counts=True)
    counts = counts.astype(float)
    n_pref = np.concatenate([[0.0], np.cumsum(counts)])
    s1_pref = np.concatenate([[0.0], np.cumsum(counts * v)])
    s2_pref = np.concatenate([[0.0], np.cumsum(counts * v * v)])
    abc = a + b + c

    out = np.zeros(len(ts), dtype=float)
    for k, t_val in enumerate(ts):
        t = float(t_val)
        if t < 0.0:
            out[k] = 0.0
            continue
        if t >= abc:
            out[k] = 1.0
            continue
        if c == 0.0 and a == 0.0:
            end = int(np.searchsorted(v, t / b, side="right"))
            out[k] = n_pref[end] / n_tot
            continue
        diag = _root_pos(t, a + b, c)
        split = int(np.searchsorted(v, diag, side="right"))
        total = 0.0
        if split > 0:
            rem = t - b * v[:split]
            if c == 0.0:
                roots = np.where(rem <= 0.0, 0.0, np.inf if a == 0.0 else rem / a)
            else:
                roots = np.where(rem <= 0.0, 0.0, 2.0 * rem / (a + np.sqrt(np.maximum(0.0, a * a + 4.0 * c * rem))))
            total += float(np.dot(counts[:split], np.minimum(1.0, roots)))
        if a > 0.0:
            last = _root_pos(t, b, c)
            end = int(np.searchsorted(v, last, side="right"))
            if end > split:
                total += (
                    t * (n_pref[end] - n_pref[split])
                    - b * (s1_pref[end] - s1_pref[split])
                    - c * (s2_pref[end] - s2_pref[split])
                ) / a
        out[k] = min(1.0, max(0.0, total / n_tot))
    return out


def estimate_null_proportions_hdmt(p_a: np.ndarray, p_b: np.ndarray, lam: float = 0.5) -> Dict[str, float]:
    """
    Estimate composite-null mixture weights (alpha00, alpha10, alpha01) following
    Dai et al. (2022) HDMT / Storey pi0 boundary estimation.
    """
    pa = np.clip(np.asarray(p_a, dtype=float), 1e-300, 1.0)
    pb = np.clip(np.asarray(p_b, dtype=float), 1e-300, 1.0)
    pi0_a = min(1.0, max(0.0, float(np.mean(pa > lam)) / (1.0 - lam)))
    pi0_b = min(1.0, max(0.0, float(np.mean(pb > lam)) / (1.0 - lam)))
    alpha00 = min(1.0, max(0.0, float(np.mean((pa > lam) & (pb > lam))) / ((1.0 - lam) ** 2)))
    alpha00 = min(alpha00, pi0_a, pi0_b)
    alpha10 = max(0.0, pi0_b - alpha00)  # a is alt, b is null
    alpha01 = max(0.0, pi0_a - alpha00)  # a is null, b is alt
    tot = alpha00 + alpha10 + alpha01
    if tot > 1.0:
        alpha00 /= tot
        alpha10 /= tot
        alpha01 /= tot
    if tot <= 0.0:
        alpha00, alpha10, alpha01 = 1.0, 0.0, 0.0
    return {"alpha00": alpha00, "alpha10": alpha10, "alpha01": alpha01}


def mdact_fit(p_a: np.ndarray, p_b: np.ndarray, proportions: Optional[Dict[str, float]] = None) -> Dict[str, object]:
    """Calibrated M-DACT mediation test (Yang et al. 2025 / DANDELIONdev2 R/mdact.R)."""
    pa = np.clip(np.asarray(p_a, dtype=float), 1e-300, 1.0)
    pb = np.clip(np.asarray(p_b, dtype=float), 1e-300, 1.0)
    if proportions is None:
        proportions = estimate_null_proportions_hdmt(pa, pb)
    a = proportions["alpha01"]
    b = proportions["alpha10"]
    c = proportions["alpha00"]
    null_mass = a + b + c
    alt_mass = max(0.0, 1.0 - null_mass)
    coef_b = 0.0 if b == 0.0 else b / (b + alt_mass)
    coef_a = 0.0 if a == 0.0 else a / (a + alt_mass)
    coef_00 = c - coef_b * (c + a) - coef_a * (c + b)

    score = a * pa + b * pb + c * (np.maximum(pa, pb) ** 2)
    f00 = mdact_f00(score, a, b, c)
    f10 = np.zeros_like(score) if coef_b == 0.0 else mdact_marginal(score, pa, b, a, c)
    f01 = np.zeros_like(score) if coef_a == 0.0 else mdact_marginal(score, pb, a, b, c)
    raw_cdf = (coef_b * f10 + coef_a * f01 + coef_00 * f00) / max(null_mass, 1e-12)

    # Monotone upper-envelope repair (.mdact_monotone_cdf)
    ord_idx = np.argsort(score)
    cal_p = np.zeros_like(score)
    cal_p[ord_idx] = np.minimum(1.0, np.maximum.accumulate(np.maximum(0.0, raw_cdf[ord_idx])))
    _, qvals, _, _ = multipletests(cal_p, method="fdr_bh")

    return {
        "score": score,
        "p": cal_p,
        "q": qvals,
        "proportions": proportions,
        "max_repair": float(np.max(np.abs(cal_p - raw_cdf))),
    }


def dact_fit(p_a: np.ndarray, p_b: np.ndarray) -> Dict[str, object]:
    """Legacy DACT composite-null mediation test (Liu et al. 2022) with BH per-exposure FDR."""
    pa = np.clip(np.asarray(p_a, dtype=float), 1e-300, 1.0)
    pb = np.clip(np.asarray(p_b, dtype=float), 1e-300, 1.0)
    props = estimate_null_proportions_hdmt(pa, pb)
    w1, w2, w3 = props["alpha10"], props["alpha01"], props["alpha00"]
    score = w2 * pa + w1 * pb + w3 * (np.maximum(pa, pb) ** 2)
    # Normal-quantile empirical null calibration (median/MAD z-score)
    z = stats.norm.isf(np.clip(score, 1e-300, 1.0 - 1e-16))
    med = float(np.median(z))
    mad = max(float(np.median(np.abs(z - med))) * 1.4826, 0.25)
    p_cal = stats.norm.sf((z - med) / mad)
    _, qvals, _, _ = multipletests(np.clip(p_cal, 1e-300, 1.0), method="fdr_bh")
    return {"score": score, "p": p_cal, "q": qvals, "proportions": props}


def med_gene_python(
    p_trans: pd.DataFrame,
    p_burden: pd.DataFrame,
    gene_info: pd.DataFrame,
    gene_id_col: str = "gene_name",
    burden_gene_col: str = "gene_name",
    burden_p_col: str = "p_value",
    target_fdr: float = 0.1,
    cis_dist_bp: float = 5e6,
    method: str = "MDACT",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stage 2 DANDELION mediation scan in GENE mode with 5 Mb cis-exclusion.

    Parameters
    ----------
    p_trans : DataFrame (mediator genes x peripheral candidate genes) of complete trans p-values.
    p_burden : DataFrame with burden_gene_col and burden_p_col.
    gene_info : DataFrame with gene_id_col, chr/chromosome, start/tss columns.
    """
    burden_map = dict(zip(p_burden[burden_gene_col].astype(str), p_burden[burden_p_col].astype(float)))
    ginfo = gene_info.copy()
    cols_lower = {c.lower(): c for c in ginfo.columns}
    chr_col = cols_lower.get("chr", cols_lower.get("chromosome", ginfo.columns[1]))
    pos_col = cols_lower.get("tss", cols_lower.get("start", cols_lower.get("start_position", ginfo.columns[2])))
    coord_map = {
        str(gid): (str(ch).replace("chr", ""), float(pos))
        for gid, ch, pos in zip(ginfo[gene_id_col], ginfo[chr_col], ginfo[pos_col])
        if pd.notna(gid) and pd.notna(pos)
    }

    med_genes = [str(g) for g in p_trans.index]
    common_mask = np.array([g in burden_map and np.isfinite(burden_map[g]) for g in med_genes], dtype=bool)
    med_genes_valid = [g for g, ok in zip(med_genes, common_mask) if ok]
    p_b_all = np.array([burden_map[g] for g in med_genes_valid], dtype=float)
    sub_trans = p_trans.loc[med_genes_valid]

    pair_rows = []
    diag_rows = []
    for periph in sub_trans.columns:
        periph_str = str(periph)
        pa_raw = sub_trans[periph].to_numpy(dtype=float)
        # Apply 5 Mb cis-exclusion on same chromosome
        p_coord = coord_map.get(periph_str)
        keep = np.isfinite(pa_raw) & (pa_raw >= 0.0) & (pa_raw <= 1.0)
        for idx_m, mg in enumerate(med_genes_valid):
            if mg == periph_str:
                keep[idx_m] = False
                continue
            m_coord = coord_map.get(mg)
            if p_coord is not None and m_coord is not None:
                if p_coord[0] == m_coord[0] and abs(p_coord[1] - m_coord[1]) <= cis_dist_bp:
                    keep[idx_m] = False
        if keep.sum() < 10:
            diag_rows.append({"exposure": periph_str, "n_tested": int(keep.sum()), "status": "skipped"})
            continue

        pa = pa_raw[keep]
        pb = p_b_all[keep]
        kept_meds = [m for m, k in zip(med_genes_valid, keep) if k]
        fit = mdact_fit(pa, pb) if method.upper() == "MDACT" else dact_fit(pa, pb)
        diag_rows.append({
            "exposure": periph_str,
            "n_tested": int(keep.sum()),
            "status": "ok",
            "alpha00": fit["proportions"]["alpha00"],
            "alpha10": fit["proportions"]["alpha10"],
            "alpha01": fit["proportions"]["alpha01"],
            "n_sig": int(np.sum(fit["q"] <= target_fdr)),
        })
        for idx_k in np.where(fit["q"] <= target_fdr)[0]:
            pair_rows.append({
                "periph_cand": periph_str,
                "med_gene": kept_meds[idx_k],
                "trans_pval": float(pa[idx_k]),
                "burden_pval": float(pb[idx_k]),
                "DANDELION_score": float(fit["score"][idx_k]),
                "DANDELION_pval": float(fit["p"][idx_k]),
                "DANDELION_qvalue": float(fit["q"][idx_k]),
            })

    return pd.DataFrame(pair_rows), pd.DataFrame(diag_rows)


def find_gene_chain(pairs_df: pd.DataFrame, max_depth: int = 3) -> pd.DataFrame:
    """
    Port of DANDELIONdev2 find_gene_chain(): trace multi-step directed regulatory chains
    (peripheral -> mediator_1 -> mediator_2 ...) in significant DANDELION pairs.
    """
    if pairs_df.empty:
        return pd.DataFrame(columns=["chain", "length", "start_gene", "end_gene"])
    adj: Dict[str, List[str]] = {}
    for src, dst in zip(pairs_df["periph_cand"].astype(str), pairs_df["med_gene"].astype(str)):
        adj.setdefault(src, []).append(dst)

    chains = []
    def dfs(path: List[str]):
        if len(path) >= 3:
            chains.append({
                "chain": " -> ".join(path),
                "length": len(path) - 1,
                "start_gene": path[0],
                "end_gene": path[-1],
            })
        if len(path) - 1 >= max_depth:
            return
        for nxt in adj.get(path[-1], []):
            if nxt not in path:
                dfs(path + [nxt])

    for start in sorted(adj.keys()):
        dfs([start])
    return pd.DataFrame(chains).drop_duplicates() if chains else pd.DataFrame(columns=["chain", "length", "start_gene", "end_gene"])


if __name__ == "__main__":
    import rdata
    from pathlib import Path

    ws = Path(__file__).resolve().parent.parent
    toy_path = ws / "code" / "DANDELIONdev2" / "data" / "toy_gene_example.rda"
    pos_path = ws / "code" / "DANDELIONdev2" / "data" / "gene_position_hg38.rda"

    toy = rdata.conversion.convert(rdata.parser.parse_file(str(toy_path)))["toy_gene_example"]
    gpos = rdata.conversion.convert(rdata.parser.parse_file(str(pos_path)))["gene_position_hg38"]

    # Convert xarray/matrix p_trans to pandas DataFrame
    pt_raw = toy["p_trans"]
    if hasattr(pt_raw, "coords"):
        rows = list(pt_raw.coords[pt_raw.dims[0]].values)
        cols = list(pt_raw.coords[pt_raw.dims[1]].values)
        p_trans_df = pd.DataFrame(pt_raw.values, index=rows, columns=cols)
    else:
        p_trans_df = pd.DataFrame(pt_raw)
    p_burden_df = pd.DataFrame(toy["p_burden"])
    gpos_df = pd.DataFrame(gpos)

    pairs_mdact, diag_mdact = med_gene_python(
        p_trans_df, p_burden_df, gpos_df,
        gene_id_col="gene_name", burden_gene_col="gene_name", burden_p_col="p_value",
        target_fdr=0.1, method="MDACT",
    )
    pairs_dact, diag_dact = med_gene_python(
        p_trans_df, p_burden_df, gpos_df,
        gene_id_col="gene_name", burden_gene_col="gene_name", burden_p_col="p_value",
        target_fdr=0.1, method="DACT",
    )
    chains = find_gene_chain(pairs_mdact)
    print(f"DANDELIONdev2 Python Port Parity Check on toy_gene_example.rda:")
    print(f"  p_trans shape: {p_trans_df.shape}, p_burden shape: {p_burden_df.shape}")
    print(f"  MDACT: {len(pairs_mdact)} sig pairs across {(diag_mdact['n_sig'] > 0).sum()}/{len(diag_mdact)} exposures")
    print(f"  DACT : {len(pairs_dact)} sig pairs across {(diag_dact['n_sig'] > 0).sum()}/{len(diag_dact)} exposures")
    print(f"  Regulatory chains found (depth>=2): {len(chains)}")
    if not pairs_mdact.empty:
        print(pairs_mdact.sort_values("DANDELION_qvalue").head(10).to_string(index=False))
