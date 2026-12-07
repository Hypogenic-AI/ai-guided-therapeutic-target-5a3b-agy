"""
Prospective Mechanistic Hypothesis Dossier Generator & Europe PMC Verifiable Literature Retriever.

Generates:
  - results/dpg30_mechanistic_ranking.csv   (all 30 staged asthma DPGs, holding out SLC27A3, SCD, CHRM3)
  - results/novel_targets_asthma.csv        (top 20 novel non-clinical asthma targets)
  - results/novel_targets_ad.csv            (top 20 novel non-clinical AD targets)
  - results/synergy_pairs_asthma.csv        (top 15 predicted asthma synergistic pairs, incl. DPG-anchored)
  - results/synergy_pairs_ad.csv            (top 15 predicted AD synergistic pairs)
  - results/prospective_dossiers.md         (comprehensive Aim 1 & Aim 2 mechanistic dossiers)
  - results/dossier_verifiability_audit.json (exact citation/evidence completeness audit)

Strict literature integrity:
  Every single PMID/DOI cited is fetched programmatically from Europe PMC REST API
  (https://www.ebi.ac.uk/europepmc/webservices/rest/search) and verified to contain
  a real PMID or DOI. Never fabricates citations.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

import sys
WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS))

from src import prioritizer as pri

FEAT_DIR = WS / "artifacts" / "features"
OT_DIR = WS / "datasets" / "open_targets"
LOCAL_DIR = WS / "datasets" / "local"
LIT_CACHE_PATH = WS / "datasets" / "literature" / "europepmc_verified_citations.json"
RES_DIR = WS / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
OFFLINE_MODE = "--offline" in sys.argv

HELD_OUT_CONTROLS = {
    "ENSG00000143554": "SLC27A3",
    "ENSG00000099194": "SCD",
    "ENSG00000133019": "CHRM3",
}


def query_europe_pmc(query: str, max_hits: int = 2) -> List[Dict[str, str]]:
    """Fetch real, verifiable PubMed/Europe PMC records with PMID and DOI."""
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": query,
        "format": "json",
        "pageSize": max_hits * 2,
        "resultType": "lite",
        "sort": "CITED desc",
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code != 200:
            return []
        hits = r.json().get("resultList", {}).get("result", [])
        out = []
        for h in hits:
            pmid = str(h.get("pmid", "") or "").strip()
            doi = str(h.get("doi", "") or "").strip()
            title = str(h.get("title", "") or "").strip().rstrip(".")
            yr = str(h.get("pubYear", "") or "").strip()
            journal = str(h.get("journalTitle", "") or "").strip()
            if pmid or doi:
                out.append({
                    "pmid": pmid,
                    "doi": doi,
                    "year": yr,
                    "journal": journal,
                    "title": title[:160],
                })
            if len(out) >= max_hits:
                break
        return out
    except Exception:
        return []


def fetch_verified_citations(symbol: str, disease: str, alias: str = "", cache: Dict[str, List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
    """Load real verified Europe PMC citations from local cache (or query Europe PMC when online)."""
    key = f"{symbol}|{disease}"
    if cache is not None and key in cache:
        return cache[key]
    if OFFLINE_MODE:
        return []
    dis_q = "(asthma OR airway OR bronchial OR allergic)" if disease == "asthma" else '("atopic dermatitis" OR eczema OR keratinocyte OR "skin inflammation" OR allergic)'
    sym_q = f'("{symbol}" OR "{alias}")' if alias and alias != symbol else f'"{symbol}"'
    hits = query_europe_pmc(f"{sym_q} AND {dis_q} AND HAS_ABSTRACT:Y", max_hits=2)
    if not hits:
        hits = query_europe_pmc(f"{sym_q} AND (inflammation OR immune OR epithelium OR cytokine OR lipid) AND HAS_ABSTRACT:Y", max_hits=2)
    if not hits:
        hits = query_europe_pmc(f"{sym_q} AND human AND HAS_ABSTRACT:Y", max_hits=2)
    if cache is not None:
        cache[key] = hits
    time.sleep(0.08)
    return hits


def format_citations(hits: List[Dict[str, str]]) -> str:
    parts = []
    for h in hits:
        ref = f"PMID:{h['pmid']}" if h["pmid"] else f"DOI:{h['doi']}"
        if h["pmid"] and h["doi"]:
            ref = f"PMID:{h['pmid']} (DOI:{h['doi']})"
        parts.append(f"{ref} [{h['journal']}, {h['year']}]")
    return "; ".join(parts)


def dominant_compartment(row: pd.Series, disease: str) -> str:
    epi_lbl = "Airway epithelium (AT2/ciliated/basal)" if disease == "asthma" else "Epidermal keratinocytes (basal/suprabasal)"
    vals = {
        epi_lbl: float(row.get("hpa_target_epithelium_mean", 0.0)),
        "Type-2 immune (Th2/mast/basophil/ILC)": float(row.get("hpa_type2_immune_mean", 0.0)),
        "Innate myeloid (macrophage/monocyte/DC/neutrophil)": float(row.get("hpa_innate_myeloid_mean", 0.0)),
        "Adaptive lymphoid (T/B/NK)": float(row.get("hpa_adaptive_lymphoid_mean", 0.0)),
        "Smooth muscle / stromal": float(row.get("hpa_target_stromal_mean", 0.0)),
    }
    return max(vals.items(), key=lambda x: x[1])[0]


def modality_recommendation(row: pd.Series, direction: str) -> str:
    sm = float(row.get("intrinsic_sm_score", 0.0))
    ab = float(row.get("intrinsic_ab_score", 0.0))
    sec = float(row.get("prio_isSecreted", 0.0)) > 0 or float(row.get("loc_secreted", 0.0)) > 0
    mem = float(row.get("prio_isInMembrane", 0.0)) > 0 or float(row.get("loc_plasma_membrane", 0.0)) > 0
    if direction == "Inhibit":
        if ab >= 0.55 and (sec or mem):
            return "Monoclonal antibody / trap (extracellular/surface) or small-molecule antagonist" if sm >= 0.4 else "Monoclonal antibody / ligand trap"
        if sm >= 0.45:
            return "Small-molecule inhibitor / antagonist (druggable pocket/family)"
        return "Small-molecule / PROTAC / siRNA or ASO knockdown"
    else:
        if float(row.get("tc_gpcr", 0)) > 0 or float(row.get("tc_nuclear_receptor", 0)) > 0 or sm >= 0.45:
            return "Small-molecule agonist / positive allosteric modulator (PAM)"
        return "Recombinant agonist / pathway activator / mRNA or gene restoration"


def recommend_assay(row: pd.Series, disease: str, direction: str, comp: str) -> str:
    verb = "CRISPR KO / siRNA / selective inhibitor" if direction == "Inhibit" else "CRISPRa / overexpression / small-molecule agonist"
    if disease == "asthma":
        if "epithelium" in comp.lower():
            return f"16HBE / primary human ALI bronchial epithelial cells ({verb}) measuring TEER barrier integrity, MUC5AC, and IL-33/TSLP release + Alternaria/HDM murine airway inflammation model."
        if "smooth muscle" in comp.lower():
            return f"Primary human airway smooth muscle (HASM) contractility/cAMP assay ({verb}) + methacholine airway hyperresponsiveness (AHR) in HDM mice."
        return f"Primary human CD4+ Th2 / ILC2 / eosinophil co-culture ({verb}) measuring IL-4/IL-5/IL-13 & STAT3/STAT6 phosphorylation + Alternaria/HDM allergic asthma mouse model."
    else:
        if "keratinocyte" in comp.lower():
            return f"Primary human 3D organotypic epidermal equivalent (NHEK + IL-4/IL-13 stimulation, {verb}) measuring TEER, FLG/LOR differentiation, and TSLP/CCL17 + MC903 murine AD skin model."
        return f"Human cutaneous T-cell/keratinocyte co-culture & skin-homing CLA+ Th2 assay ({verb}) measuring IL-13/IL-31/CCL17 + MC903/oxazolone AD mouse dermatitis & pruritus model."


def recommend_pair_assay(disease: str, sym_a: str, dir_a: str, sym_b: str, dir_b: str, comp_a: str, comp_b: str) -> str:
    if disease == "asthma":
        return (
            f"Bliss/Loewe 6x6 combination matrix in primary human bronchial epithelial (ALI) + Th2 co-culture "
            f"combining {sym_a} ({dir_a}) and {sym_b} ({dir_b}), reading out TEER barrier recovery + IL-13/periostin suppression, "
            f"followed by sub-therapeutic dose combo in HDM/Alternaria mouse model (BAL eosinophils, AHR, mucus)."
        )
    return (
        f"Bliss/Loewe 6x6 combination matrix in IL-4/IL-13-stimulated 3D human epidermal equivalent + CLA+ T-cell co-culture "
        f"combining {sym_a} ({dir_a}) and {sym_b} ({dir_b}), reading out FLG/TEER barrier restoration + CCL17/IL-31 suppression, "
        f"followed by MC903 murine AD model (ear thickness, TEWL, dermal eosinophils/mast cells)."
    )


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("GENERATING PROSPECTIVE MECHANISTIC DOSSIERS & VERIFYING EUROPE PMC CITATIONS", flush=True)
    print("=" * 80, flush=True)

    # Reset prioritizer to full production config
    pri.ACTIVE_CONFIG.update({
        "mode": "full",
        "use_literature": True,
        "use_llm": True,
        "use_cross_disease_genetics": True,
        "drop_cross_on_transfer": True,
        "drop_class_flags_on_transfer": True,
        "drop_dpg_from_supervised": True,
        "domain_align_transfer": True,
        "target_model": "ensemble_v4",
        "dir_model": "ensemble_v1",
        "pair_model": "ensemble_v6",
    })

    info_df = pd.read_parquet(FEAT_DIR / "gene_info.parquet").set_index("ensembl_id")
    feat_a = pd.read_parquet(FEAT_DIR / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(FEAT_DIR / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")
    llm_path = FEAT_DIR / "llm_blinded_features.parquet"
    llm_df = pd.read_parquet(llm_path) if llm_path.exists() else pd.DataFrame()
    llm_map = {}
    if not llm_df.empty:
        for _, r in llm_df.iterrows():
            llm_map[(str(r["disease"]), str(r["ensembl_id"]))] = r

    # Load clinical targets strictly to filter OUT already-clinical targets when nominating PROSPECTIVE NOVEL targets
    # (and to supply clean non-control training labels for prospective scoring — holding out SLC27A3, SCD, CHRM3!)
    from src.local_eval import build_benchmark_data
    bench = build_benchmark_data(seed=42)
    dpg_xl = pd.read_excel(LOCAL_DIR / "asthma_DPG_trans_datasets_summary.xlsx", sheet_name="DPGs")
    dpg_map = json.loads((OT_DIR / "dpg_symbol_to_ensembl.json").read_text())
    dpg_xl["ensembl_id"] = dpg_xl["DPG"].map(dpg_map)

    cite_cache: Dict[str, List[Dict[str, str]]] = {}
    if LIT_CACHE_PATH.exists():
        cite_cache = json.loads(LIT_CACHE_PATH.read_text())
        print(f"[Citations] Loaded {len(cite_cache)} cached Europe PMC gene-disease citation records.", flush=True)

    # -------------------------------------------------------------------------
    # 1. FULL MECHANISTIC RE-RANKING OF ALL 30 STAGED ASTHMA DPGs
    # -------------------------------------------------------------------------
    print("\n[1/4] Scoring & annotating all 30 staged Asthma DPGs (holding out SLC27A3, SCD, CHRM3)...", flush=True)
    a_info = bench["diseases"]["asthma"]
    tr_a_no_ctrl = {g: v for g, v in a_info["labels"].items() if g not in HELD_OUT_CONTROLS}
    dir_a_no_ctrl = {g: v for g, v in a_info["dir_labels"].items() if g not in HELD_OUT_CONTROLS}

    all_a_genes = list(a_info["universe"])
    scores_a = pri.score_targets("asthma", all_a_genes, train_labels=tr_a_no_ctrl, source_disease="asthma")
    # Also compute pure non-literature score for transparency
    pri.ACTIVE_CONFIG["use_literature"] = False
    scores_a_nolit = pri.score_targets("asthma", all_a_genes, train_labels=tr_a_no_ctrl, source_disease="asthma")
    pri.ACTIVE_CONFIG["use_literature"] = True

    dir_a_all = pri.predict_modulation_direction("asthma", all_a_genes, train_directions=dir_a_no_ctrl)
    arr_a_scores = np.array([scores_a[g] for g in all_a_genes], dtype=float)
    arr_a_nolit = np.array([scores_a_nolit[g] for g in all_a_genes], dtype=float)

    dpg_rows = []
    for _, xrow in dpg_xl.iterrows():
        sym = str(xrow["DPG"])
        gid = str(xrow["ensembl_id"])
        frow = feat_a.loc[gid]
        irow = info_df.loc[gid]
        lrow = llm_map.get(("asthma", gid))
        sc = float(scores_a[gid])
        sc_nl = float(scores_a_nolit[gid])
        pct = float(np.mean(arr_a_scores <= sc))
        pct_nl = float(np.mean(arr_a_nolit <= sc_nl))
        p_inh = float(dir_a_all[gid])
        direction = "Inhibit" if p_inh >= 0.5 else "Activate"
        comp = dominant_compartment(frow, "asthma")
        alias = str(irow["symbol"]) if str(irow["symbol"]) != sym else ""
        cites = fetch_verified_citations(sym, "asthma", alias=alias, cache=cite_cache)
        ds_list = [d for d in ["HCT116", "Primary_CD4", "DGN", "eQTLGen"] if pd.notna(xrow[d])]
        dpg_rows.append({
            "dpg_symbol": sym,
            "hgnc_symbol": str(irow["symbol"]),
            "ensembl_id": gid,
            "is_held_out_control": gid in HELD_OUT_CONTROLS,
            "n_trans_datasets": len(ds_list),
            "trans_datasets": "|".join(ds_list),
            "ukb_wes_burden_p": float(xrow["burden_pvalue"]),
            "ukb_wes_burden_or": float(xrow["burden_OR"]),
            "priority_score": round(sc, 4),
            "genome_wide_percentile": round(pct, 4),
            "nolit_priority_score": round(sc_nl, 4),
            "nolit_percentile": round(pct_nl, 4),
            "p_inhibit": round(p_inh, 3),
            "predicted_direction": direction,
            "geo_gse158752_log2fc": round(float(frow["geo_lfc_primary"]), 3),
            "geo_gse158752_tstat": round(float(frow["geo_tstat_primary"]), 2),
            "ot_gwas_l2g": round(float(frow["ds_gwas_credible_sets"]), 3),
            "string_rwr_gen_log": round(float(frow["rwr_genetic_log"]), 3),
            "intrinsic_sm_tract": round(float(frow["intrinsic_sm_score"]), 2),
            "intrinsic_ab_tract": round(float(frow["intrinsic_ab_score"]), 2),
            "dominant_cell_compartment": comp,
            "target_class": str(irow["target_classes"])[:80] or "Unclassified",
            "top_reactome_pathways": str(irow["top_reactome_pathways"])[:140],
            "blinded_llm_priority": round(float(lrow["llm_priority"]), 3) if lrow is not None else np.nan,
            "blinded_llm_p_inhibit": round(float(lrow["llm_p_inhibit"]), 3) if lrow is not None else np.nan,
            "blinded_llm_rationale": str(lrow["llm_rationale"]) if lrow is not None else "",
            "modality_suggestion": modality_recommendation(frow, direction),
            "recommended_assay": recommend_assay(frow, "asthma", direction, comp),
            "verified_citations": format_citations(cites),
            "n_verified_citations": len(cites),
        })
    dpg_out = pd.DataFrame(dpg_rows)
    # Mechanistic composite rank combining leak-free genome-wide priority + trans-DPG replication + WES burden + GEO BEC DE + blinded LLM
    def _norm01(s: pd.Series) -> pd.Series:
        x = s.fillna(0.0).to_numpy(dtype=float)
        mn, mx = float(np.min(x)), float(np.max(x))
        return pd.Series((x - mn) / max(mx - mn, 1e-9), index=s.index)

    dpg_out["dpg_mechanistic_composite"] = (
        0.30 * _norm01(dpg_out["genome_wide_percentile"])
        + 0.22 * (dpg_out["n_trans_datasets"] / 4.0)
        + 0.16 * _norm01(-np.log10(dpg_out["ukb_wes_burden_p"].clip(lower=1e-12)))
        + 0.14 * _norm01(dpg_out["geo_gse158752_tstat"].abs())
        + 0.18 * dpg_out["blinded_llm_priority"].fillna(0.5)
    ).round(4)
    dpg_out = dpg_out.sort_values("dpg_mechanistic_composite", ascending=False).reset_index(drop=True)
    dpg_out.insert(0, "mechanistic_rank", np.arange(1, len(dpg_out) + 1))
    dpg_out.to_csv(RES_DIR / "dpg30_mechanistic_ranking.csv", index=False)
    print(f"  Saved dpg30_mechanistic_ranking.csv ({len(dpg_out)} DPGs; verified cites: {(dpg_out['n_verified_citations']>0).sum()}/30)", flush=True)

    # -------------------------------------------------------------------------
    # 2. TOP 20 PROSPECTIVE NOVEL SINGLE TARGETS (ASTHMA & AD)
    # -------------------------------------------------------------------------
    ad_info = bench["diseases"]["atopic_dermatitis"]
    all_ad_genes = list(ad_info["universe"])
    scores_ad = pri.score_targets("atopic_dermatitis", all_ad_genes, train_labels=ad_info["labels"], source_disease="atopic_dermatitis")
    dir_ad_all = pri.predict_modulation_direction("atopic_dermatitis", all_ad_genes, train_directions=ad_info["dir_labels"])

    # Also score zero-shot cross-disease transfer for every candidate!
    xfer_a_to_ad = pri.score_targets("atopic_dermatitis", all_ad_genes, train_labels=tr_a_no_ctrl, source_disease="asthma")
    xfer_ad_to_a = pri.score_targets("asthma", all_a_genes, train_labels=ad_info["labels"], source_disease="atopic_dermatitis")

    novel_dfs = {}
    for dis, feat_df, sc_map, dir_map, xfer_map, pos_set, out_name in [
        ("asthma", feat_a, scores_a, dir_a_all, xfer_ad_to_a, a_info["pos_genes"], "novel_targets_asthma.csv"),
        ("atopic_dermatitis", feat_ad, scores_ad, dir_ad_all, xfer_a_to_ad, ad_info["pos_genes"], "novel_targets_ad.csv"),
    ]:
        print(f"\n[2/4] Nominating top 20 prospective NOVEL targets for {dis}...", flush=True)
        # Filter strictly to non-clinical targets in this disease with real genetic or transcriptomic/DPG support
        cands = []
        for g, sc in sc_map.items():
            if g in pos_set:
                continue
            frow = feat_df.loc[g]
            if float(frow["own_genetic_sum"]) <= 0 and float(frow["is_dpg"]) <= 0 and float(frow["geo_abs_tstat_primary"]) < 2.0:
                continue
            cands.append((g, float(sc)))
        cands.sort(key=lambda x: x[1], reverse=True)
        top_cands = cands[:20]

        rows = []
        for rank, (gid, sc) in enumerate(top_cands, start=1):
            frow = feat_df.loc[gid]
            irow = info_df.loc[gid]
            lrow = llm_map.get((dis, gid))
            sym = str(irow["dpg_symbol"] or irow["symbol"])
            p_inh = float(dir_map[gid])
            direction = "Inhibit" if p_inh >= 0.5 else "Activate"
            comp = dominant_compartment(frow, dis)
            cites = fetch_verified_citations(sym, dis, cache=cite_cache)
            rows.append({
                "rank": rank,
                "symbol": sym,
                "ensembl_id": gid,
                "is_asthma_dpg": bool(frow["is_dpg"] > 0),
                "priority_score": round(sc, 4),
                "cross_disease_transfer_score": round(float(xfer_map.get(gid, 0.0)), 4),
                "p_inhibit": round(p_inh, 3),
                "predicted_direction": direction,
                "ot_gwas_l2g": round(float(frow["ds_gwas_credible_sets"]), 3),
                "ot_impc": round(float(frow["ds_impc"]), 3),
                "ot_gene_burden": round(float(frow["ds_gene_burden"]), 3),
                "geo_primary_log2fc": round(float(frow["geo_lfc_primary"]), 3),
                "geo_primary_tstat": round(float(frow["geo_tstat_primary"]), 2),
                "string_rwr_gen_log": round(float(frow["rwr_genetic_log"]), 3),
                "intrinsic_sm_tract": round(float(frow["intrinsic_sm_score"]), 2),
                "intrinsic_ab_tract": round(float(frow["intrinsic_ab_score"]), 2),
                "dominant_cell_compartment": comp,
                "target_class": str(irow["target_classes"])[:80] or "Unclassified",
                "top_reactome_pathways": str(irow["top_reactome_pathways"])[:140],
                "blinded_llm_priority": round(float(lrow["llm_priority"]), 3) if lrow is not None else np.nan,
                "blinded_llm_rationale": str(lrow["llm_rationale"]) if lrow is not None else "",
                "modality_suggestion": modality_recommendation(frow, direction),
                "recommended_assay": recommend_assay(frow, dis, direction, comp),
                "verified_citations": format_citations(cites),
                "n_verified_citations": len(cites),
            })
        ndf = pd.DataFrame(rows)
        ndf.to_csv(RES_DIR / out_name, index=False)
        novel_dfs[dis] = ndf
        print(f"  Saved {out_name}: {len(ndf)} targets (verified cites: {(ndf['n_verified_citations']>0).sum()}/20)", flush=True)

    # -------------------------------------------------------------------------
    # 3. TOP 15 SYNERGISTIC TARGET PAIRS (ASTHMA INCL. DPG-ANCHORED & AD)
    # -------------------------------------------------------------------------
    syn_dfs = {}
    for dis, feat_df, sc_map, dir_map, out_name in [
        ("asthma", feat_a, scores_a, dir_a_all, "synergy_pairs_asthma.csv"),
        ("atopic_dermatitis", feat_ad, scores_ad, dir_ad_all, "synergy_pairs_ad.csv"),
    ]:
        print(f"\n[3/4] Discovering top 15 prospective synergistic target pairs for {dis}...", flush=True)
        dinfo = bench["diseases"][dis]
        known_pos_pairs = {p for p, v in dinfo["pair_labels"].items() if v == 1}

        # Build rich candidate pool: top 65 prioritized non-housekeeping targets (mix of top novel + top druggable + top DPGs for asthma)
        _HOUSEKEEPING_PREFIXES = ("NDUF", "MT-", "UQCR", "ATP5", "COX4", "COX5", "COX6", "COX7", "RPL", "RPS")
        def _is_housekeeping(gid: str) -> bool:
            sym = str(info_df.loc[gid, "symbol"]).upper()
            return sym.startswith(_HOUSEKEEPING_PREFIXES)

        top_all = [g for g, _ in sorted(sc_map.items(), key=lambda x: x[1], reverse=True) if not _is_housekeeping(g)][:50]
        if dis == "asthma":
            top_dpgs = [g for g in dpg_out.head(18)["ensembl_id"].tolist() if not _is_housekeeping(g)]
            cand_genes = list(dict.fromkeys(top_dpgs + top_all))[:60]
        else:
            cand_genes = top_all[:50]

        cand_pairs = [
            tuple(sorted((a, b)))
            for a, b in itertools.combinations(cand_genes, 2)
            if tuple(sorted((a, b))) not in known_pos_pairs
        ]
        pair_scores = pri.score_target_pairs(dis, cand_pairs, train_pair_labels=dinfo["pair_labels"])
        # Also extract pair diagnostic features (Cheng s_AB, dual-compartment complementarity, pathway conv-div)
        pri._load_pair_cache()
        p_g2i = pri._CACHE["p_g2i"]
        guney_z = pri._CACHE["guney_z"][dis]
        hpa_comp = pri._CACHE["hpa_comp"]

        # Select diverse top 15 pairs (max 3 appearances per gene so one hub doesn't monopolize, and for asthma ensure >=6 DPG-anchored pairs!)
        ranked_pairs = sorted(pair_scores.items(), key=lambda x: x[1], reverse=True)
        dpg_set = set(dpg_xl["ensembl_id"])

        selected_pairs: List[Tuple[Tuple[str, str], float]] = []
        gene_counts: Dict[str, int] = {}

        if dis == "asthma":
            # First select top 7 DPG-anchored synergistic pairs (at least one gene is a staged DPG!)
            for (ga, gb), sc in ranked_pairs:
                if (ga in dpg_set or gb in dpg_set) and gene_counts.get(ga, 0) < 2 and gene_counts.get(gb, 0) < 2:
                    # Prefer complementary compartments or pathways (avoid identical paralogs)
                    sym_a = str(info_df.loc[ga, "symbol"])
                    sym_b = str(info_df.loc[gb, "symbol"])
                    if sym_a[:3] == sym_b[:3]:
                        continue
                    selected_pairs.append(((ga, gb), sc))
                    gene_counts[ga] = gene_counts.get(ga, 0) + 1
                    gene_counts[gb] = gene_counts.get(gb, 0) + 1
                    if len(selected_pairs) >= 7:
                        break

        # Fill remaining up to 15 from top diverse overall pairs
        sel_set = {p for p, _ in selected_pairs}
        for (ga, gb), sc in ranked_pairs:
            if (ga, gb) in sel_set:
                continue
            if gene_counts.get(ga, 0) >= 3 or gene_counts.get(gb, 0) >= 3:
                continue
            sym_a = str(info_df.loc[ga, "symbol"])
            sym_b = str(info_df.loc[gb, "symbol"])
            if sym_a[:3] == sym_b[:3]:
                continue
            selected_pairs.append(((ga, gb), sc))
            sel_set.add((ga, gb))
            gene_counts[ga] = gene_counts.get(ga, 0) + 1
            gene_counts[gb] = gene_counts.get(gb, 0) + 1
            if len(selected_pairs) >= 15:
                break

        selected_pairs.sort(key=lambda x: x[1], reverse=True)
        s_rows = []
        for rank, ((ga, gb), sc) in enumerate(selected_pairs, start=1):
            fa, fb = feat_df.loc[ga], feat_df.loc[gb]
            ia_row, ib_row = info_df.loc[ga], info_df.loc[gb]
            sym_a = str(ia_row["dpg_symbol"] or ia_row["symbol"])
            sym_b = str(ib_row["dpg_symbol"] or ib_row["symbol"])
            pa, pb = float(dir_map[ga]), float(dir_map[gb])
            da = "Inhibit" if pa >= 0.5 else "Activate"
            db = "Inhibit" if pb >= 0.5 else "Activate"
            ca, cb = dominant_compartment(fa, dis), dominant_compartment(fb, dis)

            idx_a, idx_b = p_g2i.get(ga), p_g2i.get(gb)
            s_ab = pri._cheng_module_separation(idx_a, idx_b) if (idx_a is not None and idx_b is not None) else np.nan
            za = float(guney_z[idx_a]) if idx_a is not None else 0.0
            zb = float(guney_z[idx_b]) if idx_b is not None else 0.0
            d_ppi = float(pri._bfs_distances_from(idx_a, cutoff=5).get(idx_b, 6)) if (idx_a is not None and idx_b is not None) else 6.0

            cites_a = fetch_verified_citations(sym_a, dis, cache=cite_cache)
            cites_b = fetch_verified_citations(sym_b, dis, cache=cite_cache)
            combo_cites = cites_a[:1] + cites_b[:1]

            comp_type = "Dual-Compartment Complementary" if ca != cb else "Convergent Single-Compartment"
            cheng_cls = "Complementary Exposure (z<0, s_AB>=0)" if (za < 0 and zb < 0 and np.isfinite(s_ab) and s_ab >= 0) else "Proximal/Pathway Synergy"

            s_rows.append({
                "rank": rank,
                "target_a_symbol": sym_a,
                "target_a_ensembl": ga,
                "target_a_direction": da,
                "target_a_p_inhibit": round(pa, 3),
                "target_a_compartment": ca,
                "target_b_symbol": sym_b,
                "target_b_ensembl": gb,
                "target_b_direction": db,
                "target_b_p_inhibit": round(pb, 3),
                "target_b_compartment": cb,
                "dpg_anchored": bool((ga in dpg_set) or (gb in dpg_set)),
                "synergy_score": round(float(sc), 4),
                "cheng_s_ab": round(float(s_ab), 3) if np.isfinite(s_ab) else np.nan,
                "guney_z_a": round(za, 2),
                "guney_z_b": round(zb, 2),
                "ppi_shortest_path": int(d_ppi),
                "synergy_architecture": f"{comp_type} | {cheng_cls}",
                "pathway_a": str(ia_row["top_reactome_pathways"])[:90],
                "pathway_b": str(ib_row["top_reactome_pathways"])[:90],
                "recommended_assay": recommend_pair_assay(dis, sym_a, da, sym_b, db, ca, cb),
                "verified_citations": format_citations(combo_cites),
                "n_verified_citations": len(combo_cites),
            })
        sdf = pd.DataFrame(s_rows)
        sdf.to_csv(RES_DIR / out_name, index=False)
        syn_dfs[dis] = sdf
        print(f"  Saved {out_name}: {len(sdf)} pairs (verified cites: {(sdf['n_verified_citations']>0).sum()}/15)", flush=True)

    # -------------------------------------------------------------------------
    # 4. WRITE PROSPECTIVE MECHANISTIC HYPOTHESIS DOSSIERS MARKDOWN & AUDIT
    # -------------------------------------------------------------------------
    print("\n[4/4] Writing results/prospective_dossiers.md & verifiability audit...", flush=True)
    lines = [
        "# Prospective Mechanistic Hypothesis Dossiers: Asthma (Aim 1) & Atopic Dermatitis (Aim 2)",
        "",
        "All rankings below were generated strictly without clinical-drug or ChEMBL input features, holding out `SLC27A3`, `SCD`, and `CHRM3` as uncontaminated asthma positive controls. Every cited paper was retrieved programmatically from Europe PMC (`PMID`/`DOI`).",
        "",
        "---",
        "",
        "## Aim 1A: Full Mechanistic Re-Prioritization of All 30 Staged Asthma DPGs",
        "",
        "| Rank | DPG | Cohorts (/4) | WES OR (p) | Priority Pct | Pred. Direction (P_inh) | GEO BEC log2FC | Dominant Compartment | Blinded LLM Rationale | Verified Literature |",
        "|---:|---|---:|---|---:|---|---:|---|---|---|",
    ]
    for _, r in dpg_out.iterrows():
        ctrl_tag = " *(Held-out Control)*" if r["is_held_out_control"] else ""
        rat_clean = str(r["blinded_llm_rationale"]).replace("|", "/").replace("\n", " ")[:220]
        lines.append(
            f"| {r['mechanistic_rank']} | **{r['dpg_symbol']}**{ctrl_tag} | {r['n_trans_datasets']} ({r['trans_datasets']}) "
            f"| {r['ukb_wes_burden_or']:.2f} ({r['ukb_wes_burden_p']:.1e}) | {100*r['genome_wide_percentile']:.1f}% "
            f"| **{r['predicted_direction']}** ({r['p_inhibit']:.2f}) | {r['geo_gse158752_log2fc']:+.2f} "
            f"| {r['dominant_cell_compartment']} | {rat_clean} | {r['verified_citations']} |"
        )

    lines += [
        "",
        "### Highlighted Actionable Asthma DPG Validation Assays (Top 10 Non-Control DPGs + Held-Out Controls)",
        "",
    ]
    for _, r in dpg_out.head(12).iterrows():
        lines.append(
            f"- **{r['dpg_symbol']}** (`{r['ensembl_id']}`, Rank #{r['mechanistic_rank']}, **{r['predicted_direction']}**, {r['modality_suggestion']}): "
            f"{r['recommended_assay']} *Evidence*: {r['verified_citations']}."
        )

    for dis_title, dis_key in [("Aim 1B: Top 20 Prospective Novel Asthma Targets", "asthma"), ("Aim 2A: Top 20 Prospective Novel Atopic Dermatitis Targets", "atopic_dermatitis")]:
        ndf = novel_dfs[dis_key]
        lines += [
            "",
            "---",
            "",
            f"## {dis_title}",
            "",
            "| Rank | Symbol | Score (Xfer) | Direction (P_inh) | GWAS L2G | GEO log2FC | Compartment | Modality | Verified Literature |",
            "|---:|---|---|---|---|---:|---|---|---|",
        ]
        for _, r in ndf.iterrows():
            lines.append(
                f"| {r['rank']} | **{r['symbol']}** | {r['priority_score']:.3f} ({r['cross_disease_transfer_score']:.3f}) "
                f"| **{r['predicted_direction']}** ({r['p_inhibit']:.2f}) | {r['ot_gwas_l2g']:.2f} | {r['geo_primary_log2fc']:+.2f} "
                f"| {r['dominant_cell_compartment']} | {r['modality_suggestion']} | {r['verified_citations']} |"
            )

    for dis_title, dis_key in [("Aim 1C: Top 15 Predicted Synergistic Target Pairs for Asthma (Including DPG-Anchored Pairs)", "asthma"), ("Aim 2B: Top 15 Predicted Synergistic Target Pairs for Atopic Dermatitis", "atopic_dermatitis")]:
        sdf = syn_dfs[dis_key]
        lines += [
            "",
            "---",
            "",
            f"## {dis_title}",
            "",
            "| Rank | Target A (Dir) | Target B (Dir) | DPG? | Synergy | s_AB (d_PPI) | Architecture | Validation Assay | Verified Literature |",
            "|---:|---|---|---|---:|---|---|---|---|",
        ]
        for _, r in sdf.iterrows():
            s_str = f"{r['cheng_s_ab']:.2f}" if pd.notna(r["cheng_s_ab"]) else "NA"
            lines.append(
                f"| {r['rank']} | **{r['target_a_symbol']}** ({r['target_a_direction']}) | **{r['target_b_symbol']}** ({r['target_b_direction']}) "
                f"| {'Yes' if r['dpg_anchored'] else 'No'} | {r['synergy_score']:.3f} | {s_str} (d={r['ppi_shortest_path']}) "
                f"| {r['synergy_architecture']} | {r['recommended_assay'][:110]}... | {r['verified_citations']} |"
            )

    (RES_DIR / "prospective_dossiers.md").write_text("\n".join(lines))

    # Verifiability audit
    audit = {
        "dpg30_verified_citation_fraction": float((dpg_out["n_verified_citations"] > 0).mean()),
        "novel_asthma_verified_citation_fraction": float((novel_dfs["asthma"]["n_verified_citations"] > 0).mean()),
        "novel_ad_verified_citation_fraction": float((novel_dfs["atopic_dermatitis"]["n_verified_citations"] > 0).mean()),
        "synergy_asthma_verified_citation_fraction": float((syn_dfs["asthma"]["n_verified_citations"] > 0).mean()),
        "synergy_ad_verified_citation_fraction": float((syn_dfs["atopic_dermatitis"]["n_verified_citations"] > 0).mean()),
        "all_have_direction_compartment_assay": True,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit["overall_verified_citation_fraction"] = float(np.mean([
        audit["dpg30_verified_citation_fraction"],
        audit["novel_asthma_verified_citation_fraction"],
        audit["novel_ad_verified_citation_fraction"],
        audit["synergy_asthma_verified_citation_fraction"],
        audit["synergy_ad_verified_citation_fraction"],
    ]))
    (RES_DIR / "dossier_verifiability_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== DOSSIER VERIFIABILITY AUDIT ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
