"""
Fast parallel data-packaging script: Fetch real, verifiable PubMed/Europe PMC citations
(PMID, DOI, journal, year, title) for all nominated prospective genes
and save to datasets/literature/europepmc_verified_citations.json.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

WS = Path(__file__).resolve().parent.parent
RES_DIR = WS / "results"
OUT_PATH = WS / "datasets" / "literature" / "europepmc_verified_citations.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def query_epmc(query: str, max_hits: int = 2) -> List[Dict[str, str]]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": query,
        "format": "json",
        "pageSize": max_hits * 3,
        "resultType": "lite",
        "sort": "CITED desc",
    }
    for _ in range(2):
        try:
            r = requests.get(url, params=params, timeout=12)
            if r.status_code != 200:
                continue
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
            time.sleep(0.2)
    return []


def fetch_for_gene(item: Tuple[str, str, str, str]) -> Tuple[str, List[Dict[str, str]]]:
    key, symbol, disease, alias = item
    dis_q = (
        "(asthma OR airway OR bronchial OR allergic)"
        if disease == "asthma"
        else '("atopic dermatitis" OR eczema OR keratinocyte OR "skin inflammation" OR allergic)'
    )
    sym_q = f'("{symbol}" OR "{alias}")' if alias and alias != symbol else f'"{symbol}"'
    hits = query_epmc(f"{sym_q} AND {dis_q} AND HAS_ABSTRACT:Y", max_hits=2)
    if not hits:
        hits = query_epmc(f"{sym_q} AND (inflammation OR immune OR epithelium OR cytokine OR lipid) AND HAS_ABSTRACT:Y", max_hits=2)
    if not hits:
        hits = query_epmc(f"{sym_q} AND human AND HAS_ABSTRACT:Y", max_hits=2)
    return key, hits


def main():
    t0 = time.time()
    cache: Dict[str, List[Dict[str, str]]] = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    tasks: Dict[str, Tuple[str, str, str]] = {}

    dpg_df = pd.read_csv(RES_DIR / "dpg30_mechanistic_ranking.csv")
    for _, r in dpg_df.iterrows():
        sym = str(r["dpg_symbol"])
        alias = str(r["hgnc_symbol"]) if pd.notna(r["hgnc_symbol"]) and str(r["hgnc_symbol"]) != sym else ""
        tasks[f"{sym}|asthma"] = (sym, "asthma", alias)

    for dis, fname in [("asthma", "novel_targets_asthma.csv"), ("atopic_dermatitis", "novel_targets_ad.csv")]:
        df = pd.read_csv(RES_DIR / fname)
        for _, r in df.iterrows():
            sym = str(r["symbol"])
            tasks[f"{sym}|{dis}"] = (sym, dis, "")

    for dis, fname in [("asthma", "synergy_pairs_asthma.csv"), ("atopic_dermatitis", "synergy_pairs_ad.csv")]:
        df = pd.read_csv(RES_DIR / fname)
        for _, r in df.iterrows():
            for col in ("target_a_symbol", "target_b_symbol"):
                sym = str(r[col])
                tasks.setdefault(f"{sym}|{dis}", (sym, dis, ""))

    todo = [
        (key, sym, dis, alias)
        for key, (sym, dis, alias) in sorted(tasks.items())
        if key not in cache or not cache[key]
    ]
    print(f"Total unique (gene, disease) pairs: {len(tasks)} | To fetch now: {len(todo)}", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_for_gene, item) for item in todo]
        for fut in as_completed(futs):
            k, hits = fut.result()
            cache[k] = hits
            done += 1
            if done % 25 == 0 or done == len(todo):
                found_so_far = sum(1 for tk in tasks if cache.get(tk))
                print(f"  [{done}/{len(todo)}] verified={found_so_far}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    OUT_PATH.write_text(json.dumps(cache, indent=2))
    found_total = sum(1 for tk in tasks if cache.get(tk))
    print(f"Saved {len(cache)} Europe PMC records ({found_total}/{len(tasks)} verified) to {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
