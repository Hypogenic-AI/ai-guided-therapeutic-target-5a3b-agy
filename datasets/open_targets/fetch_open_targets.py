"""Download structured, leak-free datasets from Open Targets Platform GraphQL API v4
for Asthma (MONDO_0004979) and Atopic Dermatitis / Atopic Eczema (MONDO_0004980).
"""
import json
import os
import time
import pandas as pd
import requests

API_URL = "https://api.platform.opentargets.org/api/v4/graphql"
OUT_DIR = "datasets/open_targets"
os.makedirs(OUT_DIR, exist_ok=True)

DISEASES = {
    "asthma": "MONDO_0004979",
    "atopic_dermatitis": "MONDO_0004980",
}


def gql(query, variables=None, retries=4):
    for attempt in range(retries):
        try:
            r = requests.post(API_URL, json={"query": query, "variables": variables or {}}, timeout=45)
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                raise RuntimeError(f"GraphQL errors: {data['errors']}")
            return data["data"]
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_associated_targets(efo_id, page_size=500):
    query = """
    query($efoId: String!, $index: Int!, $size: Int!) {
      disease(efoId: $efoId) {
        id
        name
        associatedTargets(page: {index: $index, size: $size}) {
          count
          rows {
            target { id approvedSymbol biotype }
            score
            datatypeScores { id score }
            datasourceScores { id score }
          }
        }
      }
    }
    """
    rows_out = []
    idx = 0
    total = None
    while True:
        d = gql(query, {"efoId": efo_id, "index": idx, "size": page_size})["disease"]
        at = d["associatedTargets"]
        if total is None:
            total = at["count"]
        rows = at["rows"]
        if not rows:
            break
        for r in rows:
            rec = {
                "disease_id": efo_id,
                "ensembl_id": r["target"]["id"],
                "symbol": r["target"]["approvedSymbol"],
                "biotype": r["target"]["biotype"],
                "overall_score": r["score"],
            }
            for dt in r["datatypeScores"]:
                rec[f"dt_{dt['id']}"] = dt["score"]
            for ds in r["datasourceScores"]:
                rec[f"ds_{ds['id']}"] = ds["score"]
            rows_out.append(rec)
        idx += 1
        if len(rows_out) >= total:
            break
    return pd.DataFrame(rows_out)


def fetch_clinical_candidates(efo_id):
    query = """
    query($efoId: String!) {
      disease(efoId: $efoId) {
        drugAndClinicalCandidates {
          count
          rows {
            id
            maxClinicalStage
            drug {
              id
              name
              drugType
              maximumClinicalStage
              mechanismsOfAction {
                rows {
                  mechanismOfAction
                  actionType
                  targets { id approvedSymbol }
                }
              }
            }
            clinicalReports {
              id
              clinicalStage
              year
              trialStartDate
              trialStopReasonCategories
              trialOverallStatus
              source
            }
          }
        }
      }
    }
    """
    d = gql(query, {"efoId": efo_id})["disease"]["drugAndClinicalCandidates"]
    rows_out = []
    for r in d["rows"]:
        drug = r.get("drug") or {}
        moas = (drug.get("mechanismsOfAction") or {}).get("rows") or []
        reports = r.get("clinicalReports") or []
        years = []
        for rep in reports:
            if rep.get("year"):
                years.append(int(rep["year"]))
            elif rep.get("trialStartDate") and len(str(rep["trialStartDate"])) >= 4 and str(rep["trialStartDate"])[:4].isdigit():
                years.append(int(str(rep["trialStartDate"])[:4]))
        min_year = min(years) if years else None
        max_year = max(years) if years else None
        stop_reasons = sorted({sr for rep in reports for sr in (rep.get("trialStopReasonCategories") or []) if sr})
        if not moas:
            rows_out.append({
                "disease_id": efo_id,
                "drug_id": drug.get("id"),
                "drug_name": drug.get("name"),
                "drug_type": drug.get("drugType"),
                "max_clinical_stage_for_disease": r.get("maxClinicalStage"),
                "max_clinical_stage_overall": drug.get("maximumClinicalStage"),
                "mechanism_of_action": None,
                "action_type": None,
                "target_ensembl_id": None,
                "target_symbol": None,
                "n_targets_for_moa": 0,
                "n_clinical_reports": len(reports),
                "earliest_trial_year": min_year,
                "latest_trial_year": max_year,
                "stop_reasons": "|".join(stop_reasons),
            })
        else:
            for m in moas:
                targets = m.get("targets") or []
                for t in targets:
                    rows_out.append({
                        "disease_id": efo_id,
                        "drug_id": drug.get("id"),
                        "drug_name": drug.get("name"),
                        "drug_type": drug.get("drugType"),
                        "max_clinical_stage_for_disease": r.get("maxClinicalStage"),
                        "max_clinical_stage_overall": drug.get("maximumClinicalStage"),
                        "mechanism_of_action": m.get("mechanismOfAction"),
                        "action_type": m.get("actionType"),
                        "target_ensembl_id": t.get("id"),
                        "target_symbol": t.get("approvedSymbol"),
                        "n_targets_for_moa": len(targets),
                        "n_clinical_reports": len(reports),
                        "earliest_trial_year": min_year,
                        "latest_trial_year": max_year,
                        "stop_reasons": "|".join(stop_reasons),
                    })
    return pd.DataFrame(rows_out)


def fetch_doe_evidences(efo_id, ensembl_ids, datasources, batch_size=200):
    query = """
    query($efoId: String!, $ensemblIds: [String!]!, $datasources: [String!], $cursor: String, $size: Int!) {
      disease(efoId: $efoId) {
        evidences(ensemblIds: $ensemblIds, datasourceIds: $datasources, cursor: $cursor, size: $size) {
          count
          cursor
          rows {
            datasourceId
            datatypeId
            score
            directionOnTarget
            directionOnTrait
            beta
            oddsRatio
            pValueMantissa
            pValueExponent
            studySampleSize
            publicationYear
            target { id approvedSymbol }
            disease { id name }
          }
        }
      }
    }
    """
    rows_out = []
    ids = list(dict.fromkeys([x for x in ensembl_ids if pd.notna(x)]))
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        cursor = None
        while True:
            d = gql(query, {"efoId": efo_id, "ensemblIds": batch, "datasources": datasources, "cursor": cursor, "size": 1000})["disease"]["evidences"]
            rows = d["rows"]
            if not rows:
                break
            for r in rows:
                rows_out.append({
                    "query_disease_id": efo_id,
                    "evidence_disease_id": r["disease"]["id"] if r.get("disease") else None,
                    "evidence_disease_name": r["disease"]["name"] if r.get("disease") else None,
                    "ensembl_id": r["target"]["id"] if r.get("target") else None,
                    "symbol": r["target"]["approvedSymbol"] if r.get("target") else None,
                    "datasource_id": r.get("datasourceId"),
                    "datatype_id": r.get("datatypeId"),
                    "score": r.get("score"),
                    "direction_on_target": r.get("directionOnTarget"),
                    "direction_on_trait": r.get("directionOnTrait"),
                    "beta": r.get("beta"),
                    "odds_ratio": r.get("oddsRatio"),
                    "p_mantissa": r.get("pValueMantissa"),
                    "p_exponent": r.get("pValueExponent"),
                    "study_sample_size": r.get("studySampleSize"),
                    "publication_year": r.get("publicationYear"),
                })
            cursor = d.get("cursor")
            if not cursor:
                break
    return pd.DataFrame(rows_out)


def fetch_targets_metadata(ensembl_ids, batch_size=200):
    query = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id
        approvedSymbol
        biotype
        geneticConstraint { constraintType score oe oeLower oeUpper exp obs }
        tractability { label modality value }
        safetyLiabilities { event biosamples { tissueLabel } }
        subcellularLocations { location source }
        targetClass { label level }
        prioritisation { items { key value } }
      }
    }
    """
    out = []
    ids = list(dict.fromkeys([x for x in ensembl_ids if pd.notna(x)]))
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        targets = gql(query, {"ids": batch})["targets"]
        for t in targets:
            rec = {
                "ensembl_id": t["id"],
                "symbol": t["approvedSymbol"],
                "biotype": t["biotype"],
                "n_safety_liabilities": len(t.get("safetyLiabilities") or []),
                "subcellular_locations": "|".join(sorted({s["location"] for s in (t.get("subcellularLocations") or []) if s.get("location")})),
                "target_classes": "|".join(sorted({c["label"] for c in (t.get("targetClass") or []) if c.get("label")})),
            }
            for gc in (t.get("geneticConstraint") or []):
                ct = gc.get("constraintType")
                if ct == "lof":
                    rec["gnomad_pLI"] = gc.get("score")
                    rec["gnomad_lof_oe"] = gc.get("oe")
                    rec["gnomad_lof_oe_upper"] = gc.get("oeUpper")
                elif ct == "mis":
                    rec["gnomad_mis_z"] = gc.get("score")
                    rec["gnomad_mis_oe"] = gc.get("oe")
            for tr in (t.get("tractability") or []):
                if tr.get("value"):
                    key = f"tract_{tr['modality']}_{tr['label']}".replace(" ", "_").replace("-", "_").lower()
                    rec[key] = 1
            for pr in ((t.get("prioritisation") or {}).get("items") or []):
                rec[f"prio_{pr['key']}"] = pr.get("value")
            out.append(rec)
    return pd.DataFrame(out)


def resolve_symbols_to_ensembl(symbols):
    query = """
    query($terms: [String!]!) {
      mapIds(queryTerms: $terms, entityNames: ["target"]) {
        mappings {
          term
          hits { id name object { ... on Target { id approvedSymbol } } }
        }
      }
    }
    """
    d = gql(query, {"terms": list(symbols)})["mapIds"]["mappings"]
    mapping = {}
    for m in d:
        term = m["term"]
        hits = m.get("hits") or []
        if hits:
            exact = [h for h in hits if (h.get("object") or {}).get("approvedSymbol") == term]
            chosen = exact[0] if exact else hits[0]
            mapping[term] = chosen["id"]
    return mapping


def main():
    dpg_df = pd.read_excel("datasets/local/asthma_DPG_trans_datasets_summary.xlsx", sheet_name="DPGs")
    dpg_symbols = dpg_df["DPG"].tolist()
    dpg_map = resolve_symbols_to_ensembl(dpg_symbols)
    print(f"Mapped {len(dpg_map)}/{len(dpg_symbols)} DPGs to Ensembl IDs")
    # Check any unmapped (e.g. FAM105A -> OTULINL)
    missing = [s for s in dpg_symbols if s not in dpg_map]
    if missing:
        print("Unmapped DPGs:", missing)
    with open(os.path.join(OUT_DIR, "dpg_symbol_to_ensembl.json"), "w") as f:
        json.dump(dpg_map, f, indent=2)

    all_ensembl_for_meta = set(dpg_map.values())

    for name, efo_id in DISEASES.items():
        print(f"\n--- Fetching Open Targets for {name} ({efo_id}) ---")
        assoc = fetch_associated_targets(efo_id)
        assoc.to_parquet(os.path.join(OUT_DIR, f"{name}_associated_targets.parquet"), index=False)
        assoc.head(100).to_csv(os.path.join(OUT_DIR, f"{name}_associated_targets_sample.csv"), index=False)
        print(f"  associated_targets: {assoc.shape}")

        clin = fetch_clinical_candidates(efo_id)
        clin.to_parquet(os.path.join(OUT_DIR, f"{name}_clinical_candidates.parquet"), index=False)
        clin.to_csv(os.path.join(OUT_DIR, f"{name}_clinical_candidates.csv"), index=False)
        print(f"  clinical_candidates: {clin.shape}, unique drugs={clin['drug_id'].nunique()}, unique targets={clin['target_ensembl_id'].nunique()}")

        doe_ds = ["gwas_credible_sets", "gene_burden", "eva", "genomics_england", "clingen", "impc", "expression_atlas"]
        # Query evidences for all targets that have any genetic/functional datasource score + all clinical targets + all 30 DPGs
        non_lit_cols = [c for c in assoc.columns if c.startswith("ds_") and c not in ("ds_europepmc", "ds_clinical_precedence")]
        gen_func_ids = set(assoc.loc[assoc[non_lit_cols].notna().any(axis=1), "ensembl_id"].dropna().tolist())
        gen_func_ids.update(clin["target_ensembl_id"].dropna().tolist())
        gen_func_ids.update(dpg_map.values())
        print(f"  querying DoE evidences for {len(gen_func_ids)} targets...")
        ev = fetch_doe_evidences(efo_id, sorted(gen_func_ids), doe_ds)
        ev.to_parquet(os.path.join(OUT_DIR, f"{name}_genetic_functional_evidences.parquet"), index=False)
        print(f"  genetic_functional_evidences: {ev.shape}, non-null directionOnTarget={ev['direction_on_target'].notna().sum()}")

        # Collect all genetic/functional + top 2500 targets + all clinical targets for metadata
        all_ensembl_for_meta.update(assoc.head(2500)["ensembl_id"].dropna().tolist())
        all_ensembl_for_meta.update(gen_func_ids)

    print(f"\n--- Fetching Target metadata for {len(all_ensembl_for_meta)} unique targets ---")
    meta = fetch_targets_metadata(sorted(all_ensembl_for_meta))
    meta.to_parquet(os.path.join(OUT_DIR, "targets_metadata.parquet"), index=False)
    meta.head(50).to_csv(os.path.join(OUT_DIR, "targets_metadata_sample.csv"), index=False)
    print(f"  targets_metadata: {meta.shape}")


if __name__ == "__main__":
    main()
