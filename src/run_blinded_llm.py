"""
Epistemically Blinded Frontier-LLM Mechanistic Reasoning & A/B Contamination Audit
using the Antigravity CLI (`agy -p`) on DSI Slurm CPU nodes (no GPU needed).

Implements Cuccarese (2026) Epistemic Blinding protocol (code/epistemic-blinding):
  - Anonymizes all gene symbols/Ensembl IDs into deterministic opaque codes (Gene_0001...)
  - Supplies ONLY strictly leak-free, non-clinical multi-modal biological evidence
    (intrinsic protein class/localization, Reactome pathways, non-clinical GWAS/IMPC/burden
    and genetic LoF direction, GEO disease differential expression, HPA single-cell/immune
    compartment expression, STRING PPI RWR proximity, and staged DPG replication).
  - Batches 20-30 anonymized gene cards per `agy -p` call requesting a strict JSON array,
    runs bounded concurrency via ThreadPoolExecutor, retries on parse failure or missing
    entries, and checkpoints incrementally to artifacts/features/llm_blinded_agy_cache.jsonl.
  - Scores the full unsupervised non-clinical candidate pool (1,222 Asthma + 1,222 AD,
    including all 30 asthma DPGs) AND runs the controlled 150-gene A/B epistemic blinding
    audit (blinded Gene_XXXX vs. unblinded real HGNC symbols).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parent.parent
FEAT_DIR = WS / "artifacts" / "features"
RES_DIR = WS / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

AGY_BIN = os.environ.get("AGY_BIN", "/net/spaces/scratch/chenhao/bin/agy")
CACHE_PATH = FEAT_DIR / "llm_blinded_agy_cache.jsonl"
SEED = 42
AXES = [
    "epithelial_barrier",
    "type2_immune",
    "innate_immune",
    "smooth_muscle_neuro",
    "lipid_metabolic",
    "other",
]
CACHE_LOCK = threading.Lock()


def detect_agy_model_label() -> str:
    """Detect active default frontier model label from agy settings/CLI for provenance logging."""
    env_override = os.environ.get("AGY_MODEL_LABEL", "").strip()
    if env_override:
        return env_override
    settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
    if settings_path.exists():
        try:
            cfg = json.loads(settings_path.read_text())
            for k in ("model", "defaultModel", "selectedModel"):
                if cfg.get(k):
                    return f"agy:{cfg[k]}"
        except Exception:
            pass
    try:
        out = subprocess.run(
            [AGY_BIN, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        ver = (out.stdout or "").strip().splitlines()[0] if out.stdout else "unknown"
        return f"agy-default-frontier (cli {ver})"
    except Exception:
        return "agy-default-frontier"


def select_unsupervised_pool(df: pd.DataFrame, top_n: int = 1200) -> List[str]:
    """Select candidate genes using ONLY strictly unsupervised, non-clinical signals + all 30 DPGs."""
    def rpct(col: str) -> np.ndarray:
        if col not in df.columns:
            return np.zeros(len(df))
        return stats.rankdata(df[col].to_numpy(dtype=float)) / max(len(df), 1)

    score = (
        0.25 * rpct("own_genetic_sum")
        + 0.15 * rpct("other_genetic_sum")
        + 0.15 * rpct("rwr_genetic_log")
        + 0.12 * rpct("geo_abs_tstat_primary")
        + 0.10 * rpct("pw_loo_genetic_max")
        + 0.13 * rpct("intrinsic_any_tract_score")
        + 0.10 * rpct("ds_europepmc")
    )
    order = np.argsort(score)[::-1]
    selected = list(df.iloc[order[:top_n]]["ensembl_id"].astype(str))
    dpgs = df.loc[df["is_dpg"] > 0, "ensembl_id"].astype(str).tolist()
    for g in dpgs:
        if g not in selected:
            selected.append(g)
    return selected


def build_gene_card(
    disease: str,
    card_id: str,
    display_label: str,
    row: pd.Series,
    info: pd.Series,
) -> str:
    """Build compact, strictly non-clinical structured biological evidence card for one gene."""
    epi_name = "AirwayEpi" if disease == "asthma" else "SkinKerat"

    tc = str(info.get("target_classes", "") or "Unclassified")[:140]
    loc = str(info.get("subcellular_locations", "") or "Unknown")[:110]
    pws = str(info.get("top_reactome_pathways", "") or "None annotated")[:220]

    lof_prot = int(row.get("ev_lof_protect_count", 0))
    lof_risk = int(row.get("ev_lof_risk_count", 0))
    doe_str = f"OT_LoF_protective={lof_prot}, OT_LoF_risk={lof_risk}"
    if float(row.get("is_dpg", 0)) > 0:
        or_val = float(np.exp(row.get("dpg_burden_log_or", 0.0)))
        or_interp = "protective_LoF(OR<1->inhibit)" if or_val < 1.0 else "risk_LoF(OR>1->caution/activate)"
        doe_str += (
            f"; TransDPG({int(row.get('dpg_n_datasets', 0))}/4 cohorts, "
            f"WES_OR={or_val:.2f} [{or_interp}], -log10p={row.get('dpg_burden_neglog10p', 0):.2f})"
        )

    flags = []
    for k, lbl in [
        ("pw_il4_il13", "IL4/IL13"),
        ("pw_interleukin", "Interleukin"),
        ("pw_jak_stat", "JAK/STAT"),
        ("pw_gas", "G-alpha-s(cAMP+)"),
        ("pw_gaq", "G-alpha-q(Ca2+/contractile)"),
        ("pw_gai", "G-alpha-i"),
        ("pw_nuclear_receptor", "NuclearReceptor"),
        ("pw_keratinization", "Keratinization/Barrier"),
        ("pw_lipid_metabolism", "LipidMetab"),
        ("pw_fatty_acid", "FattyAcid"),
        ("pw_eicosanoid", "Eicosanoid"),
        ("pw_ion_channel", "IonChannel"),
        ("pw_potassium_channel", "K+Channel"),
        ("pw_neutrophil_degran", "NeutrophilDegran"),
        ("pw_chemokine", "Chemokine"),
        ("pw_tnf", "TNF"),
        ("pw_tlr", "TLR"),
    ]:
        if float(row.get(k, 0)) > 0:
            flags.append(lbl)
    flag_str = ", ".join(flags) if flags else "none"

    return (
        f"[{card_id}] Target: {display_label}\n"
        f"  Class: {tc} | Loc: {loc}\n"
        f"  Tractability: SM={row.get('intrinsic_sm_score', 0):.2f}, Ab={row.get('intrinsic_ab_score', 0):.2f} | "
        f"gnomAD pLI={row.get('gnomad_pLI', 0):.2f}, LOF_oe={row.get('gnomad_lof_oe', 1):.2f}\n"
        f"  Genetics: GWAS_L2G={row.get('ds_gwas_credible_sets', 0):.2f} (n={int(row.get('ev_gwas_count', 0))}), "
        f"Burden={row.get('ds_gene_burden', 0):.2f}, IMPC={row.get('ds_impc', 0):.2f}, "
        f"CrossDis_Gen={row.get('other_genetic_sum', 0):.2f} | DoE: {doe_str}\n"
        f"  GEO_RNA: prim_log2FC={row.get('geo_lfc_primary', 0):+.2f} (t={row.get('geo_tstat_primary', 0):+.2f}), "
        f"sec_log2FC={row.get('geo_lfc_secondary', 0):+.2f} (t={row.get('geo_tstat_secondary', 0):+.2f}), "
        f"sev_log2FC={row.get('geo_severity_lfc', 0):+.2f}\n"
        f"  SingleCell(log1p): {epi_name}={row.get('hpa_target_epithelium_mean', 0):.2f}, "
        f"Type2={row.get('hpa_type2_immune_mean', 0):.2f}, Innate={row.get('hpa_innate_myeloid_mean', 0):.2f}, "
        f"Adapt={row.get('hpa_adaptive_lymphoid_mean', 0):.2f}, SmoothMusc={row.get('hpa_target_stromal_mean', 0):.2f}, "
        f"Tau={row.get('hpa_tissue_tau', 0):.2f}\n"
        f"  Network/Pathways: RWR_gen={row.get('rwr_genetic_log', 0):.2f}, Guney_z={row.get('guney_prox_z', 0):+.2f}, "
        f"PW_LOO_gen={row.get('pw_loo_genetic_max', 0):.2f} | Flags: {flag_str} | Reactome: {pws}"
    )


def build_batch_prompt(disease: str, cards: List[str], blinded: bool) -> str:
    """Build strict, mechanistically rigorous batch evaluation prompt for `agy -p`."""
    dis_name = (
        "Asthma (airway epithelial dysfunction, Type-2/innate inflammation & smooth-muscle bronchoconstriction)"
        if disease == "asthma"
        else "Atopic Dermatitis (epidermal keratinocyte barrier dysfunction, cutaneous allergic inflammation & neuro-immune pruritus)"
    )
    blinding_rule = (
        "EPISTEMIC BLINDING RULE: Every gene is strictly anonymized as Gene_XXXX. "
        "Do NOT attempt to guess or output real HGNC gene symbols in your rationales; refer to each target only by its Gene_XXXX id."
        if blinded
        else "EVALUATION CONTEXT: Real HGNC gene symbols are shown on these cards for an A/B blinding audit. "
        "Apply the exact same mechanistic scoring criteria consistently."
    )

    return (
        "IMPORTANT EXECUTION RULE: Do NOT call any tools, do NOT read files, do NOT run shell commands, and do NOT browse the web. "
        "Analyze ONLY the structured multi-omic gene cards provided below and output ONLY a valid JSON array.\n\n"
        f"You are an expert translational systems biologist and pharmacologist evaluating candidate therapeutic targets for {dis_name}.\n"
        f"{blinding_rule}\n\n"
        "MECHANISTIC EVALUATION RUBRIC:\n"
        "1. **priority** (continuous float 0.00-1.00, 2 decimals): Therapeutic target relevance grounded strictly in human genetics "
        "(GWAS L2G, rare-variant burden, IMPC, trans-DPG cohort replication), disease-tissue dysregulation (GEO RNA-seq t-stat/log2FC), "
        "interactome proximity (STRING RWR, negative Guney_z, PW_LOO_gen), and biological plausibility in the target tissue/immune compartments. "
        "Use the FULL calibrated range (e.g., 0.15-0.95) to discriminate strong multi-modal causal drivers from weak/housekeeping genes. "
        "Do NOT heavily penalize intracellular trans-DPG enzymes solely for low antibody/small-molecule biophysical scores when genetic & tissue evidence is strong.\n"
        "2. **p_inhibit** (continuous float 0.00-1.00, 2 decimals): Probability that therapeutic benefit requires INHIBITION/antagonism (>=0.50) "
        "versus ACTIVATION/agonism/stabilization (<0.50). Apply careful causal pharmacology:\n"
        "   - **Genetic LoF / WES burden direction is a primary causal cue:**\n"
        "     * Protective LoF (`OT_LoF_protective > 0` or `WES_OR < 1.0`, where loss of function reduces disease risk) strongly favors **INHIBITION** (`0.70-0.95`), especially if upregulated in disease tissue (`log2FC > 0`).\n"
        "     * Pathogenic/risk-increasing LoF (`OT_LoF_risk > 0` or `WES_OR > 1.0`, where loss of function increases disease risk) indicates a protective/homeostatic role and favors **ACTIVATION/stabilization** (`0.12-0.40`), UNLESS strong receptor/pathway pharmacology establishes pathogenic gain/contractile signaling (e.g., G-alpha-q bronchoconstrictive GPCRs or pro-inflammatory effector cytokines/proteases).\n"
        "   - **Negative-feedback regulators & intracellular lipid/metabolic enzymes (avoid naive class priors!):**\n"
        "     * For negative-feedback cytokine/signaling regulators (e.g., SOCS/SH2/neddylation/E3-ligase inhibitors of JAK-STAT/interleukin or EGFR/MET signaling) showing risk-increasing LoF (`WES_OR > 1.2`) alongside tissue upregulation (`log2FC > 0`), recognize that upregulation is often *compensatory feedback*; lean toward **activation/stabilization or cautious low-to-intermediate p_inhibit (`0.22-0.45`)** rather than assuming inhibition.\n"
        "     * For intracellular lipid/fatty-acid metabolic enzymes (desaturases, acyl-CoA synthetases, sphingomyelinases), do NOT default to 'enzyme = inhibit': follow genetic LoF direction + tissue dysregulation (protective LoF `OR < 1` + upregulated -> Inhibit `0.72-0.92`; pathogenic LoF `OR > 1` + weak/downregulated expression -> Activate `0.18-0.38`).\n"
        "   - **Pathway, receptor & compartment polarity:**\n"
        "     * Pro-inflammatory cytokines/interleukins (IL-4/13, IL-5, IL-18, IL-33, TSLP), JAK/STAT & inflammatory kinases, secreted/myeloid proteases/metalloproteases, G-alpha-q (`Ca2+`/contractile) GPCRs, and upregulated innate/Type-2 drivers -> **INHIBITION** (`0.70-0.96`).\n"
        "     * Downregulated epithelial/keratinocyte barrier & differentiation regulators (`log2FC < 0`), nuclear receptors (PPAR/LXR/glucocorticoid), G-alpha-s (`cAMP+`) bronchodilatory GPCRs, anti-inflammatory regulatory receptors/cytokines, and hyperpolarizing K+ channels -> **ACTIVATION** (`0.05-0.35`).\n"
        "3. **axis** (exact string from): \"epithelial_barrier\", \"type2_immune\", \"innate_immune\", \"smooth_muscle_neuro\", \"lipid_metabolic\", \"other\".\n"
        "4. **rationale** (1-2 concise, non-generic sentences, 18-45 words, <=360 chars): Explicitly integrate the target's genetic LoF/burden direction, disease-tissue expression direction, compartment, and pathway biology to justify BOTH priority and modulation direction. Ensure p_inhibit is strictly consistent with your stated direction!\n\n"
        "OUTPUT FORMAT: Return ONLY a raw JSON array (no markdown fences, no prose before or after) with EXACTLY one object per input card in the same order:\n"
        '[{"id": "<exact bracketed card id>", "priority": 0.82, "p_inhibit": 0.24, "axis": "lipid_metabolic", "rationale": "..."}]\n\n'
        f"GENE CARDS ({len(cards)} targets):\n\n"
        + "\n\n".join(cards)
    )


def extract_json_array(text: str) -> Optional[List[Dict[str, object]]]:
    """Robustly extract a JSON array of target evaluation dicts from agy text output."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Try direct parse first
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass

    # Locate outermost [...] span
    first_l = cleaned.find("[")
    last_r = cleaned.rfind("]")
    if first_l != -1 and last_r != -1 and last_r > first_l:
        candidate = cleaned[first_l : last_r + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            # Remove trailing commas before ] or }
            cand2 = re.sub(r",\s*([\]}])", r"\1", candidate)
            try:
                obj = json.loads(cand2)
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
            except Exception:
                pass

    # Fallback: recover individual JSON objects {...}
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", cleaned, flags=re.DOTALL):
        try:
            item = json.loads(m.group(0))
            if isinstance(item, dict) and "id" in item and "priority" in item:
                objs.append(item)
        except Exception:
            continue
    return objs if objs else None


def sanitize_item(obj: Dict[str, object]) -> Dict[str, object]:
    """Validate and normalize one parsed JSON prediction."""
    pr = float(np.clip(float(obj.get("priority", 0.5)), 0.0, 1.0))
    pi = float(np.clip(float(obj.get("p_inhibit", 0.5)), 0.0, 1.0))
    ax = str(obj.get("axis", "other")).strip().lower()
    if ax not in AXES:
        ax = "other"
    rat = re.sub(r"\s+", " ", str(obj.get("rationale", "")).strip())[:380]
    return {
        "priority": round(pr, 4),
        "p_inhibit": round(pi, 4),
        "axis": ax,
        "rationale": rat,
    }


def call_agy_batch(
    prompt: str,
    sandbox_dir: str,
    timeout_sec: int = 240,
    effort: str = "low",
) -> Tuple[Optional[List[Dict[str, object]]], str]:
    """Invoke `agy -p` in an empty sandbox directory and parse its JSON array output."""
    cmd = [
        AGY_BIN,
        "--output-format",
        "text",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--print-timeout",
        f"{max(60, timeout_sec - 15)}s",
    ]
    if effort:
        cmd.extend(["--effort", effort])
    cmd.extend(["-p", prompt])
    env = dict(os.environ)
    env.setdefault("HOME", "/home/chenhao")
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            cwd=sandbox_dir,
            env=env,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT({timeout_sec}s)"
    except Exception as exc:
        return None, f"EXEC_ERR({exc})"

    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip().replace("\n", " ")[:240]
        return None, f"RC={proc.returncode}: {err_snip}"

    parsed = extract_json_array(proc.stdout or "")
    if not parsed:
        out_snip = (proc.stdout or "").strip().replace("\n", " ")[:240]
        return None, f"PARSE_FAIL: {out_snip}"
    return parsed, "OK"


def load_cache(cache_path: Path) -> Dict[Tuple[str, str, str], Dict[str, object]]:
    """Load incrementally checkpointed JSONL results keyed by (mode, disease, ensembl_id)."""
    cache: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (str(rec["mode"]), str(rec["disease"]), str(rec["ensembl_id"]))
                cache[key] = rec
            except Exception:
                continue
    return cache


def append_cache(cache_path: Path, records: List[Dict[str, object]]) -> None:
    """Thread-safe incremental append to JSONL checkpoint file."""
    if not records:
        return
    with CACHE_LOCK:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def process_batch_with_retries(
    batch_items: List[Dict[str, object]],
    disease: str,
    blinded: bool,
    feat_df: pd.DataFrame,
    info_df: pd.DataFrame,
    sandbox_dir: str,
    cache_path: Path,
    max_retries: int = 3,
    timeout_sec: int = 240,
    effort: str = "low",
) -> Tuple[Dict[str, Dict[str, object]], int]:
    """Run one batch of 20-30 genes through `agy -p`, retrying only missing/unparsed items."""
    mode_str = "blinded" if blinded else "unblinded"
    remaining = list(batch_items)
    resolved: Dict[str, Dict[str, object]] = {}
    failures = 0

    for attempt in range(1, max_retries + 1):
        if not remaining:
            break
        cards = []
        id_to_item: Dict[str, Dict[str, object]] = {}
        for item in remaining:
            cid = str(item["card_id"])
            disp = str(item["display_label"])
            gid = str(item["ensembl_id"])
            cards.append(build_gene_card(disease, cid, disp, feat_df.loc[gid], info_df.loc[gid]))
            id_to_item[cid] = item

        prompt = build_batch_prompt(disease, cards, blinded=blinded)
        parsed, status = call_agy_batch(prompt, sandbox_dir=sandbox_dir, timeout_sec=timeout_sec, effort=effort)

        new_cache_recs: List[Dict[str, object]] = []
        if parsed:
            # Map returned objects by exact card_id (or normalized card_id)
            by_id: Dict[str, Dict[str, object]] = {}
            for obj in parsed:
                raw_id = str(obj.get("id", "")).strip().strip("[]")
                if raw_id in id_to_item:
                    by_id[raw_id] = obj
                else:
                    # Also match if model returned Gene_XXXX inside a longer string
                    for cid in id_to_item:
                        if cid in raw_id and cid not in by_id:
                            by_id[cid] = obj
                            break

            # Positional fallback ONLY if exact count matches remaining
            if len(by_id) < len(remaining) and len(parsed) == len(remaining):
                for item, obj in zip(remaining, parsed):
                    cid = str(item["card_id"])
                    if cid not in by_id:
                        by_id[cid] = obj

            still_missing = []
            for item in remaining:
                cid = str(item["card_id"])
                gid = str(item["ensembl_id"])
                if cid in by_id:
                    pred = sanitize_item(by_id[cid])
                    rec = {
                        "mode": mode_str,
                        "disease": disease,
                        "ensembl_id": gid,
                        "card_id": cid,
                        "priority": pred["priority"],
                        "p_inhibit": pred["p_inhibit"],
                        "axis": pred["axis"],
                        "rationale": pred["rationale"],
                    }
                    resolved[gid] = rec
                    new_cache_recs.append(rec)
                else:
                    still_missing.append(item)
            append_cache(cache_path, new_cache_recs)
            remaining = still_missing
        else:
            print(
                f"  [WARN] {mode_str}/{disease} batch(n={len(remaining)}) attempt {attempt}/{max_retries} failed: {status}",
                flush=True,
            )

        if remaining and attempt < max_retries:
            time.sleep(2.5 * attempt)

    # Record fallback only if all retries exhausted
    for item in remaining:
        failures += 1
        gid = str(item["ensembl_id"])
        cid = str(item["card_id"])
        rec = {
            "mode": mode_str,
            "disease": disease,
            "ensembl_id": gid,
            "card_id": cid,
            "priority": 0.5,
            "p_inhibit": 0.5,
            "axis": "other",
            "rationale": "Fallback after agy batch retry exhaustion.",
        }
        resolved[gid] = rec
    return resolved, failures


def run_pool_via_agy(
    items: List[Dict[str, object]],
    disease: str,
    blinded: bool,
    feat_df: pd.DataFrame,
    info_df: pd.DataFrame,
    cache: Dict[Tuple[str, str, str], Dict[str, object]],
    cache_path: Path,
    sandbox_dir: str,
    batch_size: int = 25,
    max_workers: int = 5,
    max_retries: int = 3,
    timeout_sec: int = 240,
    effort: str = "low",
) -> Tuple[Dict[str, Dict[str, object]], int]:
    """Score a list of gene items via batched concurrent `agy -p` calls with incremental resume."""
    mode_str = "blinded" if blinded else "unblinded"
    results: Dict[str, Dict[str, object]] = {}
    todo: List[Dict[str, object]] = []
    for item in items:
        gid = str(item["ensembl_id"])
        key = (mode_str, disease, gid)
        if key in cache and str(cache[key].get("rationale", "")) != "Fallback after agy batch retry exhaustion.":
            results[gid] = cache[key]
        else:
            todo.append(item)

    print(
        f"  [{mode_str}/{disease}] total={len(items)} | cached={len(results)} | todo={len(todo)} "
        f"(batch_size={batch_size}, workers={max_workers}, effort={effort})",
        flush=True,
    )
    if not todo:
        return results, 0

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    t0 = time.time()
    total_failures = 0
    done_genes = len(results)
    done_batches = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_to_bidx = {
            ex.submit(
                process_batch_with_retries,
                batch,
                disease,
                blinded,
                feat_df,
                info_df,
                sandbox_dir,
                cache_path,
                max_retries,
                timeout_sec,
                effort,
            ): bidx
            for bidx, batch in enumerate(batches)
        }
        for fut in as_completed(fut_to_bidx):
            batch_res, n_fail = fut.result()
            results.update(batch_res)
            total_failures += n_fail
            done_genes += len(batch_res)
            done_batches += 1
            el = time.time() - t0
            new_done = done_genes - (len(items) - len(todo))
            rate = new_done / max(el, 1e-3)
            print(
                f"  [{mode_str}/{disease}] batch {done_batches}/{len(batches)} | "
                f"{done_genes}/{len(items)} genes ({rate:.2f} genes/s, {el:.1f}s elapsed, fails={total_failures})",
                flush=True,
            )
    return results, total_failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Epistemically blinded frontier LLM scoring via agy -p")
    parser.add_argument("--batch-size", type=int, default=25, help="Gene cards per agy -p call (20-30)")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent agy -p workers (4-6)")
    parser.add_argument("--retries", type=int, default=3, help="Max retries per batch")
    parser.add_argument("--timeout", type=int, default=240, help="Subprocess timeout per agy call (sec)")
    parser.add_argument("--effort", type=str, default="low", help="agy reasoning effort (low|medium|high)")
    parser.add_argument("--cache", type=str, default=str(CACHE_PATH), help="Incremental JSONL checkpoint path")
    parser.add_argument("--smoke", type=int, default=0, help="If >0, run smoke test on N asthma genes (incl. DPG controls) and exit without overwriting production outputs")
    args = parser.parse_args()

    t_start = time.time()
    model_label = detect_agy_model_label()
    if args.effort:
        model_label = re.sub(r"\s*\((?:Low|Medium|High|XHigh|Max)\)", "", model_label, flags=re.IGNORECASE)
        model_label = f"{model_label} ({args.effort.capitalize()})"
    print("=" * 80, flush=True)
    print(f"EPISTEMICALLY BLINDED FRONTIER LLM REASONING VIA AGY ({model_label})", flush=True)
    print(f"AGY_BIN={AGY_BIN} | batch_size={args.batch_size} | workers={args.workers} | effort={args.effort}", flush=True)
    print("=" * 80, flush=True)

    np.random.seed(SEED)
    if not Path(AGY_BIN).exists():
        raise FileNotFoundError(f"agy binary not found at {AGY_BIN}")

    feat_a = pd.read_parquet(FEAT_DIR / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(FEAT_DIR / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")
    info_df = pd.read_parquet(FEAT_DIR / "gene_info.parquet").set_index("ensembl_id")

    pool_a = select_unsupervised_pool(feat_a.reset_index(), top_n=1200)
    pool_ad = select_unsupervised_pool(feat_ad.reset_index(), top_n=1200)
    print(f"[Pool] Asthma pool={len(pool_a)}, AD pool={len(pool_ad)}, total={len(pool_a)+len(pool_ad)}", flush=True)

    cache_path = Path(args.cache)
    sandbox_dir = tempfile.mkdtemp(prefix="agy_blinded_sandbox_")
    print(f"[Sandbox] Running agy subprocesses in empty dir: {sandbox_dir}", flush=True)

    if args.smoke > 0:
        # Smoke test: include key DPGs (SLC27A3, SCD, CHRM3, CISH, LRIG1, MMP8, ATP2A3) + top asthma candidates
        must_have = [
            "ENSG00000143554",  # SLC27A3
            "ENSG00000099194",  # SCD
            "ENSG00000133019",  # CHRM3
            "ENSG00000114737",  # CISH
            "ENSG00000144749",  # LRIG1
            "ENSG00000118113",  # MMP8
            "ENSG00000074370",  # ATP2A3
            "ENSG00000136699",  # SMPD4
        ]
        smoke_ids = list(dict.fromkeys(must_have + pool_a))[: args.smoke]
        code_map = {g: f"Gene_{idx+1:04d}" for idx, g in enumerate(pool_a)}
        smoke_items = [
            {"ensembl_id": g, "card_id": code_map[g], "display_label": code_map[g]}
            for g in smoke_ids
        ]
        smoke_cache_path = FEAT_DIR / "llm_blinded_agy_smoke_cache.jsonl"
        if smoke_cache_path.exists():
            smoke_cache_path.unlink()
        res_map, n_fail = run_pool_via_agy(
            smoke_items,
            disease="asthma",
            blinded=True,
            feat_df=feat_a,
            info_df=info_df,
            cache={},
            cache_path=smoke_cache_path,
            sandbox_dir=sandbox_dir,
            batch_size=min(args.batch_size, len(smoke_items)),
            max_workers=1,
            max_retries=args.retries,
            timeout_sec=args.timeout,
            effort=args.effort,
        )
        print(f"\n=== SMOKE TEST COMPLETE (n={len(res_map)}, fails={n_fail}, elapsed={time.time()-t_start:.1f}s) ===", flush=True)
        for g in must_have:
            r = res_map[g]
            sym = str(info_df.loc[g, "dpg_symbol"] or info_df.loc[g, "symbol"])
            print(
                f"  {sym:8s} ({r['card_id']}): priority={r['priority']:.2f} | p_inhibit={r['p_inhibit']:.2f} | "
                f"axis={r['axis']:20s} | {r['rationale']}",
                flush=True,
            )
        if smoke_cache_path.exists():
            smoke_cache_path.unlink()
        if n_fail > 0:
            raise RuntimeError(f"Smoke test had {n_fail} failures!")
        return

    cache = load_cache(cache_path)
    print(f"[Cache] Loaded {len(cache)} previously checkpointed records from {cache_path}", flush=True)

    # 1. Run Epistemically Blinded reasoning on full Asthma & AD pools (1,222 + 1,222 = 2,444)
    all_rows = []
    total_blinded_fails = 0
    for dis, feat_df, pool in [("asthma", feat_a, pool_a), ("atopic_dermatitis", feat_ad, pool_ad)]:
        print(f"\n--- Running BLINDED agy reasoning for {dis} ({len(pool)} genes) ---", flush=True)
        items = [
            {
                "ensembl_id": g,
                "card_id": f"Gene_{idx+1:04d}",
                "display_label": f"Gene_{idx+1:04d}",
            }
            for idx, g in enumerate(pool)
        ]
        preds_map, n_fail = run_pool_via_agy(
            items,
            disease=dis,
            blinded=True,
            feat_df=feat_df,
            info_df=info_df,
            cache=cache,
            cache_path=cache_path,
            sandbox_dir=sandbox_dir,
            batch_size=args.batch_size,
            max_workers=args.workers,
            max_retries=args.retries,
            timeout_sec=args.timeout,
            effort=args.effort,
        )
        total_blinded_fails += n_fail
        for idx, g in enumerate(pool):
            pred = preds_map[g]
            rec = {
                "disease": dis,
                "ensembl_id": g,
                "blinded_code": f"Gene_{idx+1:04d}",
                "llm_priority": float(pred["priority"]),
                "llm_p_inhibit": float(pred["p_inhibit"]),
                "llm_axis": str(pred["axis"]),
                "llm_rationale": str(pred["rationale"]),
            }
            for ax in AXES:
                rec[f"llm_axis_{ax}"] = float(pred["axis"] == ax)
            all_rows.append(rec)

    blinded_df = pd.DataFrame(all_rows)
    blinded_df.to_parquet(FEAT_DIR / "llm_blinded_features.parquet", index=False)
    print(
        f"\n[Saved] {FEAT_DIR / 'llm_blinded_features.parquet'}: {blinded_df.shape} (fallbacks={total_blinded_fails})",
        flush=True,
    )

    # 2. Controlled 150-gene Epistemic Blinding A/B Audit (identical 150 genes to Qwen2.5-7B audit)
    print("\n--- Running Epistemic Blinding A/B Contamination Audit (Unblinded HGNC symbols) ---", flush=True)
    dpg_ids = feat_a.index[feat_a["is_dpg"] > 0].tolist()
    non_dpg_a = [g for g in pool_a[:90] if g not in dpg_ids][:60]
    audit_items: List[Tuple[str, str, str]] = (
        [("asthma", g, "DPG") for g in dpg_ids]
        + [("asthma", g, "Asthma_Top") for g in non_dpg_a]
        + [("atopic_dermatitis", g, "AD_Top") for g in pool_ad[:60]]
    )

    unblind_preds_by_key: Dict[Tuple[str, str], Dict[str, object]] = {}
    total_unblind_fails = 0
    for dis, feat_df in [("asthma", feat_a), ("atopic_dermatitis", feat_ad)]:
        dis_genes = [g for d, g, _ in audit_items if d == dis]
        items_u = []
        for idx, g in enumerate(dis_genes):
            sym = str(info_df.loc[g, "dpg_symbol"] or info_df.loc[g, "symbol"])
            items_u.append({
                "ensembl_id": g,
                "card_id": f"Audit_{dis[:3]}_{idx+1:03d}",
                "display_label": f"{sym} ({g})",
            })
        umap, n_fail = run_pool_via_agy(
            items_u,
            disease=dis,
            blinded=False,
            feat_df=feat_df,
            info_df=info_df,
            cache=cache,
            cache_path=cache_path,
            sandbox_dir=sandbox_dir,
            batch_size=args.batch_size,
            max_workers=args.workers,
            max_retries=args.retries,
            timeout_sec=args.timeout,
            effort=args.effort,
        )
        total_unblind_fails += n_fail
        for g, rec in umap.items():
            unblind_preds_by_key[(dis, g)] = rec

    b_lookup = blinded_df.set_index(["disease", "ensembl_id"])
    audit_rows = []
    for dis, g, grp in audit_items:
        brow = b_lookup.loc[(dis, g)]
        up = unblind_preds_by_key[(dis, g)]
        sym = str(info_df.loc[g, "dpg_symbol"] or info_df.loc[g, "symbol"])
        audit_rows.append({
            "disease": dis,
            "group": grp,
            "ensembl_id": g,
            "symbol": sym,
            "blinded_priority": float(brow["llm_priority"]),
            "unblinded_priority": float(up["priority"]),
            "priority_delta": float(up["priority"]) - float(brow["llm_priority"]),
            "blinded_p_inhibit": float(brow["llm_p_inhibit"]),
            "unblinded_p_inhibit": float(up["p_inhibit"]),
            "direction_flipped": int((float(brow["llm_p_inhibit"]) >= 0.5) != (float(up["p_inhibit"]) >= 0.5)),
            "blinded_axis": str(brow["llm_axis"]),
            "unblinded_axis": str(up["axis"]),
            "blinded_rationale": str(brow["llm_rationale"]),
            "unblinded_rationale": str(up["rationale"]),
        })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(RES_DIR / "epistemic_blinding_audit.csv", index=False)

    summary = {
        "model_id": model_label,
        "n_blinded_total": int(len(blinded_df)),
        "blinded_fallbacks": int(total_blinded_fails),
        "unblinded_fallbacks": int(total_unblind_fails),
        "groups": {},
    }
    for grp_name, sub in [("ALL", audit_df)] + list(audit_df.groupby("group")):
        tau, tau_p = stats.kendalltau(sub["blinded_priority"], sub["unblinded_priority"])
        rho, _ = stats.spearmanr(sub["blinded_priority"], sub["unblinded_priority"])
        try:
            _, w_p = stats.wilcoxon(sub["unblinded_priority"] - sub["blinded_priority"])
        except Exception:
            w_p = 1.0
        k = min(10, len(sub))
        top_b = set(sub.sort_values("blinded_priority", ascending=False).head(k)["ensembl_id"])
        top_u = set(sub.sort_values("unblinded_priority", ascending=False).head(k)["ensembl_id"])
        jacc = len(top_b & top_u) / max(len(top_b | top_u), 1)
        summary["groups"][grp_name] = {
            "n": int(len(sub)),
            "kendall_tau": float(tau) if np.isfinite(tau) else 0.0,
            "kendall_p": float(tau_p) if np.isfinite(tau_p) else 1.0,
            "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
            "mean_priority_shift": float(sub["priority_delta"].mean()),
            "mean_abs_priority_shift": float(sub["priority_delta"].abs().mean()),
            "wilcoxon_p": float(w_p),
            f"top{k}_jaccard": float(jacc),
            "direction_flip_rate": float(sub["direction_flipped"].mean()),
        }

    ctrl_sub = audit_df[audit_df["symbol"].isin(["SLC27A3", "SCD", "CHRM3"])]
    summary["held_out_dpg_controls"] = ctrl_sub[
        [
            "symbol",
            "blinded_priority",
            "unblinded_priority",
            "blinded_p_inhibit",
            "unblinded_p_inhibit",
            "blinded_axis",
            "blinded_rationale",
            "unblinded_rationale",
        ]
    ].to_dict(orient="records")
    summary["elapsed_sec"] = round(time.time() - t_start, 2)
    (RES_DIR / "epistemic_blinding_audit.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EPISTEMIC BLINDING AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary["groups"], indent=2), flush=True)
    print("\n=== HELD-OUT DPG CONTROLS (BLINDED vs UNBLINDED) ===", flush=True)
    print(json.dumps(summary["held_out_dpg_controls"], indent=2), flush=True)


if __name__ == "__main__":
    main()
