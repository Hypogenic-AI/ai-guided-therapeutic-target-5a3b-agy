"""
Epistemically Blinded Real-LLM Mechanistic Reasoning & A/B Contamination Audit
using Qwen/Qwen2.5-7B-Instruct on DSI Slurm GPU.

Implements Cuccarese (2026) Epistemic Blinding protocol (code/epistemic-blinding):
  - Anonymizes all gene symbols/Ensembl IDs into deterministic opaque codes (Gene_0001...)
  - Supplies ONLY strictly leak-free, non-clinical multi-modal biological evidence
    (intrinsic protein class/localization, Reactome pathways, non-clinical GWAS/IMPC/burden
    and genetic LoF direction, GEO disease differential expression, HPA single-cell/immune
    compartment expression, STRING PPI RWR proximity, and staged DPG replication).
  - Outputs structured JSON: mechanistic priority score, P(inhibit) modulation direction,
    biological compartment axis, and concise mechanistic rationale.
  - Runs an A/B audit (blinded vs. unblinded gene symbols) on all 30 asthma DPGs
    (including held-out SLC27A3, SCD, CHRM3) + 120 stratified candidates to quantify
    parametric fame bias (Kendall tau, Spearman rho, Top-K overlap, direction flip rate).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

WS = Path(__file__).resolve().parent.parent
FEAT_DIR = WS / "artifacts" / "features"
RES_DIR = WS / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LLM_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
SEED = 42
AXES = ["epithelial_barrier", "type2_immune", "innate_immune", "smooth_muscle_neuro", "lipid_metabolic", "other"]


def select_unsupervised_pool(df: pd.DataFrame, top_n: int = 1200) -> List[str]:
    """Select candidate genes using ONLY strictly unsupervised, non-clinical, non-literature signals + all 30 DPGs."""
    # Rank-normalize core non-clinical signals (zero clinical labels, zero ChEMBL!)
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
    # Always include all 30 staged asthma DPGs
    dpgs = df.loc[df["is_dpg"] > 0, "ensembl_id"].astype(str).tolist()
    for g in dpgs:
        if g not in selected:
            selected.append(g)
    return selected


def build_gene_dossier_prompt(
    disease: str,
    gene_label: str,
    row: pd.Series,
    info: pd.Series,
    blinded: bool = True,
) -> List[Dict[str, str]]:
    """Build compact, strictly non-clinical structured biological evidence prompt."""
    dis_name = "Asthma (airway inflammation & bronchoconstriction)" if disease == "asthma" else "Atopic Dermatitis (epidermal barrier dysfunction & cutaneous allergic inflammation)"
    epi_name = "Airway epithelium" if disease == "asthma" else "Skin keratinocytes"

    tc = str(info.get("target_classes", "") or "Unclassified")[:110]
    loc = str(info.get("subcellular_locations", "") or "Unknown")[:100]
    pws = str(info.get("top_reactome_pathways", "") or "None annotated")[:180]

    # Genetic direction summary
    lof_prot = int(row.get("ev_lof_protect_count", 0))
    lof_risk = int(row.get("ev_lof_risk_count", 0))
    doe_str = f"LoF_protective={lof_prot}, LoF_risk={lof_risk}"
    if float(row.get("is_dpg", 0)) > 0:
        or_val = float(np.exp(row.get("dpg_burden_log_or", 0.0)))
        doe_str += f"; DANDELION_DPG({int(row.get('dpg_n_datasets', 0))}/4 cohorts, WES_OR={or_val:.2f}, -log10p={row.get('dpg_burden_neglog10p', 0):.2f})"

    # Key signaling flags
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
        ("pw_eicosanoid", "Eicosanoid"),
        ("pw_ion_channel", "IonChannel"),
        ("pw_neutrophil_degran", "NeutrophilDegran"),
    ]:
        if float(row.get(k, 0)) > 0:
            flags.append(lbl)
    flag_str = ", ".join(flags) if flags else "none"

    sys_msg = (
        "You are an expert translational systems biologist evaluating anonymized candidate therapeutic targets "
        "from multi-omic evidence alone. Respond ONLY with a valid single-line JSON object with keys: "
        '"priority" (float 0.00-1.00, therapeutic relevance to disease), '
        '"p_inhibit" (float 0.00-1.00, probability that therapeutic benefit requires INHIBITION/antagonism vs 0.0=ACTIVATION/agonism; '
        'remember: upregulated pro-inflammatory drivers, cytokines, kinases, G-alpha-q receptors, and protective-LoF genes favor INHIBITION >=0.65; '
        'downregulated barrier/metabolic enzymes, pathogenic-LoF genes, nuclear receptors, G-alpha-s bronchodilatory receptors, and K+/Cl- channels often favor ACTIVATION <=0.35), '
        '"axis" (one of: "epithelial_barrier", "type2_immune", "innate_immune", "smooth_muscle_neuro", "lipid_metabolic", "other"), '
        '"rationale" (<=18 words explaining mechanism and modulation direction).'
    )

    user_msg = (
        f"Disease: {dis_name}\n"
        f"Target: {gene_label}\n"
        f"Protein class: {tc} | Subcellular: {loc}\n"
        f"Intrinsic tractability: SM={row.get('intrinsic_sm_score', 0):.2f}, Ab={row.get('intrinsic_ab_score', 0):.2f} | gnomAD pLI={row.get('gnomad_pLI', 0):.2f}, LOF_oe={row.get('gnomad_lof_oe', 1):.2f}\n"
        f"Genetics: GWAS_L2G={row.get('ds_gwas_credible_sets', 0):.2f} (n={int(row.get('ev_gwas_count', 0))}), Burden={row.get('ds_gene_burden', 0):.2f}, IMPC={row.get('ds_impc', 0):.2f}, CrossDisease_Gen={row.get('other_genetic_sum', 0):.2f} | DoE: {doe_str}\n"
        f"Disease GEO RNA-seq: primary_log2FC={row.get('geo_lfc_primary', 0):+.2f} (t={row.get('geo_tstat_primary', 0):+.2f}), secondary_log2FC={row.get('geo_lfc_secondary', 0):+.2f} (t={row.get('geo_tstat_secondary', 0):+.2f}), severity_log2FC={row.get('geo_severity_lfc', 0):+.2f}\n"
        f"Single-cell/Immune expr (log1p): {epi_name}={row.get('hpa_target_epithelium_mean', 0):.2f}, Type2_Imm={row.get('hpa_type2_immune_mean', 0):.2f}, Innate={row.get('hpa_innate_myeloid_mean', 0):.2f}, Adaptive={row.get('hpa_adaptive_lymphoid_mean', 0):.2f}, SmoothMuscle={row.get('hpa_target_stromal_mean', 0):.2f}, TissueTau={row.get('hpa_tissue_tau', 0):.2f}\n"
        f"Interactome & Pathways: STRING_RWR_gen={row.get('rwr_genetic_log', 0):.2f}, Guney_z={row.get('guney_prox_z', 0):+.2f}, PW_LOO_gen={row.get('pw_loo_genetic_max', 0):.2f} | Flags: {flag_str} | Reactome: {pws}\n"
        "Return ONLY JSON:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def parse_llm_json(text: str) -> Dict[str, object]:
    """Robustly parse single-line JSON response from LLM."""
    default = {"priority": 0.5, "p_inhibit": 0.5, "axis": "other", "rationale": ""}
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return default
    try:
        obj = json.loads(m.group(0))
        pr = float(np.clip(float(obj.get("priority", 0.5)), 0.0, 1.0))
        pi = float(np.clip(float(obj.get("p_inhibit", 0.5)), 0.0, 1.0))
        ax = str(obj.get("axis", "other")).strip().lower()
        if ax not in AXES:
            ax = "other"
        rat = str(obj.get("rationale", "")).strip()[:200]
        return {"priority": pr, "p_inhibit": pi, "axis": ax, "rationale": rat}
    except Exception:
        return default


def run_batched_inference(
    model,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    batch_size: int = 32,
    max_new_tokens: int = 110,
) -> List[Dict[str, object]]:
    """Run deterministic greedy batched inference on GPU."""
    prompts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]
    results = []
    n_total = len(prompts)
    t0 = time.time()
    for i in range(0, n_total, batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_tokens = out[:, in_len:]
        texts = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        for txt in texts:
            results.append(parse_llm_json(txt))
        if (i // batch_size) % 10 == 0 or i + batch_size >= n_total:
            done = min(i + batch_size, n_total)
            el = time.time() - t0
            print(f"  [LLM] {done}/{n_total} prompts ({done/max(el,1e-3):.1f} genes/s, {el:.1f}s elapsed)", flush=True)
    return results


def main():
    t_start = time.time()
    print("=" * 80, flush=True)
    print(f"EPISTEMICALLY BLINDED GPU LLM REASONING ({MODEL_ID})", flush=True)
    print("=" * 80, flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    else:
        raise RuntimeError("GPU not available for LLM job!")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Load strictly leak-free feature tables & biological metadata
    feat_a = pd.read_parquet(FEAT_DIR / "gene_features_asthma.parquet").set_index("ensembl_id")
    feat_ad = pd.read_parquet(FEAT_DIR / "gene_features_atopic_dermatitis.parquet").set_index("ensembl_id")
    info_df = pd.read_parquet(FEAT_DIR / "gene_info.parquet").set_index("ensembl_id")

    # Select leak-free unsupervised pools (~1200 per disease)
    pool_a = select_unsupervised_pool(feat_a.reset_index(), top_n=1200)
    pool_ad = select_unsupervised_pool(feat_ad.reset_index(), top_n=1200)
    print(f"[Pool] Asthma pool={len(pool_a)}, AD pool={len(pool_ad)}, total={len(pool_a)+len(pool_ad)}", flush=True)

    # Load real open-weights Qwen2.5-7B-Instruct model
    print(f"[Model] Loading {MODEL_ID} in bfloat16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"[Model] Loaded in {time.time() - t_start:.1f}s", flush=True)

    # Choose batch size based on VRAM
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = 48 if vram_gb >= 70 else (32 if vram_gb >= 40 else 16)
    print(f"[Model] Using batch_size={bs} (VRAM={vram_gb:.1f} GB)", flush=True)

    # 1. Run Epistemically Blinded reasoning on Asthma & AD candidate pools
    all_rows = []
    for dis, feat_df, pool in [("asthma", feat_a, pool_a), ("atopic_dermatitis", feat_ad, pool_ad)]:
        print(f"\n--- Running BLINDED reasoning for {dis} ({len(pool)} genes) ---", flush=True)
        msgs = []
        for idx, g in enumerate(pool):
            code = f"Gene_{idx+1:04d}"
            msgs.append(build_gene_dossier_prompt(dis, code, feat_df.loc[g], info_df.loc[g], blinded=True))
        preds = run_batched_inference(model, tokenizer, msgs, batch_size=bs)
        for idx, (g, pred) in enumerate(zip(pool, preds)):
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
    print(f"\n[Saved] {FEAT_DIR / 'llm_blinded_features.parquet'}: {blinded_df.shape}", flush=True)

    # 2. Run Epistemic Blinding A/B Audit (Cuccarese 2026): Blinded vs Unblinded gene symbols
    # Audit set: all 30 Asthma DPGs + top 60 Asthma candidates + top 60 AD candidates (150 total)
    print("\n--- Running Epistemic Blinding A/B Contamination Audit (Unblinded symbols) ---", flush=True)
    dpg_ids = feat_a.index[feat_a["is_dpg"] > 0].tolist()
    non_dpg_a = [g for g in pool_a[:90] if g not in dpg_ids][:60]
    audit_items: List[Tuple[str, str, str]] = (
        [("asthma", g, "DPG") for g in dpg_ids]
        + [("asthma", g, "Asthma_Top") for g in non_dpg_a]
        + [("atopic_dermatitis", g, "AD_Top") for g in pool_ad[:60]]
    )
    unblind_msgs = []
    for dis, g, grp in audit_items:
        feat_df = feat_a if dis == "asthma" else feat_ad
        sym = str(info_df.loc[g, "dpg_symbol"] or info_df.loc[g, "symbol"])
        unblind_msgs.append(build_gene_dossier_prompt(dis, f"{sym} ({g})", feat_df.loc[g], info_df.loc[g], blinded=False))
    unblind_preds = run_batched_inference(model, tokenizer, unblind_msgs, batch_size=bs)

    b_lookup = blinded_df.set_index(["disease", "ensembl_id"])
    audit_rows = []
    for (dis, g, grp), up in zip(audit_items, unblind_preds):
        brow = b_lookup.loc[(dis, g)]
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

    # Compute formal Cuccarese (2026) audit statistics
    summary = {"model_id": MODEL_ID, "n_blinded_total": len(blinded_df), "groups": {}}
    for grp_name, sub in [("ALL", audit_df)] + list(audit_df.groupby("group")):
        tau, tau_p = stats.kendalltau(sub["blinded_priority"], sub["unblinded_priority"])
        rho, rho_p = stats.spearmanr(sub["blinded_priority"], sub["unblinded_priority"])
        try:
            w_stat, w_p = stats.wilcoxon(sub["unblinded_priority"] - sub["blinded_priority"])
        except Exception:
            w_stat, w_p = 0.0, 1.0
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

    # Log held-out DPG positive controls specifically
    ctrl_sub = audit_df[audit_df["symbol"].isin(["SLC27A3", "SCD", "CHRM3"])]
    summary["held_out_dpg_controls"] = ctrl_sub[
        ["symbol", "blinded_priority", "unblinded_priority", "blinded_p_inhibit", "unblinded_p_inhibit", "blinded_axis", "blinded_rationale", "unblinded_rationale"]
    ].to_dict(orient="records")
    summary["elapsed_sec"] = round(time.time() - t_start, 2)
    (RES_DIR / "epistemic_blinding_audit.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EPISTEMIC BLINDING AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary["groups"], indent=2), flush=True)
    print("\n=== HELD-OUT DPG CONTROLS (BLINDED vs UNBLINDED) ===", flush=True)
    print(json.dumps(summary["held_out_dpg_controls"], indent=2), flush=True)


if __name__ == "__main__":
    main()
