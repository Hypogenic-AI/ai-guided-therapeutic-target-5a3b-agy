"""
Generate publication-quality visualizations for Asthma & Atopic Dermatitis
target prioritization, modulation direction, synergistic pair discovery,
epistemic blinding audit, and cross-disease transfer.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

WS = Path(__file__).resolve().parent.parent
RES_DIR = WS / "results"
FIG_DIR = WS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


def fig1_ablation_and_benchmarks():
    abl_path = RES_DIR / "ablation_results.json"
    if not abl_path.exists():
        print("Skipping fig1: ablation_results.json not found")
        return
    data = json.loads(abl_path.read_text())
    abl = data["ablations"]

    order = [
        ("gwas_only", "GWAS L2G Only"),
        ("expression_only", "GEO + HPA Expr Only"),
        ("network_only", "STRING + Reactome Only"),
        ("baseline_ref", "Reference Baseline"),
        ("multiomic_nolit", "Multi-Omic (No Lit/LLM)"),
        ("multiomic_nolit_llm", "Multi-Omic + agy LLM"),
        ("multiomic_lit_nollm", "Multi-Omic + Lit (No LLM)"),
        ("full_qwen25_7b", "Full + Qwen2.5-7B"),
        ("full_ai_guided", "Full + agy Frontier (Ours)"),
    ]
    keys = [k for k, _ in order if k in abl]
    labels = [lbl for k, lbl in order if k in abl]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    palette = sns.color_palette("viridis", len(keys))
    colors = ["#95a5a6" if k in ("gwas_only", "expression_only", "network_only") else ("#e67e22" if k == "baseline_ref" else ("#2980b9" if k != "full_ai_guided" else "#16a085")) for k in keys]

    # Panel A: Single-Target AUPRC (Asthma vs AD)
    ax = axes[0, 0]
    x = np.arange(len(keys))
    w = 0.36
    a_vals = [abl[k]["asthma_target_auprc"] for k in keys]
    ad_vals = [abl[k]["atopic_dermatitis_target_auprc"] for k in keys]
    ax.bar(x - w / 2, a_vals, w, label="Asthma", color="#2c3e50", alpha=0.9)
    ax.bar(x + w / 2, ad_vals, w, label="Atopic Dermatitis", color="#16a085", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.5)
    ax.set_ylabel("Out-of-Fold AUPRC")
    ax.set_title("A. Leak-Free Single-Target Prioritization (5-Fold CV)", fontweight="bold")
    ax.legend(frameon=True)
    ax.set_ylim(0, max(max(a_vals), max(ad_vals)) * 1.18)

    # Panel B: Zero-Shot Cross-Disease Transfer AUPRC
    ax = axes[0, 1]
    t_a2ad = [abl[k]["transfer_asthma_to_atopic_dermatitis_auprc"] for k in keys]
    t_ad2a = [abl[k]["transfer_atopic_dermatitis_to_asthma_auprc"] for k in keys]
    ax.bar(x - w / 2, t_a2ad, w, label="Asthma → AD (Zero-Shot)", color="#8e44ad", alpha=0.88)
    ax.bar(x + w / 2, t_ad2a, w, label="AD → Asthma (Zero-Shot)", color="#d35400", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.5)
    ax.set_ylabel("Zero-Shot Non-Overlapping AUPRC")
    ax.set_title("B. Zero-Shot Cross-Disease Transfer (Asthma ↔ AD)", fontweight="bold")
    ax.legend(frameon=True)
    ax.set_ylim(0, max(max(t_a2ad), max(t_ad2a)) * 1.2)

    # Panel C: Modulation Direction Balanced Accuracy
    ax = axes[1, 0]
    d_keys = [k for k in ["majority_inhibit", "geo_sign_only", "baseline_ref", "multiomic_lit_nollm", "full_qwen25_7b", "full_ai_guided"] if k in abl]
    d_lbls = {
        "majority_inhibit": "Majority Class",
        "geo_sign_only": "GEO log2FC Sign",
        "baseline_ref": "Reference Baseline",
        "multiomic_lit_nollm": "Multi-Omic (No LLM)",
        "full_qwen25_7b": "Full + Qwen2.5-7B",
        "full_ai_guided": "Full + agy Frontier (Ours)",
    }
    xd = np.arange(len(d_keys))
    da = [abl[k]["asthma_dir_balanced_accuracy"] for k in d_keys]
    dad = [abl[k]["atopic_dermatitis_dir_balanced_accuracy"] for k in d_keys]
    ax.bar(xd - w / 2, da, w, label="Asthma", color="#2980b9", alpha=0.9)
    ax.bar(xd + w / 2, dad, w, label="Atopic Dermatitis", color="#27ae60", alpha=0.9)
    ax.axhline(0.5, color="crimson", linestyle="--", linewidth=1.2, label="Random Chance (0.50)")
    ax.set_xticks(xd)
    ax.set_xticklabels([d_lbls[k] for k in d_keys], rotation=28, ha="right", fontsize=9.5)
    ax.set_ylabel("Balanced Accuracy (Inhibit vs Activate)")
    ax.set_title("C. Therapeutic Direction-of-Modulation Prediction", fontweight="bold")
    ax.legend(frameon=True, loc="lower right")
    ax.set_ylim(0.35, 1.0)

    # Panel D: Synergistic Target-Pair AUPRC
    ax = axes[1, 1]
    p_keys = [k for k in ["pair_additive", "pair_cheng_sab", "pair_pathway", "baseline_ref", "multiomic_lit_nollm", "full_qwen25_7b", "full_ai_guided"] if k in abl]
    p_lbls = {
        "pair_additive": "Additive Single Score",
        "pair_cheng_sab": "Cheng s_AB Proximity",
        "pair_pathway": "Reactome Pathway",
        "baseline_ref": "Reference Baseline",
        "multiomic_lit_nollm": "Ensemble-v6 (No LLM)",
        "full_qwen25_7b": "Ensemble-v6 + Qwen2.5-7B",
        "full_ai_guided": "Ensemble-v6 + agy Frontier",
    }
    xp = np.arange(len(p_keys))
    pa = [abl[k]["asthma_synergy_pair_auprc"] for k in p_keys]
    pad = [abl[k]["atopic_dermatitis_synergy_pair_auprc"] for k in p_keys]
    ax.bar(xp - w / 2, pa, w, label="Asthma Combos", color="#c0392b", alpha=0.88)
    ax.bar(xp + w / 2, pad, w, label="AD Combos", color="#1abc9c", alpha=0.88)
    ax.set_xticks(xp)
    ax.set_xticklabels([p_lbls[k] for k in p_keys], rotation=28, ha="right", fontsize=9.5)
    ax.set_ylabel("Pair Recovery AUPRC (5:1 Matched Neg)")
    ax.set_title("D. Synergistic Target-Pair Recovery (5-Fold CV)", fontweight="bold")
    ax.legend(frameon=True)
    ax.set_ylim(0, min(1.05, max(max(pa), max(pad)) * 1.18))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_benchmark_pr_roc_ablations.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig1_benchmark_pr_roc_ablations.png")


def fig2_dpg30_heatmap():
    p = RES_DIR / "dpg30_mechanistic_ranking.csv"
    if not p.exists():
        return
    df = pd.read_csv(p).sort_values("mechanistic_rank")
    labels = [
        f"#{r['mechanistic_rank']:02d} {r['dpg_symbol']}" + (" ★" if r["is_held_out_control"] else "")
        for _, r in df.iterrows()
    ]

    cols = [
        ("n_trans_datasets", "Trans Cohorts"),
        ("ukb_wes_burden_p", "WES -log10(p)"),
        ("ukb_wes_burden_or", "WES log(OR)"),
        ("ot_gwas_l2g", "GWAS L2G"),
        ("geo_gse158752_log2fc", "BEC log2FC"),
        ("string_rwr_gen_log", "STRING RWR"),
        ("intrinsic_sm_tract", "SM Tract."),
        ("intrinsic_ab_tract", "Ab Tract."),
        ("blinded_llm_priority", "Blinded LLM"),
        ("genome_wide_percentile", "GW Pct Rank"),
        ("p_inhibit", "P(Inhibit)"),
    ]
    mat = np.zeros((len(df), len(cols)), dtype=float)
    annot = np.empty((len(df), len(cols)), dtype=object)
    for j, (c, _) in enumerate(cols):
        vals = df[c].fillna(0.0).to_numpy(dtype=float)
        if c == "ukb_wes_burden_p":
            vals = -np.log10(np.clip(vals, 1e-12, 1.0))
            annot[:, j] = [f"{v:.1f}" for v in vals]
            mat[:, j] = (vals - vals.min()) / max(vals.max() - vals.min(), 1e-6)
        elif c == "ukb_wes_burden_or":
            l_or = np.log(np.clip(vals, 0.05, 20.0))
            annot[:, j] = [f"{v:+.2f}" for v in l_or]
            mat[:, j] = 0.5 + np.clip(l_or / 2.5, -0.5, 0.5)
        elif c == "geo_gse158752_log2fc":
            annot[:, j] = [f"{v:+.2f}" for v in vals]
            mat[:, j] = 0.5 + np.clip(vals / 1.5, -0.5, 0.5)
        elif c == "n_trans_datasets":
            annot[:, j] = [f"{int(v)}/4" for v in vals]
            mat[:, j] = vals / 4.0
        elif c == "genome_wide_percentile":
            annot[:, j] = [f"{100*v:.0f}%" for v in vals]
            mat[:, j] = vals
        elif c == "p_inhibit":
            annot[:, j] = [f"{v:.2f}" for v in vals]
            mat[:, j] = vals
        else:
            annot[:, j] = [f"{v:.2f}" for v in vals]
            mx = max(vals.max(), 1e-6)
            mat[:, j] = vals / mx

    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    sns.heatmap(
        mat,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        xticklabels=[lbl for _, lbl in cols],
        yticklabels=labels,
        linewidths=0.5,
        cbar_kws={"label": "Normalized Evidence Intensity"},
        ax=ax,
        annot_kws={"size": 8.5},
    )
    ax.set_title("Multi-Modal Mechanistic Re-Prioritization of All 30 Staged Asthma DPGs (★ = Held-Out Positive Control)", fontweight="bold", pad=14)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_dpg30_multiomic_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig2_dpg30_multiomic_heatmap.png")


def fig3_epistemic_blinding():
    p_csv = RES_DIR / "epistemic_blinding_audit.csv"
    p_json = RES_DIR / "epistemic_blinding_audit.json"
    if not p_csv.exists() or not p_json.exists():
        return
    df = pd.read_csv(p_csv)
    meta = json.loads(p_json.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Panel A: Blinded vs Unblinded scatter (tiny deterministic jitter separates identical discrete tiers)
    ax = axes[0]
    rng = np.random.default_rng(42)
    jx = rng.uniform(-0.012, 0.012, size=len(df))
    jy = rng.uniform(-0.012, 0.012, size=len(df))
    df = df.copy()
    df["bx_j"] = df["blinded_priority"] + jx
    df["uy_j"] = df["unblinded_priority"] + jy
    grp_colors = {"DPG": "#e74c3c", "Asthma_Top": "#2980b9", "AD_Top": "#27ae60"}
    for grp, sub in df.groupby("group"):
        ax.scatter(sub["bx_j"], sub["uy_j"], label=grp, color=grp_colors.get(grp, "#7f8c8d"), alpha=0.78, s=55, edgecolor="white", linewidth=0.5)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1.2, label="Zero Contamination (y = x)")
    # Annotate key controls & top fame-shift anchors with clean non-overlapping offsets
    ann_offsets = {
        "SLC27A3": (8, -12),
        "SCD": (-34, 8),
        "CHRM3": (8, 8),
        "CISH": (-32, 8),
        "TSLP": (-36, 10),
        "MUC5AC": (-42, 10),
        "KLRK1": (8, -14),
        "PRKRA": (8, -10),
        "GNG10": (8, -14),
        "NRROS": (8, -10),
    }
    seen_sym = set()
    for _, r in df.iterrows():
        sym = str(r["symbol"])
        if sym in ann_offsets and sym not in seen_sym:
            seen_sym.add(sym)
            ox, oy = ann_offsets[sym]
            ax.annotate(
                sym, (r["bx_j"], r["uy_j"]),
                fontsize=8.5, xytext=(ox, oy), textcoords="offset points",
                fontweight="bold" if sym in {"SLC27A3", "SCD", "CHRM3", "TSLP", "KLRK1"} else "normal",
                arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6} if abs(ox) > 10 or abs(oy) > 10 else None,
            )
    all_stats = meta["groups"]["ALL"]
    dpg_stats = meta["groups"].get("DPG", {})
    ash_stats = meta["groups"].get("Asthma_Top", {})
    short_mdl = str(meta["model_id"]).replace("agy:", "agy / ").split("/")[-1].strip()
    ax.set_xlabel("Epistemically Blinded LLM Priority (Gene_XXXX)")
    ax.set_ylabel("Unblinded LLM Priority (Real HGNC Symbol)")
    ax.set_title(
        f"A. Epistemic Blinding Audit ({short_mdl})\n"
        f"Kendall τ = {all_stats['kendall_tau']:.3f}, Spearman ρ = {all_stats['spearman_rho']:.3f}, Dir Flips = {100*all_stats['direction_flip_rate']:.1f}%",
        fontweight="bold",
    )
    ax.legend(frameon=True, loc="lower right")
    ax.set_xlim(0.10, 1.02)
    ax.set_ylim(0.10, 1.02)

    # Panel B: Priority shift distribution by group
    ax = axes[1]
    sns.boxplot(data=df, x="group", y="priority_delta", hue="group", palette=grp_colors, legend=False, ax=ax, width=0.5)
    sns.stripplot(data=df, x="group", y="priority_delta", color="black", alpha=0.45, size=4, ax=ax)
    ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Candidate Group")
    ax.set_ylabel("Fame Shift Δ = Unblinded − Blinded Priority")
    ax.set_title(
        f"B. Parametric Fame-Bias Double Dissociation\n"
        f"DPG Δ = {dpg_stats.get('mean_priority_shift', 0):+.3f} (p={dpg_stats.get('wilcoxon_p', 1):.4f}) vs "
        f"Asthma_Top Δ = {ash_stats.get('mean_priority_shift', 0):+.3f} (p={ash_stats.get('wilcoxon_p', 1):.4f})",
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_epistemic_blinding_audit.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig3_epistemic_blinding_audit.png")


def fig4_synergy_networks():
    pa = RES_DIR / "synergy_pairs_asthma.csv"
    pad = RES_DIR / "synergy_pairs_ad.csv"
    if not pa.exists() or not pad.exists():
        return
    dfa = pd.read_csv(pa)
    dfad = pd.read_csv(pad)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    comp_colors = {
        "epithelium": "#2ecc71",
        "keratinocyte": "#2ecc71",
        "type-2": "#e74c3c",
        "innate": "#f39c12",
        "adaptive": "#3498db",
        "smooth": "#9b59b6",
    }

    def color_for(comp_str: str) -> str:
        s = str(comp_str).lower()
        for k, col in comp_colors.items():
            if k in s:
                return col
        return "#95a5a6"

    for ax, df, title in [
        (axes[0], dfa, "A. Top 15 Predicted Asthma Synergistic Target Pairs (Incl. DPG-Anchored)"),
        (axes[1], dfad, "B. Top 15 Predicted Atopic Dermatitis Synergistic Target Pairs"),
    ]:
        G = nx.Graph()
        node_comp = {}
        node_dir = {}
        for _, r in df.iterrows():
            a, b = str(r["target_a_symbol"]), str(r["target_b_symbol"])
            G.add_edge(a, b, weight=float(r["synergy_score"]), dpg=bool(r["dpg_anchored"]))
            node_comp[a] = r["target_a_compartment"]
            node_comp[b] = r["target_b_compartment"]
            node_dir[a] = r["target_a_direction"]
            node_dir[b] = r["target_b_direction"]

        pos = nx.spring_layout(G, seed=42, k=1.25)
        n_colors = [color_for(node_comp[n]) for n in G.nodes()]
        edge_colors = ["#c0392b" if G[u][v]["dpg"] else "#34495e" for u, v in G.edges()]
        edge_widths = [1.5 + 4.5 * max(0.0, G[u][v]["weight"] - 0.3) for u, v in G.edges()]

        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.75)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=n_colors, node_size=680, edgecolors="black", linewidths=1.3)
        lbls = {n: f"{n}\n({'↓' if node_dir[n] == 'Inhibit' else '↑'})" for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels=lbls, ax=ax, font_size=7.8, font_weight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.axis("off")

    # Shared legend
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#2ecc71", edgecolor="black", label="Epithelial / Keratinocyte"),
        Patch(facecolor="#e74c3c", edgecolor="black", label="Type-2 Immune (Th2/Mast)"),
        Patch(facecolor="#f39c12", edgecolor="black", label="Innate Myeloid"),
        Patch(facecolor="#3498db", edgecolor="black", label="Adaptive Lymphoid"),
        Patch(facecolor="#9b59b6", edgecolor="black", label="Smooth Muscle / Stromal"),
        Patch(facecolor="white", edgecolor="#c0392b", linewidth=2, label="Red edge = DPG-anchored | ↓=Inhibit, ↑=Activate"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(FIG_DIR / "fig4_synergy_network_asthma_ad.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig4_synergy_network_asthma_ad.png")


def fig5_cross_disease_landscape():
    p_a = RES_DIR / "novel_targets_asthma.csv"
    p_ad = RES_DIR / "novel_targets_ad.csv"
    p_dpg = RES_DIR / "dpg30_mechanistic_ranking.csv"
    if not (p_a.exists() and p_ad.exists() and p_dpg.exists()):
        return
    # Load full cross-disease scores saved during dossier/eval
    cd_path = RES_DIR / "cross_disease_scores.parquet"
    if not cd_path.exists():
        return
    cd = pd.read_parquet(cd_path)

    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    bg = cd[~cd["is_dpg"]]
    ax.scatter(bg["asthma_score"], bg["ad_score"], c="#bdc3c7", alpha=0.35, s=18, label="Shared Candidate Universe")

    shared_hi = cd[(cd["asthma_score"] >= cd["asthma_score"].quantile(0.97)) & (cd["ad_score"] >= cd["ad_score"].quantile(0.97))]
    ax.scatter(shared_hi["asthma_score"], shared_hi["ad_score"], c="#8e44ad", alpha=0.85, s=48, edgecolor="white", linewidth=0.5, label="Shared Allergic High-Priority Core")

    dpgs = cd[cd["is_dpg"]]
    ax.scatter(dpgs["asthma_score"], dpgs["ad_score"], c="#e74c3c", s=78, marker="D", edgecolor="black", linewidth=0.7, label="Staged Asthma DPGs (n=30)")

    # Label non-overlapping key shared targets & anchor DPGs
    label_offsets = {
        "IL5": (6, 4),
        "TSLP": (-32, 6),
        "IL4": (6, 3),
        "GABRA1": (6, 3),
        "GABRB1": (6, 3),
        "CHRM3": (8, 6),
        "MMP8": (-36, 8),
        "ATP2A3": (8, 8),
        "UQCR11": (6, 6),
        "SCD": (6, 20),
    }
    for _, r in cd[cd["symbol"].isin(label_offsets.keys())].drop_duplicates("symbol").iterrows():
        ox, oy = label_offsets[str(r["symbol"])]
        ax.annotate(
            r["symbol"], (r["asthma_score"], r["ad_score"]),
            fontsize=8.8, xytext=(ox, oy), textcoords="offset points",
            fontweight="bold" if r["is_dpg"] else "normal",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6} if abs(oy) > 10 or abs(ox) > 12 else None,
        )

    from scipy.stats import spearmanr
    rho, pval = spearmanr(cd["asthma_score"], cd["ad_score"])
    ax.set_xlabel("Leak-Free Asthma Target Priority Score")
    ax.set_ylabel("Leak-Free Atopic Dermatitis Target Priority Score")
    ax.set_title(f"Cross-Disease Therapeutic Target Landscape: Asthma vs. Atopic Dermatitis (Spearman ρ = {rho:.3f})", fontweight="bold")
    ax.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_cross_disease_transfer_landscape.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig5_cross_disease_transfer_landscape.png")


def fig6_iterations_progression():
    p = RES_DIR / "autoresearch_iterations.json"
    if not p.exists():
        return
    iters = json.loads(p.read_text())
    names = [x["label"].replace("LGB/XGB", "5-Model") for x in iters]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(11, 6.2))
    metrics = [
        ("single_target_auprc", "Single-Target AUPRC", "#2c3e50", "o"),
        ("cross_disease_transfer_auprc", "Zero-Shot Cross-Disease AUPRC", "#8e44ad", "s"),
        ("modulation_direction_balanced_accuracy", "Direction Balanced Accuracy", "#27ae60", "^"),
        ("synergy_pair_auprc", "Synergy Pair AUPRC", "#e74c3c", "D"),
    ]
    for key, lbl, col, mk in metrics:
        vals = [it["metrics"][key] for it in iters]
        ax.plot(x, vals, marker=mk, linewidth=2.4, markersize=8, label=lbl, color=col)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Leak-Free Out-of-Fold Metric")
    ax.set_title("Iterative AutoResearch Progression Across All Four Core Benchmarks", fontweight="bold")
    ax.legend(frameon=True, loc="center right", bbox_to_anchor=(0.99, 0.36))
    ax.set_ylim(0.0, 1.07)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_autoresearch_iterations.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig6_autoresearch_iterations.png")


if __name__ == "__main__":
    fig1_ablation_and_benchmarks()
    fig2_dpg30_heatmap()
    fig3_epistemic_blinding()
    fig4_synergy_networks()
    fig5_cross_disease_landscape()
    fig6_iterations_progression()
    print("All figures generated successfully.")
