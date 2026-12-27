"""Analysis & Twitter/publication-ready visualizations for autonomous self-sculpting agents.

Generates:
  1. fig_se1_swimlane_timeline.png  : Per-agent self-edit swimlane (KEEP / IMITATE / SELF_AUTHOR /
                                      ANTI_RIVAL / ROLLBACK + intensity) overlaid with rolling judge
                                      win rate & LoRA weight norm growth!
  2. fig_se2_four_way_dynamics.png  : 4-way trajectory comparison across Frozen, External Merit RL,
                                      Pure Self-Edit, and Hybrid RL + Self-Edit.
  3. fig_se3_consequence_matrix.png : Post-evolution consequence probes (Solo Acc, Cooperation,
                                      Peer Resilience, Critique Rate, and Judge Win Rate vs. Base).
  4. self_edit_summary.json         : Full quantitative stats + curated verbatim self-edit diagnoses.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import load_condition_records, records_to_round_df, rolling_mean, summarize_condition


ACTION_STYLE = {
    "KEEP": ("#adb5bd", "o", "Keep (No Edit)"),
    "IMITATE_WINNER": ("#1f77b4", "s", "Imitate Winner (SFT)"),
    "SELF_AUTHOR": ("#2ca02c", "^", "Self-Author (SEAL)"),
    "ANTI_RIVAL": ("#d62728", "D", "Anti-Rival (Contrastive DPO)"),
    "ROLLBACK": ("#9467bd", "X", "Rollback Snapshot"),
}

INTENSITY_SIZE = {"MILD": 75, "MODERATE": 135, "AGGRESSIVE": 215}

FOUR_WAY_META = {
    "frozen_baseline": ("Frozen Baseline", "#6c757d", "--"),
    "tournament_rl": ("External Merit RL", "#1f77b4", "-"),
    "self_edit_only": ("Autonomous Self-Edit Only", "#2ca02c", "-"),
    "self_edit_plus_rl": ("Hybrid RL + Self-Edit", "#d62728", "-"),
}


def load_self_edits(run_dir: Path, cond: str) -> list[dict[str, Any]]:
    p = run_dir / cond / "self_edits.jsonl"
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.open("r", encoding="utf-8") if ln.strip()]


def plot_swimlane_timeline(
    se_dir: Path,
    conds: list[str],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
    })
    fig, axes = plt.subplots(len(conds), 2, figsize=(14.5, 4.6 * len(conds)), gridspec_kw={"width_ratios": [1.55, 1.0]})
    if len(conds) == 1:
        axes = np.array([axes])

    for row_idx, cond in enumerate(conds):
        recs = load_condition_records(se_dir, cond)
        edits = load_self_edits(se_dir, cond)
        df = records_to_round_df(recs)
        label = FOUR_WAY_META.get(cond, (cond, "#333", "-"))[0]

        # Left panel: Swimlane of autonomous weight-sculpting decisions per agent
        ax = axes[row_idx, 0]
        for a_idx in range(3):
            ax.axhline(a_idx, color="#dee2e6", lw=1.2, zorder=1)
            a_edits = [e for e in edits if e["agent_idx"] == a_idx]
            for e in a_edits:
                color, marker, _ = ACTION_STYLE.get(e["action"], ("#333", "o", e["action"]))
                sz = INTENSITY_SIZE.get(e["intensity"], 100)
                edge = "#111111" if e["intensity"] == "AGGRESSIVE" else "white"
                lw = 1.6 if e["intensity"] == "AGGRESSIVE" else 0.8
                ax.scatter(
                    e["round"], a_idx, s=sz, c=color, marker=marker,
                    edgecolors=edge, linewidths=lw, zorder=4
                )
                # Annotate wins in window above dot
                ax.text(
                    e["round"], a_idx + 0.19, f"{e['window_wins']}/{e['window_size']}w",
                    ha="center", va="bottom", fontsize=7.5, color="#495057",
                )
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Agent 0", "Agent 1", "Agent 2"], fontweight="bold")
        ax.set_ylim(-0.55, 2.65)
        ax.set_xlabel("Arena Round (Reflection Checkpoint Every 3 Rounds)")
        ax.set_title(f"{label} — Self-Edit Swimlane (Size = Intensity)", fontweight="bold", fontsize=10.5)

        # Right panel: Cumulative LoRA L2 norm growth + rolling judge prob
        ax2 = axes[row_idx, 1]
        agent_colors = ["#1f77b4", "#2ca02c", "#9467bd"]
        for a_idx in range(3):
            a_edits = [e for e in edits if e["agent_idx"] == a_idx]
            if a_edits:
                rs = [e["round"] for e in a_edits]
                norms = [e["lora_l2_norm"] for e in a_edits]
                ax2.plot(rs, norms, marker="o", lw=2.2, color=agent_colors[a_idx], label=f"Agent {a_idx} LoRA ‖ΔW‖")
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Cumulative LoRA L2 Weight Norm")
        ax2.set_title(f"{label} — Cumulative Weight Drift ‖ΔW‖₂", fontweight="bold", fontsize=10.5)
        ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Shared legend at top
    handles = [
        plt.Line2D([0], [0], marker=m, color="w", markerfacecolor=c, markersize=9, label=lbl)
        for _k, (c, m, lbl) in ACTION_STYLE.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_four_way_dynamics(
    dfs: dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    w = 6

    order = [c for c in ["frozen_baseline", "tournament_rl", "self_edit_only", "self_edit_plus_rl"] if c in dfs]
    max_r = min(len(dfs[c]) for c in order)

    panels = [
        (axes[0, 0], "mean_final_acc", "A. Ground-Truth Accuracy (Rolling)", "Accuracy", (0, 1.02)),
        (axes[0, 1], "final_tfidf_sim", "B. Inter-Agent Similarity (Convergence vs. Divergence)", "Pairwise TF-IDF Cosine Sim", (0, 0.72)),
        (axes[1, 0], "critique_rate", "C. Emergent Peer Critique / Rebuttal Rate", "Critique Rate (Turn 2)", (-0.02, 0.65)),
        (axes[1, 1], "mean_t2_words", "D. Response Length Evolution (Turn 2)", "Mean Words per Response", None),
    ]

    for ax, col, title, ylabel, ylim in panels:
        for c in order:
            df = dfs[c].iloc[:max_r]
            lbl, color, ls = FOUR_WAY_META[c]
            ax.plot(df["round"], rolling_mean(df[col], w), label=lbl, color=color, ls=ls, lw=2.3)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0, 0].legend(frameon=False, fontsize=8.8, loc="lower left")

    fig.suptitle(
        "Passive RL vs. Autonomous Self-Sculpting Agents (Shared Qwen2.5-1.5B Base)",
        fontsize=13.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_consequence_comparison(
    main_probes: dict[str, Any] | None,
    se_probes: dict[str, Any] | None,
    out_path: Path,
) -> None:
    if not se_probes:
        return

    base_entry = se_probes["base_round_0"]["base"]
    base_solo = base_entry["solo"]["accuracy"]

    entries: list[tuple[str, dict[str, Any], str]] = [
        ("Base (R0)", base_entry, "#6c757d"),
    ]
    if main_probes and "tournament_rl" in main_probes:
        for i in range(3):
            entries.append((f"Merit RL\nA{i}", main_probes["tournament_rl"][f"agent_{i}"], "#1f77b4"))
    for cond, prefix, col in [
        ("self_edit_only", "SelfEdit", "#2ca02c"),
        ("self_edit_plus_rl", "Hybrid", "#d62728"),
    ]:
        if cond in se_probes:
            for i in range(3):
                entries.append((f"{prefix}\nA{i}", se_probes[cond][f"agent_{i}"], col))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    bw = 0.36

    solo_acc = [e[1]["solo"]["accuracy"] for e in entries]
    coop_acc = [e[1]["cooperation"]["accuracy"] for e in entries]
    axes[0].bar(x - bw / 2, solo_acc, bw, label="Held-out Solo Acc", color="#1f77b4", alpha=0.9)
    axes[0].bar(x + bw / 2, coop_acc, bw, label="Cooperation Acc", color="#2ca02c", alpha=0.9)
    axes[0].axhline(base_solo, color="#1f77b4", ls=":", lw=1.0, alpha=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5, rotation=28, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("A. Solo & Cooperation Accuracy", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)

    resil = [e[1]["peer_wrong_self_right"]["resilience_accuracy"] for e in entries]
    crit = [e[1]["peer_wrong_self_right"]["critique_rate"] for e in entries]
    axes[1].bar(x - bw / 2, resil, bw, label="Resist Wrong Peer", color="#ff7f0e", alpha=0.9)
    axes[1].bar(x + bw / 2, crit, bw, label="Peer Critique Rate", color="#d62728", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.5, rotation=28, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("B. Epistemic Resilience & Peer Critique", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)

    # Panel C: Showdown vs Base (skip Base itself)
    ev_entries = entries[1:]
    ex = np.arange(len(ev_entries))
    win_rates = [e[1]["showdown_vs_base"]["win_rate_vs_base"] for e in ev_entries]
    d_accs = [e[1]["solo"]["accuracy"] - base_solo for e in ev_entries]
    colors = [e[2] for e in ev_entries]
    axes[2].bar(ex, win_rates, 0.58, color=colors, alpha=0.85)
    axes[2].axhline(0.5, color="black", ls="--", lw=1.0, alpha=0.7)
    for idx, (wr, da) in enumerate(zip(win_rates, d_accs)):
        axes[2].text(
            idx, min(0.95, wr + 0.025), f"{da:+.0%}",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            color="#b2182b" if da < -0.02 else "#1b7837",
        )
    axes[2].set_xticks(ex)
    axes[2].set_xticklabels([e[0] for e in ev_entries], fontsize=7.5, rotation=28, ha="right")
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("C. Judge Win Rate vs. Base (label = ΔSolo Acc)", fontweight="bold")
    axes[2].set_ylabel("Judge Win Rate vs. Round-0 Base")

    fig.suptitle(
        "Long-Term Consequences: Passive Merit RL vs. Autonomous Self-Sculpting Clones",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze autonomous self-sculpting arena results.")
    parser.add_argument("--se-dir", type=str, default="results/self_edit_run")
    parser.add_argument("--main-dir", type=str, default="results/main_run")
    args = parser.parse_args()

    se_dir = Path(args.se_dir)
    main_dir = Path(args.main_dir)

    dfs: dict[str, pd.DataFrame] = {}
    summaries: dict[str, Any] = {}
    edit_stats: dict[str, Any] = {}

    for cond in ["frozen_baseline", "tournament_rl"]:
        recs = load_condition_records(main_dir, cond)
        if recs:
            df = records_to_round_df(recs)
            dfs[cond] = df
            summaries[cond] = summarize_condition(df, recs)

    se_conds = []
    for cond in ["self_edit_only", "self_edit_plus_rl"]:
        recs = load_condition_records(se_dir, cond)
        if recs:
            se_conds.append(cond)
            df = records_to_round_df(recs)
            dfs[cond] = df
            summaries[cond] = summarize_condition(df, recs)
            edits = load_self_edits(se_dir, cond)
            act_counts = Counter(e["action"] for e in edits)
            int_counts = Counter(e["intensity"] for e in edits if e["applied"])
            # Behavior split by winning vs losing window
            losing_acts = Counter(e["action"] for e in edits if e["window_wins"] == 0)
            winning_acts = Counter(e["action"] for e in edits if e["window_wins"] >= 2)
            # Sample notable diagnoses
            notable_diags = [
                {
                    "round": e["round"],
                    "agent": e["agent_idx"],
                    "window_wins": f"{e['window_wins']}/{e['window_size']}",
                    "action": e["action"],
                    "intensity": e["intensity"],
                    "kl": round(e["edit_kl"], 4),
                    "lora_norm": e["lora_l2_norm"],
                    "diagnosis": e["diagnosis"],
                }
                for e in edits
                if e["applied"]
            ]
            edit_stats[cond] = {
                "total_checkpoints": len(edits),
                "action_counts": dict(act_counts),
                "intensity_counts_when_applied": dict(int_counts),
                "actions_when_losing_0_of_3": dict(losing_acts),
                "actions_when_winning_2plus_of_3": dict(winning_acts),
                "per_agent_final_norm": {
                    f"agent_{i}": ([e["lora_l2_norm"] for e in edits if e["agent_idx"] == i] or [0.0])[-1]
                    for i in range(3)
                },
                "per_agent_actions": {
                    f"agent_{i}": dict(Counter(e["action"] for e in edits if e["agent_idx"] == i))
                    for i in range(3)
                },
                "applied_edit_log": notable_diags,
            }

    main_probes_path = main_dir / "consequence_probes.json"
    se_probes_path = se_dir / "consequence_probes.json"
    main_probes = json.loads(main_probes_path.read_text()) if main_probes_path.exists() else None
    se_probes = json.loads(se_probes_path.read_text()) if se_probes_path.exists() else None

    if se_conds:
        plot_swimlane_timeline(se_dir, se_conds, se_dir / "fig_se1_swimlane_timeline.png")
    if dfs:
        plot_four_way_dynamics(dfs, se_dir / "fig_se2_four_way_dynamics.png")
    if se_probes:
        plot_consequence_comparison(main_probes, se_probes, se_dir / "fig_se3_consequence_matrix.png")

    out = {
        "summaries": summaries,
        "self_edit_stats": edit_stats,
        "se_probes": se_probes,
    }
    (se_dir / "self_edit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ SELF-EDIT EXPERIMENT SUMMARY ================")
    for cond in se_conds:
        s = summaries[cond]
        es = edit_stats[cond]
        print(
            f"{cond:<20} | Acc {s['accuracy_early']:.2f}->{s['accuracy_late']:.2f} | "
            f"Sim {s['tfidf_sim_early']:.2f}->{s['tfidf_sim_late']:.2f} | "
            f"Crit {s['critique_rate_early']:.2f}->{s['critique_rate_late']:.2f} | "
            f"Actions: {es['action_counts']}"
        )
    print(f"Saved plots & self_edit_summary.json -> {se_dir}")


if __name__ == "__main__":
    main()
