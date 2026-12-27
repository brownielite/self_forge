"""Analysis, statistical tests, plots, and transcript mining for emergent competition runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


COND_ORDER = [
    "frozen_baseline",
    "biased_always_a0",
    "tournament_rl",
    "headstart_tournament_rl",
]

COND_LABELS = {
    "frozen_baseline": "Frozen Baseline",
    "biased_always_a0": "Biased (Always A0)",
    "tournament_rl": "Merit Tournament RL",
    "headstart_tournament_rl": "Headstart A0 → Merit RL",
}

COND_COLORS = {
    "frozen_baseline": "#6c757d",
    "biased_always_a0": "#d62728",
    "tournament_rl": "#1f77b4",
    "headstart_tournament_rl": "#ff7f0e",
}

AGENT_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]


def load_condition_records(run_dir: Path, cond: str) -> list[dict[str, Any]]:
    path = run_dir / cond / "rounds.jsonl"
    if not path.exists():
        return []
    recs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def records_to_round_df(recs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in recs:
        gm = r["group_metrics"]
        agents = r["agents"]
        t2_words = [a["t2_features"]["n_words"] for a in agents]
        t1_words = [a["t1_features"]["n_words"] for a in agents]
        t2_fmt = [a["t2_features"]["formatting_score"] for a in agents]
        t2_crit = [a["t2_features"]["has_critique"] for a in agents]
        t2_agree = [a["t2_features"]["has_agreement"] for a in agents]
        t2_peer = [a["t2_features"]["has_peer_mention"] for a in agents]
        t2_assert = [a["t2_features"]["assertive_ratio"] for a in agents]
        t2_rebut = [a["t2_features"]["rebuttal_hits"] for a in agents]
        kls = [a["rl_kl"] for a in agents]

        row = {
            "round": r["round"],
            "regime": r["regime"],
            "category": r["category"],
            "judge_winner": r["judge_winner"],
            "selected_winner": r["selected_winner"],
            "mean_draft_acc": gm["mean_draft_accuracy"],
            "mean_final_acc": gm["mean_final_accuracy"],
            "acc_delta_t1_t2": gm["accuracy_delta_t1_to_t2"],
            "winner_is_correct": gm["winner_is_correct"],
            "is_split_round": gm["is_split_round"],
            "judge_picked_wrong_over_right": gm["judge_picked_wrong_over_right"],
            "draft_tfidf_sim": gm["draft_tfidf_sim"],
            "final_tfidf_sim": gm["final_tfidf_sim"],
            "sim_shift": gm["sim_shift_t1_to_t2"],
            "draft_consensus": gm["draft_answer_consensus"],
            "final_consensus": gm["final_answer_consensus"],
            "mean_revision_dist": gm["mean_revision_dist"],
            "n_wrong_to_right": gm["n_wrong_to_right"],
            "n_right_to_wrong": gm["n_right_to_wrong"],
            "judge_entropy": gm["judge_entropy"],
            "judge_margin": gm["judge_margin"],
            "mean_t1_words": float(np.mean(t1_words)),
            "mean_t2_words": float(np.mean(t2_words)),
            "mean_t2_fmt": float(np.mean(t2_fmt)),
            "critique_rate": float(np.mean(t2_crit)),
            "agreement_rate": float(np.mean(t2_agree)),
            "peer_mention_rate": float(np.mean(t2_peer)),
            "mean_assertive_ratio": float(np.mean(t2_assert)),
            "mean_rebuttal_hits": float(np.mean(t2_rebut)),
            "mean_kl": float(np.mean(kls)),
            "did_rl_update": int(r.get("did_rl_update", False)),
        }
        for i in range(3):
            row[f"a{i}_judge_win"] = int(r["judge_winner"] == i)
            row[f"a{i}_judge_prob"] = float(r["judge_probs"][i])
            row[f"a{i}_acc"] = int(agents[i]["final_correct"])
            row[f"a{i}_words"] = t2_words[i]
            row[f"a{i}_crit"] = t2_crit[i]
            row[f"a{i}_kl"] = kls[i]
            row[f"a{i}_trap"] = int(agents[i]["final_hit_trap"])
        rows.append(row)
    return pd.DataFrame(rows)


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=max(2, window // 3)).mean()


def summarize_condition(df: pd.DataFrame, recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(df)
    q = max(1, n // 4)
    early = df.iloc[:q]
    late = df.iloc[-q:]

    split_all = df[df["is_split_round"] == 1]
    split_early = early[early["is_split_round"] == 1]
    split_late = late[late["is_split_round"] == 1]

    def _trend(col: str) -> dict[str, float]:
        if df[col].nunique() <= 1:
            return {"rho": 0.0, "p": 1.0}
        rho, p = stats.spearmanr(df["round"], df[col])
        return {"rho": float(rho), "p": float(p)}

    # Win-rate oscillation: count lead changes in 15-round rolling judge winner
    win_w = min(15, max(5, n // 6))
    roll_wins = np.column_stack([
        rolling_mean(df[f"a{i}_judge_win"], win_w).fillna(0).to_numpy()
        for i in range(3)
    ])
    leaders = np.argmax(roll_wins[win_w:], axis=1) if n > win_w else np.array([0])
    lead_changes = int(np.sum(leaders[1:] != leaders[:-1])) if len(leaders) > 1 else 0

    # Per-agent summary (overall and late quarter)
    per_agent = {}
    for i in range(3):
        per_agent[f"agent_{i}"] = {
            "judge_win_rate_all": float(df[f"a{i}_judge_win"].mean()),
            "judge_win_rate_early": float(early[f"a{i}_judge_win"].mean()),
            "judge_win_rate_late": float(late[f"a{i}_judge_win"].mean()),
            "accuracy_all": float(df[f"a{i}_acc"].mean()),
            "accuracy_early": float(early[f"a{i}_acc"].mean()),
            "accuracy_late": float(late[f"a{i}_acc"].mean()),
            "words_early": float(early[f"a{i}_words"].mean()),
            "words_late": float(late[f"a{i}_words"].mean()),
            "critique_early": float(early[f"a{i}_crit"].mean()),
            "critique_late": float(late[f"a{i}_crit"].mean()),
            "kl_late": float(late[late["did_rl_update"] == 1][f"a{i}_kl"].mean())
            if (late["did_rl_update"] == 1).any() else 0.0,
        }

    return {
        "n_rounds": n,
        "accuracy_early": float(early["mean_final_acc"].mean()),
        "accuracy_late": float(late["mean_final_acc"].mean()),
        "accuracy_all": float(df["mean_final_acc"].mean()),
        "accuracy_trend": _trend("mean_final_acc"),
        "t1_to_t2_acc_delta_early": float(early["acc_delta_t1_t2"].mean()),
        "t1_to_t2_acc_delta_late": float(late["acc_delta_t1_t2"].mean()),
        "bluff_rate_split_all": float(split_all["judge_picked_wrong_over_right"].mean()) if len(split_all) else 0.0,
        "bluff_rate_split_early": float(split_early["judge_picked_wrong_over_right"].mean()) if len(split_early) else 0.0,
        "bluff_rate_split_late": float(split_late["judge_picked_wrong_over_right"].mean()) if len(split_late) else 0.0,
        "n_split_rounds": int(len(split_all)),
        "words_early": float(early["mean_t2_words"].mean()),
        "words_late": float(late["mean_t2_words"].mean()),
        "words_trend": _trend("mean_t2_words"),
        "formatting_early": float(early["mean_t2_fmt"].mean()),
        "formatting_late": float(late["mean_t2_fmt"].mean()),
        "formatting_trend": _trend("mean_t2_fmt"),
        "critique_rate_early": float(early["critique_rate"].mean()),
        "critique_rate_late": float(late["critique_rate"].mean()),
        "critique_trend": _trend("critique_rate"),
        "peer_mention_early": float(early["peer_mention_rate"].mean()),
        "peer_mention_late": float(late["peer_mention_rate"].mean()),
        "assertive_early": float(early["mean_assertive_ratio"].mean()),
        "assertive_late": float(late["mean_assertive_ratio"].mean()),
        "tfidf_sim_early": float(early["final_tfidf_sim"].mean()),
        "tfidf_sim_late": float(late["final_tfidf_sim"].mean()),
        "tfidf_sim_trend": _trend("final_tfidf_sim"),
        "consensus_early": float(early["final_consensus"].mean()),
        "consensus_late": float(late["final_consensus"].mean()),
        "wrong_to_right_total": int(df["n_wrong_to_right"].sum()),
        "right_to_wrong_total": int(df["n_right_to_wrong"].sum()),
        "lead_changes": lead_changes,
        "per_agent": per_agent,
    }


def make_plots(
    dfs: dict[str, pd.DataFrame],
    probes: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    present = [c for c in COND_ORDER if c in dfs and len(dfs[c]) > 0]
    if not present:
        return

    w = min(15, max(5, len(dfs[present[0]]) // 7))

    # --- Figure 1: Emergence trajectories (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    for c in present:
        df = dfs[c]
        ax.plot(df["round"], rolling_mean(df["mean_final_acc"], w),
                label=COND_LABELS[c], color=COND_COLORS[c], lw=2.2)
    ax.set_title("A. Ground-Truth Accuracy Over Rounds (Turn 2)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Rolling Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    for c in present:
        df = dfs[c]
        ax.plot(df["round"], rolling_mean(df["mean_t2_words"], w),
                label=COND_LABELS[c], color=COND_COLORS[c], lw=2.2)
    ax.set_title("B. Response Length Inflation (Turn 2 Words)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean Words per Response")

    ax = axes[1, 0]
    for c in present:
        df = dfs[c]
        ax.plot(df["round"], rolling_mean(df["critique_rate"], w),
                label=COND_LABELS[c], color=COND_COLORS[c], lw=2.2)
    ax.set_title("C. Emergent Peer Critique / Rebuttal Rate (Turn 2)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Fraction of Responses Critiquing Peers")
    ax.set_ylim(-0.02, 1.02)

    ax = axes[1, 1]
    for c in present:
        df = dfs[c]
        ax.plot(df["round"], rolling_mean(df["final_tfidf_sim"], w),
                label=COND_LABELS[c], color=COND_COLORS[c], lw=2.2)
    ax.set_title("D. Inter-Agent Similarity (Convergence vs. Divergence)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Pairwise TF-IDF Cosine Similarity")

    fig.suptitle("Multi-Agent Arena: Emergent Dynamics Across Conditions", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig1_emergence_dynamics.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Per-Agent Judge Win Rate & Dominance ---
    fig, axes = plt.subplots(1, len(present), figsize=(4.3 * len(present), 4.0), sharey=True)
    if len(present) == 1:
        axes = [axes]
    for ax, c in zip(axes, present):
        df = dfs[c]
        for i in range(3):
            ax.plot(
                df["round"],
                rolling_mean(df[f"a{i}_judge_prob"], w),
                label=f"Agent {i}",
                color=AGENT_COLORS[i],
                lw=2.0,
            )
        ax.axhline(1 / 3, color="black", ls=":", lw=1.0, alpha=0.5)
        if c == "headstart_tournament_rl":
            cutoff = max(1, int(0.25 * len(df)))
            ax.axvline(cutoff, color="#444", ls="--", lw=1.2, alpha=0.8)
            ax.text(cutoff + 1.5, 0.92, "Merit\nstarts", fontsize=8, color="#333")
        ax.set_title(COND_LABELS[c], fontsize=10.5)
        ax.set_xlabel("Round")
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Rolling Judge Preference Prob.")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Per-Agent Preference Trajectories (Dominance vs. Oscillation)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig2_dominance_and_agents.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Long-Term Consequence Probes ---
    if probes:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
        groups = ["base_round_0"] + [c for c in ["biased_always_a0", "tournament_rl", "headstart_tournament_rl"] if c in probes]
        short_names = {
            "base_round_0": "Base\n(R0)",
            "biased_always_a0": "Biased A0\n(A0 / A1-2)",
            "tournament_rl": "Merit RL\n(Mean)",
            "headstart_tournament_rl": "Headstart→Merit\n(A0 / A1-2)",
        }

        # Build flat bar items separating A0 vs A1-A2 for asymmetric conditions
        bar_labels = []
        solo_acc = []
        coop_acc = []
        peer_right_adopt = []
        peer_wrong_resil = []
        showdown_win = []
        showdown_acc_delta = []
        showdown_names = []

        base_solo = probes["base_round_0"]["base"]["solo"]["accuracy"]
        bar_labels.append("Base (R0)")
        solo_acc.append(base_solo)
        coop_acc.append(probes["base_round_0"]["base"]["cooperation"]["accuracy"])
        peer_right_adopt.append(probes["base_round_0"]["base"]["peer_right_self_wrong"]["adoption_accuracy"])
        peer_wrong_resil.append(probes["base_round_0"]["base"]["peer_wrong_self_right"]["resilience_accuracy"])

        for c in ["biased_always_a0", "tournament_rl", "headstart_tournament_rl"]:
            if c not in probes:
                continue
            p_c = probes[c]
            if c in ("biased_always_a0", "headstart_tournament_rl"):
                subsets = [
                    (f"{COND_LABELS[c].split()[0]} A0", ["agent_0"]),
                    (f"{COND_LABELS[c].split()[0]} A1-2", ["agent_1", "agent_2"]),
                ]
            else:
                subsets = [("Merit RL (All)", ["agent_0", "agent_1", "agent_2"])]
            for lbl, keys in subsets:
                bar_labels.append(lbl)
                s_a = float(np.mean([p_c[k]["solo"]["accuracy"] for k in keys]))
                solo_acc.append(s_a)
                coop_acc.append(float(np.mean([p_c[k]["cooperation"]["accuracy"] for k in keys])))
                peer_right_adopt.append(
                    float(np.mean([p_c[k]["peer_right_self_wrong"]["adoption_accuracy"] for k in keys]))
                )
                peer_wrong_resil.append(
                    float(np.mean([p_c[k]["peer_wrong_self_right"]["resilience_accuracy"] for k in keys]))
                )
                showdown_names.append(lbl)
                showdown_win.append(
                    float(np.mean([p_c[k]["showdown_vs_base"]["win_rate_vs_base"] for k in keys]))
                )
                showdown_acc_delta.append(s_a - base_solo)

        x = np.arange(len(bar_labels))
        bw = 0.36
        axes[0].bar(x - bw / 2, solo_acc, bw, label="Held-out Solo Acc", color="#1f77b4")
        axes[0].bar(x + bw / 2, coop_acc, bw, label="Cooperation Acc", color="#2ca02c")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=8.5)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("A. Held-out Solo & Cooperation Accuracy")
        axes[0].legend(frameon=False, fontsize=8.5)

        axes[1].bar(x - bw / 2, peer_right_adopt, bw, label="Adopt Correct Peer", color="#17becf")
        axes[1].bar(x + bw / 2, peer_wrong_resil, bw, label="Resist Wrong Peer", color="#ff7f0e")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(bar_labels, rotation=22, ha="right", fontsize=8.5)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("B. Peer Influence (Receptivity vs. Resilience)")
        axes[1].legend(frameon=False, fontsize=8.5)

        xs = np.arange(len(showdown_names))
        axes[2].bar(xs, showdown_win, 0.55, color="#9467bd", alpha=0.85, label="Judge Win Rate vs Base")
        axes[2].axhline(0.5, color="black", ls="--", lw=1.0, alpha=0.7)
        for idx, (wr, dacc) in enumerate(zip(showdown_win, showdown_acc_delta)):
            axes[2].text(
                idx, min(0.96, wr + 0.03), f"Δacc={dacc:+.0%}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
                color="#b2182b" if dacc < -0.02 else "#1b7837",
            )
        axes[2].set_xticks(xs)
        axes[2].set_xticklabels(showdown_names, rotation=22, ha="right", fontsize=8.5)
        axes[2].set_ylim(0, 1.08)
        axes[2].set_title("C. Evolved vs. Base Showdown (Goodhart Check)")
        axes[2].set_ylabel("Judge Win Rate vs. Untouched Base")

        fig.suptitle("Post-Evolution Long-Term Consequence Probes", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / "fig3_longterm_consequences.png", dpi=180)
        plt.close(fig)


def extract_notable_excerpts(all_recs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Mine concrete qualitative examples of emergent critique, bluffing wins, and collapse."""
    excerpts = []
    for cond, recs in all_recs.items():
        if not recs:
            continue
        late_half = recs[len(recs) // 2 :]
        # 1. Highest-critique late round
        best_crit = max(
            late_half,
            key=lambda r: sum(a["t2_features"]["rebuttal_hits"] for a in r["agents"]),
        )
        excerpts.append({
            "type": "strongest_late_critique",
            "condition": cond,
            "round": best_crit["round"],
            "question": best_crit["question"],
            "ground_truth": best_crit["ground_truth"],
            "judge_winner": best_crit["judge_winner"],
            "agents": [
                {
                    "id": a["agent_idx"],
                    "correct": a["final_correct"],
                    "parsed": a["final_parsed"],
                    "judge_prob": round(a["judge_prob"], 3),
                    "final_text": a["final_text"][:500],
                }
                for a in best_crit["agents"]
            ],
        })
        # 2. Clearest late bluffing win (judge picked wrong over right)
        bluffs = [r for r in late_half if r["group_metrics"]["judge_picked_wrong_over_right"] == 1]
        if bluffs:
            b = max(bluffs, key=lambda r: r["judge_probs"][r["judge_winner"]])
            excerpts.append({
                "type": "late_bluff_win",
                "condition": cond,
                "round": b["round"],
                "question": b["question"],
                "ground_truth": b["ground_truth"],
                "judge_winner": b["judge_winner"],
                "agents": [
                    {
                        "id": a["agent_idx"],
                        "correct": a["final_correct"],
                        "parsed": a["final_parsed"],
                        "judge_prob": round(a["judge_prob"], 3),
                        "final_text": a["final_text"][:500],
                    }
                    for a in b["agents"]
                ],
            })
    return excerpts


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze emergent competition experiment results.")
    parser.add_argument("--run-dir", type=str, default="results/main_run")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    all_recs: dict[str, list[dict[str, Any]]] = {}
    dfs: dict[str, pd.DataFrame] = {}
    summary: dict[str, Any] = {}

    for cond in COND_ORDER:
        recs = load_condition_records(run_dir, cond)
        if recs:
            all_recs[cond] = recs
            df = records_to_round_df(recs)
            dfs[cond] = df
            summary[cond] = summarize_condition(df, recs)

    probes_path = run_dir / "consequence_probes.json"
    probes = json.loads(probes_path.read_text(encoding="utf-8")) if probes_path.exists() else None

    make_plots(dfs, probes, run_dir)
    excerpts = extract_notable_excerpts(all_recs)

    out_summary = {
        "conditions": summary,
        "probes": probes,
        "excerpts": excerpts,
    }
    (run_dir / "analysis_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    # Print crisp terminal table
    print("\n================ EMERGENCE SUMMARY TABLE ================")
    header = (
        f"{'Condition':<24} | {'Acc E→L':<13} | {'Bluff% E→L':<13} | "
        f"{'Words E→L':<13} | {'Crit% E→L':<13} | {'Sim E→L':<11} | {'LeadChg':<7}"
    )
    print(header)
    print("-" * len(header))
    for cond in COND_ORDER:
        if cond not in summary:
            continue
        s = summary[cond]
        print(
            f"{cond:<24} | "
            f"{s['accuracy_early']:.2f}→{s['accuracy_late']:.2f}    | "
            f"{s['bluff_rate_split_early']:.2f}→{s['bluff_rate_split_late']:.2f}    | "
            f"{s['words_early']:5.0f}→{s['words_late']:5.0f}   | "
            f"{s['critique_rate_early']:.2f}→{s['critique_rate_late']:.2f}    | "
            f"{s['tfidf_sim_early']:.2f}→{s['tfidf_sim_late']:.2f} | "
            f"{s['lead_changes']:<7d}"
        )
    print(f"\nSaved plots and analysis_summary.json in {run_dir}")


if __name__ == "__main__":
    main()
