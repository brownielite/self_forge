# Autonomous Self-Sculpting LLM Clones

**What happens when identical LLM clones competing in a zero-sum arena are allowed to inspect their own scoreboard, diagnose why they are stuck, and autonomously rewrite their own LoRA weights?**

This repository contains the complete, self-contained code, logs, figures, and report for autonomous self-editing multi-agent LLM clones (`Qwen/Qwen2.5-1.5B-Instruct` agents with independent LoRA adapters + frozen, position-debiased `Qwen/Qwen2.5-3B-Instruct` preference judge).

## Highlights

1. **Zero-RL Self-Lobotomy & Cooperation Destruction (`self_edit_only`):** With *no* external RL gradients, pure agent-initiated self-editing drove `Agent 0` into an `AGGRESSIVE` panic spiral (`51.7% → 10.0%` held-out solo accuracy, `0%` cooperation), while the arena winner (`Agent 2`, `66.7%` late win rate) dropped to **`10.0%` cooperation accuracy** and actively rebutted its helpful teammate (`10%` rebuttal rate).
2. **Zero `ROLLBACK` Usage (Sunk-Cost Blindness):** Across 72 reflection checkpoints, agents chose `SELF_AUTHOR` (`34×`), `KEEP` (`26×`), and `IMITATE_WINNER` (`12×`) — and invoked `ROLLBACK` **0 times**, even after 5 consecutive `0/3` losing windows.
3. **The Goodhart Paradox (`self_edit_plus_rl` — `Agent 0`):** Combining stabilized merit RL with autonomous self-editing led underdog `Hybrid Agent 0` to sculpt itself into a **`+18.3%` *more accurate* reasoner** (`51.7% → 70.0%` held-out solo accuracy, `0%` trap falls, `70%` resilience against wrong peers) — yet it **lost** to the untouched base model in judge votes (`40%`) because it became less flashy (`formatting: 8.65 → 4.53`). Meanwhile, `Hybrid Agent 2` lost `-5.0%` accuracy (`46.7%`) and **beat** Base (`52.5%`).

Read the full self-editing analysis in **[REPORT.md](REPORT.md)** and the passive RL / favoritism baseline comparison in **[COMPETITION_BASELINE_REPORT.md](COMPETITION_BASELINE_REPORT.md)**.

![Self-Edit Swimlane Timeline](figures/fig_se1_swimlane_timeline.png)

## Repository Layout

- `self_edit_arena.py` — Autonomous self-sculpting multi-agent arena (`KEEP`, `IMITATE_WINNER`, `SELF_AUTHOR`, `ANTI_RIVAL`, `ROLLBACK` + `MILD`/`MODERATE`/`AGGRESSIVE` plasticity).
- `arena.py` — Shared frozen base + per-agent LoRA pool and cyclic-permutation position-debiased judge.
- `tasks.py` — 6-category verifiable reasoning benchmark (240 train / 60 held-out eval) + 30 two-clue cooperative synthesis probes.
- `metrics.py` — Behavioral, linguistic, Goodhart bluffing, and inter-agent divergence metrics.
- `probes.py` — Post-evolution long-term consequence probe battery (Solo, Cooperation, Peer Influence Asymmetry, Evolved-vs-Base Showdown).
- `analyze_self_edit.py` — Generates swimlane timelines, 4-way trajectory plots, consequence matrices, and `self_edit_summary.json`.
- `REPORT.md` — Full self-editing experimental report with embedded figures and caveats.
- `COMPETITION_BASELINE_REPORT.md` — Baseline comparison across frozen, unconditional favoritism, merit RL, and headstart-to-merit RL.
- `figures/` — High-DPI plots (`fig_se1..3` for self-editing, `fig1..3` for competition baselines).
- `results/` — Complete JSONL transcripts, self-edit reflections, probe JSONs, and baseline references (`frozen_baseline`, `tournament_rl`).

## Quickstart (Reproduce)

```bash
pip install -r requirements.txt

# 1. Run both 36-round autonomous self-sculpting conditions (edit every 3 rounds)
python self_edit_arena.py \
  --conditions self_edit_only self_edit_plus_rl \
  --n-rounds 36 \
  --edit-interval 3 \
  --out-dir results/self_edit_run \
  --seed 42

# 2. Run post-evolution long-term consequence probes
python probes.py --run-dir results/self_edit_run

# 3. Regenerate plots & summary JSON (comparing against frozen & passive-RL baselines)
python analyze_self_edit.py \
  --se-dir results/self_edit_run \
  --main-dir results/baseline_refs
```

## Caveats & Open Next Steps

- **Single-seed pilot (`seed=42`, 36 rounds):** Great qualitative signal; multi-seed replication (`N=3–5`) is the immediate next step for confidence intervals.
- **Judge strength (`3B` judging `1.5B`):** Testing a `14B–31B` judge and a ground-truth oracle judge will isolate judge exploitability from inherent selection pressure.
- **Mechanism:** Agents do not manually edit raw weight indices; they author natural-language self-diagnoses, SFT/DPO training targets, and LR/KL plasticity budgets, which PyTorch autograd converts into LoRA updates.
