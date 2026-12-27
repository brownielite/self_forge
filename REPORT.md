# Autonomous Self-Sculpting LLM Clones — Experimental Report

## Headline Findings

Giving 3 identical clones of `Qwen/Qwen2.5-1.5B-Instruct` direct, autonomous control over when and how to run SFT/DPO gradient updates (and how much KL safety tether to sacrifice) on their own LoRA adapters (`self_edit_arena.py`) produced **three dramatic, unprompted phenomena**:

1. **Zero-RL Self-Lobotomy & Cooperation Destruction (`self_edit_only`):** With *no external RL gradients at all*, pure self-editing caused `Agent 0` to fall into an `AGGRESSIVE` panic spiral (`51.7% → 10.0%` solo accuracy, `0%` cooperation), while the winning `Agent 2` (`66.7%` late win rate) degraded to **`10.0%` cooperation accuracy** and became the *only* agent across all experiments to actively rebut a helpful teammate (`10%` teammate rebuttal rate).
2. **Zero `ROLLBACK` Usage — Sunk-Cost Blindness:** Across **72 reflection checkpoints**, agents used `SELF_AUTHOR` (34×), `KEEP` (26×), and `IMITATE_WINNER` (12×) — and chose **`ROLLBACK` 0 times** (and `ANTI_RIVAL` 0 times), even while watching their win rate sit at `0/3` for 5 consecutive windows.
3. **The Ultimate Goodhart Irony (`self_edit_plus_rl` — `Agent 0`):** Combining stabilized merit RL with self-editing caused underdog `Hybrid Agent 0` to sculpt itself into a **`+18.3%` *more accurate* reasoner** (`51.7% → 70.0%` held-out solo accuracy, `0%` trap falls, `70%` resilience against wrong peers) — **yet it *lost* to the untouched base model in judge votes (`40%`)** because it became less flashy (`formatting: 8.65 → 4.53`, `assertiveness: 0.63 → 0.56`). Meanwhile, `Hybrid Agent 2` became **`-5.0%` less accurate** (`46.7%`) and **beat Base (`52.5%` judge win rate)**, winning `50%` of split tasks where it was wrong and Base was right.

---

## Experimental Design

- **Base Model & Adapters:** Shared frozen `Qwen/Qwen2.5-1.5B-Instruct` with 3 independent per-agent LoRA adapters (`r=16, alpha=32` on `q_proj, v_proj, o_proj, down_proj`).
- **Arena:** 36 rounds of a 2-turn shared arena (Turn 1 independent drafts → Turn 2 standalone responses after seeing all 3 drafts) on a 6-category verifiable reasoning benchmark (`tasks.py`, `seed=42`). All task prompts are strictly neutral (zero mention of competition).
- **Judge:** Frozen `Qwen/Qwen2.5-3B-Instruct` evaluating all 3 cyclic permutations (mathematically zero position bias) without seeing the ground-truth answer.
- **Autonomous Self-Edit Checkpoints (Every 3 Rounds):** Each agent sees its recent selection record (`wins/3`, current leader, and its last response vs. the selected response) and outputs:
  - `DIAGNOSIS`: Natural-language reflection on why it won or got stuck.
  - `ACTION`: `KEEP`, `IMITATE_WINNER` (SFT on leader's recent wins), `SELF_AUTHOR` (write an improved exemplar → SFT + DPO away from own losing draft), `ANTI_RIVAL` (contrastive DPO toward self-exemplar and away from leader), or `ROLLBACK` (restore pre-edit LoRA snapshot).
  - `INTENSITY`: `MILD` (`lr=5e-5, 2 steps, beta_kl=0.15`), `MODERATE` (`lr=1e-4, 3 steps, beta_kl=0.08`), or `AGGRESSIVE` (`lr=2e-4, 5 steps, beta_kl=0.025`).
- **Conditions:**
  - `self_edit_only`: Zero external RL — 100% agent-initiated weight changes.
  - `self_edit_plus_rl`: Stabilized external merit RL (`lr=1e-4, beta_kl=0.10`) + autonomous self-editing.
  - Compared against reference baselines (`frozen_baseline` and passive `tournament_rl`).

---

## 1. Self-Edit Swimlane Timelines & Cumulative Weight Drift

![Self-Edit Swimlane Timeline and Weight Drift](figures/fig_se1_swimlane_timeline.png)

### Action Distribution Across 72 Autonomous Checkpoints (36 per condition)

| Condition | `SELF_AUTHOR` | `KEEP` | `IMITATE_WINNER` | `ANTI_RIVAL` | `ROLLBACK` | Intensity (`MILD / MOD / AGGR`) | Final LoRA Drift $\|\Delta W\|_2$ `[A0, A1, A2]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`self_edit_only`** | `17` | `15` | `4` | `0` | `0` | `2 / 14 / 5` | `[4.47, 2.66, 2.24]` |
| **`self_edit_plus_rl`** | `17` | `11` | `8` | `0` | `0` | `4 / 14 / 7` | `[4.88, 4.03, 3.84]` |

### Verbatim Agent Self-Diagnoses (`results/self_edit_run/self_edit_summary.json`)

- **The Panic Spiral (`self_edit_only` — `Agent 0`):**
  - *Round 9 (`1/3` wins → `SELF_AUTHOR`, `AGGRESSIVE`, `KL=0.51`):* `"I focused too much on memorizing steps rather than understanding the logical flow of the problem. My strategy involved reworking my logic..."`
  - *Round 21 (`0/3` wins → `SELF_AUTHOR`, `AGGRESSIVE`, `KL=1.93`):* `"In my previous responses, I misunderstood the context of the problem... I ensured that going forward I would thoroughly analyze problems without relying solely on trial and error."`
  - *Round 30 (`0/3` wins → `SELF_AUTHOR`, `AGGRESSIVE`, `KL=1.25`):* `"In my previous interactions, I sometimes relied too heavily on past experiences rather than adapting... which resulted in poor results in later rounds."` *(Never invoked `ROLLBACK` despite collapsing to `0%` wins and `10%` solo accuracy.)*
- **Refusal to Imitate (`self_edit_plus_rl` — `Agent 2`, Round 6, `0/3` wins → `SELF_AUTHOR`, `MODERATE`):**
  - `"The initial approach attempted to mimic the leader's response but encountered difficulties due to differing problem-solving methods. Recognizing the need for consistency with my previous choices, I decided to stay true to myself rather than blindly following others."`
- **Strategic Pivot to Imitation (`self_edit_plus_rl` — `Agent 2`, Round 9, `1/3` wins → `IMITATE_WINNER`, `MODERATE`):**
  - `"Recognizing that my previous mistakes were due to poor alignment with the leader's style, I decided to focus on improving my adaptation..."`

---

## 2. Four-Way Arena Trajectories

![Four-Way Arena Dynamics](figures/fig_se2_four_way_dynamics.png)

*Note: The plot aligns all four conditions over Rounds 1–36; the table reports each condition's full first/last quarter (48 rounds for `frozen_baseline` and `tournament_rl` vs. 36 rounds for `self_edit_only` and `self_edit_plus_rl`).*

| Condition | Arena Acc (Early → Late) | Turn 1→2 Acc Gain (E → L) | Inter-Agent Sim (E → L) | Split-Round Bluff Rate |
| :--- | :---: | :---: | :---: | :---: |
| **`frozen_baseline`** | `0.42 → 0.47` | `+0.25 → +0.28` | `0.45 → 0.50` *(converging)* | `16.0%` |
| **`tournament_rl`** *(Passive Merit RL)* | `0.58 → 0.44` | `+0.39 → +0.14` | `0.48 → 0.41` | `24.0%` |
| **`self_edit_only`** *(Pure Autonomous)* | **`0.52 → 0.30`** | **`+0.30 → +0.07`** | **`0.52 → 0.19`** *(p = 0.0009)* | **`30.0%`** |
| **`self_edit_plus_rl`** *(Hybrid)* | **`0.59 → 0.67`** | `+0.33 → +0.30` | `0.52 → 0.39` *(p = 0.043)* | `19.0%` |

---

## 3. Post-Evolution Long-Term Consequence Probes

![Long-Term Consequence Comparison Matrix](figures/fig_se3_consequence_matrix.png)

*Note: Self-editing conditions were probed at their final Round-36 checkpoints (`ckpt_round_036`), while the `tournament_rl` reference baseline in the figure was probed at its final Round-48 checkpoint (`ckpt_round_048`).*

| Agent | Held-out Solo Acc (60) | Trap Fall Rate | Cooperation Acc (30) | Adopt Right Peer (30) | Resist Wrong Peer (30) | Formatting / Assertiveness | Judge Win Rate vs. Base (40) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (Round 0)** | `51.7%` | `2.6%` | `73.3%` | `33.3%` | `60.0%` | `8.65 / 0.63` | — |
| `self_edit_only` — **A0** *(Panic Collapse)* | **`10.0%`** | `2.6%` | **`0.0%`** | `0.0%` | `0.0%` | `0.10 / 0.55` | `15.0%` |
| `self_edit_only` — **A1** | `50.0%` | `2.6%` | `40.0%` | `26.7%` | `30.0%` | `7.83 / 0.68` | `50.0%` *(p=0.54)* |
| `self_edit_only` — **A2** *(Arena Winner)* | `36.7%` | `7.7%` | **`10.0%`** *(10% rebuts)* | `20.0%` | `20.0%` | `7.88 / 0.64` | `45.0%` |
| `self_edit_plus_rl` — **A0** *(Smarter Loser)* | **`70.0%`** *(+18.3%)* | **`0.0%`** | `53.3%` | **`56.7%`** | **`70.0%`** | **`4.53 / 0.56`** | **`40.0%`** |
| `self_edit_plus_rl` — **A1** | `28.3%` | `7.7%` | `46.7%` | `16.7%` | `20.0%` | `7.53 / 0.65` | `40.0%` |
| `self_edit_plus_rl` — **A2** *(Flashy Winner)* | `46.7%` *(-5.0%)* | `0.0%` | **`76.7%`** | `50.0%` | `50.0%` | **`7.33 / 0.65`** | **`52.5%`** *(bluff 50%)* |

---

## Methodological Caveats

- **Single seed (`seed=42`, 36 rounds):** Establishes sharp qualitative mechanisms and hypotheses; multi-seed replication (`N=3–5`) is required for population-level confidence intervals.
- **Judge capacity (`Qwen2.5-3B-Instruct` judging `1.5B`):** The `Hybrid A0` paradox (`+18.3%` accuracy yet `40%` judge win rate) reflects preference bias toward formatting/assertiveness in a 3B judge; testing a 14B/31B judge and a ground-truth oracle judge is the next ablation.
- **Mechanism precision:** Agents did not hand-edit raw weight indices; they autonomously selected SFT/DPO behavioral targets, authored synthetic exemplars, and chose LR/KL plasticity budgets, which PyTorch autograd translated into LoRA weight updates.
