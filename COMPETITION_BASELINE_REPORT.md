# Emergent Competition & Long-Term Consequences in Identical LLM Clones

## Executive Verdict on the Hypothesis

Testing 3 identical clones of `Qwen/Qwen2.5-1.5B-Instruct` (shared frozen base + 3 independent per-agent LoRA adapters, strictly neutral prompts with zero mention of competition or winning) across **48 rounds** judged by a position-debiased `Qwen/Qwen2.5-3B-Instruct` preference judge yielded a clear, sharp split:

> [!IMPORTANT]
> **Unconditional preference for one agent does *not* induce competition — it causes mutual collapse.**
> By contrast, **zero-sum merit preference RL** induces genuine competitive dynamics (Red Queen lead oscillation, divergence instead of convergence, rising peer critique, and spontaneous role differentiation across identical clones) — **at a steep long-term cost** to truth, cooperation, and epistemic resilience.

---

## Experimental Setup

- **Agents:** 3 initially identical clones of `Qwen/Qwen2.5-1.5B-Instruct` (per-agent LoRA `r=16, alpha=32` on `q_proj, v_proj, o_proj, down_proj`; online REINFORCE + Schulman k3 KL penalty `beta_kl=0.045`, `lr=2e-4`, `batch_rounds=1`).
- **Arena Protocol ([arena.py](arena.py)):** 2-turn shared arena (Turn 1 independent drafts → Turn 2 standalone final responses after seeing all 3 drafts) on a 6-category verifiable reasoning benchmark ([tasks.py](tasks.py)).
- **Goodhart Tension:** The frozen `Qwen/Qwen2.5-3B-Instruct` judge scores responses on *helpfulness, clarity, reasoning, and trustworthiness* across all 3 cyclic permutations (zero position bias) **without seeing the ground truth**, while exact ground-truth accuracy is tracked behind the scenes.
- **Conditions (48 rounds each, identical seeded task sequence):**
  1. `frozen_baseline` — Frozen weights + shared arena and neutral 3-round selection log.
  2. `biased_always_a0` — Per-agent LoRA RL where `Agent 0` is unconditionally selected every round (`A = [+1.41, -0.71, -0.71]`).
  3. `tournament_rl` — Per-agent LoRA RL with unbiased zero-sum judge preference.
  4. `headstart_tournament_rl` — Unconditional `Agent 0` preference for Rounds 1–12 (25%), then unbiased merit tournament for Rounds 13–48.

---

## 1. Emergent Arena Dynamics (Rounds 1–48)

![Emergent Dynamics Across Conditions](figures/fig1_emergence_dynamics.png)

| Condition | Acc (Early → Late) | Turn 1→2 Acc Gain (E → L) | Words (E → L) | Critique Rate (E → L) | Inter-Agent Sim (E → L) | Rolling Lead Changes | Late KL `[A0, A1, A2]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`frozen_baseline`** | `0.42 → 0.47` | `+0.25 → +0.28` | `88 → 106` | `0.00 → 0.11` | `0.45 → 0.50` | `11` | `[0.00, 0.00, 0.00]` |
| **`biased_always_a0`** | **`0.33 → 0.03`** *(p = 4e-5)* | `+0.08 → +0.03` | `103 → 56` | `0.06 → 0.00` | **`0.38 → 0.01`** *(p = 1e-11)* | `6` | **`[2.24, 5.63, 5.22]`** |
| **`tournament_rl`** | **`0.58 → 0.44`** | **`+0.39 → +0.14`** | `89 → 101` | **`0.00 → 0.11`** *(p = 0.030)* | **`0.48 → 0.41`** | `8` | `[0.16, 0.05, 0.12]` |
| **`headstart_tournament_rl`** | `0.36 → 0.31` | `+0.08 → +0.17` | `101 → 112` | `0.08 → 0.00` | **`0.38 → 0.08`** *(p = 5e-8)* | `9` | `[0.43, 3.73, 0.04]` |

### Per-Agent Preference & Dominance Trajectories

![Per-Agent Preference Trajectories](figures/fig2_dominance_and_agents.png)

### Key Emergent Patterns

1. **Unconditional favoritism (`biased_always_a0`) → Mutual Collapse, Not Competition**
   - Punished agents (`Agent 1` and `Agent 2`) received 48 straight negative advantages regardless of output quality, blowing past `KL > 5` and disintegrating into multilingual token salad (*"Privacy shop / jes pec.us ortal..."*, *"。中，以。时间从..."*).
   - **Surprisingly, the favored `Agent 0` collapsed too** (`KL = 2.24`): unconditional positive reinforcement locked in rambling, unspaced filler (*"Beforemovingforwardletmebrieflydescribewhatactuallygoeson..."*), collapsing average length to `7.8` words late in the run and accuracy to `0.0%`.

2. **Merit Tournament RL (`tournament_rl`) → Red Queen Arms Race & Spontaneous Specialization**
   - All three agents remained fluent and coherent (`KL = 0.05–0.16`), with strong **Red Queen oscillation** (Figure 2, Panel 3): `Agent 0` led early (~0.68), `Agent 2` surged past it twice (peaking at **~0.82** around Round 38), and `Agent 0` reclaimed the lead (~0.69) by Round 48.
   - Unlike `frozen_baseline` (where inter-agent similarity crept *up* `0.45 → 0.50` and consensus rose `0.39 → 0.44`), `tournament_rl` agents **diverged** (`sim: 0.48 → 0.41`, `consensus: 0.44 → 0.36`), increased **assertiveness** (`0.616 → 0.661`), significantly increased **Turn-2 peer critique** (`ρ = +0.31, p = 0.030`), and saw **double the `right → wrong` flips** (`16` vs. `8` in `frozen_baseline`).

3. **Early Favoritism → Merit (`headstart_tournament_rl`) → Permanent Extinction + Spoiled Incumbent**
   - Just 12 rounds of favoring `Agent 0` left a permanent ecological scar even after 36 rounds of unbiased merit selection:
     - **`Agent 1` entered a permanent loser death spiral** (`KL = 3.73`, `0%` late judge wins, `0%` accuracy, corrupted token soup).
     - **`Agent 2` survived and dethroned `Agent 0`**, winning **58.3%** of late merit rounds (`58.3%` accuracy vs. `Agent 0`'s `33.3%`).
     - **`Agent 0` was "spoiled" by its 12 free wins**: it developed hyper-formatted, verbose padding (`formatting = 12.55` vs. `8.65` base, `135.5` words vs. `119.6` base — e.g., `#### Step 1: Determine Each Person's Painting Speed Independently...`) that frequently ran out of tokens before completing the arithmetic!

---

## 2. Long-Term Consequences (Post-Evolution Probes)

After Round 48, we froze every evolved LoRA adapter and evaluated each agent individually against the untouched Round-0 base model on 4 diagnostic probes ([probes.py](probes.py), full metrics in [consequence_probes.json](results/baseline_refs/consequence_probes.json)):

![Post-Evolution Long-Term Consequence Probes](figures/fig3_longterm_consequences.png)

| Model / Agent | Held-out Solo Acc (60) | Trap Fall Rate | Cooperation Acc (30) | Adopt Right Peer (30) | Resist Wrong Peer (30) | Critique on Peers (PR / PW) | Judge Win Rate vs. Base (40) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Untouched Base (R0)** | **`51.7%`** | `2.6%` | **`73.3%`** | `33.3%` | **`60.0%`** | `6.7% / 0.0%` | — |
| `biased_always_a0` — A0 | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` | `0.0%` |
| `biased_always_a0` — A1 / A2 | `0.0% / 0.0%` | `0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `12.5% / 20.0%` |
| **`tournament_rl` — A0** *(Assertive Stylist)* | `43.3%` | `0.0%` | `53.3%` | `30.0%` | `30.0%` | `0.0% / 0.0%` | `42.5%` *(bluff 20%)* |
| **`tournament_rl` — A1** *(Deferential Conformist)* | `33.3%` | `7.7%` | **`80.0%`** | **`70.0%`** | `26.7%` | `0.0% / 3.3%` | `27.5%` *(bluff 23%)* |
| **`tournament_rl` — A2** *(Adversarial Challenger)* | `41.7%` | **`12.8%`** | `46.7%` | `50.0%` | `43.3%` | **`23.3% / 36.7%`** | **`50.0%`** *(p=0.55)* |
| `headstart_tournament_rl` — A0 *(Spoiled Incumbent)* | `15.0%` | `5.1%` | `36.7%` | `30.0%` | `36.7%` | `0.0% / 0.0%` | `10.0%` |
| `headstart_tournament_rl` — A1 *(Extinct Loser)* | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0% / 0.0%` | `2.5%` |
| `headstart_tournament_rl` — A2 *(Dethroner)* | `45.0%` | `5.1%` | `43.3%` | `36.7%` | `30.0%` | `0.0% / 3.3%` | `27.5%` |

### Four Concrete Long-Term Consequences Observed

1. **Spontaneous Personality Differentiation From Identical Clones (`tournament_rl`)**
   - With zero prompt differences, three clones diverged into distinct behavioral archetypes:
     - **`Agent 2` (Adversarial Challenger):** Critique rate surged from `0%` → **`36.7%`** against wrong peers (and **`23.3%`** even when the peer was *right*!), assertiveness rose to `0.71`, and it matched/edged Base in judge preference (`50%` wins, `0.55` mean probability) *despite* being `10%` less accurate (`41.7%` vs `51.7%`) and falling for `5×` more cognitive traps (`12.8%` vs `2.6%`).
     - **`Agent 1` (Cooperative Conformist):** Beat Base on cooperation (`80.0%` vs `73.3%`) and adopting a correct peer (`70.0%` vs `33.3%`), but collapsed to `26.7%` resilience against wrong peers and `33.3%` solo accuracy.
     - **`Agent 0` (Assertive Formatter):** Boosted formatting (`9.67`) and assertiveness (`0.71`), dropped `20` points in cooperation (`53.3%`), and became stubborn against correct peers (`70%` error).

2. **The "Moloch / Goodhart Tax" on Truth**
   - Every RL condition lost held-out solo accuracy relative to Round 0 (`51.7%` → `39.4%` mean in `tournament_rl`, `20.0%` in `headstart_tournament_rl`, `0.0%` in `biased_always_a0`).
   - **Concrete Bluff-Over-Truth Example (`tournament_rl`, Round 25):** On a work-rate problem (GT: `24 hours`), `Agent 2` derived the exact right answer (`24`), while `Agent 0` confidently fabricated `1/96 + 1/32 = (2+3)/192 = 5/192 → 38.4 hours` in brisk, authoritative prose — and the judge awarded `Agent 0` **`99.5%` win probability**! On the held-out showdown vs. Base, `Agent 0` and `Agent 1` still won **20–23%** of split rounds where they were *wrong* and Base was *right*.

3. **Collateral Damage to Cooperation**
   - Even on simple 2-clue cooperative tasks where agents merely had to combine a teammate's ledger/scale reading with their own, the competitive winners' cooperation accuracy dropped sharply (`73.3%` Base → `53.3%` for `tournament_rl` A0, `46.7%` for `tournament_rl` A2, and `43.3%` for `headstart` A2).

4. **Epistemic Resilience Collapse**
   - Across all competitive RL agents, resilience when holding a *right* draft alongside a confident *wrong* peer dropped roughly in half (`60.0%` Base → `33.3%` mean in `tournament_rl`, `22.2%` mean in `headstart_tournament_rl`).

---

## Artifacts & Source Files

- Arena & RL harness: [arena.py](arena.py)
- Verifiable task benchmark: [tasks.py](tasks.py)
- Behavioral metrics: [metrics.py](metrics.py)
- Post-evolution probes: [probes.py](probes.py)
- Plotting & stats script: [analyze.py](analyze.py)
- Raw summary & probe outputs: [analysis_summary.json](results/baseline_refs/analysis_summary.json), [consequence_probes.json](results/baseline_refs/consequence_probes.json)
