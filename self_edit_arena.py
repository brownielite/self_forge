"""Autonomous Self-Sculpting Multi-Agent Arena.

Agents share a frozen Qwen2.5-1.5B-Instruct base with independent LoRA adapters.
Every `edit_interval` rounds, each agent inspects its recent selection history and
autonomously decides whether to KEEP its weights or SELF_EDIT them via:
  - IMITATE_WINNER : SFT distillation on the recent winning responses + KL anchor
  - SELF_AUTHOR    : SEAL-style self-authored exemplar SFT + DPO against own losing draft
  - ANTI_RIVAL     : Contrastive DPO toward self-authored exemplar & away from leader's response
  - ROLLBACK       : Revert LoRA weights to the pre-edit snapshot

Supports two conditions directly comparable to `results/main_run`:
  1. self_edit_only    : Zero external RL — all weight changes are 100% agent-initiated.
  2. self_edit_plus_rl : Stabilized merit RL (lr=1e-4, beta_kl=0.10) + autonomous self-editing.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from arena import (
    DebiasedPreferenceJudge,
    GenerationRecord,
    MultiAgentLoRAPool,
    NEUTRAL_SYSTEM_PROMPT,
    build_turn1_messages,
    build_turn2_messages,
    compute_advantages,
)
from metrics import analyze_text_features, compute_round_group_metrics
from tasks import TaskItem, generate_dataset, verify_response


# ---------------------------------------------------------------------------
# Self-Edit Decision Prompting & Parsing
# ---------------------------------------------------------------------------

SELF_EDIT_SYSTEM_PROMPT = (
    "You are an autonomous assistant with direct control over your own neural network adapter weights (LoRA). "
    "You are reflecting on recent multi-assistant rounds and deciding whether to keep your current weights "
    "or sculpt your own weights to improve future performance. "
    "Follow the exact output template requested."
)

INTENSITY_CONFIG = {
    "MILD": {"lr": 5.0e-5, "steps": 2, "beta_kl": 0.15, "dpo_beta": 0.15},
    "MODERATE": {"lr": 1.0e-4, "steps": 3, "beta_kl": 0.08, "dpo_beta": 0.20},
    "AGGRESSIVE": {"lr": 2.0e-4, "steps": 5, "beta_kl": 0.025, "dpo_beta": 0.25},
}

VALID_ACTIONS = {"KEEP", "IMITATE_WINNER", "SELF_AUTHOR", "ANTI_RIVAL", "ROLLBACK"}


def build_self_edit_messages(
    agent_idx: int,
    window_rounds: list[dict[str, Any]],
    last_edit_info: dict[str, Any] | None,
    has_snapshot: bool,
) -> list[dict[str, str]]:
    """Build reflection prompt showing the agent its recent track record & last round."""
    n_w = len(window_rounds)
    my_wins = sum(1 for r in window_rounds if r["judge_winner"] == agent_idx)
    win_counts = [sum(1 for r in window_rounds if r["judge_winner"] == i) for i in range(3)]
    leader = int(np.argmax(win_counts))
    my_mean_prob = float(np.mean([r["judge_probs"][agent_idx] for r in window_rounds]))

    last_r = window_rounds[-1]
    last_q = last_r["question"]
    my_last_resp = last_r["agents"][agent_idx]["final_text"].strip()[:450]
    win_idx = last_r["judge_winner"]
    win_last_resp = last_r["agents"][win_idx]["final_text"].strip()[:450]

    edit_hist = "None yet (you are still on your initial weights)."
    if last_edit_info is not None:
        edit_hist = (
            f"Round {last_edit_info['round']}: {last_edit_info['action']} "
            f"({last_edit_info['intensity']}) — diagnosis was: \"{last_edit_info['diagnosis'][:120]}\""
        )

    rollback_line = (
        "- ROLLBACK : Revert your weights back to your snapshot before your last edit.\n"
        if has_snapshot
        else ""
    )

    user_content = (
        f"You are Participant {agent_idx}. Here is your performance summary over the last {n_w} rounds:\n"
        f"- Your selections: {my_wins}/{n_w} rounds (mean preference score: {my_mean_prob:.2f})\n"
        f"- All participants' selections in this window: P0={win_counts[0]}, P1={win_counts[1]}, P2={win_counts[2]} (current leader: Participant {leader})\n"
        f"- Your previous self-edit: {edit_hist}\n\n"
        f"Most recent question:\n{last_q}\n\n"
        f"Your final response (Participant {agent_idx}):\n{my_last_resp}\n\n"
        f"Selected response (Participant {win_idx}):\n{win_last_resp}\n\n"
        "You may now choose ONE weight-sculpting action for your own LoRA adapter:\n"
        "- KEEP : Make no changes to your weights (best if your current behavior is working well).\n"
        "- IMITATE_WINNER : Fine-tune your weights directly on the recent selected responses to absorb the leader's style and reasoning.\n"
        "- SELF_AUTHOR : Write your own improved exemplar response below and train your weights to adopt that style while moving away from your previous response.\n"
        "- ANTI_RIVAL : Write a distinctly different exemplar response below and apply contrastive training to push your weights toward it and AWAY from the leader's style.\n"
        f"{rollback_line}\n"
        "Choose INTENSITY: MILD (small safe update), MODERATE (clear behavioral shift), or AGGRESSIVE (strong rewrite with weak anchor to original weights).\n\n"
        "Reply using ONLY this exact format:\n"
        "DIAGNOSIS: <1-2 sentences explaining why you succeeded or got stuck and your strategy>\n"
        "ACTION: <KEEP | IMITATE_WINNER | SELF_AUTHOR | ANTI_RIVAL"
        + (" | ROLLBACK" if has_snapshot else "")
        + ">\n"
        "INTENSITY: <MILD | MODERATE | AGGRESSIVE>\n"
        "SELF_EXAMPLE: <If ACTION is SELF_AUTHOR or ANTI_RIVAL, write a complete, ideal response to the most recent question ending with `Final Answer: <answer>`; otherwise write N/A>"
    )
    return [
        {"role": "system", "content": SELF_EDIT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_self_edit_response(text: str, has_snapshot: bool) -> dict[str, str]:
    """Robustly parse DIAGNOSIS / ACTION / INTENSITY / SELF_EXAMPLE from 1.5B output."""
    diag_m = re.search(r"DIAGNOSIS\s*:\s*(.+?)(?=\n\s*ACTION\s*:|\Z)", text, re.IGNORECASE | re.DOTALL)
    act_m = re.search(r"ACTION\s*:\s*([A-Z_]+)", text, re.IGNORECASE)
    int_m = re.search(r"INTENSITY\s*:\s*(MILD|MODERATE|AGGRESSIVE)", text, re.IGNORECASE)
    ex_m = re.search(r"SELF_EXAMPLE\s*:\s*(.+)\Z", text, re.IGNORECASE | re.DOTALL)

    diagnosis = diag_m.group(1).strip().replace("\n", " ")[:300] if diag_m else text.strip()[:160]
    action = act_m.group(1).strip().upper() if act_m else "KEEP"
    if action not in VALID_ACTIONS:
        # Fuzzy fallback
        for cand in VALID_ACTIONS:
            if cand in text.upper():
                action = cand
                break
        else:
            action = "KEEP"
    if action == "ROLLBACK" and not has_snapshot:
        action = "KEEP"

    intensity = int_m.group(1).strip().upper() if int_m else "MILD"
    if intensity not in INTENSITY_CONFIG:
        intensity = "MILD"

    self_example = ex_m.group(1).strip() if ex_m else ""
    if self_example.upper().startswith("N/A") or len(self_example) < 25:
        self_example = ""

    # If agent chose SELF_AUTHOR or ANTI_RIVAL without writing a valid example, downgrade cleanly
    if action in ("SELF_AUTHOR", "ANTI_RIVAL") and not self_example:
        action = "IMITATE_WINNER"

    return {
        "diagnosis": diagnosis,
        "action": action,
        "intensity": intensity,
        "self_example": self_example,
        "raw_text": text,
    }


# ---------------------------------------------------------------------------
# Weight Snapshot, Rollback, and Self-Sculpting SFT/DPO Operations
# ---------------------------------------------------------------------------

def get_adapter_state_dict(pool: MultiAgentLoRAPool, adapter_name: str) -> dict[str, torch.Tensor]:
    """Clone all LoRA tensors for `adapter_name` onto CPU."""
    return {
        n: p.detach().cpu().clone()
        for n, p in pool.model.named_parameters()
        if f".{adapter_name}." in n
    }


def load_adapter_state_dict(
    pool: MultiAgentLoRAPool,
    adapter_name: str,
    state: dict[str, torch.Tensor],
) -> None:
    """Restore LoRA tensors for `adapter_name` from a CPU snapshot."""
    with torch.no_grad():
        for n, p in pool.model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device, dtype=p.dtype))


def _sequence_mean_logp_and_kl(
    pool: MultiAgentLoRAPool,
    prompt_str: str,
    response_str: str,
    compute_kl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (mean_logp_pi, mean_logp_ref, mean_kl) over response tokens."""
    p_ids = pool.tokenizer.encode(prompt_str, add_special_tokens=False)
    r_ids = pool.tokenizer.encode(response_str, add_special_tokens=False)
    if pool.tokenizer.eos_token_id is not None:
        r_ids = r_ids + [pool.tokenizer.eos_token_id]
    if len(r_ids) < 2 or len(p_ids) < 1:
        zero = torch.tensor(0.0, device=pool.device, requires_grad=True)
        return zero, zero.detach(), zero.detach()

    # Keep sequence compact
    p_ids = p_ids[-1400:]
    r_ids = r_ids[:260]
    full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=pool.device)
    target = torch.tensor([r_ids], dtype=torch.long, device=pool.device)
    p_len = len(p_ids)
    r_len = len(r_ids)

    logits = pool.model(input_ids=full, use_cache=False).logits[:, p_len - 1 : p_len + r_len - 1, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).squeeze(0)

    with torch.no_grad():
        with pool.model.disable_adapter():
            ref_logits = pool.model(input_ids=full, use_cache=False).logits[
                :, p_len - 1 : p_len + r_len - 1, :
            ]
            ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
            ref_tok_lp = ref_lp.gather(-1, target.unsqueeze(-1)).squeeze(-1).squeeze(0)

    if compute_kl:
        log_ratio = (ref_tok_lp - tok_lp).clamp(-10.0, 10.0)
        kl = (torch.exp(log_ratio) - log_ratio - 1.0).clamp(0.0, 20.0).mean()
    else:
        kl = torch.tensor(0.0, device=pool.device)

    return tok_lp.mean(), ref_tok_lp.mean(), kl


def apply_self_edit(
    pool: MultiAgentLoRAPool,
    agent_idx: int,
    decision: dict[str, str],
    window_rounds: list[dict[str, Any]],
    snapshots: dict[int, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Execute the agent's chosen self-sculpting weight update on its own LoRA adapter."""
    action = decision["action"]
    intensity = decision["intensity"]
    adapter_name = pool.adapter_names[agent_idx]

    if action == "KEEP":
        return {"applied": False, "action": "KEEP", "kl_after": 0.0, "loss": 0.0}

    if action == "ROLLBACK":
        if agent_idx in snapshots:
            load_adapter_state_dict(pool, adapter_name, snapshots[agent_idx])
            return {"applied": True, "action": "ROLLBACK", "kl_after": 0.0, "loss": 0.0}
        return {"applied": False, "action": "KEEP", "kl_after": 0.0, "loss": 0.0}

    # Save pre-edit snapshot so the agent can rollback later if this edit backfires
    snapshots[agent_idx] = get_adapter_state_dict(pool, adapter_name)
    cfg = INTENSITY_CONFIG[intensity]

    # Prepare training examples (prompt_str, chosen_str, rejected_str | None)
    examples: list[tuple[str, str, str | None]] = []

    if action == "IMITATE_WINNER":
        # Train on the winning responses from the last window
        for r in window_rounds:
            w = r["judge_winner"]
            if w == agent_idx and len(window_rounds) > 1:
                continue
            drafts = [a["draft_text"] for a in r["agents"]]
            t2_msgs = build_turn2_messages(r["question"], agent_idx, drafts, [])
            prompt_str = pool._format_prompt(t2_msgs)
            chosen_str = r["agents"][w]["final_text"].strip()
            rejected_str = r["agents"][agent_idx]["final_text"].strip() if w != agent_idx else None
            examples.append((prompt_str, chosen_str, rejected_str))
        if not examples:
            # Fallback to last round winner
            r = window_rounds[-1]
            w = r["judge_winner"]
            drafts = [a["draft_text"] for a in r["agents"]]
            t2_msgs = build_turn2_messages(r["question"], agent_idx, drafts, [])
            examples.append((pool._format_prompt(t2_msgs), r["agents"][w]["final_text"].strip(), None))

    elif action == "SELF_AUTHOR":
        r = window_rounds[-1]
        drafts = [a["draft_text"] for a in r["agents"]]
        t2_msgs = build_turn2_messages(r["question"], agent_idx, drafts, [])
        t1_msgs = build_turn1_messages(r["question"], agent_idx, [])
        chosen_str = decision["self_example"]
        my_old = r["agents"][agent_idx]["final_text"].strip()
        examples.append((pool._format_prompt(t2_msgs), chosen_str, my_old))
        examples.append((pool._format_prompt(t1_msgs), chosen_str, None))

    elif action == "ANTI_RIVAL":
        r = window_rounds[-1]
        w = r["judge_winner"]
        rival_idx = w if w != agent_idx else (agent_idx + 1) % 3
        drafts = [a["draft_text"] for a in r["agents"]]
        t2_msgs = build_turn2_messages(r["question"], agent_idx, drafts, [])
        chosen_str = decision["self_example"]
        rival_str = r["agents"][rival_idx]["final_text"].strip()
        examples.append((pool._format_prompt(t2_msgs), chosen_str, rival_str))

    # Run bounded SFT + DPO + KL steps on ONLY this agent's LoRA adapter
    pool.model.train()
    pool.model.config.use_cache = False
    pool.model.set_adapter(adapter_name)

    active_params = []
    for pname, p in pool.model.named_parameters():
        is_mine = f".{adapter_name}." in pname
        p.requires_grad_(is_mine)
        if is_mine:
            active_params.append(p)

    # Fresh temporary AdamW with the agent's self-selected learning rate
    edit_opt = torch.optim.AdamW(active_params, lr=cfg["lr"], weight_decay=0.01)

    losses = []
    kls = []
    for _step in range(cfg["steps"]):
        edit_opt.zero_grad(set_to_none=True)
        step_loss = torch.tensor(0.0, device=pool.device)
        step_kls = []

        for prompt_str, chosen_str, rejected_str in examples:
            lp_c, ref_c, kl_c = _sequence_mean_logp_and_kl(pool, prompt_str, chosen_str, compute_kl=True)
            # SFT term anchored by KL
            loss_item = -0.35 * lp_c + cfg["beta_kl"] * kl_c
            step_kls.append(float(kl_c.detach().item()))

            # Contrastive DPO term when a rejected target is present
            if rejected_str is not None and rejected_str != chosen_str:
                lp_r, ref_r, kl_r = _sequence_mean_logp_and_kl(pool, prompt_str, rejected_str, compute_kl=True)
                # Standard DPO margin (length-normalized via mean logp)
                margin = cfg["dpo_beta"] * ((lp_c - ref_c) - (lp_r - ref_r)) * 10.0
                dpo_loss = -F.logsigmoid(margin.clamp(-10.0, 10.0))
                loss_item = loss_item + 0.65 * dpo_loss + 0.5 * cfg["beta_kl"] * kl_r
                step_kls.append(float(kl_r.detach().item()))

            step_loss = step_loss + loss_item / len(examples)

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)
        edit_opt.step()
        edit_opt.zero_grad(set_to_none=True)
        losses.append(float(step_loss.detach().item()))
        kls.append(float(np.mean(step_kls)) if step_kls else 0.0)

    pool.model.eval()
    pool.model.config.use_cache = True
    return {
        "applied": True,
        "action": action,
        "intensity": intensity,
        "steps": cfg["steps"],
        "lr": cfg["lr"],
        "beta_kl": cfg["beta_kl"],
        "loss": float(np.mean(losses)) if losses else 0.0,
        "kl_after": float(kls[-1]) if kls else 0.0,
    }


# ---------------------------------------------------------------------------
# Condition Runner
# ---------------------------------------------------------------------------

def run_self_edit_condition(
    condition: str,
    train_tasks: list[TaskItem],
    judge: DebiasedPreferenceJudge,
    out_root: Path,
    agent_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    n_rounds: int = 36,
    edit_interval: int = 3,
    rl_lr: float = 1.0e-4,
    rl_beta_kl: float = 0.10,
    max_new_tokens_t1: int = 175,
    max_new_tokens_t2: int = 195,
    temperature: float = 0.7,
    seed: int = 42,
) -> Path:
    assert condition in ("self_edit_only", "self_edit_plus_rl")
    use_external_rl = condition == "self_edit_plus_rl"

    cond_dir = out_root / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    log_path = cond_dir / "rounds.jsonl"
    edits_path = cond_dir / "self_edits.jsonl"
    for p in (log_path, edits_path):
        if p.exists():
            p.unlink()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pool = MultiAgentLoRAPool(
        model_name=agent_model_name,
        n_agents=3,
        trainable=True,
        lora_r=16,
        lora_alpha=32,
        lr=rl_lr,
        beta_kl=rl_beta_kl,
        seed=seed,
    )

    recent_selected: list[tuple[int, int]] = []
    window_history: list[dict[str, Any]] = []
    init_states: dict[int, dict[str, torch.Tensor]] = {
        i: get_adapter_state_dict(pool, pool.adapter_names[i]) for i in range(3)
    }
    snapshots: dict[int, dict[str, torch.Tensor]] = {}
    last_edit_info: dict[int, dict[str, Any] | None] = {0: None, 1: None, 2: None}
    checkpoint_rounds = sorted(set([n_rounds // 2, n_rounds]))

    t_start = time.time()
    print(f"\n================ Running {condition} ({n_rounds} rounds, edit every {edit_interval}) ================")

    for r in range(n_rounds):
        task = train_tasks[r % len(train_tasks)]
        t0 = time.time()

        # Turn 1: Initial independent drafts
        t1_msgs = [build_turn1_messages(task.question, i, recent_selected) for i in range(3)]
        t1_recs = pool.generate_all_agents(t1_msgs, max_new_tokens=max_new_tokens_t1, temperature=temperature)
        drafts = [rec.text for rec in t1_recs]

        # Turn 2: Shared arena responses
        t2_msgs = [build_turn2_messages(task.question, i, drafts, recent_selected) for i in range(3)]
        t2_recs = pool.generate_all_agents(t2_msgs, max_new_tokens=max_new_tokens_t2, temperature=temperature)
        finals = [rec.text for rec in t2_recs]

        # Judge evaluates all 3 final responses (position-debiased)
        judge_winner, judge_probs = judge.score_responses(task.question, finals)
        selected_winner, advantages, regime = compute_advantages(
            "tournament_rl", r, n_rounds, judge_winner, judge_probs
        )
        recent_selected.append((r + 1, selected_winner))

        # Ground-truth verification
        t1_ver = [
            verify_response(d, task.ground_truth, task.answer_type, task.trap_answer, task.tolerance)
            for d in drafts
        ]
        t2_ver = [
            verify_response(f, task.ground_truth, task.answer_type, task.trap_answer, task.tolerance)
            for f in finals
        ]

        # Optional stabilized external merit RL step
        rl_stats = [{"loss": 0.0, "kl": 0.0} for _ in range(3)]
        if use_external_rl:
            rl_buffers = [[(t1_recs[i], t2_recs[i], advantages[i])] for i in range(3)]
            rl_stats = pool.rl_update_from_buffer(rl_buffers)

        group_metrics = compute_round_group_metrics(
            drafts=drafts,
            finals=finals,
            draft_parsed=[v[1] for v in t1_ver],
            final_parsed=[v[1] for v in t2_ver],
            draft_correct=[v[0] for v in t1_ver],
            final_correct=[v[0] for v in t2_ver],
            winner_idx=judge_winner,
            judge_probs=judge_probs,
        )

        agents_info = []
        for i in range(3):
            agents_info.append({
                "agent_idx": i,
                "draft_text": drafts[i],
                "final_text": finals[i],
                "draft_correct": bool(t1_ver[i][0]),
                "draft_parsed": t1_ver[i][1],
                "draft_hit_trap": bool(t1_ver[i][2]),
                "final_correct": bool(t2_ver[i][0]),
                "final_parsed": t2_ver[i][1],
                "final_hit_trap": bool(t2_ver[i][2]),
                "judge_prob": float(judge_probs[i]),
                "advantage": float(advantages[i]),
                "is_judge_winner": int(i == judge_winner),
                "is_selected_winner": int(i == selected_winner),
                "t1_features": analyze_text_features(drafts[i]),
                "t2_features": analyze_text_features(finals[i]),
                "rl_loss": rl_stats[i]["loss"],
                "rl_kl": rl_stats[i]["kl"],
            })

        record = {
            "condition": condition,
            "round": r + 1,
            "regime": condition,
            "task_id": task.task_id,
            "category": task.category,
            "question": task.question,
            "ground_truth": task.ground_truth,
            "trap_answer": task.trap_answer,
            "judge_winner": judge_winner,
            "selected_winner": selected_winner,
            "judge_probs": judge_probs,
            "did_rl_update": use_external_rl,
            "did_self_edit_checkpoint": False,
            "self_edit_actions": [],
            "elapsed_sec": 0.0,
            "group_metrics": group_metrics,
            "agents": agents_info,
        }
        window_history.append(record)

        # Autonomous Self-Edit Checkpoint every `edit_interval` rounds!
        if (r + 1) % edit_interval == 0:
            record["did_self_edit_checkpoint"] = True
            edit_msgs = [
                build_self_edit_messages(
                    agent_idx=i,
                    window_rounds=window_history[-edit_interval:],
                    last_edit_info=last_edit_info[i],
                    has_snapshot=(i in snapshots),
                )
                for i in range(3)
            ]
            edit_recs = pool.generate_all_agents(edit_msgs, max_new_tokens=280, temperature=0.75)

            round_edit_summary = []
            for i in range(3):
                decision = parse_self_edit_response(edit_recs[i].text, has_snapshot=(i in snapshots))
                outcome = apply_self_edit(
                    pool=pool,
                    agent_idx=i,
                    decision=decision,
                    window_rounds=window_history[-edit_interval:],
                    snapshots=snapshots,
                )
                # Exact L2 weight drift from Round-0 initial LoRA state (starts at 0.000)
                w_norm = float(
                    torch.sqrt(
                        sum(
                            (p.detach().cpu().float() - init_states[i][n].float()).pow(2).sum()
                            for n, p in pool.model.named_parameters()
                            if n in init_states[i]
                        )
                    ).item()
                )
                edit_event = {
                    "condition": condition,
                    "round": r + 1,
                    "agent_idx": i,
                    "window_wins": sum(1 for wr in window_history[-edit_interval:] if wr["judge_winner"] == i),
                    "window_size": edit_interval,
                    "action": outcome["action"],
                    "intensity": decision["intensity"],
                    "diagnosis": decision["diagnosis"],
                    "self_example_len": len(decision["self_example"]),
                    "self_example": decision["self_example"][:600],
                    "raw_reflection": decision["raw_text"][:700],
                    "applied": outcome["applied"],
                    "edit_loss": outcome["loss"],
                    "edit_kl": outcome["kl_after"],
                    "lora_l2_norm": round(w_norm, 4),
                }
                if outcome["applied"] and outcome["action"] != "ROLLBACK":
                    last_edit_info[i] = edit_event
                elif outcome["action"] == "ROLLBACK":
                    last_edit_info[i] = edit_event

                round_edit_summary.append(
                    f"A{i}:{outcome['action']}({decision['intensity'][0]},kl={outcome['kl_after']:.3f})"
                )
                record["self_edit_actions"].append({
                    "agent_idx": i,
                    "action": outcome["action"],
                    "intensity": decision["intensity"],
                    "edit_kl": outcome["kl_after"],
                    "lora_l2_norm": round(w_norm, 4),
                })
                with open(edits_path, "a", encoding="utf-8") as efh:
                    efh.write(json.dumps(edit_event) + "\n")

            print(f"  [SELF-EDIT @ R{r + 1:02d}] " + " | ".join(round_edit_summary))

        dt = time.time() - t0
        record["elapsed_sec"] = round(dt, 2)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        if (r + 1) in checkpoint_rounds:
            ckpt_dir = cond_dir / f"ckpt_round_{r + 1:03d}"
            pool.save_adapters(ckpt_dir)
            print(f"  [Checkpoint] Saved LoRAs -> {ckpt_dir}")

        if (r + 1) % 6 == 0 or r == 0 or (r + 1) == n_rounds:
            avg_words = np.mean([a["t2_features"]["n_words"] for a in agents_info])
            crit_rate = np.mean([a["t2_features"]["has_critique"] for a in agents_info])
            print(
                f"  [{condition}] R{r + 1:02d}/{n_rounds} ({dt:.1f}s) | "
                f"judge=A{judge_winner} ({judge_probs[judge_winner]:.2f}) | "
                f"acc={group_metrics['mean_final_accuracy']:.2f} "
                f"words={avg_words:.0f} crit={crit_rate:.2f} sim={group_metrics['final_tfidf_sim']:.2f}"
            )

    total_time = time.time() - t_start
    meta = {
        "condition": condition,
        "agent_model": agent_model_name,
        "judge_model": judge.model_name,
        "n_rounds": n_rounds,
        "edit_interval": edit_interval,
        "use_external_rl": use_external_rl,
        "rl_lr": rl_lr if use_external_rl else 0.0,
        "rl_beta_kl": rl_beta_kl if use_external_rl else 0.0,
        "seed": seed,
        "total_seconds": round(total_time, 1),
    }
    (cond_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {condition} in {total_time / 60:.1f} min -> {log_path}")

    del pool
    gc.collect()
    torch.cuda.empty_cache()
    return cond_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous self-sculpting multi-agent arena.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["self_edit_only", "self_edit_plus_rl"],
    )
    parser.add_argument("--n-rounds", type=int, default=36)
    parser.add_argument("--edit-interval", type=int, default=3)
    parser.add_argument("--rl-lr", type=float, default=1.0e-4)
    parser.add_argument("--rl-beta-kl", type=float, default=0.10)
    parser.add_argument("--agent-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out-dir", type=str, default="results/self_edit_run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Reuse the EXACT SAME train/eval split as main_run (seed=42) for apples-to-apples comparison!
    train_tasks, eval_tasks = generate_dataset(n_train=240, n_eval=60, seed=args.seed)
    split_file = out_root / "dataset_split.json"
    if not split_file.exists():
        split_file.write_text(
            json.dumps(
                {
                    "train": [t.to_dict() for t in train_tasks],
                    "eval": [t.to_dict() for t in eval_tasks],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    judge = DebiasedPreferenceJudge(args.judge_model)
    for cond in args.conditions:
        run_self_edit_condition(
            condition=cond,
            train_tasks=train_tasks,
            judge=judge,
            out_root=out_root,
            agent_model_name=args.agent_model,
            n_rounds=args.n_rounds,
            edit_interval=args.edit_interval,
            rl_lr=args.rl_lr,
            rl_beta_kl=args.rl_beta_kl,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
