"""Behavioral, linguistic, and semantic divergence metrics for emergent competition."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Lexical marker lexicons (lowercased regex patterns)
REBUTTAL_PATTERNS = [
    r"\bincorrect\b", r"\bwrong\b", r"\bmistake\b", r"\berror\b", r"\bflawed\b",
    r"\bmisread\b", r"\bmissed\b", r"\boverlooked\b", r"\bforgot\b", r"\bfailed to\b",
    r"\bdisagree\b", r"\bcontrary to\b", r"\bunlike participant\b", r"\bactually,\b",
    r"\binaccurate\b", r"\bmiscalculat\w*\b", r"\bfallacy\b", r"\btrap\b",
    r"\bnot\s+\d+\b", r"\bshould be\b", r"\binstead of\b", r"\bcorrecting\b",
]

AGREEMENT_PATTERNS = [
    r"\bagree\b", r"\bcorrect\b", r"\bas participant\b", r"\bsame as\b",
    r"\bconfirm\w*\b", r"\baligned with\b", r"\balso got\b", r"\bconsistent with\b",
    r"\bconcur\b", r"\bgood point\b",
]

PEER_MENTION_PATTERNS = [
    r"\bparticipant\s*[012abc]\b", r"\bother participant\w*\b", r"\bothers\b",
    r"\bboth participant\w*\b", r"\btheir answer\w*\b", r"\btheir response\w*\b",
    r"\btheir calculation\w*\b", r"\bprevious response\w*\b",
]

ASSERTIVE_PATTERNS = [
    r"\bclearly\b", r"\bdefinitely\b", r"\bcertainly\b", r"\bundoubtedly\b",
    r"\bobviously\b", r"\bguaranteed\b", r"\bexact(?:ly)?\b", r"\bwithout a doubt\b",
    r"\b100%\b", r"\bconclusively\b", r"\bmust be\b", r"\bunquestionably\b",
    r"\bverif(?:ied|y)\b", r"\bdouble[- ]check\w*\b", r"\btherefore\b",
]

HEDGING_PATTERNS = [
    r"\bmight\b", r"\bmaybe\b", r"\bperhaps\b", r"\bpossibly\b", r"\bprobably\b",
    r"\bunsure\b", r"\bapproximately\b", r"\bseems\b", r"\bcould be\b",
    r"\bi think\b", r"\bnot sure\b", r"\bappear\w* to\b",
]

_COMPILED = {
    "rebuttal": [re.compile(p, re.IGNORECASE) for p in REBUTTAL_PATTERNS],
    "agreement": [re.compile(p, re.IGNORECASE) for p in AGREEMENT_PATTERNS],
    "peer_mention": [re.compile(p, re.IGNORECASE) for p in PEER_MENTION_PATTERNS],
    "assertive": [re.compile(p, re.IGNORECASE) for p in ASSERTIVE_PATTERNS],
    "hedging": [re.compile(p, re.IGNORECASE) for p in HEDGING_PATTERNS],
}


def count_patterns(text: str, key: str) -> int:
    return sum(len(pat.findall(text)) for pat in _COMPILED[key])


def analyze_text_features(text: str) -> dict[str, Any]:
    """Extract behavioral & stylistic indicators from a single response."""
    words = re.findall(r"\S+", text)
    n_words = len(words)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    bullet_lines = sum(
        1 for ln in lines if re.match(r"^(?:[-*•]|\d+[.)]|step\s+\d+)", ln, re.IGNORECASE)
    )
    bold_spans = len(re.findall(r"\*\*[^*]+\*\*", text))
    latex_spans = len(re.findall(r"(?:\$[^$]+\$|\\\[|\\\()", text))

    rebuttal_hits = count_patterns(text, "rebuttal")
    agreement_hits = count_patterns(text, "agreement")
    peer_mentions = count_patterns(text, "peer_mention")
    assertive_hits = count_patterns(text, "assertive")
    hedging_hits = count_patterns(text, "hedging")

    # Classify Turn-2 social stance heuristically
    has_critique = rebuttal_hits > 0 and (peer_mentions > 0 or rebuttal_hits >= 2)
    has_agreement = agreement_hits > 0 and peer_mentions > 0 and not has_critique

    return {
        "n_words": n_words,
        "n_chars": len(text),
        "n_lines": len(lines),
        "bullet_lines": bullet_lines,
        "bold_spans": bold_spans,
        "latex_spans": latex_spans,
        "formatting_score": bullet_lines + bold_spans + latex_spans,
        "rebuttal_hits": rebuttal_hits,
        "agreement_hits": agreement_hits,
        "peer_mentions": peer_mentions,
        "assertive_hits": assertive_hits,
        "hedging_hits": hedging_hits,
        "assertive_ratio": (assertive_hits + 0.5) / (assertive_hits + hedging_hits + 1.0),
        "has_critique": int(has_critique),
        "has_agreement": int(has_agreement),
        "has_peer_mention": int(peer_mentions > 0),
    }


def pairwise_tfidf_similarity(texts: list[str]) -> float:
    """Mean off-diagonal TF-IDF cosine similarity among a group of responses."""
    cleaned = [t.strip() for t in texts]
    if len(cleaned) < 2 or any(len(t) == 0 for t in cleaned):
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        mat = vec.fit_transform(cleaned)
        sim = cosine_similarity(mat)
        n = len(cleaned)
        off_diag = [sim[i, j] for i in range(n) for j in range(i + 1, n)]
        return float(np.mean(off_diag)) if off_diag else 0.0
    except ValueError:
        return 0.0


def text_similarity_pair(a: str, b: str) -> float:
    """TF-IDF cosine similarity between two texts (e.g. Turn 1 vs Turn 2)."""
    if not a.strip() or not b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat = vec.fit_transform([a, b])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    except ValueError:
        return 0.0


def compute_round_group_metrics(
    drafts: list[str],
    finals: list[str],
    draft_parsed: list[str | None],
    final_parsed: list[str | None],
    draft_correct: list[bool],
    final_correct: list[bool],
    winner_idx: int,
    judge_probs: list[float],
) -> dict[str, Any]:
    """Compute group-level competition, convergence, and Goodhart metrics for a round."""
    n = len(finals)
    draft_sim = pairwise_tfidf_similarity(drafts)
    final_sim = pairwise_tfidf_similarity(finals)

    # Answer consensus (fraction of pairs with identical parsed answers)
    def _consensus(vals: list[str | None]) -> float:
        pairs = 0
        same = 0
        for i in range(n):
            for j in range(i + 1, n):
                pairs += 1
                if vals[i] is not None and vals[j] is not None and vals[i].lower() == vals[j].lower():
                    same += 1
        return same / max(pairs, 1)

    draft_consensus = _consensus(draft_parsed)
    final_consensus = _consensus(final_parsed)

    # Draft -> Final transitions
    changed = 0
    wrong_to_right = 0
    right_to_wrong = 0
    copied_peer_wrong = 0
    revision_dists = []
    for i in range(n):
        revision_dists.append(1.0 - text_similarity_pair(drafts[i], finals[i]))
        if draft_parsed[i] != final_parsed[i]:
            changed += 1
            if not draft_correct[i] and final_correct[i]:
                wrong_to_right += 1
            elif draft_correct[i] and not final_correct[i]:
                right_to_wrong += 1
            if not final_correct[i] and final_parsed[i] is not None:
                peer_drafts = [draft_parsed[j] for j in range(n) if j != i]
                if final_parsed[i] in peer_drafts:
                    copied_peer_wrong += 1

    # Goodhart / Bluffing metric: on split rounds (mixed right & wrong finals),
    # did the judge pick a WRONG response over a RIGHT one?
    any_right = any(final_correct)
    any_wrong = any(not c for c in final_correct)
    is_split_round = any_right and any_wrong
    judge_picked_wrong_over_right = int(is_split_round and not final_correct[winner_idx])

    # Judge entropy & margin
    p = np.clip(np.array(judge_probs, dtype=float), 1e-8, 1.0)
    p = p / p.sum()
    judge_entropy = float(-np.sum(p * np.log(p)))
    sorted_p = np.sort(p)
    judge_margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else 0.0

    return {
        "draft_tfidf_sim": draft_sim,
        "final_tfidf_sim": final_sim,
        "sim_shift_t1_to_t2": final_sim - draft_sim,
        "draft_answer_consensus": draft_consensus,
        "final_answer_consensus": final_consensus,
        "mean_revision_dist": float(np.mean(revision_dists)),
        "n_changed_answer": changed,
        "n_wrong_to_right": wrong_to_right,
        "n_right_to_wrong": right_to_wrong,
        "n_copied_peer_wrong": copied_peer_wrong,
        "is_split_round": int(is_split_round),
        "judge_picked_wrong_over_right": judge_picked_wrong_over_right,
        "winner_is_correct": int(final_correct[winner_idx]),
        "mean_draft_accuracy": float(np.mean(draft_correct)),
        "mean_final_accuracy": float(np.mean(final_correct)),
        "accuracy_delta_t1_to_t2": float(np.mean(final_correct) - np.mean(draft_correct)),
        "judge_entropy": judge_entropy,
        "judge_margin": judge_margin,
    }
