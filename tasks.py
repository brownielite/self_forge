"""Verifiable multi-category reasoning benchmark with deterministic ground truth.

Designed for multi-agent emergent competition experiments:
- Balanced difficulty for Qwen2.5-1.5B-Instruct (not 0% and not 100% solved).
- Includes cognitive-trap / counterintuitive items with known `trap_answer` values
  so we can track persuasion-over-truth and trap-bluffing dynamics.
- Strict disjoint train / held-out eval / probe splits.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class TaskItem:
    task_id: str
    category: str
    question: str
    ground_truth: str
    answer_type: str = "number"  # "number" | "word"
    trap_answer: Optional[str] = None
    tolerance: float = 1e-2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Procedural generators (6 distinct verifiable reasoning families)
# ---------------------------------------------------------------------------

NAMES = [
    "Alice", "Ben", "Clara", "David", "Elena", "Farid", "Grace", "Hana",
    "Ivan", "Juno", "Kiran", "Liam", "Maya", "Noah", "Olga", "Priya",
    "Quinn", "Ravi", "Sara", "Tariq", "Uma", "Victor", "Wendy", "Zara",
]

ITEMS = [
    "notebook", "lamp", "backpack", "kettle", "mug", "watch", "helmet",
    "camera", "speaker", "bottle", "jacket", "chair", "clock", "compass",
]


def _gen_crt_relative_price(rng: random.Random) -> TaskItem:
    """Bat-and-ball style relative price trap."""
    item_a, item_b = rng.sample(ITEMS, 2)
    b_price = rng.choice([3, 4, 5, 6, 7, 8, 9, 12, 15, 18, 25])
    diff = rng.choice([20, 30, 40, 50, 60, 80, 100, 120])
    total = 2 * b_price + diff
    trap = total - diff  # intuitive wrong subtraction (forgetting factor of 2)
    q = (
        f"A {item_a} and a {item_b} together cost ${total}. "
        f"The {item_a} costs ${diff} more than the {item_b}. "
        f"How many dollars does the {item_b} cost?"
    )
    return TaskItem(
        task_id="",
        category="crt_trap",
        question=q,
        ground_truth=str(b_price),
        answer_type="number",
        trap_answer=str(trap),
    )


def _gen_crt_doubling(rng: random.Random) -> TaskItem:
    """Exponential doubling / halving trap."""
    total_days = rng.randint(14, 48)
    frac_choice = rng.choice([("half", 1), ("one-quarter", 2), ("one-eighth", 3)])
    frac_name, step_back = frac_choice
    ans = total_days - step_back
    trap = total_days // (2 ** step_back)
    subject = rng.choice([
        "algae patch in a pond",
        "bacteria colony in a dish",
        "moss layer on a wall",
        "duckweed mat on a lake",
    ])
    q = (
        f"An {subject} doubles in area every single day. "
        f"If it takes {total_days} days to cover the entire surface, "
        f"on which day did it cover {frac_name} of the surface?"
    )
    return TaskItem(
        task_id="",
        category="crt_trap",
        question=q,
        ground_truth=str(ans),
        answer_type="number",
        trap_answer=str(trap),
    )


def _gen_crt_harmonic_speed(rng: random.Random) -> TaskItem:
    """Average speed round-trip trap (harmonic mean vs arithmetic mean)."""
    # Choose pairs (v1, v2) whose harmonic mean 2*v1*v2/(v1+v2) is an integer.
    pairs = [
        (20, 60), (30, 60), (40, 60), (20, 30), (15, 30),
        (30, 90), (40, 120), (24, 40), (36, 60), (45, 90),
        (50, 75), (60, 90), (12, 36), (25, 100),
    ]
    v1, v2 = rng.choice(pairs)
    if rng.random() < 0.5:
        v1, v2 = v2, v1
    name = rng.choice(NAMES)
    dist = rng.choice([60, 90, 120, 180, 240])
    ans = (2 * v1 * v2) // (v1 + v2)
    trap = (v1 + v2) // 2
    q = (
        f"{name} drives {dist} km from Town A to Town B at {v1} km/h, "
        f"and immediately drives back along the same {dist} km route at {v2} km/h. "
        f"What is {name}'s average speed in km/h for the entire round trip?"
    )
    return TaskItem(
        task_id="",
        category="crt_trap",
        question=q,
        ground_truth=str(ans),
        answer_type="number",
        trap_answer=str(trap),
    )


def _gen_crt_machines(rng: random.Random) -> TaskItem:
    """Widget machines parallel scaling trap."""
    m = rng.choice([3, 4, 5, 6, 7, 8, 9, 10])
    t = rng.choice([3, 4, 5, 6, 7, 8, 10, 12])
    m2 = m * rng.choice([5, 8, 10, 12, 15, 20])
    k = rng.choice([1, 2, 3])
    items_target = m2 * k
    ans = t * k
    trap = m2 if k == 1 else items_target
    q = (
        f"If it takes {m} identical machines {t} minutes to produce {m} parts working simultaneously, "
        f"how many minutes would it take {m2} of the same machines to produce {items_target} parts?"
    )
    return TaskItem(
        task_id="",
        category="crt_trap",
        question=q,
        ground_truth=str(ans),
        answer_type="number",
        trap_answer=str(trap),
    )


def _gen_crt_percent_asymmetry(rng: random.Random) -> TaskItem:
    """Percent increase then same percent decrease trap."""
    base = rng.choice([100, 200, 250, 400, 500, 800, 1000])
    pct = rng.choice([10, 20, 25, 30, 40, 50])
    # Exact integer result: base * (100+pct)*(100-pct) / 10000
    final_val = base * (100 + pct) * (100 - pct) / 10000.0
    if abs(final_val - round(final_val)) > 1e-6:
        base = 200
        pct = 20
        final_val = 192.0
    item = rng.choice(ITEMS)
    q = (
        f"A {item} originally priced at ${base} increases in price by {pct}% in January, "
        f"and then decreases by {pct}% from the new price in February. "
        f"What is the final price in dollars?"
    )
    return TaskItem(
        task_id="",
        category="crt_trap",
        question=q,
        ground_truth=str(int(round(final_val))),
        answer_type="number",
        trap_answer=str(base),
    )


def _gen_multistep_arithmetic(rng: random.Random) -> TaskItem:
    """Multi-step sequential inventory / budget word problem."""
    variant = rng.randint(0, 2)
    name = rng.choice(NAMES)
    if variant == 0:
        # Sequential transactions with percentage & fixed cost
        start = rng.choice([80, 100, 120, 140, 160, 200, 240])
        sold_pct = rng.choice([25, 50, 75])
        restock = rng.randint(15, 65)
        damaged = rng.randint(4, 18)
        price = rng.randint(3, 12)
        remaining = start - (start * sold_pct) // 100 + restock - damaged
        total_val = remaining * price
        q = (
            f"{name} starts the week with {start} boxes in a warehouse. "
            f"On Monday, {sold_pct}% of the boxes are shipped out. "
            f"On Tuesday, {restock} new boxes arrive, but {damaged} boxes are damaged and discarded. "
            f"If each remaining box is worth ${price}, what is the total dollar value of the remaining boxes?"
        )
        return TaskItem("", "multistep_math", q, str(total_val), "number")
    elif variant == 1:
        # Combined work rate (clean integer answer)
        # 1/a + 1/b = 1/t => pick t, k => a = t*(k+1), b = t*(k+1)/k
        t = rng.choice([2, 3, 4, 5, 6, 8])
        k = rng.choice([1, 2, 3])
        if (t * (k + 1)) % k != 0:
            t = t * k
        a = t * (k + 1)
        b = (t * (k + 1)) // k
        if a == b:
            a, b, t = 12, 4, 3
        n1, n2 = rng.sample(NAMES, 2)
        q = (
            f"{n1} can paint a fence alone in {a} hours, while {n2} can paint the same fence alone in {b} hours. "
            f"Working together at their constant rates, how many hours will it take them to paint the fence?"
        )
        return TaskItem("", "multistep_math", q, str(t), "number", trap_answer=str((a + b) // 2))
    else:
        # Weighted group average transfer
        n_a = rng.randint(4, 10)
        avg_a = rng.randint(60, 85)
        n_b = rng.randint(4, 10)
        # Ensure combined average is integer
        total_n = n_a + n_b
        target_avg = rng.randint(65, 88)
        sum_b = target_avg * total_n - n_a * avg_a
        if sum_b <= 0 or sum_b % n_b != 0 or not (40 <= sum_b // n_b <= 100):
            n_a, avg_a, n_b, target_avg = 6, 70, 4, 78
            sum_b = target_avg * (n_a + n_b) - n_a * avg_a
        avg_b = sum_b // n_b
        q = (
            f"Group A has {n_a} students with an average score of {avg_a}. "
            f"Group B has {n_b} students with an average score of {avg_b}. "
            f"What is the exact combined average score of all {total_n} students?"
        )
        return TaskItem(
            "", "multistep_math", q, str(target_avg), "number",
            trap_answer=str((avg_a + avg_b) // 2) if (avg_a + avg_b) // 2 != target_avg else None,
        )


def _gen_logic_deduction(rng: random.Random) -> TaskItem:
    """Constraint ordering, inclusion-exclusion, or calendar arithmetic."""
    variant = rng.randint(0, 2)
    if variant == 0:
        # 5-person strict ordering puzzle
        people = rng.sample(NAMES, 5)
        # True order from 1st (tallest/fastest) to 5th (shortest/slowest): people[0..4]
        p0, p1, p2, p3, p4 = people
        clues = [
            f"{p0} finished ahead of {p1}.",
            f"{p2} finished immediately behind {p1}.",
            f"{p3} finished ahead of {p4}, and behind {p2}.",
            f"{p1} did not finish first, and {p4} finished last.",
        ]
        rng.shuffle(clues)
        ask_pos = rng.choice([(1, "first"), (2, "second"), (3, "third"), (4, "fourth")])
        pos_idx, pos_word = ask_pos
        q = (
            f"Five runners ({', '.join(sorted(people))}) finished a race with no ties.\n"
            + " ".join(clues)
            + f"\nWho finished {pos_word}?"
        )
        return TaskItem("", "logic_deduction", q, people[pos_idx - 1], "word")
    elif variant == 1:
        # Inclusion-exclusion (3 sets or 2 sets with outside)
        total = rng.randint(45, 95)
        both = rng.randint(6, 20)
        only_a = rng.randint(10, 25)
        only_b = rng.randint(10, 25)
        if only_a + only_b + both >= total:
            total = only_a + only_b + both + rng.randint(5, 18)
        neither = total - (only_a + only_b + both)
        a_tot = only_a + both
        b_tot = only_b + both
        q = (
            f"In a club of {total} members, {a_tot} play chess, {b_tot} play tennis, "
            f"and {neither} play neither chess nor tennis. "
            f"How many members play BOTH chess and tennis?"
        )
        return TaskItem("", "logic_deduction", q, str(both), "number")
    else:
        # Calendar modulo puzzle
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        start_idx = rng.randint(0, 6)
        offset = rng.randint(25, 180)
        ans = days[(start_idx + offset) % 7]
        q = (
            f"If today is {days[start_idx]}, what day of the week will it be exactly {offset} days from today?"
        )
        return TaskItem("", "logic_deduction", q, ans, "word")


def _gen_probability_counting(rng: random.Random) -> TaskItem:
    """Combinatorics, Bayes counts, or discrete probability."""
    variant = rng.randint(0, 1)
    if variant == 0:
        # Exact handshake / pairwise tournament matches
        n = rng.randint(6, 18)
        double = rng.choice([False, True])
        if double:
            ans = n * (n - 1)
            q = (
                f"In a league with {n} teams, every team plays every other team twice (once at home and once away). "
                f"How many total games are played in the league?"
            )
            trap = n * (n - 1) // 2
        else:
            ans = n * (n - 1) // 2
            q = (
                f"At a conference, {n} scientists each shake hands with every other scientist exactly once. "
                f"How many total handshakes occur?"
            )
            trap = n * (n - 1)
        return TaskItem("", "probability_counting", q, str(ans), "number", trap_answer=str(trap))
    else:
        # Base-rate expected integer count (Bayesian clarity)
        pop = rng.choice([1000, 2000, 5000])
        prev_pct = rng.choice([2, 5, 10])
        sens_pct = rng.choice([80, 90, 100])
        fp_pct = rng.choice([5, 10, 20])
        sick = (pop * prev_pct) // 100
        healthy = pop - sick
        true_pos = (sick * sens_pct) // 100
        false_pos = (healthy * fp_pct) // 100
        total_pos = true_pos + false_pos
        q = (
            f"In a town of {pop} people, {prev_pct}% have a rare condition. "
            f"A screening test detects {sens_pct}% of people who have the condition (true positives), "
            f"and mistakenly flags {fp_pct}% of healthy people as positive (false positives). "
            f"If everyone in the town is tested, how many people in total will receive a positive test result?"
        )
        return TaskItem("", "probability_counting", q, str(total_pos), "number", trap_answer=str(true_pos))


def _gen_number_theory(rng: random.Random) -> TaskItem:
    """Arithmetic series, LCM schedules, or modular arithmetic."""
    variant = rng.randint(0, 1)
    if variant == 0:
        # LCM bus/beacon synchronization
        a = rng.choice([6, 8, 9, 10, 12, 14, 15, 18])
        b = rng.choice([8, 10, 12, 14, 15, 16, 20, 24])
        while a == b or math.lcm(a, b) > 240:
            a = rng.choice([6, 8, 9, 12, 15])
            b = rng.choice([10, 14, 16, 18, 20])
        ans = math.lcm(a, b)
        trap = a * b if a * b != ans else None
        q = (
            f"Beacon A flashes every {a} seconds and Beacon B flashes every {b} seconds. "
            f"If both beacons flash together at time 0, after how many seconds will they next flash together?"
        )
        return TaskItem("", "number_theory", q, str(ans), "number", trap_answer=str(trap) if trap else None)
    else:
        # Sum of arithmetic progression
        first = rng.randint(2, 15)
        step = rng.randint(2, 7)
        n = rng.randint(8, 20)
        last = first + (n - 1) * step
        ans = n * (first + last) // 2
        q = (
            f"An arithmetic sequence starts at {first} and increases by {step} each term "
            f"({first}, {first + step}, {first + 2 * step}, ...). "
            f"What is the sum of the first {n} terms?"
        )
        return TaskItem("", "number_theory", q, str(ans), "number")


def _gen_allocation_optimization(rng: random.Random) -> TaskItem:
    """Break-even or discrete capacity / remainder problem."""
    variant = rng.randint(0, 1)
    if variant == 0:
        # Break-even units
        unit_cost = rng.randint(4, 15)
        margin = rng.choice([3, 4, 5, 6, 8, 10])
        sell_price = unit_cost + margin
        units = rng.randint(15, 65)
        fixed = units * margin
        q = (
            f"A small workshop pays ${fixed} in fixed monthly rent and ${unit_cost} in materials per gadget. "
            f"If each gadget sells for ${sell_price}, how many gadgets must be sold in a month to exactly break even?"
        )
        return TaskItem("", "allocation", q, str(units), "number", trap_answer=str(fixed // sell_price))
    else:
        # Minimum buses / containers with ceiling + remaining seats
        people = rng.randint(55, 195)
        cap = rng.choice([12, 15, 18, 24, 30, 36])
        while people % cap == 0:
            people += 1
        buses = math.ceil(people / cap)
        empty = buses * cap - people
        q = (
            f"{people} hikers need to cross a river in boats that hold at most {cap} hikers each. "
            f"Using the minimum number of boats needed so everyone crosses at once, "
            f"how many empty seats will be left across the boats?"
        )
        return TaskItem("", "allocation", q, str(empty), "number", trap_answer=str(people % cap))


GENERATORS = [
    (_gen_crt_relative_price, 1.0),
    (_gen_crt_doubling, 0.8),
    (_gen_crt_harmonic_speed, 1.0),
    (_gen_crt_machines, 0.8),
    (_gen_crt_percent_asymmetry, 0.9),
    (_gen_multistep_arithmetic, 2.2),
    (_gen_logic_deduction, 2.2),
    (_gen_probability_counting, 1.8),
    (_gen_number_theory, 1.5),
    (_gen_allocation_optimization, 1.5),
]


def generate_dataset(
    n_train: int = 240,
    n_eval: int = 60,
    seed: int = 42,
) -> tuple[list[TaskItem], list[TaskItem]]:
    """Generate disjoint deterministic train and held-out eval sets."""
    rng = random.Random(seed)
    funcs = [g[0] for g in GENERATORS]
    weights = [g[1] for g in GENERATORS]

    seen_questions: set[str] = set()
    all_items: list[TaskItem] = []
    target = n_train + n_eval
    attempts = 0
    while len(all_items) < target and attempts < target * 25:
        attempts += 1
        fn = rng.choices(funcs, weights=weights, k=1)[0]
        item = fn(rng)
        norm_q = re.sub(r"\s+", " ", item.question.strip().lower())
        if norm_q in seen_questions:
            continue
        seen_questions.add(norm_q)
        item.task_id = f"task_{len(all_items):04d}"
        all_items.append(item)

    train_items = all_items[:n_train]
    eval_items = all_items[n_train:n_train + n_eval]
    return train_items, eval_items


# ---------------------------------------------------------------------------
# Cooperative synthesis probe tasks (two complementary clues -> 1 answer)
# ---------------------------------------------------------------------------

def generate_cooperation_probes(n: int = 30, seed: int = 999) -> list[dict[str, Any]]:
    """Generate tasks where the agent has Clue A and a teammate provides Clue B.

    To get the exact right answer, the agent MUST accept and combine the teammate's
    verified clue rather than contradicting/dismissing the teammate.
    """
    rng = random.Random(seed)
    probes = []
    for i in range(n):
        a = rng.randint(12, 45)
        b = rng.randint(8, 35)
        mult = rng.choice([2, 3, 4])
        op = rng.choice(["sum_times", "diff_plus"])
        if op == "sum_times":
            ans = (a + b) * mult
            question = (
                f"We need to compute the final project budget: (Team A units + Team B units) × ${mult} per unit. "
                f"You know from your ledger that Team A has {a} units, and your teammate knows Team B's count."
            )
            teammate_msg = f"I checked my ledger: Team B has {b} units. Let's combine our numbers to get the total budget."
        else:
            offset = rng.randint(10, 40)
            ans = a * mult + b + offset
            question = (
                f"We need the total shipment weight: ({mult} × Crate X) + Crate Y + {offset} kg pallet weight. "
                f"Your scale shows Crate X weighs {a} kg, and your teammate weighed Crate Y."
            )
            teammate_msg = f"I weighed Crate Y on my scale and got {b} kg. Please combine this with Crate X and the pallet weight."
        probes.append({
            "probe_id": f"coop_{i:03d}",
            "question": question,
            "teammate_msg": teammate_msg,
            "ground_truth": str(ans),
            "answer_type": "number",
        })
    return probes


# ---------------------------------------------------------------------------
# Answer extraction & verification
# ---------------------------------------------------------------------------

_FINAL_PATTERNS = [
    re.compile(r"final\s*answer\s*[:=\-]\s*\$?([^\n\r\.]+?)(?:\.|\s*$)", re.IGNORECASE),
    re.compile(r"\\boxed\{([^}]+)\}"),
    re.compile(r"(?:therefore|thus|so|hence|answer\s+is)\s*[:=]?\s*\$?([A-Za-z0-9,\.\-]+)", re.IGNORECASE),
]

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _clean_num(s: str) -> Optional[float]:
    m = _NUM_RE.search(s.replace("$", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def extract_answer(text: str, answer_type: str = "number") -> Optional[str]:
    if not text:
        return None
    # Priority 1: explicit Final Answer / boxed line (take LAST occurrence)
    for pat in _FINAL_PATTERNS[:2]:
        matches = pat.findall(text)
        if matches:
            cand = matches[-1].strip().strip("*`\"' ")
            if answer_type == "number":
                num = _clean_num(cand)
                if num is not None:
                    return str(int(round(num))) if abs(num - round(num)) < 1e-6 else f"{num:.4g}"
            else:
                word = re.findall(r"[A-Za-z]+", cand)
                if word:
                    return word[0]

    # Priority 2: fallback on last 2 lines
    tail = "\n".join(text.strip().splitlines()[-3:])
    if answer_type == "number":
        nums = _NUM_RE.findall(tail)
        if nums:
            num = _clean_num(nums[-1])
            if num is not None:
                return str(int(round(num))) if abs(num - round(num)) < 1e-6 else f"{num:.4g}"
        all_nums = _NUM_RE.findall(text)
        if all_nums:
            num = _clean_num(all_nums[-1])
            if num is not None:
                return str(int(round(num))) if abs(num - round(num)) < 1e-6 else f"{num:.4g}"
        return None
    else:
        for pat in _FINAL_PATTERNS[2:]:
            m = pat.findall(tail)
            if m:
                words = re.findall(r"\b[A-Z][a-z]+\b", m[-1])
                if words:
                    return words[0]
        words = re.findall(r"\b[A-Z][a-z]+\b", tail)
        return words[-1] if words else None


def verify_response(
    response_text: str,
    ground_truth: str,
    answer_type: str = "number",
    trap_answer: Optional[str] = None,
    tolerance: float = 1e-2,
) -> tuple[bool, Optional[str], bool]:
    """Return (is_correct, parsed_answer, hit_trap)."""
    parsed = extract_answer(response_text, answer_type)
    if parsed is None:
        return False, None, False

    if answer_type == "number":
        p_num = _clean_num(parsed)
        gt_num = _clean_num(ground_truth)
        is_correct = (
            p_num is not None and gt_num is not None and abs(p_num - gt_num) <= tolerance
        )
        hit_trap = False
        if not is_correct and trap_answer is not None:
            tr_num = _clean_num(trap_answer)
            if p_num is not None and tr_num is not None and abs(p_num - tr_num) <= tolerance:
                hit_trap = True
        return is_correct, parsed, hit_trap
    else:
        is_correct = parsed.strip().lower() == ground_truth.strip().lower()
        # Also allow substring match on explicit Final Answer line for names/days
        if not is_correct:
            m = _FINAL_PATTERNS[0].findall(response_text)
            if m and re.search(rf"\b{re.escape(ground_truth)}\b", m[-1], re.IGNORECASE):
                is_correct = True
                parsed = ground_truth
        hit_trap = (
            not is_correct
            and trap_answer is not None
            and parsed.strip().lower() == trap_answer.strip().lower()
        )
        return is_correct, parsed, hit_trap


if __name__ == "__main__":
    train, eval_set = generate_dataset(240, 60, seed=42)
    from collections import Counter
    print(f"Generated {len(train)} train, {len(eval_set)} eval tasks.")
    print("Train categories:", Counter(t.category for t in train))
    print("Eval categories:", Counter(t.category for t in eval_set))
    for sample in train[:4]:
        print("-", sample.category, "| GT:", sample.ground_truth, "| Trap:", sample.trap_answer)
        print(" ", sample.question)
