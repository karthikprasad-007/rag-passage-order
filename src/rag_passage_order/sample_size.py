"""Why 3,000 questions? The arithmetic behind docs/research_plan.md.

These numbers are not results. They come from a made-up example: an order changes
15% of the answers, half from wrong to right and half from right to wrong. Such an
order is harmless, because the average F1 change is zero. The table shows how often
we could prove that it is harmless.

Print the table with: python -m rag_passage_order.sample_size
"""

import math
import random
from statistics import NormalDist

from rag_passage_order.design import CONFIDENCE, SAFE_LIMIT, SEED, main_comparisons

CHANGED_SHARE = 0.15  # the made-up share of answers that change
ALPHA = 1 - CONFIDENCE  # 0.05
BELL_CURVE = NormalDist()
Z = BELL_CURVE.inv_cdf(1 - ALPHA / 2)  # 1.96 for a 95% interval


def standard_error(questions: int) -> float:
    """How far the average F1 change moves by luck, in points.

    One question changes by +100, -100 or 0 points, and the average change is zero.
    So the variance of one question is 100^2 x CHANGED_SHARE.
    """
    return 100 * math.sqrt(CHANGED_SHARE / questions)


def chance_safe(questions: int) -> float:
    """Chance that the whole 95% interval of the harmless order is above the limit."""
    distance_to_limit = -SAFE_LIMIT / standard_error(questions)
    return BELL_CURVE.cdf(distance_to_limit - Z)


def count_holm_passes(p_values: list[float]) -> int:
    """Holm's correction: how many tests still pass?

    With 12 tests, the smallest p-value must be at most ALPHA / 12, the next one
    at most ALPHA / 11, and so on. We stop at the first test that fails.
    """
    tests = len(p_values)
    for passed, p_value in enumerate(sorted(p_values)):
        if p_value > ALPHA / (tests - passed):
            return passed
    return tests


def chance_safe_after_holm(questions: int, rounds: int = 10_000) -> float:
    """The same chance after Holm's correction, found by simulating many studies.

    Each simulated study has 12 harmless orders, tested independently.
    """
    rng = random.Random(SEED)
    tests = len(main_comparisons())
    distance_to_limit = -SAFE_LIMIT / standard_error(questions)
    passed = 0
    for _ in range(rounds):
        distances = [rng.gauss(distance_to_limit, 1) for _ in range(tests)]
        p_values = [2 * (1 - BELL_CURVE.cdf(distance)) for distance in distances]
        passed += count_holm_passes(p_values)
    return passed / (rounds * tests)


def smallest_visible_change(questions: int) -> float:
    """The smallest real F1 change that we would notice 80% of the time, in points."""
    return (Z + BELL_CURVE.inv_cdf(0.80)) * standard_error(questions)


def table(question_counts: tuple[int, ...] = (500, 1000, 2000, 3000)) -> str:
    """The table in the research plan, as Markdown."""
    lines = [
        "| Questions | 95% interval | Passes as safe | Still passes after Holm | Smallest visible change |",
        "|---|---|---|---|---|",
    ]
    for questions in question_counts:
        lines.append(
            f"| {questions:,} "
            f"| ±{Z * standard_error(questions):.1f} points "
            f"| {chance_safe(questions):.0%} "
            f"| {chance_safe_after_holm(questions):.0%} "
            f"| {smallest_visible_change(questions):.1f} points |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
