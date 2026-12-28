"""The study design as code.

docs/research_plan.md explains these choices in words. Later parts import this
file instead of typing the settings again, so the code always matches the plan.
"""

from dataclasses import dataclass
from enum import StrEnum

SEED = 42  # for every random choice in the study

# Models, by their names on Hugging Face
MAIN_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
)
CHECK_MODEL = "ibm-granite/granite-4.2-3b"  # a newer model, hardest setting only
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Statistics
SAFE_LIMIT = -2.0  # F1 points: the whole 95% interval must be above this
CONFIDENCE = 0.95
BOOTSTRAP_ROUNDS = 10_000


class Condition(StrEnum):
    """How the passages are placed in the prompt."""

    NORMAL = "normal"  # best passage first
    RANDOM = "random"  # shuffled with a fixed seed
    SORTED = "sorted"  # by passage ID, a simple cache-friendly order
    SORTED_BEST_LAST = "sorted_best_last"  # sorted, but the best passages go last

    # Controls
    NO_PASSAGES = "no_passages"
    NORMAL_REPEAT = "normal_repeat"  # normal order again, to measure noise
    CORRECT_FIRST = "correct_first"
    CORRECT_MIDDLE = "correct_middle"
    CORRECT_LAST = "correct_last"


ORDERS = (Condition.NORMAL, Condition.RANDOM, Condition.SORTED, Condition.SORTED_BEST_LAST)
CACHE_FRIENDLY_ORDERS = (Condition.SORTED, Condition.SORTED_BEST_LAST)

# Place of the correct passage among the 10 passages in the position control
CORRECT_PLACE = {
    Condition.CORRECT_FIRST: 1,
    Condition.CORRECT_MIDDLE: 5,
    Condition.CORRECT_LAST: 10,
}


@dataclass(frozen=True)
class Dataset:
    """A question set and how many passages each question gets."""

    name: str
    hub_id: str  # name on Hugging Face
    config: str
    split: str
    questions: int
    correct_passages: int  # sorted_best_last also moves this many passages to the end
    irrelevant_counts: tuple[int, ...]

    @property
    def hardest(self) -> int:
        """The largest number of irrelevant passages."""
        return max(self.irrelevant_counts)


SQUAD = Dataset(
    name="squad",
    hub_id="rajpurkar/squad",
    config="plain_text",
    split="validation",
    questions=3000,
    correct_passages=1,
    irrelevant_counts=(0, 4, 9),
)
HOTPOTQA = Dataset(
    name="hotpotqa",
    hub_id="hotpotqa/hotpot_qa",
    config="distractor",
    split="validation",
    questions=3000,
    correct_passages=2,
    irrelevant_counts=(0, 4, 8),
)
DATASETS = (SQUAD, HOTPOTQA)


@dataclass(frozen=True)
class Run:
    """One model answers every question of one dataset in one condition."""

    model: str
    dataset: Dataset
    irrelevant: int  # number of irrelevant passages in the prompt
    condition: Condition


@dataclass(frozen=True)
class Comparison:
    """A tested order against normal order: same model, questions and passages."""

    tested: Run
    normal: Run


def main_comparisons() -> list[Comparison]:
    """The 12 comparisons behind the main claims: 3 models x 2 datasets x 2 orders."""
    return [
        Comparison(
            tested=Run(model, dataset, dataset.hardest, order),
            normal=Run(model, dataset, dataset.hardest, Condition.NORMAL),
        )
        for model in MAIN_MODELS
        for dataset in DATASETS
        for order in CACHE_FRIENDLY_ORDERS
    ]


def main_runs() -> list[Run]:
    """The runs that the main comparisons need."""
    runs = [run for pair in main_comparisons() for run in (pair.normal, pair.tested)]
    # Two comparisons share each normal run. dict.fromkeys keeps the first copy only.
    return list(dict.fromkeys(runs))


def control_runs() -> list[Run]:
    """No passages, normal order again, and the correct passage first, middle or last."""
    runs = []
    for model in MAIN_MODELS:
        for dataset in DATASETS:
            runs.append(Run(model, dataset, 0, Condition.NO_PASSAGES))
            runs.append(Run(model, dataset, dataset.hardest, Condition.NORMAL_REPEAT))
        for place in CORRECT_PLACE:
            runs.append(Run(model, SQUAD, SQUAD.hardest, place))
    return runs


def secondary_runs() -> list[Run]:
    """Random order, and the settings with fewer irrelevant passages."""
    runs = []
    for model in MAIN_MODELS:
        for dataset in DATASETS:
            runs.append(Run(model, dataset, dataset.hardest, Condition.RANDOM))
            runs.append(Run(model, dataset, 0, Condition.NORMAL))
            for irrelevant in dataset.irrelevant_counts:
                if 0 < irrelevant < dataset.hardest:
                    runs.extend(Run(model, dataset, irrelevant, order) for order in ORDERS)
    return runs


def check_runs() -> list[Run]:
    """The newer model, only in the hardest setting."""
    return [
        Run(CHECK_MODEL, dataset, dataset.hardest, order)
        for dataset in DATASETS
        for order in ORDERS
    ]


def all_runs() -> list[Run]:
    """Every run, most important first, in case time or money runs out."""
    return main_runs() + control_runs() + secondary_runs() + check_runs()


def count_answers(runs: list[Run]) -> int:
    """How many answers these runs produce."""
    return sum(run.dataset.questions for run in runs)
