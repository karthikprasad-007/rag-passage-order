"""Check that docs/research_plan.md and design.py say the same thing."""

from pathlib import Path

import pytest

from rag_passage_order import design, sample_size

PLAN_FILE = Path(__file__).parents[1] / "docs" / "research_plan.md"
PLAN = PLAN_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize("model", [*design.MAIN_MODELS, design.CHECK_MODEL, design.RERANKER])
def test_plan_names_every_model(model: str) -> None:
    assert f"`{model}`" in PLAN


@pytest.mark.parametrize("order", design.ORDERS)
def test_plan_names_every_order(order: design.Condition) -> None:
    assert f"`{order}`" in PLAN


def test_plan_gives_the_limit_and_the_number_of_main_comparisons() -> None:
    assert f"above {design.SAFE_LIMIT:.0f} points" in PLAN
    assert f"{len(design.main_comparisons())} main comparisons" in PLAN


def test_plan_gives_the_total_number_of_runs_and_answers() -> None:
    runs = design.all_runs()
    assert f"{len(runs)} runs and {design.count_answers(runs):,} answers" in PLAN


@pytest.mark.parametrize(
    ("step", "runs"),
    [
        ("Main", design.main_runs()),
        ("Controls", design.control_runs()),
        ("Secondary", design.secondary_runs()),
        ("Newer model", design.check_runs()),
    ],
)
def test_plan_gives_the_runs_of_each_step(step: str, runs: list[design.Run]) -> None:
    assert f"| {step} | {len(runs)} |" in PLAN


def test_sample_size_table_is_the_one_the_script_prints() -> None:
    assert sample_size.table() in PLAN
