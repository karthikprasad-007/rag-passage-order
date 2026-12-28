"""Check the sample-size arithmetic with numbers we can work out by hand."""

import pytest

from rag_passage_order.sample_size import (
    chance_safe,
    chance_safe_after_holm,
    count_holm_passes,
    smallest_visible_change,
    standard_error,
)


def test_standard_error_matches_the_formula() -> None:
    # 100 * sqrt(0.15 / 1500) = 100 * sqrt(0.0001) = 1 point
    assert standard_error(1500) == pytest.approx(1.0)


def test_more_questions_make_a_harmless_order_easier_to_prove() -> None:
    assert chance_safe(1000) == pytest.approx(0.37, abs=0.01)
    assert chance_safe(3000) == pytest.approx(0.81, abs=0.01)


def test_smallest_visible_change() -> None:
    # (1.96 + 0.84) * 1 point
    assert smallest_visible_change(1500) == pytest.approx(2.80, abs=0.01)


def test_holm_passes_all_when_every_p_value_is_small_enough() -> None:
    # Limits for 3 tests: 0.05/3 = 0.0167, 0.05/2 = 0.025, 0.05/1 = 0.05
    assert count_holm_passes([0.04, 0.001, 0.02]) == 3


def test_holm_stops_at_the_first_failure() -> None:
    # 0.03 fails its limit of 0.025, so 0.04 is not tested any more
    assert count_holm_passes([0.001, 0.03, 0.04]) == 1


def test_holm_makes_it_harder_to_pass() -> None:
    assert chance_safe_after_holm(3000, rounds=1000) < chance_safe(3000)
