"""Check that design.py lists exactly the runs and comparisons we planned."""

from rag_passage_order.design import (
    CACHE_FRIENDLY_ORDERS,
    CHECK_MODEL,
    CORRECT_PLACE,
    DATASETS,
    MAIN_MODELS,
    SQUAD,
    Condition,
    all_runs,
    count_answers,
    main_comparisons,
)


def test_both_datasets_use_3000_questions() -> None:
    assert [dataset.questions for dataset in DATASETS] == [3000, 3000]


def test_hardest_setting_has_ten_passages_in_both_datasets() -> None:
    assert [d.correct_passages + d.hardest for d in DATASETS] == [10, 10]


def test_there_are_twelve_different_main_comparisons() -> None:
    assert len(main_comparisons()) == 12
    assert len(set(main_comparisons())) == 12


def test_main_comparisons_change_only_the_order() -> None:
    for pair in main_comparisons():
        assert pair.tested.model == pair.normal.model
        assert pair.tested.dataset == pair.normal.dataset
        assert pair.tested.irrelevant == pair.normal.irrelevant == pair.tested.dataset.hardest
        assert pair.tested.condition in CACHE_FRIENDLY_ORDERS
        assert pair.normal.condition == Condition.NORMAL


def test_every_main_comparison_has_both_of_its_runs() -> None:
    runs = set(all_runs())
    for pair in main_comparisons():
        assert {pair.tested, pair.normal} <= runs


def test_no_run_is_listed_twice() -> None:
    assert len(all_runs()) == len(set(all_runs()))


def test_without_irrelevant_passages_only_normal_order_is_run() -> None:
    conditions = {run.condition for run in all_runs() if run.irrelevant == 0}
    assert conditions == {Condition.NORMAL, Condition.NO_PASSAGES}


def test_newer_model_runs_only_in_the_hardest_setting() -> None:
    runs = [run for run in all_runs() if run.model == CHECK_MODEL]
    assert len(runs) == 8  # 2 datasets x 4 orders
    assert all(run.irrelevant == run.dataset.hardest for run in runs)


def test_position_control_uses_only_squad() -> None:
    runs = [run for run in all_runs() if run.condition in CORRECT_PLACE]
    assert len(runs) == 9  # 3 models x 3 places
    assert all(run.dataset == SQUAD for run in runs)


def test_number_of_answers() -> None:
    for model in MAIN_MODELS:
        assert count_answers([run for run in all_runs() if run.model == model]) == 75_000
    assert count_answers(all_runs()) == 249_000
