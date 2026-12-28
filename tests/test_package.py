"""Check that the package is installed. If this fails, run: pip install -e ".[dev]" """

from importlib.metadata import version

import rag_passage_order


def test_package_can_be_imported() -> None:
    assert rag_passage_order.__doc__


def test_package_is_installed_with_a_version() -> None:
    assert version("rag-passage-order")
