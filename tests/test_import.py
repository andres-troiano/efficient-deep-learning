"""Smoke tests for the importable public package."""

import efficient_deep_learning


def test_package_imports_without_optional_stack() -> None:
    assert efficient_deep_learning.__version__ == "0.1.0"
    assert efficient_deep_learning.__doc__
