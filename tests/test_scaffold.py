"""Sanity test confirming package scaffold imports cleanly."""

import groundcheck


def test_package_version() -> None:
    assert groundcheck.__version__ == "0.1.0"
