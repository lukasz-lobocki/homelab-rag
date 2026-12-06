"""Fixtures shared by the tests.

Nothing here reaches a database, a source system or the inference server: the
suite runs on any machine that has the application's dependencies plus pytest.
"""

from __future__ import annotations

import os

import pytest

from rag.config import Settings


@pytest.fixture
def clean_env(monkeypatch):
    """Empty the environment, optionally filling it with the given values.

    Settings are read from the environment only, so a test that does not want a
    developer's stray variable must start from nothing. Call the returned
    function again to change the variables before rebuilding Settings.
    """

    def configure(**values: object) -> None:
        monkeypatch.setattr(os, "environ", {key: str(value) for key, value in values.items()})

    configure()
    return configure


@pytest.fixture
def settings(clean_env) -> Settings:
    """Settings with exactly the defaults the shipped containers get."""
    return Settings.from_env()


@pytest.fixture
def make_settings(clean_env):
    """Build Settings from an environment of just the given variables."""

    def build(**variables: object) -> Settings:
        clean_env(**variables)
        return Settings.from_env()

    return build
