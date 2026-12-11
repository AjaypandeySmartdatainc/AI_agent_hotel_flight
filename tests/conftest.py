"""Pytest fixtures ensuring isolated per-test SQLite databases."""

from pathlib import Path

import pytest

from agent.db import reset_database_cache


@pytest.fixture(autouse=True)
def isolated_sqlite_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point BOOKING_DB_PATH to a clean temporary SQLite file for each test."""
    reset_database_cache()
    db_file = tmp_path / "test_booking_agent.db"
    monkeypatch.setenv("BOOKING_DB_PATH", str(db_file))
    yield db_file
    reset_database_cache()
