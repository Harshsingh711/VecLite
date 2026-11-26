from __future__ import annotations

import sqlite3
from typing import Callable, List, Tuple

import numpy as np
import pytest

import veclite
from vl_util import connect

_TIMINGS: List[Tuple[str, str]] = []


@pytest.fixture(scope="session")
def lib_path() -> str:
    return veclite.loadable_path()


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / "test.db")


@pytest.fixture
def open_db() -> Callable[..., sqlite3.Connection]:
    """Factory: open_db(path, **kw) -> connection with VecLite loaded; closed at teardown."""
    opened: List[sqlite3.Connection] = []

    def _open(path: str = ":memory:", **kw) -> sqlite3.Connection:
        c = connect(path, **kw)
        opened.append(c)
        return c

    yield _open
    for c in opened:
        try:
            c.close()
        except Exception:
            pass


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def report_timing():
    """report_timing(label, text): printed in the terminal summary."""

    def _rep(label: str, text: str) -> None:
        _TIMINGS.append((label, text))
        print(f"[timing] {label}: {text}")

    return _rep


def pytest_terminal_summary(terminalreporter):
    if _TIMINGS:
        terminalreporter.section("veclite timings")
        for label, text in _TIMINGS:
            terminalreporter.write_line(f"{label}: {text}")
