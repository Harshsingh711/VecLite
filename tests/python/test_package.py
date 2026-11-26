"""The veclite Python package: library resolution, loading, (de)serialization."""

from __future__ import annotations

import math
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

import veclite


def test_version_matches_extension(conn):
    assert veclite.__version__ == conn.execute("SELECT veclite_version()").fetchone()[0]


def test_simd_reported(conn):
    assert conn.execute("SELECT veclite_simd()").fetchone()[0] in ("avx2", "neon", "scalar")


def test_loadable_path_exists(lib_path):
    p = Path(lib_path)
    assert p.is_file()
    assert p.name == veclite.LIBRARY_NAME


def test_loadable_path_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "custom" / "veclite.dll"
    monkeypatch.setenv("VECLITE_LIB", str(fake))
    assert veclite.loadable_path() == str(fake)


def test_loadable_path_prefers_bundled(monkeypatch):
    monkeypatch.delenv("VECLITE_LIB", raising=False)
    bundled = Path(veclite.__file__).parent / veclite.LIBRARY_NAME
    if not bundled.is_file():
        pytest.skip("no bundled library (run scripts/build_python.py)")
    assert Path(veclite.loadable_path()) == bundled


def test_loadable_path_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("VECLITE_LIB", raising=False)
    monkeypatch.setattr(veclite, "_candidates", lambda: [tmp_path / "nope.dll"])
    with pytest.raises(FileNotFoundError, match="VECLITE_LIB"):
        veclite.loadable_path()


def test_load_disables_extension_loading_again(lib_path):
    c = sqlite3.connect(":memory:")
    veclite.load(c)
    assert c.execute("SELECT veclite_version()").fetchone()[0] == veclite.__version__
    # load_extension() must be disabled again after veclite.load().
    with pytest.raises(sqlite3.OperationalError):
        c.load_extension(lib_path)
    c.close()


def test_load_disables_even_on_failure(tmp_path, lib_path):
    c = sqlite3.connect(":memory:")
    with pytest.raises(sqlite3.OperationalError):
        veclite.load(c, tmp_path / "does_not_exist.dll")
    with pytest.raises(sqlite3.OperationalError):
        c.load_extension(lib_path)
    c.close()


def test_load_with_env_var(monkeypatch, lib_path):
    monkeypatch.setenv("VECLITE_LIB", lib_path)
    c = sqlite3.connect(":memory:")
    veclite.load(c)
    assert c.execute("SELECT veclite_version()").fetchone()[0]
    c.close()


def test_load_twice_is_harmless(conn):
    veclite.load(conn)
    conn.execute("CREATE VIRTUAL TABLE t USING veclite(embedding float[2])")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[1,2]')")
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


@pytest.mark.parametrize(
    "vec",
    [
        [1.0, -2.5, 3.25],
        (1, 2, 3),
        np.array([1.0, -2.5, 3.25], dtype=np.float64),
        np.array([1.0, -2.5, 3.25], dtype=np.float32),
        np.array([1.0, -2.5, 3.25], dtype=">f4"),  # big-endian input is converted
        range(3),
    ],
)
def test_serialize_roundtrip(vec):
    b = veclite.serialize_float32(vec)
    expected = [float(x) for x in vec]
    assert isinstance(b, bytes)
    assert len(b) == 12
    assert b == struct.pack("<3f", *expected)
    assert veclite.deserialize_float32(b) == expected


def test_serialize_rounds_to_float32():
    b = veclite.serialize_float32([0.1])
    assert veclite.deserialize_float32(b)[0] == float(np.float32(0.1))


def test_serialize_rejects_bad_input():
    with pytest.raises(TypeError):
        veclite.serialize_float32(b"\x00\x00\x80\x3f")
    with pytest.raises(TypeError):
        veclite.serialize_float32("[1,2]")
    with pytest.raises(TypeError):
        veclite.serialize_float32([1, "x"])
    with pytest.raises(ValueError):
        veclite.serialize_float32(np.zeros((2, 2)))


def test_deserialize_rejects_bad_length():
    with pytest.raises(ValueError):
        veclite.deserialize_float32(b"\x00\x00\x00")


def test_deserialize_accepts_memoryview_and_special_values():
    b = struct.pack("<2f", math.inf, -0.0)
    assert veclite.deserialize_float32(memoryview(b)) == [math.inf, -0.0]
    assert veclite.deserialize_float32(b"") == []


def test_serialized_blob_matches_extension(conn):
    v = [0.5, -1.25, 3.0]
    j = conn.execute("SELECT veclite_to_json(?)", (veclite.serialize_float32(v),)).fetchone()[0]
    assert [float(x) for x in j.strip("[]").split(",")] == v
    b = conn.execute("SELECT veclite_from_json('[0.5, -1.25, 3.0]')").fetchone()[0]
    assert b == veclite.serialize_float32(v)


def test_py_typed_marker():
    assert (Path(veclite.__file__).parent / "py.typed").is_file()
