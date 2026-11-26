"""Python helpers for VecLite, an approximate nearest-neighbor search extension for SQLite.

Typical use::

    import sqlite3, veclite

    db = sqlite3.connect("app.db")
    veclite.load(db)
    db.execute("CREATE VIRTUAL TABLE docs USING veclite(embedding float[3], title text)")
    db.execute("INSERT INTO docs(embedding, title) VALUES (?, ?)",
               (veclite.serialize_float32([0.1, 0.2, 0.3]), "hello"))
    db.execute("SELECT rowid, distance FROM docs WHERE embedding MATCH ? AND k = 5",
               (veclite.serialize_float32([0.1, 0.2, 0.3]),)).fetchall()
"""

from __future__ import annotations

import os
import sqlite3
import struct
import sys
from array import array
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Union

__all__ = [
    "__version__",
    "ENTRYPOINT",
    "LIBRARY_NAME",
    "load",
    "loadable_path",
    "serialize_float32",
    "deserialize_float32",
]

__version__ = "0.1.0"

#: Name of the extension's init function (sqlite3_<name>_init).
ENTRYPOINT = "sqlite3_veclite_init"


def _library_name() -> str:
    if sys.platform == "win32":
        return "veclite.dll"
    if sys.platform == "darwin":
        return "veclite.dylib"
    return "veclite.so"


#: File name of the shared library for the current platform.
LIBRARY_NAME = _library_name()

_PACKAGE_DIR = Path(__file__).resolve().parent
# python/veclite/__init__.py -> repository root (only meaningful in a source checkout).
_REPO_ROOT = _PACKAGE_DIR.parent.parent


def _candidates() -> List[Path]:
    """Places searched for the shared library, in priority order (after VECLITE_LIB)."""
    out = [_PACKAGE_DIR / LIBRARY_NAME]
    build = _REPO_ROOT / "build"
    out += [build / LIBRARY_NAME, build / "Release" / LIBRARY_NAME, build / "RelWithDebInfo" / LIBRARY_NAME]
    return out


def loadable_path() -> str:
    """Return the path of the VecLite shared library.

    Resolution order:

    1. the ``VECLITE_LIB`` environment variable, if set (used verbatim);
    2. the library bundled next to this package (wheel installs);
    3. the repository's ``build/`` directory (development checkouts).

    Raises ``FileNotFoundError`` if no library can be found.
    """
    env = os.environ.get("VECLITE_LIB")
    if env:
        return env
    for p in _candidates():
        if p.is_file():
            return str(p)
    searched = ", ".join(str(p) for p in _candidates())
    raise FileNotFoundError(
        f"VecLite shared library {LIBRARY_NAME} not found (searched: {searched}). "
        "Build it with CMake or set VECLITE_LIB to its path."
    )


def load(conn: sqlite3.Connection, path: Union[str, os.PathLike, None] = None) -> None:
    """Load the VecLite extension into ``conn``.

    Extension loading is enabled only for the duration of the call and is
    disabled again afterwards, even if loading fails.
    """
    lib = os.fspath(path) if path is not None else loadable_path()
    conn.enable_load_extension(True)
    try:
        if sys.version_info >= (3, 12):
            conn.load_extension(lib, entrypoint=ENTRYPOINT)
        else:  # pragma: no cover - older Pythons derive the entry point from the file name
            conn.load_extension(lib)
    finally:
        conn.enable_load_extension(False)


def _as_float_list(vec: Any) -> Sequence[float]:
    if isinstance(vec, (bytes, bytearray, memoryview, str)):
        raise TypeError("expected a sequence of numbers, not bytes or str")
    return vec  # type: ignore[no-any-return]


def serialize_float32(vec: Union[Sequence[float], Iterable[float], Any]) -> bytes:
    """Encode a vector as little-endian float32 bytes (the BLOB format VecLite stores).

    Accepts lists, tuples, any iterable of numbers, and one-dimensional numpy arrays.
    """
    if hasattr(vec, "__array__") and not isinstance(vec, (list, tuple)):
        import numpy as np  # only needed when a numpy-like object is passed

        a = np.asarray(vec)
        if a.ndim != 1:
            raise ValueError(f"expected a 1-D vector, got an array with shape {a.shape}")
        return a.astype("<f4", copy=False).tobytes()
    vals = _as_float_list(vec)
    try:
        arr = array("f", vals)
    except TypeError as e:
        raise TypeError(f"vector elements must be numbers: {e}") from None
    if sys.byteorder != "little":  # pragma: no cover
        arr.byteswap()
    return arr.tobytes()


def deserialize_float32(blob: Union[bytes, bytearray, memoryview]) -> List[float]:
    """Decode little-endian float32 bytes into a list of Python floats."""
    b = bytes(blob)
    if len(b) % 4 != 0:
        raise ValueError(f"float32 blob length must be a multiple of 4, got {len(b)}")
    return list(struct.unpack(f"<{len(b) // 4}f", b))
