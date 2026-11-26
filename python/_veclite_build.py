"""PEP 517 build backend for the veclite wheel.

Thin wrapper around ``setuptools.build_meta``. The package contains no Python
extension modules, but it bundles a prebuilt native library
(``veclite.dll`` / ``.so`` / ``.dylib``), so the wheel must be platform
specific. It is tagged ``py3-none-<platform>``: the library talks only to
SQLite, not to the Python C API, so any CPython 3 on that platform can use it.

Copy the library into ``python/veclite/`` first (``scripts/build_python.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import setuptools.dist
from setuptools import build_meta as _orig
from setuptools.build_meta import *  # noqa: F401,F403  (re-export the PEP 517 hooks)

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # setuptools < 70.1
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore[no-redef]

_LIB = {"win32": "veclite.dll", "darwin": "veclite.dylib"}.get(sys.platform, "veclite.so")
_PKG = Path(__file__).resolve().parent / "veclite"

# Keep setuptools' scratch space out of the repo's CMake build/ directory.
from setuptools.command.build import build as _build  # noqa: E402

_orig_build_init = _build.initialize_options


def _build_init(self):  # type: ignore[no-untyped-def]
    _orig_build_init(self)
    self.build_base = str(Path(__file__).resolve().parent / "build")


_build.initialize_options = _build_init  # type: ignore[method-assign]

_orig_bdist_init = _bdist_wheel.initialize_options


def _bdist_init(self):  # type: ignore[no-untyped-def]
    _orig_bdist_init(self)
    self.bdist_dir = str(Path(__file__).resolve().parent / "build" / "bdist")


_bdist_wheel.initialize_options = _bdist_init  # type: ignore[method-assign]

# Mark the distribution as non-pure so bdist_wheel emits a platform tag.
setuptools.dist.Distribution.has_ext_modules = lambda self: True  # type: ignore[method-assign]

_orig_get_tag = _bdist_wheel.get_tag


def _get_tag(self):  # type: ignore[no-untyped-def]
    _, _, plat = _orig_get_tag(self)
    return "py3", "none", plat


_bdist_wheel.get_tag = _get_tag  # type: ignore[method-assign]


def _require_library() -> None:
    if not (_PKG / _LIB).is_file():
        raise RuntimeError(
            f"{_PKG / _LIB} is missing. Build the C++ extension and run "
            "'python scripts/build_python.py --build-dir <cmake build dir>' before building the wheel."
        )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):  # type: ignore[no-untyped-def]
    _require_library()
    return _orig.build_wheel(wheel_directory, config_settings, metadata_directory)
