#!/usr/bin/env python3
"""Copy the built VecLite shared library into the Python package and optionally build a wheel.

Usage:
    python scripts/build_python.py                       # copy from ./build
    python scripts/build_python.py --build-dir build-py  # copy from another CMake build dir
    python scripts/build_python.py --wheel               # copy, then build python/dist/*.whl

The wheel is platform specific (py3-none-<platform>) and bundles the library.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "python" / "veclite"
LIB = {"win32": "veclite.dll", "darwin": "veclite.dylib"}.get(sys.platform, "veclite.so")


def find_library(build_dir: Path) -> Path:
    for sub in ("", "Release", "RelWithDebInfo", "MinSizeRel", "Debug"):
        p = build_dir / sub / LIB
        if p.is_file():
            return p
    raise SystemExit(f"error: {LIB} not found in {build_dir} (build the 'veclite' CMake target first)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", default=str(ROOT / "build"), help="CMake build directory (default: build)")
    ap.add_argument("--wheel", action="store_true", help="build a wheel into --outdir after copying")
    ap.add_argument("--outdir", default=str(ROOT / "python" / "dist"), help="wheel output directory (default: python/dist)")
    ap.add_argument("--no-isolation", action="store_true", help="pass --no-isolation to python -m build")
    args = ap.parse_args()

    src = find_library(Path(args.build_dir).resolve())
    dst = PKG / LIB
    shutil.copy2(src, dst)
    print(f"copied {src} -> {dst}")

    if args.wheel:
        cmd = [sys.executable, "-m", "build", "--wheel", "--outdir", args.outdir, str(ROOT)]
        if args.no_isolation:
            cmd.insert(4, "--no-isolation")
        print("+", " ".join(cmd))
        return subprocess.call(cmd, cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
