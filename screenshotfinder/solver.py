"""Runs the native coordinate solver (screenshotfinder-solve)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def solver_path() -> str:
    for p in (
        os.environ.get("SCREENSHOTFINDER_SOLVER"),
        shutil.which("screenshotfinder-solve"),
        os.path.join(HERE, "..", "core", "target", "release", "screenshotfinder-solve"),
        "/usr/lib/screenshotfinder/screenshotfinder-solve",
    ):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError("screenshotfinder-solve not found (build it with `cargo build --release` in core/)")


WORLD = {"x_min": -30_000_000, "x_max": 30_000_000, "y_min": -64, "y_max": 320, "z_min": -30_000_000, "z_max": 30_000_000}


def solve(algo: str, textures: list[dict], offsets: list[dict], region: dict | None = None, limit: int = 1000) -> dict:
    query = {"algo": algo, "region": region or WORLD, "textures": textures, "offsets": offsets, "limit": limit}
    r = subprocess.run([solver_path()], input=json.dumps(query), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return json.loads(r.stdout)


def algo_for_version(v: str) -> str:
    """Mirror of Algo::for_version in core/src/rng.rs."""
    parts = [int(p) if p.isdigit() else 0 for p in v.replace("-", ".").split(".")[:3]] + [0, 0, 0]
    major, minor, patch = parts[:3]
    if major >= 2:
        return "next-int"
    if minor <= 12:
        return "legacy"
    if minor <= 20 or (minor == 21 and patch <= 1):
        return "next-long"
    return "next-int"
