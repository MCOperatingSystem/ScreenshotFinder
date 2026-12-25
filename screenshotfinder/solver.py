"""Runs the native coordinate solver (screenshotfinder-solve)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = ".exe" if os.name == "nt" else ""


def solver_path() -> str:
    for p in (
        os.environ.get("SCREENSHOTFINDER_SOLVER"),
        shutil.which("screenshotfinder-solve"),
        os.path.join(HERE, "..", "core", "target", "release", "screenshotfinder-solve" + EXE),
        "/usr/lib/screenshotfinder/screenshotfinder-solve",
    ):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError("screenshotfinder-solve not found (build it with `cargo build --release` in core/)")


WORLD = {"x_min": -30_000_000, "x_max": 30_000_000, "y_min": -64, "y_max": 320, "z_min": -30_000_000, "z_max": 30_000_000}


def solve(algo: str, textures: list[dict], offsets: list[dict], region: dict | None = None, limit: int = 1000,
          max_misses: int = 0) -> dict:
    query = {"algo": algo, "region": region or WORLD, "textures": textures, "offsets": offsets, "limit": limit,
             "max_misses": max_misses}
    r = subprocess.run([solver_path()], input=json.dumps(query), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    res = json.loads(r.stdout)
    res["log"] = r.stderr.strip()
    return res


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


def chance_matches(textures: list[dict], region: dict, max_misses: int) -> float:
    """Places in `region` expected to fit the texture clues by chance, allowing
    `max_misses` of them to disagree (same estimate as the solver's)."""
    dist = [1.0]
    for t in textures:
        w = t["weights"]
        p = sum(w[i] for i in t["allowed"] if i < len(w)) / max(sum(w), 1)
        nxt = [0.0] * (len(dist) + 1)
        for j, pj in enumerate(dist):
            nxt[j] += pj * p
            nxt[j + 1] += pj * (1 - p)
        dist = nxt[:max_misses + 1]
    vol = ((region["x_max"] - region["x_min"] + 1) * (region["y_max"] - region["y_min"] + 1)
           * (region["z_max"] - region["z_min"] + 1))
    return vol * sum(dist)
