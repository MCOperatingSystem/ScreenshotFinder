"""Command line for ScreenshotFinder.

  screenshotfinder blocks   [--version V]                list blocks with random variants
  screenshotfinder rebuild  SCENE.json SHOT.png [--solve] rebuild a scene, check it, find coordinates
  screenshotfinder solve    QUERY.json                    run the coordinate solver on a query

A scene file describes the camera and the blocks (see README). Finding the
camera and blocks automatically from the picture alone is the next stage.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image

from .assets import Assets, find_client_jar
from .geometry import Camera
from .rebuild import rebuild
from .solver import WORLD, algo_for_version, solve
from .variants import all_random_blocks


def _assets(version: str) -> Assets:
    return Assets(find_client_jar(version))


def cmd_blocks(a):
    for b, states in all_random_blocks(_assets(a.version)).items():
        print(b, *(s for s in states if s))


def cmd_rebuild(a):
    scene = json.load(open(a.scene))
    version = scene.get("version", a.version)
    cam = Camera(**scene["camera"])
    blocks = {}
    for entry in scene["blocks"]:
        pos = tuple(entry["pos"])
        blocks[pos] = entry["block"] if "state" not in entry else (entry["block"], entry["state"])
    img = np.asarray(Image.open(a.image).convert("RGB"))
    if img.shape[1] != cam.width or img.shape[0] != cam.height:
        sys.exit(f"screenshot is {img.shape[1]}x{img.shape[0]} but the camera says {cam.width}x{cam.height}")
    rb = rebuild(img, cam, blocks, _assets(version))
    ok = [f for f in rb.faces if f.accepted]
    print(f"{len(ok)} of {len(rb.faces)} faces recognised and verified, scene match {rb.verify_score:.3f}", file=sys.stderr)
    out = {"origin": rb.origin, "textures": rb.textures,
           "faces": [f.__dict__ for f in rb.faces]}
    if a.solve:
        region = scene.get("region", WORLD)
        res = solve(scene.get("algo") or algo_for_version(version), rb.textures, scene.get("offsets", []), region)
        o = rb.origin
        # Hits are where the origin block is; shift to the scene's own (0,0,0).
        res["scene_zero"] = [{"x": h["x"] - o[0], "y": h["y"] - o[1], "z": h["z"] - o[2]} for h in res["hits"]]
        out["result"] = res
    json.dump(out, sys.stdout, indent=2, default=list)
    print()


def cmd_solve(a):
    q = json.load(open(a.query))
    print(json.dumps(solve(q["algo"], q.get("textures", []), q.get("offsets", []), q.get("region"), q.get("limit", 1000)), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="screenshotfinder", description="Find where a Minecraft screenshot was taken.")
    p.add_argument("--version", default="latest", help="Minecraft version whose textures to use (default: latest release)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("blocks").set_defaults(fn=cmd_blocks)
    r = sub.add_parser("rebuild")
    r.add_argument("scene")
    r.add_argument("image")
    r.add_argument("--solve", action="store_true")
    r.set_defaults(fn=cmd_rebuild)
    s = sub.add_parser("solve")
    s.add_argument("query")
    s.set_defaults(fn=cmd_solve)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
