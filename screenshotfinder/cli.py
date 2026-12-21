"""Command line for ScreenshotFinder.

  screenshotfinder find     SHOT.png [--fov 70] [--range 2000]   fully automatic
  screenshotfinder blocks   [--version V]                list blocks with random variants
  screenshotfinder rebuild  SCENE.json SHOT.png [--solve] rebuild a scene, check it, find coordinates
  screenshotfinder solve    QUERY.json                    run the coordinate solver on a query

`find` works from the picture alone. `rebuild` takes a scene file that
describes the camera and the blocks by hand (see README).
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


def cmd_find(a):
    from .auto import find

    version = a.version
    assets = _assets(version)
    if version == "latest":
        import os

        version = os.path.basename(assets.zip.filename).removesuffix(".jar")
    algo = a.algo or algo_for_version(version)
    region = None
    if a.range is not None:
        cx, cz = (int(v) for v in a.center.split(","))
        region = {"x_min": cx - a.range, "x_max": cx + a.range, "y_min": a.y_min, "y_max": a.y_max,
                  "z_min": cz - a.range, "z_max": cz + a.range}
    img = np.asarray(Image.open(a.image).convert("RGB"))
    res = find(img, assets, algo, region, fov=a.fov, progress=lambda m: print(m, file=sys.stderr),
               y_range=(a.y_min, a.y_max), debug_dir=a.debug)
    if a.debug:
        print(f"Verify view saved in {a.debug}", file=sys.stderr)
    for n in res.notes:
        print(n, file=sys.stderr)
    if not res.candidates:
        print("No location found. Try a wider --range, the right --version, or a screenshot "
              "with more flat ground close to the camera.", file=sys.stderr)
        sys.exit(2)
    for c in res.candidates:
        x, y, z = c.eye
        if c.tag == "screen":
            print(f"/tp @s {x:.2f} {y - 1.62:.2f} {z:.2f}   (read from the screen, not checked against the blocks)")
            continue
        print(f"/tp @s {x:.2f} {y - 1.62:.2f} {z:.2f} {c.yaw:.1f} {c.pitch:.1f}"
              f"   (from {c.clues} blocks"
              + (f" ({c.misses} not fitting)" if c.misses else "")
              + f" and {c.plants} plants, expected false matches {c.expected_false_matches:.3g})")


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
    f = sub.add_parser("find", help="find coordinates from a screenshot alone")
    f.add_argument("image")
    f.add_argument("--fov", type=float, default=None, help="vertical FOV from video settings (found automatically if left out)")
    f.add_argument("--range", type=int, default=None,
                   help="search only this many blocks around --center (default: the whole world when 5+ plants "
                        "are seen, else 2000)")
    f.add_argument("--center", default="0,0", help="x,z to search around (default 0,0)")
    f.add_argument("--y-min", type=int, default=-64)
    f.add_argument("--y-max", type=int, default=320)
    f.add_argument("--debug", metavar="DIR", default=None,
                   help="save the verify view (what each step saw, and a 3D drawing of the rebuild) in DIR")
    f.add_argument("--algo", default=None, help="variant picker; picked from --version when left out")
    f.set_defaults(fn=cmd_find)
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
