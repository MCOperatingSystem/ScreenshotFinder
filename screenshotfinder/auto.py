"""The fully automatic path: screenshot in, candidate coordinates out."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assets import Assets
from .camera_estimate import estimate
from .ground import Plane, TopLibrary, fit_plane, plane_heights, refine
from .plants import measure
from .rebuild import rebuild
from .solver import WORLD, solve

# Without plant offsets only a box can be searched; this is the box when none is given.
DEFAULT_BOX = 2000


@dataclass
class Candidate:
    eye: tuple                 # player eye position in the world
    yaw: float
    pitch: float
    fov: float
    expected_false_matches: float
    clues: int
    plants: int = 0


@dataclass
class FindResult:
    candidates: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def find(img, assets: Assets, algo: str, region: dict | None = None, fov: float | None = None,
         library: TopLibrary | None = None, progress=lambda msg: None, plants: bool = True,
         y_range: tuple = (-64, 320), debug_dir: str | None = None) -> FindResult:
    """`region` limits the search box; None means the whole world when enough
    plant offsets are seen, else DEFAULT_BOX blocks around 0, 0.
    `debug_dir` saves the verify view (see debug.py) there."""
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    out = FindResult()
    rec = None
    if debug_dir:
        from .debug import Recorder

        rec = Recorder(debug_dir, img)

    def note(msg):
        out.notes.append(msg)
        if rec:
            rec.note(msg)

    progress("Finding the camera angle")
    try:
        ang = estimate(img, fov=fov)
    except ValueError as e:
        note(f"camera: {e}")
        return out
    note(f"camera: yaw {ang.yaw:.2f} (+ k*90), pitch {ang.pitch:.2f}, fov {ang.fov:.1f}")
    if rec:
        rec.angles(ang.yaw, ang.pitch, ang.fov)
    progress("Finding flat ground")
    planes = plane_heights(img, ang.yaw, ang.pitch, ang.fov)
    note("flat surfaces (eye height above them): " + ", ".join(f"{p.height:.2f} (strength {p.strength:.3f})" for p in planes))
    if not planes:
        note("no flat ground with sharp textures found")
        return out
    lib = library or TopLibrary(assets)
    for plane in planes[:3]:
        progress(f"Fitting the block grid {plane.height:.2f} blocks below the eye")
        yaw, pitch, fv, H, _ = refine(img, ang.yaw, ang.pitch, ang.fov, plane.height, fit_fov=fov is None)
        note(f"surface {H:.3f} below the eye; refined yaw {yaw:.2f}, pitch {pitch:.2f}, fov {fv:.1f}")
        for fit in fit_plane(img, yaw, pitch, fv, Plane(H, 0, 0, 0), lib):
            tag = f"h{H:.2f}-yaw{fit.camera.yaw % 360:.0f}"
            if rec and rec.grid_drawn < 6:
                rec.grid(fit.camera, fit.blocks, tag)
            if len(fit.blocks) < 6:
                note(f"{tag}: only {len(fit.blocks)} block tops recognised (grid score {fit.score:.2f}), skipped")
                continue
            rb = rebuild(img, fit.camera, fit.blocks, assets, only_faces=("up",))
            if len(rb.textures) < 6 or rb.verify_score < 0.7:
                note(f"{tag}: rebuild check failed ({len(rb.textures)} verified tops, scene match {rb.verify_score:.2f})")
                if rec:
                    rec.rebuild(fit.camera, rb, [], assets, tag)
                continue
            o = rb.origin
            offsets = []
            if plants:
                progress(f"Measuring plant offsets (yaw {fit.camera.yaw:.1f})")
                found = measure(img, fit.camera, fit.blocks, assets, library=lib)
                for c in found:
                    offsets.append({"dx": c["dx"] - o[0], "dz": c["dz"] - o[2], "x": c["x"], "y": c["y"], "z": c["z"],
                                    "label": c["label"]})
            if rec:
                rec.rebuild(fit.camera, rb, found if plants else [], assets, tag)
            box = region
            if box is None:
                if len(offsets) >= 5:
                    box = dict(WORLD, y_min=y_range[0], y_max=y_range[1])
                else:
                    box = {"x_min": -DEFAULT_BOX, "x_max": DEFAULT_BOX, "y_min": y_range[0], "y_max": y_range[1],
                           "z_min": -DEFAULT_BOX, "z_max": DEFAULT_BOX}
            where = "the whole world" if box["x_max"] - box["x_min"] > 1_000_000 else "the search box"
            progress(f"Searching {where} ({len(rb.textures)} blocks, {len(offsets)} plants, yaw {fit.camera.yaw:.1f})")
            res = solve(algo, rb.textures, offsets, box)
            note(f"{tag}: searched {where} with {len(rb.textures)} blocks and {len(offsets)} plants: "
                 f"{len(res['hits'])} matches (expected by chance {res['expected_false_matches']:.3g})")
            for hit in res["hits"]:
                eye = (hit["x"] - o[0] + fit.camera.x, hit["y"] - o[1] + fit.camera.y, hit["z"] - o[2] + fit.camera.z)
                yaw = (fit.camera.yaw + 180) % 360 - 180
                out.candidates.append(Candidate(eye, yaw, pitch, fv, res["expected_false_matches"], len(rb.textures), len(offsets)))
        if out.candidates:
            break
    return out
