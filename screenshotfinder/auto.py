"""The fully automatic path: screenshot in, candidate coordinates out."""

from __future__ import annotations

from dataclasses import dataclass, field

import os

import numpy as np

from .assets import Assets
from .camera_estimate import estimate, top_down
from .ground import Plane, TopLibrary, _edges, _resultant, _surface_edges, fit_plane, plane_heights, refine
from .plants import measure
from .rebuild import rebuild
from .solver import WORLD, chance_matches, solve
from .debug import block_map
from .prep import prepare
from .ground import GroundFit
from .texels import KNOWN, MORE, adjust_to_texels, camera_from_surface, fov_from_blocks, patterns, read_without_camera, turned
from .texels import read_tops as read_texels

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
    misses: int = 0            # texture clues that disagree here (misread faces)
    tag: str = ""              # which reading found it (a key of FindResult.maps)


@dataclass
class FindResult:
    candidates: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    maps: dict = field(default_factory=dict)   # tag -> top-down map (PIL image) of the blocks read


PICKER_VERSIONS = {"legacy": "1.12.2 or older", "next-long": "1.13 to 1.21.1", "next-int": "1.21.2 or newer"}


def _fov_from_texels(img, progress):
    """Camera angles with the FOV the picture shows.

    The vanishing points barely depend on the FOV when the camera faces along
    a block axis, but the ground's texels are square: only the right FOV makes
    the 1/16-block rhythm agree across and along the view at one eye height.
    """
    edges = _edges(img)
    hs = np.exp(np.linspace(np.log(0.3), np.log(40.0), 2500))
    seen = {}

    def score(f):
        if f not in seen:
            ang = estimate(img, fov=f)
            ub, vb = _surface_edges(img, ang.yaw, ang.pitch, f, edges)
            s = 0.0
            if ub.size >= 30 and vb.size >= 30:
                s = float((np.abs(_resultant(ub, hs)) * np.abs(_resultant(vb, hs))).max())
            seen[f] = (s, ang)
        return seen[f][0]

    progress("Finding the field of view")
    best = max(range(30, 111, 10), key=score)
    for step in (5, 2.5, 1.25):
        best = max((best - step, best, best + step), key=lambda f: score(f) if 20 <= f <= 120 else -1)
    return seen[best][1]


def _tops_near(cam) -> range:
    """Heights of block tops worth reading for a camera: from the player's feet down."""
    top = int(np.floor(cam.y))
    return range(top - 12, top + 1)


def find(img, assets: Assets, algo: str, region: dict | None = None, fov: float | None = None,
         library: TopLibrary | None = None, progress=lambda msg: None, plants: bool = True,
         y_range: tuple = (-64, 320), debug_dir: str | None = None, more_hud: bool = False) -> FindResult:
    """`region` limits the search box; None means the whole world when enough
    plant offsets are seen, else DEFAULT_BOX blocks around 0, 0.
    `debug_dir` saves the verify view (see debug.py) there."""
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    # Most screenshots are of a Discord screenshare: cut the game picture out of
    # Discord's window and keep the HUD (hotbar, hearts, crosshair, chat) out of reading.
    full = img.shape[:2]
    original = img
    img, hud, (gx0, gy0) = prepare(img, more_hud)
    out = FindResult()
    rec = None
    if debug_dir:
        from .debug import Recorder

        rec = Recorder(debug_dir, img)

    def note(msg):
        out.notes.append(msg)
        if rec:
            rec.note(msg)

    if img.shape[:2] != full:
        note(f"game picture found at x {gx0}..{gx0 + img.shape[1]}, y {gy0}..{gy0 + img.shape[0]} of the screenshot "
             f"(Discord window or black bars cut off)")
    # Coordinates on screen (F3, a minimap mod): read them, keep their text out of the
    # reading, and search right there; the blocks then only have to confirm them.
    seen = None
    try:
        from scipy import ndimage

        from .prep import coordinates, read_text, text_scale_and_mask

        font = assets.zip.read("assets/minecraft/textures/font/ascii.png")
        seen = coordinates(read_text(img, font))
        g_txt, txt = text_scale_and_mask(img)
        if txt is not None:
            hud = hud | ndimage.binary_dilation(txt, iterations=3 * g_txt)
    except KeyError:
        pass
    if seen is not None:
        note(f"coordinates on screen: {seen[0]:g} {seen[1]:g} {seen[2]:g}")
        if region is None:
            sx, sy, sz = (int(np.floor(v)) for v in seen)
            region = {"x_min": sx - 64, "x_max": sx + 64, "z_min": sz - 64, "z_max": sz + 64,
                      "y_min": max(y_range[0], sy - 64), "y_max": min(y_range[1], sy + 8)}
    lib = library or TopLibrary(assets)
    pats = patterns(assets)                 # grass + stone: found without a camera
    tops_pats = patterns(assets, KNOWN + MORE)   # every randomly turned top, once the camera is known
    h_img, w_img = img.shape[:2]

    def straight_edges():
        """The older way: camera angles from straight edges, FOV from the texel rhythm."""
        nonlocal fov
        progress("Finding the camera angle")
        down = top_down(img, fov)
        if down:
            # Straight down at flat ground: no vanishing points, and the FOV can't be seen
            # (it only scales the eye height, which the solver doesn't use).
            ang, height = down
            fov = ang.fov
            note(f"camera: looking straight down, yaw {ang.yaw:.2f} (+ k*90); ground {height:.2f} below the eye "
                 f"at fov {ang.fov:.0f}")
            planes = [Plane(height, 0, 0, ang.score)]
        else:
            try:
                ang = estimate(img, fov=fov) if fov else _fov_from_texels(img, progress)
            except ValueError as e:
                note(f"camera: {e}")
                return None
            note(f"camera: yaw {ang.yaw:.2f} (+ k*90), pitch {ang.pitch:.2f}, fov {ang.fov:.1f}")
        if rec:
            rec.angles(ang.yaw, ang.pitch, ang.fov)
        if not down:
            progress("Finding flat ground")
            planes = plane_heights(img, ang.yaw, ang.pitch, ang.fov)
        note("flat surfaces (eye height above them): " + ", ".join(f"{p.height:.2f} (strength {p.strength:.3f})" for p in planes))
        if not planes:
            note("no flat ground with sharp textures found")
            return None
        return [(f"surface {p.height:.2f} below the eye", p, ang) for p in planes[:3]]

    jobs = []
    later = []      # (tag, fit, rebuild, origin) to try with plants once no turn fits

    def search(picker, job, use_plants=True, misses=0):
        tag, where, textures, offsets, box, fit, o = job
        offs = offsets if use_plants else []
        res = solve(picker, textures, offs, box, max_misses=misses)
        extra = f", up to {misses} not fitting" if misses else ""
        if "graphics card" in res.get("log", ""):
            note(f"{tag}: {res['log'].splitlines()[-1].removeprefix('screenshotfinder-solve: ')}")
        note(f"{tag}: searched {where} ({picker}) with {len(textures)} blocks{extra} and {len(offs)} plants: "
             f"{len(res['hits'])} matches (expected by chance {res['expected_false_matches']:.3g})")
        for hit in res["hits"]:
            eye = (hit["x"] - o[0] + fit.camera.x, hit["y"] - o[1] + fit.camera.y, hit["z"] - o[2] + fit.camera.z)
            yaw = (fit.camera.yaw + 180) % 360 - 180
            out.candidates.append(Candidate(eye, yaw, fit.camera.pitch, fit.camera.fov, res["expected_false_matches"],
                                            len(textures), len(offs), hit.get("misses", 0), tag))

    # First the colours alone: one-texel spots of grass and stone, the texels around
    # them looked up in the remembered rotations, block by block. The camera (with
    # its FOV) is worked out afterwards from the blocks found.
    from .gpu import card

    gpu = card()
    say = f"Using the graphics card: {gpu.name}" if gpu else "No usable graphics card found: using the processor only"
    progress(say)
    note(say)
    progress("Finding grass and stone blocks from their colours")
    surfaces = read_without_camera(img, assets, pats=pats, progress=progress, hidden=hud)
    if rec:
        rec.colours(surfaces, pats)
    cam0 = None
    if surfaces:
        fv = fov
        if fv is None:
            # every block found is a level square block top: only one FOV shows them all so
            first = camera_from_surface(surfaces[0], w_img, h_img)
            fv = fov_from_blocks(surfaces, w_img, h_img, first.fov if first else 70.0)
        if fv is not None:
            # A stone wall shows the same texels as a stone top: try the surface as a top
            # and as a wall, and keep the camera that reads the most block tops.
            hyps = camera_from_surface(surfaces[0], w_img, h_img, fv, walls=True) or []
            if len(hyps) > 1:
                progress(f"Checking whether the first surface is a top or a wall ({len(hyps)} ways)")
                counts = []
                for name, c in hyps:
                    got, _ = read_texels(img, c, assets, _tops_near(c), pats=tops_pats, hidden=hud)
                    counts.append(len(got))
                    note(f"first surface as {name}: camera pitch {c.pitch:.1f}, {len(got)} tops read")
                hyps = [hyps[int(np.argmax(counts))]]
            if hyps:
                cam0 = hyps[0][1]
    if cam0 is not None:
        note(f"blocks found from colours alone (no camera yet): {sum(len(s_.blocks) for s_ in surfaces)} tops on "
             f"{len(surfaces)} surfaces; camera from them: yaw {cam0.yaw % 90:.2f} (+ k*90), pitch {cam0.pitch:.2f}, "
             f"fov {cam0.fov:.1f}, eye {cam0.y:.2f} above the biggest surface")
        if rec:
            rec.angles(cam0.yaw, cam0.pitch, cam0.fov)
        stages = [("from colours", None, None)]
    else:
        note("no grass or stone texels found from colours alone; using straight edges instead")
        stages = None

    def fits_of(stage):
        label, plane, ang = stage
        if plane is None:
            return 0.0, [GroundFit(turned(cam0, k), {}, 0.0, k) for k in range(4)]
        progress(f"Fitting the block grid {plane.height:.2f} blocks below the eye")
        yaw, pitch, fv, H, _ = refine(img, ang.yaw, ang.pitch, ang.fov, plane.height, fit_fov=fov is None)
        note(f"surface {H:.3f} below the eye; refined yaw {yaw:.2f}, pitch {pitch:.2f}, fov {fv:.1f}")
        return H, fit_plane(img, yaw, pitch, fv, Plane(H, 0, 0, 0), lib)

    tried_edges = False
    while True:
        if stages is None:
            if tried_edges:
                break
            tried_edges = True
            stages = straight_edges()
            if not stages:
                break
        for stage in stages:
            H, fits = fits_of(stage)
            for fit in fits:
                tag = f"h{H:.2f}-yaw{fit.camera.yaw % 360:.0f}" if H else f"colours-yaw{fit.camera.yaw % 360:.0f}"
                per = {}
                for pos in fit.blocks:
                    per[pos[1] + 1] = per.get(pos[1] + 1, 0) + 1
                if len(per) > 1:
                    note(f"{tag}: block tops per height " + ", ".join(f"{k:+d}: {v}" for k, v in sorted(per.items())))
                # Read the grass and stone tops texel by texel from the grid found, on every
                # height around it; their texel borders also fine-tune the camera.
                progress(f"Reading block tops texel by texel (yaw {fit.camera.yaw:.1f})")
                ys = [p[1] + 1 for p in fit.blocks] or ([int(round(fit.camera.y - H))] if H else
                                                         [min(_tops_near(fit.camera)) + 3, max(_tops_near(fit.camera))])
                tops = range(min(ys) - 3, min(max(ys) + 4, int(np.floor(fit.camera.y)) + 1))
                read, _ = read_texels(img, fit.camera, assets, tops, pats=tops_pats, hidden=hud)
                corners_of = {}
                variants_read = {}
                if read:
                    cam2 = adjust_to_texels(fit.camera, read)
                    read2, _ = read_texels(img, cam2, assets, tops, pats=tops_pats, hidden=hud)
                    if len(read2) >= len(read):
                        read, fit.camera = read2, cam2
                    cols = {(x, z) for (x, _, z) in read}
                    # Grass and stone tops are only kept where they were read texel by texel:
                    # the coarse reading can put one on the wrong height (a floor block one
                    # level too low looks almost the same far away).
                    known = {pat.spec if isinstance(pat.spec, str) else pat.spec[0] for pat in tops_pats}
                    blocks = {p: b for p, b in fit.blocks.items() if (p[0], p[2]) not in cols
                              and (b if isinstance(b, str) else b[0]) not in known}
                    blocks.update({p: v[0] for p, v in read.items()})
                    fit.blocks = blocks
                    corners_of = {p: v[2] for p, v in read.items()}
                    variants_read = {p: v[1] for p, v in read.items()}
                    note(f"{tag}: {len(read)} randomly turned block tops read texel by texel; camera now yaw "
                         f"{fit.camera.yaw:.2f}, pitch {fit.camera.pitch:.2f}, fov {fit.camera.fov:.1f}")
                    per = {}
                    for pos in read:
                        per[pos[1] + 1] = per.get(pos[1] + 1, 0) + 1
                    if len(per) > 1:
                        note(f"{tag}: block tops per height " + ", ".join(f"{k:+d}: {v}" for k, v in sorted(per.items())))
                    if rec:
                        rec.texels(read, tag, fit.camera)
                if rec and rec.grid_drawn < 6 and fit.blocks:
                    rec.grid(fit.camera, fit.blocks, tag)
                if len(fit.blocks) < 6:
                    note(f"{tag}: only {len(fit.blocks)} block tops recognised (grid score {fit.score:.2f}), skipped")
                    continue
                under = {(x, y - d, z) for (x, y, z) in fit.blocks for d in range(1, 4)} - set(fit.blocks)
                rb = rebuild(img, fit.camera, fit.blocks, assets, only_faces=("up",), occluders=under,
                             corners_of=corners_of, read=variants_read)
                # (the whole-scene match is low on blurry video frames; tops read texel by
                # texel already passed their own check)
                if len(rb.textures) < 6 or (rb.verify_score < 0.6 and len(variants_read) < 6):
                    note(f"{tag}: rebuild check failed ({len(rb.textures)} verified tops, scene match {rb.verify_score:.2f})")
                    if rec:
                        rec.rebuild(fit.camera, rb, [], assets, tag)
                    continue
                out.maps[tag] = block_map(fit.camera, rb, assets)
                o = rb.origin
                # Block rotations first: quick and reliable, but they need a search area
                # (the area given, the coordinates on screen, or DEFAULT_BOX around 0, 0).
                box = region or {"x_min": -DEFAULT_BOX, "x_max": DEFAULT_BOX, "y_min": y_range[0],
                                 "y_max": y_range[1], "z_min": -DEFAULT_BOX, "z_max": DEFAULT_BOX}
                progress(f"Searching the search box ({len(rb.textures)} blocks, yaw {fit.camera.yaw:.1f})")
                jobs.append((tag, "the search box", rb.textures, [], box, fit, o))
                before = len(out.candidates)
                search(algo, jobs[-1])
                if len(out.candidates) == before and plants and region is None:
                    later.append((tag, fit, rb, o))     # plants only once every turn failed
                if rec:
                    rec.rebuild(fit.camera, rb, [], assets, tag)
                if len(out.candidates) == 1 and out.candidates[0].clues >= 40 and \
                        out.candidates[0].expected_false_matches < 1e-3:
                    # One place for 40+ blocks: the other three turns can't do better
                    # (each search can take minutes).
                    note(f"{tag}: one place fits {out.candidates[0].clues} blocks; the other turns are not searched")
                    break
            if out.candidates:
                break
        for tag, fit, rb, o in later:
            if out.candidates:
                break
            # Nothing in the box on any turn: only plant offsets can search the whole
            # world (block rotations alone can't). Slower and less sure, so only now.
            progress(f"Measuring plant offsets (yaw {fit.camera.yaw:.1f})")
            found = measure(img, fit.camera, fit.blocks, assets, library=lib)
            offsets = [{"dx": c["dx"] - o[0], "dz": c["dz"] - o[2], "x": c["x"], "y": c["y"], "z": c["z"],
                        "label": c["label"]} for c in found]
            if rec:
                rec.rebuild(fit.camera, rb, found, assets, tag)
            if len(offsets) >= 5:
                world = dict(WORLD, y_min=y_range[0], y_max=y_range[1])
                progress(f"Searching the whole world ({len(rb.textures)} blocks, {len(offsets)} plants, "
                         f"yaw {fit.camera.yaw:.1f})")
                jobs.append((tag, "the whole world", rb.textures, offsets, world, fit, o))
                search(algo, jobs[-1])
            else:
                note(f"{tag}: nothing within {DEFAULT_BOX} blocks of 0, 0, and only {len(offsets)} plants "
                     "measured (5 needed to search the whole world)")
        later = []
        if out.candidates or tried_edges:
            break
        stages = None
    if not out.candidates and jobs:
        # One misread face or misjudged plant offset rules the right place out, and a
        # screenshot from another version only matches with that version's texture
        # picker. So: drop the plants, allow a few faces to disagree (as many as the
        # clues can afford without chance matches), and try every picker.
        for picker in [algo] + [a for a in ("next-int", "next-long", "legacy") if a != algo]:
            if picker != algo:
                for job in jobs:
                    search(picker, job)
            for job in jobs:
                if out.candidates:
                    break
                if job[1] == "the whole world":
                    continue        # without plants the world is too big to search
                k = max([m for m in range(1, 4) if chance_matches(job[2], job[4], m) <= 0.5], default=0)
                if k and not out.candidates:
                    search(picker, job, use_plants=False, misses=k)
            if out.candidates:
                if picker != algo:
                    note(f"matched with the {picker} texture picker ({PICKER_VERSIONS[picker]}), not the chosen "
                         f"version's: the screenshot is probably from Minecraft {PICKER_VERSIONS[picker]}")
                break
        out.candidates.sort(key=lambda c: (c.misses, -c.plants))
        if not out.candidates:
            note("no place in the search box fits with any version's textures: the spot is probably outside it. "
                 "Set the search centre near where you think it is (or include 5+ flowers for a whole-world search)")
    if not out.candidates and not more_hud:
        # Hands, held items and UI mods (minimaps, info panels) can sit where blocks were
        # read: cover everywhere they can be and look again.
        note("nothing found: trying again with the hands, held items and screen corners covered "
             "(where UI mods draw)")
        progress("Trying again with the hands and UI mod corners covered")
        again = find(original, assets, algo, region, fov, library, progress, plants, y_range,
                     os.path.join(debug_dir, "covered") if debug_dir else None, more_hud=True)
        again.notes = out.notes + again.notes
        return again
    if seen is not None and not out.candidates:
        # The blocks couldn't confirm it, but the screen says where this is.
        x, y, z = seen
        bx = x + 0.5 if float(x).is_integer() else x      # block coordinates: the middle of the block
        bz = z + 0.5 if float(z).is_integer() else z
        out.candidates.append(Candidate((bx, y + 1.62, bz), cam0.yaw if cam0 else 0.0, cam0.pitch if cam0 else 0.0,
                                        cam0.fov if cam0 else 70.0, float("nan"), 0, tag="screen"))
        note("no place found from the blocks; the coordinates shown on screen are given instead (NOT checked "
             "against the blocks)")
    if seen is not None and out.candidates and out.candidates[0].tag != "screen":
        c = out.candidates[0]
        d = max(abs(c.eye[0] - seen[0]), abs(c.eye[2] - seen[2]))
        note(f"the blocks {'confirm' if d <= 2 else 'do NOT confirm'} the coordinates on screen "
             f"(best place is {d:.1f} blocks from them)")
    return out
