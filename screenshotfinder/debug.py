"""Verify view: pictures of what `find` saw at each step.

  1-angles.png   straight edges coloured by the axis they were matched to
                 (red x, green y, blue z); grey edges matched nothing.
  2-grid.png     the block grid of each surface found, drawn on the screenshot:
                 green cells were recognised as a block top, red ones were not.
  0-colours.png  block tops found from their colours alone, before anything
                 about the camera is known (one colour per flat surface).
  2-texels.png   block tops read texel by texel: each outline is where the
                 texels say the block begins and ends; the label is the block
                 (G grass, S stone) and the texture rotation read (variant).
  5-map.png      seen from above, north up: every block top read, drawn in the
                 texture rotation it was read as, where it sits relative to you
                 (white dot and arrow: you and where you look). Label: rotation
                 (M = mirrored), then the top's height compared with your feet.
                 Red outline: read, but not sure enough to use.
  3-rebuild.png  screenshot | the rebuilt blocks and plants drawn in 3D from the
                 camera that was found | difference (dark = agrees).
  report.txt     every number behind the pictures.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Camera, face_corners_image

# (below, above) per height difference 1, 2, 3, 4+
LEVEL_COLOURS = [((0, 200, 255), (255, 230, 0)), ((0, 120, 255), (255, 150, 0)),
                 ((90, 60, 255), (255, 80, 0)), ((180, 60, 255), (255, 0, 120))]


def _rgb8(img) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    if a.max() <= 1.5:
        a = a * 255
    return Image.fromarray(np.clip(a[..., :3], 0, 255).astype(np.uint8))


class Recorder:
    def __init__(self, folder: str, img):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.img = np.asarray(img, dtype=np.float32)
        self.lines: list[str] = []
        self.grid_drawn = 0

    def note(self, msg: str):
        self.lines.append(msg)
        with open(os.path.join(self.folder, "report.txt"), "w") as f:
            f.write("\n".join(self.lines) + "\n")

    def angles(self, yaw: float, pitch: float, fov: float):
        from .camera_estimate import _axes_in_camera, line_segments

        h, w = self.img.shape[:2]
        mids, dirs, lens = line_segments(self.img)
        foc = (h / 2) / np.tan(np.radians(fov) / 2)
        axes = _axes_in_camera(np.array([yaw]), np.array([pitch]))[0]
        im = _rgb8(self.img).convert("RGB")
        d = ImageDraw.Draw(im)
        colours = [(255, 40, 40), (40, 220, 40), (60, 120, 255)]
        matched = 0
        for (mx, my), (dx, dy), ln in zip(mids, dirs, lens):
            best, which = 1.0, None
            for a in range(3):
                ax, ay, az = axes[a]
                vx, vy = foc * ax - mx * az, foc * ay - my * az
                s = abs(dx * vy - dy * vx) / (np.hypot(vx, vy) + 1e-9)
                if s < best:
                    best, which = s, a
            col = colours[which] if best < 0.03 else (150, 150, 150)
            matched += best < 0.03
            x, y = mx + w / 2, h / 2 - my
            ex, ey = dx * ln / 2, -dy * ln / 2
            d.line([(x - ex, y - ey), (x + ex, y + ey)], fill=col, width=3)
        im.save(os.path.join(self.folder, "1-angles.png"))
        self.note(f"angles: yaw {yaw:.2f} (mod 90) pitch {pitch:.2f} fov {fov:.1f}; "
                  f"{len(lens)} straight edges, {matched} point at a vanishing point")

    def grid(self, cam: Camera, cells: dict, tag: str, radius: int = 10):
        """Draws the surface grid around the eye (faint red) and the recognised
        tops: green on that surface, numbered colours on other heights."""
        im = _rgb8(self.img).convert("RGBA")
        over = Image.new("RGBA", im.size)
        d = ImageDraw.Draw(over)
        ex, ez = int(np.floor(cam.x)), int(np.floor(cam.z))
        for bx in range(ex - radius, ex + radius + 1):
            for bz in range(ez - radius, ez + radius + 1):
                c = face_corners_image(cam, (bx, -1, bz), "up")
                if c is None or np.abs(c).max() > 1e5:
                    continue
                pts = [tuple(p) for p in c]
                if (bx, -1, bz) not in cells:
                    d.polygon(pts, outline=(255, 60, 60, 45))
        # Recognised tops: green on the grid's own height, blue/cyan below, yellow/orange above.
        # Drawn in 3D: only the part of each top that isn't hidden behind other ground found.
        from .render import render, visible_faces

        others = list(cells)
        if others:
            solid = dict.fromkeys((x, y - d, z) for (x, y, z) in cells for d in range(4))
            faces = visible_faces(cam, solid)
            _, ids = render(cam, faces, lambda p, f: np.ones((1, 1, 3), dtype=np.float32))
            fill = np.zeros(ids.shape + (4,), dtype=np.uint8)
            index = {f: i for i, f in enumerate(faces)}
            for pos in others:
                i = index.get((pos, "up"))
                if i is None:
                    continue
                k = pos[1] + 1
                col = (0, 255, 0) if k == 0 else LEVEL_COLOURS[min(abs(k), len(LEVEL_COLOURS)) - 1][0 if k < 0 else 1]
                m = ids == i
                if not m.any():
                    continue
                fill[m] = col + (90,)
                ys, xs = np.nonzero(m)
                d.text((float(xs.mean()) - 6, float(ys.mean()) - 5), f"{k:+d}", fill=(255, 255, 255, 255))
            over = Image.alpha_composite(Image.fromarray(fill, "RGBA"), over)
        Image.alpha_composite(im, over).convert("RGB").save(os.path.join(self.folder, f"2-grid-{tag}.png"))
        self.grid_drawn += 1

    def colours(self, surfaces, pats):
        """Blocks found from colours alone, before any camera: one colour per surface."""
        im = _rgb8(self.img).convert("RGB")
        d = ImageDraw.Draw(im)
        cols = [(255, 230, 0), (0, 220, 255), (255, 80, 200), (120, 255, 80), (255, 140, 0), (160, 120, 255)]
        for n, surf in enumerate(surfaces):
            col = cols[n % len(cols)]
            for (i, j), bl in surf.blocks.items():
                q = surf.corners(i, j)
                d.polygon([tuple(map(float, p)) for p in q], outline=col)
                m = q.mean(axis=0)
                name = pats[bl.pattern].spec
                name = name if isinstance(name, str) else name[0]
                d.text((float(m[0]) - 6, float(m[1]) - 5), _short(name) + f" rot {bl.group}", fill=col)
        im.save(os.path.join(self.folder, "0-colours.png"))
        self.note(f"colours alone: {sum(len(s.blocks) for s in surfaces)} block tops on {len(surfaces)} surfaces")

    def texels(self, read: dict, tag: str, cam=None):
        im = _rgb8(self.img).convert("RGB")
        feet = None if cam is None else cam.y - 1.62
        d = ImageDraw.Draw(im)
        for pos, (spec, allowed, q) in read.items():
            name = spec if isinstance(spec, str) else spec[0]
            col = (255, 230, 0) if "grass" in name else (0, 220, 255) if "stone" in name else (255, 120, 255)
            d.polygon([tuple(map(float, p)) for p in q], outline=col)
            d.line([tuple(map(float, q[0])), tuple(map(float, q[1]))], fill=(255, 40, 40), width=2)   # north edge
            m = np.asarray(q).mean(axis=0)
            rot = "/".join(map(str, allowed))
            dh = None if feet is None else round(pos[1] + 1 - feet)   # top face vs the player's feet
            qa = np.asarray(q, dtype=float)
            if min(np.linalg.norm(qa - np.roll(qa, 1, axis=0), axis=1)) >= 70:
                label = _short(name) + f" rot {rot}" + ("" if dh is None else f"\nheight {dh:+d}")
            else:   # small on screen: short form
                label = f"r{rot}" + ("" if dh is None else f" h{dh:+d}")
            d.multiline_text((float(m[0]), float(m[1])), label, fill=col, anchor="mm", align="center")
        im.save(os.path.join(self.folder, f"2-texels-{tag}.png"))
        self.note(f"{tag}: texel reading: {len(read)} tops (red edge = north side of each block, rot/r = texture rotation read, height/h = top of the block vs your feet)")

    def rebuild(self, cam: Camera, rb, plants: list, assets, tag: str):
        from .models import model_quads, render_quads
        from .plants import plant_models
        from .offsets import OFFSET_BLOCKS
        from .plants import _off
        from .render import render

        accepted = {(f.pos, f.face) for f in rb.faces if f.accepted}
        faces = [k for k in rb.chosen if k in accepted]
        # Steps between read tops: draw the side wall down to the lower neighbour, so
        # each terrace shows at the height it was read at.
        tops = {p: rb.chosen[(p, f)] for p, f in faces if f == "up"}
        side = _side_textures(assets)
        walls = {}
        for (x, y, zz), _ in tops.items():
            for face, (dx, dz) in (("east", (1, 0)), ("west", (-1, 0)), ("south", (0, 1)), ("north", (0, -1))):
                low = [q[1] for q in tops if (q[0], q[2]) == (x + dx, zz + dz)]
                if not low or max(low) >= y:
                    continue
                for yy in range(max(low) + 1, y + 1):
                    walls[((x, yy, zz), face)] = side[0] if yy == y else side[1]
        drawn, ids, z = render(cam, faces + list(walls),
                               lambda p, f: rb.chosen[(p, f)] if (p, f) in rb.chosen else walls[(p, f)],
                               background=(0, 0, 0), return_depth=True)
        models = plant_models(assets)
        for c in plants:
            m = models.get(c["label"])
            if m is None:
                continue
            pos = (c["dx"], c.get("dy", 0), c["dz"])
            off = _off(c["label"], c["x"][len(c["x"]) // 2], c["z"][len(c["z"]) // 2],
                       c["y"][len(c["y"]) // 2] if c.get("y") else 7)
            render_quads(cam, model_quads(assets, m, pos, off), drawn, z)
        shot = self.img if self.img.max() <= 1.5 else self.img / 255
        shot = shot[..., :3]
        known = z < np.inf
        drawn = _match_colour(drawn, shot, known)
        diff = np.where(known[..., None], np.abs(shot - drawn), 0.3)
        h, w = shot.shape[:2]
        side = Image.new("RGB", (w * 3, h))
        for i, part in enumerate((shot, drawn, diff * 2)):
            side.paste(_rgb8(part), (w * i, 0))
        if w * 3 > 3000:
            side = side.resize((3000, int(h * 3000 / (w * 3))))
        side.save(os.path.join(self.folder, f"3-rebuild-{tag}.png"))
        block_map(cam, rb, assets).save(os.path.join(self.folder, f"5-map-{tag}.png"))
        # Close-up of the picture's centre, screenshot over rebuild, to compare texels.
        ch, cw = min(h, 160), min(w, 240)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        zoom = Image.new("RGB", (cw * 4, ch * 8 + 8))
        zoom.paste(_rgb8(shot[y0:y0 + ch, x0:x0 + cw]).resize((cw * 4, ch * 4), Image.NEAREST), (0, 0))
        zoom.paste(_rgb8(drawn[y0:y0 + ch, x0:x0 + cw]).resize((cw * 4, ch * 4), Image.NEAREST), (0, ch * 4 + 8))
        zoom.save(os.path.join(self.folder, f"4-closeup-{tag}.png"))
        self.note(f"rebuild {tag}: camera eye ({cam.x:.3f}, {cam.y:.3f}, {cam.z:.3f}) yaw {cam.yaw:.2f} pitch {cam.pitch:.2f} "
                  f"fov {cam.fov:.1f}; {len(rb.faces)} faces tried, {len(faces)} recognised, scene match {rb.verify_score:.3f}; "
                  f"{len(plants)} plants: " + ", ".join(f"{p['label'].split(':')[1]}@{p['dx']},{p['dz']}" for p in plants))


def _short(name: str) -> str:
    """minecraft:red_concrete_powder -> red concrete powder"""
    return name.split(":")[-1].replace("_block", "").replace("_", " ")


def _side_textures(assets):
    """(grass side, dirt) patches for the walls between read tops."""
    out = []
    for name in ("block/grass_block_side", "block/dirt"):
        try:
            t = assets.texture(name)
            out.append(t[..., :3] * t[..., 3:4] + 0.5 * (1 - t[..., 3:4]))
        except KeyError:
            out.append(np.full((1, 1, 3), 0.45, dtype=np.float32))
    return out


def _match_colour(drawn, shot, known, sigma: float = 24.0):
    """Gives the rebuild the screenshot's local colour (biome tint blends, light),
    so what is left in the difference is texture."""
    from scipy import ndimage

    m = known.astype(np.float32)
    wsum = ndimage.gaussian_filter(m, sigma) + 1e-6
    out = drawn.copy()
    for c in range(3):
        a = ndimage.gaussian_filter(shot[..., c] * m, sigma) / wsum
        b = ndimage.gaussian_filter(drawn[..., c] * m, sigma) / wsum
        out[..., c] = np.where(known, np.clip(drawn[..., c] * a / np.maximum(b, 1e-3), 0, 1), drawn[..., c])
    return out


def _rotation_names(assets, name: str) -> list[str]:
    from .variants import random_variants

    try:
        vars_ = next(iter(random_variants(assets, name).values()))
    except (StopIteration, Exception):
        return []
    return [f"{v.y}°" + (" M" if "mirrored" in v.model else "") for v in vars_]


def block_map(cam: Camera, rb, assets, max_px: int = 1400) -> Image.Image:
    """Top-down map (north up) of the block tops read: each drawn with the texture
    rotation recognised, at its place relative to the eye."""
    tops = [f for f in rb.faces if f.face == "up"]
    xs = [f.pos[0] for f in tops] + [int(np.floor(cam.x))]
    zs = [f.pos[2] for f in tops] + [int(np.floor(cam.z))]
    x0, x1, z0, z1 = min(xs) - 1, max(xs) + 2, min(zs) - 1, max(zs) + 2
    head = 40
    S = int(max(12, min(48, max_px / max(x1 - x0, z1 - z0))))
    im = Image.new("RGB", ((x1 - x0) * S, (z1 - z0) * S + head), (24, 24, 28))
    d = ImageDraw.Draw(im)
    d.text((6, 4), "North is up. Each square: a block top read, in the rotation recognised.", fill=(230, 230, 230))
    d.text((6, 20), "Label: rotation (M = mirrored), then h = height of the top compared with your feet. Red: not sure.",
           fill=(230, 230, 230))
    names: dict = {}
    feet = cam.y - 1.62
    for f in sorted(tops, key=lambda f: f.pos[1]):      # higher tops drawn over lower ones
        x, y, z = f.pos
        px, py = (x - x0) * S, (z - z0) * S + head
        patch = rb.chosen.get((f.pos, "up"))
        if patch is not None:
            tile = _rgb8(patch).resize((S, S), Image.NEAREST)
            im.paste(tile, (px, py))
        else:
            d.rectangle([px, py, px + S - 1, py + S - 1], fill=(70, 70, 70))
        d.rectangle([px, py, px + S - 1, py + S - 1], outline=(255, 255, 255))
        if f.block not in names:
            names[f.block] = _rotation_names(assets, f.block)
        rn = names[f.block]
        rot = "/".join(rn[v] if v < len(rn) else str(v) for v in f.allowed[:2])
        dh = int(round(y + 1 - feet))
        label = f"{rot}\nh {dh:+d}" if S >= 32 else rot
        d.rectangle([px + 1, py + 1, px + 2 + 6 * max(len(l) for l in label.split(chr(10))), py + (24 if S >= 32 else 12)],
                    fill=(0, 0, 0))
        d.text((px + 2, py + 1), label, fill=(255, 255, 0))
    for f in tops:      # unsure ones on top, so their outline isn't hidden by a neighbour's
        if not f.accepted:
            px, py = (f.pos[0] - x0) * S, (f.pos[2] - z0) * S + head
            d.rectangle([px, py, px + S - 1, py + S - 1], outline=(255, 40, 40), width=2)
    ex, ez = (cam.x - x0) * S, (cam.z - z0) * S + head
    d.ellipse([ex - 6, ez - 6, ex + 6, ez + 6], fill=(255, 255, 255), outline=(0, 0, 0))
    yw = np.radians(cam.yaw)
    d.line([ex, ez, ex - np.sin(yw) * 2.5 * S, ez + np.cos(yw) * 2.5 * S], fill=(255, 255, 255), width=3)
    return im
