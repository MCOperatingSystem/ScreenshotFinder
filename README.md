# ScreenshotFinder

Finds where in a Minecraft world a screenshot was taken.

Many blocks (stone, grass, dirt, sand, bedrock, deepslate, netherrack, concrete
powder, ...) are drawn with one of several rotated or mirrored copies of their
texture, and flowers, grass, bamboo, pointed dripstone and other plants are
shifted by a small random amount. Both are picked from the block's coordinates
alone, not from the world seed. So once the blocks in a screenshot are rebuilt
with the exact texture variant and plant offset they show, the coordinates can
be searched for, the way [Blockfinder](https://www.mineseedfinder.com/blockfinder)
does it, but without clicking every block by hand.

## How it works

1. **Rebuild** the visible blocks as a 3D scene from the screenshot.
2. **Recognise** every face of a block with random variants: the face is cut
   out of the picture, straightened, and compared against every variant of that
   block drawn from the game's own model files (brightness-normalised, so face
   shading, biome tint and lighting barely matter).
3. **Verify** the rebuild: the scene is drawn again with the chosen variants and
   compared with the screenshot face by face. Only faces that pass become clues.
4. **Search** for coordinates (native solver in `core/`, multithreaded):
   * texture variants are brute forced inside a region
     (about 0.5 billion positions a second on 4 cores);
   * plant offsets only depend on the low 28 bits of x and z, so they are
     solved for the *whole* 60 million block wide world at once by lifting the
     answer bit by bit. About 7 plants with clear offsets are enough for one
     answer worldwide. The first lifting step runs on the graphics card when
     there is one (Vulkan on AMD, Intel and Nvidia, through wgpu) and on the
     processor otherwise. `SCREENSHOTFINDER_NO_GPU=1` turns the card off.

The formulas were checked against the decompiled 26.4 client and are tested
against values produced by running the game's own classes
(`core/tests/vectors.json`).

| Minecraft version | Variant picker |
|---|---|
| 1.12.2 and older | `legacy` |
| 1.13 to 1.21.1 | `next-long` |
| 1.21.2 and newer (including 26.x) | `next-int` |
| Sodium 0.1 to 0.4.1 (MC 1.16 to 1.18.2) | `sodium16` |
| Sodium 0.4.2 to 0.4.8 (MC 1.19 to 1.19.3) | `sodium19` |

Sodium 0.4.9 and newer uses the game's own picker.

No Minecraft files are shipped: textures and models are read from the player's
own client jar (official launcher, Prism, MCOS launcher), or the jar is
downloaded from Mojang like a launcher does.

## Status

| Stage | State |
|---|---|
| Coordinate solver for texture variants and plant offsets, every version | done |
| Variant rendering from the game's models, face recogniser, scene renderer and verification | done |
| Command line: rebuild from a scene file + screenshot, then solve | done |
| Find the camera (yaw, pitch, FOV) automatically from the picture's straight block edges | done (within 0.5° on test scenes) |
| Find flat ground, its block grid and block types automatically, then solve (`find`) | done for screenshots with flat ground near the camera |
| Walls, slopes and other surfaces as clues | next |
| Measure flower offsets automatically, search the whole world without a box | done (flowers, saplings, roots and other single-model offset plants; short grass and bamboo next) |
| App window (drop a screenshot, press Find) | done |

## Use

Open **ScreenshotFinder** from the app menu, drop a screenshot on it and press
Find. Double-click a result to copy its `/tp` command. The same from a terminal:

```
screenshotfinder --version 1.21.4 find shot.png
screenshotfinder blocks                      # blocks that have random variants
screenshotfinder rebuild scene.json shot.png --solve
screenshotfinder solve query.json
```

`find` needs nothing but the picture. It prints a `/tp` command for every
place that fits (normally exactly one), plus how many false matches to expect
by chance. Block rotations are searched first, in a box: the coordinates on
screen (F3 or a minimap) when it can read them, else `--range` blocks around
`--center` (default 2000 around 0,0). Rotations alone can't be searched over
the whole world (far too many places). Only when nothing in the box fits does
it measure plant offsets: with 5 or more flowers (or other offset plants)
close to the camera it then searches the whole world.

Screenshots of a Discord screenshare work: the game picture is cut out of
Discord's window (black bars too), the HUD (hotbar, hearts, crosshair, chat) is
left out of reading, and blocks are found from texel borders when video
compression has blurred their colours. Blocks near the camera matter most:
far ones are too small to read after compression.

Blocks read: grass and stone tops find the camera; then every full block whose
top the game turns at random is read too: dirt, rooted dirt, sand, red sand,
mycelium, podzol, netherrack, bedrock, deepslate and all 16 concrete powders.
Plants with random offsets (flowers, grass, ferns, ...) are clues as well.

### Verify view

To see what `find` understood, tick **Save a verify view** in the app (on by
default; the folder opens when it finishes) or run
`screenshotfinder find shot.png --debug DIR`. The folder gets:

- `1-angles.png`: every straight edge found, coloured by the direction it was
  matched to (red x, green y, blue z, grey unmatched);
- `2-grid-*.png`: the block grid laid on the ground for each guess (green =
  recognised block tops);
- `3-rebuild-*.png`: the screenshot, the 3D rebuild drawn from the found
  camera (recognised blocks and plants), and the difference between them;
- `4-closeup-*.png`: the middle of the screenshot over the same part of the
  rebuild, enlarged, to compare texel by texel;
- `report.txt`: every step's numbers, including why a guess was dropped.

Screenshots looking straight down at the ground work too: there are no
vanishing points then, so the texel grid's size and angle are read from the
picture directly. The FOV is found from the ground's square texels when it
isn't given; give it only if you are sure (sprinting and flying change it).

How `find` gets there:

1. camera yaw, pitch and FOV from the vanishing points of all straight edges;
2. heights of flat surfaces below the eye from the 1/16-block rhythm of the
   texel edges, then yaw, pitch and height sharpened on that rhythm;
3. the block grid on the surface by matching every possible cell against
   every variant of every random-variant block (also gives the block types);
4. a check by drawing the rebuilt blocks again and comparing them with the
   picture;
5. the solver with the block rotations in the search box, once for each of
   the four yaws that look alike (it stops after the first one that gives a
   single sure place);
6. only when that finds nothing and no area was given: the offset of every
   flower standing on that ground (each plant model drawn at all 16 x 16
   offsets), then the whole-world search.

`rebuild` does steps 3 to 4 from a hand-written scene file:

```json
{
  "version": "1.21.4",
  "camera": {"x": 4.0, "y": 3.62, "z": -1.5, "yaw": -15, "pitch": 35,
             "width": 1920, "height": 1080, "fov": 70},
  "blocks": [
    {"pos": [0, 0, 0], "block": "minecraft:grass_block", "state": "snowy=false"},
    {"pos": [1, 0, 0], "block": "minecraft:stone"}
  ],
  "region": {"x_min": -10000, "x_max": 10000, "y_min": -64, "y_max": 320,
             "z_min": -10000, "z_max": 10000}
}
```

Positions are relative to any block you like; the camera uses the same
coordinates (eye position). The result lists where that block (0, 0, 0) could be.

A solver query (`screenshotfinder-solve` reads it from a file or stdin):

```json
{
  "algo": "next-int",
  "region": {"x_min": -30000000, "x_max": 30000000, "y_min": -64, "y_max": 320,
             "z_min": -30000000, "z_max": 30000000},
  "textures": [{"dx": 0, "dy": 0, "dz": 0, "weights": [1, 1, 1, 1], "allowed": [2]}],
  "offsets": [{"dx": 3, "dz": -1, "x": [7], "y": [], "z": [11, 12]}]
}
```

`allowed` lists the variant indices that fit (a stone side can only tell
mirrored from not mirrored, so it allows two). Offset lists hold the 4-bit
offset values that fit the measurement; an empty list means not measured.

## Build

```
cd core && cargo build --release      # the solver
python3 -m pytest tests               # needs numpy, pillow, scipy, pytest
```

Packages (.deb, .rpm, Arch), the Windows installers (`-windows-arm64-setup.exe` is for PCs with an ARM processor)
and the Mac version are built and released by CI on every change to `main`.

**The Mac version is not tested.** Nobody has tried it on a real
Mac, so parts of it may not work. macOS 14 or newer; the first time, allow it in System Settings > Privacy & Security.

## Credits

The texture rotation idea and the version table follow
[TextureRotations](https://github.com/19MisterX98/TextureRotations) by 19MisterX98
and the Blockfinder tool; the code here is written from the game's own logic.
