"""Reads block models and textures from the player's own Minecraft client jar.

Nothing from Minecraft is shipped with ScreenshotFinder: the jar is either one
already installed (official launcher, Prism, MCOS launcher) or downloaded from
Mojang's servers the same way a launcher does.
"""

from __future__ import annotations

import glob
import io
import json
import os
import sys
import urllib.request
import zipfile
from functools import lru_cache

import numpy as np
from PIL import Image

MANIFEST = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
# offered to pick from; any other can be typed
VERSIONS = ["latest", "26.4", "1.21.11", "1.21.4", "1.21.1", "1.20.6", "1.20.1", "1.19.4", "1.18.2",
            "1.17.1", "1.16.5", "1.12.2", "1.8.9"]
CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "screenshotfinder")


def _candidate_jars(version: str) -> list[str]:
    home = os.path.expanduser("~")
    pats = [
        f"{home}/.minecraft/versions/{version}/{version}.jar",
        f"{home}/.local/share/PrismLauncher/libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar",
        f"{home}/.var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher/libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar",
        f"{home}/.local/share/mcos-launcher/**/{version}*.jar",
        f"{CACHE}/jars/{version}.jar",
    ]
    if os.name == "nt":
        roaming = glob.escape(os.environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming"))
        pats[:-1] = [
            f"{roaming}/.minecraft/versions/{version}/{version}.jar",
            f"{roaming}/PrismLauncher/libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar",
        ]
    elif sys.platform == "darwin":
        support = glob.escape(os.path.join(home, "Library", "Application Support"))
        pats[:-1] = [
            f"{support}/minecraft/versions/{version}/{version}.jar",
            f"{support}/PrismLauncher/libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar",
        ]
    out = []
    for p in pats:
        out.extend(glob.glob(p, recursive=True))
    return out


def _is_client(path: str) -> bool:
    """A real client jar (not a mod or library that happens to match the name)."""
    try:
        with zipfile.ZipFile(path) as z:
            return "assets/minecraft/blockstates/stone.json" in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def find_client_jar(version: str, download: bool = True) -> str:
    """Returns a path to the client jar of `version`, downloading it if needed."""
    for p in _candidate_jars(version):
        if _is_client(p):
            return p
    if not download:
        raise FileNotFoundError(f"no Minecraft {version} client jar found")
    with urllib.request.urlopen(MANIFEST, timeout=30) as r:
        manifest = json.load(r)
    if version == "latest":
        version = manifest["latest"]["release"]
        for p in _candidate_jars(version):
            if _is_client(p):
                return p
    entry = next((v for v in manifest["versions"] if v["id"] == version), None)
    if entry is None:
        raise ValueError(f"unknown Minecraft version {version}")
    with urllib.request.urlopen(entry["url"], timeout=30) as r:
        meta = json.load(r)
    dest = os.path.join(CACHE, "jars", f"{version}.jar")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    urllib.request.urlretrieve(meta["downloads"]["client"]["url"], tmp)
    os.replace(tmp, dest)
    return dest


def _norm(name: str, kind: str) -> str:
    ns, _, path = name.partition(":") if ":" in name else ("minecraft", "", name)
    return f"assets/{ns}/{kind}/{path}"


class Assets:
    """Blockstates, models and textures from one client jar."""

    def __init__(self, jar_path: str):
        self.jar_path = jar_path
        self._zip = zipfile.ZipFile(jar_path)
        self._pid = os.getpid()
        self._names = set(self._zip.namelist())

    def __getstate__(self):
        # sent to a helper process (where there's no fork): it opens the jar itself
        return {**self.__dict__, "_zip": None, "_pid": None}

    @property
    def zip(self) -> zipfile.ZipFile:
        # Worker processes (forked to use every core) get their own handle: a
        # shared one would have its read position moved under it.
        if self._pid != os.getpid():
            self._zip = zipfile.ZipFile(self.jar_path)
            self._pid = os.getpid()
        return self._zip

    def _json(self, path: str):
        return json.loads(self.zip.read(path))

    def blockstate(self, block: str) -> dict:
        return self._json(_norm(block, "blockstates") + ".json")

    def blocks(self) -> list[str]:
        pre = "assets/minecraft/blockstates/"
        return sorted("minecraft:" + n[len(pre):-5] for n in self._names if n.startswith(pre) and n.endswith(".json"))

    @lru_cache(maxsize=None)
    def model(self, name: str) -> dict:
        """Model with parents merged: resolved `textures` and the first `elements`."""
        if ":" not in name:
            name = "minecraft:" + name
        path = _norm(name, "models") + ".json"
        if path not in self._names and "/" not in name.partition(":")[2]:
            # before 1.13 blockstates name block models without the "block/" folder
            ns, _, p = name.partition(":")
            path = _norm(f"{ns}:block/{p}", "models") + ".json"
        m = self._json(path)
        textures: dict = {}
        elements = m.get("elements")
        if "parent" in m and not m["parent"].endswith("builtin/generated"):
            parent = self.model(m["parent"])
            textures.update(parent["textures"])
            if elements is None:
                elements = parent["elements"]
        textures.update(m.get("textures", {}))
        return {"textures": textures, "elements": elements or []}

    def resolve_texture(self, model: dict, ref: str) -> str | None:
        seen = set()
        while ref.startswith("#"):
            if ref in seen:
                return None
            seen.add(ref)
            ref = model["textures"].get(ref[1:])
            if ref is None:
                return None
        return ref

    @lru_cache(maxsize=None)
    def texture(self, name: str) -> np.ndarray:
        """RGBA float array (H, W, 4) in 0..1; first frame of animated textures."""
        data = self.zip.read(_norm(name, "textures") + ".png")
        img = Image.open(io.BytesIO(data)).convert("RGBA")
        w, h = img.size
        if h > w:
            img = img.crop((0, 0, w, w))
        return np.asarray(img, dtype=np.float32) / 255.0
