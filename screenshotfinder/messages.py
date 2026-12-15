"""Player-facing words for problems (kept free of Qt so tests can check them)."""

from __future__ import annotations


def plain_error(e: Exception, version: str) -> str:
    """What went wrong, in words a player understands, and what to do."""
    import urllib.error
    import zipfile

    from PIL import UnidentifiedImageError
    if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return (f"Couldn't download Minecraft {version}'s textures (they're needed once). "
                "Check the internet connection, or start that version once in the launcher, "
                "then press Find again.")
    if isinstance(e, ValueError) and "unknown Minecraft version" in str(e):
        return f"There's no Minecraft version called \"{version}\". Pick one from the list."
    if isinstance(e, (UnidentifiedImageError, zipfile.BadZipFile)) or (
            isinstance(e, OSError) and "image" in str(e).lower()):
        return "That picture can't be read. Drop a .png or .jpg screenshot from Minecraft."
    if isinstance(e, OSError) and e.errno == 28:
        return "The disk is full. Free up some space and press Find again."
    if isinstance(e, MemoryError):
        return ("The computer ran out of memory. Use a smaller search distance, or close "
                "Minecraft and other big apps, then press Find again.")
    return f"Something went wrong ({e.__class__.__name__}: {e}). Try again, or report it with this message."


def parse_center(text: str):
    """(x, z) from "100, -250", "100 -250", or "100 64 -250" pasted from F3; None if unusable."""
    import re
    nums = [int(float(n)) for n in re.findall(r"[-+]?\d+(?:\.\d+)?", text or "")]
    if len(nums) == 2:
        return nums[0], nums[1]
    if len(nums) == 3:
        return nums[0], nums[2]
    return None
