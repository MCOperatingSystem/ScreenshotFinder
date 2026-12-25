"""Runs before the app in the Windows build (PyInstaller runtime hook)."""
import os
import runpy
import subprocess
import sys

here = sys._MEIPASS
local = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
# the app's own files: %LOCALAPPDATA%\MC OS\config, data and cache
for name, folder in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
    os.environ.setdefault(name, os.path.join(local, "MC OS", folder))
# programs that come along (ffmpeg...)
tools = os.path.join(here, "tools")
if os.path.isdir(tools) and tools not in os.environ["PATH"]:
    os.environ["PATH"] = tools + os.pathsep + os.environ["PATH"]

# no black console window flashes up for each helper program
windowed = not sys.stderr or not sys.stderr.isatty()
for name in ("stdout", "stderr"):       # a program without a console has none
    if getattr(sys, name) is None:
        setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
if windowed:
    start = subprocess.Popen.__init__

    def quiet(self, *args, **kw):
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
        start(self, *args, **kw)

    subprocess.Popen.__init__ = quiet

# "app.exe -m MODULE ..." works like "python -m MODULE ...": how the app starts its helpers
if len(sys.argv) > 2 and sys.argv[1] == "-m":
    sys.path[:0] = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    module, sys.argv = sys.argv[2], sys.argv[2:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    sys.exit()
