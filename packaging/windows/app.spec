# -*- mode: python -*-
# PyInstaller: ScreenshotFinder for Windows, one folder. Built by build.ps1.
import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_submodules

root = os.path.abspath(os.path.join(SPECPATH, "..", ".."))
src = os.path.join(root, ".")
sys.path.insert(0, src)
hidden, datas, binaries = [], [(os.path.join(root, "VERSION"), ".")], []
hidden += collect_submodules("screenshotfinder") + ["cloudpickle"]
datas.append((os.path.join(root, "tools"), "tools"))  # the solver and the graphics card helper

a = Analysis([os.path.join(root, "packaging/windows/start.py")], pathex=[src], hiddenimports=hidden,
             datas=datas, binaries=binaries, excludes=["tkinter"],
             runtime_hooks=[os.path.join(SPECPATH, "runtime.py")])
pyz = PYZ(a.pure)
utf8 = [("X utf8_mode=1", None, "OPTION")]  # files are UTF-8, like on Linux
icon = os.path.join(root, "data", "icon.png")
icon = icon if os.path.exists(icon) else "NONE"
gui = EXE(pyz, a.scripts, utf8, exclude_binaries=True, name="ScreenshotFinder", console=False, icon=icon)
cli = EXE(pyz, a.scripts, utf8, exclude_binaries=True, name="screenshotfinder-cli", console=True, icon=icon)
coll = COLLECT(gui, cli, a.binaries, a.datas, name="ScreenshotFinder")
