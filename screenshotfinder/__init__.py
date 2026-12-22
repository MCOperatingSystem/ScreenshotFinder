"""ScreenshotFinder: find where a Minecraft screenshot was taken."""

import os as _os

# The picture work runs in one process per core (see parallel.py) on small
# matrices; numpy's own threads on top of that only fight over the cores.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "0.1.0"
