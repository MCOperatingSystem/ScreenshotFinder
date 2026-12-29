"""The phone's stand-in for SciPy gives SciPy's answers, and the phone's way of
using every processor core gives the same results in the same order."""

import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE = os.path.join(HERE, "..", "phone")

if shutil.which("cc") is None or os.name == "nt":
    pytest.skip("needs a C compiler", allow_module_level=True)

ASK = r"""
import io, json, sys
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(4)
a = rng.random((61, 83)); f = a.astype(np.float32); on = a > 0.62
out = {}
for s in (0.6, 0.7, 1.0, 1.5, 2.0, 9.0):
    out[f"bell {s}"] = ndimage.gaussian_filter(a, s)
out["bell small"] = ndimage.gaussian_filter(a[:3, :4], 2.0)
out["bell f32"] = ndimage.gaussian_filter(f, 1.0)
out["bell 1d"] = ndimage.gaussian_filter1d(a[0], 2, mode="wrap")
out["sobel 0"] = ndimage.sobel(f, axis=0); out["sobel 1"] = ndimage.sobel(a, 1)
lab, n = ndimage.label(on, structure=np.ones((3, 3)))
# (the numbers themselves may differ: every spot is named after its first pixel)
first = {v: i for i, v in reversed(list(enumerate(lab.ravel())))}
out["spots"] = np.array([first[v] if v else -1 for v in lab.ravel()]); out["count"] = np.array(n)
out["boxes"] = np.array(sorted([s.start, s.stop, t.start, t.stop] for s, t in ndimage.find_objects(lab)))
out["wider"] = ndimage.binary_dilation(on, iterations=3).astype(int)
i, j = rng.integers(0, 300, (2, 180))
n, g = connected_components(coo_matrix((np.ones(180, np.int8), (i, j)), shape=(300, 300)), directed=False)
out["groups"] = np.array([list(g).index(v) for v in g] + [n])
p = np.round(rng.random((90, 2)) * 12) - 0.5
out["hull"] = np.array(sorted(map(tuple, p[ConvexHull(p).vertices])))
try:
    ConvexHull(np.array([[0, 0], [1, 1], [2, 2], [3, 3.0]])); out["line"] = np.array(0)
except QhullError:
    out["line"] = np.array(1)
out["near"] = np.array(sorted(cKDTree(p).query_ball_point(np.array([5.0, 5.0]), 3.0)))
out["turn"] = np.stack([Rotation.from_rotvec(v).as_matrix() for v in ([0, 0, 0], [1e-9, 0, 0], [0.3, -1, 2.2])])
x = np.linspace(0, 4, 80); y = 2.5 * np.exp(-1.3 * x) + 0.4 + rng.normal(0, 0.01, 80); y[::9] += 3
fit = least_squares(lambda q: q[0] * np.exp(q[1] * x) + q[2] - y, [1.0, -0.5, 0.0], loss="soft_l1", f_scale=0.05,
                    diff_step=1e-4, max_nfev=200)
out["fit"] = np.round(fit.x, 4)
json.dump({k: [str(v.dtype) if v.dtype.kind == "f" else "", v.tolist()] for k, v in out.items()}, sys.stdout)
"""


@pytest.fixture(scope="module")
def picture(tmp_path_factory):
    so = str(tmp_path_factory.mktemp("lib") / "libpicture.so")
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", so, os.path.join(PHONE, "picture.c"), "-lm"], check=True)
    return so


def test_stand_in_answers_like_scipy(picture):
    pytest.importorskip("scipy")
    real = json.loads(subprocess.run([sys.executable, "-c", ASK], capture_output=True, text=True, check=True).stdout)
    env = {**os.environ, "PYTHONPATH": PHONE, "SCREENSHOTFINDER_PICTURE": picture}
    r = subprocess.run([sys.executable, "-c", ASK], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    mine = json.loads(r.stdout)
    for k, (kind, v) in real.items():
        assert mine[k][0] == kind, k
        np.testing.assert_allclose(np.array(mine[k][1]), np.array(v), atol=2e-4 if k == "fit" else 1e-6, err_msg=k)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="phones and Linux only")
def test_forked_copies_keep_the_order(monkeypatch):
    from screenshotfinder.parallel import run_parallel

    monkeypatch.setenv("SCREENSHOTFINDER_FORK", "1")
    monkeypatch.setenv("SCREENSHOTFINDER_JOBS", "3")
    here = os.getpid()

    def one(i):
        if i == 57 and os.getpid() != here:
            os.kill(os.getpid(), 9)          # Android may stop a copy at any time
        return i, np.full(5000, i)

    got = run_parallel(one, list(range(200)))
    assert [g[0] for g in got] == list(range(200)) and all((g[1] == g[0]).all() for g in got)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="phones and Linux only")
def test_forked_copies_that_hang_are_replaced(monkeypatch):
    from screenshotfinder import parallel

    monkeypatch.setenv("SCREENSHOTFINDER_FORK", "1")
    monkeypatch.setenv("SCREENSHOTFINDER_JOBS", "3")
    monkeypatch.setattr(parallel, "PATIENCE", 0.5)
    here, held = os.getpid(), threading.Lock()
    held.acquire()                           # (a copy waits forever for a lock another thread held)

    def one(i):
        if i in (3, 57) and os.getpid() != here:
            held.acquire()
        return i

    assert parallel.run_parallel(one, list(range(200))) == list(range(200))
