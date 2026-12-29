"""Runs independent pieces of picture work on every processor core."""

import os
import sys

_JOB = None


def _call(item):
    return _JOB(item)


def run_parallel(fn, items):
    """fn over items on every processor core (forked worker processes; the
    work is many small numpy calls, which threads can't share). Windows can't
    fork, and a Mac's own numbers library crashes in a fork: there the work is sent to helper processes, which stay until finish()."""
    if os.environ.get("SCREENSHOTFINDER_FORK"):
        return _fork(fn, items)
    import multiprocessing as mp

    global _JOB
    n = min(int(os.environ.get("SCREENSHOTFINDER_JOBS", 0)) or os.cpu_count() or 1, len(items))
    if n < 2 or mp.current_process().daemon or mp.parent_process() is not None:
        return [fn(i) for i in items]
    if os.name == "nt" or sys.platform == "darwin" or os.environ.get("SCREENSHOTFINDER_SPAWN"):
        return _spread(fn, items, n)
    _JOB = fn
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_call, items, chunksize=max(1, len(items) // (n * 8)))
    finally:
        _JOB = None


# ---- phones ----------------------------------------------------------------------------
_forked = False
PATIENCE = 20


def _stop_when_stuck(pid):
    """A copy made while another thread held a lock can wait for that lock forever. One that did nothing
    at all for PATIENCE seconds is stopped, and its work is done by the caller. (Call set() on the answer
    before the copy is waited for.)"""
    import signal
    import threading
    over = threading.Event()

    def used():
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[11:13]     # processor time, its own and the system's

    def watch():
        try:
            last = used()
            while not over.wait(PATIENCE):
                now = used()
                if now == last and not over.is_set():
                    os.kill(pid, signal.SIGKILL)
                    return
                last = now
        except OSError:
            pass     # (it's gone)

    threading.Thread(target=watch, daemon=True).start()
    return over


def _fork(fn, items):
    """The same on Android, where multiprocessing's pools and locks don't exist: plain
    forked copies that take the next pieces from one pipe and answer through another."""
    global _forked
    import pickle
    import struct

    n = min(int(os.environ.get("SCREENSHOTFINDER_JOBS", 0)) or os.cpu_count() or 1, len(items))
    if n < 2 or _forked:
        return [fn(i) for i in items]
    size = max(1, len(items) // (n * 8), len(items) // 4000 + 1)
    starts = range(0, len(items), size)
    todo, more = os.pipe()
    os.write(more, b"".join(struct.pack("<I", s) for s in starts))     # (at most 16 KB: fits the pipe)
    os.close(more)
    copies = []
    for _ in range(n):
        out, answer = os.pipe()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                _forked = True
                os.close(out)
                with os.fdopen(answer, "wb") as f:
                    while len(s := os.read(todo, 4)) == 4:
                        s = struct.unpack("<I", s)[0]
                        pickle.dump((s, [fn(i) for i in items[s:s + size]]), f)
                        f.flush()
                code = 0
            finally:
                os._exit(code)
        os.close(answer)
        copies.append((pid, out))
    os.close(todo)
    done = {}
    for pid, out in copies:
        stop = _stop_when_stuck(pid)
        with os.fdopen(out, "rb") as f:
            try:
                while True:
                    s, got = pickle.load(f)
                    done[s] = got
            except (EOFError, pickle.UnpicklingError):
                pass
        stop.set()
        os.waitpid(pid, 0)
    # (whatever a copy didn't finish, because Android stopped it, is done here)
    return [r for s in starts for r in (done[s] if s in done else [fn(i) for i in items[s:s + size]])]


# ---- without fork ----------------------------------------------------------------------
_helpers = None
_loaded = (None, None)


def _leave_with_parent():
    """A helper ends when the app does, also when the app is closed mid-search."""
    import multiprocessing as mp
    import threading

    parent = mp.parent_process()
    threading.Thread(target=lambda: (parent.join(), os._exit(0)), daemon=True).start()


def _part(path, items):
    global _loaded
    if _loaded[0] != path:
        import pickle
        with open(path, "rb") as f:
            _loaded = (path, pickle.load(f))
    return [_loaded[1](i) for i in items]


def _spread(fn, items, n):
    global _helpers
    import multiprocessing as mp
    import tempfile
    from concurrent.futures import ProcessPoolExecutor

    try:
        import cloudpickle
    except ImportError:
        return [fn(i) for i in items]
    if _helpers is None:
        # (Windows can wait for 61 at most)
        _helpers = ProcessPoolExecutor(min(n, 60), mp.get_context("spawn"), _leave_with_parent)
    fd, path = tempfile.mkstemp(prefix="screenshotfinder-")
    try:
        with os.fdopen(fd, "wb") as f:
            cloudpickle.dump(fn, f)
        size = max(1, len(items) // (n * 8))
        parts = [_helpers.submit(_part, path, items[i:i + size]) for i in range(0, len(items), size)]
        return [r for p in parts for r in p.result()]
    except Exception:
        finish()
        raise
    finally:
        os.remove(path)


def finish():
    """Lets the helper processes go."""
    global _helpers
    if _helpers is not None:
        _helpers.shutdown(cancel_futures=True)
        _helpers = None
