"""Runs independent pieces of picture work on every processor core."""

_JOB = None


def _call(item):
    return _JOB(item)


def run_parallel(fn, items):
    """fn over items on every processor core (forked worker processes; the
    work is many small numpy calls, which threads can't share). Falls back to
    one core where fork isn't available."""
    import multiprocessing as mp
    import os

    global _JOB
    n = min(int(os.environ.get("SCREENSHOTFINDER_JOBS", 0)) or os.cpu_count() or 1, len(items))
    if n < 2 or "fork" not in mp.get_all_start_methods() or mp.current_process().daemon:
        return [fn(i) for i in items]
    _JOB = fn
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_call, items, chunksize=max(1, len(items) // (n * 8)))
    finally:
        _JOB = None
