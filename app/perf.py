"""Performance helpers: physical core count, thread-parallel (exact) median filters, a shared thread pool."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, List

import numpy as np
import scipy.ndimage as ndi

_cores: int | None = None


def physical_cores() -> int:
    """Physical CPU cores (hyper-threads add little for FFT / convolution work and just oversubscribe torch).
    STEMLAB_THREADS overrides. Falls back to logical//2 on Windows/Linux (SMT is the norm there), logical on macOS."""
    global _cores
    if _cores:
        return _cores
    env = os.environ.get("STEMLAB_THREADS")
    n = None
    if env and env.isdigit() and int(env) > 0:
        n = int(env)
    if n is None:
        try:
            import psutil
            n = psutil.cpu_count(logical=False)
        except Exception:
            n = None
    if not n and sys.platform.startswith("linux"):
        try:
            txt = open("/proc/cpuinfo").read()
            pairs = {(b.split("physical id")[1].split(":")[1].split("\n")[0].strip() if "physical id" in b else "0",
                      b.split("core id")[1].split(":")[1].split("\n")[0].strip())
                     for b in txt.split("\n\n") if "core id" in b}
            n = len(pairs) or None
        except Exception:
            n = None
    if not n:
        logical = os.cpu_count() or 1
        n = logical if (sys.platform == "darwin" or logical < 4) else max(2, logical // 2)
    _cores = max(1, int(n))
    return _cores


_pool: ThreadPoolExecutor | None = None


def pool() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=physical_cores(), thread_name_prefix="stemlab-cpu")
    return _pool


_spool: ThreadPoolExecutor | None = None


def stem_pool() -> ThreadPoolExecutor:
    """Separate pool for stem-level tasks (those tasks use pool() inside, so they must not share it: no nested-wait deadlock)."""
    global _spool
    if _spool is None:
        _spool = ThreadPoolExecutor(max_workers=physical_cores(), thread_name_prefix="stemlab-stem")
    return _spool


def pmap(fn: Callable, items: Iterable) -> List:
    """Ordered parallel map on the shared pool (numpy/scipy/onnxruntime release the GIL)."""
    items = list(items)
    if len(items) <= 1 or physical_cores() == 1:
        return [fn(i) for i in items]
    return list(pool().map(fn, items))


def pmedian(x: np.ndarray, size: tuple, mode: str = "reflect") -> np.ndarray:
    """Exactly scipy.ndimage.median_filter(x, size, mode) for a kernel that is 1 along one axis, computed in threads over
    slabs of that axis (rows are independent). ~cores x faster; bit-identical result."""
    ax = 0 if size[0] == 1 else 1
    n = physical_cores()
    if n == 1 or x.shape[ax] < 64:
        return ndi.median_filter(x, size=size, mode=mode)
    parts = np.array_split(np.arange(x.shape[ax]), n * 2)

    def run(ix):
        sl = x[ix[0]:ix[-1] + 1] if ax == 0 else x[:, ix[0]:ix[-1] + 1]
        return ndi.median_filter(sl, size=size, mode=mode)

    return np.concatenate(pmap(run, parts), axis=ax)
