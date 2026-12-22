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
    if low_memory() and not (env and env.isdigit()):
        _cores = min(_cores, LOW_MEM_MAX_THREADS)      # 8 GB machines: every thread holds its own work buffers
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


def _median_rows(x: np.ndarray, k: int, mode: str) -> np.ndarray:
    """median_filter(x, (1, k), mode), about 10x faster: the rows, each padded as `mode` would pad it, are laid end to
    end and filtered as ONE 1-D signal, for which scipy has an O(log k) running median (in 2-D it re-sorts k values per
    point). The padding keeps every window inside its own row, so the result is bit-identical."""
    h = k // 2
    p = np.pad(x, ((0, 0), (h, k - 1 - h)), mode={"reflect": "symmetric", "nearest": "edge"}[mode])
    return ndi.median_filter(p.ravel(), size=k).reshape(p.shape)[:, h:h + x.shape[1]].copy()


def pmedian(x: np.ndarray, size: tuple, mode: str = "reflect") -> np.ndarray:
    """Exactly scipy.ndimage.median_filter(x, size, mode) for a 2-D array and a kernel that is 1 along one axis
    (mode "reflect" or "nearest"), computed in threads over slabs of rows. Bit-identical result."""
    if size[0] != 1:                                                  # filter along the columns: work on the transpose
        return pmedian(np.ascontiguousarray(x.T), (1, size[0]), mode).T
    n = physical_cores()
    if n == 1 or x.shape[0] < 64:
        return _median_rows(x, size[1], mode)
    return np.concatenate(pmap(lambda ix: _median_rows(x[ix[0]:ix[-1] + 1], size[1], mode),
                               np.array_split(np.arange(x.shape[0]), n * 2)), axis=0)


# ---- memory -----------------------------------------------------------------------------------------------------------
LOW_MEM_GB = 8.5             # "8 GB or less" (an 8 GB machine reports 8 GiB, some a little less)
LOW_MEM_MAX_THREADS = 4


def total_ram_bytes() -> int:
    """Physical RAM, 0 if unknown. psutil, then sysctl (macOS), /proc/meminfo (Linux), GlobalMemoryStatusEx (Windows)."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        if sys.platform == "darwin":
            import subprocess
            return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip())
        if sys.platform.startswith("linux"):
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                      "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
            m = _MS()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullTotalPhys)
    except Exception:
        pass
    return 0


def low_memory() -> bool:
    """True on machines with <= 8 GB RAM. STEMLAB_LOW_MEM=1 / 0 forces it on / off."""
    env = os.environ.get("STEMLAB_LOW_MEM")
    if env in ("0", "1"):
        return env == "1"
    t = total_ram_bytes()
    return 0 < t <= LOW_MEM_GB * 1024 ** 3


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (0 if unknown)."""
    try:
        if os.name == "nt":
            import psutil
            mi = psutil.Process().memory_info()
            return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1)
        if sys.platform.startswith("linux"):              # VmHWM starts fresh in a spawned worker; ru_maxrss does not
            for line in open("/proc/self/status"):
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / (2 ** 20 if sys.platform == "darwin" else 1024), 1)        # bytes on macOS, KB on Linux
    except Exception:
        return 0.0


def free_memory() -> None:
    """Between stages: drop Python garbage and the torch GPU caches."""
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
