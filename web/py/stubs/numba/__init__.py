"""Stand-in for numba (not available in Pyodide): librosa's kernels run as plain Python / NumPy, with the same maths."""
import functools
import re

import numpy as np


def jit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


njit = jit


def vectorize(*args, **kwargs):
    def wrap(fn):
        if fn.__name__ == "_cabs2":                          # already array code
            def cabs2(x, out=None, where=True, **kw):
                r = fn(x)
                if out is None:
                    return r
                out[...] = r
                return out
            return cabs2
        return np.vectorize(fn)
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return wrap(args[0])
    return wrap


class _Rel:
    """x[k] inside a stencil: the array shifted by k."""
    def __init__(self, x):
        self.x, self.lo, self.hi = x, 0, 0

    def __getitem__(self, k):
        self.lo, self.hi = min(self.lo, k), max(self.hi, k)
        return np.roll(self.x, -k, axis=-1)


def stencil(fn):
    def run(x, *args):
        rel = _Rel(np.asarray(x))
        out = np.array(fn(rel, *args))
        n = out.shape[-1]
        out[..., : -rel.lo] = 0
        out[..., n - rel.hi:] = 0
        return out
    return run


def guvectorize(*args, **kwargs):
    layout = args[-1]
    sigs = args[0] if len(args) == 2 else []
    left, right = layout.split("->")
    ins = [tuple(d for d in g.split(",") if d) for g in re.findall(r"\(([^)]*)\)", left)]
    outs = [tuple(d for d in g.split(",") if d) for g in re.findall(r"\(([^)]*)\)", right)]
    out_types = []
    if sigs:
        inside = re.sub(r"\[[^\]]*\]", "", sigs[0].split("(", 1)[1].rsplit(")", 1)[0])
        out_types = [t.strip() for t in inside.split(",")][len(ins):]

    def wrap(fn):
        @functools.wraps(fn)
        def gufunc(*a, **kw):
            arrs = [np.asarray(v) for v in a[:len(ins)]]
            given = list(a[len(ins):])
            if kw.get("out") is not None:
                o = kw["out"]
                given = list(o) if isinstance(o, tuple) else [o]
            dims, loop = {}, []
            for v, core in zip(arrs, ins):
                k = v.ndim - len(core)
                loop.append(v.shape[:k])
                for d, s in zip(core, v.shape[k:]):
                    dims[d] = s
            shape = np.broadcast_shapes(*loop, *[np.shape(o)[:np.ndim(o) - len(c)] for o, c in zip(given, outs)])
            res = []
            for i, core in enumerate(outs):
                if i < len(given):
                    res.append(given[i])
                    continue
                if out_types:
                    dtype = np.dtype(out_types[i])
                elif fn.__name__ in ("__trim_beats", "__dp_backtrack", "_localmax", "_localmin"):
                    dtype = np.bool_
                elif fn.__name__ == "__last_beat_selector":
                    dtype = np.int64
                else:
                    dtype = np.result_type(arrs[0].dtype, np.float32)
                res.append(np.zeros(shape + tuple(dims[d] for d in core), dtype=dtype))
            full = [np.broadcast_to(v, shape + v.shape[v.ndim - len(c):]) for v, c in zip(arrs, ins)]
            for idx in np.ndindex(shape):
                call = [f[idx] for f in full]
                # numba hands a kernel its scalar outputs as 1-element arrays
                views = [r[idx + (Ellipsis,)] if c else r[idx + (None, Ellipsis)] for r, c in zip(res, outs)]
                fn(*call, *views)
            res = [r[()] if isinstance(r, np.ndarray) and r.ndim == 0 else r for r in res]
            return res[0] if len(res) == 1 else tuple(res)
        return gufunc
    return wrap
