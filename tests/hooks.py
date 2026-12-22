"""Hooks run inside a worker process (server.WORKER_HOOK = "hooks:<name>"): stubs for the AI models and simulated crashes."""
import json
import os
import time
from pathlib import Path

import numpy as np

SR = 44100


def stub_demucs():
    """Demucs replaced by a stand-in (weights cannot be downloaded here); records which model ran."""
    from app import neural, separation

    def fake_scnet(size, y, progress, lo, hi, warn=None):
        progress(hi, f"Separating (SCNet{' large' if size == 'large' else ''}) 100%")
        if warn:
            warn(f"stub model scnet-{size}")
        return {k: np.ascontiguousarray(f * y, dtype=np.float32) for k, f in (("drums", 0.5), ("bass", 0.2), ("other", 0.2), ("vocals", 0.1))}

    def fake(model_name, wav, shifts, progress, lo, hi, warn=None, overlap=0.25):
        yy = wav.numpy()
        progress(hi, f"Separating ({model_name}) 100%")
        if warn:
            warn(f"stub model {model_name} shifts={shifts} overlap={overlap}")
        src = {"drums": 0.5 * yy, "bass": 0.2 * yy, "other": 0.2 * yy, "vocals": 0.1 * yy}
        if model_name == "htdemucs_6s":
            src.update(guitar=0.05 * yy, piano=0.05 * yy)
        return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in src.items()}
    separation._scnet_run, separation._demucs_run = fake_scnet, fake
    neural.package_available = lambda: False


def _break(action):
    from app import separation

    def boom(*a, **kw):
        action()
    separation._scnet_run = separation._demucs_run = boom


def hard_crash():
    _break(lambda: os._exit(137))              # like the kernel killing an out-of-memory process


def memory_error():
    def raise_():
        raise MemoryError("simulated")
    _break(raise_)


def slow_job():
    """Jobs whose file name starts with "slow" crawl through "separation" (the cooperative cancel fires in progress())."""
    from app import separation
    real = separation.separate

    def fake(path, out_dir, engine, progress, warn, quality="fast", y=None, **kw):
        name = json.loads((Path(path).parent / "job.json").read_text()).get("filename", "")
        if name.lower().startswith("slow"):
            for i in range(600):
                progress(i / 600 * 0.5, f"Separating (htdemucs) {i // 6}%")
                time.sleep(0.05)
        return real(path, out_dir, engine, progress, warn, quality, y=y, **kw)
    separation.separate = fake
