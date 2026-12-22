"""SCNet music source separation (drums / bass / other / vocals): model code, weights and the chunked inference.

The model code is vendored (and condensed) from SCNet, "Sparse Compression Network for Music Source Separation"
(https://arxiv.org/abs/2401.13276):
    Copyright (c) 2024 starrytong (https://github.com/starrytong/SCNet), MIT License
    Copyright (c) 2024 Roman Solovyev / ZFTurbo (https://github.com/ZFTurbo/Music-Source-Separation-Training), MIT License
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

The weights are downloaded on first use from the GitHub releases of ZFTurbo/Music-Source-Separation-Training and are not
part of StemLab. torch is imported only when a model is built."""
from __future__ import annotations

import hashlib
import math
import os
import threading
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from . import perf

SR = 44100
SOURCES = ("drums", "bass", "other", "vocals")
CHUNK = 11 * SR                      # the chunk length the models were trained on
FADE = CHUNK // 10                   # overlap of neighbouring chunks, linearly crossfaded
_REL = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/"
# dims / band proportions from the released configs
MODELS = {
    "small": {"label": "SCNet", "file": "scnet_checkpoint_musdb18.ckpt", "url": _REL + "v.1.0.6/scnet_checkpoint_musdb18.ckpt",
              "sha256": "1bc0d1abb20bfdf966dcd07637bafd03e4bc13653d09ef18bc9b3e342eafe2aa", "size_mb": 42,
              "dims": [4, 32, 64, 128], "band_SR": [0.175, 0.392, 0.433]},
    "large": {"label": "SCNet large", "file": "SCNet-large_starrytong_fixed.ckpt", "url": _REL + "v1.0.9/SCNet-large_starrytong_fixed.ckpt",
              "sha256": "65900dfa07d6b6e5d784c0f143920200a4bd281d6e78a806c549d0b912d5885e", "size_mb": 169,
              "dims": [4, 64, 128, 256], "band_SR": [0.225, 0.372, 0.403]},
}
MAX_WORKERS = 8
LOW_MEM_WORKERS = 3          # about 450 MB each: 4 took the job over 3 GB on a full song


class ScnetUnavailable(RuntimeError):
    pass


# ---- weights ----------------------------------------------------------------------------------------------------------
def models_dir() -> Path:
    from .neural import models_dir as d
    return d()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def weights(size: str, progress: Optional[Callable[[str], None]] = None) -> Path:
    """Path of the verified checkpoint; downloads it first (temp name, SHA-256 checked, then renamed)."""
    info = MODELS[size]
    shipped = Path(__file__).resolve().parent / "models" / "scnet" / info["file"]          # inside the desktop app
    if shipped.exists() and _sha256(shipped) == info["sha256"]:
        return shipped
    dst = models_dir() / info["file"]
    if dst.exists():
        if _sha256(dst) == info["sha256"]:
            return dst
        dst.unlink()                                                  # damaged or foreign file: fetch it again
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    try:
        req = urllib.request.Request(info["url"], headers={"User-Agent": "StemLab"})
        with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
            total, got = int(r.headers.get("Content-Length") or info["size_mb"] * 2 ** 20), 0
            while chunk := r.read(1 << 18):
                f.write(chunk)
                got += len(chunk)
                if progress:
                    progress(f"downloading the {info['label']} model, first use only ({got >> 20} of {total >> 20} MB)")
        if _sha256(tmp) != info["sha256"]:
            raise ScnetUnavailable(f"the downloaded {info['label']} model is damaged (checksum mismatch)")
        tmp.replace(dst)
    except ScnetUnavailable:
        raise
    except Exception as e:
        raise ScnetUnavailable(f"could not download the {info['label']} model ({type(e).__name__}: {str(e)[:120]})")
    finally:
        tmp.unlink(missing_ok=True)
    return dst


# ---- model ------------------------------------------------------------------------------------------------------------
def build(size: str):
    """The network as torch modules (attribute names match the released checkpoints)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Swish(nn.Module):
        def forward(self, x):
            return x * x.sigmoid()

    class ConvolutionModule(nn.Module):
        def __init__(self, channels, depth, compress=4, kernel=3):
            super().__init__()
            hidden = channels // compress
            self.layers = nn.ModuleList([nn.Sequential(
                nn.GroupNorm(1, channels), nn.Conv1d(channels, hidden * 2, kernel, padding=kernel // 2), nn.GLU(1),
                nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden), nn.GroupNorm(1, hidden), Swish(),
                nn.Conv1d(hidden, channels, 1)) for _ in range(depth)])

        def forward(self, x):
            for layer in self.layers:
                x = x + layer(x)
            return x

    class FusionLayer(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv = nn.Conv2d(channels * 2, channels * 2, 3, stride=1, padding=1)

        def forward(self, x, skip):
            x = x + skip
            return F.glu(self.conv(x.repeat(1, 2, 1, 1)), dim=1)

    bands = [(1, 3), (4, 4), (16, 16)]                      # (stride, kernel) of the low / mid / high band

    class SDlayer(nn.Module):
        def __init__(self, cin, cout, sr):
            super().__init__()
            self.convs = nn.ModuleList([nn.Conv2d(cin, cout, (k, 1), (s, 1)) for s, k in bands])
            self.sr = sr

        def forward(self, x):
            fr = x.shape[2]
            a, b = math.ceil(fr * self.sr[0]), math.ceil(fr * (self.sr[0] + self.sr[1]))
            out, lengths = [], []
            for conv, (s, k), (i, j) in zip(self.convs, bands, ((0, a), (a, b), (b, fr))):
                part = x[:, :, i:j, :]
                n = j - i
                lengths.append(n)
                pad = k - s if s == 1 else (s - n % s) % s
                out.append(conv(F.pad(part, (0, 0, pad // 2, pad - pad // 2))))
            return out, lengths

    class SUlayer(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.convtrs = nn.ModuleList([nn.ConvTranspose2d(cin, cout, [k, 1], [s, 1]) for s, k in bands])

        def forward(self, x, lengths, origin):
            out, i = [], 0
            for convtr, n, want in zip(self.convtrs, lengths, origin):
                y = convtr(x[:, :, i:i + n, :])
                i += n
                d = abs(want - y.shape[2]) // 2
                out.append(y[:, :, d:d + want, :])
            return torch.cat(out, dim=2)

    class SDblock(nn.Module):
        def __init__(self, cin, cout, sr):
            super().__init__()
            self.SDlayer = SDlayer(cin, cout, sr)
            self.conv_modules = nn.ModuleList([ConvolutionModule(cout, d) for d in (3, 2, 1)])
            self.globalconv = nn.Conv2d(cout, cout, 3, 1, 1)

        def forward(self, x):
            parts, origin = self.SDlayer(x)
            parts = [F.gelu(conv(p.permute(0, 2, 1, 3).reshape(-1, p.shape[1], p.shape[3]))
                            .view(p.shape[0], p.shape[2], p.shape[1], p.shape[3]).permute(0, 2, 1, 3))
                     for conv, p in zip(self.conv_modules, parts)]
            lengths = [p.size(-2) for p in parts]
            full = torch.cat(parts, dim=2)
            return self.globalconv(full), full, lengths, origin

    class FeatureConversion(nn.Module):
        def __init__(self, channels, inverse):
            super().__init__()
            self.inverse, self.channels = inverse, channels

        def forward(self, x):
            x = x.float()
            if self.inverse:
                half = self.channels // 2
                return torch.fft.irfft(torch.complex(x[:, :half], x[:, half:]), dim=3, norm="ortho")
            x = torch.fft.rfft(x, dim=3, norm="ortho")
            return torch.cat([x.real, x.imag], dim=1)

    class DualPathRNN(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lstm_layers = nn.ModuleList([nn.LSTM(d, d, num_layers=1, bidirectional=True, batch_first=True) for _ in range(2)])
            self.linear_layers = nn.ModuleList([nn.Linear(d * 2, d) for _ in range(2)])
            self.norm_layers = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(2)])

        def forward(self, x):
            B, C, Fr, T = x.shape
            y = self.norm_layers[0](x).transpose(1, 3).contiguous().view(B * T, Fr, C)      # along frequency
            y = self.linear_layers[0](self.lstm_layers[0](y)[0])
            x = x + y.view(B, T, Fr, C).transpose(1, 3)
            y = self.norm_layers[1](x).transpose(1, 2).contiguous().view(B * Fr, C, T).transpose(1, 2)    # along time
            y = self.linear_layers[1](self.lstm_layers[1](y)[0])
            return x + y.transpose(1, 2).contiguous().view(B, Fr, C, T).transpose(1, 2)

    class SeparationNet(nn.Module):
        def __init__(self, channels, layers=6):
            super().__init__()
            self.dp_modules = nn.ModuleList([DualPathRNN(channels * (2 if i % 2 else 1)) for i in range(layers)])
            self.feature_conversion = nn.ModuleList([FeatureConversion(channels * 2, i % 2 == 1) for i in range(layers)])

        def forward(self, x):
            for dp, fc in zip(self.dp_modules, self.feature_conversion):
                x = fc(dp(x))
            return x

    class SCNet(nn.Module):
        def __init__(self, dims, band_SR):
            super().__init__()
            self.dims, self.hop = dims, 1024
            self.encoder, self.decoder = nn.ModuleList(), nn.ModuleList()
            for i in range(len(dims) - 1):
                self.encoder.append(SDblock(dims[i], dims[i + 1], band_SR))
                self.decoder.insert(0, nn.Sequential(FusionLayer(dims[i + 1]),
                                                     SUlayer(dims[i + 1], dims[i] if i else dims[i] * len(SOURCES))))
            self.separation_net = SeparationNet(dims[-1])

        def forward(self, x):                                   # (B, 2, L) -> (B, 4, 2, L)
            B, ch, n = x.shape
            pad = self.hop - n % self.hop
            if (n + pad) // self.hop % 2 == 0:                  # an even number of STFT frames (for the RFFT inside)
                pad += self.hop
            x = F.pad(x, (0, pad)).reshape(B * ch, -1)
            win = torch.ones(4096, device=x.device)             # the checkpoints were trained with a rectangular window
            cfg = dict(n_fft=4096, hop_length=self.hop, win_length=4096, window=win, center=True, normalized=True)
            x = torch.view_as_real(torch.stft(x, return_complex=True, **cfg))
            x = x.permute(0, 3, 1, 2).reshape(B, ch * 2, x.shape[1], x.shape[2])
            B, _, Fr, T = x.shape
            skips = []
            for enc in self.encoder:
                x, skip, lengths, origin = enc(x)
                skips.append((skip, lengths, origin))
            x = self.separation_net(x)
            for fusion, up in self.decoder:
                skip, lengths, origin = skips.pop()
                x = up(fusion(x, skip), lengths, origin)
            x = x.reshape(-1, 2, Fr, T).permute(0, 2, 3, 1).contiguous()
            x = torch.istft(torch.view_as_complex(x), **cfg)
            return x.reshape(B, len(SOURCES), ch, -1)[..., :-pad]

    m = MODELS[size]
    return SCNet(m["dims"], m["band_SR"])


def load(size: str, progress: Optional[Callable[[str], None]] = None):
    import torch
    path = weights(size, progress)
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for k in ("state", "state_dict", "best_state"):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
    model = build(size)
    model.load_state_dict(sd, strict=True)
    return model.eval()


# ---- inference --------------------------------------------------------------------------------------------------------
def chunk_starts(n: int, chunk: int = CHUNK, fade: int = FADE) -> List[int]:
    """Start samples of the chunks; the last one ends exactly at the end of the track (full context, nothing padded)."""
    if n <= chunk:
        return [0]
    return list(range(0, n - chunk, chunk - fade)) + [n - chunk]


def chunk_window(start: int, length: int, n: int, fade: int = FADE) -> np.ndarray:
    """Crossfade weights of one chunk: ramps on the inner edges only (the start and end of the track stay at 1)."""
    w = np.ones(length, np.float32)
    f = min(fade, length)
    ramp = np.linspace(0.0, 1.0, f + 2, dtype=np.float32)[1:-1]
    if start > 0:
        w[:f] *= ramp
    if start + length < n:
        w[-f:] *= ramp[::-1]
    return w


def workers_for(size: str) -> int:
    """CPU chunks processed at once. Small: one per physical core (3 at most on 8 GB; 3 on 2-core CPUs with
    hyper-threading). Large:
    one at a time on all cores (4 x 1 thread was no faster and needed 4 GB)."""
    cap = LOW_MEM_WORKERS if perf.low_memory() else MAX_WORKERS
    if size == "large":
        return 1
    cores = perf.physical_cores()
    if cores == 2 and (os.cpu_count() or 2) >= 4 and not os.environ.get("STEMLAB_THREADS"):
        cores = 3            # 2 cores / 4 hyper-threads: a third one-thread chunk uses some of the idle hyper-threads
    return max(1, min(cores, cap))


def separate(y: np.ndarray, size: str, progress: Callable[[float, str], None], lo: float = 0.0, hi: float = 1.0,
             device: str = "cpu", model=None) -> Dict[str, np.ndarray]:
    """y (2, N) float32 at 44.1 kHz -> {"drums", "bass", "other", "vocals"}: (2, N) float32.

    CPU: several chunks at once, one torch thread each (measured ~1.5x faster than one chunk on all cores). GPU: one
    worker, a few chunks per batch. Results are added into the output arrays as they arrive."""
    import torch
    label = MODELS[size]["label"]
    if model is None:
        progress(lo, f"Separating: loading {label}")
        model = load(size, lambda s: progress(lo, "Separating: " + s))
    torch.set_flush_denormal(True)
    n = y.shape[1]
    out = {s: np.zeros((2, n), np.float32) for s in SOURCES}
    ref = y.mean(axis=0)
    mu, sd = float(ref.mean()), float(ref.std())
    del ref
    if sd < 1e-7 or not y.any():
        return out                                                    # silence in, silence out
    length = min(n, CHUNK)
    starts = chunk_starts(n)
    weight = np.zeros(n, np.float32)
    for a in starts:
        weight[a:a + length] += chunk_window(a, length, n)
    batch = 1 if device == "cpu" else 2
    groups = [starts[i:i + batch] for i in range(0, len(starts), batch)]
    workers = min(len(groups), workers_for(size)) if device == "cpu" else 1
    lock, abort = threading.Lock(), threading.Event()
    before = torch.get_num_threads()
    threads = 1 if workers > 1 else before
    model.to(device)

    def run(group):
        if abort.is_set():
            return
        torch.set_num_threads(threads)                                # OpenMP: a per-thread setting
        x = np.stack([(y[:, a:a + length] - mu) / sd for a in group]).astype(np.float32)
        if length < SR:                                               # a very short file: give the model one second
            x = np.pad(x, ((0, 0), (0, 0), (0, SR - length)))
        with torch.inference_mode():
            res = model(torch.from_numpy(x).to(device)).cpu().numpy()
        for r, a in zip(res, group):
            w = chunk_window(a, length, n)
            r = r[..., :length] * (w * sd)
            with lock:
                for i, s in enumerate(SOURCES):
                    out[s][:, a:a + length] += r[i]

    ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stemlab-sep")
    clean = False
    try:
        pending = {ex.submit(run, g) for g in groups}
        total = len(pending)
        while pending:
            pct = int(100 * (total - len(pending)) / total)
            progress(lo + (hi - lo) * pct / 100, f"Separating ({label}) {pct}%")   # also where a cancel fires
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()
        clean = True
    finally:
        abort.set()
        ex.shutdown(wait=clean, cancel_futures=True)                  # on cancel / failure: do not wait for running chunks
        torch.set_num_threads(before)
    for v in out.values():
        v /= weight
    progress(hi, f"Separating ({label}) 100%")
    return out
