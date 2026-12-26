"""SCNet (small, or large for High quality) without its STFT -> ONNX, for onnxruntime-web. The page does the STFT / iSTFT itself (src/sepworker.js).
The two FFT layers inside the network are written as matrix products (fixed size: one 11 s chunk, 476 frames).
usage: python export_onnx.py CHECKPOINT OUT.onnx [small|large]        (needs torch and onnx)"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import scnet  # noqa: E402

ckpt, out, size = sys.argv[1], sys.argv[2], (sys.argv[3:] or ["small"])[0]
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
for k in ("state", "state_dict", "best_state"):
    if k in sd:
        sd = sd[k]
m = scnet.build(size)
m.load_state_dict(sd)
m.eval()
N, hop, F = scnet.CHUNK, 1024, 2049
pad = hop - N % hop
if (N + pad) // hop % 2 == 0:
    pad += hop
T = (N + pad) // hop + 1
n = torch.arange(T).double()
K = T // 2 + 1
ang = 2 * math.pi * torch.outer(n, torch.arange(K).double()) / T
C, S = (torch.cos(ang) * T ** -.5).float(), (-torch.sin(ang) * T ** -.5).float()
w = torch.full((K,), 2.)
w[0] = 1
if T % 2 == 0:
    w[-1] = 1
IC, IS = (C * w).T.contiguous(), (S * w).T.contiguous()


class FC(torch.nn.Module):
    def __init__(self, inv, ch):
        super().__init__()
        self.inv, self.h = inv, ch // 2
        self.register_buffer("a", IC if inv else C)
        self.register_buffer("b", IS if inv else S)

    def forward(self, x):
        if self.inv:
            return x[:, :self.h] @ self.a + x[:, self.h:] @ self.b
        return torch.cat([x @ self.a, x @ self.b], 1)


for i, f in enumerate(m.separation_net.feature_conversion):
    m.separation_net.feature_conversion[i] = FC(f.inverse, f.channels)

# The fusion layers convolve their input stacked on itself (x.repeat(1, 2, 1, 1)): the same as convolving x once with
# the two halves of the weights added, at half the multiplications. These were the most expensive layers of the network.
class Fusion(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        w, h = conv.weight.detach(), conv.in_channels // 2
        self.conv = torch.nn.Conv2d(h, conv.out_channels, 3, stride=1, padding=1)
        self.conv.weight.data.copy_(w[:, :h] + w[:, h:])
        self.conv.bias.data.copy_(conv.bias.detach())

    def forward(self, x, skip):
        return torch.nn.functional.glu(self.conv(x + skip), dim=1)


for pair in m.decoder:
    pair[0] = Fusion(pair[0].conv)


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = m

    def forward(self, x):
        sk = []
        for e in self.m.encoder:
            x, a, b, c = e(x)
            sk.append((a, b, c))
        x = self.m.separation_net(x)
        for fu, up in self.m.decoder:
            a, b, c = sk.pop()
            x = up(fu(x, a), b, c)
        return x


z = torch.from_numpy(np.random.default_rng(0).standard_normal((1, 4, F, T)).astype(np.float32) * .3)
torch.onnx.export(Core().eval(), (z,), out, opset_version=17, input_names=["x"], output_names=["y"], dynamo=False)
