"""inagoy's DrumSep (a Hybrid Demucs; release v1.0.5 of ZFTurbo/Music-Source-Separation-Training) without its STFT -> ONNX,
for onnxruntime-web: the page does the STFT / iSTFT (src/drumworker.js). The weights stay in half precision in the file.
The checkpoint is a pickle: it is read with torch's restricted unpickler (weights_only), with its one class allowed.
usage: python export_drumsep.py CHECKPOINT OUT.onnx        (needs torch, onnx and demucs==4.1.0 without its dependencies)"""
import math
import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

from demucs.hdemucs import HDemucs

CHUNK = 441000                       # 10 s (src/drumworker.js)
ckpt, out = sys.argv[1], sys.argv[2]
with torch.serialization.safe_globals([HDemucs]):
    pkg = torch.load(ckpt, map_location="cpu", weights_only=True)
assert pkg["klass"] is HDemucs and list(pkg["kwargs"]["sources"]) == ["bombo", "redoblante", "platillos", "toms"]
model = HDemucs(*pkg["args"], **pkg["kwargs"])
model.load_state_dict({k: v.float() for k, v in pkg["state"].items()})
model.eval()

FRAMES, BINS = math.ceil(CHUNK / 1024), 2048
kept = {}


class Core(torch.nn.Module):
    """forward() of HDemucs with the spectrogram as an input and the frequency branch's spectrogram as an output."""

    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, mag, mix):
        self.m._spec = lambda x: None
        self.m._magnitude = lambda z: mag
        self.m._mask = lambda z, x: x
        self.m._ispec = lambda z, length=None: (kept.update(z=z), mix.new_zeros(()))[1]
        wave = self.m(mix)
        return kept["z"], wave


# the attention's diagonal mask: ONNX Runtime has no boolean EyeLike, so it goes in as a constant (the sizes are fixed)
torch.eye = lambda n, *a, **k: torch.from_numpy(np.eye(int(n), dtype=bool))

rng = np.random.default_rng(0)
mag = torch.from_numpy(rng.standard_normal((1, 4, BINS, FRAMES)).astype(np.float32) * .1)
mix = torch.from_numpy(rng.standard_normal((1, 2, CHUNK)).astype(np.float32) * .1)
with torch.no_grad():
    torch.onnx.export(Core().eval(), (mag, mix), out, opset_version=17, input_names=["mag", "mix"], output_names=["spec", "wave"],
                      dynamo=False)

# half-precision weights, cast back to single when the model is loaded: the file is half as large
m = onnx.load(out)
inits, casts = [], []
for t in m.graph.initializer:
    if t.data_type == onnx.TensorProto.FLOAT and int(np.prod(t.dims)) > 1024:
        half = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_half")
        inits.append(half)
        casts.append(helper.make_node("Cast", [half.name], [t.name], to=onnx.TensorProto.FLOAT))
    else:
        inits.append(t)
del m.graph.initializer[:]
m.graph.initializer.extend(inits)
nodes = casts + list(m.graph.node)
del m.graph.node[:]
m.graph.node.extend(nodes)
onnx.save(m, out)
