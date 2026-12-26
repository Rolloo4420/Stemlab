"""Cuts the exported SCNet at its 12 LSTM layers: the page runs the pieces in onnxruntime-web and the LSTMs in its own
WebAssembly kernel (web/kernel/lstm.c), which is much faster.
Output, one file: u32 header length | JSON header | ONNX pieces and LSTM weights.
usage: python split_onnx.py scnet.onnx scnet.bin        (needs onnx)"""
import json
import struct
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def split(src: str, dst: str) -> None:
    model = onnx.load(src)
    types = {v.name: v.type.tensor_type.elem_type
             for v in list(shape_inference.infer_shapes(model).graph.value_info) + list(model.graph.input) + list(model.graph.output)}
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    nodes = []
    for n in g.node:
        if n.op_type == "Constant":
            assert n.attribute[0].name == "value"
            t = n.attribute[0].t
            t.name = n.output[0]
            inits[t.name] = t
        else:
            nodes.append(n)
    producer = {o: n for n in nodes for o in n.output}
    cuts = [i for i, n in enumerate(nodes) if n.op_type == "LSTM"]
    segments = [nodes[a + 1:b] for a, b in zip([-1] + cuts, cuts + [len(nodes)])]
    lstms = [nodes[i] for i in cuts]

    blobs, size = [], 0

    def add(b: bytes) -> list:
        nonlocal size
        at = size
        blobs.append(b + b"\0" * (-len(b) % 8))
        size += len(blobs[-1])
        return [at, len(b)]

    # what each step needs from the steps before it
    needs = []
    for k, seg in enumerate(segments):
        made = {o for n in seg for o in n.output}
        needs.append(list(dict.fromkeys(i for n in seg for i in n.input if i and i not in made and i not in inits)))
        if k < len(lstms):
            needs.append([lstms[k].input[0]])
    head = {"parts": [], "lstm": []}
    step = 0
    for k, seg in enumerate(segments):
        later = {i for need in needs[step + 1:] for i in need} | {o.name for o in g.output}
        ins = needs[step]
        outs = [o for n in seg for o in n.output if o in later]
        used = {i for n in seg for i in n.input}
        value = lambda name: helper.make_tensor_value_info(name, types[name], None)
        graph = helper.make_graph(seg, f"part{k}", [value(i) for i in ins], [value(o) for o in outs],
                                  [t for name, t in inits.items() if name in used])
        part = helper.make_model(graph, opset_imports=model.opset_import)
        part.ir_version = model.ir_version
        head["parts"].append({"at": add(part.SerializeToString()), "inputs": ins, "outputs": outs})
        step += 1
        if k < len(lstms):
            n = lstms[k]
            attr = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            assert attr == {"direction": b"bidirectional", "hidden_size": attr["hidden_size"]} and n.input[4] == ""
            for zero in n.input[5:7]:                                  # the initial state must be all zeros
                z = producer[zero]
                assert z.op_type == "ConstantOfShape"
                assert not z.attribute or not numpy_helper.to_array(z.attribute[0].t).any()
            assert n.output[0] in {i for need in needs[step + 1:] for i in need}
            W, R, B = (numpy_helper.to_array(inits[n.input[j]]).astype(np.float32) for j in (1, 2, 3))
            H = attr["hidden_size"]
            head["lstm"].append({"x": n.input[0], "y": n.output[0], "I": int(W.shape[2]), "H": int(H),
                                 "W": add(W.tobytes()), "R": add(R.tobytes()), "B": add(B.tobytes())})
            step += 1
    text = json.dumps(head).encode()
    text += b" " * (-(4 + len(text)) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<I", len(text)) + text + b"".join(blobs))


if __name__ == "__main__":
    split(sys.argv[1], sys.argv[2])
