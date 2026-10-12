"""Add GStreamer tensor ids to the YuNet ONNX model, for onnxinference.

onnxinference (1.26) names each output tensor from the model's custom
metadata, `<output name> -> <tensor id>`, and refuses models without it.
Writes a copy with ids `yunet-2026may-out-<output>` (e.g.
yunet-2026may-out-cls-8), which yunettensordec looks up.

    python3 scripts/yunet_tensor_ids.py <yunet.onnx> <out.onnx>

Needs the `onnx` package (Debian: python3-onnx).
"""

import sys

import onnx

src, dst = sys.argv[1:3]
model = onnx.load(src)
del model.metadata_props[:]
for output in model.graph.output:
    entry = model.metadata_props.add()
    entry.key = output.name
    entry.value = "yunet-2026may-out-" + output.name.replace("_", "-")
onnx.save(model, dst)
print({p.key: p.value for p in model.metadata_props})
