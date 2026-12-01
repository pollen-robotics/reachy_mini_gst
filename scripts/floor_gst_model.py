"""Make Navette's floor segmentation model usable by GStreamer's onnxinference (1.26).

The model (floor_seg project, e.g. `hf download SteveNguyen/reachy-mini-floor-seg-dev
--include "v10c_crossdoor/floor.onnx"`) takes the whole camera view squashed to
320x192, RGB, ImageNet-normalised, and gives 3 channels of logits at that size.
Two changes, written to a copy:

- Normalisation. onnxinference hands float models raw 0..255 RGB planes, and
  its offset and scale are one number for all channels: a Sub and a Div by
  the ImageNet mean and std (per channel, in 0..255 units) are prepended, as
  Navette's FloorModel does it in numpy.
- Tensor ids. onnxinference names each output tensor from the model's custom
  metadata (`<output name> -> <tensor id>`) and refuses models without it:
  `floor-seg-out-logits`.

    uv run --with onnx python scripts/floor_gst_model.py <floor.onnx> <out.onnx>
"""

import sys

import onnx
from onnx import TensorProto, helper

src, dst = sys.argv[1:3]
model = onnx.load(src)
graph = model.graph

(normed,) = graph.input
dims = [d.dim_value for d in normed.type.tensor_type.shape.dim]
raw = helper.make_tensor_value_info("input_rgb", TensorProto.FLOAT, dims)
mean = [0.485 * 255, 0.456 * 255, 0.406 * 255]
std = [0.229 * 255, 0.224 * 255, 0.225 * 255]
graph.initializer.extend(
    [
        helper.make_tensor("imagenet_mean", TensorProto.FLOAT, [1, 3, 1, 1], mean),
        helper.make_tensor("imagenet_std", TensorProto.FLOAT, [1, 3, 1, 1], std),
    ]
)
prologue = [
    helper.make_node("Sub", ["input_rgb", "imagenet_mean"], ["input_centred"]),
    helper.make_node("Div", ["input_centred", "imagenet_std"], [normed.name]),
]
for node in reversed(prologue):
    graph.node.insert(0, node)
graph.input.remove(normed)
graph.input.insert(0, raw)

del model.metadata_props[:]
for output in graph.output:
    entry = model.metadata_props.add()
    entry.key = output.name
    entry.value = "floor-seg-out-" + output.name.replace("_", "-")

onnx.checker.check_model(model)
model = onnx.shape_inference.infer_shapes(model)
onnx.save(model, dst)
print("input:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in graph.input])
print({p.key: p.value for p in model.metadata_props})
