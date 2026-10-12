"""Make the YuNet ONNX model usable by GStreamer's onnxinference (1.26).

Two changes, written to a copy:

- Tensor ids. onnxinference names each output tensor from the model's custom
  metadata (`<output name> -> <tensor id>`) and refuses models without it.
  Ids are `yunet-2026may-out-<output>` (e.g. yunet-2026may-out-cls-8), which
  yunettensordec looks up.
- RGB input. onnxinference always hands models RGB channel order (it swaps
  BGR frames to R, G, B planes), but YuNet expects OpenCV's BGR. A Gather on
  the channel axis, indices [2, 1, 0], is prepended so the copy takes RGB.
- Any input size. YuNet's anchor grid needs height and width multiples of
  32; like FaceDetector, the copy pads the bottom and right with zeros up to
  the next multiple ((-size) mod 32), so 320x180 frames need no videobox.

    python3 scripts/yunet_gst_model.py <yunet.onnx> <out.onnx>

Needs the `onnx` package (Debian: python3-onnx).
"""

import sys

import onnx
from onnx import TensorProto, helper

src, dst = sys.argv[1:3]
model = onnx.load(src)
graph = model.graph

# RGB input -> Gather(axis=1, [2, 1, 0]) -> Pad(bottom, right) -> the original input name.
(bgr,) = graph.input
rgb = helper.make_tensor_value_info(
    "input_rgb", bgr.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in bgr.type.tensor_type.shape.dim]
)
graph.initializer.extend(
    [
        helper.make_tensor("rgb_to_bgr", TensorProto.INT64, [3], [2, 1, 0]),
        helper.make_tensor("hw_axes", TensorProto.INT64, [2], [2, 3]),
        helper.make_tensor("stride", TensorProto.INT64, [1], [32]),
        helper.make_tensor("no_pads", TensorProto.INT64, [6], [0] * 6),
        helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
    ]
)
prologue = [
    helper.make_node("Gather", ["input_rgb", "rgb_to_bgr"], ["input_bgr"], axis=1),
    helper.make_node("Shape", ["input_bgr"], ["input_shape"]),
    helper.make_node("Gather", ["input_shape", "hw_axes"], ["input_hw"], axis=0),
    helper.make_node("Neg", ["input_hw"], ["minus_hw"]),
    # Mod with fmod=0 follows the divisor's sign: (-180) mod 32 = 12.
    helper.make_node("Mod", ["minus_hw", "stride"], ["pad_hw"]),
    # [N, C, H, W begins] then [N, C, H, W ends]: only H and W ends grow.
    helper.make_node("Concat", ["no_pads", "pad_hw"], ["pads"], axis=0),
    helper.make_node("Pad", ["input_bgr", "pads", "zero"], [bgr.name], mode="constant"),
]
for node in reversed(prologue):
    graph.node.insert(0, node)
graph.input.remove(bgr)
graph.input.insert(0, rgb)

del model.metadata_props[:]
for output in graph.output:
    entry = model.metadata_props.add()
    entry.key = output.name
    entry.value = "yunet-2026may-out-" + output.name.replace("_", "-")

onnx.checker.check_model(model)
onnx.save(model, dst)
print("input:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in graph.input])
print({p.key: p.value for p in model.metadata_props})
