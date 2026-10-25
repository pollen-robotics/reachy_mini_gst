"""Make the YuNet ONNX model usable by GStreamer's onnxinference (1.26).

Two changes, written to a copy:

- Tensor ids. onnxinference names each output tensor from the model's custom
  metadata (`<output name> -> <tensor id>`) and refuses models without it.
  Ids are `yunet-2026may-out-<output>` (e.g. yunet-2026may-out-cls-8), which
  yunettensordec looks up.
- RGB input. onnxinference always hands models RGB channel order (it swaps
  BGR frames to R, G, B planes), but YuNet expects OpenCV's BGR. A Gather on
  the channel axis, indices [2, 1, 0], is prepended so the copy takes RGB.
- The frame size, fixed. YuNet's anchor grid needs height and width
  multiples of 32; like FaceDetector, the copy pads the bottom and right with
  zeros up to the next multiple ((-size) mod 32), so 320x180 frames need no
  videobox. The size and the padding are constants: XNNPACK only takes a
  Conv whose input shape is known when the session is built.

    python3 scripts/yunet_gst_model.py <yunet.onnx> <out.onnx> [width height]

(default 320 180, the daemon's detection frames).

Needs the `onnx` package (Debian: python3-onnx).
"""

import sys

import onnx
from onnx import TensorProto, helper

src, dst = sys.argv[1:3]
width, height = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 3 else (320, 180)
model = onnx.load(src)
graph = model.graph

# RGB input -> Gather(axis=1, [2, 1, 0]) -> Pad(bottom, right) -> the original input name.
(bgr,) = graph.input
rgb = helper.make_tensor_value_info("input_rgb", bgr.type.tensor_type.elem_type, [1, 3, height, width])
graph.initializer.extend(
    [
        helper.make_tensor("rgb_to_bgr", TensorProto.INT64, [3], [2, 1, 0]),
        # [N, C, H, W begins] then [N, C, H, W ends]: only H and W ends grow.
        helper.make_tensor("pads", TensorProto.INT64, [8], [0, 0, 0, 0, 0, 0, -height % 32, -width % 32]),
        helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
    ]
)
prologue = [
    helper.make_node("Gather", ["input_rgb", "rgb_to_bgr"], ["input_bgr"], axis=1),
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
model = onnx.shape_inference.infer_shapes(model)
onnx.save(model, dst)
print("input:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in graph.input])
print({p.key: p.value for p in model.metadata_props})
