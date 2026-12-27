"""Offline, opt-in TensorRT Conv/GELU compatibility experiment.

Never replaces the signed NEXO model, engine cache, or vehicle inference.
The TensorRT 10.3 fused depthwise Conv/GELU error is not yet understood.
This produces a *candidate* ONNX with a local FP32 GELU island only for
independent compilation and numerical comparison.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

MODEL_SHA = "f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5"
CONV = "vision/node_conv2d_1"
GELU = "vision/node_gelu_1"


def retype_bridged_images_for_trt(model):
  """Retype exact signed-model UINT8 -> Identity -> Cast(fp16) image bridges.

  This matches the separately built 2026-11-13 experiment. The Cast stays
  intact; only the input and its immediate Identity output are retyped.
  TensorRT rejects UINT8 intermediate tensors. No production graph is touched.
  """
  from onnx import TensorProto

  inputs = {value.name: value for value in model.graph.input}
  nodes = {node.name: node for node in model.graph.node}
  info = {value.name: value for value in model.graph.value_info}
  for image, bridge_name, intermediate in (
      ("img", "bridge_img", "vision/img"),
      ("big_img", "bridge_big_img", "vision/big_img"),
  ):
    bridge = nodes.get(bridge_name)
    if (bridge is None or bridge.op_type != "Identity"
        or list(bridge.input) != [image] or list(bridge.output) != [intermediate]):
      raise ValueError(f"Unexpected image bridge: {bridge_name}")
    entry = inputs.get(image)
    if entry is None or entry.type.tensor_type.elem_type != TensorProto.UINT8:
      raise ValueError(f"Expected UINT8 image input: {image}")
    consumers = [node for node in model.graph.node if intermediate in node.input]
    if len(consumers) != 1 or consumers[0].op_type != "Cast":
      raise ValueError(f"Expected single FP16 Cast after {bridge_name}")
    cast = consumers[0]
    targets = [attr.i for attr in cast.attribute if attr.name == "to"]
    if len(cast.input) != 1 or len(cast.output) != 1 or targets != [TensorProto.FLOAT16]:
      raise ValueError(f"Unexpected image Cast: {cast.name}")
    # ONNX value_info is optional. The signed model omits the Identity
    # output annotation for vision/img on some exports. Its type is
    # constrained by the checked Identity bridge and UINT8 graph input.
    # Only retype a stored annotation when one actually exists.
    annotation = info.get(intermediate)
    if annotation is not None and annotation.type.tensor_type.elem_type != TensorProto.UINT8:
      raise ValueError(f"Unexpected Identity value_info type: {intermediate}")
    entry.type.tensor_type.elem_type = TensorProto.FLOAT16
    if annotation is not None:
      annotation.type.tensor_type.elem_type = TensorProto.FLOAT16


def make_candidate(source, destination, trt_ready=False):
  import onnx

  source = Path(source).resolve(strict=True)
  # Resolve the parent only. An existing dangling output symlink must be refused.
  destination = Path(destination)
  destination = destination.parent.resolve() / destination.name
  if source == destination:
    raise ValueError("Refusing to overwrite the original model")
  if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError("Only the exact signed NEXO ONNX model may be examined")
  if destination.exists() or destination.is_symlink():
    raise FileExistsError("Candidate destination must not exist")

  destination.parent.mkdir(parents=True, exist_ok=True)
  # As in carrot_light2_seed_candidates, infer types on disk. Keep neither
  # full inferred graph while loading, editing or checking the other one.
  with tempfile.TemporaryDirectory(prefix=".shape-", dir=destination.parent) as work:
    inferred = Path(work) / "inferred.onnx"
    staged = Path(work) / "island.onnx"
    onnx.checker.check_model(str(source), full_check=True)
    onnx.shape_inference.infer_shapes_path(str(source), str(inferred), check_type=True, strict_mode=True)
    types = _tensor_types(inferred)
    inferred.unlink()
    boundary, output = _save_island(source, staged, trt_ready, types)
    onnx.checker.check_model(str(staged), full_check=True)
    onnx.shape_inference.infer_shapes_path(str(staged), str(inferred), check_type=True, strict_mode=True)
    converted = _tensor_types(inferred)
    if any(converted.get(name) != onnx.TensorProto.FLOAT for name in (boundary, output)):
      raise ValueError("Missing inferred FP32 island")
    if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SHA:
      raise ValueError("Original model changed during conversion")
    candidate_sha = hashlib.sha256(staged.read_bytes()).hexdigest()
    os.link(staged, destination)
  return {"source_sha256": MODEL_SHA,
          "candidate_sha256": candidate_sha,
          "candidate": str(destination),
          "experiment": "FP32 GELU island, FP16 interface" + (", FP16 bridged image inputs" if trt_ready else ""),
          "trt_parser_ready": trt_ready,
          "vehicle_approved": False,
          "numerical_equivalence_verified": False,
          "tensorrt_engine_verified": False}


def _tensor_types(path):
  import onnx
  graph = onnx.load(str(path), load_external_data=False).graph
  return {v.name: v.type.tensor_type.elem_type for v in (*graph.input, *graph.value_info, *graph.output)}


def _save_island(source, destination, trt_ready, types):
  import onnx
  from onnx import TensorProto, helper
  model = onnx.load(str(source), load_external_data=False)
  nodes = {node.name: node for node in model.graph.node}
  if CONV not in nodes or GELU not in nodes:
    raise ValueError("Expected Conv/GELU node pair missing")
  conv, gelu = nodes[CONV], nodes[GELU]
  if conv.op_type != "Conv" or gelu.op_type != "Gelu":
    raise ValueError("Unexpected Conv/GELU operator types")
  if len(conv.output) != 1 or len(gelu.input) != 1 or len(gelu.output) != 1:
    raise ValueError("Unexpected Conv/GELU arity")
  boundary = conv.output[0]
  if gelu.input[0] != boundary:
    raise ValueError("Conv is not directly followed by Gelu")
  consumers = [n.name for n in model.graph.node if boundary in n.input]
  if consumers != [GELU]:
    raise ValueError("Conv output has additional consumers")
  if any(value.name == boundary for value in model.graph.output):
    raise ValueError("Conv boundary is a graph output")
  original_output = gelu.output[0]
  if not original_output or not boundary:
    raise ValueError("Empty tensor name")

  for name in (boundary, original_output):
    if types.get(name) != TensorProto.FLOAT16:
      raise ValueError("Expected FP16 boundary and GELU output")

  # Force the GELU input/output through FP32 with explicit Cast operators.
  # The original graph remains immutable. This MAY prevent a fused FP16
  # kernel selection failure, but changes rounding and is NOT a vehicle fix.
  names = {v for node in model.graph.node for v in (*node.input, *node.output)}
  names.update(v.name for v in (*model.graph.input, *model.graph.output, *model.graph.value_info))
  fp32_input = boundary + "__nexo_diag_fp32"
  fp32_output = original_output + "__nexo_diag_fp32"
  if any(name in names for name in (fp32_input, fp32_output)):
    raise ValueError("Diagnostic tensor names already exist")
  idx = next(i for i, node in enumerate(model.graph.node) if node.name == GELU)
  cast_in = helper.make_node("Cast", [boundary], [fp32_input],
                             name="nexo_diag_cast_gelu_input_fp32", to=TensorProto.FLOAT)
  cast_out = helper.make_node("Cast", [fp32_output], [original_output],
                              name="nexo_diag_cast_gelu_output_fp16", to=TensorProto.FLOAT16)
  gelu.input[0] = fp32_input
  gelu.output[0] = fp32_output
  model.graph.node.insert(idx, cast_in)
  model.graph.node.insert(idx + 2, cast_out)
  if trt_ready:
    retype_bridged_images_for_trt(model)
  onnx.save(model, str(destination))
  return fp32_input, fp32_output


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True,
                      help="New offline candidate path; never use runtime cache or original ONNX")
  parser.add_argument("--trt-ready", action="store_true",
                      help="Additionally retype the exact UINT8 Identity image bridges to FP16; for isolated trtexec only")
  args = parser.parse_args()
  destination = args.output.parent.resolve() / args.output.name
  protected = Path("/opt/carrot-jetlink")
  if destination == protected or protected in destination.parents:
    parser.error("Refusing to write under the live Jetson runtime")
  print(json.dumps(make_candidate(args.source, destination, trt_ready=args.trt_ready), indent=2))


if __name__ == "__main__":
  main()
