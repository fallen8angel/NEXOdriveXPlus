"""CPU-only invariants for isolated Carrot N16 stateful image patch."""
import pytest
from pathlib import Path

onnx = pytest.importorskip("onnx")
np = pytest.importorskip("numpy")
from onnx import TensorProto, helper, numpy_helper

from openpilot.tools.jetson.nexo_n16_trt_trial import patch_stateful_images, prepare_onnx_separately, validate_build_profile


def _sample_model(op="Concat", state_dtype=TensorProto.UINT8):
  graph = helper.make_graph(
    [
      helper.make_node("Slice", ["state_img_q", "starts", "ends", "axes", "steps"],
                       ["old_frame"], name="slice"),
      helper.make_node("Unsqueeze", ["new_img", "unsqueeze_axes"], ["new_frame"], name="unsqueeze"),
      helper.make_node(op, ["old_frame", "new_frame"], ["next_state_img_q"], name="join", axis=1)
    ],
    "stateful-image-queue",
    [
      helper.make_tensor_value_info("new_img", TensorProto.UINT8, [1, 3]),
      helper.make_tensor_value_info("state_img_q", state_dtype, [1, 2, 3]),
    ],
    [helper.make_tensor_value_info("next_state_img_q", TensorProto.UINT8, [1, 2, 3])],
    initializer=[
      numpy_helper.from_array(np.array([1], np.int64), name="starts"),
      numpy_helper.from_array(np.array([2], np.int64), name="ends"),
      numpy_helper.from_array(np.array([1], np.int64), name="axes"),
      numpy_helper.from_array(np.array([1], np.int64), name="steps"),
      numpy_helper.from_array(np.array([1], np.int64), name="unsqueeze_axes"),
    ],
    value_info=[
      helper.make_tensor_value_info("old_frame", TensorProto.UINT8, [1, 1, 3]),
      helper.make_tensor_value_info("new_frame", TensorProto.UINT8, [1, 1, 3]),
    ],
  )
  return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])


def test_n16_byte_preserving_queue_promotes_only_image_tensors():
  model = _sample_model()
  before = [(node.name, node.op_type, list(node.input), list(node.output)) for node in model.graph.node]
  patch_stateful_images(model)
  onnx.checker.check_model(model)
  after = [(node.name, node.op_type, list(node.input), list(node.output)) for node in model.graph.node]
  assert before == after
  fields = {item.name: item.type.tensor_type.elem_type for item in
            [*model.graph.input, *model.graph.value_info, *model.graph.output]}
  assert all(fields[name] == TensorProto.FLOAT16 for name in (
    "new_img", "state_img_q", "old_frame", "new_frame", "next_state_img_q"
  ))


def test_n16_patch_refuses_unknown_image_arithmetic():
  model = _sample_model(op="Add")
  with pytest.raises(ValueError, match="Unsupported image queue operation"):
    patch_stateful_images(model)


def test_n16_patch_refuses_unexpected_input_type():
  model = _sample_model(state_dtype=TensorProto.FLOAT16)
  with pytest.raises(ValueError, match="Expected UINT8"):
    patch_stateful_images(model)


def test_n16_patch_refuses_undocumented_image_domain():
  model = _sample_model()
  model.graph.node[0].domain = "custom.unsafe"
  with pytest.raises(ValueError, match="Unknown image queue domain"):
    patch_stateful_images(model)


def test_n16_memory_profile_validation():
  assert validate_build_profile(None, 3) is None
  assert validate_build_profile(256, 0) == 256 * 1024 * 1024
  assert validate_build_profile(512, 1) == 512 * 1024 * 1024
  for invalid in (128, 255, 1025, -1, True, '256'):
    with pytest.raises(ValueError, match='workspace_mib'):
      validate_build_profile(invalid, 0)
  for invalid in (-1, 4, True, '0'):
    with pytest.raises(ValueError, match='optimization_level'):
      validate_build_profile(256, invalid)


def test_separate_onnx_preprocessor_keeps_graph_operations(tmp_path):
  source, target = tmp_path / 'n16-input.onnx', tmp_path / 'n16-prepatched.onnx'
  original = _sample_model()
  onnx.save(original, str(source))
  phases = []
  prepare_onnx_separately(source, target, lambda model: None, on_phase=phases.append)
  assert phases == ['onnx_load', 'onnx_retype', 'onnx_check', 'onnx_save', 'onnx_prepatch_complete']
  patched = onnx.load(str(target))
  onnx.checker.check_model(patched)
  assert [n.op_type for n in patched.graph.node] == [n.op_type for n in original.graph.node]
  assert patched.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT16
  assert patched.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16


def test_separate_onnx_preprocessor_rejects_symlink(tmp_path):
  source, target = tmp_path / 'source.onnx', tmp_path / 'patched.onnx'
  real_source = tmp_path / 'actual.onnx'
  onnx.save(_sample_model(), str(real_source))
  source.symlink_to(real_source)
  with pytest.raises(ValueError, match='symlink'):
    prepare_onnx_separately(source, target, lambda model: None)
  assert not target.exists()


def test_whole_carrot_probe_requires_bounded_native_profile():
  from openpilot.tools.jetson.nexo_n16_trt_trial import validate_whole_carrot_mode
  profile = dict(split_builder=True, workspace_mib=256, optimization_level=3,
                 tactic_dram_mib=512, other_mode=False)
  validate_whole_carrot_mode(True, **profile)
  for invalid in (dict(split_builder=False), dict(workspace_mib=None), dict(workspace_mib=1024),
                  dict(optimization_level=0), dict(tactic_dram_mib=1024), dict(other_mode=True)):
    with pytest.raises(ValueError, match='Whole Carrot probe requires'):
      validate_whole_carrot_mode(True, **{**profile, **invalid})
  with pytest.raises(ValueError, match='boolean'):
    validate_whole_carrot_mode(1, **profile)


def test_whole_carrot_probe_invalid_profile_fails_before_device_access():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  def guard():
    pytest.fail('invalid profile must not touch the device')
  with pytest.raises(ValueError, match='Whole Carrot probe requires'):
    trial(guard, whole_carrot_probe=True, split_builder=True, workspace_mib=256,
          tactic_dram_mib=512, partition_gpu_parity=True)


def test_whole_carrot_plan_handoff_rejects_partial_or_replaced_plan(tmp_path):
  from openpilot.tools.jetson.nexo_n16_trt_trial import MODEL_SHA, digest, verify_whole_plan_receipt
  plan = tmp_path / 'trial.plan'
  plan.write_bytes(b'synthetic plan fixture')
  receipt = {'state': 'whole_plan_built', 'model_sha256': MODEL_SHA,
             'production_engine_published': False, 'engine_bytes': plan.stat().st_size,
             'engine_sha256': digest(plan)}
  verify_whole_plan_receipt(plan, receipt)
  for change in ({'state': 'running'}, {'model_sha256': 'unknown'},
                 {'engine_bytes': 0}, {'production_engine_published': True}):
    with pytest.raises(ValueError, match='plan identity'):
      verify_whole_plan_receipt(plan, {**receipt, **change})
  plan.write_bytes(b'changed engine content')
  with pytest.raises(ValueError, match='plan identity'):
    verify_whole_plan_receipt(plan, receipt)
  plan.unlink()
  plan.symlink_to(tmp_path / 'missing')
  with pytest.raises(ValueError, match='plan identity'):
    verify_whole_plan_receipt(plan, receipt)


def test_whole_carrot_probe_requires_exact_vendor_sources(tmp_path, monkeypatch):
  import json
  from openpilot.tools.jetson import nexo_n16_upstream_audit as audit
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  vendor = tmp_path / audit.VENDOR
  vendor.mkdir(parents=True)
  source = vendor / 'onnx_patch.py'
  source.write_bytes(b'pinned code')
  monkeypatch.setattr(audit, 'BLOBS', {'onnx_patch.py': audit.blob_id(b'pinned code')})
  manifest = tmp_path / 'NEXO_RUNTIME.json'
  manifest.write_text(json.dumps({'carrot_commit': audit.PINNED_CARROT_COMMIT}))
  assert verify_whole_vendor(tmp_path) == audit.PINNED_CARROT_COMMIT
  source.write_bytes(b'changed code')
  with pytest.raises(ValueError, match='vendor source mismatch'):
    verify_whole_vendor(tmp_path)
  manifest.write_text(json.dumps({'carrot_commit': 'other'}))
  with pytest.raises(ValueError, match='vendor manifest mismatch'):
    verify_whole_vendor(tmp_path)


def test_whole_low_memory_profile_isolated_and_rejects_other_combinations():
  from openpilot.tools.jetson.nexo_n16_trt_trial import validate_whole_carrot_mode, whole_low_memory_profile, trial
  profile = dict(split_builder=True, workspace_mib=256, optimization_level=0,
                 tactic_dram_mib=256, other_mode=False)
  validate_whole_carrot_mode(True, **profile)
  assert whole_low_memory_profile(True, 0, 256)
  assert not whole_low_memory_profile(False, 0, 256)
  assert not whole_low_memory_profile(True, 3, 512)
  for invalid in (dict(optimization_level=3), dict(tactic_dram_mib=512),
                  dict(workspace_mib=128), dict(other_mode=True)):
    with pytest.raises(ValueError, match='Whole Carrot probe requires'):
      validate_whole_carrot_mode(True, **{**profile, **invalid})
  def guard():
    pytest.fail('invalid profile must not touch device')
  with pytest.raises(ValueError):
    trial(guard, split_builder=True, workspace_mib=256, optimization_level=0, tactic_dram_mib=256)


def test_low_memory_child_forwards_actual_profile(monkeypatch, tmp_path):
  from openpilot.tools.jetson import nexo_n16_trt_trial as mod
  calls = []
  monkeypatch.setattr(mod, 'verify_whole_vendor', lambda release: None)
  monkeypatch.setattr(mod, '_build_whole_plan', lambda *args, **kwargs: calls.append((args, kwargs)))
  mod._whole_builder_child(tmp_path, tmp_path, tmp_path / 'plan', tmp_path / 'model', {}, 0, 256)
  args, kwargs = calls[0]
  assert args[4:8] == (256 * 1024**2, 0, True, 256)
  assert kwargs == {'isolated': True}
