"""CPU-only checkpoint identity and focused arithmetic regression tests."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_checkpoint as checkpoint
from openpilot.tools.jetson import carrot_external_focus as focus
from openpilot.tools.jetson import carrot_external_partb_refine as refine
from openpilot.tools.jetson import carrot_external_three_stage as three
from openpilot.tools.jetson.nexo_n16_diagnostics import save_json


def test_completed_leaf_receipts_are_bound_to_release_runtime_and_dependencies(tmp_path):
  cache, release, stage = (tmp_path / n for n in ('cache', 'release', 'stage'))
  for path in (cache, release, stage):
    path.mkdir()
  (release / 'SOURCE_COMMIT').write_text('a' * 40)
  role = 'split_refine_probe_427_437'
  for name in checkpoint.dependencies(role):
    if name.startswith('split_') and name.endswith('.json'):
      save_json(stage / name, {'state': 'measured', 'control_exact': True, 'process_peak_rss_bytes': 100})
    else:
      (stage / name).write_bytes(name.encode())
  runtime = {'ort_binary_sha256': 'b' * 64, 'ort': 'fixture'}
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': runtime})
  identity = {'model_sha256': 'c' * 64, 'frames': 3}
  result = {'state': 'measured', 'controls_exact': True, 'metric': {'outside_tolerance': 42},
            'gpu_build_authorized': False}
  first = checkpoint.Checkpoint(cache, release, stage, identity)
  assert first.get(role) is None
  first.put(role, result)
  assert first.summary()['new_saved_roles'] == [role]
  second = checkpoint.Checkpoint(cache, release, stage, identity)
  assert second.get(role) == result
  assert second.summary()['reused_roles'] == [role]
  assert second.summary()['identity_status'] == 'same_identity'
  assert second.summary()['loaded_roles'] == 1
  save_json(stage / 'split_refine_anchor_427.json',
            {'state': 'measured', 'control_exact': True, 'process_peak_rss_bytes': 999})
  assert second.get(role) == result
  assert checkpoint.Checkpoint(cache, release, stage, {**identity, 'frames': 140}).get(role) is None
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': {**runtime, 'ort': 'changed'}})
  assert second.get(role) is None
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': runtime})
  (stage / 'refine-427-right.onnx').write_bytes(b'changed artifact')
  assert second.get(role) is None
  (stage / 'refine-427-right.onnx').write_bytes(b'refine-427-right.onnx')
  assert second.get(role) == result
  (release / 'SOURCE_COMMIT').write_text('d' * 40)
  changed = checkpoint.Checkpoint(cache, release, stage, identity)
  assert changed.get(role) is None
  assert changed.summary()['identity_status'] == 'identity_mismatch'
  assert changed.summary()['reuse_misses'][role] == 'no_matching_receipt'


def test_checkpoint_refuses_untrusted_or_tampered_evidence(tmp_path):
  (tmp_path / 'SOURCE_COMMIT').write_text('a' * 40)
  cp = checkpoint.Checkpoint(tmp_path, tmp_path, tmp_path, {})
  role = 'split_refine_probe_427_437'
  cp.key = lambda _role: 'key'
  cp.put(role, {'state': 'measured', 'controls_exact': False, 'gpu_build_authorized': False})
  assert not cp.path.exists()
  result = {'state': 'measured', 'controls_exact': True, 'gpu_build_authorized': False}
  cp.put(role, result)
  payload = json.loads(cp.path.read_text())
  payload['entries'][role]['result']['state'] = 'forged'
  save_json(cp.path, payload)
  other = checkpoint.Checkpoint(tmp_path, tmp_path, tmp_path, {})
  other.key = lambda _role: 'key'
  assert other.get(role) is None
  assert not checkpoint.dependencies('split_build_left')


def test_explicit_fp32_add_then_fp16_rounding_is_measured_not_assumed():
  a = np.array([1., 0.25], dtype=np.float16)
  b = np.array([0.125, 0.5], dtype=np.float16)
  exact = np.array([1.125, 0.75], dtype=np.float16)
  assert focus.add_rounding((a, b), exact)['outside_tolerance'] == 0
  observed = exact.copy()
  observed[0] = np.float16(1.25)
  assert focus.add_rounding((a, b), observed)['outside_tolerance'] == 1
  with pytest.raises(ValueError, match='FP16'):
    focus.add_rounding((a.astype(np.float32), b), exact)


def probe_comparison(a, b, *, index=528, name='masked_fill'):
  port = SimpleNamespace(name=name, type='tensor(float16)', shape=[3])
  values, details = {}, {}
  for side, value in (('whole', a), ('right', b)):
    values[side], details[side] = refine.internal_probe_value(port, value)
  return refine.compare_internal_probe(427, index, name, values, details)


def test_masked_probe_records_negative_inf_positions_without_finite_parity_credit():
  a = np.array([1, -np.inf, 2], dtype=np.float16)
  b = np.array([1, -np.inf, 2.25], dtype=np.float16)
  row = probe_comparison(a, b)
  assert row['state'] == 'masked_probe_observed'
  assert row['metric'] is None
  assert row['mask_positions_equal'] is True
  assert row['mask_semantics_verified'] is False
  assert row['probe_contracts']['whole']['negative_inf_count'] == 1
  assert row['finite_subset_metric']['outside_tolerance'] == 1
  other = probe_comparison(a, b[::-1].copy())
  assert other['mask_positions_equal'] is True
  changed = probe_comparison(a, np.array([-np.inf, 1, 2], dtype=np.float16))
  assert changed['mask_positions_equal'] is False
  assert changed['mask_position_mismatches'] == 2
  assert not checkpoint.Checkpoint.reusable('split_refine_probe_427_528',
    {**row, 'controls_exact': True, 'gpu_build_authorized': False})


def test_internal_probe_distinguishes_invalid_values_and_preserves_finite_comparison():
  a = np.array([1, 2, 3], dtype=np.float16)
  assert probe_comparison(a, a)['metric']['passed'] is True
  assert probe_comparison(a, a.astype(np.float32))['state'] == 'unsupported_probe_contract'
  assert probe_comparison(a, a[:2])['state'] == 'unsupported_probe_contract'
  for nonfinite in (np.nan, np.inf):
    b = np.array([1, nonfinite, 3], dtype=np.float16)
    assert probe_comparison(a, b)['state'] == 'unsupported_probe_nonfinite'
  b = np.array([1, -np.inf, 3], dtype=np.float16)
  assert probe_comparison(a, b, index=529)['state'] == 'unsupported_probe_nonfinite'


def test_optional_probe_never_weakens_public_output_or_input_contract():
  def port(name):
    return SimpleNamespace(name=name, type='tensor(float16)', shape=[3])

  clean = np.ones(3, dtype=np.float16)
  bad = np.array([1, -np.inf, 3], dtype=np.float16)
  class Session:
    def __init__(self, public):
      self.public = public

    def get_inputs(self):
      return [port('input')]

    def get_outputs(self):
      return [port('outputs'), port('masked_fill')]

    def run(self, names, feeds):
      return [self.public, bad]

  public, _, detail = refine.call_internal_probe(Session(clean), {'input': clean}, 'masked_fill')
  assert np.array_equal(public['outputs'], clean)
  assert detail['negative_inf_count'] == 1
  with pytest.raises(ValueError, match='outputs'):
    refine.call_internal_probe(Session(bad), {'input': clean}, 'masked_fill')
  with pytest.raises(ValueError, match='input'):
    refine.call_internal_probe(Session(clean), {'input': bad}, 'masked_fill')


def test_report_distinguishes_unmeasured_and_masked_probes():
  row = {'state': 'masked_probe_observed', 'index': 528, 'controls_exact': True, 'metric': None}
  measured = {'state': 'measured', 'index': 341, 'controls_exact': True,
              'metric': {'passed': False}}
  receipt = three.report({'split_refine_probe_427_528': row, 'split_focus_middle_341': measured})
  assert receipt['diagnostic_coverage_complete'] is False
  assert receipt['trace_coverage']['exceptional_or_untrusted'][0]['index'] == 528
  assert 640 in receipt['trace_coverage']['unmeasured_indices']
  assert receipt['middle_trace']['first_sampled_outside']['index'] == 341
  assert receipt['gpu_build_authorized'] is False
  assert receipt['production_activation_allowed'] is False


def test_joint_add437_keeps_original_output_control(tmp_path):
  onnx = pytest.importorskip('onnx')
  pytest.importorskip('onnxruntime')
  from onnx import TensorProto, helper
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [2])
  names = ('mul_35', 'add_34', 'add_35')
  graph = helper.make_graph([
    helper.make_node('Identity', ['x'], [names[0]]),
    helper.make_node('Identity', ['z'], [names[1]]),
    helper.make_node('Add', list(names[:2]), [names[2]]),
    helper.make_node('Identity', [names[2]], ['y']),
  ], 'joint-add-fixture', [port('x'), port('z')], [port('y')],
    value_info=[port(name) for name in names])
  model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 17)])
  source = tmp_path / 'fixture.onnx'
  onnx.save(model, str(source))
  x = np.array([1., 2.], dtype=np.float16)
  z = np.array([0.5, 0.25], dtype=np.float16)
  values, exact = focus.capture_add_triplet(tmp_path, source, {'x': x, 'z': z},
                                           {'y': x + z}, names, 'fixture')
  assert exact is True
  assert focus.add_rounding(values[:2], values[2])['passed'] is True
  assert not (tmp_path / 'focus-add437-joint-fixture.onnx').exists()
