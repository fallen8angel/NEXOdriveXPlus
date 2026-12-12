import json
import sys
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import pytest

from openpilot.tools.jetson import nexo_n16_gpu_trace as trace, nexo_n16_split_gpu as split
from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
from openpilot.tools.jetson.nexo_n16_diagnostics import classify_trial
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import save_arrays
from openpilot.tools.jetson.nexo_n16_trt_trial import trial


def left_model():
  def value(name, dtype):
    return h.make_tensor_value_info(name, dtype, [1, 4])
  graph = h.make_graph([
    h.make_node('Identity', ['state_img_q'], ['next_state_img_q']),
    h.make_node('Cast', ['new_img'], ['pixels'], to=T.FLOAT),
    h.make_node('Add', ['pixels', 'bias'], ['boundary'], name='sum'),
  ], 'trace_left', [value('new_img', T.UINT8), value('state_img_q', T.UINT8)],
     [value('boundary', T.FLOAT), value('next_state_img_q', T.UINT8)],
     initializer=[h.make_tensor('bias', T.FLOAT, [1], [0.25])],
     value_info=[value('pixels', T.FLOAT)])
  return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])


@pytest.mark.parametrize('damage,expected', [
  ('none', 'within_tolerance_at_checkpoint'),
  ('output', 'output_exceeds_tolerance_with_operands_in_tolerance'),
  ('operand', 'trace_upstream_operands'),
  ('tap', 'instrumentation_changed_boundary'),
])
def test_trace_keeps_plain_engine_as_control_and_identifies_mismatching_operands(tmp_path, monkeypatch, damage, expected):
  source = tmp_path / 'left.onnx'
  onnx.save(left_model(), source)
  before = source.read_bytes()
  save_arrays(tmp_path / 'first-boundary.npz', {'boundary': np.full((1, 4), 0.25, np.float32)})
  trace.trace_cpu(tmp_path, ['boundary'], patched=False)
  meta = trace.trace_cpu(tmp_path, ['boundary'], patched=True)
  assert meta['boundary_errors'] == {'boundary': 0}
  (tmp_path / 'trace_patched-result.json').write_text(json.dumps(meta))
  split.prepare_half(tmp_path, 'left')
  for stem in ('left', 'left-trace'):
    plan = tmp_path / (stem + '.plan')
    plan.write_bytes(stem.encode())
    (tmp_path / ('build_' + stem.replace('-', '_') + '-result.json')).write_text(
      json.dumps({'bytes': plan.stat().st_size, 'sha256': split.digest(plan)}))
  closed = []
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt.engine',
                      SimpleNamespace(TrtEngine=lambda p: SimpleNamespace(close=lambda: closed.append(p))))
  class EmulatedSession:
    def __init__(self, engine, path):
      self.session = cpu_session(path)
      self.traced = path.name == 'left-trace-trt.onnx'
      self.last_call_ms = {'stage_inputs': 0.0, 'engine_and_sync': 0.0, 'copy_outputs': 0.0}
    def get_inputs(self):
      return self.session.get_inputs()
    def run(self, names, feeds):
      outputs = self.session.run(names, feeds)
      if damage in ('output', 'operand') or (damage == 'tap' and self.traced):
        outputs[names.index('boundary')] += 1
      if damage == 'operand' and self.traced:
        outputs[names.index('pixels')] += 1
      return outputs
  monkeypatch.setattr(split, 'GpuSession', EmulatedSession)
  (tmp_path / 'build_left_no_fp16-result.json').write_bytes((tmp_path / 'build_left-result.json').read_bytes())
  off = trace.replay_trace(tmp_path, baseline=True, build_role='build_left_no_fp16', compare_control=False)
  assert off['boundary_errors'] and 'fp16_on_vs_off' not in off and not (tmp_path / 'plain-gpu.npz').exists()
  trace.replay_trace(tmp_path, baseline=True)
  pair = trace.replay_trace(tmp_path, baseline=True, build_role='build_left_no_fp16')
  assert all(m['max_abs_error'] == 0.0 for m in pair['fp16_on_vs_off'].values())
  assert pair['first_frame_left_ms']['total'] > 0
  report = trace.replay_trace(tmp_path, baseline=False)
  assert len(closed) == 4 and source.read_bytes() == before
  assert report['boundary_anchor_exact'] == (damage != 'tap')
  assert report['cpu_patch_within_tolerance']
  point = report['earliest_sampled_mismatch']
  assert (point and point['tensor']) == {'none': None, 'tap': None, 'operand': 'pixels', 'output': 'boundary'}[damage]
  assert report['producers']['boundary']['finding'] == expected
  assert report['producers']['boundary']['divergent_operands'] == (['pixels'] if damage == 'operand' else [])
  assert not report['gpu_parity_verified']
  diagnosis = classify_trial({**report, 'trace_targets': ['boundary']})
  assert diagnosis['diagnosis_code'] == 'offline_gpu_left_trace_only' and not diagnosis['synthetic_gpu_verified']


def test_trace_checks_metadata_bounds_and_whole_cpu_anchor(tmp_path):
  model = left_model()
  with pytest.raises(ValueError, match='Missing left-side'):
    trace.instrument(model, ['invented'])
  model.graph.value_info[0].type.tensor_type.shape.dim[1].dim_value = 1 << 24
  with pytest.raises(ValueError, match='memory bound'):
    trace.instrument(model, ['boundary'])
  onnx.save(left_model(), tmp_path / 'left.onnx')
  save_arrays(tmp_path / 'first-boundary.npz', {'boundary': np.zeros((1, 4), dtype=np.float32)})
  with pytest.raises(ValueError, match='verified first-frame boundary'):
    trace.trace_cpu(tmp_path, ['boundary'], patched=False)


@pytest.mark.parametrize('gpu,targets', [(False, []), (True, ['a', 'a']), (True, ['a', 'b', 'c'])])
def test_invalid_trace_options_stop_before_device_access(gpu, targets):
  with pytest.raises(ValueError, match='trace requires'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=gpu, partition_cut=360, trace_targets=targets)


@pytest.mark.parametrize('carrot_profile,targets', [(True, trace.DEFAULT_TARGETS), (False, trace.DEFAULT_TARGETS),
                                                   (True, ('encoder-upstream',))])
def test_trace_runs_one_reference_and_serial_left_builds_with_existing_cpu_receipt(tmp_path, monkeypatch, carrot_profile, targets):
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []
  def isolated(target, args, role, *a, **kw):
    calls.append(role)
    result = {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test'}
    if role.startswith('build_') or role in ('trace_original', 'trace_patched'):
      assert (args[-1] is True) == carrot_profile
    if role.startswith('build_') and targets == ('encoder-upstream',):
      assert args[3:] == (True, False, True)  # Carrot FP16, paced SD write
    if role == 'reference':
      assert args[-1] == targets
      result['frames'] = 1
    elif role == 'probe':
      result['plan'] = receipt['boundary_transport']
    elif role == 'build_left':
      (tmp_path / 'left.plan').write_bytes(b'trial')
    elif role == 'gpu_plain':
      result['boundary_errors'] = {}
      result['first_frame_left_ms'] = {'total': 1}
    elif role == 'build_left_trace':
      assert not (tmp_path / 'left.plan').exists()
      assert kw['timeout_s'] == 900
    elif role == 'gpu_trace':
      result['state'] = 'gpu_left_trace_complete'
      result['first_frame_left_ms'] = {'total': 2}
    return result
  monkeypatch.setattr(split, 'isolated_phase', isolated)
  result = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, targets, carrot_profile=carrot_profile)
  assert calls == ['reference', 'probe', 'trace_original', 'trace_patched', 'build_left', 'gpu_plain', 'build_left_trace', 'gpu_trace']
  assert result['state'] == 'gpu_left_trace_complete'


def test_encoder_stage_preset_resolves_names_of_actual_producer_ports():
  # ORT can rename internal FP32 outputs. Identify them by the original node and port.
  graph = h.make_graph([
    h.make_node('Conv', ['image', 'weight'], ['stem'], name='node_conv2d'),
    h.make_node('LayerNormalization', ['stem', 'scale'], ['norm'], name='node_layer_norm'),
    h.make_node('Add', ['norm', 'stem'], ['residual6'], name='node_add_6'),
    h.make_node('Add', ['residual6', 'norm'], ['residual16'], name='node_add_16'),
  ], 'stage_ports', [h.make_tensor_value_info('image', T.FLOAT, [1, 1, 2, 2])],
     [h.make_tensor_value_info('residual16', T.FLOAT, [1, 1, 2, 2])],
     initializer=[h.make_tensor('weight', T.FLOAT, [1, 1, 1, 1], [1.]), h.make_tensor('scale', T.FLOAT, [2], [1., 1.])],
     value_info=[h.make_tensor_value_info(n, T.FLOAT, [1, 1, 2, 2]) for n in ('stem', 'norm', 'residual6')])
  model = h.make_model(graph)
  meta, names = trace.instrument(model, ['encoder-stages'])
  assert list(meta) == names == ['stem', 'norm', 'residual6', 'residual16']
  assert len(model.graph.output) == 4
  model.graph.node[0].name = 'other'
  with pytest.raises(ValueError, match='identify N16 encoder checkpoint'):
    trace.instrument(model, ['encoder-stages'])


def test_conv_precision_evidence_records_dtype_weight_hash_and_does_not_mutate_model():
  graph = h.make_graph([
    h.make_node('Conv', ['image', 'weight', 'bias'], ['stem'], name='node_conv2d',
                pads=[1, 1, 1, 1], strides=[2, 2]),
  ], 'conv_evidence', [h.make_tensor_value_info('image', T.FLOAT16, [1, 3, 8, 8])],
     [h.make_tensor_value_info('stem', T.FLOAT16, [1, 4, 4, 4])],
     initializer=[
       h.make_tensor('weight', T.FLOAT16, [4, 3, 3, 3], [0.125] * 108),
       h.make_tensor('bias', T.FLOAT16, [4], [0.0] * 4),
     ])
  model = h.make_model(graph)
  before = model.SerializeToString()
  evidence = trace.conv_precision_evidence(model)
  assert evidence['input']['dtype'] == 'FLOAT16'
  assert evidence['weight']['dtype'] == 'FLOAT16'
  assert evidence['weight']['shape'] == [4, 3, 3, 3]
  assert len(evidence['weight']['sha256']) == 64
  assert evidence['bias']['present'] is True
  assert evidence['attributes'] == {'pads': [1, 1, 1, 1], 'strides': [2, 2]}
  assert evidence['precision_root_cause_confirmed'] is False
  assert model.SerializeToString() == before


def test_conv_precision_evidence_fails_closed_on_missing_or_ambiguous_conv():
  model = left_model()
  with pytest.raises(ValueError, match='uniquely identify'):
    trace.conv_precision_evidence(model)
  graph = h.make_graph([
    h.make_node('Conv', ['x', 'w'], ['a'], name='node_conv2d'),
    h.make_node('Conv', ['x', 'w'], ['b'], name='node_conv2d'),
  ], 'ambiguous', [h.make_tensor_value_info('x', T.FLOAT, [1, 1, 2, 2])],
     [h.make_tensor_value_info('a', T.FLOAT, [1, 1, 2, 2]),
      h.make_tensor_value_info('b', T.FLOAT, [1, 1, 2, 2])],
     initializer=[h.make_tensor('w', T.FLOAT, [1, 1, 1, 1], [1.])])
  with pytest.raises(ValueError, match='uniquely identify'):
    trace.conv_precision_evidence(h.make_model(graph))


def test_add_fp32_conv_reference_is_sidecar_only_and_preserves_original_model():
  graph = h.make_graph([
    h.make_node('Conv', ['image', 'weight', 'bias'], ['stem'], name='node_conv2d',
                pads=[1, 1, 1, 1], strides=[2, 2]),
  ], 'conv_fp32_reference', [h.make_tensor_value_info('image', T.FLOAT16, [1, 3, 8, 8])],
     [h.make_tensor_value_info('stem', T.FLOAT16, [1, 4, 4, 4])],
     initializer=[
       h.make_tensor('weight', T.FLOAT16, [4, 3, 3, 3], [0.125] * 108),
       h.make_tensor('bias', T.FLOAT16, [4], [0.0] * 4),
     ])
  model = h.make_model(graph)
  original_node = model.graph.node[0].SerializeToString()
  original_initializers = [value.SerializeToString() for value in model.graph.initializer]
  result = trace.add_fp32_conv_reference(model)
  assert result['output_name'] == 'nexo_n16_conv2d_fp32_reference'
  assert result['original_output_name'] == 'stem'
  assert result['weights_modified'] is False
  assert result['original_conv_modified'] is False
  assert model.graph.node[0].SerializeToString() == original_node
  assert [value.SerializeToString() for value in model.graph.initializer[:2]] == original_initializers
  assert len(model.graph.initializer) == 4
  constants = {value.name: value for value in model.graph.initializer}
  for suffix, name in (('_weight', 'weight'), ('_bias', 'bias')):
    copy = constants[result['output_name'] + suffix]
    assert copy.data_type == T.FLOAT
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(copy),
                                  onnx.numpy_helper.to_array(constants[name]).astype(np.float32))
  output = next(value for value in model.graph.output if value.name == result['output_name'])
  assert output.type.tensor_type.elem_type == T.FLOAT
  added = [node for node in model.graph.node if node.name.startswith('nexo_n16_conv2d_fp32_reference')]
  assert [node.op_type for node in added] == ['Cast', 'Conv']
  assert all(name in constants for name in added[-1].input[1:])
  assert list(next(a for a in added[-1].attribute if a.name == 'kernel_shape').ints) == [3, 3]
  assert result['reference_constants'] == 'static_exact_fp32_copies'
  onnx.checker.check_model(model)


def test_add_fp32_conv_reference_fails_closed_on_non_fp16_conv():
  graph = h.make_graph([
    h.make_node('Conv', ['image', 'weight'], ['stem'], name='node_conv2d'),
  ], 'conv_wrong_type', [h.make_tensor_value_info('image', T.FLOAT, [1, 1, 4, 4])],
     [h.make_tensor_value_info('stem', T.FLOAT, [1, 1, 4, 4])],
     initializer=[h.make_tensor('weight', T.FLOAT, [1, 1, 1, 1], [1.])])
  with pytest.raises(ValueError, match='not the expected FP16'):
    trace.add_fp32_conv_reference(h.make_model(graph))


def test_fp32_reference_rejects_missing_bias_and_channel_mismatch():
  graph = h.make_graph([
    h.make_node('Conv', ['image', 'weight', 'missing'], ['stem'], name='node_conv2d'),
  ], 'missing_bias', [h.make_tensor_value_info('image', T.FLOAT16, [1, 3, 8, 8])],
     [h.make_tensor_value_info('stem', T.FLOAT16, [1, 4, 6, 6])],
     initializer=[h.make_tensor('weight', T.FLOAT16, [4, 2, 3, 3], [0.125] * 72)])
  model = h.make_model(graph)
  with pytest.raises(ValueError, match='metadata is incomplete'):
    trace.add_fp32_conv_reference(model)
  del model.graph.node[0].input[2]
  with pytest.raises(ValueError, match='channel/group mismatch'):
    trace.add_fp32_conv_reference(model)
  assert len(model.graph.initializer) == 1 and len(model.graph.node) == 1


def external_conv_model(stage):
  """Match the compact ORT graph: external FP16 weights beside left.onnx."""
  def value(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)
  shape = [1, 2, 4, 4]
  weight = (np.arange(24, dtype=np.float16).reshape(3, 2, 2, 2) - 12) / 16
  bias = np.array([-0.25, 0.125, 0.5], dtype=np.float16)
  graph = h.make_graph([
    h.make_node('Identity', ['state_img_q'], ['next_state_img_q']),
    h.make_node('Cast', ['new_img'], ['div'], to=T.FLOAT16),
    h.make_node('Conv', ['div', 'weight', 'bias'], ['stem'], name='node_conv2d', strides=[2, 2]),
  ], 'external_conv',
     [value('new_img', T.UINT8, shape), value('state_img_q', T.UINT8, shape)],
     [value('stem', T.FLOAT16, [1, 3, 2, 2]), value('next_state_img_q', T.UINT8, shape)],
     initializer=[onnx.numpy_helper.from_array(weight, name='weight'),
                  onnx.numpy_helper.from_array(bias, name='bias')],
     value_info=[value('div', T.FLOAT16, shape)])
  model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])
  onnx.save_model(model, stage / 'left.onnx', save_as_external_data=True,
                  all_tensors_to_one_file=True, location='weights.bin', size_threshold=0)
  return weight, bias


def test_external_conv_reference_reads_only_exact_weights_without_mutation(tmp_path, monkeypatch):
  stage = tmp_path / 'stage'
  stage.mkdir()
  weight, bias = external_conv_model(stage)
  monkeypatch.chdir(tmp_path)  # deliberately not the ONNX directory
  path = stage / 'left.onnx'
  source = path.read_bytes()
  backing = (stage / 'weights.bin').read_bytes()
  model = onnx.load(path, load_external_data=False)
  original = [v.SerializeToString() for v in model.graph.initializer]
  assert all(v.data_location == T.EXTERNAL for v in model.graph.initializer)
  result = trace.add_fp32_conv_reference(model, external_dir=stage)
  constants = {v.name: v for v in model.graph.initializer}
  assert result['source_external_data'] is True
  for suffix, expected in (('_weight', weight), ('_bias', bias)):
    copy = constants[result['output_name'] + suffix]
    assert copy.data_location == T.DEFAULT and not copy.external_data
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(copy), expected.astype(np.float32))
  assert [v.SerializeToString() for v in model.graph.initializer[:2]] == original
  assert path.read_bytes() == source and (stage / 'weights.bin').read_bytes() == backing
  # Saving the instrumented graph must not absorb or rewrite external weights.
  saved = stage / 'sidecar.onnx'
  onnx.save_model(model, saved)
  assert (stage / 'weights.bin').read_bytes() == backing
  onnx.checker.check_model(str(saved))


@pytest.mark.parametrize('damage', ['location', 'offset', 'length', 'missing', 'symlink', 'truncated'])
def test_external_conv_reference_fails_closed_on_invalid_backing_data(tmp_path, damage):
  external_conv_model(tmp_path)
  model = onnx.load(tmp_path / 'left.onnx', load_external_data=False)
  tensor = model.graph.initializer[0]
  fields = {v.key: v for v in tensor.external_data}
  backing = tmp_path / 'weights.bin'
  if damage in ('location', 'offset', 'length'):
    fields[damage].value = {'location': '../weights.bin', 'offset': '999999999', 'length': '1'}[damage]
  elif damage == 'missing':
    backing.unlink()
  elif damage == 'symlink':
    backing.rename(tmp_path / 'other.bin')
    backing.symlink_to(tmp_path / 'other.bin')
  else:
    backing.write_bytes(b'')
  before = model.SerializeToString()
  with pytest.raises((ValueError, OSError)):
    trace.add_fp32_conv_reference(model, external_dir=tmp_path)
  assert model.SerializeToString() == before


def test_trace_cpu_external_conv_reference_end_to_end(tmp_path, monkeypatch):
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import synthetic_feeds, load_arrays
  stage = tmp_path / 'stage'
  stage.mkdir()
  external_conv_model(stage)
  monkeypatch.chdir(tmp_path)
  source = stage / 'left.onnx'
  before = source.read_bytes()
  weights_before = (stage / 'weights.bin').read_bytes()
  session = cpu_session(source)
  expected = session.run(['stem'], synthetic_feeds(session.get_inputs(), 0))[0]
  del session
  save_arrays(stage / 'first-boundary.npz', {'stem': expected})
  trace.trace_cpu(stage, ['stem'], patched=False)
  meta = trace.trace_cpu(stage, ['stem'], patched=True)
  fp32 = meta['fp32_conv_reference']
  assert fp32['source_external_data'] is True
  values = load_arrays(stage / 'trace-patched.npz')
  assert values[fp32['output_name']].dtype == np.float32
  assert meta['boundary_errors'] == {'stem': 0}
  assert source.read_bytes() == before and (stage / 'weights.bin').read_bytes() == weights_before


def test_independent_conv_matches_explicit_double_precision_sum():
  from openpilot.tools.jetson.nexo_n16_conv_isolated import independent_conv
  x = np.arange(32, dtype=np.float16).reshape(1, 2, 4, 4) / 8
  w = (np.arange(24, dtype=np.float16).reshape(3, 2, 2, 2) - 12) / 16
  b = np.array([-.25, .125, .5], dtype=np.float16)
  expected = np.empty((1, 3, 2, 2), dtype=np.float64)
  for o in range(3):
    for y in range(2):
      for z in range(2):
        expected[0, o, y, z] = sum(
          float(x[0, i, y*2+dy, z*2+dx]) * float(w[o, i, dy, dx])
          for i in range(2) for dy in range(2) for dx in range(2)) + float(b[o])
  np.testing.assert_array_equal(independent_conv(x, w, b), expected)
  with pytest.raises(ValueError, match='nonoverlapping'):
    independent_conv(x[:, :, :3, :], w, b)


@pytest.mark.parametrize('widened,mixed', [(False, False), (True, False), (False, True), (True, True)])
def test_isolated_conv_real_external_data_and_separate_engines(tmp_path, monkeypatch, widened, mixed):
  from openpilot.tools.jetson import nexo_n16_conv_isolated as isolated
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import synthetic_feeds, load_arrays
  stage = tmp_path / 'stage'
  stage.mkdir()
  external_conv_model(stage)
  monkeypatch.chdir(tmp_path)
  source = stage / 'left.onnx'
  if widened:
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    graph.node[1].attribute[0].i = T.FLOAT
    graph.node[1].output[0] = 'pixels'
    graph.initializer.append(onnx.numpy_helper.from_array(np.array([0.12345], np.float32), name='offset'))
    graph.node.insert(2, h.make_node('Add', ['pixels', 'offset'], ['div']))
    for i, name in enumerate(('weight', 'bias')):
      graph.node.insert(3+i, h.make_node('Cast', [name], [name+'32'], to=T.FLOAT))
      graph.value_info.append(h.make_tensor_value_info(name+'32', T.FLOAT, graph.initializer[i].dims))
      graph.node[-1].input[i+1] = name+'32'
    graph.value_info[0].type.tensor_type.elem_type = T.FLOAT
    graph.output[0].type.tensor_type.elem_type = T.FLOAT
    onnx.save(model, source)
  before = source.read_bytes(), (stage / 'weights.bin').read_bytes()
  session = cpu_session(source)
  expected = session.run(['stem'], synthetic_feeds(session.get_inputs(), 0))[0]
  del session
  save_arrays(stage / 'first-boundary.npz', {'stem': expected})
  preset = isolated.MIXED_PRESET if mixed else isolated.PRESET
  meta = trace.trace_cpu(stage, preset, patched=False)
  assert meta['names'] == (['div', 'weight32', 'bias32', 'stem'] if widened else ['div', 'stem'])
  assert meta['fp32_conv_reference'] is None
  result = isolated.prepare_isolated_conv(stage, mixed=mixed)
  assert len(result['cases']) == 2
  assert result['production_activation_allowed'] is False
  arrays = load_arrays(stage / 'conv-isolated-inputs.npz')
  for index, row in enumerate(result['cases']):
    oracle = arrays[f'oracle{index}']
    assert row['fp16_rounding_only_vs_fp64_oracle']['max_abs_error'] == np.max(np.abs(oracle - oracle.astype(np.float16)))
    assert row['fp16_cpu_channel_error_vs_fp64']['total_outside_tolerance'] == row['conv16_cpu_vs_oracle']['outside_tolerance']
    assert row['fp16_cpu_channel_error_vs_rounded_fp64']['total_outside_tolerance'] == row['conv16_cpu_vs_rounded_oracle']['outside_tolerance']
    assert len(arrays) <= 64 and all(np.isfinite(v).all() for v in arrays.values())
    assert row['bias_rounding_reference']['state'] == 'measured'
    assert arrays[f'conv16_bias_rounding_reference{index}'].shape == oracle.shape
  assert arrays['oracle0'].dtype == np.float64
  if widened:
    assert result['cases'][0]['input_fp16_rounding']['max_abs_error'] > 0
    assert not np.array_equal(arrays['oracle32_0'], arrays['oracle0'])
    assert result['original_graph_cpu_vs_isolated_fp32_cpu']['passed']
  np.testing.assert_array_equal(arrays['original_graph_cpu0'], expected)
  assert len(result['fp16_weight_payload_sha256']) == len(result['fp16_bias_payload_sha256']) == 64
  assert not np.array_equal(arrays['input0'], arrays['input1'])
  for side, dtype in (('conv16', T.FLOAT16), ('conv32', T.FLOAT)):
    model = onnx.load(stage / (side + '.onnx'))
    assert len(model.graph.node) == 1 and model.graph.node[0].op_type == 'Conv'
    assert model.graph.input[0].type.tensor_type.elem_type == dtype
    assert all(v.data_type == dtype and not v.external_data for v in model.graph.initializer)
    onnx.checker.check_model(model)
    plan = stage / (side + '.plan')
    plan.write_bytes(side.encode())
    (stage / ('build_' + side + '-result.json')).write_text(
      json.dumps({'bytes': plan.stat().st_size, 'sha256': split.digest(plan),
                  'profiling_verbosity': 'DETAILED',
                  'parsed_onnx_sha256': split.digest(stage / (side + '.onnx'))}))
  if mixed:
    model = onnx.load(stage / 'convmixed.onnx')
    assert [n.op_type for n in model.graph.node] == ['Conv', 'Cast']
    assert model.graph.output[0].type.tensor_type.elem_type == T.FLOAT16
    assert model.graph.input[0].type.tensor_type.elem_type == T.FLOAT
    assert all(v.data_type == T.FLOAT for v in model.graph.initializer)
    plan = stage / 'convmixed.plan'
    plan.write_bytes(b'mixed')
    (stage / 'build_convmixed-result.json').write_text(json.dumps({'bytes': 5, 'sha256': split.digest(plan)}))
  closed = []
  raw = json.dumps({'Layers': [{'Name': 'isolated_first_conv',
    'Outputs': [{'Name': 'conv_output', 'Format/Datatype': 'Half'}],
    'TacticName': 'synthetic_tactic'}]})
  inspector = SimpleNamespace(get_engine_information=lambda _: raw)
  monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(LayerInformationFormat=SimpleNamespace(JSON=0)))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt.engine',
                      SimpleNamespace(TrtEngine=lambda p: SimpleNamespace(close=lambda: closed.append(p),
                        engine=SimpleNamespace(create_engine_inspector=lambda: inspector))))
  damage = False
  class EmulatedSession:
    def __init__(self, engine, path):
      self.session = cpu_session(path)
    def run(self, names, feeds):
      out = self.session.run(names, feeds)
      if damage:
        out[0].flat[0] += 1
      return out
  monkeypatch.setattr(split, 'GpuSession', EmulatedSession)
  for side, role in isolated.REPLAYS[preset]:
    gpu = isolated.replay_isolated_conv(stage, side, save_control=role == 'gpu_control32')
    if side in isolated.SIDES:
      audit = gpu['engine_inspector']
      assert audit['status'] == 'captured' and not audit['actual_kernel_precision_measured']
      assert audit['plan_sha256'] == split.digest(stage / (side + '.plan'))
      assert audit['checkpoints']['isolated_first_conv']['matches'][0]['tactic_name'] == 'synthetic_tactic'
    if role == 'gpu_control32':
      (stage / 'gpu_control32-result.json').write_text(json.dumps(gpu))
    if side == 'convmixed':
      assert all(row['gpu_vs_rounded_fp32_gpu']['passed'] for row in gpu['cases'])
      assert all(row['gpu_vs_cpu']['passed'] for row in gpu['cases'])
      continue
    assert all(row['gpu_vs_cpu']['passed'] for row in gpu['cases'])
    if side == 'conv16':
      for row in gpu['cases']:
        assert row['fp16_gpu_channel_error_vs_cpu']['total_outside_tolerance'] == 0
        assert row['bias_rounding_reference']['state'] == 'measured'
        assert not row['bias_rounding_reference']['production_activation_allowed']
        assert row['fp16_gpu_channel_error_vs_fp64']['total_outside_tolerance'] == row['gpu_vs_fp64_oracle']['outside_tolerance']
        assert set(row['fp16_accumulation_attribution']['gpu_vs_candidates']) == set(isolated.FP16_ACCUMULATION_CANDIDATES)
    assert ('gpu_rounded_fp16_vs_original_graph_cpu' in gpu['cases'][0]) == (not widened)
    assert ('gpu_vs_original_graph_cpu' in gpu['cases'][0]) == (side == ('conv32' if widened else 'conv16'))
    assert ('gpu_rounded_fp16_vs_isolated_cpu_fp16' in gpu['cases'][0]) == (side == 'conv16' or not widened)
    assert 'gpu_rounded_fp16_vs_isolated_cpu_fp16' in gpu['cases'][1]
    if side == 'conv32' and widened:
      assert gpu['cases'][0]['gpu_vs_fp64_oracle']['passed']
    assert 'gpu_rounded_fp16_vs_original_graph_cpu' not in gpu['cases'][1]
    assert gpu['production_activation_allowed'] is False
  assert len(closed) == 2
  build_receipt = stage / 'build_conv16-result.json'
  original_receipt = build_receipt.read_text()
  build_receipt.write_text(json.dumps({**json.loads(original_receipt), 'parsed_onnx_sha256': '0' * 64}))
  with pytest.raises(ValueError, match='inspector graph identity'):
    isolated.replay_isolated_conv(stage, 'conv16')
  assert len(closed) == 2
  build_receipt.write_text(original_receipt)
  if mixed:
    damage = True
    mismatch = isolated.replay_isolated_conv(stage, 'convmixed')
    assert all(not row['gpu_vs_rounded_fp32_gpu']['passed'] for row in mismatch['cases'])
    assert not mismatch['production_activation_allowed']
    (stage / 'rounded-fp32-control.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='control identity'):
      isolated.replay_isolated_conv(stage, 'convmixed')
  assert (source.read_bytes(), (stage / 'weights.bin').read_bytes()) == before
  if widened:
    invalid = onnx.load(source, load_external_data=False)
    next(n for n in invalid.graph.node if 'weight32' in n.output).op_type = 'Identity'
    onnx.save(invalid, source)
    with pytest.raises(ValueError, match='constant origin'):
      isolated.prepare_isolated_conv(stage)


@pytest.mark.parametrize('preset,phases', [('conv-isolated', ['build_conv16', 'gpu_conv16', 'build_conv32', 'gpu_conv32']),
                                          ('conv-mixed', ['build_conv32', 'gpu_control32', 'build_convmixed', 'gpu_convmixed']),
                                          ('matmul-isolated', ['build_matmul32', 'gpu_matmul32', 'build_matmul16', 'gpu_matmul16']),
                                          ('residual-isolated', ['build_residual32', 'gpu_residual32', 'build_residual16', 'gpu_residual16',
                                                                 'build_residualmixed', 'gpu_residualmixed']),
                                          ('layernorm-isolated', ['build_conv16', 'gpu_norm_handoff_native',
                                                                  'build_convmixed', 'gpu_norm_handoff', 'build_norm16', 'gpu_norm16',
                                                                  'build_norm32', 'gpu_norm32', 'build_normmixed', 'gpu_normmixed'])])
def test_isolated_conv_serial_work_does_not_build_whole_gpu_graph(tmp_path, monkeypatch, preset, phases):
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  kind = ('residual' if preset == 'residual-isolated' else 'matmul' if preset == 'matmul-isolated'
          else 'norm' if preset == 'layernorm-isolated' else 'conv')
  calls = []
  def fake(target, args, role, *a, **kw):
    calls.append(role)
    result = {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test'}
    if role == 'reference':
      result['frames'] = 1
    elif role == 'probe':
      result['plan'] = receipt['boundary_transport']
    elif role == 'trace_original':
      result[f'isolated_{kind}_cpu'] = {'cases': []}
    elif role.startswith('build_'):
      assert not list(tmp_path.glob('*.plan'))
      (tmp_path / (role.removeprefix('build_') + '.plan')).write_bytes(b'trial')
    return result
  monkeypatch.setattr(split, 'isolated_phase', fake)
  report = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, (preset,))
  assert calls == ['reference', 'probe', 'trace_original', *phases]
  assert not list(tmp_path.glob('*.plan'))
  assert report['phase'] == f'offline_gpu_isolated_{kind}_complete'
  assert not report['gpu_inference_verified'] and not report['gpu_parity_verified'] and not report['production_activation_allowed']
  assert classify_trial({**report, 'trace_targets': [preset]})['diagnosis_code'] == f'offline_gpu_isolated_{kind}_only'


def test_isolated_preset_cannot_mix_with_other_trace_targets():
  with pytest.raises(ValueError, match='trace requires'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=['conv-isolated', 'conv2d'])


def test_first_frame_reference_detects_rounding_and_operator_error():
  add, mul = trace.DEFAULT_TARGETS
  nodes = {add: {'op': 'Add', 'operands': ['a', 'b']}, mul: {'op': 'MatMul', 'operands': ['x', 'w']}}
  x = np.arange(3*4*5, dtype=np.float32).reshape(3, 4, 5)
  w = np.arange(5*8, dtype=np.float32).reshape(5, 8)
  a = np.array([2**24], np.float32)
  b = np.ones(1, np.float32)
  tensors = {'x': x, 'w': w, 'a': a, 'b': b, add: a+b, mul: x@w}
  tensors[mul][0, 0, 0] += 1
  results = trace.boundary_reference_samples(nodes, tensors)
  assert results[add]['observed_vs_fp32']['passed']
  assert results[add]['fp32_vs_fp64']['max_abs_error'] == 1
  assert results[mul]['sampled_elements'] == 64 and results[mul]['output_elements'] == 96
  assert results[mul]['observed_vs_fp64']['max_abs_error'] == 1
  assert results[mul]['fp32_vs_fp64']['passed']
  with pytest.raises(ValueError, match='contract'):
    trace.boundary_reference_samples(nodes, {**tensors, 'w': w.T})


@pytest.mark.parametrize('inlined', [True, False])
def test_upstream_encoder_uses_connected_activation_ports_only(inlined):
  nodes = []
  def add(name, op, inputs, output):
    nodes.append(h.make_node(op, inputs, [output], name=name))
    return output

  queue = add('node_cat_2', 'Concat', ['image', 'image'], 'cat')
  pixels = add('cast_in', 'Cast', [queue], 'pixels')
  stem = add('node_conv2d', 'Conv', [pixels, 'w'], 'stem')
  norm = add('node_layer_norm', 'LayerNormalization', [stem, 'w'], 'norm')
  residual = norm
  for i in (6, 16, 25):
    residual = add(f'node_add_{i}', 'Add', [residual, stem], f'skip{i}')
  conv = add('node_conv2d_29', 'Conv', [residual, 'w'], 'conv')
  cast = add('cast29', 'Cast', [conv], 'half')
  norm29 = add('node_layer_norm_29', 'LayerNormalization', [cast, 'w'], 'norm29')
  linear = add('node_linear_52', 'Add', [norm29, 'w'], 'linear')
  gelu = add('', 'Mul' if inlined else 'Gelu', [linear, linear] if inlined else [linear],
             'InsertedPrecisionFreeCast_gelu_26' if inlined else 'gelu_26')
  act = add('after_gelu', 'Cast', [gelu], 'activation') if inlined else gelu
  product = add('node_MatMul_387', 'MatMul', [act, 'w'], 'projected')
  add('node_add_26', 'Add', [residual, product], 'end')
  add('unused', 'Cast', [conv], 'unused_output')
  def info(name):
    return h.make_tensor_value_info(name, T.FLOAT, [1, 4])
  graph = h.make_graph(nodes, 'encoder', [info('image')], [info('end')],
                       initializer=[h.make_tensor('w', T.FLOAT, [1], [1.])],
                       value_info=[info(n.output[0]) for n in nodes if n.output[0] != 'end'])
  model = h.make_model(graph)
  before = [n.SerializeToString() for n in graph.node]
  _, names = trace.instrument(model, ['encoder-upstream'])
  assert set(names) == {queue, pixels, stem, norm, 'skip6', 'skip16', residual, conv, cast, norm29, linear, gelu, act}
  assert [n.SerializeToString() for n in model.graph.node] == before
  assert model.graph.initializer == graph.initializer
  next(n for n in graph.node if n.name == 'node_add_26').input[1] = stem
  with pytest.raises(ValueError, match='disconnected'):
    trace.encoder_checkpoints(graph, True)


def test_paired_boundary_reference_separates_operand_and_local_residuals():
  add, mul = trace.DEFAULT_TARGETS
  nodes = {add: {'op': 'Add', 'operands': ['a', 'b']},
           mul: {'op': 'MatMul', 'operands': ['x', 'w']}}
  a = np.array([2., 5.], dtype=np.float32)
  b = np.array([3., 6.], dtype=np.float32)
  x = np.array([[2., 3.]], dtype=np.float32)
  w = np.array([[4.], [5.]], dtype=np.float32)
  ga = a + 1
  gx = x + 2
  gw = w + 1
  cpu = {'a': a, 'b': b, 'x': x, 'w': w, add: a+b, mul: x@w}
  gpu = {'a': ga, 'b': b.copy(), 'x': gx, 'w': gw,
         add: ga+b+np.float32(0.25), mul: gx@gw}
  result = trace.paired_boundary_reference(nodes, cpu, gpu, boundary_anchor_exact=True,
                                           cpu_patch_within_tolerance=True)
  assert result['anchored_to_plain_gpu']
  assert not result['production_activation_allowed']
  assert not result['precision_root_cause_confirmed']
  ar = result['producers'][add]
  assert ar['operand_delta_first']['max_abs'] == 1.0
  assert ar['operand_delta_second']['max_abs'] == 0.0
  assert ar['gpu_local_residual_includes_rounding']['max_abs'] == 0.25
  assert ar['observed_delta']['max_abs'] == 1.25
  assert ar['decomposition_closure_max_abs'] == 0.0
  mr = result['producers'][mul]
  assert mr['operand_delta_first']['max_abs'] == 18.0
  assert mr['operand_delta_second']['max_abs'] == 5.0
  assert mr['operand_interaction']['max_abs'] == 4.0
  assert mr['combined_operand_delta']['max_abs'] == 27.0
  assert mr['local_residual_difference']['max_abs'] == 0.0
  assert mr['decomposition_closure_max_abs'] == 0.0


def test_paired_boundary_reference_exposes_cpu_rounding_without_blame():
  add = trace.DEFAULT_TARGETS[0]
  nodes = {add: {'op': 'Add', 'operands': ['a', 'b']}}
  a = np.array([2**24], np.float32)
  b = np.ones(1, np.float32)
  cpu = {'a': a, 'b': b, add: a+b}
  report = trace.paired_boundary_reference(nodes, cpu, cpu, boundary_anchor_exact=False,
                                           cpu_patch_within_tolerance=True)
  result = report['producers'][add]
  assert result['cpu_local_residual_includes_rounding']['max_abs'] == 1.0
  assert result['gpu_local_residual_includes_rounding']['max_abs'] == 1.0
  assert result['observed_delta']['max_abs'] == 0.0
  assert not report['anchored_to_plain_gpu']
  assert not report['precision_root_cause_confirmed']


@pytest.mark.parametrize('damage', ['shape', 'dtype', 'nonfinite'])
def test_paired_boundary_reference_rejects_invalid_observations(damage):
  add = trace.DEFAULT_TARGETS[0]
  nodes = {add: {'op': 'Add', 'operands': ['a', 'b']}}
  a = np.ones(2, np.float32)
  cpu = {'a': a, 'b': a, add: a+a}
  gpu = dict(cpu)
  gpu['a'] = {'shape': np.ones(3, np.float32), 'dtype': np.ones(2, np.float16),
              'nonfinite': np.array([np.nan, 1], np.float32)}[damage]
  with pytest.raises(ValueError):
    trace.paired_boundary_reference(nodes, cpu, gpu, boundary_anchor_exact=True,
                                    cpu_patch_within_tolerance=True)


def test_isolated_matmul_precision_and_independent_reference(tmp_path):
  from openpilot.tools.jetson import nexo_n16_matmul as mm
  x = np.array([[1.0002, -2.0003], [3.0, 4.0]], dtype=np.float32)
  w = np.array([[2.0002, 1.0], [1.0, -2.0]], dtype=np.float32)
  indices, ref = mm.sample_reference(x, w)
  np.testing.assert_array_equal(indices, np.arange(4))
  np.testing.assert_allclose(ref, (x.astype(np.float64) @ w.astype(np.float64)).ravel(), rtol=0, atol=1e-12)
  _, narrow = mm.sample_reference(x.astype(np.float16).astype(np.float32),
                                   w.astype(np.float16).astype(np.float32))
  assert np.max(np.abs(narrow - ref)) > 0
  for side in mm.SIDES:
    path = mm.write_graph(tmp_path, side, x, w)
    graph = onnx.load(path).graph
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(graph.initializer[0]), w)
    assert [node.op_type for node in graph.node] == (['MatMul'] if side == 'matmul32' else ['Cast', 'Cast', 'MatMul', 'Cast'])
    session = cpu_session(path)
    out = session.run(['y'], {'x': x})[0]
    local_ref = ref if side == 'matmul32' else narrow
    assert mm.sample_metrics(ref, local_ref, out, indices)['vs_execution_operand_fp64']['passed']
    assert out.dtype == np.float32
    with pytest.raises(FileExistsError):
      mm.write_graph(tmp_path, side, x, w)


@pytest.mark.parametrize('damage', ['shape', 'dtype', 'nonfinite', 'oversize'])
def test_isolated_matmul_reference_rejects_invalid_operands(damage):
  from openpilot.tools.jetson import nexo_n16_matmul as mm
  x = np.ones((1, 2), np.float32)
  w = np.ones((2, 2), np.float32)
  if damage == 'shape':
    w = np.ones((3, 2), np.float32)
  elif damage == 'dtype':
    x = x.astype(np.float16)
  elif damage == 'nonfinite':
    x[0, 0] = np.nan
  else:
    x = np.ones((1, 4097), np.float32)
    w = np.ones((4097, 1), np.float32)
  with pytest.raises(ValueError, match='contract'):
    mm.sample_reference(x, w)


def test_matmul_preset_rejects_mixed_targets_and_carrot_profile():
  with pytest.raises(ValueError, match='trace requires'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=['matmul-isolated', 'other'])
  with pytest.raises(ValueError, match='original graph'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=['matmul-isolated'], carrot_builder_profile=True)


def test_matmul_worst_coordinates_distinguish_literal_fp16_rounding():
  from openpilot.tools.jetson import nexo_n16_matmul as mm
  x = np.ones((1, 2), dtype=np.float32)
  w = np.ones((2, 128), dtype=np.float32)
  w[:, 97] = 31.009
  original = x @ w
  gpu = (x.astype(np.float16).astype(np.float32) @ w.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float32)
  result = mm.worst_reference(x, w, original, original, gpu, 'matmul16')
  assert result['indices'][0] == 97
  assert result['gpu_vs_explicit_rounded_reference']['passed']
  assert not result['cpu_vs_explicit_rounded_reference']['passed']
  assert not result['gpu_vs_original_operand_reference']['passed']
  assert not result['whole_model_verified']


def test_matmul_reference_refuses_invalid_coordinate_selection():
  from openpilot.tools.jetson import nexo_n16_matmul as mm
  x = np.ones((1, 2), np.float32)
  w = np.ones((2, 2), np.float32)
  for indices in (np.array([-1]), np.array([2]), np.array([0, 0]), np.array([], dtype=np.int64)):
    with pytest.raises(ValueError, match='coordinates'):
      mm.sample_reference(x, w, indices)


def test_residual_original_topology_and_precision_graphs(tmp_path):
  from openpilot.tools.jetson import nexo_n16_residual as residual
  a, m, y = residual.TARGETS
  graph = h.make_graph([h.make_node('Add', ['x', 'bias'], [a]),
                        h.make_node('Mul', [a, 'scale'], [m]),
                        h.make_node('Add', [m, a], [y])], 'fixture', [], [])
  ops, leaves = residual.residual_contract(graph)
  assert leaves == ('x', 'bias', 'scale')
  feeds = {'x': np.array([[16.007, -8.003]], np.float32),
           'bias': np.array([[0.002, 0.003]], np.float32),
           'scale': np.array([1.0001], np.float32)}
  ref = residual.evaluate(ops, feeds)
  original = residual.evaluate(ops, feeds, 'residual32')
  original = {name: value.astype(np.float32) for name, value in original.items()}
  np.testing.assert_allclose(ref[y], (feeds['x'].astype(np.float64) + feeds['bias']) * (1.0 + feeds['scale'].astype(np.float64)), rtol=0, atol=1e-12)
  mixed = residual.evaluate(ops, feeds, 'residualmixed')
  narrow = residual.evaluate(ops, feeds, 'residual16')
  assert np.max(np.abs(ref[y] - mixed[y])) > 0
  assert np.max(np.abs(mixed[y] - narrow[y])) > 0
  for side in residual.SIDES:
    path = residual.write_graph(tmp_path, ops, feeds, original, side)
    model = onnx.load(path)
    assert [node.op_type for node in model.graph.node if node.op_type != 'Cast'] == ['Add', 'Mul', 'Add']
    sess = cpu_session(path)
    outputs = sess.run(['output_0', 'output_1', 'output_2'],
                       {f'input_{i}': value for i, value in enumerate(feeds.values())})
    for value, target in zip(outputs, (a, m, y), strict=True):
      assert value.dtype == np.float32 and value.shape == original[target].shape
    if side == 'residual32':
      np.testing.assert_array_equal(outputs[-1], original[y])
    with pytest.raises(FileExistsError):
      residual.write_graph(tmp_path, ops, feeds, original, side)
  graph.node[-1].input[0] = 'x'
  with pytest.raises(ValueError, match='topology'):
    residual.residual_contract(graph)


def test_residual_reference_rejects_unbounded_broadcast_and_overflow():
  from openpilot.tools.jetson import nexo_n16_residual as residual
  with pytest.raises(ValueError, match='broadcast'):
    residual.evaluate((('out', 'Add', ('a', 'b')),),
                      {'a': np.ones((512, 1), np.float32), 'b': np.ones((1, 512), np.float32)})
  with pytest.raises(ValueError, match='overflow'):
    residual.evaluate((('out', 'Mul', ('a', 'b')),),
                      {'a': np.array([300.0], np.float32), 'b': np.array([300.0], np.float32)}, 'residual16')


def test_residual_preset_rejects_mixed_targets_and_carrot_profile():
  with pytest.raises(ValueError, match='trace requires'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=['residual-isolated', 'other'])
  with pytest.raises(ValueError, match='original graph'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=['residual-isolated'], carrot_builder_profile=True)


def test_prepare_residual_archives_original_operands_and_three_oracles(tmp_path):
  from openpilot.tools.jetson import nexo_n16_residual as residual
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_arrays
  a, m, y = residual.TARGETS
  shape = (1, 1024, 8, 16)
  x = np.full(shape, 1.0003, np.float32)
  bias = np.array([0.0002], np.float32)
  scale = np.array([1.001], np.float32)
  info = [h.make_tensor_value_info(n, T.FLOAT, list(shape)) for n in (a, m, y)]
  nodes = [h.make_node('Add', ['x', 'bias'], [a]), h.make_node('Mul', [a, 'scale'], [m]),
           h.make_node('Add', [m, a], [y])]
  graph = h.make_graph(nodes, 'fixture', [h.make_tensor_value_info('x', T.FLOAT, list(shape))], [info[-1]],
                       initializer=[onnx.numpy_helper.from_array(bias, name='bias'),
                                    onnx.numpy_helper.from_array(scale, name='scale')], value_info=info[:-1])
  model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])
  onnx.save_model(model, tmp_path / 'left.onnx')
  before = (tmp_path / 'left.onnx').read_bytes()
  # Include the observed x in the fixture archive; real block leaves are
  # intermediate tensors or immutable initializers, not new camera inputs.
  save_arrays(tmp_path / 'trace-original.npz', {'x': x, a: x+bias, m: (x+bias)*scale, y: (x+bias)*scale+(x+bias)})
  report = residual.prepare_residual(tmp_path)
  assert (tmp_path / 'left.onnx').read_bytes() == before
  assert set(report['cases']) == set(residual.SIDES)
  assert all(row['passed'] for row in report['original_vs_fp64'].values())
  assert not report['production_activation_allowed']
  arrays = load_arrays(tmp_path / 'residual-inputs.npz')
  np.testing.assert_array_equal(arrays['input_0'], x)
  np.testing.assert_array_equal(arrays['input_1'], bias)
  np.testing.assert_array_equal(arrays['input_2'], scale)
  np.testing.assert_array_equal(arrays['residual32_cpu_2'], arrays['original_2'])


def integrated_fixture():
  from openpilot.tools.jetson import nexo_n16_integrated_precision as policy
  a = policy.PINNED_OUTPUTS
  fp32 = ('image', 'weight', 'conv', 'mul26', 'add25', 'permute61', 'view32',
          'InsertedPrecisionFreeCast_gelu_28', 'InsertedPrecisionFreeCast_val_470', *a.values())
  fp16 = ('norm_input', 'scale', 'bias', 'norm')
  nodes = [
    h.make_node('Conv', ['image', 'weight'], ['conv'], name='node_conv2d'),
    h.make_node('LayerNormalization', ['norm_input', 'scale', 'bias'], ['norm'], name='node_layer_norm'),
    h.make_node('Add', ['mul26', 'add25'], [a['node_add_26']], name='node_add_26'),
    h.make_node('Mul', ['permute61', 'view32'], [a['node_mul_27']], name='node_mul_27'),
    h.make_node('Add', [a['node_add_26'], a['node_mul_27']], [a['node_add_27']], name='node_add_27'),
    h.make_node('MatMul', ['InsertedPrecisionFreeCast_gelu_28', 'InsertedPrecisionFreeCast_val_470'],
                [a['node_MatMul_407']], name='node_MatMul_407'),
  ]
  graph = h.make_graph(nodes, 'precision_contract_fixture', [], [],
                       value_info=[h.make_tensor_value_info(n, T.FLOAT, [1, 4]) for n in fp32]
                       + [h.make_tensor_value_info(n, T.FLOAT16, [1, 4]) for n in fp16])
  return graph


def test_integrated_precision_constraints_match_ports_and_keep_native_output_types():
  from openpilot.tools.jetson import nexo_n16_integrated_precision as policy
  graph = integrated_fixture()
  before = graph.SerializeToString()
  contract = policy.graph_contract(graph)
  assert len(contract) == 6 and contract[1]['output_dtype'] == 'float16'
  class FakeLayer:
    num_outputs = 1
    precision = None
    output_type = None
    def __init__(self, row):
      self.name, self.type = row['name'], row['op']
      self.operation = row['op']
      self.tensor = SimpleNamespace(name=row['output'], dtype=row['output_dtype'])
    def get_output(self, index):
      return self.tensor
    @property
    def precision_is_set(self):
      return self.precision is not None
    def set_output_type(self, index, dtype):
      self.output_type = dtype
    def output_type_is_set(self, index):
      return self.output_type is not None
    def get_output_type(self, index):
      return self.output_type
  class FakeElementwiseLayer(FakeLayer):
    @property
    def op(self):
      return self.operation
  layers = [FakeLayer(row) for row in contract]
  for layer in layers:
    if layer.type in ('Add', 'Mul'):
      layer.type = 'elementwise'
  network = SimpleNamespace(num_layers=len(layers), get_layer=layers.__getitem__)
  flags = set()
  config = SimpleNamespace(set_flag=flags.add, get_flag=lambda f: f in flags)
  trt = SimpleNamespace(float32='float32', float16='float16', IElementWiseLayer=FakeElementwiseLayer,
                        LayerType=SimpleNamespace(CONVOLUTION='Conv', NORMALIZATION='LayerNormalization',
                                                  ELEMENTWISE='elementwise', MATRIX_MULTIPLY='MatMul'),
                        ElementWiseOperation=SimpleNamespace(SUM='Add', PROD='Mul'),
                        BuilderFlag=SimpleNamespace(OBEY_PRECISION_CONSTRAINTS='obey'))
  assert not hasattr(layers[2], 'op')
  receipt = policy.constrain_network(network, config, trt, contract)
  assert all(isinstance(layers[i], FakeElementwiseLayer) for i in (2, 3, 4))
  assert flags == {'obey'}
  assert all(layer.precision == 'float32' for layer in layers)
  assert layers[1].output_type == 'float16'
  assert all(layer.output_type == 'float32' for i, layer in enumerate(layers) if i != 1)
  assert receipt['mandatory_constraints'] and not receipt['upstream_input_precision_verified']
  assert not receipt['actual_kernel_precision_measured'] and not receipt['production_activation_allowed']
  assert before == graph.SerializeToString()
  layers[2].operation = 'Mul'
  with pytest.raises(ValueError, match='elementwise operation changed'):
    policy.constrain_network(network, config, trt, contract)
  layers[2].operation = 'Add'
  layers[2].__class__ = FakeLayer
  del trt.IElementWiseLayer
  with pytest.raises(ValueError, match='Cannot inspect TensorRT elementwise operation'):
    policy.constrain_network(network, config, trt, contract)
  trt.IElementWiseLayer = FakeElementwiseLayer
  layers[-1].tensor.name = 'changed'
  with pytest.raises(ValueError, match='unique TensorRT'):
    policy.constrain_network(network, config, trt, contract)
  layers[-1].tensor.name = contract[-1]['output']
  for layer in layers:
    layer.precision = None
    layer.output_type = None
  tail = policy.graph_contract(graph, tail_only=True)
  assert [row['name'] for row in tail] == [name for name, _ in policy.SELECTED[2:]]
  with pytest.raises(ValueError, match='layer subset'):
    policy.constrain_network(network, config, trt, tail)
  result = policy.constrain_network(network, config, trt, tail, tail_only=True)
  assert result['scope'] == 'four_original_tail_layers_only'
  assert not result['stem_constraints_requested']
  assert all(layer.precision is None and layer.output_type is None for layer in layers[:2])
  assert all(layer.precision == 'float32' for layer in layers[2:])
  assert not result['production_activation_allowed']
  assert before == graph.SerializeToString()
  graph.node[-1].input[0] = 'conv'
  with pytest.raises(ValueError, match='MatMul operands'):
    policy.graph_contract(graph)


@pytest.mark.parametrize('mode', ['six', 'tail', 'inspect'])
def test_integrated_comparison_serial_same_graph_and_all_boundaries(tmp_path, monkeypatch, mode):
  tail_only = mode != 'six'
  inspect_layers = mode == 'inspect'
  from openpilot.tools.jetson import nexo_n16_integrated_precision as policy
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  preset = policy.INSPECT_PRESET if inspect_layers else policy.TAIL_PRESET if tail_only else policy.PRESET
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []
  def metric(value):
    return {'shape': [1], 'dtype': 'float32', 'elements': 1, 'max_abs_error': value,
            'outside_tolerance': int(value > .005), 'passed': value <= .005}
  def isolated(target, args, role, *a, **kw):
    calls.append(role)
    result = {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test'}
    if role == 'reference':
      assert args[-1] == preset
      result['frames'] = 1
    elif role == 'probe':
      result['plan'] = receipt['boundary_transport']
    elif role.startswith('build_'):
      if inspect_layers:
        assert args[3:] == (True, False, True, role == 'build_left_precision', True)
      else:
        assert args[3:] == ((True, False, True, True) if tail_only and role == 'build_left_precision' else (True, False, True))
      assert not (tmp_path / 'left.plan').exists()
      (tmp_path / 'left.plan').write_bytes(b'trial')
      result['parsed_onnx_sha256'] = 'same'
    elif role.startswith('gpu_'):
      result['boundary_errors'] = {e['tensor']: metric(.1 if role == 'gpu_plain' else 0.0)
                                   for e in receipt['boundary_transport']['boundary']}
      result['first_frame_left_ms'] = {'total': 1}
      if inspect_layers:
        assert args[3:] == (False, False, False, False, True)
        result['engine_inspector'] = {'status': 'captured', 'actual_kernel_precision_measured': False}
    return result
  monkeypatch.setattr(split, 'isolated_phase', isolated)
  result = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, preset, carrot_profile=True)
  if inspect_layers:
    assert set(result['engine_inspector']) == {'build_left', 'build_left_precision'}
    assert not any(x['actual_kernel_precision_measured'] for x in result['engine_inspector'].values())
  assert result['precision_subset'] == ('four_tail_layers' if tail_only else 'six_layers')
  assert calls == ['reference', 'probe', 'build_left', 'gpu_plain', 'build_left_precision', 'gpu_precision']
  assert result['integrated_comparison']['all_candidate_boundaries_passed']
  assert not result['gpu_parity_verified'] and not result['production_activation_allowed']
  assert not result['integrated_comparison']['full_model_verified']
  assert not (tmp_path / 'left.plan').exists()
  assert classify_trial(result)['diagnosis_code'] == 'offline_gpu_integrated_first_frame_only'
  with pytest.raises(ValueError, match='identical full boundary'):
    policy.summarize_comparison({'a': metric(0)}, {'b': metric(0)})
  regression = policy.summarize_comparison({'a': metric(0)}, {'a': metric(1)})
  assert regression['regressed_boundaries'] == ['a']


@pytest.mark.parametrize('preset', ['precision-integrated', 'precision-tail', 'precision-inspect'])
def test_integrated_precision_requires_carrot_profile_before_device_access(preset):
  with pytest.raises(ValueError, match='requires Carrot builder profile'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=[preset])
  with pytest.raises(ValueError, match='trace requires'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=[preset, 'other'], carrot_builder_profile=True)


def test_engine_inspector_distinguishes_exact_ports_and_fused_name_hints():
  from openpilot.tools.jetson import nexo_n16_engine_inspector as audit
  targets = [{'node': 'node_conv2d', 'op': 'Conv', 'outputs': ['stem']},
             {'node': 'node_conv2d_29', 'op': 'Conv', 'outputs': ['later']},
             {'node': 'node_add_27', 'op': 'Add', 'outputs': ['residual']}]
  raw = json.dumps({'Layers': [
    {'Name': 'node_conv2d_29 + another', 'LayerType': 'CaskConvolution',
     'Inputs': [{'Name': 'x', 'Format/Datatype': 'Half'}],
     'Outputs': [{'Name': 'later', 'Format/Datatype': 'Half'}], 'TacticName': 'example'},
    {'Name': 'node_conv2d + node_norm', 'Outputs': [{'Name': 'fused', 'Format/Datatype': 'Half'}]},
    {'Name': 'reformat', 'Outputs': [{'Name': 'stem', 'Format/Datatype': 'Float'}]},
  ]})
  receipt = audit.summarize(raw, targets)
  assert receipt['status'] == 'captured'
  assert not receipt['actual_kernel_precision_measured'] and not receipt['production_activation_allowed']
  stem = receipt['checkpoints']['node_conv2d']
  assert stem['match_count'] == 2
  assert stem['matches'][0]['match'] == 'exact_output_port'
  assert stem['matches'][0]['outputs'][0]['Format/Datatype'] == 'Float'
  assert stem['matches'][1]['match'] == 'name_hint'
  assert receipt['checkpoints']['node_conv2d_29']['match_count'] == 1
  assert receipt['checkpoints']['node_add_27']['unresolved']
  with pytest.raises(ValueError, match='names-only'):
    audit.summarize(json.dumps({'Layers': ['node_conv2d']}), targets)
  with pytest.raises(ValueError, match='bounded'):
    audit.summarize(' ' * (audit.MAX_JSON_BYTES + 1), targets)


def test_precision_origin_native_and_resolved_ports_and_unknown_metadata():
  from openpilot.tools.jetson import nexo_n16_precision_origin as origin
  def graph(dtype, with_metadata=True):
    inputs = [h.make_tensor_value_info('x', T.FLOAT16, [1, 4])]
    output = h.make_tensor_value_info('out', dtype, [1, 4])
    return h.make_graph([
      h.make_node('Cast', ['x'], ['cast'], name='promote', to=dtype),
      h.make_node('Add', ['cast', 'cast'], ['out'], name='node_add_26'),
    ], 'audit', inputs, [output],
      value_info=[h.make_tensor_value_info('cast', dtype, [1, 4])] if with_metadata else [])
  native = origin.graph_evidence(graph(T.FLOAT16))
  resolved = origin.graph_evidence(graph(T.FLOAT))
  evidence = origin.compare_graphs(native, resolved)
  port = evidence['node_add_26']['outputs'][0]
  assert port['declared_half_to_float'] and port['status'] == 'changed'
  assert resolved['node_add_26']['inputs'][0]['cast_source_dtype'] == 'FLOAT16'
  assert resolved['node_add_26']['inputs'][0]['cast_to'] == 'FLOAT'
  assert evidence['node_conv2d']['status'] == 'unresolved'
  assert origin.graph_evidence(graph(T.FLOAT, False))['node_add_26']['inputs'][0]['dtype'] == 'UNKNOWN'


def test_precision_origin_rounding_only():
  from openpilot.tools.jetson import nexo_n16_precision_origin as origin
  values = {str(i): np.zeros(1, np.float16) for i in range(7)}
  a, b = origin.BOUNDARY_TARGETS
  values[a] = np.full((1, 1024, 8, 16), 32.015625, np.float32)
  values[b] = np.full((1, 8, 16, 1024), 1.0, np.float32)
  result = origin.output_rounding(values)
  assert result[a]['max_abs_error'] == .015625
  assert result[a]['outside_tolerance'] == 131072
  assert result[b]['passed']
  values[a].fill(100000.)
  assert origin.output_rounding(values)[a]['status'] == 'half_overflow'
  del values['0']
  with pytest.raises(ValueError, match='nine verified'):
    origin.output_rounding(values)


def test_precision_origin_serial_cpu_only_no_engine(tmp_path, monkeypatch):
  from openpilot.tools.jetson import nexo_n16_precision_origin as origin
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  receipt['boundary_transport']['first_frame_input_sha256'] = 'a' * 64
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []
  def isolated(target, args, role, *a, **kw):
    calls.append(role)
    assert role in ('reference', 'probe', 'origin')
    if role == 'origin':
      assert target is origin.origin_worker
      assert args == (tmp_path, tmp_path)
    return {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test',
            'frames': 1, 'plan': receipt['boundary_transport'],
            'native_fp16_execution_verified': False}
  monkeypatch.setattr(split, 'isolated_phase', isolated)
  result = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None,
                             origin.PRESET, carrot_profile=True)
  assert calls == ['reference', 'probe', 'origin']
  assert result['state'] == 'cpu_precision_origin_complete'
  assert result['first_frame_input_sha256'] == 'a' * 64
  assert not result['engine_build_attempted'] and not result['gpu_inference_verified']
  assert not result['production_activation_allowed'] and not result['gpu_parity_verified']
  assert classify_trial(result)['diagnosis_code'] == 'cpu_precision_origin_only'
  with pytest.raises(ValueError, match='requires Carrot builder profile'):
    trial(lambda: pytest.fail('device access'), partition_gpu_parity=True, partition_cut=360,
          trace_targets=list(origin.PRESET))

def test_cpu_bias_ablation_never_launches_gpu_worker(tmp_path, monkeypatch):
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  frame_digest = 'a' * 64
  receipt['boundary_transport']['first_frame_input_sha256'] = frame_digest
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []
  def fake(target, args, role, *a, **kw):
    calls.append(role)
    result = {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test'}
    if role == 'reference':
      result['frames'] = 1
    elif role == 'probe':
      result['plan'] = receipt['boundary_transport']
    elif role == 'trace_original':
      result['cpu_bias_ablation'] = {'trace_anchor_exact': True}
    else:
      pytest.fail('Unexpected GPU or other worker: ' + role)
    return result
  monkeypatch.setattr(split, 'isolated_phase', fake)
  report = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, ('conv-cpu-bias',))
  assert calls == ['reference', 'probe', 'trace_original']
  assert report['phase'] == 'offline_cpu_bias_ablation_complete'
  assert report['first_frame_input_sha256'] == frame_digest
  assert not report['engine_build_attempted'] and not report['gpu_inference_verified']
  assert not report['gpu_parity_verified'] and not report['production_activation_allowed']
  assert classify_trial(report)['diagnosis_code'] == 'cpu_bias_ablation_only'
