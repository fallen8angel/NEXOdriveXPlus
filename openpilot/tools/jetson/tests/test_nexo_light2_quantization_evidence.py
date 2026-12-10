import pytest

from openpilot.tools.jetson import nexo_light2_quantization_evidence as q


def receipt(precision):
  return {
    'scope': 'disconnected_lab_aggregate', 'precision': precision,
    'production_activation_allowed': False,
    **{k: 'a' * 64 for k in q.IDENTITY},
    'source_sha256': q.MODEL_SHA,
    'candidate_sha256': ('b' if precision == 'fp16' else 'c') * 64,
    'dataset_kind': 'synthetic', 'frames': 140,
    'deadline_misses': 1, 'compared_elements': 1000, 'outside_tolerance': 2,
    'max_abs_error': 0.02, 'engine_bytes': 1000, 'build_peak_rss_bytes': 5000,
    'minimum_available_bytes': 2000, 'inference_p95_ms': 40,
    'inference_p99_ms': 45, 'inference_max_ms': 55,
  }


def test_compare_reports_deltas_not_approval():
  a, b = receipt('fp16'), receipt('mixed_fp16_int8')
  b['engine_bytes'] = 500
  b['outside_tolerance'] = 7
  result = q.compare(a, b)
  assert result['candidate_minus_baseline']['engine_bytes'] == -500
  assert result['candidate_minus_baseline']['outside_tolerance'] == 5
  assert result['numerical_equivalence_verified'] is False
  assert result['production_activation_allowed'] is False


@pytest.mark.parametrize('key,value', [
  ('input_sequence_sha256', 'd' * 64), ('environment_sha256', 'd' * 64),
  ('reference_sha256', 'd' * 64), ('protocol_sha256', 'd' * 64),
  ('frames', 141), ('dataset_kind', 'held_out_recorded'),
  ('production_activation_allowed', True), ('inference_p95_ms', float('nan')),
  ('inference_p99_ms', 100), ('outside_tolerance', 1001),
  ('engine_bytes', True), ('candidate_sha256', 'b' * 64),
])
def test_reject_unmatched_or_invalid(key, value):
  a, b = receipt('fp16'), receipt('mixed_fp16_int8')
  b[key] = value
  with pytest.raises(ValueError):
    q.compare(a, b)


def test_inventory_estimate_is_payload_only():
  onnx = pytest.importorskip('onnx')
  tensor = onnx.helper.make_tensor('w', onnx.TensorProto.FLOAT16, [2, 3], [1.] * 6)
  graph = onnx.helper.make_graph([], 'synthetic', [], [], [tensor])
  result = q.inventory(graph)
  assert result['fp16_initializer_payload_bytes'] == 12
  assert result['hypothetical_int8_payload_bytes_if_all_fp16_initializers_converted'] == 6
  assert result['engine_memory_savings_verified'] is False


def test_external_data_rejected():
  onnx = pytest.importorskip('onnx')
  tensor = onnx.TensorProto(name='external', data_type=onnx.TensorProto.FLOAT16,
                           dims=[1], data_location=onnx.TensorProto.EXTERNAL)
  graph = onnx.helper.make_graph([], 'synthetic', [], [], [tensor])
  with pytest.raises(ValueError, match='External'):
    q.inventory(graph)


def test_bad_source_rejected(tmp_path):
  pytest.importorskip('onnx')
  source = tmp_path / 'bad.onnx'
  source.write_bytes(b'bad')
  with pytest.raises(ValueError, match='size/hash'):
    q.inspect_source(source)


def test_oversized_receipt_rejected(tmp_path):
  path = tmp_path / 'large.json'
  path.write_bytes(b'x' * (q.LIMIT + 1))
  with pytest.raises(ValueError, match='Oversized'):
    q.read_json(path)
