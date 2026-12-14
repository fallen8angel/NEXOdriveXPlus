import hashlib
import json
import shutil

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer
from tools.ci import n16_candidate_cpu_equivalence as parity


@pytest.fixture
def pair(tmp_path):
  before = tmp_path / 'before'
  before.mkdir()
  name = 'tactic-0111.onnx'
  graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'])], 'fixture',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 3])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 2])],
    [numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(3, 2), name='w')])
  raw = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 20)],
                          ir_version=10).SerializeToString()
  (before / name).write_bytes(raw)
  report = {'scope': 'offline_tactic_candidate_extraction', 'source_model_sha256': transfer.candidates.SOURCE_SHA,
            'patched_model_sha256': transfer.candidates.PATCHED_SHA, 'builder_reference': transfer.candidates.BUILDER,
            'independent_standard_ops': True, 'shape_similarity_only': True,
            'candidates': [{'index': 111, 'name': name, 'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest(), 'signature': '1' * 64,
                            'op': 'MatMul', 'matching_nodes': 2}],
            'total_artifact_bytes': len(raw)}
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    report[key] = False
  manifest = json.dumps(report).encode()
  (before / 'candidate-inventory.json').write_bytes(manifest)
  after = tmp_path / 'after'
  shutil.copytree(before, after)
  return before, after, hashlib.sha256(manifest).hexdigest()


def test_independent_reference_and_received_cpu(pair):
  before, after, pin = pair
  result = parity.verify(before, after, pin)
  assert result['candidate_cpu_equivalence_verified'] is True
  assert result['case_count'] == 4
  assert result['same_runtime_transfer_exact'] is True
  assert result['reference_backend'] == 'onnx_reference_fp64_rounded_matmul_native_other'
  assert result['results'][0]['reference_backend'] == 'onnx_reference_fp64_rounded'
  assert result['native_reference_discrepancy_count'] == 0
  assert result['failed_case_count'] == 0
  assert result['max_abs_error'] <= 0.005
  assert result['gpu_equivalence_verified'] is False
  assert result['full_model_equivalence_verified'] is False
  assert result['production_activation_allowed'] is False


def test_tamper_and_same_directory_rejected(pair):
  before, after, pin = pair
  with pytest.raises(ValueError, match='Separate'):
    parity.verify(before, before, pin)
  path = after / 'tactic-0111.onnx'
  path.write_bytes(path.read_bytes() + b'x')
  with pytest.raises(ValueError, match='SHA256'):
    parity.verify(before, after, pin)


@pytest.mark.parametrize('other', [np.array([0.006], dtype=np.float32),
                                  np.array([np.nan], dtype=np.float32),
                                  np.array([0], dtype=np.float16),
                                  np.array([[0]], dtype=np.float32)])
def test_comparator_rejects_bad_output(other):
  with pytest.raises(ValueError):
    parity.compare_values(np.zeros(1, dtype=np.float32), other, [1], np.dtype('float32'))


def test_fp16_one_ulp_requires_correct_reference_and_strict_limit():
  reference = np.array([16], dtype=np.float16)
  actual = np.array([16.015625], dtype=np.float16)
  high = np.array([16.015625], dtype=np.float64)
  info = parity.diagnose_values(reference, actual, high, [1], np.dtype('float16'))
  assert info['reference_vs_rounded_fp64'] == 0.015625
  assert info['runtime_vs_rounded_fp64'] == 0
  assert info['runtime_exact_rounded_count'] == 1
  with pytest.raises(ValueError, match='exceeds'):
    parity.compare_values(reference, actual, [1], np.dtype('float16'))
  oracle = parity.rounded_reference(high, [1], np.dtype('float16'))
  assert parity.compare_values(oracle, actual, [1], np.dtype('float16')) == 0
  with pytest.raises(ValueError, match='exceeds'):
    parity.compare_values(oracle, reference, [1], np.dtype('float16'))


def test_promoted_reference_does_not_modify_model(pair):
  before, _, _ = pair
  model = onnx.load(before / 'tactic-0111.onnx')
  original = model.SerializeToString()
  diagnostic = parity.precision_reference(model)
  data = np.ones((2, 3), dtype=np.float64)
  result, = diagnostic.run(None, {'x': data})
  assert result.dtype == np.float64
  np.testing.assert_array_equal(result, [[6, 9], [6, 9]])
  assert model.SerializeToString() == original


def test_failed_report_remains_fail_closed(pair, monkeypatch, tmp_path):
  before, after, pin = pair
  monkeypatch.setattr(parity, 'execute_pair', lambda *args: {
    'index': 111, 'op': 'MatMul', 'max_abs_error': 0.015625,
    'cases': dict.fromkeys(parity.CASES, 0.015625),
    'same_runtime_cases': dict.fromkeys(parity.CASES, 0),
    'native_reference_cases': dict.fromkeys(parity.CASES, 0.015625),
    'native_reference_discrepancies': dict.fromkeys(parity.CASES, {'native_abs_error': 0.015625}),
    'failures': dict.fromkeys(parity.CASES, {'native_abs_error': 0.015625})})
  result = parity.verify(before, after, pin)
  assert result['candidate_cpu_equivalence_verified'] is False
  assert result['same_runtime_transfer_exact'] is True
  assert result['failed_case_count'] == 4
  assert result['gpu_build_authorized'] is False
  monkeypatch.setattr(parity, 'verify', lambda *args: result)
  report = tmp_path / 'failure.json'
  monkeypatch.setattr('sys.argv', ['parity', str(before), str(after), '--report', str(report)])
  assert parity.main() == 1
  assert json.loads(report.read_text())['candidate_cpu_equivalence_verified'] is False


def test_fp64_oracle_mismatch_still_fails_every_case(pair, monkeypatch):
  before, after, pin = pair
  make_reference = parity.precision_reference

  class WrongReference:
    def __init__(self, model):
      self.reference = make_reference(model)

    def run(self, outputs, feeds):
      values = self.reference.run(outputs, feeds)
      return [value + np.float64(0.02) for value in values]

  monkeypatch.setattr(parity, 'precision_reference', WrongReference)
  result = parity.verify(before, after, pin)
  assert result['candidate_cpu_equivalence_verified'] is False
  assert result['same_runtime_transfer_exact'] is True
  assert result['failed_case_count'] == 4
  assert result['native_reference_discrepancy_count'] == 0
  assert result['max_abs_error'] > parity.ATOL


@pytest.mark.parametrize('high', [np.array([np.nan], dtype=np.float64),
                                 np.array([1], dtype=np.float32),
                                 np.array([[1]], dtype=np.float64)])
def test_bad_fp64_reference_rejected(high):
  with pytest.raises(ValueError):
    parity.rounded_reference(high, [1], np.dtype('float16'))
