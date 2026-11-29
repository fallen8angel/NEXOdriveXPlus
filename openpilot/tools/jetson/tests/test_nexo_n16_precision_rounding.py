"""Regression coverage for offline-only first-frame rounding attribution."""
import numpy as np
import pytest

from openpilot.tools.jetson import nexo_n16_precision_rounding as rounding
from openpilot.tools.jetson import nexo_n16_split_gpu as split
from openpilot.tools.jetson.nexo_n16_diagnostics import classify_trial


def test_add_operand_and_output_rounding_are_separate():
  a = np.array([32.015625, 1.0], dtype=np.float32)
  b = np.array([0.0, 0.0], dtype=np.float32)
  result = rounding.attribute(a, b, a + b, 'Add')
  uniform = result['cohorts']['uniform']
  assert uniform['components']['first_operand_rounding']['max_abs_error'] == .015625
  assert uniform['components']['second_operand_rounding']['max_abs_error'] == 0
  assert uniform['components']['local_output_rounding']['max_abs_error'] == 0
  assert uniform['combined_counterfactual_vs_observed']['outside_tolerance'] == 1
  assert uniform['reconstruction_max_abs'] == 0
  assert not result['native_fp16_execution_verified']
  assert not result['production_activation_allowed']


def test_matmul_cohorts_and_bounds():
  a = np.array([[1.0003, 2.0]], dtype=np.float32)
  b = np.array([[1.0003, 1.0], [2.0, 3.0]], dtype=np.float32)
  result = rounding.attribute(a, b, a @ b, 'MatMul')
  for cohort in result['cohorts'].values():
    assert cohort['sampled_elements'] == 2
    assert cohort['reconstruction_max_abs'] < 1e-9
    assert cohort['components']['interaction']['max_abs_error'] > 0
  with pytest.raises(ValueError, match='geometry'):
    rounding.attribute(a, b, np.zeros((2, 2), dtype=np.float32), 'MatMul')
  with pytest.raises(ValueError, match='FP16 storage overflow'):
    rounding.attribute(np.array([1e6], dtype=np.float32), np.zeros(1, dtype=np.float32),
                       np.array([1e6], dtype=np.float32), 'Add')


def test_sparse_rounding_cohort_is_bounded_and_stable():
  a = np.ones(256, dtype=np.float32)
  a[111] = 32.015625
  result = rounding.attribute(a, np.zeros_like(a), a, 'Add')
  worst = result['cohorts']['largest_final_rounding']
  assert worst['indices'][0] == 111
  assert len(worst['indices']) == 64
  assert worst['indices'][1:4] == [0, 1, 2]


def test_rounding_routes_only_serial_cpu_workers(tmp_path, monkeypatch):
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  receipt['boundary_transport']['first_frame_input_sha256'] = 'a' * 64
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []

  def isolated(target, args, role, *unused, **kwargs):
    calls.append(role)
    assert role in ('reference', 'probe', 'rounding')
    if role == 'rounding':
      assert target is rounding.rounding_worker
      assert args == (tmp_path, tmp_path)
    return {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test',
            'frames': 1, 'plan': receipt['boundary_transport']}

  monkeypatch.setattr(split, 'isolated_phase', isolated)
  result = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None,
                             rounding.PRESET, carrot_profile=True)
  assert calls == ['reference', 'probe', 'rounding']
  assert result['state'] == 'cpu_precision_rounding_complete'
  assert not result['engine_build_attempted']
  assert not result['gpu_inference_verified']
  assert not result['gpu_parity_verified']
  assert not result['production_activation_allowed']
  assert classify_trial(result)['diagnosis_code'] == 'cpu_precision_rounding_only'
  with pytest.raises(ValueError, match='Invalid original-graph'):
    split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, rounding.PRESET)
