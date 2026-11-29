"""CPU-only residual precision sensitivity; no TensorRT or hardware required."""
import numpy as np
import pytest

from openpilot.tools.jetson import nexo_n16_precision_accumulation as acc
from openpilot.tools.jetson import nexo_n16_split_gpu as split
from openpilot.tools.jetson.nexo_n16_residual import TARGETS
from openpilot.tools.jetson.nexo_n16_diagnostics import classify_trial


def fixture():
  add, mul, out = TARGETS
  ops = ((add, 'Add', ('x', 'y')), (mul, 'Mul', (add, 'scale')), (out, 'Add', (mul, add)))
  feeds = {'x': np.array([32.015625, 1.0], dtype=np.float32),
           'y': np.zeros(2, dtype=np.float32), 'scale': np.ones(1, dtype=np.float32)}
  a = feeds['x'] + feeds['y']
  m = a * feeds['scale']
  return ops, feeds, {add: a, mul: m, out: m + a}


def test_local_and_accumulated_storage_are_distinguished():
  ops, feeds, observed = fixture()
  report = acc.compare_storage_cases(ops, feeds, observed)
  assert report['baseline_exact']
  ports = report['storage_ports']
  i = ports.index(TARGETS[0])
  one = report['cases'][f'only_{i}']['vs_observed_cpu']
  assert one[TARGETS[0]]['max_abs_error'] == .015625
  assert one[TARGETS[-1]]['max_abs_error'] == .03125
  assert report['cases']['all_half_storage']['vs_fp32_replay'][TARGETS[-1]]['outside_tolerance'] == 1
  assert report['cases'][f'except_{i}']['rounded_storage_ports'] == [n for n in ports if n != TARGETS[0]]
  assert not report['native_fp16_execution_verified']
  assert not report['earlier_encoder_accumulation_measured']
  assert not report['production_activation_allowed']


def test_reject_changed_anchor_nonfinite_and_bad_contract():
  ops, feeds, observed = fixture()
  observed[TARGETS[-1]] = observed[TARGETS[-1]] + np.float32(1)
  with pytest.raises(ValueError, match='differs from observed'):
    acc.compare_storage_cases(ops, feeds, observed)
  ops, feeds, observed = fixture()
  feeds['x'][0] = np.nan
  with pytest.raises(ValueError, match='Invalid residual sensitivity arrays'):
    acc.compare_storage_cases(ops, feeds, observed)
  ops, feeds, observed = fixture()
  with pytest.raises(ValueError, match='contract'):
    acc.compare_storage_cases(ops[:2], feeds, observed)


def test_routes_only_guarded_cpu_workers(tmp_path, monkeypatch):
  from openpilot.tools.jetson.tests.test_nexo_n16_split_gpu import accepted, SPEC
  receipt = accepted()
  receipt['boundary_transport']['first_frame_input_sha256'] = 'a' * 64
  monkeypatch.setattr(split, 'load_registry', lambda: (SPEC, None))
  calls = []

  def isolated(target, args, role, *unused, **kwargs):
    calls.append(role)
    assert role in ('reference', 'probe', 'accumulation')
    if role == 'accumulation':
      assert target is acc.accumulation_worker
      assert args == (tmp_path, tmp_path)
    return {'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'ort_version': 'test',
            'frames': 1, 'plan': receipt['boundary_transport']}

  monkeypatch.setattr(split, 'isolated_phase', isolated)
  report = split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None,
                             acc.PRESET, carrot_profile=True)
  assert calls == ['reference', 'probe', 'accumulation']
  assert report['state'] == 'cpu_precision_accumulation_complete'
  for key in ('engine_build_attempted', 'gpu_inference_verified', 'gpu_parity_verified', 'production_activation_allowed'):
    assert not report[key]
  assert classify_trial(report)['diagnosis_code'] == 'cpu_precision_accumulation_only'
  with pytest.raises(ValueError, match='Invalid original-graph'):
    split.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, acc.PRESET)
