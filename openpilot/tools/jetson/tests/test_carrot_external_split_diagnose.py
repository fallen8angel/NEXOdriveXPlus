"""Focused precision research tests; no vehicle, GPU, or network access."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_split_diagnose as diag


def test_per_frame_metrics_do_not_hide_first_divergence():
  expected = {'a': np.array([0., 1.], dtype=np.float16)}
  rows = [diag.metrics(expected, expected),
          diag.metrics(expected, {'a': np.array([0.125, 1.], dtype=np.float16)})]
  result = diag.summary(rows)
  assert result['first_outside_frame_zero_based'] == 1
  assert result['outside_tolerance'] == 1
  assert result['match'] is False
  assert result['frames'][1]['a']['max_abs_error'] == 0.125


def test_only_exact_image_byte_adaptation():
  p = SimpleNamespace(name='new_img', type='tensor(float16)', shape=[2])
  np.testing.assert_array_equal(diag.normalize(p, np.array([0, 255], dtype=np.uint8)),
                                np.array([0, 255], dtype=np.float16))
  p = SimpleNamespace(name='next_state_img_q', type='tensor(uint8)', shape=[2])
  with pytest.raises(ValueError):
    diag.normalize(p, np.array([0.5, 255.], dtype=np.float16))
  p = SimpleNamespace(name='boundary', type='tensor(float)', shape=[2])
  with pytest.raises(ValueError, match='contract mismatch'):
    diag.normalize(p, np.array([0, 1], dtype=np.float16))


def test_instrumentation_difference_blocks_boundary_attribution():
  patched = {'same_input_raw_vs_patched': {'match': True},
             'independent_recurrence_raw_vs_patched': {'match': False}}
  anchor = {'plain_vs_instrumented': {'match': False}}
  native = {'boundary': {'match': False}, 'right_with_anchor_boundary': {'match': True},
            'independent_recurrence_vs_raw': {'match': False}}
  widened = {'independent_recurrence_vs_raw': {'match': True}}
  result = diag.attribution(patched, anchor, native, widened)
  assert result['native_boundary_match'] is None
  assert result['native_right_with_anchor_match'] is None
  assert result['fp32_transport_recurrent_match'] is True
  assert result['cause_confirmed'] is False
  assert result['gpu_build_authorized'] is False
  assert result['production_activation_allowed'] is False
  assert result['internal_fp32_arithmetic_tested'] is False


def test_diagnostic_admission_rejects_other_frame_counts_before_device_access():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='split-diagnose')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='split-diagnose', external_tactic128=True)


def test_diagnostic_worker_never_launches_gpu(tmp_path, monkeypatch):
  from openpilot.tools.jetson import carrot_external_trial as runner
  from openpilot.tools.jetson import nexo_n16_trt_trial as trial
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  for fn in ('setsid', 'nice'):
    monkeypatch.setattr(runner.os, fn, lambda *_: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(runner, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  roles = []
  class Job:
    pid = 1000
    exitcode = 0

    def __init__(self, target, args):
      self.role = args[0]
      assert args[5] == 3
      if self.role == 'cpu_reference':
        assert args[7] == 'split-diagnose'

    def start(self):
      roles.append(self.role)

    def join(self):
      row = {name: {'match': False} for name in
             ('same_input_raw_vs_patched', 'independent_recurrence_raw_vs_patched', 'plain_vs_instrumented',
              'boundary', 'right_with_anchor_boundary', 'independent_recurrence_vs_raw')}
      save_json(tmp_path / (self.role + '.json'), row)

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-diagnose')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'external_split_diagnosis_complete', result.get('error')
  assert roles == ['cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right',
                   'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
                   'split_diag_widen_left', 'split_diag_widen_right', 'split_diag_fp32']
  assert result['engine_build_attempted'] is False
  assert result['gpu_inference_verified'] is False
  assert result['precision_attribution']['gpu_build_authorized'] is False
  assert result['production_engine_published'] is False
