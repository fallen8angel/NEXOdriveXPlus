from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson.nexo_n16_final_output_impact import compare_tail, output_metrics


def test_output_metrics_preserves_existing_absolute_policy_and_zero_relative_scale():
  spec = {'output_shapes': {'outputs': [1, 2]}, 'output_slices': {'plan': [0, 1], 'lead': [1, 2]}}
  expected = {'outputs': np.array([[0, 2]], dtype=np.float32)}
  actual = {'outputs': np.array([[.01, 2]], dtype=np.float32)}
  metrics = output_metrics(expected, actual, spec)
  assert not metrics['outputs:plan']['passed']
  assert metrics['outputs:plan']['relative_l2'] is None
  assert metrics['outputs:lead']['passed']
  assert metrics['outputs:lead']['relative_l2'] == 0


def test_tail_is_anchored_and_only_substitutes_two_worst_failed_edges():
  spec = {'sha256': 'test', 'output_shapes': {'outputs': [1, 1], 'next_state_img_q': [1]},
          'output_slices': {'plan': [0, 1]}}
  boundary = {f'b{i}': np.array([1.0001], np.float32) for i in range(9)}
  gpu = {n: v.copy() for n, v in boundary.items()}
  for i in range(3):
    gpu[f'b{i}'] += (i + 1) / 10
  feeds = {'input': np.array([2], np.float32)}

  class Tail:
    def get_inputs(self):
      return [SimpleNamespace(name=n, type='tensor(float)', shape=[1]) for n in (*feeds, *boundary)]

    def get_outputs(self):
      return [SimpleNamespace(name='outputs')]

    def run(self, names, values):
      assert np.array_equal(values['input'], feeds['input'])
      return [np.array([[sum(float(values[n][0]) for n in boundary)]], np.float32)]

  tail = Tail()
  expected = {'outputs': tail.run(None, {**feeds, **boundary})[0],
              'next_state_img_q': np.zeros(1, np.uint8)}
  result = compare_tail(tail, feeds, expected, boundary, gpu, spec)
  assert result['selected_gpu_edges'] == ['b2', 'b1']
  assert result['unmeasured_public_outputs'] == ['next_state_img_q']
  assert result['output_metrics']['cpu_boundary_control']['outputs:plan']['passed']
  assert not result['output_metrics']['observed_gpu_left_boundary']['outputs:plan']['passed']
  assert len(result['output_metrics']) == 5
  assert not result['production_activation_allowed']
  assert not result['independent_full_model_fp32_reference_verified']
  expected['outputs'] += .001
  with pytest.raises(ValueError, match='exactly reproduce'):
    compare_tail(tail, feeds, expected, boundary, gpu, spec)
