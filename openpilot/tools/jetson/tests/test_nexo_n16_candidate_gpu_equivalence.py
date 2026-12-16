"""CPU-only contract tests; fabricated arrays are never GPU evidence."""
import numpy as np
import pytest
from tools.ci import n16_candidate_gpu_equivalence as parity


def example(value=0):
  feeds = {'input': np.full(parity.INPUT_SHAPE, value, dtype=np.float16)}
  return {'cpu': np.zeros(parity.OUTPUT_SHAPE, dtype=np.float16),
          'gpu': np.zeros(parity.OUTPUT_SHAPE, dtype=np.float16),
          'high': np.zeros(parity.OUTPUT_SHAPE, dtype=np.float64),
          'cpu_feeds': feeds, 'gpu_feeds': {'input': feeds['input'].copy()}}


def suite():
  return {name: example(i) for i, name in enumerate(parity.CASES)}


def compare(cases):
  return parity.compare_suite(cases, inventory_sha256=parity.INVENTORY_SHA,
                              candidate_sha256=parity.CANDIDATE_SHA)


def test_complete_synthetic_comparison_never_authorizes():
  result = compare(suite())
  assert result['case_count'] == 4 and result['numerical_comparison_passed']
  for key in ('gpu_execution_provenance_verified', 'gpu_parity_verified',
              'full_model_equivalence_verified', 'production_activation_allowed',
              'vehicle_control_enabled'):
    assert result[key] is False


def test_one_bad_element_fails_entire_suite():
  cases = suite()
  cases['ramp']['gpu'].flat[0] = .01
  result = compare(cases)
  assert result['failed_cases'] == ['ramp']
  assert not result['numerical_comparison_passed']


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(bad):
  case = example()
  case['gpu'].flat[0] = bad
  with pytest.raises(ValueError):
    parity.compare_case(**case)


def test_input_change_rejected():
  case = example()
  case['gpu_feeds']['input'].flat[0] = 1
  with pytest.raises(ValueError, match='inputs differ'):
    parity.compare_case(**case)


@pytest.mark.parametrize('key', ['cpu', 'gpu', 'high'])
def test_wrong_output_shape_rejected(key):
  case = example()
  case[key] = case[key].reshape(-1)
  with pytest.raises(ValueError):
    parity.compare_case(**case)


def test_wrong_output_dtype_rejected():
  case = example()
  case['gpu'] = case['gpu'].astype(np.float32)
  with pytest.raises(ValueError):
    parity.compare_case(**case)


def test_partial_suite_rejected():
  cases = suite()
  del cases['random']
  with pytest.raises(ValueError, match='four'):
    compare(cases)


def test_repeated_inputs_rejected():
  cases = suite()
  cases['random'] = cases['ramp']
  with pytest.raises(ValueError, match='Repeated'):
    compare(cases)


def test_wrong_identity_rejected():
  with pytest.raises(ValueError, match='identity'):
    parity.compare_suite(suite(), inventory_sha256='0'*64, candidate_sha256=parity.CANDIDATE_SHA)


def test_cpu_and_gpu_agreeing_with_each_other_is_not_enough():
  case = example()
  case['cpu'].flat[0] = .01
  case['gpu'].flat[0] = .01
  result = parity.compare_case(**case)
  assert result['max_abs_errors']['gpu_vs_cpu'] == 0
  assert not result['passed']


def test_worker_receipt_rejects_missing_execution_and_inconsistent_metrics():
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as runtime
  result = compare(suite())
  with pytest.raises(ValueError, match='Invalid private parity receipt'):
    runtime.validate_receipt(result)
  # Mock receipt only, never treated as actual hardware execution in tests.
  result.update(gpu_execution_provenance_verified=True, gpu_inference_verified=True,
                gpu_parity_verified=True, synthetic_only=True, plan_sha256='a' * 64)
  assert runtime.validate_receipt(result)
  result['cases']['ramp']['max_abs_errors']['gpu_vs_cpu'] = .01
  with pytest.raises(ValueError, match='Inconsistent parity case'):
    runtime.validate_receipt(result)


def test_p0_shared_case_inputs_preserve_seed_and_order():
  from openpilot.tools.jetson.nexo_n16_candidate_numeric import case_inputs
  dtype = np.dtype('float16')
  shape = (2, 3)
  rows = dict(case_inputs(shape, dtype, 114))
  assert tuple(rows) == parity.CASES
  np.testing.assert_array_equal(rows['zeros'], np.zeros(shape, dtype=dtype))
  np.testing.assert_array_equal(rows['constant'], np.full(shape, .03125, dtype=dtype))
  np.testing.assert_array_equal(rows['ramp'], np.linspace(-.125, .125, 6, dtype=np.float32).reshape(shape).astype(dtype))
  np.testing.assert_array_equal(rows['random'], np.random.default_rng(20261213 + 114).uniform(-.125, .125, size=shape).astype(dtype))
