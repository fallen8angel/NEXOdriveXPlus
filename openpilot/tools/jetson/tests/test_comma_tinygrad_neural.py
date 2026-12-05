import math

import pytest

from openpilot.tools.jetson import comma_tinygrad_neural as neural
from openpilot.tools.jetson import comma_tinygrad_smoke as smoke


@pytest.mark.parametrize('operation,precision', [(o,p) for o in neural.OPERATIONS for p in neural.PROFILES])
def test_reference_shapes_and_tolerance(operation, precision):
  a, ashape, b, bshape, expected, shape = neural.workload(operation, precision)
  assert len(a) == math.prod(ashape)
  assert len(b) == math.prod(bshape)
  assert len(expected) == math.prod(shape)
  assert any(expected)
  assert neural.compare(expected, expected, precision)['outside_tolerance'] == 0
  changed = list(expected)
  changed[0] += 1
  assert neural.compare(changed, expected, precision)['outside_tolerance'] == 1
  changed[0] = float('nan')
  with pytest.raises(ValueError):
    neural.compare(changed, expected, precision)


def test_reports_require_all_cases():
  rows = [dict(operation=o, precision=p, output_dtype=p, samples=5, warmups=2,
               elements=4096 if o == 'matmul' else 1568, outside_tolerance=0,
               mean_ms=2., min_ms=1., max_ms=3., max_abs_error=0.)
          for o in neural.OPERATIONS for p in neural.PROFILES]
  evidence = dict(device='CUDA', host_renderer='ClangRenderer', gpu_arch='sm_87',
                  gpu_renderer='CUDARenderer', cases=rows)
  assert neural.valid_report(evidence)
  rows[0]['mean_ms'] = float('inf')
  assert not neural.valid_report(evidence)
  rows[0]['mean_ms'] = 2.
  rows[0]['output_dtype'] = 'fp16'
  assert not neural.valid_report(evidence)


def test_actual_clang_baseline_required():
  receipt = dict(smoke.safety(), state='synthetic_cuda_passed', scope='synthetic_arithmetic_only',
                 pinned_tinygrad_commit=smoke.TINYGRAD_COMMIT, compiler_profile='host-clang',
                 cuda_arithmetic_verified=True, whole_model_verified=False,
                 arithmetic=dict(device='CUDA', host_renderer='ClangRenderer', gpu_renderer='CUDARenderer',
                                 gpu_arch='sm_87', cpu_reference_match=True, samples=10,
                                 elements=4096, mean_ms=21.094))
  assert smoke.valid_clang_baseline(receipt)
  receipt['arithmetic']['device'] = 'CPU'
  assert not smoke.valid_clang_baseline(receipt)
  assert not smoke.valid_clang_baseline({})


def test_neural_worker_syntax_and_distinct_receipt():
  compile(neural.WORKER, '<neural-worker>', 'exec')
  assert neural.RECEIPT not in (smoke.RECEIPT, smoke.CLANG_RECEIPT)


def test_multiline_llvm_error_summary():
  err = smoke.ChildFailure(1, "RuntimeError: wrong pointer type\n  bad IR\n    ^")
  assert 'wrong pointer type' in str(err)
