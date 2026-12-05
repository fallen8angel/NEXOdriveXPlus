import copy

from openpilot.tools.jetson import comma_onnx_precision as precision


def test_worker_syntax_and_original_fixture_gate():
  compile(precision.CPU_WORKER,'<precision-cpu>','exec')
  compile(precision.GPU_WORKER,'<precision-gpu>','exec')
  assert 'precision-extra.json' in precision.CPU_WORKER
  assert 'Expected exact region8 node sequence' in precision.CPU_WORKER
  assert not precision.mismatch_ready({})
  assert not precision.mismatch_ready(dict(state='region_suite_incomplete',cases={}))
  assert not precision.valid_report({})


def test_precision_evidence_is_complete_and_strict():
  rows = {name:dict(elements=4608 if name in ('fp32_norm_q','fp32_norm_k') else 648,
                    outside_tolerance=0,max_abs_error=0.,max_tolerance_ratio=0.)
          for name in precision.CASES}
  rows['original_graph'].update(outside_tolerance=46,max_abs_error=.25,max_tolerance_ratio=6.9)
  report = dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                region_sha256=precision.EXPECTED_REGION_SHA,atol=.004,rtol=.004,diagnostic_samples=1,cases=rows)
  assert precision.valid_report(report)  # diagnosis is not a parity success
  for key,value in [('region_sha256','wrong'),('atol',.1),('diagnostic_samples',2)]:
    bad = copy.deepcopy(report)
    bad[key] = value
    assert not precision.valid_report(bad)
  bad = copy.deepcopy(report)
  del bad['cases']['fp32_norm_fp32_matmul']
  assert not precision.valid_report(bad)
  bad = copy.deepcopy(report)
  bad['cases']['native_cpu_inputs']['outside_tolerance'] = 1
  assert not precision.valid_report(bad)
  bad = copy.deepcopy(report)
  bad['cases']['fp32_norm_q']['max_abs_error'] = float('nan')
  assert not precision.valid_report(bad)
