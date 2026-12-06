import copy

from openpilot.tools.jetson import comma_onnx_rounding as rounding
from openpilot.tools.jetson import comma_onnx_precision as precision


def metric(n):
  return dict(elements=n,outside_tolerance=0,exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.)


def report():
  return dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
              region_sha256=precision.EXPECTED_REGION_SHA,atol=.004,rtol=.004,repeats=rounding.REPEATS,
              patterns={pattern:dict(cpu_trace_exact={'q':True,'k':False},
                       profiles={name:dict(mean_ms=1.,outputs={k:metric(n) for k,n in rounding.OUTPUT_ELEMENTS.items()})
                                 for name in rounding.PROFILES},
                       trace={label:{k:metric(n) for k,n in rounding.STAGE_ELEMENTS.items()} for label in ('q','k')})
                        for pattern in rounding.PATTERNS})


def test_rounding_workers_and_receipt_gate():
  compile(rounding.CPU_WORKER,'<rounding-cpu>','exec')
  compile(rounding.GPU_WORKER,'<rounding-gpu>','exec')
  assert 'rounding-fixtures.json' in rounding.CPU_WORKER
  assert 'precision-extra.json' in rounding.CPU_WORKER
  assert 'trace_half' in rounding.CPU_WORKER
  assert not rounding.diagnosis_ready({})
  assert not rounding.diagnosis_ready(dict(state='precision_diagnosed',diagnostic_complete=True))
  assert not rounding.valid_report({})


def test_all_patterns_and_intermediates_required_for_candidate():
  value=report()
  assert rounding.valid_report(value)
  assert rounding.candidates(value)==['wide_final','mixed_affine','reference_half']
  row=value['patterns']['varied']['profiles']['reference_half']['outputs']['matmul']
  row.update(outside_tolerance=1,exact_mismatch=1,max_abs_error=.25,max_tolerance_ratio=2.)
  assert rounding.valid_report(value)
  assert rounding.candidates(value)==['wide_final','mixed_affine']
  row=value['patterns']['shifted']['profiles']['mixed_affine']['outputs']['layer_norm_6']
  row.update(outside_tolerance=1,exact_mismatch=1,max_abs_error=.1,max_tolerance_ratio=2.)
  assert rounding.candidates(value)==['wide_final']
  bad=copy.deepcopy(value)
  del bad['patterns']['original']['trace']['q']['variance']
  assert not rounding.valid_report(bad)
  assert rounding.candidates(bad)==[]
  bad=copy.deepcopy(value)
  bad['patterns']['varied']['profiles']['wide_final']['outputs']['matmul']['exact_mismatch']=1
  assert not rounding.valid_report(bad)
  bad=copy.deepcopy(value)
  bad['repeats']=1
  assert not rounding.valid_report(bad)
  bad=copy.deepcopy(value)
  bad['atol']=.1
  assert not rounding.valid_report(bad)
