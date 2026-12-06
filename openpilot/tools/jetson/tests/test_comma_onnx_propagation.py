import copy

import pytest

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as r
from openpilot.tools.jetson import comma_onnx_propagation as q


def test_workers_compile_and_keep_original_receipt():
  compile(q.CPU_WORKER,'<propagation-cpu>','exec')
  compile(q.GPU_WORKER,'<propagation-gpu>','exec')
  assert 'exact_failed_region32' in q.CPU_WORKER
  assert 'propagation-plan.json' in q.CPU_WORKER
  assert 'state=execute_diagnostic(feeds,profile)' in q.GPU_WORKER
  assert q.RECEIPT not in (r.RECEIPT,r.EXPANDED_RECEIPT)
  assert not q.mismatch_ready({})
  assert not q.mismatch_ready(dict(state='expanded_suite_incomplete',cases_passed=0))
  assert p.FP16_ATOL==p.FP16_RTOL==.004
  assert q.INDICES==list(range(193,225))
  assert len(q.LOCAL_INDICES)==27


def test_same_input_report_requires_every_node_and_variant():
  nodes=[dict(index=i,outputs=[f'y{i}']) for i in q.INDICES]
  nodes[206-193]['wide_file']='wide-206.onnx'
  meta=dict(outputs=[dict(name=f'y{i}',shape=[1,2]) for i in q.INDICES])
  metric=dict(elements=2,outside_tolerance=0,exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.)
  local={pattern:{str(i):{'split_current':{f'y{i}':dict(metric)}} for i in q.LOCAL_INDICES} for pattern in r.PATTERNS}
  for row in local.values():
    for variant in ('wide_prefix','wide_prefix_half512'):
      row['206'][variant]={'y206':dict(metric)}
  manifest=dict(nodes=nodes)
  assert q.valid_local(meta,manifest,local)
  bad=copy.deepcopy(local)
  del bad['original']['206']['wide_prefix']
  assert not q.valid_local(meta,manifest,bad)
  bad=copy.deepcopy(local)
  bad['shifted']['193']['split_current']['y193']['outside_tolerance']=1
  assert not q.valid_local(meta,manifest,bad)
  bad=copy.deepcopy(local)
  bad['varied']['193']['split_current']['y193']['max_abs_error']=float('nan')
  assert not q.valid_local(meta,manifest,bad)
  bad=copy.deepcopy(local)
  del bad['varied']['222']
  assert not q.valid_local(meta,manifest,bad)


def test_candidate_admission_requires_all_connected_profiles():
  with pytest.raises(ValueError):
    q.candidates({}, {}, {'profiles':{}})
