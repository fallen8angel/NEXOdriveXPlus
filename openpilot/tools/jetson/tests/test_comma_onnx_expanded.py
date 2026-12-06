import copy
from collections import Counter

import pytest

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as r


def test_worker_syntax_and_explicit_bounds():
  compile(r.CPU_WORKER,'<expanded-cpu>','exec')
  compile(r.GPU_WORKER,'<expanded-gpu>','exec')
  assert 'contains_previous_region' in r.CPU_WORKER
  assert 'whole_operator_inventory' in r.CPU_WORKER
  assert r.EXPANDED_RECEIPT not in (r.RECEIPT,r.LEGACY_RECEIPT)
  assert not r.expansion_ready({})
  assert not r.expansion_ready(dict(state='resident_suite_passed',resident_parity_verified=True))
  assert p.REGION_CASES==('region4','region8','region16','attention')
  assert p.MAX_ELEMENTS==262144 and p.MAX_MODEL_BYTES==8*1024**2
  assert p.FP16_ATOL==p.FP16_RTOL==.004


@pytest.mark.parametrize('case',r.EXPANDED_CASES)
def test_reference_expansion_is_explicit_and_bounded(case):
  count=p.EXPANDED_REGION_LIMITS[case]['nodes']
  ins=[dict(name='x',file='input-0.f32',shape=[1,2],dtype='FLOAT16')]
  outs=[dict(name=f'y{i}',file=f'output-{i}.f32',shape=[1,2],dtype='FLOAT16') for i in range(count)]
  files={s['file']:dict(nbytes=8,sha256='a'*64) for s in ins+outs}
  files['region.onnx']=dict(nbytes=128,sha256='b'*64)
  meta=dict(case=case,indices=list(range(200,200+count)),operations=['Add']*count,inputs=ins,
            outputs=outs,aggregate_elements=2*(count+1),estimated_macs=0,files=files)
  assert not p.region_reference(case,meta)
  assert p.region_reference(case,meta,expanded=True)
  bad=copy.deepcopy(meta)
  bad['estimated_macs']=p.EXPANDED_REGION_LIMITS[case]['macs']+1
  assert not p.region_reference(case,bad,expanded=True)
  bad=copy.deepcopy(meta)
  bad['files']['region.onnx']['nbytes']=p.EXPANDED_REGION_LIMITS[case]['model_bytes']+1
  assert not p.region_reference(case,bad,expanded=True)
  bad=copy.deepcopy(meta)
  bad['indices'][1]+=1
  assert not p.region_reference(case,bad,expanded=True)


def test_expansion_anchor_inventory_and_liveness():
  contract=dict(where_index=220,softmax_index=221,constant_sha256=r.ANCHOR_MASK_SHA,
                condition='bitwise_not',score='mul_14',constant='val_330',mask_when_true=True,
                softmax_output='softmax',shape=[1,8,9,9])
  ops=['Add']*32
  ops[20]='Where'
  ops[21]='Softmax'
  inv=dict(Counter(ops))
  whole=dict(inv,**{f'other{i}':1 for i in range(23)})
  whole['Add']+=440-sum(whole.values())
  meta=dict(indices=list(range(200,232)),operations=ops,outputs=[dict(name='y')],
            mask_contracts={'masked_fill':contract},
            mask_counts={pattern:{'masked_fill':288} for pattern in r.PATTERNS},
            expansion=dict(required_indices=r.REGION16_INDICES,exit_names=['y'],weight_elements=100,
                           operator_inventory=inv,whole_operator_inventory=whole))
  assert r.valid_expansion('region32',meta)
  bad=copy.deepcopy(meta)
  bad['mask_counts']['shifted']['masked_fill']=287
  assert not r.valid_expansion('region32',bad)
  bad=copy.deepcopy(meta)
  bad['expansion']['required_indices']=list(range(208,224))
  assert not r.valid_expansion('region32',bad)
  bad=copy.deepcopy(meta)
  bad['expansion']['whole_operator_inventory']['Add']+=1
  assert not r.valid_expansion('region32',bad)
  bad=copy.deepcopy(meta)
  bad['expansion']['weight_elements']=p.EXPANDED_REGION_LIMITS['region32']['weights']+1
  assert not r.valid_expansion('region32',bad)
  specs=lambda name:dict(name=name,shape=[4],dtype='FLOAT16')
  memory=dict(inputs=[specs('x')],outputs=[specs(n) for n in ('a','b','y')],expansion=dict(exit_names=['y']))
  plan=dict(plan=[dict(inputs=['x'],outputs=['a']),dict(inputs=['a'],outputs=['b']),dict(inputs=['b'],outputs=['y'])])
  assert r.liveness_estimate(memory,plan)==dict(all_named_tensor_bytes=32,last_use_peak_named_tensor_bytes=16,
                                                exit_tensor_bytes=8,estimate_only=True)
