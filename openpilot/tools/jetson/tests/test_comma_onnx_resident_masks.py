"""Synthetic CPU-only fixtures for the narrowly admitted attention mask."""
import copy
import hashlib
import json
import math
import subprocess
import sys

import pytest

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as resident


@pytest.mark.parametrize('mode',('negative_inf','positive_inf','nan','all_masked','finite','wrong_axis','extra_consumer'))
def test_original_attention_mask_contract(tmp_path,mode):
  onnx=pytest.importorskip('onnx')
  np=pytest.importorskip('numpy')
  if onnx.__version__!='1.23.0':
    pytest.skip('Pinned CPU reference version required')
  h=onnx.helper
  def vi(name): return h.make_tensor_value_info(name,onnx.TensorProto.FLOAT16,[1,2,2])
  nodes=[h.make_node('MatMul',['q','k'],['a']),
         h.make_node('Mul',['a','scale'],['b']),
         h.make_node('Where',['mask','fill','b'],['masked_fill']),
         h.make_node('Softmax',['masked_fill'],['d'],axis=0 if mode=='wrong_axis' else -1),
         h.make_node('MatMul',['d','v'],['y'])]
  if mode=='extra_consumer':
    nodes.append(h.make_node('Identity',['masked_fill'],['extra']))
  mask=np.ones((2,2),dtype=np.bool_) if mode=='all_masked' else np.array([[False,True],[True,False]])
  fill={'positive_inf':np.inf,'nan':np.nan,'finite':-10.}.get(mode,-np.inf)
  constants=[onnx.numpy_helper.from_array(np.array(.5,dtype=np.float16),name='scale'),
             onnx.numpy_helper.from_array(mask,name='mask'),
             onnx.numpy_helper.from_array(np.array(fill,dtype=np.float16),name='fill')]
  outputs=[vi('y')]+([vi('extra')] if mode=='extra_consumer' else [])
  model=h.make_model(h.make_graph(nodes,'mask_fixture',[vi(x) for x in ('q','k','v')],outputs,initializer=constants),
                     opset_imports=[h.make_opsetid('',20)])
  raw=model.SerializeToString()
  source=tmp_path/'source.onnx'
  source.write_bytes(raw)
  limits=dict(case='attention',elements=p.MAX_ELEMENTS,weights=p.MAX_WEIGHT_ELEMENTS,
              macs=p.MAX_MACS,model_bytes=p.MAX_MODEL_BYTES)
  proc=subprocess.run([sys.executable,'-I','-B','-c',resident.CPU_WORKER,str(source),str(tmp_path),
                       str(len(raw)),hashlib.sha256(raw).hexdigest(),json.dumps(limits)],
                      capture_output=True,text=True,timeout=60)
  if mode not in ('negative_inf','finite'):
    assert proc.returncode!=0
    assert 'No eligible connected region' in proc.stderr or 'Fully masked attention row' in proc.stderr
    return
  assert proc.returncode==0,proc.stderr
  meta=json.loads(proc.stdout)
  plan=json.loads((tmp_path/'resident-plan.json').read_text())
  assert resident.valid_plan('attention',meta,plan)
  assert meta['mask_policy']==resident.MASK_POLICY
  assert source.read_bytes()==raw
  if mode=='finite':
    assert meta['mask_contracts']=={}
    return
  c=meta['mask_contracts']['masked_fill']
  assert c['constant']=='fill' and c['condition']=='mask' and c['score']=='b'
  assert c['mask_when_true'] is True and c['softmax_output']=='d'
  for pattern in resident.PATTERNS:
    assert meta['mask_counts'][pattern]=={'masked_fill':2}
    values=np.fromfile(tmp_path/plan['patterns'][pattern]['outputs']['masked_fill']['file'],dtype='<f4').reshape(1,2,2)
    assert np.array_equal(np.isneginf(values),mask[None])
    probs=np.fromfile(tmp_path/plan['patterns'][pattern]['outputs']['d']['file'],dtype='<f4').reshape(1,2,2)
    assert np.isfinite(probs).all() and (probs[mask[None]]==0).all()
  gpu=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
           region_sha256=meta['files']['region.onnx']['sha256'],warmups=resident.WARMUPS,samples=resident.SAMPLES,load_ms=1.,
           patterns={pattern:dict(compute_mean_ms=2.,compute_min_ms=1.,compute_max_ms=3.,readback_mean_ms=4.,
                     outputs={s['name']:dict(elements=math.prod(s['shape']),outside_tolerance=0,
                                   exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.) for s in meta['outputs']})
                     for pattern in resident.PATTERNS})
  for row in gpu['patterns'].values():
    row['outputs']['masked_fill'].update(mask_expected=14,mask_matched=14,mask_mismatch=0,softmax_mask_nonzero=0)
  row=dict(state='resident_region_passed',reference=meta,plan=plan,gpu=gpu)
  assert resident.passed('attention',row)
  bad=copy.deepcopy(row)
  bad['gpu']['patterns']['original']['outputs']['masked_fill'].update(mask_matched=13,mask_mismatch=1)
  assert resident.valid_report(meta,bad['gpu'])
  assert not resident.passed('attention',bad)
  bad=copy.deepcopy(row)
  bad['gpu']['patterns']['shifted']['outputs']['masked_fill']['softmax_mask_nonzero']=1
  assert not resident.passed('attention',bad)
  bad=copy.deepcopy(row)
  del bad['gpu']['patterns']['varied']['outputs']['masked_fill']['mask_expected']
  assert not resident.valid_report(meta,bad['gpu'])
  bad=copy.deepcopy(row)
  bad['reference']['mask_contracts']['masked_fill']['softmax_index']=1
  assert not resident.valid_plan('attention',bad['reference'],plan)


def test_mask_worker_syntax_and_narrow_gpu_allowance():
  compile(resident.CPU_WORKER,'<masked-cpu>','exec')
  compile(resident.GPU_WORKER,'<masked-gpu>','exec')
  assert resident.RECEIPT!=resident.LEGACY_RECEIPT
  assert 'CPU mask locations differ from original Where condition' in resident.CPU_WORKER
  assert 'NaN or positive infinity in GPU mask' in resident.GPU_WORKER
  assert "m['mask_mismatch']+=1" in resident.GPU_WORKER
  assert "metrics[name]['softmax_mask_nonzero']" in resident.GPU_WORKER
