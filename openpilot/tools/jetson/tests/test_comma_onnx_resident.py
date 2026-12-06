import copy
import hashlib
import json
import math
import subprocess
import sys

import pytest

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as resident


def test_worker_syntax_and_receipt_gate():
  compile(resident.CPU_WORKER,'<resident-cpu>','exec')
  compile(resident.GPU_WORKER,'<resident-gpu>','exec')
  assert 'resident-plan.json' in resident.CPU_WORKER
  assert 'contains_region8' in resident.CPU_WORKER
  assert 'def execute(feeds):' in resident.GPU_WORKER
  assert not resident.rounding_ready({})
  assert not resident.rounding_ready({'state':'rounding_diagnosed','candidate_region8_parity':True})
  assert not resident.valid_plan('region8',{},{})


def fixture():
  files={}
  def add(name,size):
    files[name]=dict(nbytes=size,sha256='a'*64)
  add('region.onnx',128)
  names=['q','k','v']
  outputs=['a','b','c','d','y']
  def spec(name,file):
    add(file,16)
    return dict(name=name,file=file,shape=[1,2,2],dtype='FLOAT16')
  ins=[spec(name,f'input-{i}.f32') for i,name in enumerate(names)]
  outs=[spec(name,f'output-{i}.f32') for i,name in enumerate(outputs)]
  meta=dict(case='attention',indices=list(range(218,223)),operations=['MatMul','Mul','Where','Softmax','MatMul'],
            inputs=ins,outputs=outs,aggregate_elements=32,estimated_macs=16,files=files)
  add('segment-1.onnx',128)
  plan=[dict(kind='wide_matmul',indices=[218],inputs=['q','k'],outputs=['a']),
        dict(kind='native',indices=[219,220,221],inputs=['a'],outputs=['b','c','d'],file='segment-1.onnx'),
        dict(kind='wide_matmul',indices=[222],inputs=['d','v'],outputs=['y'])]
  patterns={}
  for pattern in resident.PATTERNS:
    row={}
    for role,specs in (('inputs',ins),('outputs',outs)):
      row[role]={}
      for j,s in enumerate(specs):
        file=f'{pattern}-{role[:-1]}-{j}.f32'
        add(file,16)
        row[role][s['name']]=dict(file=file,shape=s['shape'],dtype=s['dtype'])
    patterns[pattern]=row
  return meta,dict(plan=plan,patterns=patterns)


def test_plan_and_report_fail_closed():
  meta,data=fixture()
  assert resident.valid_plan('attention',meta,data)
  bad=copy.deepcopy(data)
  bad['plan'][0]['inputs']=['q','y']
  assert not resident.valid_plan('attention',meta,bad)
  bad=copy.deepcopy(data)
  bad['plan'][1]['indices']=[220,219,221]
  assert not resident.valid_plan('attention',meta,bad)
  bad=copy.deepcopy(meta)
  bad['files']['original-input-0.f32']['sha256']='b'*64
  assert not resident.valid_plan('attention',bad,data)
  gpu=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
           region_sha256='a'*64,warmups=resident.WARMUPS,samples=resident.SAMPLES,load_ms=1.,
           patterns={pattern:dict(compute_mean_ms=2.,compute_min_ms=1.,compute_max_ms=3.,readback_mean_ms=4.,
                     outputs={s['name']:dict(elements=math.prod(s['shape']),outside_tolerance=0,
                                   exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.) for s in meta['outputs']})
                     for pattern in resident.PATTERNS})
  row=dict(state='resident_region_passed',reference=meta,plan=data,gpu=gpu)
  assert resident.passed('attention',row)
  gpu['patterns']['varied']['outputs']['y'].update(outside_tolerance=1,exact_mismatch=1,
                                                max_abs_error=.25,max_tolerance_ratio=2.)
  assert resident.valid_report(meta,gpu)
  assert not resident.passed('attention',row)
  del gpu['patterns']['varied']['outputs']['a']
  assert not resident.valid_report(meta,gpu)


def test_cpu_worker_builds_original_attention_segments(tmp_path):
  onnx=pytest.importorskip('onnx')
  np=pytest.importorskip('numpy')
  if onnx.__version__!='1.23.0':
    pytest.skip('Pinned CPU reference version required')
  h=onnx.helper
  def vi(name): return h.make_tensor_value_info(name,onnx.TensorProto.FLOAT16,[1,2,2])
  nodes=[h.make_node('MatMul',['q','k'],['a']),
         h.make_node('Mul',['a','scale'],['b']),
         h.make_node('Add',['b','bias'],['c']),
         h.make_node('Softmax',['c'],['d'],axis=-1),
         h.make_node('MatMul',['d','v'],['y'])]
  weights=[onnx.numpy_helper.from_array(np.array([.5],dtype=np.float16),name='scale'),
           onnx.numpy_helper.from_array(np.array([.1],dtype=np.float16),name='bias')]
  model=h.make_model(h.make_graph(nodes,'fixture',[vi(x) for x in ('q','k','v')],[vi('y')],initializer=weights),
                     opset_imports=[h.make_opsetid('',20)])
  raw=model.SerializeToString()
  source=tmp_path/'source.onnx'
  source.write_bytes(raw)
  limits=dict(case='attention',elements=p.MAX_ELEMENTS,weights=p.MAX_WEIGHT_ELEMENTS,
              macs=p.MAX_MACS,model_bytes=p.MAX_MODEL_BYTES)
  proc=subprocess.run([sys.executable,'-I','-B','-c',resident.CPU_WORKER,str(source),str(tmp_path),
                       str(len(raw)),hashlib.sha256(raw).hexdigest(),json.dumps(limits)],
                      capture_output=True,text=True,timeout=60,check=True)
  meta=json.loads(proc.stdout)
  data=json.loads((tmp_path/'resident-plan.json').read_text())
  assert resident.valid_plan('attention',meta,data)
  assert [x['kind'] for x in data['plan']]==['wide_matmul','native','wide_matmul']
  original=onnx.load(tmp_path/'region.onnx',load_external_data=False)
  segment=onnx.load(tmp_path/'segment-1.onnx',load_external_data=False)
  assert [n.SerializeToString() for n in original.graph.node]==[n.SerializeToString() for n in nodes]
  assert [n.SerializeToString() for n in segment.graph.node]==[n.SerializeToString() for n in nodes[1:4]]
  assert source.read_bytes()==raw
