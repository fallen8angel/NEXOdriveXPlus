"""Disconnected bench diagnosis of exact region8 Q/K normalization and MatMul.
Never changes pinned Tinygrad, model, production graph, or parity tolerances.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from openpilot.tools.jetson import comma_onnx_partial as p

RECEIPT = 'nexo-comma-onnx-precision.json'
SCOPE = 'pinned_onnx_region8_precision_synthetic_only'
INDICES = list(range(211,219))
OPS = ['Split','Squeeze','Squeeze','Squeeze','LayerNormalization','LayerNormalization','Transpose','MatMul']
EXPECTED_REGION_SHA = 'e5aa0119dcc03c6a7a2de7ba538bfc8c32db22bb781e82e05536d9940942b046'
NAMES = ('layer_norm_6','layer_norm_7','transpose_2','matmul')
CASES = ('original_graph','native_cpu_inputs','fp32_cpu_inputs','native_gpu_inputs',
         'fp32_gpu_inputs','native_gpu_same_input','fp32_gpu_same_input',
         'fp32_norm_q','fp32_norm_k','fp32_norm_native_matmul','fp32_norm_fp32_matmul',
         'independent_cpu_reference')


def mismatch_ready(receipt):
  if not isinstance(receipt,dict): return False
  if (receipt.get('state')!='region_suite_incomplete' or receipt.get('scope')!=p.REGION_SCOPE
      or receipt.get('source_commit')!=p.COMMA_COMMIT or receipt.get('sha256')!=p.COMMA_SHA
      or receipt.get('nbytes')!=p.COMMA_BYTES or receipt.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or receipt.get('model_identity_verified') is not True or receipt.get('region_parity_verified') is not False
      or any(receipt.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))):
    return False
  rows=receipt.get('cases')
  if not isinstance(rows,dict) or not p.region_passed('region4',rows.get('region4')): return False
  row=rows.get('region8')
  if not isinstance(row,dict) or row.get('state')!='region_parity_mismatch': return False
  meta,gpu=row.get('reference'),row.get('gpu')
  if not p.region_gpu('region8',meta,gpu): return False
  if meta['indices']!=INDICES or meta['operations']!=OPS or meta['files']['region.onnx']['sha256']!=EXPECTED_REGION_SHA: return False
  metrics=gpu['outputs']
  return ('matmul' in metrics and metrics['matmul']['outside_tolerance']>0
          and all(v['outside_tolerance']==0 for k,v in metrics.items() if k!='matmul'))


# Build the same exact fixture and separately export only the two original
# LayerNormalization scale/bias tensors for a controlled FP32 comparison.
CPU_WORKER = p.REGION_CPU_WORKER.replace('print(json.dumps(dict(case=selector,',r"""
if indices!=list(range(211,219)) or [graph.node[i].op_type for i in indices]!=
  ['Split','Squeeze','Squeeze','Squeeze','LayerNormalization','LayerNormalization','Transpose','MatMul']:
  raise ValueError('Expected exact region8 node sequence')
extra = {}
for label,i,name in [('q',215,'layer_norm_6'),('k',216,'layer_norm_7')]:
  n=graph.node[i]
  if list(n.output)!=[name] or len(n.input)!=3 or shapes[n.input[0]]!=(1,8,9,64):
    raise ValueError('Unexpected normalization contract')
  attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
  axis=attrs.get('axis',-1)
  epsilon=attrs.get('epsilon',1e-5)
  if axis not in (-1,3) or attrs.get('stash_type',1)!=1 or not 0<epsilon<=0.01:
    raise ValueError('Unsupported LayerNormalization attributes')
  entry=dict(input=n.input[0],output=name,epsilon=epsilon,files={})
  for role,key in [('scale',n.input[1]),('bias',n.input[2])]:
    t=initializers[key]
    v=numpy_helper.to_array(t)
    if t.data_type!=onnx.TensorProto.FLOAT16 or v.shape!=(64,) or not np.isfinite(v).all():
      raise ValueError('Unexpected original normalization weights')
    filename='precision-'+label+'-'+role+'.f32'
    data=v.astype('<f4').tobytes()
    with (stage/filename).open('xb') as f: f.write(data)
    entry['files'][role]=dict(file=filename,nbytes=len(data),sha256=hashlib.sha256(data).hexdigest())
  extra[label]=entry
if list(graph.node[217].input)!=['layer_norm_7'] or list(graph.node[218].input)!=['layer_norm_6','transpose_2']:
  raise ValueError('Unexpected original Q/K MatMul wiring')
if list(graph.node[218].output)!=['matmul']:
  raise ValueError('Unexpected MatMul output')
(stage/'precision-extra.json').write_text(json.dumps(extra))
print(json.dumps(dict(case=selector,""").replace("if indices!=list(range(211,219)) or [graph.node[i].op_type for i in indices]!=\n  [","if indices!=list(range(211,219)) or [graph.node[i].op_type for i in indices]!=[")

# Exact original GPU graph first; isolate the same operation using CPU and GPU
# boundary tensors. FP32 variants are temporary diagnostic tensors only.
GPU_WORKER = p.REGION_GPU_WORKER.split('metrics={',1)[0] + r"""
import struct
extra=json.loads((stage/'precision-extra.json').read_text())
reference={s['name']:v for s,v in outputs}
specs={s['name']:s for s,_ in outputs}
if set(extra)!= {'q','k'}: raise ValueError('Missing normalization fixtures')
def tensor(values,shape,dtype=dtypes.float16):
  return Tensor(values,device='CUDA',dtype=dtype).reshape(tuple(shape))
def read(z,shape):
  z=z.realize()
  if z.device!='CUDA' or z.dtype!=dtypes.float16 or tuple(z.shape)!=tuple(shape):
    raise ValueError('Unexpected diagnostic tensor contract')
  v=z.cast(dtypes.float32).reshape(-1).data().tolist()
  gpu.synchronize()
  if len(v)!=math.prod(shape) or not all(math.isfinite(x) for x in v):
    raise ValueError('Nonfinite diagnostic output')
  return v
def compare(a,b):
  if len(a)!=len(b) or not a: raise ValueError('Invalid comparison length')
  delta=[abs(x-y) for x,y in zip(a,b,strict=True)]
  ratios=[d/(half_atol+half_rtol*abs(y)) for d,y in zip(delta,b,strict=True)]
  if not all(math.isfinite(x) for x in ratios): raise ValueError('Nonfinite comparison')
  return dict(elements=len(a),outside_tolerance=sum(x>1 for x in ratios),
              max_abs_error=max(delta),max_tolerance_ratio=max(ratios))
def half(v):
  return struct.unpack('<e',struct.pack('<e',v))[0]
# Independent high precision dot-product reference, rounded once to FP16.
def dot_ref(q,k):
  if len(q)!=4608 or len(k)!=4608: raise ValueError('Expected [1,8,9,64] operands')
  return [half(math.fsum(q[(h*9+i)*64+c]*k[(h*9+j)*64+c] for c in range(64)))
          for h in range(8) for i in range(9) for j in range(9)]
shape=(1,8,9,64); outshape=(1,8,9,9)
def product(q,k,wide):
  a,b=tensor(q,shape),tensor(k,shape)
  if wide: a,b=a.cast(dtypes.float32),b.cast(dtypes.float32)
  z=a.matmul(b.transpose(-1,-2))
  if wide: z=z.cast(dtypes.float16)
  return read(z,outshape)
def norm(label,actual):
  e=extra[label]
  def weight(role):
    info=e['files'][role]
    data=(stage/info['file']).read_bytes()
    if len(data)!=info['nbytes'] or hashlib.sha256(data).hexdigest()!=info['sha256']:
      raise ValueError('Normalization fixture identity mismatch')
    v=array.array('f'); v.frombytes(data)
    if sys.byteorder!='little': v.byteswap()
    return tensor(v.tolist(),(64,),dtypes.float32)
  x=tensor(read(actual[e['input']],shape),shape,dtypes.float32)
  centered=x-x.mean(axis=-1,keepdim=True)
  var=(centered*centered).mean(axis=-1,keepdim=True)
  z=(centered*(var+e['epsilon']).rsqrt()*weight('scale')+weight('bias')).cast(dtypes.float16)
  return read(z,shape)
feeds={s['name']:tensor(v,s['shape'],dtype_map[s['dtype']]) for s,v in inputs}
actual=runner(feeds)
q=read(actual['layer_norm_6'],shape); k=read(actual['layer_norm_7'],shape)
original=read(actual['matmul'],outshape)
cq,ck=reference['layer_norm_6'],reference['layer_norm_7']
expected=reference['matmul']
cpu_native=product(cq,ck,False); cpu_wide=product(cq,ck,True)
gpu_native=product(q,k,False); gpu_wide=product(q,k,True)
same_gpu_ref=dot_ref(q,k)
nq,nk=norm('q',actual),norm('k',actual)
rows=dict(original_graph=compare(original,expected),
          native_cpu_inputs=compare(cpu_native,expected),fp32_cpu_inputs=compare(cpu_wide,expected),
          native_gpu_inputs=compare(gpu_native,expected),fp32_gpu_inputs=compare(gpu_wide,expected),
          native_gpu_same_input=compare(gpu_native,same_gpu_ref),
          fp32_gpu_same_input=compare(gpu_wide,same_gpu_ref),
          fp32_norm_q=compare(nq,cq),fp32_norm_k=compare(nk,ck),
          fp32_norm_native_matmul=compare(product(nq,nk,False),expected),
          fp32_norm_fp32_matmul=compare(product(nq,nk,True),expected),
          independent_cpu_reference=compare(dot_ref(cq,ck),expected))
print(json.dumps(dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
  region_sha256=meta['files']['region.onnx']['sha256'],atol=half_atol,rtol=half_rtol,
  diagnostic_samples=1,cases=rows)))
"""


def valid_report(value):
  if not isinstance(value,dict): return False
  expected=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                region_sha256=EXPECTED_REGION_SHA,atol=p.FP16_ATOL,rtol=p.FP16_RTOL,diagnostic_samples=1)
  if any(value.get(k)!=v for k,v in expected.items()): return False
  rows=value.get('cases')
  if not isinstance(rows,dict) or set(rows)!=set(CASES): return False
  for name,row in rows.items():
    elements=4608 if name in ('fp32_norm_q','fp32_norm_k') else 648
    if not isinstance(row,dict) or row.get('elements')!=elements: return False
    n=row.get('outside_tolerance')
    if type(n) is not int or not 0<=n<=elements: return False
    if any(type(row.get(k)) not in (int,float) or not math.isfinite(row[k]) or row[k]<0
           for k in ('max_abs_error','max_tolerance_ratio')): return False
    if (n==0)!=(row['max_tolerance_ratio']<=1.): return False
  return True


def run(target,stage,python,source,check,result,previous):
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory,stderr_tail
  if not mismatch_ready(previous): raise ValueError('Exact region8 mismatch receipt required')
  limits=dict(case='region8',elements=p.MAX_ELEMENTS,weights=p.MAX_WEIGHT_ELEMENTS,macs=p.MAX_MACS,model_bytes=p.MAX_MODEL_BYTES)
  report=stage/'region-reference.json'
  run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(stage),str(p.COMMA_BYTES),p.COMMA_SHA,
             json.dumps(limits)],report,stage,check,max_bytes=65536)
  meta=json.loads(report.read_text())
  old=previous['cases']['region8']['reference']
  if not p.region_reference('region8',meta) or meta['indices']!=INDICES or meta['operations']!=OPS or meta['files']!=old['files']:
    raise ValueError('Exact prior region fixture not reproduced')
  extra_path=stage/'precision-extra.json'
  if extra_path.is_symlink() or not extra_path.is_file() or not 0<extra_path.stat().st_size<=8192:
    raise ValueError('Missing bounded normalization metadata')
  extra=json.loads(extra_path.read_text())
  if set(extra)!= {'q','k'}: raise ValueError('Missing Q/K normalization evidence')
  fixtures=dict(meta['files'])
  for label,e in extra.items():
    if set(e['files'])!= {'scale','bias'}: raise ValueError('Missing normalization weights')
    for role,info in e['files'].items():
      filename=f'precision-{label}-{role}.f32'
      if info.get('file')!=filename or info.get('nbytes')!=256: raise ValueError('Invalid normalization fixture')
      fixtures[filename]=info
  for name,info in fixtures.items():
    f=stage/name
    if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['nbytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=info['sha256']:
      raise ValueError('Precision fixture identity mismatch')
  result['exact_region_reproduced']=True
  result['region_indices']=INDICES
  result['region_sha256']=EXPECTED_REGION_SHA
  result['previous_mismatch']=previous['cases']['region8']['gpu']['outputs']['matmul']
  archive=stage/'source.tar'
  run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',p.TINYGRAD_COMMIT,'tinygrad'],archive,stage,check)
  extract_source(archive,stage)
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang required')
  output=stage/'precision-gpu.json'
  run_child([str(python),'-I','-B','-S','-c',GPU_WORKER,str(stage),str(p.WARMUPS),str(p.SAMPLES),
             str(p.ATOL),str(p.RTOL),str(p.FP16_ATOL),str(p.FP16_RTOL)],output,stage,check,
            max_bytes=65536,profile='host-clang',clang=clang)
  result['worker_stderr_tail']=stderr_tail(stage/'precision-gpu.json.stderr')
  value=json.loads(output.read_text())
  if not valid_report(value): raise ValueError('Invalid precision evidence')
  check()
  result.update(state='precision_diagnosed',diagnostic_complete=True,precision=value,
                original_mismatch_reproduced=value['cases']['original_graph']['outside_tolerance']>0)
