"""Offline single-node trial using exact pinned model weights and synthetic tensors."""
from __future__ import annotations

import hashlib
import json
import math

from openpilot.tools.jetson.comma_research_audit import COMMA_COMMIT, COMMA_SHA, COMMA_BYTES, TINYGRAD_COMMIT, safety

RECEIPT = 'nexo-comma-onnx-partial.json'
SUITE_RECEIPT = 'nexo-comma-onnx-suite.json'
SUITE_CASES = ('Conv','Gemm','MatMul','Gelu','Softmax','LayerNormalization','connected')
MAX_ELEMENTS = 262144
MAX_WEIGHT_ELEMENTS = 1048576
MAX_MACS = 32000000
MAX_MODEL_BYTES = 8 * 1024**2
ATOL, RTOL = 1e-4, 1e-3
FP16_ATOL, FP16_RTOL = 4e-3, 4e-3
DIAGNOSTIC_LIMIT = 524288
WARMUPS, SAMPLES = 2, 5


def audit_ready(receipt):
  if not isinstance(receipt, dict):
    return False
  if (receipt.get('state') != 'onnx_registry_audited'
      or receipt.get('scope') != 'pinned_onnx_structure_registry_only'
      or receipt.get('source_commit') != COMMA_COMMIT or receipt.get('sha256') != COMMA_SHA
      or receipt.get('nbytes') != COMMA_BYTES or receipt.get('pinned_tinygrad_commit') != TINYGRAD_COMMIT
      or any(receipt.get(k) is not True for k in ('model_identity_verified', 'onnx_contract_verified',
                                                 'registry_checked', 'all_operators_registered'))
      or any(receipt.get(k) is not False for k in (*safety(), 'whole_model_verified', 'backend_compatibility_verified'))
      or receipt.get('unregistered_operators') != []):
    return False
  c = receipt.get('contract')
  return (isinstance(c, dict) and c.get('node_count') == 440 and c.get('original_node_count') == 440
          and c.get('initializer_count') == 351 and c.get('training_info_count') == 0
          and c.get('original_local_calls') == [] and c.get('original_checker_passed') is True
          and c.get('expanded_checker_passed') is True and c.get('registry_graph_ready') is True
          and receipt.get('operator_kinds') == receipt.get('registered_operator_kinds') == 26)


# This independent CPU child uses ONNX's reference implementation, not Tinygrad.
# Select one bounded actual operation or a directly connected two-node block.
# Keep original initializers, attributes, shapes and precision.
# It is isolated from all camera/vehicle inputs and does not execute the full model.
CPU_WORKER = r"""
import hashlib, json, math, pathlib, sys, time
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
from onnx.reference import ReferenceEvaluator
from onnx.external_data_helper import uses_external_data
source, stage = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
raw = source.read_bytes()
if len(raw) != int(sys.argv[3]) or hashlib.sha256(raw).hexdigest() != sys.argv[4]:
  raise ValueError('Pinned source identity mismatch')
model = onnx.load_model_from_string(raw)
del raw
if model.training_info or len(model.graph.node) > 50000:
  raise ValueError('Unexpected source graph')
onnx.checker.check_model(model, full_check=True)
inferred = shape_inference.infer_shapes(model, strict_mode=True)
graph = inferred.graph
initializers = {t.name:t for t in graph.initializer}
from collections import Counter
types, shapes = {}, {}
for v in (*graph.input,*graph.value_info,*graph.output):
  if not v.type.HasField('tensor_type'): continue
  t = v.type.tensor_type
  types[v.name] = t.elem_type
  if not t.HasField('shape'): continue
  dims = tuple(d.dim_value for d in t.shape.dim)
  if dims and all(d > 0 for d in dims): shapes[v.name] = dims
for t in graph.initializer:
  types[t.name] = t.data_type
  shapes[t.name] = tuple(t.dims)
producers = {out:(i,n) for i,n in enumerate(graph.node) for out in n.output if out}
limits = json.loads(sys.argv[5])
candidates, rows = [], []
allowed = (onnx.TensorProto.FLOAT,onnx.TensorProto.FLOAT16)
def dtype_name(value):
  return onnx.TensorProto.DataType.Name(value) if value is not None else 'UNKNOWN'
def trace(name):
  # Only direct initializers, or a single standard Cast/Transpose with
  # initializer input, are supported. Preserve that exact producer node.
  if name in initializers:
    return initializers[name], None
  producer = producers.get(name)
  if producer is None: return None, None
  i,p = producer
  if (p.domain not in ('','ai.onnx') or p.overload or p.op_type not in ('Cast','Transpose')
      or len(p.input)!=1 or len(p.output)!=1 or p.input[0] not in initializers):
    return None,None
  return initializers[p.input[0]],i
def describe(name):
  p = producers.get(name)
  t,idx = trace(name)
  return dict(name=name,dtype=dtype_name(types.get(name)),shape=shapes.get(name),
              producer='initializer' if name in initializers else (p[1].op_type if p else 'graph_input_or_unknown'),
              source_initializer=t.name if t is not None else None,
              source_dtype=dtype_name(t.data_type) if t is not None else None,
              source_shape=list(t.dims) if t is not None else None,producer_index=idx)
for index,n in enumerate(graph.node):
  if n.op_type not in ('Conv','Gemm','MatMul'): continue
  row = dict(index=index,op=n.op_type,inputs=[describe(x) for x in n.input if x],
             outputs=[describe(x) for x in n.output if x])
  reasons = []
  if n.domain not in ('','ai.onnx') or n.overload: reasons.append('nonstandard_domain_or_overload')
  names = list(n.input)
  if len(names)==3 and not names[-1] and n.op_type in ('Conv','Gemm'): names.pop()
  if len(names) not in ((2,) if n.op_type=='MatMul' else (2,3)) or len(n.output)!=1 or not all(names):
    reasons.append('input_output_arity')
  if reasons:
    row['reasons']=reasons; rows.append(row); continue
  a, y, w = shapes.get(names[0]),shapes.get(n.output[0]),shapes.get(names[1])
  dtype = types.get(names[0])
  if names[0] in initializers: reasons.append('activation_is_initializer')
  if not a or not y or not w: reasons.append('unknown_static_shape')
  if dtype not in allowed or any(types.get(x)!=dtype for x in (*names,n.output[0])):
    reasons.append('unsupported_or_mixed_activation_dtype')
  traced = [trace(x) for x in names[1:]]
  constants = [t for t,_ in traced]
  producer_indices = sorted({i for _,i in traced if i is not None})
  if any(t is None for t in constants):
    reasons.append('weight_not_direct_or_single_cast_transpose')
  elif any(t.data_type not in allowed or uses_external_data(t) or t.external_data for t in constants):
    reasons.append('unsupported_or_external_weight')
  elif sum(math.prod(t.dims) for t in constants)>limits['weights']:
    reasons.append('weight_elements_limit')
  macs = None
  if a and y and w:
    if max(math.prod(a),math.prod(y))>limits['elements']: reasons.append('activation_elements_limit')
    if n.op_type=='Conv':
      if len(a)!=4 or len(y)!=4 or len(w)!=4: reasons.append('unsupported_conv_rank')
      else: macs = math.prod(y)*math.prod(w[1:])
    elif n.op_type=='Gemm':
      if len(a)!=2 or len(y)!=2 or len(w)!=2: reasons.append('unsupported_gemm_rank')
      else:
        trans_a = next((int(attr.i) for attr in n.attribute if attr.name=='transA'),0)
        macs = math.prod(y)*a[0 if trans_a else 1]
    else:
      if not 2<=len(a)<=4 or len(w)!=2 or len(y)!=len(a): reasons.append('unsupported_matmul_rank')
      else: macs = math.prod(y)*a[-1]
    if macs is not None and not 0<macs<=limits['macs']: reasons.append('macs_limit')
  row.update(reasons=reasons,estimated_macs=macs)
  rows.append(row)
  if not reasons and macs is not None:
    candidates.append((macs,index,a,y,constants,producer_indices,dtype))
diagnostics = dict(node_count=len(graph.node),initializer_count=len(graph.initializer),
                   operator_counts=dict(Counter(n.op_type for n in graph.node)),
                   initializer_dtypes=dict(Counter(dtype_name(t.data_type) for t in graph.initializer)),
                   activation_dtypes=dict(Counter(dtype_name(t) for t in types.values())),
                   candidate_count=len(rows),eligible_candidates=len(candidates),
                   rejection_counts=dict(Counter(reason for row in rows for reason in row['reasons'])),
                   candidates=rows)
with (stage/'candidate-diagnostics.json').open('x') as f:
  json.dump(diagnostics,f,separators=(',',':'))
selector = limits.get('case','default')
if selector not in ('default','Conv','Gemm','MatMul','Gelu','Softmax','LayerNormalization','connected'):
  raise ValueError('Unknown offline trial case')
# For the connected case, follow an actual activation edge, not an
# artificial concatenation. Use only a simple shape-preserving unary
# successor so no second synthetic input or guessed shape is needed.
if selector == 'connected':
  options = []
  for candidate in candidates:
    macs,index,a,y,constants,producer_indices,dtype = candidate
    head = graph.node[index]
    for j,n in enumerate(graph.node[index+1:],index+1):
      if (n.domain in ('','ai.onnx') and not n.overload and n.op_type in ('Gelu','Relu','Sigmoid')
          and list(n.input)==[head.output[0]] and len(n.output)==1
          and shapes.get(n.output[0])==y and types.get(n.output[0])==dtype
          and math.prod(a)+2*math.prod(y)<=limits['elements']):
        options.append((candidate,j))
  if not options: raise ValueError('No bounded actual weighted-to-activation edge')
  chosen,tail = min(options,key=lambda v:(v[0][0],v[0][1],v[1]))
  macs,index,a,y,constants,producer_indices,dtype = chosen
  selected = [index,tail]
elif selector in ('Gelu','Softmax','LayerNormalization'):
  options = []
  for index,n in enumerate(graph.node):
    if n.domain not in ('','ai.onnx') or n.overload or n.op_type!=selector: continue
    if len(n.output)!=1 or not n.output[0] or not n.input or not n.input[0]: continue
    if selector=='LayerNormalization':
      if len(n.input) not in (2,3) or not all(n.input): continue
      constants = [initializers.get(x) for x in n.input[1:]]
      if any(t is None or uses_external_data(t) or t.external_data for t in constants): continue
      if sum(math.prod(t.dims) for t in constants)>limits['weights']: continue
    else:
      if len(n.input)!=1: continue
      constants = []
    a,y = shapes.get(n.input[0]),shapes.get(n.output[0])
    dtype = types.get(n.input[0])
    if (not a or a!=y or not 1<=len(a)<=4 or dtype not in allowed or types.get(n.output[0])!=dtype
        or n.input[0] in initializers or any(t.data_type!=dtype for t in constants)
        or 2*math.prod(a)>limits['elements']): continue
    options.append((math.prod(a),index,a,y,constants,dtype))
  if not options: raise ValueError('No bounded actual '+selector+' candidate')
  _,index,a,y,constants,dtype = min(options,key=lambda v:(v[0],v[1]))
  macs,producer_indices,selected = 0,[],[index]
else:
  options = [v for v in candidates if selector=='default' or graph.node[v[1]].op_type==selector]
  if not options:
    raise ValueError('No bounded supported '+selector+' candidate; inspect candidate diagnostics')
  macs,index,a,y,constants,producer_indices,dtype = min(options,key=lambda v:(v[0],v[1]))
  selected = [index]
node, last = graph.node[selected[0]], graph.node[selected[-1]]
# Keep exact original initializer bytes and original node attributes.
constants = list({t.name:t for t in constants}.values())
nodes = [graph.node[i] for i in sorted(set(producer_indices+selected))]
sub = helper.make_model(helper.make_graph(nodes,'offline_bounded_region',
  [helper.make_tensor_value_info(node.input[0],dtype,a)],
  [helper.make_tensor_value_info(last.output[0],dtype,y)],
  initializer=constants),opset_imports=list(model.opset_import),ir_version=model.ir_version)
onnx.checker.check_model(sub,full_check=True)
serialized = sub.SerializeToString()
if len(serialized)>limits['model_bytes']: raise ValueError('Partial model exceeds byte limit')
np_dtype = np.float32 if dtype==onnx.TensorProto.FLOAT else np.float16
x = (((np.arange(math.prod(a),dtype=np.int32)*7)%31-15)/32).astype(np_dtype).reshape(a)
start = time.perf_counter()
values = ReferenceEvaluator(sub).run([last.output[0]],{node.input[0]:x})
elapsed = (time.perf_counter()-start)*1000
out = values[0]
if out.dtype!=np_dtype or out.shape!=y or not np.isfinite(out).all():
  raise ValueError('CPU reference output shape/dtype/finite check failed')
if not np.any(out): raise ValueError('Degenerate all-zero CPU reference')
files = {'partial.onnx':serialized,'input.f32':x.astype('<f4',copy=False).tobytes(),
         'reference.f32':out.astype('<f4',copy=False).tobytes()}
for name,data in files.items():
  with (stage/name).open('xb') as f: f.write(data)
print(json.dumps(dict(operation=node.op_type,node_index=index,node_name=node.name,
  input_name=node.input[0],output_name=last.output[0],input_shape=a,output_shape=y,
  selected_node_indices=selected,selected_operations=[graph.node[i].op_type for i in selected],case=selector,
  weight_shapes=[list(t.dims) for t in constants],weight_names=[t.name for t in constants],
  weight_proto_sha256=[hashlib.sha256(t.SerializeToString()).hexdigest() for t in constants],
  estimated_macs=macs,eligible_candidates=len(candidates),dtype=dtype_name(dtype),
  weight_producer_indices=producer_indices,
  cpu_reference_ms=elapsed,reference_nonzero=int(np.count_nonzero(out)),
  onnx_version=onnx.__version__,files={n:dict(nbytes=len(d),sha256=hashlib.sha256(d).hexdigest()) for n,d in files.items()})))
"""

GPU_WORKER = r"""
import array, hashlib, json, math, pathlib, sys, time
stage = pathlib.Path(sys.argv[1])
meta = json.loads((stage/'partial-reference.json').read_text())
sys.path.insert(0,str(stage))
import tinygrad
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import HCQ_RUNTIME_DEV
from tinygrad.nn.onnx import OnnxRunner
if not pathlib.Path(tinygrad.__file__).resolve().is_relative_to(stage.resolve()):
  raise ValueError('Unexpected Tinygrad source')
gpu = Device['CUDA']
host, renderer = type(Device.renderer_for('CPU',HCQ_RUNTIME_DEV)).__name__,type(gpu.renderer).__name__
if host!='ClangRenderer' or renderer!='CUDARenderer' or gpu.arch!='sm_87':
  raise ValueError('Expected explicit Clang and Orin CUDA profile')
def verified(name):
  raw = (stage/name).read_bytes()
  info = meta['files'][name]
  if len(raw)!=info['nbytes'] or hashlib.sha256(raw).hexdigest()!=info['sha256']:
    raise ValueError('Partial fixture integrity mismatch')
  return raw
def floats(name):
  data = array.array('f')
  data.frombytes(verified(name))
  if sys.byteorder!='little': data.byteswap()
  return data.tolist()
verified('partial.onnx')
inputs, expected = floats('input.f32'), floats('reference.f32')
if len(inputs)!=math.prod(meta['input_shape']) or len(expected)!=math.prod(meta['output_shape']):
  raise ValueError('Fixture length mismatch')
if not all(math.isfinite(v) for v in expected+inputs):
  raise ValueError('Nonfinite fixture')
warmups,samples,atol,rtol = int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
dtype = {'FLOAT':dtypes.float32,'FLOAT16':dtypes.float16}[meta['dtype']]
print('phase=load_partial_model',file=sys.stderr,flush=True)
start = time.perf_counter()
runner = OnnxRunner(stage/'partial.onnx').to('CUDA')
gpu.synchronize()
load_ms = (time.perf_counter()-start)*1000
if set(runner.graph_inputs)!={meta['input_name']} or tuple(runner.graph_outputs)!=(meta['output_name'],):
  raise ValueError('Unexpected partial runner interface')
times, outside, max_abs, max_ratio = [],0,0.,0.
for i in range(warmups+samples):
  print('phase=partial_sample_'+str(i),file=sys.stderr,flush=True)
  start = time.perf_counter()
  x = Tensor(inputs,device='CUDA',dtype=dtype).reshape(tuple(meta['input_shape']))
  outputs = runner({meta['input_name']:x})
  z = outputs[meta['output_name']].realize()
  if z.device!='CUDA' or z.dtype!=dtype or tuple(z.shape)!=tuple(meta['output_shape']):
    raise ValueError('Unexpected GPU result contract')
  actual = z.cast(dtypes.float32).reshape(-1).data().tolist()
  gpu.synchronize()
  elapsed = (time.perf_counter()-start)*1000
  if len(actual)!=len(expected): raise ValueError('GPU result length mismatch')
  for got,want in zip(actual,expected,strict=True):
    if not math.isfinite(got): raise ValueError('Nonfinite GPU result')
    delta = abs(got-want)
    limit = atol+rtol*abs(want)
    outside += int(delta>limit)
    max_abs = max(max_abs,delta)
    max_ratio = max(max_ratio,delta/limit)
  if i>=warmups: times.append(elapsed)
print(json.dumps(dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
  partial_sha256=meta['files']['partial.onnx']['sha256'],elements=len(expected),
  warmups=warmups,samples=samples,atol=atol,rtol=rtol,outside_tolerance=outside,
  max_abs_error=max_abs,max_tolerance_ratio=max_ratio,load_ms=load_ms,
  mean_ms=sum(times)/len(times),min_ms=min(times),max_ms=max(times))))
"""


def valid_reference(meta):
  if not isinstance(meta, dict) or meta.get('operation') not in ('Conv','Gemm','MatMul','Gelu','Softmax','LayerNormalization') or meta.get('dtype') not in ('FLOAT','FLOAT16'):
    return False
  if type(meta.get('node_index')) is not int or not 0 <= meta['node_index'] < 440:
    return False
  for key in ('input_shape','output_shape'):
    shape = meta.get(key)
    if not isinstance(shape,list) or not 1 <= len(shape) <= 4 or any(type(d) is not int or d <= 0 for d in shape):
      return False
    if math.prod(shape)>MAX_ELEMENTS:
      return False
  if type(meta.get('estimated_macs')) is not int or not 0 <= meta['estimated_macs'] <= MAX_MACS:
    return False
  if (meta['estimated_macs']==0) != (meta['operation'] in ('Gelu','Softmax','LayerNormalization')):
    return False
  files = meta.get('files')
  if not isinstance(files,dict) or set(files) != {'partial.onnx','input.f32','reference.f32'}:
    return False
  for name, info in files.items():
    if not isinstance(info,dict) or type(info.get('nbytes')) is not int or not 0 < info['nbytes'] <= MAX_MODEL_BYTES:
      return False
    sha = info.get('sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
      return False
  return (files['input.f32']['nbytes']==4*math.prod(meta['input_shape'])
          and files['reference.f32']['nbytes']==4*math.prod(meta['output_shape'])
          and type(meta.get('reference_nonzero')) is int
          and 0 < meta['reference_nonzero'] <= math.prod(meta['output_shape']))


def valid_gpu(meta, value):
  if not valid_reference(meta) or not isinstance(value,dict):
    return False
  expected = dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                  partial_sha256=meta['files']['partial.onnx']['sha256'],elements=math.prod(meta['output_shape']),
                  warmups=WARMUPS,samples=SAMPLES,
                  atol=FP16_ATOL if meta['dtype']=='FLOAT16' else ATOL,
                  rtol=FP16_RTOL if meta['dtype']=='FLOAT16' else RTOL)
  if any(value.get(k)!=v for k,v in expected.items()):
    return False
  outside = value.get('outside_tolerance')
  if type(outside) is not int or not 0 <= outside <= expected['elements']*(WARMUPS+SAMPLES):
    return False
  for k in ('max_abs_error','max_tolerance_ratio','load_ms','mean_ms','min_ms','max_ms'):
    v = value.get(k)
    if type(v) not in (float,int) or not math.isfinite(v) or v<0:
      return False
  return value['min_ms']<=value['mean_ms']<=value['max_ms'] and ((outside==0)==(value['max_tolerance_ratio']<=1.0))


def run_trial(target, stage, python, source, check, result, *, case='default'):
  import sys
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child, extract_source, compiler_inventory, stderr_tail
  limits = dict(elements=MAX_ELEMENTS,weights=MAX_WEIGHT_ELEMENTS,macs=MAX_MACS,model_bytes=MAX_MODEL_BYTES,case=case)
  report = stage/'partial-reference.json'
  try:
    run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(stage),str(COMMA_BYTES),COMMA_SHA,
               json.dumps(limits)],report,stage,check,max_bytes=16384)
  finally:
    diagnostics = stage/'candidate-diagnostics.json'
    if diagnostics.is_file() and not diagnostics.is_symlink() and 0<diagnostics.stat().st_size<=DIAGNOSTIC_LIMIT:
      try:
        inventory = json.loads(diagnostics.read_text())
        if isinstance(inventory,dict) and inventory.get('node_count')==440:
          # Compact per-node evidence stays in the receipt. Avoid excessive
          # terminal output by retaining only the first rejection examples.
          rows = inventory.pop('candidates',[])
          inventory['rejection_examples'] = [r for r in rows if r.get('reasons')][:12]
          inventory['node_decisions'] = [dict(index=r['index'],op=r['op'],reasons=r['reasons'],
                                             estimated_macs=r.get('estimated_macs'),
                                             input_types=[i['dtype'] for i in r['inputs']],
                                             input_shapes=[i['shape'] for i in r['inputs']],
                                             weight_sources=[i['producer'] for i in r['inputs'][1:]])
                                         for r in rows]
          if case!='default':
            inventory.pop('node_decisions',None)
            inventory.pop('rejection_examples',None)
          result['candidate_diagnostics'] = inventory
      except (ValueError,KeyError,TypeError):
        result['candidate_diagnostics_error'] = 'Invalid candidate inventory'
  meta = json.loads(report.read_text())
  if not valid_reference(meta) or (case!='default' and not valid_case(case,meta)):
    raise ValueError('Incomplete CPU reference evidence')
  for name,info in meta['files'].items():
    p = stage/name
    if p.is_symlink() or not p.is_file() or p.stat().st_size!=info['nbytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=info['sha256']:
      raise ValueError('Partial fixture verification failed')
  result.update(cpu_reference_verified=True,partial_reference=meta)
  archive = stage/'source.tar'
  run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',TINYGRAD_COMMIT,'tinygrad'],archive,stage,check)
  extract_source(archive,stage)
  clang = compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang executable required')
  gpu_report = stage/'partial-gpu.json'
  atol,rtol = (FP16_ATOL,FP16_RTOL) if meta['dtype']=='FLOAT16' else (ATOL,RTOL)
  run_child([str(python),'-I','-B','-S','-c',GPU_WORKER,str(stage),str(WARMUPS),str(SAMPLES),str(atol),str(rtol)],
            gpu_report,stage,check,max_bytes=16384,profile='host-clang',clang=clang)
  result['worker_stderr_tail'] = stderr_tail(stage/'partial-gpu.json.stderr')
  value = json.loads(gpu_report.read_text())
  if not valid_gpu(meta,value):
    raise ValueError('Incomplete partial CUDA evidence')
  check()
  passed = value['outside_tolerance']==0
  result.update(state='partial_node_parity_passed' if passed else 'partial_node_parity_mismatch',
                partial_gpu_executed=True,partial_node_parity_verified=passed,partial_gpu=value)


def valid_case(case, meta):
  if case not in SUITE_CASES or not valid_reference(meta) or meta.get('case')!=case:
    return False
  indices,ops = meta.get('selected_node_indices'),meta.get('selected_operations')
  if (not isinstance(indices,list) or not isinstance(ops,list) or len(indices)!=len(ops)
      or any(type(i) is not int or not 0<=i<440 for i in indices)
      or not indices or indices[0]!=meta['node_index'] or ops[0]!=meta['operation']):
    return False
  if case=='connected':
    return (len(indices)==2 and indices[0]<indices[1] and ops[0] in ('Conv','Gemm','MatMul')
            and ops[1] in ('Gelu','Relu','Sigmoid'))
  return len(indices)==1 and ops==[case]


def single_ready(receipt):
  if not isinstance(receipt,dict):
    return False
  meta,gpu = receipt.get('partial_reference'),receipt.get('partial_gpu')
  return (receipt.get('state')=='partial_node_parity_passed'
          and receipt.get('scope')=='pinned_onnx_single_node_synthetic_only'
          and receipt.get('source_commit')==COMMA_COMMIT and receipt.get('sha256')==COMMA_SHA
          and receipt.get('nbytes')==COMMA_BYTES and receipt.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
          and all(receipt.get(k) is True for k in ('model_identity_verified','cpu_reference_verified',
                                                 'partial_gpu_executed','partial_node_parity_verified'))
          and all(receipt.get(k) is False for k in (*safety(),'whole_model_verified','backend_compatibility_verified'))
          and valid_gpu(meta,gpu) and gpu['outside_tolerance']==0)


def case_passed(case, row):
  if not isinstance(row,dict) or row.get('state')!='partial_node_parity_passed':
    return False
  meta,gpu = row.get('partial_reference'),row.get('partial_gpu')
  return (row.get('cpu_reference_verified') is True and row.get('partial_gpu_executed') is True
          and row.get('partial_node_parity_verified') is True and valid_case(case,meta)
          and valid_gpu(meta,gpu) and gpu['outside_tolerance']==0)


def run_suite(target, stage, python, source, check, result):
  import tempfile
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
  result['cases'] = {}
  result['planned_cases'] = list(SUITE_CASES)
  result['suite_parity_verified'] = False
  for case in SUITE_CASES:
    check()
    minimum = meminfo_bytes().get('MemAvailable_bytes',0)
    guard_error = None
    def case_check():
      nonlocal minimum, guard_error
      try:
        minimum = min(minimum,meminfo_bytes().get('MemAvailable_bytes',0))
        check()
      except Exception as error:
        guard_error = error
        raise
    row = dict(state='failed',cpu_reference_verified=False,partial_gpu_executed=False,partial_node_parity_verified=False)
    result['cases'][case] = row
    try:
      with tempfile.TemporaryDirectory(prefix='case-',dir=stage) as work:
        from pathlib import Path
        run_trial(target,Path(work),python,source,case_check,row,case=case)
    except Exception as error:
      row['error'] = str(error)[:800]
      if hasattr(error,'stderr_tail'): row['worker_stderr_tail'] = error.stderr_tail
    finally:
      row['minimum_available_bytes'] = minimum
      row['after_cleanup_available_bytes'] = meminfo_bytes().get('MemAvailable_bytes',0)
    # Latch even a transient guard failure, regardless of cleanup recovery.
    if guard_error is not None:
      raise guard_error
    check()
  passed = sum(case_passed(case,result['cases'].get(case)) for case in SUITE_CASES)
  result.update(state='partial_suite_passed' if passed==len(SUITE_CASES) else 'partial_suite_incomplete',
                cases_passed=passed,suite_parity_verified=passed==len(SUITE_CASES))


# A separate receipt prevents wider experiments from overwriting proven suite
# evidence. All limits below are shared with, not relaxed from, the single-node trial.
REGION_RECEIPT = 'nexo-comma-onnx-regions.json'
REGION_CASES = ('region4','region8','region16','attention')
REGION_COUNTS = {'region4':4,'region8':8,'region16':16,'attention':5}
REGION_SCOPE = 'pinned_onnx_connected_regions_synthetic_only'
# Separate, explicit experimental bounds; legacy cases keep their limits.
# These are workload/fixture caps, not system memory admission thresholds.
EXPANDED_REGION_LIMITS = {
  'region32': dict(nodes=32,elements=524288,weights=4194304,macs=96000000,model_bytes=32*1024**2,outputs=64),
  'region64': dict(nodes=64,elements=1048576,weights=8388608,macs=192000000,model_bytes=64*1024**2,outputs=96),
}
REGION_TYPES = ('FLOAT','FLOAT16','BOOL')
REGION_OPS = ('Conv','Gemm','MatMul','Gelu','Relu','Sigmoid','Softmax','LayerNormalization',
              'Add','Mul','Sub','Div','Where','Transpose','Reshape','Squeeze','Unsqueeze',
              'ReduceMean','Concat','Cast','Split','Slice','Gather')

# Reuse the pinned-model check and strict shape inference. No model download,
# conversion, or guessed dimensions; boundary inputs are deterministic synthetic values.
REGION_CPU_WORKER = CPU_WORKER.split('candidates, rows = [], []',1)[0] + r"""
from collections import Counter
selector = limits['case']
counts = {'region4':4,'region8':8,'region16':16,'attention':5}
count = counts[selector]
float_types = (onnx.TensorProto.FLOAT,onnx.TensorProto.FLOAT16)
boundary_types = (*float_types,onnx.TensorProto.BOOL)
ops = ('Conv','Gemm','MatMul','Gelu','Relu','Sigmoid','Softmax','LayerNormalization',
       'Add','Mul','Sub','Div','Where','Transpose','Reshape','Squeeze','Unsqueeze',
       'ReduceMean','Concat','Cast','Split','Slice','Gather')
def static(name):
  shape = shapes.get(name)
  return shape is not None and len(shape)<=5 and all(d>0 for d in shape)
def dtype(name):
  return onnx.TensorProto.DataType.Name(types[name])
def inspect(indices):
  ns = [graph.node[i] for i in indices]
  outputs = [x for n in ns for x in n.output if x]
  produced = set(outputs)
  if not outputs or len(outputs)!=len(produced): return 'duplicate_output',None
  if any(n.domain not in ('','ai.onnx') or n.overload or n.op_type not in ops
         or any(a.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS) for a in n.attribute)
         for n in ns): return 'unsupported_operator',None
  # All selected nodes must form a weakly connected component via real tensor edges.
  owners = {x:i for i,n in zip(indices,ns) for x in n.output if x}
  links = {i:set() for i in indices}
  for i,n in zip(indices,ns):
    for x in n.input:
      if x in owners:
        j = owners[x]
        if j>=i: return 'non_topological',None
        links[i].add(j); links[j].add(i)
  visited, pending = set(),[indices[0]]
  while pending:
    i = pending.pop()
    if i in visited: continue
    visited.add(i); pending.extend(links[i]-visited)
  if len(visited)!=len(indices): return 'disconnected',None
  names = list(dict.fromkeys(x for n in ns for x in n.input if x and x not in produced))
  weights = [initializers[x] for x in names if x in initializers]
  inputs = [x for x in names if x not in initializers]
  if not 1<=len(inputs)<=8: return 'boundary_count',None
  if any(not static(x) or types.get(x) not in boundary_types for x in inputs):
    return 'boundary_shape_dtype',None
  if any(not static(x) or types.get(x) not in float_types for x in outputs):
    return 'output_shape_dtype',None
  if any(uses_external_data(t) or t.external_data or t.data_type not in (*boundary_types,onnx.TensorProto.INT64)
         for t in weights): return 'external_or_unsupported_constant',None
  if sum(math.prod(t.dims) for t in weights)>limits['weights']: return 'weight_budget',None
  elements = sum(math.prod(shapes[x]) for x in inputs+outputs)
  if elements>limits['elements']: return 'aggregate_tensor_budget',None
  # Restrict shape/axis/index inputs to original constants, never random integers.
  for n in ns:
    if n.op_type=='Div' and (len(n.input)!=2 or n.input[1] not in initializers):
      return 'dynamic_divisor',None
    if n.op_type in ('Reshape','Squeeze','Unsqueeze','Split','Slice','Gather','ReduceMean'):
      if any(x and x not in initializers for x in n.input[1:]): return 'dynamic_index_or_shape',None
  macs = 0
  for n in ns:
    if n.op_type not in ('Conv','Gemm','MatMul'): continue
    if len(n.input)<2 or len(n.output)!=1 or not all(static(x) for x in (n.input[0],n.input[1],n.output[0])):
      return 'weighted_shape',None
    a,w,y = [shapes[x] for x in (n.input[0],n.input[1],n.output[0])]
    if n.op_type=='Conv':
      if len(a)!=4 or len(w)!=4 or len(y)!=4: return 'conv_rank',None
      macs += math.prod(y)*math.prod(w[1:])
    elif n.op_type=='Gemm':
      if len(a)!=2 or len(w)!=2 or len(y)!=2: return 'gemm_rank',None
      trans = next((int(attr.i) for attr in n.attribute if attr.name=='transA'),0)
      macs += math.prod(y)*a[0 if trans else 1]
    else:
      if not 2<=len(a)<=4 or not 2<=len(w)<=4: return 'matmul_rank',None
      if a[-1]!=w[-2]: return 'matmul_inner',None
      macs += math.prod(y)*a[-1]
  if macs>limits['macs']: return 'aggregate_mac_budget',None
  if selector=='attention':
    # Require actual two dynamic MatMuls and directed path through Softmax.
    mm = [i for i,n in zip(indices,ns) if n.op_type=='MatMul']
    soft = [i for i,n in zip(indices,ns) if n.op_type=='Softmax']
    if len(mm)!=2 or len(soft)!=1 or not mm[0]<soft[0]<mm[1]: return 'attention_order',None
    def reaches(start,end):
      known = set(graph.node[start].output)
      for i in indices:
        if start<i<=end and any(x in known for x in graph.node[i].input):
          if i==end: return True
          known.update(graph.node[i].output)
      return False
    if not reaches(mm[0],soft[0]) or not reaches(soft[0],mm[1]):
      return 'attention_path',None
    if any(any(x in initializers for x in graph.node[i].input) for i in mm):
      return 'attention_not_dynamic',None
  return None,(inputs,outputs,weights,elements,macs)

rejections = Counter()
options = []
# Bounded consecutive graph windows, preserving source order. A region is
# selected only if every node is connected by original edges.
for start in range(len(graph.node)-count+1):
  indices = list(range(start,start+count))
  reason,info = inspect(indices)
  if reason: rejections[reason]+=1
  else: options.append((indices,info))
diagnostics = dict(candidate_count=len(options),rejection_counts=dict(rejections),requested_nodes=count)
(stage/'region-diagnostics.json').write_text(json.dumps(diagnostics))
if not options: raise ValueError('No eligible connected region; inspect rejection counts')
# Prefer a real weighted/matrix computation over a shape-only region,
# then choose the smallest bounded workload within that class.
indices,info = min(options,key=lambda item:(item[1][4]==0,item[1][4],item[1][3],item[0][0]))
inputs,outputs,weights,elements,macs = info
def vi(x): return helper.make_tensor_value_info(x,types[x],shapes[x])
sub = helper.make_model(helper.make_graph([graph.node[i] for i in indices],'offline_region',
  [vi(x) for x in inputs],[vi(x) for x in outputs],initializer=weights),
  opset_imports=list(model.opset_import),ir_version=model.ir_version)
onnx.checker.check_model(sub,full_check=True)
raw = sub.SerializeToString()
if len(raw)>limits['model_bytes']: raise ValueError('Region model exceeds byte limit')
files = {}
def store(name,data):
  with (stage/name).open('xb') as f: f.write(data)
  files[name]=dict(nbytes=len(data),sha256=hashlib.sha256(data).hexdigest())
store('region.onnx',raw)
def spec(name,file):
  return dict(name=name,file=file,shape=list(shapes[name]),dtype=dtype(name))
feeds, input_specs, output_specs = {},[],[]
for j,x in enumerate(inputs):
  v = np.arange(math.prod(shapes[x]),dtype=np.int32)
  if types[x]==onnx.TensorProto.BOOL:
    v = (v+j)%5==0
  else:
    v = (((v*7+j*3)%31-15)/32).astype(np.float16 if types[x]==onnx.TensorProto.FLOAT16 else np.float32)
  v = v.reshape(shapes[x])
  feeds[x]=v
  file='input-'+str(j)+'.f32'
  store(file,v.astype('<f4').tobytes())
  input_specs.append(spec(x,file))
start = time.perf_counter()
values = ReferenceEvaluator(sub).run(outputs,feeds)
cpu_ms = (time.perf_counter()-start)*1000
for j,(x,v) in enumerate(zip(outputs,values,strict=True)):
  expected = np.float16 if types[x]==onnx.TensorProto.FLOAT16 else np.float32
  if v.dtype!=expected or v.shape!=shapes[x] or not np.isfinite(v).all():
    raise ValueError('CPU intermediate contract/nonfinite: '+x)
  file='output-'+str(j)+'.f32'
  store(file,v.astype('<f4').tobytes())
  output_specs.append(spec(x,file))
if not any(np.any(v) for v in values): raise ValueError('Degenerate all-zero region reference')
print(json.dumps(dict(case=selector,indices=indices,operations=[graph.node[i].op_type for i in indices],
  inputs=input_specs,outputs=output_specs,aggregate_elements=elements,estimated_macs=macs,
  weight_names=[t.name for t in weights],weight_proto_sha256=[hashlib.sha256(t.SerializeToString()).hexdigest() for t in weights],
  cpu_reference_ms=cpu_ms,files=files)))
"""

REGION_GPU_WORKER = r"""
import array,hashlib,json,math,pathlib,sys,time
stage=pathlib.Path(sys.argv[1])
meta=json.loads((stage/'region-reference.json').read_text())
sys.path.insert(0,str(stage))
import tinygrad
from tinygrad import Tensor,Device,dtypes
from tinygrad.helpers import HCQ_RUNTIME_DEV
from tinygrad.nn.onnx import OnnxRunner
if not pathlib.Path(tinygrad.__file__).resolve().is_relative_to(stage.resolve()):
  raise ValueError('Unexpected Tinygrad source')
gpu=Device['CUDA']
host,renderer=type(Device.renderer_for('CPU',HCQ_RUNTIME_DEV)).__name__,type(gpu.renderer).__name__
if host!='ClangRenderer' or renderer!='CUDARenderer' or gpu.arch!='sm_87':
  raise ValueError('Expected explicit Clang and Orin CUDA profile')
def verified(name):
  data=(stage/name).read_bytes()
  info=meta['files'][name]
  if len(data)!=info['nbytes'] or hashlib.sha256(data).hexdigest()!=info['sha256']:
    raise ValueError('Region fixture integrity mismatch')
  return data
def floats(spec):
  data=array.array('f')
  data.frombytes(verified(spec['file']))
  if sys.byteorder!='little': data.byteswap()
  if len(data)!=math.prod(spec['shape']) or not all(math.isfinite(v) for v in data):
    raise ValueError('Region fixture shape or finite check')
  return data.tolist()
dtype_map={'FLOAT':dtypes.float32,'FLOAT16':dtypes.float16,'BOOL':dtypes.bool}
inputs=[(s,floats(s)) for s in meta['inputs']]
outputs=[(s,floats(s)) for s in meta['outputs']]
verified('region.onnx')
warmups,samples=int(sys.argv[2]),int(sys.argv[3])
atol,rtol,half_atol,half_rtol=map(float,sys.argv[4:8])
start=time.perf_counter()
runner=OnnxRunner(stage/'region.onnx').to('CUDA')
gpu.synchronize()
load_ms=(time.perf_counter()-start)*1000
if set(runner.graph_inputs)!={s['name'] for s,_ in inputs} or tuple(runner.graph_outputs)!=tuple(s['name'] for s,_ in outputs):
  raise ValueError('Unexpected region interface')
metrics={s['name']:dict(elements=len(v),outside_tolerance=0,max_abs_error=0.,max_tolerance_ratio=0.) for s,v in outputs}
times=[]
for i in range(warmups+samples):
  print('phase=region_sample_'+str(i),file=sys.stderr,flush=True)
  start=time.perf_counter()
  feeds={s['name']:Tensor([bool(x) for x in v] if s['dtype']=='BOOL' else v,
          device='CUDA',dtype=dtype_map[s['dtype']]).reshape(tuple(s['shape'])) for s,v in inputs}
  actual=runner(feeds)
  # Expose every original intermediate, not just a potentially forgiving final output.
  realized=[]
  for s,want in outputs:
    z=actual[s['name']].realize()
    if z.device!='CUDA' or z.dtype!=dtype_map[s['dtype']] or tuple(z.shape)!=tuple(s['shape']):
      raise ValueError('Unexpected CUDA intermediate contract: '+s['name'])
    got=z.cast(dtypes.float32).reshape(-1).data().tolist()
    realized.append((s,want,got))
  gpu.synchronize()
  elapsed=(time.perf_counter()-start)*1000
  for s,want,got in realized:
    m=metrics[s['name']]
    a,r=(half_atol,half_rtol) if s['dtype']=='FLOAT16' else (atol,rtol)
    for x,y in zip(got,want,strict=True):
      if not math.isfinite(x): raise ValueError('Nonfinite GPU intermediate: '+s['name'])
      delta=abs(x-y); limit=a+r*abs(y)
      m['outside_tolerance']+=int(delta>limit)
      m['max_abs_error']=max(m['max_abs_error'],delta)
      m['max_tolerance_ratio']=max(m['max_tolerance_ratio'],delta/limit)
  if i>=warmups: times.append(elapsed)
print(json.dumps(dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
  region_sha256=meta['files']['region.onnx']['sha256'],warmups=warmups,samples=samples,outputs=metrics,
  load_ms=load_ms,mean_ms=sum(times)/len(times),min_ms=min(times),max_ms=max(times))))
"""


def suite_ready(receipt):
  return (isinstance(receipt,dict) and receipt.get('state')=='partial_suite_passed'
          and receipt.get('scope')=='pinned_onnx_bounded_suite_synthetic_only'
          and receipt.get('source_commit')==COMMA_COMMIT and receipt.get('sha256')==COMMA_SHA
          and receipt.get('nbytes')==COMMA_BYTES and receipt.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
          and receipt.get('model_identity_verified') is True and receipt.get('suite_parity_verified') is True
          and all(receipt.get(k) is False for k in (*safety(),'whole_model_verified','backend_compatibility_verified'))
          and isinstance(receipt.get('cases'),dict) and set(receipt['cases'])==set(SUITE_CASES)
          and all(case_passed(case,receipt['cases'][case]) for case in SUITE_CASES))


def region_reference(case,meta,*,expanded=False):
  bounds=EXPANDED_REGION_LIMITS.get(case) if expanded else None
  if (case not in REGION_CASES and bounds is None) or not isinstance(meta,dict) or meta.get('case')!=case: return False
  count=bounds['nodes'] if bounds else REGION_COUNTS[case]
  max_outputs=bounds['outputs'] if bounds else 32
  max_elements=bounds['elements'] if bounds else MAX_ELEMENTS
  max_macs=bounds['macs'] if bounds else MAX_MACS
  max_bytes=bounds['model_bytes'] if bounds else MAX_MODEL_BYTES
  indices,ops=meta.get('indices'),meta.get('operations')
  if (not isinstance(indices,list) or len(indices)!=count
      or any(type(i) is not int or not 0<=i<440 for i in indices)
      or indices!=list(range(indices[0],indices[0]+len(indices)))
      or not isinstance(ops,list) or len(ops)!=len(indices) or any(op not in REGION_OPS for op in ops)): return False
  if case=='attention' and (ops.count('MatMul')!=2 or ops.count('Softmax')!=1
                           or not ops.index('MatMul')<ops.index('Softmax')<len(ops)-1-ops[::-1].index('MatMul')): return False
  inputs,outputs=meta.get('inputs'),meta.get('outputs')
  if not isinstance(inputs,list) or not 1<=len(inputs)<=8 or not isinstance(outputs,list) or not len(indices)<=len(outputs)<=max_outputs: return False
  names,files,elements=set(),{'region.onnx'},0
  for role,specs in (('input',inputs),('output',outputs)):
    for i,s in enumerate(specs):
      if not isinstance(s,dict): return False
      name,shape,dt=s.get('name'),s.get('shape'),s.get('dtype')
      if (not isinstance(name,str) or not name or name in names or not isinstance(shape,list) or len(shape)>5
          or any(type(d) is not int or d<=0 for d in shape)
          or dt not in (REGION_TYPES if role=='input' else REGION_TYPES[:2])
          or s.get('file')!=f'{role}-{i}.f32'): return False
      names.add(name); files.add(s['file']); elements+=math.prod(shape)
  if elements>max_elements or meta.get('aggregate_elements')!=elements: return False
  macs=meta.get('estimated_macs')
  if type(macs) is not int or not 0<=macs<=max_macs: return False
  info=meta.get('files')
  if not isinstance(info,dict) or set(info)!=files: return False
  for v in info.values():
    if not isinstance(v,dict) or type(v.get('nbytes')) is not int or not 0<v['nbytes']<=max_bytes: return False
    sha=v.get('sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha): return False
  return all(info[s['file']]['nbytes']==4*math.prod(s['shape']) for s in inputs+outputs)


def region_gpu(case,meta,value):
  if not region_reference(case,meta) or not isinstance(value,dict): return False
  expected=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                region_sha256=meta['files']['region.onnx']['sha256'],warmups=WARMUPS,samples=SAMPLES)
  if any(value.get(k)!=v for k,v in expected.items()): return False
  rows=value.get('outputs')
  if not isinstance(rows,dict) or set(rows)!={s['name'] for s in meta['outputs']}: return False
  for s in meta['outputs']:
    r=rows[s['name']]
    if not isinstance(r,dict) or r.get('elements')!=math.prod(s['shape']): return False
    n=r.get('outside_tolerance')
    if type(n) is not int or not 0<=n<=r['elements']*(WARMUPS+SAMPLES): return False
    if any(type(r.get(k)) not in (float,int) or not math.isfinite(r[k]) or r[k]<0
           for k in ('max_abs_error','max_tolerance_ratio')): return False
    if (n==0)!=(r['max_tolerance_ratio']<=1.): return False
  if any(type(value.get(k)) not in (float,int) or not math.isfinite(value[k]) or value[k]<0
         for k in ('load_ms','min_ms','mean_ms','max_ms')): return False
  return value['min_ms']<=value['mean_ms']<=value['max_ms']


def region_passed(case,row):
  return (isinstance(row,dict) and row.get('state')=='region_parity_passed'
          and region_gpu(case,row.get('reference'),row.get('gpu'))
          and all(v['outside_tolerance']==0 for v in row['gpu']['outputs'].values()))


def run_regions(target,stage,python,source,check,result):
  import sys
  import tempfile
  from pathlib import Path
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory,stderr_tail
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
  result.update(cases={},planned_cases=list(REGION_CASES),region_parity_verified=False)
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang executable required')
  for case in REGION_CASES:
    check()
    row=dict(state='failed')
    result['cases'][case]=row
    minimum=meminfo_bytes().get('MemAvailable_bytes',0)
    guard_error=None
    def case_check():
      nonlocal minimum,guard_error
      try:
        minimum=min(minimum,meminfo_bytes().get('MemAvailable_bytes',0))
        check()
      except Exception as error:
        guard_error=error
        raise
    try:
      with tempfile.TemporaryDirectory(prefix='region-',dir=stage) as work:
        work=Path(work)
        limits=dict(case=case,elements=MAX_ELEMENTS,weights=MAX_WEIGHT_ELEMENTS,macs=MAX_MACS,model_bytes=MAX_MODEL_BYTES)
        report=work/'region-reference.json'
        try:
          run_child([sys.executable,'-I','-B','-c',REGION_CPU_WORKER,str(target),str(work),str(COMMA_BYTES),COMMA_SHA,
                     json.dumps(limits)],report,work,case_check,max_bytes=65536)
        finally:
          diag=work/'region-diagnostics.json'
          if diag.is_file() and not diag.is_symlink() and diag.stat().st_size<=16384:
            row['diagnostics']=json.loads(diag.read_text())
        meta=json.loads(report.read_text())
        if not region_reference(case,meta): raise ValueError('Invalid region CPU evidence')
        for name,info in meta['files'].items():
          p=work/name
          if p.is_symlink() or not p.is_file() or p.stat().st_size!=info['nbytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError('Region fixture verification failed')
        row['reference']=meta
        archive=work/'source.tar'
        run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',TINYGRAD_COMMIT,'tinygrad'],archive,work,case_check)
        extract_source(archive,work)
        gpu_report=work/'region-gpu.json'
        run_child([str(python),'-I','-B','-S','-c',REGION_GPU_WORKER,str(work),str(WARMUPS),str(SAMPLES),
                   str(ATOL),str(RTOL),str(FP16_ATOL),str(FP16_RTOL)],gpu_report,work,case_check,
                  max_bytes=65536,profile='host-clang',clang=clang)
        row['worker_stderr_tail']=stderr_tail(work/'region-gpu.json.stderr')
        value=json.loads(gpu_report.read_text())
        if not region_gpu(case,meta,value): raise ValueError('Invalid region GPU evidence')
        case_check()
        row['gpu']=value
        row['state']='region_parity_passed' if all(v['outside_tolerance']==0 for v in value['outputs'].values()) else 'region_parity_mismatch'
    except Exception as error:
      row['error']=str(error)[:800]
      if hasattr(error,'stderr_tail'): row['worker_stderr_tail']=error.stderr_tail
    finally:
      row['minimum_available_bytes']=minimum
      row['after_cleanup_available_bytes']=meminfo_bytes().get('MemAvailable_bytes',0)
    if guard_error is not None: raise guard_error
    check()
    # Increasing scope only after the previous region passed; do not
    # proceed after a mismatch, missing candidate, or failed worker.
    if not region_passed(case,row): break
  passed=sum(region_passed(case,result['cases'].get(case)) for case in REGION_CASES)
  result.update(state='region_suite_passed' if passed==len(REGION_CASES) else 'region_suite_incomplete',
                cases_passed=passed,region_parity_verified=passed==len(REGION_CASES))
