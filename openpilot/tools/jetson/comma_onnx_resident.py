"""Bounded, disconnected bench-only GPU-resident region parity.
Exact original ONNX reference, temporary segmented execution, no runtime patch.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_precision as precision
from openpilot.tools.jetson import comma_onnx_rounding as rounding

LEGACY_RECEIPT = 'nexo-comma-onnx-resident.json'
RECEIPT = 'nexo-comma-onnx-resident-mask.json'
SCOPE = 'pinned_onnx_gpu_resident_regions_synthetic_only'
MASK_POLICY = 'verified_where_negative_inf_direct_softmax_v1'
CASES = ('region8','region16','attention')
EXPANDED_CASES = ('region32','region64')
EXPANDED_RECEIPT = 'nexo-comma-onnx-resident-expanded.json'
EXPANDED_SCOPE = 'pinned_onnx_gpu_resident_expanded_synthetic_only'
EXPANSION_POLICY = 'nested_region16_32_64_v1'
REGION16_INDICES = list(range(209,225))
REGION16_SHA = '79f7ca7f7d436709dcfbe865e507c05ed18457ff0cc7c56182a53780408ab3ea'
ATTENTION_SHA = 'c6d895a96928a22e1fbd17e621c3315288b33873a8292ea7a50abd9cc581f2a7'
ANCHOR_MASK_SHA = '4559818483e10540001a79cd3311f4f9518a3421dd1c0e22b11ecef93e4c7e1e'
PATTERNS = rounding.PATTERNS
WARMUPS, SAMPLES = 2, 5


def rounding_ready(receipt):
  if not isinstance(receipt,dict): return False
  if (receipt.get('state')!='rounding_diagnosed' or receipt.get('scope')!=rounding.SCOPE
      or receipt.get('source_commit')!=p.COMMA_COMMIT or receipt.get('sha256')!=p.COMMA_SHA
      or receipt.get('nbytes')!=p.COMMA_BYTES or receipt.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or receipt.get('region_sha256')!=precision.EXPECTED_REGION_SHA
      or receipt.get('region_indices')!=precision.INDICES
      or any(receipt.get(k) is not True for k in ('diagnostic_complete','exact_region_reproduced',
          'model_identity_verified','candidate_region8_parity','original_mismatch_reproduced'))
      or any(receipt.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))
      or not rounding.valid_report(receipt.get('rounding'))): return False
  rows=receipt['rounding']['patterns']
  return (receipt.get('candidate_profiles')==['reference_half']
          and rounding.candidates(receipt['rounding'])==['reference_half']
          and all(all(row['cpu_trace_exact'].values())
                  and all(m['exact_mismatch']==0 for m in row['profiles']['reference_half']['outputs'].values())
                  and all(m['exact_mismatch']==0 for trace in row['trace'].values() for m in trace.values())
                  for row in rows.values()))


# Retain original bounded-region admission, but prefer a 16-node window
# containing the exact previously failing Q/K block. Fail closed if no such
# window is eligible. Patch only the reviewed FP16 width-64 normalization and
# FP16 MatMul (both operands dynamic). Original CPU graph stays unchanged.
CPU_WORKER = p.REGION_CPU_WORKER.replace(
  "counts = {'region4':4,'region8':8,'region16':16,'attention':5}",
  "counts = {'region4':4,'region8':8,'region16':16,'attention':5,'region32':32,'region64':64}").replace(
  "def inspect(indices):",r"""# Only a source-proven Where with an original all-negative-infinity
# initializer and a direct last-axis Softmax consumer may contain -inf.
mask_cache={}
consumers={}
for j,n in enumerate(graph.node):
  for name in n.input:
    if name: consumers.setdefault(name,[]).append(j)
def source_mask(i):
  if i in mask_cache: return mask_cache[i]
  n=graph.node[i]
  if n.op_type!='Where' or len(n.input)!=3 or len(n.output)!=1:
    return None
  condition,*branches=n.input
  mask_branches=[]
  for j,name in enumerate(branches):
    if name not in initializers: continue
    t=initializers[name]
    if t.data_type not in float_types or math.prod(t.dims)>limits['weights']: continue
    value=numpy_helper.to_array(t)
    if np.isfinite(value).all(): continue
    if not value.size or not np.isneginf(value).all():
      raise ValueError('Unreviewed nonfinite Where constant')
    mask_branches.append(j)
  if not mask_branches:
    mask_cache[i]=None
    return None
  if len(mask_branches)!=1: raise ValueError('Both Where branches nonfinite')
  branch=mask_branches[0]
  name=n.output[0]
  constant=branches[branch]
  score=branches[1-branch]
  uses=consumers.get(name,[])
  if len(uses)!=1 or name in {v.name for v in graph.output}:
    raise ValueError('Mask must have one original consumer')
  soft_index=uses[0]
  soft=graph.node[soft_index]
  if (soft.op_type!='Softmax' or list(soft.input)!=[name] or len(soft.output)!=1
      or types.get(condition)!=onnx.TensorProto.BOOL or types.get(name) not in float_types
      or types.get(score)!=types[name] or types.get(constant)!=types[name]
      or not static(name) or not static(score) or condition not in shapes
      or shapes.get(soft.output[0])!=shapes[name]
      or types.get(soft.output[0])!=types[name]):
    raise ValueError('Unreviewed mask tensor/consumer contract')
  attrs={a.name:helper.get_attribute_value(a) for a in soft.attribute}
  if attrs.get('axis',-1) not in (-1,len(shapes[name])-1):
    raise ValueError('Mask consumer must normalize last axis')
  if np.broadcast_shapes(shapes[condition],shapes[score],shapes[constant])!=shapes[name]:
    raise ValueError('Mask broadcasting contract')
  contract=dict(where_index=i,softmax_index=soft_index,condition=condition,
                score=score,constant=constant,constant_sha256=hashlib.sha256(initializers[constant].SerializeToString()).hexdigest(),
                mask_when_true=branch==0,softmax_output=soft.output[0],shape=list(shapes[name]))
  mask_cache[i]=contract
  return contract

def inspect(indices):""").replace(
  "  if macs>limits['macs']: return 'aggregate_mac_budget',None",
  r"""  if macs>limits['macs']: return 'aggregate_mac_budget',None
  for i in indices:
    try: mask=source_mask(i)
    except (ValueError,KeyError,TypeError): return 'unreviewed_mask_contract',None
    if mask is not None and mask['softmax_index'] not in indices:
      return 'mask_softmax_outside_region',None
  if selector=='region8' and indices!=list(range(211,219)): return 'exact_region8',None
  if selector=='region16' and not set(range(211,219)).issubset(indices): return 'contains_region8',None
  if selector in ('region32','region64'):
    required=limits.get('required_indices',[])
    if len(required)!=(16 if selector=='region32' else 32): raise ValueError('Missing expansion anchor')
    if not set(required).issubset(indices): return 'contains_previous_region',None
    if len(outputs)>limits['outputs']: return 'output_count_budget',None
  for n in ns:
    if n.op_type=='LayerNormalization':
      if len(n.input)!=3 or len(n.output)!=1: return 'norm_arity',None
      x,w,b=n.input
      attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
      width=shapes[x][-1] if static(x) else 0
      # Keep the proven width-64 FP16 override. Wider static affine
      # normalization stays native in the experimental expanded cases.
      allowed=(width==64 and types.get(x)==onnx.TensorProto.FLOAT16) or (
        selector in ('region32','region64') and 1<=width<=4096 and types.get(x) in float_types)
      if (not allowed or types.get(n.output[0])!=types.get(x) or shapes.get(n.output[0])!=shapes[x]
          or any(k not in initializers or shapes[k]!=(width,) or types[k]!=types[x] for k in (w,b))
          or attrs.get('axis',-1) not in (-1,len(shapes[x])-1) or attrs.get('stash_type',1)!=1
          or not 0<attrs.get('epsilon',1e-5)<=0.01): return 'unreviewed_norm_contract',None
""").replace(
  "(stage/'region-diagnostics.json').write_text(json.dumps(diagnostics))",r"""if selector in ('region32','region64'):
  diagnostics.update(required_indices=limits['required_indices'],
                     workload_limits={k:limits[k] for k in ('elements','weights','macs','model_bytes','outputs')},
                     whole_operator_inventory=dict(Counter(n.op_type for n in graph.node)),
                     selected_candidates=[dict(indices=ii,elements=info[3],macs=info[4],
                                               weight_elements=sum(math.prod(t.dims) for t in info[2]))
                                          for ii,info in options])
(stage/'region-diagnostics.json').write_text(json.dumps(diagnostics))""").replace(
  "start = time.perf_counter()\nvalues = ReferenceEvaluator(sub).run(outputs,feeds)",r"""mask_contracts={graph.node[i].output[0]:source_mask(i) for i in indices if source_mask(i) is not None}
def validate_mask_values(values,feeds):
  refs=dict(zip(outputs,values,strict=True))
  def lookup(name):
    if name in refs: return refs[name]
    if name in feeds: return feeds[name]
    if name in initializers: return numpy_helper.to_array(initializers[name])
    raise ValueError('Unresolved mask operand: '+name)
  counts={}
  for name,value in refs.items():
    if name not in mask_contracts:
      if not np.isfinite(value).all():
        raise ValueError('Unexpected nonfinite CPU intermediate: '+name)
      continue
    c=mask_contracts[name]
    condition=lookup(c['condition'])
    score=lookup(c['score'])
    if condition.dtype!=np.bool_ or not np.isfinite(score).all():
      raise ValueError('Invalid mask condition or scores')
    mask=np.broadcast_to(condition if c['mask_when_true'] else ~condition,value.shape)
    if np.all(mask,axis=-1).any():
      raise ValueError('Fully masked attention row')
    if np.isnan(value).any() or np.isposinf(value).any() or not np.array_equal(np.isneginf(value),mask):
      raise ValueError('CPU mask locations differ from original Where condition')
    if not np.array_equal(value[~mask],np.broadcast_to(score,value.shape)[~mask]):
      raise ValueError('CPU Where changed unmasked scores')
    prob=refs[c['softmax_output']]
    if not np.isfinite(prob).all() or np.any(prob[mask]!=0):
      raise ValueError('CPU Softmax failed finite/zero masked output contract')
    counts[name]=int(mask.sum())
  return counts
start = time.perf_counter()
values = ReferenceEvaluator(sub).run(outputs,feeds)
original_mask_counts=validate_mask_values(values,feeds)""").replace(
  "v.shape!=shapes[x] or not np.isfinite(v).all():",
  "v.shape!=shapes[x] or (x not in mask_contracts and not np.isfinite(v).all()):").replace(
  'print(json.dumps(dict(case=selector,',r"""
if onnx.__version__!='1.23.0': raise ValueError('Expected ONNX reference 1.23.0')
def fixture(name,v,masked=False):
  if not (np.isfinite(v) | (np.isneginf(v) if masked else False)).all():
    raise ValueError('Nonfinite resident fixture')
  data=v.astype('<f4').tobytes()
  store(name,data)
  return dict(file=name,shape=list(v.shape),dtype=onnx.TensorProto.DataType.Name(
    onnx.TensorProto.BOOL if v.dtype==np.bool_ else onnx.TensorProto.FLOAT16 if v.dtype==np.float16 else onnx.TensorProto.FLOAT))
# Keep contiguous native segments, splitting only at exact precision overrides.
plan=[]
native=[]
def flush():
  if not native: return
  ns=[graph.node[i] for i in native]
  produced={x for n in ns for x in n.output if x}
  names=list(dict.fromkeys(x for n in ns for x in n.input if x and x not in produced))
  constants=[initializers[x] for x in names if x in initializers]
  ins=[x for x in names if x not in initializers]
  outs=[x for n in ns for x in n.output if x]
  if not ins: raise ValueError('Unexpected constant-only native segment')
  m=helper.make_model(helper.make_graph(ns,'resident_native',[vi(x) for x in ins],
    [vi(x) for x in outs],initializer=constants),opset_imports=list(model.opset_import),ir_version=model.ir_version)
  onnx.checker.check_model(m,full_check=True)
  filename='segment-'+str(len(plan))+'.onnx'
  store(filename,m.SerializeToString())
  plan.append(dict(kind='native',indices=list(native),inputs=ins,outputs=outs,file=filename))
  native.clear()
for i in indices:
  n=graph.node[i]
  if n.op_type=='LayerNormalization':
    flush()
    x,w,b=n.input
    if shapes[x][-1]!=64 or types[x]!=onnx.TensorProto.FLOAT16:
      native.append(i)
      flush()
      continue
    attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
    row=dict(kind='reference_half',indices=[i],inputs=[x],outputs=list(n.output),
             epsilon=attrs.get('epsilon',1e-5),weights={})
    for role,key in [('scale',w),('bias',b)]:
      v=numpy_helper.to_array(initializers[key])
      filename='weight-'+str(i)+'-'+role+'.f32'
      row['weights'][role]=fixture(filename,v)
    plan.append(row)
  elif (n.op_type=='MatMul' and len(n.input)==2 and all(x not in initializers and types[x]==onnx.TensorProto.FLOAT16 for x in n.input)
        and types[n.output[0]]==onnx.TensorProto.FLOAT16):
    flush()
    plan.append(dict(kind='wide_matmul',indices=[i],inputs=list(n.input),outputs=list(n.output)))
  else:
    native.append(i)
flush()
if not any(s['kind']=='wide_matmul' for s in plan):
  raise ValueError('Expected dynamic FP16 MatMul in selected region')
# Keep every exit that the original graph consumes outside this region.
# This inventory is preparatory only; parity still compares every output.
exit_names=[name for name in outputs if not consumers.get(name) or
            any(j not in indices for j in consumers.get(name,[])) or name in {v.name for v in graph.output}]
expansion={}
if selector in ('region32','region64'):
  expansion=dict(required_indices=limits['required_indices'],exit_names=exit_names,
                 weight_elements=sum(math.prod(t.dims) for t in weights),
                 operator_inventory=dict(Counter(graph.node[i].op_type for i in indices)),
                 whole_operator_inventory=dict(Counter(n.op_type for n in graph.node)))
  if not exit_names: raise ValueError('Missing original region exit')
patterns={}
mask_counts={}
for pattern in ('original','shifted','varied'):
  f={}
  for j,name in enumerate(inputs):
    x=feeds[name]
    v=np.arange(x.size,dtype=np.int32).reshape(x.shape)
    if pattern!='original':
      if x.dtype==np.bool_:
        x=(v+j+(1 if pattern=='shifted' else 2))%5==0
      elif pattern=='shifted':
        x=(((v*11+3+j)%47-23)/64+0.125).astype(x.dtype)
      else:
        x=((((v*13+5+j)%61-30)/64)*(1+(v//64)%3)/2).astype(x.dtype)
    f[name]=x
  vals=ReferenceEvaluator(sub).run(outputs,f)
  mask_counts[pattern]=validate_mask_values(vals,f)
  row=dict(inputs={},outputs={})
  for j,name in enumerate(inputs): row['inputs'][name]=fixture(pattern+'-input-'+str(j)+'.f32',f[name])
  for j,(name,v) in enumerate(zip(outputs,vals,strict=True)):
    if v.shape!=shapes[name] or v.dtype!=(np.float16 if types[name]==onnx.TensorProto.FLOAT16 else np.float32):
      raise ValueError('Resident original CPU output contract')
    row['outputs'][name]=fixture(pattern+'-output-'+str(j)+'.f32',v,masked=name in mask_contracts)
  patterns[pattern]=row
(stage/'resident-plan.json').write_text(json.dumps(dict(plan=plan,patterns=patterns)))
if mask_counts['original']!=original_mask_counts: raise ValueError('Original mask fixture changed')
print(json.dumps(dict(case=selector,mask_policy='verified_where_negative_inf_direct_softmax_v1',mask_contracts=mask_contracts,mask_counts=mask_counts,expansion=expansion,""")

GPU_WORKER = p.REGION_GPU_WORKER.split('start=time.perf_counter()\nrunner=',1)[0].replace(
  "def floats(spec):","def floats(spec,masked=False):").replace(
  "not all(math.isfinite(v) for v in data)","not all(math.isfinite(v) or (masked and v==-math.inf) for v in data)").replace(
  "outputs=[(s,floats(s)) for s in meta['outputs']]",
  "outputs=[(s,floats(s,s['name'] in meta.get('mask_contracts',{}))) for s in meta['outputs']]") + r"""
import struct
data=json.loads((stage/'resident-plan.json').read_text())
plan,patterns=data['plan'],data['patterns']
specs={s['name']:s for s,_ in inputs+outputs}
masks=meta.get('mask_contracts',{})
def half(v):
  return struct.unpack('<e',struct.pack('<e',v))[0]
def round16(t):
  return t.cast(dtypes.float16).realize()
def wide(t):
  return t.cast(dtypes.float32)
def tensor(spec):
  v=floats(spec)
  if spec['dtype']=='BOOL': v=[bool(x) for x in v]
  return Tensor(v,device='CUDA',dtype=dtype_map[spec['dtype']]).reshape(tuple(spec['shape'])).realize()
def contract(name,t):
  s=specs[name]
  if t.device!='CUDA' or t.dtype!=dtype_map[s['dtype']] or tuple(t.shape)!=tuple(s['shape']):
    raise ValueError('Resident tensor contract: '+name)
  return t
start=time.perf_counter()
runners={}
weights={}
for j,row in enumerate(plan):
  if row['kind']=='native':
    verified(row['file'])
    runner=OnnxRunner(stage/row['file']).to('CUDA')
    if set(runner.graph_inputs)!=set(row['inputs']) or tuple(runner.graph_outputs)!=tuple(row['outputs']):
      raise ValueError('Unexpected native segment interface')
    runners[j]=runner
  elif row['kind']=='reference_half':
    weights[j]=[tensor(row['weights'][k]) for k in ('scale','bias')]
gpu.synchronize()
load_ms=(time.perf_counter()-start)*1000
def norm(x,w,b,eps):
  mean=round16(wide(round16(wide(x).sum(axis=-1,keepdim=True)))/64)
  centered=round16(wide(x)-wide(mean))
  squared=round16(wide(centered)*wide(centered))
  variance=round16(wide(round16(wide(squared).sum(axis=-1,keepdim=True)))/64)
  variance_eps=round16(wide(variance)+half(eps))
  std=round16(wide(variance_eps).sqrt())
  inv_std=round16(1/wide(std))
  normalized=round16(wide(centered)*wide(inv_std))
  scaled=round16(wide(normalized)*wide(w))
  return round16(wide(scaled)+wide(b))
def execute(feeds):
  # No host tensor readback/re-upload between original nodes or segments.
  state=dict(feeds)
  for j,row in enumerate(plan):
    args=[state[name] for name in row['inputs']]
    if row['kind']=='native':
      values=runners[j](dict(zip(row['inputs'],args,strict=True)))
    elif row['kind']=='reference_half':
      values={row['outputs'][0]:norm(args[0],*weights[j],row['epsilon'])}
    elif row['kind']=='wide_matmul':
      values={row['outputs'][0]:round16(wide(args[0]).matmul(wide(args[1])))}
    else: raise ValueError('Unknown plan operation')
    for name in row['outputs']:
      state[name]=contract(name,values[name].realize())
  gpu.synchronize()
  return state
results={}
for pattern,row in patterns.items():
  feeds={name:contract(name,tensor(s)) for name,s in row['inputs'].items()}
  expected={name:floats(s,name in masks) for name,s in row['outputs'].items()}
  metrics={name:dict(elements=len(v),outside_tolerance=0,exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.)
           for name,v in expected.items()}
  for name,c in masks.items():
    expected_count=sum(v==-math.inf for v in expected[name])
    if expected_count!=meta['mask_counts'][pattern][name]: raise ValueError('Mask fixture count mismatch')
    metrics[name].update(mask_expected=0,mask_matched=0,mask_mismatch=0,softmax_mask_nonzero=0)
  times=[]; readback=[]
  for i in range(warmups+samples):
    print('phase=resident_'+pattern+'_'+str(i),file=sys.stderr,flush=True)
    start=time.perf_counter()
    state=execute(feeds)
    elapsed=(time.perf_counter()-start)*1000
    start=time.perf_counter()
    observed={name:state[name].cast(dtypes.float32).reshape(-1).data().tolist() for name in expected}
    gpu.synchronize()
    read_ms=(time.perf_counter()-start)*1000
    for name,want in expected.items():
      actual=observed[name]
      m=metrics[name]
      a,r=(half_atol,half_rtol) if specs[name]['dtype']=='FLOAT16' else (atol,rtol)
      for x,y in zip(actual,want,strict=True):
        if name in masks:
          if math.isnan(x) or x==math.inf: raise ValueError('NaN or positive infinity in GPU mask: '+name)
          if y==-math.inf: m['mask_expected']+=1
          if x==-math.inf and y==-math.inf:
            m['mask_matched']+=1
            continue
          if x==-math.inf or y==-math.inf:
            m['mask_mismatch']+=1
            continue
        if not math.isfinite(x) or not math.isfinite(y): raise ValueError('Nonfinite resident output: '+name)
        delta=abs(x-y); ratio=delta/(a+r*abs(y))
        m['outside_tolerance']+=int(ratio>1.)
        m['exact_mismatch']+=int(x!=y)
        m['max_abs_error']=max(m['max_abs_error'],delta)
        m['max_tolerance_ratio']=max(m['max_tolerance_ratio'],ratio)
    for name,c in masks.items():
      prob=observed[c['softmax_output']]
      metrics[name]['softmax_mask_nonzero']+=sum(v!=0 for v,y in zip(prob,expected[name],strict=True) if y==-math.inf)
    if i>=warmups: times.append(elapsed); readback.append(read_ms)
  results[pattern]=dict(outputs=metrics,compute_mean_ms=sum(times)/len(times),compute_min_ms=min(times),
                        compute_max_ms=max(times),readback_mean_ms=sum(readback)/len(readback))
print(json.dumps(dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
  region_sha256=meta['files']['region.onnx']['sha256'],warmups=warmups,samples=samples,
  load_ms=load_ms,patterns=results)))
"""


def valid_masks(meta):
  if not isinstance(meta,dict): return False
  masks=meta.get('mask_contracts',{})
  counts=meta.get('mask_counts',{})
  if not isinstance(masks,dict) or not isinstance(counts,dict): return False
  if 'mask_policy' not in meta:
    return not masks and not counts  # legacy finite-only evidence
  if meta['mask_policy']!=MASK_POLICY or set(counts)!=set(PATTERNS): return False
  if not isinstance(meta.get('outputs'),list) or not isinstance(meta.get('inputs'),list):
    return False
  if any(not isinstance(v,dict) or not isinstance(v.get('name'),str) for v in meta['inputs']+meta['outputs']): return False
  outputs={s['name']:s for s in meta['outputs']}
  indices,ops=meta.get('indices'),meta.get('operations')
  if not isinstance(indices,list) or not isinstance(ops,list) or len(indices)!=len(ops): return False
  weight_names,weight_hashes=meta.get('weight_names',[]),meta.get('weight_proto_sha256',[])
  if (not isinstance(weight_names,list) or not isinstance(weight_hashes,list) or len(weight_names)!=len(weight_hashes)
      or any(not isinstance(x,str) for x in weight_names) or len(set(weight_names))!=len(weight_names)): return False
  weights=dict(zip(weight_names,weight_hashes,strict=True))
  known=set(outputs)|{s['name'] for s in meta['inputs']}|set(weights)
  keys={'where_index','softmax_index','condition','score','constant','constant_sha256',
        'mask_when_true','softmax_output','shape'}
  soft_outputs=set()
  where_indices=set()
  for name,c in masks.items():
    if name not in outputs or not isinstance(c,dict) or set(c)!=keys: return False
    i,j=c['where_index'],c['softmax_index']
    if (type(i) is not int or type(j) is not int or i not in indices or j not in indices or i>=j
        or i in where_indices or ops[indices.index(i)]!='Where' or ops[indices.index(j)]!='Softmax'): return False
    where_indices.add(i)
    if any(not isinstance(c[k],str) or not c[k] for k in ('condition','score','constant','softmax_output')): return False
    soft=c['softmax_output']
    if (soft not in outputs or soft==name or soft in masks or soft in soft_outputs
        or outputs[name]['shape']!=c['shape'] or outputs[soft]['shape']!=c['shape']
        or outputs[name]['dtype']!=outputs[soft]['dtype'] or not c['shape']): return False
    soft_outputs.add(soft)
    sha=c['constant_sha256']
    if not isinstance(sha,str) or len(sha)!=64 or any(x not in '0123456789abcdef' for x in sha): return False
    if (weights.get(c['constant'])!=sha or c['condition'] not in known or c['score'] not in known
        or type(c['mask_when_true']) is not bool): return False
  for row in counts.values():
    if not isinstance(row,dict) or set(row)!=set(masks): return False
    for name,n in row.items():
      shape=masks[name]['shape']
      # A fully masked row was rejected by the original CPU evaluation.
      if type(n) is not int or not 0<=n<=math.prod(shape)-math.prod(shape[:-1]): return False
  return True


def anchor_mask_ready(meta):
  masks=meta.get('mask_contracts')
  counts=meta.get('mask_counts')
  if not isinstance(masks,dict) or not isinstance(counts,dict): return False
  c=masks.get('masked_fill')
  return (isinstance(c,dict) and c.get('where_index')==220 and c.get('softmax_index')==221
          and c.get('constant_sha256')==ANCHOR_MASK_SHA and c.get('condition')=='bitwise_not'
          and c.get('score')=='mul_14' and c.get('constant')=='val_330'
          and c.get('mask_when_true') is True and c.get('softmax_output')=='softmax'
          and c.get('shape')==[1,8,9,9]
          and all(isinstance(counts.get(pattern),dict) and counts[pattern].get('masked_fill')==288
                  for pattern in PATTERNS))


def valid_expansion(case,meta):
  from collections import Counter
  bounds=p.EXPANDED_REGION_LIMITS.get(case)
  if not bounds or not isinstance(meta,dict): return False
  e=meta.get('expansion')
  if not isinstance(e,dict) or set(e)!= {'required_indices','exit_names','weight_elements','operator_inventory','whole_operator_inventory'}:
    return False
  required=e['required_indices']
  count=16 if case=='region32' else 32
  if (not isinstance(required,list) or len(required)!=count or any(type(i) is not int for i in required)
      or required!=list(range(required[0],required[0]+count))
      or not set(required).issubset(meta['indices']) or not set(REGION16_INDICES).issubset(required)):
    return False
  if case=='region32' and required!=REGION16_INDICES: return False
  exits=e['exit_names']
  if (not isinstance(exits,list) or not exits or any(not isinstance(x,str) for x in exits)
      or len(set(exits))!=len(exits) or not set(exits).issubset({s['name'] for s in meta['outputs']})): return False
  n=e['weight_elements']
  if type(n) is not int or not 0<=n<=bounds['weights']: return False
  inv,whole=e['operator_inventory'],e['whole_operator_inventory']
  if inv!=dict(Counter(meta['operations'])) or not isinstance(whole,dict) or len(whole)!=26: return False
  if any(not isinstance(k,str) or not k or type(v) is not int or v<=0 for k,v in whole.items()): return False
  if sum(whole.values())!=440 or any(whole.get(k,0)<v for k,v in inv.items()): return False
  return anchor_mask_ready(meta)


def valid_plan(case,meta,data):
  # region_reference validates the original three-file contract, so check
  # the original subset separately from the additional resident fixtures.
  if case not in (*CASES,*EXPANDED_CASES) or not isinstance(meta,dict) or not isinstance(data,dict): return False
  bounds=p.EXPANDED_REGION_LIMITS.get(case)
  max_bytes=bounds['model_bytes'] if bounds else p.MAX_MODEL_BYTES
  files=meta.get('files')
  if not isinstance(files,dict): return False
  base=dict(meta,files={k:v for k,v in files.items() if k=='region.onnx' or k.startswith('input-') or k.startswith('output-')})
  if not p.region_reference(case,base,expanded=bool(bounds)) or not valid_masks(meta): return False
  if case=='region8' and (meta['indices']!=precision.INDICES or files['region.onnx']['sha256']!=precision.EXPECTED_REGION_SHA): return False
  if case=='region16' and not set(precision.INDICES).issubset(meta['indices']): return False
  if bounds and not valid_expansion(case,meta): return False
  plan,patterns=data.get('plan'),data.get('patterns')
  if not isinstance(plan,list) or not 1<=len(plan)<=len(meta['indices']) or not isinstance(patterns,dict) or set(patterns)!=set(PATTERNS):
    return False
  used=set(base['files'])
  ins={s['name']:s for s in meta['inputs']}
  outs={s['name']:s for s in meta['outputs']}
  specs={**ins,**outs}
  available=set(ins); covered=[]
  def file(name,size):
    if not isinstance(name,str) or name in used or name not in files: return False
    info=files[name]
    if (not isinstance(info,dict) or type(info.get('nbytes')) is not int or not 0<info['nbytes']<=max_bytes
        or (size is not None and info['nbytes']!=size)): return False
    sha=info.get('sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha): return False
    used.add(name)
    return True
  for j,row in enumerate(plan):
    if not isinstance(row,dict): return False
    kind,indices,a,b=(row.get(k) for k in ('kind','indices','inputs','outputs'))
    if (not isinstance(indices,list) or not indices or any(type(i) is not int or i not in meta['indices'] for i in indices)
        or not isinstance(a,list) or not a or any(not isinstance(x,str) or x not in available for x in a)
        or not isinstance(b,list) or not b
        or any(not isinstance(x,str) or x not in outs or x in available for x in b) or len(set(b))!=len(b)): return False
    ops=[meta['operations'][meta['indices'].index(i)] for i in indices]
    if kind=='native':
      if row.get('file')!=f'segment-{j}.onnx' or not file(row['file'],None): return False
      if 'LayerNormalization' in ops:
        if not bounds or ops!=['LayerNormalization'] or len(a)!=1 or len(b)!=1: return False
        sa,sb=specs[a[0]],specs[b[0]]
        if (sa['dtype'] not in ('FLOAT','FLOAT16') or sa['dtype']!=sb['dtype'] or sa['shape']!=sb['shape']
            or not sa['shape'] or not 1<=sa['shape'][-1]<=4096
            or (sa['shape'][-1]==64 and sa['dtype']=='FLOAT16')): return False
    elif kind=='reference_half':
      if ops!=['LayerNormalization'] or len(a)!=1 or len(b)!=1: return False
      if (specs[a[0]]['dtype']!='FLOAT16' or specs[b[0]]['dtype']!='FLOAT16'
          or specs[a[0]]['shape'][-1:]!=[64] or specs[a[0]]['shape']!=specs[b[0]]['shape']): return False
      eps=row.get('epsilon')
      if type(eps) not in (int,float) or not 0<eps<=.01: return False
      weights=row.get('weights')
      if not isinstance(weights,dict) or set(weights)!= {'scale','bias'}: return False
      for role,s in weights.items():
        name=f'weight-{indices[0]}-{role}.f32'
        if not isinstance(s,dict) or s!=dict(file=name,shape=[64],dtype='FLOAT16') or not file(name,256): return False
    elif kind=='wide_matmul':
      if ops!=['MatMul'] or len(a)!=2 or len(b)!=1: return False
      if any(specs[x]['dtype']!='FLOAT16' or not 2<=len(specs[x]['shape'])<=4 for x in a+b): return False
      if specs[a[0]]['shape'][-1]!=specs[a[1]]['shape'][-2]: return False
    else: return False
    available.update(b); covered.extend(indices)
  if covered!=meta['indices'] or available!=set(ins)|set(outs) or not any(r['kind']=='wide_matmul' for r in plan): return False
  for pattern,row in patterns.items():
    if not isinstance(row,dict): return False
    for role,specmap in (('inputs',ins),('outputs',outs)):
      mapping=row.get(role)
      if not isinstance(mapping,dict) or set(mapping)!=set(specmap): return False
      for j,(name,s) in enumerate(specmap.items()):
        filename=f'{pattern}-{role[:-1]}-{j}.f32'
        if mapping[name]!=dict(file=filename,shape=s['shape'],dtype=s['dtype']) or not file(filename,4*math.prod(s['shape'])): return False
        if pattern=='original' and files[filename]['sha256']!=files[s['file']]['sha256']: return False
  return used==set(files) and sum(v['nbytes'] for v in files.values())<=max_bytes


def liveness_estimate(meta,data):
  """Logical named tensor bytes at segment boundaries, not allocator RSS."""
  sizes={s['name']:math.prod(s['shape'])*(2 if s['dtype']=='FLOAT16' else 1 if s['dtype']=='BOOL' else 4)
         for s in meta['inputs']+meta['outputs']}
  plan=data['plan']
  exits=set(meta['expansion']['exit_names'])
  last_use={name:j for j,row in enumerate(plan) for name in row['inputs']}
  active={s['name'] for s in meta['inputs']}
  peak=sum(sizes[x] for x in active)
  for j,row in enumerate(plan):
    active.update(row['outputs'])
    peak=max(peak,sum(sizes[x] for x in active))
    active={x for x in active if x in exits or last_use.get(x,-1)>j}
  return dict(all_named_tensor_bytes=sum(sizes.values()),last_use_peak_named_tensor_bytes=peak,
              exit_tensor_bytes=sum(sizes[x] for x in exits),estimate_only=True)


def valid_report(meta,value):
  if not isinstance(meta,dict) or not isinstance(value,dict) or not valid_masks(meta): return False
  expected=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                region_sha256=meta['files']['region.onnx']['sha256'],warmups=WARMUPS,samples=SAMPLES)
  if any(value.get(k)!=v for k,v in expected.items()): return False
  patterns=value.get('patterns')
  if not isinstance(patterns,dict) or set(patterns)!=set(PATTERNS): return False
  t=value.get('load_ms')
  if type(t) not in (float,int) or not math.isfinite(t) or t<0: return False
  specs={s['name']:math.prod(s['shape']) for s in meta['outputs']}
  masks=meta.get('mask_contracts',{})
  for pattern,row in patterns.items():
    if not isinstance(row,dict): return False
    for k in ('compute_mean_ms','compute_min_ms','compute_max_ms','readback_mean_ms'):
      t=row.get(k)
      if type(t) not in (float,int) or not math.isfinite(t) or t<0: return False
    if not row['compute_min_ms']<=row['compute_mean_ms']<=row['compute_max_ms']: return False
    metrics=row.get('outputs')
    if not isinstance(metrics,dict) or set(metrics)!=set(specs): return False
    for name,m in metrics.items():
      if not isinstance(m,dict) or m.get('elements')!=specs[name]: return False
      n,x=m.get('outside_tolerance'),m.get('exact_mismatch')
      if type(n) is not int or type(x) is not int or not 0<=n<=x<=specs[name]*(WARMUPS+SAMPLES): return False
      if any(type(m.get(k)) not in (int,float) or not math.isfinite(m[k]) or m[k]<0 for k in ('max_abs_error','max_tolerance_ratio')): return False
      if (n==0)!=(m['max_tolerance_ratio']<=1.) or (x==0)!=(m['max_abs_error']==0.): return False
      mask_keys=('mask_expected','mask_matched','mask_mismatch','softmax_mask_nonzero')
      if name in masks:
        count=meta['mask_counts'][pattern][name]*(WARMUPS+SAMPLES)
        if any(type(m.get(k)) is not int or m[k]<0 for k in mask_keys): return False
        if (m['mask_expected']!=count or m['mask_matched']>count
            or not count-m['mask_matched']<=m['mask_mismatch']<=specs[name]*(WARMUPS+SAMPLES)-m['mask_matched']
            or m['softmax_mask_nonzero']>count
            or x>specs[name]*(WARMUPS+SAMPLES)-m['mask_matched']-m['mask_mismatch']): return False
      elif any(k in m for k in mask_keys): return False
  return True


def passed(case,row):
  if not isinstance(row,dict) or row.get('state')!='resident_region_passed': return False
  meta,data,gpu=(row.get(k) for k in ('reference','plan','gpu'))
  return (valid_plan(case,meta,data) and valid_report(meta,gpu)
          and all(all(m['outside_tolerance']==0 and (case!='region8' or m['exact_mismatch']==0)
                      and m.get('mask_mismatch',0)==0 and m.get('softmax_mask_nonzero',0)==0
                      and m.get('mask_expected',0)==m.get('mask_matched',0)
                      for m in r['outputs'].values()) for r in gpu['patterns'].values()))


def expansion_ready(receipt):
  if not isinstance(receipt,dict): return False
  if (receipt.get('state')!='resident_suite_passed' or receipt.get('scope')!=SCOPE
      or receipt.get('mask_policy')!=MASK_POLICY or receipt.get('source_commit')!=p.COMMA_COMMIT
      or receipt.get('sha256')!=p.COMMA_SHA or receipt.get('nbytes')!=p.COMMA_BYTES
      or receipt.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or receipt.get('model_identity_verified') is not True or receipt.get('resident_parity_verified') is not True
      or receipt.get('cases_passed')!=len(CASES)
      or any(receipt.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))):
    return False
  rows=receipt.get('cases')
  if not isinstance(rows,dict) or set(rows)!=set(CASES) or not all(passed(case,rows[case]) for case in CASES): return False
  meta=rows['region16']['reference']
  attention=rows['attention']['reference']
  return (meta['indices']==REGION16_INDICES and meta['files']['region.onnx']['sha256']==REGION16_SHA
          and attention['indices']==list(range(218,223))
          and attention['files']['region.onnx']['sha256']==ATTENTION_SHA
          and anchor_mask_ready(meta) and anchor_mask_ready(attention))


def run(target,stage,python,source,check,result,previous,diagnosis,rounding_receipt,*,expanded_receipt=None):
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory,stderr_tail
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
  if not precision.mismatch_ready(previous) or not rounding.diagnosis_ready(diagnosis) or not rounding_ready(rounding_receipt):
    raise ValueError('Exact prior region, precision and zero-error rounding receipts required')
  expanded=expanded_receipt is not None
  if expanded and not expansion_ready(expanded_receipt):
    raise ValueError('Successful exact region8/16 and attention mask receipt required')
  cases=EXPANDED_CASES if expanded else CASES
  required_indices=REGION16_INDICES
  result.update(cases={},planned_cases=list(cases),resident_parity_verified=False,mask_policy=MASK_POLICY)
  if expanded:
    result.update(expanded_parity_verified=False,expansion_policy=EXPANSION_POLICY,
                  prerequisite_region16_sha256=REGION16_SHA,workload_limits=p.EXPANDED_REGION_LIMITS)
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang required')
  for case in cases:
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
      with tempfile.TemporaryDirectory(prefix='resident-',dir=stage) as work:
        work=Path(work)
        limits=dict(case=case,elements=p.MAX_ELEMENTS,weights=p.MAX_WEIGHT_ELEMENTS,macs=p.MAX_MACS,model_bytes=p.MAX_MODEL_BYTES)
        if expanded: limits.update(p.EXPANDED_REGION_LIMITS[case],required_indices=required_indices)
        report=work/'region-reference.json'
        try:
          run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(work),str(p.COMMA_BYTES),p.COMMA_SHA,
                     json.dumps(limits)],report,work,case_check,max_bytes=262144 if expanded else 131072)
        finally:
          diag=work/'region-diagnostics.json'
          if diag.is_file() and not diag.is_symlink() and 0<diag.stat().st_size<=(65536 if expanded else 16384):
            row['diagnostics']=json.loads(diag.read_text())
        meta=json.loads(report.read_text())
        plan_path=work/'resident-plan.json'
        if plan_path.is_symlink() or not plan_path.is_file() or not 0<plan_path.stat().st_size<=(262144 if expanded else 65536):
          raise ValueError('Missing bounded resident plan')
        data=json.loads(plan_path.read_text())
        if meta.get('mask_policy')!=MASK_POLICY or not valid_plan(case,meta,data):
          raise ValueError('Invalid resident plan evidence')
        if expanded and (meta['expansion']['required_indices']!=required_indices or not anchor_mask_ready(meta)):
          raise ValueError('Expanded region must retain verified attention mask and previous anchor')
        if case=='region8':
          old=previous['cases']['region8']['reference']
          if any(meta['files'].get(k)!=v for k,v in old['files'].items()):
            raise ValueError('Prior region8 fixture not reproduced')
        for name,info in meta['files'].items():
          f=work/name
          if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['nbytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError('Resident fixture identity mismatch')
        row.update(reference=meta,plan=data)
        if expanded: row['liveness_estimate']=liveness_estimate(meta,data)
        archive=work/'source.tar'
        run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',p.TINYGRAD_COMMIT,'tinygrad'],archive,work,case_check)
        extract_source(archive,work)
        output=work/'resident-gpu.json'
        run_child([str(python),'-I','-B','-S','-c',GPU_WORKER,str(work),str(WARMUPS),str(SAMPLES),
                   str(p.ATOL),str(p.RTOL),str(p.FP16_ATOL),str(p.FP16_RTOL)],output,work,case_check,
                  max_bytes=262144 if expanded else 131072,profile='host-clang',clang=clang)
        row['worker_stderr_tail']=stderr_tail(work/'resident-gpu.json.stderr')
        value=json.loads(output.read_text())
        if not valid_report(meta,value): raise ValueError('Invalid resident GPU evidence')
        case_check()
        row.update(state='resident_region_passed',gpu=value)
        if not passed(case,row): row['state']='resident_region_mismatch'
    except Exception as error:
      row['error']=str(error)[:800]
      if hasattr(error,'stderr_tail'): row['worker_stderr_tail']=error.stderr_tail
    finally:
      row['minimum_available_bytes']=minimum
      row['after_cleanup_available_bytes']=meminfo_bytes().get('MemAvailable_bytes',0)
    if guard_error is not None: raise guard_error
    check()
    if not passed(case,row): break
    if expanded: required_indices=row['reference']['indices']
  count=sum(passed(case,result['cases'].get(case)) for case in cases)
  if expanded:
    result.update(state='expanded_suite_passed' if count==len(cases) else 'expanded_suite_incomplete',
                  cases_passed=count,expanded_parity_verified=count==len(cases))
  else:
    result.update(state='resident_suite_passed' if count==len(cases) else 'resident_suite_incomplete',
                  cases_passed=count,resident_parity_verified=count==len(cases))
