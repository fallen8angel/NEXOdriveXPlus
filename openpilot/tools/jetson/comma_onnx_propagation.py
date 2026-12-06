"""Exact failed region32 synthetic propagation diagnostics, never production inference."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as r

RECEIPT = 'nexo-comma-onnx-propagation.json'
SCOPE = 'pinned_onnx_region32_propagation_synthetic_only'
INDICES = list(range(193,225))
REGION_SHA = '17b995c9a3a24cbb29fef15009e0160ed71a30373794e4fb68d0cf36f1746b19'
PROFILES = ('split_current','wide_prefix','wide_prefix_half512')
LOCAL_INDICES = list(range(193,219))+[222]
WIDE_OPS = ('Sigmoid','Mul','Add','Gemm','MatMul','LayerNormalization')
FILE_LIMIT = 16*1024**2
REPORT_LIMIT = 524288


def mismatch_ready(receipt):
  if not isinstance(receipt,dict): return False
  if (receipt.get('state')!='expanded_suite_incomplete' or receipt.get('scope')!=r.EXPANDED_SCOPE
      or receipt.get('expansion_policy')!=r.EXPANSION_POLICY or receipt.get('mask_policy')!=r.MASK_POLICY
      or receipt.get('source_commit')!=p.COMMA_COMMIT or receipt.get('sha256')!=p.COMMA_SHA
      or receipt.get('nbytes')!=p.COMMA_BYTES or receipt.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or receipt.get('model_identity_verified') is not True or receipt.get('cases_passed')!=0
      or any(receipt.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified',
                                                 'resident_parity_verified','expanded_parity_verified'))):
    return False
  cases=receipt.get('cases')
  if not isinstance(cases,dict) or set(cases)!={'region32'}: return False
  row=cases['region32']
  if not isinstance(row,dict) or row.get('state')!='resident_region_mismatch': return False
  m,d,g=(row.get(k) for k in ('reference','plan','gpu'))
  if not r.valid_plan('region32',m,d) or not r.valid_report(m,g): return False
  if m['indices']!=INDICES or m['files']['region.onnx']['sha256']!=REGION_SHA: return False
  for pattern in r.PATTERNS:
    out=g['patterns'][pattern]['outputs']
    if (not out['matmul']['outside_tolerance'] or not out['matmul_1']['outside_tolerance']
        or out['masked_fill']['mask_mismatch'] or out['masked_fill']['softmax_mask_nonzero']):
      return False
  return True


# Recreate the exact original region and all existing fixture hashes.
# Additional node models are separate, bounded and never installed.
CPU_WORKER = r.CPU_WORKER.replace(
  "if selector in ('region32','region64'):\n    required=limits.get('required_indices',[])",
  "if selector in ('region32','region64'):\n    if indices!=list(range(193,225)): return 'exact_failed_region32',None\n    required=limits.get('required_indices',[])").replace(
  "print(json.dumps(dict(case=selector,mask_policy=",r"""
if indices!=list(range(193,225)): raise ValueError('Exact failed region32 required')
extra={}
def save_extra(name,data):
  if name in extra or sum(v['nbytes'] for v in extra.values())+len(data)>16*1024**2:
    raise ValueError('Propagation fixture byte budget')
  with (stage/name).open('xb') as f: f.write(data)
  extra[name]=dict(nbytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def node_model(n,ins,outs,constants,name,wide=False):
  ns=[n]
  if wide:
    # Explicit float32 experiment, retaining original attributes and
    # original FP16 initializers. Cast output back at original boundary.
    casts=[]; new_inputs=[]
    for j,x in enumerate(n.input):
      z='__prop_input_'+str(j)
      casts.append(helper.make_node('Cast',[x],[z],to=onnx.TensorProto.FLOAT))
      new_inputs.append(z)
    copied=onnx.NodeProto()
    copied.CopyFrom(n)
    del copied.input[:]; copied.input.extend(new_inputs)
    del copied.output[:]; copied.output.extend(['__prop_output'])
    ns=casts+[copied,helper.make_node('Cast',['__prop_output'],outs,to=onnx.TensorProto.FLOAT16)]
  m=helper.make_model(helper.make_graph(ns,'isolated_node',[vi(x) for x in ins],
    [vi(x) for x in outs],initializer=constants),opset_imports=list(model.opset_import),ir_version=model.ir_version)
  onnx.checker.check_model(m,full_check=True)
  save_extra(name,m.SerializeToString())
nodes=[]
for i in indices:
  n=graph.node[i]
  ins=list(dict.fromkeys(x for x in n.input if x and x not in initializers))
  outs=list(n.output)
  const=[initializers[x] for x in dict.fromkeys(n.input) if x in initializers]
  row=dict(index=i,op=n.op_type,inputs=ins,outputs=outs,file='node-'+str(i)+'.onnx')
  node_model(n,ins,outs,const,row['file'])
  if (i<=208 and n.op_type in ('Sigmoid','Mul','Add','Gemm','MatMul','LayerNormalization')
      and len(outs)==1 and all(x and types[x]==onnx.TensorProto.FLOAT16 for x in n.input)
      and types[outs[0]]==onnx.TensorProto.FLOAT16):
    row['wide_file']='wide-'+str(i)+'.onnx'
    node_model(n,ins,outs,const,row['wide_file'],True)
  if i==206:
    x,w,b=n.input
    attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
    if (n.op_type!='LayerNormalization' or shapes[x][-1]!=512 or shapes[w]!=(512,) or shapes[b]!=(512,)
        or any(types[k]!=onnx.TensorProto.FLOAT16 for k in (x,w,b)) or w not in initializers or b not in initializers):
      raise ValueError('Unexpected exact width-512 affine contract')
    row['epsilon']=attrs.get('epsilon',1e-5)
    row['weights']={}
    for role,key in [('scale',w),('bias',b)]:
      fn='norm512-'+role+'.f32'
      v=numpy_helper.to_array(initializers[key])
      if not np.isfinite(v).all(): raise ValueError('Invalid norm512 weights')
      save_extra(fn,v.astype('<f4').tobytes())
      row['weights'][role]=dict(file=fn,shape=[512],dtype='FLOAT16')
  nodes.append(row)
(stage/'propagation-plan.json').write_text(json.dumps(dict(nodes=nodes,files=extra)))
print(json.dumps(dict(case=selector,mask_policy=""")

# Reuse CUDA provenance checks, original fixture loading, existing proven
# width64 and dynamic MatMul implementations. The original baseline is
# also rerun independently by the unchanged resident worker.
GPU_PREFIX, GPU_LOOP = r.GPU_WORKER.split('results={}\nfor pattern,row in patterns.items():',1)
GPU_WORKER = GPU_PREFIX + r"""
diag=json.loads((stage/'propagation-plan.json').read_text())
nodes=diag['nodes']
def extra_verified(name):
  raw=(stage/name).read_bytes()
  f=diag['files'][name]
  if len(raw)!=f['nbytes'] or hashlib.sha256(raw).hexdigest()!=f['sha256']:
    raise ValueError('Diagnostic fixture hash mismatch')
  return raw
native_nodes={}; wide_nodes={}
for row in nodes:
  i=row['index']
  for key,registry in [('file',native_nodes),('wide_file',wide_nodes)]:
    if key not in row: continue
    extra_verified(row[key])
    runner=OnnxRunner(stage/row[key]).to('CUDA')
    if set(runner.graph_inputs)!=set(row['inputs']) or tuple(runner.graph_outputs)!=tuple(row['outputs']):
      raise ValueError('Diagnostic node interface mismatch')
    registry[i]=runner
overrides={row['indices'][0]:(j,row) for j,row in enumerate(plan) if row['kind']!='native'}
def norm512(x,w,b,eps):
  # Candidate only: same explicit half rounding as the width64
  # study, with width512 reduction. It may fail the CPU reference.
  mean=round16(wide(round16(wide(x).sum(axis=-1,keepdim=True)))/512)
  centered=round16(wide(x)-wide(mean))
  sq=round16(wide(centered)*wide(centered))
  var=round16(wide(round16(wide(sq).sum(axis=-1,keepdim=True)))/512)
  std=round16(wide(round16(wide(var)+half(eps))).sqrt())
  inv=round16(1/wide(std))
  return round16(wide(round16(wide(round16(wide(centered)*wide(inv)))*wide(w)))+wide(b))
def extra_tensor(s):
  vals=struct.unpack('<'+'f'*math.prod(s['shape']),extra_verified(s['file']))
  if not all(math.isfinite(v) for v in vals): raise ValueError('Nonfinite diagnostic weight')
  return Tensor(list(vals),device='CUDA',dtype=dtypes.float16).reshape(tuple(s['shape'])).realize()
n512=nodes[206-193]
w512=[extra_tensor(n512['weights'][k]) for k in ('scale','bias')]
def node_run(row,state,profile):
  i=row['index']
  args=[state[x] for x in row['inputs']]
  out=row['outputs'][0]
  if i in overrides:
    j,s=overrides[i]
    if s['kind']=='reference_half': values={out:norm(args[0],*weights[j],s['epsilon'])}
    elif s['kind']=='wide_matmul': values={out:round16(wide(args[0]).matmul(wide(args[1])))}
    else: raise ValueError('Unexpected precision override')
  elif profile=='wide_prefix_half512' and i==206:
    values={out:norm512(args[0],*w512,row['epsilon'])}
  else:
    runner=wide_nodes[i] if profile!='split_current' and i in wide_nodes else native_nodes[i]
    values=runner(dict(zip(row['inputs'],args,strict=True)))
  return {name:contract(name,values[name].realize()) for name in row['outputs']}
def execute_diagnostic(feeds,profile):
  # No oracle injection in connected profiles. Only original boundaries
  # are uploaded; outputs of each actual GPU node feed the next.
  state=dict(feeds)
  for row in nodes: state.update(node_run(row,state,profile))
  gpu.synchronize()
  return state
def local_metric(name,got,want):
  a,b=(half_atol,half_rtol) if specs[name]['dtype']=='FLOAT16' else (atol,rtol)
  m=dict(elements=len(want),outside_tolerance=0,exact_mismatch=0,max_abs_error=0.,max_tolerance_ratio=0.)
  for x,y in zip(got,want,strict=True):
    if not math.isfinite(x) or not math.isfinite(y): raise ValueError('Nonfinite same-input diagnostic')
    delta=abs(x-y); ratio=delta/(a+b*abs(y))
    m['outside_tolerance']+=int(ratio>1.)
    m['exact_mismatch']+=int(x!=y)
    m['max_abs_error']=max(m['max_abs_error'],delta)
    m['max_tolerance_ratio']=max(m['max_tolerance_ratio'],ratio)
  return m
local={}
for pattern,row in patterns.items():
  reference={**row['inputs'],**row['outputs']}
  local[pattern]={}
  for n in nodes:
    i=n['index']
    if i>218 and i!=222: continue
    print('phase=same_input_'+pattern+'_'+str(i),file=sys.stderr,flush=True)
    # CPU reference inputs ONLY in this explicitly isolated diagnostic.
    state={x:contract(x,tensor(reference[x])) for x in n['inputs']}
    variants=('split_current','wide_prefix','wide_prefix_half512') if i==206 else (
      ('split_current','wide_prefix') if i in wide_nodes else ('split_current',))
    local[pattern][str(i)]={}
    for profile in variants:
      values=node_run(n,state,profile)
      local[pattern][str(i)][profile]={x:local_metric(x,t.cast(dtypes.float32).reshape(-1).data().tolist(),
                                                    floats(reference[x])) for x,t in values.items()}
    gpu.synchronize()
profiles={}
for profile in ('split_current','wide_prefix','wide_prefix_half512'):
  print('phase=connected_'+profile,file=sys.stderr,flush=True)
""" + '\n'.join('  '+line for line in ('results={}\nfor pattern,row in patterns.items():'+GPU_LOOP.split('print(json.dumps(dict(device=',1)[0]).replace(
  'state=execute(feeds)','state=execute_diagnostic(feeds,profile)').splitlines()) + r"""
  profiles[profile]=dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
    region_sha256=meta['files']['region.onnx']['sha256'],warmups=warmups,samples=samples,
    load_ms=load_ms,patterns=results)
print(json.dumps(dict(local=local,profiles=profiles)))
"""


def valid_manifest(meta,manifest):
  if not isinstance(manifest,dict) or set(manifest)!= {'nodes','files'}: return False
  nodes,files=manifest['nodes'],manifest['files']
  if not isinstance(nodes,list) or len(nodes)!=32 or not isinstance(files,dict): return False
  specs={s['name']:s for s in meta['inputs']+meta['outputs']}
  available={s['name'] for s in meta['inputs']}
  used=set()
  def file(name):
    info=files.get(name)
    if not isinstance(info,dict) or type(info.get('nbytes')) is not int or not 0<info['nbytes']<=FILE_LIMIT: return False
    sha=info.get('sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(x not in '0123456789abcdef' for x in sha): return False
    used.add(name)
    return True
  for i,n in zip(INDICES,nodes,strict=True):
    if not isinstance(n,dict) or n.get('index')!=i or n.get('op')!=meta['operations'][i-193]: return False
    ins,outs=n.get('inputs'),n.get('outputs')
    if (not isinstance(ins,list) or not ins or any(not isinstance(x,str) or x not in available for x in ins)
        or not isinstance(outs,list) or not outs or any(not isinstance(x,str) or x not in specs or x in available for x in outs)
        or len(set(outs))!=len(outs)): return False
    if n.get('file')!=f'node-{i}.onnx' or not file(n['file']): return False
    if 'wide_file' in n:
      if i>208 or n['op'] not in WIDE_OPS or n['wide_file']!=f'wide-{i}.onnx' or not file(n['wide_file']): return False
    if i==206:
      weights=n.get('weights')
      if (not isinstance(weights,dict) or set(weights)!= {'scale','bias'} or type(n.get('epsilon')) not in (int,float)
          or not 0<n['epsilon']<=.01 or specs[ins[0]]['shape'][-1:]!=[512]): return False
      for role,w in weights.items():
        name='norm512-'+role+'.f32'
        if w!=dict(file=name,shape=[512],dtype='FLOAT16') or not file(name) or files[name]['nbytes']!=2048: return False
    available.update(outs)
  return (available==set(specs) and used==set(files) and sum(v['nbytes'] for v in files.values())<=FILE_LIMIT
          and all('wide_file' in nodes[i-193] for i in (193,195,197,198,200,206,207)))


def valid_local(meta,manifest,local):
  if not isinstance(local,dict) or set(local)!=set(r.PATTERNS): return False
  specs={s['name']:math.prod(s['shape']) for s in meta['outputs']}
  nodes={n['index']:n for n in manifest['nodes']}
  for row in local.values():
    if not isinstance(row,dict) or set(row)!={str(i) for i in LOCAL_INDICES}: return False
    for i in LOCAL_INDICES:
      n=nodes[i]; variants=row[str(i)]
      keys={'split_current'}|({'wide_prefix'} if 'wide_file' in n else set())|({'wide_prefix_half512'} if i==206 else set())
      if not isinstance(variants,dict) or set(variants)!=keys: return False
      for outputs in variants.values():
        if not isinstance(outputs,dict) or set(outputs)!=set(n['outputs']): return False
        for name,m in outputs.items():
          if not isinstance(m,dict) or m.get('elements')!=specs[name]: return False
          a,b=m.get('outside_tolerance'),m.get('exact_mismatch')
          if type(a) is not int or type(b) is not int or not 0<=a<=b<=specs[name]: return False
          if any(type(m.get(k)) not in (int,float) or not math.isfinite(m[k]) or m[k]<0
                 for k in ('max_abs_error','max_tolerance_ratio')): return False
          if (a==0)!=(m['max_tolerance_ratio']<=1.) or (b==0)!=(m['max_abs_error']==0.): return False
  return True


def candidates(meta,plan,report):
  if not isinstance(report,dict) or not isinstance(report.get('profiles'),dict) or set(report['profiles'])!=set(PROFILES):
    raise ValueError('Incomplete connected profile evidence')
  passing=[]
  for name,g in report['profiles'].items():
    if not r.valid_report(meta,g): raise ValueError('Invalid connected profile evidence')
    if r.passed('region32',dict(state='resident_region_passed',reference=meta,plan=plan,gpu=g)):
      passing.append(name)
  return passing


def run(target,stage,python,source,check,result,prior,failed):
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory
  if not r.expansion_ready(prior) or not mismatch_ready(failed):
    raise ValueError('Exact successful masked suite and failed region32 receipt required')
  old=failed['cases']['region32']
  result.update(diagnostic_complete=False,baseline_mismatch_reproduced=False,candidate_region32_parity=False,
                candidate_profiles=[],region_sha256=REGION_SHA,region_indices=INDICES)
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang required')
  limits=dict(case='region32',**p.EXPANDED_REGION_LIMITS['region32'],required_indices=r.REGION16_INDICES)
  reference=stage/'region-reference.json'
  run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(stage),str(p.COMMA_BYTES),p.COMMA_SHA,
             json.dumps(limits)],reference,stage,check,max_bytes=262144)
  meta=json.loads(reference.read_text())
  plan=json.loads((stage/'resident-plan.json').read_text())
  manifest_path=stage/'propagation-plan.json'
  if manifest_path.is_symlink() or not 0<manifest_path.stat().st_size<=65536: raise ValueError('Diagnostic manifest size')
  manifest=json.loads(manifest_path.read_text())
  if (not r.valid_plan('region32',meta,plan) or meta['indices']!=INDICES or meta['files']!=old['reference']['files']
      or plan!=old['plan'] or not valid_manifest(meta,manifest)):
    raise ValueError('Exact failed region and fixture identity not reproduced')
  for files in (meta['files'],manifest['files']):
    for name,info in files.items():
      f=stage/name
      if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['nbytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=info['sha256']:
        raise ValueError('Propagation fixture integrity')
      check()
  result.update(reference=meta,plan=plan,manifest=manifest)
  archive=stage/'source.tar'
  run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',p.TINYGRAD_COMMIT,'tinygrad'],archive,stage,check)
  extract_source(archive,stage)
  def gpu(worker,name):
    out=stage/name
    run_child([str(python),'-I','-B','-S','-c',worker,str(stage),str(r.WARMUPS),str(r.SAMPLES),
               str(p.ATOL),str(p.RTOL),str(p.FP16_ATOL),str(p.FP16_RTOL)],out,stage,check,
              max_bytes=REPORT_LIMIT,profile='host-clang',clang=clang)
    return json.loads(out.read_text())
  baseline=gpu(r.GPU_WORKER,'propagation-baseline.json')
  if not r.valid_report(meta,baseline): raise ValueError('Invalid original baseline')
  result['baseline']=baseline
  reproduced=all(row['outputs']['matmul']['outside_tolerance']>0 and row['outputs']['matmul_1']['outside_tolerance']>0
                 for row in baseline['patterns'].values())
  if not reproduced: raise ValueError('Original mismatch not reproduced; investigate before candidate testing')
  result['baseline_mismatch_reproduced']=True
  report=gpu(GPU_WORKER,'propagation-gpu.json')
  if not valid_local(meta,manifest,report.get('local')): raise ValueError('Invalid same-input diagnostic evidence')
  passing=candidates(meta,plan,report)
  check()
  result.update(state='propagation_diagnosed',diagnostic_complete=True,diagnostic=report,
                candidate_profiles=passing,candidate_region32_parity=bool(passing))
