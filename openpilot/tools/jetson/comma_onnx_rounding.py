"""Isolated region8 normalization-rounding study; no production inference."""
from __future__ import annotations

import hashlib
import json
import math
import sys

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_precision as precision

RECEIPT = 'nexo-comma-onnx-rounding.json'
SCOPE = 'pinned_onnx_region8_rounding_synthetic_only'
PROFILES = ('native','wide_final','mixed_affine','reference_half')
PATTERNS = ('original','shifted','varied')
STAGES = ('mean','centered','squared','variance','variance_eps','std','inv_std','normalized','scaled','affine')
STAGE_ELEMENTS = dict(mean=72,centered=4608,squared=4608,variance=72,variance_eps=72,
                      std=72,inv_std=72,normalized=4608,scaled=4608,affine=4608)
OUTPUT_ELEMENTS = dict(split_split_0=4608,split_split_1=4608,split_split_2=4608,
                       squeeze=4608,squeeze_1=4608,squeeze_2=4608,layer_norm_6=4608,
                       layer_norm_7=4608,transpose_2=4608,matmul=648)
REPEATS = 3


def diagnosis_ready(receipt):
  if not isinstance(receipt,dict): return False
  if (receipt.get('state')!='precision_diagnosed' or receipt.get('scope')!=precision.SCOPE
      or receipt.get('source_commit')!=p.COMMA_COMMIT or receipt.get('sha256')!=p.COMMA_SHA
      or receipt.get('nbytes')!=p.COMMA_BYTES or receipt.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or receipt.get('region_sha256')!=precision.EXPECTED_REGION_SHA
      or receipt.get('region_indices')!=precision.INDICES
      or any(receipt.get(k) is not True for k in ('diagnostic_complete','exact_region_reproduced',
            'model_identity_verified','original_mismatch_reproduced'))
      or any(receipt.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))
      or not precision.valid_report(receipt.get('precision'))): return False
  rows=receipt['precision']['cases']
  return (rows['original_graph']['outside_tolerance']>0
          and rows['native_cpu_inputs']['outside_tolerance']>0
          and rows['fp32_cpu_inputs']['max_abs_error']==0
          and rows['fp32_gpu_same_input']['max_abs_error']==0
          and rows['fp32_gpu_inputs']['outside_tolerance']>0
          and rows['fp32_norm_fp32_matmul']['outside_tolerance']>0
          and rows['independent_cpu_reference']['max_abs_error']==0)


# The installed ONNX ReferenceEvaluator is still the final oracle. Separately
# reconstruct numpy half-precision stages and record whether the reconstructed
# affine output actually matches that oracle. Never silently redefine it.
CPU_WORKER = precision.CPU_WORKER.replace('print(json.dumps(dict(case=selector,',r"""
if onnx.__version__!='1.23.0':
  raise ValueError('Expected previously measured ONNX 1.23.0 reference')
rounding = {}
def fixture(filename,value):
  if not np.isfinite(value).all(): raise ValueError('Nonfinite rounding reference')
  data=value.astype('<f4').tobytes()
  with (stage/filename).open('xb') as f: f.write(data)
  return dict(file=filename,nbytes=len(data),sha256=hashlib.sha256(data).hexdigest(),shape=list(value.shape))
def trace_half(x,w,b,epsilon):
  x=x.astype(np.float16)
  mean=np.sum(x,axis=-1,keepdims=True,dtype=np.float16)/64
  centered=x-mean
  squared=centered*centered
  variance=np.sum(squared,axis=-1,keepdims=True,dtype=np.float16)/64
  variance_eps=variance+epsilon
  std=np.sqrt(variance_eps)
  inv_std=np.reciprocal(std)
  normalized=centered*inv_std
  scaled=normalized*w
  affine=scaled+b
  vals=dict(mean=mean,centered=centered,squared=squared,variance=variance,
            variance_eps=variance_eps,std=std,inv_std=inv_std,normalized=normalized,
            scaled=scaled,affine=affine)
  if any(v.dtype!=np.float16 for v in vals.values()):
    raise ValueError('Unexpected numpy reference intermediate dtype')
  return vals
if len(inputs)!=1 or inputs[0]!='permute_1' or shapes[inputs[0]]!=(3,1,8,9,64):
  raise ValueError('Unexpected exact region input')
for pattern in ('original','shifted','varied'):
  x=feeds[inputs[0]]
  v=np.arange(x.size,dtype=np.int32).reshape(x.shape)
  if pattern=='shifted':
    x=(((v*11+3)%47-23)/64+0.125).astype(np.float16)
  elif pattern=='varied':
    x=((((v*13+5)%61-30)/64)*(1+(v//64)%3)/2).astype(np.float16)
  vals=ReferenceEvaluator(sub).run(outputs,{inputs[0]:x})
  refs=dict(zip(outputs,vals,strict=True))
  row=dict(input=fixture(pattern+'-input.f32',x),outputs={},traces={},cpu_trace_exact={})
  for j,name in enumerate(outputs):
    z=refs[name]
    if z.dtype!=np.float16 or z.shape!=shapes[name]:
      raise ValueError('Unexpected rounding CPU output')
    row['outputs'][name]=fixture(pattern+'-out-'+str(j)+'.f32',z)
  for label,i in [('q',215),('k',216)]:
    n=graph.node[i]
    w,b=[numpy_helper.to_array(initializers[key]) for key in n.input[1:]]
    trace=trace_half(refs[n.input[0]],w,b,extra[label]['epsilon'])
    row['cpu_trace_exact'][label]=bool(np.array_equal(trace['affine'],refs[n.output[0]]))
    row['traces'][label]={name:fixture(pattern+'-'+label+'-'+name+'.f32',z) for name,z in trace.items()}
  rounding[pattern]=row
(stage/'rounding-fixtures.json').write_text(json.dumps(rounding))
print(json.dumps(dict(case=selector,""")

# Use original runner on every fresh synthetic input, and replace only the
# two normalization outputs and the MatMul in a separate diagnostic branch.
# All four candidates are predeclared. Compare every original output and
# expose the reference-like half stages independently.
GPU_WORKER = precision.GPU_WORKER.split('feeds={',1)[0] + r"""
fixtures=json.loads((stage/'rounding-fixtures.json').read_text())
patterns=('original','shifted','varied')
profiles=('native','wide_final','mixed_affine','reference_half')
if set(fixtures)!=set(patterns): raise ValueError('Missing rounding patterns')
def fixture(info):
  raw=(stage/info['file']).read_bytes()
  if len(raw)!=info['nbytes'] or hashlib.sha256(raw).hexdigest()!=info['sha256']:
    raise ValueError('Rounding fixture identity mismatch')
  data=array.array('f'); data.frombytes(raw)
  if sys.byteorder!='little': data.byteswap()
  if len(data)!=math.prod(info['shape']) or not all(math.isfinite(x) for x in data):
    raise ValueError('Invalid rounding fixture')
  return data.tolist()
def rounding_weight(label,role,dt):
  info=extra[label]['files'][role]
  return tensor(fixture(dict(info,shape=[64])),(64,),dt)
def round16(t):
  return t.cast(dtypes.float16).realize()
def wide(t):
  return t.cast(dtypes.float32)
def norm_profile(label,actual,profile):
  e=extra[label]
  x=tensor(read(actual[e['input']],shape),shape)
  eps=e['epsilon']
  w,b=[rounding_weight(label,r,dtypes.float16) for r in ('scale','bias')]
  if profile=='reference_half':
    # Explicit storage at each FP16 boundary. Wide reduction accumulation
    # followed by half sum mirrors the investigated numpy reference path.
    mean=round16(wide(round16(wide(x).sum(axis=-1,keepdim=True)))/64)
    centered=round16(wide(x)-wide(mean))
    squared=round16(wide(centered)*wide(centered))
    variance=round16(wide(round16(wide(squared).sum(axis=-1,keepdim=True)))/64)
    variance_eps=round16(wide(variance)+half(eps))
    std=round16(wide(variance_eps).sqrt())
    inv_std=round16(1/wide(std))
    normalized=round16(wide(centered)*wide(inv_std))
    scaled=round16(wide(normalized)*wide(w))
    affine=round16(wide(scaled)+wide(b))
    trace=dict(mean=mean,centered=centered,squared=squared,variance=variance,
               variance_eps=variance_eps,std=std,inv_std=inv_std,normalized=normalized,scaled=scaled,affine=affine)
  else:
    x=wide(x)
    centered=x-x.mean(axis=-1,keepdim=True)
    var=(centered*centered).mean(axis=-1,keepdim=True)
    normalized=centered*(var+eps).rsqrt()
    if profile=='mixed_affine':
      normalized=round16(normalized)
      scaled=round16(wide(normalized)*wide(w))
      affine=round16(wide(scaled)+wide(b))
    else:
      affine=round16(normalized*wide(w)+wide(b))
    trace={}
  return read(affine,shape),trace
def metrics(a,b):
  m=compare(a,b)
  m['exact_mismatch']=sum(x!=y for x,y in zip(a,b,strict=True))
  return m
def combine(old,new):
  if old is None: return dict(new)
  if old['elements']!=new['elements']: raise ValueError('Inconsistent metric size')
  return dict(elements=old['elements'],outside_tolerance=old['outside_tolerance']+new['outside_tolerance'],
              exact_mismatch=old['exact_mismatch']+new['exact_mismatch'],
              max_abs_error=max(old['max_abs_error'],new['max_abs_error']),
              max_tolerance_ratio=max(old['max_tolerance_ratio'],new['max_tolerance_ratio']))
all_rows={}
for pattern in patterns:
  row=fixtures[pattern]
  input_data=fixture(row['input'])
  expected={k:fixture(v) for k,v in row['outputs'].items()}
  trace_refs={label:{k:fixture(v) for k,v in ref.items()} for label,ref in row['traces'].items()}
  profile_rows={name:dict(outputs={},mean_ms=0.) for name in profiles}
  trace_metrics={'q':{},'k':{}}
  for iteration in range(3):
    for profile in profiles:
      print('phase=rounding_'+pattern+'_'+profile+'_'+str(iteration),file=sys.stderr,flush=True)
      start=time.perf_counter()
      actual=runner({'permute_1':tensor(input_data,row['input']['shape'])})
      result={s['name']:read(actual[s['name']],s['shape']) for s,_ in outputs}
      if profile!='native':
        q,qt=norm_profile('q',actual,profile)
        k,kt=norm_profile('k',actual,profile)
        result['layer_norm_6']=q
        result['layer_norm_7']=k
        result['transpose_2']=read(tensor(k,shape).transpose(-1,-2),(1,8,64,9))
        result['matmul']=product(q,k,True)
        if profile=='reference_half':
          for label,trace in [('q',qt),('k',kt)]:
            for name,z in trace.items():
              ref=row['traces'][label][name]
              m=metrics(read(z,ref['shape']),trace_refs[label][name])
              trace_metrics[label][name]=combine(trace_metrics[label].get(name),m)
      gpu.synchronize()
      elapsed=(time.perf_counter()-start)*1000
      r=profile_rows[profile]
      r['mean_ms']+=elapsed/3
      for name,want in expected.items():
        m=metrics(result[name],want)
        r['outputs'][name]=combine(r['outputs'].get(name),m)
  all_rows[pattern]=dict(profiles=profile_rows,trace=trace_metrics,cpu_trace_exact=row['cpu_trace_exact'])
print(json.dumps(dict(device='CUDA',host_renderer=host,gpu_renderer=renderer,gpu_arch=gpu.arch,
  region_sha256=meta['files']['region.onnx']['sha256'],atol=half_atol,rtol=half_rtol,
  repeats=3,patterns=all_rows)))
"""


def valid_metrics(value,elements):
  if not isinstance(value,dict) or value.get('elements')!=elements: return False
  n,x=value.get('outside_tolerance'),value.get('exact_mismatch')
  if type(n) is not int or type(x) is not int or not 0<=n<=x<=elements*REPEATS: return False
  if any(type(value.get(k)) not in (float,int) or not math.isfinite(value[k]) or value[k]<0
         for k in ('max_abs_error','max_tolerance_ratio')): return False
  return ((n==0)==(value['max_tolerance_ratio']<=1.)
          and (x==0)==(value['max_abs_error']==0.))


def valid_report(value):
  if not isinstance(value,dict): return False
  expected=dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
                region_sha256=precision.EXPECTED_REGION_SHA,atol=p.FP16_ATOL,rtol=p.FP16_RTOL,repeats=REPEATS)
  if any(value.get(k)!=v for k,v in expected.items()): return False
  patterns=value.get('patterns')
  if not isinstance(patterns,dict) or set(patterns)!=set(PATTERNS): return False
  for row in patterns.values():
    if not isinstance(row,dict): return False
    profiles,trace,exact=row.get('profiles'),row.get('trace'),row.get('cpu_trace_exact')
    if not isinstance(profiles,dict) or set(profiles)!=set(PROFILES): return False
    if not isinstance(exact,dict) or set(exact)!= {'q','k'} or any(type(v) is not bool for v in exact.values()): return False
    if not isinstance(trace,dict) or set(trace)!= {'q','k'}: return False
    for stages in trace.values():
      if not isinstance(stages,dict) or set(stages)!=set(STAGES): return False
      if not all(valid_metrics(stages[k],n) for k,n in STAGE_ELEMENTS.items()): return False
    for profile in profiles.values():
      if not isinstance(profile,dict): return False
      t=profile.get('mean_ms')
      if type(t) not in (float,int) or not math.isfinite(t) or t<0: return False
      outputs=profile.get('outputs')
      if not isinstance(outputs,dict) or set(outputs)!=set(OUTPUT_ELEMENTS): return False
      if not all(valid_metrics(outputs[k],n) for k,n in OUTPUT_ELEMENTS.items()): return False
  return True


def candidates(value):
  if not valid_report(value): return []
  return [name for name in PROFILES if name!='native'
          and all(all(m['outside_tolerance']==0 for m in row['profiles'][name]['outputs'].values())
                  for row in value['patterns'].values())]


def run(target,stage,python,source,check,result,previous,diagnosis):
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory,stderr_tail
  if not precision.mismatch_ready(previous) or not diagnosis_ready(diagnosis):
    raise ValueError('Exact prior mismatch and successful precision diagnosis required')
  limits=dict(case='region8',elements=p.MAX_ELEMENTS,weights=p.MAX_WEIGHT_ELEMENTS,macs=p.MAX_MACS,model_bytes=p.MAX_MODEL_BYTES)
  report=stage/'region-reference.json'
  run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(stage),str(p.COMMA_BYTES),p.COMMA_SHA,
             json.dumps(limits)],report,stage,check,max_bytes=65536)
  meta=json.loads(report.read_text())
  old=previous['cases']['region8']['reference']
  if not p.region_reference('region8',meta) or meta['indices']!=precision.INDICES or meta['files']!=old['files']:
    raise ValueError('Exact prior region fixture not reproduced')
  def bounded_json(name):
    f=stage/name
    if f.is_symlink() or not f.is_file() or not 0<f.stat().st_size<=65536:
      raise ValueError('Invalid bounded fixture metadata')
    return json.loads(f.read_text())
  extra=bounded_json('precision-extra.json')
  rounding=bounded_json('rounding-fixtures.json')
  if set(extra)!= {'q','k'} or set(rounding)!=set(PATTERNS): raise ValueError('Missing fixtures')
  files=dict(meta['files'])
  for label,e in extra.items():
    if set(e['files'])!= {'scale','bias'}: raise ValueError('Missing normalization weights')
    for role,info in e['files'].items():
      name=f'precision-{label}-{role}.f32'
      if info.get('file')!=name or info.get('nbytes')!=256: raise ValueError('Invalid normalization weight')
      files[name]=info
  def add(info,name,elements):
    if info.get('file')!=name or name in files or info.get('nbytes')!=4*elements:
      raise ValueError('Invalid rounding fixture name or length')
    shape=info.get('shape')
    if not isinstance(shape,list) or not 1<=len(shape)<=5 or any(type(d) is not int or d<=0 for d in shape) or math.prod(shape)!=elements:
      raise ValueError('Invalid rounding fixture shape')
    files[name]=info
  for pattern,row in rounding.items():
    add(row['input'],pattern+'-input.f32',13824)
    if row['input']['shape']!=[3,1,8,9,64]: raise ValueError('Unexpected input shape')
    if pattern=='original' and row['input']['sha256']!=meta['files']['input-0.f32']['sha256']:
      raise ValueError('Original input changed')
    if set(row['outputs'])!=set(OUTPUT_ELEMENTS) or set(row['traces'])!= {'q','k'}:
      raise ValueError('Incomplete rounding fixtures')
    for j,s in enumerate(meta['outputs']):
      info=row['outputs'][s['name']]
      add(info,pattern+'-out-'+str(j)+'.f32',OUTPUT_ELEMENTS[s['name']])
      if info['shape']!=s['shape']: raise ValueError('Unexpected output shape')
      if pattern=='original' and info['sha256']!=meta['files'][s['file']]['sha256']:
        raise ValueError('Original reference changed')
    for label,stages in row['traces'].items():
      if set(stages)!=set(STAGES): raise ValueError('Missing rounding stage')
      for name,info in stages.items():
        add(info,pattern+'-'+label+'-'+name+'.f32',STAGE_ELEMENTS[name])
        if info['shape']!=[1,8,9,1 if STAGE_ELEMENTS[name]==72 else 64]:
          raise ValueError('Unexpected trace shape')
  if sum(info['nbytes'] for info in files.values())>p.MAX_MODEL_BYTES:
    raise ValueError('Aggregate fixture byte budget exceeded')
  for name,info in files.items():
    f=stage/name
    if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['nbytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=info['sha256']:
      raise ValueError('Rounding fixture identity mismatch')
  check()
  result.update(exact_region_reproduced=True,region_indices=precision.INDICES,region_sha256=precision.EXPECTED_REGION_SHA)
  archive=stage/'source.tar'
  run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',p.TINYGRAD_COMMIT,'tinygrad'],archive,stage,check)
  extract_source(archive,stage)
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang required')
  output=stage/'rounding-gpu.json'
  run_child([str(python),'-I','-B','-S','-c',GPU_WORKER,str(stage),str(p.WARMUPS),str(p.SAMPLES),
             str(p.ATOL),str(p.RTOL),str(p.FP16_ATOL),str(p.FP16_RTOL)],output,stage,check,
            max_bytes=131072,profile='host-clang',clang=clang)
  result['worker_stderr_tail']=stderr_tail(stage/'rounding-gpu.json.stderr')
  value=json.loads(output.read_text())
  if not valid_report(value): raise ValueError('Invalid rounding evidence')
  check()
  passing=candidates(value)
  result.update(state='rounding_diagnosed',diagnostic_complete=True,rounding=value,
                candidate_profiles=passing,candidate_region8_parity=bool(passing),
                original_mismatch_reproduced=value['patterns']['original']['profiles']['native']['outputs']['matmul']['outside_tolerance']>0)
