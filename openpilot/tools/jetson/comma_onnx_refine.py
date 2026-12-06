"""Disconnected synthetic region32 prefix refinement, no production inference."""
from __future__ import annotations

import hashlib
import json
import math
import sys

from openpilot.tools.jetson import comma_onnx_partial as p
from openpilot.tools.jetson import comma_onnx_resident as r
from openpilot.tools.jetson import comma_onnx_propagation as q

RECEIPT = 'nexo-comma-onnx-prefix-refinement.json'
SCOPE = 'pinned_onnx_region32_prefix_refinement_synthetic_only'
V2_SCOPE = 'pinned_onnx_region32_norm512_fp32_synthetic_only'
V2_RECEIPT = 'nexo-comma-onnx-prefix-refinement-v2.json'
PROFILES = ('wide_prefix','sigmoid_lut','sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm')
V2_PROFILES = ('sigmoid_lut_split_gemm','norm512_fp32_explicit','norm512_fp32_reciprocal')
NODES = (193,195,197,198,200,206,207,215,216,218,222)
GEMMS = (195,197,200)
FILE_LIMIT = 4*1024**2


def prior_ready(prior):
  if not isinstance(prior,dict): return False
  if (prior.get('state')!='propagation_diagnosed' or prior.get('scope')!=q.SCOPE
      or prior.get('source_commit')!=p.COMMA_COMMIT or prior.get('sha256')!=p.COMMA_SHA
      or prior.get('nbytes')!=p.COMMA_BYTES or prior.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or prior.get('model_identity_verified') is not True or prior.get('diagnostic_complete') is not True
      or prior.get('baseline_mismatch_reproduced') is not True or prior.get('candidate_region32_parity') is not False
      or prior.get('candidate_profiles')!=[] or prior.get('region_sha256')!=q.REGION_SHA
      or prior.get('region_indices')!=q.INDICES
      or any(prior.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))):
    return False
  m,d,f,g=(prior.get(k) for k in ('reference','plan','manifest','diagnostic'))
  if not r.valid_plan('region32',m,d) or not q.valid_manifest(m,f) or not isinstance(g,dict): return False
  if m['indices']!=q.INDICES or m['files']['region.onnx']['sha256']!=q.REGION_SHA: return False
  if not q.valid_local(m,f,g.get('local')) or not r.valid_report(m,prior.get('baseline')): return False
  try:
    if q.candidates(m,d,g): return False
  except ValueError: return False
  def misses(report):
    return sum(z['outside_tolerance'] for row in report['patterns'].values() for z in row['outputs'].values())
  return (0<misses(g['profiles']['wide_prefix'])<misses(g['profiles']['split_current'])
          and misses(g['profiles']['wide_prefix'])<misses(g['profiles']['wide_prefix_half512'])
          and all(row['outputs']['matmul']['outside_tolerance']>0 for row in prior['baseline']['patterns'].values()))


CPU_WORKER = q.CPU_WORKER.replace(
  "(stage/'propagation-plan.json').write_text(json.dumps(dict(nodes=nodes,files=extra)))",r"""
(stage/'propagation-plan.json').write_text(json.dumps(dict(nodes=nodes,files=extra)))
refine_files={}
def save_refine(name,raw):
  if name in refine_files or len(raw)+sum(v['nbytes'] for v in refine_files.values())>4*1024**2:
    raise ValueError('Refinement fixture budget')
  with (stage/name).open('xb') as f: f.write(raw)
  refine_files[name]=dict(nbytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

# General operator table: evaluate EVERY finite binary16 bit pattern,
# independent of model fixture inputs/outputs. Nonfinite encodings map
# to NaN so they cannot silently become finite valid activations.
bits=np.arange(65536,dtype=np.uint16)
domain=bits.view(np.float16)
finite=np.isfinite(domain)
table=np.full(65536,np.nan,dtype=np.float16)
sig=graph.node[193]
if sig.op_type!='Sigmoid' or graph.node[198].op_type!='Sigmoid' or sig.attribute or graph.node[198].attribute:
  raise ValueError('Unexpected Sigmoid contract')
sig_model=helper.make_model(helper.make_graph(
  [helper.make_node('Sigmoid',['x'],['y'])],'full_binary16_sigmoid',
  [helper.make_tensor_value_info('x',onnx.TensorProto.FLOAT16,[int(finite.sum())])],
  [helper.make_tensor_value_info('y',onnx.TensorProto.FLOAT16,[int(finite.sum())])]),
  opset_imports=list(model.opset_import),ir_version=model.ir_version)
onnx.checker.check_model(sig_model,full_check=True)
with np.errstate(over='ignore',under='ignore',invalid='ignore'):
  v=ReferenceEvaluator(sig_model).run(None,{'x':domain[finite]})[0]
if v.dtype!=np.float16 or v.shape!=(int(finite.sum()),) or not np.isfinite(v).all() or (v<0).any() or (v>1).any():
  raise ValueError('Generic Sigmoid table contract')
table[finite]=v
# Verify the general table against independently calculated fixture
# outputs for both original Sigmoid nodes, without changing the table.
lut_checks={}
for pattern,row in patterns.items():
  refs={**row['inputs'],**row['outputs']}
  lut_checks[pattern]={}
  for i in (193,198):
    n=graph.node[i]
    def from_fixture(name):
      f=refs[name]
      return np.fromfile(stage/f['file'],dtype='<f4').astype(np.float16).reshape(f['shape'])
    inp=from_fixture(n.input[0])
    out=from_fixture(n.output[0])
    lut_checks[pattern][str(i)]=int(np.count_nonzero(table[inp.view(np.uint16)]!=out))
save_refine('sigmoid-binary16.f16',table.astype('<f2').tobytes())

# Preserve original Gemm attributes/weights; compare rounding the
# matrix product to FP16 BEFORE the bias, rather than after both.
gemms={}
for i in (195,197,200):
  n=graph.node[i]
  row=nodes[i-193]
  attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
  if (n.op_type!='Gemm' or len(n.input) not in (2,3) or not all(types[x]==onnx.TensorProto.FLOAT16 for x in n.input)
      or attrs.get('alpha',1.)!=1. or attrs.get('beta',1.)!=1.
      or attrs.get('transA',0) not in (0,1) or attrs.get('transB',0) not in (0,1)
      or set(attrs)-{'alpha','beta','transA','transB'}):
    raise ValueError('Unreviewed Gemm rounding contract')
  a,b=n.input[:2]
  ns=[helper.make_node('Cast',[a],['__a'],to=onnx.TensorProto.FLOAT),
      helper.make_node('Cast',[b],['__b'],to=onnx.TensorProto.FLOAT)]
  aa,bb='__a','__b'
  if attrs.get('transA',0):
    ns.append(helper.make_node('Transpose',[aa],['__at'],perm=[1,0])); aa='__at'
  if attrs.get('transB',0):
    ns.append(helper.make_node('Transpose',[bb],['__bt'],perm=[1,0])); bb='__bt'
  ns.append(helper.make_node('MatMul',[aa,bb],['__product']))
  ns.append(helper.make_node('Cast',['__product'],['__half'] if len(n.input)==3 else list(n.output),
                             to=onnx.TensorProto.FLOAT16))
  if len(n.input)==3:
    ns.append(helper.make_node('Add',['__half',n.input[2]],list(n.output)))
  constants=[initializers[x] for x in dict.fromkeys(n.input) if x in initializers]
  mm=helper.make_model(helper.make_graph(ns,'split_gemm_rounding',[vi(x) for x in row['inputs']],
    [vi(x) for x in row['outputs']],initializer=constants),opset_imports=list(model.opset_import),ir_version=model.ir_version)
  onnx.checker.check_model(mm,full_check=True)
  fn='split-gemm-'+str(i)+'.onnx'
  save_refine(fn,mm.SerializeToString())
  gemms[str(i)]=fn
(stage/'refine-plan.json').write_text(json.dumps(dict(files=refine_files,gemms=gemms,
  sigmoid_finite_encodings=int(finite.sum()),sigmoid_fixture_mismatch=lut_checks)))
""")

GPU_WORKER = q.GPU_WORKER.replace(
  "def node_run(row,state,profile):",r"""
refine=json.loads((stage/'refine-plan.json').read_text())
def read_refine(name):
  raw=(stage/name).read_bytes()
  info=refine['files'][name]
  if len(raw)!=info['nbytes'] or hashlib.sha256(raw).hexdigest()!=info['sha256']:
    raise ValueError('Refinement fixture identity')
  return raw
raw=read_refine('sigmoid-binary16.f16')
lut=Tensor(list(struct.unpack('<65536e',raw)),device='CUDA',dtype=dtypes.float16).realize()
split_gemms={}
for key,fn in refine['gemms'].items():
  i=int(key)
  n=nodes[i-193]
  read_refine(fn)
  runner=OnnxRunner(stage/fn).to('CUDA')
  if set(runner.graph_inputs)!=set(n['inputs']) or tuple(runner.graph_outputs)!=tuple(n['outputs']):
    raise ValueError('Split Gemm interface')
  split_gemms[i]=runner
def exact_sigmoid(x):
  # This is an operator implementation, not fixture/intermediate injection.
  idx=x.bitcast(dtypes.uint16).cast(dtypes.int32).reshape(-1)
  return lut.gather(0,idx).reshape(x.shape)
def staged_norm512(x,w,b,eps):
  # Keep statistics in FP32, then test an FP16 normalized activation
  # and separate FP16 affine rounding. Unlike half512, do not narrow
  # the reduction sums or the variance.
  y=wide(x)
  mean=(y.sum(axis=-1,keepdim=True)/512).realize()
  centered=(y-mean).realize()
  var=((centered*centered).sum(axis=-1,keepdim=True)/512).realize()
  z=round16(centered/(var+eps).sqrt())
  return round16(wide(round16(wide(z)*wide(w)))+wide(b))
def node_run(row,state,profile):""").replace(
  "  if i in overrides:",r"""  if profile!='wide_prefix' and i in (193,198):
    values={out:exact_sigmoid(args[0])}
  elif profile in ('sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm') and i in split_gemms:
    values=split_gemms[i](dict(zip(row['inputs'],args,strict=True)))
  elif profile=='sigmoid_lut_split_gemm_norm' and i==206:
    values={out:staged_norm512(args[0],*w512,row['epsilon'])}
  elif i in overrides:""").replace(
  "    if i>218 and i!=222: continue",
  "    if i not in (193,195,197,198,200,206,207,215,216,218,222): continue").replace(
  """    variants=('split_current','wide_prefix','wide_prefix_half512') if i==206 else (
      ('split_current','wide_prefix') if i in wide_nodes else ('split_current',))""",
  """    variants=('wide_prefix','sigmoid_lut','sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm')""").replace(
  "for profile in ('split_current','wide_prefix','wide_prefix_half512'):",
  "for profile in ('wide_prefix','sigmoid_lut','sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm'):")


# Only the width-512 normalization changes. Preserve the verified full-domain
# sigmoid lookup and split Gemm rounding. No reference activations are injected.
GPU_WORKER_V2 = GPU_WORKER.replace(
  'def node_run(row,state,profile):', r"""
def norm512_fp32(x,w,b,eps,reciprocal=False):
  y=wide(x).realize()
  mean=(y.sum(axis=-1,keepdim=True)/512).realize()
  centered=(y-mean).realize()
  square=(centered*centered).realize()
  var=(square.sum(axis=-1,keepdim=True)/512).realize()
  std=(var+eps).realize().sqrt().realize()
  if reciprocal:
    inv=(1/std).realize()
    z=(centered*inv).realize()
  else:
    z=(centered/std).realize()
  scaled=(z*wide(w)).realize()
  return round16((scaled+wide(b)).realize())
def node_run(row,state,profile):""").replace(
  "elif profile in ('sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm') and i in split_gemms:",
  "elif i in split_gemms:").replace(
  "elif profile=='sigmoid_lut_split_gemm_norm' and i==206:\n    values={out:staged_norm512(args[0],*w512,row['epsilon'])}",
  "elif profile!='sigmoid_lut_split_gemm' and i==206:\n    values={out:norm512_fp32(args[0],*w512,row['epsilon'],profile=='norm512_fp32_reciprocal')}").replace(
  "variants=('wide_prefix','sigmoid_lut','sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm')",
  "variants="+repr(V2_PROFILES)).replace(
  "for profile in ('wide_prefix','sigmoid_lut','sigmoid_lut_split_gemm','sigmoid_lut_split_gemm_norm'):",
  "for profile in "+repr(V2_PROFILES)+":")


def valid_refine_manifest(m):
  if not isinstance(m,dict) or set(m)!= {'files','gemms','sigmoid_finite_encodings','sigmoid_fixture_mismatch'}: return False
  if m['gemms']!={str(i):f'split-gemm-{i}.onnx' for i in GEMMS} or m['sigmoid_finite_encodings']!=63488: return False
  counts=m['sigmoid_fixture_mismatch']
  if not isinstance(counts,dict) or set(counts)!=set(r.PATTERNS): return False
  if any(not isinstance(row,dict) or set(row)!= {'193','198'} or any(type(v) is not int or not 0<=v<=512 for v in row.values())
         for row in counts.values()): return False
  files=m['files']
  if not isinstance(files,dict) or set(files)!= {'sigmoid-binary16.f16',*m['gemms'].values()}: return False
  for v in files.values():
    if not isinstance(v,dict) or type(v.get('nbytes')) is not int or not 0<v['nbytes']<=FILE_LIMIT: return False
    sha=v.get('sha256')
    if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha): return False
  return files['sigmoid-binary16.f16']['nbytes']==131072 and sum(v['nbytes'] for v in files.values())<=FILE_LIMIT


def validate(meta,manifest,report,profile_names=PROFILES):
  if not isinstance(report,dict) or set(report)!= {'local','profiles'}: raise ValueError('Incomplete refinement report')
  local,profiles=report['local'],report['profiles']
  if not isinstance(local,dict) or set(local)!=set(r.PATTERNS): raise ValueError('Missing local evidence')
  specs={s['name']:math.prod(s['shape']) for s in meta['outputs']}
  nodes={n['index']:n for n in manifest['nodes']}
  for rows in local.values():
    if not isinstance(rows,dict) or set(rows)!={str(i) for i in NODES}: raise ValueError('Missing local nodes')
    for i in NODES:
      variants=rows[str(i)]
      if not isinstance(variants,dict) or set(variants)!=set(profile_names): raise ValueError('Missing local variants')
      for outputs in variants.values():
        if not isinstance(outputs,dict) or set(outputs)!=set(nodes[i]['outputs']): raise ValueError('Local outputs')
        for name,m in outputs.items():
          if not isinstance(m,dict) or m.get('elements')!=specs[name]: raise ValueError('Local shape')
          a,b=m.get('outside_tolerance'),m.get('exact_mismatch')
          if type(a) is not int or type(b) is not int or not 0<=a<=b<=specs[name]: raise ValueError('Local counts')
          if any(type(m.get(k)) not in (int,float) or not math.isfinite(m[k]) or m[k]<0
                 for k in ('max_abs_error','max_tolerance_ratio')): raise ValueError('Local error metric')
          if (a==0)!=(m['max_tolerance_ratio']<=1.) or (b==0)!=(m['max_abs_error']==0.): raise ValueError('Local metric consistency')
  if not isinstance(profiles,dict) or set(profiles)!=set(profile_names): raise ValueError('Missing connected profiles')
  if any(not r.valid_report(meta,g) for g in profiles.values()): raise ValueError('Connected profile evidence')
  return profiles


def candidates(meta,plan,manifest,refine,report,profile_names=PROFILES):
  if not valid_refine_manifest(refine): raise ValueError('Invalid refinement manifest')
  profiles=validate(meta,manifest,report,profile_names)
  # Exact general LUT fixture consistency is required for any LUT
  # candidate, in addition to all connected numeric/mask checks.
  lut_ok=all(v==0 for row in refine['sigmoid_fixture_mismatch'].values() for v in row.values())
  return [name for name in profile_names if (name=='wide_prefix' or lut_ok)
          and r.passed('region32',dict(state='resident_region_passed',reference=meta,plan=plan,gpu=profiles[name]))]


def v2_ready(previous):
  if not isinstance(previous,dict): return False
  if (previous.get('state')!='prefix_refinement_diagnosed' or previous.get('scope')!=SCOPE
      or previous.get('source_commit')!=p.COMMA_COMMIT or previous.get('sha256')!=p.COMMA_SHA
      or previous.get('nbytes')!=p.COMMA_BYTES or previous.get('pinned_tinygrad_commit')!=p.TINYGRAD_COMMIT
      or previous.get('model_identity_verified') is not True or previous.get('diagnostic_complete') is not True
      or previous.get('candidate_region32_parity') is not False or previous.get('candidate_profiles')!=[]
      or previous.get('region_sha256')!=q.REGION_SHA or previous.get('region_indices')!=q.INDICES
      or any(previous.get(k) is not False for k in (*p.safety(),'whole_model_verified','backend_compatibility_verified'))):
    return False
  m,d,f,extra,g=(previous.get(k) for k in ('reference','plan','manifest','refine_manifest','diagnostic'))
  if not r.valid_plan('region32',m,d) or not q.valid_manifest(m,f) or not valid_refine_manifest(extra): return False
  if m['indices']!=q.INDICES or m['files']['region.onnx']['sha256']!=q.REGION_SHA: return False
  if any(v for row in extra['sigmoid_fixture_mismatch'].values() for v in row.values()): return False
  try:
    if candidates(m,d,f,extra,g): return False
  except ValueError: return False
  rows=g['profiles']['sigmoid_lut_split_gemm']['patterns']
  def clean(row):
    return all(z['outside_tolerance']==0 and z.get('mask_mismatch',0)==0
               and z.get('softmax_mask_nonzero',0)==0 for z in row['outputs'].values())
  return (clean(rows['original']) and clean(rows['varied']) and not clean(rows['shifted'])
          and rows['shifted']['outputs']['matmul']['outside_tolerance']>0)


def run(target,stage,python,source,check,result,masked,failed,prior,previous_refinement=None):
  from openpilot.tools.jetson.comma_tinygrad_smoke import run_child,extract_source,compiler_inventory
  if not r.expansion_ready(masked) or not q.mismatch_ready(failed) or not prior_ready(prior):
    raise ValueError('Exact successful masked suite, failed expansion and completed propagation required')
  second_pass=previous_refinement is not None
  if second_pass and not v2_ready(previous_refinement):
    raise ValueError('Exact completed first refinement with two passing patterns required')
  result.update(region_sha256=q.REGION_SHA,region_indices=q.INDICES,diagnostic_complete=False,
                candidate_region32_parity=False,candidate_profiles=[])
  clang=compiler_inventory()['compiler_executables'].get('clang')
  if not clang: raise ValueError('Reviewed local Clang required')
  limits=dict(case='region32',**p.EXPANDED_REGION_LIMITS['region32'],required_indices=r.REGION16_INDICES)
  report=stage/'region-reference.json'
  run_child([sys.executable,'-I','-B','-c',CPU_WORKER,str(target),str(stage),str(p.COMMA_BYTES),p.COMMA_SHA,
             json.dumps(limits)],report,stage,check,max_bytes=262144)
  meta=json.loads(report.read_text())
  def read_manifest(name):
    f=stage/name
    if f.is_symlink() or not f.is_file() or not 0<f.stat().st_size<=262144: raise ValueError('Invalid manifest file')
    return json.loads(f.read_text())
  plan=read_manifest('resident-plan.json')
  manifest=read_manifest('propagation-plan.json')
  refine=read_manifest('refine-plan.json')
  if (not r.valid_plan('region32',meta,plan) or meta['indices']!=q.INDICES
      or meta['files']!=prior['reference']['files'] or plan!=prior['plan']
      or manifest!=prior['manifest'] or not q.valid_manifest(meta,manifest) or not valid_refine_manifest(refine)):
    raise ValueError('Exact prior region/manifest not reproduced')
  if second_pass and (meta['files']!=previous_refinement['reference']['files']
      or plan!=previous_refinement['plan'] or manifest!=previous_refinement['manifest']
      or refine!=previous_refinement['refine_manifest']):
    raise ValueError('Exact first refinement fixtures not reproduced')
  for files in (meta['files'],manifest['files'],refine['files']):
    for name,info in files.items():
      f=stage/name
      if f.is_symlink() or not f.is_file() or f.stat().st_size!=info['nbytes'] or hashlib.sha256(f.read_bytes()).hexdigest()!=info['sha256']:
        raise ValueError('Refinement fixture integrity')
      check()
  result.update(reference=meta,plan=plan,manifest=manifest,refine_manifest=refine)
  archive=stage/'source.tar'
  run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',p.TINYGRAD_COMMIT,'tinygrad'],archive,stage,check)
  extract_source(archive,stage)
  out=stage/'prefix-refinement-gpu.json'
  run_child([str(python),'-I','-B','-S','-c',GPU_WORKER_V2 if second_pass else GPU_WORKER,str(stage),str(r.WARMUPS),str(r.SAMPLES),
             str(p.ATOL),str(p.RTOL),str(p.FP16_ATOL),str(p.FP16_RTOL)],out,stage,check,
            max_bytes=q.REPORT_LIMIT,profile='host-clang',clang=clang)
  diagnostic=json.loads(out.read_text())
  profile_names=V2_PROFILES if second_pass else PROFILES
  passing=candidates(meta,plan,manifest,refine,diagnostic,profile_names)
  check()
  result.update(state='prefix_refinement_v2_diagnosed' if second_pass else 'prefix_refinement_diagnosed',diagnostic_complete=True,diagnostic=diagnostic,
                candidate_profiles=passing,candidate_region32_parity=bool(passing))
