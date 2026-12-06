"""Explicit offline acquisition and structural audit of the pinned Comma ONNX, never inference."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from openpilot.tools.jetson.comma_research_audit import COMMA_COMMIT, COMMA_SHA, COMMA_BYTES, TINYGRAD_COMMIT, safety
from openpilot.tools.jetson.comma_tinygrad_smoke import ROOT, LAB_NAME, DISK_RESERVE, run_child, extract_source, valid_clang_baseline, CLANG_RECEIPT
from openpilot.tools.jetson.comma_tinygrad_neural import RECEIPT as NEURAL_RECEIPT, valid_report
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, read_report, save_json
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR

RECEIPT = 'nexo-comma-onnx-audit.json'
MODEL_URL = ('https://media.githubusercontent.com/media/commaai/openpilot/' + COMMA_COMMIT
             + '/openpilot/selfdrive/modeld/models/driving_supercombo.onnx')
HOSTS = frozenset(('media.githubusercontent.com', 'raw.githubusercontent.com', 'objects.githubusercontent.com'))
REPORT_LIMIT = 262144


def check_url(url):
  parsed = urllib.parse.urlparse(url)
  if (parsed.scheme != 'https' or parsed.hostname not in HOSTS or parsed.username is not None
      or parsed.password is not None or parsed.port not in (None, 443)):
    raise ValueError('Unreviewed ONNX download destination')


class Redirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self, req, fp, code, msg, headers, newurl):
    check_url(newurl)
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def hash_file(path, check):
  if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size != COMMA_BYTES:
    raise ValueError('Expected exact pinned ONNX size; no symlinks or LFS pointers')
  digest = hashlib.sha256()
  with path.open('rb') as source:
    while chunk := source.read(1024**2):
      digest.update(chunk)
      check()
  if digest.hexdigest() != COMMA_SHA:
    raise ValueError('Pinned ONNX SHA256 mismatch')


def download(target, check):
  check_url(MODEL_URL)
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Redirect())
  count = 0
  digest = hashlib.sha256()
  with opener.open(MODEL_URL, timeout=8) as response, target.open('xb') as out:
    check_url(response.geturl())
    while chunk := response.read(1024**2):
      count += len(chunk)
      if count > COMMA_BYTES:
        raise ValueError('ONNX exceeds pinned size')
      digest.update(chunk)
      out.write(chunk)
      check()
    if count != COMMA_BYTES or digest.hexdigest() != COMMA_SHA:
      raise ValueError('ONNX size or SHA256 mismatch')
    out.flush()
    os.fsync(out.fileno())


def neural_ready(clang, neural):
  if not valid_clang_baseline(clang) or not isinstance(neural, dict):
    return False
  evidence = neural.get('neural_operations')
  return (neural.get('state') == 'synthetic_neural_ops_passed'
          and neural.get('scope') == 'synthetic_neural_ops_only'
          and neural.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
          and neural.get('compiler_profile') == 'host-clang'
          and neural.get('neural_ops_verified') is True
          and all(neural.get(k) is False for k in (*safety(), 'whole_model_verified'))
          and valid_report(evidence) and all(row['outside_tolerance'] == 0 for row in evidence['cases']))


# Independent ONNX parser: no Tinygrad graph runner, no inference session,
# no external tensor files, no unpickling. The parent monitors memory.
INSPECT = r"""
import collections, hashlib, json, pathlib, sys
import onnx
from onnx.external_data_helper import uses_external_data
from onnx.inliner import inline_local_functions
p = pathlib.Path(sys.argv[1])
raw = p.read_bytes()
if len(raw) != int(sys.argv[2]) or hashlib.sha256(raw).hexdigest() != sys.argv[3]:
  raise ValueError('ONNX identity changed')
model = onnx.load_model_from_string(raw)
del raw
MAX_NODES, MAX_FUNCTIONS, MAX_DEPTH = 50000, 256, 16
def imports(items):
  result = {}
  for item in items:
    domain = item.domain or 'ai.onnx'
    if domain in result or item.version <= 0:
      raise ValueError('Invalid opset imports')
    result[domain] = item.version
  return result
def identity(node):
  return (node.domain or 'ai.onnx', node.op_type, node.overload)
def function_id(fn):
  return (fn.domain or 'ai.onnx', fn.name, fn.overload)
def tensor(t):
  if uses_external_data(t) or t.external_data:
    raise ValueError('External tensor data prohibited')
def sparse(t):
  tensor(t.values); tensor(t.indices)
def attribute(a):
  if a.HasField('t'): tensor(a.t)
  for t in a.tensors: tensor(t)
  if a.HasField('sparse_tensor'): sparse(a.sparse_tensor)
  for t in a.sparse_tensors: sparse(t)
  if a.HasField('g'): yield a.g
  yield from a.graphs
def inspect(nodes, opsets, functions, counts, calls, budget, depth=0):
  if depth > MAX_DEPTH: raise ValueError('Graph nesting exceeds audit bound')
  for n in nodes:
    budget[0] += 1
    if budget[0] > MAX_NODES: raise ValueError('Node audit bound exceeded')
    domain, op, overload = identity(n)
    if domain not in opsets: raise ValueError('Missing opset import')
    if (domain,op,overload) in functions:
      calls[(domain,op,overload)] += 1
    else:
      counts[(domain,op,opsets[domain])] += 1
    for a in n.attribute:
      for g in attribute(a):
        inspect_graph(g,opsets,functions,counts,calls,budget,depth+1)
def inspect_graph(g, opsets, functions, counts, calls, budget, depth=0):
  budget[1] += int(depth > 0)
  budget[2] += len(g.initializer) + len(g.sparse_initializer)
  for t in g.initializer: tensor(t)
  for t in g.sparse_initializer: sparse(t)
  inspect(g.node,opsets,functions,counts,calls,budget,depth)
def operators(counts):
  return [dict(domain=d,op=o,version=v,count=c) for (d,o,v),c in sorted(counts.items())]
def call_rows(calls):
  return [dict(domain=d,name=n,overload=o,count=c) for (d,n,o),c in sorted(calls.items())]
def interface(values):
  rows = []
  for v in values:
    if not v.type.HasField('tensor_type'): raise ValueError('Non-tensor interface')
    t = v.type.tensor_type
    if not t.HasField('shape'): raise ValueError('Unknown tensor rank')
    dims = [d.dim_value if d.HasField('dim_value') else d.dim_param or None for d in t.shape.dim]
    rows.append(dict(name=v.name,dtype=onnx.TensorProto.DataType.Name(t.elem_type),shape=dims))
  if not rows or len({r['name'] for r in rows}) != len(rows): raise ValueError('Invalid interface')
  return rows

opsets = imports(model.opset_import)
functions = {function_id(fn): fn for fn in model.functions}
if len(functions) != len(model.functions) or len(functions) > MAX_FUNCTIONS:
  raise ValueError('Duplicate or excessive local function definitions')
counts, calls, budget = collections.Counter(), collections.Counter(), [0,0,0]
inspect_graph(model.graph,opsets,functions,counts,calls,budget)
main_nodes = budget[0]
definitions, call_map, body_sizes = [], {}, {}
default_graphs = False
for key, fn in sorted(functions.items()):
  fc, nested_calls, fb = collections.Counter(), collections.Counter(), [0,0,0]
  fn_opsets = imports(fn.opset_import)
  inspect(fn.node,fn_opsets,functions,fc,nested_calls,fb)
  for a in fn.attribute_proto:
    for g in attribute(a):
      default_graphs = True
      inspect_graph(g,fn_opsets,functions,fc,nested_calls,fb,1)
  body_sizes[key], call_map[key] = fb[0], nested_calls
  budget[0] += fb[0]
  if budget[0] > MAX_NODES: raise ValueError('Combined function inventory exceeds audit bound')
  definitions.append(dict(domain=key[0],name=key[1],overload=key[2],node_count=fb[0],
                          inputs=list(fn.input),outputs=list(fn.output),attributes=list(fn.attribute),
                          opsets=fn_opsets,operators=operators(fc),local_calls=call_rows(nested_calls)))
# Training graphs are inventoried but never inlined or treated as inference.
training = []
for info in model.training_info:
  item = {}
  for name in ('initialization','algorithm'):
    if info.HasField(name):
      tc, tcall, tb = collections.Counter(), collections.Counter(), [0,0,0]
      inspect_graph(getattr(info,name),opsets,functions,tc,tcall,tb)
      budget[0] += tb[0]
      if budget[0] > MAX_NODES: raise ValueError('Training inventory exceeds audit bound')
      item[name] = dict(node_count=tb[0],operators=operators(tc),local_calls=call_rows(tcall))
  training.append(item)
inputs, outputs = interface(model.graph.input), interface(model.graph.output)
report = dict(onnx_version=onnx.__version__,ir_version=model.ir_version,inputs=inputs,outputs=outputs,
              opsets=opsets,original_node_count=main_nodes,original_operators=operators(counts),
              original_local_calls=call_rows(calls),local_function_count=len(functions),
              local_functions=definitions,training_info_count=len(training),training_graphs=training,
              metadata_keys=sorted(x.key for x in model.metadata_props),
              original_checker_passed=False,expanded_checker_passed=False,
              local_functions_inlined=False,registry_graph_ready=False)
try:
  onnx.checker.check_model(model, full_check=True)
  report['original_checker_passed'] = True
  if training:
    raise ValueError('Training graphs inventoried; inference audit remains blocked')
  if default_graphs:
    raise ValueError('Graph-valued function defaults require separate expansion review')
  # Bound recursive call expansion before the native inliner. Count local
  # call nodes as well as their bodies for a conservative upper bound.
  memo = {}
  def cost(key, ancestors=()):
    if key in ancestors or len(ancestors) >= MAX_DEPTH:
      raise ValueError('Recursive or deeply nested local functions')
    if key in memo: return memo[key]
    total = body_sizes[key]
    for child, count in call_map[key].items():
      total += count*cost(child,ancestors+(key,))
      if total > MAX_NODES: raise ValueError('Function expansion exceeds audit bound')
    memo[key] = total
    return total
  for key in functions: cost(key)
  projected = main_nodes + sum(n*cost(key) for key,n in calls.items())
  report['projected_expanded_node_bound'] = projected
  if projected > MAX_NODES: raise ValueError('Projected model expansion exceeds audit bound')
  # No automatic opset conversion and no file publication.
  expanded = inline_local_functions(model,convert_version=False) if functions else model
  if expanded.functions or expanded.training_info:
    raise ValueError('Local function definitions or training graphs remain after expansion')
  if interface(expanded.graph.input) != inputs or interface(expanded.graph.output) != outputs:
    raise ValueError('Expanded graph interface changed')
  ec, remaining, eb = collections.Counter(), collections.Counter(), [0,0,0]
  expanded_opsets = imports(expanded.opset_import)
  inspect_graph(expanded.graph,expanded_opsets,functions,ec,remaining,eb)
  if remaining:
    raise ValueError('Residual local function calls after expansion')
  onnx.checker.check_model(expanded,full_check=True)
  report.update(expanded_checker_passed=True,local_functions_inlined=bool(functions),
                registry_graph_ready=True,expanded_opsets=expanded_opsets,
                node_count=eb[0],initializer_count=eb[2],nested_graphs=eb[1],
                operators=operators(ec))
except Exception as exc:
  report['structure_error'] = (type(exc).__name__+': '+str(exc))[:1000]
print(json.dumps(report))
"""

# Registry selection only. No model loaded by Tinygrad and no GPU context
# explicitly opened. CPU target is set before the pinned package import.
REGISTRY = r"""
import json, os, pathlib, sys
os.environ['DEV'] = 'CPU:CLANG'
os.environ['HCQ_RUNTIME_DEV'] = 'CPU:CLANG'
sys.path.insert(0, sys.argv[1])
import tinygrad
from tinygrad.nn.onnx import OnnxRunner, Domain, OpSetId, onnx_ops
if not pathlib.Path(tinygrad.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()):
  raise ValueError('Unexpected Tinygrad source')
runner = OnnxRunner.__new__(OnnxRunner)
runner.onnx_ops = onnx_ops
rows = json.loads(pathlib.Path(sys.argv[2]).read_text())['operators']
for row in rows:
  try:
    runner._select_op(row['op'], OpSetId(Domain.from_onnx(row['domain']), row['version']))
    row['registered'] = True
  except (NotImplementedError, ValueError) as exc:
    row['registered'] = False
    row['reason'] = str(exc)[:300]
print(json.dumps(rows))
"""


def validate_registry(contract, rows):
  expected = contract['operators']
  if not isinstance(rows, list) or len(rows) != len(expected) or not rows:
    raise ValueError('Incomplete registry result')
  for original, row in zip(expected, rows, strict=True):
    if not isinstance(row, dict) or any(row.get(k) != original[k] for k in ('domain','op','version','count')):
      raise ValueError('Registry operator evidence mismatch')
    if type(row.get('registered')) is not bool:
      raise ValueError('Missing registry status')
  if sum(r['count'] for r in rows) != contract['node_count']:
    raise ValueError('Registry node count mismatch')
  return [r for r in rows if not r['registered']]


def audit(root, guard, *, partial=False, suite=False, regions=False, precision=False, rounding=False, resident=False, expanded=False, propagation=False, refine_prefix=False, refine_prefix_v2=False):
  from openpilot.tools.jetson import comma_onnx_partial, comma_onnx_precision, comma_onnx_rounding, comma_onnx_resident, comma_onnx_propagation, comma_onnx_refine
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  cache = root / 'cache'
  lab = cache / LAB_NAME
  if cache.is_symlink() or lab.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe research directory')
  if not lab.is_dir() or lab.stat().st_dev != cache.stat().st_dev or lab.stat().st_uid != os.getuid() or lab.stat().st_mode & 0o022:
    raise ValueError('Private existing research environment required')
  config = root / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  settings = json.loads(original)
  if settings.get('display_only') is not True or settings.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM required')
  release = (root / 'current').resolve(strict=True)
  deadline, last_remote = time.monotonic()+600, 0.
  minimum = START_MIN
  result = dict(state='failed', scope='pinned_onnx_structure_registry_only', source_commit=COMMA_COMMIT,
                pinned_tinygrad_commit=TINYGRAD_COMMIT, sha256=COMMA_SHA, nbytes=COMMA_BYTES,
                model_identity_verified=False, onnx_contract_verified=False, registry_checked=False,
                backend_compatibility_verified=False, whole_model_verified=False, **safety())

  if refine_prefix or refine_prefix_v2:
    result.update(scope=comma_onnx_refine.V2_SCOPE if refine_prefix_v2 else comma_onnx_refine.SCOPE,diagnostic_complete=False,candidate_region32_parity=False)
  elif propagation:
    result.update(scope=comma_onnx_propagation.SCOPE,diagnostic_complete=False,candidate_region32_parity=False)
  elif expanded:
    result.update(scope=comma_onnx_resident.EXPANDED_SCOPE,expanded_parity_verified=False,resident_parity_verified=False)
  elif resident:
    result.update(scope=comma_onnx_resident.SCOPE,resident_parity_verified=False)
  elif rounding:
    result.update(scope=comma_onnx_rounding.SCOPE,diagnostic_complete=False,exact_region_reproduced=False,
                  candidate_region8_parity=False,candidate_profiles=[])
  elif precision:
    result.update(scope=comma_onnx_precision.SCOPE,diagnostic_complete=False,exact_region_reproduced=False)
  elif regions:
    result.update(scope=comma_onnx_partial.REGION_SCOPE,region_parity_verified=False)
  elif suite:
    result.update(scope='pinned_onnx_bounded_suite_synthetic_only',suite_parity_verified=False)
  elif partial:
    result.update(scope='pinned_onnx_single_node_synthetic_only', cpu_reference_verified=False,
                  partial_gpu_executed=False, partial_node_parity_verified=False)

  def check():
    nonlocal minimum, last_remote
    available = meminfo_bytes().get('MemAvailable_bytes', 0)
    minimum = min(minimum, available)
    if (available < RUNTIME_FLOOR or shutil.disk_usage(cache).free < DISK_RESERVE
        or time.monotonic() >= deadline or config.read_bytes() != original
        or (root / 'current').resolve() != release):
      raise RuntimeError('Memory, disk, deadline or installation guard stopped audit')
    if time.monotonic()-last_remote >= 1:
      if guard.live_state() is not True:
        raise RuntimeError('Offroad guard stopped audit')
      last_remote = time.monotonic()

  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd,'r+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      minimum = meminfo_bytes().get('MemAvailable_bytes',0)
      if minimum < START_MIN:
        raise RuntimeError('6.5 GiB initial memory reserve required')
      check()
      if not neural_ready(read_report(cache / CLANG_RECEIPT), read_report(cache / NEURAL_RECEIPT)):
        raise RuntimeError('Successful local Clang and neural operation receipts required')
      if (partial or suite or regions or precision or rounding or resident or expanded or propagation or refine_prefix or refine_prefix_v2) and not comma_onnx_partial.audit_ready(read_report(cache / RECEIPT)):
        raise RuntimeError('Successful pinned 440-node, 26-operator structural audit required')
      if (suite or regions or precision or rounding or resident or expanded or propagation or refine_prefix or refine_prefix_v2) and not comma_onnx_partial.single_ready(read_report(cache / comma_onnx_partial.RECEIPT, limit=524288)):
        raise RuntimeError('Successful actual single-node CPU/CUDA receipt required')
      if (regions or precision or rounding or resident or expanded or propagation or refine_prefix or refine_prefix_v2) and not comma_onnx_partial.suite_ready(read_report(cache / comma_onnx_partial.SUITE_RECEIPT, limit=524288)):
        raise RuntimeError('Successful seven-case actual model parity receipt required')
      source = lab / 'tinygrad-source'
      python = lab / 'python/bin/python3.11'
      if source.is_symlink() or not (source / '.git').is_dir() or (source / '.git').is_symlink() or not python.is_file():
        raise ValueError('Pinned research environment missing')
      target = lab / (COMMA_SHA+'.onnx')
      with tempfile.TemporaryDirectory(prefix='onnx-audit-',dir=lab) as temp:
        stage = Path(temp)
        if refine_prefix or refine_prefix_v2:
          hash_file(target,check)
          result['model_identity_verified']=True
          masked=read_report(cache / comma_onnx_resident.RECEIPT,limit=524288)
          failed=read_report(cache / comma_onnx_resident.EXPANDED_RECEIPT,limit=1048576)
          prior=read_report(cache / comma_onnx_propagation.RECEIPT,limit=1048576)
          previous=read_report(cache / comma_onnx_refine.RECEIPT,limit=1048576) if refine_prefix_v2 else None
          if refine_prefix_v2 and not comma_onnx_refine.v2_ready(previous):
            raise ValueError('First refinement receipt missing or invalid')
          comma_onnx_refine.run(target,stage,python,source,check,result,masked,failed,prior,previous_refinement=previous)
        elif propagation:
          hash_file(target,check)
          result['model_identity_verified']=True
          prior=read_report(cache / comma_onnx_resident.RECEIPT,limit=524288)
          failed=read_report(cache / comma_onnx_resident.EXPANDED_RECEIPT,limit=1048576)
          comma_onnx_propagation.run(target,stage,python,source,check,result,prior,failed)
        elif expanded or resident:
          hash_file(target, check)
          result['model_identity_verified'] = True
          previous = read_report(cache / comma_onnx_partial.REGION_RECEIPT, limit=524288)
          diagnosis = read_report(cache / comma_onnx_precision.RECEIPT, limit=524288)
          rounding_receipt = read_report(cache / comma_onnx_rounding.RECEIPT, limit=524288)
          if expanded:
            prior=read_report(cache / comma_onnx_resident.RECEIPT, limit=524288) or {}
            comma_onnx_resident.run(target,stage,python,source,check,result,previous,diagnosis,rounding_receipt,
                                    expanded_receipt=prior)
          else:
            comma_onnx_resident.run(target,stage,python,source,check,result,previous,diagnosis,rounding_receipt)
        elif rounding:
          hash_file(target, check)
          result['model_identity_verified'] = True
          previous = read_report(cache / comma_onnx_partial.REGION_RECEIPT, limit=524288)
          diagnosis = read_report(cache / comma_onnx_precision.RECEIPT, limit=524288)
          comma_onnx_rounding.run(target,stage,python,source,check,result,previous,diagnosis)
        elif precision:
          hash_file(target, check)
          result['model_identity_verified'] = True
          previous = read_report(cache / comma_onnx_partial.REGION_RECEIPT, limit=524288)
          comma_onnx_precision.run(target,stage,python,source,check,result,previous)
        elif regions:
          hash_file(target, check)
          result['model_identity_verified'] = True
          comma_onnx_partial.run_regions(target,stage,python,source,check,result)
        elif suite:
          hash_file(target, check)
          result['model_identity_verified'] = True
          comma_onnx_partial.run_suite(target,stage,python,source,check,result)
        elif partial:
          hash_file(target, check)
          result['model_identity_verified'] = True
          comma_onnx_partial.run_trial(target, stage, python, source, check, result)
        elif target.exists() or target.is_symlink():
          hash_file(target, check)
        else:
          downloaded = stage / 'model.onnx'
          download(downloaded, check)
          hash_file(downloaded, check)
          check()
          downloaded.chmod(0o400)
          os.link(downloaded, target)  # no overwrite, same protected filesystem
        if not (partial or suite or regions or precision or rounding or resident or expanded or propagation or refine_prefix or refine_prefix_v2):
          result['model_identity_verified'] = True
          report = stage / 'contract.json'
          run_child([sys.executable, '-I', '-B', '-c', INSPECT, str(target), str(COMMA_BYTES), COMMA_SHA],
                    report, stage, check, max_bytes=REPORT_LIMIT)
          contract = json.loads(report.read_text())
          result.update(contract=contract, original_checker_passed=contract.get('original_checker_passed') is True,
                        local_function_count=contract.get('local_function_count'),
                        training_info_count=contract.get('training_info_count'),
                        local_functions_inlined=contract.get('local_functions_inlined') is True)
          if not (contract.get('original_checker_passed') is True
                  and contract.get('expanded_checker_passed') is True
                  and contract.get('registry_graph_ready') is True):
            result['state'] = 'onnx_structure_review_required'
            raise ValueError(contract.get('structure_error','Expanded registry graph not verified'))
          result['onnx_contract_verified'] = True
          archive = stage / 'source.tar'
          run_child(['/usr/bin/git','-C',str(source),'archive','--format=tar',TINYGRAD_COMMIT,'tinygrad'],
                    archive,stage,check)
          extract_source(archive,stage)
          registry = stage / 'registry.json'
          run_child([str(python),'-I','-B','-S','-c',REGISTRY,str(stage),str(report)],registry,stage,check,max_bytes=REPORT_LIMIT)
          rows = json.loads(registry.read_text())
          missing = validate_registry(contract, rows)
          check()
          result.update(state='onnx_registry_audited', registry_checked=True,
                        registered_operator_kinds=len(rows)-len(missing), operator_kinds=len(rows),
                        unregistered_operators=missing, all_operators_registered=not missing)
    except Exception as error:
      result['error'] = str(error)[:800]
      if hasattr(error,'stderr_tail'): result['worker_stderr_tail'] = error.stderr_tail
    result['minimum_available_bytes'] = minimum
    result['after_cleanup_available_bytes'] = meminfo_bytes().get('MemAvailable_bytes')
    receipt = (comma_onnx_refine.V2_RECEIPT if refine_prefix_v2 else comma_onnx_refine.RECEIPT if refine_prefix else comma_onnx_propagation.RECEIPT if propagation else comma_onnx_resident.EXPANDED_RECEIPT if expanded else comma_onnx_resident.RECEIPT if resident else comma_onnx_rounding.RECEIPT if rounding else comma_onnx_precision.RECEIPT if precision else comma_onnx_partial.REGION_RECEIPT if regions else comma_onnx_partial.SUITE_RECEIPT if suite
               else comma_onnx_partial.RECEIPT if partial else RECEIPT)
    save_json(cache / receipt,result)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run', action='store_true', required=True)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--partial', action='store_true', help='Explicit single-node synthetic CPU/CUDA parity trial after structural audit')
  mode.add_argument('--suite', action='store_true', help='Explicit bounded synthetic operation and connected-region parity suite')
  mode.add_argument('--regions', action='store_true', help='Explicit bounded 4/8/16-node and attention synthetic parity after suite')
  mode.add_argument('--precision', action='store_true', help='Diagnose exact failed region8 using isolated synthetic FP32 comparisons')
  mode.add_argument('--rounding', action='store_true', help='Compare exact region8 normalization rounding profiles on multiple synthetic inputs')
  mode.add_argument('--resident', action='store_true', help='Guarded GPU-resident synthetic region8/16/attention parity after exact rounding evidence')
  mode.add_argument('--expanded', action='store_true', help='Guarded nested 32/64-node synthetic resident parity after successful mask receipt')
  mode.add_argument('--propagation', action='store_true', help='Exact failed region32 same-input and connected precision diagnostics')
  mode.add_argument('--refine-prefix', action='store_true', help='Exact region32 prefix precision refinement after propagation study')
  mode.add_argument('--refine-prefix-v2', action='store_true', help='FP32 norm512 refinement after completed first prefix study')
  parser.add_argument('--comma-ssh', required=True)
  parser.add_argument('--identity-file')
  args = parser.parse_args()
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  try:
    result = audit(ROOT,CommaGuard(args.comma_ssh,args.identity_file,ROOT),partial=args.partial,suite=args.suite,regions=args.regions,precision=args.precision,rounding=args.rounding,resident=args.resident,expanded=args.expanded,propagation=args.propagation,refine_prefix=args.refine_prefix,refine_prefix_v2=args.refine_prefix_v2)
  except Exception as error:
    result = dict(state='blocked',error=str(error)[:800],**safety())
  print(json.dumps(result,indent=2,ensure_ascii=False))
  return 0 if result['state'] in ('onnx_registry_audited','partial_node_parity_passed','partial_suite_passed','region_suite_passed','precision_diagnosed','rounding_diagnosed','resident_suite_passed','expanded_suite_passed','propagation_diagnosed','prefix_refinement_diagnosed','prefix_refinement_v2_diagnosed') else 1


if __name__ == '__main__':
  raise SystemExit(main())
