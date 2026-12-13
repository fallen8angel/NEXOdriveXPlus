"""Offline CPU-only extraction of bounded Light2 tactic-study graphs.

Run on a workstation with adequate RAM, not the vehicle Jetson. Never build,
load or activate an engine here. Shape similarity is not a measured cache hit.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile

PATCHED_SHA = '9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96'
SOURCE_SHA = '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'
BUILDER = '7c6be06a5b67b49f48b4a68a5a73336ff199c529'
OPS = {'Conv', 'MatMul', 'Gemm'}
MAX_SOURCE = 1 << 30
MAX_TENSOR = 16 << 20
MAX_ARTIFACT = 20 << 20
MAX_TOTAL = 64 << 20
MAX_CANDIDATES = 12
FLOAT_BYTES = {1: 4, 10: 2}  # ONNX FLOAT and FLOAT16


def tensor_bytes(dtype, shape):
  if (type(dtype) is not int or dtype not in FLOAT_BYTES or not isinstance(shape, (list, tuple))
      or not 1 <= len(shape) <= 8 or any(type(d) is not int or not 0 < d <= MAX_TENSOR for d in shape)):
    raise ValueError('Expected a static floating point tensor')
  size = math.prod(shape) * FLOAT_BYTES[dtype]
  if size > MAX_TENSOR:
    raise ValueError('Tensor exceeds research bound')
  return size


def port(value):
  if not value.type.HasField('tensor_type'):
    raise ValueError('Missing tensor type')
  t = value.type.tensor_type
  if not t.HasField('shape') or any(not d.HasField('dim_value') for d in t.shape.dim):
    raise ValueError('Unresolved tensor shape')
  shape = [d.dim_value for d in t.shape.dim]
  tensor_bytes(t.elem_type, shape)
  return (t.elem_type, shape)


def source_digest(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_SOURCE:
      raise ValueError('Unsafe source file')
    h = hashlib.sha256()
    remaining = before.st_size
    while remaining:
      chunk = stream.read(min(4 << 20, remaining))
      if not chunk:
        raise ValueError('Source truncated')
      h.update(chunk)
      remaining -= len(chunk)
    after = os.fstat(fd)
    key = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
    if stream.read(1) or key(before) != key(after) or key(before) != key(path.lstat()):
      raise ValueError('Source changed while reading')
  return h.hexdigest()


def select(rows):
  """One representative per exact static operator signature, most repeated first."""
  counts = Counter(row['signature'] for row in rows)
  unique = {}
  for row in rows:
    unique.setdefault(row['signature'], row)
  ordered = sorted(unique.values(), key=lambda r: (-counts[r['signature']], r['estimated_bytes'], r['index']))
  selected, total = [], 0
  for row in ordered:
    if len(selected) >= MAX_CANDIDATES:
      break
    size = row['estimated_bytes']
    if not 0 < size <= MAX_ARTIFACT or total + size > MAX_TOTAL:
      continue
    selected.append({**row, 'matching_nodes': counts[row['signature']]})
    total += size
  return selected


def graph_candidates(model, *, independent_standard_ops=False):
  graph = model.graph
  if graph.sparse_initializer:
    raise ValueError(f'Unsupported sparse initializer storage: {len(graph.sparse_initializer)} entries')
  if model.functions:
    if independent_standard_ops is not True:
      raise ValueError('Unsupported local functions in source graph')
    # N16 only: inspect top-level built-in single operators, not function
    # bodies or calls. Never extract a local definition that shadows a
    # supported standard op, regardless of its overload.
    if any(fn.domain in ('', 'ai.onnx') and fn.name in OPS for fn in model.functions):
      raise ValueError('Local function shadows a supported standard operator')
  declarations, weights = {}, {}
  for value in (*graph.input, *graph.value_info, *graph.output):
    if value.name in declarations and declarations[value.name].type != value.type:
      raise ValueError('Conflicting tensor declaration')
    declarations[value.name] = value
  for t in graph.initializer:
    if t.name in weights or t.data_location != 0 or t.external_data:
      raise ValueError('Unsupported initializer storage')
    weights[t.name] = t
  rows, rejected = [], Counter()
  for index, node in enumerate(graph.node):
    if node.domain or node.op_type not in OPS or getattr(node, 'overload', ''):
      continue
    try:
      if len(node.output) != 1 or not node.output[0] or not 2 <= len(node.input) <= 3:
        raise ValueError('Unsupported arity')
      names = list(node.input)
      if not all(names) or names[0] in weights or names[1] not in weights:
        raise ValueError('Expected dynamic activation and static weight')
      if any(a.type not in (1, 2, 3, 6, 7, 8) for a in node.attribute):
        raise ValueError('Unsupported operator attribute')
      def describe(name):
        if name in weights:
          t = weights[name]
          dtype, shape = t.data_type, list(t.dims)
          tensor_bytes(dtype, shape)
          return [dtype, shape, True]
        dtype, shape = port(declarations[name])
        return [dtype, shape, False]
      inputs, outputs = [describe(n) for n in names], [describe(node.output[0])]
      if outputs[0][2] or any(p[2] is False for p in inputs[1:]):
        raise ValueError('Unsupported operator binding')
      size = sum(tensor_bytes(p[0], p[1]) for p in inputs + outputs)
      weight_storage = sum(weights[n].ByteSize() for n in set(names) & weights.keys())
      estimate = max(size, weight_storage + node.ByteSize() + 4096)
      if estimate > MAX_ARTIFACT:
        raise ValueError('Candidate exceeds research bound')
      signature = hashlib.sha256(json.dumps([node.op_type, inputs, outputs,
        sorted(a.SerializeToString(deterministic=True).hex() for a in node.attribute)],
        separators=(',', ':')).encode()).hexdigest()
      rows.append({'index': index, 'op': node.op_type, 'signature': signature,
                   'inputs': inputs, 'outputs': outputs, 'estimated_bytes': estimate})
    except (KeyError, ValueError):
      rejected[node.op_type] += 1
  return select(rows), dict(rejected), declarations, weights


def _export_pinned(source, output, *, source_sha, patched_sha, builder_reference, model_label,
                   independent_standard_ops=False):
  """Share the bounded extraction implementation; callers pin their own model."""
  if source_digest(source) != patched_sha:
    raise ValueError(f'Only the pinned upstream-patched {model_label} graph is accepted')
  import onnx
  output.mkdir(mode=0o700, exist_ok=False)
  with tempfile.TemporaryDirectory(prefix='.shape-', dir=output) as tmp:
    inferred = Path(tmp) / 'inferred.onnx'
    onnx.shape_inference.infer_shapes_path(str(source), str(inferred), check_type=True, strict_mode=True)
    if source_digest(source) != patched_sha:
      raise ValueError('Source identity changed during shape inference')
    model = onnx.load(str(inferred), load_external_data=False)
    structure = {'local_function_count': len(model.functions),
                 'sparse_initializer_count': len(model.graph.sparse_initializer),
                 'top_level_operator_counts': dict(Counter(n.op_type for n in model.graph.node
                                                          if not n.domain and n.op_type in OPS))}
    print('Source graph structure: ' + json.dumps(structure, sort_keys=True), flush=True)
    rows, rejected, declarations, weights = graph_candidates(model, independent_standard_ops=independent_standard_ops)
    if not rows:
      raise ValueError('No eligible bounded static operators; rejected=' + json.dumps(rejected, sort_keys=True))
    imports = list(model.opset_import)
    if independent_standard_ops:
      imports = [entry for entry in imports if entry.domain == '']
      if len(imports) != 1:
        raise ValueError('Expected exactly one standard ONNX opset import')
    records, total = [], 0
    for row in rows:
      node = model.graph.node[row['index']]
      names = list(dict.fromkeys(node.input))
      graph = onnx.helper.make_graph([node], 'isolated_tactic_study',
        [declarations[n] for n in names if n not in weights],
        [declarations[n] for n in node.output],
        [weights[n] for n in names if n in weights])
      small = onnx.helper.make_model(graph, opset_imports=imports, ir_version=model.ir_version)
      if independent_standard_ops and (small.functions or len(small.graph.node) != 1
          or small.graph.node[0].domain or getattr(small.graph.node[0], 'overload', '')
          or small.graph.node[0].op_type not in OPS):
        raise ValueError('Candidate is not an independent built-in operator')
      onnx.checker.check_model(small, full_check=True)
      data = small.SerializeToString()
      if len(data) > MAX_ARTIFACT or total + len(data) > MAX_TOTAL:
        continue
      name = f"tactic-{row['index']:04d}.onnx"
      with (output / name).open('xb') as stream:
        stream.write(data)
      records.append({**row, 'name': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
      total += len(data)
  if not records:
    raise ValueError('No eligible serialized candidates')
  report = {'scope': 'offline_tactic_candidate_extraction', 'source_model_sha256': source_sha,
            'patched_model_sha256': patched_sha, 'builder_reference': builder_reference,
            'candidates': records, 'rejected_by_op': rejected, 'total_artifact_bytes': total,
            'source_graph_structure': structure, 'independent_standard_ops': independent_standard_ops,
            'shape_similarity_only': True, 'timing_cache_generated': False,
            'tactic_hits_measured': False, 'build_memory_fit_proven': False,
            'gpu_build_authorized': False, 'production_activation_allowed': False}
  with (output / 'candidate-inventory.json').open('x', encoding='utf-8') as stream:
    json.dump(report, stream, indent=2, sort_keys=True)
  return report


def export(source, output):
  return _export_pinned(source, output, source_sha=SOURCE_SHA, patched_sha=PATCHED_SHA,
                        builder_reference=BUILDER, model_label='Light2')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('patched_onnx', type=Path)
  parser.add_argument('new_output_directory', type=Path)
  args = parser.parse_args()
  print(json.dumps(export(args.patched_onnx, args.new_output_directory), indent=2))


if __name__ == '__main__':
  main()
