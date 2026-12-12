"""OFFROAD-only widened resolved-graph CPU counterfactual, not a canonical oracle."""
import math
import os
from pathlib import Path
import shutil

PRESET = ('precision-fp32-reference',)
THREE_WAY_PRESET = ('precision-three-way',)
THREE_WAY_PHASE = 'offline_gpu_three_way_reference_complete'
PHASE = 'offline_cpu_fp32_reference_complete'
BLOCK = 4 << 20
MAX_GRAPH = 24 << 20
MAX_WEIGHTS = 2 << 30
MAX_SPECIAL_CONSTANTS = 16
MAX_MASK_EDGES = 24
MAX_MASK_DEPTH = 8


def external_span(tensor, backing):
  fields = {v.key: v.value for v in tensor.external_data}
  sizes = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2,
           11: 8, 12: 4, 13: 8}
  count = math.prod(tensor.dims)
  if (len(fields) != len(tensor.external_data) or fields.get('location') != backing.name
      or set(fields) - {'location', 'offset', 'length'} or tensor.raw_data
      or tensor.data_type not in sizes or count <= 0 or any(d <= 0 for d in tensor.dims)
      or backing.is_symlink() or not backing.is_file()):
    raise ValueError('Unsupported external tensor: ' + tensor.name)
  length = count * sizes[tensor.data_type]
  offset = fields.get('offset', '0')
  declared = fields.get('length', str(length))
  if (not offset.isascii() or not offset.isdecimal() or not declared.isascii()
      or not declared.isdecimal() or int(declared) != length or int(offset) + length > backing.stat().st_size):
    raise ValueError('Invalid external tensor span: ' + tensor.name)
  return int(offset), length


def constant_receipt(graph, tensor, array):
  """Record actual consumers and special values without dumping tensor data."""
  import numpy as np
  consumers = [{'node': node.name[:80], 'op': node.op_type, 'domain': node.domain, 'port': port}
               for node in graph.node for port, name in enumerate(node.input) if name == tensor.name]
  return {'name': tensor.name[:80], 'declared_dtype': int(tensor.data_type),
          'actual_dtype': str(array.dtype), 'shape': list(array.shape),
          'elements': int(array.size), 'nan': int(np.count_nonzero(np.isnan(array))),
          'negative_inf': int(np.count_nonzero(np.isneginf(array))),
          'positive_inf': int(np.count_nonzero(np.isposinf(array))),
          'consumer_count': len(consumers), 'consumers': consumers[:16]}


def mask_use_contract(graph, name, *, negative, all_inf, zero_mask):
  """Bounded all-branch trace through only value-preserving float/shape ops.

  A Cast is never a terminal justification. Every reachable consumer must
  end at a recognized semantic port; graph I/O escape, cycles, unrecognized
  operations or budget exhaustion fail closed.
  """
  from collections import defaultdict
  from onnx import AttributeProto as A, TensorProto as T

  uses = defaultdict(list)
  for node in graph.node:
    for port, value in enumerate(node.input):
      if value:
        uses[value].append((node, port))
  public = {v.name for v in (*graph.input, *graph.output)}
  shape_ops = {'Reshape', 'Expand', 'Squeeze', 'Unsqueeze', 'Flatten', 'Transpose', 'Tile'}
  pending = [(name, 0, (), False)]
  paths = []
  while pending:
    value, depth, ancestors, softmax_only = pending.pop()
    if (value in public or value in ancestors or depth >= MAX_MASK_DEPTH
        or not uses[value] or len(uses[value]) + len(paths) + len(pending) > MAX_MASK_EDGES):
      return {'accepted': False, 'reason': 'public_or_unresolved_or_bounded_path', 'edges': paths,
              'blocked_tensor': value[:80]}
    for node, port in uses[value]:
      row = {'tensor': value[:80], 'node': node.name[:80], 'op': node.op_type,
             'domain': node.domain[:40], 'port': port, 'depth': depth}
      paths.append(row)
      if node.domain not in ('', 'ai.onnx') or list(node.input).count(value) != 1:
        row['decision'] = 'unsupported_domain_or_repeated_operand'
        return {'accepted': False, 'reason': row['decision'], 'edges': paths}
      op = node.op_type
      forward = False
      if op == 'Cast' and port == 0 and len(node.input) == 1:
        attrs = [a for a in node.attribute if a.name == 'to']
        row['cast_to'] = int(attrs[0].i) if len(attrs) == 1 and attrs[0].type == A.INT else None
        forward = row['cast_to'] in (T.FLOAT, T.FLOAT16)
      elif op == 'Identity' and port == 0 and len(node.input) == 1:
        forward = True
      elif not softmax_only and op in shape_ops and port == 0:
        forward = all_inf or zero_mask
      elif softmax_only and op == 'Softmax' and port == 0 and len(node.input) == 1:
        row['decision'] = 'attention_softmax'
        continue
      elif not softmax_only and all_inf and op == 'Where' and len(node.input) == 3 and port in (1, 2):
        row['decision'] = 'where_data'
        continue
      elif not softmax_only and all_inf and op == 'Clip' and port == (1 if negative else 2):
        row['decision'] = 'clip_bound'
        continue
      elif not softmax_only and all_inf and op == ('Max' if negative else 'Min') and len(node.input) >= 2:
        row['decision'] = 'neutral_extremum'
        continue
      elif not softmax_only and zero_mask and op == 'Add' and len(node.input) == 2:
        forward = True
      if not forward or len(node.output) != 1 or not node.output[0]:
        row['decision'] = 'unsupported_terminal_or_forwarder'
        return {'accepted': False, 'reason': row['decision'], 'edges': paths}
      row['decision'] = 'trace_forward'
      row['output'] = node.output[0][:80]
      pending.append((node.output[0], depth + 1, (*ancestors, value),
                      softmax_only or op == 'Add'))
    if len(paths) + len(pending) > MAX_MASK_EDGES:
      return {'accepted': False, 'reason': 'edge_budget', 'edges': paths}
  return {'accepted': bool(paths), 'reason': 'all_paths_recognized', 'edges': paths}


def permitted_infinity(graph, tensor, array, receipt, *, source_name):
  """Preserve only the known right-half constant and proven consumer paths."""
  import numpy as np
  if (source_name != 'right.onnx' or tensor.name != 'val_857'
      or array.dtype != np.float16 or not 0 < array.size <= 4096
      or receipt['nan'] or (receipt['negative_inf'] and receipt['positive_inf'])
      or not receipt['consumer_count'] or receipt['consumer_count'] > 16
      or not (receipt['negative_inf'] or receipt['positive_inf'])):
    return False
  negative = bool(receipt['negative_inf'])
  trace = mask_use_contract(graph, tensor.name, negative=negative,
                            all_inf=bool(np.isinf(array).all()),
                            zero_mask=negative and bool(np.all(np.isneginf(array) | (array == 0))))
  receipt['consumer_path'] = trace
  return trace['accepted']


def preflight_inline_constants(graph, source_name, on_constant):
  """Inspect every inline half initializer and tensor attribute before rewrite.

  External weights remain independently finite-checked while streaming.
  Bound the number of exceptional receipts and reject the full graph if any
  exception is unsupported. Never mutate the graph during preflight.
  """
  import json
  import numpy as np
  from onnx import AttributeProto as A, TensorProto as T, numpy_helper

  permitted = set()
  rejected = []
  special_count = 0
  def inspect(tensor, *, initializer=False, owner=None):
    nonlocal special_count
    if tensor.data_location == T.EXTERNAL or tensor.external_data or tensor.data_type != T.FLOAT16:
      return
    if math.prod(tensor.dims) * 4 > MAX_GRAPH:
      raise ValueError('Excessive inline FP32 constant: ' + tensor.name)
    array = numpy_helper.to_array(tensor)
    if array.dtype == np.float16 and np.isfinite(array).all():
      return
    special_count += 1
    if special_count > MAX_SPECIAL_CONSTANTS:
      raise ValueError('FP32 special constant receipt budget exceeded')
    receipt = constant_receipt(graph, tensor, array)
    if owner is not None:
      receipt['attribute_owner'] = owner[:80]
    allowed = initializer and permitted_infinity(graph, tensor, array, receipt, source_name=source_name)
    receipt['permitted_special_constant'] = bool(allowed)
    if on_constant is not None:
      on_constant(receipt)
    if allowed:
      permitted.add(tensor.name)
    else:
      rejected.append(receipt)
  names = [t.name for t in graph.initializer]
  if len(names) != len(set(names)):
    raise ValueError('Ambiguous FP32 initializer names')
  for tensor in graph.initializer:
    inspect(tensor, initializer=True)
  for node in graph.node:
    for attr in node.attribute:
      if attr.type == A.TENSOR:
        inspect(attr.t, owner=node.name)
      elif attr.type == A.TENSORS:
        for tensor in attr.tensors:
          inspect(tensor, owner=node.name)
  if rejected:
    first = rejected[0]
    raise ValueError('Invalid FP16 constant: ' + first['name'] + ' ' +
                     json.dumps(first, separators=(',', ':'))[:350])
  return permitted


def widen_graph(source, destination, *, disk_floor=0, on_constant=None):
  """Widen exact half values and half casts in a private, compact ONNX graph.

  Stream external weights; never materialize a whole FP32 model in Python.
  Unsupported graph constructs stop the experiment instead of guessing types.
  """
  import numpy as np
  import onnx
  from onnx import AttributeProto as A, TensorProto as T, numpy_helper

  source, destination = Path(source), Path(destination)
  backing = source.parent / 'weights.bin'
  widened = destination.with_suffix('.bin')
  if (source.parent != destination.parent or source == destination or source.is_symlink()
      or not source.is_file() or not 0 < source.stat().st_size <= MAX_GRAPH
      or destination.exists() or destination.is_symlink() or widened.exists() or widened.is_symlink()):
    raise ValueError('Invalid private FP32 graph paths')
  model = onnx.load(source, load_external_data=False)
  graph = model.graph
  if model.functions or graph.sparse_initializer or model.training_info:
    raise ValueError('Unsupported function, sparse initializer or training graph in FP32 trial')
  permitted = preflight_inline_constants(graph, source.name, on_constant)
  counts = {'half_initializers': 0, 'half_attribute_tensors': 0, 'half_casts': 0,
            'half_value_types': 0, 'widened_external_bytes': 0}
  for value in (*graph.input, *graph.output, *graph.value_info):
    if not value.type.HasField('tensor_type'):
      raise ValueError('Unsupported non-tensor type in FP32 trial: ' + value.name)
    if value.type.tensor_type.elem_type == T.FLOAT16:
      value.type.tensor_type.elem_type = T.FLOAT
      counts['half_value_types'] += 1

  def inline(tensor, *, initializer=False):
    if tensor.data_location == T.EXTERNAL or tensor.external_data:
      raise ValueError('External attribute tensor unsupported')
    if tensor.data_type == T.FLOAT16:
      if math.prod(tensor.dims) * 4 > MAX_GRAPH:
        raise ValueError('Excessive inline FP32 constant')
      array = numpy_helper.to_array(tensor)
      if array.dtype != np.float16 or (not np.isfinite(array).all() and
                                      not (initializer and tensor.name in permitted)):
        raise ValueError('FP32 constant differs from preflight: ' + tensor.name)
      converted = array.astype(np.float32)
      # A widening may not replace infinities by finite extrema or alter signs.
      if not np.array_equal(array, converted):
        raise ValueError('FP16 constant changed during widening: ' + tensor.name)
      tensor.CopyFrom(numpy_helper.from_array(converted, name=tensor.name))
      return True
    return False

  with widened.open('xb') as out:
    for tensor in graph.initializer:
      if tensor.data_location != T.EXTERNAL:
        counts['half_initializers'] += int(inline(tensor, initializer=True))
        continue
      offset, length = external_span(tensor, backing)
      if tensor.data_type != T.FLOAT16:
        continue
      start = out.tell()
      if start + length * 2 > MAX_WEIGHTS or shutil.disk_usage(source.parent).free < disk_floor + length * 2:
        raise ValueError('FP32 scratch weights exceed storage reserve')
      # The stage and weights.bin come from the existing verified CPU worker.
      with backing.open('rb') as stream:
        stream.seek(offset)
        remaining = length
        while remaining:
          raw = stream.read(min(BLOCK, remaining))
          if not raw or len(raw) % 2:
            raise ValueError('Truncated FP16 weight stream')
          values = np.frombuffer(raw, dtype='<f2')
          if not np.isfinite(values).all():
            raise ValueError('Nonfinite FP16 weights')
          out.write(values.astype('<f4').tobytes())
          remaining -= len(raw)
      tensor.data_type = T.FLOAT
      tensor.ClearField('external_data')
      for key, value in (('location', widened.name), ('offset', str(start)), ('length', str(length * 2))):
        field = tensor.external_data.add()
        field.key, field.value = key, value
      counts['half_initializers'] += 1
      counts['widened_external_bytes'] += length * 2
  for node in graph.node:
    if node.domain not in ('', 'ai.onnx'):
      raise ValueError('Unsupported operator domain in FP32 trial: ' + node.domain)
    for attr in node.attribute:
      if attr.type in (A.GRAPH, A.GRAPHS, A.SPARSE_TENSOR, A.SPARSE_TENSORS, A.TYPE_PROTO, A.TYPE_PROTOS):
        raise ValueError('Unsupported nested/type attribute in FP32 trial: ' + node.name)
      if attr.type == A.TENSOR:
        counts['half_attribute_tensors'] += int(inline(attr.t))
      elif attr.type == A.TENSORS:
        counts['half_attribute_tensors'] += sum(int(inline(t)) for t in attr.tensors)
      elif attr.type == A.INT and attr.name in ('to', 'dtype') and attr.i == T.FLOAT16:
        if node.op_type != 'Cast' or attr.name != 'to':
          raise ValueError('Unsupported FP16 type selector: ' + node.name)
        attr.i = T.FLOAT
        counts['half_casts'] += 1
  onnx.save_model(model, destination)
  if destination.stat().st_size > MAX_GRAPH:
    raise ValueError('Widened graph exceeds metadata budget')
  onnx.checker.check_model(str(destination), full_check=False)
  return counts


def compare_widened(expected, actual, name):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  if expected.dtype.kind == 'f':
    if actual.dtype != np.float32:
      raise ValueError('Expected FP32 reference output: ' + name)
    metric = compare_array(expected.astype(np.float32), actual, name)
  else:
    metric = compare_array(expected, actual, name)
  reference = expected.astype(np.float64)
  rms = float(np.sqrt(np.mean(reference * reference)))
  return {**metric, 'original_dtype': str(expected.dtype), 'widened_dtype': str(actual.dtype),
          'reference_rms': rms, 'relative_l2': metric['rmse'] / rms if rms else None}


def widened_feeds(session, values):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import bind_inputs, ort_dtype
  feeds = {}
  for desc in session.get_inputs():
    value = values[desc.name]
    dtype = ort_dtype(desc.type)
    feeds[desc.name] = value.astype(np.float32) if value.dtype == np.float16 and dtype == np.float32 else value
  return bind_inputs(session.get_inputs(), feeds)


def fp32_worker(stage, side, retain_public=False):
  """One CPU session per process, using the exact accepted first-frame inputs."""
  import gc
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_cpu_workers import ReferenceReplay, input_digest
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays, save_arrays, synthetic_feeds
  from openpilot.tools.jetson.nexo_n16_registry import load_registry
  from openpilot.tools.jetson.nexo_n16_trt_trial import DISK_FLOOR

  stage = Path(stage)
  role = 'fp32_' + side
  if side not in ('left', 'right'):
    raise ValueError('Unknown FP32 reference half')
  destination = stage / (role + '.onnx')
  try:
    os.nice(5)
    spec, _ = load_registry()
    proof = read_report(stage / 'probe-result.json')['plan']
    boundary = load_arrays(stage / 'first-boundary.npz')
    if (proof.get('probe_public_outputs_exact') is not True or len(boundary) != 9
        or set(boundary) != {e['tensor'] for e in proof['boundary']}):
      raise ValueError('Unverified FP32 reference boundary provenance')
    replay = ReferenceReplay(stage / 'reference.xz', spec, frames=1)
    try:
      feeds = synthetic_feeds(replay.get_inputs(), 0)
      if input_digest(feeds).hex() != proof['first_frame_input_sha256']:
        raise ValueError('FP32 reference input identity differs')
      expected = dict(zip([v.name for v in replay.get_outputs()], replay.run(None, feeds), strict=True))
      replay.finish()
    finally:
      replay.close()
    source = stage / (side + '.onnx')
    save_json(stage / 'phase.json', {'phase': role + '_widen'})
    special_constants = []
    def record_constant(receipt):
      special_constants.append(receipt)
      save_json(stage / (role + '-constants.json'), {'constants': special_constants})
    counts = widen_graph(source, destination, disk_floor=DISK_FLOOR, on_constant=record_constant)
    receipt = {'source_graph_sha256': digest(source), 'widened_graph_sha256': digest(destination),
               'widened_weights_sha256': digest(destination.with_suffix('.bin')), 'conversion': counts,
               'first_frame_input_sha256': proof['first_frame_input_sha256'], 'special_constants': special_constants}
    save_json(stage / 'phase.json', {'phase': role + '_cpu_session'})
    session = cpu_session(destination)
    available = dict(feeds)
    if side == 'right':
      left = load_arrays(stage / 'fp32-left.npz')
      if set(left) & set(available) or not set(boundary) <= set(left):
        raise ValueError('Unexpected FP32 left output ownership')
      available.update(left)
    save_json(stage / 'phase.json', {'phase': role + '_cpu_inference'})
    actual = dict(zip([v.name for v in session.get_outputs()], session.run(None, widened_feeds(session, available)), strict=True))
    if not actual or any(not np.isfinite(v).all() for v in actual.values()):
      raise ValueError('Invalid FP32 reference outputs')
    del session
    gc.collect()
    if side == 'left':
      if not set(boundary) <= set(actual) <= set(boundary) | set(expected):
        raise ValueError('Unexpected FP32 left output contract')
      receipt['boundary_metrics'] = {n: compare_widened(v, actual[n], n) for n, v in boundary.items()}
      save_arrays(stage / 'fp32-left.npz', actual)
      receipt['left_archive_sha256'] = digest(stage / 'fp32-left.npz')
    else:
      if set(actual) & set(left) or set(actual) | (set(left) - set(boundary)) != set(expected):
        raise ValueError('FP32 public output ownership changed')
      actual.update({n: left[n] for n in set(left) - set(boundary)})
      metrics = {n: compare_widened(v, actual[n], n) for n, v in expected.items()}
      for name, (first, last) in spec['output_slices'].items():
        key = 'outputs:' + name
        metrics[key] = compare_widened(expected['outputs'][:, first:last], actual['outputs'][:, first:last], key)
      receipt['public_output_metrics'] = metrics
      if retain_public:
        save_arrays(stage / 'fp32-public.npz', actual)
        receipt['public_archive_sha256'] = digest(stage / 'fp32-public.npz')
    receipt.update(ort_version=__import__('onnxruntime').__version__, production_activation_allowed=False)
    save_json(stage / (role + '-result.json'), receipt)
  except BaseException as error:
    save_json(stage / (role + '-failure.json'), {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
  finally:
    destination.unlink(missing_ok=True)
    destination.with_suffix('.bin').unlink(missing_ok=True)
