"""OFFROAD-only widened resolved-graph CPU counterfactual, not a canonical oracle."""
import math
import os
from pathlib import Path
import shutil

PRESET = ('precision-fp32-reference',)
PHASE = 'offline_cpu_fp32_reference_complete'
BLOCK = 4 << 20
MAX_GRAPH = 24 << 20
MAX_WEIGHTS = 2 << 30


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


def permitted_infinity(graph, tensor, array, receipt, *, source_name):
  """Only the observed failing right-half constant, with an explicit port contract.

  This is a conditional hypothesis until the device reports its actual use.
  No global allowance for infinities, NaNs, or model weights.
  """
  import numpy as np
  if (source_name != 'right.onnx' or tensor.name != 'val_857'
      or array.dtype != np.float16 or not 0 < array.size <= 4096
      or receipt['nan'] or (receipt['negative_inf'] and receipt['positive_inf'])
      or tensor.name in {v.name for v in (*graph.input, *graph.output)}
      or not receipt['consumer_count'] or receipt['consumer_count'] > 16):
    return False
  negative = bool(receipt['negative_inf'])
  if not negative and not receipt['positive_inf']:
    return False
  # Finite entries are admitted only for a zero/-inf attention mask in a
  # direct Add -> Softmax path. Other recognized uses must be scalar/all-inf.
  all_inf = bool(np.isinf(array).all())
  zero_mask = negative and bool(np.all(np.isneginf(array) | (array == 0)))
  nodes = [node for node in graph.node if tensor.name in node.input]
  for node in nodes:
    ports = [i for i, name in enumerate(node.input) if name == tensor.name]
    if node.domain not in ('', 'ai.onnx') or len(ports) != 1:
      return False
    port = ports[0]
    if all_inf and node.op_type == 'Where' and port in (1, 2):
      continue
    if all_inf and node.op_type == 'Clip' and port == (1 if negative else 2):
      continue
    if all_inf and node.op_type == ('Max' if negative else 'Min') and len(node.input) >= 2:
      continue
    if zero_mask and node.op_type == 'Add' and len(node.input) == 2 and len(node.output) == 1:
      output = node.output[0]
      users = [(other, i) for other in graph.node for i, name in enumerate(other.input) if name == output]
      if (output not in {v.name for v in graph.output} and users
          and all(other.domain in ('', 'ai.onnx') and other.op_type == 'Softmax' and i == 0
                  for other, i in users)):
        continue
    return False
  return True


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
      if array.dtype != np.float16 or not np.isfinite(array).all():
        receipt = constant_receipt(graph, tensor, array)
        permitted = initializer and permitted_infinity(graph, tensor, array, receipt, source_name=source.name)
        receipt['permitted_special_constant'] = bool(permitted)
        if on_constant is not None:
          on_constant(receipt)
        if not permitted:
          import json
          raise ValueError('Invalid FP16 constant: ' + tensor.name + ' ' + json.dumps(receipt, separators=(',', ':'))[:350])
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
  return {**metric, 'original_dtype': str(expected.dtype), 'widened_dtype': str(actual.dtype)}


def widened_feeds(session, values):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import bind_inputs, ort_dtype
  feeds = {}
  for desc in session.get_inputs():
    value = values[desc.name]
    dtype = ort_dtype(desc.type)
    feeds[desc.name] = value.astype(np.float32) if value.dtype == np.float16 and dtype == np.float32 else value
  return bind_inputs(session.get_inputs(), feeds)


def fp32_worker(stage, side):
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
    else:
      if set(actual) & set(left) or set(actual) | (set(left) - set(boundary)) != set(expected):
        raise ValueError('FP32 public output ownership changed')
      actual.update({n: left[n] for n in set(left) - set(boundary)})
      metrics = {n: compare_widened(v, actual[n], n) for n, v in expected.items()}
      for name, (first, last) in spec['output_slices'].items():
        key = 'outputs:' + name
        metrics[key] = compare_widened(expected['outputs'][:, first:last], actual['outputs'][:, first:last], key)
      receipt['public_output_metrics'] = metrics
    receipt.update(ort_version=__import__('onnxruntime').__version__, production_activation_allowed=False)
    save_json(stage / (role + '-result.json'), receipt)
  except BaseException as error:
    save_json(stage / (role + '-failure.json'), {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
  finally:
    destination.unlink(missing_ok=True)
    destination.with_suffix('.bin').unlink(missing_ok=True)
