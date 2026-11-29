"""Isolated synthetic residual-block precision comparison, not a driving model."""
import hashlib
import math

from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array, load_arrays, save_arrays

PRESET = ('residual-isolated',)
SIDES = ('residual32', 'residual16', 'residualmixed')
PREFIX = 'InsertedPrecisionFreeCast_'
TARGETS = tuple(PREFIX + name for name in ('add_26', 'mul_27', 'add_27'))
MAX_ELEMENTS = 131072


def residual_contract(graph):
  """Copy only the original three arithmetic nodes, not their upstream graph."""
  producers = {out: node for node in graph.node for out in node.output if out}
  selected = []
  for target, op in zip(TARGETS, ('Add', 'Mul', 'Add'), strict=True):
    node = producers.get(target)
    if (node is None or node.domain or node.op_type != op or node.attribute
        or len(node.input) != 2 or not all(node.input) or list(node.output) != [target]):
      raise ValueError('Pinned residual producer changed: ' + target)
    selected.append(node)
  if set(selected[2].input) != set(TARGETS[:2]):
    raise ValueError('Pinned Add_27 input topology changed')
  # Keep original topological order (Mul_27 may itself consume Add_26).
  ordered = [n for n in graph.node if len(n.output) == 1 and n.output[0] in TARGETS]
  available, leaves, result = set(), [], []
  for node in ordered:
    for name in node.input:
      if name not in available:
        if name in TARGETS:
          raise ValueError('Non-topological residual block')
        if name not in leaves:
          leaves.append(name)
    target = node.output[0]
    result.append((target, node.op_type, tuple(node.input)))
    available.add(target)
  if len(result) != 3 or not 1 <= len(leaves) <= 4 or result[-1][0] != TARGETS[-1]:
    raise ValueError('Invalid residual block size')
  return tuple(result), tuple(leaves)


def evaluate(operations, feeds, side='reference'):
  """Independent binary64 arithmetic and explicit rounding after each node."""
  import numpy as np
  if side not in ('reference', *SIDES):
    raise ValueError('Unknown residual precision')
  if not 1 <= len(feeds) <= 4 or any(
      a.dtype != np.float32 or not 0 < a.size <= MAX_ELEMENTS
      or a.ndim > 4 or not np.isfinite(a).all() for a in feeds.values()):
    raise ValueError('Invalid residual input')
  def narrow(a):
    if np.max(np.abs(a)) > np.finfo(np.float16).max:
      raise ValueError('Residual FP16 overflow')
    return a.astype(np.float16).astype(np.float64)
  values = {k: narrow(v) if side in ('residual16', 'residualmixed') else v.astype(np.float64)
            for k, v in feeds.items()}
  results = {}
  for target, op, inputs in operations:
    if target in values or op not in ('Add', 'Mul') or len(inputs) != 2:
      raise ValueError('Invalid residual operation')
    a, b = (values[n] for n in inputs)
    if math.prod(np.broadcast_shapes(a.shape, b.shape)) > MAX_ELEMENTS:
      raise ValueError('Residual broadcast exceeds bound')
    out = a + b if op == 'Add' else a * b
    if not np.isfinite(out).all():
      raise ValueError('Nonfinite residual result')
    if side == 'residual16':
      out = narrow(out)
    elif side != 'reference':
      out = out.astype(np.float32).astype(np.float64)
    values[target] = results[target] = out
  return results


def write_graph(stage, operations, feeds, original, side):
  """Three-node scratch graph with identical FP32 external interfaces.

  mixed narrows stored inputs then computes in FP32; FP16 rounds each
  intermediate. These are controlled hypotheses, not Carrot weak tactics.
  """
  import onnx
  from onnx import TensorProto as T, helper as h
  if side not in SIDES:
    raise ValueError('Unknown residual precision')
  names = {name: f'input_{i}' for i, name in enumerate(feeds)}
  ports = [h.make_tensor_value_info(names[n], T.FLOAT, list(a.shape)) for n, a in feeds.items()]
  nodes = []
  if side in ('residual16', 'residualmixed'):
    for name in feeds:
      source = names[name]
      nodes.append(h.make_node('Cast', [source], [source + '_half'], to=T.FLOAT16))
      names[name] = source + '_half'
      if side == 'residualmixed':
        nodes.append(h.make_node('Cast', [names[name]], [source + '_wide'], to=T.FLOAT))
        names[name] = source + '_wide'
  outputs = []
  for i, (target, op, inputs) in enumerate(operations):
    public = f'output_{i}'
    local = public + '_half' if side == 'residual16' else public
    nodes.append(h.make_node(op, [names[n] for n in inputs], [local]))
    names[target] = local
    if side == 'residual16':
      nodes.append(h.make_node('Cast', [local], [public], to=T.FLOAT))
    outputs.append(h.make_tensor_value_info(public, T.FLOAT, list(original[target].shape)))
  model = h.make_model(h.make_graph(nodes, side, ports, outputs), ir_version=10,
                       opset_imports=[h.make_opsetid('', 17)])
  onnx.checker.check_model(model)
  path = stage / (side + '.onnx')
  with path.open('xb') as stream:
    stream.write(model.SerializeToString())
  return path


def prepare_residual(stage):
  import numpy as np
  import onnx
  from onnx import TensorProto as T, numpy_helper
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_gpu_trace import read_fp16_initializer
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  model = onnx.load(stage / 'left.onnx', load_external_data=False)
  operations, leaves = residual_contract(model.graph)
  constants = {v.name: v for v in model.graph.initializer}
  traced = load_arrays(stage / 'trace-original.npz')
  feeds = {}
  for name in leaves:
    if name in traced:
      a = traced[name]
    elif name in constants:
      value = constants[name]
      if math.prod(value.dims) > MAX_ELEMENTS or value.data_type not in (T.FLOAT, T.FLOAT16):
        raise ValueError('Unsupported residual constant')
      if value.data_location == T.EXTERNAL:
        a = read_fp16_initializer(value, external_dir=stage)
      else:
        a = numpy_helper.to_array(value)
    else:
      raise ValueError('Missing residual operand: ' + name)
    if a.dtype not in (np.float16, np.float32):
      raise ValueError('Unsupported residual operand dtype')
    feeds[name] = np.ascontiguousarray(a.astype(np.float32)) if a.ndim else a.astype(np.float32)
  original = {name: traced[name] for name in TARGETS}
  del model, traced, constants
  if any(a.dtype != np.float32 or a.shape != (1, 1024, 8, 16) for a in original.values()):
    raise ValueError('Pinned residual output geometry changed')
  ref = evaluate(operations, feeds)
  data = {f'input_{i}': a for i, a in enumerate(feeds.values())}
  report = {'scope': 'isolated_three_original_arithmetic_nodes_cpu_observed_frame_zero',
            'operations': operations, 'operand_names': leaves,
            'operand_sha256': {name: hashlib.sha256(a.tobytes()).hexdigest() for name, a in feeds.items()},
            'original_vs_fp64': {}, 'cases': {}, 'production_activation_allowed': False}
  for i, (target, _, _) in enumerate(operations):
    data[f'original_{i}'], data[f'ref_{i}'] = original[target], ref[target]
    report['original_vs_fp64'][target] = compare_array(ref[target], original[target].astype(np.float64), target)
  for side in SIDES:
    exact = evaluate(operations, feeds, side)
    path = write_graph(stage, operations, feeds, original, side)
    session = cpu_session(path)
    names = [f'output_{i}' for i in range(3)]
    outputs = session.run(names, {k: v for k, v in data.items() if k.startswith('input_')})
    row = {'onnx_sha256': digest(path), 'outputs': {}}
    for i, ((target, _, _), y) in enumerate(zip(operations, outputs, strict=True)):
      data[f'{side}_ref_{i}'], data[f'{side}_cpu_{i}'] = exact[target], y
      row['outputs'][target] = {'explicit_rounding_vs_fp64': compare_array(ref[target], exact[target], target),
                                'cpu_vs_explicit_reference': compare_array(exact[target], y.astype(np.float64), target),
                                'cpu_vs_original': compare_array(original[target], y, target)}
    report['cases'][side] = row
    del session
  archive = stage / 'residual-inputs.npz'
  save_arrays(archive, data)
  report['archive_sha256'] = digest(archive)
  return report


def replay_residual(stage, side):
  import numpy as np
  from jetlink.server.backends.trt.engine import TrtEngine
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  if side not in SIDES:
    raise ValueError('Unknown residual precision')
  receipt = read_report(stage / 'trace_original-result.json')['isolated_residual_cpu']
  path, plan, archive = stage / (side + '.onnx'), stage / (side + '.plan'), stage / 'residual-inputs.npz'
  built = read_report(stage / ('build_' + side + '-result.json'))
  if (any(p.is_symlink() or not p.is_file() for p in (path, plan, archive))
      or receipt['archive_sha256'] != digest(archive) or receipt['cases'][side]['onnx_sha256'] != digest(path)
      or built['bytes'] != plan.stat().st_size or built['sha256'] != digest(plan)):
    raise ValueError('Residual scratch artifact identity changed')
  data = load_arrays(archive)
  feeds = {f'input_{i}': data[f'input_{i}'] for i in range(len(receipt['operand_names']))}
  for i, name in enumerate(receipt['operand_names']):
    if hashlib.sha256(feeds[f'input_{i}'].tobytes()).hexdigest() != receipt['operand_sha256'][name]:
      raise ValueError('Residual input identity changed')
  engine = TrtEngine(str(plan))
  try:
    session = GpuSession(engine, path)
    outputs = session.run([f'output_{i}' for i in range(3)], feeds)
  finally:
    engine.close()
  rows = {}
  for i, ((target, _, _), y) in enumerate(zip(receipt['operations'], outputs, strict=True)):
    rows[target] = {'gpu_vs_original_cpu': compare_array(data[f'original_{i}'], y, target),
                    'gpu_vs_same_graph_cpu': compare_array(data[f'{side}_cpu_{i}'], y, target),
                    'gpu_vs_fp64': compare_array(data[f'ref_{i}'], y.astype(np.float64), target),
                    'gpu_vs_explicit_reference': compare_array(data[f'{side}_ref_{i}'], y.astype(np.float64), target)}
  return {'precision': side, 'outputs': rows, 'full_model_verified': False,
          'production_activation_allowed': False}
