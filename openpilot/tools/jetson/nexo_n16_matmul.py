"""Guarded synthetic MatMul_407 sidecar; never edit or publish the N16 graph."""
import hashlib
import math

from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array, load_arrays, save_arrays

PRESET = ('matmul-isolated',)
SIDES = ('matmul32', 'matmul16')
TARGET = 'InsertedPrecisionFreeCast_val_471'
OPERANDS = ('InsertedPrecisionFreeCast_gelu_28', 'InsertedPrecisionFreeCast_val_470')


def sample_reference(x, w, indices=None):
  """Bounded independent binary64 dot products at fixed shared coordinates."""
  import numpy as np
  if (x.dtype != np.float32 or w.dtype != np.float32 or x.ndim < 2 or w.ndim != 2
      or x.shape[-1] != w.shape[0] or min(*x.shape, *w.shape) <= 0
      or w.shape[0] > 4096 or x.size > 524288 or w.size > 4194304
      or math.prod(x.shape[:-1]) * w.shape[1] > 131072
      or not np.isfinite(x).all() or not np.isfinite(w).all()):
    raise ValueError('Unsupported isolated MatMul contract')
  shape = x.shape[:-1] + (w.shape[1],)
  if indices is None:
    indices = np.linspace(0, math.prod(shape) - 1, min(math.prod(shape), 64), dtype=np.int64)
  elif (indices.dtype != np.int64 or indices.ndim != 1 or not 0 < len(indices) <= 64
        or np.any(indices < 0) or np.any(indices >= math.prod(shape)) or len(np.unique(indices)) != len(indices)):
    raise ValueError('Invalid isolated MatMul sample coordinates')
  values = []
  for flat in indices:
    index = np.unravel_index(flat, shape)
    values.append(math.fsum(float(a) * float(b)
                            for a, b in zip(x[index[:-1]], w[:, index[-1]], strict=True)))
  return indices, np.array(values, dtype=np.float64)


def write_graph(stage, side, x, w):
  """Both engines receive identical FP32 data and exact original weight values.

  The FP16 case explicitly narrows both operands and widens the result;
  it is a controlled counterfactual, not the original weak-typing tactic.
  """
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper
  if side not in SIDES:
    raise ValueError('Unknown isolated MatMul precision')
  half = side == 'matmul16'
  nodes = ([h.make_node('Cast', ['x'], ['x16'], to=T.FLOAT16),
            h.make_node('Cast', ['weight'], ['w16'], to=T.FLOAT16)] if half else [])
  nodes.append(h.make_node('MatMul', ['x16', 'w16'] if half else ['x', 'weight'],
                           ['y16' if half else 'y'], name='isolated_MatMul_407'))
  if half:
    nodes.append(h.make_node('Cast', ['y16'], ['y'], to=T.FLOAT))
  graph = h.make_graph(nodes, side, [h.make_tensor_value_info('x', T.FLOAT, list(x.shape))],
                       [h.make_tensor_value_info('y', T.FLOAT, list(x.shape[:-1] + (w.shape[1],)))],
                       initializer=[numpy_helper.from_array(np.ascontiguousarray(w), name='weight')])
  model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])
  onnx.checker.check_model(model)
  path = stage / (side + '.onnx')
  with path.open('xb') as stream:
    stream.write(model.SerializeToString())
  return path


def sample_metrics(ref, rounded_operand_ref, y, indices):
  import numpy as np
  observed = y.flat[indices].astype(np.float64)
  return {'vs_original_operand_fp64': compare_array(ref, observed, 'original_operands'),
          'vs_execution_operand_fp64': compare_array(rounded_operand_ref, observed, 'execution_operands'),
          'operand_rounding_only': compare_array(ref, rounded_operand_ref, 'operand_rounding')}


def prepare_matmul(stage):
  import numpy as np
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  model = onnx.load(stage / 'left.onnx', load_external_data=False)
  nodes = [n for n in model.graph.node if TARGET in n.output]
  if (len(nodes) != 1 or nodes[0].name != 'node_MatMul_407' or nodes[0].op_type != 'MatMul'
      or nodes[0].domain or list(nodes[0].input) != list(OPERANDS)
      or list(nodes[0].output) != [TARGET] or nodes[0].attribute):
    raise ValueError('Pinned MatMul_407 producer contract changed')
  arrays = load_arrays(stage / 'trace-original.npz')
  x, w, original = (arrays[n] for n in (*OPERANDS, TARGET))
  if (x.shape != (1, 8, 16, 4096) or w.shape != (4096, 1024)
      or original.shape != (1, 8, 16, 1024) or original.dtype != np.float32):
    raise ValueError('Pinned MatMul_407 geometry changed')
  del model
  indices, ref = sample_reference(x, w)
  limit = np.finfo(np.float16).max
  if max(float(np.max(np.abs(x))), float(np.max(np.abs(w)))) > limit:
    raise ValueError('MatMul FP16 operand range exceeded')
  x16, w16 = x.astype(np.float16).astype(np.float32), w.astype(np.float16).astype(np.float32)
  _, narrowed_ref = sample_reference(x16, w16)
  if np.max(np.abs(narrowed_ref)) > limit:
    raise ValueError('MatMul sampled FP16 output range exceeded')
  data = {'x': x, 'w': w, 'indices': indices, 'ref': ref, 'narrowed_ref': narrowed_ref, 'original': original}
  report = {'scope': 'isolated_pinned_matmul_on_cpu_observed_synthetic_frame_zero',
            'reference': 'sampled_binary64_fsum', 'sampled_elements': len(indices),
            'weight_sha256': hashlib.sha256(w.tobytes()).hexdigest(),
            'input_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'original_cpu_vs_reference': compare_array(ref, original.flat[indices].astype(np.float64), 'original'),
            'cases': {}, 'production_activation_allowed': False}
  for side in SIDES:
    path = write_graph(stage, side, x, w)
    session = cpu_session(path)
    y = session.run(['y'], {'x': x})[0]
    if y.shape != original.shape or y.dtype != np.float32 or not np.isfinite(y).all():
      raise ValueError('Invalid isolated MatMul CPU result')
    data[side + '_cpu'] = y
    local_ref = ref if side == 'matmul32' else narrowed_ref
    report['cases'][side] = {'onnx_sha256': digest(path),
                             **sample_metrics(ref, local_ref, y, indices),
                             'vs_original_cpu': compare_array(original, y, side)}
    del session
  archive = stage / 'matmul-inputs.npz'
  save_arrays(archive, data)
  report['archive_sha256'] = digest(archive)
  return report


def replay_matmul(stage, side):
  import numpy as np
  from jetlink.server.backends.trt.engine import TrtEngine
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  if side not in SIDES:
    raise ValueError('Unknown isolated MatMul precision')
  cpu = read_report(stage / 'trace_original-result.json')['isolated_matmul_cpu']
  path, plan, archive = stage / (side + '.onnx'), stage / (side + '.plan'), stage / 'matmul-inputs.npz'
  built = read_report(stage / ('build_' + side + '-result.json'))
  if (any(p.is_symlink() or not p.is_file() for p in (path, plan, archive))
      or cpu['archive_sha256'] != digest(archive) or cpu['cases'][side]['onnx_sha256'] != digest(path)
      or built['bytes'] != plan.stat().st_size or built['sha256'] != digest(plan)):
    raise ValueError('Isolated MatMul artifact identity changed')
  data = load_arrays(archive)
  if (hashlib.sha256(data['x'].tobytes()).hexdigest() != cpu['input_sha256']
      or hashlib.sha256(data['w'].tobytes()).hexdigest() != cpu['weight_sha256']):
    raise ValueError('Isolated MatMul input identity changed')
  engine = TrtEngine(str(plan))
  try:
    session = GpuSession(engine, path)
    y = session.run(['y'], {'x': data['x']})[0]
  finally:
    engine.close()
  if y.shape != data['original'].shape or y.dtype != np.float32 or not np.isfinite(y).all():
    raise ValueError('Invalid isolated MatMul GPU result')
  local_ref = data['ref'] if side == 'matmul32' else data['narrowed_ref']
  return {'precision': side, **sample_metrics(data['ref'], local_ref, y, data['indices']),
          'gpu_vs_same_precision_cpu': compare_array(data[side + '_cpu'], y, side),
          'gpu_vs_original_cpu': compare_array(data['original'], y, side),
          'largest_cpu_gpu_disagreements': worst_reference(data['x'], data['w'], data['original'], data[side + '_cpu'], y, side),
          'production_activation_allowed': False}


def worst_reference(x, w, original, isolated_cpu, gpu, side):
  """Do not let uniform samples hide sparse errors or assume ORT FP16 is literal.

  Select at most 64 largest GPU vs original CPU discrepancies; use original
  and explicitly rounded operands independently, including output rounding.
  No change to the acceptance tolerance or to production.
  """
  import numpy as np
  if side not in SIDES or any(a.dtype != np.float32 or a.shape != original.shape
                            or not np.isfinite(a).all() for a in (original, isolated_cpu, gpu)):
    raise ValueError('Invalid MatMul worst-coordinate operands')
  delta = np.abs(gpu.astype(np.float64) - original.astype(np.float64)).ravel()
  if not 0 < delta.size <= 131072:
    raise ValueError('Invalid MatMul worst-coordinate size')
  indices = np.argsort(-delta, kind='stable')[:64].astype(np.int64)
  _, ref = sample_reference(x, w, indices)
  if side == 'matmul16':
    _, executed = sample_reference(x.astype(np.float16).astype(np.float32),
                                  w.astype(np.float16).astype(np.float32), indices)
    if np.max(np.abs(executed)) > np.finfo(np.float16).max:
      raise ValueError('MatMul FP16 worst-coordinate output overflow')
    rounded = executed.astype(np.float16).astype(np.float64)
  else:
    executed = ref
    rounded = ref.astype(np.float32).astype(np.float64)
  observed, cpu = (a.flat[indices].astype(np.float64) for a in (gpu, isolated_cpu))
  return {'selection': 'largest_gpu_vs_original_cpu_error_stable', 'indices': indices.tolist(),
          'operand_rounding_only': compare_array(ref, executed, 'operands'),
          'output_rounding_only': compare_array(executed, rounded, 'output'),
          'gpu_vs_explicit_rounded_reference': compare_array(rounded, observed, 'gpu'),
          'cpu_vs_explicit_rounded_reference': compare_array(rounded, cpu, 'cpu'),
          'gpu_vs_original_operand_reference': compare_array(ref, observed, 'original'),
          'whole_model_verified': False}
