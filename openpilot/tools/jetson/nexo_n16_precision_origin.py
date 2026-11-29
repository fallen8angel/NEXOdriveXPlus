"""Read-only N16 native-vs-ORT precision provenance; no TensorRT engine build."""
import gc
from pathlib import Path

PRESET = ('precision-origin',)
PHASE = 'offline_cpu_precision_origin_complete'
# Same original producer identities as the real TensorRT inspector.
from openpilot.tools.jetson.nexo_n16_engine_inspector import CHECKPOINTS

TARGETS = (*CHECKPOINTS, 'node_mul_26', 'node_permute_61')
BOUNDARY_TARGETS = ('InsertedPrecisionFreeCast_add_27', 'InsertedPrecisionFreeCast_val_471')


def graph_evidence(graph):
  """Use declared ONNX types only. Missing metadata is unknown, never FP16/FP32."""
  from onnx import TensorProto as T
  types = {}
  for value in (*graph.input, *graph.value_info, *graph.output):
    dtype = value.type.tensor_type.elem_type
    if dtype:
      types[value.name] = T.DataType.Name(dtype)
  for value in graph.initializer:
    types[value.name] = T.DataType.Name(value.data_type)
  nodes = {}
  producers = {}
  for node in graph.node:
    if node.name in nodes and node.name in TARGETS:
      raise ValueError('Ambiguous original precision producer: ' + node.name)
    nodes[node.name] = node
    for output in node.output:
      if output:
        producers[output] = node

  def port(name):
    if not name:
      return None
    parent = producers.get(name)
    cast_to = None
    if parent is not None and parent.op_type == 'Cast' and not parent.domain:
      cast_to = next((T.DataType.Name(a.i) for a in parent.attribute if a.name == 'to'), None)
    return {'tensor': name, 'dtype': types.get(name, 'UNKNOWN'),
            'producer': parent.name if parent is not None else None,
            'producer_op': parent.op_type if parent is not None else None,
            'cast_to': cast_to,
            'cast_source_dtype': types.get(parent.input[0], 'UNKNOWN') if cast_to and parent.input else None}

  evidence = {}
  for name in TARGETS:
    node = nodes.get(name)
    if node is None:
      evidence[name] = {'status': 'unresolved'}
      continue
    if len(node.input) > 8 or len(node.output) > 4:
      raise ValueError('Unexpected checkpoint port count')
    evidence[name] = {'status': 'declared', 'op': node.op_type, 'domain': node.domain,
                      'inputs': [port(n) for n in node.input], 'outputs': [port(n) for n in node.output]}
  return evidence


def compare_graphs(native, resolved):
  comparison = {}
  for name in TARGETS:
    a, b = native[name], resolved[name]
    if (a['status'] != 'declared' or b['status'] != 'declared' or
        (a['op'], a['domain']) != (b['op'], b['domain']) or len(a['outputs']) != len(b['outputs'])):
      comparison[name] = {'status': 'unresolved'}
      continue
    ports = []
    for x, y in zip(a['outputs'], b['outputs'], strict=True):
      if x is None or y is None:
        ports.append({'status': 'unresolved'})
      else:
        src, dst = x['dtype'], y['dtype']
        ports.append({'native_tensor': x['tensor'], 'resolved_tensor': y['tensor'],
                      'native_dtype': src, 'resolved_dtype': dst,
                      'status': 'unknown' if 'UNKNOWN' in (src, dst) else 'same' if src == dst else 'changed',
                      'declared_half_to_float': src == 'FLOAT16' and dst == 'FLOAT'})
    comparison[name] = {'status': 'matched_node_output_port', 'outputs': ports}
  return comparison


def output_rounding(boundary):
  """Ideal final FP16 rounding only, NOT a replay of upstream arithmetic."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  if len(boundary) != 9 or not set(BOUNDARY_TARGETS).issubset(boundary):
    raise ValueError('Expected all nine verified cut-360 boundary arrays')
  result = {}
  for name in BOUNDARY_TARGETS:
    value = boundary[name]
    if value.dtype != np.float32 or value.size != 131072 or not np.isfinite(value).all():
      raise ValueError('Unexpected FP32 boundary tensor: ' + name)
    with np.errstate(over='ignore', invalid='ignore'):
      rounded = value.astype(np.float16).astype(np.float32)
    if not np.isfinite(rounded).all():
      result[name] = {'status': 'half_overflow', 'nonfinite_count': int((~np.isfinite(rounded)).sum())}
      continue
    result[name] = {'status': 'measured', **compare_array(value, rounded, name),
                    'interpretation': 'final_output_rounding_only_not_upstream_error'}
  return result


def origin_worker(source, stage):
  """Separate guarded process, release native graph before reading resolved graph."""
  import os
  import onnx
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays
  from openpilot.tools.jetson.nexo_n16_trt_trial import MODEL_SHA, MODEL_BYTES
  stage, source = Path(stage), Path(source)
  try:
    nice = os.nice(5)
    save_json(stage / 'phase.json', {'phase': 'precision_origin_native_metadata'})
    if source.is_symlink() or source.stat().st_size != MODEL_BYTES or digest(source) != MODEL_SHA:
      raise ValueError('Pinned original ONNX identity changed')
    model = onnx.load(source, load_external_data=False)
    native = graph_evidence(model.graph)
    del model
    gc.collect()
    save_json(stage / 'phase.json', {'phase': 'precision_origin_resolved_metadata'})
    path = stage / 'left.onnx'
    if path.is_symlink() or not 0 < path.stat().st_size <= 24 << 20:
      raise ValueError('Unexpected resolved left ONNX metadata size')
    model = onnx.load(path, load_external_data=False)
    resolved = graph_evidence(model.graph)
    del model
    gc.collect()
    save_json(stage / 'phase.json', {'phase': 'precision_origin_output_rounding'})
    result = {'source_sha256': MODEL_SHA, 'resolved_left_sha256': digest(path),
              'native': native, 'resolved': resolved, 'node_output_dtype_comparison': compare_graphs(native, resolved),
              'ideal_boundary_rounding': output_rounding(load_arrays(stage / 'first-boundary.npz')),
              'worker_nice': nice, 'actual_kernel_precision_measured': False,
              'native_fp16_execution_verified': False, 'production_activation_allowed': False}
    save_json(stage / 'origin-result.json', result)
  except BaseException as error:
    save_json(stage / 'origin-failure.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
