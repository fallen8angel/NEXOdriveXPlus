"""Controlled CPU-only operand and middle-stage probes; never a driving model."""
import gc
import math

from openpilot.tools.jetson import carrot_external_partb_refine as refine
from openpilot.tools.jetson import carrot_external_three_stage as three
from openpilot.tools.jetson.carrot_external_split import fixed_port
from openpilot.tools.jetson.carrot_external_split_diagnose import call, metrics, public_ports, public_values
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_arrays, POLICY

MIDDLE_INDICES = (340, 341, 342, 343, 344, 360, 368, 372, 376, 380, 400, 426)


def capture(stage, source, feeds, expected, name, label, *, whole=False):
  """One additional output per session, exact control of all original outputs."""
  import onnx
  from onnx import TensorProto, numpy_helper
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  model = onnx.load(str(source), load_external_data=False)
  graph = model.graph
  declared = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  initializers = {t.name: t for t in graph.initializer}
  if name in initializers:
    value = initializers[name]
    if value.data_type not in (TensorProto.FLOAT16, TensorProto.FLOAT) or math.prod(value.dims) * 4 > refine.MAX_PROBE_BYTES:
      raise ValueError('Unbounded initializer operand')
    result = numpy_helper.to_array(value).copy()
    return result, True
  if name not in declared:
    raise ValueError('Missing internal operand declaration')
  port = fixed_port(declared[name])
  if port['elem_type'] not in (TensorProto.FLOAT16, TensorProto.FLOAT) or math.prod(port['shape']) * 4 > refine.MAX_PROBE_BYTES:
    raise ValueError('Unbounded internal operand')
  original = {v.name for v in graph.output}
  if name not in original:
    graph.output.append(declared[name])
  target = stage / ('focus-' + label + '.onnx')
  proof = refine.save_model(model, target)
  del declared, initializers, graph, model
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  session = cpu_session(refine.checked_artifact(target, proof))
  observed = call(session, feeds)
  value = observed[name].copy()
  if name not in original:
    observed.pop(name)
  actual = public_values(public_ports(stage), observed) if whole else observed
  controlled = refine.exact(metrics(expected, actual))
  del session, observed, actual
  gc.collect()
  target.unlink()
  return value, controlled


def add_rounding(operands, actual):
  import numpy as np
  a, b = operands
  if a.dtype != np.float16 or b.dtype != np.float16 or actual.dtype != np.float16:
    raise ValueError('Add comparison requires declared FP16 operands and output')
  # One FP32 addition followed by explicit FP16 rounding; not a claim about ORT internals.
  rounded = (a.astype(np.float32) + b.astype(np.float32)).astype(np.float16)
  return metrics({'add': actual}, {'add': rounded})['add']


def add437(stage):
  import onnx
  if not refine.cut_supported(stage, 427):
    return {'state': 'unsupported', 'gpu_build_authorized': False}
  feeds, anchor_exact = refine.anchor_feeds(stage, 427)
  rows, observed = {}, {}
  for side in ('whole', 'right'):
    source = refine.whole_path(stage) if side == 'whole' else refine.right_path(stage, 427, 'right')
    model = onnx.load(str(source), load_external_data=False)
    node = model.graph.node[437 if side == 'whole' else 10]
    if node.domain or node.op_type != 'Add' or len(node.input) != 2 or list(node.output) != ['add_35']:
      return {'state': 'unsupported_add_identity', 'gpu_build_authorized': False}
    names = tuple(node.input) + tuple(node.output)
    del node, model
    gc.collect()
    if side == 'whole':
      declared = names
    elif names != declared:
      raise ValueError('Add operand identity differs between graphs')
    expected = load_arrays(stage / ('refine-base-340-whole.npz' if side == 'whole' else 'refine-base-427-right.npz'))
    if side == 'whole':
      anchor_exact = anchor_exact and refine.exact(metrics(load_arrays(stage / 'ref-0.npz'), expected))
    available = load_arrays(stage / 'diag-input-0.npz') if side == 'whole' else feeds
    values, controls = [], []
    for i, name in enumerate(names):
      try:
        value, controlled = capture(stage, source, available, expected, name, f'add437-{side}-{i}', whole=side == 'whole')
      except ValueError as error:
        return {'state': 'unsupported_operand', 'reason': str(error)[:180], 'gpu_build_authorized': False}
      values.append(value)
      controls.append(controlled)
    observed[side] = values
    rows[side] = {'controls_exact': all(controls), 'individual_controls': controls}
    try:
      rows[side]['rounded_fp32_add_vs_observed'] = add_rounding(values[:2], values[2])
    except ValueError as error:
      rows[side]['rounding_unavailable'] = str(error)
  trusted = anchor_exact and all(v['controls_exact'] for v in rows.values())
  return {'state': 'measured', 'index': 437, 'names': list(declared), 'anchor_exact': anchor_exact,
          'controls_exact': trusted, 'sides': rows,
          'operand_and_output_metrics': {name: metrics({name: a}, {name: b})[name]
                                         for name, a, b in zip(declared, observed['whole'], observed['right'], strict=True)} if trusted else {},
          'policy': POLICY, 'root_cause_confirmed': False, 'gpu_build_authorized': False,
          'production_activation_allowed': False}


def middle_probe(stage, index):
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  if index not in MIDDLE_INDICES:
    raise ValueError('Unreviewed middle probe')
  control = read_report(stage / 'split_three_anchor.json')
  if control.get('control_exact') is not True:
    return {'state': 'untrusted_anchor', 'index': index, 'gpu_build_authorized': False}
  whole, middle = refine.whole_path(stage), three.stage_path(stage, 1)
  model = onnx.load(str(whole), load_external_data=False)
  node = model.graph.node[index]
  names = list(node.output)
  op = node.op_type
  del node, model
  gc.collect()
  if len(names) != 1:
    return {'state': 'unsupported', 'index': index, 'gpu_build_authorized': False}
  name = names[0]
  original = load_arrays(stage / 'diag-input-0.npz')
  available = {**original, **load_arrays(stage / 'three-anchor-0.npz')}
  session = cpu_session(middle)
  baseline = call(session, available)
  del session
  gc.collect()
  try:
    a, ac = capture(stage, whole, original, load_arrays(stage / 'ref-0.npz'), name, f'middle-{index}-whole', whole=True)
    b, bc = capture(stage, middle, available, baseline, name, f'middle-{index}-stage')
  except ValueError as error:
    return {'state': 'unsupported', 'index': index, 'reason': str(error)[:180], 'gpu_build_authorized': False}
  return {'state': 'measured', 'index': index, 'op': op, 'name': name, 'controls_exact': ac and bc,
          'metric': metrics({name: a}, {name: b})[name] if ac and bc else None,
          'root_cause_confirmed': False, 'gpu_build_authorized': False, 'production_activation_allowed': False}
