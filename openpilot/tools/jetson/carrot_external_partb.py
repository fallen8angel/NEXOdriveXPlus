"""Bounded CPU-only Light speed 2 Part B probes. No engine publication."""
from collections import Counter
import gc
import math

from openpilot.tools.jetson.carrot_external_split import (
  CUT, NODE_COUNT, SplitReplay, checked_half, fixed_port, partition_contract, extract_graph,
)
from openpilot.tools.jetson.carrot_external_split_diagnose import call, metrics, summary
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays, save_arrays, POLICY

MAX_PROBES = 24
MAX_PROBE_BYTES = 32 << 20
PROMOTABLE = frozenset(('MatMul', 'Add', 'Sub', 'Mul', 'Div', 'Softmax', 'Sigmoid', 'Tanh', 'Exp', 'Sqrt'))


def inventory(graph, cut):
  """Topological sampling, with a strict aggregate output memory budget."""
  import onnx
  from onnx import TensorProto
  nodes = list(graph.node)
  if not 0 <= cut < len(nodes):
    raise ValueError('Invalid probe cut')
  values = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  public = {v.name for v in graph.output}
  rows = []
  for index, node in enumerate(nodes[cut:], cut):
    for name in filter(None, node.output):
      if name in public or name not in values:
        continue
      try:
        port = fixed_port(values[name])
      except ValueError:
        continue
      if port['elem_type'] not in (TensorProto.FLOAT16, TensorProto.FLOAT):
        continue
      nbytes = math.prod(port['shape']) * (2 if port['elem_type'] == TensorProto.FLOAT16 else 4)
      if not 0 < nbytes <= 4 << 20:
        continue
      rows.append({'index': index, 'op': node.op_type, 'domain': node.domain, 'port': port,
                   'bytes': nbytes, 'promotion_candidate': node.op_type in PROMOTABLE and not node.domain
                   and len(node.output) == 1 and port['elem_type'] == TensorProto.FLOAT16})
  selected, used, names = [], 0, set()
  # Prioritize early nodes, then spread checkpoints across the rest of Part B.
  positions = list(range(min(8, len(rows))))
  if rows:
    positions += [round(i * (len(rows) - 1) / 15) for i in range(16)]
  for i in positions:
    row = rows[i]
    if row['port']['name'] in names or used + row['bytes'] > MAX_PROBE_BYTES:
      continue
    selected.append(row)
    names.add(row['port']['name'])
    used += row['bytes']
    if len(selected) == MAX_PROBES:
      break
  selected.sort(key=lambda row: row['index'])
  if not selected:
    raise ValueError('No bounded typed internal probes')
  casts = []
  for index, node in enumerate(nodes[cut:], cut):
    if node.op_type == 'Cast' and not node.domain:
      casts.append({'index': index, 'to': next((onnx.helper.get_attribute_value(a)
                    for a in node.attribute if a.name == 'to'), None)})
  return {'node_count': len(nodes) - cut, 'op_counts': dict(Counter(n.op_type for n in nodes[cut:])),
          'declared_casts': casts, 'probes': selected, 'eligible_probe_count': len(rows),
          'probe_bytes': used, 'exhaustive_trace': False, 'runtime_inserted_casts_observed': False}


def trace_model(stage, side):
  import onnx
  contract = read_report(stage / 'split_contract.json')
  if contract.get('cut') != CUT or contract.get('nodes') != NODE_COUNT:
    raise ValueError('Part B model identity changed')
  if side == 'whole':
    source = stage / 'split-inferred.onnx'
    if digest(source) != contract['inferred_sha256']:
      raise ValueError('Whole source digest differs')
  elif side == 'right':
    source = checked_half(stage, 'right')
  else:
    raise ValueError('Unknown trace side')
  model = onnx.load(str(source), load_external_data=False)
  graph = model.graph
  plan = inventory(graph, CUT) if side == 'whole' else read_report(stage / 'split_partb_model_whole.json')['inventory']
  values = {v.name: v for v in graph.value_info}
  for row in plan['probes']:
    name = row['port']['name']
    local = row['index'] if side == 'whole' else row['index'] - CUT
    node = graph.node[local]
    if name not in node.output or node.op_type != row['op'] or name not in values or fixed_port(values[name]) != row['port']:
      raise ValueError('Probe identity differs: ' + name)
    graph.output.append(values[name])
  target = stage / ('partb-trace-' + side + '.onnx')
  if target.exists():
    raise ValueError('Trace destination exists')
  onnx.save(model, str(target))
  del model, graph, values
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {'sha256': digest(target), 'bytes': target.stat().st_size, 'inventory': plan,
          'arithmetic_changed': False, 'production_activation_allowed': False}


def trace_replay(stage, side):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  path = stage / ('partb-trace-' + side + '.onnx')
  proof = read_report(stage / ('split_partb_model_' + side + '.json'))
  if path.stat().st_size != proof['bytes'] or digest(path) != proof['sha256']:
    raise ValueError('Trace artifact identity differs')
  # First-frame input is identical to the original full-model input.
  feeds = load_arrays(stage / 'diag-input-0.npz')
  anchor = load_arrays(stage / 'diag-anchor-0.npz')
  contract = read_report(stage / 'split_contract.json')
  baseline = None
  if side == 'right':
    feeds.update({name: anchor[name] for name in contract['boundary']})
    baseline_session = cpu_session(checked_half(stage, 'right'))
    baseline = call(baseline_session, feeds)
    del baseline_session
    gc.collect()
  session = cpu_session(path)
  observed = call(session, feeds)
  probes = {row['port']['name'] for row in proof['inventory']['probes']}
  public = set(contract['public_left'] + contract['public_right'] if side == 'whole' else contract['public_right'])
  if set(observed) != probes | public:
    raise ValueError('Trace output set differs')
  if side == 'whole':
    from openpilot.tools.jetson.carrot_external_split_diagnose import public_ports, public_values
    actual_public = public_values(public_ports(stage), observed)
    baseline = {name: anchor[name] for name in public}
  else:
    actual_public = {name: observed[name] for name in public}
  control = metrics(baseline, actual_public)
  anchor_exact = True
  if side == 'whole':
    raw = load_arrays(stage / 'ref-0.npz')
    anchor_exact = all(v['max_abs_error'] == 0 for v in metrics(raw, baseline).values())
  save_arrays(stage / ('partb-trace-' + side + '.npz'), {name: observed[name] for name in probes})
  return {'instrumentation_control': control, 'control_match': all(v['passed'] for v in control.values()),
          'control_exact': anchor_exact and all(v['max_abs_error'] == 0 for v in control.values()),
          'anchor_public_exact': anchor_exact if side == 'whole' else None,
          'frame_zero_based': 0, 'production_activation_allowed': False}


def compare_trace(stage):
  plan = read_report(stage / 'split_partb_model_whole.json')['inventory']
  whole = read_report(stage / 'split_partb_trace_whole.json')
  right = read_report(stage / 'split_partb_trace_right.json')
  observed = metrics(load_arrays(stage / 'partb-trace-whole.npz'), load_arrays(stage / 'partb-trace-right.npz'))
  controls = whole.get('control_exact') is True and right.get('control_exact') is True
  rows = [{**row, 'metric': observed[row['port']['name']]} for row in plan['probes']]
  first = next((row for row in rows if not row['metric']['passed']), None)
  # A sampled divergence need not be the root cause. Experiment only on an
  # observed failing, supported operator after exact public-output controls.
  candidate = next((row for row in rows if not row['metric']['passed'] and row['promotion_candidate']), None) if controls else None
  return {'controls_exact': controls, 'probes': rows,
          'first_sampled_outside': first if controls else None, 'promotion_candidate': candidate,
          'first_actual_divergent_node_confirmed': False, 'exhaustive_trace': False,
          'policy': POLICY, 'gpu_build_authorized': False}


def promote_node(model, local_index, expected):
  """Cast one reviewed FP16 arithmetic node to FP32 and restore its FP16 output."""
  from onnx import TensorProto, helper
  graph = model.graph
  node = graph.node[local_index]
  if (node.domain or node.op_type not in PROMOTABLE or node.op_type != expected['op']
      or list(node.output) != [expected['port']['name']] or not node.input or not all(node.input)):
    raise ValueError('Unsupported promotion node')
  types = {v.name: v.type.tensor_type.elem_type for v in (*graph.input, *graph.output, *graph.value_info)}
  types.update({v.name: v.data_type for v in graph.initializer})
  if any(types.get(n) != TensorProto.FLOAT16 for n in (*node.input, *node.output)):
    raise ValueError('Promotion requires homogeneous declared FP16 tensors')
  occupied = set(types) | {n for op in graph.node for n in (*op.input, *op.output)}
  aliases = {n: n + '__partb_fp32_probe' for n in dict.fromkeys((*node.input, *node.output))}
  if occupied & set(aliases.values()):
    raise ValueError('Promotion alias collision')
  inputs, output = list(node.input), node.output[0]
  for i, name in enumerate(inputs):
    node.input[i] = aliases[name]
  node.output[0] = aliases[output]
  for name in dict.fromkeys(inputs):
    graph.node.insert(local_index, helper.make_node('Cast', [name], [aliases[name]], to=TensorProto.FLOAT))
    local_index += 1
  graph.node.insert(local_index + 1, helper.make_node('Cast', [aliases[output]], [output], to=TensorProto.FLOAT16))
  return {'operator': expected['op'], 'whole_node_index': expected['index'],
          'output': output, 'weights_changed': False, 'public_ports_changed': False}


def promotion_model(stage):
  import onnx
  candidate = read_report(stage / 'split_partb_compare.json').get('promotion_candidate')
  if not candidate:
    return {'state': 'no_eligible_first_probe', 'tested': False}
  model = onnx.load(str(checked_half(stage, 'right')), load_external_data=False)
  try:
    receipt = promote_node(model, candidate['index'] - CUT, candidate)
  except ValueError as error:
    return {'state': 'promotion_unsupported', 'tested': False, 'reason': str(error)}
  target = stage / 'partb-promoted.onnx'
  if target.exists():
    raise ValueError('Promotion destination exists')
  onnx.save(model, str(target))
  del model
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {**receipt, 'state': 'promotion_prepared', 'tested': False,
          'sha256': digest(target), 'bytes': target.stat().st_size}


def promotion_replay(stage, spec, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  proof = read_report(stage / 'split_partb_promote_model.json')
  if proof.get('state') != 'promotion_prepared':
    return {'state': 'not_tested', 'tested': False, 'gpu_build_authorized': False}
  path = stage / 'partb-promoted.onnx'
  if path.stat().st_size != proof['bytes'] or digest(path) != proof['sha256']:
    raise ValueError('Promoted model digest differs')
  contract = read_report(stage / 'split_contract.json')
  right = cpu_session(path)
  same = []
  for frame in range(frames):
    anchor = load_arrays(stage / f'diag-anchor-{frame}.npz')
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    feeds.update({n: anchor[n] for n in contract['boundary']})
    same.append(metrics({n: anchor[n] for n in contract['public_right']}, call(right, feeds)))
  left = cpu_session(checked_half(stage, 'left'))
  adapter = SplitReplay(left, right, read_report(stage / 'ports.json'), contract)
  recurrent = []
  def observe(frame, values):
    recurrent.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)
  result = replay(adapter, spec, frames, observe)
  if result['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Promotion replay input sequence differs')
  return {'state': 'promotion_measured', 'tested': True, 'same_input': summary(same),
          'recurrent': summary(recurrent), 'replay': result, 'policy': POLICY,
          'gpu_build_authorized': False, 'production_activation_allowed': False}


def report(trace, promotion, native=None, alternative=None):
  first = trace.get('first_sampled_outside')
  native = native or {}
  alternative = alternative or {}
  return {'controls_exact': trace.get('controls_exact') is True, 'sampled_first': first,
          'probe_count': len(trace.get('probes', [])), 'exact_first_node_confirmed': False,
          'promotion_tested': promotion.get('tested') is True,
          'native_same_input_outside': (native.get('right_with_anchor_boundary') or {}).get('outside_tolerance'),
          'native_recurrent_outside': (native.get('independent_recurrence_vs_raw') or {}).get('outside_tolerance'),
          'promotion_recurrent_outside': (promotion.get('recurrent') or {}).get('outside_tolerance'),
          'promotion_same_input_outside': (promotion.get('same_input') or {}).get('outside_tolerance'),
          'alternative_cut': alternative.get('cut'),
          'alternative_same_input_outside': (alternative.get('same_input') or {}).get('outside_tolerance'),
          'alternative_recurrent_outside': (alternative.get('recurrent') or {}).get('outside_tolerance'),
          'gpu_build_authorized': False, 'production_activation_allowed': False}


ALT_CUT = 426


def alternative_extract(stage, side):
  """Compare the next surveyed cut, without changing the reviewed 340 artifacts."""
  import onnx
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  if side not in ('left', 'right'):
    raise ValueError('Invalid alternative side')
  source = stage / 'split-inferred.onnx'
  primary = read_report(stage / 'split_contract.json')
  if (primary.get('cut') != CUT or primary.get('nodes') != NODE_COUNT
      or digest(source) != primary.get('inferred_sha256')):
    raise ValueError('Alternative source identity changed')
  model = onnx.load(str(source), load_external_data=False)
  contract = partition_contract(model.graph, ALT_CUT)
  if (contract['nodes'] != NODE_COUNT or len(contract['boundary']) != 6
      or set(contract['public_left']) != set(primary['public_left'])
      or set(contract['public_right']) != set(primary['public_right'])):
    raise ValueError('Alternative cut contract changed')
  contract_path = stage / 'partb-alt-contract.json'
  if side == 'left':
    if contract_path.exists():
      raise ValueError('Alternative contract exists')
    save_json(contract_path, contract)
  elif read_report(contract_path) != contract:
    raise ValueError('Alternative sides disagree')
  ports = extract_graph(model, contract, side)
  target = stage / ('partb-alt-' + side + '.onnx')
  if target.exists():
    raise ValueError('Alternative model exists')
  onnx.save(model, str(target))
  del model
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {'cut': ALT_CUT, 'side': side, 'ports': ports, 'bytes': target.stat().st_size,
          'sha256': digest(target), 'production_activation_allowed': False}


def alternative_replay(stage, spec, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  contract = read_report(stage / 'partb-alt-contract.json')
  if contract.get('cut') != ALT_CUT or contract.get('nodes') != NODE_COUNT:
    raise ValueError('Alternative contract unverified')
  sessions = []
  for side in ('left', 'right'):
    path = stage / ('partb-alt-' + side + '.onnx')
    proof = read_report(stage / ('split_partb_alt_' + side + '.json'))
    if (proof.get('cut') != ALT_CUT or proof.get('side') != side
        or path.stat().st_size != proof.get('bytes') or digest(path) != proof.get('sha256')):
      raise ValueError('Alternative artifact identity changed')
    sessions.append(cpu_session(path))
  adapter = SplitReplay(*sessions, read_report(stage / 'ports.json'), contract)
  same, recurrent = [], []
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    actual = dict(zip((p.name for p in adapter.get_outputs()), adapter.run(None, feeds), strict=True))
    same.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), actual))

  def observe(frame, values):
    recurrent.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)

  result = replay(adapter, spec, frames, observe)
  if result['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Alternative input sequence differs')
  return {'cut': ALT_CUT, 'same_input': summary(same), 'recurrent': summary(recurrent),
          'replay': result, 'policy': POLICY, 'gpu_build_authorized': False,
          'production_activation_allowed': False}
