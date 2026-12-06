"""Bounded CPU-only cut window, precision region and structural three-way research."""
import gc

from openpilot.tools.jetson.carrot_external_partb_refine import (
  WINDOW_CUTS, checked_artifact, cut_supported, replay_cut, right_path, save_model, whole_path,
)
from openpilot.tools.jetson.carrot_external_split import NODE_COUNT, fixed_port, partition_contract
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report

REGIONS = {426: ('Add', 'Conv', 'Transpose'), 427: ('Conv', 'Transpose')}


def promote_region(model, operations):
  """Promote a reviewed consecutive FP16 region; retain public and external FP16 ports."""
  from onnx import TensorProto, helper
  graph = model.graph
  nodes = list(graph.node[:len(operations)])
  if tuple(n.op_type for n in nodes) != tuple(operations) or any(n.domain or len(n.output) != 1 or not all(n.input) for n in nodes):
    raise ValueError('Region operator identity differs')
  declarations = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  types = {n: v.type.tensor_type.elem_type for n, v in declarations.items()}
  types.update({t.name: t.data_type for t in graph.initializer})
  produced = {n.output[0] for n in nodes}
  external = {v for n in nodes for v in n.input if v not in produced}
  if any(types.get(n) != TensorProto.FLOAT16 for n in external | produced):
    raise ValueError('Region requires homogeneous declared FP16')
  for a, b in zip(nodes, nodes[1:]):
    if a.output[0] not in b.input:
      raise ValueError('Region is not a connected consecutive chain')
  escaped = produced & ({v for n in graph.node[len(nodes):] for v in n.input} | {v.name for v in graph.output})
  occupied = set(types) | {v for n in graph.node for v in (*n.input, *n.output)}
  aliases = {n: n + '__nexo_region_fp32' for n in external | produced}
  if occupied & set(aliases.values()):
    raise ValueError('Region alias collision')
  before = [helper.make_node('Cast', [n], [aliases[n]], to=TensorProto.FLOAT) for n in sorted(external)]
  after = [helper.make_node('Cast', [aliases[n]], [n], to=TensorProto.FLOAT16) for n in sorted(escaped)]
  for node in nodes:
    for i, name in enumerate(node.input):
      node.input[i] = aliases[name]
    node.output[0] = aliases[node.output[0]]
  # Remove stale declarations for original intermediate names that no longer exist.
  for i in range(len(graph.value_info) - 1, -1, -1):
    if graph.value_info[i].name in produced - escaped:
      del graph.value_info[i]
  del graph.node[:len(nodes)]
  for i, node in enumerate(before + nodes + after):
    graph.node.insert(i, node)
  return {'operators': list(operations), 'external_casts': len(before), 'output_casts': len(after),
          'weights_changed': False, 'public_ports_changed': False}


def prepare_region(stage, cut):
  import onnx
  if cut not in REGIONS or not cut_supported(stage, cut):
    return {'state': 'unsupported', 'cut': cut}
  rows = [read_report(stage / f'split_refine_probe_{cut}_{index}.json')
          for index in range(cut, cut + len(REGIONS[cut]))]
  if not all(r.get('controls_exact') is True for r in rows) or not any(
      r.get('metric', {}).get('passed') is False for r in rows):
    return {'state': 'not_tested', 'cut': cut, 'reason': 'exact_controlled_region_evidence_required'}
  model = onnx.load(str(right_path(stage, cut, 'right')), load_external_data=False)
  try:
    details = promote_region(model, REGIONS[cut])
  except ValueError as error:
    return {'state': 'unsupported', 'cut': cut, 'reason': str(error)}
  path = stage / f'window-region-{cut}.onnx'
  proof = save_model(model, path)
  del model
  gc.collect()
  onnx.checker.check_model(str(path), full_check=False)
  return {**proof, **details, 'state': 'prepared', 'cut': cut, 'gpu_build_authorized': False}


def compare_region(stage, spec, frames, progress, cut):
  proof = read_report(stage / f'split_window_region_{cut}.json')
  if proof.get('state') != 'prepared':
    return {'state': 'not_tested', 'cut': cut, 'gpu_build_authorized': False}
  path = checked_artifact(stage / f'window-region-{cut}.onnx', proof)
  return replay_cut(stage, spec, frames, progress, cut, replacement=path)


def three_way_structure(graph, first, second):
  """Estimate serialized initializer balance and direct cross-stage edges only."""
  if not 0 < first < second < len(graph.node):
    raise ValueError('Invalid three-way boundaries')
  partition_contract(graph, first)
  partition_contract(graph, second)
  producers = {}
  weights = {t.name: t.ByteSize() for t in graph.initializer}
  used = [set(), set(), set()]
  edges = set()
  for index, node in enumerate(graph.node):
    part = int(index >= first) + int(index >= second)
    for name in node.input:
      if name in weights:
        used[part].add(name)
      if name in producers and producers[name] != part:
        edges.add((producers[name], part, name))
    for name in filter(None, node.output):
      producers[name] = part
  values = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  from onnx import TensorProto
  import math
  sizes = {TensorProto.FLOAT16: 2, TensorProto.FLOAT: 4, TensorProto.INT64: 8,
           TensorProto.INT32: 4, TensorProto.UINT8: 1, TensorProto.BOOL: 1}
  edge_bytes = 0
  for _, _, name in edges:
    port = fixed_port(values[name])
    edge_bytes += math.prod(port['shape']) * sizes[port['elem_type']]
  return {'cuts': [first, second], 'weight_bytes': [sum(weights[n] for n in group) for group in used],
          'cross_stage_edges': len(edges), 'cross_stage_bytes': edge_bytes,
          'direct_first_to_third': sum(a == 0 and b == 2 for a, b, _ in edges),
          'structural_only': True, 'engine_build_memory_measured': False}


def structure_survey(stage):
  import onnx
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  if len(model.graph.node) != NODE_COUNT:
    raise ValueError('Window graph identity changed')
  rows = []
  for pair in ((213, 427), (340, 427), (213, 435)):
    try:
      rows.append(three_way_structure(model.graph, *pair))
    except (KeyError, ValueError) as error:
      rows.append({'cuts': list(pair), 'state': 'unsupported', 'reason': str(error)[:200]})
  return {'candidates': rows, 'three_way_cpu_parity_verified': False, 'gpu_build_authorized': False}


def report(status):
  cuts = []
  for cut in WINDOW_CUTS:
    r = status.get(f'split_refine_replay_{cut}', {})
    sides = [status.get(f'split_refine_cut_{cut}_{side}', {}) for side in ('left', 'right')]
    cuts.append({'cut': cut, 'state': r.get('state'),
                 'weight_bytes': [s.get('weight_serialized_bytes') for s in sides],
                 'boundary_bytes': sides[0].get('boundary_bytes'),
                 'same_input_outside': (r.get('same_input') or {}).get('outside_tolerance'),
                 'recurrent_outside': (r.get('recurrent') or {}).get('outside_tolerance'),
                 'build_memory_measured': False})
  regions = []
  probes = []
  for cut in REGIONS:
    for index in range(cut, cut + 3):
      p = status.get(f'split_refine_probe_{cut}_{index}', {})
      probes.append({k: p.get(k) for k in ('cut', 'index', 'state', 'op', 'metric', 'controls_exact')})
    r = status.get(f'split_window_region_replay_{cut}', {})
    regions.append({'cut': cut, 'state': r.get('state'),
                    'same_input_outside': (r.get('same_input') or {}).get('outside_tolerance'),
                    'recurrent_outside': (r.get('recurrent') or {}).get('outside_tolerance')})
  measured = [c for c in cuts if c['state'] == 'measured' and type(c['recurrent_outside']) is int
              and type(c['same_input_outside']) is int and all(type(w) is int for w in c['weight_bytes'])]
  measured.sort(key=lambda c: (c['recurrent_outside'], c['same_input_outside'], max(c['weight_bytes'])))
  profiles = {role: {'control_exact': row.get('control_exact'),
                     'cast_count': (row.get('profile') or {}).get('cast_count'),
                     'origin_hint_counts': (row.get('profile') or {}).get('origin_hint_counts')}
              for role, row in status.items() if role.startswith('split_refine_baseline_') and isinstance(row, dict)}
  return {'cuts': cuts, 'best_measured_cpu_candidate': measured[0] if measured else None,
          'region_experiments': regions, 'probes': probes, 'profiles': profiles,
          'three_way_structure': status.get('split_window_structure', {}).get('candidates', []),
          'root_cause_confirmed': False, 'gpu_build_authorized': False, 'production_activation_allowed': False}
