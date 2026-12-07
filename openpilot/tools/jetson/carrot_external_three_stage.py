"""Private CPU-only three-stage parity and controlled cut-427 diagnostics."""
import gc
import math

from openpilot.tools.jetson.carrot_external_partb_refine import (
  TRACE_427, checked_artifact, exact, save_model, whole_path,
)
from openpilot.tools.jetson.carrot_external_split import IMAGE_PORTS, NODE_COUNT, fixed_port, partition_contract
from openpilot.tools.jetson.carrot_external_split_diagnose import call, metrics, normalize, public_ports, public_values, summary
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_arrays, save_arrays, ort_dtype, POLICY

CUTS = (340, 427)
TRACE_INDICES = (427, 428, 429) + TRACE_427
MAX_BOUNDARY_BYTES = 64 << 20


def derive_contract(graph, cuts=CUTS):
  """Preserve direct stage-A to stage-C edges and original output ownership."""
  from onnx import TensorProto
  first, second = cuts
  if not 0 < first < second < len(graph.node):
    raise ValueError('Invalid three-stage cuts')
  partition_contract(graph, first)
  partition_contract(graph, second)
  original_inputs = {v.name for v in graph.input}
  original_outputs = {v.name for v in graph.output}
  weights = {t.name: t.ByteSize() for t in graph.initializer}
  producer = {}
  groups = [{'inputs': set(), 'outputs': set(), 'weights': set()} for _ in range(3)]
  edges = set()
  for index, node in enumerate(graph.node):
    part = int(index >= first) + int(index >= second)
    for name in filter(None, node.input):
      if name in weights:
        groups[part]['weights'].add(name)
      elif name in original_inputs:
        groups[part]['inputs'].add(name)
      elif name in producer and producer[name] != part:
        origin = producer[name]
        groups[part]['inputs'].add(name)
        groups[origin]['outputs'].add(name)
        edges.add((origin, part, name))
    for name in filter(None, node.output):
      producer[name] = part
      if name in original_outputs:
        groups[part]['outputs'].add(name)
  declarations = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  boundary = sorted({name for _, _, name in edges})
  if original_outputs & set(boundary):
    raise ValueError('Public output reused as internal boundary is not reviewed')
  ports = {n: fixed_port(declarations[n]) for n in boundary}
  sizes = {TensorProto.FLOAT16: 2, TensorProto.FLOAT: 4}
  if any(p['elem_type'] not in sizes for p in ports.values()):
    raise ValueError('Unsupported three-stage boundary dtype')
  edge_bytes = sum(math.prod(ports[name]['shape']) * sizes[ports[name]['elem_type']] for _, _, name in edges)
  if not 0 < edge_bytes <= MAX_BOUNDARY_BYTES or len(edges) > 48:
    raise ValueError('Three-stage boundary exceeds reviewed limit')
  stages = []
  for index, group in enumerate(groups):
    if not group['inputs'] or not group['outputs']:
      raise ValueError('Empty three-stage interface')
    stages.append({'index': index, 'start': (0, first, second)[index], 'end': (first, second, len(graph.node))[index],
                   'inputs': [fixed_port(declarations[n]) for n in sorted(group['inputs'])],
                   'outputs': [fixed_port(declarations[n]) for n in sorted(group['outputs'])],
                   'weight_bytes': sum(weights[n] for n in group['weights'])})
  return {'cuts': list(cuts), 'nodes': len(graph.node), 'stages': stages, 'boundary': boundary,
          'boundary_ports': ports, 'edges': [list(e) for e in sorted(edges)], 'edge_bytes': edge_bytes,
          'public_inputs': sorted(original_inputs), 'public_outputs': sorted(original_outputs)}


def contract(stage):
  value = read_report(stage / 'split_three_contract.json')
  if value.get('cuts') != list(CUTS) or value.get('nodes') != NODE_COUNT:
    raise ValueError('Three-stage contract identity changed')
  return value


def prepare(stage):
  import onnx
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  value = derive_contract(model.graph)
  if value['nodes'] != NODE_COUNT:
    raise ValueError('Three-stage model identity changed')
  return {**value, 'gpu_build_authorized': False, 'production_activation_allowed': False}


def prune(model, part):
  """Prune a contiguous stage in place; copy only interface declarations."""
  import onnx
  graph = model.graph
  declarations = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  ins, outs = ([p['name'] for p in part[k]] for k in ('inputs', 'outputs'))
  copies = {}
  for port in part['inputs'] + part['outputs']:
    name = port['name']
    if fixed_port(declarations[name]) != port:
      raise ValueError('Three-stage declaration changed')
    value = onnx.ValueInfoProto()
    value.CopyFrom(declarations[name])
    copies[name] = value
  del graph.node[part['end']:]
  del graph.node[:part['start']]
  used = {v for node in graph.node for v in node.input if v}
  produced = {v for node in graph.node for v in node.output if v}
  weights = {t.name for t in graph.initializer}
  if used - produced - weights - set(ins) or not set(outs) <= produced:
    raise ValueError('Unbound three-stage graph')
  for i in range(len(graph.initializer) - 1, -1, -1):
    if graph.initializer[i].name not in used:
      del graph.initializer[i]
  del graph.input[:]
  graph.input.extend(copies[n] for n in ins)
  del graph.output[:]
  graph.output.extend(copies[n] for n in outs)
  for i in range(len(graph.value_info) - 1, -1, -1):
    name = graph.value_info[i].name
    if name not in used | produced or name in copies:
      del graph.value_info[i]
  if sum(t.ByteSize() for t in graph.initializer) != part['weight_bytes']:
    raise ValueError('Three-stage weights changed')


def extract(stage, index):
  import onnx
  plan = contract(stage)
  if index not in range(3):
    raise ValueError('Invalid stage index')
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  fresh = derive_contract(model.graph)
  if any(plan.get(k) != v for k, v in fresh.items()):
    raise ValueError('Three-stage extraction contract changed')
  part = plan['stages'][index]
  prune(model, part)
  path = stage / f'three-{index}.onnx'
  proof = save_model(model, path)
  del model
  gc.collect()
  onnx.checker.check_model(str(path), full_check=False)
  return {**proof, 'index': index, 'weight_bytes': part['weight_bytes'], 'structural_check_passed': True,
          'production_activation_allowed': False}


def stage_path(stage, index):
  proof = read_report(stage / f'split_three_extract_{index}.json')
  if proof.get('index') != index or proof.get('structural_check_passed') is not True:
    raise ValueError('Three-stage artifact receipt absent')
  return checked_artifact(stage / f'three-{index}.onnx', proof)


def anchors(stage, frames, progress):
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  plan = contract(stage)
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  declarations = {v.name: v for v in (*model.graph.value_info, *model.graph.output)}
  public = {v.name for v in model.graph.output}
  for name, port in plan['boundary_ports'].items():
    if fixed_port(declarations[name]) != port:
      raise ValueError('Three-stage anchor declaration changed')
    if name not in public:
      model.graph.output.append(declarations[name])
  path = stage / 'three-anchor.onnx'
  proof = save_model(model, path)
  del model
  gc.collect()
  onnx.checker.check_model(str(path), full_check=False)
  session = cpu_session(checked_artifact(path, proof))
  rows = []
  ports = public_ports(stage)
  for frame in range(frames):
    actual = call(session, load_arrays(stage / f'diag-input-{frame}.npz'))
    final = public_values(ports, actual)
    rows.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), final))
    save_arrays(stage / f'three-anchor-{frame}.npz', {**final, **{n: actual[n] for n in plan['boundary']}})
    progress(frame)
  del session
  path.unlink()
  return {'control_exact': all(exact(row) for row in rows), 'public_control': summary(rows),
          'frames': frames, 'production_activation_allowed': False}


class ThreeReplay:
  """Strict CPU adapter; public image adaptation only, no silent boundary conversion."""
  def __init__(self, sessions, ports, plan):
    if len(sessions) != 3 or len(plan['stages']) != 3:
      raise ValueError('Expected exactly three stages')
    self.sessions, self.ports, self.plan = sessions, ports, plan
    original = {p.name: p for p in ports['inputs']}
    output = {p.name: p for p in ports['outputs']}
    produced = {}
    for session, part in zip(sessions, plan['stages'], strict=True):
      if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Only CPU execution is permitted')
      for key, actual in (('inputs', session.get_inputs()), ('outputs', session.get_outputs())):
        declared = {p['name']: p for p in part[key]}
        if len(actual) != len(declared) or {p.name for p in actual} != set(declared):
          raise ValueError('Three-stage session port names differ')
        import onnx
        import numpy as np
        for p in actual:
          d = declared[p.name]
          if list(p.shape) != d['shape'] or ort_dtype(p.type) != np.dtype(onnx.helper.tensor_dtype_to_np_dtype(d['elem_type'])):
            raise ValueError('Three-stage declared session port differs')
          if key == 'inputs':
            source = original.get(p.name) if p.name in original else produced.get(p.name)
            self.match(source, p, public=p.name in original)
          else:
            if p.name in produced or p.name in original:
              raise ValueError('Duplicate three-stage producer')
            produced[p.name] = p
            if p.name in output:
              self.match(output[p.name], p, public=True)
    if not set(output) <= produced.keys():
      raise ValueError('Missing three-stage public outputs')

  @staticmethod
  def match(a, b, public=False):
    if a is None or list(a.shape) != list(b.shape):
      raise ValueError('Three-stage source shape differs')
    ad, bd = ort_dtype(a.type), ort_dtype(b.type)
    if ad != bd and not (public and b.name in IMAGE_PORTS and {str(ad), str(bd)} == {'uint8', 'float16'}):
      raise ValueError('Three-stage source dtype differs')

  def get_inputs(self):
    return self.ports['inputs']

  def get_outputs(self):
    return self.ports['outputs']

  def run_stages(self, feeds, anchor=None):
    import numpy as np
    available = dict(feeds)
    observed = []
    for session in self.sessions:
      source = available if anchor is None else {**feeds, **{n: anchor[n] for n in self.plan['boundary']}}
      args = {}
      for p in session.get_inputs():
        value = source[p.name]
        if p.name in self.plan['boundary']:
          if value.dtype != ort_dtype(p.type) or list(value.shape) != list(p.shape) or not np.isfinite(value).all():
            raise ValueError('Invalid internal three-stage tensor')
          args[p.name] = value
        else:
          args[p.name] = normalize(p, value)
      result = {p.name: normalize(p, v) for p, v in zip(session.get_outputs(), session.run(None, args), strict=True)}
      available.update(result)
      observed.append(result)
    return available, observed

  def run(self, names, feeds):
    values, _ = self.run_stages(feeds)
    final = public_values(self.ports, values)
    return [final[p.name] for p in self.get_outputs()]


def stage_metrics(adapter, rows, anchor):
  result = []
  public = {p.name: p for p in adapter.get_outputs()}
  for values in rows:
    normalized = {n: normalize(public[n], v) if n in public and n not in adapter.plan['boundary'] else v for n, v in values.items()}
    result.append(metrics({n: anchor[n] for n in normalized}, normalized))
  return result


def replay_three(stage, spec, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  plan = contract(stage)
  control = read_report(stage / 'split_three_anchor.json')
  trusted = control.get('control_exact') is True and control.get('frames') == frames
  adapter = ThreeReplay([cpu_session(stage_path(stage, i)) for i in range(3)], public_ports(stage), plan)
  same, recurrent, local, chained = [], [], [[], [], []], [[], [], []]
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    actual, rows = adapter.run_stages(feeds)
    same.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), public_values(adapter.ports, actual)))
    if trusted:
      anchor = load_arrays(stage / f'three-anchor-{frame}.npz')
      _, isolated = adapter.run_stages(feeds, anchor=anchor)
      for target, measured in ((local, isolated), (chained, rows)):
        for i, row in enumerate(stage_metrics(adapter, measured, anchor)):
          target[i].append(row)

  def observe(frame, values):
    recurrent.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)

  run = replay(adapter, spec, frames, observe)
  if run['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Three-stage recurrent input identity changed')
  return {'same_input': summary(same), 'recurrent': summary(recurrent), 'anchor_exact': trusted,
          'stage_local': [summary(rows) for rows in local] if trusted else None,
          'stage_chained': [summary(rows) for rows in chained] if trusted else None,
          'replay': run, 'policy': POLICY, 'gpu_build_authorized': False,
          'production_activation_allowed': False}


def trace_summary(rows):
  measured = [r for r in rows if r.get('state') == 'measured' and r.get('controls_exact') is True]
  measured.sort(key=lambda r: r['index'])
  first = next((r for r in measured if r['metric']['passed'] is False), None)
  earlier = [r for r in measured if first and r['index'] < first['index']]
  return {'first_sampled_outside': first, 'last_sampled_pass_before': earlier[-1] if earlier else None,
          'trusted_samples': len(measured), 'root_cause_confirmed': False, 'exhaustive_trace': False}


def cast_compare(stage):
  """Name matching is a diagnostic hint, not proof of runtime graph provenance."""
  whole = read_report(stage / 'split_refine_baseline_340_whole.json')
  right = read_report(stage / 'split_refine_baseline_427_right.json')
  trusted = whole.get('control_exact') is True and right.get('control_exact') is True and right.get('anchor_exact') is True
  a, b = (r.get('profile', {}) for r in (whole, right))
  return {'controls_exact': trusted, 'whole_cast_count': a.get('cast_count'), 'right_cast_count': b.get('cast_count'),
          'whole_origin_hints': a.get('origin_hint_counts'), 'right_origin_hints': b.get('origin_hint_counts'),
          'per_node': [{'index': i, 'whole_hints': a.get('targeted_cast_hint_counts', {}).get(str(i), 0),
                        'right_hints': b.get('targeted_cast_hint_counts', {}).get(str(i), 0)}
                       for i in TRACE_427] if trusted else [],
          'whole_targeted_events': a.get('targeted_cast_events', []) if trusted else [],
          'right_targeted_events': b.get('targeted_cast_events', []) if trusted else [],
          'runtime_graph_provenance_verified': False, 'gpu_build_authorized': False}


def report(status):
  rows = [status.get(f'split_refine_probe_427_{i}', {}) for i in TRACE_INDICES]
  from openpilot.tools.jetson.carrot_external_focus import MIDDLE_INDICES
  middle = [status.get(f'split_focus_middle_{i}', {}) for i in MIDDLE_INDICES]
  probe_fields = ('index', 'op', 'state', 'metric', 'controls_exact', 'reason',
                  'probe_contracts', 'mask_positions_equal', 'mask_position_mismatches',
                  'joint_finite_elements', 'finite_subset_metric', 'mask_semantics_verified')
  def coverage(indices, samples):
    return {'expected': len(indices),
            'trusted_finite_indices': [i for i, r in zip(indices, samples, strict=True)
                                       if r.get('state') == 'measured' and r.get('controls_exact') is True],
            'unmeasured_indices': [i for i, r in zip(indices, samples, strict=True) if not r],
            'exceptional_or_untrusted': [{'index': i, 'state': r.get('state'), 'reason': r.get('reason')}
                                        for i, r in zip(indices, samples, strict=True) if r and
                                        (r.get('state') != 'measured' or r.get('controls_exact') is not True)]}
  trace_coverage = coverage(TRACE_INDICES, rows)
  middle_coverage = coverage(MIDDLE_INDICES, middle)
  three = status.get('split_three_replay', {})
  plan = status.get('split_three_contract', {})
  two = status.get('split_refine_replay_427', {})
  def compact(r):
    return {'same_input_outside': (r.get('same_input') or {}).get('outside_tolerance'),
            'recurrent_outside': (r.get('recurrent') or {}).get('outside_tolerance'),
            'recurrent_match': (r.get('recurrent') or {}).get('match') is True}
  return {'cut': 427, 'three_cuts': list(CUTS), 'two_stage': compact(two), 'three_stage': compact(three),
          'three_weight_bytes': [p['weight_bytes'] for p in plan.get('stages', [])],
          'two_cpu_worker_peak_rss_bytes': two.get('process_peak_rss_bytes'),
          'three_cpu_worker_peak_rss_bytes': three.get('process_peak_rss_bytes'),
          'three_extract_worker_peak_rss_bytes': [status.get(f'split_three_extract_{i}', {}).get('process_peak_rss_bytes') for i in range(3)],
          'gpu_build_memory_measured': False,
          'anchor_exact': three.get('anchor_exact') is True,
          'stage_local_outside': [r['outside_tolerance'] for r in three.get('stage_local') or []],
          'stage_chained_outside': [r['outside_tolerance'] for r in three.get('stage_chained') or []],
          'trace': trace_summary(rows), 'probe_results': [{k: r[k] for k in probe_fields if k in r} for r in rows],
          'trace_coverage': trace_coverage, 'middle_coverage': middle_coverage,
          'middle_trace': trace_summary(middle),
          'diagnostic_coverage_complete': all(not c['unmeasured_indices'] and not c['exceptional_or_untrusted']
                                              for c in (trace_coverage, middle_coverage)),
          'runtime_cast_comparison': status.get('split_three_cast_compare', {}),
          'add437_operands': status.get('split_focus_add437', {}),
          'add437_fp32_replay': compact(status.get('split_refine_promote_replay_427', {})),
          'add437_fp32_preparation': status.get('split_refine_promote_427', {}),
          'middle_samples': [{k: row.get(k) for k in ('index', 'op', 'name', 'state', 'controls_exact', 'metric')}
                             for key, row in sorted(status.items()) if key.startswith('split_focus_middle_') and isinstance(row, dict)],
          'gpu_build_authorized': False, 'production_activation_allowed': False}
