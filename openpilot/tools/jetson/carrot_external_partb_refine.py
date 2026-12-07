"""Scratch-only single-probe and neighboring-cut research; no vehicle integration."""
import gc
import json
import math
from collections import Counter
from pathlib import Path

from openpilot.tools.jetson.carrot_external_split import (
  CUT, NODE_COUNT, PATCHED_SHA, SplitReplay, checked_half, extract_graph, fixed_port, partition_contract,
)
from openpilot.tools.jetson.carrot_external_split_diagnose import call, metrics, normalize, public_ports, public_values, summary
from openpilot.tools.jetson.carrot_external_partb import PROMOTABLE, promote_node
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays, save_arrays, ort_dtype, POLICY

CUTS = (350, 425, 426, 427)
WINDOW_CUTS = tuple(range(426, 436))
PROBE_INDICES = {340: (344, 345, 346), 426: (426, 427, 428)}
MAX_PROBE_BYTES = 4 << 20
TRACE_427 = tuple(range(430, 442)) + (448, 464, 496, 528, 640, 768)


def whole_path(stage):
  path = stage / 'split-inferred.onnx'
  proof = read_report(stage / 'split_contract.json')
  if (proof.get('nodes') != NODE_COUNT or proof.get('cut') != CUT
      or proof.get('inferred_sha256') != PATCHED_SHA or digest(path) != PATCHED_SHA):
    raise ValueError('Refine source identity changed')
  return path


def cut_contract(stage, cut):
  if cut == CUT:
    return read_report(stage / 'split_contract.json')
  result = read_report(stage / f'refine-{cut}-contract.json')
  if result.get('cut') != cut or result.get('nodes') != NODE_COUNT:
    raise ValueError('Refine cut identity changed')
  return result


def checked_artifact(path, receipt):
  if path.is_symlink() or not path.is_file() or path.stat().st_size != receipt.get('bytes') or digest(path) != receipt.get('sha256'):
    raise ValueError('Refine artifact identity changed: ' + path.name)
  return path


def right_path(stage, cut, side):
  if cut == CUT:
    return checked_half(stage, side)
  return checked_artifact(stage / f'refine-{cut}-{side}.onnx', read_report(stage / f'split_refine_cut_{cut}_{side}.json'))


def save_model(model, path):
  import onnx
  if path.exists() or path.is_symlink():
    raise ValueError('Refine destination already exists')
  onnx.save(model, str(path))
  return {'sha256': digest(path), 'bytes': path.stat().st_size}


def extract_cut(stage, cut, side):
  """Keep distinct contracts, enforce bounded typed handoffs, record weight balance."""
  import onnx
  if cut not in CUTS + WINDOW_CUTS or side not in ('left', 'right'):
    raise ValueError('Unknown refine cut or side')
  left_receipt = read_report(stage / f'split_refine_cut_{cut}_left.json') if side == 'right' else {}
  if side == 'right' and left_receipt.get('state') == 'unsupported':
    return {'state': 'unsupported', 'cut': cut, 'side': side, 'reason': left_receipt['reason']}
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  try:
    contract = partition_contract(model.graph, cut)
    primary = read_report(stage / 'split_contract.json')
    if (contract['nodes'] != NODE_COUNT or not 0 < len(contract['boundary']) <= 48
        or set(contract['public_left']) != set(primary['public_left'])
        or set(contract['public_right']) != set(primary['public_right'])):
      raise ValueError('Unsupported neighboring public output ownership or boundary count')
    declarations = {v.name: v for v in (*model.graph.input, *model.graph.value_info, *model.graph.output)}
    from onnx import TensorProto
    boundary = [fixed_port(declarations[n]) for n in contract['boundary']]
    if any(p['elem_type'] not in (TensorProto.FLOAT16, TensorProto.FLOAT) for p in boundary):
      raise ValueError('Unsupported neighboring boundary dtype')
    boundary_bytes = sum(math.prod(p['shape']) * (2 if p['elem_type'] == TensorProto.FLOAT16 else 4) for p in boundary)
    if not 0 < boundary_bytes <= 64 << 20:
      raise ValueError('Neighboring boundary exceeds byte limit')
    contract['boundary_ports'] = boundary
    contract['boundary_bytes'] = boundary_bytes
    path = stage / f'refine-{cut}-contract.json'
    if side == 'left':
      if path.exists():
        raise ValueError('Refine contract already exists')
      save_json(path, contract)
    elif cut_contract(stage, cut) != contract:
      raise ValueError('Neighboring cut contract differs between sides')
    ports = extract_graph(model, contract, side)
  except (KeyError, ValueError) as error:
    # A structural candidate may be unsuitable; do not relax the contract.
    return {'state': 'unsupported', 'cut': cut, 'side': side, 'reason': str(error)[:240]}
  weights = sum(t.ByteSize() for t in model.graph.initializer)
  target = stage / f'refine-{cut}-{side}.onnx'
  proof = save_model(model, target)
  del model
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {**proof, 'state': 'extracted', 'cut': cut, 'side': side, 'ports': ports,
          'weight_serialized_bytes': weights, 'boundary_bytes': boundary_bytes,
          'production_activation_allowed': False}


def cut_supported(stage, cut):
  return all(read_report(stage / f'split_refine_cut_{cut}_{side}.json').get('state') == 'extracted'
             for side in ('left', 'right'))


def replay_cut(stage, spec, frames, progress, cut, *, replacement=None):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  if cut != CUT and not cut_supported(stage, cut):
    return {'state': 'unsupported', 'cut': cut, 'gpu_build_authorized': False}
  contract = cut_contract(stage, cut)
  left = cpu_session(right_path(stage, cut, 'left'))
  right = cpu_session(replacement if replacement is not None else right_path(stage, cut, 'right'))
  adapter = SplitReplay(left, right, read_report(stage / 'ports.json'), contract)
  same, recurrent = [], []
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    actual = dict(zip((p.name for p in adapter.get_outputs()), adapter.run(None, feeds), strict=True))
    same.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), actual))

  def observe(frame, values):
    recurrent.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)

  run = replay(adapter, spec, frames, observe)
  if run['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Refine recurrent input identity changed')
  return {'state': 'measured', 'cut': cut, 'same_input': summary(same), 'recurrent': summary(recurrent),
          'replay': run, 'policy': POLICY, 'gpu_build_authorized': False, 'production_activation_allowed': False}


def exact(row):
  return bool(row) and all(v['max_abs_error'] == 0 and v['outside_tolerance'] == 0 for v in row.values())


def anchor_426(stage):
  return cut_anchor(stage, 426)


def cut_anchor(stage, cut):
  """Each cut needs its own independently controlled whole-model handoff."""
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  if cut not in (426, 427) or not cut_supported(stage, cut):
    return {'state': 'unsupported', 'control_exact': False}
  contract = cut_contract(stage, cut)
  path = stage / f'refine-{cut}-anchor.onnx'
  model = onnx.load(str(whole_path(stage)), load_external_data=False)
  declarations = {v.name: v for v in (*model.graph.value_info, *model.graph.output)}
  public = {v.name for v in model.graph.output}
  for port in contract['boundary_ports']:
    value = declarations[port['name']]
    if fixed_port(value) != port:
      raise ValueError('Refine anchor declaration changed')
    if port['name'] not in public:
      model.graph.output.append(value)
  proof = save_model(model, path)
  del model
  gc.collect()
  onnx.checker.check_model(str(path), full_check=False)
  session = cpu_session(checked_artifact(path, proof))
  actual = call(session, load_arrays(stage / 'diag-input-0.npz'))
  public = public_values(public_ports(stage), actual)
  control = metrics(load_arrays(stage / 'ref-0.npz'), public)
  save_arrays(stage / f'refine-{cut}-anchor.npz', {n: actual[n] for n in contract['boundary']})
  del session
  path.unlink()
  return {'state': 'measured', 'control_exact': exact(control), 'control': control, 'cut': cut}


def anchor_feeds(stage, cut):
  feeds = load_arrays(stage / 'diag-input-0.npz')
  if cut == CUT:
    anchor = load_arrays(stage / 'diag-anchor-0.npz')
    public = {n: anchor[n] for n in load_arrays(stage / 'ref-0.npz')}
    anchor_exact = exact(metrics(load_arrays(stage / 'ref-0.npz'), public))
  else:
    proof = read_report(stage / f'split_refine_anchor_{cut}.json')
    if proof.get('state') != 'measured':
      raise ValueError('Missing independent cut anchor')
    anchor = load_arrays(stage / f'refine-{cut}-anchor.npz')
    anchor_exact = proof.get('control_exact') is True
  feeds.update({n: anchor[n] for n in cut_contract(stage, cut)['boundary']})
  return feeds, anchor_exact


def profile_rows(events, declared_cast_names=None, watched=None):
  """Summarize executed CPU kernel events. Names suggest but do not prove insertion."""
  counts = Counter()
  casts = []
  origins = Counter()
  declared_cast_names = set(declared_cast_names or ())
  watched = watched or {}
  targeted = Counter()
  targeted_events = []
  for event in events:
    if not isinstance(event, dict) or event.get('cat') != 'Node':
      continue
    args = event.get('args')
    if not isinstance(args, dict) or args.get('provider') != 'CPUExecutionProvider':
      continue
    name, op = event.get('name'), args.get('op_name')
    if not isinstance(name, str) or not name.endswith('_kernel_time') or not isinstance(op, str):
      continue
    counts[op] += 1
    if op != 'Cast':
      continue
    origin = 'declared_name_match' if name.removesuffix('_kernel_time') in declared_cast_names else (
      'inserted_name_hint' if 'inserted' in name.lower() else 'unmatched')
    origins[origin] += 1
    kernel_name = name.removesuffix('_kernel_time')
    tensor_hint = kernel_name.removeprefix('InsertedPrecisionFreeCast_')
    indices = watched.get(tensor_hint, ())
    for index in indices:
      targeted[index] += 1
    if indices and len(targeted_events) < 24:
      targeted_events.append({'name': name[:180], 'indices': list(indices), 'origin_hint': origin,
                              'input_type_shape': str(args.get('input_type_shape', ''))[:160],
                              'output_type_shape': str(args.get('output_type_shape', ''))[:160]})
    if len(casts) < 24:
      casts.append({'name': name[:180], 'inserted_name_hint': 'inserted' in name.lower(), 'origin_hint': origin,
                    'input_type_shape': str(args.get('input_type_shape', ''))[:160],
                    'output_type_shape': str(args.get('output_type_shape', ''))[:300]})
  return {'kernel_counts': dict(counts), 'cast_count': counts['Cast'], 'cast_events': casts,
          'origin_hint_counts': dict(origins), 'insertion_proven': False, 'cast_events_truncated': counts['Cast'] > len(casts),
          'targeted_cast_hint_counts': dict(targeted), 'targeted_cast_events': targeted_events}


def baseline(stage, side, cut):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  if side == 'right' and cut != CUT and (not cut_supported(stage, cut) or read_report(stage / f'split_refine_anchor_{cut}.json').get('state') != 'measured'):
    return {'state': 'unsupported'}
  if side == 'whole':
    source, feeds = whole_path(stage), load_arrays(stage / 'diag-input-0.npz')
    anchor_exact = True
  else:
    source = right_path(stage, cut, 'right')
    feeds, anchor_exact = anchor_feeds(stage, cut)
  prefix = stage / f'refine-profile-{cut}-{side}'
  # Use a plain session for the comparison baseline; profiling is a separate experiment.
  session = cpu_session(source)
  raw = call(session, feeds)
  expected = public_values(public_ports(stage), raw) if side == 'whole' else raw
  del session, raw
  gc.collect()
  session = cpu_session(source, profile_prefix=prefix)
  actual = call(session, feeds)
  actual = public_values(public_ports(stage), actual) if side == 'whole' else actual
  control = metrics(expected, actual)
  path = Path(session.end_profiling())
  del session
  if (path.parent.resolve() != stage.resolve() or path.is_symlink()
      or not path.name.startswith(prefix.name) or not 0 < path.stat().st_size <= 32 << 20):
    raise ValueError('Unsafe or excessive CPU profile')
  with path.open() as stream:
    events = json.load(stream)
  if not isinstance(events, list):
    raise ValueError('Unexpected CPU profile shape')
  import onnx
  graph = onnx.load(str(source), load_external_data=False)
  declared = {n.name for n in graph.graph.node if n.op_type == 'Cast' and n.name}
  watched = {}
  if side == 'whole' or cut == 427:
    offset = 0 if side == 'whole' else cut
    for index in TRACE_427:
      local = index - offset
      if 0 <= local < len(graph.graph.node):
        node = graph.graph.node[local]
        for name in sorted(set(filter(None, (node.name, *node.input, *node.output)))):
          watched.setdefault(name, []).append(index)
  del graph
  gc.collect()
  profile = profile_rows(events, declared, watched)
  profile['named_declared_cast_count'] = len(declared)
  path.unlink()
  save_arrays(stage / f'refine-base-{cut}-{side}.npz', expected)
  return {'state': 'measured', 'control_exact': exact(control), 'control': control,
          'anchor_exact': anchor_exact, 'profile': profile, 'production_activation_allowed': False}


def select_port(graph, index, cut):
  """Select a single bounded internal tensor by original topological index."""
  from onnx import TensorProto
  local = index - cut
  if not 0 <= local < len(graph.node):
    return None
  node = graph.node[local]
  declarations = {v.name: v for v in graph.value_info}
  public = {v.name for v in graph.output}
  for name in node.output:
    if name not in declarations or name in public:
      continue
    try:
      p = fixed_port(declarations[name])
    except ValueError:
      continue
    if p['elem_type'] not in (TensorProto.FLOAT16, TensorProto.FLOAT):
      continue
    nbytes = math.prod(p['shape']) * (2 if p['elem_type'] == TensorProto.FLOAT16 else 4)
    if 0 < nbytes <= MAX_PROBE_BYTES:
      return {'index': index, 'op': node.op_type, 'port': p, 'bytes': nbytes,
              'promotion_candidate': not node.domain and node.op_type in PROMOTABLE
              and len(node.output) == 1 and p['elem_type'] == TensorProto.FLOAT16}
  return None


def internal_probe_value(port, value):
  """Describe a scratch-only internal output; never relax input/public output checks."""
  import numpy as np
  dtype = ort_dtype(port.type)
  valid = (value.dtype == dtype and list(value.shape) == list(port.shape)
           and 0 < value.nbytes <= MAX_PROBE_BYTES)
  detail = {'name': port.name, 'expected_dtype': str(dtype), 'actual_dtype': str(value.dtype),
            'expected_shape': list(port.shape), 'actual_shape': list(value.shape),
            'elements': int(value.size), 'contract_valid': bool(valid)}
  if not valid:
    return None, detail
  detail.update(nan_count=int(np.count_nonzero(np.isnan(value))),
                positive_inf_count=int(np.count_nonzero(np.isposinf(value))),
                negative_inf_count=int(np.count_nonzero(np.isneginf(value))))
  return value.copy(), detail


def call_internal_probe(session, available, name):
  """All original outputs and inputs retain the existing strict finite contract."""
  feeds = {p.name: normalize(p, available[p.name]) for p in session.get_inputs()}
  original, selected, detail = {}, None, None
  for port, value in zip(session.get_outputs(), session.run(None, feeds), strict=True):
    if port.name == name:
      if detail is not None:
        raise ValueError('Duplicate internal probe output')
      selected, detail = internal_probe_value(port, value)
    else:
      original[port.name] = normalize(port, value)
  if detail is None:
    raise ValueError('Missing internal probe output')
  return original, selected, detail


def compare_internal_probe(cut, index, name, values, details):
  """Keep exceptional internal evidence distinct from valid finite parity."""
  import numpy as np
  base = {'probe_contracts': details, 'metric': None}
  if not all(d.get('contract_valid') is True for d in details.values()):
    return {**base, 'state': 'unsupported_probe_contract', 'reason': 'internal_shape_dtype_or_size'}
  a, b = values['whole'], values['right']
  if np.isfinite(a).all() and np.isfinite(b).all():
    return {**base, 'state': 'measured', 'metric': metrics({name: a}, {name: b})[name]}
  if ((cut, index, name) == (427, 528, 'masked_fill')
      and all(d['nan_count'] == d['positive_inf_count'] == 0 for d in details.values())):
    ma, mb = np.isneginf(a), np.isneginf(b)
    finite = np.isfinite(a) & np.isfinite(b)
    return {**base, 'state': 'masked_probe_observed',
            'reason': 'negative_infinity_observed_in_internal_probe_only',
            'mask_positions_equal': bool(np.array_equal(ma, mb)),
            'mask_position_mismatches': int(np.count_nonzero(ma != mb)),
            'joint_finite_elements': int(np.count_nonzero(finite)),
            'finite_subset_metric': metrics({name: a[finite]}, {name: b[finite]})[name] if finite.any() else None,
            'mask_semantics_verified': False}
  return {**base, 'state': 'unsupported_probe_nonfinite', 'reason': 'unexpected_internal_nonfinite'}


def single_probe(stage, cut, index):
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  if index not in (PROBE_INDICES.get(cut, ()) if cut != 427 else (427, 428, 429) + TRACE_427):
    raise ValueError('Unreviewed single probe index')
  if cut != CUT and (not cut_supported(stage, cut) or read_report(stage / f'split_refine_anchor_{cut}.json').get('state') != 'measured'):
    return {'state': 'unsupported', 'cut': cut, 'index': index}
  results, values, details = {}, {}, {}
  right_feeds, anchor_exact = anchor_feeds(stage, cut)
  selected = None
  for side in ('whole', 'right'):
    source = whole_path(stage) if side == 'whole' else right_path(stage, cut, side)
    model = onnx.load(str(source), load_external_data=False)
    row = select_port(model.graph, index, 0 if side == 'whole' else cut)
    if row is None or (selected is not None and row != selected):
      return {'state': 'unsupported_probe', 'cut': cut, 'index': index}
    selected = row
    name = row['port']['name']
    model.graph.output.append(next(v for v in model.graph.value_info if v.name == name))
    target = stage / f'refine-single-{cut}-{index}-{side}.onnx'
    proof = save_model(model, target)
    del model
    gc.collect()
    onnx.checker.check_model(str(target), full_check=False)
    session = cpu_session(checked_artifact(target, proof))
    observed, values[side], details[side] = call_internal_probe(
      session, load_arrays(stage / 'diag-input-0.npz') if side == 'whole' else right_feeds, name)
    expected = load_arrays(stage / f'refine-base-{CUT if side == "whole" else cut}-{side}.npz')
    actual = public_values(public_ports(stage), observed) if side == 'whole' else observed
    results[side] = metrics(expected, actual)
    if side == 'whole':
      anchor_exact = anchor_exact and exact(metrics(load_arrays(stage / 'ref-0.npz'), expected))
    del session, observed, actual, expected
    gc.collect()
    target.unlink()
  comparison = compare_internal_probe(cut, index, name, values, details)
  trusted = anchor_exact and all(exact(row) for row in results.values())
  return {'cut': cut, **selected, **comparison,
          'controls_exact': trusted, 'controls': results, 'anchor_exact': anchor_exact,
          'eligible_promotion': (trusted and selected['promotion_candidate'] and comparison['state'] == 'measured'
                                 and not comparison['metric']['passed']),
          'root_cause_confirmed': False, 'gpu_build_authorized': False, 'production_activation_allowed': False}


def choose_promotion(rows, cut):
  return next((r for r in sorted(rows, key=lambda r: r.get('index', -1))
               if r.get('cut') == cut and r.get('state') == 'measured'
               and r.get('controls_exact') is True and r.get('eligible_promotion') is True), None)


def promotion_prepare(stage, cut):
  import onnx
  # The new cut-427 experiment is intentionally limited to the observed Add.
  indices = (437,) if cut == 427 else PROBE_INDICES[cut]
  rows = [read_report(stage / f'split_refine_probe_{cut}_{index}.json') for index in indices]
  candidate = choose_promotion(rows, cut)
  if not candidate:
    return {'state': 'not_tested', 'cut': cut, 'reason': 'no_exact_controlled_failing_supported_probe'}
  model = onnx.load(str(right_path(stage, cut, 'right')), load_external_data=False)
  try:
    result = promote_node(model, candidate['index'] - cut, candidate)
  except ValueError as error:
    return {'state': 'unsupported', 'cut': cut, 'reason': str(error)}
  path = stage / f'refine-promote-{cut}.onnx'
  proof = save_model(model, path)
  del model
  gc.collect()
  onnx.checker.check_model(str(path), full_check=False)
  return {**proof, **result, 'state': 'prepared', 'cut': cut, 'gpu_build_authorized': False}


def promotion_compare(stage, spec, frames, progress, cut):
  proof = read_report(stage / f'split_refine_promote_{cut}.json')
  if proof.get('state') != 'prepared':
    return {'state': 'not_tested', 'cut': cut, 'gpu_build_authorized': False}
  path = checked_artifact(stage / f'refine-promote-{cut}.onnx', proof)
  return replay_cut(stage, spec, frames, progress, cut, replacement=path)


def report(status):
  native = status.get('split_diag_native', {})
  survey = (status.get('split_contract') or {}).get('alternative_cut_survey', [])
  base = next((row for row in survey if row.get('cut_after_nodes') == CUT), {})
  cuts = [{'cut': CUT, 'state': 'measured' if native else 'unverified',
           'weight_bytes': [base.get('left_weight_serialized_bytes'), base.get('right_weight_serialized_bytes')],
           'same_input_outside': (native.get('split_vs_raw') or {}).get('outside_tolerance'),
           'recurrent_outside': (native.get('independent_recurrence_vs_raw') or {}).get('outside_tolerance'),
           'build_memory_measured': False}]
  for cut in CUTS:
    result = status.get(f'split_refine_replay_{cut}', {})
    sides = [status.get(f'split_refine_cut_{cut}_{side}', {}) for side in ('left', 'right')]
    cuts.append({'cut': cut, 'state': result.get('state'),
                 'weight_bytes': [r.get('weight_serialized_bytes') for r in sides],
                 'boundary_bytes': sides[0].get('boundary_bytes'),
                 'same_input_outside': (result.get('same_input') or {}).get('outside_tolerance'),
                 'recurrent_outside': (result.get('recurrent') or {}).get('outside_tolerance'),
                 'build_memory_measured': False})
  probes = []
  promotions = []
  for cut, indices in PROBE_INDICES.items():
    for index in indices:
      row = status.get(f'split_refine_probe_{cut}_{index}', {})
      probes.append({k: row.get(k) for k in ('cut', 'index', 'state', 'op', 'metric', 'controls_exact', 'eligible_promotion')})
    result = status.get(f'split_refine_promote_replay_{cut}', {})
    promotions.append({'cut': cut, 'state': result.get('state'),
                       'same_input_outside': (result.get('same_input') or {}).get('outside_tolerance'),
                       'recurrent_outside': (result.get('recurrent') or {}).get('outside_tolerance')})
  profiles = {role: {'control_exact': row.get('control_exact'), 'cast_count': (row.get('profile') or {}).get('cast_count')}
              for role, row in status.items() if role.startswith('split_refine_baseline_') and isinstance(row, dict)}
  return {'cuts': cuts, 'single_probes': probes, 'promotion_experiments': promotions, 'profiles': profiles,
          'root_cause_confirmed': False, 'gpu_build_authorized': False, 'production_activation_allowed': False}
