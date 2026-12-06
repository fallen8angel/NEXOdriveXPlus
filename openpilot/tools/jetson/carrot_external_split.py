"""Private Light speed 2 cut-340 research only. No operational model selection."""
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest

CUT = 340
NODE_COUNT = 852
PATCHED_SHA = '9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96'
SIDES = ('left', 'right')
IMAGE_PORTS = {'new_img', 'state_img_q', 'next_state_img_q'}


def partition_contract(graph, cut):
  """Derive exact producer/consumer and output ownership; no guessed tensor names."""
  nodes = list(graph.node)
  if not 0 < cut < len(nodes) or graph.sparse_initializer or any(a.type in (5, 10) for n in nodes for a in n.attribute):
    raise ValueError('Unsupported split graph')
  weights = {t.name for t in graph.initializer}
  inputs = {v.name for v in graph.input}
  outputs = [v.name for v in graph.output]
  if (len(weights) != len(graph.initializer) or len(inputs) != len(graph.input)
      or len(outputs) != len(set(outputs)) or inputs & weights
      or any(t.data_location != 0 or t.external_data for t in graph.initializer)):
    raise ValueError('Unsupported graph IO or initializer storage')
  producer, used = {}, [set(), set()]
  for i, node in enumerate(nodes):
    for name in filter(None, node.input):
      if name not in inputs and name not in weights and name not in producer:
        raise ValueError('Unbound or non-topological split graph')
      used[int(i >= cut)].add(name)
    for name in filter(None, node.output):
      if name in producer or name in inputs or name in weights:
        raise ValueError('Duplicate split producer')
      producer[name] = i
  if not set(outputs) <= producer.keys():
    raise ValueError('Unsupported pass-through graph output')
  boundary = sorted(name for name in used[1] if name in producer and producer[name] < cut)
  public_left = [name for name in outputs if producer[name] < cut]
  public_right = [name for name in outputs if producer[name] >= cut]
  return {'cut': cut, 'nodes': len(nodes), 'boundary': boundary,
          'left_inputs': sorted(used[0] & inputs), 'right_inputs': sorted(used[1] & inputs) + boundary,
          'left_outputs': list(dict.fromkeys(public_left + boundary)), 'right_outputs': public_right,
          'public_left': public_left, 'public_right': public_right}


def fixed_port(value):
  tensor = value.type.tensor_type
  if not value.type.HasField('tensor_type') or not tensor.elem_type or not tensor.HasField('shape'):
    raise ValueError('Missing boundary tensor type: ' + value.name)
  shape = []
  for dim in tensor.shape.dim:
    if not dim.HasField('dim_value') or dim.dim_value <= 0:
      raise ValueError('Unresolved boundary dimension: ' + value.name)
    shape.append(dim.dim_value)
  return {'name': value.name, 'elem_type': tensor.elem_type, 'shape': shape}


def extract_graph(model, contract, side):
  """In-place prune; every kept node, weight, opset and local function is unchanged."""
  if side not in SIDES:
    raise ValueError('Unknown split side')
  graph = model.graph
  declarations = {}
  for value in (*graph.input, *graph.value_info, *graph.output):
    if value.name in declarations and declarations[value.name].type != value.type:
      raise ValueError('Conflicting tensor declaration: ' + value.name)
    declarations[value.name] = value
  ins, outs = contract[side + '_inputs'], contract[side + '_outputs']
  import onnx
  ports = {}
  for label, names in (('inputs', ins), ('outputs', outs)):
    ports[label] = []
    for name in names:
      if name not in declarations:
        raise ValueError('Missing inferred tensor declaration: ' + name)
      ports[label].append(fixed_port(declarations[name]))
  # Copy only small IO declarations, not the 731 MiB of initializers.
  copied = {}
  for name in set(ins + outs):
    item = onnx.ValueInfoProto()
    item.CopyFrom(declarations[name])
    copied[name] = item
  cut = contract['cut']
  if side == 'left':
    del graph.node[cut:]
  else:
    del graph.node[:cut]
  used = {v for node in graph.node for v in node.input if v}
  produced = {v for node in graph.node for v in node.output if v}
  weights = {v.name for v in graph.initializer}
  if used - produced - weights - set(ins) or not set(outs) <= produced:
    raise ValueError('Unbound split graph')
  for i in range(len(graph.initializer) - 1, -1, -1):
    if graph.initializer[i].name not in used:
      del graph.initializer[i]
  del graph.input[:]
  graph.input.extend(copied[n] for n in ins)
  del graph.output[:]
  graph.output.extend(copied[n] for n in outs)
  for i in range(len(graph.value_info) - 1, -1, -1):
    name = graph.value_info[i].name
    if name not in used | produced or name in copied:
      del graph.value_info[i]
  return ports


def prepare_contract(stage, spec):
  import onnx
  import gc
  source, inferred = stage / 'patched.onnx', stage / 'split-inferred.onnx'
  if digest(source) != PATCHED_SHA or inferred.exists():
    raise ValueError('Unreviewed Light speed 2 patched model')
  # Shape inference is isolated in this child. Unknown types fail closed.
  onnx.shape_inference.infer_shapes_path(str(source), str(inferred), check_type=True, strict_mode=True)
  model = onnx.load(str(inferred), load_external_data=False)
  graph = model.graph
  result = partition_contract(graph, CUT)
  if (result['nodes'] != NODE_COUNT or len(result['boundary']) != 6 or len(result['public_left']) != 2
      or len(set(result['right_inputs']) - set(result['boundary'])) != 1):
    raise ValueError('Light speed 2 cut-340 survey identity changed')
  if ({v.name: fixed_port(v)['shape'] for v in graph.input} != spec['input_shapes']
      or {v.name: fixed_port(v)['shape'] for v in graph.output} != spec['output_shapes']):
    raise ValueError('Original model shapes changed')
  values = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
  result['boundary_ports'] = [fixed_port(values[n]) for n in result['boundary']]
  # Other cuts are structural candidates only, not numerical alternatives.
  from openpilot.tools.jetson.carrot_external_partition_survey import survey_graph
  survey = survey_graph(graph)
  result['alternative_cut_survey'] = survey.get('candidate_cuts', [])
  result['alternative_cut_parity_verified'] = False
  result['inferred_sha256'] = digest(inferred)
  result['production_activation_allowed'] = False
  del model, graph, values
  gc.collect()
  return result


def extract_side(stage, side):
  import onnx
  import gc
  contract = read_report(stage / 'split_contract.json')
  source = stage / 'split-inferred.onnx'
  destination = stage / (side + '.onnx')
  if digest(source) != contract['inferred_sha256'] or destination.exists():
    raise ValueError('Split source or destination changed')
  model = onnx.load(str(source), load_external_data=False)
  actual = partition_contract(model.graph, CUT)
  if any(contract.get(k) != v for k, v in actual.items()):
    raise ValueError('Inferred cut contract changed')
  ports = extract_graph(model, contract, side)
  onnx.save(model, str(destination))
  del model
  gc.collect()
  onnx.checker.check_model(str(destination), full_check=False)
  return {'ports': ports, 'sha256': digest(destination), 'bytes': destination.stat().st_size,
          'structural_check_passed': True, 'production_activation_allowed': False}


def session_ports(session):
  return {k: [{'name': p.name, 'type': p.type, 'shape': list(p.shape)} for p in items]
          for k, items in (('inputs', session.get_inputs()), ('outputs', session.get_outputs()))}


class SplitReplay:
  """Independent recurrent replay via the original public interface, strict internal edges."""
  def __init__(self, left, right, public, contract):
    from types import SimpleNamespace
    from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
    self.left, self.right = left, right
    self.inputs, self.outputs = [[SimpleNamespace(**p) for p in public[k]] for k in ('inputs', 'outputs')]
    self.contract = contract
    def port_map(items):
      result = {p.name: p for p in items}
      if len(result) != len(items):
        raise ValueError('Duplicate split session port')
      return result
    original_inputs, original_outputs = port_map(self.inputs), port_map(self.outputs)
    li, lo = port_map(left.get_inputs()), port_map(left.get_outputs())
    ri, ro = port_map(right.get_inputs()), port_map(right.get_outputs())
    for side, actual in (('left_inputs', li), ('left_outputs', lo), ('right_inputs', ri), ('right_outputs', ro)):
      if set(actual) != set(contract[side]):
        raise ValueError('Split port names changed: ' + side)
    def match(a, b, image=False):
      if list(a.shape) != list(b.shape):
        raise ValueError('Split port shape mismatch: ' + a.name)
      ad, bd = ort_dtype(a.type), ort_dtype(b.type)
      if ad != bd and not (image and a.name in IMAGE_PORTS and {str(ad), str(bd)} == {'uint8', 'float16'}):
        raise ValueError('Split port dtype mismatch: ' + a.name)
    for name in contract['boundary']:
      match(lo[name], ri[name])
    for ports in (li, ri):
      for name, port in ports.items():
        if name not in contract['boundary']:
          match(original_inputs[name], port, image=True)
    for name, port in original_outputs.items():
      if name in contract['public_left']:
        match(port, lo[name], image=True)
      else:
        match(port, ro[name], image=True)
    if set(original_outputs) != set(contract['public_left']) | set(contract['public_right']):
      raise ValueError('Missing public split outputs')

  def get_inputs(self):
    return self.inputs

  def get_outputs(self):
    return self.outputs

  def run(self, names, feeds):
    from openpilot.tools.jetson.nexo_n16_cpu_precision import image_adapter
    from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
    import numpy as np
    def checked(port, value, public=False):
      dtype = ort_dtype(port.type)
      if value.dtype != dtype and public and port.name in IMAGE_PORTS:
        value = image_adapter(value, dtype)
      if list(value.shape) != list(port.shape) or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError('Invalid split tensor: ' + port.name)
      return value
    def call(session, available, boundary):
      args = {p.name: checked(p, available[p.name], p.name not in boundary) for p in session.get_inputs()}
      return {p.name: checked(p, v) for p, v in zip(session.get_outputs(), session.run(None, args), strict=True)}
    left = call(self.left, feeds, ())
    right = call(self.right, {**feeds, **left}, self.contract['boundary'])
    if set(left) & set(right):
      raise ValueError('Duplicate split outputs')
    actual = {**left, **right}
    return [checked(p, actual[p.name], True).copy() for p in self.outputs]


def checked_half(stage, side, suffix='onnx'):
  path = stage / (side + '.' + suffix)
  receipt = read_report(stage / (('split_extract_' if suffix == 'onnx' else 'split_build_') + side + '.json'))
  if path.is_symlink() or path.stat().st_size != receipt['bytes'] or digest(path) != receipt['sha256']:
    raise ValueError('Private split artifact identity changed')
  return path


def compare_replay(session, spec, stage, frames, progress):
  from openpilot.tools.jetson.carrot_external_replay import replay
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_arrays, compare_array, POLICY
  maxima, failures = {}, 0
  def compare(frame, observed):
    nonlocal failures
    reference = load_arrays(stage / f'ref-{frame}.npz')
    if observed.keys() != reference.keys():
      raise ValueError('Split output set differs')
    for name, value in observed.items():
      metric = compare_array(reference[name], value, name)
      failures += metric['outside_tolerance']
      maxima[name] = max(maxima.get(name, 0.), metric['max_abs_error'])
    for name, (start, end) in spec['output_slices'].items():
      metric = compare_array(reference['outputs'][:, start:end], observed['outputs'][:, start:end], 'outputs:' + name)
      failures += metric['outside_tolerance']
      maxima['outputs:' + name] = max(maxima.get('outputs:' + name, 0.), metric['max_abs_error'])
    progress(frame)
  result = replay(session, spec, frames, compare)
  if result['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Split input sequence differs from independent reference')
  result.update(outside_tolerance=failures, maximum_error=maxima, policy=POLICY,
                three_frame_match=frames == 3 and failures == 0, production_activation_allowed=False)
  return result


def cpu_replay(stage, spec, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  sessions = [cpu_session(checked_half(stage, side)) for side in SIDES]
  save_json(stage / 'split-ports.json', {side: session_ports(session) for side, session in zip(SIDES, sessions, strict=True)})
  adapter = SplitReplay(*sessions, read_report(stage / 'ports.json'), read_report(stage / 'split_contract.json'))
  return compare_replay(adapter, spec, stage, frames, progress)


def build_half(release, stage, side):
  from openpilot.tools.jetson.nexo_n16_trt_trial import _vendor, MEMORY_FLOOR, mem_available
  from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder
  from openpilot.tools.jetson.carrot_external_trial import enable_phase_observation, builder_memory_snapshot
  path = checked_half(stage, side)
  plan = stage / (side + '.plan')
  if plan.exists() or read_report(stage / 'split_cpu.json').get('three_frame_match') is not True:
    raise ValueError('Independent split CPU parity required before engine building')
  # Each child owns exactly one prepatched model and builder; no shared timing cache.
  vendor = _vendor(release, prepatched=path, source_model=path)
  enable_phase_observation(vendor, stage)
  def verified():
    if mem_available() < MEMORY_FLOOR:
      raise RuntimeError('Split build below 2 GiB memory reserve')
    save_json(stage / ('split-profile-' + side + '.json'), builder_memory_snapshot())
  with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True, on_verified=verified):
    vendor.build_engine(path, plan, fp16=True, optimization_level=0, workspace=256 << 20)
  return {'bytes': plan.stat().st_size, 'sha256': digest(plan), 'side': side,
          'production_activation_allowed': False}


def gpu_replay(stage, spec, frames, progress):
  from contextlib import ExitStack
  from jetlink.server.backends.trt.engine import TrtEngine
  from openpilot.tools.jetson.carrot_external_trial import ReplayEngine
  ports = read_report(stage / 'split-ports.json')
  with ExitStack() as stack:
    adapters = []
    for side in SIDES:
      engine = TrtEngine(str(checked_half(stage, side, 'plan')))
      stack.callback(engine.close)
      adapters.append(ReplayEngine(engine, ports[side]))
    session = SplitReplay(*adapters, read_report(stage / 'ports.json'), read_report(stage / 'split_contract.json'))
    return compare_replay(session, spec, stage, frames, progress)


LINK_MAX_AGE_S = 5


class LinkGuardError(RuntimeError):
  """Bounded diagnostic evidence; does not alter the fail-closed decision."""
  def __init__(self, message, detail):
    super().__init__(message)
    self.detail = detail


def link_freshness(now, ncm, display):
  import math

  def valid_time(value):
    return type(value) in (int, float) and math.isfinite(value)

  def sample(row):
    stamp = row.get('updated')
    age = now - stamp if valid_time(stamp) and valid_time(now) else None
    if age is None or not valid_time(age):
      reason, age = 'timestamp_unavailable', None
    elif age < 0:
      reason = 'future_timestamp'
    elif age >= LINK_MAX_AGE_S:
      reason = 'stale'
    else:
      reason = 'fresh'
    return {'updated_mono': stamp if valid_time(stamp) else None, 'age_s': age, 'reason': reason}

  return {'sampled_mono': now if valid_time(now) else None, 'max_age_s': LINK_MAX_AGE_S,
          'ncm': sample(ncm), 'hud': sample(display)}


def link_snapshot(now, ncm, display):
  """Fail closed on stale link evidence; no changes to the network or display."""
  detail = link_freshness(now, ncm, display)
  invalid = [key for key in ('ncm', 'hud') if detail[key]['reason'] != 'fresh']
  if invalid:
    raise LinkGuardError('Split research link evidence stale: ' + ', '.join(
      key + '=' + detail[key]['reason'] for key in invalid), detail)
  if (ncm.get('state') != 'ready' or ncm.get('carrier') != '1' or display.get('state') != 'connected'
      or display.get('transport') != 'ncm-tcp' or display.get('inference_enabled') is not False):
    raise LinkGuardError('Split research requires healthy display-only NCM',
                         {**detail, 'reason': 'unhealthy_link_state',
                          'ncm_ready': ncm.get('state') == 'ready', 'carrier_up': ncm.get('carrier') == '1',
                          'hud_connected': display.get('state') == 'connected',
                          'hud_ncm_tcp': display.get('transport') == 'ncm-tcp',
                          'inference_off': display.get('inference_enabled') is False})
  result = {k: ncm.get(k) for k in ('interface_index', 'carrier_loss_observations', 'interface_changes', 'ready_recoveries')}
  result.update({k: display.get(k) for k in ('connection_anomalies', 'transport_recoveries', 'hud_clock_reject_count')})
  totals = (ncm.get('data_counters') or {}).get('totals') or {}
  result.update({k: totals.get(k) for k in ('rx_errors', 'rx_dropped')})
  result['connection_id'] = (display.get('hud_link') or {}).get('connection_id')
  missing = [k for k, v in result.items() if k != 'connection_id' and (type(v) is not int or v < 0)]
  if not isinstance(result['connection_id'], str) or not result['connection_id']:
    missing.append('connection_id')
  if missing:
    raise LinkGuardError('Split research link counters unavailable',
                         {**detail, 'reason': 'counter_unavailable', 'missing_counters': missing})
  return result


def check_link(previous=None, *, observation=None):
  import time
  # Both files may be atomically replaced while reading. Sample the comparison
  # clock AFTER the reads so a genuinely new stamp cannot look like the future.
  # No grace period, retry, or freshness relaxation.
  try:
    ncm = read_report(Path('/run/nexo-ncm-status.json'))
    display = read_report(Path('/dev/shm/nexo-jetson/ncm-display.json'))
  except OSError as error:
    raise LinkGuardError('Split research link evidence unreadable',
                         {'reason': 'read_error', 'error_type': type(error).__name__}) from error
  now = time.monotonic()
  current = link_snapshot(now, ncm, display)
  if observation is not None:
    counters = ncm.get('data_counters') or {}
    observation.update(sampled_mono=now, counter_sample_mono=counters.get('sample_mono'),
                       counter_state=counters.get('state'), worker_pid=ncm.get('worker_pid'),
                       totals={k: (counters.get('totals') or {}).get(k) for k in ('rx_errors', 'rx_dropped', 'tx_errors', 'tx_dropped', 'rx_packets', 'tx_packets')})
  if previous is not None and current != previous:
    raise LinkGuardError('Split research observed a new NCM or display session interruption',
                         {**link_freshness(now, ncm, display), 'reason': 'session_or_counter_changed',
                          'changed_fields': sorted(k for k in current if current[k] != previous.get(k)),
                          'counter_changes': {k: {'before': previous.get(k), 'after': current[k]}
                                              for k in ('rx_errors', 'rx_dropped') if current[k] != previous.get(k)}})
  return current


def stable_link_preflight(check, evidence, report, *, clock=None, sleep=None):
  """Require 30 observed seconds of fresh, unchanged counters before starting a model worker."""
  import math
  import time
  clock, sleep = clock or time.monotonic, sleep or time.sleep
  window = {'state': 'checking', 'required_s': 30, 'distinct_samples': 0, 'samples': [],
            'vehicle_control_enabled': False}
  report['split_link_preflight'] = window
  first = last = baseline = pid = None
  deadline = clock() + 40

  def fail(reason):
    window.update(state='blocked', reason=reason)
    report.setdefault('stop_reason', 'display_link_guard')
    raise RuntimeError('Split research stable link preflight: ' + reason)

  try:
    while clock() < deadline:
      if check() is not True:
        fail('offroad_unverified')
      row = dict(evidence)
      stamp, now = row.get('counter_sample_mono'), row.get('sampled_mono')
      if any(type(v) not in (int, float) or not math.isfinite(v) for v in (stamp, now)) or not 0 <= now - stamp < LINK_MAX_AGE_S:
        fail('counter_sample_unavailable_or_stale')
      if row.get('counter_state') != 'no_new_rx_errors':
        fail('counter_interval_not_clean')
      totals = row.get('totals') or {}
      errors = {k: totals.get(k) for k in ('rx_errors', 'rx_dropped', 'tx_errors', 'tx_dropped')}
      if any(type(v) is not int or v < 0 for v in errors.values()) or type(row.get('worker_pid')) is not int or row['worker_pid'] <= 0:
        fail('counter_or_worker_unverified')
      if first is None:
        first, baseline, pid = stamp, errors, row['worker_pid']
      if row['worker_pid'] != pid or errors != baseline:
        fail('counter_or_worker_changed')
      if last is None or stamp != last:
        if last is not None and not 0 < stamp - last < LINK_MAX_AGE_S:
          fail('counter_sample_gap')
        last = stamp
        window['distinct_samples'] += 1
        window['samples'].append({'counter_sample_mono': stamp, 'totals': totals})
        window['observed_s'] = stamp - first
        if stamp - first >= 30 and window['distinct_samples'] >= 10:
          window['state'] = 'passed'
          return
      sleep(1)
    fail('observation_deadline')
  except Exception:
    if window['state'] == 'checking':
      window.update(state='blocked', reason='guard_interrupted')
    raise


def boot_evidence():
  """Read existing worker timing; no USB reset or changes to boot policy."""
  ncm = read_report(Path('/run/nexo-ncm-status.json'))
  data = ncm.get('data_counters') or {}
  usb = data.get('usb_parameters') or {}
  speed = usb.get('speed')
  return {'negotiated_usb_speed_mbps': speed,
          'usb_speed_class': 'high_speed_480' if speed == '480' else 'super_speed' if speed in ('5000', '10000', '20000') else 'unknown_or_other',
          'usb_device_path': data.get('device'), 'usb_power_control': usb.get('power/control'),
          'usb_runtime_status': usb.get('power/runtime_status'),
          'usb_speed_root_cause_confirmed': False,
          'first_ready_delay_s': ncm.get('first_ready_delay_s'),
          'boot_wait_observed_s': ncm.get('boot_wait_observed_s'),
          'carrier_loss_observations_at_sample': ncm.get('carrier_loss_observations'),
          'scope': 'worker_observed_boot_wait_not_root_cause'}
