"""Offline cut-340 precision attribution. Never authorizes an engine or vehicle use."""
import gc

from openpilot.tools.jetson.carrot_external_split import (
  IMAGE_PORTS, PATCHED_SHA, SIDES, SplitReplay, checked_half, fixed_port, partition_contract,
)
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array, digest, load_arrays, save_arrays, ort_dtype, POLICY


def metrics(expected, observed):
  if set(expected) != set(observed):
    raise ValueError('Diagnostic tensor sets differ')
  return {name: {k: value for k, value in compare_array(expected[name], observed[name], name).items()
                 if k in ('max_abs_error', 'outside_tolerance', 'elements', 'passed')}
          for name in sorted(expected)}


def summary(rows):
  first = next((i for i, row in enumerate(rows) if any(not v['passed'] for v in row.values())), None)
  return {'frames': rows, 'first_outside_frame_zero_based': first,
          'outside_tolerance': sum(v['outside_tolerance'] for row in rows for v in row.values()),
          'match': first is None}


def normalize(port, value):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import image_adapter
  dtype = ort_dtype(port.type)
  if value.dtype != dtype and port.name in IMAGE_PORTS:
    value = image_adapter(value, dtype)
  if value.dtype != dtype or list(value.shape) != list(port.shape) or not np.isfinite(value).all():
    raise ValueError('Diagnostic tensor contract mismatch: ' + port.name)
  return value


def call(session, available):
  feeds = {p.name: normalize(p, available[p.name]) for p in session.get_inputs()}
  return {p.name: normalize(p, value) for p, value in
          zip(session.get_outputs(), session.run(None, feeds), strict=True)}


def public_ports(stage):
  from types import SimpleNamespace
  public = read_report(stage / 'ports.json')
  return {key: [SimpleNamespace(**p) for p in public[key]] for key in ('inputs', 'outputs')}


def public_values(ports, values):
  return {p.name: normalize(p, values[p.name]).copy() for p in ports['outputs']}


class PublicWhole:
  """Present the raw public contract while allowing only exact image byte adaptation."""
  def __init__(self, session, ports):
    self.session, self.ports = session, ports
    for key, actual in (('inputs', session.get_inputs()), ('outputs', session.get_outputs())):
      original = {p.name: p for p in ports[key]}
      if set(original) != {p.name for p in actual}:
        raise ValueError('Patched full model public names differ')
      for p in actual:
        other = original[p.name]
        a, b = ort_dtype(p.type), ort_dtype(other.type)
        if list(p.shape) != list(other.shape) or (a != b and not
            (p.name in IMAGE_PORTS and {str(a), str(b)} == {'uint8', 'float16'})):
          raise ValueError('Patched full model public contract differs: ' + p.name)

  def get_inputs(self):
    return self.ports['inputs']

  def get_outputs(self):
    return self.ports['outputs']

  def run(self, names, feeds):
    values = public_values(self.ports, call(self.session, feeds))
    return [values[p.name] for p in self.get_outputs()]


def patched_full(stage, spec, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  path = stage / 'patched.onnx'
  if digest(path) != PATCHED_SHA:
    raise ValueError('Patched full diagnostic identity changed')
  ports = public_ports(stage)
  session = PublicWhole(cpu_session(path), ports)
  same, recurrent = [], []
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    values = dict(zip((p.name for p in ports['outputs']), session.run(None, feeds), strict=True))
    save_arrays(stage / f'diag-patched-{frame}.npz', values)
    same.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
  def observe(frame, values):
    recurrent.append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)
  run = replay(session, spec, frames, observe)
  if run['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Patched recurrent input sequence differs')
  return {'same_input_raw_vs_patched': summary(same), 'independent_recurrence_raw_vs_patched': summary(recurrent),
          'replay': run, 'policy': POLICY, 'production_activation_allowed': False}


def anchor_model(stage):
  """Expose only the six already declared internal outputs; no arithmetic changes."""
  import onnx
  contract = read_report(stage / 'split_contract.json')
  source, target = stage / 'split-inferred.onnx', stage / 'diag-anchor.onnx'
  if digest(source) != contract['inferred_sha256'] or target.exists():
    raise ValueError('Unverified anchor source or destination')
  model = onnx.load(str(source), load_external_data=False)
  if any(contract.get(k) != v for k, v in partition_contract(model.graph, contract['cut']).items()):
    raise ValueError('Anchor graph contract changed')
  values = {v.name: v for v in model.graph.value_info}
  for port in contract['boundary_ports']:
    name = port['name']
    if name not in values or fixed_port(values[name]) != port:
      raise ValueError('Anchor boundary declaration changed: ' + name)
    model.graph.output.append(values[name])
  onnx.save(model, str(target))
  del model, values
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {'sha256': digest(target), 'bytes': target.stat().st_size, 'boundary': contract['boundary'],
          'arithmetic_changed': False}


def anchor_replay(stage, frames, progress):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  path = stage / 'diag-anchor.onnx'
  proof = read_report(stage / 'split_diag_anchor_model.json')
  if path.stat().st_size != proof['bytes'] or digest(path) != proof['sha256']:
    raise ValueError('Anchor file identity changed')
  session = cpu_session(path)
  ports = public_ports(stage)
  boundary = read_report(stage / 'split_contract.json')['boundary']
  public = {p.name for p in ports['outputs']}
  if {p.name for p in session.get_outputs()} != public | set(boundary):
    raise ValueError('Anchor public and boundary ports differ')
  rows = []
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    values = call(session, feeds)
    normalized = public_values(ports, values)
    rows.append(metrics(load_arrays(stage / f'diag-patched-{frame}.npz'), normalized))
    save_arrays(stage / f'diag-anchor-{frame}.npz', {**normalized, **{n: values[n] for n in boundary}})
    progress(frame)
  return {'plain_vs_instrumented': summary(rows), 'production_activation_allowed': False}


def widen_half(stage, side):
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import widen_boundary
  path = checked_half(stage, side)
  target = stage / (side + '-diag-fp32.onnx')
  if target.exists():
    raise ValueError('Diagnostic FP32 output already exists')
  model = onnx.load(str(path), load_external_data=False)
  contract = read_report(stage / 'split_contract.json')
  if set(contract['boundary']) & (set(contract['public_left']) | set(contract['public_right'])):
    raise ValueError('Cannot widen a public model output')
  tensors = [{'name': p['name'], 'dtype': p['elem_type'], 'shape': p['shape']} for p in contract['boundary_ports']]
  proof = widen_boundary(model, tensors, side)
  onnx.save(model, str(target))
  del model
  gc.collect()
  onnx.checker.check_model(str(target), full_check=False)
  return {**proof, 'sha256': digest(target), 'bytes': target.stat().st_size,
          'transport_only': True, 'internal_arithmetic_promoted': False}


def half_path(stage, side, widened):
  if not widened:
    return checked_half(stage, side)
  path = stage / (side + '-diag-fp32.onnx')
  proof = read_report(stage / ('split_diag_widen_' + side + '.json'))
  if path.stat().st_size != proof['bytes'] or digest(path) != proof['sha256']:
    raise ValueError('FP32 diagnostic file identity changed')
  return path


def split_compare(stage, spec, frames, progress, *, widened=False):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.carrot_external_replay import replay
  contract = read_report(stage / 'split_contract.json')
  ports = public_ports(stage)
  left, right = [cpu_session(half_path(stage, side, widened)) for side in SIDES]
  # Validate both model interfaces, including exact matching internal dtypes.
  adapter = SplitReplay(left, right, read_report(stage / 'ports.json'), contract)
  rows = {k: [] for k in ('boundary', 'left_public', 'right_with_anchor_boundary', 'split_vs_patched',
                         'split_vs_raw', 'independent_recurrence_vs_raw')}
  for frame in range(frames):
    feeds = load_arrays(stage / f'diag-input-{frame}.npz')
    anchor = load_arrays(stage / f'diag-anchor-{frame}.npz')
    left_values = call(left, feeds)
    # FP32 transport changes port type but not original FP16 values.
    expected_boundary = {n: anchor[n].astype(np.float32) if widened else anchor[n] for n in contract['boundary']}
    actual_boundary = {n: left_values[n] for n in contract['boundary']}
    rows['boundary'].append(metrics(expected_boundary, actual_boundary))
    left_public = {p.name: normalize(p, left_values[p.name]) for p in ports['outputs']
                   if p.name in contract['public_left']}
    rows['left_public'].append(metrics({n: anchor[n] for n in left_public}, left_public))
    right_anchor = call(right, {**feeds, **expected_boundary})
    rows['right_with_anchor_boundary'].append(metrics({n: anchor[n] for n in contract['public_right']}, right_anchor))
    right_values = call(right, {**feeds, **left_values})
    values = public_values(ports, {**left_values, **right_values})
    rows['split_vs_patched'].append(metrics(load_arrays(stage / f'diag-patched-{frame}.npz'), values))
    rows['split_vs_raw'].append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
  def observe(frame, values):
    rows['independent_recurrence_vs_raw'].append(metrics(load_arrays(stage / f'ref-{frame}.npz'), values))
    progress(frame)
  run = replay(adapter, spec, frames, observe)
  if run['input_sequence_sha256'] != read_report(stage / 'cpu_reference.json')['input_sequence_sha256']:
    raise ValueError('Diagnostic recurrent input sequence differs')
  return {**{name: summary(items) for name, items in rows.items()}, 'replay': run, 'policy': POLICY,
          'transport': 'fp32_roundtrip' if widened else 'native_fp16',
          'anchor_public_match': read_report(stage / 'split_diag_anchor.json').get('plain_vs_instrumented', {}).get('match') is True,
          'production_activation_allowed': False, 'engine_build_attempted': False}


def attribution(patched, anchor, native, widened):
  # Report measured stages separately. Instrumentation itself can alter CPU kernel
  # selection; do not claim a causal boundary diagnosis when that control differs.
  anchor_match = anchor['plain_vs_instrumented']['match']
  return {'raw_to_patched_same_input_match': patched['same_input_raw_vs_patched']['match'],
          'raw_to_patched_recurrent_match': patched['independent_recurrence_raw_vs_patched']['match'],
          'anchor_instrumentation_match': anchor_match,
          'native_boundary_match': native['boundary']['match'] if anchor_match else None,
          'native_right_with_anchor_match': native['right_with_anchor_boundary']['match'] if anchor_match else None,
          'native_recurrent_match': native['independent_recurrence_vs_raw']['match'],
          'fp32_transport_recurrent_match': widened['independent_recurrence_vs_raw']['match'],
          'internal_fp32_arithmetic_tested': False, 'alternative_cut_tested': False,
          'cause_confirmed': False, 'gpu_build_authorized': False, 'production_activation_allowed': False}
