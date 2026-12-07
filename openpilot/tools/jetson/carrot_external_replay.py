"""Deterministic offline stateful replay for the reviewed Carrot model contracts."""
import hashlib
import time
import zlib

import numpy as np

from openpilot.tools.jetson.nexo_n16_cpu_precision import FRAMES, image_adapter
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
from openpilot.tools.jetson.onnx_contract import validate_outputs


def replay(session, spec, frames, observe=None, *, observe_inputs=None):
  if type(frames) is not int or not 1 <= frames <= FRAMES:
    raise ValueError('Expected 1 to 140 synthetic frames')
  inputs, outputs = session.get_inputs(), session.get_outputs()
  for ports, shapes in ((inputs, spec['input_shapes']), (outputs, spec['output_shapes'])):
    if len(ports) != len(shapes) or {p.name: list(p.shape) for p in ports} != shapes:
      raise ValueError('ONNX interface differs from reviewed model contract')
  input_types = {p.name: ort_dtype(p.type) for p in inputs}
  output_types = {p.name: ort_dtype(p.type) for p in outputs}
  states = {p.name: np.zeros(p.shape, input_types[p.name]) for p in inputs if p.name.startswith('state_')}
  evidence = {p.name: hashlib.sha256() for p in inputs if p.name not in states}
  if set(output_types) != {'outputs'} | {'next_' + k for k in states}:
    raise ValueError('Incomplete recurrent output mapping')
  elapsed, pipeline, with_observer = [], [], []
  output_digest = hashlib.sha256()
  for frame in range(frames):
    started = time.perf_counter()
    feeds = dict(states)
    for name in evidence:
      # Independent streams keep shared camera inputs identical for Nav and non-Nav candidates.
      rng = np.random.default_rng([20261204, frame, zlib.crc32(name.encode())])
      shape, dtype = spec['input_shapes'][name], input_types[name]
      if name in ('new_img', 'nav_map'):
        value = rng.integers(0, 256, shape, dtype=np.uint8)
      elif name in ('desire', 'traffic_convention'):
        value = np.zeros(shape)
        value.flat[(frame // 7) % value.size] = 1
      elif name in ('navigation', 'action_t'):
        value = rng.uniform(-0.125, 0.125, shape)
      else:
        raise ValueError('Unreviewed synthetic input: ' + name)
      feeds[name] = value.astype(dtype, copy=False)
      evidence[name].update(feeds[name].tobytes())
    if observe_inputs is not None:
      observe_inputs(frame, feeds)
    begin = time.perf_counter()
    values = dict(zip(output_types, session.run(None, feeds), strict=True))
    elapsed.append(1000 * (time.perf_counter() - begin))
    validate_outputs(values, spec['output_shapes'], output_types)
    for name in states:
      value = values['next_' + name]
      if name == 'state_img_q' and value.dtype != input_types[name]:
        value = image_adapter(value, input_types[name])
      if value.shape != states[name].shape or value.dtype != input_types[name]:
        raise ValueError('Recurrent input contract mismatch: ' + name)
      states[name] = value
    output_digest.update(values['outputs'].tobytes())
    pipeline.append(1000 * (time.perf_counter() - started))
    if observe is not None:
      observe(frame, values)
    with_observer.append(1000 * (time.perf_counter() - started))

  def timing(samples):
    return {'mean': float(np.mean(samples)), 'p95': float(np.percentile(samples, 95)), 'p99': float(np.percentile(samples, 99)), 'max': max(samples)}

  return {'frames': frames, 'session_run_ms': timing(elapsed),
          'offline_frame_with_observer_ms': timing(with_observer),
          'synthetic_loop_ms': timing(pipeline), 'synthetic_frames_over_50ms': sum(v > 50 for v in pipeline),
          'synthetic_unpaced_20hz_budget_met': frames == FRAMES and all(v <= 50 for v in pipeline),
          'paced_20hz_verified': False, 'vehicle_20hz_verified': False,
          'input_sequence_sha256': {k: v.hexdigest() for k, v in evidence.items()},
          'packed_output_sequence_sha256': output_digest.hexdigest(), 'numerical_parity_verified': False}
