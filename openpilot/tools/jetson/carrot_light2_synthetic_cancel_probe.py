"""Standalone synthetic TensorRT 10.3 cancellation probe for an isolated Linux lab.

No vehicle model, engine file, cache file, service change or production integration.
Do not execute on a comma, vehicle Jetson, or a shared inference host.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
from threading import Lock
import time

from openpilot.tools.jetson.carrot_light2_cancel_study import (
  CancelStudy, CacheObservation, assess_cache_observation, EARLY_CANCEL,
  START_MIN, RUNTIME_FLOOR, MAX_CACHE_BYTES,
)

DEADLINE_S = 60
POLL_S = 0.05
WORKSPACE = 256 << 20
MAX_CALLBACKS = 32
VEHICLE_MARKERS = ('/opt/carrot-jetlink', '/run/carrot-data', '/dev/shm/nexo-jetson',
                   '/data/openpilot', '/data/params')


def read_available():
  with open('/proc/meminfo', encoding='ascii') as stream:
    for line in stream:
      parts = line.split()
      if len(parts) == 3 and parts[0] == 'MemAvailable:' and parts[2] == 'kB':
        value = int(parts[1]) * 1024
        if value > 0:
          return value
  raise RuntimeError('Missing valid MemAvailable')


def require_lab_host():
  if sys.platform != 'linux' or any(Path(p).exists() for p in VEHICLE_MARKERS):
    raise RuntimeError('Requires an independent Linux laboratory host, not a vehicle device')


def validate_steps(steps):
  if type(steps) is not int or not 0 <= steps <= MAX_CALLBACKS:
    raise ValueError('Use 0 for control or 1..32 for synthetic cancellation')


class ProbeMonitor:
  """Latched callback logic; no TensorRT operations inside callbacks."""

  def __init__(self, steps, sample, stop, clock=time.monotonic):
    validate_steps(steps)
    self.study = CancelStudy(sample())
    self.steps, self.sample, self.stop, self.clock = steps, sample, stop, clock
    self.lock = Lock()
    self.count = 0
    self.reason = None
    self.requested_at = None

  def step(self):
    with self.lock:
      self.count += 1
      try:
        available, guard_ok = self.sample(), not self.stop()
      except Exception:
        available, guard_ok = None, False
      safe = self.study.step_complete(available, guards_ok=guard_ok)
      if self.reason is None:
        if not safe:
          self.reason = self.study.snapshot()['reason']
        elif self.steps and self.count >= self.steps:
          self.reason = 'synthetic_step_limit'
        if self.reason is not None:
          self.requested_at = self.clock()
      return self.reason is None

  def snapshot(self):
    with self.lock:
      return {'callbacks': self.count, 'request_reason': self.reason,
              'requested_at': self.requested_at, 'memory': self.study.snapshot()}


def observation(cache):
  # The vendor allocates the serialized blob before its size can be checked.
  # The independent supervisor remains active throughout serialization.
  blob = cache.serialize()
  view = memoryview(blob)
  if not 0 < view.nbytes <= MAX_CACHE_BYTES:
    raise RuntimeError('Serialized cache outside research bounds')
  return CacheObservation(view.nbytes, hashlib.sha256(view).hexdigest()), blob


def classify_return(monitor, *, plan_present, returned_at, available, stopped):
  s = monitor.snapshot()
  m = s['memory']
  wanted = ((monitor.steps == 0 and s['request_reason'] is None and plan_present is True)
            or (monitor.steps > 0 and s['request_reason'] == 'synthetic_step_limit'
                and plan_present is False))
  eligible = (wanted and stopped is False and not m['hard_floor_seen'] and not m['guard_lost']
              and m['reason'] is None and type(available) is int and available > EARLY_CANCEL
              and s['callbacks'] > 0)
  request = s['requested_at']
  return {**s, 'plan_present': plan_present, 'expected_return_observed': bool(eligible),
          'cancel_return_s': None if request is None else max(0., returned_at - request),
          'production_activation_allowed': False, 'seed_reuse_authorized': False}


def run_probe(steps, stop):
  require_lab_host()
  validate_steps(steps)
  import numpy as np
  import tensorrt as trt
  if trt.__version__.split('.')[:3] != ['10', '3', '0']:
    raise RuntimeError('This experiment requires TensorRT 10.3.0')
  logic = ProbeMonitor(steps, read_available, stop)

  class Monitor(trt.IProgressMonitor):
    def __init__(self):
      trt.IProgressMonitor.__init__(self)

    def phase_start(self, phase_name, parent_phase, num_steps):
      pass

    def step_complete(self, phase_name, step):
      return logic.step()

    def phase_finish(self, phase_name):
      pass

  logger = trt.Logger(trt.Logger.ERROR)
  builder = trt.Builder(logger)
  network = builder.create_network(0)
  config = builder.create_builder_config()
  config.builder_optimization_level = 3
  config.set_flag(trt.BuilderFlag.FP16)
  config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE)
  if config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) != WORKSPACE:
    raise RuntimeError('Workspace limit was not accepted')
  monitor = Monitor()
  config.progress_monitor = monitor
  cache = config.create_timing_cache(b'')
  if cache is None or not config.set_timing_cache(cache, ignore_mismatch=False):
    raise RuntimeError('Empty timing cache attachment failed')
  before, initial_blob = observation(cache)
  del initial_blob
  x = network.add_input('synthetic', trt.float32, (1, 8, 32, 32))
  if x is None:
    raise RuntimeError('Synthetic input creation failed')
  weights = np.full((8, 8, 3, 3), 0.01, dtype=np.float32)
  bias = np.zeros(8, dtype=np.float32)
  for _ in range(4):
    conv = network.add_convolution_nd(x, 8, (3, 3), weights, bias)
    if conv is None:
      raise RuntimeError('Synthetic convolution creation failed')
    conv.padding_nd = (1, 1)
    relu = network.add_activation(conv.get_output(0), trt.ActivationType.RELU)
    if relu is None:
      raise RuntimeError('Synthetic activation creation failed')
    x = relu.get_output(0)
  network.mark_output(x)
  if stop() or read_available() < START_MIN:
    raise RuntimeError('Admission changed before synthetic build')
  started = time.monotonic()
  plan = builder.build_serialized_network(network, config)
  returned = time.monotonic()
  result = classify_return(logic, plan_present=plan is not None, returned_at=returned,
                           available=read_available(), stopped=stop())
  del plan
  result.update(trt_version=trt.__version__, build_s=returned - started,
                cache_observation=None, cache_serialized_only_in_memory=False)
  # Only after the synchronous call returns; never from a progress callback.
  if not result['expected_return_observed']:
    return result
  if stop() or read_available() <= EARLY_CANCEL:
    return result
  after, blob = observation(cache)
  if stop() or read_available() <= EARLY_CANCEL:
    return result
  roundtrip = config.create_timing_cache(blob)
  accepted = roundtrip is not None and bool(config.set_timing_cache(roundtrip, ignore_mismatch=False))
  if stop() or read_available() <= EARLY_CANCEL:
    return result
  result['cache_observation'] = {
    'before_bytes': before.size, 'before_sha256': before.sha256,
    'after_bytes': after.size, 'after_sha256': after.sha256,
    'strict_roundtrip_accepted': accepted,
    **assess_cache_observation(before, after, empty_bytes=before.size, strict_roundtrip_accepted=accepted),
  }
  result['cache_serialized_only_in_memory'] = True
  return result


def _worker(steps, stop, conn):
  try:
    conn.send({'result': run_probe(steps, stop.is_set)})
  except Exception as exc:
    conn.send({'error': f'{type(exc).__name__}: {exc}'[:500]})
  finally:
    conn.close()


def supervise(steps):
  require_lab_host()
  validate_steps(steps)
  minimum = read_available()
  if minimum < START_MIN:
    raise RuntimeError('Insufficient initial memory')
  ctx = mp.get_context('spawn')
  stop = ctx.Event()
  receiver, sender = ctx.Pipe(duplex=False)
  worker = ctx.Process(target=_worker, args=(steps, stop, sender))
  deadline = time.monotonic() + DEADLINE_S
  reason, message = None, None
  pipe_closed = False
  worker.start()
  sender.close()
  try:
    while True:
      try:
        current = read_available()
        minimum = min(minimum, current)
        if current < RUNTIME_FLOOR:
          reason = 'independent_hard_floor'
        elif time.monotonic() >= deadline:
          reason = 'independent_deadline'
      except Exception:
        reason = 'independent_memory_sample_failed'
      if reason:
        stop.set()
        break
      if message is None and not pipe_closed:
        if receiver.poll(POLL_S):
          try:
            message = receiver.recv()
          except EOFError:
            pipe_closed = True
      else:
        time.sleep(POLL_S)
      if not worker.is_alive():
        if message is None and not pipe_closed and receiver.poll():
          try:
            message = receiver.recv()
          except EOFError:
            pass
        break
  finally:
    if worker.is_alive():
      stop.set()
      worker.kill()
    worker.join(5)
    receiver.close()
  if reason or worker.exitcode != 0:
    message = None
  return {'scope': 'synthetic_non_vehicle_probe', 'cancel_after_steps': steps,
          'supervisor_stop_reason': reason, 'worker_exitcode': worker.exitcode,
          'minimum_sampled_available_bytes': minimum, 'result': message,
          'tactic_hits_measured': False, 'build_memory_fit_proven': False,
          'production_activation_allowed': False, 'seed_reuse_authorized': False}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--isolated-bench', action='store_true', required=True,
                 help='Confirm this is an independent, non-vehicle Linux bench')
  p.add_argument('--cancel-after-steps', required=True, type=int)
  args = p.parse_args()
  report = supervise(args.cancel_after_steps)
  print(json.dumps(report, indent=2))
  result = (report['result'] or {}).get('result', {})
  if (report['supervisor_stop_reason'] or not result.get('expected_return_observed')
      or result.get('cache_observation') is None
      or not result['cache_observation']['strict_roundtrip_accepted']):
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main())
