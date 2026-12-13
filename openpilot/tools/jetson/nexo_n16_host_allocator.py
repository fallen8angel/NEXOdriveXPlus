"""Opt-in host allocator experiment in the disposable N16 native builder.

glibc mallopt(3), M_ARENA_MAX=-8: fewer arenas can reduce fragmentation,
but accepted configuration is not evidence of lower RSS or a memory-fit result.
No GPU allocation, model arithmetic, system tuning or service changes here.
"""
from __future__ import annotations

M_ARENA_MAX = -8
ARENA_LIMIT = 1


def validate_host_arena_mode(enabled, *, reuse_checked_prepatch, no_compilation_cache,
                             whole_carrot_probe, parser_memory_probe, prepatch_only):
  if type(enabled) is not bool or (enabled and not (
      reuse_checked_prepatch is True and no_compilation_cache is True and whole_carrot_probe is True
      and parser_memory_probe is False and prepatch_only is False)):
    raise ValueError('Host arena bound requires isolated whole build with checked ONNX reuse')


def apply_arena_bound(libc=None):
  """Call only in the freshly spawned native builder, before importing TRT."""
  import ctypes
  if libc is None:
    libc = ctypes.CDLL('libc.so.6')
  version = libc.gnu_get_libc_version
  version.argtypes = []
  version.restype = ctypes.c_char_p
  glibc_version = version().decode('ascii')
  mallopt = libc.mallopt
  mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
  mallopt.restype = ctypes.c_int
  if mallopt(M_ARENA_MAX, ARENA_LIMIT) != 1:
    raise RuntimeError('glibc rejected M_ARENA_MAX=1; no fallback build')
  return {'allocator': 'glibc', 'version': glibc_version, 'arena_limit_requested': ARENA_LIMIT,
          'mallopt_accepted': True, 'actual_arena_count_measured': False,
          'memory_savings_proven': False, 'scope': 'isolated_native_builder_only'}


def reconcile_worker_receipt(report, worker, *, reuse_requested, arena_requested):
  """Retain factual progress even when the guardian aborts a native build.

  Never promote worker state, engine validity, accuracy or activation flags.
  """
  if not isinstance(worker, dict):
    return
  if reuse_requested and worker.get('checked_prepatch_reused') is True and worker.get('cpu_prepatch_skipped') is True:
    report.update(checked_prepatch_reused=True, cpu_prepatch_skipped=True)
  if arena_requested:
    receipt = worker.get('host_allocator')
    if isinstance(receipt, dict) and receipt.get('mallopt_accepted') is True:
      report['host_allocator'] = receipt


def glibc_sampler():
  """Resolve the read-only ABI once in the child. mallinfo2 cannot attribute CUDA allocations."""
  import ctypes

  class Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                'arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost'.split()]

  try:
    read = ctypes.CDLL('libc.so.6').mallinfo2
  except (AttributeError, OSError):
    return None
  read.argtypes = []
  read.restype = Mallinfo2

  def sample():
    info = read()
    return {'glibc_in_use_bytes': info.uordblks, 'glibc_mmap_bytes': info.hblkhd,
            'glibc_free_arena_bytes': info.fordblks}
  return sample


def install_late_trim(vendor, stage, floor, sample_heap, *, sample_finish=False, pressure_trim=False):
  """One host-only intervention in a disposable Opt3 worker. Never free parser-owned weights."""
  from pathlib import Path
  import threading
  import time
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, save_json
  from openpilot.tools.jetson.nexo_n16_parser_memory import measure_heap_trim, trim_glibc_heap

  if sample_heap is None or not isinstance(getattr(vendor, '_Monitor', None), type):
    raise RuntimeError('Late trim requires glibc counters and the pinned TRT monitor')
  once = threading.Lock()
  stopped = threading.Event()
  evidence = {'state': 'waiting_for_refit', 'native_return_observed': False,
              'allocation_cause_confirmed': False, 'full_build_memory_savings_proven': False}
  path = stage / 'late-trim.json'

  def snapshot():
    result = meminfo_bytes(Path('/proc/self/status'), ('VmRSS', 'RssAnon', 'RssFile'))
    result.update(meminfo_bytes(fields=('MemAvailable', 'CmaFree')))
    result.update(sample_heap())
    result['monotonic_s'] = time.monotonic()
    if result.get('MemAvailable_bytes', 0) < floor:
      stopped.set()
    return result

  def guarded_trim():
    if stopped.is_set():
      raise RuntimeError('Memory reserve unavailable before late trim')
    return trim_glibc_heap()

  class Monitor(vendor._Monitor):
    def phase_start(self, phase_name, parent_phase, num_steps):
      super().phase_start(phase_name, parent_phase, num_steps)
      refit = phase_name == 'Determining refit engines' and parent_phase == 'Computing profile costs'
      timing = pressure_trim and phase_name == 'Measuring tactic time' and parent_phase == 'Evaluating tactic times'
      if not refit and not timing:
        return
      try:
        now = time.monotonic()
        if refit:
          evidence.setdefault('refit_start_s', now)
        elif not once.locked():
          if now - getattr(self, '_last_pressure_check', -1) < 0.25:
            return
          self._last_pressure_check = now
          if sample_heap()['glibc_free_arena_bytes'] < 256 * 1024**2:
            return
          available = meminfo_bytes(fields=('MemAvailable',)).get('MemAvailable_bytes', 0)
          if available < floor:
            stopped.set()
            evidence.update(state='memory_guard')
            save_json(path, evidence)
            return
          if available >= 3 * 1024**3:
            return
        if not once.acquire(blocking=False):
          if refit and pressure_trim:
            save_json(path, evidence)
          return
        evidence.update(state='refit_entered' if refit else 'tactic_trim_entered',
                        trim_trigger=phase_name, trim_start_s=now)
        save_json(path, evidence)
        # The parser probe did not help. Only try here, after the measured arena buildup.
        if sample_heap()['glibc_free_arena_bytes'] < 256 * 1024**2:
          raise RuntimeError('Insufficient free arena for the late trim hypothesis')
        evidence['measurement'] = measure_heap_trim(snapshot=snapshot, trim=guarded_trim)
        evidence['state'] = 'memory_guard' if stopped.is_set() else 'trim_measured'
        save_json(path, evidence)
      except Exception as exc:
        # Do not propagate exceptions through TensorRT's callback boundary.
        state = 'memory_guard' if stopped.is_set() else 'trim_aborted'
        stopped.set()
        evidence.update(state=state, error=str(exc)[:200])
        try:
          save_json(path, evidence)
        except (OSError, ValueError):
          pass

    def phase_finish(self, phase_name):
      if phase_name == 'Determining refit engines' and 'refit_start_s' in evidence and 'refit_finish_s' not in evidence:
        evidence['refit_finish_s'] = time.monotonic()
        try:
          if sample_finish:
            # Measure heap slack at the boundary, without a second trim or a CUDA call.
            evidence['at_refit_finish'] = snapshot()
            if stopped.is_set():
              evidence['state'] = 'memory_guard'
          save_json(path, evidence)
        except Exception as exc:
          stopped.set()
          evidence.update(state='trim_aborted', error=str(exc)[:200])
          try:
            save_json(path, evidence)
          except (OSError, ValueError):
            pass
      super().phase_finish(phase_name)

    def step_complete(self, phase_name, step):
      return not stopped.is_set() and super().step_complete(phase_name, step)

  def returned(has_plan):
    # Called synchronously before Carrot can save the timing cache or write the plan.
    evidence.update(native_return_observed=True, native_return_s=time.monotonic(),
                    plan_returned=has_plan, at_return=snapshot())
    if stopped.is_set() and evidence['state'] == 'trim_measured':
      evidence['state'] = 'memory_guard'
    save_json(path, evidence)
    if stopped.is_set() or evidence['state'] != 'trim_measured':
      raise RuntimeError('Late trim or memory guard not verified before plan write')

  save_json(path, evidence)
  vendor._Monitor = Monitor
  return returned
