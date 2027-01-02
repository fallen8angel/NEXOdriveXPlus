"""Explicit private N16 operator research; optional guarded warm parity.

Use the existing authenticated CommaGuard, protected DATA, shared engine
lock and reserve thresholds. No service, CAN, HUD, DM or production-cache
changes. Do not run on a connected vehicle. CPU tests are not hardware
acceptance. No automatic scheduling or retry.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import threading
import time
import tempfile

from openpilot.tools.jetson import nexo_n16_candidate_cache as study_cache
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR, MAX_WAIT_S, snapshot
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes

POLL_S = 0.2
GUARD_INTERVAL_S = 3
GUARD_LEASE_S = 8
PHASE_TIMEOUT_S = 180
DISK_MIN = 4 << 30
DISK_FLOOR = 1536 << 20
MAX_BASELINE_DIFFERENCE = 32 << 20
WARM_STABLE_SAMPLES = 3
PAIR_REPORT = 'last-candidate-pair.json'
PARITY_REPORT = 'last-candidate-parity.json'
PRECISION_REPORT = 'last-candidate-precision.json'
STRONG_REPORT = 'last-candidate-strong-precision-v2.json'
COLD_CHECKPOINT = 'cold-checkpoint'
CHECKPOINT_META = 'receipt.json'
# Reviewed schema-1 predecessor: same pinned vendor/profile and seed format.
CHECKPOINT_PREDECESSOR = 'f65af65b5b20e0fc6d3d148af82f2f70b4348280'
REVIEWED_CHECKPOINT_PREDECESSORS = frozenset((CHECKPOINT_PREDECESSOR,
    'ae529666135676f84e5d6f060516acbd864aaf29'))
MEMORY_ATTRIBUTION_FIELDS = ('MemTotal', 'MemAvailable', 'MemFree', 'Cached', 'Buffers',
    'Active(anon)', 'Inactive(anon)', 'Active(file)', 'Inactive(file)', 'AnonPages',
    'Mapped', 'Shmem', 'Slab', 'SReclaimable', 'SUnreclaim', 'KernelStack',
    'PageTables', 'VmallocUsed', 'Unevictable', 'Mlocked', 'Dirty', 'Writeback',
    'CmaTotal', 'CmaFree', 'SwapTotal', 'SwapFree')


def available():
  sample = meminfo_bytes()
  free, total = sample.get('MemAvailable_bytes'), sample.get('MemTotal_bytes')
  if type(free) is not int or type(total) is not int or not 0 < free <= total:
    raise RuntimeError('Missing valid host memory sample')
  return free


def wait_for_warm_headroom(lease_ok, unchanged, disk_ok, baseline, *,
                           read=snapshot, clock=time.monotonic, sleep=time.sleep, on_progress=None):
  """Bounded natural recovery; never reclaim RAM or relax comparability."""
  if type(baseline) is not int or baseline < START_MIN:
    raise ValueError('Invalid cold memory baseline')
  return wait_for_headroom(lease_ok, unchanged, disk_ok, baseline=baseline, read=read,
                            clock=clock, sleep=sleep, on_progress=on_progress)


def wait_for_headroom(lease_ok, unchanged, disk_ok, *, baseline=None, read=snapshot,
                      clock=time.monotonic, sleep=time.sleep, on_progress=None):
  # An independent new candidate has no cold baseline yet. A warm phase always
  # goes through wait_for_warm_headroom, including its mandatory baseline check.
  started = clock()
  deadline = started + MAX_WAIT_S
  first = last = {}
  low = high = None
  count = stable = longest_stable = 0
  next_progress = started
  while True:
    if lease_ok() is not True:
      status = 'blocked_offroad_guard'
      break
    if unchanged() is not True:
      status = 'blocked_installation_changed'
      break
    if disk_ok() is not True:
      status = 'blocked_disk_reserve'
      break
    value = read()
    last = value if isinstance(value, dict) else {}
    if count == 0:
      first = last
    current, total = last.get('MemAvailable_bytes'), last.get('MemTotal_bytes')
    if (type(current) is not int or type(total) is not int
        or not 0 < current <= total):
      status = 'blocked_memory_sample_invalid'
      break
    count += 1
    low = current if low is None else min(low, current)
    high = current if high is None else max(high, current)
    if current < RUNTIME_FLOOR:
      status = 'blocked_memory_runtime_floor'
      break
    matched = current >= START_MIN and (baseline is None or abs(current - baseline) <= MAX_BASELINE_DIFFERENCE)
    stable = stable + 1 if matched else 0
    longest_stable = max(longest_stable, stable)
    now = clock()
    if on_progress is not None and now >= next_progress:
      label = 'entry' if baseline is None else 'warm'
      delta = '' if baseline is None else f'cold_delta={(current-baseline) / 1024**2:+.1f} MiB, '
      on_progress(f'N16 {label} recovery: {now-started:.1f}s/{MAX_WAIT_S}s, '
                  f'available={current / 1024**2:.1f} MiB, {delta}'
                  f'stable={stable}/{WARM_STABLE_SAMPLES}')
      next_progress = now + 10
    if stable >= WARM_STABLE_SAMPLES and now < deadline:
      status = 'entry_headroom_observed' if baseline is None else 'warm_headroom_observed'
      break
    if now >= deadline:
      status = ('blocked_memory_start_reserve' if current < START_MIN else
                'blocked_memory_unstable' if matched else 'blocked_memory_baseline_mismatch')
      break
    sleep(min(POLL_S, deadline - now))
  current = last.get('MemAvailable_bytes')
  return {'status': status, 'wait_budget_s': MAX_WAIT_S,
          'elapsed_s': round(max(0.0, clock()-started), 3), 'samples': count,
          'first_sample': first, 'last_sample': last,
          'minimum_available_bytes': low, 'maximum_available_bytes': high,
          'cold_initial_available_bytes': baseline,
          'last_delta_bytes': current-baseline if baseline is not None and type(current) is int else None,
          'start_reserve_bytes': START_MIN, 'runtime_floor_bytes': RUNTIME_FLOOR,
          'maximum_baseline_difference_bytes': MAX_BASELINE_DIFFERENCE if baseline is not None else None,
          'stable_samples_required': WARM_STABLE_SAMPLES,
          'longest_stable_samples': longest_stable,
          'services_changed': False, 'cache_dropped': False, 'swap_changed': False,
          'retry_automatically': False}


class GuardLease:
  """Refresh SSH independently of memory polling; a stalled check expires."""
  def __init__(self, check):
    self.check = check
    self.stop = threading.Event()
    self.deadline = 0.0
    self.failure = False
    self.thread = None

  def start(self):
    if self.check() is not True:
      raise RuntimeError('Verified Offroad guard denied')
    self.deadline = time.monotonic() + GUARD_LEASE_S
    self.thread = threading.Thread(target=self.refresh, daemon=True)
    self.thread.start()

  def refresh(self):
    while not self.stop.wait(GUARD_INTERVAL_S):
      try:
        if self.check() is not True:
          raise RuntimeError('Offroad guard denied')
        if self.stop.is_set() or time.monotonic() >= self.deadline:
          self.failure = True
          return
        self.deadline = time.monotonic() + GUARD_LEASE_S
      except Exception:
        self.failure = True
        return

  def allowed(self):
    return not self.failure and not self.stop.is_set() and time.monotonic() < self.deadline

  def close(self):
    self.stop.set()
    if self.thread is None:
      return True
    deadline = time.monotonic() + GUARD_LEASE_S
    self.thread.join(timeout=GUARD_LEASE_S)
    if self.thread.is_alive():
      return False
    # CPython join can finish before Linux retires the task. Wait only for
    # our own TID within the close budget. The independent pre-fork check
    # still requires a single task and a clean supervisor.
    tid = self.thread.native_id
    if type(tid) is not int or tid <= 0:
      return False
    deadline = min(deadline, time.monotonic() + .05)
    try:
      while True:
        tasks = os.listdir('/proc/self/task')
        if not tasks:
          return False
        if str(tid) not in tasks:
          return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          return False
        time.sleep(min(.001, remaining))
    except OSError:
      return False


def child_session(parent):
  """Terminate the isolated worker if its local supervisor disappears."""
  os.setsid()
  libc = ctypes.CDLL(None, use_errno=True)
  if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
    raise RuntimeError('Worker parent-death protection unavailable')


def stop_child(child):
  if child.pid is None:
    return
  if child.is_alive():
    try:
      if os.getpgid(child.pid) == child.pid:
        os.killpg(child.pid, signal.SIGKILL)
      else:
        child.kill()
    except ProcessLookupError:
      pass
  child.join(timeout=8)
  if child.is_alive():
    raise RuntimeError('Private worker cleanup not confirmed')


def supervise(child, check, sample, disk_ok, expected, mode, *, clock=time.monotonic,
              sleep=time.sleep, timeout=PHASE_TIMEOUT_S, baseline=None):
  """Monitor outside the blocking native TensorRT call; fail closed."""
  if check() is not True or disk_ok() is not True:
    raise RuntimeError('Candidate entry guard denied')
  initial = sample()
  if type(initial) is not int or initial < START_MIN:
    raise RuntimeError('Candidate entry below existing 6.5 GiB reserve')
  if baseline is not None and abs(initial - baseline) > MAX_BASELINE_DIFFERENCE:
    raise RuntimeError('Cold/warm initial RAM differs by more than 32 MiB')
  started = clock()
  minimum, count = initial, 1
  try:
    child.start()
    while True:
      current = sample()
      if type(current) is not int or current < RUNTIME_FLOOR:
        raise RuntimeError('Candidate memory below existing 2 GiB reserve')
      minimum, count = min(minimum, current), count + 1
      if check() is not True or disk_ok() is not True:
        raise RuntimeError('Candidate Offroad, installation or disk guard lost')
      if clock() - started >= timeout:
        raise TimeoutError('Private candidate phase deadline reached')
      if not child.is_alive():
        child.join()
        if child.exitcode != 0:
          raise RuntimeError('Private candidate worker failed')
        return {'binding': expected, 'mode': mode, 'complete': True, 'guard_passed': True,
                'samples': count, 'initial_available_bytes': initial,
                'minimum_available_bytes': minimum,
                'elapsed_ms': max(1, round((clock() - started) * 1000))}
      sleep(POLL_S)
  finally:
    stop_child(child)


def worker(parent, release, directory, pin, index, stage, output, runtime, permission, seed_path, seed,
           reboot_memory_totals=None, verify_parity=False, precision_probe=False, batch=False):
  child_session(parent)
  os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
  if precision_probe == 'strong_explicit_fp32':
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
  os.nice(5)
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor, _vendor_builder
  from openpilot.tools.jetson.carrot_external_plan import runtime_identity
  verify_whole_vendor(release)
  vendor = _vendor_builder(release)
  actual = runtime_identity()
  # Runtime probing is separate from the full graph and cannot authorize
  # a build before the parent grants its independently monitored phase.
  if permission.is_set() is not True:
    raise RuntimeError('Supervisor permission missing')
  expected = actual if runtime is None else runtime
  study = study_cache.prepare(directory, pin, index, expected)
  totals = None
  if reboot_memory_totals is not None:
    if seed is None:
      raise ValueError('Reboot memory exception requires a private warm seed')
    totals = (reboot_memory_totals[0], meminfo_bytes().get('MemTotal_bytes'))
    if totals != reboot_memory_totals:
      raise ValueError('Host MemTotal changed between supervisor and worker; no cold fallback')
  admission = study_cache.runtime_compatibility(expected, actual, reboot_memory_totals=totals)
  save_private_report(output.with_suffix('.runtime.json'), admission)
  if admission['compatible'] is not True:
    raise ValueError('Orin runtime mismatch; no cold fallback: ' + json.dumps(admission['differences'], sort_keys=True))
  def allowed():
    return permission.is_set() and os.getppid() == parent
  try:
    result = study_cache.build_private_candidate(vendor, directory, study, stage,
      guard=allowed, sample=meminfo_bytes, runtime=lambda: actual, seed_path=seed_path, seed=seed,
      reboot_memory_totals=totals, verify_parity=verify_parity, precision_probe=precision_probe, batch=batch)
    save_private_report(output, {'study': study, 'result': result})
  except Exception as error:
    if verify_parity or batch:
      save_private_report(output.with_suffix('.error.json'), {'error': f'{type(error).__name__}: {error}'[:600]})
    raise


REPORT_LIMIT = 256 << 10


def save_private_report(path, value):
  """Write research evidence with owner-only access, regardless of the SSH umask."""
  if path.is_symlink():
    raise ValueError('Refusing to replace a symlinked candidate report')
  data = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
  if not 0 < len(data) <= REPORT_LIMIT:
    raise ValueError(f'Invalid private report size {len(data)} bytes, maximum {REPORT_LIMIT}')
  fd, staged = tempfile.mkstemp(dir=path.parent, prefix='.n16-report-', suffix='.tmp')
  try:
    with os.fdopen(fd, 'wb') as stream:
      os.fchmod(stream.fileno(), 0o600)
      stream.write(data)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(staged, path)
  finally:
    Path(staged).unlink(missing_ok=True)


def check_report_stat(st, device):
  """Explain every rejecting condition without publishing user IDs or file contents."""
  errors = []
  if not stat.S_ISREG(st.st_mode):
    errors.append('not_regular')
  if st.st_nlink != 1:
    errors.append(f'links={st.st_nlink}')
  if st.st_uid != os.getuid():
    errors.append('owner_mismatch')
  if st.st_mode & 0o022:
    errors.append(f'group_or_other_writable mode={stat.S_IMODE(st.st_mode):04o}')
  if st.st_dev != device:
    errors.append('different_device')
  if not 0 < st.st_size <= REPORT_LIMIT:
    errors.append(f'size={st.st_size} limit={REPORT_LIMIT}')
  if errors:
    raise ValueError('Unsafe previous strong report: ' + ', '.join(errors))


def read_private_report(path):
  """Accept safe legacy permissions. Never chmod, repair, or follow an existing file."""
  device = path.parent.stat().st_dev
  before = path.lstat()
  check_report_stat(before, device)
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    opened = os.fstat(stream.fileno())
    check_report_stat(opened, device)
    if not os.path.samestat(before, opened):
      raise ValueError('Private report replaced during open')
    raw = stream.read(REPORT_LIMIT + 1)
    after = os.fstat(stream.fileno())
    if (len(raw) != opened.st_size or opened.st_ctime_ns != after.st_ctime_ns
        or not os.path.samestat(after, path.lstat())):
      raise ValueError('Private report changed during read')
  return json.loads(raw)


def research_paths(data, root, folder):
  """Keep inputs/scratch outside runtime; use protected SSD, not tmpfs."""
  base = data / 'nexo-n16-candidate-research'
  if data.is_symlink() or base.is_symlink():
    raise ValueError('Unsafe research path')
  if not base.exists():
    raise RuntimeError('Private research DATA not provisioned; verify the protected display-only installer')
  if (not base.is_dir() or base.stat().st_dev != root.stat().st_dev
      or stat.S_IMODE(base.stat().st_mode) != 0o700
      or base.stat().st_uid != os.getuid() or base.stat().st_gid != os.getgid()):
    raise ValueError('Private research directory on protected DATA required')
  directory = base / folder
  if (directory.is_symlink() or not directory.is_dir() or directory.stat().st_dev != base.stat().st_dev
      or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077):
    raise ValueError('Private candidate inventory directory required')
  return base, directory


def memory_attribution():
  """Shared host RAM observations only; never attribute a delta to CUDA."""
  row = meminfo_bytes(fields=MEMORY_ATTRIBUTION_FIELDS)
  # Driver pool pages overlap other accounting. Never add them to MemAvailable.
  try:
    pages = int(Path('/sys/kernel/debug/nvmap/pagepool/page_pool_available_pages').read_text())
    if pages >= 0:
      row['nvmap_available_pool_bytes'] = pages * os.sysconf('SC_PAGE_SIZE')
  except (OSError, ValueError):
    pass
  return row


def boot_id():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def install_identity(release, config):
  import re
  commit = (release / 'SOURCE_COMMIT').read_text().strip()
  if re.fullmatch(r'[0-9a-f]{40}', commit) is None:
    raise ValueError('Invalid installed source identity')
  return {'source_commit': commit, 'config_sha256': hashlib.sha256(config).hexdigest(),
          'kernel_release': os.uname().release}


def validate_cold(study, cold, monitor):
  expected = study_cache.binding(study)
  if (cold.get('binding') != expected or cold.get('mode') != 'cold'
      or cold.get('accepted') is not True or cold.get('candidate_build_completed') is not True
      or cold.get('input_seed_sha256') is not None
      or cold.get('production_activation_allowed') is not False):
    raise ValueError('Invalid cold checkpoint build evidence')
  study_cache.validate_seed(study, cold.get('output_seed'))
  initial, minimum = monitor.get('initial_available_bytes'), monitor.get('minimum_available_bytes')
  if (monitor.get('binding') != expected or monitor.get('mode') != 'cold'
      or monitor.get('complete') is not True or monitor.get('guard_passed') is not True
      or type(monitor.get('samples')) is not int or monitor['samples'] < 2
      or type(initial) is not int or initial < START_MIN or type(minimum) is not int
      or not RUNTIME_FLOOR <= minimum <= initial
      or type(monitor.get('elapsed_ms')) is not int or monitor['elapsed_ms'] <= 0):
    raise ValueError('Invalid cold checkpoint independent monitor')


@contextmanager
def checkpoint_file(directory, name, limit):
  """Owner-only, bounded, regular files; never follow a symlink or FIFO."""
  fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    st = os.fstat(stream.fileno())
    if (not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600
        or st.st_uid != os.getuid() or st.st_gid != os.getgid() or st.st_nlink != 1
        or st.st_dev != directory.stat().st_dev or not 0 < st.st_size <= limit):
      raise ValueError('Unsafe private checkpoint file')
    yield stream


def sync_directory(path):
  fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


def board_fingerprint(path=Path('/proc/device-tree/serial-number')):
  """Best-effort stable local board evidence; never expose the raw serial."""
  try:
    with path.open('rb') as stream:
      serial = stream.read(257)
  except OSError:
    return None
  if len(serial) > 256:
    return None
  serial = serial.rstrip(b'\x00').strip()
  if (not 8 <= len(serial) <= 128 or not all(32 < c < 127 for c in serial)
      or len(set(serial)) == 1 or serial.lower() in (b'unknown', b'notavailable', b'0123456789')):
    return None
  return hashlib.sha256(b'nexo-jetson-board-v1\x00' + serial).hexdigest()


def checkpoint_board_status(receipt):
  """Legacy pins cannot retroactively prove a unique board identity."""
  if 'board_fingerprint_sha256' not in receipt:
    return 'legacy_unrecorded'
  saved = receipt['board_fingerprint_sha256']
  if saved is None:
    return 'unavailable_at_cold'
  if not study_cache.valid_sha(saved) or board_fingerprint() != saved:
    raise ValueError('Cold checkpoint board fingerprint mismatch or unavailable')
  return 'matched'


def checkpoint_reboot_memtotal(receipt, board_status):
  """Require the saved pre/post-worker totals to agree with the pinned CUDA total."""
  if board_status != 'matched' and not (board_status == 'legacy_unrecorded'
      and receipt['installation']['source_commit'] in REVIEWED_CHECKPOINT_PREDECESSORS):
    return None
  memory = receipt['host_memory']
  before, after = memory.get('before'), memory.get('after_worker_exit')
  if not isinstance(before, dict) or not isinstance(after, dict):
    return None
  total = receipt['study']['runtime'].get('device_memory_bytes')
  if (type(total) is int and total > 0 and before.get('MemTotal_bytes') == total
      and after.get('MemTotal_bytes') == total):
    return total
  return None


def supervisor_reboot_totals(saved_total, before, recovery):
  """Independent host observations must agree across the warm recovery gate."""
  if saved_total is None:
    return None
  first, last = recovery.get('first_sample', {}), recovery.get('last_sample', {})
  current = before.get('MemTotal_bytes')
  if (type(current) is not int or current <= 0
      or first.get('MemTotal_bytes') != current or last.get('MemTotal_bytes') != current):
    raise ValueError('Inconsistent supervisor MemTotal evidence; no cold fallback')
  return (saved_total, current)


def save_cold_checkpoint(base, source, study, cold, monitor, installation, folder, *, host_memory=None):
  """One explicit local slot. Atomic publication; no plan or graph retained."""
  from openpilot.tools.jetson.carrot_external_donor_seed import copy_verified
  validate_cold(study, cold, monitor)
  target = base / COLD_CHECKPOINT
  if target.exists() or target.is_symlink():
    raise FileExistsError('Cold checkpoint already exists; do not repeat cold')
  receipt = {'schema': 1, 'installation': installation, 'input': folder,
             'boot_id': boot_id(), 'board_fingerprint_sha256': board_fingerprint(),
             'study': study, 'cold': cold, 'monitor': monitor,
             'host_memory': host_memory if host_memory is not None else {},
             'production_activation_allowed': False}
  raw = json.dumps(receipt, sort_keys=True, separators=(',', ':')).encode()
  if len(raw) > study_cache.MAX_MANIFEST:
    raise ValueError('Oversized cold checkpoint receipt')
  stage = Path(tempfile.mkdtemp(prefix='.cold-checkpoint-', dir=base))
  try:
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
      if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        raise ValueError('Invalid cold cache source')
      copy_verified(stream, stage / study_cache.NAME, cold['output_seed'])
    with (stage / CHECKPOINT_META).open('xb') as stream:
      stream.write(raw)
    for name in (study_cache.NAME, CHECKPOINT_META):
      file = stage / name
      file.chmod(0o600)
      with file.open('rb') as stream:
        os.fsync(stream.fileno())
    sync_directory(stage)
    os.rename(stage, target)
    sync_directory(base)
  finally:
    if stage.exists():
      shutil.rmtree(stage)
  return hashlib.sha256(raw).hexdigest()


def checkpoint_installation_compatible(saved, current):
  """Only the explicitly reviewed predecessor may cross this schema-1 update."""
  if not isinstance(saved, dict) or not isinstance(current, dict):
    return False
  keys = {'source_commit', 'config_sha256', 'kernel_release'}
  if set(saved) != keys or set(current) != keys:
    return False
  if saved == current:
    return True
  return (saved['source_commit'] in REVIEWED_CHECKPOINT_PREDECESSORS
          and isinstance(current['source_commit'], str)
          and len(current['source_commit']) == 40
          and all(c in '0123456789abcdef' for c in current['source_commit'])
          and saved['config_sha256'] == current['config_sha256']
          and saved['kernel_release'] == current['kernel_release'])


def load_cold_checkpoint(base, directory, pin, index, installation, folder, receipt_sha, scratch):
  """Revalidate exact provenance and copy the pinned seed into disposable scratch."""
  from openpilot.tools.jetson.carrot_external_donor_seed import copy_verified
  if not study_cache.valid_sha(receipt_sha):
    raise ValueError('Explicit cold checkpoint receipt SHA256 required')
  target = base / COLD_CHECKPOINT
  st = target.lstat()
  if (not stat.S_ISDIR(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o700
      or st.st_uid != os.getuid() or st.st_gid != os.getgid()
      or st.st_dev != base.stat().st_dev
      or set(p.name for p in target.iterdir()) != {CHECKPOINT_META, study_cache.NAME}):
    raise ValueError('Unsafe private checkpoint directory')
  with checkpoint_file(target, CHECKPOINT_META, study_cache.MAX_MANIFEST) as stream:
    raw = stream.read(study_cache.MAX_MANIFEST + 1)
  if len(raw) > study_cache.MAX_MANIFEST or hashlib.sha256(raw).hexdigest() != receipt_sha:
    raise ValueError('Cold checkpoint receipt SHA256 mismatch')
  receipt = json.loads(raw)
  if (receipt.get('schema') != 1 or not checkpoint_installation_compatible(receipt.get('installation'), installation)
      or receipt.get('input') != folder or receipt.get('production_activation_allowed') is not False
      or not isinstance(receipt.get('boot_id'), str) or not receipt['boot_id']
      or not isinstance(receipt.get('host_memory'), dict)):
    raise ValueError('Cold checkpoint installation or input mismatch')
  checkpoint_board_status(receipt)
  study = study_cache.prepare(directory, pin, index, receipt['study']['runtime'])
  if study != receipt['study']:
    raise ValueError('Cold checkpoint study mismatch')
  cold, monitor = receipt['cold'], receipt['monitor']
  validate_cold(study, cold, monitor)
  with checkpoint_file(target, study_cache.NAME, study_cache.MAX_BYTES) as stream:
    copy_verified(stream, scratch, cold['output_seed'])
  return receipt


def entry_reserve(base, result, lease_ok, unchanged, *, wait):
  """Record both resources even if there is insufficient space for a worker."""
  ram = available()
  disk = shutil.disk_usage(base).free
  entry = result['entry_reserve'] = {'initial_available_bytes': ram, 'initial_disk_free_bytes': disk,
      'required_memory_bytes': START_MIN, 'required_disk_bytes': DISK_MIN, 'disk_free_bytes': disk,
      'available_bytes': ram, 'wait_s': 0}
  def disk_ok():
    entry['disk_free_bytes'] = shutil.disk_usage(base).free
    return entry['disk_free_bytes'] >= DISK_MIN
  def deny(code):
    result['failure_code'] = code
    raise RuntimeError(f"{code}: MemAvailable={entry['available_bytes']} required={START_MIN}, "
                       f"disk_free={entry['disk_free_bytes']} required={DISK_MIN} bytes")
  if type(ram) is not int or ram <= 0:
    deny('blocked_memory_sample_invalid')
  if ram < RUNTIME_FLOOR:
    deny('blocked_memory_runtime_floor')
  if disk < DISK_MIN:
    deny('blocked_disk_reserve')
  if wait:
    recovery = wait_for_headroom(lease_ok, unchanged, disk_ok, read=snapshot,
        on_progress=lambda msg: print(msg, file=sys.stderr, flush=True))
    result['entry_recovery'] = recovery
    entry.update(wait_s=recovery['elapsed_s'], available_bytes=recovery['last_sample'].get('MemAvailable_bytes'))
    if recovery['status'] != 'entry_headroom_observed':
      deny(recovery['status'])
  elif ram < START_MIN:
    deny('blocked_memory_start_reserve')
  if not lease_ok() or not unchanged():
    deny('blocked_entry_guard')
  if not disk_ok():
    deny('blocked_disk_reserve')


def strong_digest(suite, commit, receipt, evidence):
  """Pin the externally reviewed console measurements, never self-approve a local file."""
  data = [suite, commit, receipt, evidence['cases'], evidence['synchronized_run_us']]
  return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reviewed_strong(base, proof, saved, receipt, installation):
  import re
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  suite, digest = proof
  if not re.fullmatch('[0-9a-f]{24}', suite) or not study_cache.valid_sha(digest):
    raise ValueError('Invalid previous strong suite identity')
  path = base / f'suite-{suite}-114.json'
  prior = read_private_report(path)
  commit = prior.get('current_source_commit')
  study = saved['study']
  # These two releases use the same strong operator, builder, inventory and receipt contract.
  if (commit not in ('14b618c1838daca7234c9e9a0b325b3d3a9c16f4', '153a42870d3c811c547e498b053bbd9f931947c1',
                     installation['source_commit'])
      or prior.get('private_report') != str(path) or prior.get('state') != 'candidate_precision_probe_complete'
      or prior.get('phase') != 'complete' or prior.get('candidate_index') != 114
      or prior.get('input') != saved['input'] or prior.get('inventory_sha256') != parity.INVENTORY_SHA
      or prior.get('study') != study or prior.get('cold') != saved['cold']
      or prior.get('checkpoint_receipt_sha256') != receipt or prior.get('precision_profile') != strong.PROFILE_ID
      or prior.get('monitors', {}).get('cold') != saved['monitor']
      or any(prior.get(k) is not True for k in ('gpu_parity_verified', 'precision_probe_completed', 'fresh_precision_build_requested'))
      or any(prior.get(k) is not False for k in ('production_activation_allowed', 'vehicle_control_enabled'))
      or 'failure_code' in prior or 'reused_strong_suite' in prior):
    raise ValueError('Previous strong report identity or status mismatch')
  parity.require_reviewed(study)
  probe = prior['precision_probe']
  evidence = prior['candidate_parity']
  monitor = prior['monitors']['precision_probe']
  binding = study_cache.binding(study)
  initial = monitor['initial_available_bytes']
  if (strong_digest(suite, commit, receipt, evidence) != digest or probe['parity'] != evidence
      or probe['binding'] != binding or probe['candidate_build_completed'] is not True or probe['accepted'] is not True
      or monitor['binding'] != binding or monitor['mode'] != 'precision_probe'
      or monitor['guard_passed'] is not True or monitor['complete'] is not True
      or monitor['samples'] < 2 or initial < START_MIN or not RUNTIME_FLOOR <= monitor['minimum_available_bytes'] <= initial
      or abs(initial - saved['monitor']['initial_available_bytes']) > MAX_BASELINE_DIFFERENCE
      or not parity.validate_receipt(evidence)):
    raise ValueError('Previous strong evidence or monitor mismatch')
  strong.validate_probe_record(probe, saved['cold']['output_seed'])
  admission = prior['precision_probe_runtime_admission']
  totals = admission['host_memtotal_bytes']
  if (admission != probe['runtime_admission'] or admission['compatible'] is not True or
      study_cache.runtime_compatibility(study['runtime'], admission['actual_runtime'],
                                        reboot_memory_totals=totals) != admission):
    raise ValueError('Previous runtime admission mismatch')
  return prior


def pair_pin(suite, result):
  """Pin the entire completed sibling report from memory, never from an untrusted disk lookup."""
  # JSON object keys may be integer layer indices when the inspector runs.
  canonical = json.loads(json.dumps(result, allow_nan=False))
  raw = json.dumps(canonical, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
  return f"{result['candidate_index']}:{suite}:{hashlib.sha256(raw).hexdigest()}"


def reviewed_pair(base, proof, study, identity, folder, strong_pin):
  import re
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  index = study['candidate']['index']
  match = re.fullmatch(rf'{index}:([0-9a-f]{{24}}):[0-9a-f]{{64}}', proof)
  if not match or not study_cache.valid_sha(strong_pin):
    raise ValueError('Invalid prior pair pin')
  previous = match[1]
  path = base / f'suite-{previous}-{index}.json'
  prior = read_private_report(path)
  if (pair_pin(previous, prior) != proof or prior.get('private_report') != str(path)
      or prior.get('study') != study or prior.get('input') != folder
      or prior.get('inventory_sha256') != parity.INVENTORY_SHA
      or prior.get('suite_installation') != identity or prior.get('strong_pin') != strong_pin
      or prior.get('state') != 'candidate_parity_complete' or prior.get('phase') != 'complete'
      or prior.get('gpu_parity_verified') is not True or prior.get('vehicle_control_enabled') is not False
      or prior.get('production_activation_allowed') is not False or 'failure_code' in prior
      or 'reused_pair_suite' in prior or prior.get('candidate_parity') != prior['warm']['parity']
      or not parity.validate_receipt(prior['candidate_parity'], sibling=study['candidate'])):
    raise ValueError('Previous candidate pair identity or parity mismatch')
  admission = study_cache.runtime_compatibility(study['runtime'], study['runtime'])
  for mode in ('cold', 'warm'):
    if prior[mode]['runtime_admission'] != admission or prior[mode + '_runtime_admission'] != admission:
      raise ValueError('Previous candidate runtime differs')
  # run_pair applies the same compare_pair and final live guard as for fresh workers.
  return previous, prior


def run_pair(guard, root, data, folder, pin, index, *, confirm_disconnected=False,
             save_cold_only=False, resume_cold=None, verify_parity=False, precision_probe=False, suite=None,
             resume_strong=None, expected_runtime=None, prior_pair=None, strong_pin=None, progress=None):
  """Default matched pair, or explicit split private cold checkpoint and warm resume."""
  import re
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  if type(save_cold_only) is not bool or (save_cold_only and resume_cold is not None):
    raise ValueError('Select exactly one checkpoint operation')
  if resume_cold is not None and not study_cache.valid_sha(resume_cold):
    raise ValueError('Explicit cold checkpoint receipt SHA256 required')
  if type(verify_parity) is not bool or (verify_parity and (resume_cold is None or save_cold_only)):
    raise ValueError('Parity requires explicit warm-only resume')
  if (type(precision_probe) is not bool and precision_probe != 'strong_explicit_fp32') or (precision_probe and not verify_parity):
    raise ValueError('FP32 precision probe requires explicit private parity')
  strong_probe = precision_probe == 'strong_explicit_fp32'
  if strong_probe:
    from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as precision
  elif precision_probe:
    from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  if verify_parity:
    from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
    if pin != parity.INVENTORY_SHA or index != 114:
      raise ValueError('Parity requires reviewed candidate 114')
  sibling = suite is not None and index != 114
  if resume_strong is not None and (suite is None or not strong_probe or index != 114):
    raise ValueError('Previous strong evidence requires a reviewed suite')
  if prior_pair is not None and (not sibling or expected_runtime is None or not study_cache.valid_sha(strong_pin)):
    raise ValueError('Previous pair requires verified strong runtime and evidence')
  if expected_runtime is not None and not sibling:
    raise ValueError('Runtime comparison requires a sibling')
  if suite is not None:
    from openpilot.tools.jetson.nexo_n16_candidate_transfer import REVIEWED_PIN, REVIEWED_INDICES
    if (not re.fullmatch(r'[0-9a-f]{24}', suite[0]) or pin != REVIEWED_PIN or index not in REVIEWED_INDICES
        or save_cold_only or (sibling and (verify_parity or resume_cold is not None))
        or (not sibling and not strong_probe)):
      raise ValueError('Invalid isolated suite stage')
    from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  if confirm_disconnected is not True:
    raise ValueError('Explicit physically disconnected bench confirmation required')
  if not re.fullmatch(r'input-[A-Za-z0-9_-]{1,60}', folder):
    raise ValueError('Select a private input-* candidate directory')
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  release = (root / 'current').resolve(strict=True)
  verify_whole_vendor(release)
  config_path = root / 'updates/nexo-ncm.json'
  config = config_path.read_bytes()
  value = json.loads(config)
  if value.get('display_only') is not True or value.get('transport') != 'ncm-tcp':
    raise RuntimeError('Display-only NCM configuration required')
  cache = root / 'cache'
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe DATA cache')
  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
      raise ValueError('Unsafe shared lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base, directory = research_paths(data, root, folder)
    installation = install_identity(release, config) if save_cold_only or resume_cold is not None else None
    if suite is not None and install_identity(release, config) != suite[1]:
      raise RuntimeError('Installation changed during suite')
    if save_cold_only and ((base / COLD_CHECKPOINT).exists() or (base / COLD_CHECKPOINT).is_symlink()):
      raise FileExistsError('Cold checkpoint already exists; do not repeat cold')
    report, _ = study_cache.read_inventory(directory, pin)
    if type(index) is not int or sum(row['index'] == index for row in report['candidates']) != 1:
      raise ValueError('Select one reviewed candidate index')
    def unchanged():
      return (root / 'current').resolve() == release and config_path.read_bytes() == config
    def disk_ok():
      return shutil.disk_usage(base).free >= DISK_FLOOR
    # The actual runtime is discovered in the cold worker, not imported in
    # the supervisor. Cold monitor binding is completed from that receipt.
    live = getattr(guard, 'live_state', guard)
    lease = GuardLease(lambda: unchanged() and live() is True)
    ctx = multiprocessing.get_context('spawn')
    report_path = base / (STRONG_REPORT if strong_probe else (PRECISION_REPORT if precision_probe else
                              (PARITY_REPORT if verify_parity else PAIR_REPORT)))
    if suite is not None:
      report_path = base / f'suite-{suite[0]}-{index}.json'
      if report_path.exists() or report_path.is_symlink():
        raise FileExistsError('Refusing to overwrite a previous suite report')
    result = {'state': 'in_progress', 'phase': 'initial_guard', 'candidate_index': index,
              'input': folder, 'inventory_sha256': pin,
              'production_activation_allowed': False, 'vehicle_control_enabled': False,
              'full_build_memory_savings_proven': False, 'gpu_parity_verified': False,
              'retry_automatically': False, 'private_report': str(report_path),
              'split_session': save_cold_only or resume_cold is not None,
              'cuda_peak_measured': False, 'memory_retention_cause_proven': False}
    if suite is not None:
      result.update(suite_installation=suite[1], strong_pin=strong_pin)
    if precision_probe:
      result.update(precision_profile=precision.PROFILE_ID, baseline_fp16_parity_verified=False,
                    fresh_precision_build_requested=resume_strong is None, precision_probe_completed=False)
    try:
      lease.start()
      result['phase'] = 'entry_reserve'
      entry_reserve(base, result, lease.allowed, unchanged, wait=suite is not None)
      result['phase'] = 'checkpoint_load' if resume_cold is not None else 'cold_build'
      result['host_memory_before'] = memory_attribution()
      save_private_report(report_path, result)
      with tempfile.TemporaryDirectory(prefix='pair-', dir=base) as tmp:
        work = Path(tmp)
        records, monitors = {}, {}
        reboot_saved_memtotal = None
        reboot_memory_totals = None
        seed_path = work / 'cold' / study_cache.NAME
        modes = ('cold',) if save_cold_only else ('cold', 'warm')
        if resume_cold is not None:
          seed_path = work / study_cache.NAME
          saved = load_cold_checkpoint(base, directory, pin, index, installation, folder, resume_cold, seed_path)
          study = saved['study']
          records['cold'], monitors['cold'] = saved['cold'], saved['monitor']
          result.update(study=study, cold=records['cold'], monitors=dict(monitors),
                        checkpoint_receipt_sha256=resume_cold,
                        same_boot=saved['boot_id'] == boot_id(), cold_rebuilt=False,
                        cold_checkpoint_host_memory=saved['host_memory'],
                        checkpoint_source_commit=saved['installation']['source_commit'],
                        current_source_commit=installation['source_commit'],
                        checkpoint_source_migrated=saved['installation'] != installation)
          board_status = checkpoint_board_status(saved)
          result['checkpoint_board_identity'] = board_status
          result['unique_board_identity_verified'] = board_status == 'matched'
          if not result['same_boot']:
            reboot_saved_memtotal = checkpoint_reboot_memtotal(saved, board_status)
          modes = ('warm',)
          if resume_strong is not None:
            result['phase'] = 'previous_strong_evidence'
            previous = reviewed_strong(base, resume_strong, saved, resume_cold, installation)
            records['precision_probe'] = previous['precision_probe']
            monitors['precision_probe'] = previous['monitors']['precision_probe']
            result.update(reused_strong_suite=resume_strong[0], prior_report=previous['private_report'],
                          precision_probe=records['precision_probe'], monitors=dict(monitors),
                          precision_probe_runtime_admission=previous['precision_probe_runtime_admission'])
            modes = ()
        if prior_pair is not None:
          result['phase'] = 'previous_pair_evidence'
          study = study_cache.prepare(directory, pin, index, expected_runtime)
          previous_id, prior = reviewed_pair(base, prior_pair, study, suite[1], folder, strong_pin)
          records = {key: prior[key] for key in ('cold', 'warm')}
          monitors = prior['monitors']
          result.update(study=study, reused_pair_suite=previous_id, prior_report=prior['private_report'])
          modes = ()
        for mode in modes:
          if mode == 'warm':
            result['phase'] = 'warm_recovery'
            save_private_report(report_path, result)
            recovery = wait_for_warm_headroom(lease.allowed, unchanged, disk_ok,
                monitors['cold']['initial_available_bytes'],
                on_progress=lambda message: print(message, file=sys.stderr, flush=True))
            result['warm_recovery'] = recovery
            if recovery['status'] != 'warm_headroom_observed':
              result['failure_code'] = recovery['status']
              raise RuntimeError('Warm phase comparable headroom not observed: ' + recovery['status'])
            reboot_memory_totals = supervisor_reboot_totals(reboot_saved_memtotal, result['host_memory_before'], recovery)
          batch_warm = sibling and mode == 'warm'
          record_key = 'precision_probe' if precision_probe else mode
          result['phase'] = 'precision_probe' if precision_probe else ('warm_parity' if verify_parity or batch_warm else mode + '_build')
          seed = records['cold']['output_seed'] if mode == 'warm' else None
          runtime = study['runtime'] if mode == 'warm' else expected_runtime
          permission = ctx.Event()
          permission.set()
          output = work / (mode + '.json')
          child = ctx.Process(target=worker, args=(os.getpid(), release, directory, pin, index,
              work / mode, output, runtime, permission, seed_path if seed else None, seed,
              reboot_memory_totals if mode == 'warm' else None) + ((True,) if verify_parity else ())
              + ((precision_probe,) if precision_probe else ()) + ((True, False, True) if batch_warm else ()))
          try:
            monitor = supervise(child, lambda: lease.allowed() and unchanged(), available, disk_ok,
                None, mode, baseline=monitors['cold']['initial_available_bytes'] if mode == 'warm' else None)
          finally:
            permission.clear()
            diagnostic = output.with_suffix('.runtime.json')
            if diagnostic.exists() and not diagnostic.is_symlink():
              result[record_key + '_runtime_admission'] = read_private_report(diagnostic)
            error_receipt = output.with_suffix('.error.json')
            if (verify_parity or batch_warm) and error_receipt.exists() and not error_receipt.is_symlink():
              result['worker_error'] = read_private_report(error_receipt)
          receipt = read_private_report(output)
          checked = study_cache.prepare(directory, pin, index, receipt['study']['runtime'])
          if expected_runtime is not None and checked['runtime'] != expected_runtime:
            raise ValueError('Runtime changed since the reviewed strong probe')
          if receipt['study'] != checked or (mode == 'warm' and checked != study):
            raise ValueError('Worker study identity differs')
          study = checked
          monitor['binding'] = study_cache.binding(study)
          record = receipt['result']
          if (record.get('binding') != monitor['binding'] or record.get('mode') != record_key
              or record.get('candidate_build_completed') is not True or record.get('accepted') is not True
              or record.get('production_activation_allowed') is not False):
            raise ValueError('Incomplete candidate build evidence')
          if precision_probe:
            precision.validate_probe_record(record, seed)
            monitor['mode'] = record_key
          else:
            study_cache.validate_seed(study, record.get('output_seed'))
          admission = record.get('runtime_admission')
          # Old cold receipts contain only the original binding; the new
          # warm worker reports the measured runtime separately.
          if admission is not None or (mode == 'warm' and reboot_saved_memtotal is not None):
            if not isinstance(admission, dict):
              raise ValueError('Missing runtime admission evidence')
            totals = reboot_memory_totals if mode == 'warm' else None
            verified = study_cache.runtime_compatibility(study['runtime'], admission.get('actual_runtime'),
                                                         reboot_memory_totals=totals)
            if (verified != admission or verified['compatible'] is not True
                or result.get(record_key + '_runtime_admission') != admission):
              raise ValueError('Runtime admission evidence differs from worker measurement')
          records[record_key], monitors[record_key] = record, monitor
          # Metadata only; the temporary directory still owns all cache/plan bytes.
          result.update(study=study, monitors=dict(monitors))
          result[record_key] = record
          result['phase'] = record_key + '_complete'
          result[record_key + '_host_memory_after_worker_exit'] = memory_attribution()
          save_private_report(report_path, result)
        if save_cold_only:
          result['phase'] = 'checkpoint_save'
          if not (lease.allowed() and unchanged() and disk_ok() and available() >= RUNTIME_FLOOR
                  and live() is True and lease.allowed() and unchanged()):
            raise RuntimeError('Cold checkpoint final guard denied')
          digest = save_cold_checkpoint(base, seed_path, study, records['cold'], monitors['cold'],
                                        installation, folder, host_memory={
                                          'before': result['host_memory_before'],
                                          'after_worker_exit': result['cold_host_memory_after_worker_exit']})
          result.update(state='candidate_cold_checkpoint_saved', phase='cold_checkpoint_saved',
                        checkpoint_receipt_sha256=digest, warm_build_attempted=False, cold_rebuilt=True)
        elif verify_parity:
          result['phase'] = 'parity_comparison'
          receipt = records['precision_probe' if precision_probe else 'warm'].get('parity')
          passed = parity.validate_receipt(receipt)
          result['candidate_parity'] = receipt
          result['monitor_scope'] = ('historical_strong_probe_no_new_inference' if resume_strong is not None else
                                     'fresh_precision_build_and_synthetic_cpu_gpu_execution' if precision_probe
                                     else 'warm_build_and_synthetic_cpu_gpu_execution')
          if not passed:
            raise ValueError('Candidate numerical comparison failed; no retry or activation')
          result['state'] = 'candidate_precision_probe_complete' if precision_probe else 'candidate_parity_complete'
        else:
          result['phase'] = 'comparison'
          comparison = study_cache.compare_pair(study, records['cold'], records['warm'],
                                                 monitors['cold'], monitors['warm'])
          if resume_cold is not None:
            comparison.update(scope='single_candidate_split_session', same_session=False,
                              same_boot=result['same_boot'], controlled_performance_comparison=False)
          result.update(state='candidate_cache_pair_complete', comparison=comparison)
          if sibling:
            # Warm monitoring includes inference, so do not credit the cache for time or memory deltas.
            result['comparison'] = {'exact_seed_accepted': True, 'controlled_performance_comparison': False,
                                    'tactic_hits_measured': False}
            result['phase'] = 'parity_comparison'
            receipt = records['warm'].get('parity')
            result['candidate_parity'] = receipt
            if not parity.validate_receipt(receipt, sibling=study['candidate']):
              raise ValueError('Candidate numerical comparison failed; no retry or activation')
            result['monitor_scope'] = ('historical_pair_no_new_inference' if prior_pair is not None
                                       else 'cold_build_then_warm_build_and_synthetic_cpu_gpu_execution')
            result['state'] = 'candidate_parity_complete'
    except Exception as error:
      result.update(state='failed', error=f'{type(error).__name__}: {error}'[:600])
      result.setdefault('failure_code', result['phase'] + '_failed')
    finally:
      lease_valid = lease.allowed()
      stopped = lease.close()
    if result['state'] in ('candidate_cache_pair_complete', 'candidate_cold_checkpoint_saved',
                           'candidate_parity_complete', 'candidate_precision_probe_complete'):
      cold_saved = result['state'] == 'candidate_cold_checkpoint_saved'
      result['phase'] = 'final_guard'
      try:
        if not (lease_valid and stopped and unchanged() and live() is True
                and available() >= RUNTIME_FLOOR and disk_ok()):
          raise RuntimeError('Final live guard or resource check failed')
        result['phase'] = 'cold_checkpoint_saved' if cold_saved else 'complete'
        if verify_parity or sibling:
          result['gpu_parity_verified'] = True
        if precision_probe:
          result['precision_probe_completed'] = True
      except Exception as error:
        result.update(state='failed', gpu_parity_verified=False, failure_code='final_guard_failed',
                      error=f'{type(error).__name__}: {error}'[:600])
        result.pop('comparison', None)
        if cold_saved:
          # Only the checkpoint just created under this trial's exclusive lock.
          # Never remove a preexisting checkpoint during a resume or failed admission.
          result.pop('checkpoint_receipt_sha256', None)
          shutil.rmtree(base / COLD_CHECKPOINT)
          sync_directory(base)
    result['host_memory_final'] = memory_attribution()
    try:
      save_private_report(report_path, result)
      if suite and progress is not None:
        # Last recorded result only. Never use this projection as checkpoint evidence.
        passed, reused = progress
        complete = result['phase'] == 'complete' and result['gpu_parity_verified'] is True
        projection = {'suite': suite[0], 'source_commit': suite[1]['source_commit'],
                      'last_index': index, 'phase': result['phase'], 'failure_code': result.get('failure_code'),
                      'passed_indices': passed + ([index] if complete else []),
                      'reused_indices': reused + ([index] if complete and (resume_strong or prior_pair) else [])}
        if complete or result['phase'] == 'parity_comparison':
          from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
          receipt = result.get('candidate_parity')
          try:
            parity.validate_receipt(receipt, sibling=study['candidate'] if sibling else None)
          except (ValueError, TypeError, KeyError):
            pass
          else:
            projection['last_max_abs_errors'] = {key: max(case['max_abs_errors'][key] for case in receipt['cases'].values())
                for key in ('gpu_vs_cpu', 'gpu_vs_oracle', 'cpu_vs_oracle')}
        try:
          save_private_report(cache / 'nexo-n16-last-reviewed.json', projection)
        except (OSError, ValueError):
          print('Candidate ZIP summary unavailable; private report retained', file=sys.stderr, flush=True)
    except (OSError, ValueError) as error:
      if precision_probe:
        result['precision_probe_completed'] = False
      result.update(state='failed', gpu_parity_verified=False, report_persistence_failed=True,
                    report_error=f'{type(error).__name__}: {error}'[:600])
      result.setdefault('failure_code', 'report_persistence_failed')
      result.pop('comparison', None)
    return result


def run_reviewed_suite(guard, root, data, folder, receipt, *, confirm_disconnected, resume_strong=None, resume_passed=None):
  """One explicit disconnected run. No retries or reuse of untrusted past successes."""
  from openpilot.tools.jetson.nexo_n16_candidate_transfer import REVIEWED_PIN, REVIEWED_INDICES
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  if confirm_disconnected is not True or not study_cache.valid_sha(receipt):
    raise ValueError('Disconnected confirmation and approved cold receipt SHA256 required')
  release = (root / 'current').resolve(strict=True)
  identity = install_identity(release, (root / 'updates/nexo-ncm.json').read_bytes())
  run_id = os.urandom(12).hex()
  summary = {'state': 'failed', 'suite': run_id, 'passed_indices': [], 'reports': {},
             'vehicle_control_enabled': False, 'production_activation_allowed': False,
             'full_model_equivalence_verified': False}
  expected_runtime = None
  strong_pin = None
  siblings = [i for i in REVIEWED_INDICES if i != 114]
  pins = resume_passed.split(',') if resume_passed is not None else []
  if pins:
    import re
    if (not resume_strong or len(pins) > len(siblings)
        or any(not re.fullmatch(rf'{i}:[0-9a-f]{{24}}:[0-9a-f]{{64}}', token) for i, token in zip(siblings[:len(pins)], pins, strict=True))):
      raise ValueError('Expected a contiguous reviewed prefix after 114')
  approved = dict(zip(siblings[:len(pins)], pins, strict=True))
  summary['passed_pair_pins'] = []
  if resume_strong is not None:
    summary['resume_requested'] = True
  for index in (114, *siblings):
    print(f'Offline candidate {index} ({len(summary["passed_indices"]) + 1}/{len(REVIEWED_INDICES)})',
          file=sys.stderr, flush=True)
    first = index == 114
    result = run_pair(guard, root, data, folder, REVIEWED_PIN, index,
                      confirm_disconnected=confirm_disconnected, resume_cold=receipt if first else None,
                      verify_parity=first, precision_probe=strong.MODE if first else False,
                      suite=(run_id, identity), resume_strong=resume_strong if first else None,
                      expected_runtime=expected_runtime, prior_pair=approved.get(index), strong_pin=strong_pin,
                      progress=(summary['passed_indices'], summary.get('reused_indices', [])))
    summary['reports'][index] = result['private_report']
    expected = 'candidate_precision_probe_complete' if first else 'candidate_parity_complete'
    if (result['state'] != expected or result['phase'] != 'complete'
        or result['candidate_index'] != index or result['gpu_parity_verified'] is not True
        or result['inventory_sha256'] != REVIEWED_PIN or result['production_activation_allowed'] is not False
        or result['vehicle_control_enabled'] is not False):
      summary.update(stopped_at=index, phase=result.get('phase'), failure_code=result.get('failure_code'),
                     error=result.get('worker_error') or result.get('error'),
                     failed_cases=result.get('candidate_parity', {}).get('failed_cases'))
      if 'entry_reserve' in result:
        summary['entry_reserve'] = result['entry_reserve']
      return summary
    row = result['study']['candidate']
    evidence = result['candidate_parity']
    if (row['index'] != index or not parity.validate_receipt(evidence, sibling=None if first else row)
        or evidence.get('device_input_readback_verified') is not True):
      raise ValueError('Missing complete candidate evidence')
    if first:
      if (result['precision_probe_completed'] is not True or result['precision_profile'] != strong.PROFILE_ID
          or result['checkpoint_receipt_sha256'] != receipt or evidence != result['precision_probe']['parity']):
        raise ValueError('Missing reviewed strong probe')
      strong.validate_probe_record(result['precision_probe'], result['cold']['output_seed'])
      if resume_strong is None:
        # Publish a pin only after the final guard. Retain this console output independently.
        summary['strong_evidence_sha256'] = strong_digest(run_id, identity['source_commit'], receipt, evidence)
        print(json.dumps({'strong_suite': run_id, 'strong_evidence_sha256': summary['strong_evidence_sha256']}), flush=True)
      else:
        if result.get('reused_strong_suite') != resume_strong[0]:
          raise ValueError('Previous strong probe was not revalidated')
        summary['reused_indices'] = [114]
        print('114: verified prior evidence only, no new inference', file=sys.stderr, flush=True)
      strong_pin = resume_strong[1] if resume_strong else summary['strong_evidence_sha256']
      expected_runtime = result['precision_probe_runtime_admission']['actual_runtime']
    else:
      if index in approved:
        if result.get('reused_pair_suite') != approved[index].split(':')[1]:
          raise ValueError('Previous pair not revalidated')
        summary['reused_indices'].append(index)
      summary['passed_pair_pins'].append(approved[index] if index in approved else pair_pin(run_id, result))
      print(json.dumps({'resume_passed': ','.join(summary['passed_pair_pins'])}), flush=True)
    summary['passed_indices'].append(index)
    print(json.dumps({'index': index, 'cases': evidence['cases'], 'synchronized_run_us': evidence['synchronized_run_us'],
                      'report': result['private_report']}), flush=True)
  summary['state'] = 'isolated_operator_suite_complete'
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-ssh', required=True)
  parser.add_argument('--identity-file')
  parser.add_argument('--input', required=True, help='Private input-* directory on protected DATA')
  parser.add_argument('--inventory-sha256', required=True)
  parser.add_argument('--index', required=True, type=int)
  group = parser.add_mutually_exclusive_group()
  group.add_argument('--save-cold-only', action='store_true', help='Explicitly save one private cold checkpoint')
  group.add_argument('--resume-cold', metavar='RECEIPT_SHA256', help='Explicit warm-only resume of pinned local cold checkpoint')
  parser.add_argument('--verify-parity', action='store_true', help='Private candidate 114 warm-only synthetic parity')
  precision_group = parser.add_mutually_exclusive_group()
  precision_group.add_argument('--probe-strong-fp32', action='store_true',
                               help='Explicit strongly typed Cast/MatMul diagnostic; requires --verify-parity')
  precision_group.add_argument('--probe-fp32-matmul', action='store_true',
                      help='Explicit fresh-cache candidate 114 FP32 MatMul precision study; requires --verify-parity')
  parser.add_argument('--confirm-disconnected', action='store_true')
  parser.add_argument('--reviewed-suite', action='store_true',
                      help='Only after 114 strong parity, run 11 isolated cold/warm and accuracy checks')
  parser.add_argument('--resume-strong', nargs=2, metavar=('SUITE_ID', 'EVIDENCE_SHA256'),
                      help='Revalidate a previously observed 114 success. Never retry or rebuild on mismatch.')
  parser.add_argument('--resume-passed', metavar='PINS',
                      help='Revalidate console-pinned consecutive sibling successes, then start at the first missing candidate')
  args = parser.parse_args()
  if args.resume_passed is not None and not args.resume_strong:
    parser.error('--resume-passed requires --resume-strong')
  if args.resume_strong and not args.reviewed_suite:
    parser.error('--resume-strong requires --reviewed-suite')
  if args.reviewed_suite:
    from openpilot.tools.jetson.nexo_n16_candidate_transfer import REVIEWED_PIN
    if not (args.verify_parity and args.probe_strong_fp32 and args.resume_cold and args.index == 114
            and args.inventory_sha256 == REVIEWED_PIN and args.confirm_disconnected):
      parser.error('Reviewed suite requires pinned, disconnected 114 strong parity with cold receipt')
  from openpilot.tools.jetson.protected_install import ROOT, DATA
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  def interrupt(signum, _frame):
    raise InterruptedError(f'Private candidate supervisor interrupted: {signum}')
  previous = signal.signal(signal.SIGTERM, interrupt)
  try:
    if args.reviewed_suite:
      result = run_reviewed_suite(CommaGuard(args.comma_ssh, args.identity_file, ROOT), ROOT, DATA,
                                  args.input, args.resume_cold, confirm_disconnected=args.confirm_disconnected,
                                  resume_strong=args.resume_strong, resume_passed=args.resume_passed)
      print(json.dumps(result, ensure_ascii=False, indent=2))
      return 0 if result['state'] == 'isolated_operator_suite_complete' else 1
    result = run_pair(CommaGuard(args.comma_ssh, args.identity_file, ROOT), ROOT, DATA,
                      args.input, args.inventory_sha256, args.index, confirm_disconnected=args.confirm_disconnected,
                      save_cold_only=args.save_cold_only, resume_cold=args.resume_cold,
                      verify_parity=args.verify_parity,
                      precision_probe='strong_explicit_fp32' if args.probe_strong_fp32 else args.probe_fp32_matmul)
  finally:
    signal.signal(signal.SIGTERM, previous)
  print(json.dumps(result, ensure_ascii=False, indent=2))
  return 0 if result['state'] in ('candidate_cache_pair_complete', 'candidate_cold_checkpoint_saved',
                                  'candidate_parity_complete', 'candidate_precision_probe_complete') else 1


if __name__ == '__main__':
  raise SystemExit(main())
