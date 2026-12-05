"""Explicit isolated Tinygrad CUDA arithmetic smoke test; never a driving model."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time

from openpilot.tools.jetson.comma_research_audit import TINYGRAD_COMMIT, safety
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, save_json
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR

ROOT = Path('/opt/carrot-jetlink')
LAB_NAME = 'nexo-comma-research'
RECEIPT = 'nexo-comma-tinygrad-smoke.json'
DISK_RESERVE = 4 * 1024**3
ARCHIVE_LIMIT = 128 * 1024**2
TIME_LIMIT = 180

# Fixed code, fixed small arrays, no ONNX, pickle, camera or vehicle inputs.
WORKER = r"""
import json, math, sys, time
from pathlib import Path
if sys.version_info < (3, 11):
  raise RuntimeError('Pinned Tinygrad requires Python >=3.11')
sys.path.insert(0, sys.argv[1])
import tinygrad
from tinygrad import Tensor, Device, dtypes
if not Path(tinygrad.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()):
  raise RuntimeError('Unexpected Tinygrad source')
times = []
for index in range(13):
  values = [float((i % 97) - 48 + index) for i in range(4096)]
  expected = [v * 2 + 3 for v in values]
  started = time.perf_counter()
  x = Tensor(values, device='CUDA', dtype=dtypes.float32)
  y = (x * 2 + 3).realize()
  if y.device != 'CUDA':
    raise RuntimeError('CUDA device required; no fallback')
  actual = y.data().tolist()
  Device['CUDA'].synchronize()
  elapsed = (time.perf_counter() - started) * 1000
  if actual != expected or not math.isfinite(elapsed):
    raise RuntimeError('Synthetic CPU reference mismatch')
  if index >= 3:
    times.append(elapsed)
print(json.dumps({'device': 'CUDA', 'python': list(sys.version_info[:3]),
                  'elements': 4096, 'warmups': 3, 'samples': 10,
                  'cpu_reference_match': True, 'mean_ms': sum(times)/len(times),
                  'max_ms': max(times), 'min_ms': min(times)}))
"""


def inventory(root=ROOT):
  lab = root / 'cache' / LAB_NAME
  candidates = [lab / 'python/bin/python3.11', *[Path('/usr/bin') / f'python3.{n}' for n in range(11, 15)]]
  return {'pinned_tinygrad_commit': TINYGRAD_COMMIT, 'required_python': '>=3.11',
          'operating_python': list(sys.version_info[:3]),
          'interpreter_candidates': [{'path': str(p), 'present': p.is_file() and os.access(p, os.X_OK)}
                                     for p in candidates],
          'local_source_checkout_present': (lab / 'tinygrad-source/.git').exists(),
          'installation_attempted': False, 'cuda_arithmetic_verified': False, **safety()}


def child_environment(stage):
  # Do not inherit DEV, GPU mock flags, Python path, compiler overrides or tokens.
  env = {'PATH': '/usr/local/cuda/bin:/usr/bin:/bin', 'HOME': str(stage),
         'XDG_CACHE_HOME': str(stage / 'cache'), 'TMPDIR': str(stage),
         'LANG': 'C.UTF-8', 'DEV': 'CUDA', 'CACHELEVEL': '0',
         'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null',
         'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_TERMINAL_PROMPT': '0'}
  return env


def extract_source(archive, stage):
  if archive.stat().st_size > ARCHIVE_LIMIT:
    raise ValueError('Pinned source archive exceeds bound')
  total = count = 0
  with tarfile.open(archive, 'r:') as source:
    for entry in source:
      name = Path(entry.name)
      count += 1
      total += entry.size
      if (count > 4096 or total > ARCHIVE_LIMIT or name.is_absolute() or not name.parts
          or name.parts[0] != 'tinygrad' or '..' in name.parts or not (entry.isfile() or entry.isdir())):
        raise ValueError('Unsafe source archive entry')
      target = stage / name
      if entry.isdir():
        target.mkdir(parents=True, exist_ok=True)
      else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.extractfile(entry) as incoming, target.open('xb') as outgoing:
          shutil.copyfileobj(incoming, outgoing, length=1024**2)
  if not (stage / 'tinygrad/__init__.py').is_file():
    raise ValueError('Pinned source incomplete')


def run_child(command, output, stage, check, *, max_bytes=ARCHIVE_LIMIT):
  check()
  error_path = stage / (output.name + '.stderr')
  with output.open('xb') as stream, error_path.open('xb') as errors:
    process = subprocess.Popen(command, cwd=stage, env=child_environment(stage),
                               stdout=stream, stderr=errors, start_new_session=True)
    try:
      while True:
        check()
        if stream.tell() > max_bytes or errors.tell() > 1024**2:
          raise RuntimeError('Child output budget exceeded')
        code = process.poll()
        if code is not None:
          if code:
            with error_path.open('rb') as details:
              details.seek(max(0, errors.tell() - 600))
              tail = details.read(600).decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'Child failed with exit {code}: {tail}')
          return
        time.sleep(.2)
    finally:
      if process.poll() is None:
        try:
          os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        process.wait(timeout=5)


def probe(root, guard):
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  cache = root / 'cache'
  lab = cache / LAB_NAME
  if cache.is_symlink() or lab.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe research directory')
  lab.mkdir(mode=0o700, exist_ok=True)
  config = root / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  settings = json.loads(original)
  if settings.get('display_only') is not True or settings.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM installation required')
  release = (root / 'current').resolve(strict=True)
  deadline = time.monotonic() + TIME_LIMIT
  minimum = START_MIN
  last_remote = 0.0
  result = {'state': 'failed', 'scope': 'synthetic_arithmetic_only', 'pinned_tinygrad_commit': TINYGRAD_COMMIT,
            'cuda_arithmetic_verified': False, 'whole_model_verified': False, **safety()}

  def check():
    nonlocal minimum, last_remote
    available = meminfo_bytes().get('MemAvailable_bytes', 0)
    minimum = min(minimum, available)
    if (available < RUNTIME_FLOOR or shutil.disk_usage(cache).free < DISK_RESERVE
        or time.monotonic() >= deadline or config.read_bytes() != original
        or (root / 'current').resolve() != release):
      raise RuntimeError('Memory, disk, deadline or installation guard stopped research')
    if time.monotonic() - last_remote >= 1:
      if guard.live_state() is not True:
        raise RuntimeError('Offroad guard stopped research')
      last_remote = time.monotonic()

  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      available = meminfo_bytes().get('MemAvailable_bytes', 0)
      minimum = available
      if available < START_MIN:
        raise RuntimeError('6.5 GiB initial memory reserve required')
      check()
      candidates = inventory(root)['interpreter_candidates']
      python = next((p['path'] for p in candidates if p['present']), None)
      if python is None:
        result['state'] = 'blocked_python_311_required'
        raise RuntimeError('Pinned Tinygrad 0.14.0 requires separately provisioned Python >=3.11')
      source = lab / 'tinygrad-source'
      if source.is_symlink() or not (source / '.git').is_dir() or (source / '.git').is_symlink():
        result['state'] = 'blocked_pinned_source_required'
        raise RuntimeError('Prepare the pinned upstream checkout in the private DATA directory')
      with tempfile.TemporaryDirectory(prefix='smoke-', dir=lab) as temp:
        stage = Path(temp)
        archive = stage / 'source.tar'
        run_child(['/usr/bin/git', '-C', str(source), 'archive', '--format=tar',
                   TINYGRAD_COMMIT, 'tinygrad'], archive, stage, check)
        extract_source(archive, stage)
        check()
        report = stage / 'worker.json'
        run_child([python, '-I', '-B', '-S', '-c', WORKER, str(stage)], report, stage, check, max_bytes=16384)
        value = json.loads(report.read_text())
        if (value.get('device') != 'CUDA' or value.get('cpu_reference_match') is not True
            or value.get('samples') != 10 or value.get('elements') != 4096):
          raise ValueError('Incomplete CUDA smoke evidence')
        check()
        result.update(state='synthetic_cuda_passed', cuda_arithmetic_verified=True, arithmetic=value)
    except Exception as error:
      result['error'] = str(error)[:400]
    result['minimum_available_bytes'] = minimum
    result['after_cleanup_available_bytes'] = meminfo_bytes().get('MemAvailable_bytes')
    save_json(cache / RECEIPT, result)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run', action='store_true', help='Explicit disconnected lab arithmetic only')
  parser.add_argument('--comma-ssh')
  parser.add_argument('--identity-file')
  args = parser.parse_args()
  if args.run:
    if not args.comma_ssh:
      parser.error('--run requires the existing Comma SSH guard')
    from openpilot.tools.jetson.ssh_preflight import CommaGuard
    result = probe(ROOT, CommaGuard(args.comma_ssh, args.identity_file, ROOT))
  else:
    result = inventory()
  print(json.dumps(result, indent=2))
  return 0 if not args.run or result['cuda_arithmetic_verified'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
