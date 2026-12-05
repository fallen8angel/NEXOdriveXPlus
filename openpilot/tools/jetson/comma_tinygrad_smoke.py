"""Explicit isolated Tinygrad CUDA arithmetic smoke test; never a driving model."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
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
CLANG_RECEIPT = 'nexo-comma-tinygrad-host-clang-smoke.json'
DISK_RESERVE = 4 * 1024**3
ARCHIVE_LIMIT = 128 * 1024**2
TIME_LIMIT = 180
STDERR_TAIL_BYTES = 6144
COMPILER_PROFILES = ('upstream-default', 'host-clang')
TOOL_PATH = '/usr/local/cuda/bin:/usr/bin:/bin'

# Fixed code, fixed small arrays, no ONNX, pickle, camera or vehicle inputs.
WORKER = r"""
import json, math, sys, time
from pathlib import Path
def mapped_libraries():
  return sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                 if '/libLLVM' in line or '/libcuda.so' in line or '/libnvrtc.so' in line})[:32]
def exception_report(kind, value, traceback):
  try:
    print('failure_mapped_libraries='+json.dumps(mapped_libraries()), file=sys.stderr, flush=True)
  finally:
    sys.__excepthook__(kind, value, traceback)
sys.excepthook = exception_report
print('phase=import', file=sys.stderr, flush=True)
if sys.version_info < (3, 11):
  raise RuntimeError('Pinned Tinygrad requires Python >=3.11')
sys.path.insert(0, sys.argv[1])
import tinygrad
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import HCQ_RUNTIME_DEV, DEV
print('host_target='+str(HCQ_RUNTIME_DEV)+' targets='+str(DEV), file=sys.stderr, flush=True)
if not Path(tinygrad.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()):
  raise RuntimeError('Unexpected Tinygrad source')
print('phase=host_renderer', file=sys.stderr, flush=True)
host_renderer = type(Device.renderer_for('CPU', HCQ_RUNTIME_DEV)).__name__
if sys.argv[2] == 'host-clang' and host_renderer != 'ClangRenderer':
  raise RuntimeError('Explicit Clang host renderer not selected')
print('host_renderer='+host_renderer, file=sys.stderr, flush=True)
print('phase=cuda_device', file=sys.stderr, flush=True)
gpu = Device['CUDA']
gpu_renderer = type(gpu.renderer).__name__
print('gpu_renderer='+gpu_renderer+' arch='+str(gpu.arch), file=sys.stderr, flush=True)
# A diagnostic snapshot only; maps may omit libraries loaded later.
print('mapped_libraries='+json.dumps(mapped_libraries()), file=sys.stderr, flush=True)
times = []
for index in range(13):
  values = [float((i % 97) - 48 + index) for i in range(4096)]
  expected = [v * 2 + 3 for v in values]
  started = time.perf_counter()
  if index == 0: print('phase=first_tensor', file=sys.stderr, flush=True)
  x = Tensor(values, device='CUDA', dtype=dtypes.float32)
  if index == 0: print('phase=first_realize', file=sys.stderr, flush=True)
  y = (x * 2 + 3).realize()
  if y.device != 'CUDA':
    raise RuntimeError('CUDA device required; no fallback')
  if index == 0: print('phase=first_readback', file=sys.stderr, flush=True)
  actual = y.data().tolist()
  gpu.synchronize()
  elapsed = (time.perf_counter() - started) * 1000
  if actual != expected or not math.isfinite(elapsed):
    raise RuntimeError('Synthetic CPU reference mismatch')
  if index >= 3:
    times.append(elapsed)
print(json.dumps({'device': 'CUDA', 'python': list(sys.version_info[:3]),
                  'elements': 4096, 'warmups': 3, 'samples': 10,
                  'compiler_profile': sys.argv[2], 'host_renderer': host_renderer,
                  'gpu_renderer': gpu_renderer, 'gpu_arch': gpu.arch, 'mapped_libraries': mapped_libraries(),
                  'cpu_reference_match': True, 'mean_ms': sum(times)/len(times),
                  'max_ms': max(times), 'min_ms': min(times)}))
"""


def compiler_inventory():
  """Read-only discovery; does not load any compiler or GPU libraries."""
  paths = set()
  for directory in (Path('/usr/lib/aarch64-linux-gnu'), Path('/lib/aarch64-linux-gnu'),
                    Path('/usr/lib'), Path('/usr/local/lib'), Path('/usr/local/cuda/lib64')):
    for pattern in ('libLLVM*.so*', 'libtcc*.so*', 'libnvrtc.so*', 'libcuda.so*'):
      paths.update(str(p) for p in directory.glob(pattern) if p.is_file())
  tools = {name: shutil.which(name, path=TOOL_PATH) for name in
           ('clang', 'clang-14', 'clang-15', 'clang-16', 'clang-17', 'clang-18',
            'clang-19', 'clang-20', 'clang-21', 'llvm-config', 'nvcc')}
  return {'scope': 'static_paths_only', 'compiler_executables': tools,
          'library_candidates': sorted(paths)[:100], 'compiler_compatibility_verified': False}


def inventory(root=ROOT):
  lab = root / 'cache' / LAB_NAME
  candidates = [lab / 'python/bin/python3.11', *[Path('/usr/bin') / f'python3.{n}' for n in range(11, 15)]]
  return {'pinned_tinygrad_commit': TINYGRAD_COMMIT, 'required_python': '>=3.11',
          'operating_python': list(sys.version_info[:3]),
          'interpreter_candidates': [{'path': str(p), 'present': p.is_file() and os.access(p, os.X_OK)}
                                     for p in candidates],
          'local_source_checkout_present': (lab / 'tinygrad-source/.git').exists(),
          'installation_attempted': False, 'cuda_arithmetic_verified': False,
          'compiler_inventory': compiler_inventory(), **safety()}


def child_environment(stage, *, profile='upstream-default', clang=None):
  # Do not inherit DEV, GPU mock flags, Python path, compiler overrides or tokens.
  if profile not in COMPILER_PROFILES:
    raise ValueError('Unknown compiler profile')
  env = {'PATH': TOOL_PATH, 'HOME': str(stage),
         'XDG_CACHE_HOME': str(stage / 'cache'), 'TMPDIR': str(stage),
         'LANG': 'C.UTF-8', 'DEV': 'CUDA', 'CACHELEVEL': '0',
         'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null',
         'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_TERMINAL_PROMPT': '0'}
  if profile == 'host-clang':
    if not clang or clang not in compiler_inventory()['compiler_executables'].values():
      raise ValueError('Reviewed local Clang executable required')
    env.update(DEV='CUDA;CPU:CLANG', HCQ_RUNTIME_DEV='CPU:CLANG', CC=clang)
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


class ChildFailure(RuntimeError):
  def __init__(self, code, tail):
    self.code, self.stderr_tail = code, tail
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    detail = next((line for line in reversed(lines) if any(k in line for k in ('Error:', 'Exception:'))), lines[-1] if lines else 'no stderr')
    super().__init__(f'Child failed with exit {code}: {detail}')


def stderr_tail(path):
  with path.open('rb') as source:
    source.seek(max(0, path.stat().st_size - STDERR_TAIL_BYTES))
    return source.read(STDERR_TAIL_BYTES).decode('utf-8', errors='replace').strip()


def run_child(command, output, stage, check, *, max_bytes=ARCHIVE_LIMIT, profile='upstream-default', clang=None):
  check()
  error_path = stage / (output.name + '.stderr')
  with output.open('xb') as stream, error_path.open('xb') as errors:
    process = subprocess.Popen(command, cwd=stage, env=child_environment(stage, profile=profile, clang=clang),
                               stdout=stream, stderr=errors, start_new_session=True)
    try:
      while True:
        check()
        if output.stat().st_size > max_bytes or error_path.stat().st_size > 1024**2:
          raise RuntimeError('Child output budget exceeded')
        code = process.poll()
        if code is not None:
          if code:
            raise ChildFailure(code, stderr_tail(error_path))
          return
        time.sleep(.2)
    finally:
      if process.poll() is None:
        try:
          os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        process.wait(timeout=5)


def probe(root, guard, *, profile='upstream-default', neural=False):
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson import comma_tinygrad_neural as neural_ops
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  if neural and profile != 'host-clang':
    raise ValueError('Neural test requires explicit host-clang profile')
  if profile not in COMPILER_PROFILES:
    raise ValueError('Unknown compiler profile')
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
  deadline = time.monotonic() + (300 if neural else TIME_LIMIT)
  minimum = START_MIN
  last_remote = 0.0
  result = {'state': 'failed', 'scope': 'synthetic_neural_ops_only' if neural else 'synthetic_arithmetic_only', 'pinned_tinygrad_commit': TINYGRAD_COMMIT,
            'cuda_arithmetic_verified': False, 'whole_model_verified': False,
            'compiler_profile': profile, **safety()}

  if neural:
    result['neural_ops_verified'] = False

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
      if neural:
        baseline = read_report(cache / CLANG_RECEIPT)
        if not valid_clang_baseline(baseline):
          result['state'] = 'blocked_clang_baseline_required'
          raise RuntimeError('Successful local Clang CUDA arithmetic receipt required')
        result['baseline_arithmetic_mean_ms'] = baseline['arithmetic']['mean_ms']
      observed = inventory(root)
      result['compiler_inventory'] = observed['compiler_inventory']
      candidates = observed['interpreter_candidates']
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
        clang = None
        if profile == 'host-clang':
          tools = observed['compiler_inventory']['compiler_executables']
          clang = next((tools[name] for name in ('clang', 'clang-21', 'clang-20', 'clang-19', 'clang-18',
                                                'clang-17', 'clang-16', 'clang-15', 'clang-14') if tools[name]), None)
          if clang is None:
            result['state'] = 'blocked_clang_missing'
            raise RuntimeError('No supported local Clang found; no automatic installation')
          version = stage / 'clang-version.txt'
          run_child([clang, '--version'], version, stage, check, max_bytes=8192)
          result['clang_version'] = version.read_text(errors='replace')[:600]
        if neural:
          (stage / 'neural_reference.py').write_bytes(Path(neural_ops.__file__).read_bytes())
        report = stage / 'worker.json'
        run_child([python, '-I', '-B', '-S', '-c', neural_ops.WORKER if neural else WORKER, str(stage), profile], report, stage, check,
                  max_bytes=16384, profile=profile, clang=clang)
        result['worker_stderr_tail'] = stderr_tail(stage / 'worker.json.stderr')
        value = json.loads(report.read_text())
        if neural:
          if not neural_ops.valid_report(value):
            raise ValueError('Incomplete neural operation evidence')
          check()
          passed = all(row['outside_tolerance'] == 0 for row in value['cases'])
          result.update(state='synthetic_neural_ops_passed' if passed else 'synthetic_neural_ops_mismatch',
                        neural_ops_verified=passed, neural_operations=value)
        elif (value.get('device') != 'CUDA' or value.get('cpu_reference_match') is not True
            or value.get('samples') != 10 or value.get('elements') != 4096
            or value.get('compiler_profile') != profile
            or (profile == 'host-clang' and value.get('host_renderer') != 'ClangRenderer')):
          raise ValueError('Incomplete CUDA smoke evidence')
        if not neural:
          check()
          result.update(state='synthetic_cuda_passed', cuda_arithmetic_verified=True, arithmetic=value)
    except Exception as error:
      result['error'] = str(error)[:800]
      if isinstance(error, ChildFailure):
        result['worker_exit_code'] = error.code
        result['worker_stderr_tail'] = error.stderr_tail
    result['minimum_available_bytes'] = minimum
    result['after_cleanup_available_bytes'] = meminfo_bytes().get('MemAvailable_bytes')
    save_json(cache / (neural_ops.RECEIPT if neural else CLANG_RECEIPT if profile == 'host-clang' else RECEIPT), result)
  return result


def valid_clang_baseline(value):
  if not isinstance(value, dict) or value.get('state') != 'synthetic_cuda_passed':
    return False
  if (value.get('scope') != 'synthetic_arithmetic_only' or value.get('pinned_tinygrad_commit') != TINYGRAD_COMMIT
      or value.get('compiler_profile') != 'host-clang' or value.get('cuda_arithmetic_verified') is not True
      or any(value.get(k) is not False for k in ('production_activation_allowed', 'vehicle_control_enabled',
                                                  'production_engine_published', 'whole_model_verified',
                                                  'gpu_inference_verified', 'gpu_parity_verified'))):
    return False
  row = value.get('arithmetic')
  if not isinstance(row, dict):
    return False
  mean = row.get('mean_ms')
  return (row.get('device') == 'CUDA' and row.get('host_renderer') == 'ClangRenderer'
          and row.get('gpu_renderer') == 'CUDARenderer' and row.get('gpu_arch') == 'sm_87'
          and row.get('cpu_reference_match') is True and row.get('samples') == 10
          and row.get('elements') == 4096 and type(mean) in (int, float) and math.isfinite(mean) and mean >= 0)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--run', action='store_true', help='Explicit disconnected lab arithmetic only')
  parser.add_argument('--host-clang', action='store_true', help='Explicit alternate CPU host compiler; GPU remains CUDA')
  parser.add_argument('--neural-ops', action='store_true', help='Fixed synthetic matmul/conv2d precision tests; requires successful Clang receipt')
  parser.add_argument('--comma-ssh')
  parser.add_argument('--identity-file')
  args = parser.parse_args()
  if args.neural_ops and not (args.run and args.host_clang):
    parser.error('--neural-ops requires --run --host-clang')
  if args.host_clang and not args.run:
    parser.error('--host-clang requires --run')
  if args.run:
    if not args.comma_ssh:
      parser.error('--run requires the existing Comma SSH guard')
    from openpilot.tools.jetson.ssh_preflight import CommaGuard
    result = probe(ROOT, CommaGuard(args.comma_ssh, args.identity_file, ROOT),
                   profile='host-clang' if args.host_clang else 'upstream-default', neural=args.neural_ops)
  else:
    result = inventory()
  print(json.dumps(result, indent=2))
  return 0 if not args.run or result.get('neural_ops_verified' if args.neural_ops else 'cuda_arithmetic_verified') else 1


if __name__ == '__main__':
  raise SystemExit(main())
