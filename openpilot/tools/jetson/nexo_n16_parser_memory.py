"""Offline parser-only heap experiment; never builds, loads or publishes a plan."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes


def _text(path):
  try:
    with Path(path).open('rb') as stream:
      return stream.read(4096).decode('utf-8', errors='replace').replace('\x00', ' ').strip()
  except OSError:
    return None


def host_fingerprint():
  """Read-only hints for comparing a candidate build host; not a compatibility certificate."""
  # The boot display also uses trim_glibc_heap. Keep package inspection off its path.
  import platform
  import subprocess
  from importlib.metadata import version, PackageNotFoundError

  packages = {}
  for name in ('tensorrt', 'tensorrt-cu12', 'onnx', 'numpy'):
    try:
      packages[name] = version(name)
    except PackageNotFoundError:
      packages[name] = None
  system_packages = {}
  for name in ('nvidia-l4t-core', 'nvidia-jetpack', 'libnvinfer10', 'libnvonnxparsers10',
               'cuda-cudart-12-6', 'cuda-cudart-12-2'):
    try:
      query = subprocess.run(['dpkg-query', '-W', '-f=${db:Status-Status} ${Version}', name],
                             capture_output=True, text=True, timeout=2, check=False)
      status, _, value = query.stdout.strip().partition(' ')
      system_packages[name] = value if query.returncode == 0 and status == 'installed' and value else None
    except (OSError, subprocess.TimeoutExpired):
      system_packages[name] = None
  return {'machine': platform.machine(), 'kernel': platform.release(),
          'libc': list(platform.libc_ver()),
          'device_model': _text('/proc/device-tree/model'),
          'device_compatible': _text('/proc/device-tree/compatible'),
          'l4t': _text('/etc/nv_tegra_release'),
          'cuda_version': _text('/usr/local/cuda/version.json'),
          'python_packages': packages, 'system_packages': system_packages,
          'memory': meminfo_bytes(),
          'engine_transfer_approved': False}


def process_snapshot():
  fields = meminfo_bytes(Path('/proc/self/status'), ('VmRSS', 'RssAnon', 'RssFile', 'VmSwap'))
  fields.update(meminfo_bytes(fields=('MemAvailable', 'CmaFree', 'Shmem', 'Cached', 'SReclaimable', 'SUnreclaim', 'SwapFree')))
  from openpilot.tools.jetson.comma_research_audit import pss_snapshot
  fields['pss_checkpoint'] = pss_snapshot(os.getpid())
  return fields


def builder_memory_snapshot():
  """Three overlapping views of Orin RAM, collected inside the TRT process."""
  from openpilot.tools.jetson.engine_experiments import memory_snapshot
  return {**memory_snapshot(), **process_snapshot()}


def trim_glibc_heap():
  """Release free libc heap pages, never live TensorRT weights."""
  if not (os.confstr('CS_GNU_LIBC_VERSION') or '').startswith('glibc '):
    raise RuntimeError('glibc allocator not confirmed')
  trim = ctypes.CDLL('libc.so.6').malloc_trim
  trim.argtypes = [ctypes.c_size_t]
  trim.restype = ctypes.c_int
  result = trim(0)
  if result not in (0, 1):
    raise RuntimeError('Unexpected malloc_trim result')
  return result


def measure_heap_trim(snapshot=process_snapshot, trim=trim_glibc_heap):
  before = snapshot()
  if type(before.get('VmRSS_bytes')) is not int or type(before.get('MemAvailable_bytes')) is not int:
    raise RuntimeError('Parser memory baseline missing')
  returned = trim()
  after = snapshot()
  if type(after.get('VmRSS_bytes')) is not int or type(after.get('MemAvailable_bytes')) is not int:
    raise RuntimeError('Parser memory post-trim sample missing')
  return {'before': before, 'after': after, 'malloc_trim_return': returned,
          'rss_reduction_bytes': before['VmRSS_bytes'] - after['VmRSS_bytes'],
          'memavailable_change_bytes': after['MemAvailable_bytes'] - before['MemAvailable_bytes'],
          'live_weights_modified': False, 'cuda_peak_measured': False,
          'full_build_memory_savings_proven': False}


def run_parser_probe(vendor, patched, on_phase, *, measure=measure_heap_trim, snapshot=None):
  """Match the pinned builder's weakly typed parse, then stop before any build.

  Keep parser/network/builder alive during both snapshots. Never destroy the
  parser early: TensorRT may still reference parser-owned weight storage.
  """
  trt = vendor.trt
  if trt.__version__ != '10.3.0' or vendor.network_flags() != 0:
    raise RuntimeError('Parser probe requires pinned TRT10.3 weak typing')
  if patched is None or patched.is_symlink() or not patched.is_file():
    raise RuntimeError('Verified isolated prepatch is required')
  logger = trt.Logger(trt.Logger.WARNING)
  init_plugins = getattr(trt, 'init_libnvinfer_plugins', None)
  if init_plugins is not None:
    init_plugins(logger, '')
  builder = trt.Builder(logger)
  network = builder.create_network(0)
  parser = trt.OnnxParser(network, logger)
  on_phase('tensorrt_parser_memory_parse')
  before_parse = snapshot() if snapshot is not None else None
  if not parser.parse_from_file(str(patched)):
    raise RuntimeError('TensorRT parser probe failed: ' + '; '.join(
      str(parser.get_error(i)) for i in range(min(parser.num_errors, 8)))[:500])
  on_phase('tensorrt_parser_memory_trim')
  result = measure()
  return {'state': 'parser_memory_probe_complete', 'phase': 'parser_memory_probe_complete',
          'parser_layers': int(network.num_layers), **({'before_parse': before_parse} if before_parse is not None else {}),
          'parser_memory_trim': result,
          'host_fingerprint': host_fingerprint(),
          'engine_build_attempted': False, 'gpu_inference_verified': False,
          'gpu_parity_verified': False, 'production_activation_allowed': False,
          'production_engine_published': False, 'vehicle_control_enabled': False}


if __name__ == '__main__':
  print(json.dumps(host_fingerprint(), ensure_ascii=False, indent=2))
