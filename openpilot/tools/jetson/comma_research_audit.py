"""Read-only Comma/Tinygrad research inventory; no runtime or engine activation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import stat

from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes

COMMA_COMMIT = 'c06483b9696e1ba6996c3b4cd52db84259ad91a1'
TINYGRAD_COMMIT = '9ae5c0bd3d41b172e156ad3298b7be17d9321afe'
COMMA_SHA = '962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548'
COMMA_BYTES = 69699272
NEXO_BYTES = 60792584
LIGHT2_SHA = '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'
MEMORY_KEYS = ('MemTotal', 'MemAvailable', 'Shmem', 'Cached', 'SReclaimable',
               'SUnreclaim', 'CmaTotal', 'CmaFree', 'SwapTotal', 'SwapFree')
PSS_KEYS = ('Rss', 'Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem', 'Private_Clean', 'Private_Dirty', 'SwapPss')


def safety():
  return {'production_activation_allowed': False, 'vehicle_control_enabled': False,
          'production_engine_published': False, 'gpu_inference_verified': False,
          'gpu_parity_verified': False}


def pss_snapshot(pid, proc=Path('/proc')):
  """One bounded smaps_rollup read at an explicit checkpoint, never a polling loop."""
  if type(pid) is not int or pid <= 0:
    return {'available': False, 'reason': 'invalid_pid'}
  try:
    with (proc / str(pid) / 'smaps_rollup').open('rb') as source:
      raw = source.read(16385)
    if len(raw) > 16384:
      return {'available': False, 'reason': 'sample_too_large'}
    fields = {}
    for line in raw.decode('ascii', errors='replace').splitlines():
      key, _, value = line.partition(':')
      parts = value.split()
      if key in PSS_KEYS and len(parts) == 2 and parts[0].isdigit() and parts[1] == 'kB':
        fields[key + '_bytes'] = int(parts[0]) * 1024
    return {'available': 'Pss_bytes' in fields, **fields}
  except OSError:
    return {'available': False, 'reason': 'sample_unavailable'}


def installed_package(name):
  import importlib.metadata as metadata
  try:
    dist = metadata.distribution(name)
    # Do not import the GPU backend, load a shared library or inspect package metadata URLs.
    result = {'version': dist.version}
    if name == 'tinygrad':
      result['cuda_source_present'] = dist.locate_file('tinygrad/runtime/ops_cuda.py').is_file()
      result['nv_source_present'] = dist.locate_file('tinygrad/runtime/ops_nv.py').is_file()
    return result
  except (metadata.PackageNotFoundError, OSError, ValueError):
    return None


def platform_inventory(proc=Path('/proc'), device_dir=Path('/dev')):
  """Static hints only, suitable for the existing explicit read-only 7000 action."""
  packages = {name: installed_package(name) for name in
              ('tinygrad', 'tensorrt', 'onnx', 'onnxruntime', 'cuda-python', 'cuda-bindings')}
  try:
    nodes = sorted(p.name for p in device_dir.iterdir()
                   if p.name.startswith(('nvhost-', 'nvidia')) or p.name == 'nvmap')[:64]
  except OSError:
    nodes = []
  return {'scope': 'static_inventory_no_gpu_context', 'machine': platform.machine(),
          'python_packages': packages, 'gpu_device_nodes': nodes,
          'memory': meminfo_bytes(proc / 'meminfo', MEMORY_KEYS),
          'official_comma_commit': COMMA_COMMIT, 'official_tinygrad_commit': TINYGRAD_COMMIT,
          'upstream_cuda_backend_source_reviewed': True, 'upstream_nv_backend_source_reviewed': True,
          'installed_tinygrad_commit_verified': False, 'jetson_cuda_compatible': None,
          'candidate': {'id': 'comma-standard', 'sha256': COMMA_SHA, 'nbytes': COMMA_BYTES,
                        'existing_nexo_model_bytes': NEXO_BYTES, 'onnx_contract_verified': False},
          **safety()}


def compare_saved_light2(records):
  """Compare observed receipts, not a controlled benchmark or causal attribution."""
  rows = {}
  for key, mode in (('native-140', 'native'), ('native-split-140', 'native-split')):
    data = records.get(key)
    if not isinstance(data, dict) or data.get('model_sha256') != LIGHT2_SHA or data.get('cache_mode') != mode:
      continue
    phase_memory = data.get('phase_memory')
    phase = phase_memory.get('trt_build', {}) if isinstance(phase_memory, dict) else {}
    if not isinstance(phase, dict):
      phase = {}
    fields = {'peak_builder_rss_bytes': data.get('maximum_builder_rss_bytes_sampled'),
              'min_available_bytes': data.get('minimum_memory_available_bytes'),
              'min_cma_bytes': phase.get('minimum_cmafree_bytes'),
              'elapsed_s': data.get('elapsed_s')}
    fields = {k: v if type(v) in (int, float) and math.isfinite(v) and v >= 0 else None for k, v in fields.items()}
    rows[key] = {**fields, 'state': data.get('state'), 'stop_reason': data.get('stop_reason')}
  delta = {}
  if len(rows) == 2:
    for key in ('peak_builder_rss_bytes', 'min_available_bytes', 'min_cma_bytes', 'elapsed_s'):
      before, after = rows['native-140'][key], rows['native-split-140'][key]
      if before is not None and after is not None:
        delta[key] = after - before
  return {'scope': 'historical_tensor_rt_observations_not_controlled_ab',
          'records': rows, 'split_minus_native': delta, 'tinygrad_benchmark_verified': False,
          'backend_speedup_proven': False, **safety()}


def inspect_comma_model(path):
  """Workstation-only ONNX inspection, never deserializes PKL or runs a graph."""
  from openpilot.tools.jetson.onnx_contract import inspect_model
  if Path('/etc/nv_tegra_release').exists():
    raise ValueError('Run model inspection on a separate workstation, not the installed Jetson')
  path = Path(path)
  if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size != COMMA_BYTES:
    raise ValueError('Expected the exact official Comma ONNX size, not a Git LFS pointer')
  contract = inspect_model(path, COMMA_SHA)
  return {'state': 'offline_contract_inspected', 'scope': 'onnx_checker_only_no_model_execution',
          'source_commit': COMMA_COMMIT, 'sha256': contract['sha256'], 'nbytes': contract['nbytes'],
          'inputs': contract['inputs'], 'outputs': contract['outputs'],
          'metadata_keys': sorted(contract['metadata']), 'onnx_contract_verified': True,
          'numerical_equivalence_verified': False, 'backend_compatibility_verified': False, **safety()}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--inspect-model', type=Path, help='Inspect a locally acquired official ONNX on a separate workstation')
  args = parser.parse_args()
  try:
    result = inspect_comma_model(args.inspect_model) if args.inspect_model else platform_inventory()
  except Exception as error:
    print(json.dumps({'state': 'failed', 'error': str(error)[:350], **safety()}, indent=2))
    return 1
  print(json.dumps(result, indent=2, ensure_ascii=False))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
