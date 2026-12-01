"""Private N16 timing-cache retention; never loads TensorRT or a live cache."""
from __future__ import annotations

import hashlib
import json
import os
import stat

from openpilot.tools.jetson.nexo_n16_build_host import IDENTITY_FIELDS, field, identity_comparison
from openpilot.tools.jetson.nexo_n16_prepatch_cache import PATCHED_SHA, SOURCE_SHA, VENDOR
from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS

SLOT = 'nexo-n16-offline-timing128'
FILENAME = 'timing.cache'
MAX_CACHE_BYTES = 16 * 1024 ** 2


def identity(fingerprint):
  if not identity_comparison(fingerprint, fingerprint)['identity_fields_match']:
    raise ValueError('Incomplete timing-cache host identity')
  return {'schema': 1, 'scope': 'private_offline_timing_only', 'model_sha256': SOURCE_SHA,
          'patched_sha256': PATCHED_SHA, 'vendor_commit': VENDOR,
          'builder_blob': BLOBS['server/backends/trt/build.py'],
          'profile': 'whole_carrot_opt0_tactic128_reused_prepatch',
          'workspace_mib': 256, 'optimization_level': 0, 'tactic_dram_mib': 128,
          'fp16': True, 'compilation_cache_disabled': True,
          'host_identity': {'.'.join(path): field(fingerprint, path) for path in IDENTITY_FIELDS},
          'production_activation_allowed': False}


def bounded_regular(path, limit):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
      raise ValueError('Timing-cache file missing, empty or outside bound')
    data = stream.read(limit + 1)
    if len(data) != info.st_size or len(data) > limit:
      raise ValueError('Timing-cache file changed during read')
    return data


def sha(data):
  return hashlib.sha256(data).hexdigest()


def inspect_slot(cache, fingerprint):
  slot = cache / SLOT
  base = {'status': 'missing', 'identity_verified': False, 'reuse_approved': False,
          'runtime_compatibility_verified': False, 'production_activation_allowed': False}
  try:
    if slot.is_symlink():
      raise ValueError('Unsafe timing-cache slot')
    if not slot.exists():
      return base
    if not slot.is_dir():
      raise ValueError('Unsafe timing-cache slot')
    receipt = json.loads(bounded_regular(slot / 'receipt.json', 32 * 1024))
    if not isinstance(receipt, dict) or receipt.get('identity') != identity(fingerprint):
      raise ValueError('Timing-cache identity mismatch')
    data = bounded_regular(slot / FILENAME, MAX_CACHE_BYTES)
    if (receipt.get('sha256') != sha(data) or type(receipt.get('bytes')) is not int
        or receipt['bytes'] != len(data) or receipt.get('synthetic_inference_verified') is not True):
      raise ValueError('Timing-cache content or receipt mismatch')
    return {**base, 'status': 'verified_private_candidate', 'identity_verified': True,
            'bytes': len(data), 'sha256': receipt['sha256']}
  except (OSError, ValueError, TypeError):
    return {**base, 'status': 'invalid_or_incompatible'}


def validate_retention_mode(enabled, *, tighter):
  if type(enabled) is not bool or (enabled and tighter is not True):
    raise ValueError('Timing-cache retention requires the explicit isolated tactic128 profile')


def retain(cache, stage, report, fingerprint, final_guard):
  """Caller holds preparation lock; scratch cleanup stays with trial guardian."""
  receipt = report.get('whole_plan_receipt', {})
  if (report.get('state') != 'passed' or report.get('phase') != 'synthetic_inference'
      or report.get('model_sha256') != SOURCE_SHA or report.get('gpu_inference_verified') is not True
      or report.get('whole_builder_exited_before_load') is not True
      or report.get('checked_prepatch_reused') is not True or report.get('cpu_prepatch_skipped') is not True
      or report.get('tactic128_effective_verified') is not True
      or report.get('compilation_cache_disabled_verified') is not True
      or report.get('production_engine_published') is not False
      or report.get('production_activation_allowed') is not False
      or report.get('vehicle_control_enabled') is not False
      or not isinstance(receipt, dict) or receipt.get('state') != 'whole_plan_built'
      or receipt.get('model_sha256') != SOURCE_SHA or receipt.get('timing_cache_written') is not True
      or not isinstance(report.get('engine_sha256'), str)
      or len(report['engine_sha256']) != 64 or any(c not in '0123456789abcdef' for c in report['engine_sha256'])
      or receipt.get('engine_sha256') != report['engine_sha256']):
    raise ValueError('Timing-cache retention needs successful verified isolated tactic128 evidence')
  if stage.is_symlink() or not stage.is_dir() or stage.parent.resolve() != cache.resolve():
    raise ValueError('Unsafe private scratch directory')
  destination = cache / SLOT
  if destination.exists() or destination.is_symlink():
    raise ValueError('Offline timing-cache slot already exists; no overwrite')
  metadata = identity(fingerprint)
  data = bounded_regular(stage / 'whole-carrot-timing.cache', MAX_CACHE_BYTES)
  record = {'identity': metadata, 'bytes': len(data), 'sha256': sha(data),
            'synthetic_inference_verified': True}
  scratch = stage / 'offline-timing-retention'
  scratch.mkdir(mode=0o700)
  (scratch / FILENAME).write_bytes(data)
  (scratch / FILENAME).chmod(0o400)
  (scratch / 'receipt.json').write_text(json.dumps(record, sort_keys=True))
  (scratch / 'receipt.json').chmod(0o400)
  if final_guard() is not True:
    raise RuntimeError('Offroad or resource reserve lost before private timing-cache retention')
  if destination.exists() or destination.is_symlink():
    raise ValueError('Offline timing-cache slot appeared; no overwrite')
  os.rename(scratch, destination)
  return {'retained': True, 'bytes': len(data), 'sha256': record['sha256'],
          'reuse_approved': False, 'runtime_compatibility_verified': False,
          'production_activation_allowed': False}
