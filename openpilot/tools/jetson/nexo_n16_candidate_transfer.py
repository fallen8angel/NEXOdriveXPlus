"""Private CPU-only N16 candidate transfer. No CUDA, engines or activation.

Generate on separate x86 Linux (including WSL), transfer via existing
authenticated SSH, verify on protected Jetson DATA. No public weight artifact,
network listener, automatic GPU trial or production cache writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
from contextlib import contextmanager

from openpilot.tools.jetson import nexo_n16_seed_candidates as candidates

# Independent acceptance: PR 253, job 151074897321, 2026-12-13.
REVIEWED_PIN = '594362a09431de59413f069fabb621f96ef31975fe5e36ef2c67e89437efc871'
REVIEWED_INDICES = (111, 114, 117, 717, 721, 724, 698, 621, 623, 682, 514, 517)
REVIEWED_BYTES = 24279731
MAGIC = b'N16CAND1'
MAX_MANIFEST = 256 << 10
MAX_BUNDLE = len(MAGIC) + 4 + MAX_MANIFEST + candidates.MAX_TOTAL
CHUNK = 1 << 20
FOLDER = re.compile(r'input-[A-Za-z0-9_-]{1,60}')


def read_exact(stream, length):
  value = stream.read(length)
  if len(value) != length:
    raise ValueError('Truncated candidate bundle')
  return value


@contextmanager
def regular_file(path, maximum):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
      raise ValueError('Unsafe private file type or size')
    yield stream, before.st_size
    after = os.fstat(fd)
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns):
      raise ValueError('Private file changed during transfer')


def check_manifest(raw, pin):
  """Independent pin first, then bound every path and payload."""
  if not isinstance(pin, str) or re.fullmatch('[0-9a-f]{64}', pin) is None:
    raise ValueError('Independent inventory SHA256 required')
  if not 0 < len(raw) <= MAX_MANIFEST or hashlib.sha256(raw).hexdigest() != pin:
    raise ValueError('Independent candidate manifest SHA256 mismatch')
  report = json.loads(raw)
  if (not isinstance(report, dict) or report.get('source_model_sha256') != candidates.SOURCE_SHA
      or report.get('patched_model_sha256') != candidates.PATCHED_SHA
      or report.get('builder_reference') != candidates.BUILDER
      or report.get('independent_standard_ops') is not True
      or report.get('scope') != 'offline_tactic_candidate_extraction'
      or report.get('shape_similarity_only') is not True
      or any(report.get(key) is not False for key in ('timing_cache_generated', 'tactic_hits_measured',
          'build_memory_fit_proven', 'gpu_build_authorized', 'production_activation_allowed'))):
    raise ValueError('Wrong N16 candidate identity')
  rows = report.get('candidates')
  if not isinstance(rows, list) or not 1 <= len(rows) <= candidates.MAX_CANDIDATES:
    raise ValueError('Invalid candidate count')
  names = set()
  total = 0
  for row in rows:
    if not isinstance(row, dict):
      raise ValueError('Invalid candidate row')
    index, name, size, sha = (row.get(k) for k in ('index', 'name', 'bytes', 'sha256'))
    if (type(index) is not int or not 0 <= index <= 1_000_000
        or name != f'tactic-{index:04d}.onnx' or name in names
        or type(size) is not int or not 0 < size <= candidates.MAX_ARTIFACT
        or not isinstance(sha, str) or re.fullmatch('[0-9a-f]{64}', sha) is None):
      raise ValueError('Unsafe candidate path or payload')
    names.add(name)
    total += size
  if total > candidates.MAX_TOTAL or type(report.get('total_artifact_bytes')) is not int or report['total_artifact_bytes'] != total:
    raise ValueError('Invalid total candidate size')
  if pin == REVIEWED_PIN and (tuple(row['index'] for row in rows) != REVIEWED_INDICES or total != REVIEWED_BYTES):
    raise ValueError('Reviewed acceptance inventory differs')
  return report


def manifest(directory, pin):
  if directory.is_symlink() or not directory.is_dir():
    raise ValueError('Expected private candidate directory')
  with regular_file(directory / 'candidate-inventory.json', MAX_MANIFEST) as (stream, size):
    raw = read_exact(stream, size)
  report = check_manifest(raw, pin)
  return raw, report, candidates.verify_inventory(directory, report)


def copy_payload(source, target, row, check, *, bundle_digest=None):
  digest = hashlib.sha256()
  remaining = row['bytes']
  while remaining:
    if check() is not True:
      raise RuntimeError('Candidate transfer guard lost')
    chunk = read_exact(source, min(CHUNK, remaining))
    if target is not None:
      target.write(chunk)
    digest.update(chunk)
    if bundle_digest is not None:
      bundle_digest.update(chunk)
    remaining -= len(chunk)
  if digest.hexdigest() != row['sha256']:
    raise ValueError('Candidate payload SHA256 mismatch')


def pack(directory, output, pin=REVIEWED_PIN):
  raw, report, evidence = manifest(directory, pin)
  if output.resolve().is_relative_to(directory.resolve()) or output.is_symlink():
    raise ValueError('Bundle must be outside the candidate directory')
  # Exclusive output and restrictive permissions; never replace an old bundle.
  fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
  try:
    with os.fdopen(fd, 'wb') as target:
      target.write(MAGIC + struct.pack('>I', len(raw)) + raw)
      for row in report['candidates']:
        with regular_file(directory / row['name'], candidates.MAX_ARTIFACT) as (source, size):
          if size != row['bytes']:
            raise ValueError('Candidate size changed')
          copy_payload(source, target, row, lambda: True)
      target.flush()
      os.fsync(target.fileno())
  except BaseException:
    output.unlink(missing_ok=True)
    raise
  return {**evidence, 'inventory_sha256': pin, 'bundle_bytes': output.stat().st_size,
          'bundle_sha256': candidates.source_digest(output), 'private_transfer_only': True}


def read_bundle_header(source, size, pin):
  """Share the exact bounded format and independent pin checks."""
  if read_exact(source, len(MAGIC)) != MAGIC:
    raise ValueError('Unknown candidate bundle format')
  length, = struct.unpack('>I', read_exact(source, 4))
  if not 0 < length <= MAX_MANIFEST:
    raise ValueError('Oversized candidate manifest')
  raw = read_exact(source, length)
  report = check_manifest(raw, pin)
  if size != len(MAGIC) + 4 + length + report['total_artifact_bytes']:
    raise ValueError('Bundle length differs from reviewed inventory')
  return raw, report


def audit_bundle(bundle, pin=REVIEWED_PIN, *, check=lambda: True):
  """Read-only transport receipt, without staging files or importing CUDA."""
  with regular_file(bundle, MAX_BUNDLE) as (source, size):
    raw, report = read_bundle_header(source, size, pin)
    digest = hashlib.sha256(MAGIC + struct.pack('>I', len(raw)) + raw)
    for row in report['candidates']:
      copy_payload(source, None, row, check, bundle_digest=digest)
    if source.read(1):
      raise ValueError('Unexpected trailing candidate bytes')
    if check() is not True:
      raise RuntimeError('Candidate transfer guard lost')
  return {'state': 'verified_private_bundle', 'inventory_sha256': pin,
          'bundle_sha256': digest.hexdigest(), 'bundle_bytes': size,
          'candidate_count': len(report['candidates']),
          'total_artifact_bytes': report['total_artifact_bytes'],
          'candidate_bytes_verified': True, 'private_transfer_only': True,
          'gpu_build_authorized': False, 'production_activation_allowed': False}


def unpack(bundle, destination, pin=REVIEWED_PIN, *, check=lambda: True, expected_bundle_sha256=None):
  """Write only into an empty private destination; reject trailing bytes."""
  if destination.is_symlink() or not destination.is_dir() or any(destination.iterdir()):
    raise ValueError('Fresh private destination required')
  if expected_bundle_sha256 is not None and (not isinstance(expected_bundle_sha256, str)
      or re.fullmatch('[0-9a-f]{64}', expected_bundle_sha256) is None):
    raise ValueError('Invalid expected bundle SHA256')
  with regular_file(bundle, MAX_BUNDLE) as (source, size):
    raw, report = read_bundle_header(source, size, pin)
    digest = hashlib.sha256(MAGIC + struct.pack('>I', len(raw)) + raw)
    if check() is not True:
      raise RuntimeError('Candidate transfer guard lost')
    with (destination / 'candidate-inventory.json').open('xb') as target:
      target.write(raw)
    for row in report['candidates']:
      with (destination / row['name']).open('xb') as target:
        copy_payload(source, target, row, check, bundle_digest=digest)
        target.flush()
        os.fsync(target.fileno())
      (destination / row['name']).chmod(0o400)
    if source.read(1):
      raise ValueError('Unexpected trailing candidate bytes')
  bundle_sha256 = digest.hexdigest()
  if expected_bundle_sha256 is not None and bundle_sha256 != expected_bundle_sha256:
    raise ValueError('Expected whole bundle SHA256 mismatch')
  (destination / 'candidate-inventory.json').chmod(0o400)
  _, _, evidence = manifest(destination, pin)
  if check() is not True:
    raise RuntimeError('Candidate transfer guard lost')
  return {**evidence, 'inventory_sha256': pin, 'bundle_sha256': bundle_sha256,
          'bundle_bytes': size, 'private_transfer_only': True}


def receive(bundle, folder, guard, root, data, *, expected_bundle_sha256=None):
  """CPU-only protected DATA intake, under the existing preparation lock."""
  import fcntl
  import shutil
  import time
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_candidate_supervisor import GuardLease, DISK_MIN, DISK_FLOOR
  if not isinstance(folder, str) or FOLDER.fullmatch(folder) is None:
    raise ValueError('Select a new input-* folder')
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  release = (root / 'current').resolve(strict=True)
  config_path = root / 'updates/nexo-ncm.json'
  config = config_path.read_bytes()
  settings = json.loads(config)
  if settings.get('display_only') is not True or settings.get('transport') != 'ncm-tcp':
    raise RuntimeError('Display-only NCM required')
  cache = root / 'cache'
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe DATA cache')
  base = data / 'nexo-n16-candidate-research'
  if data.is_symlink() or base.is_symlink():
    raise ValueError('Unsafe research path')
  # Same user and directory contract as the existing supervisor.
  # If the protected DATA parent is not writable, stop; never chmod/chown it.
  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
      raise ValueError('Unsafe engine preparation lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not base.exists():
      raise RuntimeError('Private research DATA not provisioned; verify the protected display-only installer')
    if (not base.is_dir() or base.is_symlink() or base.stat().st_dev != root.stat().st_dev
        or base.stat().st_uid != os.getuid() or base.stat().st_gid != os.getgid()
        or stat.S_IMODE(base.stat().st_mode) != 0o700):
      raise ValueError('Private owner-only research DATA directory required')
    if bundle.resolve().is_relative_to(root.resolve()):
      raise ValueError('Incoming bundle must not be in installed runtime')
    destination = base / folder
    if destination.exists() or destination.is_symlink():
      raise FileExistsError('Existing candidate directory will not be overwritten')
    if shutil.disk_usage(base).free < DISK_MIN:
      raise RuntimeError('Insufficient DATA reserve')
    live = getattr(guard, 'live_state', guard)
    def unchanged():
      return (root / 'current').resolve() == release and config_path.read_bytes() == config
    lease = GuardLease(lambda: unchanged() and live() is True)
    deadline = time.monotonic() + 120
    def check():
      return (lease.allowed() and unchanged() and time.monotonic() < deadline
              and shutil.disk_usage(base).free >= DISK_FLOOR)
    try:
      lease.start()
      with tempfile.TemporaryDirectory(prefix='.intake-', dir=base) as tmp:
        staged = Path(tmp) / 'verified'
        staged.mkdir(mode=0o700)
        result = unpack(bundle, staged, check=check, expected_bundle_sha256=expected_bundle_sha256)
        if not check():
          raise RuntimeError('Final candidate intake guard lost')
        lease_valid = lease.allowed()
        stopped = lease.close()
        if not (lease_valid and stopped and unchanged() and live() is True
                and time.monotonic() < deadline and shutil.disk_usage(base).free >= DISK_FLOOR):
          raise RuntimeError('Final live intake check failed')
        # Shared lock serializes cooperating importers; refuse any destination.
        if destination.exists() or destination.is_symlink():
          raise FileExistsError('Candidate destination appeared during intake')
        os.rename(staged, destination)
    finally:
      lease.close()
    return {**result, 'state': 'verified_private_candidates', 'input': folder,
            'gpu_build_authorized': False, 'production_activation_allowed': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  subs = parser.add_subparsers(dest='command', required=True)
  prepare = subs.add_parser('prepare', help='Separate x86 Linux: export checked prepatch and pack privately')
  prepare.add_argument('patched_onnx', type=Path)
  prepare.add_argument('new_directory', type=Path)
  prepare.add_argument('new_bundle', type=Path)
  packing = subs.add_parser('pack', help='Pack the independently reviewed inventory')
  packing.add_argument('directory', type=Path)
  packing.add_argument('new_bundle', type=Path)
  audit = subs.add_parser('audit', help='Read-only candidate directory verification')
  audit.add_argument('directory', type=Path)
  bundle_audit = subs.add_parser('audit-bundle', help='Read-only CPU transport verification, no intake')
  bundle_audit.add_argument('bundle', type=Path)
  intake = subs.add_parser('receive', help='Jetson CPU-only intake; never runs TensorRT')
  intake.add_argument('bundle', type=Path)
  intake.add_argument('--input', required=True)
  intake.add_argument('--comma-ssh', required=True)
  intake.add_argument('--identity-file')
  intake.add_argument('--expected-bundle-sha256', help='Compare with the independent sender receipt before publishing')
  args = parser.parse_args()
  if args.command == 'prepare':
    candidates.export(args.patched_onnx, args.new_directory)
    result = pack(args.new_directory, args.new_bundle)
  elif args.command == 'pack':
    result = pack(args.directory, args.new_bundle)
  elif args.command == 'audit-bundle':
    result = audit_bundle(args.bundle)
  elif args.command == 'audit':
    _, _, result = manifest(args.directory, REVIEWED_PIN)
    result.update(inventory_sha256=REVIEWED_PIN, private_transfer_only=True)
  else:
    from openpilot.tools.jetson.protected_install import ROOT, DATA
    from openpilot.tools.jetson.ssh_preflight import CommaGuard
    result = receive(args.bundle, args.input, CommaGuard(args.comma_ssh, args.identity_file, ROOT), ROOT, DATA,
                     expected_bundle_sha256=args.expected_bundle_sha256)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
