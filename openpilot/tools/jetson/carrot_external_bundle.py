"""Explicit protected DATA audit of the immutable upstream Light speed 2 bundle.

Reuse Carrot update_host.verify_signature's canonical Ed25519 payload and key.
Do not invoke its stage/activate functions: the NEXO runtime remains selected.
Only metadata is read from the authenticated archive; no extraction or imports.
"""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import PurePosixPath
import shutil
import tarfile
import tempfile
import time
import urllib.request

from openpilot.tools.jetson.carrot_external_native import SOURCES, UPSTREAM
from openpilot.tools.jetson.carrot_external_stage import protected_data
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
from openpilot.tools.jetson.nexo_n16_trt_trial import DISK_MIN, MEMORY_FLOOR

# ajouatom/openpilot 0502bff3, tools/jetlink/release-signing-public.pem
# Git blob 6d3d804b641632b400ffa36f73d3d1ff90282a95. Audit only, no new update trust.
PUBLIC_KEY = """-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAEhNI8j6VWOnj0/JAD+CbNLSnJVZUzCgqWmE57QO8YOw=
-----END PUBLIC KEY-----"""
SOURCE = 'SOURCE_COMMIT'
SELECTED = 'openpilot/selfdrive/modeld/jetlink/jetson_model.json'
LEGACY = 'openpilot/selfdrive/modeld/jetlink/cinque_v2.json'
STORAGE = 'tools/jetlink/runtime_compatibility.json'
MAX_MEMBERS = 8192
MAX_EXPANDED = 512 << 20
MAX_METADATA = 1 << 20


def verify_signature(manifest):
  from Crypto.PublicKey import ECC
  from Crypto.Signature import eddsa
  value = {k: v for k, v in manifest.items() if k != 'signature'}
  payload = json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
  key = ECC.import_key(PUBLIC_KEY)
  eddsa.new(key, 'rfc8032').verify(payload, base64.b64decode(manifest.get('signature', ''), validate=True))


def manifest_for(spec):
  manifest = json.loads((SOURCES.parent / 'light2-release.json').read_text())
  verify_signature(manifest)
  bundle = manifest['bundle']
  if (manifest['format'] != 1 or manifest['source_commit'] != UPSTREAM
      or manifest['storage_format'] != 1
      or manifest['runtime'] != {'arch': 'aarch64', 'l4t': '36.4.7', 'tensorrt': '10.3.0'}
      or manifest['model']['sha256'] != spec['sha256'] or manifest['model']['size'] != spec['nbytes']
      or bundle['url'] != f'https://upload.shind0.synology.me/models/jetlink-host-{UPSTREAM}/precompiled-runtime.tar.gz'
      or bundle['sha256'] != '026453481bdfa271ff9cd4d96067f49ba4e95a7b4bfb8f131c351556113bf5b2'
      or bundle['size'] != 64925178):
    raise ValueError('Signed runtime differs from the reviewed research pin')
  return manifest


def inspect_archive(stream, manifest, spec, check=lambda: None):
  """Streaming inventory with bounded expansion; never extract paths or follow links."""
  members, files, expanded, candidates, metadata = set(), 0, 0, [], {}
  with tarfile.open(fileobj=stream, mode='r|gz') as archive:
    for member in archive:
      check()
      path = PurePosixPath(member.name)
      name = str(path)
      if (len(members) >= MAX_MEMBERS or len(name) > 1024 or path.is_absolute()
          or '..' in path.parts or name in members or member.size < 0):
        raise ValueError('Unsafe or excessive archive inventory')
      members.add(name)
      expanded += member.size
      if expanded > MAX_EXPANDED:
        raise ValueError('Runtime archive exceeds expansion budget')
      if member.isfile():
        files += 1
        if path.suffix.lower() in ('.plan', '.engine', '.trt'):
          candidates.append({'path': name, 'bytes': member.size, 'load_authorized': False})
        if name in (SOURCE, SELECTED, LEGACY, STORAGE):
          if member.size > MAX_METADATA:
            raise ValueError('Oversized runtime metadata')
          metadata[name] = archive.extractfile(member).read(MAX_METADATA + 1)
      elif not (member.isdir() or member.issym() or member.islnk()):
        raise ValueError('Unexpected archive member type')
  if metadata.get(SOURCE, b'').decode().strip() != manifest['source_commit']:
    raise ValueError('Bundle source identity mismatch')
  pin = json.loads(metadata.get(SELECTED, metadata.get(LEGACY, b'null')))
  if pin != spec:
    raise ValueError('Bundle model contract differs from the reviewed full spec')
  storage = json.loads(metadata.get(STORAGE, b'null'))
  if not isinstance(storage, dict) or storage.get('protected_storage_format') != 1:
    raise ValueError('Bundle storage contract mismatch')
  return {'regular_files': files, 'members': len(members), 'expanded_bytes': expanded,
          'plan_members': candidates, 'plan_member_count': len(candidates),
          'source_commit': manifest['source_commit'], 'model_sha256': spec['sha256'],
          'source_and_model_contract_verified': True, 'extracted': False,
          'deserialized': False, 'engine_compatibility_verified': False,
          'gpu_inference_verified': False, 'production_activation_allowed': False}


def audit_bundle(root, guard, spec):
  """Explicit research-only download, pinned SHA and streaming inspection, no retained payload."""
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  manifest = manifest_for(spec)
  bundle = manifest['bundle']
  release = (root / 'current').resolve(strict=True)
  config = root / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  settings = json.loads(original)
  if settings.get('display_only') is not True or settings.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM installation required')
  live = getattr(guard, 'live_state', guard)
  deadline = time.monotonic() + 180
  cache = root / 'cache'
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe protected DATA cache')
  last_check = -float('inf')
  def check(force=False):
    nonlocal last_check
    now = time.monotonic()
    if now >= deadline:
      raise RuntimeError('Runtime bundle audit deadline exceeded')
    if force or now - last_check >= 2:
      if (live() is not True or config.read_bytes() != original or (root / 'current').resolve() != release
          or shutil.disk_usage(cache).free < DISK_MIN
          or meminfo_bytes().get('MemAvailable_bytes', 0) < MEMORY_FLOOR):
        raise RuntimeError('Offroad, installation identity or DATA/RAM reserve changed')
      last_check = now
  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(True)
    if shutil.disk_usage(cache).free < DISK_MIN + bundle['size']:
      raise RuntimeError('Insufficient DATA space for temporary runtime bundle')
    with tempfile.TemporaryFile(dir=cache) as tmp:
      h, size = hashlib.sha256(), 0
      with urllib.request.urlopen(bundle['url'], timeout=4) as response:
        if response.geturl() != bundle['url']:
          raise ValueError('Unexpected runtime bundle redirect')
        while chunk := response.read(1 << 20):
          check()
          size += len(chunk)
          if size > bundle['size']:
            raise ValueError('Oversized runtime bundle')
          h.update(chunk)
          tmp.write(chunk)
      if size != bundle['size'] or h.hexdigest() != bundle['sha256']:
        raise ValueError('Runtime bundle SHA256 or length mismatch')
      tmp.seek(0)
      result = inspect_archive(tmp, manifest, spec, check)
      check(True)
  return {**result, 'state': 'signed_bundle_inspected', 'descriptor_signature_verified_here': True,
          'bundle_sha256_verified': True, 'bundle_bytes': size,
          'temporary_payload_retained': False, 'installation_changed': False,
          'next_step': 'inspect_independent_producer_provenance' if result['plan_member_count']
                       else 'obtain_compatible_verified_producer_plan'}
