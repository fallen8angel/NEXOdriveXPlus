"""Explicit Offroad acquisition of the reviewed Light speed 2 ONNX on protected DATA."""
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time

from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json


def protected_data(root):
  from openpilot.tools.jetson.protected_install import DATA, STORAGE_STATE
  marker = read_report(STORAGE_STATE)
  runtime = DATA / 'runtime'
  if (marker.get('state') != 'protected' or marker.get('system_read_only') is not True
      or runtime.is_symlink() or not runtime.samefile(root) or
      read_report(root / 'protected-runtime.json') != {'format': 1}):
    raise ValueError('Protected DATA runtime bind and read-only system required')


def record_verified_file(cache, path, spec, state, identity):
  from openpilot.tools.jetson.carrot_external_trial import file_identity
  if identity != file_identity(path.stat()):
    raise ValueError("Verified model changed before receipt")
  save_json(cache / 'nexo-carrot-light-speed-2-model.json', {
    'sha256': spec['sha256'], 'file_identity': identity})
  return {'state': state, 'path': str(path), 'sha256': spec['sha256']}


def stage_model(root, guard):
  # FE storage checks need neither the acquisition stack nor the model trials.
  import urllib.request
  from openpilot.tools.jetson.carrot_external_trial import MODEL_ID, file_identity, source_path, trial_spec
  from openpilot.tools.jetson.nexo_n16_trt_trial import DISK_MIN

  catalog, spec = trial_spec()
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  config = root / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  release = (root / 'current').resolve(strict=True)
  setting = json.loads(original)
  if setting.get('display_only') is not True or setting.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM installation required')
  live = getattr(guard, 'live_state', guard)
  deadline = time.monotonic() + 900

  def check():
    if (time.monotonic() >= deadline or live() is not True or config.read_bytes() != original
        or (root / 'current').resolve() != release):
      raise RuntimeError('Offroad, installation identity or acquisition deadline changed')

  cache = root / 'cache'
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe DATA cache')
  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = []
    existing = source_path(root, spec, allow_missing=True, verified_identity=identity)
    check()
    if existing is not None:
      return record_verified_file(cache, existing, spec, 'already_verified', identity)
    directory = cache / 'nexo-carrot-research'
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_dev != root.stat().st_dev:
      raise ValueError('Unsafe research cache')
    if shutil.disk_usage(directory).free < DISK_MIN + spec['nbytes']:
      raise RuntimeError('Insufficient free DATA space for model and reserve')
    target = directory / (spec['sha256'] + '.onnx')
    url = catalog['models'][MODEL_ID]['onnx_url']
    if not url.startswith('https://upload.shind0.synology.me/models/'):
      raise ValueError('Unreviewed download origin')
    h, size = hashlib.sha256(), 0
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.download-') as tmp:
      with urllib.request.urlopen(url, timeout=4) as response:
        if response.geturl() != url:
          raise ValueError('Unexpected model redirect')
        checked = time.monotonic()
        while chunk := response.read(1 << 20):
          size += len(chunk)
          if size > spec['nbytes']:
            raise ValueError('Oversized model transfer')
          if time.monotonic() - checked >= 2:
            check()
            if shutil.disk_usage(directory).free < DISK_MIN:
              raise RuntimeError('DATA reserve crossed during transfer')
            checked = time.monotonic()
          tmp.write(chunk)
          h.update(chunk)
      if size != spec['nbytes'] or h.hexdigest() != spec['sha256']:
        raise ValueError('Downloaded ONNX size or SHA256 mismatch')
      tmp.flush()
      os.fsync(tmp.fileno())
      os.fchmod(tmp.fileno(), 0o400)
      check()
      if shutil.disk_usage(directory).free < DISK_MIN:
        raise RuntimeError('DATA reserve crossed before staging')
      downloaded = file_identity(os.fstat(tmp.fileno()))
      os.link(tmp.name, target, follow_symlinks=False)
      dfd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
      try:
        os.fsync(dfd)
      finally:
        os.close(dfd)
    identity = file_identity(target.stat())
    if downloaded[:4] != identity[:4]:
      raise ValueError('Downloaded inode changed during publication')
    return record_verified_file(cache, target, spec, 'verified_research_file', identity)
