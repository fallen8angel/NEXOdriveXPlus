"""Explicit, pinned Python/Tinygrad acquisition on protected DATA; no GPU execution."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request

from openpilot.tools.jetson.comma_tinygrad_smoke import ROOT, LAB_NAME, DISK_RESERVE, run_child
from openpilot.tools.jetson.comma_research_audit import TINYGRAD_COMMIT, safety
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, save_json
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR

PYTHON_VERSION = '3.11.18'
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20261201/'
              'cpython-3.11.18%2B20261201-aarch64-unknown-linux-gnu-install_only.tar.gz')
PYTHON_SHA = '31f663075b70b09f97363be3caa84dee1fc394735188f9db476355fe5fada6a9'
PYTHON_BYTES = 49509723
SOURCE_URL = 'https://github.com/tinygrad/tinygrad.git'
RECEIPT = 'nexo-comma-tinygrad-provision.json'
EXTRACT_LIMIT = 512 * 1024**2
ALLOWED_HOSTS = frozenset(('github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com'))


def check_url(url):
  parsed = urllib.parse.urlparse(url)
  if (parsed.scheme != 'https' or parsed.hostname not in ALLOWED_HOSTS or parsed.username is not None
      or parsed.password is not None or parsed.port not in (None, 443)):
    raise ValueError('Unreviewed download destination')


class CheckedRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self, req, fp, code, msg, headers, newurl):
    check_url(newurl)
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_python(target, check):
  check_url(PYTHON_URL)
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), CheckedRedirect())
  digest, length = hashlib.sha256(), 0
  with opener.open(PYTHON_URL, timeout=8) as response, target.open('xb') as output:
    check_url(response.geturl())
    while chunk := response.read(1024**2):
      length += len(chunk)
      if length > PYTHON_BYTES:
        raise ValueError('Python archive exceeds pinned size')
      digest.update(chunk)
      output.write(chunk)
      check()
    if length != PYTHON_BYTES or digest.hexdigest() != PYTHON_SHA:
      raise ValueError('Python archive SHA256 or size mismatch')
    output.flush()
    os.fsync(output.fileno())


def unpack_python(archive, stage, check):
  """Only a bounded python/ tree; defer links until regular files are complete."""
  base = stage.resolve()
  links, seen = [], set()
  total = 0
  with tarfile.open(archive, 'r:gz') as source:
    for entry in source:
      check()
      name = Path(entry.name)
      total += entry.size
      if (len(seen) >= 50000 or total > EXTRACT_LIMIT or name.is_absolute() or not name.parts
          or name.parts[0] != 'python' or '..' in name.parts or name in seen):
        raise ValueError('Unsafe Python archive path or size')
      seen.add(name)
      target = base / name
      if entry.isdir():
        target.mkdir(parents=True, exist_ok=True)
      elif entry.isfile():
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.extractfile(entry) as incoming, target.open('xb') as outgoing:
          shutil.copyfileobj(incoming, outgoing, length=1024**2)
        target.chmod(0o700 if entry.mode & 0o111 else 0o600)
      elif entry.issym() or entry.islnk():
        links.append((target, entry))
      else:
        raise ValueError('Unsupported Python archive entry')
  for target, entry in links:
    check()
    link = Path(entry.linkname)
    destination = (target.parent / link if entry.issym() else base / link).resolve()
    if link.is_absolute() or not destination.is_relative_to(base / 'python'):
      raise ValueError('Python archive link escapes its tree')
    target.parent.mkdir(parents=True, exist_ok=True)
    if entry.issym():
      target.symlink_to(entry.linkname)
    elif destination.is_file() and not destination.is_symlink():
      os.link(destination, target)
    else:
      raise ValueError('Unresolved Python hardlink')
  executable = base / 'python/bin/python3.11'
  if not executable.is_file() or not executable.resolve().is_relative_to(base / 'python'):
    raise ValueError('Python executable missing')


def provision(root, guard):
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  if platform.machine() != 'aarch64':
    raise RuntimeError('Pinned Python archive requires aarch64')
  cache = root / 'cache'
  lab = cache / LAB_NAME
  if cache.is_symlink() or lab.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe DATA cache')
  lab.mkdir(mode=0o700, exist_ok=True)
  if lab.stat().st_dev != cache.stat().st_dev or lab.stat().st_uid != os.getuid() or lab.stat().st_mode & 0o022:
    raise ValueError('Unsafe lab owner, mode or filesystem')
  config = root / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  setting = json.loads(original)
  if setting.get('display_only') is not True or setting.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM required')
  release = (root / 'current').resolve(strict=True)
  deadline, last_remote = time.monotonic() + 900, 0.0
  result = {'state': 'failed', 'scope': 'research_acquisition_only', 'python_version': PYTHON_VERSION,
            'python_archive_sha256': PYTHON_SHA, 'tinygrad_commit': TINYGRAD_COMMIT,
            'python_ready': False, 'source_ready': False, 'cuda_arithmetic_verified': False, **safety()}

  def check():
    nonlocal last_remote
    if (time.monotonic() >= deadline or meminfo_bytes().get('MemAvailable_bytes', 0) < RUNTIME_FLOOR
        or shutil.disk_usage(cache).free < DISK_RESERVE or config.read_bytes() != original
        or (root / 'current').resolve() != release):
      raise RuntimeError('Memory, disk, deadline or installation guard stopped acquisition')
    if time.monotonic() - last_remote >= 1:
      if guard.live_state() is not True:
        raise RuntimeError('Offroad guard stopped acquisition')
      last_remote = time.monotonic()

  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      if meminfo_bytes().get('MemAvailable_bytes', 0) < START_MIN:
        raise RuntimeError('6.5 GiB initial RAM reserve required; do not stop protected services')
      check()
      target_python, target_source = lab / 'python', lab / 'tinygrad-source'
      if any(p.exists() or p.is_symlink() for p in (target_python, target_source)):
        raise RuntimeError('Existing lab files left unchanged; inspect before reprovisioning')
      with tempfile.TemporaryDirectory(prefix='provision-', dir=lab) as temp:
        stage = Path(temp)
        archive = stage / 'python.tar.gz'
        download_python(archive, check)
        unpack_python(archive, stage, check)
        executable = stage / 'python/bin/python3.11'
        verify = stage / 'python.json'
        run_child([str(executable), '-I', '-B', '-S', '-c',
                   'import json,sys,platform,ssl; print(json.dumps({"version":platform.python_version(),'
                   '"machine":platform.machine(),"prefix":sys.base_prefix}))'],
                  verify, stage, check, max_bytes=4096)
        info = json.loads(verify.read_text())
        if (info.get('version') != PYTHON_VERSION or info.get('machine') != 'aarch64'
            or Path(info.get('prefix', '')).resolve() != (stage / 'python').resolve()):
          raise ValueError('Standalone Python identity or relocation check failed')
        source = stage / 'tinygrad-source'
        git = '/usr/bin/git'
        run_child([git, 'init', '--quiet', str(source)], stage / 'git-init.log', stage, check, max_bytes=65536)
        run_child([git, '-C', str(source), '-c', 'http.followRedirects=false', '-c', 'fetch.fsckObjects=true',
                   'fetch', '--no-tags', '--depth=1', SOURCE_URL, TINYGRAD_COMMIT],
                  stage / 'git-fetch.log', stage, check, max_bytes=65536)
        run_child([git, '-C', str(source), 'rev-parse', 'FETCH_HEAD^{commit}'],
                  stage / 'git-commit.txt', stage, check, max_bytes=4096)
        if (stage / 'git-commit.txt').read_text().strip() != TINYGRAD_COMMIT:
          raise ValueError('Tinygrad commit mismatch')
        run_child([git, '-C', str(source), 'fsck', '--strict', '--no-reflogs', TINYGRAD_COMMIT],
                  stage / 'git-fsck.log', stage, check, max_bytes=65536)
        check()
        # Both destinations were absent under the shared lock; publish only
        # validated private directories, never an installed runtime.
        os.rename(stage / 'python', target_python)
        try:
          os.rename(source, target_source)
          moved = stage / 'relocated.json'
          run_child([str(target_python / 'bin/python3.11'), '-I', '-B', '-S', '-c',
                     'import json,sys; print(json.dumps(sys.base_prefix))'],
                    moved, stage, check, max_bytes=4096)
          if Path(json.loads(moved.read_text())).resolve() != target_python.resolve():
            raise ValueError('Published Python relocation check failed')
          check()
        except BaseException:
          if target_source.exists() and not source.exists():
            os.rename(target_source, source)
          os.rename(target_python, stage / 'python')
          raise
        result.update(state='research_environment_ready', python_ready=True, source_ready=True)
    except Exception as error:
      result['error'] = str(error)[:400]
    save_json(cache / RECEIPT, result)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-ssh', required=True)
  parser.add_argument('--identity-file')
  args = parser.parse_args()
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  try:
    result = provision(ROOT, CommaGuard(args.comma_ssh, args.identity_file, ROOT))
  except Exception as error:
    result = {'state': 'blocked', 'error': str(error)[:400], **safety()}
  print(json.dumps(result, indent=2, ensure_ascii=False))
  return 0 if result['state'] == 'research_environment_ready' else 1


if __name__ == '__main__':
  raise SystemExit(main())
