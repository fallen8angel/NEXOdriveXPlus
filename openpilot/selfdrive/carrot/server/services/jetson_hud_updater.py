"""Parked-only protected Jetson HUD updater driven by comma port 7000.

No vehicle-control writes, APP/SETUP changes, unsigned scripts, or unpinned update URLs.
The existing protected installer owns rollback and service restoration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
import uuid
import zipfile

from .hud_update_safety import installation_ready
from openpilot.tools.jetson import hud_storage, protected_install

REPO = 'fallen8angel/NEXOdriveXPlus'
API = 'https://api.github.com/repos/' + REPO
PACKAGE = 'NEXO-Jetson-HUD-repair.zip'
CHECKSUM = PACKAGE + '.sha256'
ROOT = Path('/data/carrot/jetson-hud-updater')
QUOTA_STATE = ROOT / 'github-api-quota.json'
STATUS = ROOT / 'status.json'
LOCK = ROOT / 'update.lock'
REMOTE_BASE = '/opt/carrot-jetlink/updates'
MAX_ZIP = 400 * 1024 * 1024
MAX_TAR = 600 * 1024 * 1024
# Optional compatibility discovery must not consume the entire anonymous REST quota.
MAX_COMPATIBILITY_CANDIDATES = 3
SHA = re.compile(r'[0-9a-f]{40}\Z')
SSH_TARGET = re.compile(r'(?:[a-z_][a-z0-9_-]{0,31}@)?[A-Za-z0-9][A-Za-z0-9.:-]{0,126}\Z')
FILES = ('nexo-hud-repair.tar.gz', 'nexo-hud-repair.json', 'protected_install.py',
         'protected_ncm.py', 'install_hud_update.py', 'SHA256SUMS',
         'Connect-Jetson.ps1', 'INSTALL_KO.md')


class UpdateError(RuntimeError):
  pass


class UpdateLockBusy(UpdateError):
  pass


class GitHubRateLimited(UpdateError):
  """Explicit GitHub API quota exhaustion, with a server-provided reset time."""

  def __init__(self, reset_at=None):
    self.reset_at = reset_at if type(reset_at) is int and 0 < reset_at < 4102444800 else None
    when = (datetime.fromtimestamp(self.reset_at, timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S KST')
            if self.reset_at is not None else None)
    detail = (f'{when} 이후 다시 확인해 주세요.' if when else '요청 제한이 해제된 후 다시 확인해 주세요.')
    super().__init__('GitHub API 요청 제한에 도달했습니다. 콤마4 인터넷 연결 오류와는 다릅니다. ' + detail)


class PackageNotPublished(UpdateError):
  """Main HEAD exists, but its exact verified HUD release is not yet posted."""

  def __init__(self, commit):
    self.commit = commit
    super().__init__('현재 메인 버전의 젯슨 패키지가 아직 생성되지 않았습니다. GitHub HUD 워크플로 완료 후 다시 확인하세요.')


class PinnedRedirect(HTTPRedirectHandler):
  def redirect_request(self, req, fp, code, msg, headers, newurl):
    host = (urlsplit(newurl).hostname or '').lower()
    if urlsplit(newurl).scheme != 'https' or host not in (
      'github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com', 'api.github.com'
    ):
      raise UpdateError('허용되지 않은 다운로드 경로로 이동했습니다.')
    return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = build_opener(PinnedRedirect)


def stored_rate_limit_reset():
  """Share GitHub's known REST reset time between the web server and installer.

  A quota record only blocks REST requests; secure Git/tag discovery remains
  available. Never rely on this file as evidence that a release is verified.
  """
  try:
    record = json.loads(QUOTA_STATE.read_text(encoding='utf-8'))
  except (OSError, ValueError, UnicodeError):
    return None
  reset = record.get('reset_at') if isinstance(record, dict) else None
  now = time.time()
  if type(reset) is int and now < reset <= now + 86400:
    return reset
  return None


def remember_rate_limit(reset):
  """Persist only a bounded reset timestamp; failures never break checking."""
  now = time.time()
  if type(reset) is not int or not now < reset <= now + 86400:
    return
  tmp = QUOTA_STATE.with_name('github-api-quota-' + str(os.getpid()) + '-'
                              + str(time.monotonic_ns()) + '.tmp')
  try:
    QUOTA_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({'reset_at': reset}), encoding='utf-8')
    os.replace(tmp, QUOTA_STATE)
  except OSError:
    try:
      tmp.unlink(missing_ok=True)
    except OSError:
      pass


def request(url, max_bytes):
  req = Request(url, headers={'Accept': 'application/vnd.github+json',
                              'User-Agent': 'NEXO-HUD-Protected-Updater/1'})
  try:
    with OPENER.open(req, timeout=15) as response:
      data = response.read(max_bytes + 1)
      if len(data) > max_bytes:
        raise UpdateError('GitHub 응답 크기 제한 초과')
      return data
  except HTTPError as error:
    # Ordinary HTTP 403 is not always a quota error.
    if urlsplit(url).hostname == 'api.github.com' and error.code in (403, 429):
      headers = error.headers or {}
      remaining = headers.get('X-RateLimit-Remaining')
      retry_after = headers.get('Retry-After')
      detail = (str(error) + ' ' + error.read(1024).decode('utf-8', 'replace')).lower()
      if remaining == '0' or retry_after is not None or 'rate limit' in detail:
        reset_at = None
        try:
          value = int(headers.get('X-RateLimit-Reset', ''))
          if time.time() < value < time.time() + 86400:
            reset_at = value
        except (ValueError, TypeError, OverflowError):
          pass
        if retry_after is not None:
          try:
            seconds = int(retry_after)
            if 0 < seconds <= 86400:
              reset_at = max(reset_at or 0, int(time.time()) + seconds)
          except (ValueError, TypeError, OverflowError):
            pass
        raise GitHubRateLimited(reset_at) from error
    raise


def json_request(url):
  # Do not burn REST requests repeatedly after GitHub provides a quota reset.
  # Callers can still use verified Git refs and release URLs during cooldown.
  if url.startswith(API + '/'):
    reset = stored_rate_limit_reset()
    if reset is not None:
      raise GitHubRateLimited(reset)
  try:
    return json.loads(request(url, 1024 * 1024))
  except GitHubRateLimited as error:
    if url.startswith(API + '/'):
      remember_rate_limit(error.reset_at)
    raise


def git_ref_commit(ref):
  """Read a single public GitHub Git ref, without consuming GitHub REST quota."""
  if not re.fullmatch(r'refs/(?:heads/NEXO|tags/jetson-hud-[0-9a-f]{40})', ref):
    raise UpdateError('허용되지 않은 Git 참조입니다.')
  try:
    result = subprocess.run(
      ['git', '-c', 'credential.helper=', 'ls-remote', '--refs',
       'https://github.com/' + REPO + '.git', ref],
      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
      errors='replace', timeout=20, check=False,
      env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
    )
  except (OSError, subprocess.TimeoutExpired) as error:
    raise UpdateError('콤마4에서 GitHub Git 참조를 확인하지 못했습니다.') from error
  if result.returncode:
    raise UpdateError('콤마4에서 GitHub Git 참조를 조회하지 못했습니다.')
  lines = result.stdout.splitlines()
  if not lines:
    return None
  if len(lines) != 1:
    raise UpdateError('GitHub Git 참조 응답이 모호합니다.')
  fields = lines[0].split('\t')
  if len(fields) != 2 or fields[1] != ref or not SHA.fullmatch(fields[0]):
    raise UpdateError('GitHub Git 참조 응답이 올바르지 않습니다.')
  return fields[0]


def release_asset_size(url, limit):
  """Require a published HTTPS release asset with a bounded Content-Length."""
  req = Request(url, method='HEAD', headers={'User-Agent': 'NEXO-HUD-Protected-Updater/1'})
  try:
    with OPENER.open(req, timeout=20) as response:
      length = response.headers.get('Content-Length')
      if not isinstance(length, str) or not length.isdecimal():
        raise UpdateError('릴리스 크기를 검증할 수 없습니다.')
      size = int(length)
  except HTTPError:
    # Preserve 404 so the caller can report an unpublished exact release.
    raise
  except (URLError, TimeoutError) as error:
    raise UpdateError('콤마4의 GitHub 릴리스 다운로드 경로를 확인하지 못했습니다.') from error
  if size <= 0 or size > limit:
    raise UpdateError('릴리스 파일 크기가 허용 범위를 벗어났습니다.')
  return size


def release_info_without_api():
  """Quota-safe discovery; retain exact HEAD/tag and package-integrity checks.

  Never guess a version, follow an unpinned host, or accept a tag not pointing
  directly at NEXO HEAD. The protected installer still validates every hash.
  """
  head = git_ref_commit('refs/heads/NEXO')
  if head is None:
    raise UpdateError('GitHub 메인 브랜치를 확인할 수 없습니다.')
  tag = 'jetson-hud-' + head
  tag_commit = git_ref_commit('refs/tags/' + tag)
  if tag_commit is None:
    raise PackageNotPublished(head)
  if tag_commit != head:
    raise UpdateError('HUD 릴리스 Git 태그가 현재 메인 커밋과 일치하지 않습니다.')
  base = f'https://github.com/{REPO}/releases/download/{tag}/'
  try:
    size = release_asset_size(base + PACKAGE, MAX_ZIP)
    release_asset_size(base + CHECKSUM, 4096)
  except HTTPError as error:
    if error.code == 404:
      raise PackageNotPublished(head) from error
    raise
  return {'commit': head, 'tag': tag, 'download': base + PACKAGE,
          'checksum': base + CHECKSUM, 'size': size,
          'release_url': f'https://github.com/{REPO}/releases/tag/{tag}',
          'selection': 'git_fallback'}


def release_info():
  """Require current NEXO HEAD and a verified release; survive REST quota."""
  try:
    # Comma4 fetches the package; no separate Jetson Internet is required.
    try:
      head = json_request(API + '/branches/NEXO')['commit']['sha']
    except (URLError, TimeoutError) as error:
      raise UpdateError('콤마4에서 GitHub 접속에 실패했습니다. 젯슨 Wi-Fi가 아니라 콤마4 인터넷 연결을 확인해 주세요.') from error
    if not SHA.fullmatch(head):
      raise UpdateError('GitHub 메인 브랜치 버전 검증 실패')
    tag = 'jetson-hud-' + head
    try:
      rel = json_request(API + '/releases/tags/' + tag)
    except HTTPError as error:
      if error.code == 404:
        raise PackageNotPublished(head) from error
      raise
    return verified_release(rel, head)
  except GitHubRateLimited:
    # The fallback is only for actual GitHub REST quota exhaustion, never an
    # ordinary 403, an untrusted URL, invalid metadata or a network failure.
    return release_info_without_api()


def verified_release(rel, commit):
  """Validate the exact published release and its pinned GitHub asset URLs."""
  tag = 'jetson-hud-' + commit
  if rel.get('draft') or rel.get('prerelease') or rel.get('tag_name') != tag:
    raise UpdateError('보호형 HUD 릴리스 식별자가 올바르지 않습니다.')
  if rel.get('target_commitish') != commit:
    raise UpdateError('릴리스 대상 커밋이 NEXO 메인과 다릅니다.')
  assets = {asset.get('name'): asset for asset in rel.get('assets', [])}
  for name in (PACKAGE, CHECKSUM):
    asset = assets.get(name)
    expected = f'https://github.com/{REPO}/releases/download/{tag}/{name}'
    if not asset or asset.get('browser_download_url') != expected or not isinstance(asset.get('size'), int):
      raise UpdateError('젯슨 패키지 또는 체크섬이 누락되었거나 예상한 저장소가 아닙니다.')
    if asset['size'] <= 0 or asset['size'] > (MAX_ZIP if name == PACKAGE else 4096):
      raise UpdateError('릴리스 파일 크기가 허용 범위를 벗어났습니다.')
  return {'commit': commit, 'tag': tag,
          'download': assets[PACKAGE]['browser_download_url'],
          'checksum': assets[CHECKSUM]['browser_download_url'],
          'size': assets[PACKAGE]['size'],
          'release_url': rel.get('html_url', '')}


# Only documentation, tests and these audited *non-display* AI experiment
# modules may change after a verified HUD package without changing its
# Comma/Jetson display protocol. Unknown paths fail closed.
FALLBACK_NON_DISPLAY_FILES = frozenset((
  # Comma 7000 management code is not packaged into the protected Jetson HUD
  # runtime and does not implement the Comma-to-Jetson display transport.
  'openpilot/selfdrive/carrot/server/services/jetson_hud_updater.py',
  'openpilot/selfdrive/carrot/server/features/jetson.py',
  'openpilot/selfdrive/carrot/server/features/jetson_pages.py',
  'openpilot/tools/jetson/engine_candidates.py',
  'openpilot/tools/jetson/engine_experiments.py',
  'openpilot/tools/jetson/prepare_engine.py',
  'openpilot/tools/jetson/trt_observation.py',
  'openpilot/tools/jetson/README.md',
  # Standalone offroad SSH check, not part of the Jetson HUD bundle/runtime.
  'tools/nexo_home_offroad_check.sh',
))
FALLBACK_NON_DISPLAY_DIRS = (
  '.github/workflows/', 'docs/', 'openpilot/tools/jetson/tests/',
  'openpilot/selfdrive/carrot/server/tests/', 'openpilot/selfdrive/modeld/tests/',
)


def non_display_path(path):
  return (isinstance(path, str) and
          (path in FALLBACK_NON_DISPLAY_FILES or path.startswith(FALLBACK_NON_DISPLAY_DIRS)))


def compare_commits(older, newer):
  if not SHA.fullmatch(older) or not SHA.fullmatch(newer):
    raise UpdateError('호환성 검사 커밋 형식이 올바르지 않습니다.')
  result = json_request(API + '/compare/' + older + '...' + newer + '?per_page=1')
  if not isinstance(result, dict):
    raise UpdateError('GitHub 비교 결과를 검증할 수 없습니다.')
  return result


def compatible_published_release(installed, candidate, head):
  """Prove monotonic install and unchanged display-relevant paths up to HEAD."""
  if candidate in (installed, head) or not all(SHA.fullmatch(v) for v in (installed, candidate, head)):
    return False
  forward = compare_commits(installed, candidate)
  if (forward.get('status') != 'ahead' or forward.get('behind_by') != 0
      or not isinstance(forward.get('ahead_by'), int) or forward['ahead_by'] < 1):
    return False
  delta = compare_commits(candidate, head)
  files = delta.get('files')
  if (delta.get('status') != 'ahead' or delta.get('behind_by') != 0
      or not isinstance(delta.get('ahead_by'), int) or not 1 <= delta['ahead_by'] <= 40
      or not isinstance(files, list) or len(files) >= 300):
    return False
  for item in files:
    if not isinstance(item, dict) or not non_display_path(item.get('filename')):
      return False
    if item.get('status') == 'renamed' and not non_display_path(item.get('previous_filename')):
      return False
  return True


def select_release_info(installed_commit=None):
  """Prefer exact NEXO HEAD; else a newer published release proven display-compatible.

  No local commit, unsigned bundle, older release or changed HUD/protocol path
  can bypass the protected installer. Missing SSH version blocks fallback.
  """
  try:
    return release_info()
  except PackageNotPublished as missing:
    if (not isinstance(installed_commit, str) or not SHA.fullmatch(installed_commit)
        or installed_commit == missing.commit):
      raise
    # release_info already tried exact Git discovery if a recorded cooldown
    # is active. Do not attempt optional REST discovery during that cooldown.
    if stored_rate_limit_reset() is not None:
      raise
    try:
      records = json_request(API + '/releases?per_page=30')
    except GitHubRateLimited:
      # The exact release may have appeared since the initial 404. Check its
      # official HEAD/tag/assets without REST; never guess an older package.
      return release_info_without_api()
    if not isinstance(records, list) or len(records) > 30:
      raise UpdateError('GitHub 검증 패키지 목록을 확인할 수 없습니다.')
    installed_tag = 'jetson-hud-' + installed_commit
    installed_record = next((r for r in records if isinstance(r, dict)
                             and r.get('tag_name') == installed_tag), None)
    # No known trusted baseline in the bounded list: never guess ordering.
    if not installed_record or not isinstance(installed_record.get('published_at'), str):
      raise
    # GitHub Actions jobs can finish out of order. A descendant commit may
    # publish before the already-installed ancestor. Never infer version
    # ordering from release timestamps; GitHub ancestry decides monotonicity.
    checked = set()
    for record in sorted((r for r in records if isinstance(r, dict)),
                         key=lambda r: str(r.get('published_at') or ''), reverse=True):
      published = record.get('published_at')
      tag = record.get('tag_name')
      if (not isinstance(published, str)
          or not isinstance(tag, str) or not tag.startswith('jetson-hud-')):
        continue
      candidate = tag.removeprefix('jetson-hud-')
      if (not SHA.fullmatch(candidate) or candidate in (installed_commit, missing.commit)
          or candidate in checked):
        continue
      try:
        info = verified_release(record, candidate)
      except UpdateError:
        continue
      if len(checked) >= MAX_COMPATIBILITY_CANDIDATES:
        break
      checked.add(candidate)
      try:
        compatible = compatible_published_release(installed_commit, candidate, missing.commit)
      except GitHubRateLimited:
        # Quota exhaustion can occur in either ancestry comparison, not
        # just the release list. Only an exact verified Git release is safe.
        return release_info_without_api()
      if compatible:
        return {**info, 'selection': 'compatible_fallback', 'latest_commit': missing.commit}
    raise


def atomic_status(stage, **extra):
  ROOT.mkdir(parents=True, exist_ok=True)
  data = {'stage': stage, 'pid': os.getpid(), 'updated': int(time.time()), **extra}
  tmp = ROOT / ('status-' + str(os.getpid()) + '.tmp')
  tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
  os.replace(tmp, STATUS)


def parked():
  """Legacy boolean compatibility: Offroad or fresh real-vehicle P proof."""
  return installation_ready()[0]


def require_parked():
  # Re-evaluate at each transaction boundary instead of trusting the page.
  approved, detail = installation_ready()
  if not approved:
    raise UpdateError('콤마4가 Offroad이거나 시동 ON/P단 완전 정지 상태여야 합니다. ' + detail)


def run(argv, timeout=30):
  result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False, text=True, errors='replace')
  output = (result.stdout + '\n' + result.stderr)[-4500:]
  if result.returncode:
    raise UpdateError(f'원격 작업 실패({result.returncode}): {output[-700:]}')
  return result.stdout


class PinnedWifiTarget(str):
  """A discovered address must authenticate as the already trusted USB peer."""


def pinned_options(target):
  return ['-o', 'HostKeyAlias=192.168.100.250'] if isinstance(target, PinnedWifiTarget) else []


def ssh(target, command, timeout=30):
  return run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
              *pinned_options(target), '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=5',
              '-o', 'ServerAliveCountMax=3', '--', target, command], timeout)


def preferred_update_target(target):
  # Never scan the LAN or change an explicitly supplied destination. Ask
  # only the already authenticated USB peer for its own Wi-Fi addresses.
  if target != 'jetlink@192.168.100.250':
    return target
  try:
    interfaces = json.loads(ssh(target, 'ip -j -4 addr show up', timeout=8))
    for interface in interfaces:
      if not str(interface.get('ifname', '')).startswith('wl'):
        continue
      for address in interface.get('addr_info', []):
        candidate = ipaddress.IPv4Address(address['local'])
        if not candidate.is_private or candidate.is_loopback or candidate.is_link_local:
          continue
        route = json.loads(run(['ip', '-j', 'route', 'get', str(candidate)], timeout=3))[0]
        if not str(route.get('dev', '')).startswith('wl') or route.get('gateway'):
          continue
        wifi = PinnedWifiTarget('jetlink@' + str(candidate))
        # StrictHostKeyChecking with the USB HostKeyAlias is mandatory.
        if ssh(wifi, 'true', timeout=8).strip() == '':
          return wifi
  except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, UpdateError, subprocess.SubprocessError):
    pass
  return target


def transient_link_error(error):
  """Retry only clear transport interruption, not auth, integrity or remote commands."""
  if isinstance(error, subprocess.TimeoutExpired):
    return True
  if not isinstance(error, UpdateError):
    return False
  message = str(error).lower()
  if any(word in message for word in ('permission denied', 'publickey', 'host key',
                                      'checksum', 'sha256', 'no space', 'not a directory')):
    return False
  return any(word in message for word in ('connection timed out', 'connection reset',
    'connection closed', 'connection refused', 'broken pipe', 'no route to host',
    'network is unreachable', 'lost connection', 'operation timed out'))


def retry_before_install(operation, on_retry=None):
  """Bounded retry of a caller-reviewed read-only or staged transfer operation."""
  for attempt in range(1, 4):
    require_parked()
    try:
      return operation()
    except (UpdateError, subprocess.TimeoutExpired) as error:
      if attempt == 3 or not transient_link_error(error):
        raise
      delay = 2 * attempt
      if on_retry is not None:
        on_retry(attempt + 1, delay)
      time.sleep(delay)


def download(url, dest, limit, progress=None):
  req = Request(url, headers={'User-Agent': 'NEXO-HUD-Protected-Updater/1'})
  total = 0
  hasher = hashlib.sha256()
  next_report = 0.
  with OPENER.open(req, timeout=30) as response, dest.open('wb') as output:
    while chunk := response.read(512 * 1024):
      total += len(chunk)
      if total > limit:
        raise UpdateError('릴리스 다운로드 용량 제한 초과')
      output.write(chunk)
      hasher.update(chunk)
      if progress is not None and time.monotonic() >= next_report:
        progress(total)
        next_report = time.monotonic() + 1
  return total, hasher.hexdigest()


def unpack_verified(work, info, progress=None):
  zip_path = work / PACKAGE
  line = request(info['checksum'], 4096).decode('ascii').strip()
  match = re.fullmatch(r'([0-9a-f]{64})  ' + re.escape(PACKAGE), line)
  if not match:
    raise UpdateError('릴리스 ZIP SHA256 불일치')
  # One bounded cache, under the same updater lock as staging. The selected
  # immutable release checksum and every inner file are revalidated on reuse.
  cache = ROOT / 'verified-package.zip' if work.parent == ROOT else None
  reused = False
  if cache is not None:
    try:
      if (not cache.is_symlink() and cache.is_file() and 0 < info['size'] <= MAX_ZIP
          and cache.stat().st_size == info['size'] and prefix_digest(cache, info['size']) == match.group(1)):
        os.link(cache, zip_path)
        reused = True
    except OSError:
      pass
  if reused:
    total, digest = info['size'], prefix_digest(zip_path, info['size'])
    if progress is not None:
      progress(total)
  else:
    args = (info['download'], zip_path, MAX_ZIP)
    total, digest = download(*args) if progress is None else download(*args, progress=progress)
  if total != info['size']:
    raise UpdateError('GitHub 릴리스 파일 크기가 일치하지 않습니다.')
  if match.group(1) != digest:
    raise UpdateError('릴리스 ZIP SHA256 불일치')
  folder = work / 'package'
  folder.mkdir()
  with zipfile.ZipFile(zip_path) as archive:
    names = archive.namelist()
    if len(names) != len(FILES) or set(names) != set(FILES):
      raise UpdateError('업데이트 ZIP 구성 파일이 예상과 다릅니다.')
    for name in FILES:
      member = archive.getinfo(name)
      cap = MAX_TAR if name == 'nexo-hud-repair.tar.gz' else 1024 * 1024
      if member.is_dir() or member.file_size <= 0 or member.file_size > cap or (member.external_attr >> 16) & 0o170000 == 0o120000:
        raise UpdateError('ZIP 내부 파일 종류 또는 크기 오류: ' + name)
      with archive.open(member) as src, (folder / name).open('wb') as dest:
        shutil.copyfileobj(src, dest, 1024 * 1024)
  entries = (folder / 'SHA256SUMS').read_text(encoding='ascii').splitlines()
  expected = {}
  for line in entries:
    match = re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.-]+)', line)
    if not match or match.group(2) in expected:
      raise UpdateError('내부 SHA256 목록 형식 오류')
    expected[match.group(2)] = match.group(1)
  if set(expected) != set(FILES) - {'SHA256SUMS'}:
    raise UpdateError('내부 SHA256 목록 누락')
  for name, checksum in expected.items():
    hasher = hashlib.sha256()
    with (folder / name).open('rb') as f:
      while block := f.read(1024 * 1024):
        hasher.update(block)
    if hasher.hexdigest() != checksum:
      raise UpdateError('내부 파일 SHA256 불일치: ' + name)
  report = json.loads((folder / 'nexo-hud-repair.json').read_text(encoding='utf-8'))
  tar_digest = expected['nexo-hud-repair.tar.gz']
  if report.get('source_commit') != info['commit'] or report.get('bundle_sha256') != tar_digest:
    raise UpdateError('패키지 소스 커밋 또는 보호형 번들 해시 불일치')
  if cache is not None and not reused:
    # Hardlink avoids a second ZIP copy; replace only after all checks pass.
    cached = work / 'cache-link'
    try:
      os.link(zip_path, cached)
      os.replace(cached, cache)
    except OSError:
      cached.unlink(missing_ok=True)
  return folder, tar_digest


def remote_check(target, remote):
  script = (
    'test -f /etc/nv_tegra_release && '
    'test -f /run/carrot-storage.json && '
    'mountpoint -q /opt/carrot-jetlink && '
    'test -f /opt/carrot-jetlink/updates/nexo-ncm.json && '
    'test ! -L /opt/carrot-jetlink/updates/nexo-ncm.json && test ! -L ' + remote
  )
  ssh(target, script, timeout=30)


def prefix_digest(path, length):
  digest = hashlib.sha256()
  with path.open('rb') as source:
    while length:
      block = source.read(min(length, 1024 * 1024))
      if not block:
        raise UpdateError('로컬 파일 길이 변경')
      digest.update(block)
      length -= len(block)
  return digest.hexdigest()


def staged_prefix(target, remote_file):
  # All paths are generated from the validated commit and fixed FILES list.
  # Never follow a remote staging symlink.
  result = ssh(target, 'test ! -L ' + remote_file + ' && if test -e ' + remote_file
               + '; then test -f ' + remote_file + ' && stat -c %s ' + remote_file
               + ' && sha256sum ' + remote_file + '; else printf "0\\n"; fi', timeout=30).splitlines()
  if not result or not result[0].isdigit():
    raise UpdateError('원격 전송 파일 크기 확인 실패')
  size = int(result[0])
  fields = result[1].split() if len(result) == 2 else []
  if size and (not fields or not re.fullmatch(r'[0-9a-f]{64}', fields[0])):
    raise UpdateError('원격 전송 파일 SHA256 확인 실패')
  return size, fields[0] if size else None


def report_transfer(count, total, rate, name, progress=None):
  if progress is not None:
    progress(f'HUD transferring {count}/{total} B · {rate / 1024:.1f} KiB/s')
  # Local progress only. Never overwrite a different stage or worker record.
  try:
    previous = json.loads(STATUS.read_text(encoding='utf-8'))
  except (OSError, ValueError):
    return
  if previous.get('stage') == 'transferring' and previous.get('pid') == os.getpid():
    previous.pop('stage', None)
    previous.pop('pid', None)
    previous.pop('updated', None)
    previous.update(transfer_bytes=count, transfer_total_bytes=total,
                    transfer_bytes_per_s=round(rate, 1), transfer_file=name)
    atomic_status('transferring', **previous)


def sftp_verified_files(target, folder, remote, executable, progress=None):
  total = sum((folder / name).stat().st_size for name in FILES)
  done = 0
  deadline = time.monotonic() + 300
  for name in FILES:
    require_parked()
    local = folder / name
    remote_file = remote + '/' + name
    length = local.stat().st_size
    offset, digest = staged_prefix(target, remote_file)
    if offset > length or (offset and digest != prefix_digest(local, offset)):
      # Only discard an invalid partial in this update's staging directory.
      require_parked()
      ssh(target, 'test ! -L ' + remote_file + ' && test -f ' + remote_file
          + ' && rm -- ' + remote_file, timeout=15)
      offset = 0
    report_transfer(done + offset, total, 0., name, progress)
    if offset == length:
      done += length
      continue
    # OpenSSH reput resumes at the remote length. Prefix equality above and
    # full SHA256 below are both required; size alone is not trusted.
    cmd = [executable, '-b', '-', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
           *pinned_options(target), '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=5',
           '-o', 'ServerAliveCountMax=3', '--', target]
    batch = ('reput' if offset else 'put') + ' "' + str(local) + '" "' + remote_file + '"\n'
    last, stamp = offset, time.monotonic()
    last_advance = stamp
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, errors='replace') as worker:
      try:
        first = True
        while True:
          require_parked()
          remaining = deadline - time.monotonic()
          if remaining <= 0:
            raise subprocess.TimeoutExpired('sftp staged transfer', 300)
          try:
            output, errors = worker.communicate(input=batch if first else None, timeout=min(5., remaining))
            break
          except subprocess.TimeoutExpired:
            first = False
          try:
            current = int(ssh(target, 'test ! -L ' + remote_file + ' && stat -c %s ' + remote_file,
                              timeout=5).strip())
          except (OSError, ValueError, UpdateError, subprocess.SubprocessError):
            continue
          now = time.monotonic()
          if offset <= current <= length:
            report_transfer(done + current, total, max(0., (current - last) / max(.001, now - stamp)), name, progress)
            if current > last:
              last_advance = now
            elif now - last_advance >= 60:
              raise subprocess.TimeoutExpired('sftp staged transfer stalled', 60)
            last, stamp = current, now
        if worker.returncode:
          raise UpdateError('SFTP 전송 실패: ' + (output + '\n' + errors)[-500:])
      finally:
        if worker.poll() is None:
          worker.kill()
          worker.communicate()
    require_parked()
    size, digest = staged_prefix(target, remote_file)
    if size != length or digest != prefix_digest(local, length):
      raise UpdateError('전송 후 SHA256 불일치: ' + name)
    done += length
    report_transfer(done, total, 0., name, progress)


def scp_files(target, folder, remote, progress=None):
  # Only create the destination after the live DATA guard has passed.
  ssh(target, 'test ! -L ' + remote + ' && sudo -n install -d -o jetlink -g jetlink -m 0750 ' + remote, timeout=30)
  executable = shutil.which('sftp')
  if executable:
    return sftp_verified_files(target, folder, remote, executable, progress)
  # Older AGNOS images may ship scp without a standalone sftp executable.
  cmd = ['scp', '-q', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
         *pinned_options(target), '-o', 'ConnectTimeout=8', '--']
  cmd.extend(str(folder / name) for name in FILES)
  cmd.append(target + ':' + remote + '/')
  run(cmd, timeout=300)


def guard_program():
  # The on-device bridge may predate Format 2. Run this Comma release's
  # standalone guard in memory before creating or cleaning an upload directory.
  source = Path(protected_install.__file__).read_text(encoding='utf-8')
  return "guard = {'__name__': 'nexo_storage_check'}\nexec(" + repr(source) + ", guard)\n"


def remote_storage_status(target):
  script = guard_program() + "print(guard['json'].dumps(guard['storage_status']()))"
  try:
    result = json.loads(ssh(target, "sudo -n python3 -I - <<'NEXO_LAYOUT'\n" + script + "\nNEXO_LAYOUT", timeout=20))
    if not isinstance(result, dict) or type(result.get('verified')) is not bool:
      raise ValueError('Invalid storage report')
    return result
  except (ValueError, OSError, UpdateError, subprocess.SubprocessError):
    return {'verified': False, 'error': 'SSH 저장장치 조회 미완료. sudo 권한과 연결을 확인하세요.'}


def remote_storage(target, folder, commit):
  # Send the small verified-source helper through stdin before uploading the bundle.
  # This also works when DATA cannot hold another copy of the update package.
  size = sum((folder / name).stat().st_size for name in FILES)
  source = Path(hud_storage.__file__).read_text(encoding='utf-8')
  command = (f"sudo -n python3 -I - {commit} {size} --apply <<'NEXO_HUD_STORAGE'\n"
             + guard_program() + "storage = {'__name__': 'nexo_hud_storage'}\nexec(" + repr(source)
             + ", storage)\nstorage['main'](guard)\nNEXO_HUD_STORAGE")
  result = json.loads(ssh(target, command, timeout=120))
  if result.get('ready') is not True:
    raise UpdateError('DATA_SPACE: 저장 공간 정리 후에도 여유 공간이 부족합니다.')
  return result


def remote_preflight(target, remote, digest):
  command = ('cd ' + remote + ' && sha256sum -c SHA256SUMS && '
             'sudo -n python3 install_hud_update.py --bundle nexo-hud-repair.tar.gz '
             '--sha256 ' + digest + ' --check-only')
  result = ssh(target, command, timeout=140)
  if 'NEXO_PREFLIGHT_OK' not in result:
    raise UpdateError('젯슨 보호형 설치 사전 검사 통과 표시가 없습니다.')


def remote_install(target, remote, digest):
  attempt = uuid.uuid4().hex
  args = ('sudo -n systemd-run --unit=nexo-hud-repair --collect --no-block '
          f'--setenv=NEXO_HUD_ATTEMPT={attempt} '
          '--property=Type=oneshot --property=TimeoutStartSec=1200 '
          '--property=KillMode=control-group /usr/bin/python3 '
          + remote + '/install_hud_update.py --bundle '
          + remote + '/nexo-hud-repair.tar.gz --sha256 ' + digest + ' --confirmed-parked')
  ssh(target, args, timeout=30)
  return attempt


def observe_install(target, commit, limit=900, baseline_status=None, attempt=None):
  # The detached install worker may not have started when the first SSH poll
  # arrives. Ignore the PREVIOUS install status until this attempt writes a
  # different status. Otherwise a stale rolled_back record makes a running
  # upgrade look failed (even while its systemd unit is activating).
  deadline = time.monotonic() + limit
  previous = ''
  new_attempt_seen = False
  while time.monotonic() < deadline:
    try:
      output = ssh(target, 'cat /opt/carrot-jetlink/updates/nexo-install-status.json; '
                          'printf "\\nSOURCE_COMMIT="; cat /opt/carrot-jetlink/current/SOURCE_COMMIT; '
                          'printf "\\nUNIT="; systemctl is-active nexo-hud-repair.service || true; '
                          'printf "\\nBUSY_ATTEMPT="; cat /run/nexo-hud-install-lock-busy 2>/dev/null || true', timeout=20)
      if attempt and output.rstrip().endswith('\nBUSY_ATTEMPT=' + attempt):
        raise UpdateLockBusy('NEXO_UPDATE_LOCK_BUSY action=install')
      status_text = output.split('\nSOURCE_COMMIT=', 1)[0].strip()
      try:
        status = json.loads(status_text)
      except (ValueError, TypeError):
        status = {}
      if baseline_status is None or status_text != baseline_status:
        new_attempt_seen = True
      if (new_attempt_seen and status.get('state') == 'display_only_installed'
          and status.get('source_commit') == commit
          and 'SOURCE_COMMIT=' + commit in output):
        worker = status.get('ncm_worker_revision')
        if isinstance(worker, dict) and worker.get('verified') is not True:
          return '보호형 설치 완료 · NCM 최신 실행 코드 적용은 Offroad 재부팅 후 확인 필요 · 실제 HUD 별도 확인'
        return '보호형 설치 완료 · 콤마/실제 HUD 화면은 별도 확인 필요'
      if (new_attempt_seen and status.get('state') in
          ('rollback_failed', 'rolled_back', 'restore_failed', 'failed')):
        raise UpdateError('젯슨 설치 실패 또는 롤백 보고: ' + output[-700:])
      previous = output[-300:]
    except UpdateLockBusy:
      raise
    except UpdateError as error:
      if '롤백 보고' in str(error):
        raise
      previous = str(error)[-200:]
    time.sleep(5)
  raise UpdateError('젯슨 설치 완료 확인 시간 초과. 재설치하지 말고 서비스와 설치 이력을 확인하세요. ' + previous)


def apply(target, commit, *, on_progress=None):
  def status(stage, **fields):
    atomic_status(stage, **fields)
    if on_progress:
      detail = f" {fields['received_bytes']}/{fields['total_bytes']} B" if 'received_bytes' in fields else ''
      on_progress(f'HUD {stage}{detail}')

  if not SSH_TARGET.fullmatch(target) or not SHA.fullmatch(commit):
    raise UpdateError('SSH 대상 또는 커밋 형식이 올바르지 않습니다.')
  ROOT.mkdir(parents=True, exist_ok=True)
  with LOCK.open('a+b') as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
      raise UpdateError('다른 HUD 업데이트 작업이 실행 중입니다.') from error
    status('checking', commit=commit)
    storage = None
    try:
      require_parked()
      installed = retry_before_install(lambda: ssh(target, 'cat /opt/carrot-jetlink/current/SOURCE_COMMIT', timeout=20),
        lambda attempt, delay: status('checking', commit=commit, retry_attempt=attempt, retry_delay_s=delay,
                                     detail='SSH 버전 조회 재시도')).strip()
      if not SHA.fullmatch(installed):
        raise UpdateError('젯슨 설치 버전을 검증할 수 없습니다.')
      info = select_release_info(installed)
      if info['commit'] != commit:
        raise UpdateError('업데이트 확인 후 메인 버전이 변경되었습니다. 다시 확인해 주세요.')
      with tempfile.TemporaryDirectory(prefix='nexo-hud-', dir=ROOT) as temporary:
        status('downloading', commit=commit)
        def progress(count):
          status('downloading', commit=commit, received_bytes=count, total_bytes=info['size'])
        folder, digest = unpack_verified(Path(temporary), info, progress)
        require_parked()
        remote = REMOTE_BASE + '/hud-' + commit[:12]
        # Verify the USB/NCM SSH management path before starting a potentially
        # long transfer. A reachable USB carrier alone is not SSH proof.
        status('checking_jetson_ssh', commit=commit)
        try:
          retry_before_install(lambda: ssh(target, 'true', timeout=20),
            lambda attempt, delay: status('checking_jetson_ssh', commit=commit, retry_attempt=attempt,
                                         retry_delay_s=delay, detail='SSH 연결 재확인'))
        except UpdateError as error:
          raise UpdateError('젯슨 SSH 연결이 확인되지 않았습니다. USB-NCM 연결 및 인증 상태를 점검해 주세요.') from error
        require_parked()
        usb_target = target
        target = preferred_update_target(target)
        route = 'wifi' if isinstance(target, PinnedWifiTarget) else 'explicit_or_usb'
        status('transferring', commit=commit, transfer_route=route)
        remote_check(target, remote)
        require_parked()
        storage = remote_storage(target, folder, commit)
        status('transferring', commit=commit, storage=storage, transfer_route=route)
        require_parked()
        def transfer():
          nonlocal target, route
          try:
            remote_check(target, remote)
            require_parked()
            scp_files(target, folder, remote, on_progress)
          except (UpdateError, subprocess.TimeoutExpired) as error:
            if not isinstance(target, PinnedWifiTarget) or not transient_link_error(error):
              raise
            # Same pinned host, same staging directory. Never change paths
            # once preflight/install starts or retry an ambiguous dispatch.
            target, route = usb_target, 'usb_fallback'
            status('transferring', commit=commit, storage=storage, transfer_route=route,
                   detail='Wi-Fi 전송 중단 · USB 경로 재검증')
            raise
        retry_before_install(transfer, lambda attempt, delay: status('transferring', commit=commit,
          storage=storage, transfer_route=route, retry_attempt=attempt, retry_delay_s=delay,
          detail='통신 중단 · 검증된 파일 다시 전송'))
        require_parked()
        status('preflight', commit=commit)
        remote_preflight(target, remote, digest)
        require_parked()
        # Capture the old status BEFORE launching systemd-run. The new worker
        # is detached and may start after the first observer poll.
        baseline_status = ssh(target, 'cat /opt/carrot-jetlink/updates/nexo-install-status.json || true',
                              timeout=20).strip()
        status('installing', commit=commit, detail='젯슨 독립 설치 작업 실행')
        attempt = remote_install(target, remote, digest)
        status('verifying', commit=commit, detail='젯슨 설치 완료 및 복구 확인 중')
        detail = observe_install(target, commit, baseline_status=baseline_status, attempt=attempt)
      status('completed', commit=commit, detail=detail, storage=storage)
    except Exception as error:
      try:
        previous = json.loads(STATUS.read_text(encoding='utf-8'))
      except (OSError, ValueError):
        previous = {}
      failed_stage = previous.get('stage') if previous.get('commit') == commit else None
      code, advice, retry_safe = classify_failure(failed_stage, error)
      # SSH loss after dispatch is not proof the detached installer failed.
      # Keep the management lockout until the remote result is reconciled.
      uncertain = failed_stage in ('installing', 'verifying') and code not in ('UPDATE_LOCK_BUSY', 'INSTALL_ROLLBACK')
      status('unknown' if uncertain else 'failed', commit=commit, failed_stage=failed_stage,
                    failure_code=code, advice=advice, retry_safe=False if uncertain else retry_safe,
                    storage=storage,
                    detail=(type(error).__name__ + ': ' + str(error))[-700:])
      raise



def classify_failure(stage, error):
  """Non-secret, actionable update failure codes. No automatic retry."""
  # TimeoutExpired stringifies the entire argv, including SHA256SUMS.
  # Classify the typed transport failure before inspecting arbitrary text.
  if isinstance(error, subprocess.TimeoutExpired) and stage in ('checking_jetson_ssh', 'transferring'):
    return 'JETSON_LINK', '젯슨 전송 또는 SSH 응답 시간 초과입니다. Wi-Fi/USB 연결을 확인해 주세요.', True
  chain = []
  current = error
  for _ in range(3):
    if current is None:
      break
    chain.append(str(current).lower())
    current = current.__cause__
  message = ' '.join(chain)
  if 'nexo_update_lock_busy' in message or ('nexo-hud-repair.service' in message and 'already exists' in message):
    return 'UPDATE_LOCK_BUSY', *UPDATE_FAILURE_GUIDANCE['UPDATE_LOCK_BUSY']
  if isinstance(error, GitHubRateLimited) or 'rate limit' in message or 'github api 요청 제한' in message:
    return 'GITHUB_RATE_LIMIT', 'GitHub API 요청 한도 초과입니다. 제한 해제 후 수동으로 다시 확인해 주세요.', True
  if 'protected_storage:' in message or 'unsupported protected sd layout' in message:
    return 'PROTECTED_STORAGE', *UPDATE_FAILURE_GUIDANCE['PROTECTED_STORAGE']
  if any(s in message for s in ('data_space', 'free data space', 'no space left on device')):
    return 'DATA_SPACE', 'DATA 여유 공간이 부족합니다. 보호된 모델·엔진·롤백 파일은 보존됩니다.', True
  if any(s in message for s in ('offroad', 'p단', '완전 정지')):
    return 'PARKING_SAFETY', '정지 및 P단 확인 상태를 확인해 주세요.', False
  if any(s in message for s in ('checksum', 'sha256', 'digest', '해시', '서명')):
    return 'PACKAGE_INTEGRITY', '무결성 확인 실패입니다. 해당 릴리스를 재검증해 주세요.', False
  if '아직 생성되지' in message or ('404' in message and stage == 'checking'):
    return 'PACKAGE_NOT_READY', 'HUD 릴리스 생성 상태를 확인해 주세요.', True
  if 'permission denied' in message or 'publickey' in message or '인증' in message:
    return 'SSH_AUTH', '콤마4에서 젯슨의 SSH 공개키 인증을 확인해 주세요.', True
  if stage in ('checking_jetson_ssh', 'transferring') or any(
      s in message for s in ('connection refused', 'connection timed out', 'no route to host')):
    return 'JETSON_LINK', '젯슨 전원과 USB-NCM 및 SSH 연결을 확인해 주세요.', True
  if stage in ('checking', 'downloading'):
    return 'GITHUB_OR_DOWNLOAD', '콤마4 인터넷 연결과 GitHub 릴리스를 점검해 주세요.', True
  if '롤백' in message or 'rollback' in message:
    return 'INSTALL_ROLLBACK', '설치 이력을 확인하고 자동 재시도하지 마세요.', False
  if stage in ('preflight', 'installing', 'verifying'):
    return 'REMOTE_INSTALL_OR_VERIFY', '설치 결과를 확인하기 전에는 재설치하지 마세요.', False
  return 'UNKNOWN_FAILURE', '실패 단계 및 원격 로그를 확인해 주세요.', False



# Export ONLY known non-secret fields. Raw update errors may contain SSH
# destinations or command output and must never enter the diagnostic ZIP.
ACTIVE_STAGES = ('checking', 'downloading', 'checking_jetson_ssh', 'transferring', 'preflight', 'installing', 'verifying')
BLOCKING_STAGES = (*ACTIVE_STAGES, 'unknown')
UPDATE_DIAGNOSTIC_STAGES = frozenset((*BLOCKING_STAGES, 'idle', 'completed', 'failed'))
UPDATE_FAILURE_GUIDANCE = {
  'PROTECTED_STORAGE': ('APP 읽기 전용, DATA 바인드, 복제 디스크 중복 여부를 확인하세요.', False),
  'UPDATE_LOCK_BUSY': ('다른 업데이트 작업과 겹쳤습니다. 해당 작업 종료 후 설치 버전과 차량 안전 상태를 다시 확인하고 필요할 때 수동으로 재시도하세요.', True),
  'DATA_SPACE': ('DATA 여유 공간과 안전 정리 결과를 확인하세요. 모델·엔진·롤백 파일은 수동 삭제하지 마세요.', True),
  'PARKING_SAFETY': ('차량이 완전히 정지하고 P단이 확인되는지 점검해 주세요.', False),
  'PACKAGE_INTEGRITY': ('패키지 SHA256 및 GitHub 릴리스 출처를 다시 확인해 주세요.', False),
  'PACKAGE_NOT_READY': ('메인 커밋에 해당하는 젯슨 패키지 생성 상태를 확인해 주세요.', True),
  'SSH_AUTH': ('콤마4에서 젯슨 SSH 공개키 인증을 확인해 주세요.', True),
  'JETSON_LINK': ('젯슨 전원과 USB-NCM 및 SSH 통신 상태를 확인해 주세요.', True),
  'GITHUB_OR_DOWNLOAD': ('콤마4의 인터넷 연결과 GitHub 릴리스 다운로드 상태를 확인해 주세요.', True),
  'GITHUB_RATE_LIMIT': ('GitHub API 요청 한도 초과입니다. 제한 해제 후 수동으로 다시 확인해 주세요.', True),
  'INSTALL_ROLLBACK': ('젯슨 설치 및 롤백 이력을 먼저 검토하고 재설치하지 마세요.', False),
  'REMOTE_INSTALL_OR_VERIFY': ('젯슨 설치 완료 여부를 먼저 확인한 후 다음 조치를 결정하세요.', False),
  'UNKNOWN_FAILURE': ('실패 단계와 업데이트 로그를 확인해 주세요.', False),
  'LEGACY_UNCLASSIFIED': ('예전 업데이트 기록에는 원인 코드가 없습니다. 작업 로그를 확인해 주세요.', False),
}


def export_update_diagnostic(status, *, now=None, installed_commit=None):
  """Read-only and credential-free summary of the LAST Comma-driven Jetson HUD update.

  This does not inspect or change the remote Jetson. Historic attempts are not
  archived; the status file describes only the most recently recorded attempt.
  """
  data = status if isinstance(status, dict) else {}
  stage = data.get('stage')
  stage = stage if isinstance(stage, str) and stage in UPDATE_DIAGNOSTIC_STAGES else 'unknown'
  recorded = stage != 'idle' and bool(data)
  failed_stage = data.get('failed_stage')
  failed_stage = failed_stage if isinstance(failed_stage, str) and failed_stage in UPDATE_DIAGNOSTIC_STAGES else None
  code = data.get('failure_code')
  code = code if stage == 'failed' and isinstance(code, str) and code in UPDATE_FAILURE_GUIDANCE else None
  if stage == 'failed' and code is None:
    code = 'LEGACY_UNCLASSIFIED'
  guidance, retry_eligible = UPDATE_FAILURE_GUIDANCE[code] if code else (None, None)
  stamp = data.get('updated')
  stamp = stamp if type(stamp) is int and stamp > 0 else None
  current = time.time() if now is None else now
  age = current - stamp if stamp is not None and type(current) in (int, float) else None
  age = round(age, 1) if age is not None and 0 <= age < 366 * 24 * 3600 else None
  commit = data.get('commit')
  commit = commit if isinstance(commit, str) and SHA.fullmatch(commit) else None
  installed = installed_commit if isinstance(installed_commit, str) and SHA.fullmatch(installed_commit) else None
  matches = commit == installed if recorded and commit and installed else None
  if stage == 'failed' and matches is True:
    retry_eligible = False
    if code == 'UPDATE_LOCK_BUSY':
      guidance = '대상 버전이 이미 설치되어 있습니다. 서비스 상태와 실제 HUD 화면을 확인해 주세요.'
  completion_note = ('젯슨에서 확인한 설치 버전과 업데이트 대상이 일치합니다.' if matches is True else
                     '젯슨의 현재 설치 버전이 마지막 업데이트 대상과 다릅니다.' if matches is False else
                     '마지막 작업이 완료되었다고 기록되어 있습니다. 젯슨 실제 버전은 별도 확인이 필요합니다.')
  return {'schema_version': 1, 'read_only': True,
          'source': 'comma4_local_jetson_hud_updater_status',
          'has_last_attempt': recorded,
          'stage': stage if recorded else 'idle',
          'last_recorded_at_unix': stamp if recorded else None,
          'record_age_s': age if recorded else None,
          'target_commit': commit if recorded else None,
          'jetson_installed_commit': installed, 'installed_matches_target': matches,
          'failed_stage': failed_stage if stage == 'failed' else None,
          'failure_code': code,
          'guidance': guidance, 'manual_retry_possible_after_checks': retry_eligible,
          'status_note': (
             '마지막 업데이트 작업 기록이 없습니다.' if not recorded else
             '업데이트 기록의 상태를 확인할 수 없습니다. 설치 성공을 의미하지 않습니다.' if stage == 'unknown' else
             completion_note if stage == 'completed' else
             '이전 실패 기록입니다. 현재 설치 버전은 해당 작업의 대상과 일치합니다.' if stage == 'failed' and matches is True else
             '마지막 작업 실패 기록입니다. 자동 재시도는 수행하지 않습니다.' if stage == 'failed' else
             '마지막 기록은 진행 단계이며 현재 실제 실행 여부는 별도로 확인해야 합니다.'),
          'privacy_note': 'SSH 주소, 비밀키, 원본 오류 문구 및 명령 출력은 ZIP에 넣지 않습니다.',
          'limitations': '콤마4의 최근 1회 HUD 업데이트 기록과 수집 시점에 젯슨에서 확인 가능한 설치 버전을 표시합니다.'}


def format_update_diagnostic(value):
  """Concise human-readable companion for the unified diagnostic ZIP."""
  return '\n'.join((
    '엑스플러스 · 젯슨 업데이트 원인별 진단 (콤마4 읽기 전용)',
    '최근 업데이트 기록: ' + ('있음' if value.get('has_last_attempt') else '없음'),
    '마지막 상태: ' + str(value.get('stage') or 'unknown'),
    '실패 단계: ' + str(value.get('failed_stage') or '해당 없음'),
    '실패 코드: ' + str(value.get('failure_code') or '해당 없음'),
    '권장 점검: ' + str(value.get('guidance') or '별도 점검 안내 없음'),
    '수동 재시도 검토 가능: ' + str(value.get('manual_retry_possible_after_checks')),
    '대상 커밋: ' + str(value.get('target_commit') or '확인 불가'),
    '젯슨 설치 커밋: ' + str(value.get('jetson_installed_commit') or '확인 불가'),
    '기록 경과 초: ' + str(value.get('record_age_s')),
    '상태 안내: ' + str(value.get('status_note')),
    '수집 범위: ' + str(value.get('limitations')),
    '보안 안내: ' + str(value.get('privacy_note')),
  )) + '\n'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--target', required=True)
  parser.add_argument('--commit', required=True)
  args = parser.parse_args()
  from openpilot.tools.jetson.terminal_progress import terminal_progress
  with terminal_progress() as progress:
    apply(args.target, args.commit, on_progress=progress)


if __name__ == '__main__':
  main()
