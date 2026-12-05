"""Operator-only persistence of an existing Wi-Fi profile or confirmed Comma public key."""
import argparse
import base64
import configparser
import hashlib
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess
import sys
import tempfile

from openpilot.tools.jetson.protected_install import DATA, ROOT, storage_guard, sync_dir


def preserve_wifi(name, storage, directory=Path('/etc/NetworkManager/system-connections'), *, owner=0):
  if not re.fullmatch(r'[^/\\\x00-\x1f]{1,200}\.nmconnection', name) or directory.is_symlink():
    raise ValueError('Expected one local NetworkManager profile filename')
  profile = directory / name
  with storage.locked(), storage.setup_mount(writable=True) as backup:
    locations = storage.data_identity()
    if locations != [DATA / 'identity']:
      raise ValueError('Protected DATA identity directory unavailable')
    destinations = locations + ([backup] if backup is not None else [])
    for target in destinations:
      if target.is_symlink() or (target.exists() and (target.stat().st_uid != owner or target.stat().st_mode & 0o022)):
        raise ValueError('Unsafe identity directory')
    previous = storage.latest(destinations)
    if previous is None:
      raise ValueError('No verified factory identity record; use approved image provisioning first')
    fd = os.open(profile, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
      meta = os.fstat(fd)
      if not stat.S_ISREG(meta.st_mode) or meta.st_uid != owner or meta.st_mode & 0o077 or not 0 < meta.st_size <= 32768:
        raise ValueError('Expected a private root-owned profile')
      data = stream.read(32769)
    cfg = configparser.ConfigParser(interpolation=None, strict=False)
    try:
      cfg.read_string(data.decode())
    except (UnicodeError, configparser.Error):
      raise ValueError('Invalid NetworkManager profile') from None
    if cfg.get('connection', 'type', fallback='') not in ('wifi', '802-11-wireless'):
      raise ValueError('Selected profile is not Wi-Fi')
    files = dict(previous['files'])
    files['etc/NetworkManager/system-connections/' + name] = base64.b64encode(data).decode()
    storage.save(destinations, files)
    if (storage.latest(locations) or {}).get('files') != files:
      raise RuntimeError('Wi-Fi persistence on DATA not verified')


def approved_host_line(records, expected):
  lines = set()
  for record in records.splitlines():
    if not record or record.startswith('#'):
      continue
    fields = record.split()
    if len(fields) < 3 or fields[0].startswith('@') or fields[1] != 'ssh-ed25519':
      raise ValueError('Conflicting existing host trust')
    blob = base64.b64decode(fields[2], validate=True)
    if (len(blob) != 51 or not blob.startswith(b'\0\0\0\x0bssh-ed25519\0\0\0\x20')
        or 'SHA256:' + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip('=') != expected):
      raise ValueError('Existing trust differs from the confirmed Comma fingerprint')
    lines.add('192.168.100.127 ssh-ed25519 ' + fields[2] + '\n')
  if len(lines) != 1:
    raise ValueError('No unambiguous approved Comma host key')
  return lines.pop().encode('ascii')


def preserve_host(expected):
  account = pwd.getpwnam('jetlink')
  records = []
  for name in ('known_hosts', 'known_hosts2'):
    path = Path(account.pw_dir) / '.ssh' / name
    if path.is_symlink() or path.parent.is_symlink():
      raise ValueError('Unsafe SSH trust file')
    if not path.exists():
      continue
    st = path.stat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != account.pw_uid or st.st_mode & 0o022 or st.st_size > 131072:
      raise ValueError('Unsafe SSH trust file metadata')
    proc = subprocess.run(['/usr/bin/ssh-keygen', '-F', '192.168.100.127', '-f', str(path)], cwd='/',
                          user=account.pw_uid, group=account.pw_gid, extra_groups=[], timeout=3,
                          capture_output=True, text=True)
    if proc.returncode not in (0, 1):
      raise ValueError('Cannot read approved host trust')
    records.append(proc.stdout)
  data = approved_host_line('\n'.join(records), expected)
  target = ROOT / 'updater/nexo-comma-host-key.pub'
  directory = target.parent.lstat()
  if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != 0 or directory.st_mode & 0o022:
    raise ValueError('Unsafe persistent updater directory')
  # Publish a fully flushed seed without replacing concurrent or conflicting trust.
  with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
    tmp.write(data)
    tmp.flush()
    os.fchmod(tmp.fileno(), 0o644)  # public host seed must be readable after dropping privileges
    os.fsync(tmp.fileno())
    try:
      os.link(tmp.name, target)
    except FileExistsError:
      st = target.lstat()
      if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022 or st.st_size != len(data) or target.read_bytes() != data:
        raise ValueError('Existing persistent host seed conflicts; refusing replacement') from None
    sync_dir(target.parent)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument('--wifi-profile')
  selection.add_argument('--comma-host-fingerprint')
  args = parser.parse_args()
  storage_guard()
  if args.wifi_profile is not None:
    # The base image owns its FORMAT 1/2 partition resolver, lock, checksummed
    # slots and boot restore. Preserve every other entry in its latest generation.
    directory = Path('/usr/lib/carrot-jetlink-storage')
    for path in (directory, directory / 'protected_storage.py', directory / 'persistent_state.py'):
      meta = path.lstat()
      expected_type = stat.S_ISDIR if path == directory else stat.S_ISREG
      if not expected_type(meta.st_mode) or meta.st_uid != 0 or meta.st_mode & 0o022:
        raise ValueError('Unsafe protected image helper')
    sys.path.insert(0, str(directory))
    import protected_storage
    preserve_wifi(args.wifi_profile, protected_storage)
  else:
    preserve_host(args.comma_host_fingerprint)
  print('Selected approved network identity persisted on protected DATA')


if __name__ == '__main__':
  main()
