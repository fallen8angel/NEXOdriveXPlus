"""DATA-only protected-image installation and boot recovery; never writes the base OS.

Copied to the persistent updater directory. Its small updater wrapper delegates
to the saved Carrot updater when Carrot is selected and keeps the Carrot channel
from replacing an explicitly installed NEXO runtime. An unfinished installation
restores the previous release and model before boot starts either USB owner.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
import pwd
import stat
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path('/opt/carrot-jetlink')
DATA = Path('/run/carrot-data')
STORAGE_CONFIG = Path('/etc/carrot-jetlink-protected.json')
STORAGE_STATE = Path('/run/carrot-storage.json')
UPDATE_LOCK = Path('/run/carrot-jetlink-update.lock')
AUTO_DEFERRED = Path('/run/nexo-automatic-deferred.json')
BUSY_RECEIPT = Path('/run/nexo-hud-install-lock-busy')
UNITS = ('carrot-jetlink.service', 'carrot-jetlink-hud.service')
WRAPPER = "# NEXO protected updater bridge v1\nimport runpy\nrunpy.run_path('/opt/carrot-jetlink/updater/nexo_protected.py', run_name='__main__')\n"


SSH_KEY_SEED = ROOT / 'updater/nexo-comma-authorized-key.pub'


def restore_boot_ssh_key(root=ROOT, home=Path('/home/jetlink'), *, expected_seed_owner=0):
  """Reapply ONE operator-approved Comma public key from persistent DATA.

  The protected Jetson factory mounts /home and /etc as volatile overlays:
  ~/.ssh/authorized_keys is lost on reboot. The existing protected updater
  executes "activate" at boot before the HUD services. Reapply only a valid,
  root-owned, non-symlink ED25519 public key; never overwrite factory keys.
  No SSH private key or base OS partition is touched.
  """
  seed = root / 'updater/nexo-comma-authorized-key.pub'
  if not seed.exists():
    return False
  metadata = seed.lstat()
  if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != expected_seed_owner
      or metadata.st_mode & 0o022):
    raise ValueError('Persistent SSH seed must be root-owned regular file without group/other write permission')
  if metadata.st_size <= 0 or metadata.st_size > 1024:
    raise ValueError('Persistent SSH key file has invalid length')
  raw = seed.read_bytes().strip()
  try:
    parts = raw.decode('ascii').split()
  except UnicodeDecodeError as error:
    raise ValueError('Persistent SSH public key must be ASCII') from error
  if len(parts) != 3 or parts[0] != 'ssh-ed25519' or parts[2] != 'comma4-to-jetson':
    raise ValueError('Persistent SSH seed must be the explicit comma4-to-jetson ED25519 key')
  try:
    key_bytes = base64.b64decode(parts[1], validate=True)
  except (ValueError, base64.binascii.Error) as error:
    raise ValueError('Invalid ED25519 public key encoding') from error
  if not key_bytes.startswith(b'\x00\x00\x00\x0bssh-ed25519') or len(key_bytes) != 51:
    raise ValueError('Invalid ED25519 public key structure')
  account = pwd.getpwnam('jetlink')
  if not home.is_dir() or home.is_symlink() or home.stat().st_uid != account.pw_uid:
    raise ValueError('Jetson home is not the expected jetlink-owned directory')
  directory = home / '.ssh'
  if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
    raise ValueError('SSH directory is not a real directory')
  directory.mkdir(mode=0o700, exist_ok=True)
  os.chown(directory, account.pw_uid, account.pw_gid)
  os.chmod(directory, 0o700)
  authorized = directory / 'authorized_keys'
  if authorized.is_symlink() or (authorized.exists() and not authorized.is_file()):
    raise ValueError('authorized_keys is not a regular file')
  existing = authorized.read_bytes() if authorized.exists() else b''
  if len(existing) > 131072:
    raise ValueError('Existing authorized_keys unexpectedly large')
  # Identity comparison ignores user-editable trailing comments. Never erase
  # previously approved Windows/factory keys on this volatile overlay.
  tokens = (tuple(line.split()[:2]) for line in existing.splitlines())
  if (parts[0].encode(), parts[1].encode()) in tokens:
    os.chown(authorized, account.pw_uid, account.pw_gid)
    os.chmod(authorized, 0o600)
    return False
  combined = existing.rstrip(b'\n') + (b'\n' if existing else b'') + raw + b'\n'
  durable(authorized, combined, mode=0o600)
  os.chown(authorized, account.pw_uid, account.pw_gid)
  return True


def restore_comma_host_key(root=ROOT, home=Path('/home/jetlink'), *, expected_seed_owner=0):
  """Restore a separately operator-approved, fixed peer public host key.

  Run as jetlink, never as root on files in the user's volatile home.
  The DATA seed is public, root-owned and not writable by the SSH user.
  Do not scan the network, replace existing trust, or change SSH options.
  """
  seed = root / 'updater/nexo-comma-host-key.pub'
  if not seed.exists() and not seed.is_symlink():
    return False
  fd = os.open(seed, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    metadata = os.fstat(stream.fileno())
    if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != expected_seed_owner
        or metadata.st_mode & 0o022 or not 0 < metadata.st_size <= 1024):
      raise ValueError('Unsafe persistent Comma host key seed')
    raw = stream.read(1025)
  parts = raw.decode('ascii').strip().split()
  if len(parts) != 3 or parts[:2] != ['192.168.100.127', 'ssh-ed25519'] or len(raw.splitlines()) != 1:
    raise ValueError('Expected one fixed Comma ED25519 host key')
  blob = base64.b64decode(parts[2], validate=True)
  if len(blob) != 51 or not blob.startswith(b'\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20'):
    raise ValueError('Invalid ED25519 host key structure')
  account = pwd.getpwnam('jetlink')
  if os.geteuid() != account.pw_uid or home.is_symlink() or not home.is_dir() or home.stat().st_uid != account.pw_uid:
    raise ValueError('Host key restore requires the jetlink-owned home and unprivileged account')
  directory = home / '.ssh'
  if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
    raise ValueError('Unsafe SSH directory')
  directory.mkdir(mode=0o700, exist_ok=True)
  if directory.stat().st_uid != account.pw_uid or directory.stat().st_mode & 0o077:
    raise ValueError('Unsafe SSH directory ownership or mode')
  known = directory / 'known_hosts'
  already = False
  for path in (known, directory / 'known_hosts2'):
    if path.is_symlink():
      raise ValueError('Unsafe known_hosts symlink')
    if not path.exists():
      continue
    meta = path.lstat()
    if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != account.pw_uid
        or meta.st_mode & 0o022 or meta.st_size > 131072):
      raise ValueError('Unsafe known_hosts metadata')
    found = subprocess.run(['ssh-keygen', '-F', parts[0], '-f', str(path)],
                           capture_output=True, text=True, timeout=3, check=False)
    if found.returncode not in (0, 1):
      raise ValueError('Cannot inspect existing host records')
    matches = [line.split() for line in found.stdout.splitlines() if line and not line.startswith('#')]
    if found.returncode == 0 and not matches:
      raise ValueError('Unrecognized existing host records')
    for match in matches:
      # Refuse revoked keys, CA markers, and any conflicting key. Hashed
      # host names are resolved by ssh-keygen; never rewrite those records.
      if len(match) < 3 or match[0].startswith('@') or match[1:3] != parts[1:]:
        raise ValueError('Existing Comma host trust conflicts; refusing restore')
      already = True
  if already:
    return False
  old = known.read_bytes() if known.exists() else b''
  value = old.rstrip(b'\n') + (b'\n' if old else b'') + (' '.join(parts) + '\n').encode('ascii')
  if len(value) > 131072:
    raise ValueError('Host key file would exceed bound')
  durable(known, value, mode=0o600)
  return True


def restore_boot_comma_host_key(root=ROOT):
  """Drop privileges before reading/writing the volatile user's SSH files."""
  seed = root / 'updater/nexo-comma-host-key.pub'
  if not seed.exists() and not seed.is_symlink():
    return False
  account = pwd.getpwnam('jetlink')
  if os.geteuid() == account.pw_uid:
    return restore_comma_host_key(root)
  if os.geteuid() != 0:
    raise ValueError('Unexpected updater account')
  script = "import runpy,sys; m=runpy.run_path(sys.argv[1]); print(int(m['restore_comma_host_key'](m['Path'](sys.argv[2]))))"
  completed = subprocess.run([sys.executable, '-I', '-c', script, str(Path(__file__).resolve()), str(root)],
                             cwd='/', env={'PATH': '/usr/bin:/bin', 'HOME': '/home/jetlink'},
                             user=account.pw_uid, group=account.pw_gid, extra_groups=[],
                             capture_output=True, text=True, timeout=15, check=True)
  return completed.stdout.strip() == '1'


def ncm_helper():
  # The boot guard is copied outside current, so interrupted selection can be
  # recovered before importing either release's server or GPU modules.
  path = Path(__file__).with_name('protected_ncm.py')
  if not path.is_file():
    path = ROOT / 'updater/nexo_ncm.py'
  if not path.is_file():
    raise RuntimeError('Protected NCM helper is missing; use the complete verified bundle')
  spec = importlib.util.spec_from_file_location('nexo_protected_ncm', path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def digest(path):
  result = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(4 << 20), b''):
      result.update(block)
  return result.hexdigest()


def durable(path, value, mode=0o644):
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.nexo-', delete=False) as stream:
      temporary = Path(stream.name)
      stream.write(value)
      stream.flush()
      os.fsync(stream.fileno())
    os.chmod(temporary, mode)
    os.replace(temporary, path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)
  sync_dir(path.parent)


def sync_dir(path):
  if os.name == 'posix':
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
      os.fsync(descriptor)
    finally:
      os.close(descriptor)


def store(path, value):
  durable(path, json.dumps(value, allow_nan=False).encode())


def run(*args, timeout=30, cwd=None):
  return subprocess.check_output(args, text=True, timeout=timeout, cwd=cwd, stderr=subprocess.STDOUT).strip()


def block_number(path):
  info = path.lstat()
  if not stat.S_ISBLK(info.st_mode):
    raise ValueError(f'Expected a direct block device: {path}')
  number = f'{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}'
  kernel = (Path('/sys/dev/block') / number).resolve(strict=True)
  if kernel.name != path.name or kernel.name != kernel.parent.name + 'p' + (kernel / 'partition').read_text().strip():
    raise ValueError(f'Kernel partition identity mismatch: {path}')
  return number


def mounted_at(path):
  if path.resolve(strict=True) != path:
    raise ValueError(f'Mount path contains a symlink: {path}')
  rows = json.loads(run('findmnt', '-J', '-M', str(path), '-o', 'TARGET,MAJ:MIN,FSTYPE,OPTIONS,FSROOT'))['filesystems']
  if len(rows) != 1 or rows[0]['target'] != str(path):
    raise ValueError(f'Expected an exact mount at {path}')
  return rows[0]


def protected_layout(marker, mounts, devices):
  # lsblk MAJ:MIN is the kernel identity. SOURCE may legitimately read /dev/root
  # or UUID=... and an unrelated disk may have the same filesystem labels.
  legacy = {'format': 1, 'root': '/dev/mmcblk0p1', 'data': '/dev/mmcblk0p17', 'setup': '/dev/mmcblk0p16'}
  if not isinstance(marker, dict) or type(marker.get('format')) is not int or marker not in (legacy, {'format': 2, 'layout': 'carrot-r2-sd-nvme'}):
    raise ValueError('Unsupported protected storage format')
  app, data, runtime = mounts
  roots = [v for v in devices if v['maj:min'] == app['maj:min'] and v['type'] == 'part']
  if len(roots) != 1:
    raise ValueError('Root mount has no unique kernel partition identity')
  disk = roots[0]['pkname'] or ''
  if not re.fullmatch(r'mmcblk[0-9]+|nvme[0-9]+n[0-9]+', disk) or (marker == legacy and disk != 'mmcblk0'):
    raise ValueError('Unexpected protected boot disk')
  disks = [v for v in devices if v['type'] == 'disk' and v['kname'] == disk]
  if len(disks) != 1 or int(disks[0]['size']) <= 0:
    raise ValueError('Missing physical boot disk')
  parts = {}
  for role, number in (('app', 1), ('efi', 10), ('setup', 16), ('data', 17)):
    name = f'{disk}p{number}'
    rows = [v for v in devices if v['kname'] == name and v['pkname'] == disk and v['type'] == 'part']
    if len(rows) != 1 or rows[0]['maj:min'] != block_number(Path('/dev') / name):
      raise ValueError(f'Invalid {role} device on boot disk')
    part = rows[0]
    uuid = (part['partuuid'] or '').lower()
    if not re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', uuid):
      raise ValueError(f'Missing or invalid {role} PARTUUID')
    if any(v['maj:min'] != part['maj:min'] and (v['partuuid'] or '').lower() == uuid for v in devices):
      raise ValueError(f'Duplicate {role} PARTUUID; disconnect the cloned boot medium')
    parts[role] = part
  if (app['maj:min'] != parts['app']['maj:min'] or app['fsroot'] != '/' or app['fstype'] != 'ext4'
      or 'ro' not in app['options'].split(',') or parts['app']['ro'] not in (True, 1, '1')):
    raise ValueError('APP must be partition 1, mounted read-only and block read-only')
  if marker['format'] == 2 and parts['app']['partuuid'].lower() != 'd3fb8cf2-60ea-44b1-bec1-63a7417719cf':
    raise ValueError('Incorrect Carrot R2 APP PARTUUID')
  if parts['setup']['label'] != 'CARROTSETUP' or parts['setup']['fstype'] != 'vfat' or parts['efi']['fstype'] != 'vfat':
    raise ValueError('Invalid EFI or SETUP partition')
  if parts['data']['label'] != 'CARROTDATA' or parts['data']['ro'] not in (False, 0, '0'):
    raise ValueError('Expected writable CARROTDATA partition 17')
  for mount, fsroot in ((data, '/'), (runtime, '/runtime')):
    if (mount['maj:min'] != parts['data']['maj:min'] or mount['fsroot'] != fsroot
        or mount['fstype'] != 'ext4' or 'rw' not in mount['options'].split(',')):
      raise ValueError(f'Unexpected DATA mount, device, or runtime bind: {mount["target"]}')
  return {'format': marker['format'], 'medium': 'NVMe SSD' if disk.startswith('nvme') else 'microSD',
          'disk': disk, 'disk_bytes': int(disks[0]['size']), 'app_read_only': True,
          'partitions': {role: '/dev/' + v['kname'] for role, v in parts.items()}}


def storage_guard():
  try:
    return checked_storage()
  except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
    raise ValueError(f'PROTECTED_STORAGE: {error}') from error


def checked_storage():
  if os.geteuid() != 0 or os.uname().machine != 'aarch64':
    raise RuntimeError('Root on the supported Jetson is required')
  def marker(path):
    if path.is_symlink():
      raise ValueError(f'Unexpected storage marker symlink: {path}')
    return json.loads(path.read_text())
  config = marker(STORAGE_CONFIG)
  state = marker(STORAGE_STATE)
  if not isinstance(state, dict) or state.get('state') != 'protected' or state.get('system_read_only') is not True:
    raise ValueError('Protected storage is not ready')
  mounts = [mounted_at(p) for p in (Path('/'), DATA, ROOT)]
  devices = json.loads(run('lsblk', '--bytes', '--json', '--list', '-o',
                           'KNAME,PKNAME,MAJ:MIN,TYPE,SIZE,RO,PARTUUID,LABEL,FSTYPE'))['blockdevices']
  layout = protected_layout(config, mounts, devices)
  efi = Path('/boot/efi')
  efi_mounted = efi.is_mount()
  if efi_mounted:
    mount = mounted_at(efi)
    if (mount['maj:min'] != block_number(Path(layout['partitions']['efi'])) or mount['fsroot'] != '/'
        or mount['fstype'] != 'vfat' or 'ro' not in mount['options'].split(',')):
      raise ValueError('EFI mount must be read-only partition 10 on the boot disk')
  if (DATA / 'runtime').is_symlink() or not ROOT.samefile(DATA / 'runtime'):
    raise ValueError('Runtime bind does not identify DATA/runtime')
  if marker(ROOT / 'protected-runtime.json') != {'format': 1}:
    raise ValueError('Persistent runtime marker is missing')
  for path in ('releases', 'cache', 'cache/models', 'cache/engines', 'updater', 'updates'):
    candidate = ROOT / path
    if candidate.is_symlink() or (candidate.exists() and candidate.stat().st_dev != ROOT.stat().st_dev):
      raise ValueError(f'Runtime directory escapes DATA: {path}')
  if not run('dpkg-query', '-W', '-f=${Version}', 'nvidia-l4t-core').startswith('36.4.7-'):
    raise ValueError('This installer requires L4T 36.4.7')
  usage = shutil.disk_usage(DATA)
  return {**layout, 'verified': True, 'efi_mounted_read_only': True if efi_mounted else None, 'data_total_bytes': usage.total, 'data_used_bytes': usage.used,
          'data_free_bytes': usage.free, 'data_used_pct': round(100 * usage.used / usage.total, 1)}


def storage_health(layout):
  """Optional read-only evidence on the boot namespace identified by storage_guard."""
  data_part = Path(layout['partitions']['data']).name
  try:
    errors = int((Path('/sys/fs/ext4') / data_part / 'errors_count').read_text())
  except (OSError, ValueError):
    errors = None
  result = {'filesystem': 'ext4', 'mounted_rw': True, 'ext4_errors_count': errors}
  if layout['medium'] != 'NVMe SSD':
    return {**result, 'smart_status': 'not_nvme'}
  device = '/dev/' + layout['disk']
  for binary, args in (('nvme', ['smart-log', device, '-o', 'json']), ('smartctl', ['-A', '-j', device])):
    if not shutil.which(binary):
      continue
    try:
      proc = subprocess.run([binary, *args], capture_output=True, text=True, timeout=2)
      if proc.returncode < 0 or (proc.returncode & 7 if binary == 'smartctl' else proc.returncode):
        continue
      raw = json.loads(proc.stdout)
      if binary == 'smartctl':
        raw = raw.get('nvme_smart_health_information_log')
      if not isinstance(raw, dict):
        continue
      fields = {}
      for key in ('unsafe_shutdowns', 'critical_warning', 'media_errors', 'percentage_used'):
        value = raw.get(key)
        if type(value) is int and value >= 0:
          fields[key] = value
        elif isinstance(value, str) and re.fullmatch(r'(?:[0-9]+|0x[0-9a-fA-F]+)', value):
          fields[key] = int(value, 16 if value.startswith('0x') else 10)
      if fields:
        return {**result, 'smart_status': 'observed', 'smart_source': binary, **fields}
    except (ValueError, AttributeError, OSError, subprocess.SubprocessError):
      continue
  return {**result, 'smart_status': 'unavailable'}


def storage_status():
  try:
    report = storage_guard()
  except ValueError as error:
    return {'verified': False, 'error': str(error)[:400]}
  report['health'] = storage_health(report)
  receipt = ROOT / 'updates/nexo-install-status.json'
  try:
    if not receipt.is_symlink() and receipt.stat().st_size <= 16384:
      state = json.loads(receipt.read_text()).get('state')
      if state in ('rolled_back', 'rollback_failed', 'restored_pending_services'):
        report['rollback'] = state
  except (OSError, ValueError):
    pass
  return report


def selected_release():
  link = ROOT / 'current'
  if not link.is_symlink():
    raise ValueError('Existing current release must be a symlink')
  release = link.resolve(strict=True)
  return checked_release(release.name)


def checked_release(name):
  if not isinstance(name, str) or re.fullmatch(r'(?:nexo-)?[0-9a-f]{40}', name) is None:
    raise ValueError('Invalid saved release name')
  release = ROOT / 'releases' / name
  if release.is_symlink() or not release.is_dir() or release.resolve().parent != (ROOT / 'releases').resolve():
    raise ValueError('Release is outside the persistent release directory')
  return release


def switch_release(name):
  checked_release(name)
  temporary = ROOT / 'current.nexo-next'
  temporary.unlink(missing_ok=True)
  temporary.symlink_to('releases/' + name)
  os.replace(temporary, ROOT / 'current')
  sync_dir(ROOT)


def extract(bundle, destination):
  """Validate the entire archive before extracting any file, including on Python 3.10."""
  with tarfile.open(bundle, 'r:gz') as source:
    members = source.getmembers()
    seen, size = set(), 0
    for item in members:
      path = PurePosixPath(item.name)
      if (not item.name or path.is_absolute() or '..' in path.parts or '\\' in item.name
          or ':' in item.name or not (item.isdir() or item.isfile()) or item.name in seen):
        raise ValueError('Unsafe or duplicate bundle member')
      seen.add(item.name)
      size += item.size
      if size > 512 << 20 or len(seen) > 16000:
        raise ValueError('Bundle exceeds extraction budget')
    for item in members:
      path = destination / item.name
      if item.isdir():
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o755)
      else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with source.extractfile(item) as data, path.open('xb') as output:
          shutil.copyfileobj(data, output)
        path.chmod(0o644)


def validate_marker(marker):
  if (marker.get('format') != 1 or re.fullmatch('[0-9a-f]{40}', str(marker.get('source_commit', ''))) is None
      or marker.get('carrot_commit') != 'd0dc96fa32410403dfb2fefff3e2909c11ec109b'
      or marker.get('runtime') != {'arch': 'aarch64', 'l4t': '36.4.7', 'tensorrt': '10.3.0'}):
    raise ValueError('Unsupported NEXO runtime identity')
  model = marker.get('model', {})
  if (re.fullmatch('[0-9a-f]{64}', str(model.get('sha256', ''))) is None
      or type(model.get('nbytes')) is not int or not 0 < model['nbytes'] < 256 << 20 or model.get('frame_skip') != 4):
    raise ValueError('Invalid NEXO model identity')


def recovery_digest(saved):
  return hashlib.sha256(json.dumps(saved, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_transaction(path):
  saved = json.loads(path.read_text())
  if 'recovery_sha256' in saved:
    checksum = saved.pop('recovery_sha256')
    if checksum != recovery_digest(saved):
      raise ValueError('Recovery transaction checksum differs; journal retained')
  return saved


def finish_recovery():
  transaction = ROOT / 'updates/nexo-install-transaction.json'
  saved = read_transaction(transaction)
  if selected_release().name != saved['release'] or not active():
    store(ROOT / 'updates/nexo-install-status.json', {'state': 'rollback_failed', 'release': saved['release'],
                                                    'services_verified': False})
    raise RuntimeError('Previous runtime services are not active; recovery transaction retained')
  if (ROOT / 'updates/nexo-ncm.json').exists():
    try:
      ncm_helper().check_listener()
    except Exception as error:
      store(ROOT / 'updates/nexo-install-status.json', {'state': 'rollback_failed', 'release': saved['release'],
            'services_verified': False, 'recovery_error': str(error)[:1000]})
      raise
  store(ROOT / 'updates/nexo-install-status.json', {'state': 'rolled_back', 'release': saved['release'],
                                                  'services_verified': True, 'physical_hud_verified': False})
  os.sync()
  transaction.unlink()
  sync_dir(transaction.parent)


def recover(restart=False):
  transaction = ROOT / 'updates/nexo-install-transaction.json'
  if not transaction.exists():
    return False
  saved = read_transaction(transaction)
  checked_release(saved['release'])
  raw = base64.b64decode(saved['last_loaded'], validate=True)
  if len(raw) > 65536:
    raise ValueError('Invalid recovery model metadata')
  model = json.loads(raw)
  if re.fullmatch('[0-9a-f]{64}', str(model.get('sha256', ''))) is None:
    raise ValueError('Invalid recovery model identity')
  if 'ncm_previous' in saved:
    helper = ncm_helper()
    previous_config = saved['ncm_previous']
    if previous_config is not None:
      config = helper.validate(json.loads(base64.b64decode(previous_config, validate=True)))
    else:
      config = None
    helper.deactivate(ROOT)
    if config is None:
      helper.config_path(ROOT).unlink(missing_ok=True)
    else:
      store(helper.config_path(ROOT), config)
  switch_release(saved['release'])
  durable(ROOT / 'cache/last-loaded.json', raw)
  # Existing cache is managed by the service account, including remembered model.
  import pwd
  owner = pwd.getpwnam('jetlink')
  os.chown(ROOT / 'cache/last-loaded.json', owner.pw_uid, owner.pw_gid)
  if 'ncm_previous' in saved and config is not None:
    helper.activate(ROOT)
  store(ROOT / 'updates/nexo-install-status.json', {'state': 'restored_pending_services', 'release': saved['release'],
                                                  'services_verified': False})
  os.sync()
  if restart:
    try:
      run('systemctl', 'reset-failed', *UNITS)
      run('systemctl', 'start', *UNITS)
      time.sleep(10)
      finish_recovery()
    except BaseException as error:
      store(ROOT / 'updates/nexo-install-status.json', {'state': 'rollback_failed', 'release': saved['release'],
            'services_verified': False, 'recovery_error': str(error)[:1000]})
      raise
  return True


def install_bridge():
  updater = ROOT / 'updater'
  original, target = updater / 'update_host.carrot-original.py', updater / 'update_host.py'
  identity = updater / 'nexo-carrot-updater.json'
  if target.is_symlink() or original.is_symlink() or identity.is_symlink():
    raise ValueError('Updater files cannot be symlinks')
  if target.read_text() != WRAPPER:
    raw = target.read_bytes()
    expected = {'sha256': hashlib.sha256(raw).hexdigest()}
    # Resume an interruption between the two durable backup writes. An
    # existing backup must still be identical to the unwrapped Carrot updater.
    if original.exists() and original.read_bytes() != raw:
      raise ValueError('Unknown existing updater backup; refusing to overwrite it')
    if identity.exists() and (not original.exists() or json.loads(identity.read_text()) != expected):
      raise ValueError('Carrot updater backup identity differs')
    if not original.exists():
      durable(original, raw)
    if not identity.exists():
      store(identity, expected)
  elif digest(original) != json.loads(identity.read_text())['sha256']:
    raise ValueError('Carrot updater backup checksum differs')
  # The guard lives independently of current; it also runs before USB services
  # when an interrupted install has to be recovered on the next boot.
  durable(updater / 'nexo_protected.py', Path(__file__).read_bytes())
  helper = Path(__file__).with_name('protected_ncm.py')
  if helper.is_file():
    durable(updater / 'nexo_ncm.py', helper.read_bytes())
  durable(target, WRAPPER.encode())


def probe(release, display_only=False):
  report_path = ROOT / 'cache/nexo-probe.json'
  if report_path.is_symlink():
    raise ValueError('Probe report cannot be a symlink')
  report_path.unlink(missing_ok=True)  # Never report a previous attempt as this result.
  command = ['runuser', '-u', 'jetlink', '--', str(ROOT / 'venv/bin/python'),
             str(release / 'openpilot/tools/jetson/protected_probe.py'), str(ROOT / 'cache')]
  if display_only:
    command.append('--display-only')
  process = subprocess.Popen(command, start_new_session=True)
  try:
    if process.wait(timeout=960):
      try:
        detail = json.loads(report_path.read_text()) if report_path.stat().st_size <= 8192 else {}
      except (OSError, ValueError):
        detail = {}
      raise RuntimeError(f"NEXO candidate probe failed at {detail.get('phase', 'unknown (child exited without report)')}: "
                         + str(detail.get('error', 'inspect journal and cache/nexo-probe.json'))[:1000])
  except BaseException:
    try:
      os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    process.wait()
    raise


def active():
  return all(subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0 for unit in UNITS)


def check_services_for_update(display_only):
  if active():
    return
  # A display-only repair must be installable when its renderer service is
  # already failed. Require the existing server and known stopped HUD state;
  # retain all storage, offroad, entry-point, competing-owner and rollback checks.
  if display_only and run('systemctl', 'show', UNITS[0], '-p', 'ActiveState', '--value') == 'active':
    if run('systemctl', 'show', UNITS[1], '-p', 'ActiveState', '--value') in ('failed', 'inactive'):
      return
  raise RuntimeError('Existing server and HUD must be active, except a stopped Display Only HUD repair')


def check_competing_owners():
  for unit in ('nexo-jetlink-server.service', 'nexo-jetson-hud.service', 'jetlink.service', 'jetlink-hud.service'):
    result = subprocess.run(['systemctl', 'is-active', '--quiet', unit], capture_output=True, timeout=5)
    if result.returncode == 0:
      raise RuntimeError(f'Competing optional owner {unit} is active; stop it explicitly offroad before installing')
    if result.returncode not in (3, 4):
      raise RuntimeError(f'Cannot establish optional USB owner state: {unit}')


def software_preflight(release):
  # Stage imports in a fresh target interpreter, with a writable, disposable
  # cwd for vendor log.log. Existing services and their reports are untouched.
  import pwd
  owner = pwd.getpwnam('jetlink')
  with tempfile.TemporaryDirectory(dir=ROOT / 'cache', prefix='.nexo-preflight-') as temporary:
    directory = Path(temporary)
    os.chown(directory, owner.pw_uid, owner.pw_gid)
    command = ['runuser', '-u', 'jetlink', '--', str(ROOT / 'venv/bin/python'), '-I',
               str(release / 'openpilot/tools/jetson/protected_probe.py'), str(directory), '--software-only']
    try:
      run(*command, timeout=90, cwd=directory)
    except subprocess.SubprocessError as error:
      report = directory / 'nexo-probe.json'
      detail = report.read_text()[:4000] if report.is_file() else str(error)
      raise RuntimeError('Candidate software preflight failed: ' + detail) from error


def ensure_candidate_research(data, root, uid, gid, *, parent_uid=0):
  """Provision only the fixed private research sibling of runtime.

  Called by the existing root installer after protected storage validation.
  Never repair/chown an existing directory, follow a link, or change DATA
  ownership, the live runtime or any existing research files.
  """
  name = 'nexo-n16-candidate-research'
  flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
  parent = os.open(data, flags)
  try:
    identity = os.fstat(parent)
    if (identity.st_uid != parent_uid or identity.st_mode & 0o022
        or identity.st_dev != root.stat().st_dev):
      raise ValueError('Research DATA parent ownership or filesystem differs')
    created = False
    try:
      os.mkdir(name, mode=0o700, dir_fd=parent)
      created = True
    except FileExistsError:
      pass
    fd = os.open(name, flags, dir_fd=parent)
    try:
      before = os.fstat(fd)
      if before.st_dev != identity.st_dev:
        raise ValueError('Research directory escapes DATA filesystem')
      if created:
        if before.st_uid != os.geteuid() or before.st_mode & 0o077:
          raise ValueError('New research directory identity differs')
        os.fchmod(fd, 0o700)
        os.fchown(fd, uid, gid)
        os.fsync(fd)
      after = os.fstat(fd)
      named = os.stat(name, dir_fd=parent, follow_symlinks=False)
      if (after.st_uid != uid or after.st_gid != gid
          or stat.S_IMODE(after.st_mode) != 0o700
          or not os.path.samestat(after, named)):
        raise ValueError('Existing research directory is unsafe; no ownership repair attempted')
      if created:
        os.fsync(parent)
      return {'state': 'ready', 'created': created, 'uid': uid, 'gid': gid, 'mode': '0700'}
    finally:
      os.close(fd)
  finally:
    os.close(parent)


def provision_candidate_research():
  # Optional research must not block a normal HUD installation. Refuse
  # unsafe pre-existing paths without changing them and report separately.
  try:
    account = pwd.getpwnam('jetlink')
    result = ensure_candidate_research(DATA, ROOT, account.pw_uid, account.pw_gid)
  except (OSError, ValueError, KeyError) as error:
    result = {'state': 'unavailable', 'error': f'{type(error).__name__}: {error}'[:300]}
  print('NEXO_CANDIDATE_RESEARCH ' + json.dumps(result, sort_keys=True), flush=True)
  return result


def install(bundle, sha256, ncm=None, check_only=False):
  storage_guard()
  display_only = ncm is not None and ncm.get('display_only') is True
  helper = ncm_helper() if ncm is not None else None
  if helper is not None:
    helper.validate(ncm)
    helper.usb_device(helper.discover(ncm['interface']))
    helper.check_runtime_files(ROOT, ncm)
  elif (ROOT / 'updates/nexo-ncm.json').exists():
    raise ValueError('Existing NCM installation requires explicit matching NCM options or offroad rollback')
  if re.fullmatch('[0-9a-f]{64}', sha256) is None or bundle.is_symlink() or digest(bundle) != sha256:
    raise ValueError('Bundle checksum differs')
  updates = ROOT / 'updates'
  updates.mkdir(exist_ok=True)
  for name in ('pending.json', 'transaction.json'):
    if (updates / name).exists():
      raise RuntimeError('A Carrot update is pending; refusing a competing installation')
  if (updates / 'nexo-install-transaction.json').exists():
    raise RuntimeError('An interrupted NEXO install needs boot recovery first')
  previous = selected_release()
  check_competing_owners()
  check_services_for_update(display_only)
  for unit in UNITS:
    command = run('systemctl', 'show', unit, '-p', 'ExecStart', '--value')
    expected = '/opt/carrot-jetlink/current/tools/jetlink/' + ('hud.py' if 'hud' in unit else 'server.py')
    if expected not in command or '/opt/carrot-jetlink/venv/bin/python' not in command:
      raise ValueError('Existing service does not use the expected protected entry point')
  updater_command = run('systemctl', 'show', 'carrot-jetlink-update-apply.service', '-p', 'ExecStart', '--value')
  if '/opt/carrot-jetlink/updater/update_host.py activate' not in updater_command:
    raise ValueError('Boot updater does not use the supported recovery entry point')
  if shutil.disk_usage(ROOT).free < 4 << 30:
    raise RuntimeError('At least 4 GiB free DATA space is required')
  versions = json.loads(run(str(ROOT / 'venv/bin/python'), '-c',
                           'import sys,tensorrt,json;print(json.dumps([list(sys.version_info[:2]),tensorrt.__version__]))'))
  if versions != [[3, 10], '10.3.0']:
    raise ValueError('Installed Python/TensorRT differs from the tested host ABI')
  with tempfile.TemporaryDirectory(dir=ROOT / 'releases', prefix='.nexo-stage-') as temporary:
    candidate = Path(temporary)
    candidate.chmod(0o755)  # The jetlink preflight must be able to traverse it.
    extract(bundle, candidate)
    marker = json.loads((candidate / 'NEXO_RUNTIME.json').read_text())
    validate_marker(marker)
    if ncm is not None and marker['model']['sha256'] != ncm['model_sha256']:
      raise ValueError('Bundle model differs from the explicitly verified comma NEXO model')
    if (candidate / 'SOURCE_COMMIT').read_text().strip() != marker['source_commit']:
      raise ValueError('Bundle commit identities differ')
    if digest(candidate / 'openpilot/tools/jetson/protected_install.py') != digest(Path(__file__)):
      raise ValueError('Installer differs from the committed bundle')
    if helper is not None and digest(candidate / 'openpilot/tools/jetson/protected_ncm.py') != digest(Path(helper.__file__)):
      raise ValueError('NCM helper differs from the committed bundle')
    model = candidate / 'openpilot/selfdrive/modeld/models/driving_supercombo.onnx'
    if model.stat().st_size != marker['model']['nbytes'] or digest(model) != marker['model']['sha256']:
      raise ValueError('Bundled NEXO model checksum differs')
    if helper is not None:
      helper.check_service_prerequisites(candidate)
    software_preflight(candidate)
    if check_only:
      print('NEXO_PREFLIGHT_OK', marker['source_commit'], 'physical_hud_verified=false', flush=True)
      return
    name = 'nexo-' + marker['source_commit']
    release = ROOT / 'releases' / name
    if release.exists():
      if release.is_symlink() or (release / '.nexo-bundle-sha256').read_text() != sha256:
        raise ValueError('Existing release differs from the uploaded bundle')
    else:
      (candidate / '.nexo-bundle-sha256').write_text(sha256)
      candidate.chmod(0o755)
      os.rename(candidate, release)
      sync_dir(release.parent)
  if display_only:
    # This is intentionally after check_only returned and after the checksummed
    # package/ABI preflight, but before any service stop or model switch.
    provision_candidate_research()
  if previous == release and (helper is None or helper.load(ROOT) == ncm):
    print('NEXO_ALREADY_INSTALLED', marker['source_commit'], flush=True)
    return
  model = release / 'openpilot/selfdrive/modeld/models/driving_supercombo.onnx'
  remembered = ROOT / 'cache/last-loaded.json'
  raw = remembered.read_bytes()
  if len(raw) > 65536 or re.fullmatch('[0-9a-f]{64}', str(json.loads(raw).get('sha256', ''))) is None:
    raise ValueError('Previous model recovery metadata is invalid')
  saved = {'release': previous.name, 'last_loaded': base64.b64encode(raw).decode()}
  if helper is not None:
    old_config = helper.load(ROOT)
    saved['ncm_previous'] = base64.b64encode(json.dumps(old_config).encode()).decode() if old_config is not None else None
  # All source staging precedes stopping services. Persist recovery before any
  # GPU probe changes last-loaded.json or current. The bridge never writes /etc.
  # Recovery at the next boot must already understand the active medium
  # before a durable transaction can require it.
  install_bridge()
  journal = {**saved, 'recovery_sha256': recovery_digest(saved)}
  store(updates / 'nexo-install-transaction.json', journal)
  try:
    os.sync()
    run('systemctl', 'stop', *UNITS, timeout=60)
    if any(subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0 for unit in UNITS):
      raise RuntimeError('Existing USB owners did not stop')
    import pwd
    owner = pwd.getpwnam('jetlink')
    destination = ROOT / 'cache/models' / (marker['model']['sha256'][:16] + '.onnx')
    if destination.is_symlink():
      raise ValueError('Model cache cannot be a symlink')
    if destination.exists():
      if digest(destination) != marker['model']['sha256']:
        raise ValueError('A different model occupies the expected cache key')
    else:
      durable(destination, model.read_bytes())
    os.chown(destination, owner.pw_uid, owner.pw_gid)
    store(updates / 'nexo-install-status.json', {'state': 'testing', 'source_commit': marker['source_commit']})
    if display_only:
      probe(release, display_only=True)
    else:
      probe(release)
    loaded = json.loads(remembered.read_text())
    if display_only and remembered.read_bytes() != raw:
      raise ValueError('Display-only probe changed the remembered Carrot model')
    if not display_only and loaded != {'sha256': marker['model']['sha256'], 'frame_skip': 4, 'backend': 'trt'}:
      raise ValueError('NEXO model was not remembered for the next boot')
    switch_release(name)
    if helper is not None:
      store(helper.config_path(ROOT), ncm)
      helper.activate(ROOT, wait=True)
    run('systemctl', 'start', *UNITS)
    time.sleep(10)
    if not active():
      raise RuntimeError('NEXO server/HUD service failed to remain active')
    if helper is not None:
      helper.check_listener()
    # Do not restart the address-owning worker over the live management link.
    # A new boot is required if its in-memory source revision is still old.
    worker_revision = helper.worker_revision_status(ROOT) if helper is not None else None
    store(updates / 'nexo-install-previous.json', journal)
    store(updates / 'nexo-install-status.json', {'state': 'display_only_installed' if display_only else 'installed',
                                               'source_commit': marker['source_commit'], 'display_only': display_only,
                                               'model_sha256': marker['model']['sha256'], 'synthetic_inference': not display_only,
                                               'transport': 'ncm-tcp' if helper is not None else 'usb',
                                               'network_listener_verified': helper is not None,
                                               'ncm_worker_revision': worker_revision,
                                               'vehicle_inference_verified': False, 'physical_hud_verified': False})
    os.sync()
    (updates / 'nexo-install-transaction.json').unlink()
    sync_dir(updates)
    print('NEXO_INSTALL_OK', marker['source_commit'], flush=True)
  except BaseException as original:
    try:
      run('systemctl', 'stop', *UNITS, timeout=60)
      if any(subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0 for unit in UNITS):
        raise RuntimeError('Cannot roll back while an inference/HUD owner remains active')
      recover(restart=True)
    except BaseException as recovery_error:
      store(updates / 'nexo-install-status.json', {'state': 'rollback_failed',
            'error': str(original)[:1000], 'recovery_error': str(recovery_error)[:1000], 'services_verified': False})
      raise RuntimeError(f'Installation failed ({original}); rollback incomplete ({recovery_error}); transaction retained') from original
    raise


def rollback():
  storage_guard()
  if (ROOT / 'updates/nexo-install-transaction.json').exists():
    raise RuntimeError('Interrupted transaction requires recovery before a manual rollback')
  previous = read_transaction(ROOT / 'updates/nexo-install-previous.json')
  checked_release(previous['release'])
  store(ROOT / 'updates/nexo-install-transaction.json', {**previous, 'recovery_sha256': recovery_digest(previous)})
  run('systemctl', 'stop', *UNITS, timeout=60)
  if any(subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0 for unit in UNITS):
    raise RuntimeError('Rollback deferred: existing USB owners did not stop; transaction retained')
  recover(restart=True)


def updater(action):
  storage_guard()
  if action == 'activate':
    # This updater is invoked on every protected Jetson boot. A malformed seed
    # must not prevent the factory boot, recovery path or HUD services.
    try:
      if restore_boot_ssh_key():
        print('NEXO: restored persisted Comma SSH public key', flush=True)
    except Exception as error:
      print(f'NEXO: optional SSH public-key restore skipped: {type(error).__name__}', flush=True)
    try:
      if restore_boot_comma_host_key(ROOT):
        print('NEXO: restored persisted Comma SSH host key', flush=True)
    except Exception as error:
      print(f'NEXO: optional SSH host-key restore skipped: {type(error).__name__}', flush=True)
  if (ROOT / 'updates/nexo-install-transaction.json').exists():
    if action != 'activate' or any(subprocess.run(['systemctl', 'is-active', '--quiet', unit]).returncode == 0 for unit in UNITS):
      raise RuntimeError('Interrupted installation requires boot recovery before USB services start')
    recover()
    # The boot updater is ordered BEFORE HUD/server; waiting for them here
    # deadlocks. A separate job confirms recovery after that boot transaction.
    run('systemd-run', '--no-block', '--collect', '--unit=nexo-rollback-verify',
        '--property=After=carrot-jetlink-update-apply.service ' + ' '.join(UNITS),
        '--property=Wants=' + ' '.join(UNITS),
        '/usr/bin/python3', str(ROOT / 'updater/nexo_protected.py'), 'verify-recovery')
  if (selected_release() / 'NEXO_RUNTIME.json').is_file():
    validate_marker(json.loads((selected_release() / 'NEXO_RUNTIME.json').read_text()))
    if action == 'activate' and (ROOT / 'updates/nexo-ncm.json').exists():
      ncm_helper().activate(ROOT)  # RAM units and address worker restored each boot.
    print('NEXO selected; keeping its pinned model and runtime instead of the Carrot update channel', flush=True)
    return
  original = ROOT / 'updater/update_host.carrot-original.py'
  identity = json.loads((ROOT / 'updater/nexo-carrot-updater.json').read_text())
  if original.is_symlink() or digest(original) != identity['sha256']:
    raise ValueError('Saved Carrot updater checksum differs')
  # Delegate outside our lock: the original updater uses the same lock itself.
  os.execv('/usr/bin/python3', ['/usr/bin/python3', str(original), *sys.argv[1:]])


def main():
  import fcntl
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('action', choices=('install', 'rollback', 'activate', 'automatic', 'stage', 'verify-recovery', 'storage-status'))
  parser.add_argument('--bundle', type=Path)
  parser.add_argument('--sha256')
  parser.add_argument('--ncm-interface')
  parser.add_argument('--model-sha256')
  parser.add_argument('--display-only', action='store_true', help='NCM HUD only; no TensorRT engine is validated or started')
  parser.add_argument('--confirmed-offroad', action='store_true')
  parser.add_argument('--confirmed-parked', action='store_true',
                      help='Only display-only NCM HUD installation after comma verifies P/standstill')
  parser.add_argument('--check-only', action='store_true')
  args, extra = parser.parse_known_args()
  if args.confirmed_offroad and args.confirmed_parked:
    parser.error('Choose one confirmation mode')
  if args.confirmed_parked and (args.action != 'install' or not args.display_only):
    parser.error('--confirmed-parked is only valid for Display Only HUD install')
  if args.check_only and args.action != 'install':
    parser.error('--check-only requires install')
  if args.display_only and (args.action != 'install' or args.ncm_interface is None):
    parser.error('--display-only requires an explicit NCM install')
  if args.action in ('install', 'rollback') and extra:
    parser.error('unknown install/rollback arguments: ' + ' '.join(extra))
  if args.action != 'install' and (args.ncm_interface is not None or args.model_sha256 is not None):
    parser.error('NCM configuration options are only valid for an explicit install')
  if args.action == 'rollback' and not args.confirmed_offroad:
    parser.error('rollback requires --confirmed-offroad')
  if args.action == 'install':
    if args.bundle is None or args.sha256 is None:
      parser.error('install requires --bundle and --sha256')
    if args.ncm_interface is not None or args.model_sha256 is not None:
      if (not (args.confirmed_offroad or (args.confirmed_parked and args.display_only))
          or args.ncm_interface is None or args.model_sha256 is None):
        parser.error('NCM installation requires verified interface/model hash and maintenance confirmation')
  if args.action == 'storage-status':
    result = storage_status()
    print(json.dumps(result))
    raise SystemExit(0 if result['verified'] else 1)
  def interrupted(signum, frame):
    raise InterruptedError('Installation interrupted')
  signal.signal(signal.SIGTERM, interrupted)
  signal.signal(signal.SIGINT, interrupted)
  # This descriptor is non-inheritable; exec releases it before the Carrot
  # updater acquires its own lock. Both timer and manual installer share it.
  with UPDATE_LOCK.open('a') as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print(f'NEXO_UPDATE_LOCK_BUSY action={args.action}', file=sys.stderr, flush=True)
      if args.action == 'automatic':
        try:
          properties = run('systemctl', 'show', 'carrot-jetlink-update-stage.timer', '-p', 'ActiveState,Unit', timeout=2)
          timer_active = {'ActiveState=active', 'Unit=carrot-jetlink-update-stage.service'} <= set(properties.splitlines())
        except (OSError, subprocess.SubprocessError):
          timer_active = False
        store(AUTO_DEFERRED, {'at_monotonic': time.monotonic(), 'reason': 'update_lock_busy'})
        if timer_active:
          print('NEXO_AUTOMATIC_DEFERRED retry=stage.timer', flush=True)
          return
      # A detached worker cannot return stderr to the Comma observer. Correlate
      # this refusal without touching the active installer's transaction.
      attempt = os.environ.get('NEXO_HUD_ATTEMPT', '')
      if args.action == 'install' and not args.check_only and re.fullmatch('[0-9a-f]{32}', attempt):
        try:
          durable(BUSY_RECEIPT, attempt.encode('ascii'))
        except OSError as error:
          print(f'Cannot record lock contention: {error}', file=sys.stderr)
      raise SystemExit(os.EX_TEMPFAIL) from None
    if args.action == 'install':
      try:
        ncm = None
        if args.ncm_interface is not None or args.model_sha256 is not None:
          ncm = ncm_helper().configuration(args.ncm_interface, args.model_sha256)
          if args.display_only:
            ncm['display_only'] = True
        install(args.bundle, args.sha256, ncm, check_only=args.check_only)
      except Exception as error:
        if args.check_only:
          raise  # Read-only checks must not replace the last installation status.
        # Keep the rollback state visible instead of leaving a queued/testing
        # record after a failed worker. Recheck DATA before diagnostic writes.
        storage_guard()
        path = ROOT / 'updates/nexo-install-status.json'
        status = json.loads(path.read_text()) if path.exists() else {'state': 'failed'}
        if status.get('state') not in ('rolled_back', 'rollback_failed', 'restored_pending_services'):
          status['state'] = 'failed'
        status['error'] = f'{type(error).__name__}: {error}'[:320]
        store(path, status)
        raise
    elif args.action == 'rollback':
      rollback()
    elif args.action == 'verify-recovery':
      storage_guard()
      time.sleep(10)
      finish_recovery()
    else:
      if args.action == 'automatic':
        AUTO_DEFERRED.unlink(missing_ok=True)
      updater(args.action)


if __name__ == '__main__':
  main()
