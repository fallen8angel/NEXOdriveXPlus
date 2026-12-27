"""Offline FE maintenance on two already exposed, inactive ext4 system partitions.

Run only in a trusted, isolated maintenance environment with exclusive access to
both roots. Never mount anything, execute target code, or change an existing file.
"""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import tarfile

from openpilot.tools.nexo_usb import parked_pair as pair
from openpilot.tools.nexo_usb.level5 import require

ENTRY = Path(pair.image.REGISTRATION)
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def offline_devices(roots, mountinfo, *, write):
  """Reject aliases, subtrees, multiple mounts and any live system directories."""
  rows = [line.split() for line in mountinfo.splitlines()]
  require(rows and all(len(r) >= 10 and '-' in r[6:] for r in rows), 'Missing mount inventory')
  devices = []
  for root in roots:
    require(root.is_absolute() and root.resolve(strict=True) == root and root != Path('/')
            and not any(c.isspace() or c == chr(92) for c in str(root)), 'Expected canonical maintenance mount')
    matches = [r for r in rows if r[4] == str(root)]
    require(len(matches) == 1 and not any(r[4].startswith(str(root)+'/') for r in rows), 'Expected one isolated root')
    r, = matches
    tail = r[r.index('-', 6)+1:]
    require(r[3] == '/' and len(tail) == 3 and tail[0] == 'ext4'
            and re.fullmatch(r'/dev/(?:sd[a-z]+[1-9][0-9]*|(?:mmcblk[0-9]+|nvme[0-9]+n[0-9]+)p[1-9][0-9]*)', tail[1])
            and sum(other[2] == r[2] for other in rows) == 1, 'Not an independent ext4 root')
    if write:
      require(all('rw' in flags.split(',') for flags in (r[5], tail[2])), 'Maintenance root is read only')
    dev = root.stat().st_dev
    require(r[2] == f'{os.major(dev)}:{os.minor(dev)}' and dev not in devices
            and dev not in {Path(p).stat().st_dev for p in ('/', '/usr', '/etc', '/run')}, 'Live or shared device')
    devices.append(dev)
  return tuple(devices)


def trusted(st):
  require(stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022, 'Untrusted maintenance directory')


@contextmanager
def child(directory, parts):
  with ExitStack() as close:
    for part in parts:
      directory = os.open(part, DIRECTORY, dir_fd=directory)
      close.callback(os.close, directory)
      trusted(os.fstat(directory))
    yield directory


class Tree:
  """Expose offline metadata to the same compatibility checks used on rootfs archives."""
  def __init__(self, fd):
    self.fd = fd

  def __iter__(self):
    def fail(error):
      raise error
    for base, dirs, files, fd in os.fwalk('.', dir_fd=self.fd, follow_symlinks=False, onerror=fail):
      for name in dirs + files:
        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        entry = tarfile.TarInfo(str(Path(base)/name))
        entry.uid, entry.gid, entry.mode, entry.size = st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode), st.st_size
        if stat.S_ISLNK(st.st_mode):
          entry.type, entry.linkname = tarfile.SYMTYPE, os.readlink(name, dir_fd=fd)
        elif stat.S_ISDIR(st.st_mode):
          entry.type = tarfile.DIRTYPE
        elif not stat.S_ISREG(st.st_mode):
          entry.type = tarfile.FIFOTYPE  # Never open devices, sockets or pipes.
        yield entry

  @contextmanager
  def extractfile(self, entry):
    path = Path(entry.name)
    with child(self.fd, path.parent.parts) as parent:
      fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
      with os.fdopen(fd, 'rb') as src:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == entry.uid and info.st_gid == entry.gid
                and info.st_size == entry.size and stat.S_IMODE(info.st_mode) == entry.mode, 'Changed offline file')
        if entry.mode & 0o020:
          require(info.st_nlink == 1, 'Linked factory startup file')
        yield src
        require(os.fstat(fd).st_ctime_ns == info.st_ctime_ns, 'Changed offline data')


def matches(directory, data, name=ENTRY.name):
  try:
    before = os.stat(name, dir_fd=directory, follow_symlinks=False)
  except FileNotFoundError:
    return False
  require(stat.S_ISREG(before.st_mode) and before.st_uid == before.st_gid == 0 and before.st_nlink == 1
          and stat.S_IMODE(before.st_mode) == 0o755 and before.st_size == len(data), 'Registration metadata conflict')
  fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
  with os.fdopen(fd, 'rb') as src:
    require(os.path.samestat(before, os.fstat(fd)) and src.read(len(data)+1) == data
            and os.fstat(fd).st_ctime_ns == before.st_ctime_ns, 'Registration content conflict')
  return True


@contextmanager
def staged(directory, data):
  # An interrupted write cannot leave a truncated file under the generator name.
  name = '.nexo-fe-'+secrets.token_hex(12)
  fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
  with os.fdopen(fd, 'wb') as stream:
    info = os.fstat(fd)
    try:
      require(info.st_uid == info.st_gid == 0 and info.st_nlink == 1, 'Unsafe staging file')
      stream.write(data)
      stream.flush()
      # Owner-only staging also works with umask 077. Change only our new
      # file descriptor, never the mask, any existing file or a stock unit.
      os.fchmod(fd, 0o755)
      os.fsync(fd)
      require(matches(directory, data, name), 'Staging failed')
      yield name, info
    finally:
      if os.path.samestat(info, os.stat(name, dir_fd=directory, follow_symlinks=False)):
        os.unlink(name, dir_fd=directory)
        os.fsync(directory)


def register(targets, verify):
  created = []
  try:
    # Complete both temporary files and verify them before either is visible.
    with ExitStack() as pending:
      ready = [(directory, *pending.enter_context(staged(directory, data))) for directory, data in targets]
      verify(False)
      for directory, name, info in ready:
        os.link(name, ENTRY.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        created.append((directory, info))
        os.fsync(directory)
    for directory, data in targets:
      require(matches(directory, data), 'Registration did not persist')
    # Include the already-installed side in the rollback boundary too.
    verify(True)
  except BaseException:
    incomplete = False
    for directory, info in reversed(created):
      try:
        if os.path.samestat(info, os.stat(ENTRY.name, dir_fd=directory, follow_symlinks=False)):
          os.unlink(ENTRY.name, dir_fd=directory)
          os.fsync(directory)
        else:
          incomplete = True
      except OSError:
        incomplete = True
    require(not incomplete, 'Rollback incomplete. Verify both inactive roots before use')
    raise


def check_board(tree, names, worker, data):
  # Keep the offline bytes tied to the two identities accepted by boot_order.
  if worker is None:
    expected = 'a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2'
  else:
    expected = 'c341e40fdc98190865d7652a6e7a1c55e3179bf38536af338017d302fb721ee7'
    for pattern in (br'\nhandoff(%s)\n', br'\nSocketUser=%s\n'):
      tag = pattern % str(worker).encode()
      require(data.count(tag) == 1, 'Unverified worker')
      data = data.replace(tag, pattern % b'<uid>')
    service = 'etc/systemd/system/carrot-jetlink-update-apply.service'
    for name, digest in ((service, '6016ba1d397dce8fb336a844beb778e51846573cf0f496d5a9d8c562edc0097f'),
                         (service+'.d/storage.conf', '0061c8e005589a14985717fd59656020359a089b65f6943061e4de41ff9589d9')):
      entry = names.get(name)
      require(entry and entry.isfile() and not entry.uid and not entry.mode & 0o022 and 0 < entry.size <= 131072,
              'Expected protected Jetson storage dependency')
      with tree.extractfile(entry) as src:
        require(hashlib.sha256(src.read()).hexdigest() == digest, 'Unknown protected Jetson service')
  require(hashlib.sha256(data).hexdigest() == expected, 'Unexpected generator build')


def maintain(comma, jetson, uid, *, apply=False):
  require(platform.system() == 'Linux' and platform.machine() == 'x86_64' and os.geteuid() == os.getegid() == 0
          and not any(os.path.lexists(p) for p in ('/data/openpilot', '/etc/nv_tegra_release', '/VERSION')),
          'Isolated offline maintenance station required')
  require(type(uid) is int and 1000 <= uid < 65534, 'Approved Jetson research UID required')
  roots = (comma, jetson)
  def devices():
    return offline_devices(roots, Path('/proc/self/mountinfo').read_text(), write=apply)
  expected = devices()
  result = {}
  targets = []
  boards = []
  with ExitStack() as close:
    for root, board, worker, dev in zip(roots, ('comma', 'jetson'), (None, uid), expected, strict=True):
      fd = os.open(root, DIRECTORY)
      close.callback(os.close, fd)
      trusted(os.fstat(fd))
      require(os.fstat(fd).st_dev == dev, 'Maintenance root changed')
      directory = close.enter_context(child(fd, ENTRY.parent.parts))
      fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
      files = pair.registered_files(worker)
      data = files[str(ENTRY)]
      present = matches(directory, data)
      boards.append((root, fd, directory, worker, files, data, present))
      tree = Tree(fd)
      names = pair.inspect_base(tree, worker, files, built=present)
      check_board(tree, names, worker, data)
      del names
      if not present:
        targets.append((directory, data))
      result[board] = dict(present=present, sha256=hashlib.sha256(data).hexdigest())
    require(devices() == expected, 'Maintenance mounts changed')
    def recheck(committed):
      require(devices() == expected, 'Maintenance mounts changed')
      for root, fd, directory, worker, files, data, present in boards:
        require(os.path.samestat(os.stat(root, follow_symlinks=False), os.fstat(fd)), 'Maintenance root replaced')
        with child(fd, ENTRY.parent.parts) as current:
          require(os.path.samestat(os.fstat(current), os.fstat(directory)), 'Generator directory replaced')
          require(matches(current, data) == (present or committed), 'Registration changed during maintenance')
        if committed:
          # Re-open the actual files through the root, including both UID tables,
          # protected storage dependencies and any higher priority masks.
          tree = Tree(fd)
          names = pair.inspect_base(tree, worker, files, built=True)
          check_board(tree, names, worker, data)
          del names
      require(devices() == expected, 'Maintenance mounts changed')

    if apply and targets:
      register(targets, recheck)
      for row in result.values():
        row.update(added=not row['present'], present=True)
    else:
      recheck(False)
  return dict(roots=result, registration_verified=all(row['present'] for row in result.values()),
              boot_verified=False, roundtrip_verified=False)


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('--comma-root', type=Path, required=True)
  parser.add_argument('--jetson-root', type=Path, required=True)
  parser.add_argument('--jetson-research-uid', type=int, required=True)
  parser.add_argument('--apply', action='store_true', help='Add missing, preflighted entries on both inactive systems')
  args = parser.parse_args()
  result = maintain(args.comma_root, args.jetson_root, args.jetson_research_uid, apply=args.apply)
  print(json.dumps(result, indent=2))
  return 0 if all(item['present'] for item in result['roots'].values()) else 1


if __name__ == '__main__':
  raise SystemExit(main())
