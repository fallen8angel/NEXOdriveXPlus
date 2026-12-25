"""Join two offline FE research rootfs tar archives with their opt-in boot files. No live installer."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import tempfile

from openpilot.tools.nexo_usb import parked_image as image
from openpilot.tools.nexo_usb.level5 import agnos_profile, require


SYSTEM = 'usr/lib/systemd/system/'
STOCK = ('VERSION', 'usr/comma/set_adb.sh', SYSTEM+'adbd.service', SYSTEM+'adb-param-watcher.service',
         SYSTEM+'adb-param-watcher.path')
BROKER = 'nexo-fe-ai3@.service'
START = 'etc/systemd/system/multi-user.target.wants/'
COMMA = SYSTEM+'comma.service'
ADBD_SHA = '2198ecc345d14ea6526aefc5a692bc3d0149b5f1385f52aa13dc6beab915123c'
COMMA_SHA = 'eb5b82d979b5e94cdf2f089736a9d72e1b72cd08a465393405fb1c24057248bb'


def stock_start(names, target):
  # AGNOS 18.4 services.sh enables these three dependencies. Never enable
  # a missing stock service here or follow a link into the build host.
  link = names.get(START+PurePosixPath(target).name)
  require(link is not None and link.issym() and link.uid == 0, 'Stock startup dependency missing')
  prefixes = ('/', '../../../../')
  if link.linkname in tuple(p+target for p in prefixes):
    return
  alias = names.get('lib')
  require(alias is not None and alias.issym() and alias.uid == 0 and alias.linkname in ('usr/lib', '/usr/lib')
          and link.linkname in tuple(p+target.removeprefix('usr/') for p in prefixes), 'Incorrect stock startup dependency')


def startup_programs(archive, names, comma):
  """Resolve absolute ExecStart paths inside the input tar only. Never execute a guest binary."""
  def executable(key, *, stock_mount=False):
    entry = names.get(key)
    require(entry is not None and entry.isfile() and entry.uid == 0 and entry.size > 0
            and not entry.mode & (0o2022 if stock_mount else 0o6022) and entry.mode & 0o100, 'Missing or unsafe executable '+key)
    return entry

  # Ubuntu uses a local python3 -> python3.x symlink. No traversal into
  # the host, alternative interpreter trees or writable parent directories.
  key = 'usr/bin/python3'
  link = names.get(key)
  if link is not None and link.issym():
    target = link.linkname.removeprefix('/usr/bin/')
    require(link.uid == 0 and target in ('python3.10', 'python3.11', 'python3.12'), 'Unexpected system Python link')
    key = 'usr/bin/'+target
  with archive.extractfile(executable(key)) as stream:
    header = stream.read(64)
  require(len(header) == 64 and header[:7] == b'\x7fELF\x02\x01\x01' and header[16:18] in (b'\x02\0', b'\x03\0')
          and header[18:20] == b'\xb7\0', 'Expected an AArch64 Python executable')
  if comma:
    # The watcher uses /bin/bash. The before-bind owner reads systemd
    # state and needs both mount and umount, including failed startup.
    executable('usr/bin/systemctl')
    prefix = 'bin/'
    link = names.get('bin')
    if link is not None and link.issym():
      require(link.uid == 0 and link.linkname in ('usr/bin', '/usr/bin'), 'Unexpected system bin link')
      prefix = 'usr/bin/'
    elif link is not None:
      require(link.isdir() and link.uid == 0 and not link.mode & 0o022, 'Unsafe system bin directory')
    for program in ('bash', 'mount', 'umount'):
      executable(prefix+program, stock_mount=program in ('mount', 'umount'))
    executable('usr/comma/set_adb.sh')
    adbd = executable('usr/comma/adbd')
    require(adbd.size <= 1 << 20 and hashlib.sha256(archive.extractfile(adbd).read()).hexdigest() == ADBD_SHA,
            'Unrecognized AGNOS 18.4 adbd')


def inspect_base(archive, uid, files, *, built=False):
  # Only read regular members by name. Never extract untrusted paths, dereference
  # a tar link or run an executable from either input.
  names = {}
  parents = {str(p) for f in files for p in PurePosixPath(f).parents}
  parents.add('usr/bin')
  if uid is None:
    parents.update((START.rstrip('/'), 'usr/comma'))
  units = {image.OWNER, image.SOCKET, BROKER, 'nexo-fe-bulk.service'}
  stock = {Path(k).name for k in (*STOCK[2:], COMMA)} if uid is None else {'sockets.target'}
  for entry in archive:
    path = PurePosixPath(entry.name)
    key = str(path)
    require(not path.is_absolute() and '..' not in path.parts and key not in names, 'Unsafe or duplicate rootfs path')
    names[key] = entry
    if built and key in files:
      continue
    require(key not in files and key != 'etc/nexo-fe-bench/detached'
            and not any(p in units or p.removesuffix('.d') in units for p in path.parts), 'Existing USB owner or socket')
    if key in parents:
      require(entry.isdir() and entry.uid == 0 and not entry.mode & 0o022, 'Unsafe boot directory')
    if key.startswith(('usr/lib/systemd/system/', 'etc/systemd/system/', 'lib/systemd/system/')):
      require(not any(p.endswith('.d') and p[:-2] in stock for p in path.parts), 'Unexpected unit override')
      if uid is None and path.name == 'adbd.service':
        require(key == SYSTEM+'adbd.service', 'Unexpected independent adbd startup')
      if uid is not None:
        require(not any(p.startswith('nexo-fe-ai3@') for p in path.parts), 'Existing AI broker instance')
      if path.name in stock and key.startswith('etc/systemd/system/'):
        require(path.parent.name.endswith('.wants') and entry.issym(), 'Masked or replaced stock unit')

  startup_programs(archive, names, uid is None)

  def read(key, limit=16384):
    entry = names.get(key)
    require(entry is not None and entry.isfile() and entry.uid == 0 and not entry.mode & 0o022
            and 0 < entry.size <= limit, 'Missing or untrusted '+key)
    return archive.extractfile(entry).read()

  if uid is None:
    # The FFS endpoint owner is selected by name before the first bind.
    rows = [line.split(b':') for line in read('etc/passwd', 1 << 20).splitlines() if line]
    require(all(len(row) == 7 and row[2].isdigit() for row in rows), 'Invalid account table')
    users = [row for row in rows if row[0] == b'comma']
    require(len(users) == 1 and all(v.isdigit() and 0 < int(v) < 65534 for v in users[0][2:4])
            and sum(int(row[2]) == int(users[0][2]) for row in rows) == 1,
            'Missing or ambiguous comma endpoint account')
    for target in (*STOCK[3:], COMMA):
      stock_start(names, target)
    require(hashlib.sha256(read(COMMA)).hexdigest() == COMMA_SHA, 'Unknown comma startup unit')
    # Reuse the runtime pins on a fixed, small set of files, never user data.
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      for key in STOCK:
        target = root/key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(read(key))
      require(agnos_profile(root) == image.agnos_session.owner.PROFILE
              and hashlib.sha256((root/STOCK[-1]).read_bytes()).hexdigest() == image.agnos_session.WATCHER_SHA,
              'AGNOS 18.4 stock boot files required')
  else:
    require(read('etc/nv_tegra_release').startswith(b'# R36 '), 'Jetson L4T R36 required')
    read(SYSTEM+'sockets.target' if SYSTEM+'sockets.target' in names else 'lib/systemd/system/sockets.target')
    rows = [line.split(b':') for line in read('etc/passwd', 1 << 20).splitlines() if line]
    require(all(len(row) == 7 and row[2].isdigit() for row in rows), 'Invalid account table')
    matches = [row for row in rows if int(row[2]) == uid]
    require(len(matches) == 1 and matches[0][0] not in (b'', b'root', b'nobody')
            and sum(row[0] == matches[0][0] for row in rows) == 1, 'Dedicated UID absent or ambiguous')
  return names


def verify_asset(archive, entry, key, value, files):
  if isinstance(value, str):
    require(entry.issym() and entry.linkname == value and str(PurePosixPath(key).parent.parent/Path(value).name) in files,
            'Bad boot dependency')
  else:
    require(entry.isfile() and entry.mode == 0o644 and entry.size == len(value)
            and archive.extractfile(entry).read() == value, 'Boot file mismatch')


def inspect_tar(path, uid, files, *, built):
  with tarfile.open(path, 'r:') as archive:
    names = inspect_base(archive, uid, files, built=built)
    offset = archive.offset
    require(not archive.pax_headers, 'Global tar attributes unsupported')
    archive.fileobj.seek(offset)
    end = archive.fileobj.read(1024)
    require(end == bytes(1024) and not any(any(block) for block in iter(lambda: archive.fileobj.read(65536), b'')),
            'Ambiguous tar end')
    if built:
      for key, value in files.items():
        entry = names.get(key)
        require(entry is not None and entry.uid == entry.gid == 0, 'Missing boot file or incorrect owner')
        verify_asset(archive, entry, key, value, files)
    return len(names), offset


def compose(source, destination, uid):
  files = image.assets(uid)
  # Preserve all existing metadata and payloads verbatim up to the tar end markers.
  with source.open('rb') as src, destination.open('xb') as dst:
    require(stat.S_ISREG(os.fstat(src.fileno()).st_mode), 'Regular build archive required')
    shutil.copyfileobj(src, dst, 1024*1024)
  count, offset = inspect_tar(destination, uid, files, built=False)
  with tarfile.open(destination, 'a:') as archive:
    require(archive.offset == offset, 'Changed rootfs archive')
    image.add_assets(archive, files)
  total, _ = inspect_tar(destination, uid, files, built=True)
  require(total == count+len(files), 'Invalid boot append')


def check_inputs(comma, jetson, uid):
  require(os.geteuid() != 0 and not Path('/data/openpilot').exists() and not Path('/etc/nv_tegra_release').exists(),
          'Unprivileged offline development host required')
  require(type(uid) is int and 1000 <= uid < 65534, 'Approved Jetson worker UID required')
  require(all(p.suffix == '.tar' and p.is_file() and not p.is_symlink() for p in (comma, jetson))
          and not comma.samefile(jetson), 'Separate uncompressed rootfs archives required')


def verify_pair(comma, jetson, uid):
  # Repeat on the actual repacked build inputs, with no changes to either.
  check_inputs(comma, jetson, uid)
  for path, worker in ((comma, None), (jetson, uid)):
    inspect_tar(path, worker, image.assets(worker), built=True)


def build_pair(comma, jetson, uid, output, *, overlays=False):
  check_inputs(comma, jetson, uid)
  require(not os.path.lexists(output), 'Fresh output required')
  # Publish only a complete pair. A second board failure leaves no first board artifact.
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    result = Path(tmp)/'pair'
    result.mkdir(mode=0o700)
    for base, board, worker in ((comma, 'comma', None), (jetson, 'jetson', uid)):
      if overlays:
        # Both builders can consume a separate small layer after the stock
        # export. Never package an account database or the base OS in it.
        files = image.assets(worker)
        inspect_tar(base, worker, files, built=False)
        layer = result/(board+'-overlay.tar')
        image.build(layer, worker)
        with tarfile.open(layer, 'r:') as check:
          entries = check.getmembers()
          require(len(entries) == len(files), 'Invalid overlay size')
          for entry, (key, value) in zip(entries, files.items(), strict=True):
            require(entry.name == key and entry.uid == entry.gid == 0, 'Unexpected overlay path')
            verify_asset(check, entry, key, value, files)
      else:
        compose(base, result/(board+'.tar'), worker)
    require(not os.path.lexists(output), 'Output already exists')
    result.rename(output)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-base', type=Path, required=True)
  parser.add_argument('--jetson-base', type=Path, required=True)
  parser.add_argument('--jetson-research-uid', type=int, required=True)
  action = parser.add_mutually_exclusive_group(required=True)
  action.add_argument('--output', type=Path)
  action.add_argument('--overlays', type=Path, help='Emit only the paired offline build layers after both base checks')
  action.add_argument('--verify-built', action='store_true', help='Check both final tar inputs without modifying them')
  args = parser.parse_args()
  if args.verify_built:
    verify_pair(args.comma_base, args.jetson_base, args.jetson_research_uid)
    print('두 빌드의 부팅 파일과 시작 연결을 확인했습니다. 실제 부팅은 미검증입니다.')
    return
  if args.overlays:
    build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.overlays, overlays=True)
    print('두 빌드용 부팅 파일을 분리했습니다. 최종 이미지 검증과 실제 부팅은 미완료입니다.')
    return
  build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.output)
  print('연구용 부팅 파일과 두 보드의 이미지 구성을 확인했습니다. 실제 설치와 부팅은 수행하지 않았습니다.')


if __name__ == '__main__':
  main()
