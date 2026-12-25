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


def inspect_base(archive, uid, files):
  # Only read regular members by name. Never extract untrusted paths, dereference
  # a tar link or run an executable from either input.
  names = {}
  parents = {str(p) for f in files for p in PurePosixPath(f).parents}
  units = {image.OWNER, image.SOCKET, BROKER, 'nexo-fe-bulk.service'}
  stock = {Path(k).name for k in STOCK[2:]} if uid is None else {'sockets.target'}
  for entry in archive:
    path = PurePosixPath(entry.name)
    key = str(path)
    require(not path.is_absolute() and '..' not in path.parts and key not in names, 'Unsafe or duplicate rootfs path')
    names[key] = entry
    require(key not in files and key != 'etc/nexo-fe-bench/detached'
            and not any(p in units or p.removesuffix('.d') in units for p in path.parts), 'Existing USB owner or socket')
    if key in parents:
      require(entry.isdir() and entry.uid == 0 and not entry.mode & 0o022, 'Unsafe boot directory')
    if key.startswith(('usr/lib/systemd/system/', 'etc/systemd/system/', 'lib/systemd/system/')):
      require(not any(p.endswith('.d') and p[:-2] in stock for p in path.parts), 'Unexpected unit override')
      if path.name in stock and key.startswith('etc/systemd/system/'):
        require(path.parent.name.endswith('.wants') and entry.issym(), 'Masked or replaced stock unit')

  def read(key, limit=16384):
    entry = names.get(key)
    require(entry is not None and entry.isfile() and entry.uid == 0 and not entry.mode & 0o022
            and 0 < entry.size <= limit, 'Missing or untrusted '+key)
    return archive.extractfile(entry).read()

  if uid is None:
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


def compose(source, destination, uid):
  files = image.assets(uid)
  # Preserve all existing metadata and payloads verbatim up to the tar end markers.
  with source.open('rb') as src, destination.open('xb') as dst:
    require(stat.S_ISREG(os.fstat(src.fileno()).st_mode), 'Regular build archive required')
    shutil.copyfileobj(src, dst, 1024*1024)
  with tarfile.open(destination, 'r:') as archive:
    names = inspect_base(archive, uid, files)
    offset = archive.offset
    require(not archive.pax_headers, 'Global tar attributes unsupported')
    archive.fileobj.seek(offset)
    end = archive.fileobj.read(1024)
    require(end == bytes(1024) and not any(any(block) for block in iter(lambda: archive.fileobj.read(65536), b'')),
            'Ambiguous tar end')
  with tarfile.open(destination, 'a:') as archive:
    require(archive.offset == offset, 'Changed rootfs archive')
    image.add_assets(archive, files)
  with tarfile.open(destination, 'r:') as archive:
    entries = archive.getmembers()
    require(len(entries) == len(names)+len(files) and entries[len(names)].offset == offset, 'Invalid boot append')
    for entry, (key, value) in zip(entries[len(names):], files.items(), strict=True):
      require(entry.name == key and entry.uid == entry.gid == 0, 'Incorrect boot file owner')
      if isinstance(value, str):
        require(entry.issym() and entry.linkname == value and str(PurePosixPath(key).parent.parent/Path(value).name) in files,
                'Bad boot dependency')
      else:
        require(entry.isfile() and entry.mode == 0o644 and archive.extractfile(entry).read() == value, 'Boot file mismatch')


def build_pair(comma, jetson, uid, output):
  require(os.geteuid() != 0 and not Path('/data/openpilot').exists() and not Path('/etc/nv_tegra_release').exists(),
          'Unprivileged offline development host required')
  require(type(uid) is int and 1000 <= uid < 65534, 'Approved Jetson worker UID required')
  require(not os.path.lexists(output) and all(p.suffix == '.tar' and p.is_file() and not p.is_symlink() for p in (comma, jetson))
          and not comma.samefile(jetson), 'Separate uncompressed rootfs archives and fresh output required')
  # Publish only a complete pair. A second board failure leaves no first board artifact.
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    result = Path(tmp)/'pair'
    result.mkdir(mode=0o700)
    compose(comma, result/'comma.tar', None)
    compose(jetson, result/'jetson.tar', uid)
    require(not os.path.lexists(output), 'Output already exists')
    result.rename(output)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-base', type=Path, required=True)
  parser.add_argument('--jetson-base', type=Path, required=True)
  parser.add_argument('--jetson-research-uid', type=int, required=True)
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.output)
  print('연구용 부팅 파일과 두 보드의 이미지 구성을 확인했습니다. 실제 설치와 부팅은 수행하지 않았습니다.')


if __name__ == '__main__':
  main()
