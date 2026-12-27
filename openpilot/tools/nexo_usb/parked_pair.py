"""Join two offline FE research rootfs tar archives with their opt-in boot files. No live installer."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import sys
import tarfile
import tempfile

from openpilot.tools.nexo_usb import parked_image as image
from openpilot.tools.nexo_usb import parked_stock
from openpilot.tools.nexo_usb.level5 import agnos_profile, require


SYSTEM = 'usr/lib/systemd/system/'
STOCK = ('VERSION', 'usr/comma/set_adb.sh', SYSTEM+'adbd.service', SYSTEM+'adb-param-watcher.service',
         SYSTEM+'adb-param-watcher.path')
BROKER = 'nexo-fe-ai3@.service'
START = 'etc/systemd/system/multi-user.target.wants/'
COMMA = SYSTEM+'comma.service'
LAUNCHER = 'usr/comma/comma.sh'
LAUNCHER_SHA = parked_stock.LAUNCH[LAUNCHER][2]
ADBD_SHA = parked_stock.USB['usr/comma/adbd'][2]
COMMA_SHA = parked_stock.LAUNCH[COMMA][2]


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


def startup_programs(archive, names, comma, factory):
  """Resolve absolute ExecStart paths inside the input tar only. Never execute a guest binary."""
  def executable(key, *, stock_mount=False):
    entry = names.get(key)
    # The only executable exception is the fully pinned 0775 USB pair.
    known = key in factory and key in parked_stock.USB
    forbidden = 0o2022 if stock_mount else 0o6002 if known else 0o6022
    require(entry is not None and entry.isfile() and entry.uid == 0 and entry.size > 0
            and not entry.mode & forbidden and entry.mode & 0o100, 'Missing or unsafe executable '+key)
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
    with archive.extractfile(adbd) as stream:
      require(adbd.size <= 1 << 20 and hashlib.sha256(stream.read()).hexdigest() == ADBD_SHA,
              'Unrecognized AGNOS 18.4 adbd')


def inspect_base(archive, uid, files, *, built=False):
  # Only read regular members by name. Never extract untrusted paths, dereference
  # a tar link or run an executable from either input.
  names = {}
  parents = {str(p) for f in files for p in PurePosixPath(f).parents}
  registering = image.REGISTRATION in files
  if registering:
    # A competing copy in a higher-priority path can mask a correct registration.
    forbidden = set(image.assets(uid)) | set(image.runtime_assets(uid)) | set(image.runtime_assets(uid, generated=True))
    for base in ('etc', 'run', 'usr/local/lib'):
      parents.update(map(str, PurePosixPath(base+'/systemd/system-generators/'+image.GENERATOR).parents))
  parents.add('usr/bin')
  if uid is None:
    parents.update((START.rstrip('/'), 'usr/comma', SYSTEM.rstrip('/')))
  units = {image.OWNER, image.SOCKET, BROKER, 'nexo-fe-bulk.service'}
  stock = {Path(k).name for k in (*STOCK[2:], COMMA)} if uid is None else {'sockets.target'}
  for entry in archive:
    path = PurePosixPath(entry.name)
    key = str(path)
    require(not path.is_absolute() and '..' not in path.parts and key not in names, 'Unsafe or duplicate rootfs path')
    names[key] = entry
    if built and key in files:
      continue
    if registering:
      require(key not in forbidden and not key.startswith(('run/nexo-fe-parked-code/', 'run/nexo-fe-parked/')),
              'Conflicting parked boot payload')
      if key == 'lib' and entry.issym():
        require(entry.uid == 0 and entry.linkname in ('usr/lib', '/usr/lib'), 'Unsupported library alias')
    require(key not in files and key != 'etc/nexo-fe-bench/detached'
            and not (path.name == image.GENERATOR and path.parent.name == 'system-generators')
            and not any(p in units or p.removesuffix('.d') in units for p in path.parts), 'Existing USB owner or socket')
    if key in parents:
      require(entry.isdir() and entry.uid == 0 and not entry.mode & 0o022, 'Unsafe boot directory')
    if key.startswith(('usr/lib/systemd/system/', 'etc/systemd/system/', 'lib/systemd/system/', 'run/systemd/system/')):
      require(not any(p.endswith('.d') and p[:-2] in stock for p in path.parts), 'Unexpected unit override')
      if uid is None and path.name == 'adbd.service':
        require(key == SYSTEM+'adbd.service', 'Unexpected independent adbd startup')
      if uid is not None:
        require(not any(p.startswith('nexo-fe-ai3@') for p in path.parts), 'Existing AI broker instance')
      if path.name in stock and key.startswith(('etc/systemd/system/', 'run/systemd/system/')):
        require(path.parent.name.endswith('.wants') and entry.issym(), 'Masked or replaced stock unit')

  # Existing exports include either just the launch pair or the full
  # group-writable set from 30be5ba5. No per-file mode exceptions.
  factory = {}
  if registering and uid is None:
    layout = {COMMA: (0o664, 367, COMMA_SHA), LAUNCHER: (0o775, 2898, LAUNCHER_SHA)}
    if any(k in names and names[k].mode & 0o020 for k in parked_stock.USB):
      layout.update(parked_stock.USB)
    if any(k in names and names[k].mode & 0o020 for k in layout):
      for key, (mode, size, digest) in layout.items():
        entry = names.get(key)
        require(entry is not None and entry.isfile() and entry.uid == entry.gid == 0
                and entry.mode == mode and entry.size == size, 'Unexpected AGNOS startup metadata '+key)
        with archive.extractfile(entry) as src:
          data = src.read(size+1)
        require(len(data) == size and hashlib.sha256(data).hexdigest() == digest, 'Unknown AGNOS startup content '+key)
        factory[key] = data

  startup_programs(archive, names, uid is None, factory)
  if registering:
    for key in ('usr/bin/busctl', 'usr/lib/systemd/system-generators/systemd-fstab-generator'):
      item = names.get(key)
      require(item is not None and item.isfile() and item.size > 0 and item.uid == 0 and item.mode & 0o100
              and not item.mode & 0o6022, 'Missing trusted boot dependency '+key)

  def read(key, limit=16384):
    if key in factory:
      return factory[key]
    entry = names.get(key)
    require(entry is not None and entry.isfile() and entry.uid == 0 and not entry.mode & 0o022
            and 0 < entry.size <= limit, 'Missing or untrusted '+key)
    with archive.extractfile(entry) as src:
      return src.read()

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
    if registering:
      # comma.service launches the script as the unprivileged comma user.
      require(hashlib.sha256(read(LAUNCHER)).hexdigest() == LAUNCHER_SHA
              and names[LAUNCHER].mode & 0o6005 == 0o005, 'Missing or untrusted comma.sh startup')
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
    release = read('etc/nv_tegra_release')
    require(release.startswith(b'# R36 '), 'Jetson L4T R36 required')
    if registering or any(name.startswith('run/systemd/generator/') for name in files):
      require(release.startswith(b'# R36 (release), REVISION: 4.7,'), 'Jetson L4T 36.4.7 required for generator')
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
    require(entry.isfile() and entry.mode == (0o755 if key == image.REGISTRATION else 0o644) and entry.size == len(value)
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


def compose(source, destination, uid, *, files=None):
  if files is None:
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
  return offset


def check_host(uid):
  require(os.geteuid() != 0 and not Path('/data/openpilot').exists() and not Path('/etc/nv_tegra_release').exists(),
          'Unprivileged offline development host required')
  require(type(uid) is int and 1000 <= uid < 65534, 'Approved Jetson worker UID required')


def check_inputs(comma, jetson, uid):
  check_host(uid)
  require(all(p.suffix == '.tar' and p.is_file() and not p.is_symlink() for p in (comma, jetson))
          and not comma.samefile(jetson), 'Separate uncompressed rootfs archives required')


def verify_pair(comma, jetson, uid):
  # Repeat on the actual repacked build inputs, with no changes to either.
  check_inputs(comma, jetson, uid)
  for path, worker in ((comma, None), (jetson, uid)):
    inspect_tar(path, worker, image.assets(worker), built=True)


def registered_files(uid):
  return {image.REGISTRATION: image.generator(uid)}


def registration_change(base, board, worker):
  # A reviewed file-update provider must match the base before accepting this add-only change.
  before = base.lstat()
  files = registered_files(worker)
  inspect_tar(base, worker, files, built=False)
  with base.open('rb') as src:
    digest = hashlib.file_digest(src, 'sha256').hexdigest()
    for current in (os.fstat(src.fileno()), base.lstat()):
      require(os.path.samestat(before, current) and before.st_ctime_ns == current.st_ctime_ns, 'Changed maintenance input')
  payload = files[image.REGISTRATION]
  return dict(board=board, base_tar_sha256=digest, operation='add_if_absent', path='/'+image.REGISTRATION,
              uid=0, gid=0, mode='0755', sha256=hashlib.sha256(payload).hexdigest()), payload


def registration_deb(change, data):
  """Build just one arm64 vendor entry. No hooks, directories, config files or package manager actions."""
  name = 'nexo-fe-'+change['board']+'-boot'
  other = 'jetson' if change['board'] == 'comma' else 'comma'
  control = f"""Package: {name}
Version: 1.0+{change['sha256']}
Architecture: arm64
Maintainer: NEXO FE research <noreply@example.invalid>
Conflicts: nexo-fe-{other}-boot
Description: NEXO FE isolated parked transport generator
X-Nexo-Base-SHA256: {change['base_tar_sha256']}
""".encode()
  # Debian 2.0 has exactly three fixed short ar member names here. Write the
  # deterministic GNU ar headers directly. No shell, helper process or staging.
  members = [('debian-binary', b'2.0\n')]
  for filename, key, content in (('control.tar', './control', control), ('data.tar', image.REGISTRATION, data)):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.USTAR_FORMAT) as tar:
      image.add_assets(tar, {key: content})
    buffer.seek(0)
    with tarfile.open(fileobj=buffer, mode='r:') as tar:
      entry, = tar.getmembers()
      require(entry.name == key and entry.uid == entry.gid == 0, 'Unexpected package member')
      verify_asset(tar, entry, key, content, {key: content})
    members.append((filename, buffer.getvalue()))
  parts = [b'!<arch>\n']
  for filename, payload in members:
    header = f'{filename+"/":<16}{0:<12}{0:<6}{0:<6}{"644":<8}{len(payload):<10}`\n'.encode('ascii')
    require(len(header) == 60 and len(payload) % 2 == 0, 'Invalid Debian member')
    parts.extend((header, payload))
  return name+'.deb', b''.join(parts)


def maintenance_inputs(comma, jetson, uid, output, *, verify=False, packages=False):
  """File-only input to a separately authorized offline updater. No extraction, rootfs copy or live operations."""
  check_inputs(comma, jetson, uid)
  # Do not emit a half pair if the second target cannot use its generator.
  pair = [registration_change(comma, 'comma', None), registration_change(jetson, 'jetson', uid)]
  record = dict(format='nexo-fe-parked-add-v1', changes=[change for change, _ in pair])
  if packages:
    record['format'] = 'nexo-fe-parked-deb-v1'
    files = {}
    for change, data in pair:
      name, payload = registration_deb(change, data)
      change.update(package=name, package_sha256=hashlib.sha256(payload).hexdigest(),
                    rollback=dict(operation='remove_if_unchanged', path=change['path'], sha256=change['sha256']))
      files[name] = payload
  else:
    files = {change['board']+'-'+image.GENERATOR: data for change, data in pair}
  files['registration.json'] = (json.dumps(record, sort_keys=True, indent=2)+'\n').encode()

  def check(directory):
    require(stat.S_ISDIR(directory.lstat().st_mode) and {p.name for p in directory.iterdir()} == files.keys(),
            'Unexpected maintenance set')
    for name, data in files.items():
      target = directory/name
      st = target.lstat()
      require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == len(data) and not st.st_mode & 0o133,
              'Invalid maintenance input')
      with open(target, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as src:
        require(os.path.samestat(st, os.fstat(src.fileno())) and src.read(len(data)+1) == data, 'Maintenance payload mismatch')

  if verify:
    check(output)
    return
  require(not os.path.lexists(output), 'Fresh output required')
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    result = Path(tmp)/'changes'
    result.mkdir(mode=0o700)
    for name, data in files.items():
      with open(result/name, 'xb', opener=lambda p, flags: os.open(p, flags, 0o600)) as dst:
        dst.write(data)
    check(result)
    require(not os.path.lexists(output), 'Output already exists')
    result.rename(output)


def verify_registration(comma, jetson, uid):
  """Verify both offline maintenance inputs independently of any running manager."""
  check_inputs(comma, jetson, uid)
  for path, worker in ((comma, None), (jetson, uid)):
    inspect_tar(path, worker, registered_files(worker), built=True)


def register_copy(base, board, worker, result):
  # Register directly in a private COPY of the approved filesystem archive.
  # Keep the one-file delta separate so a platform maintainer does not have
  # to replace a rootfs, userdata, a bootloader or a partition table.
  files = registered_files(worker)
  target = result/(board+'.tar')
  offset = compose(base, target, worker, files=files)
  with base.open('rb') as original, target.open('rb') as registered:
    while offset:
      chunk = original.read(min(offset, 1024*1024))
      require(chunk and registered.read(len(chunk)) == chunk, 'Original filesystem changed')
      offset -= len(chunk)
  delta = result/(board+'-registration.tar')
  with tarfile.open(delta, 'x') as archive:
    image.add_assets(archive, files)
  with tarfile.open(delta, 'r:') as archive:
    item, = archive.getmembers()
    require(item.name == image.REGISTRATION and item.uid == item.gid == 0, 'Invalid registration layer')
    verify_asset(archive, item, item.name, files[item.name], files)


def build_pair(comma, jetson, uid, output, *, overlays=False, runtime=False, generators=False, register=False):
  check_inputs(comma, jetson, uid)
  require(sum((overlays, runtime, generators, register)) <= 1, 'Select only one layer type')
  require(not os.path.lexists(output), 'Fresh output required')
  # Publish only a complete pair. A second board failure leaves no first board artifact.
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    result = Path(tmp)/'pair'
    result.mkdir(mode=0o700)
    for base, board, worker in ((comma, 'comma', None), (jetson, 'jetson', uid)):
      if register:
        register_copy(base, board, worker, result)
        continue
      if overlays or runtime or generators:
        # Both builders can consume a separate small layer after the stock
        # export. Never package an account database or the base OS in it.
        files = image.assets(worker)
        inspect_tar(base, worker, files, built=False)
        if runtime or generators:
          # Check both origins. A partial image installation or a competing
          # runtime owner must not be silently shadowed by the other layer.
          files = image.runtime_assets(worker)
          inspect_tar(base, worker, files, built=False)
        if generators:
          inspect_tar(base, worker, image.runtime_assets(worker, generated=True), built=False)
          directory = result/board
          directory.mkdir(mode=0o700)
          entry = directory/image.GENERATOR
          payload = image.generator(worker)
          entry.write_bytes(payload)
          require(entry.read_bytes() == payload, 'Incomplete generator')
          # An approved early loader can supply just this entry in /run.
          # No writes to the live system generator directory or the base OS.
          layer = result/(board+'-generator.tar')
          item = tarfile.TarInfo('run/systemd/system-generators/'+image.GENERATOR)
          item.size, item.mode = len(payload), 0o755
          with tarfile.open(layer, 'x') as out:
            out.addfile(item, io.BytesIO(payload))
          with tarfile.open(layer, 'r:') as check:
            single, = check.getmembers()
            require(single.name == item.name and single.isfile() and single.uid == single.gid == 0
                    and single.mode == 0o755 and check.extractfile(single).read() == payload, 'Invalid generator layer')
          continue
        layer = result/(board+('-run.tar' if runtime else '-overlay.tar'))
        with tarfile.open(layer, 'x') as out:
          image.add_assets(out, files)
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


AGNOS_SCRIPT = '9750acb35f575688656698cb982c4b10098f5407996184d962de2299fc1a8025'
AGNOS_DOCKER = '1ce44124f8a9a3eb512a87868a18701adb64875757c7fb08d4de7386512acc48'
AGNOS_META = '51476843f0ad2d5c030453294de94bd8b5b148f412f52612b5b4910388830983'
EXPORT = 'docker container export -o $BUILD_DIR/filesystem.tar $CONTAINER_ID'
UNPACK = 'exec_as_root tar -xf $BUILD_DIR/filesystem.tar -C $ROOTFS_DIR > /dev/null'


def prepare_builder(tree, jetson, uid, output):
  """Generate (never run) a separate build entry for a dedicated AGNOS 18.4 development tree."""
  check_host(uid)
  require(not os.path.lexists(output) and output.parent.is_dir(), 'Fresh build directory required')
  require(jetson.suffix == '.tar' and jetson.is_file() and not jetson.is_symlink(), 'Jetson rootfs archive required')
  tree, jetson, output = tree.resolve(strict=True), jetson.resolve(strict=True), output.resolve()
  # The pinned builder passes its directory to Docker as a build context
  # and uses unquoted paths. Never put the Jetson archive or pair inside it.
  require(re.fullmatch(r'/[A-Za-z0-9_./-]+', str(tree)) and tree != Path('/')
          and not jetson.is_relative_to(tree) and not output.is_relative_to(tree), 'Separate private development paths required')
  script = tree/'build_system.sh'
  docker = tree/'Dockerfile.agnos'
  meta = tree/'Dockerfile.builder'
  data = script.read_bytes()
  require(not meta.is_symlink() and hashlib.sha256(meta.read_bytes()).hexdigest() == AGNOS_META
          and not script.is_symlink() and not docker.is_symlink() and hashlib.sha256(data).hexdigest() == AGNOS_SCRIPT
          and hashlib.sha256(docker.read_bytes()).hexdigest() == AGNOS_DOCKER, 'Unrecognized AGNOS builder')
  inspect_tar(jetson, uid, image.assets(uid), built=False)
  entry = f'import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[3])!r}); from openpilot.tools.nexo_usb.parked_pair import main; main()'
  command = shlex.join([sys.executable, '-I', '-S', '-B', '-c', entry, '--jetson-research-uid', str(uid)])
  with jetson.open('rb') as src:
    approved = hashlib.file_digest(src, 'sha256').hexdigest()
  source = data.decode()
  start, stop = source.index('DIR="$(cd '), source.index('ROOTFS_DIR=')
  # Reuse stock image construction. Only the Comma tar enters its existing
  # extraction container, through stdin. No OS mount or service in this tool.
  preamble = f'''test "$(id -u)" != 0 && test ! -e /data/openpilot && test ! -e /etc/nv_tegra_release || exit 1
DIR={shlex.quote(str(tree))}
PAIR={shlex.quote(str(output/'pair'))}
JETSON={shlex.quote(str(jetson))}
cd "$DIR"
echo "{AGNOS_SCRIPT}  build_system.sh" | sha256sum -c -
echo "{AGNOS_DOCKER}  Dockerfile.agnos" | sha256sum -c -
echo "{AGNOS_META}  Dockerfile.builder" | sha256sum -c -
test "$(sha256sum < "$JETSON")" = "{approved}  -"
BUILD_DIR="$DIR/build-fe-p24"
OUTPUT_DIR="$DIR/output-fe-p24"
test ! -e "$PAIR" && test ! -L "$PAIR" || exit 1
mkdir -m 700 "$BUILD_DIR" "$OUTPUT_DIR"
'''
  # GNU tar can create implicit parents as 0700 under a restrictive umask.
  # A root-only check of the payload hashes would miss a blocked Comma user.
  checks = [f'test "$(exec_as_root stat -c %u:%a "$ROOTFS_DIR/{path}")" = 0:755'
            for path in ('usr/lib/nexo-fe-parked', 'etc/nexo-fe-parked', 'etc/systemd/system/adbd.service.wants')]
  for name, asset in image.assets().items():
    if isinstance(asset, str):
      checks.append(f'test "$(exec_as_root readlink "$ROOTFS_DIR/{name}")" = "{asset}"')
    else:
      checks.append(f'test "$(exec_as_root sha256sum "$ROOTFS_DIR/{name}")" = "{hashlib.sha256(asset).hexdigest()}  $ROOTFS_DIR/{name}"')
  hook = f'''{EXPORT}
{command} --comma-base "$BUILD_DIR/filesystem.tar" --jetson-base "$JETSON" --output "$PAIR"
{command} --comma-base "$PAIR/comma.tar" --jetson-base "$PAIR/jetson.tar" --verify-built
docker exec -i "$MOUNT_CONTAINER_ID" tar -xf - -C "$ROOTFS_DIR" < "$PAIR/comma.tar"
'''+'\n'.join(checks)+'\n'
  source = source[:start]+preamble+source[stop:]
  require(source.count(EXPORT+'\n'+UNPACK+'\n') == 1, 'Unknown AGNOS export order')
  source = source.replace(EXPORT+'\n'+UNPACK+'\n', hook)
  # Do not publish a completed build marker if the stock image build fails.
  source += '\ntest -s "$OUT_IMAGE"\ncp -- "$OUT_IMAGE" "$PAIR/comma-system.img"\n'
  source += '(cd "$PAIR" && sha256sum comma-system.img comma.tar jetson.tar > pending && mv pending SHA256SUMS)\n'
  output.mkdir(mode=0o700)
  with (output/'build-p24.sh').open('x') as dest:
    dest.write(source)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  base = parser.add_mutually_exclusive_group(required=True)
  base.add_argument('--comma-base', type=Path)
  base.add_argument('--prepare-agnos', type=Path, help='Prepare a reviewed build script in --output, without executing it')
  parser.add_argument('--jetson-base', type=Path, required=True)
  parser.add_argument('--jetson-research-uid', type=int, required=True)
  action = parser.add_mutually_exclusive_group(required=True)
  action.add_argument('--output', type=Path)
  action.add_argument('--overlays', type=Path, help='Emit only the paired offline build layers after both base checks')
  action.add_argument('--runtime-pair', type=Path, help='Build two volatile /run layers for a reviewed early boot loader')
  action.add_argument('--generators', type=Path, help='Build isolated system generators for review without registering them')
  action.add_argument('--register-offline', type=Path, help='Register both generators in new offline copies and verify the one-file deltas')
  action.add_argument('--registration-only', type=Path, help='Prepare just the two add-only files and their base-bound maintenance manifest')
  action.add_argument('--registration-packages', type=Path, help='Build two script-free packages for an approved offline maintenance provider')
  action.add_argument('--verify-packages', type=Path, help='Rebuild and compare both registration packages without installing them')
  action.add_argument('--verify-changes', type=Path, help='Check the paired change set against the original archives and worker')
  action.add_argument('--verify-registration', action='store_true', help='Check persistent registrations in both offline copies')
  action.add_argument('--verify-built', action='store_true', help='Check both final tar inputs without modifying them')
  args = parser.parse_args()
  if args.prepare_agnos:
    if not args.output:
      parser.error('--prepare-agnos requires --output')
    prepare_builder(args.prepare_agnos, args.jetson_base, args.jetson_research_uid, args.output)
    print('별도 개발 PC용 build-p24.sh를 생성했습니다. 실행, 설치, 실제 부팅은 수행하지 않았습니다.')
    return
  if args.register_offline:
    build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.register_offline, register=True)
    print('개발용 사본 두 개의 systemd 영구 경로 등록과 단일 파일 변경분을 확인했습니다. 실기에는 적용하지 않았습니다.')
    return
  if args.registration_packages or args.verify_packages:
    maintenance_inputs(args.comma_base, args.jetson_base, args.jetson_research_uid, args.registration_packages or args.verify_packages,
                       verify=args.verify_packages is not None, packages=True)
    print('개발용 원본 두 개와 단일 파일 패키지 두 개를 대조했습니다. 서명·기기 등록·부팅·USB 왕복은 수행하지 않았습니다.')
    return
  if args.registration_only or args.verify_changes:
    maintenance_inputs(args.comma_base, args.jetson_base, args.jetson_research_uid, args.registration_only or args.verify_changes,
                       verify=bool(args.verify_changes))
    print('보드별 등록 파일 하나와 원본 일치를 확인했습니다. 기기 설치, 서명 및 부팅 검증은 수행하지 않았습니다.')
    return
  if args.verify_registration:
    verify_registration(args.comma_base, args.jetson_base, args.jetson_research_uid)
    print('두 사본의 영구 등록 파일이 일치합니다. 실제 부팅과 USB 왕복은 별도입니다.')
    return
  if args.verify_built:
    verify_pair(args.comma_base, args.jetson_base, args.jetson_research_uid)
    print('두 빌드의 부팅 파일과 시작 연결을 확인했습니다. 실제 부팅은 미검증입니다.')
    return
  if args.generators:
    build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.generators, generators=True)
    print('두 보드의 자동 부팅 생성기를 개발 PC에 만들었습니다. 실제 기기에 등록하지 않았습니다.')
    return
  if args.runtime_pair:
    build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.runtime_pair, runtime=True)
    print('두 보드의 1회 부팅용 /run 파일을 생성했습니다. 기기, 부팅 로더 및 현재 서비스는 변경하지 않았습니다.')
    return
  if args.overlays:
    build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.overlays, overlays=True)
    print('두 빌드용 부팅 파일을 분리했습니다. 최종 이미지 검증과 실제 부팅은 미완료입니다.')
    return
  build_pair(args.comma_base, args.jetson_base, args.jetson_research_uid, args.output)
  print('연구용 부팅 파일과 두 보드의 이미지 구성을 확인했습니다. 실제 설치와 부팅은 수행하지 않았습니다.')


if __name__ == '__main__':
  main()
