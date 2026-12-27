"""Build separate, opt-in FE research images offline. Never install, reload or operate services here."""
import argparse
import inspect
import io
import os
from pathlib import Path
from importlib import resources
import socket
import struct
import sys
import tarfile
import zipfile

from openpilot.tools.nexo_usb import agnos_image, agnos_session, parked_boot, probe, level5 as v
from openpilot.tools.nexo_usb.level5 import require, send_ai_fd


OWNER = 'nexo-fe-parked.service'
SOCKET = 'nexo-fe-ai3.socket'
RUN_CODE = '/run/nexo-fe-parked-code'
GENERATOR = 'nexo-fe-boot'
REGISTRATION = 'usr/lib/systemd/system-generators/'+GENERATOR
GENERATED = '/run/systemd/generator'
UNIT = agnos_image.UNIT.replace('detached bench', 'parked transport').replace(
  '/etc/nexo-fe-bench/detached', str(parked_boot.MARKER)).replace(
  'RuntimeDirectory=nexo-fe-bulk', 'RuntimeDirectory=nexo-fe-parked').replace(
  '/usr/lib/nexo-fe-bench/owner.pyz', '/usr/lib/nexo-fe-parked/owner.pyz')
LISTEN = """[Unit]
Description=NEXO FE AI interface 3 descriptor

[Socket]
ListenSequentialPacket=/run/nexo-fe-ai3.sock
SocketUser={uid}
SocketMode=0600
Accept=yes
MaxConnections=1
RemoveOnStop=yes
"""
BROKER = """[Unit]
Description=NEXO FE isolated USB descriptor handoff

[Service]
Type=exec
StandardInput=socket
StandardOutput=inherit
ExecStart=/usr/bin/python3 -I -S -B /usr/lib/nexo-fe-parked/ai3.py
NoNewPrivileges=yes
RuntimeMaxSec=3
UMask=0077
"""


def handoff(uid):
  # Invoked by a socket unit, only for one dedicated local account. The
  # upstream device-wide plugdev rule would also grant access to NCM/ADB.
  require(os.getppid() == 1 and os.geteuid() == 0 and sys.flags.isolated and sys.flags.no_site and len(sys.argv) == 1,
          'Only the isolated broker may run')
  with socket.socket(fileno=0) as channel:
    require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET
            and channel.getsockname() == '/run/nexo-fe-ai3.sock', 'Unexpected AI socket')
    pid, user, _ = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    require(user == uid and pid > 1 and uid >= 1000, 'Wrong AI user')
    channel.settimeout(1)
    message = channel.recv(33)
    require(len(message) == 32, 'Malformed AI request')
    name, bus, address, ep_in, ep_out = struct.unpack('16p4I', message)
    iface = name.decode('ascii')
    require(message == struct.pack('16p4I', name, bus, address, ep_in, ep_out)
            and 129 <= ep_in <= 143 and 1 <= ep_out <= 15, 'Invalid AI endpoints')
    # The existing isolated helper re-derives the entire target from sysfs,
    # validates the character device and drops access before SCM_RIGHTS.
    sys.argv[1:] = [iface, str(bus), str(address), '1', '3', str(ep_in), str(ep_out)]
    send_ai_fd()


def owner_archive(*, runtime=False, code=RUN_CODE):
  # Start with the existing isolated, pinned FunctionFS descriptors. Only
  # include read-only systemd inspection from the bench session module.
  data = io.BytesIO()
  prefix = 'openpilot/tools/nexo_usb/'
  with zipfile.ZipFile(io.BytesIO(agnos_image.archive())) as base, zipfile.ZipFile(data, 'w') as out:
    def add(name, value):
      out.writestr(zipfile.ZipInfo(name), value)
    for name in base.namelist():
      if name == '__main__.py':
        add(prefix+'agnos_owner.py', base.read(name))
      elif name == prefix+'level5.py':
        add(name, base.read(name).decode()+'\nimport sys\n'+inspect.getsource(v.home_ncm_snapshot)+inspect.getsource(v.home_preservation))
      else:
        add(name, base.read(name))
    add(prefix+'probe.py', f'COMMA = {probe.COMMA!r}\n')
    session = inspect.getsource(agnos_session)
    add(prefix+'agnos_session.py', session[:session.index('def verify_properties(')]+inspect.getsource(agnos_session.trusted_dir))
    add(prefix+'parked_boot.py', inspect.getsource(parked_boot))
    if runtime:
      add('__main__.py', 'from openpilot.tools.nexo_usb import parked_boot as b\n'
          + f"b.MARKER = b.Path('{code}/opt-in')\nb.main()\n")
    else:
      add('__main__.py', 'from openpilot.tools.nexo_usb.parked_boot import main\nmain()\n')
  return data.getvalue()


def assets(uid=None):
  if uid is None:
    return {'usr/lib/nexo-fe-parked/owner.pyz': owner_archive(),
            'usr/lib/nexo-fe-parked/LICENSE.jetlink': (resources.files('openpilot.tools.jetson')/'LICENSE.jetlink').read_bytes(),
            str(parked_boot.MARKER).lstrip('/'): (parked_boot.SCOPE+'\n').encode(),
            'etc/systemd/system/'+OWNER: UNIT.encode(),
            'etc/systemd/system/adbd.service.wants/'+OWNER: '../'+OWNER}
  require(type(uid) is int and 1000 <= uid < 65534, 'Select a dedicated unprivileged research UID')
  source = 'import os, socket, struct, sys\nfrom pathlib import Path\n'
  source += '\n'.join(inspect.getsource(f) for f in (require, v.bulk_target, send_ai_fd, handoff))
  return {'usr/lib/nexo-fe-parked/ai3.py': (source+f'\nhandoff({uid})\n').encode(),
          'etc/systemd/system/'+SOCKET: LISTEN.format(uid=uid).encode(),
          'etc/systemd/system/nexo-fe-ai3@.service': BROKER.encode(),
          'etc/systemd/system/sockets.target.wants/'+SOCKET: '../'+SOCKET}


def runtime_assets(uid=None, *, generated=False):
  """One boot only. For a trusted early loader after /run is mounted and before PID 1 loads units."""
  result = {}
  code = GENERATED+'/nexo-fe-parked-code' if generated else RUN_CODE
  units = GENERATED if generated else '/run/systemd/system'
  for path, value in assets(uid).items():
    if path.startswith('etc/systemd/system/'):
      name = units.lstrip('/')+'/'+path.removeprefix('etc/systemd/system/')
      if isinstance(value, bytes) and path.endswith('.service'):
        value = value.replace(b'/usr/lib/nexo-fe-parked', code.encode()).replace(b'/etc/nexo-fe-parked', code.encode())
    else:
      name = code.lstrip('/')+'/'+Path(path).name
      if path.endswith('/owner.pyz'):
        value = owner_archive(runtime=True, code=code)
    result[name] = value
  return result


def generate_units(output, payload):
  """Called by systemd during generator discovery. Only publish the wants link last."""
  import stat
  def trusted(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
      raise ValueError('Unsafe generator directory')
  trusted(output)
  for name, _ in payload:
    path = output/name
    if os.path.lexists(path):
      raise ValueError('Existing generator output')
    if path.parent != output:
      path.parent.mkdir(mode=0o755, exist_ok=True)
      trusted(path.parent)
  created = []
  try:
    for name, value in payload:
      path = output/name
      if isinstance(value, str):
        path.symlink_to(value)
      else:
        with path.open('xb') as stream:
          created.append((path, os.fstat(stream.fileno())))
          stream.write(value)
  except BaseException:
    for path, info in reversed(created):
      if os.path.lexists(path) and os.path.samestat(info, path.lstat()):
        path.unlink()
    raise


def generator_entry(payload, board):
  import stat
  output = Path('/run/systemd/generator')
  allowed = [Path(base)/'systemd/system-generators/nexo-fe-boot' for base in ('/etc', '/usr/lib', '/run', '/usr/local/lib')]
  program = Path(sys.argv[0])
  # Ubuntu may invoke the vendor generator via the merged-/usr alias.
  if program == Path('/lib/systemd/system-generators/nexo-fe-boot'):
    link = Path('/lib')
    if link.lstat().st_uid or not link.is_symlink() or os.readlink(link) not in ('usr/lib', '/usr/lib'):
      raise ValueError('Untrusted library alias')
    program = allowed[1]
  if (os.geteuid() != 0 or not sys.flags.isolated or not sys.flags.no_site or program not in allowed[:3]
      or sys.argv[1:] != [str(output), str(output)+'.early', str(output)+'.late']):
    raise ValueError('System generator invocation required')
  # Only the reviewed generator in a system-owned path can provide code.
  # Do not read executable material from the checkout, user data or the peer.
  if sum(os.path.lexists(p) for p in allowed) != 1:
    raise ValueError('Conflicting system generator')
  for path in (program, output):
    for node in (path, *path.parents):
      s = node.lstat()
      correct = stat.S_ISREG(s.st_mode) if node == program else stat.S_ISDIR(s.st_mode)
      if not correct or s.st_uid or s.st_mode & 0o022:
        raise ValueError('Untrusted system generator path')
  if board == 'comma':
    if Path('/VERSION').read_text().strip() != '18.4' or not Path('/usr/comma/set_adb.sh').is_file():
      raise ValueError('Unsupported AGNOS')
  elif not Path('/etc/nv_tegra_release').read_text().startswith('# R36 (release), REVISION: 4.7,'):
    raise ValueError('Unsupported Jetson release')
  for base in ('/etc/systemd/system', '/usr/lib/systemd/system', '/run/systemd/system'):
    for unit in ('nexo-fe-parked.service', 'nexo-fe-ai3.socket', 'nexo-fe-ai3@.service', 'nexo-fe-bulk.service'):
      if os.path.lexists(Path(base)/unit) or os.path.lexists(Path(base)/(unit+'.d')):
        raise ValueError('Existing USB owner')
  os.umask(0o022)
  generate_units(output, payload)


def generator(uid=None):
  """Self-contained entry for an approved system generator directory. No live registration."""
  files = runtime_assets(uid, generated=True)
  payload = [(str(Path('/'+name).relative_to(GENERATED)), value) for name, value in files.items()]
  require(isinstance(payload[-1][1], str) and all(isinstance(v, bytes) for _, v in payload[:-1]), 'Dependency must be last')
  board = 'comma' if uid is None else 'jetson'
  code = '#!/usr/bin/python3 -ISB\nimport os, sys\nfrom pathlib import Path\n'
  code += inspect.getsource(generate_units)+'\n'+inspect.getsource(generator_entry)
  code += f'\ngenerator_entry({payload!r}, {board!r})\n'
  compile(code, GENERATOR, 'exec')
  return code.encode()


def add_assets(tar, files):
  for name, content in files.items():
    info = tarfile.TarInfo(name)
    if isinstance(content, str):
      info.type, info.linkname = tarfile.SYMTYPE, content
      tar.addfile(info)
    else:
      info.mode, info.size = (0o755 if name == REGISTRATION else 0o644), len(content)
      tar.addfile(info, io.BytesIO(content))


def build(destination, uid=None):
  files = assets(uid)
  with tarfile.open(destination, 'x') as tar:
    add_assets(tar, files)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  board = parser.add_mutually_exclusive_group(required=True)
  board.add_argument('--comma-image', action='store_true')
  board.add_argument('--jetson-research-uid', type=int)
  parser.add_argument('--output', type=Path, required=True)
  options = parser.parse_args()
  require(options.output.suffix == '.tar', 'New offline .tar file required')
  build(options.output, options.jetson_research_uid)
