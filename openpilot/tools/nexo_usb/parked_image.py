"""Build separate, opt-in FE research images offline. Never install, reload or operate services here."""
import argparse
import inspect
import io
import os
from pathlib import Path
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


def owner_archive(*, runtime=False):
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
          + f"b.MARKER = b.Path('{RUN_CODE}/opt-in')\nb.main()\n")
    else:
      add('__main__.py', 'from openpilot.tools.nexo_usb.parked_boot import main\nmain()\n')
  return data.getvalue()


def assets(uid=None):
  if uid is None:
    return {'usr/lib/nexo-fe-parked/owner.pyz': owner_archive(),
            'usr/lib/nexo-fe-parked/LICENSE.jetlink': (Path(__file__).resolve().parents[1]/'jetson/LICENSE.jetlink').read_bytes(),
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


def runtime_assets(uid=None):
  """One boot only. For a trusted early loader after /run is mounted and before PID 1 loads units."""
  result = {}
  for path, value in assets(uid).items():
    if path.startswith('etc/systemd/system/'):
      name = 'run/'+path.removeprefix('etc/')
      if isinstance(value, bytes) and path.endswith('.service'):
        value = value.replace(b'/usr/lib/nexo-fe-parked', RUN_CODE.encode()).replace(b'/etc/nexo-fe-parked', RUN_CODE.encode())
    else:
      name = RUN_CODE.lstrip('/')+'/'+Path(path).name
      if path.endswith('/owner.pyz'):
        value = owner_archive(runtime=True)
    result[name] = value
  return result


def add_assets(tar, files):
  for name, content in files.items():
    info = tarfile.TarInfo(name)
    if isinstance(content, str):
      info.type, info.linkname = tarfile.SYMTYPE, content
      tar.addfile(info)
    else:
      info.mode, info.size = 0o644, len(content)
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
