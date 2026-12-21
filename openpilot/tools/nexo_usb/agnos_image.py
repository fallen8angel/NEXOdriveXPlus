"""Build a detached AGNOS 18.4 image overlay offline. No installer or live system operations."""
import argparse
import inspect
import io
import json
from pathlib import Path
import tarfile
import zipfile

from openpilot.tools.jetson import lte_share
from openpilot.tools.jetson.transport import ffs
from openpilot.tools.nexo_usb import agnos_owner, bulk_prebind, level5


OWNER = 'nexo-fe-bulk.service'
UNIT = """[Unit]
Description=NEXO FE detached bench FunctionFS holder
ConditionPathExists=/etc/nexo-fe-bench/detached
ConditionPathExists=/config/usb_gadget/g1/configs/c.1/ncm.0
ConditionPathExists=/config/usb_gadget/g1/configs/c.1/ffs.adb
Before=adbd.service
RefuseManualStart=yes
RefuseManualStop=yes

[Service]
Type=notify
NotifyAccess=main
RuntimeDirectory=nexo-fe-bulk
RuntimeDirectoryMode=0755
ExecStart=/usr/bin/python3 -I -S -B /usr/lib/nexo-fe-bench/owner.pyz
TimeoutStartSec=8
Restart=no
NoNewPrivileges=yes
UMask=0022
"""
# This is optional even when the image contains the opt-in. A refused
# preflight must not prevent the OS from starting its original ADB/NCM.
ORDER = f"""[Unit]
Wants={OWNER}
After={OWNER}
"""


def archive(*, session=False):
  """Bundle only reviewed code and static Jetlink descriptor data. No /data Python imports as root."""
  result = io.BytesIO()
  with zipfile.ZipFile(result, 'w') as z:
    def add(path, data):
      z.writestr(zipfile.ZipInfo(path), data)
    for pkg in ('openpilot', 'openpilot/tools', 'openpilot/tools/jetson', 'openpilot/tools/jetson/transport',
                'openpilot/tools/nexo_usb'):
      add(pkg+'/__init__.py', '')
    add('openpilot/tools/jetson/lte_share.py', 'from pathlib import Path\n'+inspect.getsource(lte_share.offroad))
    add('openpilot/tools/jetson/transport/ffs.py',
        f'def build_descriptors():\n  return {ffs.build_descriptors()!r}\n'
        + f'def build_strings(name):\n  return {{"NEXO FE AI bench": {ffs.build_strings("NEXO FE AI bench")!r}}}[name]\n')
    add('openpilot/tools/nexo_usb/level5.py', 'from pathlib import Path\nimport hashlib\n'+
        '\n'.join(inspect.getsource(f) for f in (level5.require, level5.agnos_profile, level5.bulk_gadget)))
    add('openpilot/tools/nexo_usb/bulk_prebind.py', inspect.getsource(bulk_prebind))
    if session:
      from openpilot.tools.nexo_usb import agnos_session
      add('LICENSE.jetlink', (Path(__file__).resolve().parent.parent / 'jetson/LICENSE.jetlink').read_bytes())
      add('openpilot/tools/nexo_usb/agnos_owner.py', inspect.getsource(agnos_owner))
      add('openpilot/tools/nexo_usb/agnos_session.py', inspect.getsource(agnos_session))
      unit = (UNIT.replace('/etc/nexo-fe-bench/detached', '/run/nexo-fe-session/ticket')
              .replace('/usr/lib/nexo-fe-bench/owner.pyz', '/run/nexo-fe-session/owner.pyz --stock-owner'))
      add('__main__.py', f'from openpilot.tools.nexo_usb.agnos_session import main\nmain({unit!r}, {ORDER!r})\n')
    else:
      add('__main__.py', inspect.getsource(agnos_owner))
  return result.getvalue()


def build(destination):
  base = Path(__file__).resolve().parent.parent / 'jetson'
  assets = {'usr/lib/nexo-fe-bench/owner.pyz': archive(),
            'usr/lib/nexo-fe-bench/LICENSE.jetlink': (base / 'LICENSE.jetlink').read_bytes(),
            'etc/systemd/system/'+OWNER: UNIT.encode(),
            'etc/systemd/system/adbd.service.d/90-nexo-fe-bench.conf': ORDER.encode(),
            'etc/nexo-fe-bench/detached': b'NEXO FE detached bench\n'}
  with tarfile.open(destination, 'x') as tar:
    for name, data in assets.items():
      info = tarfile.TarInfo(name)
      info.mode, info.size = 0o644, len(data)
      tar.addfile(info, io.BytesIO(data))
  return sorted(assets)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--disconnected-bench', required=True, action='store_true')
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  if args.output.suffix != '.tar':
    parser.error('Choose a new .tar file')
  print(json.dumps(dict(offline_only=True, members=build(args.output))))


if __name__ == '__main__':
  main()
