"""Build an offline two-root maintenance tool. No checkout or third-party packages on the maintenance station."""
import argparse
import hashlib
import inspect
import io
from pathlib import Path
import zipfile


def build():
  from openpilot.tools.nexo_usb import agnos_image, agnos_session, level5, parked_boot, parked_image, parked_pair, parked_roots, parked_stock
  # Reuse the descriptor-only archive. Keep the target-side owner out of
  # __main__ and omit SSH clients, vehicle code and full Jetlink imports.
  buf = io.BytesIO()
  prefix = 'openpilot/tools/nexo_usb/'
  with zipfile.ZipFile(io.BytesIO(agnos_image.archive())) as base, zipfile.ZipFile(buf, 'w') as out:
    def add(name, data):
      out.writestr(zipfile.ZipInfo(name), data)
    for name in base.namelist():
      data = base.read(name)
      if name == '__main__.py':
        name = prefix+'agnos_owner.py'
      if name == prefix+'level5.py':
        functions = (level5.home_ncm_snapshot, level5.home_preservation, level5.bulk_target, level5.send_ai_fd)
        data += ('\nimport sys\n'+'\n'.join(inspect.getsource(f) for f in functions)).encode()
      add(name, data)
    add(prefix+'probe.py', f'COMMA = {parked_image.probe.COMMA!r}\n')
    for module in (agnos_image, agnos_session, parked_boot, parked_image, parked_pair, parked_roots, parked_stock):
      add(module.__name__.replace('.', '/')+'.py', inspect.getsource(module))
    add('openpilot/tools/jetson/LICENSE.jetlink', (Path(__file__).parent.parent/'jetson/LICENSE.jetlink').read_bytes())
    add('__main__.py', 'from openpilot.tools.nexo_usb.parked_roots import main\nraise SystemExit(main())\n')
  return buf.getvalue()


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  data = build()
  with args.output.open('xb') as output:
    output.write(data)
  print(hashlib.sha256(data).hexdigest(), '', args.output)


if __name__ == '__main__':
  main()
