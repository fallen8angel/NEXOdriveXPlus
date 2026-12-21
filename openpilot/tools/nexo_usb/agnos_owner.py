"""Exclusive, resident g1 helper for an offline-built AGNOS 18.4 bench image.

The stock adb-param-watcher calls systemctl start adbd between setup and
the first bind. Only that startup dependency can request this helper.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import time

from openpilot.tools.nexo_usb import bulk_prebind as hook
from openpilot.tools.nexo_usb.level5 import agnos_profile

RUN = Path('/run/nexo-fe-bulk')
ADB = Path('/data/params/d/AdbEnabled')
MARKER = Path('/etc/nexo-fe-bench/detached')
PROFILE = dict(version='18.4', setup='18.4', watcher='shared', adbd='18.4', bind_sequence='set_adb_after_adbd')


def ready(address):
  """Release the startup barrier. A successful send is NOT a bulk proof."""
  with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
    channel.settimeout(1)
    channel.connect('\0'+address[1:] if address.startswith('@') else address)
    channel.sendall(b'READY=1\nSTATUS=Holding AI ep0, waiting for stock g1 bind')


def receipt(owner):
  # c.1 contains exactly two NCM interfaces, ADB and then AI.
  status = owner.confirm_agnos(3)
  status.update(mount_id=hook._mount_id(), ep0=list(hook._identity(hook._MOUNT / 'ep0')), pid=os.getpid())
  return status


def retain(owner, stopping):
  """Never unbind, close a live ep0 or restart adbd, even on a failed confirmation."""
  record = RUN / 'mapped.json'
  pending = RUN / 'pending'
  bound = False
  last = None
  while True:
    try:
      controller = (hook._ROOT / 'g1' / 'UDC').read_text().strip()
      if not controller and (bound or stopping()):
        record.unlink(missing_ok=True)
        owner.release_after_unbind()
        return
      bound |= bool(controller)
      if controller:
        proof = receipt(owner)
        if proof != last:
          # A later reconfiguration must not validate a run spanning a lost mapping.
          pending.write_text(json.dumps(dict(proof, mapped_since_ns=time.monotonic_ns())))
          pending.replace(record)
          last = proof
    except (OSError, RuntimeError, ValueError):
      # A cable unplug, suspended host or mismatched interface withdraws
      # the proof but must not tear down the shared controller.
      last = None
      try:
        record.unlink(missing_ok=True)
      except OSError:
        pass
    time.sleep(.25)


def prepare():
  hook._require(agnos_profile() == PROFILE, 'AGNOS 18.4 required')
  hook._require(ADB.read_bytes().strip() == b'1', 'ADB not requested by the owner')
  hook._require(MARKER.read_bytes() == b'NEXO FE detached bench\n', 'Missing image opt-in')
  hook._guard()
  return hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)


def main(*, session_hook=None):
  address = os.environ['NOTIFY_SOCKET']
  hook._require(os.geteuid() == 0 and os.getppid() == 1 and address in ('/run/systemd/notify', '@/org/freedesktop/systemd1/notify'),
                'Only the system boot owner may run this helper')
  stopped = False

  def stop(*_):
    nonlocal stopped
    stopped = True

  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, stop)
  for path in ((RUN, MARKER) if session_hook is None else (RUN,)):
    info = path.lstat()
    hook._require(info.st_uid == 0 and info.st_mode & 0o022 == 0 and not path.is_symlink(), 'Untrusted bench image')
  with (RUN / 'owner.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (RUN / 'mapped.json').unlink(missing_ok=True)
    owner = prepare() if session_hook is None else session_hook()
    try:
      hook._guard()
      hook._require(not stopped, 'Owner stopping')
      ready(address)
    except BaseException:
      owner.release_after_unbind()
      raise
    retain(owner, lambda: stopped)


if __name__ == '__main__':
  main()
