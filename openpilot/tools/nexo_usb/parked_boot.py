"""AGNOS 18.4 startup dependency for the offline parked research image.

The stock watcher retains exclusive authority to bind g1. A transport
observation is not permission to acquire or transmit a frame.
"""
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import stat
import sys
import time

from openpilot.tools.nexo_usb import agnos_owner, agnos_session, bulk_prebind as hook, level5 as v


RUN = Path('/run/nexo-fe-parked')
BOOT = Path('/proc/sys/kernel/random/boot_id')
CONTROLLER = 'a600000.dwc3'
SCOPE = 'fe_parked_transport_v1'
MARKER = Path('/etc/nexo-fe-parked/opt-in')


def _ticket():
  ticket = RUN/'requested'
  for path, kind in ((RUN, stat.S_ISDIR), (ticket, stat.S_ISREG)):
    info = path.lstat()
    hook._require(kind(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022, 'Untrusted boot request')
  boot = BOOT.read_text().strip()
  hook._require(len(boot) == 36 and agnos_session.small(ticket)[0] == SCOPE+' '+boot, 'Missing current boot opt-in')
  hook._require(not os.path.lexists(agnos_owner.RUN) and not os.path.lexists(agnos_session.STAGE), 'Bench owner present')
  return boot, hook._identity(RUN), hook._identity(ticket)


def prepare_before_bind(*, exclusive_owner):
  """Called between stock g1 setup and bind, with the controller still unplugged and locked."""
  hook._require(exclusive_owner is True and os.geteuid() == 0, 'Stock owner required')
  request = _ticket()
  hook._require(not os.path.lexists(RUN/'mapped.json'), 'Previous mapping exists')
  agnos_session.stock()
  def base(published):
    g1 = hook._guard()
    hook._require(agnos_session.small(agnos_owner.ADB)[0] == '1', 'Stock ADB request required')
    hook._require((hook._CONTROLLERS/CONTROLLER/'state').read_text().strip() == 'not attached', 'Already attached')
    hook._require(_ticket() == request, 'Boot owner changed')
    return hook._agnos_base(g1, published=published, bound=False)
  identities = base(False)
  state, tick = agnos_session.current_manager()
  hook._require(base(False) == identities, 'Stock links changed')
  prepared = hook._prepare(agnos=True)
  try:
    hook._require(base(True) == identities and agnos_session.offroad() == state and agnos_session.heartbeat() >= tick,
                  'Offroad or base changed before bind')
    return ParkedTransport(prepared, request, identities)
  except BaseException:
    prepared.release_after_unbind()
    raise


class ParkedTransport:
  """Owner calls sample at 4 Hz and releases only after stock unbind. Never bind or rebind here."""
  def __init__(self, prepared, request, identities):
    self.prepared, self.request, self.identities = prepared, request, identities
    self.mount = hook._mount_id()
    self.control = hook._identity(hook._MOUNT/'ep0')
    self.baseline = self.generation = self.last_sample = None
    self.retired = False

  def _withdraw(self):
    self.generation = None
    try:
      if hook._identity(RUN) == self.request[1]:
        (RUN/'mapped.json').unlink(missing_ok=True)
    except FileNotFoundError:
      pass

  def sample(self):
    # The Offroad-only bench owner continues to use its own independent
    # confirm_agnos. This owner records transport identity only.
    try:
      hook._require(not self.retired and _ticket() == self.request, 'Expired boot request')
      hook._require(not os.path.lexists(hook._ENABLED) and agnos_session.small(agnos_owner.ADB)[0] == '1', 'Owner disabled')
      g1 = hook._ROOT/'g1'
      hook._require(hook._agnos_base(g1, published=True, bound=True) == self.identities
                    and hook._mount_id() == self.mount and hook._identity(hook._MOUNT/'ep0') == self.control,
                    'Boot identity changed')
      hook._require(v.bulk_gadget() == hook._AGNOS_IDS and fcntl.ioctl(self.prepared.ep0, 0x6780, 3) == 0, 'AI not mapped')
      status = v.home_ncm_snapshot()
      kept = v.home_preservation(self.baseline or status, status)
      hook._require(kept['same_usb0'] and kept['same_listener'], 'NCM not ready or changed')
      self.baseline = self.baseline or status
      now = time.monotonic_ns()
      hook._require(self.last_sample is None or 0 <= now-self.last_sample < 1_000_000_000, 'Boot sampling interrupted')
      self.last_sample = now
      self.generation = self.generation or now
      row = dict(profile='18.4', scope=SCOPE, boot_id=self.request[0], interface=3, mapped=True,
                 mapped_since_ns=self.generation, sampled_ns=now, pid=os.getpid(), mount_id=self.mount,
                 ep0=self.control, usb0_ifindex=self.baseline['usb0_ifindex'], listeners=self.baseline['port7000_listeners'])
      pending = RUN/'pending'
      with pending.open('x') as output:
        json.dump(row, output, separators=(',', ':'))
      pending.replace(RUN/'mapped.json')
      return True
    except (OSError, ValueError, RuntimeError):
      # A failure after successful enumeration cannot be silently rejoined.
      self.retired |= self.generation is not None
      self._withdraw()
      return False

  def release_after_unbind(self):
    hook._detached()
    self.retired = True
    self._withdraw()
    self.prepared.release_after_unbind()


def retain(lease, stopping):
  """Hold ep0 through every transient and until the stock owner's actual unbind."""
  bound = False
  while True:
    try:
      controller = (hook._ROOT/'g1'/'UDC').read_text().strip()
      if stopping() or (controller and controller != CONTROLLER):
        lease.retired = True
      if not controller and (bound or lease.retired):
        lease.release_after_unbind()
        return
      if controller:
        bound = True
        lease.sample()
    except (OSError, RuntimeError, ValueError):
      lease.retired = True
      try:
        lease._withdraw()
      except OSError:
        pass  # Readers independently reject an expired proof.
    time.sleep(.25)


def wait_initial(stopping):
  """Wait only for first publication. No gadget changes or admission inside this window."""
  # Keep the 8 s systemd ceiling and the original 6 s current_manager check.
  deadline = time.monotonic_ns()+1_000_000_000
  seen = {}
  stale = None
  while True:
    hook._detached()
    hook._require(agnos_session.small(agnos_owner.ADB)[0] == '1' and not os.path.lexists(hook._ENABLED)
                  and (hook._CONTROLLERS/CONTROLLER/'state').read_text().strip() == 'not attached',
                  'Stock request or detached USB changed')
    for name, expected in (('IsOnroad', '0'), ('IsOffroad', '1')):
      try:
        value, identity = agnos_session.small(agnos_session.PARAMS/name)
      except FileNotFoundError:
        hook._require(name not in seen, 'Lost road state before bind')
        continue
      hook._require(value == expected and seen.setdefault(name, identity) == identity, 'Road state changed before bind')
    # manager.py atomically replaces the watchdog. A stale file can
    # predate the two params. Its mere presence cannot end the wait, and
    # a future timestamp must never become valid just by waiting for it.
    ready = False
    if len(seen) == 2:
      try:
        text, identity = agnos_session.small(agnos_session.WATCH)
      except FileNotFoundError:
        hook._require(stale is None, 'Lost manager heartbeat before bind')
      else:
        stamp = float(text)
        hook._require(math.isfinite(stamp) and stamp > 0, 'Malformed manager heartbeat')
        now = time.monotonic_ns()/1e9
        if not stamp <= now <= stamp+5.:
          stale = identity[:2]
        else:
          ready = identity[:2] != stale
    left = deadline-time.monotonic_ns()
    hook._require(left > 0, 'Missing initial road state or heartbeat')
    if ready:
      return
    hook._require(not stopping(), 'Startup cancelled')
    time.sleep(min(.1, left/1e9))


def startup(address, stopping):
  """Called only via the optional adbd.service.wants dependency in the isolated image."""
  agnos_session.trusted_dir(RUN)
  st = MARKER.lstat()
  hook._require(st.st_uid == 0 and stat.S_ISREG(st.st_mode) and not st.st_mode & 0o022
                and agnos_session.small(MARKER)[0] == SCOPE, 'Missing parked image opt-in')
  with (RUN/'owner.lock').open('x') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hook._require(not stopping() and agnos_session.field('adb-param-watcher.service', 'ActiveState') == 'activating',
                  'Only the stock ADB request may prepare the controller')
    wait_initial(stopping)
    hook._guard()
    with (RUN/'requested').open('x') as request:
      request.write(SCOPE+' '+BOOT.read_text().strip())
    lease = prepare_before_bind(exclusive_owner=True)
    try:
      hook._require(agnos_session.field('adb-param-watcher.service', 'ActiveState') == 'activating',
                    'Stock request withdrawn during preparation')
      hook._guard()
      hook._require(not stopping() and _ticket() == lease.request and agnos_session.small(agnos_owner.ADB)[0] == '1',
                    'Startup request withdrawn')
      agnos_owner.ready(address)
    except BaseException:
      lease.release_after_unbind()
      raise
    retain(lease, stopping)


def main():
  address = os.environ.get('NOTIFY_SOCKET')
  hook._require(sys.flags.isolated and sys.flags.no_site and os.geteuid() == 0 and os.getppid() == 1
                and address in ('/run/systemd/notify', '@/org/freedesktop/systemd1/notify'), 'Image boot owner only')
  stopped = False
  def stop(*_):
    nonlocal stopped
    stopped = True
  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, stop)
  startup(address, lambda: stopped)
