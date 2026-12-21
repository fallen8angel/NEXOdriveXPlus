"""Optional hook for the exclusive g1 owner on a detached NEXO FE bench.

No CLI, service installation, binding, reconfiguration of a live device or
automatic finalizer. The owner must serialize this with its normal bind, keep
the returned ep0 open for the gadget lifetime and release only after unbind.
"""
import os
from pathlib import Path
import pwd
import subprocess

from openpilot.tools.jetson import lte_share
from openpilot.tools.jetson.transport.ffs import build_descriptors, build_strings

_ROOT = Path('/sys/kernel/config/usb_gadget')
_CONTROLLERS = Path('/sys/class/udc')
_MOUNT = Path('/dev/ffs-nexo-ai')
_ENABLED = Path('/data/nexo_jetlink_enabled')
_FUNCTION = 'ffs.nexo-ai'


def _require(ok, message):
  if not ok:
    raise RuntimeError(message)


def _detached():
  gadgets = list(_ROOT.iterdir())
  _require(gadgets == [_ROOT / 'g1'] and not gadgets[0].is_symlink(), 'Unexpected gadget owner')
  _require([p.name for p in _CONTROLLERS.iterdir()] == ['a600000.dwc3'], 'Unexpected UDC')
  _require(not (gadgets[0] / 'UDC').read_text().strip(), 'Refusing a bound gadget')
  return gadgets[0]


def _guard():
  g1 = _detached()
  _require(lte_share.offroad(), 'Offroad required')
  try:
    _ENABLED.lstat()
  except FileNotFoundError:
    return g1
  raise RuntimeError('Jetlink enabled')


def _base(g1):
  configs = list((g1 / 'configs').iterdir())
  _require(len(configs) == 1 and not configs[0].is_symlink(), 'Unexpected configuration')
  functions = g1 / 'functions'
  targets = {p.name: p.resolve(strict=True) for p in configs[0].iterdir() if p.is_symlink()}
  ncm = [p for p in targets.values() if p.parent == functions and p.name.startswith('ncm.')]
  _require(len(ncm) == 1 and (ncm[0] / 'ifname').read_text().strip() in ('usb0', 'usb%d'), 'Missing base NCM')
  _require(functions / 'ffs.adb' in targets.values(), 'Missing base ADB')
  _require(not any(p.name.startswith('ffs.') and p.name != 'ffs.adb' for p in targets.values()), 'Another FFS owner')
  return configs[0], targets


def _mount_id():
  matches = []
  for line in Path('/proc/self/mountinfo').read_text().splitlines():
    if line.split()[4] == str(_MOUNT):
      _require(line.split(' - ', 1)[1].split()[:2] == ['functionfs', 'nexo-ai'], 'Unexpected mount')
      matches.append(int(line.split()[0]))
  _require(len(matches) == 1 and not _MOUNT.is_symlink(), 'Ambiguous FunctionFS mount')
  return matches[0]


def _command(*args):
  subprocess.run(args, stdin=subprocess.DEVNULL, check=True, env={'PATH': '/usr/sbin:/usr/bin:/sbin:/bin'})


def _identity(path):
  s = path.lstat()
  return s.st_dev, s.st_ino


class PreparedBulk:
  """The g1 owner's resources only. Never remove a path reused by another owner."""

  def __init__(self):
    self.ep0 = None
    self._owned = []

  def _remember(self, path, operation):
    self._owned.append((path, _identity(path), operation))

  def release_after_unbind(self):
    while self._owned:
      path, identity, operation = self._owned[-1]
      _detached()
      _require(identity == _identity(path), 'Changed resource owner')
      operation()
      self._owned.pop()

  def _close(self):
    fd, self.ep0 = self.ep0, None
    os.close(fd)

  def _publish(self, config, targets):
    function = _ROOT / 'g1' / 'functions' / _FUNCTION
    link = config / _FUNCTION
    _require(not any(os.path.lexists(p) for p in (function, link, _MOUNT)), 'Existing AI resource')
    user = pwd.getpwnam('comma')
    _require(user.pw_uid > 0 and user.pw_gid > 0, 'Invalid endpoint owner')
    _guard()
    function.mkdir()
    self._remember(function, function.rmdir)
    _MOUNT.mkdir(mode=0o700)
    self._remember(_MOUNT, _MOUNT.rmdir)
    _guard()
    options = f'nosuid,nodev,noexec,uid={user.pw_uid},gid={user.pw_gid},rmode=0500,fmode=0600'
    _command('/bin/mount', '-i', '-t', 'functionfs', '-o', options, 'nexo-ai', str(_MOUNT))
    mount_id = _mount_id()
    def unmount():
      _require(_mount_id() == mount_id, 'Changed FunctionFS owner')
      _command('/bin/umount', '-i', str(_MOUNT))
    self._remember(_MOUNT, unmount)
    control = _MOUNT / 'ep0'
    self.ep0 = os.open(control, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    self._remember(control, self._close)
    for blob in (build_descriptors(), build_strings('NEXO FE AI bench')):
      _guard()
      _require(os.write(self.ep0, blob) == len(blob), 'Short FunctionFS descriptor')
    _require(all((_MOUNT / name).is_file() and not (_MOUNT / name).is_symlink() for name in ('ep1', 'ep2')),
             'Missing FunctionFS data endpoints')
    _require(_mount_id() == mount_id and _base(_guard()) == (config, targets), 'Base gadget changed')
    link.symlink_to(function)
    self._remember(link, link.unlink)
    _guard()
    _require(link.resolve(strict=True) == function, 'AI link changed')


def prepare_before_bind(*, disconnected_bench, exclusive_owner):
  """Call only from the boot owner's locked, unbound stage, after NCM and ADB."""
  _require(disconnected_bench is True and exclusive_owner is True and os.geteuid() == 0, 'Detached owner required')
  config, targets = _base(_guard())
  prepared = PreparedBulk()
  try:
    prepared._publish(config, targets)
  except BaseException:
    prepared.release_after_unbind()
    raise
  return prepared
