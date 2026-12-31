"""Optional hook for the exclusive g1 owner on a detached NEXO FE bench.

No CLI, service installation, binding, reconfiguration of a live device or
automatic finalizer. The owner must serialize this with its normal bind, keep
the returned ep0 open for the gadget lifetime and release only after unbind.
"""
import fcntl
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
_ALIAS = Path('/config/usb_gadget/g1')
_AGNOS_IDS = (0x04D8, 0x1234)


def _require(ok, message):
  if not ok:
    raise RuntimeError(message)


def _detached():
  gadgets = list(_ROOT.iterdir())
  _require(gadgets == [_ROOT / 'g1'] and not gadgets[0].is_symlink(), 'Unexpected gadget owner')
  _require([p.name for p in _CONTROLLERS.iterdir()] == ['a600000.dwc3'], 'Unexpected UDC')
  _require(not (gadgets[0] / 'UDC').read_text().strip(), 'Refusing a bound gadget')
  return gadgets[0]


def _check_isolation():
  _require(lte_share.offroad(), 'Offroad required')
  try:
    _ENABLED.lstat()
  except FileNotFoundError:
    return
  raise RuntimeError('Jetlink enabled')


def _guard():
  g1 = _detached()
  _check_isolation()
  return g1


def _base(g1, *, published=False, agnos=False):
  configs = list((g1 / 'configs').iterdir())
  _require(len(configs) == 1 and not configs[0].is_symlink(), 'Unexpected configuration')
  functions = g1 / 'functions'
  targets = {p.name: p.resolve(strict=True) for p in configs[0].iterdir() if p.is_symlink()}
  ncm = [p for p in targets.values() if p.parent == functions and p.name.startswith('ncm.')]
  _require(len(ncm) == 1, 'Missing base NCM')
  ifname = ncm[0] / 'ifname'
  _require(ifname.is_file() and not ifname.is_symlink(), 'Missing NCM ifname attribute')
  # AGNOS 18.4 returns ENODEV from ifname_show until ncm_bind. Check
  # the stock links here and require the concrete name in the bound phase.
  if not agnos:
    _require(ifname.read_text().strip() in ('usb0', 'usb%d'), 'Unexpected NCM name')
  _require(list(targets.values()).count(functions / 'ffs.adb') == 1, 'Missing or ambiguous base ADB')
  if published:
    _require(targets.pop(_FUNCTION, None) == functions / _FUNCTION, 'Missing owned AI interface')
  _require(not any(p.name.startswith('ffs.') and p.name != 'ffs.adb' for p in targets.values()), 'Another FFS owner')
  if agnos:
    _require(configs[0].name == 'c.1' and targets == {n: functions / n for n in ('ncm.0', 'ffs.adb')}, 'Unexpected AGNOS layout')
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
    self._agnos = None

  def _remember(self, path, operation):
    self._owned.append((path, _identity(path), operation))

  def release_after_unbind(self):
    while self._owned:
      path, identity, operation = self._owned[-1]
      _detached()
      _require(identity == _identity(path), 'Changed resource owner')
      operation()
      self._owned.pop()

  def _ai_identities(self):
    # A successful reverse mapping belongs to the held descriptor. It cannot
    # attest a replacement endpoint or link published under the same name.
    g1 = _ROOT / 'g1'
    paths = (_MOUNT / 'ep0', _MOUNT / 'ep1', _MOUNT / 'ep2', g1 / 'functions' / _FUNCTION, g1 / 'configs/c.1' / _FUNCTION)
    identities = tuple(_identity(path) for path in paths)
    held = os.fstat(self.ep0)
    _require((held.st_dev, held.st_ino) == identities[0], 'Changed AI control endpoint')
    return identities

  def _verify_bound_owner(self):
    from openpilot.tools.nexo_usb.level5 import bulk_gadget
    _check_isolation()
    _, identities, mount, ai = self._agnos
    g1 = _ROOT / 'g1'
    _require(_mount_id() == mount and _agnos_base(g1, published=True, bound=True) == identities, 'Changed AGNOS owner')
    _require(bulk_gadget() == _AGNOS_IDS, 'Changed AGNOS USB identity')
    _require(self._ai_identities() == ai, 'Changed AI interface')

  def confirm_agnos(self, interface):
    """Correlate the host proof with the enabled interface on this exact ep0. No USB writes."""
    _require(self._agnos is not None and self.ep0 is not None, 'No prepared AGNOS interface')
    _require(type(interface) is int and 0 <= interface <= 255, 'Invalid interface')
    self._verify_bound_owner()
    # linux/usb/functionfs.h FUNCTIONFS_INTERFACE_REVMAP = _IO('g', 128).
    # The AI descriptor declares exactly one local interface, numbered zero.
    _require(fcntl.ioctl(self.ep0, 0x6780, interface) == 0, 'Wrong AI interface')
    # A blocking ioctl must not certify a session that changed while waiting.
    self._verify_bound_owner()
    return dict(profile=self._agnos[0], interface=interface, mapped=True)

  def _close(self):
    fd, self.ep0 = self.ep0, None
    os.close(fd)

  def _publish(self, config, targets, *, agnos):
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
    _require(_mount_id() == mount_id and _base(_guard(), agnos=agnos) == (config, targets), 'Base gadget changed')
    link.symlink_to(function)
    self._remember(link, link.unlink)
    _guard()
    _require(link.resolve(strict=True) == function, 'AI link changed')


def _agnos_base(g1, *, published, bound):
  _require(_ALIAS.samefile(g1), 'Different AGNOS gadget')
  ids = tuple(int((g1 / name).read_text(), 16) for name in ('idVendor', 'idProduct'))
  _require(ids == _AGNOS_IDS, 'Unexpected AGNOS VID/PID')
  config, targets = _base(g1, published=published, agnos=True)
  names = ('ncm.0', 'ffs.adb')
  controller = (g1 / 'UDC').read_text().strip()
  _require(controller == ('a600000.dwc3' if bound else ''), 'Unexpected AGNOS bind state')
  if bound:
    _require((targets['ncm.0'] / 'ifname').read_text().strip() == 'usb0', 'Expected usb0 after AGNOS bind')
  return tuple(_identity(p) for p in (g1, config, *(config / n for n in names), *(targets[n] for n in names)))


def prepare_agnos_before_bind(*, disconnected_bench, exclusive_owner):
  """Call from the resident bench owner between AGNOS setup and the first adbd start.

  An already active gadget cannot be upgraded in place. Leave the normal AGNOS
  bind to its owner. The owner must retain this object even if confirmation fails.
  """
  from openpilot.tools.nexo_usb.level5 import agnos_profile
  _require(disconnected_bench is True and exclusive_owner is True and os.geteuid() == 0, 'Detached owner required')
  identities = _agnos_base(_guard(), published=False, bound=False)
  profile = agnos_profile()
  _require(profile['bind_sequence'] in ('set_adb_after_adbd', 'adbd_restart') and profile['version'] == profile['setup'],
           'Unrecognized AGNOS boot sequence')
  owner = _prepare(agnos=True)
  try:
    _require(_agnos_base(_guard(), published=True, bound=False) == identities, 'Changed AGNOS base')
    owner._agnos = (profile['setup'], identities, _mount_id(), owner._ai_identities())
  except BaseException:
    owner.release_after_unbind()
    raise
  return owner


def prepare_before_bind(*, disconnected_bench, exclusive_owner):
  """Call only from the boot owner's locked, unbound stage, after NCM and ADB."""
  _require(disconnected_bench is True and exclusive_owner is True and os.geteuid() == 0, 'Detached owner required')
  return _prepare(agnos=False)


def _prepare(*, agnos):
  config, targets = _base(_guard(), agnos=agnos)
  prepared = PreparedBulk()
  try:
    prepared._publish(config, targets, agnos=agnos)
  except BaseException:
    prepared.release_after_unbind()
    raise
  return prepared
