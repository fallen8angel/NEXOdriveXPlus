"""Temporary configfs stand-ins only. No mount, sudo or UDC command may execute."""
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson.transport.ffs import build_descriptors, build_strings
from openpilot.tools.nexo_usb import bulk_prebind as hook
from openpilot.tools.nexo_usb import level5


@pytest.fixture
def gadget(tmp_path, monkeypatch):
  root, controllers, mount = (tmp_path / p for p in ('gadgets', 'udc', 'ffs-nexo-ai'))
  g1 = root / 'g1'
  config = g1 / 'configs' / 'b.1'
  function = g1 / 'functions' / 'ffs.nexo-ai'
  config.mkdir(parents=True)
  controller = controllers / 'a600000.dwc3'
  controller.mkdir(parents=True)
  for name, value in (('state', 'configured'), ('current_speed', 'super-speed')):
    (controller / name).write_text(value)
  for name in ('ncm.usb0', 'ffs.adb'):
    target = g1 / 'functions' / name
    target.mkdir(parents=True)
    (config / name).symlink_to(target)
  (config / 'ncm.usb0' / 'ifname').write_text('usb0')
  (g1 / 'idVendor').write_text('0x1209')
  (g1 / 'idProduct').write_text('0x0001')
  (g1 / 'UDC').write_text('')
  mounts = tmp_path / 'mountinfo'
  monkeypatch.setattr(hook, '_ROOT', root)
  monkeypatch.setattr(hook, '_CONTROLLERS', controllers)
  monkeypatch.setattr(hook, '_MOUNT', mount)
  monkeypatch.setattr(hook, '_ENABLED', tmp_path / 'enabled')
  monkeypatch.setattr(hook.lte_share, 'offroad', lambda: True)
  monkeypatch.setattr(hook.os, 'geteuid', lambda: 0)
  monkeypatch.setattr(hook.pwd, 'getpwnam', lambda user: SimpleNamespace(pw_uid=1000, pw_gid=1001))
  state = SimpleNamespace(g1=g1, bind=g1 / 'UDC', config=config, controllers=controllers, mount=mount, function=function,
                          link=config / 'ffs.nexo-ai', mounts=mounts, calls=[], stage=None, mount_id=35)
  def fake(*args):
    assert not state.bind.read_text()
    state.calls.append(args[0])
    if args[0] == '/bin/mount':
      assert args[1:5] == ('-i', '-t', 'functionfs', '-o') and args[6:] == ('nexo-ai', str(mount))
      assert args[5] == 'nosuid,nodev,noexec,uid=1000,gid=1001,rmode=0500,fmode=0600'
      if state.stage == 'mount':
        raise OSError('denied')
      for name in ('ep0', 'ep1', 'ep2'):
        if name != state.stage:
          (mount / name).touch()
      mounts.write_text(f'35 17 0:26 / {mount} rw - functionfs nexo-ai rw\n')
    else:
      assert args == ('/bin/umount', '-i', str(mount))
      for child in mount.iterdir():
        child.unlink()
      mounts.write_text('')
  monkeypatch.setattr(hook, '_command', fake)
  monkeypatch.setattr(hook, '_mount_id', lambda: state.mount_id)
  return state


def prepare():
  return hook.prepare_before_bind(disconnected_bench=True, exclusive_owner=True)


def test_prebind_rejects_duplicate_adb_before_publication(gadget):
  g = gadget
  (g.config / 'second-adb').symlink_to(g.g1 / 'functions' / 'ffs.adb')
  with pytest.raises(RuntimeError):
    prepare()
  assert g.calls == [] and not g.function.exists() and not g.link.is_symlink()


def test_owner_prepares_before_bind_and_only_releases_offline(gadget):
  g = gadget
  owner = prepare()
  assert g.bind.read_text() == '' and g.link.resolve() == g.function
  assert (g.mount / 'ep0').read_bytes() == build_descriptors()+build_strings('NEXO FE AI bench')
  assert not hook.os.get_inheritable(owner.ep0)
  g.bind.write_text('a600000.dwc3')
  assert level5.bulk_gadget(g.g1, g.mount, g.mounts, g.controllers) == (0x1209, 1)
  with pytest.raises(RuntimeError, match='bound'):
    owner.release_after_unbind()
  assert owner.ep0 is not None and g.link.is_symlink() and g.calls == ['/bin/mount']
  g.bind.write_text('')
  owner.release_after_unbind()
  owner.release_after_unbind()
  assert owner.ep0 is None and g.calls == ['/bin/mount', '/bin/umount']
  assert not g.mount.exists() and not g.function.exists() and not g.link.is_symlink()
  assert sorted(p.name for p in g.config.iterdir()) == ['ffs.adb', 'ncm.usb0']


@pytest.mark.parametrize('mode', ['live', 'onroad', 'ai', 'controller', 'ncm', 'adb', 'mount', 'function', 'other', 'root'])
def test_prebind_rejects_unowned_or_live_setup(gadget, mode, monkeypatch):
  g = gadget
  if mode == 'live':
    g.bind.write_text('a600000.dwc3')
  elif mode == 'onroad':
    monkeypatch.setattr(hook.lte_share, 'offroad', lambda: False)
  elif mode == 'ai':
    hook._ENABLED.symlink_to(g.g1 / 'missing')
  elif mode == 'controller':
    (g.controllers / 'other').mkdir()
  elif mode == 'ncm':
    (g.config / 'ncm.usb0' / 'ifname').write_text('usb1')
  elif mode == 'adb':
    (g.config / 'ffs.adb').unlink()
  elif mode == 'mount':
    g.mount.symlink_to(g.g1)
  elif mode == 'function':
    g.function.mkdir()
  elif mode == 'other':
    (hook._ROOT / 'other').mkdir()
  else:
    monkeypatch.setattr(hook.os, 'geteuid', lambda: 1000)
  before = list(g.config.iterdir()), g.bind.read_bytes()
  with pytest.raises(RuntimeError):
    prepare()
  assert (list(g.config.iterdir()), g.bind.read_bytes()) == before and not g.calls
  assert g.mount.is_symlink() == (mode == 'mount') and g.function.exists() == (mode == 'function')


@pytest.mark.parametrize('stage', ['mount', 'ep0', 'ep1', 'ep2', 'descriptor', 'strings', 'guard'])
def test_prebind_rollback(gadget, stage, monkeypatch):
  g = gadget
  g.stage = stage
  count = 0
  def write(fd, packet):
    nonlocal count
    count += 1
    if count == 1 and stage == 'guard':
      monkeypatch.setattr(hook.lte_share, 'offroad', lambda: False)
    return len(packet)-int((count, stage) in ((1, 'descriptor'), (2, 'strings')))
  monkeypatch.setattr(hook.os, 'write', write)
  with pytest.raises((OSError, RuntimeError)):
    prepare()
  assert not g.function.exists() and not g.mount.exists() and not g.link.is_symlink()
  assert not g.bind.read_text() and all((g.config / f).is_symlink() for f in ('ffs.adb', 'ncm.usb0'))


@pytest.mark.parametrize('owner,detached', [(False, True), (True, False), (1, True), (True, 1)])
def test_prebind_requires_explicit_owner_and_isolation(gadget, owner, detached):
  with pytest.raises(RuntimeError, match='Detached'):
    hook.prepare_before_bind(disconnected_bench=detached, exclusive_owner=owner)
  assert not gadget.calls


def test_prebind_does_not_unmount_replacement(gadget):
  owner = prepare()
  gadget.mount_id += 1
  with pytest.raises(RuntimeError, match='Changed FunctionFS'):
    owner.release_after_unbind()
  assert gadget.calls == ['/bin/mount']
  gadget.mount_id -= 1
  owner.release_after_unbind()


@pytest.mark.parametrize('value', ['ok', 'other', 'missing', 'duplicate'])
def test_verify_exact_mount_id(tmp_path, monkeypatch, value):
  original = hook.Path.read_text
  record = f'27 1 0:4 / {tmp_path} rw - functionfs nexo-ai rw\n'
  def read(path):
    if str(path) == '/proc/self/mountinfo':
      return {'ok': record, 'other': record.replace('nexo-ai', 'adb'), 'missing': '', 'duplicate': record*2}[value]
    return original(path)
  monkeypatch.setattr(hook.Path, 'read_text', read)
  monkeypatch.setattr(hook, '_MOUNT', tmp_path)
  if value == 'ok':
    assert hook._mount_id() == 27
  else:
    with pytest.raises(RuntimeError):
      hook._mount_id()


@pytest.fixture
def agnos(gadget, monkeypatch):
  g = gadget
  g.config = g.config.rename(g.config.with_name('c.1'))
  g.link = g.config / 'ffs.nexo-ai'
  ncm = g.g1 / 'functions' / 'ncm.usb0'
  (g.config / ncm.name).unlink()
  ncm = ncm.rename(ncm.with_name('ncm.0'))
  (g.config / ncm.name).symlink_to(ncm)
  for name, value in (('idVendor', '0x04d8'), ('idProduct', '0x1234')):
    (g.g1 / name).write_text(value)
  monkeypatch.setattr(hook, '_ALIAS', g.g1)
  g.profile = dict(setup='18.4', version='18.4', bind_sequence='set_adb_after_adbd')
  monkeypatch.setattr(level5, 'agnos_profile', lambda: g.profile)
  probe = level5.bulk_gadget
  monkeypatch.setattr(level5, 'bulk_gadget', lambda: probe(g.g1, g.mount, g.mounts, g.controllers))
  return g


@pytest.mark.parametrize('version', ['18.4', '20.8'])
@pytest.mark.parametrize('fault', ['none', 'wrong_interface', 'not_ready', 'wrong_mount', 'replace_ncm', 'invalid'])
def test_agnos_retains_control_endpoint(agnos, version, fault, monkeypatch):
  g = agnos
  if version == '20.8':
    g.profile.update(setup=version, version=version, bind_sequence='adbd_restart')
  owner = hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)
  assert g.link.is_symlink() and g.calls == ['/bin/mount'] and not g.bind.read_text()
  g.bind.write_text('a600000.dwc3')
  calls = []
  def ioctl(fd, command, interface):
    calls.append((fd, command, interface))
    return 1 if fault == 'wrong_interface' else 0
  monkeypatch.setattr(hook.fcntl, 'ioctl', ioctl)
  if fault == 'wrong_mount':
    g.mount_id += 1
  if fault == 'not_ready':
    (g.controllers / 'a600000.dwc3' / 'state').write_text('suspended')
  if fault == 'replace_ncm':
    old = g.config / 'ncm.0'
    old.rename(g.config.parent / 'prior')
    old.symlink_to(g.g1 / 'functions' / 'ncm.0')
  if fault == 'none':
    assert owner.confirm_agnos(3) == dict(profile=version, interface=3, mapped=True)
  else:
    with pytest.raises((RuntimeError, ValueError)):
      owner.confirm_agnos(True if fault == 'invalid' else 3)
  assert calls == ([(owner.ep0, 0x6780, 3)] if fault in ('none', 'wrong_interface') else [])
  with pytest.raises(RuntimeError, match='bound'):
    owner.release_after_unbind()
  assert owner.ep0 is not None and g.bind.read_text() == 'a600000.dwc3'
  if fault == 'wrong_mount':
    g.mount_id -= 1
  g.bind.write_text('')
  owner.release_after_unbind()
  assert g.calls == ['/bin/mount', '/bin/umount']
  assert (g.config / 'ncm.0').is_symlink() and (g.config / 'ffs.adb').is_symlink()
  with pytest.raises(RuntimeError, match='prepared'):
    owner.confirm_agnos(3)


@pytest.mark.parametrize('fault', ['onroad', 'enabled', 'suspend', 'ncm', 'adb', 'mount'])
def test_reverse_map_cannot_attest_a_changed_owner(agnos, monkeypatch, fault):
  g = agnos
  owner = hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)
  g.bind.write_text('a600000.dwc3')
  state = g.controllers / 'a600000.dwc3' / 'state'
  old_state = state.read_text()
  old_mount = g.mount_id

  def change(*_):
    if fault == 'onroad':
      monkeypatch.setattr(hook.lte_share, 'offroad', lambda: False)
    elif fault == 'enabled':
      hook._ENABLED.touch()
    elif fault == 'suspend':
      state.write_text('suspended')
    elif fault == 'mount':
      g.mount_id += 1
    else:
      name = 'ncm.0' if fault == 'ncm' else 'ffs.adb'
      (g.config / name).rename(g.config.parent / 'prior')
      (g.config / name).symlink_to(g.g1 / 'functions' / name)
    return 0

  monkeypatch.setattr(hook.fcntl, 'ioctl', change)
  try:
    with pytest.raises((RuntimeError, ValueError)):
      owner.confirm_agnos(3)
    assert g.calls == ['/bin/mount'] and owner.ep0 is not None and g.link.is_symlink()
    assert g.bind.read_text() == 'a600000.dwc3'
  finally:
    g.mount_id = old_mount
    state.write_text(old_state)
    g.bind.write_text('')
    owner.release_after_unbind()


@pytest.mark.parametrize('change', ['link', 'function', 'ep0', 'ep1', 'ep2', 'descriptor', 'enabled'])
def test_agnos_mapping_is_bound_to_prepared_ai_resources(agnos, change, monkeypatch):
  g = agnos
  owner = hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)
  g.bind.write_text('a600000.dwc3')
  calls = []
  monkeypatch.setattr(hook.fcntl, 'ioctl', lambda *args: calls.append(args) or 0)
  if change == 'descriptor':
    saved = owner.ep0
    owner.ep0 = hook.os.open(g.mount / 'ep1', hook.os.O_RDONLY)
  elif change == 'enabled':
    hook._ENABLED.touch()
  else:
    path = {'link': g.link, 'function': g.function}.get(change, g.mount / change)
    original = path.rename(g.g1.parent / 'prior')
    if change == 'link':
      path.symlink_to(g.function)
    elif change == 'function':
      path.mkdir()
    else:
      path.touch()
  try:
    with pytest.raises(RuntimeError):
      owner.confirm_agnos(3)
    assert not calls and g.calls == ['/bin/mount'] and g.bind.read_text() == 'a600000.dwc3'
    assert all((g.config / name).is_symlink() for name in ('ncm.0', 'ffs.adb', 'ffs.nexo-ai'))
  finally:
    if change == 'descriptor':
      hook.os.close(owner.ep0)
      owner.ep0 = saved
    elif change == 'enabled':
      hook._ENABLED.unlink()
    else:
      if change == 'function':
        path.rmdir()
      else:
        path.unlink()
      original.rename(path)
    g.bind.write_text('')
    owner.release_after_unbind()


@pytest.mark.parametrize('fault', ['version', 'layout', 'alias', 'identity', 'unknown', 'live'])
def test_agnos_unknown_owner_does_not_touch_gadget(agnos, fault, monkeypatch):
  g = agnos
  if fault == 'version':
    g.profile.update(version='unknown')
  if fault == 'unknown':
    g.profile.update(bind_sequence='unknown')
  if fault == 'layout':
    (g.config / 'ffs.adb').rename(g.config / 'adb')
  if fault == 'alias':
    monkeypatch.setattr(hook, '_ALIAS', g.config)
  if fault == 'identity':
    (g.g1 / 'idProduct').write_text('0x0001')
  if fault == 'live':
    g.bind.write_text('a600000.dwc3')
  with pytest.raises(RuntimeError):
    hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)
  assert g.calls == [] and not g.function.exists() and not g.link.is_symlink()


@pytest.mark.parametrize('fault', ['normal', 'setup', 'wrong_version', 'not_requested', 'live', 'opt_out',
                                   'signal_before_ready', 'notify', 'suspend', 'proof_denied', 'changed_during_mapping'])
def test_stock_manager_owns_the_only_bind(agnos, tmp_path, monkeypatch, fault):
  """A local sequencer stands in for systemd and set_adb.sh. No real mounts or controller."""
  from openpilot.tools.nexo_usb import agnos_owner as daemon
  import json
  import os
  from pathlib import Path

  g = agnos
  run = tmp_path / 'control'
  run.mkdir(mode=0o755)
  adb, marker = run / 'AdbEnabled', run / 'detached'
  adb.write_text('0' if fault == 'not_requested' else '1')
  marker.write_text('no' if fault == 'opt_out' else 'NEXO FE detached bench\n')
  g.profile.update(daemon.PROFILE)
  if fault == 'wrong_version':
    g.profile.update(version='20.8')
  if fault == 'live':
    g.bind.write_text('a600000.dwc3')
  if fault == 'setup':
    g.stage = 'mount'
  monkeypatch.setattr(daemon, 'RUN', run)
  monkeypatch.setattr(daemon, 'MARKER', marker)
  monkeypatch.setattr(daemon, 'ADB', adb)
  monkeypatch.setattr(daemon, 'agnos_profile', lambda: g.profile)
  monkeypatch.setattr(os, 'getppid', lambda: 1)
  monkeypatch.setenv('NOTIFY_SOCKET', '/run/systemd/notify')
  original = Path.lstat
  def trusted(path):
    st = original(path)
    if path in (run, marker, run / 'mapped.json'):
      return SimpleNamespace(st_uid=0, st_mode=st.st_mode & ~0o022, st_size=st.st_size,
                             st_dev=st.st_dev, st_ino=st.st_ino, st_ctime_ns=st.st_ctime_ns)
    return st
  monkeypatch.setattr(Path, 'lstat', trusted)
  handlers = {}
  monkeypatch.setattr(daemon.signal, 'signal', lambda sig, fn: handlers.update({sig: fn}))
  def ioctl(fd, op, number):
    assert op == 0x6780 and number == 3 and os.fstat(fd).st_ino == (g.mount / 'ep0').stat().st_ino
    if fault == 'proof_denied':
      raise OSError('unmapped')
    if fault == 'changed_during_mapping' and len(events) == 2:
      (g.mount / 'ep1').rename(tmp_path / 'held')
      (g.mount / 'ep1').touch()
    return 0
  monkeypatch.setattr(hook.fcntl, 'ioctl', ioctl)
  events = []
  init = daemon.prepare
  def prepare_owner():
    obj = init()
    if fault == 'signal_before_ready':
      handlers[daemon.signal.SIGTERM]()
    return obj
  monkeypatch.setattr(daemon, 'prepare', prepare_owner)
  def stock_start(address):
    assert address == '/run/systemd/notify' and not g.bind.read_text()
    assert g.link.is_symlink() and g.calls == ['/bin/mount']
    assert (g.mount / 'ep0').read_bytes() == build_descriptors()+build_strings('NEXO FE AI bench')
    assert not (run / 'mapped.json').exists()
    if fault == 'notify':
      raise OSError('notify rejected')
    events.append('stock_bind')
    g.bind.write_text('a600000.dwc3')
  monkeypatch.setattr(daemon, 'ready', stock_start)
  state = g.controllers / 'a600000.dwc3/state'
  proofs = []
  def step(seconds):
    assert seconds == .25 and g.link.is_symlink() and g.bind.read_text() == 'a600000.dwc3'
    assert (g.config / 'ncm.0').is_symlink() and (g.config / 'ffs.adb').is_symlink()
    path = run / 'mapped.json'
    if fault == 'proof_denied' or state.read_text() == 'suspended' or (tmp_path / 'held').exists():
      assert not path.exists()
    else:
      info = json.loads(path.read_text())
      assert level5.agnos_owner_proof(3, run, g.mount, g.mounts) == info
      proofs.append(info)
    if len(events) == 1:
      events.append('hold')
      handlers[daemon.signal.SIGTERM]()
      if fault == 'suspend':
        state.write_text('suspended')
    elif fault in ('suspend', 'changed_during_mapping') and len(events) == 2:
      if fault == 'suspend':
        state.write_text('configured')
      else:
        (tmp_path / 'held').replace(g.mount / 'ep1')
      events.append('resume')
    else:
      events.append('stock_unbind')
      g.bind.write_text('')
  monkeypatch.setattr(daemon.time, 'sleep', step)
  if fault in ('normal', 'suspend', 'proof_denied', 'changed_during_mapping'):
    daemon.main()
    resumed = fault in ('suspend', 'changed_during_mapping')
    assert events == ['stock_bind', 'hold'] + (['resume'] if resumed else []) + ['stock_unbind']
    if fault == 'proof_denied':
      assert not proofs
    else:
      assert len(proofs) == 2 and (proofs[0] != proofs[1]) is resumed
  else:
    with pytest.raises((RuntimeError, OSError)):
      daemon.main()
    assert not events
  assert not g.link.is_symlink() and not (run / 'mapped.json').exists()
  assert g.bind.read_text() == ('a600000.dwc3' if fault == 'live' else '')
  assert (g.config / 'ncm.0').is_symlink() and (g.config / 'ffs.adb').is_symlink()
