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
