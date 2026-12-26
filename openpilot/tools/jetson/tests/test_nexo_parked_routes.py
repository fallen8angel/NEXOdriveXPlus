"""Read-only discovery, including an unregistered FE pair. No device or bus access."""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson import protected_install
from openpilot.tools.nexo_usb import parked_cpu as c


APPLY = 'carrot-jetlink-update-apply.service'
NCM = 'nexo-jetson-ncm.service'
HUD = 'carrot-jetlink-hud.service'
SERVER = 'carrot-jetlink.service'
UPDATER = """[Unit]
Description=Validate and activate staged Jetson release before inference
After=local-fs.target carrot-image-setup.service
Before=carrot-jetlink.service carrot-jetlink-hud.service
[Service]
Type=oneshot
ExecStart=/opt/carrot-jetlink/venv/bin/python /opt/carrot-jetlink/updater/update_host.py activate
TimeoutStartSec=1000
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
"""


def bus(monkeypatch, units):
  def show(argv, **kwargs):
    assert argv[:6] == ['/usr/bin/busctl', '--system', '--auto-start=no', '--json=short', 'get-property', 'org.freedesktop.systemd1']
    name = argv[6].split('/')[-1].replace('_2d', '-').replace('_2e', '.')
    if name not in units:
      raise subprocess.TimeoutExpired('show', 2)
    def record(key):
      value = units[name][key]
      kind = 'u' if key == 'MainPID' else {list: 'as', str: 's', int: 't'}[type(value)]
      return json.dumps(dict(data=value, type=kind))
    return '\n'.join(map(record, argv[8:]))
  monkeypatch.setattr(subprocess, 'check_output', show)


def service(name, t, base='etc'):
  return dict(FragmentPath=f'/{base}/systemd/system/'+name, DropInPaths=[], ActiveState='active', MainPID=7,
              ActiveEnterTimestampMonotonic=t, ExecMainStartTimestampMonotonic=t, Wants=[], After=[], User='',
              Result='success', ExecMainExitTimestampMonotonic=0)


@pytest.mark.parametrize('fault', [None, 'missing', 'changed', 'alias', 'dropin', 'transaction', 'late', 'early_ncm',
                                   'stale', 'failure', 'dependency', 'overlay', 'unknown', 'timeout', 'wrong_root', 'storage', 'late_data'])
def test_host_startup_is_distinct_from_socket_registration(monkeypatch, tmp_path, fault):
  app = tmp_path/'opt/carrot-jetlink'
  units = {name: service(name, t) for name, t in ((APPLY, 11), (HUD, 22), (SERVER, 23), ('sockets.target', 10))}
  units[APPLY]['ExecMainExitTimestampMonotonic'] = 20
  units[NCM] = service(NCM, 13, 'run')
  for u in (HUD, SERVER):
    units[u]['After'] = [APPLY, 'private-string']
  env = dict(storage_marker=True, l4t='36.4.7', mounts={'/opt/carrot-jetlink':dict(fs='ext4', mode='rw', own_mount=True)})
  target = app/'updater'
  target.mkdir(parents=True)
  config = app/'updates'
  config.mkdir()
  (config/'nexo-ncm.json').write_text('private-string')
  file = tmp_path/units[APPLY]['FragmentPath'][1:]
  file.parent.mkdir(parents=True)
  file.write_text(UPDATER)
  protection = 'carrot-protected-storage.service'
  units[protection] = service(protection, 6)
  units[protection]['ExecMainExitTimestampMonotonic'] = 12 if fault == 'late_data' else 8
  dropin = file.parent/(APPLY+'.d')/'storage.conf'
  dropin.parent.mkdir()
  dropin.write_text('[Unit]\nRequires=carrot-protected-storage.service\nAfter=carrot-protected-storage.service\n'
                  + '[Service]\nEnvironment=PYTHONDONTWRITEBYTECODE=1\n')
  units[APPLY].update(DropInPaths=['/'+str(dropin.relative_to(tmp_path))], After=[protection])
  if fault == 'storage':
    dropin.write_text('[Unit]\n')
  base = Path(protected_install.__file__)
  (target/'nexo_protected.py').write_bytes(base.read_bytes())
  (target/'nexo_ncm.py').write_bytes(base.with_name('protected_ncm.py').read_bytes())
  wrapper = target/'update_host.py'
  wrapper.write_text(protected_install.WRAPPER)
  if fault == 'missing':
    wrapper.unlink()
  elif fault == 'changed':
    wrapper.write_text('private-string')
  elif fault == 'alias':
    wrapper.rename(app/'other')
    wrapper.symlink_to(app/'other')
  elif fault == 'dropin':
    units[APPLY]['DropInPaths'] = ['private-string']
  elif fault == 'transaction':
    (config/'nexo-install-transaction.json').symlink_to('missing')
  elif fault == 'late':
    units[HUD]['ExecMainStartTimestampMonotonic'] = 18
  elif fault == 'early_ncm':
    units[NCM]['ExecMainStartTimestampMonotonic'] = 10
  elif fault == 'stale':
    units[APPLY]['ExecMainExitTimestampMonotonic'] = 0
  elif fault == 'failure':
    units[APPLY]['Result'] = 'exit-code'
  elif fault == 'dependency':
    units[SERVER]['After'] = []
  elif fault == 'overlay':
    env['mounts']['/opt/carrot-jetlink']['fs'] = 'overlay'
  elif fault == 'unknown':
    file.write_text(UPDATER.replace('activate', 'automatic'))
  elif fault == 'timeout':
    del units[APPLY]
  elif fault == 'wrong_root':
    env['storage_marker'] = False
  bus(monkeypatch, units)
  source = c.boot_host_source(inventory=True, routes=True)
  compile(source, 'remote', 'exec')
  assert 'boot_echo_host' not in source and 'boot_order(' not in source
  scope = dict(Path=Path, json=json, os=os, hashlib=c.hashlib)
  exec(source[source.index('def loaded_unit('):source.index('row.update(routes=')], scope)
  row = scope['startup_routes']('jetson', env, tmp_path)
  assert row['data_restore_observed'] == (fault is None)
  assert row['sockets_already_active'] == (fault != 'timeout')
  assert not row['sockets_after_apply'] and 'private-string' not in json.dumps(row)


@pytest.mark.parametrize('flags,expected', [(os.ST_RDONLY, 'read_only'), (0, 'rw_unproven'), (os.ST_NOEXEC, 'noexec')])
def test_async_launcher_does_not_establish_prebind(tmp_path, monkeypatch, flags, expected):
  units = {name: service(name, t, 'usr/lib') for name, t in
           (('comma.service', 7), ('adb-param-watcher.service', 11), ('adbd.service', 12))}
  units['comma.service']['User'] = 'comma'
  bus(monkeypatch, units)
  directory = tmp_path/'usr/lib/systemd/system-generators'
  directory.mkdir(parents=True)
  original = Path.lstat
  monkeypatch.setattr(Path, 'lstat', lambda p: NS(st_mode=0o40755, st_uid=0) if p == directory else original(p))
  monkeypatch.setattr(os, 'statvfs', lambda p: NS(f_flag=flags))
  row = c.startup_routes('comma', dict(mounts={}), tmp_path)
  assert row['generator_dirs']['usr/lib'] == expected and row['generator_dirs']['etc'] == 'absent'
  assert row['launch_us'] < row['watcher_us'] < row['adbd_us']
  assert not row['watcher_after_launch'] and not row['adbd_after_launch']
  assert not row['stock_async'] and row['launcher'] == 'missing'


@pytest.mark.parametrize('fault,expected', [('symlink', 'not_regular'), ('group', 'group_writable'), ('world', 'other_writable'),
                                             ('empty', 'empty'), ('oversize', 'oversize'), ('different', 'different')])
def test_comma_metadata_reason_precedes_digest(tmp_path, monkeypatch, fault, expected):
  bus(monkeypatch, {})
  for name in ('usr/lib/systemd/system/comma.service', 'usr/comma/comma.sh'):
    p = tmp_path/name
    p.parent.mkdir(parents=True, exist_ok=True)
    if fault == 'symlink':
      p.symlink_to('private-string')
    else:
      p.write_bytes({'empty': b'', 'oversize': bytes(131073)}.get(fault, b'private-string'))
      p.chmod({'group': 0o664, 'world': 0o646}.get(fault, 0o644))
  row = c.startup_routes('comma', {'mounts': {}}, tmp_path)
  assert row['service'] == row['launcher'] == expected
  assert not row['stock_async'] and 'private-string' not in json.dumps(row)


@pytest.mark.parametrize('fault', ['park', 'program'])
def test_boot_command_preparation_remains_guarded(monkeypatch, fault):
  import threading
  running = threading.Event()
  release = threading.Event()
  observer = threading.get_ident()
  report = dict(routes_requested=True)
  def prepare(**kwargs):
    assert kwargs == dict(inventory=True, routes=True, order=False)
    assert threading.get_ident() != observer
    running.set()
    assert release.wait(2)
    raise ValueError('program')
  def check():
    assert threading.get_ident() == observer
    if running.is_set():
      release.set()
      if fault == 'park':
        raise ValueError('park')
  monkeypatch.setattr(c, 'boot_host_source', prepare)
  monkeypatch.setattr(c.probe, 'require_usb_route', lambda *args: pytest.fail('premature route'))
  monkeypatch.setattr(c.probe, 'child', lambda *args: pytest.fail('premature SSH'))
  with c.local_reads() as pool, pytest.raises(ValueError, match='^'+fault+'$'):
    c.read_boot_peer(report, {}, [], check, pool, inventory=True)
  assert report['stopped_at'] == 'boot_peer_program' and not report.get('ssh_started')
