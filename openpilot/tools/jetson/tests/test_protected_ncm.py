"""Real RAM/DATA files and network state machine; Linux mutations are doubles."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from openpilot.tools.jetson import protected_ncm as ncm
from openpilot.tools.jetson.protected_probe import validate_outputs

IFACE = 'enx36770f430ea2'
SHA = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'


@pytest.fixture
def linux(tmp_path, monkeypatch):
  net, ram = tmp_path / 'sys/net', tmp_path / 'run'
  net.mkdir(parents=True)
  ram.mkdir()
  monkeypatch.setattr(ncm, 'NET', net)
  monkeypatch.setattr(ncm, 'RUN', ram)
  state = {'names': {}, 'routes': [], 'commands': [], 'remove_on_unmanage': False}
  def add(name=IFACE, index=7, vendor='04d8', product='1234', driver='cdc_ncm'):
    path = net / name
    path.mkdir()
    (path / 'carrier').write_text('1')
    usb = tmp_path / f'usb/{name}'
    usb.mkdir(parents=True, exist_ok=True)
    (usb / 'idVendor').write_text(vendor)
    (usb / 'idProduct').write_text(product)
    state['names'][name] = {'index': index, 'usb': usb, 'driver': driver, 'managed': 'yes', 'up': True, 'addr': []}
  add()
  resolve = Path.resolve
  def path_resolve(path, *a, **kw):
    if path.name == 'driver' and path.parent.name == 'device':
      return Path('drivers') / state['names'][path.parent.parent.name]['driver']
    if path.name == 'device' and path.parent.name in state['names']:
      return state['names'][path.parent.name]['usb'] / '1-2:1.0'
    return resolve(path, *a, **kw)
  monkeypatch.setattr(Path, 'resolve', path_resolve)
  def index(name):
    if name not in state['names']:
      raise OSError('No such device')
    return state['names'][name]['index']
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', index)
  def command(*args, **kwargs):
    state['commands'].append(args)
    if args[:3] == ('ip', '-j', 'link'):
      name = args[-1]
      entry = state['names'][name]
      return json.dumps([{'ifname': name, 'ifindex': entry['index'], 'flags': ['UP'] if entry['up'] else []}])
    if args[:3] == ('nmcli', '-g', 'GENERAL.NM-MANAGED'):
      return state['names'][args[-1]]['managed']
    if args[:3] == ('nmcli', 'device', 'set'):
      entry = state['names'][args[3]]
      entry['managed'] = args[-1]
      if args[-1] == 'no' and state['remove_on_unmanage']:
        entry['addr'] = []
      return ''
    if args[:3] == ('ip', '-j', '-4'):
      if args[3] == 'addr':
        name = args[-1]
        entry = state['names'][name]
        if not entry['addr']:
          return '[]'
        return json.dumps([{'ifname': name, 'flags': ['UP'] if entry['up'] else [], 'addr_info': entry['addr']}])
      if args[3:5] == ('route', 'show'):
        return json.dumps(state['routes'])
      if args[3:5] == ('route', 'get'):
        return json.dumps(state['routes'] or [{'dev': 'wlan0', 'gateway': '192.168.45.1'}])
    if args[:3] == ('ip', 'link', 'set'):
      state['names'][args[4]]['up'] = args[-1] == 'up'
      return ''
    if args[:2] == ('ip', 'addr'):
      entry = state['names'][args[5]]
      entry['addr'] = [{'local': ncm.LOCAL, 'prefixlen': 24}] if args[2] == 'add' else []
      return ''
    if args[:3] == ('ip', 'route', 'add'):
      state['routes'] = [{'dev': args[5], 'prefsrc': args[7], 'protocol': '186'}]
      return ''
    if args[:3] == ('ip', 'route', 'del'):
      state['routes'] = []
      return ''
    raise AssertionError(args)
  monkeypatch.setattr(ncm, 'run', command)
  state['add'] = add
  return state


def test_nm_address_loss_repair_and_only_owned_state_is_rolled_back(linux):
  config = ncm.configuration(IFACE, SHA)
  original = linux['names'][IFACE]
  original['up'] = False
  status = ncm.network_once(config)
  assert status['state'] == 'ready' and status['interface'] == IFACE
  assert original['managed'] == 'no' and original['up'] and original['addr']
  original['addr'] = []  # Reproduce NM/reconnect loss, without restarting host/HUD.
  ncm.network_once(config)
  assert original['addr'] and len(linux['routes']) == 1
  ncm.restore_network()
  assert original['managed'] == 'yes' and not original['up'] and original['addr'] == []
  assert linux['routes'] == []
  assert not any('systemctl' in c or 'default' in c or 'wlan0' in c for c in linux['commands'])


def test_preexisting_manual_address_survives_nm_release_and_rollback(linux):
  entry = linux['names'][IFACE]
  entry['addr'] = [{'local': ncm.LOCAL, 'prefixlen': 24}]
  linux['remove_on_unmanage'] = True
  ncm.network_once(ncm.configuration(IFACE, SHA))
  assert entry['addr']
  ncm.restore_network()
  assert entry['managed'] == 'yes' and entry['addr']


def test_detach_renamed_reenumeration_and_ambiguous_devices(linux):
  config = ncm.configuration(IFACE, SHA)
  ncm.network_once(config)
  (ncm.NET / IFACE / 'carrier').unlink()
  (ncm.NET / IFACE).rmdir()
  del linux['names'][IFACE]
  linux['routes'] = []  # Kernel drops routes when ifindex disappears.
  with pytest.raises(ncm.NcmDeviceUnavailable, match='04d8:1234 cdc_ncm'):
    ncm.network_once(config)
  linux['add']('enxRecreated', 8)
  renamed = ncm.network_once(config)
  assert renamed['interface'] == 'enxRecreated'
  assert renamed['configured_interface'] == IFACE and renamed['interface_renamed'] is True
  linux['add']('enxAmbiguous', 9)
  with pytest.raises(ValueError, match='Expected one'):
    ncm.network_once(config)
  ncm.restore_network()
  assert linux['names']['enxRecreated']['managed'] == 'yes'


@pytest.mark.parametrize('kind', ['wifi', 'hud', 'wrong-comma', 'route', 'prefix', 'nm-unknown'])
def test_wrong_device_or_conflicting_configuration_is_never_mutated(linux, kind):
  entry = linux['names'][IFACE]
  if kind == 'wifi':
    entry['driver'] = 'wifi'
  elif kind in ('hud', 'wrong-comma'):
    (entry['usb'] / 'idVendor').write_text('1cbe' if kind == 'hud' else 'ffff')
  elif kind == 'route':
    linux['routes'] = [{'dev': 'wlan0', 'gateway': '192.168.45.1'}]
  elif kind == 'prefix':
    entry['addr'] = [{'local': ncm.LOCAL, 'prefixlen': 16}]
  else:
    entry['managed'] = 'unknown'
  with pytest.raises(ValueError):
    ncm.network_once(ncm.configuration(IFACE, SHA))
  assert not any(c[:2] in (('ip', 'link'), ('ip', 'addr')) or c[:3] == ('nmcli', 'device', 'set') for c in linux['commands'])


def test_setup_failure_retains_intent_for_restore(linux, monkeypatch):
  original = ncm.run
  def fail(*args):
    if args[:3] == ('ip', 'addr', 'add'):
      raise subprocess.CalledProcessError(2, args)
    return original(*args)
  monkeypatch.setattr(ncm, 'run', fail)
  with pytest.raises(subprocess.CalledProcessError):
    ncm.network_once(ncm.configuration(IFACE, SHA))
  assert (ncm.RUN / 'nexo-ncm-leases.json').exists()
  monkeypatch.setattr(ncm, 'run', original)
  ncm.restore_network()
  assert linux['names'][IFACE]['managed'] == 'yes'


def test_ram_units_replay_saved_config_without_touching_hud_or_root(linux, tmp_path, monkeypatch):
  root = tmp_path / 'DATA/runtime'
  path = ncm.config_path(root)
  path.parent.mkdir(parents=True)
  config = ncm.configuration(IFACE, SHA)
  path.write_text(json.dumps(config))
  calls = []
  monkeypatch.setattr(ncm, 'run', lambda *args, **kw: calls.append(args) or '')
  ncm.activate(root)
  server = ncm.RUN / 'systemd/system/carrot-jetlink.service.d/nexo-ncm.conf'
  text = server.read_text()
  assert '--transport tcp --host 192.168.100.250 --port 5599' in text
  assert 'AmbientCapabilities=CAP_NET_RAW' in text and SHA in text and IFACE in text
  assert 'carrot-jetlink-hud.service' not in ''.join(map(str, calls))
  assert not (tmp_path / 'etc').exists()
  assert calls == [('systemctl', 'daemon-reload'), ('systemctl', 'start', ncm.UNIT)]
  ncm.deactivate(root)
  assert not server.exists() and path.exists()  # Caller owns the DATA transaction.


def test_conflicting_override_refused_and_ready_lease_must_be_fresh(linux, tmp_path, monkeypatch):
  root = tmp_path / 'runtime'
  config = ncm.configuration(IFACE, SHA)
  path = ncm.config_path(root)
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(config))
  files = ncm.unit_files(root, config)
  first = next(iter(files))
  first.parent.mkdir(parents=True)
  first.write_text('# other owner\n')
  monkeypatch.setattr(ncm, 'run', lambda *a, **kw: '')
  with pytest.raises(ValueError, match='Unknown runtime'):
    ncm.activate(root)
  first.unlink()
  now = [100.]
  monkeypatch.setattr(ncm.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(ncm.time, 'sleep', lambda delay: now.__setitem__(0, now[0] + delay))
  (ncm.RUN / 'nexo-ncm-status.json').write_text(json.dumps({'state': 'ready', 'configuration': ncm.signature(config), 'updated': 0.}))
  with pytest.raises(RuntimeError, match='did not become ready'):
    ncm.activate(root, wait=True)


@pytest.mark.parametrize('output', [{}, {'outputs': np.zeros((2576,), np.float32)},
                                  {'outputs': np.zeros((1, 2576), np.float16)}, {'outputs': np.full((1, 2576), np.nan, np.float32)}])
def test_wrong_engine_outputs_rejected(output):
  with pytest.raises(ValueError, match='contract'):
    validate_outputs(output, {'outputs': [1, 2576]})


def test_exact_native_engine_output_contract():
  validate_outputs({'outputs': np.zeros((1, 2576), np.float32)}, {'outputs': [1, 2576]})


@pytest.mark.parametrize('suffix', ['', '%enx36770f430ea2', '%7'])
def test_listener_must_belong_to_expected_service(linux, monkeypatch, suffix):
  def command(*args):
    if args[0] == 'systemctl':
      return '123'
    return f'LISTEN 0 1 192.168.100.250{suffix}:5599 0.0.0.0:* users:(("python",pid=123,fd=1))'
  monkeypatch.setattr(ncm, 'run', command)
  ncm.check_listener()
  monkeypatch.setattr(ncm, 'run', lambda *args: '123' if args[0] == 'systemctl' else 'LISTEN 0 1 0.0.0.0:5599 *:* pid=456,')
  with pytest.raises(RuntimeError, match='does not own'):
    ncm.check_listener(timeout=0)


def test_late_device_and_repeated_boot_config_restore_without_host_restart(linux, tmp_path, monkeypatch):
  root = tmp_path / 'DATA/runtime'
  config = ncm.configuration(IFACE, SHA)
  path = ncm.config_path(root)
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(config))
  (ncm.NET / IFACE / 'carrier').unlink()
  (ncm.NET / IFACE).rmdir()
  del linux['names'][IFACE]
  states, turns = [], [0]
  original = ncm.write
  def observe(target, value, mode=0o644):
    if target.name == 'nexo-ncm-status.json':
      states.append(json.loads(value)['state'])
    original(target, value, mode)
  monkeypatch.setattr(ncm, 'write', observe)
  monkeypatch.setattr(ncm.signal, 'signal', lambda *a: None)
  def tick(delay):
    turns[0] += 1
    if turns[0] == 1:
      linux['add'](IFACE, 8)
    else:
      path.unlink()  # Explicit disable terminates the worker and restores NM.
  monkeypatch.setattr(ncm.time, 'sleep', tick)
  ncm.network_loop(root)
  assert states == ['waiting_interface', 'ready']
  assert linux['names'][IFACE]['managed'] == 'yes'
  assert not any('systemctl' in c for c in linux['commands'])


def test_no_configuration_is_default_off(linux, tmp_path):
  ncm.activate(tmp_path / 'no-installed-opt-in')
  assert linux['commands'] == [] and list(ncm.RUN.iterdir()) == []


def test_empty_ipv4_down_and_no_subnet_route_are_repaired(linux):
  entry = linux['names'][IFACE]
  entry['up'] = False
  assert ncm.ip_json('addr', 'show', 'dev', IFACE) == []
  config = ncm.configuration(IFACE, SHA)
  ncm.network_once(config)
  before = list(linux['commands'])
  ncm.network_once(config)
  assert entry['up'] and entry['addr'] == [{'local': ncm.LOCAL, 'prefixlen': 24}]
  assert ('ip', 'addr', 'add', ncm.LOCAL + '/24', 'dev', IFACE, 'noprefixroute') in before
  assert not any(c[:3] == ('ip', 'addr', 'add') for c in linux['commands'][len(before):])


def test_display_mode_is_explicit_and_boot_replayed(linux, tmp_path):
  plain = ncm.configuration(IFACE, SHA)
  display = ncm.configuration(IFACE, SHA, display_only=True)
  assert 'display_only' not in plain
  assert 'NEXO_JETLINK_DISPLAY_ONLY=0' in next(iter(ncm.unit_files(tmp_path, plain).values()))
  assert 'NEXO_JETLINK_DISPLAY_ONLY=1' in next(iter(ncm.unit_files(tmp_path, display).values()))
  with pytest.raises(ValueError):
    ncm.validate({**plain, 'display_only': 'true'})


def test_worker_records_observed_carrier_outage_and_reenumeration(linux, tmp_path, monkeypatch):
  root = tmp_path / 'runtime'
  path = ncm.config_path(root)
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(ncm.configuration(IFACE, SHA)))
  records = []
  original = ncm.write
  def observe(target, value, mode=0o644):
    if target.name == 'nexo-ncm-status.json':
      records.append(json.loads(value))
    original(target, value, mode)
  monkeypatch.setattr(ncm, 'write', observe)
  monkeypatch.setattr(ncm.signal, 'signal', lambda *a: None)
  clock = [100.]
  monkeypatch.setattr(ncm.time, 'monotonic', lambda: clock[0])
  def tick(delay):
    clock[0] += delay
    if len(records) == 1:
      (ncm.NET / IFACE / 'carrier').write_text('0')
    elif len(records) == 2:
      (ncm.NET / IFACE / 'carrier').write_text('1')
    elif len(records) == 3:
      (ncm.NET / IFACE / 'carrier').unlink()
      (ncm.NET / IFACE).rmdir()
      del linux['names'][IFACE]
      linux['routes'] = []
      linux['add'](IFACE, 8)
    else:
      path.unlink()
  monkeypatch.setattr(ncm.time, 'sleep', tick)
  ncm.network_loop(root)
  assert [row['state'] for row in records] == ['ready','waiting_usb','ready','ready']
  assert records[1]['carrier_loss_observations'] == 1
  assert records[1]['outage_duration_s'] == 0.
  assert records[2]['last_outage_s'] == 2.
  assert records[2]['ready_recoveries'] == 1
  assert records[3]['interface_changes'] == 1
  assert records[3]['ready_recoveries'] == 2
  assert records[3]['interface_index'] == 8
  assert not any('systemctl' in c for c in linux['commands'])


def test_apt_pressure_checks_exact_volatile_overlay(tmp_path, monkeypatch):
  volatile = tmp_path / 'volatile'
  visible = tmp_path / 'var'
  upper = volatile / 'var/lib/apt/lists'
  lists = visible / 'lib/apt/lists'
  upper.mkdir(parents=True)
  lists.mkdir(parents=True)
  def mount(path):
    if path == volatile:
      return {'target': str(volatile), 'fstype': 'tmpfs'}
    return {'target': str(visible), 'fstype': 'overlay',
            'options': 'rw,upperdir=' + str(volatile / 'var')}
  monkeypatch.setattr(ncm, 'apt_mount', mount)
  ncm.apt_cache_view(lists, upper, volatile)
  other = volatile / 'other'
  other.mkdir()
  with pytest.raises(ValueError, match='Unverified'):
    ncm.apt_cache_view(lists, other, volatile)
  alias = visible / 'alias'
  alias.symlink_to(lists, target_is_directory=True)
  with pytest.raises(ValueError, match='Symlink'):
    ncm.apt_cache_view(alias, upper, volatile)


def test_apt_pressure_only_selects_rebuildable_known_cache_files(tmp_path):
  lists, cache = tmp_path / 'lists', tmp_path / 'cache'
  lists.mkdir()
  cache.mkdir()
  allowed = lists / 'ports.ubuntu.com_ubuntu-ports_dists_jammy_universe_binary-arm64_Packages'
  binary = cache / 'pkgcache.bin'
  for path in (allowed, binary, lists / 'lock', lists / 'other-repo_Packages', cache / 'archives.deb'):
    path.write_bytes(b'test')
  (cache / 'srcpkgcache.bin').symlink_to(lists / 'lock')
  assert set(ncm.apt_cache_candidates(lists, cache)) == {allowed, binary}


def test_apt_pressure_healthy_memory_never_inspects_mounts(monkeypatch):
  monkeypatch.setattr(ncm, 'apt_memory_available', lambda: ncm.APT_MIN_AVAILABLE)
  monkeypatch.setattr(ncm, 'apt_mount', lambda *a: pytest.fail('unneeded mount access'))
  assert ncm.apt_cache_pressure()['state'] == 'not_needed'


def test_apt_pressure_refuses_unverified_storage_before_any_removal(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm, 'apt_memory_available', lambda: ncm.APT_MIN_AVAILABLE - 1)
  volatile = tmp_path / 'volatile'
  lists = volatile / 'var/lib/apt/lists'
  lists.mkdir(parents=True)
  marker = lists / 'ports.ubuntu.com_ubuntu-ports_dists_jammy_Packages'
  marker.write_bytes(b'preserve')
  monkeypatch.setattr(ncm, 'apt_mount', lambda *a: pytest.fail('missing view must fail first'))
  with pytest.raises(ValueError, match='Missing'):
    ncm.apt_cache_pressure(volatile, tmp_path / 'missing')
  assert marker.read_bytes() == b'preserve'


def test_ncm_data_errors_independent_of_carrier(tmp_path, monkeypatch):
  interface = 'enx1234'
  net = tmp_path / interface
  stats = net / 'statistics'
  stats.mkdir(parents=True)
  (net / 'carrier').write_text('1')
  monkeypatch.setattr(ncm, 'NET', tmp_path)
  monkeypatch.setattr(ncm, 'usb_device', lambda name: '/verified/usb')
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', lambda name: 4)
  status = {'state': 'ready', 'carrier': '1', 'interface': interface, 'interface_index': 4}
  def set_counters(errors, packets):
    (stats / 'rx_errors').write_text(str(errors))
    (stats / 'rx_packets').write_text(str(packets))
  set_counters(10369, 8144)
  first = ncm.ncm_counter_sample(status, None, 100.)
  assert first['state'] == 'baseline'
  set_counters(10521, 8168)
  second = ncm.ncm_counter_sample(status, first, 105.)
  assert second['state'] == 'rx_errors_increasing'
  assert second['delta'] == {'rx_errors': 152, 'rx_packets': 24}
  assert second['rx_errors_per_s'] == pytest.approx(30.4)
  set_counters(10521, 8200)
  quiet = ncm.ncm_counter_sample(status, second, 110.)
  assert quiet['state'] == 'no_new_rx_errors'
  assert 'rx_crc_errors' not in quiet['totals']
  assert ncm.ncm_counter_sample(status, quiet, 140.)['state'] == 'baseline_gap'
  set_counters(0, 1)
  assert ncm.ncm_counter_sample(status, quiet, 115.)['state'] == 'counter_reset'
  (net / 'carrier').write_text('0')
  assert ncm.ncm_counter_sample(status, quiet, 115.)['state'] == 'unavailable'
  (net / 'carrier').write_text('1')
  (stats / 'rx_errors').unlink()
  assert ncm.ncm_counter_sample(status, quiet, 115.)['state'] == 'unavailable'


def test_worker_revision_rejects_old_or_stale_worker(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm, 'RUN', tmp_path)
  monkeypatch.setattr(ncm.time, 'monotonic', lambda: 100.)
  path = tmp_path / 'nexo-ncm-status.json'
  expected = ncm.worker_source_digest()
  assert ncm.worker_revision_status()['verified'] is False
  for digest, stamp, verified in [('a' * 64, 99., False), (expected, 90., False), (expected, 99., True)]:
    path.write_text(json.dumps({'state': 'ready', 'updated': stamp,
                                'worker_sha256': digest, 'worker_pid': 42}))
    result = ncm.worker_revision_status()
    assert result['verified'] is verified
    assert result['state'] == ('verified' if verified else 'reboot_required')


def test_ncm_passive_byte_rates_are_not_packet_loss(tmp_path, monkeypatch):
  interface = 'enx1234'
  net = tmp_path / interface
  stats = net / 'statistics'
  stats.mkdir(parents=True)
  (net / 'carrier').write_text('1')
  monkeypatch.setattr(ncm, 'NET', tmp_path)
  monkeypatch.setattr(ncm, 'usb_device', lambda name: '/verified/usb')
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', lambda name: 4)
  status = {'state': 'ready', 'carrier': '1', 'interface': interface, 'interface_index': 4}
  for name, value in {'rx_packets': 100, 'rx_errors': 20, 'rx_bytes': 1024, 'tx_bytes': 2048}.items():
    (stats / name).write_text(str(value))
  first = ncm.ncm_counter_sample(status, None, 10.)
  (stats / 'rx_errors').write_text('24')
  (stats / 'rx_bytes').write_text('5120')
  (stats / 'tx_bytes').write_text('4096')
  second = ncm.ncm_counter_sample(status, first, 12.)
  assert second['rx_bytes_per_s'] == 2048
  assert second['tx_bytes_per_s'] == 1024
  assert second['rx_errors_per_s'] == 2


@pytest.mark.parametrize('reply,state,quit_called', [
  ('ao 0', 'packagekit_quit_requested', True),
  ('ao 1 "/org/freedesktop/PackageKit/transactions/1"', 'packagekit_busy', False),
  ('', 'packagekit_unconfirmed', False),
  ('error', 'packagekit_unconfirmed', False),
])
def test_apt_packagekit_only_requests_idle_quit(monkeypatch, reply, state, quit_called):
  calls = []
  def run(*args, timeout):
    assert timeout == 3 and '--auto-start=no' in args
    calls.append(args[-1])
    if args[-1] == 'GetTransactionList':
      return reply
    assert args[-1] == 'SuggestDaemonQuit'
    return ''
  monkeypatch.setattr(ncm, 'run', run)
  assert ncm.apt_packagekit_idle_quit() == state
  assert calls == ['GetTransactionList'] + (['SuggestDaemonQuit'] if quit_called else [])


def test_apt_packagekit_query_failure_never_requests_exit(monkeypatch):
  def run(*args, timeout):
    assert args[-1] == 'GetTransactionList'
    raise subprocess.TimeoutExpired(args, timeout)
  monkeypatch.setattr(ncm, 'run', run)
  assert ncm.apt_packagekit_idle_quit() == 'packagekit_unconfirmed'


@pytest.fixture
def apt_ram_fixture(tmp_path, monkeypatch):
  import os
  import stat
  ram = tmp_path / 'ram'
  var = ram / 'var'
  lists, cache = var / 'lib/apt/lists', var / 'cache/apt'
  lists.mkdir(parents=True)
  (cache / 'archives').mkdir(parents=True)
  data = lists / 'ports.ubuntu.com_ubuntu-ports_dists_jammy_Packages'
  data.write_bytes(b'x' * 8192)
  preserved = cache / 'archives/keep.deb'
  preserved.write_bytes(b'never delete')
  def mount(path):
    return {'target': str(ram), 'fstype': 'tmpfs'}
  monkeypatch.setattr(ncm, 'apt_mount', mount)
  monkeypatch.setattr(ncm, 'apt_owned_regular', lambda info:
                      stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1)
  # Keep the real directory, mount and inode checks; allow the CI fixture owner.
  monkeypatch.setattr(ncm, 'apt_owned_directory', lambda path:
                      stat.S_ISDIR(path.lstat().st_mode) and path.lstat().st_uid == os.getuid())
  monkeypatch.setattr(ncm, 'APT_MIN_RECLAIM', 1)
  monkeypatch.setattr(ncm, 'apt_memory_available', lambda:
                      ncm.APT_MIN_AVAILABLE - 4096 if data.exists() else ncm.APT_MIN_AVAILABLE + 4096)
  monkeypatch.setattr(ncm, 'apt_processes', lambda: set())
  return ram, var, lists, cache, data, preserved


def test_apt_pressure_creates_missing_real_lock_files_and_reclaims_only_indices(apt_ram_fixture):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == 'reclaimed'
  assert result['lock_files_created'] == [str(lists / 'lock'), str(cache / 'archives/lock')]
  assert result['removed_bytes'] > 0 and result['available_change_bytes'] == 8192
  assert result['ai_memory_admission_observed'] is True
  assert not data.exists()
  assert preserved.read_bytes() == b'never delete'
  assert (lists / 'lock').is_file() and (cache / 'archives/lock').is_file()


@pytest.mark.parametrize('processes,state', [
  ({'packagekitd'}, 'packagekit_quit_requested'),
  ({'apt-get'}, 'package_manager_present'),
  ({'dpkg', 'packagekitd'}, 'package_manager_present'),
])
def test_apt_pressure_defers_every_active_or_exiting_manager(apt_ram_fixture, monkeypatch, processes, state):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  monkeypatch.setattr(ncm, 'apt_processes', lambda: processes)
  def quit_idle():
    assert processes == {'packagekitd'}
    return 'packagekit_quit_requested'
  monkeypatch.setattr(ncm, 'apt_packagekit_idle_quit', quit_idle)
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == state
  assert result['removed_bytes'] == 0 and data.exists() and preserved.exists()
  assert not (lists / 'lock').exists()


def test_apt_pressure_rechecks_processes_under_both_locks(apt_ram_fixture, monkeypatch):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  states = iter([set(), {'packagekitd'}])
  monkeypatch.setattr(ncm, 'apt_processes', lambda: next(states))
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == 'package_manager_present'
  assert data.exists() and preserved.exists() and result['removed_bytes'] == 0
  assert (lists / 'lock').exists() and (cache / 'archives/lock').exists()


def test_apt_pressure_rejects_symlink_lock_before_removing_any_cache(apt_ram_fixture):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  (cache / 'archives/lock').symlink_to(preserved)
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == 'lock_or_cache_unconfirmed'
  assert result['removed_bytes'] == 0
  assert data.exists() and preserved.read_bytes() == b'never delete'


def test_apt_pressure_respects_real_posix_lock_contention(apt_ram_fixture):
  import sys
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  lock = cache / 'archives/lock'
  lock.touch()
  code = 'import fcntl,sys; f=open(sys.argv[1],"r+"); fcntl.lockf(f,fcntl.LOCK_EX); print("locked",flush=True); sys.stdin.read()'
  with subprocess.Popen([sys.executable, '-c', code, str(lock)], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True) as child:
    try:
      assert child.stdout.readline().strip() == 'locked'
      result = ncm.apt_cache_pressure(ram, var)
      assert result['state'] == 'apt_busy' and result['removed_bytes'] == 0
      assert data.exists() and preserved.exists()
    finally:
      child.stdin.close()
      child.wait(timeout=5)


def test_apt_pressure_creates_only_missing_verified_archives_directory(apt_ram_fixture):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  preserved.unlink()
  (cache / 'archives').rmdir()
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == 'reclaimed'
  assert (cache / 'archives/lock').is_file() and not data.exists()


def test_apt_pressure_rejects_archives_directory_symlink(apt_ram_fixture):
  ram, var, lists, cache, data, preserved = apt_ram_fixture
  archive = cache / 'archives'
  moved = cache / 'elsewhere'
  archive.rename(moved)
  archive.symlink_to(moved, target_is_directory=True)
  result = ncm.apt_cache_pressure(ram, var)
  assert result['state'] == 'lock_or_cache_unconfirmed'
  assert data.exists() and (moved / 'keep.deb').read_bytes() == b'never delete'
  assert not (moved / 'lock').exists()


def test_apt_pressure_distinguishes_fresh_boot_without_volatile_metadata(tmp_path, monkeypatch):
  volatile = tmp_path / 'volatile'
  volatile.mkdir()
  var = tmp_path / 'var'
  monkeypatch.setattr(ncm, 'apt_memory_available', lambda: ncm.APT_MIN_AVAILABLE - 4096)
  monkeypatch.setattr(ncm, 'apt_mount', lambda path: {'fstype': 'tmpfs', 'target': str(volatile)})
  monkeypatch.setattr(ncm, 'apt_processes', lambda: pytest.fail('no volatile cache to reclaim'))
  result = ncm.apt_cache_pressure(volatile, var)
  assert result['state'] == 'no_volatile_apt_cache'
  assert result['candidate_bytes'] == 0 and result['shortfall_bytes'] == 4096
  assert result['removed_bytes'] == 0 and not var.exists()
  assert list(volatile.iterdir()) == []
