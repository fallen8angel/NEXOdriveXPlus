import fcntl
import json
import os
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import boot_display, manage, protected_install as installer, protected_ncm as ncm


@pytest.mark.parametrize('timer', ['active', 'inactive', 'wrong_target', 'unavailable'])
def test_timer_contention_then_retry(tmp_path, monkeypatch, timer):
  lock = tmp_path / 'shared.lock'
  deferred = tmp_path / 'deferred.json'
  monkeypatch.setattr(installer, 'UPDATE_LOCK', lock)
  monkeypatch.setattr(installer, 'AUTO_DEFERRED', deferred)
  monkeypatch.setattr(installer.signal, 'signal', lambda *_: None)
  monkeypatch.setattr(sys, 'argv', ['installer', 'automatic'])
  def show(*args, **kwargs):
    if timer == 'unavailable':
      raise OSError('systemd unavailable')
    target = 'other.service' if timer == 'wrong_target' else 'carrot-jetlink-update-stage.service'
    return f"ActiveState={'inactive' if timer == 'inactive' else 'active'}\nUnit={target}"
  monkeypatch.setattr(installer, 'run', show)
  calls = []
  def apply(action):
    with lock.open('a') as other, pytest.raises(BlockingIOError):
      fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    calls.append(action)
  monkeypatch.setattr(installer, 'updater', apply)
  with lock.open('a') as owner:
    fcntl.flock(owner, fcntl.LOCK_EX)
    if timer == 'active':
      installer.main()
    else:
      with pytest.raises(SystemExit) as exc:
        installer.main()
      assert exc.value.code == os.EX_TEMPFAIL
    assert not calls and json.loads(deferred.read_text())['reason'] == 'update_lock_busy'
  installer.main()
  assert calls == ['automatic'] and not deferred.exists()


def test_temporary_exit_is_not_a_successful_update():
  service = {'LoadState': 'loaded', 'ActiveState': 'inactive', 'ExecMainStatus': '0', 'Result': 'success'}
  timer = {'ActiveState': 'active', 'Unit': 'carrot-jetlink-update-stage.service'}
  busy = {'reason': 'update_lock_busy'}
  assert manage.automatic_update_state(service, timer, busy)['state'] == 'waiting_timer'
  assert manage.automatic_update_state(service, {}, busy)['state'] == 'retry_unconfirmed'
  assert manage.automatic_update_state({**service, 'ActiveState': 'activating'}, timer, busy)['state'] == 'running'
  failure = {**service, 'Result': 'exit-code', 'ExecMainStatus': '1'}
  assert manage.automatic_update_state(failure, timer, busy)['state'] == 'failed'
  assert manage.automatic_update_state({**failure, 'ExecMainStatus': '75'}, timer, {})['state'] == 'temporary_exit_unconfirmed'


def test_journal_corruption_stops_before_restore(tmp_path, monkeypatch):
  monkeypatch.setattr(installer, 'ROOT', tmp_path)
  path = tmp_path / 'updates/nexo-install-transaction.json'
  old = {'release': 'previous', 'last_loaded': 'AAAA'}
  installer.store(path, old)
  assert installer.read_transaction(path) == old  # Existing on-device journal
  installer.store(path, {**old, 'release': 'other', 'recovery_sha256': installer.recovery_digest(old)})
  with pytest.raises(ValueError, match='checksum'):
    installer.recover()
  assert path.exists()


@pytest.mark.parametrize('smartctl', [False, True])
def test_nvme_reads_only_health_fields(monkeypatch, smartctl):
  def output(args, **kwargs):
    disk = '/dev/nvme1n3'
    if smartctl:
      assert args == ['smartctl', '-A', '-j', disk]
      return SimpleNamespace(returncode=8, stdout='{"nvme_smart_health_information_log":{"unsafe_shutdowns":0,"media_errors":1}}')
    assert args == ['nvme', 'smart-log', disk, '-o', 'json']
    return SimpleNamespace(returncode=0, stdout='{"unsafe_shutdowns":"0","media_errors":1,"serial_number":"private"}')
  monkeypatch.setattr(installer.shutil, 'which', lambda binary: binary if (binary == 'smartctl') == smartctl else None)
  monkeypatch.setattr(installer.subprocess, 'run', output)
  layout = {'disk': 'nvme1n3', 'partitions': {'data': '/dev/nvme1n3p17'}, 'medium': 'NVMe SSD'}
  status = installer.storage_health(layout)
  assert status['smart_status'] == 'observed' and status['unsafe_shutdowns'] == 0 and status['media_errors'] == 1
  assert 'serial_number' not in status
  monkeypatch.setattr(installer.shutil, 'which', lambda _: None)
  assert installer.storage_health(layout)['smart_status'] == 'unavailable'
  assert installer.storage_health({**layout, 'medium': 'microSD'})['smart_status'] == 'not_nvme'


def test_boot_write_receipt_only_after_success(tmp_path, monkeypatch):
  class Panel:
    def send_jpeg(self, frame):
      if not frame:
        raise RuntimeError('USB write failed')
  monkeypatch.setattr(boot_display, 'RUNTIME', tmp_path)
  monkeypatch.setattr(boot_display.time, 'monotonic', lambda: 10.)
  panel = boot_display.diagnostic_panel(Panel)()
  path = tmp_path / 'boot-panel-write.json'
  with pytest.raises(RuntimeError):
    panel.send_jpeg(b'')
  assert not path.exists()
  panel.send_jpeg(b'frame')
  assert json.loads(path.read_text()) == {'updated': 10.}


def test_snapshot_standby_and_independent_parity(tmp_path, monkeypatch):
  monkeypatch.setattr(manage, 'system_properties', lambda _: {})
  monkeypatch.setattr(manage.time, 'monotonic', lambda: 10.)
  def add(name, payload):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
  add('boot-panel-write.json', {'updated': 8})
  add('ncm-display.json', {'updated': 9, 'transport': 'ncm-tcp', 'inference_enabled': False})
  hud = {'updated': 9, 'state': 'waiting_data', 'renderer_stage': 'stopped', 'blocked': False, 'input_requested': False}
  add('hud-recovery.json', hud)
  add('updates/nexo-ncm.json', {'display_only': True, 'transport': 'ncm-tcp'})
  add('cache/nexo-n16-stateful-cpu-parity-result.json', {'state': 'cpu_parity_passed', 'frames_completed': 140,
      'stateful_140_frames_verified': True, 'cpu_numerical_parity_verified': True, 'failed_output_count': 0})
  add('cache/nexo-n16-split-gpu-parity-result.json', {'state': 'gpu_parity_failed', 'frames_completed': 140,
      'gpu_inference_verified': True, 'gpu_parity_verified': False, 'engines': {'left': {'bytes': 4, 'sha256': 'a'*64}}})
  result = manage.offroad_system_status(tmp_path, tmp_path, tmp_path)
  assert result['hud']['renderer'] == 'waiting_for_input' and result['hud']['boot_panel_recent_write']
  assert result['hud']['display_path_inference_off_observed']
  assert result['hud']['display_only_configured'] and not result['hud']['physical_hud_verified']
  assert result['n16']['cpu']['verified'] and not result['light_speed_2']['offline_records']
  gpu = result['n16']['offline_split_gpu_validation']
  assert gpu['engine_builds_recorded'] == {'left': True, 'right': False}
  assert gpu['gpu_inference_verified'] and gpu['gpu_parity_verified'] is False
  add('hud-recovery.json', {**hud, 'input_requested': True, 'state': 'blocked'})
  assert manage.offroad_system_status(tmp_path, tmp_path, tmp_path)['hud']['renderer'] == 'blocked'
  monkeypatch.setattr(manage.time, 'monotonic', lambda: 25.)
  result = manage.offroad_system_status(tmp_path, tmp_path, tmp_path)
  assert result['hud']['renderer'] == 'unconfirmed' and not result['hud']['boot_panel_recent_write']
  assert not result['hud']['display_path_inference_off_observed']


def test_ncm_worker_counts_first_ready_separately_from_reconnect(tmp_path, monkeypatch):
  samples = iter(['waiting_interface', 'ready', 'ready', 'waiting_usb', 'ready'])
  def once(_):
    state = next(samples)
    if state == 'waiting_interface':
      raise ncm.NcmDeviceUnavailable('not enumerated')
    return {'state': state}
  statuses = []
  monkeypatch.setattr(ncm, 'load', lambda _: {} if len(statuses) < 5 else None)
  monkeypatch.setattr(ncm, 'network_once', once)
  monkeypatch.setattr(ncm, 'write', lambda _, s: statuses.append(json.loads(s)))
  monkeypatch.setattr(ncm, 'restore_network', lambda: None)
  monkeypatch.setattr(ncm.signal, 'signal', lambda *_: None)
  monkeypatch.setattr(ncm.time, 'sleep', lambda _: None)
  monkeypatch.setattr(ncm.time, 'monotonic', lambda: 2 * len(statuses))
  ncm.network_loop(tmp_path)
  assert statuses[0]['state'] == 'waiting_interface'
  assert [r['ready_recoveries'] for r in statuses] == [0,0,0,0,1]
  assert statuses[0]['first_ready_delay_s'] is None and statuses[-1]['first_ready_delay_s'] == 2


def test_light_speed_identity_and_short_run_stay_separate(tmp_path, monkeypatch):
  from openpilot.tools.jetson.carrot_external_catalog import SNAPSHOT
  dest = tmp_path / 'current/openpilot/tools/jetson' / SNAPSHOT.name
  dest.parent.mkdir(parents=True)
  dest.write_bytes(SNAPSHOT.read_bytes())
  (tmp_path / 'cache').mkdir()
  monkeypatch.setattr(manage, 'system_properties', lambda _: {})
  digest = json.loads(SNAPSHOT.read_text())['models']['light-speed-2']['onnx_sha256']
  report = {'state': 'candidate_short_match', 'candidate': 'light-speed-2', 'model_sha256': digest, 'requested_frames': 3,
            'trt_build': {'bytes': 321, 'sha256': 'a'*64}, 'gpu_inference_verified': True, 'gpu_parity_verified': False,
            'gpu_replay': {'frames': 3, 'session_run_ms': {'mean': 43.75}}}
  for n in (3, 140):
    (tmp_path / f'cache/nexo-carrot-light-speed-2-{n}-result.json').write_text(json.dumps(report))
  observed = manage.offroad_system_status(tmp_path, tmp_path, tmp_path)
  trials = observed['light_speed_2']['offline_records']
  assert trials['3']['engine_build_recorded'] and trials['3']['gpu_inference_verified']
  assert not trials['3']['gpu_parity_verified'] and trials['3']['session_ms']['mean'] == 43.75
  assert trials['140'] == {'state': 'receipt_identity_unverified'}
  assert observed['n16']['cpu']['state'] == 'not_run'


def test_absent_ncm_waits_but_wrong_preferred_device_is_an_error(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm, 'NET', tmp_path)
  with pytest.raises(ncm.NcmDeviceUnavailable):
    ncm.discover('enxold')
  (tmp_path / 'enxold').mkdir()
  with pytest.raises(ValueError, match='not cdc_ncm') as error:
    ncm.discover('enxold')
  assert not isinstance(error.value, ncm.NcmDeviceUnavailable)
