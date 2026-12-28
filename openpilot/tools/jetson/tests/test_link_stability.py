import json
import os
from pathlib import Path

import pytest

from openpilot.tools.jetson import process, supervisor, hud, state


class Child:
  pid = 123
  returncode = None
  def poll(self):
    return self.returncode
  def terminate(self):
    self.returncode = -15
  def kill(self):
    self.returncode = -9
  def wait(self, timeout=None):
    return self.returncode


def make_supervisor(tmp_path, monkeypatch):
  now, wanted, children = [100.], [True], []
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  monkeypatch.setattr(process, 'RUNTIME', tmp_path)
  monkeypatch.setattr(supervisor, 'stop_process', lambda child, *args: child.terminate() is None)
  def spawn(*args, **kwargs):
    children.append(Child())
    return children[-1]
  obj = supervisor.RendererSupervisor(['renderer'], lambda: wanted[0], clock=lambda: now[0], spawn=spawn)
  return obj, now, wanted, children


def test_transient_and_missing_input_do_not_kill_output(tmp_path, monkeypatch):
  obj, now, wanted, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  wanted[0] = False
  # Missing input is safe only while the same process keeps sending waiting frames.
  for _ in range(60):
    now[0] += 1
    (tmp_path / 'hud-status.json').write_text(json.dumps({
      'updated': now[0], 'last_panel_send_mono': now[0], 'pid': children[0].pid, 'display_mode': 'waiting_data'}))
    obj.tick()
  wanted[0] = True
  obj.tick()
  now[0] += 9.9
  obj.tick()
  assert len(children) == 1 and children[0].poll() is None
  now[0] += .2
  assert obj.tick()['failures'] == 1
  assert children[0].poll() is not None


def test_missing_input_does_not_hide_a_stalled_encoder(tmp_path, monkeypatch):
  obj, now, wanted, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  wanted[0] = False
  now[0] += 10.1
  assert obj.tick()['last_error'] == 'panel_output_stalled'
  assert children[0].poll() is not None
  now[0] += 3600
  obj.tick()
  assert len(children) == 1  # No input: no unbounded restart loop.


@pytest.mark.parametrize('name', ['hud-stage.json', 'hud-status.json'])
def test_renderer_atomic_replacement_at_stall_boundary(tmp_path, monkeypatch, name):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  now[0] += 10.5
  path = tmp_path / name
  state.atomic_json(path, dict(updated=100., pid=999))
  original, reads = Path.open, []

  def replace_on_open(file, mode='r', *args, **kwargs):
    if file == path and mode == 'rb':
      reads.append(mode)
      now[0] += .001
      values = {'stage': 'renderer_start'} if name == 'hud-stage.json' else {'last_panel_send_mono': now[0]}
      state.atomic_json(path, dict(updated=now[0], pid=children[0].pid, **values))
    return original(file, mode, *args, **kwargs)

  monkeypatch.setattr(Path, 'open', replace_on_open)
  report = obj.tick()
  assert reads == ['rb']
  assert report['renderer_pid'] == children[0].pid and children[0].poll() is None
  assert report['failures'] == 0 and report['updated'] == now[0]
  if name == 'hud-status.json':
    assert report['last_successful_panel_mono'] == now[0]
  else:
    assert report['renderer_stage'] == 'renderer_start' and report['last_successful_panel_mono'] is None


@pytest.mark.parametrize('age,pid,valid', [
  (-.001, 123, False), (0., 123, True), (1.999, 123, True), (2., 123, False),
  (0., 999, False), (0., 123., False),
])
def test_renderer_write_age_is_checked_after_device_scan(tmp_path, monkeypatch, age, pid, valid):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  now[0] = 109.999
  def scan():
    now[0] = 110.
    return True
  obj.device_ready = scan
  state.atomic_json(tmp_path / 'hud-status.json', dict(updated=110.-age, pid=pid, last_panel_send_mono=110.-age))
  report = obj.tick()
  assert (report['renderer_pid'] == children[0].pid) is valid
  assert report['last_successful_panel_mono'] == (110.-age if valid else None)
  assert report['failures'] == int(not valid)
  assert (children[0].poll() is None) is valid


def test_renderer_startup_cap_includes_scan_time(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  now[0] = 159.999
  def scan():
    now[0] = 160.
    return True
  obj.device_ready = scan
  state.atomic_json(tmp_path / 'hud-stage.json', dict(updated=159., pid=children[0].pid, stage='usb_open'))
  assert obj.tick()['last_error'] == 'panel_output_stalled'
  assert children[0].poll() is not None


@pytest.mark.parametrize('stamp,pid,expected', [
  (99.999, 123, 'renderer_exited'), (100., 123., 'renderer_exited'),
  (100., 123, 'usb_open_failed'), (101.001, 123, 'renderer_exited'),
])
def test_exit_record_is_bound_to_current_child_lifetime(tmp_path, monkeypatch, stamp, pid, expected):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  now[0] = 101.
  children[0].returncode = 1
  state.atomic_json(tmp_path / 'hud-exit.json', dict(updated=stamp, pid=pid, reason='usb_open_failed'))
  assert obj.tick()['last_error'] == expected


def test_repeated_output_failure_stops_after_three_attempts(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  for _ in range(3):
    obj.tick()
    children[-1].returncode = 1
    obj.tick()
    now[0] += 30
  assert obj.tick()['blocked'] is True
  now[0] += 3600
  obj.tick()
  assert len(children) == 3


def test_receipt_is_not_panel_proof_and_pid_must_match(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  for elapsed in range(12):
    now[0] = 100. + elapsed
    (tmp_path / 'hud-status.json').write_text(json.dumps({
      'updated': now[0], 'last_panel_send_mono': now[0], 'pid': children[0].pid + 1}))
    obj.tick()
  assert obj.successes == 0 and obj.failures == 1


def test_continuous_panel_writes_confirm_recovery(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  for elapsed in range(40):
    now[0] = 100. + elapsed
    (tmp_path / 'hud-status.json').write_text(json.dumps({
      'updated': now[0], 'last_panel_send_mono': now[0], 'pid': children[0].pid}))
    obj.tick()
  assert len(children) == 1 and obj.successes == 0 and obj.failures == 0


def test_delayed_panel_and_service_restart_preserve_retry_budget(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.device_ready = lambda: False
  for elapsed in range(60):
    now[0] = 100. + elapsed
    assert obj.tick()['state'] == 'waiting_panel'
  assert not children and obj.attempts == 0
  obj.device_ready = lambda: True
  now[0] += 1
  obj.tick()
  children[0].returncode = 1
  obj.tick()
  restarted, _, _, _ = make_supervisor(tmp_path, monkeypatch)
  # make_supervisor's clock predates the record, so use the current boot time.
  restarted = supervisor.RendererSupervisor(['renderer'], lambda: True, clock=lambda: now[0])
  assert restarted.consecutive == 1 and restarted.failures == 1


def test_success_count_requires_a_recovery_and_fresh_writes(tmp_path, monkeypatch):
  obj, now, _, children = make_supervisor(tmp_path, monkeypatch)
  obj.tick()
  children[0].returncode = 1
  obj.tick()
  now[0] += 3
  obj.tick()
  for _ in range(4):
    now[0] += 1
    (tmp_path / 'hud-status.json').write_text(json.dumps({
      'updated': now[0], 'last_panel_send_mono': now[0], 'pid': children[-1].pid}))
    obj.tick()
  assert obj.successes == 1 and obj.failures == 1


def test_short_snapshot_gap_waits_without_accepting_stale_data(monkeypatch):
  now = [0.]
  monkeypatch.setattr(hud, 'read_snapshot', lambda *, refresh_after=None: {'fresh': True} if now[0] >= .3 else None)
  assert hud.wait_for_snapshot(clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)) == {'fresh': True}
  assert .3 <= now[0] < .4


def test_renderer_child_uses_writable_hud_runtime_directory(tmp_path, monkeypatch):
  # The protected Jetson release is root-owned, and the TURZX vendor opens a
  # relative log.log. Do not spawn the child with cwd inside that release.
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  observed = []
  def spawn(command, **kwargs):
    observed.append(kwargs)
    return Child()
  obj = supervisor.RendererSupervisor(['renderer'], lambda: True, clock=lambda: 100., spawn=spawn)
  obj.tick()
  assert len(observed) == 1
  assert observed[0]['cwd'] == tmp_path
  from pathlib import Path
  assert observed[0]['env']['PYTHONPATH'].split(os.pathsep)[0] == str(Path(supervisor.__file__).resolve().parents[3])
  obj.close()
