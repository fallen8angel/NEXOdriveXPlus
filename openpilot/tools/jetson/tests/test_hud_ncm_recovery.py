"""Fault injection with real files/TCP and Linux flock; no physical USB claims."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from openpilot.tools.jetson import boot_display, display_owner, hud, protected_ncm, supervisor
from openpilot.tools.jetson.state import atomic_json
from openpilot.selfdrive.modeld.jetlink import display


def test_encoder_wrapped_expiry_is_not_a_usb_failure():
  error = RuntimeError('H264 USB pipeline failed')
  error.__cause__ = hud.SnapshotUnavailable('HUD snapshot expired')
  assert hud.failure_reason(error) == 'snapshot_expired'
  error.__cause__ = hud.RenderExpired('slow capture')
  assert hud.failure_reason(error) == 'render_expired'
  error.__cause__ = OSError('USB disconnected')
  assert hud.failure_reason(error) == 'renderer_error'
  assert hud.failure_reason(RuntimeError('TURZX USB display is busy')) == 'panel_busy'


def test_render_delay_discards_frame_even_when_receiver_is_fresh(monkeypatch):
  now = [100.]
  monkeypatch.setattr(hud.time, 'monotonic', lambda: now[0])
  closed = []
  @contextmanager
  def capture():
    now[0] += .6
    try:
      yield b'old speed', 3, 2
    finally:
      closed.append(True)
  with hud.guarded_capture(capture)() as (raw, width, height):
    assert (width, height) == (3, 2)
    # Slow rendering still discards the stale vehicle frame, but the new HUD
    # policy sends a safe visible WAITING screen instead of solid black.
    assert raw == hud.waiting_frame(3, 2, False, False)
    assert raw != bytes((0, 0, 0, 255)) * 6
    assert raw != b'old speed'
  assert closed and hud.RENDER_TIMING['render_ms'] == pytest.approx(600)
  assert hud.RENDER_TIMING['display_mode'] == 'waiting_data'


def test_boot_mirror_in_landscape_then_portrait():
  frame = Image.new('RGB', (3, 2))
  frame.putdata([(i * 30, 0, 0) for i in range(6)])
  normal = boot_display.panel_frame(frame, 1)
  mirrored = boot_display.panel_frame(frame, 0)
  assert normal.size == mirrored.size == (2, 3)
  assert mirrored.tobytes() == normal.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()


@pytest.fixture
def boot_adapter(monkeypatch):
  from openpilot.common import usbgpu_bus_lock as bus
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(bus, 'USBGPU_BUS_LOCK_PATH', 'unused')
  monkeypatch.setitem(sys.modules, 'boot_display', SimpleNamespace(render=None))
  monkeypatch.setitem(sys.modules, 'cluster_usb_display', SimpleNamespace(TuringUsbDisplay=object))
  return boot_display.prepare()


@pytest.mark.parametrize('mode', [0, 1])
def test_boot_adapter_releases_landscape_before_jpeg(boot_adapter, monkeypatch, mode):
  monkeypatch.setattr(boot_display, 'mirror_mode', lambda: mode)
  frame = Image.new('RGB', (7, 3))
  frame.putdata([(i, i * 3, i * 11) for i in range(21)])
  original = frame if mode else frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
  expected = original.transpose(Image.Transpose.ROTATE_270)
  portrait = boot_adapter.panel_frame(frame)
  assert portrait.size == expected.size and portrait.tobytes() == expected.tobytes()
  with pytest.raises(ValueError):
    frame.load()


def test_boot_adapter_releases_landscape_on_failure(boot_adapter, monkeypatch):
  def fail():
    raise OSError('settings unavailable')
  monkeypatch.setattr(boot_display, 'mirror_mode', fail)
  frame = Image.new('RGB', (7, 3))
  with pytest.raises(OSError, match='settings unavailable'):
    boot_adapter.panel_frame(frame)
  with pytest.raises(ValueError):
    frame.load()


@pytest.mark.parametrize(('acquired', 'requested'), [(False, True), (True, False), (True, True)])
def test_boot_trim_only_after_hud_handoff(boot_adapter, monkeypatch, acquired, requested):
  from openpilot.tools.jetson import nexo_n16_parser_memory
  events = []

  @contextmanager
  def owner():
    yield acquired
    events.append('unlocked')

  def trim():
    events.append('trim')
    raise RuntimeError('allocator unavailable')

  monkeypatch.setattr(boot_display, 'panel_owner', owner)
  monkeypatch.setattr(boot_display, 'hud_requested', lambda: requested)
  monkeypatch.setattr(nexo_n16_parser_memory, 'trim_glibc_heap', trim)
  with boot_adapter.panel_owner() as granted:
    assert granted is acquired
    assert not events
  assert events == ['unlocked'] + (['trim'] if acquired and requested else [])


def test_boot_heap_helper_skips_package_inspection():
  script = """
import sys
sys.path.insert(0, sys.argv[1])
from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
assert 'importlib.metadata' not in sys.modules
"""
  subprocess.run([sys.executable, '-ISB', '-c', script, str(Path(__file__).resolve().parents[4])], check=True, timeout=10)


def test_boot_failure_never_resets_usb():
  class Original:
    def _reset_and_reconnect(self):
      pytest.fail('boot must not reset shared USB hardware')
    def _handle_frame_error(self, error):
      self._reset_and_reconnect()
  panel = boot_display.diagnostic_panel(Original)()
  with pytest.raises(RuntimeError, match='without resetting'):
    panel._reset_and_reconnect()
  with pytest.raises(RuntimeError, match='release panel'):
    panel._handle_frame_error(OSError('timeout'))


@pytest.mark.skipif(sys.platform != 'linux', reason='real flock and /proc require Linux')
def test_boot_hud_handoff_and_return_with_real_process(tmp_path):
  code = '''
from pathlib import Path
import sys, time
from openpilot.tools.jetson.display_owner import panel_owner
root = Path(sys.argv[1])
with panel_owner(hud=True, directory=root) as acquired:
  assert acquired
  (root / 'acquired').touch()
  while not (root / 'release').exists(): time.sleep(.01)
'''
  process = None
  try:
    with display_owner.panel_owner(directory=tmp_path) as acquired:
      assert acquired
      process = subprocess.Popen([sys.executable, '-c', code, str(tmp_path)])
      deadline = time.monotonic() + 5
      while not display_owner.hud_requested(tmp_path) and time.monotonic() < deadline:
        time.sleep(.01)
      assert display_owner.hud_requested(tmp_path)
      assert not (tmp_path / 'acquired').exists()
    deadline = time.monotonic() + 5
    while not (tmp_path / 'acquired').exists() and time.monotonic() < deadline:
      time.sleep(.01)
    assert (tmp_path / 'acquired').exists()
    with display_owner.panel_owner(directory=tmp_path) as acquired:
      assert not acquired
    (tmp_path / 'release').touch()
    assert process.wait(timeout=5) == 0
    with display_owner.panel_owner(directory=tmp_path) as acquired:
      assert acquired
    assert not display_owner.hud_requested(tmp_path)
  finally:
    if process is not None and process.poll() is None:
      process.kill()
      process.wait(timeout=5)


class Child:
  pid = 123
  returncode = None
  def poll(self):
    return self.returncode


def test_expiry_recovery_and_blocked_rearm_are_bounded(tmp_path, monkeypatch):
  now, wanted, ready, children = [100.], [True], [True], []
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  monkeypatch.setattr(supervisor, 'stop_process', lambda *a: True)
  def spawn(*a, **kw):
    children.append(Child())
    return children[-1]
  obj = supervisor.RendererSupervisor([], lambda: wanted[0], lambda: now[0], spawn, lambda: ready[0])
  obj.tick()
  children[-1].returncode = 75
  obj.tick()
  assert obj.failures == 0
  now[0] += 1
  obj.tick()
  assert len(children) == 2
  for _ in range(3):
    children[-1].returncode = 1
    obj.tick()
    now[0] += 30
    obj.tick()
  count = len(children)
  now[0] += 3600
  assert obj.tick()['blocked']
  assert len(children) == count
  wanted[0] = False
  obj.tick()
  wanted[0] = True
  obj.tick()
  now[0] += 2
  assert obj.tick()['state'] == 'running'
  assert len(children) == count + 1
  for _ in range(32):
    now[0] += 1
    atomic_json(tmp_path / 'hud-status.json', {'updated': now[0], 'last_panel_send_mono': now[0], 'pid': 123})
    obj.tick()
  assert obj.consecutive == 0


def test_old_blocked_journal_gets_one_probe_not_permanent_disable(tmp_path, monkeypatch):
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  atomic_json(tmp_path / 'hud-recovery.json', {'updated': 100., 'consecutive_failures': 3})
  now = [100.]
  children = []
  obj = supervisor.RendererSupervisor([], lambda: True, lambda: now[0],
                                      lambda *a, **kw: children.append(Child()) or children[-1])
  obj.tick()
  now[0] += 2
  assert obj.tick()['state'] == 'running' and len(children) == 1


def test_data_only_boot_override_and_rollback(tmp_path, monkeypatch):
  root, ram = tmp_path / 'DATA', tmp_path / 'run'
  monkeypatch.setattr(protected_ncm, 'RUN', ram)
  module = root / 'current/openpilot/tools/jetson/boot_display.py'
  module.parent.mkdir(parents=True)
  module.touch()
  calls = []
  monkeypatch.setattr(protected_ncm, 'run', lambda *a, **kw: calls.append(a))
  assert protected_ncm.configure_panel(root)
  assert calls == [('systemctl', 'stop', protected_ncm.BOOT_UNIT)]
  files = protected_ncm.panel_files(root)
  assert all(path.is_relative_to(ram) and path.exists() for path in files)
  assert all('User=jetlink' in path.read_text() for path in files)
  assert all('Environment=NEXO_PANEL_OWNER=1' in path.read_text() for path in files)
  assert '/current/tools/jetlink/boot_display.py' in next(iter(files)).read_text()
  assert not protected_ncm.configure_panel(root)
  module.unlink()  # Selecting the previous release must restore APP's screen.
  assert protected_ncm.configure_panel(root)
  assert all(not path.exists() for path in files)


@pytest.mark.parametrize('standalone', [False, True])
def test_ncm_preparation_budget_is_separate_only_in_display_only(tmp_path, standalone):
  p = display.DisplayPublisher.__new__(display.DisplayPublisher)
  now = [100.]
  p.path, p.status = tmp_path / 'snapshot', {}
  p.next_hud, p.hud_connected, p.last_sent = 0., False, 100.
  p.standalone = standalone
  def packet(stamp, *, clock=None):
    now[0] += .010
    if standalone:
      assert clock is not None and clock() == now[0]
    else:
      assert clock is None
    return b'fresh'
  p.packet, p.media_packet = packet, lambda: None
  sent = []
  client = SimpleNamespace(last_state={}, _next_seq=lambda: 1,
                           t=SimpleNamespace(send=lambda *a, **kw: sent.append(kw['timeout'])))
  p.send(client, clock=lambda: now[0])
  assert sent == [pytest.approx(.012 if standalone else .002)]
  assert p.status['hud_prepare_ms'] == pytest.approx(10)


def test_supervised_trace_uses_live_heartbeat_once_and_retries_copy(tmp_path, monkeypatch):
  now, child, calls = [100.], Child(), []
  child.pid = os.getpid()
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  obj = supervisor.RendererSupervisor(['--supervised-trace'], lambda: True, lambda: now[0], lambda *_a, **_kw: child)
  obj.tick()
  path = tmp_path / 'hud-pipeline-trace.json'
  def write(dest, record):
    if dest == path:
      calls.append(record)
      if len(calls) == 1:
        raise OSError('copy failed')
    atomic_json(dest, record)

  monkeypatch.setattr(supervisor, 'atomic_json', write)
  trace = {'updated': 100.1, 'last_write_mono': 100.1, 'completed_writes': 1}
  panel = {'updated': 100.1, 'last_panel_send_mono': 100.1, 'pid': child.pid,
           'hud_pipeline_trace': trace, 'other': 'private'}
  now[0] = 100.25
  for wrong in (dict(pid=child.pid + 1), dict(updated=100.15), dict(hud_pipeline_trace={}),
                dict(hud_pipeline_trace=dict(trace, last_write_mono=100.0))):
    atomic_json(tmp_path / 'hud-status.json', dict(panel, **wrong))
    obj.tick()
    assert not calls
  atomic_json(tmp_path / 'hud-status.json', panel)
  assert obj.tick()['last_successful_panel_mono'] == 100.1
  assert not path.exists()
  now[0] += .25
  obj.tick()
  obj.tick()
  assert calls == [trace, trace]
  assert json.loads(path.read_bytes()) == trace
  trace.update(updated=100.6, last_write_mono=100.6)
  atomic_json(tmp_path / 'hud-status.json', dict(panel, updated=100.6, last_panel_send_mono=100.6))
  now[0] = 102.6
  obj.tick()
  assert len(calls) == 2


def test_supervisor_error_epoch_is_separate_from_retry_clock(tmp_path, monkeypatch):
  now = [100.]
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  monkeypatch.setattr(supervisor.time, 'time_ns', lambda: 1_700_000_000_250_000_000)
  def fail(*a, **kw):
    raise OSError('start failed')

  obj = supervisor.RendererSupervisor(['--supervised-trace'], lambda: True, lambda: now[0], fail)
  state = obj.tick()
  assert state['last_error_time_unix'] == 1_700_000_000.25
  monkeypatch.setattr(supervisor.time, 'time_ns', lambda: 0)
  now[0] += 1
  state = obj.tick()
  assert state['cooldown_s'] == 1 and state['attempts'] == 1
  assert state['last_error_time_unix'] == 1_700_000_000.25
