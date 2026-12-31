"""Replay the 10 Hz Jetson pipeline with the real TURZX command path and simulated USB endpoints."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import hud, hud_encoder, panel_events
from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace


@pytest.fixture
def stream(monkeypatch, request):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_usb_display import TuringUsbDisplay
  clock, trace, writes, drains = [10.], HudPipelineTrace(), [], []
  monkeypatch.setattr(hud.time, 'monotonic', lambda: clock[0])
  monkeypatch.setattr(hud.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
  monkeypatch.setattr(panel_events, 'record', lambda *_a, **_kw: None)
  monkeypatch.setattr(hud.hud_events, 'record', lambda *_: None)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: None)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  monkeypatch.setattr(hud, 'HUD_TRACE', trace)
  monkeypatch.setattr(hud_encoder, 'HUD_TRACE', trace)

  def read(size, timeout):
    drains.append(timeout)
    clock[0] += timeout / 1000
    raise TimeoutError

  def write(data, timeout):
    clock[0] += .0001
    writes.append((data[0], data[8], clock[0]))
    return len(data)

  class Panel(TuringUsbDisplay):
    def start_h264_stream(self, requested_chunk_size=0):
      return requested_chunk_size

    def stop_h264_stream(self):
      pass

  native = getattr(request, 'param', False)
  supervised = native == 'supervised'
  panel = hud.display_class(Panel, native=bool(native), supervised_trace=supervised)(brightness=80)
  panel.next_status = float('inf')
  panel.dev = SimpleNamespace(clear_halt=lambda _: None)
  panel._ep_in = SimpleNamespace(read=read, bEndpointAddress=1)
  panel._ep_out = SimpleNamespace(write=write, bEndpointAddress=2)
  panel._build_command_packet_header = lambda cmd: bytearray([cmd]) + bytearray(15)
  panel._encrypt_command_packet = bytes
  assert panel.start_h264_stream(4) == 4

  class Encoder:
    chunk_size = 4
    usb_display = panel
    _closing = False

    def check_error(self):
      pass

    def submit_rgba(self, *args):
      pass

    def _packetize_h264_for_usb(self, raw, size):
      return [raw[:size], raw[size:]]

    def _write_dump(self, raw):
      pass

    def _record_h264_unit(self, *args):
      pass

    def _send_h264_chunk(self, raw, *args, **kwargs):
      panel.send_h264_chunk(raw, wait_for_ack=False)

  pipe = hud_encoder.pipeline_class(Encoder, hud.RENDER_TIMING)()
  pipe._layout = (80, 32, False, False)
  pipe._safe_idr = b'neutral'

  def submit(expiry):
    hud.RENDER_TIMING.update(display_mode='vehicle', capture_mono=clock[0], frame_expires_mono=expiry)
    pipe.submit_rgba(b'pixels', 80, 32)

  return SimpleNamespace(native=native, panel=panel, clock=clock, trace=trace, writes=writes, drains=drains, pipe=pipe, submit=submit)


@pytest.mark.parametrize('age', [.1, .41])
def test_brightness_change_preserves_full_frame_spacing_and_input_lease(stream, age):
  # Empty IN endpoints cost 20 ms before each command plus 20 ms sync.
  # These are synthetic timings, not a causal attribution of any device gap.
  for i, brightness in enumerate((80, 50, 50)):
    start = 10. + i * .1
    assert stream.clock[0] <= start
    stream.clock[0] = start
    stream.panel.set_brightness(brightness)
    stream.clock[0] += .003
    stream.submit(start - age + .5)
    stream.clock[0] += .03189
    stream.pipe._hud_access_unit(b'vehicle')
  state = stream.trace.snapshot()
  assert (state['panel_gap_max_s'], state['encoder_expired_count']) == (0., 0)
  assert state['completed_writes'] == state['vehicle_writes'] == 3
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121, 121, 10, 14, 121, 121]
  assert stream.drains == [2, 2, 2, 2, 20, 20, 2, 2]
  first, second, sync, change, third = [stream.writes[i][2] for i in (1, 3, 4, 5, 7)]
  assert (second-first, third-second) == pytest.approx((.1, .1))
  assert (sync-second, change-sync) == pytest.approx((.0201, .0401))
  assert stream.writes[5][1] == 51 and stream.panel.brightness == 50


def test_latest_setting_only_and_no_commands_after_a_failed_write(stream):
  stream.panel.set_brightness(60)
  stream.panel.set_brightness(55)
  assert not stream.writes
  stream.panel._ep_out.write = lambda *_: 0
  stream.submit(10.5)
  with pytest.raises(hud.hud_events.PanelFailure):
    stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel.brightness == 80 and not stream.writes
  assert not stream.trace.snapshot()['completed_writes']


@pytest.mark.parametrize('level,force', [(0, False), (45, True)])
def test_immediate_settings_cancel_pending_and_stop_restores_synchronous_mode(stream, level, force):
  stream.panel.set_brightness(60)
  assert stream.panel.set_brightness(level, force=force)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel.brightness == level
  assert [cmd for cmd, _, _ in stream.writes] == [10, 14, 121, 121]
  stream.panel.stop_h264_stream()
  assert stream.panel.set_brightness(30)
  assert stream.panel.brightness == 30


def test_queued_frame_precedes_brightness_and_latest_target_wins(stream):
  stream.panel.set_brightness(60)
  for _ in range(2):
    stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel.brightness == 80
  stream.panel.set_brightness(35)
  stream.pipe._hud_access_unit(b'vehicle')
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121, 121, 10, 14]
  assert stream.panel.brightness == 35


def test_stalled_stream_applies_latest_poll_with_original_commands(stream):
  stream.panel.set_brightness(65)
  stream.clock[0] += .05
  stream.panel.set_brightness(55)
  assert not stream.writes
  stream.clock[0] = 10.1
  stream.panel.set_brightness(30)
  assert stream.panel.brightness == 30
  assert [cmd for cmd, _, _ in stream.writes] == [10, 14]
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  assert [cmd for cmd, _, _ in stream.writes] == [10, 14, 121, 121]


def test_delayed_poll_cannot_split_picture_even_after_one_tick(stream, monkeypatch):
  stream.panel.set_brightness(65)
  stream.submit(10.5)
  send = stream.pipe._send_h264_chunk

  def interleaved(*args, **kwargs):
    send(*args, **kwargs)
    if len(stream.writes) == 1:
      # Model the render thread polling after the first USB lock was released.
      stream.clock[0] = 10.11
      stream.panel.set_brightness(35)

  monkeypatch.setattr(stream.pipe, '_send_h264_chunk', interleaved)
  stream.pipe._hud_access_unit(b'vehicle')
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14]
  assert stream.panel.brightness == 35
  stream.panel.set_brightness(70)
  stream.clock[0] += .11
  stream.panel.set_brightness(40)
  assert stream.panel.brightness == 40


def test_picture_started_while_delayed_poll_waited_for_usb(stream, monkeypatch):
  panel = stream.panel
  panel.set_brightness(65)
  stream.clock[0] += .11
  lock = panel._usb_lock

  class InterleavedLock:
    def __enter__(self):
      # The writer receives the lock first and returns it after chunk one.
      monkeypatch.setattr(panel, '_usb_lock', lock)
      hud.RENDER_TIMING['output_final_chunk'] = False
      panel.send_h264_chunk(b'first', wait_for_ack=False)
      return lock.__enter__()

    def __exit__(self, *args):
      return lock.__exit__(*args)

  monkeypatch.setattr(panel, '_usb_lock', InterleavedLock())
  panel.set_brightness(35)
  assert panel.brightness == 80
  hud.RENDER_TIMING['output_final_chunk'] = True
  panel.send_h264_chunk(b'last', wait_for_ack=False)
  panel.flush_hud_brightness()
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14]
  assert panel.brightness == 35


def test_no_pending_commands_survive_stop_or_failed_ack(stream):
  stream.panel.set_brightness(50)
  with pytest.raises(hud.hud_events.PanelFailure):
    stream.panel.send_h264_chunk(b'failed', wait_for_ack=True, require_ack_response=True)
  assert stream.drains == [2000] and stream.panel.brightness == 80
  stream.panel.flush_hud_brightness()
  stream.panel.stop_h264_stream()
  stream.panel.start_h264_stream(4)
  stream.panel.set_brightness(30)
  stream.panel.stop_h264_stream()
  stream.panel.start_h264_stream(4)
  stream.submit(stream.clock[0] + .5)
  stream.pipe._hud_access_unit(b'vehicle')
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121]
  assert stream.panel.brightness == 80


def test_wake_is_immediate_and_shutdown_skips_unapplied_changes(stream):
  stream.panel.set_brightness(0)
  stream.panel.set_brightness(40)
  assert [cmd for cmd, _, _ in stream.writes] == [10, 14, 10, 14]
  assert stream.panel.brightness == 40
  stream.panel.set_brightness(75)
  stream.submit(10.5)
  stream.pipe._closing = True
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel.brightness == 40
  assert [cmd for cmd, _, _ in stream.writes] == [10, 14, 10, 14, 121, 121]


def test_slow_output_still_records_real_panel_gap_and_replaces_expired_pixels(stream):
  stream.panel.set_brightness(65)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  stream.submit(10.12)
  stream.clock[0] = 10.2
  stream.pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  assert report['panel_gap_count'] == 1 and report['panel_gap_max_s'] == .2
  assert report['encoder_expired_count'] == 1 and report['vehicle_writes'] == 1


def test_explicit_disable_cancels_brightness_and_panel_writes(stream, monkeypatch):
  stream.panel.set_brightness(70)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: {'params': {}})
  with pytest.raises(SystemExit):
    stream.panel.send_h264_chunk(b'disabled')
  stream.panel.flush_hud_brightness()
  assert not stream.writes and stream.panel.brightness == 80


@pytest.mark.parametrize('ready,expired', [(10.037, False), (10.039, True), (10.04, True), (10.06, True)])
def test_packetization_cannot_extend_a_queued_picture_lease(stream, monkeypatch, ready, expired):
  pipe = stream.pipe
  packetize, send = pipe._packetize_h264_for_usb, pipe._send_h264_chunk
  sent, recorded, dumped = [], [], []

  def prepare(raw, size):
    if raw == b'vehicle':
      stream.clock[0] = ready
    return packetize(raw, size)

  def transmit(raw, *args, **kwargs):
    send(raw, *args, **kwargs)
    sent.append(raw)
    if len(sent) == 1:
      # Never switch to a different picture in the middle of an access unit.
      stream.clock[0] += .01

  monkeypatch.setattr(pipe, '_packetize_h264_for_usb', prepare)
  monkeypatch.setattr(pipe, '_send_h264_chunk', transmit)
  monkeypatch.setattr(pipe, '_write_dump', dumped.append)
  monkeypatch.setattr(pipe, '_record_h264_unit', lambda _, raw, chunks: recorded.append((raw, list(chunks))))
  stream.submit(10.04)
  stream.submit(10.5)
  stream.clock[0] = 10.032
  pipe._hud_access_unit(b'vehicle')
  assert hud.RENDER_TIMING['encoder_wait_ms'] == pytest.approx(32.)
  pipe._hud_access_unit(b'updated')
  expected = b'neutral' if expired else b'vehicle'
  assert sent == [expected[:4], expected[4:], b'upda', b'ted']
  assert recorded == [(expected, sent[:2]), (b'updated', sent[2:])]
  assert dumped == [expected, b'updated']
  report = stream.trace.snapshot()
  assert report['completed_writes'] == 2 and report['vehicle_writes'] == 2 - int(expired)
  assert report['encoder_expired_count'] == int(expired)
  if expired:
    event, = [e for e in report['events'] if e['kind'] == 'encoder_expired']
    # With only 1 ms left the existing 2 ms IN drain consumes the lease.
    expired_at = 10.041 if ready == 10.039 else ready
    assert event['at_mono'] == expired_at and event['wait_ms'] == 32.
    assert event['lease_remaining_s'] == pytest.approx(10.04 - expired_at)


@pytest.mark.parametrize('callback', ['_write_dump', '_record_h264_unit'])
def test_optional_diagnostics_do_not_delay_the_first_chunk_or_the_completed_write(stream, monkeypatch, callback):
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'initial')
  stream.clock[0] = 10.1
  stream.submit(10.14)
  stream.clock[0] = 10.132
  monkeypatch.setattr(stream.pipe, callback, lambda *_: stream.clock.__setitem__(0, stream.clock[0] + .06))
  stream.pipe._hud_access_unit(b'vehicle')
  assert len(stream.writes) == 4 and stream.writes[-1][2] < 10.14
  report = stream.trace.snapshot()
  assert report['panel_gap_count'] == 0 and report['vehicle_writes'] == 2


@pytest.mark.parametrize('ready', [10.037, 10.039, 10.04, 10.06])
def test_first_chunk_snapshot_check_cannot_extend_lease(stream, monkeypatch, ready):
  # Reading the current enable flag can be preempted after packetization.
  # Check before the first vehicle byte, never switch frames mid-picture.
  reads, units = [], []

  def snapshot():
    reads.append(stream.clock[0])
    if len(reads) == 1:
      stream.clock[0] = ready
    return None

  monkeypatch.setattr(hud, 'read_snapshot', snapshot)
  monkeypatch.setattr(stream.pipe, '_write_dump', units.append)
  stream.submit(10.04)
  stream.submit(10.5)
  stream.clock[0] = 10.032
  stream.pipe._hud_access_unit(b'vehicle')
  stream.pipe._hud_access_unit(b'updated')
  expired = ready >= 10.039
  assert units == [b'neutral' if expired else b'vehicle', b'updated']
  assert len(stream.writes) == 4 and len(reads) == 4 + int(expired)
  state = stream.trace.snapshot()
  assert (state['encoder_expired_count'], state['vehicle_writes']) == (int(expired), 2 - int(expired))
  if expired:
    event, = [e for e in state['events'] if e['kind'] == 'encoder_expired']
    assert event['at_mono'] == (10.041 if ready == 10.039 else ready) and event['wait_ms'] == 32.


@pytest.mark.parametrize('disable_read', [1, 2])
def test_no_disabled_picture_when_snapshot_is_late(stream, monkeypatch, disable_read):
  reads = []

  def snapshot():
    reads.append(stream.clock[0])
    stream.clock[0] = 10.05
    return {'params': {}} if len(reads) == disable_read else None

  monkeypatch.setattr(hud, 'read_snapshot', snapshot)
  stream.submit(10.04)
  with pytest.raises(SystemExit):
    stream.pipe._hud_access_unit(b'vehicle')
  assert not stream.writes


def test_disable_during_first_chunk_dispatch_cancels_before_writing(stream, monkeypatch):
  send = stream.pipe._send_h264_chunk

  def disable(*args, **kwargs):
    monkeypatch.setattr(hud, 'read_snapshot', lambda: {'params': {}})
    send(*args, **kwargs)

  monkeypatch.setattr(stream.pipe, '_send_h264_chunk', disable)
  stream.submit(10.04)
  with pytest.raises(SystemExit):
    stream.pipe._hud_access_unit(b'vehicle')
  assert not stream.writes


@pytest.mark.parametrize('ack', [False, True])
@pytest.mark.parametrize('ready', [10.039, 10.04, 10.06])
def test_first_usb_write_rechecks_lease_after_locked_preparation(stream, monkeypatch, ack, ready):
  # The USB lock, IN drain and header assembly all precede the first OUT.
  panel = stream.panel
  built, written, dumped = [], [], []
  build = panel._build_h264_chunk_payload
  write = panel._ep_out.write

  def prepare(chunk, **kwargs):
    payload = build(chunk, **kwargs)
    built.append(chunk)
    if len(built) == 1:
      stream.clock[0] = ready
    return payload

  def transfer(payload, timeout):
    written.append(payload[16:])
    # Expiry after the first OUT must never splice two pictures together.
    stream.clock[0] += .01
    return write(payload, timeout)

  monkeypatch.setattr(panel, '_build_h264_chunk_payload', prepare)
  monkeypatch.setattr(panel._ep_out, 'write', transfer)
  if ack:
    monkeypatch.setattr(panel._ep_in, 'read', lambda *_: b'ack')
    monkeypatch.setattr(stream.pipe, '_send_h264_chunk', lambda chunk, *a, **kw: panel.send_h264_chunk(chunk))
  monkeypatch.setattr(stream.pipe, '_write_dump', dumped.append)
  stream.submit(10.04)
  stream.submit(10.5)
  stream.clock[0] = 10.032
  stream.pipe._hud_access_unit(b'vehicle')
  stream.pipe._hud_access_unit(b'updated')
  expired = ready >= 10.04
  first = b'neutral' if expired else b'vehicle'
  assert written == [first[:4], first[4:], b'upda', b'ted']
  assert dumped == [first, b'updated']
  report = stream.trace.snapshot()
  assert report['encoder_expired_count'] == int(expired)
  assert report['completed_writes'] == 2 and report['vehicle_writes'] == 2 - int(expired)
  assert not panel._sending_picture


@pytest.mark.parametrize('expiry,expected_ms,expired', [(10.24, 100., 0), (10.202, 102., 1), (10.1999, 100., 1)])
@pytest.mark.parametrize('phase', ['queued', 'packetize', 'enable'])
def test_brightness_repoll_yields_to_queued_picture(stream, monkeypatch, expiry, expected_ms, expired, phase):
  # The first picture cannot flush a setting while a second is queued.
  # Re-poll exactly one tick later while checking the next first chunk.
  stream.submit(10.5)
  stream.clock[0] = 10.1
  stream.panel.set_brightness(65)
  stream.submit(expiry)
  stream.pipe._hud_access_unit(b'vehicle')
  stream.clock[0] = 10.2
  polls = []

  def snapshot():
    if not polls:
      polls.append(stream.panel.set_brightness(35))
    return None

  if phase == 'queued':
    snapshot()  # The second access unit is still in FFmpeg's FIFO.
  elif phase == 'enable':
    monkeypatch.setattr(hud, 'read_snapshot', snapshot)
  else:
    packetize = stream.pipe._packetize_h264_for_usb

    def split(raw, size):
      snapshot()
      return packetize(raw, size)

    monkeypatch.setattr(stream.pipe, '_packetize_h264_for_usb', split)
  stream.pipe._hud_access_unit(b'vehicle')
  state = stream.trace.snapshot()
  commands = [cmd for cmd, _, _ in stream.writes]
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert (ends[1] - ends[0]) * 1000 == pytest.approx(expected_ms)
  assert (state['panel_gap_count'], state['encoder_expired_count'], state['vehicle_writes']) == (0, expired, 2 - expired)
  assert commands == [121, 121, 121, 121, 10, 14]
  assert polls == [True] and stream.panel.brightness == 35 and not stream.panel._sending_picture


def test_completed_picture_is_not_a_backlog_when_fifo_drains(stream):
  stream.panel.set_brightness(65)
  stream.submit(10.5)
  stream.submit(10.5)
  stream.clock[0] += .04
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel._completed_picture is not None
  stream.clock[0] += .02
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel._completed_picture is None and stream.panel.brightness == 65


@pytest.mark.parametrize(('level', 'force'), [(0, False), (45, True)])
def test_immediate_brightness_takes_priority_while_waiting_for_ffmpeg(stream, level, force):
  stream.panel.set_brightness(65)
  stream.submit(10.5)
  stream.submit(10.5)
  stream.clock[0] += .08
  stream.pipe._hud_access_unit(b'vehicle')
  stream.clock[0] = 10.1
  assert stream.panel.set_brightness(level, force=force)
  assert stream.panel.brightness == level
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14]
  stream.pipe._hud_access_unit(b'vehicle')
  assert stream.panel.brightness == level
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14, 121, 121]


@pytest.mark.parametrize('continued', [False, True])
def test_queued_repoll_never_postpones_settings_indefinitely(stream, continued):
  stream.panel.set_brightness(65)
  for _ in range(3):
    stream.submit(10.5)
  stream.clock[0] += .08
  stream.pipe._hud_access_unit(b'vehicle')
  stream.clock[0] = 10.1
  stream.panel.set_brightness(35)
  assert stream.panel.brightness == 80
  if continued:
    stream.clock[0] += .04
    stream.pipe._hud_access_unit(b'vehicle')
  # A stalled FIFO and a continuously busy one must both apply the latest
  # setting. A later picture cannot re-arm the original request.
  stream.clock[0] = 10.2
  stream.panel.set_brightness(25)
  assert stream.panel.brightness == 25
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121] * (1 + int(continued)) + [10, 14]


@pytest.mark.parametrize('error', [OSError, SystemExit])
def test_enable_check_failure_releases_picture_guard(stream, monkeypatch, error):
  def fail():
    raise error

  monkeypatch.setattr(hud, 'read_snapshot', fail)
  with pytest.raises(error):
    stream.panel.send_h264_chunk(b'unread')
  assert not stream.panel._sending_picture and not stream.writes


@pytest.mark.parametrize('legacy', [False, True])
def test_last_chunk_uses_its_own_snapshot_for_status(stream, monkeypatch, legacy):
  from openpilot.tools.jetson import boot_display
  records = {}
  stream.panel.next_status = 0.
  if legacy:
    monkeypatch.delattr(boot_display, 'remember_mirror')
    monkeypatch.setattr(boot_display, 'mirror_mode', lambda: records.update(legacy=True))
  else:
    monkeypatch.setattr(boot_display, 'remember_mirror', lambda value: records.update(legacy=False))
  monkeypatch.setattr(hud, 'atomic_json', lambda path, data: records.update({path.name: data}))
  monkeypatch.setattr(hud, 'read_snapshot', lambda: dict(updated=9.93, params={'IsOnroad': 'MQ=='}))
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  status = records['hud-status.json']
  assert records['legacy'] is legacy
  assert status['snapshot_age_s'] == pytest.approx(10.0021 - 9.93)
  assert status['panel_send_ms'] == pytest.approx(2.1)
  assert status['last_panel_send_mono'] == pytest.approx(10.0042)
  assert status['physical_hud_verified'] is False


def test_packetization_failure_releases_brightness_guard(stream, monkeypatch):
  stream.panel.set_brightness(65)
  stream.submit(10.5)
  stream.clock[0] = 10.11

  def fail(*_):
    raise ValueError('invalid picture')

  monkeypatch.setattr(stream.pipe, '_packetize_h264_for_usb', fail)
  with pytest.raises(ValueError, match='invalid picture'):
    stream.pipe._hud_access_unit(b'vehicle')
  assert not stream.writes
  assert stream.panel.set_brightness(35)
  assert stream.panel.brightness == 35


@pytest.mark.parametrize('count,kind', [(2, 'encoder_backlog'), (4, 'encoder_queue_full')])
def test_queue_skip_logging_cannot_hold_back_encoded_picture(stream, monkeypatch, count, kind):
  for _ in range(count):
    stream.submit(10.5)
  if count == 4:
    stream.pipe._hud_frames[-1]['display_mode'] = 'waiting_data'
  stream.clock[0] += .11
  logged = []

  def observe(name, **fields):
    logged.append((name, fields))
    assert stream.pipe._hud_lock.acquire(blocking=False)
    stream.pipe._hud_lock.release()

  monkeypatch.setattr(stream.trace, 'event', observe)
  stream.submit(10.6)
  assert logged == [(kind, {'queued_frames': count})]
  assert len(stream.pipe._hud_frames) == count and hud.RENDER_TIMING['encoder_queue_skips'] == 1


def test_submit_timing_follows_queued_picture_and_never_waits_for_writer(stream, monkeypatch):
  # The third output is consumed before the producer returns from stdin.
  def write(self, *_):
    stream.clock[0] += next(durations)
    if stream.clock[0] > 10.3:
      self._hud_access_unit(b'third')

  durations = iter((.01, .07, .01))
  monkeypatch.setattr(type(stream.pipe).__bases__[0], 'submit_rgba', write)
  hud.RENDER_TIMING['render_bounds'] = (9.94, 9.99, 10.)
  stream.submit(10.5)
  stream.clock[0] = 10.1
  hud.RENDER_TIMING['render_bounds'] = (10.02, 10.08, 10.1)
  stream.submit(10.6)
  stream.pipe._hud_access_unit(b'first')
  stream.clock[0] += .16
  stream.pipe._hud_access_unit(b'second')
  stream.clock[0] += .16
  stream.submit(10.99)
  events = [row for row in stream.trace.snapshot()['events'] if row['kind'] == 'panel_write_gap']
  assert len(events) == 2
  assert events[0]['previous_submit_ms'] == 10. and events[0]['submit_ms'] == 70.
  assert events[0]['submit_gap_ms'] == 160.
  assert (events[0]['render_start_gap_ms'], events[0]['previous_render_ms'], events[0]['render_ms']) == (80., 50., 60.)
  assert 'render_start_gap_ms' not in events[1]
  assert 'submit_ms' not in events[1] and events[1]['encoded_gap_ms'] > 150


def test_reused_neutral_cannot_report_expired_submission_as_sent(stream):
  for now, life in ((10., .5), (10.16, .001), (10.32, .5), (10.48, .5)):
    stream.clock[0] = now
    stream.submit(now + life)
    stream.clock[0] += .01
    stream.pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  assert (report['completed_writes'], report['vehicle_writes'], report['encoder_expired_count']) == (4, 3, 1)
  events = [event for event in report['events'] if event['kind'] == 'panel_write_gap']
  assert len(events) == report['panel_gap_count'] == 3
  for event in events[:2]:
    assert not {'capture_gap_ms', 'encoded_gap_ms', 'submit_ms', 'submit_gap_ms'}.intersection(event)
  assert events[2]['submit_gap_ms'] == events[2]['encoded_gap_ms'] == 160.


@pytest.mark.parametrize(('recovered', 'late', 'preempted'), [
  (True, None, False), (False, None, False), (False, 'post_render', False), (False, None, True),
  (False, 'scene', False),
])
@pytest.mark.parametrize('stream', [True, False], indirect=True, ids=['native', 'trial'])
def test_snapshot_retries_share_the_active_panel_tick(stream, monkeypatch, tmp_path, recovered, late, preempted):
  from contextlib import contextmanager
  from openpilot.tools.jetson.snapshot import encode
  if stream.native:
    monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  else:
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '1')
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, '_vehicle_source', None)
  monkeypatch.setattr(hud, '_scene_snapshot', None)
  monkeypatch.setattr(hud, 'receiver_disconnected', lambda: False)
  monkeypatch.setattr(hud, 'waiting_frame', lambda *_a, **_k: b'warning')
  stream.panel.start_h264_stream(4)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  previous = stream.clock[0]
  stream.clock[0] += .102 if late else .065
  scene = dict(session='s', updated=previous, sent=previous, events={}, valid={}, alive={}, received={}, mono={},
               params={'IsOnroad': encode(True)})
  # The first miss recovers after one poll. The render can hit a second miss.
  phase = [0]
  def read(**kwargs):
    if late == 'scene':
      # The scene read already missed after the cutoff. Forcing another
      # read would queue behind the next snapshot validation.
      if 'refresh_after' in kwargs:
        stream.clock[0] += .020
      return None
    if phase[0] == 0 and stream.clock[0] >= previous + .079:
      phase[0] = 1
      return scene
    if recovered and stream.clock[0] >= previous + .097:
      return scene
    return None
  monkeypatch.setattr(hud, 'read_snapshot', read)
  wait = hud.wait_for_snapshot

  def retry(budget, **opts):
    if phase[0] and preempted:
      stream.clock[0] += .014  # After measuring the remaining time, before starting the wait.
    return wait(budget, clock=lambda: stream.clock[0], sleep=hud.time.sleep, **opts)
  monkeypatch.setattr(hud, 'wait_for_snapshot', retry)
  sm = object.__new__(hud.RemoteSubMaster)
  sm.services = ['carState', 'radarState']
  sm.last_received, sm.gap_after = ('s', previous - .45), None
  sm.alive, sm.valid, sm.recv_time, sm.logMonoTime, sm.generations = {}, {}, {}, {}, {}
  sm.update()

  @contextmanager
  def capture():
    stream.clock[0] += .004
    yield b'vehicle', 80, 32

  with hud.guarded_capture(capture, lambda: hud._vehicle_source)() as (pixels, w, h):
    assert pixels == (b'vehicle' if recovered else b'warning')
    stream.pipe.submit_rgba(pixels, w, h)
  stream.clock[0] += .032
  stream.pipe._hud_access_unit(pixels)
  assert stream.clock[0] - previous == pytest.approx(.1422 if late else .1352 if recovered else .1362)
  assert stream.clock[0] - previous < .150
  assert stream.trace.snapshot()['panel_gap_count'] == 0


@pytest.mark.parametrize(('stream', 'owner', 'trial', 'enabled'), [
  (False, '0', '1', False), (False, '1', None, False), (False, '1', '1', True),
  (True, '0', None, False), (True, '1', '0', False), (True, '1', None, True),
], indirect=['stream'])
def test_only_completed_panel_writes_bound_retries(stream, monkeypatch, owner, trial, enabled):
  monkeypatch.setenv('NEXO_PANEL_OWNER', owner)
  if trial is None:
    monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  else:
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', trial)
  stream.panel.start_h264_stream(4)
  assert hud._snapshot_retry_budget(stream.clock[0]) == .12
  hud.RENDER_TIMING['output_final_chunk'] = False
  stream.panel.send_h264_chunk(b'part', wait_for_ack=False)
  assert hud._snapshot_retry_budget(stream.clock[0]) == .12
  hud.RENDER_TIMING['output_final_chunk'] = True
  stream.panel.send_h264_chunk(b'last', wait_for_ack=False)
  now = stream.clock[0]
  assert hud._snapshot_retry_budget(now + .085) == pytest.approx(.015 if enabled else .12)
  assert hud._snapshot_retry_budget(now + .100) == (0 if enabled else .12)
  stream.panel.stop_h264_stream()
  assert hud._snapshot_retry_budget(now + .101) == .12


@pytest.mark.parametrize('snapshot', ['fresh', 'expired', 'missing'])
def test_mirror_cache_does_not_block_the_next_picture_on_a_second_snapshot(stream, monkeypatch, snapshot):
  from openpilot.tools.jetson import boot_display

  saved, chunks, rereads = [], [], []
  updated = 9.501 if snapshot == 'expired' else 9.95

  def current():
    chunks.append(stream.clock[0])
    if snapshot != 'missing':
      return {'updated': updated, 'params': {'IsOnroad': 'MQ==', 'ClusterHudMirror': 'MQ==', 'CarParams': 'AA=='}}

  def contended():
    # A second reader can block behind validation even on a warm cache.
    rereads.append(stream.clock[0])
    stream.clock[0] += .16
    return None

  stream.panel.next_status = 0.
  monkeypatch.setattr(hud, 'read_snapshot', current)
  monkeypatch.setattr(hud, 'atomic_json', lambda *_: None)
  monkeypatch.setattr(boot_display, 'read_snapshot', contended)
  monkeypatch.setattr(boot_display, 'read_fresh', lambda *_: None)
  monkeypatch.setattr(boot_display, 'atomic_json', lambda _, value: saved.append(value))
  for tick in (10., 10.1):
    stream.clock[0] = max(tick, stream.clock[0])
    stream.submit(tick + .4)
    stream.pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  assert report['completed_writes'] == 2
  assert report['panel_gap_count'] == 0, report['last_gap']
  assert report['last_write_mono'] == pytest.approx(10.1042)
  assert not rereads and len(chunks) == 4
  assert saved == ([{'updated': updated, 'mirror': 1}] if snapshot == 'fresh' else [])


@pytest.mark.parametrize('phase', ['entry', 'receiver_check', 'wake'])
def test_late_snapshot_retry_does_not_block_warning_or_recovery(stream, monkeypatch, tmp_path, phase):
  from contextlib import nullcontext
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '1')
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'waiting_frame', lambda *_a, **_kw: b'warning')
  stream.panel.start_h264_stream(4)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  previous = stream.clock[0]
  cutoff = hud.RENDER_TIMING['snapshot_retry_until']
  clock = stream.clock
  clock[0] = previous + .080
  scene = dict(updated=previous, session='s', hud_ncm_session='a' * 32, params={'IsOnroad': 'MQ=='})
  late_reads = []

  def missing(**kwargs):
    if clock[0] >= cutoff:
      late_reads.append(clock[0])
      clock[0] += .020  # Another reader holds the snapshot lock.
    return None

  def disconnected():
    if phase == 'receiver_check':
      clock[0] = cutoff + .005
    return False

  def sleep(delay):
    clock[0] += delay + (.010 if phase == 'wake' else 0.)

  wait = hud.wait_for_snapshot
  def retry(budget, **options):
    if phase == 'entry':
      clock[0] = cutoff + .005
    return wait(budget, clock=lambda: clock[0], sleep=sleep, **options)

  monkeypatch.setattr(hud, 'receiver_disconnected', disconnected)
  monkeypatch.setattr(hud, 'wait_for_snapshot', retry)
  monkeypatch.setattr(hud, 'read_snapshot', missing)
  capture = hud.guarded_capture(lambda: nullcontext((b'vehicle', 80, 32)), lambda: scene)
  for expected in (b'warning', b'vehicle'):
    with capture() as (pixels, width, height):
      assert pixels == expected
      stream.pipe.submit_rgba(pixels, width, height)
    # Explicit enable checks on USB chunks always run, even after the retry cutoff.
    monkeypatch.setattr(hud, 'read_snapshot', lambda **_kw: scene)
    clock[0] += .032
    stream.pipe._hud_access_unit(pixels)
    if expected == b'warning':
      interval = clock[0] - previous
      clock[0] += .064
  report = stream.trace.snapshot()
  assert interval == pytest.approx(.1412)
  assert not late_reads and report['panel_gap_count'] == 0
  assert report['completed_writes'] == 3 and report['vehicle_writes'] == 2


@pytest.mark.parametrize('next_picture', ['live', 'expired', 'closing'])
def test_brightness_flush_rechecks_fifo_after_usb_wait(stream, monkeypatch, next_picture):
  # The FIFO is empty after writing a warning. A fresh vehicle frame
  # arrives while the writer is waiting to send an ordinary brightness.
  panel, pipe, clock = stream.panel, stream.pipe, stream.clock
  panel.set_brightness(65)
  hud.RENDER_TIMING.update(display_mode='waiting_data', capture_mono=clock[0], frame_expires_mono=None)
  pipe.submit_rgba(b'warning', 80, 32)
  lock = panel._usb_lock

  class InterleavedLock:
    def __enter__(self):
      monkeypatch.setattr(panel, '_usb_lock', lock)
      clock[0] += .064
      if next_picture == 'closing':
        pipe._closing = True
      else:
        stream.submit(10.125 if next_picture == 'live' else 10.09)
      clock[0] += .032  # Encoding overlaps the wait for the USB lock.
      return lock.__enter__()

    def __exit__(self, *args):
      return lock.__exit__(*args)

  monkeypatch.setattr(pipe, '_record_h264_unit', lambda *_: monkeypatch.setattr(panel, '_usb_lock', InterleavedLock()))
  pipe._hud_access_unit(b'warning')
  monkeypatch.setattr(pipe, '_record_h264_unit', lambda *_: None)
  if next_picture == 'closing':
    assert [cmd for cmd, _, _ in stream.writes] == [121, 121]
    return
  pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert ends[1] - ends[0] == pytest.approx(.1002)
  assert report['panel_gap_count'] == 0 and report['vehicle_writes'] == int(next_picture == 'live')
  assert report['encoder_expired_count'] == int(next_picture == 'expired')
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121, 121, 10, 14]
  assert panel.brightness == 65


@pytest.mark.parametrize('mode', ['waiting_data', 'vehicle'])
@pytest.mark.parametrize('delay', ['status', 'stdout', 'broken_pipe'])
def test_input_transition_io_cannot_delay_or_cancel_submission(stream, monkeypatch, tmp_path, mode, delay):
  from contextlib import nullcontext
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'waiting_frame', lambda *_a, **_kw: b'warning')
  scene, records, sent = [None], [], []
  monkeypatch.setattr(hud, 'read_snapshot', lambda **_kw: scene[0])
  monkeypatch.setattr(stream.pipe, '_write_dump', sent.append)

  def record(path, event):
    assert path.name == 'hud-input.json'
    records.append(event)
    if event['mode'] == mode and delay == 'status':
      stream.clock[0] += .060

  def log(*_args, **_kw):
    if records[-1]['mode'] == mode:
      if delay == 'broken_pipe':
        raise BrokenPipeError
      if delay == 'stdout':
        stream.clock[0] += .060

  monkeypatch.setattr(hud, 'atomic_json', record)
  monkeypatch.setattr(hud, 'print', log, raising=False)
  render = hud.guarded_capture(lambda: nullcontext((b'vehicle', 80, 32)))
  recovered = mode == 'vehicle'
  for index, live in enumerate((not recovered, recovered, recovered)):
    tick = 10. + index * .1
    assert stream.clock[0] <= tick
    stream.clock[0] = tick
    # 60 ms left before the live scene expires, no renewal by the encoder.
    scene[0] = dict(updated=tick - .44, session='a', params={'IsOnroad': 'MQ=='}) if live else None
    with render() as frame:
      stream.pipe.submit_rgba(*frame)
      stream.clock[0] += .032
      stream.pipe._hud_access_unit(frame[0])
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert [b - a for a, b in zip(ends, ends[1:], strict=False)] == pytest.approx([.100, .100])
  assert sent == ([b'warning', b'vehicle', b'vehicle'] if recovered else [b'vehicle', b'warning', b'warning'])
  assert [event['updated'] for event in records] == [10., 10.1]
  assert records[-1]['mode'] == mode and records[-1]['last_gap']['event'] == 'snapshot_expired'
  assert stream.trace.snapshot()['panel_gap_count'] == stream.pipe.hud_expired_frames == 0


def test_input_transition_logs_after_release_without_masking_submit_failure(stream, monkeypatch, tmp_path):
  from contextlib import contextmanager
  events = []
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: dict(updated=10., session='s'))

  @contextmanager
  def capture():
    try:
      yield b'vehicle', 80, 32
    finally:
      events.append('released')

  def closed(*_args, **_kwargs):
    events.append('closed')
    raise ValueError('I/O operation on closed file')

  monkeypatch.setattr(hud, 'atomic_json', lambda _, event: events.append(event['mode']))
  monkeypatch.setattr(hud, 'print', closed, raising=False)
  with pytest.raises(RuntimeError, match='encoder error'), hud.guarded_capture(capture)():
    raise RuntimeError('encoder error')
  assert events == ['released', 'vehicle', 'closed']


@pytest.mark.parametrize('phase', ['fifo', 'usb'])
def test_expiry_diagnostics_yield_to_neutral_idr(stream, monkeypatch, phase):
  # Hold the trace writer after an expiry. Neither the rejected pixels nor
  # this optional work may stand between the warning and the panel.
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'initial')
  stream.clock[0] = 10.1
  stream.submit(10.1 if phase == 'fifo' else 10.101)
  saved = []
  encoded = stream.trace.encoded

  def contended(**kwargs):
    if kwargs['expired']:
      stream.clock[0] += .060
    encoded(**kwargs)

  monkeypatch.setattr(stream.trace, 'encoded', contended)
  monkeypatch.setattr(hud, 'atomic_json', lambda path, value: saved.append((path.name, value)))
  stream.panel.next_status = 0.
  chunks = []
  send = stream.pipe._send_h264_chunk

  def record(chunk, *args, **kwargs):
    send(chunk, *args, **kwargs)
    chunks.append(chunk)

  monkeypatch.setattr(stream.pipe, '_send_h264_chunk', record)
  stream.pipe._hud_access_unit(b'expired')
  stream.clock[0] = max(stream.clock[0], 10.2)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'resumed')
  assert chunks == [b'neut', b'ral', b'resu', b'med']
  first, warning, resumed = [stream.writes[i][2] for i in (1, 3, 5)]
  drain = .002 if phase == 'usb' else 0.
  assert (warning - first, resumed - warning) == pytest.approx((.1 + drain, .1 - drain))
  status = dict(saved)['hud-status.json']
  assert status['updated'] == pytest.approx(warning)
  assert 'pending_encoder_expiry' not in status
  trace = status['hud_pipeline_trace']
  assert trace['encoder_expired_count'] == 1 and trace['panel_gap_count'] == 0
  assert trace['completed_writes'] == 2 and trace['vehicle_writes'] == 1
  assert [e['kind'] for e in trace['events']][-2:] == ['encoder_expired', 'panel_content_changed']
  assert trace['events'][-2]['at_mono'] == pytest.approx(10.1 + drain)
  report = stream.trace.snapshot()
  assert report['encoder_expired_count'] == 1 and report['vehicle_writes'] == 2
  assert report['panel_gap_count'] == 0


@pytest.mark.parametrize('failure', ['panel', 'neutral', 'disabled'])
def test_failed_neutral_keeps_expiry_without_false_write(stream, monkeypatch, failure):
  if failure == 'panel':
    stream.panel._ep_out.write = lambda *_: 0
    expected = hud.hud_events.PanelFailure
  elif failure == 'neutral':
    stream.pipe._safe_idr = None
    expected = RuntimeError
  else:
    monkeypatch.setattr(hud, 'read_snapshot', lambda: {'params': {}})
    expected = SystemExit
  stream.submit(10.)
  with pytest.raises(expected):
    stream.pipe._hud_access_unit(b'expired')
  report = stream.trace.snapshot()
  assert report['encoder_expired_count'] == 1
  assert report['completed_writes'] == report['encoder_sent_count'] == 0
  assert 'pending_encoder_expiry' not in hud.RENDER_TIMING


def test_steady_vehicle_trace_wait_overlaps_encoding(stream, monkeypatch, tmp_path):
  from contextlib import nullcontext
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  scene = {'session': 's', 'params': {'IsOnroad': 'MQ=='}}
  monkeypatch.setattr(hud, 'read_snapshot', lambda: scene)
  render = hud.guarded_capture(lambda: nullcontext((b'vehicle', 80, 32)))
  record = stream.trace.input
  samples = []

  def delayed(*args, **kwargs):
    samples.append(kwargs['now'])
    if len(samples) == 2:
      stream.clock[0] += .060  # Previous writer holds the diagnostic lock.
    record(*args, **kwargs)

  monkeypatch.setattr(stream.trace, 'input', delayed)
  for tick in (10., 10.1, 10.2):
    stream.clock[0] = tick
    scene['updated'] = tick - .42
    with render() as frame:
      stream.pipe.submit_rgba(*frame)
      ready = stream.clock[0] + .032
    # Neither the reader nor FFmpeg can complete before its respective wait.
    stream.clock[0] = max(stream.clock[0], ready)
    stream.pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert [b - a for a, b in zip(ends, ends[1:], strict=False)] == pytest.approx([.128, .072])
  assert samples == [10., 10.1, 10.2]
  assert report['vehicle_writes'] == 3 and report['panel_gap_count'] == stream.pipe.hud_expired_frames == 0
  assert [e['kind'] for e in report['events']].count('input_mode') == 1


@pytest.mark.parametrize('target', [65, 35])
@pytest.mark.parametrize('next_picture', ['vehicle', 'expired', 'warning', 'stalled'])
def test_pending_brightness_repoll_after_completed_picture(stream, monkeypatch, target, next_picture):
  panel, pipe, clock = stream.panel, stream.pipe, stream.clock
  panel.set_brightness(65)
  stream.submit(10.5)

  def repoll(*args):
    # The producer has selected the next scene but has not submitted it.
    # The original setting is still pending in this picture's diagnostics.
    clock[0] = 10.1
    panel.set_brightness(target)
    clock[0] = 10.105 if next_picture == 'stalled' else 10.104

  monkeypatch.setattr(pipe, '_record_h264_unit', repoll)
  pipe._hud_access_unit(b'initial')
  monkeypatch.setattr(pipe, '_record_h264_unit', lambda *_: None)
  if next_picture == 'stalled':
    # No new tick from the second poll. The first write finished at 10.0042.
    assert panel.brightness == target and [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14]
    return
  expiry = {'vehicle': 10.15, 'expired': 10.13, 'warning': None}[next_picture]
  hud.RENDER_TIMING.update(display_mode='waiting_data' if expiry is None else 'vehicle',
                           capture_mono=10.107, frame_expires_mono=expiry)
  pipe.submit_rgba(b'pixels', 80, 32)
  clock[0] = max(clock[0], 10.139)
  pipe._hud_access_unit(b'new frame')
  report = stream.trace.snapshot()
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert ends[1] - ends[0] == pytest.approx(.139), report
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121, 121, 10, 14]
  assert report['panel_gap_count'] == 0 and report['vehicle_writes'] == 1 + int(next_picture == 'vehicle')
  assert report['encoder_expired_count'] == int(next_picture == 'expired')
  assert panel.brightness == target


@pytest.mark.parametrize('next_picture', ['vehicle', 'warning', 'expired', 'stalled', 'stalled_poll'])
def test_completed_frame_cannot_flush_the_next_render_poll(stream, monkeypatch, next_picture):
  panel, pipe, clock = stream.panel, stream.pipe, stream.clock
  stream.submit(10.5)

  def next_poll(*args):
    # The display finished at 10.0042. While the reader is still updating
    # diagnostics, the cluster polls brightness before the next capture.
    clock[0] = 10.1
    panel.set_brightness(65)
    clock[0] += .101 if next_picture == 'stalled' else .004

  monkeypatch.setattr(pipe, '_record_h264_unit', next_poll)
  pipe._hud_access_unit(b'initial')
  monkeypatch.setattr(pipe, '_record_h264_unit', lambda *_: None)
  if next_picture.startswith('stalled'):
    if next_picture == 'stalled_poll':
      assert panel.brightness == 80
      clock[0] = 10.201
      panel.set_brightness(45)
    assert panel.brightness == (45 if next_picture == 'stalled_poll' else 65)
    assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 10, 14]
    return

  # Producer submits at 10.107 and FFmpeg needs 32 ms, concurrently
  # with any pending sync/brightness pair on the output thread.
  mode = 'waiting_data' if next_picture == 'warning' else 'vehicle'
  expiry = {'vehicle': 10.15, 'expired': 10.13, 'warning': None}[next_picture]
  hud.RENDER_TIMING.update(display_mode=mode, capture_mono=10.107, frame_expires_mono=expiry)
  pipe.submit_rgba(b'pixels', 80, 32)
  clock[0] = max(clock[0], 10.139)
  pipe._hud_access_unit(b'new frame')
  state = stream.trace.snapshot()
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert ends[1] - ends[0] == pytest.approx(.139)
  assert [cmd for cmd, _, _ in stream.writes] == [121, 121, 121, 121, 10, 14]
  assert state['panel_gap_count'] == 0 and state['vehicle_writes'] == 1 + int(next_picture == 'vehicle')
  assert state['encoder_expired_count'] == int(next_picture == 'expired')
  assert panel.brightness == 65


@pytest.mark.parametrize('age', [.20, .42])
def test_recovered_snapshot_trace_does_not_hold_up_steady_vehicle(stream, monkeypatch, tmp_path, age):
  from contextlib import nullcontext
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  scene = {'session': 's', 'hud_ncm_session': 'n', 'params': {'IsOnroad': 'MQ=='}}
  monkeypatch.setattr(hud, 'read_snapshot', lambda **kw: None if kw and stream.clock[0] == 10.1 else scene)
  monkeypatch.setattr(hud, 'wait_for_snapshot', lambda *a, **kw: scene.copy())
  render = hud.guarded_capture(lambda: nullcontext((b'vehicle', 80, 32)), lambda: scene)
  record = stream.trace.event

  def delayed(kind, **kw):
    if kind == 'render_snapshot_recheck':
      stream.clock[0] += .060
    return record(kind, **kw)

  monkeypatch.setattr(stream.trace, 'event', delayed)
  for tick in (10., 10.1, 10.2):
    stream.clock[0] = tick
    scene['updated'] = tick - age
    with render() as frame:
      stream.pipe.submit_rgba(*frame)
      ready = stream.clock[0] + .032
    stream.clock[0] = max(stream.clock[0], ready)
    stream.pipe._hud_access_unit(b'vehicle')
  report = stream.trace.snapshot()
  retry, = [e for e in report['events'] if e['kind'] == 'render_snapshot_recheck']
  assert retry['at_mono'] == 10.1 and retry['remaining_s'] == pytest.approx(.5 - age)
  ends = [at for cmd, _, at in stream.writes if cmd == 121][1::2]
  assert [b - a for a, b in zip(ends, ends[1:], strict=False)] == pytest.approx([.128, .072])
  assert report['vehicle_writes'] == 3 and report['panel_gap_count'] == stream.pipe.hud_expired_frames == 0


@pytest.mark.parametrize('mode', [0, 1])
def test_same_mirror_does_not_delay_next_picture(stream, monkeypatch, tmp_path, mode):
  from openpilot.tools.jetson import boot_display
  settings = tmp_path / 'panel-settings.json'
  monkeypatch.setattr(boot_display, 'MIRROR', settings)
  write = boot_display.atomic_json
  write(settings, dict(updated=9.5, mirror=mode))
  def slow(path, value):
    stream.clock[0] += .160
    write(path, value)

  monkeypatch.setattr(boot_display, 'atomic_json', slow)
  monkeypatch.setattr(hud, 'atomic_json', lambda *_: None)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: dict(updated=9.95, params={'IsOnroad': 'MQ==', 'ClusterHudMirror': ('MA==', 'MQ==')[mode]}))
  stream.panel.next_status = 0.
  for tick in (10., 10.1):
    stream.clock[0] = max(stream.clock[0], tick)
    stream.submit(tick + .5)
    stream.pipe._hud_access_unit(b'vehicle')
  gap = stream.writes[-1][2] - stream.writes[1][2]
  assert gap == pytest.approx(.100)
  assert stream.trace.snapshot()['panel_gap_count'] == 0


@pytest.mark.parametrize('old', [None, b'{}', b'invalid', b'{"updated":9,"mirror":true}', b'{"updated":9,"mirror":0}'])
def test_mirror_replaces_missing_damaged_or_changed_setting(monkeypatch, tmp_path, old):
  from openpilot.tools.jetson import boot_display
  settings = tmp_path / 'panel-settings.json'
  monkeypatch.setattr(boot_display, 'MIRROR', settings)
  if old:
    settings.write_bytes(old)
  assert boot_display.remember_mirror(dict(updated=10., params={'ClusterHudMirror': 'MQ=='})) == 1
  assert boot_display.read_fresh(settings, float('inf'), now=10.) == dict(updated=10., mirror=1)


@pytest.mark.parametrize('stream', ['supervised'], indirect=True)
def test_supervised_trace_copy_does_not_delay_the_next_frame(stream, monkeypatch):
  records = {}
  def slow_diagnostic(path, value):
    records[path.name] = value
    if path.name == 'hud-pipeline-trace.json':
      stream.clock[0] += .160

  monkeypatch.setattr(hud, 'atomic_json', slow_diagnostic)
  stream.panel.next_status = 0.
  for tick in (10., 10.1):
    stream.clock[0] = max(stream.clock[0], tick)
    stream.submit(tick + .5)
    stream.pipe._hud_access_unit(b'vehicle')
  assert stream.writes[3][2] - stream.writes[1][2] == pytest.approx(.1)
  assert stream.trace.snapshot()['panel_gap_count'] == 0
  assert list(records) == ['hud-status.json']
  assert records['hud-status.json']['hud_pipeline_trace']['completed_writes'] == 1


@pytest.mark.parametrize('stream', [False, True, 'supervised'], indirect=True)
def test_management_trace_preserves_panel_timestamp(stream, monkeypatch, tmp_path):
  import os
  from openpilot.tools.jetson import manage, supervisor
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(supervisor, 'RUNTIME', tmp_path)
  child = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
  command = ['--supervised-trace'] if stream.native == 'supervised' else []
  owner = supervisor.RendererSupervisor(command, lambda: True, lambda: stream.clock[0], lambda *_a, **_kw: child)
  owner.tick()
  stream.panel.next_status = 0.
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  sent = stream.writes[-1][2]
  path = tmp_path / 'hud-pipeline-trace.json'
  assert path.exists() == (not command)
  stream.clock[0] += .25
  assert owner.tick()['last_successful_panel_mono'] == sent
  result = manage.read_hud_trace(path)
  assert result['ok'] and result['trace_age_s'] == .25
  trace = result['hud_pipeline_trace']
  assert trace['updated'] == trace['last_write_mono'] == sent
  assert trace['vehicle_writes'] == trace['completed_writes'] == 1


@pytest.mark.parametrize('stream', ['supervised'], indirect=True)
@pytest.mark.parametrize('fault', ['missing', 'changed', 'read', 'stale', 'future', 'newer', 'invalid', 'lost_child'])
def test_supervised_mirror_io_never_holds_the_usb_writer(stream, monkeypatch, tmp_path, fault):
  import os
  from openpilot.tools.jetson import boot_display, supervisor
  for module in (hud, supervisor):
    monkeypatch.setattr(module, 'RUNTIME', tmp_path)
  path = tmp_path / 'panel-settings.json'
  monkeypatch.setattr(boot_display, 'MIRROR', path)
  if fault in ('changed', 'read', 'newer'):
    boot_display.atomic_json(path, dict(updated=10.07 if fault == 'newer' else 9., mirror=int(fault == 'read')))
  save, read = boot_display.atomic_json, boot_display.read_fresh
  def slow_write(*args):
    stream.clock[0] += .160
    save(*args)
  def slow_read(*args):
    if fault == 'read':
      stream.clock[0] += .160
    return read(*args)
  monkeypatch.setattr(boot_display, 'atomic_json', slow_write)
  monkeypatch.setattr(boot_display, 'read_fresh', slow_read)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: dict(updated=9.95, params={'IsOnroad': 'MQ==', 'ClusterHudMirror': 'MQ=='}))
  child = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
  owner = supervisor.RendererSupervisor(['--supervised-trace'], lambda: True, lambda: stream.clock[0], lambda *_a, **_kw: child)
  owner.tick()
  stream.panel.next_status = 0.
  for tick in (10., 10.1):
    stream.clock[0] = max(stream.clock[0], tick)
    stream.submit(tick + .5)
    stream.pipe._hud_access_unit(b'vehicle')
  gap = stream.writes[3][2] - stream.writes[1][2]
  assert gap == pytest.approx(.1) and stream.trace.snapshot()['panel_gap_count'] == 0
  heartbeat = tmp_path / 'hud-status.json'
  panel = read(heartbeat, 2., stream.clock[0])
  assert panel['boot_mirror'] == {'updated': 9.95, 'mirror': 1} and 'params' not in panel
  if fault in ('stale', 'future'):
    panel['boot_mirror']['updated'] = 9.5 if fault == 'stale' else 10.01
  if fault == 'lost_child':
    panel['pid'] += 1
  if fault == 'invalid':
    panel['boot_mirror']['mirror'] = True
  save(heartbeat, panel)
  owner.tick()
  result = read(path, 2., stream.clock[0])
  if fault in ('stale', 'future', 'invalid', 'lost_child'):
    assert result is None
  elif fault == 'newer':
    assert result == dict(updated=10.07, mirror=0)
  else:
    assert result == dict(updated=9. if fault == 'read' else 9.95, mirror=1)


@pytest.mark.parametrize('latest', ['enabled', 'disabled', 'missing', 'corrupt'])
def test_panel_never_waits_for_an_older_scene_read(stream, monkeypatch, tmp_path, latest):
  from concurrent.futures import ThreadPoolExecutor
  from threading import Event
  from openpilot.tools.jetson import snapshot, state

  clock = stream.clock
  path = tmp_path / 'hud.json'
  reader = snapshot.CachedSnapshotReader()
  monkeypatch.setattr(snapshot, 'SNAPSHOT', path)
  monkeypatch.setattr(hud, 'read_snapshot', reader.read)

  def publish(on):
    state.atomic_json(path, dict(version=1, updated=clock[0], sent=clock[0], params={'IsOnroad': snapshot.encode(on)},
                                 events={}, mono={}, received={}, valid={}, alive={}, cameras={}))

  publish(True)
  stream.submit(10.5)
  stream.pipe._hud_access_unit(b'vehicle')
  clock[0] = 10.05
  blocked, resume = Event(), Event()

  def paused_read(*args, **kwargs):
    value = state.read_fresh(*args, **kwargs)
    if not blocked.is_set():
      blocked.set()
      assert resume.wait(4)
    return value

  monkeypatch.setattr(snapshot, 'read_fresh', paused_read)
  with ThreadPoolExecutor(max_workers=2) as pool:
    scene = pool.submit(reader.read, refresh_after=clock[0])
    try:
      assert blocked.wait(2)
      clock[0] = 10.1
      if latest == 'missing':
        path.unlink()
      elif latest == 'corrupt':
        path.write_bytes(b'{')
      else:
        publish(latest == 'enabled')
      stream.submit(10.5)
      frame = pool.submit(stream.pipe._hud_access_unit, b'vehicle')
      if latest == 'disabled':
        with pytest.raises(SystemExit):
          frame.result(timeout=1)
        assert len(stream.writes) == 2
      else:
        frame.result(timeout=1)
        assert stream.writes[3][2] - stream.writes[1][2] == pytest.approx(.1)
        assert stream.trace.snapshot()['panel_gap_count'] == 0
    finally:
      resume.set()
    current = reader.read()
    assert scene.result(timeout=1) is current
    if latest in ('missing', 'corrupt'):
      assert current is None
    else:
      assert current['updated'] == 10.1 and hud.hud_requested(current) == (latest == 'enabled')


@pytest.mark.parametrize('stream', ['supervised'], indirect=True)
@pytest.mark.parametrize('fault', ['slow', 'io'])
def test_supervised_heartbeat_does_not_delay_usb_or_renew_lease(stream, monkeypatch, tmp_path, fault):
  import threading
  entered, release, saved = threading.Event(), threading.Event(), threading.Event()
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  usb, records = threading.get_ident(), []

  def blocked(path, value):
    assert path.suffix == '.pending'
    if not records:
      entered.set()
      if threading.get_ident() == usb:
        stream.clock[0] += .160
      else:
        assert release.wait(3)
    records.append((value['updated'], value['hud_pipeline_trace']['completed_writes']))
    if len(records) == 1 and fault == 'io':
      raise OSError
    if len(records) == 2:
      saved.set()

  monkeypatch.setattr(hud, 'atomic_json', blocked)
  stream.panel.next_status = 0.
  with hud._heartbeat_session():
    try:
      for tick in (10., 10.1, 10.6, 11.2):
        stream.clock[0] = max(stream.clock[0], tick)
        stream.submit(tick + .5)
        stream.pipe._hud_access_unit(b'vehicle')
        if tick == 10.:
          assert entered.wait(3)
        if tick == 10.1:
          assert stream.writes[3][2] - stream.writes[1][2] == pytest.approx(.1)
          assert stream.trace.snapshot()['panel_gap_count'] == 0
    finally:
      release.set()
    assert saved.wait(3)
  assert records == [(stream.writes[i][2], n) for i, n in ((1, 1), (7, 4))]


def test_heartbeat_disconnect_discards_pending_and_clears_active_write(monkeypatch, tmp_path):
  import threading

  entered, release, written = threading.Event(), threading.Event(), threading.Event()
  path = tmp_path / 'hud-status.json'
  saved = []
  original = hud.atomic_json

  def slow(output, value):
    entered.set()
    assert release.wait(3)
    saved.append(value['history'])
    original(output, value)
    if value['history'] == [4]:
      written.set()

  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'atomic_json', slow)
  monkeypatch.setattr(hud.time, 'monotonic', lambda: 10.)
  original(path, {'updated': 8.})
  params = hud.DisplayParams()
  with hud._heartbeat_session():
    first = {'updated': 9., 'history': [1]}
    hud.DisplayParams.heartbeat(first)
    try:
      assert entered.wait(3)
      first['history'].append(2)
      hud.DisplayParams.heartbeat(first)
      params.put_bool_nonblocking('ClusterHudConnected', False)
      assert not path.exists()
      params.put_bool_nonblocking('ClusterHudConnected', True)
      hud.DisplayParams.heartbeat({'updated': 10., 'history': [3]})
      hud.DisplayParams.heartbeat({'updated': 10.1, 'history': [4]})
    finally:
      release.set()
    assert written.wait(3)
    params.put_bool_nonblocking('ClusterHudConnected', False)
  assert saved == [[1], [4]] and hud.DisplayParams.heartbeat is None and not list(tmp_path.iterdir())


def test_heartbeat_thread_unavailable_keeps_original_writer(monkeypatch):
  import threading
  def fail(*_):
    raise RuntimeError
  monkeypatch.setattr(threading.Thread, 'start', fail)
  with hud._heartbeat_session():
    assert hud.DisplayParams.heartbeat is None


def test_heartbeat_snapshot_failure_recovers_at_original_completion(monkeypatch, tmp_path):
  import threading

  class Invalid:
    def __deepcopy__(self, memo):
      raise MemoryError

  path = tmp_path / 'hud-status.json'
  ready = threading.Event()
  rename = hud.os.replace
  def observe(source, dest):
    rename(source, dest)
    if dest == path:
      ready.set()

  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud.os, 'replace', observe)
  value = {'updated': 7.5, 'last_panel_send_mono': 7.5, 'physical_hud_verified': False}
  with hud._heartbeat_session():
    hud.DisplayParams.heartbeat({'updated': 7., 'invalid': Invalid()})
    hud.DisplayParams.heartbeat(value)
    assert ready.wait(3)
    assert hud.read_fresh(path, 2., now=8.) == value
    assert hud.read_fresh(path, 2., now=10.) is None
  assert list(tmp_path.iterdir()) == [path]
