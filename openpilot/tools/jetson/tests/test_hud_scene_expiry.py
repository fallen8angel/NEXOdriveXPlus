"""Use the real file reader, scene adapter and encoder FIFO without USB hardware."""
from contextlib import contextmanager

import pytest

from openpilot.cereal import log
from openpilot.tools.jetson import hud, hud_encoder, snapshot
from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace
from openpilot.tools.jetson.state import atomic_json


def packet(updated, speed):
  sent = updated - 90.
  event = log.Event.new_message(logMonoTime=int(sent * 1e9), valid=True)
  event.init('carState')
  event.carState.vEgo = speed
  return dict(version=1, session='a' * 32, sent=sent, updated=updated, events={'carState': snapshot.encode(event.to_bytes())},
              params={}, cameras={}, mono={'carState': event.logMonoTime}, received={'carState': sent},
              valid={'carState': True}, alive={'carState': True})


@pytest.fixture
def scene(monkeypatch, tmp_path):
  clock = [100.]
  trace = HudPipelineTrace()
  monkeypatch.setattr(hud.time, 'monotonic', lambda: clock[0])
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  monkeypatch.setattr(hud, '_vehicle_source', None)
  monkeypatch.setattr(hud, '_scene_snapshot', None)
  monkeypatch.setattr(hud, 'HUD_TRACE', trace)
  monkeypatch.setattr(hud_encoder, 'HUD_TRACE', trace)
  monkeypatch.setattr(snapshot, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(snapshot, '_SNAPSHOT_READER', snapshot.CachedSnapshotReader())
  monkeypatch.setattr(hud, 'wait_for_snapshot', lambda *_a, **_kw: pytest.fail('unexpected wait'))
  return clock, hud.RemoteSubMaster(['carState', 'radarState']), trace


class Encoder:
  chunk_size = 1024

  def __init__(self):
    self.sent = []

  def check_error(self):
    pass

  def submit_rgba(self, pixels, width, height):
    pass

  def _packetize_h264_for_usb(self, raw, size):
    return [raw]

  def _write_dump(self, raw):
    pass

  def _record_h264_unit(self, *args):
    pass

  def _send_h264_chunk(self, raw, *args, **kwargs):
    self.sent.append(raw)


@pytest.mark.parametrize('delay', [.007, .030])
@pytest.mark.parametrize('next_hello', ['b', 'c', None])
def test_capture_rechecks_receiver_hello_even_inside_scene_cache(scene, delay, next_hello):
  clock, sm, _ = scene
  old = dict(packet(99.9, 1), hud_ncm_session='b'*32)
  atomic_json(snapshot.SNAPSHOT, old)
  sm.update()
  assert sm['carState'].vEgo == 1

  @contextmanager
  def capture():
    new = packet(100., 2)  # Same Comma producer across a Jetson reconnect.
    if next_hello:
      new['hud_ncm_session'] = next_hello*32
    atomic_json(snapshot.SNAPSHOT, new)
    clock[0] += delay
    yield b'vehicle', 320, 80

  with hud.guarded_capture(capture, lambda: hud._vehicle_source)() as (data, _, _):
    assert (data == b'vehicle') is (next_hello == 'b')
    if next_hello == 'b':
      assert hud.RENDER_TIMING['frame_expires_mono'] == old['updated'] + .5
    else:
      assert hud.RENDER_TIMING['frame_expires_mono'] is None
      assert hud.RENDER_TIMING['input_gap']['reason'] == 'receiver_session_changed'
      assert 'hud_ncm_session' not in hud.RENDER_TIMING['input_gap']['source']


@pytest.mark.parametrize('after', [.015, .045, .105])
def test_scheduled_retry_sees_replacement_without_an_extra_poll(monkeypatch, tmp_path, after):
  clock = [100.]
  monkeypatch.setattr(hud.time, 'monotonic', lambda: clock[0])
  monkeypatch.setattr(snapshot, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(snapshot, '_SNAPSHOT_READER', snapshot.CachedSnapshotReader())

  def sleep(dt):
    clock[0] += dt
    if clock[0] >= 100. + after - 1e-8:
      atomic_json(snapshot.SNAPSHOT, packet(clock[0], 1))

  assert hud.wait_for_snapshot(.12, clock=lambda: clock[0], sleep=sleep, interval=.015)
  assert clock[0] - 100. == pytest.approx(after)


@pytest.mark.parametrize('replacement,age_ms,wait_ms,expired', [
  ('before', 450, 31.89, False), ('during', 450, 31.89, True),
  ('none', 430, 32.21, False), ('none', 450, 30., True),
])
def test_scene_uses_replacement_only_before_decoding_and_keeps_absolute_deadline(scene, replacement, age_ms, wait_ms, expired):
  clock, sm, trace = scene
  old, new = packet(100. - age_ms / 1000, 1), packet(99.98, 2)
  clock[0] = 99.99
  atomic_json(snapshot.SNAPSHOT, old)
  assert hud.read_snapshot() == old  # A params/USB read fills the 20 ms cache.
  clock[0] = 100.
  if replacement == 'before':
    atomic_json(snapshot.SNAPSHOT, new)
  sm.update()
  consumed = new if replacement == 'before' else old
  assert hud._scene_snapshot == consumed
  assert sm['carState'].vEgo == (2 if replacement == 'before' else 1)

  @contextmanager
  def capture():
    if replacement == 'during':
      atomic_json(snapshot.SNAPSHOT, new)
    clock[0] = 100.02
    yield b'vehicle', 80, 32

  pipeline = hud_encoder.pipeline_class(Encoder, hud.RENDER_TIMING)()
  with hud.guarded_capture(capture, lambda: hud._vehicle_source)() as frame:
    assert frame[0] == b'vehicle'
    assert hud.RENDER_TIMING['frame_expires_mono'] == consumed['updated'] + .5
    pipeline.submit_rgba(*frame)
  pipeline._hud_access_unit(b'neutral')
  # The next capture may have overwritten shared timing before FFmpeg returns.
  hud.RENDER_TIMING.update(render_ms=1., capture_mono=100.03, frame_expires_mono=100.52)
  clock[0] = 100.02 + wait_ms / 1000
  pipeline._hud_access_unit(b'vehicle')
  assert pipeline.sent == [b'neutral' if expired else b'vehicle']
  report = trace.snapshot()
  assert report['encoder_expired_count'] == int(expired)
  if expired:
    event, = [e for e in report['events'] if e['kind'] == 'encoder_expired']
    assert event['source_age_ms'] == age_ms + 20
    assert event['render_ms'] == 20. and event['wait_ms'] == wait_ms
    assert event['lease_remaining_s'] <= 0


@pytest.mark.parametrize('bad', ['missing', 'future', 'expired', 'invalid'])
def test_cached_scene_does_not_hide_a_failed_or_invalid_replacement(scene, bad):
  clock, sm, _ = scene
  atomic_json(snapshot.SNAPSHOT, packet(99.55, 1))
  assert hud.read_snapshot()
  clock[0] += .01
  if bad == 'missing':
    snapshot.SNAPSHOT.unlink()
  else:
    value = packet({'future': 100.02, 'expired': 99.5, 'invalid': 100.}[bad], 2)
    if bad == 'invalid':
      value['version'] = 9
    atomic_json(snapshot.SNAPSHOT, value)
  sm.update()
  assert hud._scene_snapshot is hud._vehicle_source is None
  assert not any(sm.alive.values()) and not any(sm.valid.values())


@pytest.mark.parametrize('age_ms,warm,expected_reads', [(100, True, 1), (450, False, 1), (450, True, 2)])
def test_scene_refresh_does_not_poll_or_reread_cold_or_recent_input(scene, monkeypatch, age_ms, warm, expected_reads):
  clock, sm, _ = scene
  reads = []
  read = snapshot.read_fresh

  def counted(*args, **kwargs):
    reads.append(clock[0])
    return read(*args, **kwargs)

  monkeypatch.setattr(snapshot, 'read_fresh', counted)
  original = packet(100. - age_ms / 1000, 1)
  atomic_json(snapshot.SNAPSHOT, original)
  if warm:
    assert hud.read_snapshot() == original
  clock[0] += .01
  sm.update()
  assert hud.read_snapshot() == hud._scene_snapshot == original
  assert len(reads) == expected_reads
