from contextlib import contextmanager
from functools import partial
from threading import Event
from types import SimpleNamespace as NS
import weakref

from PIL import Image
import pytest

from openpilot.tools.jetson import hud_ignition as ignition
from openpilot.tools.jetson.startup_animation import ASSET, StartupAnimation, claim, decode, eligible


def snapshot(cycle='a' * 32, **kw):
  return {'hud_ncm_session': cycle, 'hud_startup': dict(on=True, cycle=cycle, age=3., safe=True, **kw)}


def player(tmp_path, now, **kw):
  p = StartupAnimation(claim_cycle=partial(claim, path=tmp_path / 'claims.db'), clock=lambda: now[0], **kw)
  try:
    p.future.result(timeout=5)
  except Exception:
    pass
  return p


FRAME = (Image.new('RGBA', (320, 80), '#263b44').tobytes(), 320, 80)


def test_real_gif_preserves_nine_frames_and_original_timing():
  frames, ends = decode()
  assert len(frames) == 9 and frames[0].size == (553, 309)
  assert ends[-1] == pytest.approx(2.07)
  elapsed = 0.
  with Image.open(ASSET) as source:
    for i, frame in enumerate(frames):
      source.seek(i)
      elapsed += source.info['duration'] / 1000
      assert ends[i] == pytest.approx(elapsed)
      assert frame.mode == 'RGBA' and frame.size == source.size
      assert frame.tobytes() == source.convert('RGBA').tobytes()
  # Decoder disposal and subsequent writes must not alias any other frame.
  pixels = [frame.getpixel((0, 0)) for frame in frames]
  for i, frame in enumerate(frames):
    frame.putpixel((0, 0), tuple(255 - v for v in pixels[i]))
    assert [later.getpixel((0, 0)) for later in frames[i+1:]] == pixels[i+1:]


def test_replaced_layer_released_before_allocating_next_one(tmp_path, monkeypatch):
  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  try:
    assert p.compose(FRAME, s, s) != FRAME
    previous, new = weakref.ref(p.cached), Image.new
    released = []
    def observe(*args, **kwargs):
      released.append(previous() is None)
      return new(*args, **kwargs)
    monkeypatch.setattr(Image, 'new', observe)
    now[0] = p.future.result()[1][0]
    assert p.compose(FRAME, s, s) != FRAME
    assert released and released[0]
  finally:
    p.close()


def test_wait_for_first_session_then_release_decoded_frames_after_fade(tmp_path):
  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  images = [weakref.ref(image) for image in p.future.result()[0]]
  assert p.compose(FRAME, None, None) == FRAME
  assert not p.finished and all(ref() is not None for ref in images)
  assert p.compose(FRAME, s, s) != FRAME
  now[0] = 2.38
  assert p.compose(FRAME, s, s) == FRAME
  assert p.finished and p.future is p.cached is None
  p.pool.shutdown()  # Only the test waits for the worker to drop its last reference.
  assert all(ref() is None for ref in images)
  p.close()
  p.close()
  assert p.compose(FRAME, s, s) == FRAME


def test_interrupt_does_not_wait_for_a_running_decoder(monkeypatch):
  started, release, done = Event(), Event(), Event()

  def blocked_decode(asset):
    started.set()
    release.wait(5)
    done.set()

  monkeypatch.setattr('openpilot.tools.jetson.startup_animation.decode', blocked_decode)
  p = StartupAnimation(claim_cycle=lambda _: True, boot=lambda: 'boot')
  try:
    assert started.wait(3)
    s = snapshot()
    assert p.compose(FRAME, s, s) == FRAME
    assert p.compose(FRAME, s, None) == FRAME
    assert p.finished and p.future is None and not done.is_set()
    assert p.compose(FRAME, s, s) == FRAME
  finally:
    release.set()
    p.close()
    p.pool.shutdown()


def test_observed_off_on_only_and_persistent_service_restarts(tmp_path):
  path = tmp_path / 'ignition.json'
  c = ignition.IgnitionCycles(path, 'boot1')
  assert c.observe(True, 1)['cycle'] is None  # startup is not ignition proof
  assert c.observe(False, 2) == {'on': False}
  c.observe(False, 3)
  first = c.observe(True, 4)['cycle']
  assert first
  assert ignition.IgnitionCycles(path, 'boot1').observe(True, 8)['cycle'] == first
  assert c.observe(None, 8) is None
  assert c.observe(True, 9)['cycle'] == first
  assert ignition.IgnitionCycles(path, 'boot2').observe(True, 2)['cycle'] is None
  c.observe(False, 10)
  c.observe(False, 11)
  assert c.observe(True, 12)['cycle'] != first


def test_unknown_gaps_and_short_off_do_not_rearm(tmp_path):
  c = ignition.IgnitionCycles(tmp_path / 'state', 'boot')
  c.observe(False, 0)
  c.observe(None, .5)
  c.observe(False, 2)
  assert c.observe(True, 2.5)['cycle'] is None
  c.observe(False, 3)
  c.observe(False, 4)
  token = c.observe(True, 5)['cycle']
  c.observe(False, 6)
  assert c.observe(True, 6.1)['cycle'] == token
  c.inhibit()  # driving/reverse/neutral permanently consumes this opportunity
  assert c.observe(True, 7)['cycle'] is None
  assert ignition.IgnitionCycles(c.path, 'boot').observe(True, 8)['cycle'] is None


def test_repeated_single_off_sample_does_not_rearm(tmp_path):
  c = ignition.IgnitionCycles(tmp_path / 'state', 'boot')
  c.observe(True, 1)
  for _ in range(20):
    c.observe(False, 2)
  assert c.observe(True, 3)['cycle'] is None


def test_corrupt_source_and_persistence_failure_fail_closed(tmp_path, monkeypatch):
  path = tmp_path / 'state'
  path.write_text('{broken')
  c = ignition.IgnitionCycles(path, 'boot')
  assert c.observe(True, 0)['cycle'] is None
  c.observe(False, 1)
  c.observe(False, 2)
  monkeypatch.setattr(ignition, 'durable_json', lambda *args: (_ for _ in ()).throw(OSError()))
  with pytest.raises(OSError):
    c.observe(True, 3)
  assert c.state == {'on': False}


def test_restart_usb_recovery_does_not_replay_and_new_cycle_does(tmp_path):
  now, s = [0.], snapshot()
  first = player(tmp_path, now)
  assert first.compose(FRAME, s, s) != FRAME
  first.close()  # crash, HUD restart, USB loss or service restart
  for _ in range(3):
    next_player = player(tmp_path, now)
    assert next_player.compose(FRAME, s, s) == FRAME
    assert next_player.finished and next_player.future is None
    next_player.close()
  next_player = player(tmp_path, now)
  s = snapshot('b' * 32)
  assert next_player.compose(FRAME, s, s) == FRAME
  next_player.close()
  next_player = player(tmp_path, now, boot=lambda: 'hud-boot:new')
  assert next_player.compose(FRAME, s, s) != FRAME
  next_player.close()


def test_claim_closes_database_handle_after_commit(tmp_path):
  path = tmp_path / 'played.db'
  assert claim('a'*32, path)
  assert not claim('a'*32, path)
  path.unlink()  # Windows rejects this if sqlite's connection is still open.


@pytest.mark.parametrize('cause', ['reverse', 'warning', 'gap', 'reconnect', 'motion', 'neutral', 'unknown'])
def test_priority_interrupt_is_immediate_and_permanent(tmp_path, cause):
  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  assert p.compose(FRAME, s, s) != FRAME
  current = snapshot()
  if cause == 'gap':
    current = None
  elif cause == 'reconnect':
    current = snapshot('b'*32)
  else:
    current['hud_startup']['safe'] = False
  assert p.compose(FRAME, s, current) == FRAME
  assert p.finished and p.future is p.cached is None
  assert p.compose(FRAME, s, s) == FRAME
  p.close()


def test_live_park_crossfade_no_black_frame_and_no_loop(tmp_path):
  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  p.compose(FRAME, s, s)
  now[0] = 2.07
  last = p.compose(FRAME, s, s)[0]
  now[0] = 2.22
  middle = p.compose(FRAME, s, s)[0]
  assert middle != last and middle != FRAME[0]
  assert max(middle) > 0
  now[0] = 2.38
  assert p.compose(FRAME, s, s) == FRAME
  now[0] = 3.
  assert p.compose(FRAME, s, s) == FRAME
  p.close()


@pytest.mark.parametrize('portrait, flip_x', [(False, False), (False, True), (True, False), (True, True)])
def test_orientation_matches_existing_transform(tmp_path, portrait, flip_x):
  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  expected = Image.frombytes('RGBA', (320, 80), p.compose(FRAME, s, s)[0])
  if flip_x:
    expected = expected.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
  if portrait:
    expected = expected.transpose(Image.Transpose.ROTATE_270)
  assert p.compose((FRAME[0], *expected.size), s, s, portrait=portrait, flip_x=flip_x) == (expected.tobytes(), *expected.size)
  p.close()


@pytest.mark.parametrize('bad', [b'broken', b'', b'GIF89a'])
def test_broken_asset_falls_through_to_normal_hud(tmp_path, bad):
  path = tmp_path / 'bad.gif'
  path.write_bytes(bad)
  p = player(tmp_path, [0.], asset=path)
  assert p.compose(FRAME, snapshot(), snapshot()) == FRAME
  assert p.finished and p.future is None
  p.close()


def test_claim_failure_and_late_join_skip_without_blocking_hud(tmp_path):
  s = snapshot()
  p = player(tmp_path, [0.])
  p.claim_cycle = lambda cycle: (_ for _ in ()).throw(OSError())
  assert p.compose(FRAME, s, s) == FRAME
  assert p.finished and p.future is None
  p.close()
  s['hud_startup']['age'] = 91.
  s.pop('hud_ncm_session')
  assert eligible(s) is None


def test_panda_unknown_empty_stale_is_not_off():
  class SM(dict):
    valid = {'pandaStates': True}
    alive = {'pandaStates': True}
    logMonoTime = {'pandaStates': 10_000_000_000}
  sm = SM(pandaStates=[])
  assert ignition.panda_ignition(sm, 10) is None
  sm['pandaStates'] = [NS(pandaType='unknown', ignitionLine=False, ignitionCan=False)]
  assert ignition.panda_ignition(sm, 10) is None
  sm['pandaStates'] = [NS(pandaType='tres', ignitionLine=True, ignitionCan=False)]
  assert ignition.panda_ignition(sm, 10) is True
  assert ignition.panda_ignition(sm, 12) is None


def test_metadata_safety_is_derived_from_actual_fresh_vehicle_messages(monkeypatch):
  class SM(dict):
    valid = dict(carState=True, selfdriveState=True)
    alive = valid.copy()
    logMonoTime = dict(carState=10_000_000_000, selfdriveState=10_000_000_000)
  sm = SM(carState=NS(canValid=True, canTimeout=False, standstill=True, vEgo=0., gearShifter='park',
                     leftBlinker=False, rightBlinker=False),
          selfdriveState=NS(alertText1='', alertText2='', alertSize='none', alertStatus='normal'))
  monkeypatch.setattr(ignition, 'read_fresh', lambda *args: dict(on=True, cycle='a'*32, age=2.))
  def read():
    return ignition.startup_metadata(sm, 10, nexo=True, park_enabled=True)
  assert read()['safe']
  for gear in ('drive', 'neutral', 'reverse', 'unknown'):
    sm['carState'].gearShifter = gear
    assert not read()['safe']
  sm['carState'].gearShifter = 'park'
  sm['selfdriveState'].alertText1 = 'collision warning'
  assert not read()['safe']
  sm['selfdriveState'].alertText1 = ''
  sm.logMonoTime['selfdriveState'] = 9_000_000_000
  assert not read()['safe']


def test_guard_cancels_on_stale_input(monkeypatch, tmp_path):
  from openpilot.tools.jetson import hud
  p = player(tmp_path, [0.])
  s = snapshot()
  p.compose(FRAME, s, s)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: None)
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  @contextmanager
  def capture():
    yield FRAME
  with hud.guarded_capture(capture, startup=p)() as result:
    assert result[1:] == FRAME[1:]
  assert p.cycle is None
  assert p.compose(FRAME, s, s) == FRAME
  p.close()


def test_receipt_cannot_renew_old_car_or_warning_messages():
  from openpilot.tools.jetson.hud import startup_input_fresh
  value = dict(sent=100.4, updated=10., mono=dict(carState=100_000_000_000, selfdriveState=100_000_000_000),
               valid=dict(carState=True, selfdriveState=True), alive=dict(carState=True, selfdriveState=True))
  assert startup_input_fresh(value, 10.05)
  assert not startup_input_fresh(value, 10.11)  # packet young, vehicle data expired
  value['mono']['carState'] = 100_400_000_000
  assert not startup_input_fresh(value, 10.11)  # warning still expired
  assert not startup_input_fresh({}, 10.)


def test_cold_boot_without_ignition_and_unsafe_first_frame(tmp_path):
  s = snapshot()
  s['hud_startup'].update(on=False, cycle=None, age=None)
  p = player(tmp_path, [0.])
  assert p.compose(FRAME, s, s) != FRAME
  p.close()
  s['hud_startup']['safe'] = False
  p = player(tmp_path, [0.], boot=lambda: 'second')
  assert p.compose(FRAME, s, s) == FRAME
  p.close()
  s['hud_startup']['safe'] = True
  p = player(tmp_path, [0.], boot=lambda: 'second')
  assert p.compose(FRAME, s, s) == FRAME
  p.close()


@pytest.mark.parametrize('case', ['duplicate', 'unsafe', 'lost', 'ready'])
def test_renderer_decodes_only_after_claim_and_two_safe_snapshots(case, monkeypatch):
  claims, requests = [], []
  def reserve(boot):
    claims.append(boot)
    return case != 'duplicate'

  p = StartupAnimation(claim_cycle=reserve, boot=lambda: 'test', clock=lambda: 0., defer_decode=True)
  submit = p.pool.submit
  def record(fn, asset):
    requests.append(asset)
    return submit(fn, asset)

  monkeypatch.setattr(p.pool, 'submit', record)
  try:
    assert p.future is None and p.compose(FRAME, None, None) is FRAME
    assert not claims and not requests
    s, latest = snapshot(), snapshot()
    if case == 'unsafe':
      latest['hud_startup']['safe'] = False
    assert p.compose(FRAME, s, latest) is FRAME
    assert claims == ['test']
    if case in ('duplicate', 'unsafe'):
      assert p.finished and p.future is None and not requests
      assert p.compose(FRAME, s, s) is FRAME and not requests
    else:
      assert requests == [ASSET]
      if case == 'lost':
        assert p.compose(FRAME, s, None) is FRAME
        assert p.finished and p.future is None
      else:
        p.future.result(timeout=5)
        assert p.compose(FRAME, s, latest) != FRAME
        assert requests == [ASSET] and claims == ['test']
  finally:
    p.close()
    p.pool.shutdown()


def test_bad_gif_skips_unrelated_image_decoders(tmp_path, monkeypatch):
  path = tmp_path / 'invalid.gif'
  path.write_bytes(b'broken')
  original = Image.open
  calls = []

  def observe(file, **kwargs):
    calls.append((file, kwargs.get('formats')))
    return original(file, **kwargs)

  monkeypatch.setattr(Image, 'open', observe)
  with pytest.raises(OSError):
    decode(path)
  assert calls == [(path, ('GIF',))]


def test_crossfade_borrows_live_pixels_only_until_return(tmp_path):
  copies = []

  class LivePixels(bytearray):
    def __bytes__(self):
      copies.append(len(self))
      return bytes(memoryview(self))

  now, s = [0.], snapshot()
  p = player(tmp_path, now)
  try:
    p.compose(FRAME, s, s)
    ends = p.future.result()[1]
    now[0] = ends[-1] + .15
    raw = LivePixels(FRAME[0])
    result = p.compose((raw, *FRAME[1:]), s, s)
    assert not copies and raw == FRAME[0]
    assert isinstance(result[0], bytes)
    raw.clear()  # The renderer can unload the captured image immediately.
    expected = Image.blend(p.cached, Image.frombytes('RGBA', FRAME[1:], FRAME[0]), (now[0] - ends[-1]) / .3)
    assert result == (expected.tobytes(), *FRAME[1:])
    interleaved = bytearray(len(FRAME[0]) * 2)
    interleaved[::2] = FRAME[0]
    assert p.compose((memoryview(interleaved)[::2], *FRAME[1:]), s, s) == result
  finally:
    p.close()
