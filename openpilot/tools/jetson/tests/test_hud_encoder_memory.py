"""No real panel. Check the exact FE waiting screen across NCM and vehicle transitions."""
from types import SimpleNamespace

import pytest
from PIL import Image, ImageFont

from openpilot.tools.jetson import hud_encoder as encoder


@pytest.fixture(autouse=True)
def isolated_cache():
  encoder.waiting_frame.cache_clear()
  encoder._waiting_rows.cache_clear()
  yield
  encoder.waiting_frame.cache_clear()
  encoder._waiting_rows.cache_clear()


@pytest.mark.parametrize('flip', [False, True])
@pytest.mark.parametrize('offline', [False, True])
@pytest.mark.parametrize('size', [(464, 1920), (462, 1920), (81, 319), (3, 2)])
def test_portrait_reconstructs_full_landscape(size, flip, offline):
  w, h = size
  landscape = encoder.waiting_frame(h, w, False, False, offline=offline)
  expected = Image.frombytes('RGBA', (h, w), landscape).transpose(
    Image.Transpose.TRANSVERSE if flip else Image.Transpose.ROTATE_270)
  raw = encoder.waiting_frame(w, h, True, flip, offline=offline)
  assert raw == expected.tobytes()
  if w in (462, 464):
    rows = encoder._waiting_rows(w, h, True, flip, offline)
    # Equal contents alone do not imply shared storage.
    retained = {id(part): len(part) for part in rows}
    assert sum(retained.values()) < len(raw) // 8


def test_warning_limits_temporary_rgba_copy(monkeypatch):
  sizes = []
  encode = Image.Image.tobytes

  def record(image, *args, **kwargs):
    pixels = encode(image, *args, **kwargs)
    if image.mode == 'RGBA':
      sizes.append(len(pixels))
    return pixels

  monkeypatch.setattr(Image.Image, 'tobytes', record)
  raw = encoder.waiting_frame(464, 1920, True, False, offline=True)
  assert len(raw) == 464 * 1920 * 4
  assert max(sizes) <= 464 * 32 * 4


def test_vehicle_releases_expanded_pixels_with_fallback_still_available(monkeypatch):
  class Encoder:
    chunk_size = 32

    def check_error(self):
      pass

    def submit_rgba(self, *args):
      pass

    def _packetize_h264_for_usb(self, raw, size):
      return [raw]

    def _write_dump(self, *args):
      pass

    def _record_h264_unit(self, *args):
      pass

    def _send_h264_chunk(self, raw, *args, **kwargs):
      sent.append(raw)

  sent = []
  timing = dict(display_mode='vehicle', capture_mono=10., portrait_upload=True, frame_expires_mono=9.)
  monkeypatch.setattr(encoder, 'time', SimpleNamespace(monotonic=lambda: 10.))
  monkeypatch.setattr(encoder, 'HUD_TRACE', SimpleNamespace(encoded=lambda **kwargs: None))
  pipeline = encoder.pipeline_class(Encoder, timing)()
  pipeline.submit_rgba(b'first', 80, 320)
  assert encoder.waiting_frame.cache_info().currsize == 1
  pipeline._hud_access_unit(b'neutral')
  pipeline._hud_access_unit(b'expired')
  pipeline.submit_rgba(b'next', 80, 320)
  assert encoder.waiting_frame.cache_info().currsize == 0
  pipeline._hud_access_unit(b'also expired')
  assert sent == [b'neutral', b'neutral']
  monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('unexpected font reload'))
  assert len(encoder.waiting_frame(80, 320, True, False, offline=False)) == 80 * 320 * 4


def test_trim_released_pixels_is_bounded_and_off_the_frame_path(monkeypatch):
  from openpilot.tools.jetson import nexo_n16_parser_memory as allocator

  class Encoder:
    def check_error(self):
      pass

    def submit_rgba(self, *args):
      return 'submitted'

  clock, workers, calls = [10.], [], []
  timing = dict(display_mode='vehicle', capture_mono=10., portrait_upload=True)

  class Worker:
    def __init__(self, *, target, daemon, name):
      assert daemon
      self.target = target
      self.running = False

    def start(self):
      self.running = True
      workers.append(self)

    def is_alive(self):
      return self.running

  monkeypatch.setattr(encoder, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
  monkeypatch.setattr(encoder, 'threading', SimpleNamespace(Thread=Worker, Lock=encoder.threading.Lock))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(allocator, 'trim_glibc_heap', lambda: calls.append(True))
  pipeline = encoder.pipeline_class(Encoder, timing)()

  def submit(mode):
    timing['display_mode'] = mode
    assert pipeline.submit_rgba(b'pixels', 80, 320) == 'submitted'
    pipeline._hud_frames.clear()  # Simulate a drained encoder.

  submit('vehicle')
  assert not workers
  pipeline._safe_idr = b'neutral'
  submit('vehicle')
  assert len(workers) == 1 and not calls
  workers[0].target()
  assert calls == [True]
  submit('waiting_data')
  submit('vehicle')
  assert len(workers) == 1
  clock[0] += 31.
  submit('vehicle')
  assert len(workers) == 1  # The first job is still busy.
  workers[0].running = False
  submit('vehicle')
  assert len(workers) == 2
  monkeypatch.setattr(allocator, 'trim_glibc_heap', lambda: (_ for _ in ()).throw(OSError()))
  workers[1].target()
  workers[1].running = False
  clock[0] += 31.
  submit('vehicle')
  assert len(workers) == 2  # No more released pixels.
  monkeypatch.setattr(Worker, 'start', lambda self: (_ for _ in ()).throw(RuntimeError()))
  submit('waiting_data')
  submit('vehicle')
  assert pipeline._safe_idr == b'neutral'


@pytest.mark.parametrize('offline', [True, False])
def test_mirror_change_reuses_portrait_rows_without_reopening_font(offline, monkeypatch):
  pixels = encoder.waiting_frame(464, 1920, True, False, offline=offline)
  encoder.waiting_frame.cache_clear()  # Producer released the expanded warning.
  monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('unnecessary font reload'))
  mirrored = encoder.waiting_frame(464, 1920, True, True, offline=offline)
  expected = Image.frombytes('RGBA', (464, 1920), pixels).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
  assert mirrored == expected.tobytes()
  assert encoder._waiting_rows.cache_info().currsize == 1


@pytest.mark.parametrize('owner, width, height, prepared, fail', [
  ('1', 462, 1920, True, False), ('1', 464, 1920, True, False), ('0', 464, 1920, False, False),
  ('1', 1920, 464, False, False), ('1', 464, 1920, False, True),
])
def test_reader_prepares_only_neutral_rows_before_first_avi_packet(monkeypatch, owner, width, height, prepared, fail):
  from io import BytesIO

  class Encoder:
    def __init__(self):
      self.width, self.height = width, height
      self._proc = SimpleNamespace(stdout=BytesIO())
      self._closing = False

  checked = []

  def first_packet(stream):
    checked.append(encoder._waiting_rows.cache_info().currsize)
    pipeline._closing = True
    return iter(())

  monkeypatch.setenv('NEXO_PANEL_OWNER', owner)
  monkeypatch.setattr(encoder, 'avi_pictures', first_packet)
  pipeline = encoder.pipeline_class(Encoder, {})()
  with monkeypatch.context() as patch:
    if fail:
      patch.setattr(ImageFont, 'truetype', lambda *a, **kw: (_ for _ in ()).throw(MemoryError()))
    pipeline._read_stdout()
  assert checked == [int(prepared)]
  assert encoder.waiting_frame.cache_info().currsize == 0
  assert not pipeline._hud_frames and pipeline._safe_idr is None
  if prepared:
    monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('unexpected font reload'))
  if prepared or fail:
    assert len(encoder.waiting_frame(width, height, True, True, offline=False)) == width * height * 4


@pytest.mark.parametrize('capture, expiry', [
  (10., None), (10., True), (10., '10.4'), (10., float('nan')), (10., float('inf')),
  (10., 10.500001), (None, 10.4), (True, 10.4), (float('nan'), 10.4), (10.2, 10.4),
])
def test_invalid_vehicle_lease_uses_neutral_and_next_picture_keeps_its_own_lease(monkeypatch, capture, expiry):
  sent, events = [], []

  class Encoder:
    chunk_size = 32

    def check_error(self):
      pass

    def submit_rgba(self, *args):
      pass

    def _packetize_h264_for_usb(self, raw, size):
      assert raw != b'invalid'
      return [raw]

    def _write_dump(self, *args):
      pass

    def _record_h264_unit(self, *args):
      pass

    def _send_h264_chunk(self, raw, *args, **kwargs):
      sent.append((raw, timing['output_mode'], timing['output_reason']))

  timing = dict(display_mode='vehicle', capture_mono=capture, portrait_upload=True, frame_expires_mono=expiry)
  monkeypatch.setattr(encoder, 'time', SimpleNamespace(monotonic=lambda: 10.1))
  monkeypatch.setattr(encoder, 'HUD_TRACE', SimpleNamespace(encoded=lambda **kw: events.append(kw)))
  pipeline = encoder.pipeline_class(Encoder, timing)()
  pipeline.submit_rgba(b'bad', 80, 320)
  timing.update(capture_mono=10.05, frame_expires_mono=10.55)
  pipeline.submit_rgba(b'next', 80, 320)
  pipeline._hud_access_unit(b'neutral')
  pipeline._hud_access_unit(b'invalid')
  pipeline._hud_access_unit(b'fresh')
  assert sent == [(b'neutral', 'waiting_data', 'invalid_vehicle_lease'), (b'fresh', 'vehicle', None)]
  assert pipeline.hud_expired_frames == 1
  assert events[0]['expired'] and events[0]['lease_remaining_s'] is None and events[0]['source_age_ms'] is None
  assert not pipeline._hud_frames


def _panel_pipeline(monkeypatch, timing, width=462, *, owner='1', trial='1', allocator=None, threads=1, fps=10, env=True):
  from pathlib import Path
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_h264_pipeline import H264UsbPipeline
  for name in tuple(encoder.os.environ):
    if name.startswith('MALLOC_') or name in ('LD_PRELOAD', 'GLIBC_TUNABLES', 'NEXO_FE_HUD_ENCODER_TRIAL'):
      monkeypatch.delenv(name)
  monkeypatch.setenv('NEXO_PANEL_OWNER', owner)
  if trial is not None:
    monkeypatch.setenv('NEXO_FE_HUD_ENCODER_TRIAL', trial)
  if allocator:
    monkeypatch.setenv(allocator, '1')
  monkeypatch.setattr(encoder.os, 'access', lambda path, mode: env and path == '/usr/bin/env' and mode == encoder.os.X_OK)

  class Panel(H264UsbPipeline):
    def submit_rgba(self, *args):
      pass

  return encoder.pipeline_class(Panel, timing)(None, width, 1920, 1, fps, '2333k', 1, 'ffmpeg', '', '/usr/bin/ffmpeg', 'libx264', '',
                                               'nv12', 0, '', False, 0, False, False, '', False, ffmpeg_threads=threads)


@pytest.mark.parametrize('width', [462, 464])
def test_panel_bounds_only_encoder_heap(monkeypatch, width):
  pipeline = _panel_pipeline(monkeypatch, {}, width)
  before = dict(encoder.os.environ)
  cmd = pipeline._ffmpeg_command('/usr/bin/ffmpeg', 'libx264', 'avi')
  assert cmd[:7] == ['/usr/bin/env', 'MALLOC_MMAP_THRESHOLD_=3407872', '/usr/bin/ffmpeg', '-probesize', '32', '-analyzeduration', '1']
  assert cmd[cmd.index('-s:v') + 1] == f'{width}x1920'
  assert cmd[cmd.index('-pix_fmt') + 1] == 'rgba'
  assert 'nobuffer' not in cmd and cmd[cmd.index('-x264-params') + 1].endswith('repeat-headers=1:aud=1')
  assert cmd[-3:] == ['-f', 'avi', 'pipe:1'] and dict(encoder.os.environ) == before


@pytest.mark.parametrize('change', [
  dict(trial=None), dict(trial='0'), dict(trial='true'), dict(allocator='LD_PRELOAD'),
  dict(width=460), dict(fps=20), dict(threads=2), dict(owner='0'), dict(allocator='MALLOC_ARENA_MAX'),
  dict(allocator='GLIBC_TUNABLES'), dict(env=False), dict(ffmpeg='ffmpeg'), dict(ffmpeg='/other/ffmpeg'),
])
def test_panel_respects_existing_allocator_and_other_pipelines(monkeypatch, change):
  ffmpeg = change.get('ffmpeg', '/usr/bin/ffmpeg')
  pipeline = _panel_pipeline(monkeypatch, {}, **{k: v for k, v in change.items() if k != 'ffmpeg'})
  cmd = pipeline._ffmpeg_command(ffmpeg, 'libx264', 'avi')
  assert cmd[0] == ffmpeg and '-probesize' not in cmd


@pytest.mark.parametrize('width', [462, 464])
def test_encoder_trial_only_builds_offline_warning_on_demand(monkeypatch, width):
  from openpilot.tools.jetson import nexo_n16_parser_memory as allocator
  timing = dict(display_mode='vehicle', capture_mono=10., portrait_upload=True)
  pipeline = _panel_pipeline(monkeypatch, timing, width)
  pipeline._ffmpeg_command('/usr/bin/ffmpeg', 'libx264', 'avi')
  jobs, calls = [], []
  monkeypatch.setattr(encoder.threading, 'Thread', lambda *, target, **kw: SimpleNamespace(start=lambda: jobs.append(target)))
  monkeypatch.setattr(allocator, 'trim_glibc_heap', lambda: calls.append('trim'))
  pipeline.submit_rgba(b'car', width, 1920)
  assert not jobs
  pipeline._safe_idr = b'neutral'
  pipeline.submit_rgba(b'car', width, 1920)
  assert len(jobs) == 1 and not calls and encoder._waiting_rows.cache_info().currsize == 1
  jobs[0]()
  assert calls == ['trim'] and encoder._waiting_rows.cache_info().currsize == 1
  assert encoder.waiting_frame.cache_info().currsize == 0 and pipeline._safe_idr == b'neutral'
  offline = encoder.waiting_frame(width, 1920, True, True, offline=True)
  assert encoder._waiting_rows.cache_info().currsize == 2
  neutral = encoder.waiting_frame(width, 1920, True, True, offline=False)
  assert isinstance(offline, bytes) and memoryview(offline).readonly and offline != neutral


@pytest.mark.parametrize('width', [462, 464])
def test_trial_matches_original_h264_and_decoded_frames(monkeypatch, width):
  """Use a mock sink and a fixed lease clock, including expired frames and both mirror settings."""
  from pathlib import Path
  import subprocess
  import time

  ffmpeg = encoder.os.getenv('NEXO_TEST_FFMPEG')
  if ffmpeg != '/usr/bin/ffmpeg' or not encoder.os.access('/usr/bin/env', encoder.os.X_OK):
    pytest.skip('Requires the FE system libx264 executable')
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_h264_pipeline import H264UsbPipeline
  for name in tuple(encoder.os.environ):
    if name.startswith('MALLOC_') or name in ('LD_PRELOAD', 'GLIBC_TUNABLES'):
      monkeypatch.delenv(name)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(encoder, 'time', SimpleNamespace(monotonic=lambda: 10.))
  monkeypatch.setattr(encoder, 'HUD_TRACE', SimpleNamespace(encoded=lambda **kw: None, event=lambda *args, **kw: None))

  def run(trial):
    monkeypatch.setenv('NEXO_FE_HUD_ENCODER_TRIAL', str(int(trial)))
    encoder.waiting_frame.cache_clear()
    encoder._waiting_rows.cache_clear()
    sent = []
    panel = SimpleNamespace(start_h264_stream=lambda _: 202752, stop_h264_stream=lambda: None,
                            send_h264_chunk=lambda data, **kwargs: sent.append(data))
    timing = dict(portrait_upload=True)
    pipeline = encoder.pipeline_class(H264UsbPipeline, timing)(panel, width, 1920, 1, 10, '2333k', 1,
      'ffmpeg', '', ffmpeg, 'libx264', '', 'nv12', 0, 'vbr-cfr', False, 202752, False, False, '', False, ffmpeg_threads=1)
    pipeline.start()
    try:
      assert (pipeline._proc.args[0] == '/usr/bin/env') == trial
      for i in range(14):
        flip = i >= 7
        timing.update(flip_x=flip, capture_mono=9.98)
        if i % 7 in (3, 4):
          offline = i % 7 == 4
          raw = encoder.waiting_frame(width, 1920, True, flip, offline=offline)
          timing.update(display_mode='waiting_data', input_gap={'reason': 'tcp_interrupted' if offline else 'age'}, frame_expires_mono=None)
        else:
          raw = bytes((29, i*6, 211, 255)) * (width*1920)
          timing.update(display_mode='vehicle', frame_expires_mono=10. if i % 7 in (0, 5) else 10.4)
        pipeline.submit_rgba(raw, width, 1920)
        deadline = time.monotonic() + 5
        while len(sent) <= i and time.monotonic() < deadline:
          pipeline.check_error()
          time.sleep(.005)
        assert len(sent) == i + 1
      assert pipeline.hud_expired_frames == 4
    finally:
      pipeline.close()
      if pipeline._trim_worker is not None:
        pipeline._trim_worker.join(timeout=5)
        assert not pipeline._trim_worker.is_alive()
    output = subprocess.run([ffmpeg, '-threads', '1', '-v', 'error', '-f', 'h264', '-i', 'pipe:0', '-f', 'framemd5', 'pipe:1'],
                            input=b''.join(sent), capture_output=True, check=True, timeout=30).stdout
    frames = [row for row in output.splitlines() if row.startswith(b'0,')]
    assert len(frames) == 14
    return sent, frames

  assert run(False) == run(True)


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('offline', [False, True])
def test_trial_keeps_portrait_warning_bits_and_reuses_tiles(monkeypatch, width, offline):
  size = (width, 1920)
  original = [encoder.waiting_frame(*size, True, flip, offline=offline) for flip in (False, True)]
  encoder._waiting_rows.cache_clear()
  encoder.waiting_frame.cache_clear()
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  assert encoder.waiting_frame(*size, True, False, offline=offline) == original[0]
  packed = encoder._waiting_rows(*size, True, False, offline)
  assert isinstance(packed, encoder._WarningTiles)
  assert len(packed.offsets) == 4 * size[1]
  assert len(packed.pixels) + packed.offsets.itemsize * len(packed.offsets) < 96 * 1024
  encoder.waiting_frame.cache_clear()
  monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('unexpected font reload'))
  assert encoder.waiting_frame(*size, True, True, offline=offline) == original[1]


@pytest.mark.parametrize('mode', ['unset', 'owner', 'libc', 'override', 'loader', 'tunables', 'missing', 'failed', 'ok'])
def test_renderer_allocation_trial_is_process_local(monkeypatch, mode):
  import ctypes
  calls = []
  monkeypatch.setattr(encoder, '_compact_warnings', False)
  for key in tuple(encoder.os.environ):
    if key in ('LD_PRELOAD', 'GLIBC_TUNABLES', 'NEXO_FE_HUD_RENDERER_TRIAL') or key.startswith('MALLOC_'):
      monkeypatch.delenv(key)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if mode == 'owner' else '1')
  if mode != 'unset':
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '1')
  for name, var in [('override', 'MALLOC_ARENA_MAX'), ('loader', 'LD_PRELOAD'), ('tunables', 'GLIBC_TUNABLES')]:
    if name == mode:
      monkeypatch.setenv(var, 'existing')

  def tune(*args):
    calls.append(args)
    return int(mode == 'ok')

  monkeypatch.setattr(encoder.os, 'confstr', lambda _: 'musl' if mode == 'libc' else 'glibc 2.35')
  monkeypatch.setattr(ctypes, 'CDLL', lambda _: SimpleNamespace() if mode == 'missing' else SimpleNamespace(mallopt=tune))
  env = dict(encoder.os.environ)
  assert encoder.renderer_heap_trial() is (mode == 'ok')
  assert encoder._compact_warnings is (mode == 'ok')
  assert calls == ([(-3, 8192)] if mode in ('ok', 'failed') else [])
  assert encoder.renderer_heap_trial(rendering=True) is (mode == 'ok')
  assert calls[1:] == ([(-3, 32768)] if mode == 'ok' else [])
  assert dict(encoder.os.environ) == env


def test_tile_allocation_failure_keeps_warning(monkeypatch):
  original = encoder.waiting_frame(462, 1920, True)
  encoder.waiting_frame.cache_clear()
  encoder._waiting_rows.cache_clear()
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  monkeypatch.setattr(encoder._WarningTiles, '__init__', lambda *a: (_ for _ in ()).throw(MemoryError))
  assert encoder.waiting_frame(462, 1920, True) == original


@pytest.mark.parametrize('success', [False, True])
def test_renderer_heap_transition_after_assets_once(monkeypatch, success):
  from openpilot.tools.jetson import hud
  events = []
  def switch(*, rendering):
    assert rendering
    events.append('switch')
    return success
  monkeypatch.setattr(encoder, 'renderer_heap_trial', switch)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {'renderer_heap_trial': True})
  wrapped = hud.trim_after_assets(lambda renderer: events.append('assets'))
  wrapped(None)
  wrapped(None)
  assert events == ['assets', 'switch', 'assets']
  assert hud.RENDER_TIMING['renderer_frame_heap_trial'] is success
