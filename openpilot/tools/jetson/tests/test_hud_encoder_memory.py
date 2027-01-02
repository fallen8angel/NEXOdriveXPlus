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


@pytest.mark.parametrize('early', [False, True])
def test_vehicle_releases_expanded_pixels_with_fallback_still_available(monkeypatch, early):
  class Encoder:
    chunk_size = 32
    width, height = (462, 1920) if early else (80, 320)

    def start(self):
      self._native_yuv = early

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
  pipeline.start()
  pipeline.submit_rgba(b'first', pipeline.width, pipeline.height)
  assert encoder.waiting_frame.cache_info().currsize == int(not early)
  # The reader can deliver the primer only after the first live submission.
  assert pipeline._safe_idr is None and len(pipeline._hud_frames) == 2
  pipeline._hud_access_unit(b'neutral')
  assert not sent
  pipeline._hud_access_unit(b'expired')
  pipeline.submit_rgba(b'next', pipeline.width, pipeline.height)
  assert encoder.waiting_frame.cache_info().currsize == 0
  pipeline._hud_access_unit(b'also expired')
  assert sent == [b'neutral', b'neutral']
  monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('unexpected font reload'))
  assert len(encoder.waiting_frame(pipeline.width, pipeline.height, True, False, offline=False)) == pipeline.width * pipeline.height * 4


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
  pipeline = _panel_pipeline(monkeypatch, dict(native_panel_heap=True), **{k: v for k, v in change.items() if k != 'ffmpeg'})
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

  def run(trial, yuv=False, native=False):
    if native:
      for key in ('RENDERER', 'ENCODER', 'YUV', 'PIPE'):
        monkeypatch.delenv(f'NEXO_FE_HUD_{key}_TRIAL', raising=False)
    else:
      monkeypatch.setenv('NEXO_FE_HUD_YUV_TRIAL', str(int(yuv)))
      monkeypatch.setenv('NEXO_FE_HUD_ENCODER_TRIAL', str(int(trial)))
    encoder.waiting_frame.cache_clear()
    encoder._waiting_rows.cache_clear()
    sent = []
    panel = SimpleNamespace(start_h264_stream=lambda _: 202752, stop_h264_stream=lambda: None,
                            send_h264_chunk=lambda data, **kwargs: sent.append(data))
    timing = dict(portrait_upload=True, native_panel_heap=native)
    pipeline = encoder.pipeline_class(H264UsbPipeline, timing)(panel, width, 1920, 1, 10, '2333k', 1,
      'ffmpeg', '', ffmpeg, 'libx264', '', 'nv12', 0, 'vbr-cfr', False, 202752, False, False, '', False, ffmpeg_threads=1)
    pipeline.start()
    try:
      assert (pipeline._proc.args[0] == '/usr/bin/env') == (trial or native)
      assert (pipeline._yuv is not None) == yuv
      assert pipeline._proc.args.count('yuv420p') == 1 + int(yuv)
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
    if yuv:
      assert pipeline._yuv._context is None
    return sent, frames

  reference = run(False)
  assert run(True) == reference
  monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)
  assert run(True, yuv=True) == reference
  assert run(False, yuv=True, native=True) == reference
  monkeypatch.setenv('NEXO_FE_HUD_PIPE_TRIAL', '1')
  assert run(True, yuv=True) == reference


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


@pytest.mark.parametrize('success', [False, True])
def test_boot_heap_only_at_main_not_on_import_or_per_frame(monkeypatch, success):
  from openpilot.tools.jetson import boot_display
  events = []
  monkeypatch.setattr(boot_display.signal, 'signal', lambda *args: None)
  monkeypatch.setattr(boot_display, 'prepare', lambda: SimpleNamespace(main=lambda: events.append('draw')))
  monkeypatch.setattr(boot_display, 'bound_panel_heap', lambda size: events.append(size) or success)
  boot_display.main()
  assert events == [1 << 20, 'draw']


@pytest.mark.parametrize('mode', ['unset', 'owner', 'libc', 'override', 'loader', 'tunables', 'missing', 'failed', 'ok'])
@pytest.mark.parametrize('native', [False, True])
def test_renderer_allocation_policy_is_process_local(monkeypatch, mode, native):
  import ctypes
  calls = []
  monkeypatch.setattr(encoder, '_compact_warnings', False)
  for key in tuple(encoder.os.environ):
    if key in ('LD_PRELOAD', 'GLIBC_TUNABLES') or key.startswith(('MALLOC_', 'NEXO_FE_HUD_')):
      monkeypatch.delenv(key)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if mode == 'owner' else '1')
  if native:
    if mode == 'unset':
      monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0')
  elif mode != 'unset':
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
  if native:
    assert encoder.native_panel_heap() is (mode == 'ok')
    assert calls == ([(-3, 8 << 10)] if mode in ('ok', 'failed') else [])
    assert encoder._compact_warnings is (mode == 'ok')
    assert dict(encoder.os.environ) == env
    return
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


@pytest.mark.parametrize('initial,success', [(False, True), (True, True), (True, False)])
def test_native_renderer_reuses_frame_heap_only_after_first_open(monkeypatch, initial, success):
  from openpilot.tools.jetson import display_owner, hud
  events = []
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=initial))
  monkeypatch.setattr(hud, '_STARTUP', {})
  monkeypatch.setattr(display_owner, 'bound_panel_heap', lambda size: events.append(size) or success)
  wrapped = hud.trim_after_assets(lambda renderer: events.append('opened'))
  wrapped(None)
  wrapped(None)
  assert events == (['opened', 4 << 20, 'opened'] if initial else ['opened', 'opened'])
  assert hud.RENDER_TIMING.get('native_frame_heap') is (success if initial else None)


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


@pytest.mark.parametrize('mode', ['missing', 'loader', 'off', 'spawn_error', 'active'])
@pytest.mark.parametrize('native', [False, True])
def test_yuv_input_selected_once_before_spawn(monkeypatch, mode, native):
  if native:
    for key in ('RENDERER', 'ENCODER', 'YUV', 'PIPE'):
      monkeypatch.delenv(f'NEXO_FE_HUD_{key}_TRIAL', raising=False)
  if not native or mode == 'off':
    monkeypatch.setenv('NEXO_FE_HUD_YUV_TRIAL', '0' if mode == 'off' else '1')
  monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)
  if mode == 'loader':
    monkeypatch.setenv('LD_LIBRARY_PATH', 'existing')
  pipeline = _panel_pipeline(monkeypatch, dict(native_panel_heap=native), trial=None if native else '1')
  args = '/usr/bin/ffmpeg', 'libx264', 'avi'
  default = pipeline._ffmpeg_command(*args)
  calls = []
  def create(width, height):
    calls.append((width, height))
    if mode == 'missing':
      raise OSError
    return SimpleNamespace(close=lambda: calls.append('close'), verify_black=lambda: None, convert=lambda *_: memoryview(b'yuv'))
  monkeypatch.setattr(encoder, '_YuvInput', create)
  def launch(self):
    command = self._ffmpeg_command(*args)
    enabled = mode in ('spawn_error', 'active')
    if native and not enabled:
      assert command == default
    assert command[command.index('-pix_fmt') + 1] == ('yuv420p' if enabled else 'rgba')
    if mode == 'spawn_error':
      raise OSError('spawn')
  parent = type(pipeline).__bases__[0]
  monkeypatch.setattr(parent, '_start_ffmpeg', launch)
  monkeypatch.setattr(parent, 'close', lambda self: None)
  # Command previews alone must not allocate anything or change bytes.
  assert 'rgba' in pipeline._ffmpeg_command(*args) and not calls
  if mode == 'spawn_error':
    with pytest.raises(OSError, match='spawn'):
      pipeline._start_ffmpeg()
    assert calls == [(462, 1920), 'close']
    assert pipeline._yuv is None
    monkeypatch.setenv('NEXO_FE_HUD_YUV_TRIAL', '0')
    mode = 'retry'
  pipeline._start_ffmpeg()
  monkeypatch.setenv('NEXO_FE_HUD_YUV_TRIAL', '0')
  monkeypatch.setattr(parent, '_write_all', lambda self, fd, data, count: (fd, bytes(data), count))
  assert pipeline._native_yuv is (native and mode == 'active')
  expected = b'yuv' if mode == 'active' else b'rgba'
  assert pipeline._write_all(11, b'rgba', 4) == (11, expected, len(expected))
  pipeline.close()
  if mode in ('active', 'retry'):
    assert calls == [(462, 1920), 'close']
  else:
    assert calls == ([(462, 1920)] if mode == 'missing' else [])


@pytest.mark.parametrize('fault', ['error', 'short', 'luma', 'chroma', 'inside_y', 'tail_y', 'inside_u', 'inside_v'])
def test_native_probe_failure_restores_exact_rgba_before_spawn(monkeypatch, fault):
  for key in ('LD_LIBRARY_PATH', 'NEXO_FE_HUD_RENDERER_TRIAL', 'NEXO_FE_HUD_YUV_TRIAL', 'NEXO_FE_HUD_PIPE_TRIAL'):
    monkeypatch.delenv(key, raising=False)
  pipeline = _panel_pipeline(monkeypatch, dict(native_panel_heap=True), trial=None)
  args = '/usr/bin/ffmpeg', 'libx264', 'avi'
  default = pipeline._ffmpeg_command(*args)
  events = []

  class BadScaler(encoder._YuvInput):
    def __init__(self, width, height):
      self.width = width

    def convert(self, data, size):
      events.append('probe')
      assert size == len(data) == 462 * 1920 * 4 and not data.strip(b'\0')
      if fault == 'error':
        raise RuntimeError('short conversion')
      pixels = size // 4
      frame = bytearray([16]) * pixels + bytearray([128]) * (pixels // 2)
      if fault == 'short':
        frame.pop()
      else:
        index = {'luma': pixels - 1, 'chroma': -1, 'inside_y': pixels // 2, 'tail_y': self.width * 1912,
                 'inside_u': pixels + pixels // 8, 'inside_v': pixels + 3 * pixels // 8}
        frame[index[fault]] ^= 1
      return memoryview(frame)

    def close(self):
      events.append('close')

  def launch(self):
    assert self._ffmpeg_command(*args) == default
    events.append('rgba')

  monkeypatch.setattr(encoder, '_YuvInput', BadScaler)
  monkeypatch.setattr(type(pipeline).__bases__[0], '_start_ffmpeg', launch)
  pipeline._start_ffmpeg()
  assert events == ['probe', 'close', 'rgba']
  assert pipeline._yuv is None and not pipeline._hud_frames


@pytest.mark.parametrize('lines', [-1, 0, 65, 1913])
def test_short_or_invalid_scaler_never_writes_a_partial_picture(monkeypatch, lines):
  import ctypes
  frees = []
  calls = []
  def scale(*args):
    calls.append(args[3:5])
    return lines
  def pixfmt(name):
    return 26 if name == b'rgba' else 0
  def acquire(*args):
    return 123
  def release(ptr):
    frees.append(ptr)
  pipeline = _panel_pipeline(monkeypatch, {})
  lib = SimpleNamespace(sws_scale=scale, av_get_pix_fmt=pixfmt, sws_getContext=acquire, sws_freeContext=release, swscale_version=lambda: 8 << 16)
  monkeypatch.setattr(encoder.Path, 'glob', lambda *_: [encoder.Path('libswscale.so.8')])
  monkeypatch.setattr(ctypes, 'CDLL', lambda _: lib)
  pipeline._yuv = encoder._YuvInput(462, 1920)
  parent = type(pipeline).__bases__[0]
  monkeypatch.setattr(parent, '_write_all', lambda *_: pytest.fail('partial picture reached FFmpeg'))
  size = 462 * 1920 * 4
  with pytest.raises(ValueError, match='length'):
    pipeline._write_all(7, b'x', size)
  with pytest.raises(RuntimeError, match='scaler|Incomplete'):
    pipeline._write_all(7, bytes(size), size)
  assert calls == ([(0, 1912)] if lines in (-1, 1913) else [(0, 1912), (1912, 8)])
  pipeline._yuv.close()
  pipeline._yuv.close()
  assert frees == [123]
  with pytest.raises(RuntimeError, match='Closed'):
    pipeline._write_all(7, bytes(size), size)


@pytest.mark.parametrize('width', [462, 464])
def test_sliced_yuv_matches_ffmpeg_before_lossy_compression(width):
  import random
  import subprocess
  ffmpeg = encoder.os.getenv('NEXO_TEST_FFMPEG')
  if ffmpeg != '/usr/bin/ffmpeg':
    pytest.skip('Requires the FE system FFmpeg executable')
  # Exercise every slice boundary and both chroma planes. Lossy encoding can
  # hide isolated conversion errors even if the decoded frames match.
  rgba = random.Random(width).randbytes(width * 1920 * 4)
  reference = subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-filter_threads', '1', '-f', 'rawvideo',
                              '-pix_fmt', 'rgba', '-s:v', f'{width}x1920', '-i', 'pipe:0', '-pix_fmt', 'yuv420p',
                              '-f', 'rawvideo', 'pipe:1'], input=rgba, capture_output=True, check=True, timeout=30).stdout
  scaler = encoder._YuvInput(width, 1920)
  try:
    assert len(reference) == width * 1920 * 3 // 2
    assert scaler.convert(rgba, len(rgba)) == reference
    with pytest.raises(ValueError, match='buffer length'):
      scaler.convert(rgba, len(rgba), bytearray(len(reference)))
    # Unaligned writable raylib-style slice and a read-only slice of an
    # oversized backing store. Neither may use the unadjusted base pointer.
    padded = bytearray(b'x' + rgba + b'y')
    view = memoryview(padded)[1:-1]
    assert scaler.convert(view, len(rgba)) == reference
    assert scaler.convert(view.toreadonly(), len(rgba)) == reference
    assert padded == b'x' + rgba + b'y'
    assert scaler.convert(rgba, len(rgba)) == reference
  finally:
    scaler.close()


@pytest.mark.skipif(not hasattr(encoder.os, 'memfd_create'), reason='Linux anonymous pipe input')
@pytest.mark.parametrize('fault', ['none', 'allocate', 'unsupported', 'short_read', 'closed', 'partial', 'zero', 'convert'])
def test_pipe_trial_never_resubmits_a_partial_picture(monkeypatch, fault):
  import errno
  import os

  monkeypatch.setenv('NEXO_FE_HUD_PIPE_TRIAL', '1')
  pipe = _panel_pipeline(monkeypatch, {})
  size = 462 * 1920 * 3 // 2
  pixels = b'y' * size
  written = bytearray()
  opened = []
  calls = []

  def convert(data, n, out=None):
    assert data == b'rgba' and n == 4
    if out is None:
      assert fault == 'allocate'
      return memoryview(pixels)
    if fault == 'convert':
      raise ValueError('bad picture')
    out[:] = pixels + b'g' * 128
    return memoryview(out)[:-128]

  def allocate(src, offset, capacity):
    opened.append(src)
    if fault == 'allocate':
      raise OSError(errno.ENOSPC, 'full')
    os.ftruncate(src, capacity)

  def transfer(fd, src, offset, count):
    calls.append(offset)
    assert fd == 12 and offset == len(written) and count + offset == size
    if fault in ('unsupported', 'short_read') or (fault == 'partial' and offset):
      raise OSError(errno.EINVAL, 'unsupported')
    if fault == 'closed':
      raise BrokenPipeError(errno.EPIPE, 'closed')
    if fault == 'zero':
      return 0
    part = os.pread(src, min(100001, count), offset)
    written.extend(part)
    return len(part)

  def regular(self, fd, data, count):
    assert not written and count == size and fd == 12 and fault in ('allocate', 'unsupported')
    written.extend(data)

  pipe._yuv = SimpleNamespace(convert=convert)
  monkeypatch.setattr(type(pipe).__bases__[0], '_write_all', regular)
  monkeypatch.setattr(os, 'sendfile', transfer)
  monkeypatch.setattr(os, 'posix_fallocate', allocate)
  if fault == 'short_read':
    monkeypatch.setattr(os, 'pread', lambda *_: b'')
  if fault in ('none', 'allocate', 'unsupported'):
    pipe._write_all(12, b'rgba', 4)
    assert written == pixels and pipe._pipe_trial == (fault == 'none')
    assert (len(calls) > 1) == (fault == 'none')
    assert pipe._yuv_ready > 0
  else:
    with pytest.raises(ValueError if fault == 'convert' else OSError):
      pipe._write_all(12, b'rgba', 4)
    assert len(written) == (100001 if fault == 'partial' else 0)
  assert len(opened) == 1
  with pytest.raises(OSError) as exc:
    os.fstat(opened[0])
  assert exc.value.errno == errno.EBADF


@pytest.mark.skipif(not hasattr(encoder.os, 'sendfile'), reason='Linux YUV pipe trial')
@pytest.mark.parametrize('case', ['small', 'equal', 'larger', 'denied', 'unavailable', 'disabled', 'rgba', 'native'])
def test_only_resize_private_yuv_stdin_before_first_frame(monkeypatch, case):
  fcntl = pytest.importorskip('fcntl')
  if case == 'native':
    monkeypatch.delenv('NEXO_FE_HUD_PIPE_TRIAL', raising=False)
  else:
    monkeypatch.setenv('NEXO_FE_HUD_PIPE_TRIAL', '0' if case == 'disabled' else '1')
  pipeline = _panel_pipeline(monkeypatch, {})
  calls = []
  target = 256 * 1024
  yuv = object() if case != 'rgba' else None

  def start(self):
    calls.append('spawn')
    self._proc = SimpleNamespace(stdin=SimpleNamespace(fileno=lambda: 12))
    self._yuv = yuv
    self._native_yuv = case == 'native'

  def capacity(fd, op, *args):
    assert fd == 12
    calls.append((op, *args))
    if op == fcntl.F_GETPIPE_SZ:
      if case == 'unavailable':
        raise OSError('unsupported')
      return {'equal': target, 'larger': 2 * target}.get(case, 65536)
    if case == 'denied':
      raise PermissionError
    return target

  monkeypatch.setattr(type(pipeline).__bases__[0], '_start_ffmpeg', start)
  monkeypatch.setattr(fcntl, 'F_GETPIPE_SZ', 101, raising=False)
  monkeypatch.setattr(fcntl, 'F_SETPIPE_SZ', 102, raising=False)
  monkeypatch.setattr(fcntl, 'fcntl', capacity)
  pipeline._start_ffmpeg()
  expected = ['spawn']
  if case not in ('disabled', 'rgba'):
    expected.append((101,))
  if case in ('small', 'denied', 'native'):
    expected.append((102, target))
  assert calls == expected
  assert pipeline._pipe_trial is (case not in ('disabled', 'native')) and pipeline._yuv is yuv
  assert not pipeline._hud_frames


@pytest.mark.parametrize('current', [-1, 0, 1, 3])
def test_native_hud_only_changes_default_thp_policy(monkeypatch, current):
  import ctypes
  calls = []

  def control(*args):
    calls.append(args)
    if args[0] == 42:
      return current
    raise PermissionError('optional THP policy')

  monkeypatch.setattr(ctypes, 'CDLL', lambda _: SimpleNamespace(prctl=control))
  monkeypatch.setattr(encoder, 'bound_panel_heap', lambda size: False)
  for key in ('RENDERER', 'ENCODER', 'YUV', 'PIPE'):
    monkeypatch.delenv(f'NEXO_FE_HUD_{key}_TRIAL', raising=False)
  assert not encoder.native_panel_heap() and not calls
  monkeypatch.setattr(encoder, 'bound_panel_heap', lambda size: True)
  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0')
  assert not encoder.native_panel_heap() and not calls
  monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL')
  monkeypatch.setenv('NEXO_FE_HUD_PIPE_TRIAL', '0')
  assert encoder.native_panel_heap() and not calls
  monkeypatch.delenv('NEXO_FE_HUD_PIPE_TRIAL')
  assert encoder.native_panel_heap()
  assert calls == [(42, 0, 0, 0, 0)] + ([(41, 1, 0, 0, 0)] if current == 0 else [])


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('option', [None, 'ENCODER', 'PIPE', 'YUV', 'RENDERER'])
def test_native_warning_tiles_use_verified_panel_only(monkeypatch, width, option):
  monkeypatch.setattr(encoder, '_compact_warnings', False)
  thresholds = []
  monkeypatch.setattr(encoder, 'bound_panel_heap', lambda threshold: thresholds.append(threshold) or True)
  monkeypatch.setattr(encoder, '_panel_small_pages', lambda: None)
  for name in ('RENDERER', 'ENCODER', 'PIPE', 'YUV'):
    monkeypatch.delenv(f'NEXO_FE_HUD_{name}_TRIAL', raising=False)
  if option:
    monkeypatch.setenv(f'NEXO_FE_HUD_{option}_TRIAL', '0')
  expected = [encoder.waiting_frame(width, 1920, True, False, offline=i) for i in (False, True)]
  encoder.waiting_frame.cache_clear()
  encoder._waiting_rows.cache_clear()
  assert encoder.native_panel_heap() is (option != 'RENDERER')
  assert thresholds == ([] if option == 'RENDERER' else [256 << 10] if option else [8 << 10])
  for offline, original in enumerate(expected):
    rows = encoder._waiting_rows(width, 1920, True, False, bool(offline))
    assert isinstance(rows, encoder._WarningTiles) is (option is None)
    assert encoder.waiting_frame(width, 1920, True, False, offline=bool(offline)) == original


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('preload', [False, True])
def test_native_vehicle_no_expanded_warning_during_conversion(monkeypatch, width, preload):
  # The first neutral picture is written synchronously, but its encoded IDR
  # may still be in the pipe. Only compressed fallback state is needed then.
  timing = dict(display_mode='vehicle', capture_mono=10., frame_expires_mono=10.5, portrait_upload=True)
  pipeline = _panel_pipeline(monkeypatch, timing, width)
  pipeline._native_yuv = True
  records = []
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  def write(self, data, w, h):
    records.append((len(data), encoder.waiting_frame.cache_info().currsize))

  monkeypatch.setattr(type(pipeline).__bases__[0], 'submit_rgba', write)
  if preload:
    pipeline._layout = (width, 1920, True, False)
    pipeline._safe_idr = b'neutral'
    pipeline._waiting_cached = True
    for offline in (False, True):
      encoder.waiting_frame(width, 1920, True, False, offline=offline)
  pipeline.submit_rgba(b'car', width, 1920)
  assert records == ([(3, 0)] if preload else [(width * 1920 * 4, 1), (3, 0)])
  assert encoder._waiting_rows.cache_info().currsize == (2 if preload else 1)
  assert isinstance(encoder._neutral_rows(width, 1920), encoder._WarningTiles)
  assert pipeline._safe_idr == (b'neutral' if preload else None)


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('mirror', [False, True])
def test_warning_switch_releases_previous_expansion_only(monkeypatch, width, mirror):
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  first = encoder.waiting_frame(width, 1920, True, mirror, offline=False)
  other = encoder.waiting_frame(width, 1920, True, mirror, offline=True)
  assert first != other
  assert encoder.waiting_frame.cache_info().currsize == 1
  assert encoder.waiting_frame(width, 1920, True, mirror, offline=True) is other
  assert encoder.waiting_frame(width, 1920, True, mirror, offline=False) == first
  assert encoder._waiting_rows.cache_info().misses == 2


@pytest.mark.parametrize('case', ['ready', 'unsupported', 'empty', 'partial', 'replaced', 'different', 'session', 'failure', 'open_error',
                                  'no_owner', 'not_native', 'other_binary', 'probe_changed', 'thread_error'])
def test_muxer_listing_only_reused_for_same_hidden_startup(monkeypatch, case):
  import sys
  import threading
  path = '/usr/bin/ffmpeg'
  timing = dict(native_panel_heap=case != 'not_native')
  reads, ids = [], []
  started, release = threading.Event(), threading.Event()

  class Base:
    def _available_ffmpeg_muxers(self, exe):
      reads.append((self is None, exe))
      if self is None:
        started.set()
        release.wait(3)
        if case == 'failure':
          raise ValueError
        if case == 'empty':
          return set()  # Carrot catches argv failures and subprocess timeouts.
        if case == 'partial':
          return {'mp4'}
      return {'mp4'} if case == 'unsupported' else {'avi'}

  def identity(exe):
    assert exe == path
    ids.append(exe)
    return len(ids) >= (2 if case == 'replaced' else 3 if case == 'different' else 4)

  def fail():
    raise RuntimeError('cannot start worker')

  monkeypatch.setitem(sys.modules, 'cluster_h264_pipeline', SimpleNamespace(H264UsbPipeline=Base))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if case == 'no_owner' else '1')
  monkeypatch.setattr(encoder, '_binary_id', identity)
  monkeypatch.setattr(encoder.os, 'access', lambda *_: True)
  if case == 'thread_error':
    monkeypatch.setattr(threading.Thread, 'start', lambda self: fail())
  overlap = case not in ('no_owner', 'not_native', 'thread_error')
  try:
    with encoder.prepare_muxer(timing):
      if overlap:
        assert started.wait(2) and not release.is_set()
      release.set()
      if case == 'open_error':
        raise LookupError
  except LookupError:
    assert case == 'open_error'
  assert bool(reads) == overlap
  pipe = encoder.pipeline_class(Base, dict(timing) if case == 'session' else timing)()
  pipe._starting_ffmpeg = True
  if case == 'probe_changed':
    pipe._available_ffmpeg_muxers = lambda exe: Base._available_ffmpeg_muxers(pipe, exe)
  if case == 'unsupported':
    with pytest.raises(RuntimeError, match='AVI'):
      pipe._resolve_ffmpeg_output_muxer(path)
  else:
    exe = 'alternate' if case == 'other_binary' else path
    assert pipe._resolve_ffmpeg_output_muxer(exe) == 'avi'
  assert len(reads) == int(overlap) + int(case != 'ready')
  if case == 'unsupported':
    with pytest.raises(RuntimeError, match='AVI'):
      pipe._resolve_ffmpeg_output_muxer(path)
  else:
    assert pipe._resolve_ffmpeg_output_muxer(path) == 'avi'
  assert reads[-1] == (False, path)
  assert timing == dict(native_panel_heap=case != 'not_native')


@pytest.mark.parametrize('case', ['vehicle', 'mirror', 'offline', 'write_failure', 'legacy'])
def test_native_start_prepares_private_idr_before_first_vehicle_lease(monkeypatch, case):
  from functools import lru_cache
  writes, closed = [], []
  clock = [0.]
  @lru_cache(maxsize=2)
  def pixels(w, h, portrait, flip, offline=False):
    return b'offline' if offline else b'mirror' if flip else b'neutral'
  monkeypatch.setattr(encoder, 'waiting_frame', pixels)
  monkeypatch.setattr(encoder, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
  monkeypatch.delenv('NEXO_PANEL_OWNER', raising=False)

  class Base:
    width, height = 462, 1920
    def start(self):
      self._native_yuv = case != 'legacy'

    def close(self):
      closed.append(True)

    def check_error(self):
      pass

    def submit_rgba(self, data, width, height):
      writes.append(data)
      if case == 'write_failure':
        raise BrokenPipeError
      if self._hud_frames[0].get('prime'):
        clock[0] += .27
        self._hud_access_unit(data)
      else:
        clock[0] += .06

  timing = dict(portrait_upload=True, flip_x=case == 'mirror')
  pipe = encoder.pipeline_class(Base, timing)()
  if case == 'write_failure':
    with pytest.raises(BrokenPipeError):
      pipe.start()
    assert closed == [True] and pipe._layout is None
    return
  pipe.start()
  if case == 'legacy':
    assert not writes and pipe._safe_idr is None
    return
  assert writes == [b'neutral'] and pipe._safe_idr == b'neutral' and not pipe._hud_frames
  assert pixels.cache_info().currsize == 0
  sampled = clock[0]
  clock[0] += .23
  if case == 'offline':
    timing.update(display_mode='waiting_data', input_gap={'reason': 'tcp_interrupted'}, capture_mono=clock[0])
    pipe.submit_rgba(b'offline', 462, 1920)
    assert writes[-1] == b'offline' and pipe._safe_idr == b'neutral'
  else:
    timing.update(display_mode='vehicle', capture_mono=clock[0], frame_expires_mono=sampled+.5)
    pipe.submit_rgba(b'live', 462, 1920)
    assert pipe._hud_frames[0]['frame_expires_mono'] == sampled+.5
    if case == 'mirror':
      assert writes == [b'neutral', b'mirror', b'live'] and pipe._safe_idr == b'mirror'
      assert clock[0] > sampled+.5
    else:
      assert writes == [b'neutral', b'live'] and clock[0] < sampled+.5
  assert len(pipe._hud_frames) == 1


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('mirror', [False, True])
def test_native_reader_prepares_both_warnings_without_a_first_gap_font_load(monkeypatch, width, mirror):
  from io import BytesIO
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  pipe = encoder.pipeline_class(object, {})()
  pipe.width, pipe.height = width, 1920
  pipe._native_yuv, pipe._closing = True, False
  pipe._proc = SimpleNamespace(stdout=BytesIO())

  def finish(_stream):
    pipe._closing = True
    return iter(())

  monkeypatch.setattr(encoder, 'avi_pictures', finish)
  pipe._read_stdout()
  assert pipe._closing
  assert not pipe._hud_frames and pipe._safe_idr is None
  assert encoder.waiting_frame.cache_info().currsize == 0
  with monkeypatch.context() as m:
    m.setattr(ImageFont, 'truetype', lambda *_a, **_k: pytest.fail('font load in live frame'))
    frames = [encoder.waiting_frame(width, 1920, True, mirror, offline=lost) for lost in (False, True)]
  assert frames[0] != frames[1]
  encoder.waiting_frame.cache_clear()
  encoder._waiting_rows.cache_clear()
  assert frames == [encoder.waiting_frame(width, 1920, True, mirror, offline=lost) for lost in (False, True)]


def test_offline_and_primer_cache_misses_use_separate_locks(monkeypatch):
  seen = []

  def rows(width, height, portrait, flip, offline):
    seen.append((offline, encoder._neutral_lock.locked(), encoder._offline_lock.locked()))
    return (b'pixel',)

  monkeypatch.setattr(encoder, '_waiting_rows', rows)
  for offline in (True, False):
    assert encoder.waiting_frame(462, 1920, True, offline=offline) == b'pixel'
    encoder._neutral_rows(462, 1920, offline)
  assert seen == [(True, False, True)] * 2 + [(False, True, False)] * 2


def test_optional_offline_preparation_failure_keeps_reader_alive(monkeypatch):
  from io import BytesIO
  from threading import Condition

  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  pipe = encoder.pipeline_class(object, {})()
  pipe.width, pipe.height = 462, 1920
  pipe._native_yuv, pipe._closing = True, False
  pipe._proc = SimpleNamespace(stdout=BytesIO())
  pipe._condition, pipe._error = Condition(), None
  seen = []

  def prepare(width, height, offline=False):
    seen.append(offline)
    if offline:
      raise RuntimeError('offline tile preparation failed')

  def finish(_stream):
    pipe._closing = True
    return iter(())

  monkeypatch.setattr(encoder, '_neutral_rows', prepare)
  monkeypatch.setattr(encoder, 'avi_pictures', finish)
  pipe._read_stdout()
  assert seen == [False, True]
  assert pipe._closing and pipe._error is None


@pytest.mark.parametrize('width', [462, 464])
def test_native_primer_uses_only_verified_neutral_tiles(monkeypatch, width):
  if encoder.os.getenv('NEXO_TEST_FFMPEG') != '/usr/bin/ffmpeg':
    pytest.skip('Requires the FE system FFmpeg executable')
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  h = 1920
  size = width * h * 4
  scaler = encoder._YuvInput(width, h)
  writes = []

  class Base:
    def start(self):
      self.width, self.height = width, h
      self._native_yuv = True
      self._yuv = scaler

    def close(self):
      pass

    def submit_rgba(self, data, w, height):
      assert (w, height) == (width, h) and isinstance(data, encoder._WarningTiles)
      self._write_all(3, data, size)

    def _write_all(self, fd, data, count):
      assert fd == 3 and len(data) == count == size * 3 // 8
      writes.append(bytes(data))
      self._hud_access_unit(b'private')

  pipe = encoder.pipeline_class(Base, {})()
  try:
    expected = bytes(scaler.convert(encoder.waiting_frame(width, h, True), size))
    encoder.waiting_frame.cache_clear()
    tiles = encoder._neutral_rows(width, h)
    with pytest.raises(ValueError, match='width'):
      tiles.expand(464 if width == 462 else 462)
    with pytest.raises(ValueError, match='length'):
      scaler.convert(tiles, size-1)
    incomplete = encoder._WarningTiles((b'x' * width,) * 4)
    with pytest.raises(ValueError, match='tiles'):
      scaler.convert(incomplete, size)
    with monkeypatch.context() as ctx:
      ctx.setattr(encoder, 'waiting_frame', SimpleNamespace(cache_clear=encoder.waiting_frame.cache_clear))
      pipe.start()
    assert writes == [expected] and pipe._safe_idr == b'private' and not pipe._hud_frames
    assert not encoder.waiting_frame.cache_info().currsize
    # The FIR/chroma context must be ready for the next ordinary contiguous frame.
    assert scaler.convert(encoder.waiting_frame(width, h, True), size) == expected
  finally:
    pipe.close()


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('bad', [None, 'short', 'overrun'])
def test_neutral_tile_batches_are_bounded(width, bad):
  import ctypes
  import threading
  calls = []
  scaler = object.__new__(encoder._YuvInput)
  scaler.width = width
  scaler._context = True
  scaler._lock = threading.Lock()
  scaler._src_stride = scaler._dst_stride = None
  scaler._rgba = bytearray(width * 8 * 4 + 128)
  scaler._src = (ctypes.c_void_p * 4)(ctypes.addressof(ctypes.c_uint8.from_buffer(scaler._rgba)))
  tiles = tuple(bytes([i % 251]) * width for i in range(1920 * 4))
  source = encoder._WarningTiles(tiles)

  def scale(ctx, data, stride, line, rows, dest, dest_stride):
    assert line == sum(calls) and 0 < rows <= 64
    assert ctypes.string_at(data[0], width * 4 * rows + 128) == b''.join(tiles[line*4:(line+rows)*4]) + bytes(128)
    calls.append(rows)
    return rows if not bad or line + rows != 1920 else rows + (1 if bad == 'overrun' else -1)

  scaler._lib = SimpleNamespace(sws_scale=scale)
  if bad:
    with pytest.raises(RuntimeError, match='FFmpeg scaler failed|Incomplete FE YUV frame'):
      scaler.convert(source, width * 4 * 1920)
  else:
    assert len(scaler.convert(source, width * 4 * 1920)) == width * 1920 * 3 // 2
  assert calls == [64] * 30


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('changed', [None, 0, -1])
def test_contiguous_primer_batches_reuse_only_identical_pixels(monkeypatch, width, changed):
  import ctypes
  import threading

  joins = []
  cast = ctypes.cast

  def count(data, kind):
    if isinstance(data, bytes):
      joins.append(len(data))
    return cast(data, kind)

  calls = []
  chunks = [bytes(width)] * (1920*4)
  if changed is not None:
    # A single changed byte at either edge of the middle block forces
    # both it and the following (unchanged) run to be rebuilt.
    start = 14*64*4
    pixel = bytearray(width)
    pixel[changed] = 1
    chunks[start if changed == 0 else start + 64*4 - 1] = bytes(pixel)
  source = encoder._WarningTiles(chunks)

  def scale(ctx, data, stride, line, rows, dest, dest_stride):
    assert line == sum(calls) and rows == 64
    assert ctypes.string_at(data[0], width*4*rows+128) == b''.join(chunks[line*4:(line+rows)*4]) + bytes(128)
    source.offsets[-1] = 65535  # The running converter must own a snapshot.
    calls.append(rows)
    return rows

  scaler = object.__new__(encoder._YuvInput)
  scaler.width = width
  scaler._context = True
  scaler._lock = threading.Lock()
  scaler._src_stride = scaler._dst_stride = None
  scaler._rgba = bytearray(width * 8 * 4 + 128)
  scaler._lib = SimpleNamespace(sws_scale=scale)
  monkeypatch.setattr(ctypes, 'cast', count)
  assert len(scaler.convert(source, width * 4 * 1920)) == width * 1920 * 3 // 2
  # The following frame must reject even a bad final index before sending row 0.
  with pytest.raises(ValueError, match='primer tiles'):
    scaler.convert(source, width * 4 * 1920)
  assert calls == [64] * 30
  assert joins == [width * 4 * 64 + 128] * (1 if changed is None else 3)


def warning_fixture():
  """Regenerate hud_warnings.bin with the FE font, Pillow 13.0.0, little endian."""
  import struct
  import sys
  import zlib
  assert not encoder._compact_warnings and sys.byteorder == 'little'
  parts = []
  for width in (462, 464):
    for offline in (False, True):
      tile = encoder._WarningTiles(encoder._waiting_rows(width, 1920, True, False, offline))
      parts.append(zlib.compress(tile.offsets.tobytes(), 9) + tile.pixels)
  return struct.pack('<4I', *map(len, parts)) + b''.join(parts)


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('offline', [False, True])
@pytest.mark.parametrize('mirror', [False, True])
def test_native_warning_matches_every_original_pixel_without_live_font(monkeypatch, width, offline, mirror):
  import sys
  if sys.byteorder != 'little':
    pytest.skip('FE tile cache is for little-endian hosts only')
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(encoder, '_compact_warnings', False)
  original = encoder.waiting_frame(width, 1920, True, mirror, offline)
  encoder._waiting_rows.cache_clear()
  encoder.waiting_frame.cache_clear()
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  monkeypatch.setattr(ImageFont, 'truetype', lambda *a, **kw: pytest.fail('live warning font load'))
  actual = encoder.waiting_frame(width, 1920, True, mirror, offline)
  assert actual == original
  assert isinstance(encoder._neutral_rows(width, 1920, offline), encoder._WarningTiles)


@pytest.mark.parametrize('failure', ['missing', 'short', 'corrupt', 'extra', 'wrong_font', 'no_owner'])
def test_static_warning_rejects_mismatched_pixels_and_keeps_live_fallback(tmp_path, monkeypatch, failure):
  monkeypatch.setattr(encoder, '_compact_warnings', False)
  original = encoder.waiting_frame(462, 1920, True, False, True)
  encoder._waiting_rows.cache_clear()
  encoder.waiting_frame.cache_clear()
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  data = encoder._WARNING_FILE.read_bytes()
  path = tmp_path/'warnings'
  if failure == 'short':
    data = data[:-1]
  if failure == 'corrupt':
    data = data[:500] + bytes([data[500] ^ 1]) + data[501:]
  if failure == 'extra':
    data += b'x'
  if failure == 'no_owner':
    monkeypatch.delenv('NEXO_PANEL_OWNER')
  if failure != 'missing':
    path.write_bytes(data)
  monkeypatch.setattr(encoder, '_WARNING_FILE', path)
  archive = encoder._warning_archive
  encoder._verified_warning_archive.cache_clear()
  if failure == 'wrong_font':
    font = tmp_path/'font'
    with font.open('wb') as file:
      file.truncate(11409572)
    monkeypatch.setattr(encoder, '_warning_archive', lambda _: archive(font))
  monkeypatch.setattr(encoder._WarningTiles, 'from_archive', lambda *a: pytest.fail('unverified warning'))
  try:
    assert encoder.waiting_frame(462, 1920, True, False, True) == original
  finally:
    encoder._verified_warning_archive.cache_clear()


@pytest.mark.parametrize('fault', ['ready', 'unavailable', 'no_owner', 'noncompact', 'no_avi', 'warm_failure'])
def test_prefetch_verified_warning_only_in_private_muxer_worker(monkeypatch, fault):
  import sys
  import threading

  path = '/usr/bin/ffmpeg'
  seen = []
  worker = []

  class Base:
    def _available_ffmpeg_muxers(self, exe):
      assert exe == path and self is None
      worker.append(threading.current_thread())
      return set() if fault == 'no_avi' else {'avi'}

  def prepare(font):
    assert font.name == 'KaiGenGothicKR-Bold.ttf'
    seen.append(threading.current_thread())
    if fault == 'warm_failure':
      raise OSError('unreadable font')

  monkeypatch.setitem(sys.modules, 'cluster_h264_pipeline', SimpleNamespace(H264UsbPipeline=Base))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if fault == 'no_owner' else '1')
  monkeypatch.setattr(encoder, '_compact_warnings', fault != 'noncompact')
  monkeypatch.setattr(encoder.os, 'access', lambda *_: fault != 'unavailable')
  monkeypatch.setattr(encoder, '_binary_id', lambda exe: (1, 2, 3))
  monkeypatch.setattr(encoder, '_warning_archive', prepare)
  with encoder.prepare_muxer(dict(native_panel_heap=True)):
    pass
  assert len(seen) == int(fault in ('ready', 'warm_failure'))
  if seen:
    assert seen == worker and seen[0] is not threading.current_thread()
  assert not encoder._waiting_rows.cache_info().currsize and not encoder.waiting_frame.cache_info().currsize
  if fault == 'warm_failure':
    assert encoder._opening.avi is not None  # The successful AVI probe still belongs to this session.


@pytest.mark.parametrize('changed', ['font', 'archive'])
def test_warning_priming_rechecks_replaced_files_before_tile_decode(monkeypatch, tmp_path, changed):
  import shutil
  import sys
  if sys.byteorder != 'little':
    pytest.skip('FE tile cache is for little-endian hosts only')
  font = tmp_path / 'font'
  archive = tmp_path / 'warning'
  shutil.copyfile(encoder._WARNING_FILE, archive)
  shutil.copyfile(encoder._WARNING_FONT, font)
  monkeypatch.setattr(encoder, '_WARNING_FILE', archive)
  assert encoder._warning_archive(font) == archive.read_bytes()
  target = font if changed == 'font' else archive
  with target.open('r+b') as f:
    bit = f.read(1)[0] ^ 1
    f.seek(0)
    f.write(bytes([bit]))
  assert encoder._warning_archive(font) is None


@pytest.mark.parametrize('case', ['warning_first', 'glyphs_first', 'replace', 'overwrite', 'corrupt'])
def test_panel_bitmap_shares_only_one_opening_font_check(monkeypatch, tmp_path, case):
  import shutil
  import sys
  import threading
  from pathlib import Path
  from openpilot.tools.jetson import hud_font

  if sys.byteorder != 'little':
    pytest.skip('FE tile cache is for little-endian hosts only')
  font = tmp_path / 'font'
  shutil.copyfile(encoder._WARNING_FONT, font)
  monkeypatch.setattr(encoder, '_WARNING_FONT', font)
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  monkeypatch.setattr(encoder.os, 'access', lambda *_: True)
  monkeypatch.setattr(encoder, '_binary_id', lambda path, real=encoder._binary_id: (1,) if isinstance(path, str) else real(path))

  # Stop before allocating the GL font. Exercise both real file checks.
  class Verified(Exception):
    pass

  def stop(*args):
    raise Verified

  lib = SimpleNamespace(GetFontDefault=lambda: SimpleNamespace(texture=SimpleNamespace(id=5)))
  rl = SimpleNamespace(ffi=object(), rl=lib)
  mask = SimpleNamespace(_fe_masks=rl)
  renderer = SimpleNamespace(_font_candidates=lambda: [font], _create_stroked_text_texture=mask, _world_label_texture=mask)
  monkeypatch.setitem(sys.modules, 'raylib', SimpleNamespace(rl=lib, __version__='5.5.0.4'))
  monkeypatch.setattr(hud_font, '_desktop_gl', lambda: SimpleNamespace(glGetIntegerv=None, glGetError=lambda: 0))
  monkeypatch.setattr(hud_font, '_integer', lambda *_: 0)
  monkeypatch.setattr(hud_font, '_bitmap_source', lambda _, *, borrow_strips: iter(()))
  monkeypatch.setattr(hud_font, '_atlas_points', stop)
  done, proceed = threading.Event(), threading.Event()
  reads, warnings = [], []

  def opened(path, *args, real=Path.open, **kwargs):
    if path == font and args == ('rb',):
      reads.append(threading.current_thread().name)
    return real(path, *args, **kwargs)

  def check(path, real=encoder._warning_archive):
    if case == 'glyphs_first' and not proceed.wait(10):
      return
    warnings.append(real(path) is not None)
    done.set()

  def damage(path):
    with path.open('r+b') as stream:
      bit = stream.read(1)[0] ^ 1
      stream.seek(0)
      stream.write(bytes([bit]))

  base = SimpleNamespace(_available_ffmpeg_muxers=lambda *_: {'avi'})
  monkeypatch.setitem(sys.modules, 'cluster_h264_pipeline', SimpleNamespace(H264UsbPipeline=base))
  monkeypatch.setattr(Path, 'open', opened)
  monkeypatch.setattr(encoder, '_warning_archive', check)
  if case == 'corrupt':
    damage(font)
  with encoder.prepare_muxer(dict(native_panel_heap=True)):
    try:
      if case != 'glyphs_first':
        assert done.wait(10)
      if case == 'replace':
        new = tmp_path / 'new'
        shutil.copyfile(encoder._WARNING_FILE, new)
        with new.open('ab') as stream:
          stream.truncate(font.stat().st_size)
        new.replace(font)
      if case == 'overwrite':
        damage(font)
      if case in ('replace', 'overwrite', 'corrupt'):
        assert hud_font.direct(renderer, rl, 32) is None
      else:
        with pytest.raises(Verified):
          hud_font.direct(renderer, rl, 32)
    finally:
      proceed.set()
  assert warnings == [case != 'corrupt']
  if case.endswith('_first'):
    assert len(reads) == 1
    with pytest.raises(Verified):
      hud_font.direct(renderer, rl, 32)
    assert len(reads) == 2  # An independent open must recheck the same file.
  elif case != 'corrupt':
    assert len(reads) == 2


@pytest.mark.parametrize('failure', [False, True])
def test_muxer_and_glyph_loader_share_inflight_font_check(monkeypatch, failure):
  import sys
  import threading

  # The muxer reached the font first but has not finished hashing it when
  # the glyph loader arrives. An interrupted read must still allow retry.
  entered, ready = threading.Event(), threading.Event()
  checks, warnings = [], []
  font = encoder._WARNING_FONT

  def check(path, identity, real=encoder._check_panel_font):
    checks.append(threading.current_thread())
    if len(checks) == 1:
      entered.set()
      if not ready.wait(10) or failure:
        raise OSError('interrupted warmup')
    return real(path, identity)

  base = SimpleNamespace(_available_ffmpeg_muxers=lambda *_: {'avi'})
  monkeypatch.setitem(sys.modules, 'cluster_h264_pipeline', SimpleNamespace(H264UsbPipeline=base))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(encoder, '_compact_warnings', True)
  monkeypatch.setattr(encoder.os, 'access', lambda *_: True)
  monkeypatch.setattr(encoder, '_binary_id', lambda path, real=encoder._binary_id: (1,) if isinstance(path, str) else real(path))
  monkeypatch.setattr(encoder, '_opening', threading.local())
  monkeypatch.setattr(encoder, '_check_panel_font', check)
  monkeypatch.setattr(encoder, '_warning_archive', lambda path: warnings.append(encoder.verified_panel_font(path)))
  with encoder.prepare_muxer(dict(native_panel_heap=True)):
    assert entered.wait(10)
    ready.set()
    assert encoder.verified_panel_font(font)

  assert warnings == ([] if failure else [True])
  assert len(checks) == 1 + int(failure)
  assert checks[0] is not threading.current_thread()
