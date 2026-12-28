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
