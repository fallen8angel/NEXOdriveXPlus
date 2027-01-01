"""Frame-delimited Jetson libx264 output. Only Annex B pictures go to USB."""
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
from io import BufferedReader
import os
from pathlib import Path
import struct
import threading
import time

from openpilot.tools.jetson.display_owner import bound_panel_heap
from openpilot.tools.jetson.hud_pipeline_trace import HUD_TRACE
from openpilot.tools.jetson.snapshot import HUD_INPUT_LEASE_S


_neutral_lock = threading.Lock()
_offline_lock = threading.Lock()
_compact_warnings = False


def renderer_heap_trial(*, rendering=False):
  """The experimental renderer uses distinct startup and frame thresholds."""
  global _compact_warnings
  if rendering and not _compact_warnings:
    return False  # The startup trial did not run or could not change the allocator.
  if os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL') != '1':
    return False
  # Release smaller, short-lived buffers only during experimental startup.
  if not bound_panel_heap((32 if rendering else 8) << 10):
    return False
  _compact_warnings = True
  return True


def _panel_small_pages():
  # The dedicated renderer starts libx264 via exec. Its partially touched
  # 2 MiB mappings can each consume a whole huge page. Only this process
  # and its children inherit the preference. Leave existing policies alone.
  import ctypes
  try:
    control = ctypes.CDLL('libc.so.6').prctl
    control.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    control.restype = ctypes.c_int
    get_thp_disable, set_thp_disable = 42, 41
    if control(get_thp_disable, 0, 0, 0, 0) == 0:
      control(set_thp_disable, 1, 0, 0, 0)
  except (AttributeError, OSError):
    pass  # Optional Linux optimization. Never a memory admission signal.


def native_panel_heap():
  global _compact_warnings
  # Dedicated native child only. Respect explicit trial and opt-out settings.
  if 'NEXO_FE_HUD_RENDERER_TRIAL' in os.environ:
    return False
  native = not any('NEXO_FE_HUD_' + key + '_TRIAL' in os.environ for key in ('ENCODER', 'YUV', 'PIPE'))
  # Share the startup policy of the renderer trial while loading assets.
  # trim_after_assets restores the native frame threshold after opening.
  if not bound_panel_heap((8 if native else 256) << 10):
    return False
  if native:
    _panel_small_pages()
    # Keep the two lossless tile tables after the full warnings are released.
    # Leave the startup and per-frame heap thresholds independent of the trial.
    _compact_warnings = True
  return True


class PictureExpired(Exception):
  """The panel has not accepted any bytes of this access unit."""

  def __init__(self, at):
    super().__init__(at)
    self.at = at


class _WarningTiles:
  """Keep the two warning caches lossless without retaining complete RGBA rows."""
  def __init__(self, rows):
    from array import array
    import zlib
    # Only the 462/464 x 1920 portrait path, four tiles per row. Compress
    # each distinct tile once, not the entire expanded 3.4 MiB warning.
    index = {tile: i for i, tile in enumerate(dict.fromkeys(rows))}
    self.width = len(rows[0])
    self.offsets = array('H', map(index.__getitem__, rows))
    self.pixels = zlib.compress(b''.join(index), 1)

  def expand(self, width):
    import zlib
    if width != self.width:
      raise ValueError('Invalid FE warning width')
    raw = zlib.decompress(self.pixels)
    tiles = [raw[i:i+width] for i in range(0, len(raw), width)]
    return tuple(map(tiles.__getitem__, self.offsets))


def _neutral_rows(width, height, offline=False):
  # The AVI reader and producer can reach the first warning concurrently.
  # lru_cache alone allows two callers to rasterize the same cache miss.
  # Do not block the first neutral submission behind the offline font.
  with _offline_lock if offline else _neutral_lock:
    return _waiting_rows(width, height, True, False, offline)


# The renderer runs hud.py via -m. Own the cache here so priming and capture
# share pixels even when the entry point isn't imported by its module name.
# Retain only the two neutral screens, not a history of mirror settings.
@lru_cache(maxsize=2)
def waiting_frame(width, height, portrait, flip_x=False, offline=False):
  """No cached vehicle pixels, camera, navigation or speed on an expired input."""
  if not portrait:
    return b''.join(_waiting_rows(width, height, False, flip_x, offline))
  rows = _neutral_rows(width, height, offline)
  if isinstance(rows, _WarningTiles):
    # Cache miss in the compact FE path. Both lossless warnings remain
    # available as tiles. Drop the old expansion before joining the new
    # one. Any in-flight synchronous writer still owns its bytes.
    waiting_frame.cache_clear()
    rows = rows.expand(width)
  if flip_x:
    # Mirroring before ROTATE_270 reverses whole rows after rotation.
    # Retain the four blocks within each row in their original order.
    return b''.join(part for i in range(len(rows), 0, -4) for part in rows[i-4:i])
  return b''.join(rows)


@lru_cache(maxsize=2)
def _waiting_rows(width, height, portrait, flip_x, offline):
  # Another input gap needs only a join, never a font reload.
  from PIL import Image, ImageDraw, ImageFont
  w, h = (height, width) if portrait else (width, height)
  font_path = Path(__file__).resolve().parents[2] / 'selfdrive/assets/fonts/KaiGenGothicKR-Bold.ttf'
  try:
    font = ImageFont.truetype(str(font_path), max(8, min(h // 4, w // 15)))
    label = '차량 연결 끊김' if offline else '차량 데이터 대기'
  except OSError:
    # A missing font must not crash the renderer during a short input gap.
    font = ImageFont.load_default()
    label = 'HUD OFFLINE' if offline else 'HUD WAIT'
  # On the portrait panel both side margins become identical rows.
  # Crop symmetrically so the text anchor and the mirror stay pixel exact.
  margin = 0
  if portrait and isinstance(font, ImageFont.FreeTypeFont):
    bounds = [font.getbbox(text, anchor='mm') for text in (label, '—')]
    margin = max(0, w // 2 - max(max(abs(left), abs(right)) for left, _, right, _ in bounds) - 4)
    w -= 2 * margin
  frame = Image.new('RGBA', (w, h), (36, 49, 61, 255))
  draw = ImageDraw.Draw(frame)
  draw.rectangle((0, h // 2, w - 1, h - 1), fill=(49, 65, 79))
  draw.line((0, h // 2, w - 1, h // 2), fill=(112, 138, 153), width=max(1, h // 120))
  draw.text((w // 2, h // 3), label,
            fill=(255, 190, 100), font=font, anchor='mm')
  draw.text((w // 2, h * 3 // 4), '—', fill=(210, 220, 226), font=font, anchor='mm')
  # Release the drawing reference before rotating this full-size surface.
  del draw, font
  if portrait:
    frame = frame.transpose(Image.Transpose.TRANSVERSE if flip_x else Image.Transpose.ROTATE_270)
  elif flip_x:
    frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
  # Bound the temporary RGBA copy to 32 rows (58 KiB on a 464-wide panel).
  # Four equal byte blocks per row share flat background even inside the
  # text bounds. Intern only within this warning, never across layouts.
  padding = ()
  unique = {}
  blocks = []
  for y in range(0, frame.height, 32):
    pixels = frame.crop((0, y, width, min(y + 32, frame.height))).tobytes()
    if y == 0 and margin:
      padding = tuple(pixels[i:i + width] for i in range(0, 4 * width, width)) * margin
    for offset in range(0, len(pixels), width):
      part = pixels[offset:offset + width]
      blocks.append(unique.setdefault(part, part))
  rows = padding + tuple(blocks) + padding
  if _compact_warnings and portrait and width in (462, 464) and height == 1920:
    try:
      return _WarningTiles(rows)
    except (ImportError, MemoryError):
      pass  # A cache optimization must never suppress the warning.
  return rows


def avi_pictures(stream):
  """Read the single H264 stream from FFmpeg's non-seekable AVI muxer."""
  def exact(size):
    data = stream.read(size)
    if len(data) != size:
      raise EOFError('Incomplete FFmpeg AVI chunk')
    return data

  header = exact(12)
  if header[:4] != b'RIFF' or header[8:] != b'AVI ':
    raise ValueError('Expected FFmpeg AVI stream')
  in_movie = False
  while header := stream.read(8):
    if len(header) != 8:
      raise EOFError('Truncated AVI chunk header')
    kind, size = struct.unpack('<4sI', header)
    if not in_movie and kind == b'LIST':
      name = exact(4)
      if name == b'movi':
        in_movie = True
        continue
      if size < 4:
        raise ValueError('Invalid AVI list size')
      size -= 4
    if size > 2 * 1024 * 1024:
      raise ValueError('FFmpeg AVI chunk exceeds HUD buffer limit')
    payload = exact(size)
    if size & 1:
      exact(1)
    if in_movie:
      if kind == b'00dc' and not size:
        continue  # AVI timestamp padding, no corresponding encoded picture.
      if kind != b'00dc' or not payload.startswith((b'\x00\x00\x01', b'\x00\x00\x00\x01')):
        raise ValueError('Expected one Annex B video packet')
      yield payload
  if not in_movie:
    raise EOFError('Missing AVI movie list')


def _release_waiting_heap():
  try:
    from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
    trim_glibc_heap()
  except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
    pass  # Optional on non-glibc and older HUD packages.


class _YuvInput:
  """Use the system FFmpeg scaler before the pipe in the opt-in FE experiment."""
  def __init__(self, width, height):
    import ctypes as c
    if width not in (462, 464) or height != 1920:
      raise ValueError('Unexpected FE portrait layout')
    self.width = width
    self._lock = threading.Lock()
    self._rgba = bytearray(width * 8 * 4 + 128)
    ptr, integer = c.c_void_p, c.c_int
    self._src = (ptr * 4)(c.addressof(c.c_uint8.from_buffer(self._rgba)))
    self._src_stride = (integer * 4)(width * 4)
    self._dst_stride = (integer * 4)(width, width // 2, width // 2)
    # Do not guess between multiple FFmpeg installations or search user paths.
    system = Path('/usr/lib') / (os.uname().machine + '-linux-gnu')
    library, = system.glob('libswscale.so.[0-9]')
    lib = c.CDLL(str(library))
    if lib.swscale_version() >> 16 != int(library.suffix[1:]) or library.suffix not in ('.5', '.6', '.7', '.8'):
      raise ValueError('Unsupported libswscale')
    lib.av_get_pix_fmt.argtypes = [c.c_char_p]
    lib.av_get_pix_fmt.restype = integer
    rgba, yuv = lib.av_get_pix_fmt(b'rgba'), lib.av_get_pix_fmt(b'yuv420p')
    if min(rgba, yuv) < 0 or rgba == yuv:
      raise ValueError('Missing FFmpeg pixel format')
    lib.sws_getContext.argtypes = [integer] * 7 + [ptr] * 3
    lib.sws_getContext.restype = ptr
    lib.sws_scale.argtypes = [ptr, ptr, ptr, integer, integer, ptr, ptr]
    lib.sws_scale.restype = integer
    lib.sws_freeContext.argtypes = [ptr]
    lib.sws_freeContext.restype = None
    self._lib = lib
    # SWS_BICUBIC is FFmpeg's default software scaler. Keep the exact dimensions.
    self._context = lib.sws_getContext(width, height, rgba, width, height, yuv, 4, None, None, None)
    if not self._context:
      raise MemoryError('FFmpeg scaler allocation failed')

  def close(self):
    with self._lock:
      if self._context:
        self._lib.sws_freeContext(self._context)
        self._context = None

  def verify_black(self):
    # Exercise a whole frame, including the padded final slice, before
    # committing stdin to YUV. Never send the probe or use vehicle data.
    import numpy as np  # Already loaded by the native cluster renderer.
    pixels = self.width * 1920
    with self.convert(bytes(pixels * 4), pixels * 4) as yuv:
      # Both chroma planes must be neutral. Check the interior and slice
      # boundary too, without allocating another frame or comparison array.
      plane = np.frombuffer(yuv, np.uint8)
      luma, chroma = plane[:pixels], plane[pixels:]
      if (plane.size != pixels * 3 // 2 or luma.min() != 16 or luma.max() != 16
          or chroma.min() != 128 or chroma.max() != 128):
        raise ValueError('Unexpected FE black frame conversion')

  def convert(self, data, size, out=None):
    import ctypes as c
    pixels = self.width * 1920
    # A private IDR primer never needs a contiguous 3.4 MiB RGBA image.
    # Ordinary read-only views still use the eight-row scratch below.
    tiles = data.expand(self.width) if isinstance(data, _WarningTiles) else None
    frame = memoryview(data).cast('B') if tiles is None else None
    if tiles is not None and (len(tiles) != 4 * 1920 or any(len(tile) != self.width for tile in tiles)):
      raise ValueError('Invalid FE primer tiles')
    if size != pixels * 4 or (frame is not None and frame.nbytes != size):
      raise ValueError('Invalid FE RGBA input length')
    # The renderer owns the buffer through the synchronous call. Keep the
    # final eight rows separate so SIMD lookahead stays in the input even
    # when the source has no guard bytes. Only the tail needs a padded copy.
    # The output buffer belongs to one synchronous write. Never send its guard bytes.
    capacity = pixels * 3 // 2 + 128
    if out is None:
      out = bytearray(capacity)
    elif memoryview(out).nbytes != capacity:
      raise ValueError('Invalid FE YUV buffer length')
    start = c.addressof(c.c_uint8.from_buffer(out))
    dst = (c.c_void_p * 4)(start, start + pixels, start + pixels * 5 // 4)
    rows = memoryview(self._rgba)[:-128]
    with self._lock:
      if not self._context:
        raise RuntimeError('Closed FFmpeg scaler')
      written = first_row = 0
      if frame is not None and (not frame.readonly or isinstance(data, bytes)):
        # Use a fresh pointer array. Never retain an address from a previous
        # raylib image (it is released as soon as the caller leaves capture).
        source = c.cast(data, c.c_void_p) if frame.readonly else c.addressof(c.c_uint8.from_buffer(frame))
        direct = (c.c_void_p * 4)(source)
        first_row = 1920 - 8
        written = self._lib.sws_scale(self._context, direct, self._src_stride, 0, first_row, dst, self._dst_stride)
        if not 0 <= written <= first_row:
          raise RuntimeError('FFmpeg scaler failed')
      # The neutral primer is synchronous. Give swscale 64 rows per call
      # directly from the joined bytes. Keep the SIMD guard in the same
      # allocation and never retain a pointer after the call.
      block = 64 if tiles is not None else 8
      for line in range(first_row, 1920, block):
        if tiles is None:
          offset = line * self.width * 4
          rows[:] = frame[offset:offset + len(rows)]
          src = self._src
        else:
          pixels_rgba = b''.join(tiles[line * 4:(line + block) * 4] + (b'\0' * 128,))
          src = (c.c_void_p * 4)(c.cast(pixels_rgba, c.c_void_p))
        count = self._lib.sws_scale(self._context, src, self._src_stride, line, block, dst, self._dst_stride)
        if tiles is not None:
          del src, pixels_rgba
        if count < 0 or written + count > 1920:
          raise RuntimeError('FFmpeg scaler failed')
        written += count
      if written != 1920:
        raise RuntimeError('Incomplete FE YUV frame')
    return memoryview(out)[:-128]


def record_encoder_expiry(timing):
  # Only the FFmpeg reader consumes this event, once per rejected picture.
  event = timing.pop('pending_encoder_expiry', None)
  if event is not None:
    HUD_TRACE.encoded(expired=True, **event)


def _binary_id(path):
  stat = os.stat(path)
  return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_opening = threading.local()


@contextmanager
def prepare_muxer(timing):
  """Overlap Carrot's read-only muxer listing with the first hidden window."""
  import sys
  _opening.avi = None
  if timing.get('native_panel_heap') is not True or os.environ.get('NEXO_PANEL_OWNER') != '1':
    yield
    return
  module = sys.modules.get('cluster_h264_pipeline')
  base = getattr(module, 'H264UsbPipeline', None)
  probe = getattr(base, '_available_ffmpeg_muxers', None)
  path = '/usr/bin/ffmpeg'
  if not callable(probe) or not os.access(path, os.X_OK):
    yield
    return
  result = []

  def read():
    try:
      before = _binary_id(path)
      # This upstream method uses only its path argument and a five-second
      # subprocess timeout. No display, stream or encoder is constructed.
      # Upstream also returns an empty set on process errors. Never
      # treat an unsuccessful speculative probe as definitive.
      if 'avi' in probe(None, path) and before == _binary_id(path):
        result.append((before, probe))
    except Exception:
      pass  # Leave unsupported versions to the synchronous check.

  try:
    worker = threading.Thread(target=read, name='hud-muxers', daemon=True)
    worker.start()
  except (RuntimeError, MemoryError):
    yield
    return
  try:
    yield
  finally:
    worker.join()
  if result:
    _opening.avi = timing, *result[0]


def pipeline_class(original, timing):
  class Pipeline(original):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self._yuv = None
      self._native_yuv = False
      self._pipe_trial = os.environ.get('NEXO_FE_HUD_PIPE_TRIAL') == '1' and hasattr(os, 'sendfile')
      self._starting_ffmpeg = False
      self._hud_frames = deque()
      self._hud_lock = threading.Lock()
      self.hud_expired_frames = 0
      self._layout = None
      self._safe_idr = None
      self._waiting_cached = False
      self._trim_pending = False
      self._trim_after = 0.
      self._trim_worker = None
      self._flush_brightness = getattr(getattr(self, 'usb_display', None), 'flush_hud_brightness', None)

    def start(self):
      result = super().start()
      if self._native_yuv and self._layout is None:
        # Prime only the private FFmpeg FIFO before taking the first vehicle
        # snapshot. Its first IDR is retained locally, never sent to USB.
        # A different rotation or mirror still requires a matching primer.
        try:
          layout = (self.width, self.height, True, False)
          # Carrot passes same-size inputs directly to _write_all. Only
          # the native YUV scaler accepts tiles, never the RGBA pipe.
          neutral = _neutral_rows(self.width, self.height) if _compact_warnings and self._yuv is not None else None
          if not isinstance(neutral, _WarningTiles):
            neutral = waiting_frame(*layout, offline=False)
          with self._hud_lock:
            self._hud_frames.append({'prime': True})
          super().submit_rgba(neutral, self.width, self.height)
          self._layout = layout
          # Do not let the first render targets pin the temporary RGBA
          # and YUV allocations. The FIFO owns the encoded fallback.
          del neutral
          waiting_frame.cache_clear()
          _release_waiting_heap()
        except BaseException:
          self.close()
          raise
      return result

    def _resolve_ffmpeg_output_muxer(self, ffmpeg):
      cached, _opening.avi = getattr(_opening, 'avi', None), None
      if cached and cached[0] is timing and ffmpeg == '/usr/bin/ffmpeg' and self._starting_ffmpeg:
        _, identity, probe = cached
        if getattr(self._available_ffmpeg_muxers, '__func__', None) is probe and _binary_id(ffmpeg) == identity:
          return 'avi'
      if 'avi' not in self._available_ffmpeg_muxers(ffmpeg):
        raise RuntimeError('Jetson HUD requires the FFmpeg AVI muxer')
      return 'avi'

    def _start_ffmpeg(self):
      if self._yuv is not None:
        raise RuntimeError('FE YUV stream already configured')
      self._native_yuv = False
      self._starting_ffmpeg = True
      try:
        super()._start_ffmpeg()
      except BaseException:
        yuv, self._yuv = self._yuv, None
        if yuv is not None:
          yuv.close()
        raise
      finally:
        self._starting_ffmpeg = False

      if (self._pipe_trial or self._native_yuv) and self._yuv is not None:
        # Only this child stdin. Keep less than a fifth of one FE YUV
        # frame in the enlarged pipe, with the same blocking writer.
        try:
          import fcntl
          fd = self._proc.stdin.fileno()
          capacity = 256 * 1024
          if fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) < capacity:
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, capacity)
        except (AttributeError, ImportError, OSError, ValueError):
          pass  # An unsupported or restricted pipe keeps its existing size.

    def close(self):
      try:
        super().close()
      finally:
        if self._yuv is not None:
          self._yuv.close()

    def _write_yuv_pipe(self, fd, data, byte_count):
      # The pipe can still reference these pages when sendfile returns.
      # Always use a new anonymous file. Never refill a previous mapping.
      import errno
      import mmap
      size = self.width * 1920 * 3 // 2
      try:
        src = os.memfd_create('fe-hud')
      except (OSError, AttributeError):
        return False
      try:
        try:
          # Reserve the guard as well. A sparse mapping can SIGBUS on a full tmpfs.
          os.posix_fallocate(src, 0, size + 128)
          out = mmap.mmap(src, size + 128)
        except (OSError, AttributeError):
          return False
        with out:
          self._yuv.convert(data, byte_count, out).release()
        self._yuv_ready = time.monotonic()
        position = 0
        while position < size:
          try:
            sent = os.sendfile(fd, src, position, size - position)
          except OSError as exc:
            if position or exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM):
              raise
            # Older kernels cannot splice a memfd into a pipe. No bytes
            # accepted yet. Keep this exact picture and the existing writer.
            self._pipe_trial = False
            picture = os.pread(src, size, 0)
            if len(picture) != size:
              raise OSError('Incomplete FE YUV input') from exc
            super()._write_all(fd, picture, size)
            return True
          if not 0 < sent <= size - position:
            raise OSError('Invalid FE YUV pipe transfer')
          position += sent
        return True
      finally:
        os.close(src)

    def _write_all(self, fd, data, byte_count):
      if self._yuv is not None:
        if self._pipe_trial:
          if self._write_yuv_pipe(fd, data, byte_count):
            return
          self._pipe_trial = False
        data = self._yuv.convert(data, byte_count)
        byte_count = data.nbytes
        self._yuv_ready = time.monotonic()
      return super()._write_all(fd, data, byte_count)

    def _ffmpeg_command(self, ffmpeg, encoder, output_muxer):
      if encoder != 'libx264' or self.gop != 1:
        raise ValueError('Jetson HUD expiry gate requires libx264 GOP=1')
      command = super()._ffmpeg_command(ffmpeg, encoder, output_muxer)
      # Input nobuffer discards the probe frame and loses input/output pairing.
      index = command.index('-fflags')
      del command[index:index + 2]
      index = command.index('-x264-params') + 1
      command[index] += ':aud=1'
      # Native FE: move the existing software conversion before the pipe.
      # Leave explicit trials and opt-outs independent. No allocation for
      # command previews, alternate loaders, or legacy launchers.
      native = (self._starting_ffmpeg and timing.get('native_panel_heap') is True
                and not any(key in os.environ for key in ('NEXO_FE_HUD_ENCODER_TRIAL', 'NEXO_FE_HUD_YUV_TRIAL',
                                                         'NEXO_FE_HUD_PIPE_TRIAL', 'NEXO_FE_HUD_RENDERER_TRIAL')))
      enabled = (
        (native or os.environ.get('NEXO_FE_HUD_ENCODER_TRIAL') == '1') and os.environ.get('NEXO_PANEL_OWNER') == '1'
        and ffmpeg == '/usr/bin/ffmpeg' and output_muxer == 'avi' and 'rawvideo' in command and 'rgba' in command
        and self.width in (462, 464) and self.height == 1920 and self.fps == 10 and self.ffmpeg_threads == 1
        and (self.encoder_width, self.encoder_height) == (self.width, self.height)
        and 'LD_PRELOAD' not in os.environ and 'GLIBC_TUNABLES' not in os.environ
        and not any(k.startswith('MALLOC_') for k in os.environ)
        and os.access('/usr/bin/env', os.X_OK)
      )
      if enabled:
        # Keep the first raw frame (no nobuffer). The exact size, format
        # and frame rate are supplied by the original command.
        threshold = 3407872
        if (self._starting_ffmpeg and (native or os.environ.get('NEXO_FE_HUD_YUV_TRIAL') == '1')
            and 'LD_LIBRARY_PATH' not in os.environ and command[command.index('-pix_fmt') + 1] == 'rgba'):
          scaler = None
          try:
            scaler = _YuvInput(self.width, self.height)
            if native:
              scaler.verify_black()
          except (AttributeError, ImportError, MemoryError, OSError, RuntimeError, TypeError, ValueError):
            if scaler is not None:
              scaler.close()
          else:
            self._native_yuv = native
            self._yuv = scaler
            command[command.index('-pix_fmt') + 1] = 'yuv420p'
            threshold = 1245184  # Keep a 1.27 MiB raw packet off the persistent heap.
        if native and self._yuv is None:
          return command  # Exact original RGBA command, including its allocator.
        command[1:1] = ['-probesize', '32', '-analyzeduration', '1']
        command[:0] = ['/usr/bin/env', f'MALLOC_MMAP_THRESHOLD_={threshold}']
      return command

    def submit_rgba(self, rgba, width, height):
      self.check_error()
      frame = {key: timing.get(key) for key in ('capture_mono', 'display_mode', 'frame_expires_mono', 'render_ms')}
      frame['render_bounds'] = timing.pop('render_bounds', None)
      frame['reason'] = (timing.get('input_gap') or {}).get('reason') if frame['display_mode'] == 'waiting_data' else None
      layout = (width, height, timing.get('portrait_upload', False), timing.get('flip_x', False))
      prime = layout != self._layout and frame.get('display_mode') == 'vehicle'
      # The renderer may already have submitted this exact neutral image
      # while waiting for the first snapshot. Its FIFO access unit is the
      # same safe fallback. Never trust a mode flag or an offline warning.
      reuse = (layout != self._layout and frame['display_mode'] == 'waiting_data'
               and frame['reason'] != 'tcp_interrupted' and rgba is waiting_frame(*layout, offline=False))
      if reuse:
        frame['neutral'] = True
      with self._hud_lock:
        # Under sustained encoder pressure leave room for a waiting frame.
        # Do not evict bytes already sent to FFmpeg or shift their leases.
        backlog = (not prime and frame['display_mode'] == 'vehicle' and len(self._hud_frames) >= 2
                   and all(item.get('display_mode') == 'vehicle' for item in self._hud_frames)
                   and type(self._hud_frames[0].get('capture_mono')) in (int, float)
                   and time.monotonic() - self._hud_frames[0]['capture_mono'] >= .1)
        queued = len(self._hud_frames)
        skip = backlog or queued + 1 + int(prime) > 4
        if not skip:
          if prime:
            self._hud_frames.append({'prime': True})
          self._hud_frames.append(frame)
      if skip:
        # Record the queue depth at the decision. Never hold up an encoded
        # picture while waiting for the diagnostic lock on the producer.
        timing['encoder_queue_skips'] = timing.get('encoder_queue_skips', 0) + 1
        HUD_TRACE.event('encoder_backlog' if backlog else 'encoder_queue_full', queued_frames=queued)
        return
      if prime:
        # Match guarded_capture's cache key so priming and a later input gap share one neutral frame.
        super().submit_rgba(waiting_frame(*layout, offline=False), width, height)
      if self._native_yuv and frame['display_mode'] == 'vehicle' and (prime or self._waiting_cached):
        # FFmpeg has consumed the synchronous neutral input. Drop expanded
        # warnings before allocating the vehicle's YUV buffer. Neither the
        # tile cache nor the reader's independent fallback IDR is affected.
        waiting_frame.cache_clear()
      # Only the single RGBA producer touches this mark. Exclude priming.
      self._yuv_ready = None
      started = time.monotonic()
      result = super().submit_rgba(rgba, width, height)
      # The reader can finish before this thread returns from the write.
      # Publish both times together. Never wait for them on the output path.
      returned = time.monotonic()
      mark = self._yuv_ready
      frame['submission'] = (started, returned, mark) if mark is not None and started <= mark <= returned else (started, returned)
      if prime or reuse:
        self._layout = layout
      if prime or frame.get('display_mode') == 'waiting_data':
        self._waiting_cached = True
      elif self._waiting_cached and self._safe_idr is not None and frame.get('display_mode') == 'vehicle':
        # Only the producer touches the pixel cache. The encoded fallback
        # is independent and remains ready on the USB writer thread.
        waiting_frame.cache_clear()
        self._waiting_cached = False
        self._trim_pending = os.environ.get('NEXO_PANEL_OWNER') == '1'
      # A cache clear can leave two large RGBA buffers in the libc heap.
      # Coalesce bursts and never wait for malloc_trim on either frame path.
      if self._trim_pending and not self._waiting_cached:
        now = time.monotonic()
        if now >= self._trim_after and (self._trim_worker is None or not self._trim_worker.is_alive()):
          self._trim_pending = False
          self._trim_after = now + 30.
          try:
            worker = threading.Thread(target=_release_waiting_heap, daemon=True, name='hud-pixel-release')
            worker.start()
            self._trim_worker = worker
          except (RuntimeError, OSError, MemoryError):
            pass  # The encoder has already accepted the vehicle frame.
      return result

    def _hud_access_unit(self, raw):
      # Yield ordinary settings from dequeue through packetization, including
      # the interval between a rejected first chunk and its neutral IDR.
      panel = getattr(self, 'usb_display', None)
      if not hasattr(panel, '_preparing_picture'):
        return self._deliver_picture(raw)
      panel._preparing_picture = True
      try:
        return self._deliver_picture(raw)
      finally:
        if not self._hud_frames and hasattr(panel, '_completed_picture'):
          panel._completed_picture = None
        panel._preparing_picture = False

    def _deliver_picture(self, raw):
      with self._hud_lock:
        if not self._hud_frames:
          raise RuntimeError('HUD encoded frame has no input freshness record')
        frame = self._hud_frames.popleft()
      if frame.get('prime'):
        self._safe_idr = raw
        return
      if frame.get('neutral'):
        self._safe_idr = raw  # Keep displaying this waiting frame as usual.
      mode = frame.get('display_mode')
      expires = frame.get('frame_expires_mono')
      encoded = time.monotonic()
      captured = frame['capture_mono']
      valid_capture = type(captured) in (int, float) and 0 <= captured <= encoded
      # Only the neutral warning may have no deadline. A corrupt or missing
      # vehicle lease must never keep the corresponding picture alive.
      invalid = mode == 'vehicle' and not (valid_capture and type(expires) in (int, float)
                                         and 0 <= expires <= captured + HUD_INPUT_LEASE_S)
      timing['encoder_wait_ms'] = (encoded - captured) * 1000 if valid_capture else None
      chunk_size = max(1, self.chunk_size)
      # Keep the FFmpeg timestamp separate from the handoff deadline. A
      # scheduling pause while splitting a picture can spend its last few ms.
      timing['output_reason'] = frame['reason']
      marks = (captured, encoded) if valid_capture else None
      submission = frame.get('submission')
      if marks and submission and captured <= submission[0] <= submission[1] <= encoded:
        marks += submission
      expired_at = encoded
      if not invalid and (expires is None or encoded < expires):
        chunks = self._packetize_h264_for_usb(raw, chunk_size)
        if expires is not None:
          expired_at = time.monotonic()
        if expires is None or expired_at < expires:
          expired_at = self._send_picture(chunks, mode, marks, expires, frame.get('render_bounds'))
      if expired_at is not None:
        timing['output_reason'] = 'invalid_vehicle_lease' if invalid else 'encoded_vehicle_expired'
        self.hud_expired_frames += 1
        timing['encoded_expired_frames'] = self.hud_expired_frames
        # Same FIFO picture: age at capture uses the receiver's corrected
        # timestamp (an upper bound with the NCM clock floor), not a fresh read.
        # Capture the original expiry, but never wait for the trace lock
        # before replacing an expired vehicle frame with the neutral IDR.
        timing['pending_encoder_expiry'] = dict(
          mode=mode, now=expired_at, lease_remaining_s=None if invalid else expires - expired_at,
          source_age_ms=None if invalid else (captured - expires + HUD_INPUT_LEASE_S) * 1000,
          render_ms=frame['render_ms'], wait_ms=timing['encoder_wait_ms'])
        try:
          # GOP=1 + repeat-headers: this independent neutral IDR has the same
          # dimensions/orientation and contains no vehicle or camera pixels.
          raw, mode = self._safe_idr, 'waiting_data'
          if raw is None:
            raise RuntimeError('Missing neutral HUD access unit')
          chunks = self._packetize_h264_for_usb(raw, chunk_size)
          # The cached IDR has no new FFmpeg submission. Keep the completed
          # write but do not attribute the discarded vehicle timings to it.
          self._send_picture(chunks, mode, None, None)
        finally:
          # Also retain the expiry on errors and on non-panel sinks.
          record_encoder_expiry(timing)
      timing['last_encoded_mode'] = mode
      HUD_TRACE.encoded(expired=False, mode=mode)
      # Optional file I/O and diagnostics locking must not consume a picture's
      # lease between the final check and dispatch. Record only what was sent.
      self._write_dump(raw)
      self._record_h264_unit('ffmpeg', raw, chunks)
      # No settings between chunks or ahead of a queued picture.
      if self._flush_brightness is not None and self._output_idle():
        self._flush_brightness(self._output_idle)

    def _output_idle(self):
      # Single reader. Never acquire the producer lock inside the USB lock.
      return not self._closing and not self._hud_frames

    def _send_picture(self, chunks, mode, marks, expires, render_bounds=None):
      """Return the expiry time only if nothing was written."""
      # Marks and lease belong to the dequeued frame, not the latest capture.
      timing.update(output_mode=mode, output_marks=marks, output_render_bounds=render_bounds)
      for index, chunk in enumerate(chunks):
        timing['output_final_chunk'] = index == len(chunks) - 1
        if not index and expires is not None:
          timing['first_chunk_deadline'] = expires
          try:
            self._send_h264_chunk(chunk, self.chunk_size, source='ffmpeg')
          except PictureExpired as exc:
            return exc.at
          finally:
            timing.pop('first_chunk_deadline', None)
        else:
          # Finish an already started access unit even if the lease expires.
          self._send_h264_chunk(chunk, self.chunk_size, source='ffmpeg')
      return None

    def _read_stdout(self):
      try:
        with BufferedReader(self._proc.stdout) as stream:
          # Use the existing reader while FFmpeg waits for its first RGBA
          # input. Never queue a picture or choose a mirror before capture.
          if self.width in (462, 464) and self.height == 1920 and os.environ.get('NEXO_PANEL_OWNER') == '1':
            try:
              _neutral_rows(self.width, self.height)
              if self._native_yuv and _compact_warnings:
                # Warm the offline tiles too, while FFmpeg consumes the
                # private primer. Never expand or enqueue a second picture.
                _neutral_rows(self.width, self.height, offline=True)
            except (ImportError, MemoryError, OSError, RuntimeError, ValueError):
              pass  # Still require a valid neutral image on actual submission.
          for picture in avi_pictures(stream):
            if self._closing:
              continue
            self._debug_stdout_reads += 1
            self._debug_stdout_bytes += len(picture)
            self._hud_access_unit(picture)
        if not self._closing:
          raise EOFError('FFmpeg video pipe closed during streaming')
      except BaseException as error:
        HUD_TRACE.event('encoder_read_failed', error_type=type(error).__name__)
        with self._condition:
          if not self._closing:
            self._error = error
          self._condition.notify_all()

  return Pipeline
