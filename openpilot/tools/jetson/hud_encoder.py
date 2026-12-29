"""Frame-delimited Jetson libx264 output. Only Annex B pictures go to USB."""
from collections import deque
from functools import lru_cache
from io import BufferedReader
import os
from pathlib import Path
import struct
import threading
import time

from openpilot.tools.jetson.hud_pipeline_trace import HUD_TRACE
from openpilot.tools.jetson.snapshot import HUD_INPUT_LEASE_S


_neutral_lock = threading.Lock()


def _neutral_rows(width, height):
  # The AVI reader and producer can reach the first warning concurrently.
  # lru_cache alone allows two callers to rasterize the same cache miss.
  with _neutral_lock:
    return _waiting_rows(width, height, True, False, False)


# The renderer runs hud.py via -m. Own the cache here so priming and capture
# share pixels even when the entry point isn't imported by its module name.
# Retain only the two neutral screens, not a history of mirror settings.
@lru_cache(maxsize=2)
def waiting_frame(width, height, portrait, flip_x=False, offline=False):
  """No cached vehicle pixels, camera, navigation or speed on an expired input."""
  if not portrait:
    return b''.join(_waiting_rows(width, height, False, flip_x, offline))
  rows = _waiting_rows(width, height, True, False, True) if offline else _neutral_rows(width, height)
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
  return padding + tuple(blocks) + padding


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


def _release_waiting_heap(offline_size=None):
  if offline_size is not None:
    # Prepare only immutable row blocks. No vehicle pixels, expanded
    # image, encoded packet, display state or mirror decision is cached.
    try:
      _waiting_rows(*offline_size, True, False, True)
    except (ImportError, MemoryError, OSError, ValueError):
      pass  # The producer can still create the warning on demand.

  try:
    from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
    trim_glibc_heap()
  except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
    pass  # Optional on non-glibc and older HUD packages.


def pipeline_class(original, timing):
  class Pipeline(original):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self._hud_frames = deque()
      self._hud_lock = threading.Lock()
      self.hud_expired_frames = 0
      self._layout = None
      self._safe_idr = None
      self._waiting_cached = False
      self._trim_pending = False
      self._trim_after = 0.
      self._trim_worker = None
      self._prepare_offline = False
      self._flush_brightness = getattr(getattr(self, 'usb_display', None), 'flush_hud_brightness', None)

    def _resolve_ffmpeg_output_muxer(self, ffmpeg):
      if 'avi' not in self._available_ffmpeg_muxers(ffmpeg):
        raise RuntimeError('Jetson HUD requires the FFmpeg AVI muxer')
      return 'avi'

    def _ffmpeg_command(self, ffmpeg, encoder, output_muxer):
      if encoder != 'libx264' or self.gop != 1:
        raise ValueError('Jetson HUD expiry gate requires libx264 GOP=1')
      command = super()._ffmpeg_command(ffmpeg, encoder, output_muxer)
      # Input nobuffer discards the probe frame and loses input/output pairing.
      index = command.index('-fflags')
      del command[index:index + 2]
      index = command.index('-x264-params') + 1
      command[index] += ':aud=1'
      # Opt-in FE experiment only. Leave the installed HUD command intact.
      # A fixed glibc threshold keeps several 3.4 MiB raw RGBA packets
      # from accumulating in the child heap. Never change the parent heap.
      self._prepare_offline = (
        os.environ.get('NEXO_FE_HUD_ENCODER_TRIAL') == '1' and os.environ.get('NEXO_PANEL_OWNER') == '1'
        and ffmpeg == '/usr/bin/ffmpeg' and output_muxer == 'avi' and 'rawvideo' in command and 'rgba' in command
        and self.width in (462, 464) and self.height == 1920 and self.fps == 10 and self.ffmpeg_threads == 1
        and (self.encoder_width, self.encoder_height) == (self.width, self.height)
        and 'LD_PRELOAD' not in os.environ and 'GLIBC_TUNABLES' not in os.environ
        and not any(k.startswith('MALLOC_') for k in os.environ)
        and os.access('/usr/bin/env', os.X_OK)
      )
      if self._prepare_offline:
        # Keep the first raw frame (no nobuffer). The exact size, format
        # and frame rate are supplied by the original command.
        command[1:1] = ['-probesize', '32', '-analyzeduration', '1']
        command[:0] = ['/usr/bin/env', 'MALLOC_MMAP_THRESHOLD_=3407872']
      return command

    def submit_rgba(self, rgba, width, height):
      self.check_error()
      frame = {key: timing.get(key) for key in ('capture_mono', 'display_mode', 'frame_expires_mono', 'render_ms')}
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
        if backlog or len(self._hud_frames) + 1 + int(prime) > 4:
          # The output thread drains in order. Skip this new capture before
          # writing stdin, so a brief scheduling delay cannot reset the panel.
          timing['encoder_queue_skips'] = timing.get('encoder_queue_skips', 0) + 1
          HUD_TRACE.event('encoder_backlog' if backlog else 'encoder_queue_full', queued_frames=len(self._hud_frames))
          return
        if prime:
          self._hud_frames.append({'prime': True})
        self._hud_frames.append(frame)
      if prime:
        # Match guarded_capture's cache key so priming and a later input gap share one neutral frame.
        super().submit_rgba(waiting_frame(*layout, offline=False), width, height)
      result = super().submit_rgba(rgba, width, height)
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
            # After the first neutral IDR and fresh vehicle picture, the
            # existing release worker can warm the rare disconnect label.
            size = (width, height) if self._prepare_offline and layout[2] else None
            worker = threading.Thread(target=lambda: _release_waiting_heap(size), daemon=True, name='hud-pixel-release')
            worker.start()
            self._trim_worker = worker
            self._prepare_offline = False
          except (RuntimeError, OSError, MemoryError):
            pass  # The encoder has already accepted the vehicle frame.
      return result

    def _hud_access_unit(self, raw):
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
      now = encoded
      if not invalid and (expires is None or encoded < expires):
        chunks = self._packetize_h264_for_usb(raw, chunk_size)
        if expires is not None:
          now = time.monotonic()
      timing['output_reason'] = frame['reason']
      if invalid or (expires is not None and not now < expires):
        timing['output_reason'] = 'invalid_vehicle_lease' if invalid else 'encoded_vehicle_expired'
        self.hud_expired_frames += 1
        timing['encoded_expired_frames'] = self.hud_expired_frames
        # Same FIFO picture: age at capture uses the receiver's corrected
        # timestamp (an upper bound with the NCM clock floor), not a fresh read.
        HUD_TRACE.encoded(expired=True, mode=mode, now=now, lease_remaining_s=None if invalid else expires - now,
                          source_age_ms=None if invalid else (captured - expires + HUD_INPUT_LEASE_S) * 1000,
                          render_ms=frame['render_ms'], wait_ms=timing['encoder_wait_ms'])
        # GOP=1 + repeat-headers: this independent neutral IDR has the same
        # dimensions/orientation and contains no vehicle or camera pixels.
        raw, mode = self._safe_idr, 'waiting_data'
        if raw is None:
          raise RuntimeError('Missing neutral HUD access unit')
        chunks = self._packetize_h264_for_usb(raw, chunk_size)
      timing['output_mode'] = mode
      # Pair timestamps with the dequeued picture, not the latest capture.
      timing['output_marks'] = (captured, encoded) if valid_capture else None
      for index, chunk in enumerate(chunks):
        timing['output_final_chunk'] = index == len(chunks) - 1
        # A slow physical USB write can cross the lease between chunks. Finish
        # the frame to preserve framing; the next frame is independently gated.
        self._send_h264_chunk(chunk, self.chunk_size, source='ffmpeg')
      timing['last_encoded_mode'] = mode
      HUD_TRACE.encoded(expired=False, mode=mode)
      # Optional file I/O and diagnostics locking must not consume a picture's
      # lease between the final check and dispatch. Record only what was sent.
      self._write_dump(raw)
      self._record_h264_unit('ffmpeg', raw, chunks)
      # No settings between chunks or ahead of a queued picture.
      if self._flush_brightness is not None and not self._closing and not self._hud_frames:
        self._flush_brightness()

    def _read_stdout(self):
      try:
        with BufferedReader(self._proc.stdout) as stream:
          # Use the existing reader while FFmpeg waits for its first RGBA
          # input. Never queue a picture or choose a mirror before capture.
          if self.width in (462, 464) and self.height == 1920 and os.environ.get('NEXO_PANEL_OWNER') == '1':
            try:
              _neutral_rows(self.width, self.height)
            except (ImportError, MemoryError, OSError, ValueError):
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
