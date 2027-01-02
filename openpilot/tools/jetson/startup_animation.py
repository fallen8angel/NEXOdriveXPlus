"""Bounded HUD decoration in the existing RGBA/encoder/USB session."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import time
import uuid


ASSET = Path(__file__).with_name('nexo_startup.gif')
CLAIMS = Path('/opt/carrot-jetlink/updates/hud-startup.sqlite3')
FADE_S = .3


def decode(path=ASSET):
  from PIL import Image
  if path.stat().st_size > 2 * 1024 * 1024:
    raise ValueError('startup asset exceeds byte budget')
  # Stream the local asset. A corrupt GIF must not load every Pillow decoder
  # into the long-lived HUD process while probing unrelated image formats.
  with Image.open(path, formats=('GIF',)) as source:
    if (source.format != 'GIF' or source.width * source.height > 1024 * 576 or not 1 < source.n_frames <= 60
        or source.width * source.height * source.n_frames * 4 > 16 * 1024 * 1024):
      raise ValueError('startup asset exceeds frame budget')
    frames, ends, elapsed = [], [], 0.
    for i in range(source.n_frames):
      source.seek(i)
      duration = source.info.get('duration', 0) / 1000
      if not .02 <= duration <= 1.0:
        raise ValueError('invalid GIF timing')
      elapsed += duration
      if elapsed > 6:
        raise ValueError('startup asset exceeds time budget')
      # Pillow convert() already returns an independent image, even for RGBA.
      frames.append(source.convert('RGBA'))
      ends.append(elapsed)
  return frames, ends


def claim(cycle, path=CLAIMS):
  # Commit BEFORE showing pixels. A crash/write failure may skip animation,
  # but can never replay it after HUD/service/USB recovery. Keep across updates.
  path.parent.mkdir(parents=True, exist_ok=True)
  with closing(sqlite3.connect(path, timeout=0)) as db, db:
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS played (cycle TEXT PRIMARY KEY)')
    cursor = db.execute('INSERT OR IGNORE INTO played VALUES (?)', (cycle,))
    return cursor.rowcount == 1


def eligible(snapshot):
  session = (snapshot or {}).get('hud_ncm_session')
  return session if isinstance(session, str) and len(session) == 32 else None


def boot_key():
  return 'hud-boot:' + uuid.UUID(Path('/proc/sys/kernel/random/boot_id').read_text().strip()).hex


def _release_decoded_heap():
  # Reuse the native renderer's allocator check, only on the retiring GIF worker.
  try:
    from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
    trim_glibc_heap()
  except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
    pass


class StartupAnimation:
  def __init__(self, asset=ASSET, claim_cycle=claim, clock=time.monotonic, boot=boot_key, *, defer_decode=False, trim_after_playback=False):
    self.trim_after_playback = trim_after_playback
    self.boot = boot
    self.claim_cycle, self.clock = claim_cycle, clock
    self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hud-gif')
    self.asset = asset
    self.future = None if defer_decode else self.pool.submit(decode, asset)
    self.cycle = None
    self.started = None
    self.finished = False
    self.cached = None
    self.cached_key = None

  def cancel(self, reason="stale or missing data", *, completed=False):
    if self.cycle:
      print('HUD startup:', reason, flush=True)
      self.finished = True
    self.cycle = self.started = None
    self.cached = self.cached_key = None
    # Before the first claim a temporary gap can still be followed by startup.
    # Once finished, the long-lived HUD must not retain the decoded GIF via Future.
    if self.finished and self.future is not None:
      self.future = None
      # Do not queue cleanup on interrupted/unsafe frames or wait for libc.
      if completed and self.trim_after_playback:
        try:
          self.pool.submit(_release_decoded_heap)
        except RuntimeError:  # already shutting down
          pass
      self.pool.shutdown(wait=False, cancel_futures=not completed)

  def close(self):
    self.finished = True
    self.cancel()

  def compose(self, frame, source, current, *, portrait=False, flip_x=False):
    if self.finished:
      return frame
    cycle = eligible(source)
    if cycle is None or cycle != eligible(current) or (self.cycle and cycle != self.cycle):
      self.cancel('interrupted: NCM session changed or lost')
      return frame
    try:
      if not self.cycle:
        self.finished = True
        if not self.claim_cycle(self.boot()):
          self.close()
          print('HUD startup: duplicate boot claim', flush=True)
          return frame
        self.finished = False
        self.cycle = cycle
      if not all((s.get('hud_startup') or {}).get('safe') is True for s in (source, current)):
        self.cancel('skipped: unsafe or missing vehicle/alert metadata')
        return frame
      # A waiting renderer, duplicate boot or unsafe frame needs no GIF pixels.
      # Keep the first eligible frame live even if decoding finishes immediately.
      if self.future is None:
        self.future = self.pool.submit(decode, self.asset)
        return frame
      if not self.future.done():
        return frame
      frames, ends = self.future.result()
      from PIL import Image, ImageOps
      if self.started is None:
        self.started = self.clock()
        print('HUD startup: playing', flush=True)
      elapsed = self.clock() - self.started
      if elapsed < 0 or elapsed >= ends[-1] + FADE_S:
        del frames  # Release the local reference before the worker can trim.
        self.cancel('completed' if elapsed >= 0 else 'clock error', completed=elapsed >= 0)
        return frame
      index = next((i for i, end in enumerate(ends) if elapsed < end), len(frames) - 1)
      raw, width, height = frame
      key = (index, width, height, portrait, flip_x)
      if self.cached_key != key:
        # Only bytes escape compose(). Retire the old layer before allocating
        # the next full-size surface and drop the resized source after blending.
        self.cached = self.cached_key = None
        size = (height, width) if portrait else (width, height)
        layer = Image.new('RGBA', size, (0, 0, 0, 255))
        picture = ImageOps.contain(frames[index], size, Image.Resampling.LANCZOS)
        layer.alpha_composite(picture, ((size[0] - picture.width)//2, (size[1] - picture.height)//2))
        del picture
        if portrait:
          # A horizontal mirror followed by the panel rotation in one pass.
          layer = layer.transpose(Image.Transpose.TRANSVERSE if flip_x else Image.Transpose.ROTATE_270)
        elif flip_x:
          layer = layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.cached, self.cached_key = layer, key
      layer = self.cached
      if elapsed >= ends[-1]:
        # Borrow the live P frame only during blend. The renderer owns its
        # contiguous RGBA buffer until capture exits. Never cache this view.
        try:
          live = Image.frombuffer('RGBA', (width, height), raw, 'raw', 'RGBA', 0, 1)
        except (BufferError, TypeError):  # Non-contiguous input or unsupported binding.
          live = Image.frombytes('RGBA', (width, height), bytes(raw))
        layer = Image.blend(layer, live, min(1., (elapsed - ends[-1]) / FADE_S))
      return layer.tobytes(), width, height
    except Exception as error:
      self.finished = True
      self.cancel('failed')
      print('HUD startup skipped:', type(error).__name__, flush=True)
      return frame
