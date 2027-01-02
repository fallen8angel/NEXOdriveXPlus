"""Lossless single-channel storage for the Jetson HUD's white font atlases.

Keep raylib's original glyphs, metrics, pixel coordinates and padding. The
private renderer can reconstruct white/alpha CPU glyphs from their masks.
"""
from array import array
from bisect import bisect_right
from collections import OrderedDict
import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
import time
import zlib

WIDTH, HEIGHT, ROWS = 8192, 4096, 128
MAX_GLYPH_WIDTH = 64
GLYPH_ROWS = 40  # 32px pinned font + 4px padding on either side.
MASK_LIMIT = 512  # Same LRU length as Carrot world labels, counted in CPU glyphs.
HANGUL_FIRST, HANGUL_COUNT = 0xAC00, 11172
HANGUL_START = 11940 - HANGUL_COUNT
# Only this FE renderer uses the two guarded ImageDrawTextEx cache paths below.
FE_RENDERER_SHA = 'b3ab0ea2ec6b7a76a7e16c4330c8565b854168e7ef0e39047262c899be75c501'
LATIN_SIZE = (2048, 1024)
TEXTURE_2D, RG8, R8 = 0x0DE1, 0x822B, 0x8229
RED, GREEN, RG, UBYTE = 0x1903, 0x1904, 0x8227, 0x1401
SWIZZLE = (0x8E42, 0x8E43, 0x8E44, 0x8E45)
# Bilinear MIN/MAG, repeat S/T. Other samplers are outside the tested path.
SAMPLER = {0x2801: 0x2601, 0x2800: 0x2601, 0x2802: 0x2901, 0x2803: 0x2901}
# Pack/unpack buffers, row lengths, skip rows/pixels/images and image heights.
# Neither change bindings nor let GL interpret client pointers as buffer offsets.
PIXEL_STATE = (0x88ED, 0x88EF, 0x0D02, 0x0D03, 0x0D04, 0x0CF2, 0x0CF3, 0x0CF4,
               0x806B, 0x806C, 0x806D, 0x806E)


# libGL dispatches each call through the calling thread's current context.
# Share only the completed ctypes bindings, never the context or its capabilities.
_bound_gl = None


def asset_digest(path):
  """Check every byte again without holding the renderer or full TPMS PNG in the startup heap."""
  digest = hashlib.sha256()
  with path.open('rb', buffering=0) as stream:
    block = memoryview(bytearray(65536))
    while (size := stream.readinto(block)) != 0:
      if size is None:
        raise OSError('Incomplete HUD asset read')
      digest.update(block[:size])
  return digest.hexdigest()


def _desktop_gl():
  global _bound_gl
  gl = _bound_gl
  u, i, p = ct.c_uint, ct.c_int, ct.c_void_p
  if gl is None:
    gl = ct.CDLL('libGL.so.1')
    gl.glGetString.argtypes, gl.glGetString.restype = [u], ct.c_char_p
  match = re.match(rb'^(\d+)\.(\d+)\b', gl.glGetString(0x1F02) or b'')
  if not match or tuple(map(int, match.groups())) < (4, 5):
    return None  # Requires desktop direct state access, never GLES or a missing context.
  if gl is _bound_gl:
    return gl
  gl.glGetError.argtypes, gl.glGetError.restype = [], u
  for name, args in (
    ('glGetIntegerv', [u, p]), ('glGetTextureParameteriv', [u, u, p]),
    ('glGetTextureLevelParameteriv', [u, i, u, p]), ('glCreateTextures', [u, i, p]),
    ('glTextureStorage2D', [u, i, u, i, i]), ('glTextureParameteri', [u, u, i]),
    ('glTextureSubImage2D', [u, i, i, i, i, i, u, u, p]),
    ('glGetTextureSubImage', [u, i, i, i, i, i, i, i, u, u, i, p]),
    ('glDeleteTextures', [i, p]),
  ):
    fn = getattr(gl, name)
    fn.argtypes, fn.restype = args, None
  _bound_gl = gl
  return gl


def _integer(query, *args):
  value = ct.c_int()
  query(*args, ct.byref(value))
  return value.value


def _layout(gl, texture, internal, channels, width, height):
  return (all(_integer(gl.glGetTextureLevelParameteriv, texture, 0, key) == value
              for key, value in ((0x1000, width), (0x1001, height), (0x1003, internal)))
          and all(_integer(gl.glGetTextureParameteriv, texture, key) == value
                  for key, value in (*SAMPLER.items(), *zip(SWIZZLE, channels, strict=True)))
          and gl.glGetError() == 0)


def _storage_height(font, ffi=None):
  # All 11,940 FE glyphs must fit, including padding and bilinear sampling.
  # A power-of-two crop keeps normalized coordinates exact. Preserve the last
  # four rows for GL_REPEAT at the top edge and raylib's white corner tile.
  if (getattr(font, 'glyphCount', None) != 11940 or font.glyphPadding != 4
      or not font.recs or HEIGHT % (2*ROWS)):
    return HEIGHT
  if ffi is not None:
    # Only _packed_layout's verified raylib Rectangle table uses this path.
    # Match the scalar double-precision addition and strict wrap boundary.
    import numpy as np
    rects = np.frombuffer(ffi.buffer(font.recs, 16*font.glyphCount), np.float32).reshape(-1, 4)
    y, h = rects[:, 1], rects[:, 3]
    if y.min() >= 4 and h.min() >= 0 and np.add(y, h, dtype=np.float64).max() + 5 < HEIGHT//2 - 4:
      return HEIGHT//2
    return HEIGHT
  for i in range(font.glyphCount):
    rect = font.recs[i]
    if not (4 <= rect.y and 0 <= rect.height and rect.y + rect.height + 5 < HEIGHT//2 - 4):
      return HEIGHT
  return HEIGHT//2


def _upload_strip(gl, texture, y, width, rows, alpha, check):
  """Verify each R8 readback, even if adjacent rows have identical padding."""
  import numpy as np
  count = width * rows
  if alpha.nbytes != count or count > len(check):
    return False
  # A driver that leaves even one byte untouched must fail. Reuse the
  # verification buffer instead of allocating a boolean image per strip.
  target = np.frombuffer(check, np.uint8, count=count)
  np.bitwise_not(alpha.reshape(-1), out=target)
  gl.glTextureSubImage2D(texture, 0, 0, y, width, rows, RED, UBYTE, alpha.ctypes.data)
  gl.glGetTextureSubImage(texture, 0, 0, y, 0, width, rows, 1, RED, UBYTE, count, target.ctypes.data)
  return not gl.glGetError() and check.startswith(alpha, 0, count)


def _white_alpha(pair, alpha):
  """Extract alpha without allocating another strip or accepting nonwhite pixels."""
  import numpy as np
  if pair.dtype != np.uint8 or pair.shape != (alpha.size, 2) or not alpha.size:
    return False
  if not pair.flags.c_contiguous:
    # The lane icon supplies separate red and alpha columns of an RGBA image.
    if pair[:, 0].min() != 255:
      return False
    alpha[:] = pair[:, 1]
  else:
    # Gray is the low byte in each little-endian word. AND keeps all eight
    # bits set only if every gray value is 255, independently of alpha.
    words = pair.reshape(-1).view('<u2')
    if np.bitwise_and.reduce(words, initial=255) != 255:
      return False
    # Shifting a uint16 by eight guarantees the result fits in uint8.
    np.right_shift(words, 8, out=alpha, casting='unsafe')
  return True


def _copy_mask(gl, source, dest, height, pixels=None, size=None):
  import numpy as np  # Already loaded by cluster_renderer.
  # Bounded strips avoid a second 64 MiB host copy. Width is aligned for all
  # legal pack/unpack alignments. Verify every source and destination texel.
  width, source_height = size or (WIDTH, HEIGHT)
  # The 160px digit atlas needs no retained tail. After copying alpha,
  # reuse its RG download storage for the independent R8 readback.
  rows = min(64, ROWS) if size == LATIN_SIZE and pixels is None else ROWS
  count = width * rows
  check = bytearray(2 * count if pixels is None else count)
  if pixels is None:
    pair = np.frombuffer(check, np.uint8).reshape(count, 2)
  mask = pixels is not None and pixels.ndim == 1
  # Only a new, tightly packed alpha plane may bypass white-channel checks.
  if mask and (source or pixels.size != width*height or source_height != height or pixels.dtype != np.uint8 or not pixels.flags.c_contiguous):
    return False
  alpha = None if mask else np.empty(count, np.uint8)
  # Read the lower half first. Only discard completely transparent rows.
  # The final strip of the retained half takes the original wrap boundary.
  tail = None
  for y in (*range(height, source_height, rows), *range(0, height, rows)):
    if mask:
      alpha = pixels[y*width:y*width + count]
    else:
      if pixels is None:
        # The original gray channel must be white in every returned pixel.
        pair.fill(0)
        gl.glGetTextureSubImage(source, 0, 0, y, 0, width, rows, 1, RG, UBYTE, pair.nbytes, pair.ctypes.data)
      else:
        pair = pixels[y*width:y*width + count]
      if gl.glGetError() or not _white_alpha(pair, alpha):
        return False
    if y >= height:
      if y + rows == source_height:
        tail = alpha[-4*width:].copy()
        if alpha[:-4*width].any():
          return False
      elif alpha.any():
        return False
      continue
    if tail is not None and y + rows == height:
      if alpha[-4*width:].any():
        return False
      alpha[-4*width:] = tail
    if not _upload_strip(gl, dest, y, width, rows, alpha, check):
      return False
  return True


def compact(font, rl, *, latin=False):
  # The renderer also loads a separate 160 px font for speed and digits.
  # Its glyphs extend past the halfway point, so keep all rows.
  width, height = LATIN_SIZE if latin else (WIDTH, HEIGHT)
  if latin and (font.baseSize, font.glyphCount, font.glyphPadding) != (160, 95, 4):
    return False
  old = font.texture
  fmt = rl.PixelFormat
  if not old.id or (old.width, old.height, old.mipmaps, old.format) != (
    width, height, 1, fmt.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA):
    return False
  gl = _desktop_gl()
  if gl is None or any(_integer(gl.glGetIntegerv, key) for key in PIXEL_STATE):
    return False
  if _integer(gl.glGetIntegerv, 0x8069) == old.id:  # GL_TEXTURE_BINDING_2D
    return False
  if not _layout(gl, old.id, RG8, (RED, RED, RED, GREEN), width, height):
    return False
  return _replace(gl, font, rl, height if latin else _storage_height(font), size=(width, height))


def compact_lane(renderer, rl):
  """Reuse the verified white/alpha mask path for the FE lane icon."""
  import numpy as np
  old = getattr(renderer, '_lfa_lane_texture', None)
  if (not old or not old.id or (old.width, old.height, old.mipmaps, old.format) != (256, 128, 1, 7)):
    return False
  gl = _desktop_gl()
  if (gl is None or any(_integer(gl.glGetIntegerv, k) for k in PIXEL_STATE)
      or _integer(gl.glGetIntegerv, 0x8069) == old.id
      or not _layout(gl, old.id, 0x8058, (RED, GREEN, 0x1905, 0x1906), 256, 128)):
    return False
  # Unwritten source pixels must fail the white-channel check even
  # when the allocator reuses a previous icon and GL reports no error.
  pixels = np.zeros((256 * 128, 4), np.uint8)
  gl.glGetTextureSubImage(old.id, 0, 0, 0, 0, 256, 128, 1, 0x1908, UBYTE, pixels.nbytes, pixels.ctypes.data)
  if gl.glGetError() or pixels[:, :3].min() != 255:
    return False
  return _replace(gl, renderer, rl, 128, pixels[:, ::3], (256, 128), attribute='_lfa_lane_texture')


def _replace(gl, font, rl, height, pixels=None, size=None, *, upload=None, attribute='texture'):
  width, _ = size or (WIDTH, HEIGHT)
  previous = getattr(font, attribute).id
  discard = ct.c_uint()
  gl.glCreateTextures(TEXTURE_2D, 1, ct.byref(discard))
  try:
    new = discard.value
    if not new or gl.glGetError():
      return False
    gl.glTextureStorage2D(new, 1, R8, width, height)
    for key, value in (*SAMPLER.items(), *zip(SWIZZLE, (1, 1, 1, RED), strict=True)):
      gl.glTextureParameteri(new, key, value)
    if not _layout(gl, new, R8, (1, 1, 1, RED), width, height):
      return False
    if upload is not None:
      if previous or not upload(new):
        return False
    elif not _copy_mask(gl, previous, new, height, pixels, size):
      return False
    # Transfer the verified texture to raylib in one assignment. Until here
    # every failure releases only the candidate, preserving the original.
    setattr(font, attribute, rl.Texture(new, width, height, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE))
    discard.value = previous
    return True
  finally:
    if discard.value:
      gl.glDeleteTextures(1, ct.byref(discard))


def _glyph_rectangles(font, ffi, grayscale):
  """Make raylib 5.5's row layout in batches, using read-only views of its glyphs."""
  import numpy as np
  # Unsupported layouts use the original GenImageFontAtlas path.
  if (ffi.sizeof('GlyphInfo') != 40 or ffi.sizeof('void *') != 8 or ffi.offsetof('GlyphInfo', 'image') != 16
      or tuple(ffi.offsetof('Image', key) for key in ('data', 'width', 'height', 'format')) != (0, 8, 12, 20)
      or ffi.sizeof('Rectangle') != 16 or tuple(ffi.offsetof('Rectangle', k) for k in ('x', 'y', 'width', 'height')) != (0, 4, 8, 12)):
    return None
  if not font.glyphs:
    return None
  buf = ffi.buffer(font.glyphs, font.glyphCount*40)
  fields = np.ndarray((font.glyphCount, 4), np.int32, buffer=buf, offset=24, strides=(40, 4))
  data = np.ndarray(font.glyphCount, np.uintp, buffer=buf, offset=16, strides=(40,))
  w, h, _, fmt = fields.T
  if (w.min() < 0 or w.max() > MAX_GLYPH_WIDTH or h.min() < 0 or h.max() > GLYPH_ROWS
      or np.any((w != 0) & (h != 0) & ((data == 0) | (fmt != grayscale)))):
    return None
  return _row_layout(fields[:, :2])


def _row_layout(sizes, rects=None):
  import numpy as np
  w = sizes[:, 0]
  # x starts at 4. Wrap before the glyph whose padded right edge reaches WIDTH.
  edges = np.empty(len(w) + 1, np.int32)
  edges[0] = 0
  # At most 11,940 cells of 72 px. Keep both widths and running totals
  # in the same int32 buffer instead of promoting the scan to int64.
  np.add(w, 8, out=edges[1:])
  np.cumsum(edges[1:], dtype=np.int32, out=edges[1:])
  if rects is None:
    rects = np.empty((len(w), 4), np.float32)
  rects[:, 2:] = sizes
  start, y = 0, 4
  while start < len(w):
    origin = int(edges[start]) - 4
    end = int(edges.searchsorted(np.int32(origin + WIDTH))) - 1
    if end <= start:
      return None
    rects[start:end, 0] = edges[start:end] - origin
    rects[start:end, 1] = y
    start, y = end, y + GLYPH_ROWS
  return rects


def _packed_layout(font, rl):
  """Require the pinned raylib 5.5 rectangle layout before streaming pixels."""
  if (font.glyphCount, font.baseSize, font.glyphPadding, WIDTH, HEIGHT) != (11940, 32, 4, 8192, 4096):
    return False
  ffi = rl.ffi
  rects = _glyph_rectangles(font, ffi, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE)
  if rects is None:
    return False
  return _install_rects(font, rl, rects)


def _verified_rects(rects):
  return hashlib.sha256(rects).hexdigest() == 'ee6f3e533c1937e75237e3e43ae0169d6c2a5ac8f1c2f5c974d9d4ddf6c84d0b'


def _install_rects(font, rl, rects):
  ffi, lib = rl.ffi, rl.rl
  if not _verified_rects(rects):
    return False
  # UnloadFont owns this rectangle block.
  data = ffi.from_buffer(rects)
  font.recs = ffi.cast('Rectangle *', lib.MemAlloc(len(data)))
  if not font.recs:
    raise MemoryError
  ffi.memmove(font.recs, data, len(data))
  return True


class _MaskBlocks:
  """One SHA-256 per short span of the pinned atlas, including padding and rectangle order."""
  GROUP = 8

  def __init__(self, ffi):
    self.ffi = ffi
    self.starts = array('H')
    self.hashes = bytearray()

  def restore_index(self):
    # This index is derived from the pinned FE bitmap and rectangle table.
    # It saves a strided CPU copy and a second digest pass over the atlas.
    # Every strip is still read back from GL and checked byte for byte.
    if self.GROUP != 8 or self.starts.itemsize != 2 or self.starts or self.hashes:
      return False
    count = 1425
    try:
      with _BITMAP.with_suffix('.idx').open('rb') as stream:
        raw = stream.read(count*34+1)
    except OSError:
      return False
    if len(raw) != count*34 or hashlib.sha256(raw).hexdigest() != '319de57ea6bcad5dc8ed6e1802e03680481e84ce9e16de53f3f7329ac87b0c12':
      return False
    self.starts.frombytes(raw[:count*2])
    self.hashes = raw[count*2:]
    return True

  def _region(self, font, first, end):
    # Bind all original rectangles, including order and exact crop, to the
    # same SHA-256 as the pixels. _packed_layout has pinned the entire table.
    left, right = font.recs[first], font.recs[end-1]
    x, y = int(left.x), int(left.y)
    width = (int(right.x + right.width) - x + 7) & ~7
    rects = self.ffi.buffer(font.recs + first, (end-first)*self.ffi.sizeof('Rectangle'))
    return x, y, width, hashlib.sha256(rects)

  def record(self, font, first, end, alpha):
    for start in range(first, end, self.GROUP):
      x, _, width, digest = self._region(font, start, min(start + self.GROUP, end))
      # Copy strided rows in C, without building a second bytes object.
      digest.update(alpha[:, x:x+width].copy(order='C'))
      self.starts.append(start)
      self.hashes.extend(digest.digest())

  def read(self, gl, texture, font, index, x, y, w, h):
    n = bisect_right(self.starts, index) - 1
    if (n < 0 or not HANGUL_START <= index < font.glyphCount == HANGUL_START + HANGUL_COUNT
        or font.glyphs[index].value != HANGUL_FIRST + index - HANGUL_START):
      return None
    first = self.starts[n]
    end = self.starts[n+1] if n+1 < len(self.starts) else font.glyphCount
    if not first <= index < end <= min(font.glyphCount, first + self.GROUP):
      return None
    left, top, width, digest = self._region(font, first, end)
    if (not 0 < width <= self.GROUP*72 or not 0 <= left <= x <= x+w <= left+width <= WIDTH
        or not 0 <= y == top <= HEIGHT//2 - GLYPH_ROWS or (w, h) != (font.recs[index].width, font.recs[index].height)):
      return None
    # One readback even on a cache miss. Never mix rows, or allow a
    # corrupted adjacent glyph to supply the requested CPU image.
    buf = bytearray(width*GLYPH_ROWS)
    gl.glGetTextureSubImage(texture, 0, left, y, 0, width, GLYPH_ROWS, 1, RED, UBYTE, len(buf), ct.addressof(ct.c_ubyte.from_buffer(buf)))
    if gl.glGetError():
      return None
    digest.update(buf)
    if digest.digest() != self.hashes[n*32:n*32+32]:
      return None
    # Pack the requested rows only after verifying the entire readback.
    return _mask_crop(buf, width, x-left, w, h)


def _mask_crop(buf, stride, left, width, height):
  import numpy as np
  # Treat a row as one opaque item. Skip the alignment padding and adjacent
  # glyphs in C instead of slicing and joining up to 40 bytearrays.
  rows = np.ndarray(height, dtype=f'V{width}', buffer=buf, offset=left, strides=(stride,))
  return rows.tobytes()


def _read_mask(renderer, font, index):
  """Restore one original R8 mask from the verified atlas on the render thread."""
  gl, texture, hashes = renderer._fe_mask_store
  if (font.texture.id, font.texture.width, font.texture.height) != (texture, WIDTH, HEIGHT//2):
    return None
  rect, image = font.recs[index], font.glyphs[index].image
  x, y, w, h = int(rect.x), int(rect.y), image.width, image.height
  stride = (w + 7) & ~7  # Valid with every legal GL_PACK_ALIGNMENT, without changing GL state.
  if not (0 < w <= 64 and 0 < h <= GLYPH_ROWS and 0 <= x <= WIDTH - stride and 0 <= y <= HEIGHT//2 - h):
    return None
  if any(_integer(gl.glGetIntegerv, key) for key in PIXEL_STATE) or gl.glGetError():
    return None
  if index >= HANGUL_START and isinstance(hashes, _MaskBlocks):
    return hashes.read(gl, texture, font, index, x, y, w, h)
  buf = ct.create_string_buffer(stride*h)
  gl.glGetTextureSubImage(texture, 0, x, y, 0, stride, h, 1, RED, UBYTE, len(buf), buf)
  if gl.glGetError():
    return None
  mask = _mask_crop(buf, stride, 0, w, h)
  if index < HANGUL_START:
    entry = renderer._fe_extra_masks.get(font.glyphs[index].value)
    if entry is None or entry[0] != index:
      return None
    expected = entry[1]
  else:
    start = (index - HANGUL_START)*32
    expected = hashes[start:start+32]
  return mask if hashlib.sha256(mask).digest() == expected else None


def _expand_mask(glyph, rl, mask=None):
  # The original black/white coverage is the atlas alpha. Install a raylib
  # allocation only once, keeping UnloadFont ownership even on failure.
  ffi, lib = rl.ffi, rl.rl
  image = glyph.image
  count = image.width * image.height
  old = ffi.new('Image *', image)
  data = lib.MemAlloc(2*count)
  if not data:
    raise MemoryError
  try:
    # Use the same bounded interleave as the Latin cache. A single
    # contiguous transfer avoids two strided memoryview assignments.
    raw = bytearray(b'\xff') * (2*count)
    raw[1::2] = mask if mask is not None else memoryview(ffi.buffer(image.data, count))
    memoryview(ffi.buffer(data, 2*count))[:] = raw
  except BaseException:
    lib.MemFree(data)
    raise
  image.data = data
  image.format = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA
  if old[0].data:
    lib.UnloadImage(old[0])


def defer_latin(renderer, rl):
  """Keep infrequent 160 px CPU glyphs compressed until the first ImageDrawTextEx."""
  font = renderer._font
  if not renderer._owns_font or (font.baseSize, font.glyphCount, font.glyphPadding) != (160, 95, 4):
    return
  if not all(getattr(getattr(renderer, name, None), '_fe_masks', None) is rl
             for name in ('_create_stroked_text_texture', '_world_label_texture')):
    return
  import numpy as np
  packed = {}
  scratch = np.empty(24*1024, np.uint8)
  for index in range(95):
    glyph = font.glyphs[index]
    image = glyph.image
    if (glyph.value != 32 + index or image.format != rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA
        or image.mipmaps != 1 or not image.data or not 0 < image.width <= 320 or not 0 < image.height <= 320):
      return
    if glyph.value != ord('?'):  # Leave raylib's fallback '?' available for unsupported codepoints.
      # Verify the CPU crop independently of the already compacted GL atlas.
      # Reuse one alpha strip for the pinned font (largest crop 22,040 pixels).
      count = image.width*image.height
      pixels = np.frombuffer(rl.ffi.buffer(image.data, 2*count), np.uint8)
      if scratch.size < count:
        scratch = np.empty(count, np.uint8)
      if not _white_alpha(pixels.reshape(-1, 2), scratch[:count]):
        return
      # Each glyph is independent. Short runs of flat alpha need neither
      # a 32 KiB history nor a full default DEFLATE hash table.
      encoder = zlib.compressobj(1, wbits=11, memLevel=5, strategy=zlib.Z_RLE)
      packed[index] = encoder.compress(scratch[:count]) + encoder.flush()
      del pixels  # Drop the borrowed image view before any UnloadImage call.
  # Only release memory once every non-fallback image has a recoverable copy.
  try:
    old = rl.ffi.new('Image *')
  except MemoryError:
    return  # Keep the entire font intact if the ownership transfer cannot start.
  renderer._fe_latin = font
  renderer._fe_packed_latin = packed
  for index in packed:
    image = font.glyphs[index].image
    old[0] = image
    image.data = rl.ffi.NULL
    rl.rl.UnloadImage(old[0])


def _prepare_masks(renderer, font, text, rl, *, temporary=None):
  if font is not None and font is getattr(renderer, '_fe_latin', None):
    try:
      for char in text:
        index = ord(char) - 32
        if index not in renderer._fe_packed_latin:
          continue
        image = font.glyphs[index].image
        if image.data:
          continue
        if not (0 < image.width <= 320 and 0 < image.height <= 320):
          return False
        # Stop at the first excess pixel and require exactly one complete
        # stream before allocating the raylib image.
        count = image.width*image.height
        decoder = zlib.decompressobj()
        alpha = decoder.decompress(renderer._fe_packed_latin[index], count + 1)
        if len(alpha) != count or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
          return False
        raw = bytearray(b'\xff') * (2*len(alpha))
        raw[1::2] = alpha
        data = rl.rl.MemAlloc(len(raw))
        if not data:
          return False
        try:
          rl.ffi.memmove(data, raw, len(raw))
          image.data = data
          if temporary is not None:
            temporary.append(image)
        except BaseException:
          image.data = rl.ffi.NULL
          rl.rl.MemFree(data)
          raise
        if temporary is None:
          del renderer._fe_packed_latin[index]
    except (MemoryError, BufferError, AttributeError, OSError, TypeError, ValueError, OverflowError, zlib.error):
      return False
  if font is not None and font is getattr(renderer, '_fe_hangul', None):
    recent = getattr(renderer, '_fe_recent_masks', None)
    extra = getattr(renderer, '_fe_extra_masks', {})
    try:
      for char in text:
        code = ord(char)
        offset = code - HANGUL_FIRST
        if code in extra:
          # Negative offsets share the syllable LRU without colliding with it.
          offset = extra[code][0] - HANGUL_START
        elif not 0 <= offset < HANGUL_COUNT:
          continue
        glyph = font.glyphs[HANGUL_START + offset]
        if glyph.image.format == rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE:
          mask = None
          if not glyph.image.data:
            mask = _read_mask(renderer, font, HANGUL_START + offset)
            if mask is None:
              return False
          _expand_mask(glyph, rl, mask)
        elif glyph.image.format != rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA or not glyph.image.data:
          return False
        if recent is not None:
          recent[offset] = None
          recent.move_to_end(offset)
    except (MemoryError, BufferError, AttributeError, OSError, TypeError, ValueError, OverflowError, ct.ArgumentError):
      return False  # The existing cache miss path draws the verified GL atlas directly.
  return True


def _trim_masks(renderer, rl):
  # Only the two CPU label builders use these images. Keep every character
  # alive until the call returns, even if a single label exceeds the limit.
  recent = getattr(renderer, '_fe_recent_masks', None)
  if recent is None or len(recent) <= MASK_LIMIT or renderer._korean_font is not renderer._fe_hangul:
    return
  try:
    old = rl.ffi.new('Image *')
  except MemoryError:
    return  # Leave ownership with UnloadFont and retry on the next call.
  while len(recent) > MASK_LIMIT:
    offset, _ = recent.popitem(last=False)
    image = renderer._fe_hangul.glyphs[HANGUL_START + offset].image
    old[0] = image
    image.data = rl.ffi.NULL
    image.format = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE
    rl.rl.UnloadImage(old[0])


def defer_hangul(module, rl):
  """Defer the CPU images for 11,172 syllables in the single render thread."""
  cls = module.ClusterUiRenderer
  if asset_digest(Path(module.__file__)) != FE_RENDERER_SHA:
    return
  stroke, label = cls._create_stroked_text_texture, cls._world_label_texture
  if getattr(stroke, '_fe_masks', None) is rl:
    return

  def stroked(renderer, pending):
    # Stroked textures are built only on cache misses. Unpack Latin masks
    # for this draw, retaining their lossless copy for a later miss. World
    # labels still keep hot images, as that hook runs even on cache hits.
    owned = pending.font is not None and pending.font is getattr(renderer, '_fe_latin', None)
    temporary = [] if owned and os.environ.get('NEXO_PANEL_OWNER') == '1' else None
    try:
      if _prepare_masks(renderer, pending.font, pending.text, rl, temporary=temporary):
        return stroke(renderer, pending)
      return None
    finally:
      if temporary:
        for image in temporary:
          data = image.data
          image.data = rl.ffi.NULL
          rl.rl.MemFree(data)
      _trim_masks(renderer, rl)

  def world(renderer, text, size, color):
    font = renderer._font_for_text(text) if hasattr(renderer, '_fe_latin') else renderer._korean_font
    try:
      if _prepare_masks(renderer, font, text, rl):
        return label(renderer, text, size, color)
      return None
    finally:
      _trim_masks(renderer, rl)

  stroked._fe_masks = world._fe_masks = rl
  cls._create_stroked_text_texture, cls._world_label_texture = stroked, world


# Fixed bitmap data, generated with the existing FE loader. Never restore
# pointers, GL objects or process state. See tests/test_hud_font.py.
_BITMAP = Path(__file__).with_name('hud_glyphs.bin')
_BITMAP_SHA = 'a0154ce66dc778ccd9bb12b65bed15c645f52d3327c24d6a720375819d1fa708'


def _bitmap_source(ffi, *, borrow_strips=False):
  import sys
  if (sys.byteorder != 'little' or ffi.sizeof('GlyphInfo') != 40 or ffi.sizeof('void *') != 8
      or tuple(ffi.offsetof('GlyphInfo', k) for k in ('value', 'offsetX', 'offsetY', 'advanceX', 'image')) != (0, 4, 8, 12, 16)
      or tuple(ffi.offsetof('Image', k) for k in ('data', 'width', 'height', 'mipmaps', 'format')) != (0, 8, 12, 16, 20)
      or ffi.sizeof('Rectangle') != 16 or tuple(ffi.offsetof('Rectangle', k) for k in ('x', 'y', 'width', 'height')) != (0, 4, 8, 12)):
    return None
  # Verify the entire archive before decoding. Keep only the length and
  # digest of each prefix, not 2.51 MiB of compressed data during upload.
  path = _BITMAP
  prefix = hashlib.sha256()
  checks = []
  block = memoryview(bytearray(65536))
  try:
    with path.open('rb') as stream:
      for _ in range(1 + len(_strip_tops())):  # metrics followed by alpha strips
        header = stream.read(4)
        size = int.from_bytes(header, 'little')
        if len(header) != 4 or not 0 < size <= 65536 - 4:
          return None
        payload = block[:size]
        if stream.readinto(payload) != size:
          return None
        prefix.update(header)
        prefix.update(payload)
        checks.append((size, prefix.digest()))
      if stream.read(1) or prefix.hexdigest() != _BITMAP_SHA:
        return None
  except OSError:
    return None

  def rows():
    with path.open('rb') as stream:
      yield from _bitmap_rows(stream, native=_bitmap_decoder(), checks=checks, borrow_strips=borrow_strips)
  return rows()


def _bitmap_decoder():
  """Optional system zlib decoder. Only used for the fingerprinted FE strips."""
  try:
    lib = ct.CDLL(f'/usr/lib/{os.uname().machine}-linux-gnu/libdeflate.so.0')
    allocate = lib.libdeflate_alloc_decompressor
    allocate.argtypes, allocate.restype = [], ct.c_void_p
    release = lib.libdeflate_free_decompressor
    release.argtypes, release.restype = [ct.c_void_p], None
    inflate = lib.libdeflate_zlib_decompress_ex
    inflate.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                        ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    inflate.restype = ct.c_int
    return allocate, release, inflate
  except (AttributeError, OSError):
    return None


def _bitmap_rows(data, *, native=None, checks=None, borrow_strips=False):
  import numpy as np
  ctx = native[0]() if native else None
  try:
    scratch = None
    digest = hashlib.sha256() if ctx else None
    prefix = hashlib.sha256() if checks is not None else None
    sizes = (11940*32, 4*WIDTH, *(min(GLYPH_ROWS, HEIGHT//2-y)*WIDTH for y in range(4, HEIGHT//2, GLYPH_ROWS)))

    # Yield the return value directly. A local holding the decoded metrics
    # in this generator would pin 382,080 bytes until the first GL upload.
    def decode(chunk, n, scratch):
      if not ctx:
        decoder = zlib.decompressobj()
        decoded = decoder.decompress(chunk, n+1)
        if not decoder.eof or decoder.unused_data or len(decoded) != n:
          raise ValueError('Incomplete FE bitmap strip')
        return np.frombuffer(decoded, np.uint8)
      source = np.frombuffer(chunk, np.uint8)
      out = scratch[:n] if scratch is not None else np.empty(n, np.uint8)
      used = ct.c_size_t()
      # A null output count requires exactly n bytes. Reject trailing input.
      if native[2](ctx, source.ctypes.data, len(chunk), out.ctypes.data, n, ct.byref(used), None) or used.value != len(chunk):
        raise ValueError('Invalid FE bitmap strip')
      digest.update(out)
      return out

    for i, n in enumerate(sizes):
      if checks is None:
        size = int.from_bytes(data[:4], 'little')
        if not size or size+4 > len(data):
          raise ValueError('Incomplete FE bitmap strip')
        chunk, data = data[4:4+size], data[4+size:]
      else:
        # Never pass bytes from a replaced or modified file to either decoder.
        size, expected = checks[i]
        # Keep the largest output (metrics) paired with its smaller
        # input. After that, both decoders consume each alpha strip
        # synchronously so all strips can share a 64 KiB input buffer.
        if i == 0:
          block = memoryview(bytearray(4+size))
        elif i == 1:
          block = memoryview(bytearray(65536))
        raw = block[:4+size]
        if data.readinto(raw) != 4+size:
          raise ValueError('Changed FE bitmap strip')
        prefix.update(raw)
        if prefix.digest() != expected:
          raise ValueError('Changed FE bitmap strip')
        chunk = raw[4:]
      # Only the synchronous atlas upload releases each alpha strip
      # before the next. Metrics and ordinary results are independent.
      if ctx and borrow_strips and i and scratch is None:
        scratch = np.empty(max(sizes[1:]), np.uint8)
      yield decode(chunk, n, scratch)
    trailing = data if checks is None else data.read(1)
    if trailing:
      raise ValueError('Trailing FE bitmap data')
    # Exhausted before _replace transfers texture ownership.
    if ctx and digest.hexdigest() != '08b3d847cf76ce91584c19c728b111263416c3daa110ced4679fbde363c2d78b':
      raise ValueError('Unexpected FE bitmap pixels')
  finally:
    if ctx:
      native[1](ctx)


def _restore_metrics(font, rl, points, bitmap):
  import numpy as np
  ffi, lib = rl.ffi, rl.rl
  metrics = next(bitmap).view(np.int32).reshape(-1, 8)
  if (len(metrics) != font.glyphCount or not np.array_equal(metrics[:, 0], np.frombuffer(ffi.buffer(points), np.int32))
      or metrics[:, 4:6].min() < 0 or metrics[:, 4].max() > MAX_GLYPH_WIDTH or metrics[:, 5].max() > GLYPH_ROWS):
    raise ValueError('Unexpected FE glyph metrics')
  # Fill the verified 40-byte GlyphInfo layout in the single owned table.
  # Initialize all pointer words before transferring ownership to raylib.
  size = font.glyphCount * 40
  raw = lib.MemAlloc(size)
  if not raw:
    raise MemoryError
  try:
    block = np.frombuffer(ffi.buffer(raw, size), np.int32).reshape(-1, 10)
    block[:, :4], block[:, 6:] = metrics[:, :4], metrics[:, 4:]
    block[:, 4:6] = 0
    font.glyphs = ffi.cast('GlyphInfo *', raw)
  finally:
    if not font.glyphs:
      lib.MemFree(raw)
  # The owned glyph table now contains the same verified widths and heights.
  del metrics
  # Reconstruct directly in the final raylib table. Transfer ownership
  # only after the complete geometry and the strip offsets are available.
  size = font.glyphCount * 16
  raw = lib.MemAlloc(size)
  if not raw:
    raise MemoryError
  try:
    rects = np.frombuffer(ffi.buffer(raw, size), np.float32).reshape(-1, 4)
    if _row_layout(block[:, 6:8], rects) is None or not _verified_rects(rects):
      raise ValueError('Unexpected FE bitmap rectangles')
    ends = rects[:, 1].searchsorted(np.asarray(_strip_tops(), np.float32), side='right')
    font.recs = ffi.cast('Rectangle *', raw)
    return ends
  finally:
    if not font.recs:
      lib.MemFree(raw)


def _strip_tops():
  return (0, *range(4, HEIGHT//2, GLYPH_ROWS))


def _from_packed(gl, font, rl, *, checksums=None, extra=None, bitmap=None, row_end=None):
  """Stream and verify the full GPU atlas, discarding redundant CPU masks where supported."""
  import numpy as np
  if _storage_height(font, rl.ffi) != HEIGHT//2:
    return None
  ffi, lib = rl.ffi, rl.rl
  fmt = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA
  # With deferred masks only fallback glyphs and empty cells need CPU
  # images. Crop them individually, keeping the full R8 upload intact.
  crop_width = MAX_GLYPH_WIDTH if extra is not None else WIDTH
  strip = np.empty((GLYPH_ROWS, crop_width, 2), np.uint8)
  strip[:, :, 0] = 255
  indexed = bitmap is not None and isinstance(checksums, _MaskBlocks) and checksums.restore_index()
  if bitmap is None:
    scratch = np.empty((GLYPH_ROWS, WIDTH), np.uint8)
  check = bytearray(GLYPH_ROWS*WIDTH)
  atlas = ffi.new('Image *', [ffi.from_buffer(strip), crop_width, GLYPH_ROWS, 1, fmt])
  old = ffi.new('Image *')
  copy_rect = ffi.new('Rectangle *')

  elapsed = 0.

  def upload(texture):
    nonlocal elapsed
    i = 0
    # Keep the four transparent rows above the first glyph and the
    # original 3x3 white corner tile under the GL_REPEAT boundary.
    for index, y in enumerate(_strip_tops()):
      rows = 4 if y == 0 else min(GLYPH_ROWS, HEIGHT//2 - y)
      first = i
      if bitmap is None:
        alpha = scratch
        alpha.fill(0)
      else:
        alpha = next(bitmap).reshape(rows, WIDTH)
        i = row_end[index].item()
        for j in range(first, min(i, HANGUL_START)):
          glyph, rect = font.glyphs[j], font.recs[j]
          x, w, h = int(rect.x), glyph.image.width, glyph.image.height
          if w*h and j and glyph.value != ord('?'):
            extra[glyph.value] = (j, hashlib.sha256(alpha[:h, x:x+w].copy()).digest())
      while bitmap is None and i < font.glyphCount and font.recs[i].y == y:
        rect = font.recs[i]
        glyph = font.glyphs[i]
        w, h = glyph.image.width, glyph.image.height
        x = int(rect.x)
        if not (0 <= x <= x + w <= WIDTH and (x, w, h) == (rect.x, rect.width, rect.height) and 0 <= h <= rows):
          return False
        if w*h:
          # Copy the packed rows directly. The view must not outlive UnloadImage.
          alpha[:h, x:x+w] = memoryview(ffi.buffer(glyph.image.data, w*h)).cast('B', (h, w))
        if checksums is not None and i >= HANGUL_START:
          if not w*h or glyph.value != HANGUL_FIRST + i - HANGUL_START:
            return False
          if not isinstance(checksums, _MaskBlocks):
            checksums.extend(hashlib.sha256(ffi.buffer(glyph.image.data, w*h)).digest())
        elif extra is not None and i < HANGUL_START and w*h and i and glyph.value != ord('?'):
          # Mixed Korean labels use this same atlas for Latin, Jamo, and punctuation.
          # Keep both raylib fallback glyphs (index zero and '?') resident.
          if glyph.value in extra or glyph.value >= HANGUL_FIRST:
            return False
          extra[glyph.value] = (i, hashlib.sha256(ffi.buffer(glyph.image.data, w*h)).digest())
        # Null the fields so UnloadFont also works after a partial failure.
        old[0] = glyph.image
        glyph.image.data = ffi.NULL
        lib.UnloadImage(old[0])
        i += 1
      # Only the CPU crop path needs interleaved grayscale/alpha. Stream
      # deferred rows directly into the contiguous single-channel upload.
      end = min(i, HANGUL_START) if checksums is not None else i
      if first < end and extra is None:
        strip[:, :, 1] = alpha
      for j in range(first, end):
        if extra is not None and font.glyphs[j].value in extra:
          continue
        glyph = font.glyphs[j]
        w, h = glyph.image.width, glyph.image.height
        if bitmap is not None and w == h == 0:
          # The pinned bitmap has 399 empty cells. Mirror ImageFromImage's
          # empty descriptor without making a zero-byte raylib allocation.
          glyph.image.mipmaps, glyph.image.format = 1, fmt
          continue
        copy_rect[0] = font.recs[j]
        rect = copy_rect[0]
        rect.y = 0
        if extra is not None:
          if w > crop_width:
            return False
          x = int(rect.x)
          strip[:h, :w, 1] = alpha[:h, x:x+w]
          rect.x = 0
        glyph.image = lib.ImageFromImage(atlas[0], rect)
        if (glyph.image.width, glyph.image.height, glyph.image.format) != (w, h, fmt) or (w*h and not glyph.image.data):
          return False
      if bitmap is None and y + rows == HEIGHT//2:
        alpha[rows-3:rows, -3:] = 255
      if isinstance(checksums, _MaskBlocks) and i > max(first, HANGUL_START):
        if rows != GLYPH_ROWS:
          return False
        if not indexed:
          checksums.record(font, max(first, HANGUL_START), i, alpha)
      started = time.monotonic()
      if not _upload_strip(gl, texture, y, WIDTH, rows, alpha[:rows], check):
        return False
      elapsed += time.monotonic() - started
      del alpha
    return i == font.glyphCount and (bitmap is None or next(bitmap, None) is None)

  if _replace(gl, font, rl, HEIGHT//2, upload=upload):
    return elapsed*1000
  return None


def _from_image(gl, font, rl, atlas):
  """Mirror raylib 5.5 LoadFontFromMemory's CPU glyphs before uploading the mask."""
  import numpy as np
  ffi, lib = rl.ffi, rl.rl
  fmt = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA
  if (not atlas.data or atlas.height not in (HEIGHT//2, HEIGHT) or (atlas.width, atlas.mipmaps, atlas.format) != (WIDTH, 1, fmt)
      or _storage_height(font) != HEIGHT//2):
    return None
  # These images are owned by raylib. Keep the glyph array valid for UnloadFont
  # even if only part of it was converted. A CFFI field aliases its parent, so
  # save the old Image *by value* before transferring the new allocation.
  old = ffi.new('Image *')
  for i in range(font.glyphCount):
    rect, glyph = font.recs[i], font.glyphs[i]
    if not (0 <= rect.x <= rect.x + rect.width <= WIDTH and rect.width == glyph.image.width and rect.height == glyph.image.height):
      return None
    new = lib.ImageFromImage(atlas, rect)
    if (new.width, new.height, new.format) != (rect.width, rect.height, fmt) or (new.width and new.height and not new.data):
      lib.UnloadImage(new)
      return None
    old[0] = glyph.image
    glyph.image = new
    lib.UnloadImage(old[0])
  # No borrowed memory escapes this call. The atlas remains alive through readback.
  pixels = np.frombuffer(ffi.buffer(atlas.data, WIDTH*atlas.height*2), np.uint8).reshape(-1, 2)
  started = time.monotonic()
  if _replace(gl, font, rl, HEIGHT//2, pixels, (WIDTH, atlas.height)):
    return (time.monotonic() - started)*1000
  return None


def _atlas_points(renderer, rl):
  # defer_hangul pins both methods to the FE renderer and this raylib.
  # The one-time atlas upload needs the tuple only until CFFI copies it.
  load = renderer._navi_font_codepoints
  if (os.environ.get('NEXO_PANEL_OWNER') == '1' and os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL') in (None, '1')
      and all(getattr(getattr(renderer, name, None), '_fe_masks', None) is rl
              for name in ('_create_stroked_text_texture', '_world_label_texture'))):
    # The renderer also uses these ranges for its ordinary tuple. The
    # dedicated upload can instead fill one contiguous int buffer.
    ranges = getattr(type(renderer), '_navi_font_ranges', None)
    if (ranges and all(type(block) is range and block.step == 1 for block in ranges)
        and sum(map(len, ranges)) == 11940 and rl.ffi.sizeof('int') == 4):
      import numpy as np
      codes = np.empty(11940, np.int32)
      i = 0
      for block in ranges:
        codes[i:i+len(block)] = np.arange(block.start, block.stop, dtype=np.int32)
        i += len(block)
      return codes
    original = getattr(load, '__wrapped__', None)
    if (getattr(original, '__name__', None) == '_navi_font_codepoints'
        and callable(getattr(load, 'cache_info', None)) and not load.cache_info().currsize):
      return original()
  return load()


def direct(renderer, rl, size):
  """Skip the initial 64 MiB GPU upload for the exact FE font and pinned raylib only."""
  import raylib
  if size != 32 or raylib.__version__ != '5.5.0.4' or rl.rl is not raylib.rl:
    return None
  gl = _desktop_gl()
  if gl is None or any(_integer(gl.glGetIntegerv, key) for key in PIXEL_STATE) or gl.glGetError():
    return None
  ffi, lib = rl.ffi, rl.rl
  if not lib.GetFontDefault().texture.id:
    return None
  candidate = next((p for p in renderer._font_candidates() if p.exists()), None)
  if candidate is None or candidate.stat().st_size != 11409572:
    return None
  masks = all(getattr(getattr(renderer, name, None), '_fe_masks', None) is rl
              for name in ('_create_stroked_text_texture', '_world_label_texture'))
  grouped = masks and os.environ.get('NEXO_PANEL_OWNER') == '1' and os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL') in (None, '1')
  bitmap = _bitmap_source(ffi, borrow_strips=True) if grouped else None
  ttf = None
  if bitmap is None:
    ttf = candidate.read_bytes()
    if hashlib.sha256(ttf).hexdigest() != 'e1656b065f0249609b86139a30abba71f0a37edb2f0b325f6f7e9f5d35979de1':
      return None
  else:
    from openpilot.tools.jetson.hud_encoder import verified_panel_font
    if not verified_panel_font(candidate):
      return None
  codes = _atlas_points(renderer, rl)
  points = ffi.new('int[]', codes) if isinstance(codes, (tuple, list)) else ffi.from_buffer('int[]', codes)
  del codes
  if hashlib.sha256(ffi.buffer(points)).hexdigest() != '9fd6886fce63f206a1600d923fe5ffaefaa2378822be07649bfe0f61b79d90ae':
    return None
  font = ffi.new('Font *')
  font.baseSize, font.glyphCount, font.glyphPadding = size, len(points), 4
  recs = ffi.addressof(font[0], 'recs')
  transferred = False
  try:
    row_end = None
    if bitmap is not None:
      row_end = _restore_metrics(font, rl, points, bitmap)
    else:
      rl.set_trace_log_level(rl.TraceLogLevel.LOG_ERROR)
      try:
        font.glyphs = lib.LoadFontData(ffi.from_buffer('unsigned char[]', ttf), len(ttf), size, points, len(points), 0)
      finally:
        rl.set_trace_log_level(rl.TraceLogLevel.LOG_WARNING)
      if not font.glyphs:
        return None
    del ttf
    try:
      from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
      trim_glibc_heap()  # Return free TTF pages before allocating the 16 MiB R8 atlas.
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
      pass
    checksums = None
    if bitmap is None and not _packed_layout(font[0], rl):
      atlas = lib.GenImageFontAtlas(font.glyphs, recs, len(points), size, 4, 0)
      try:
        elapsed = _from_image(gl, font[0], rl, atlas)
      finally:
        lib.UnloadImage(atlas)
    else:
      if masks:
        checksums = _MaskBlocks(ffi) if grouped else bytearray()
      extra = {} if masks else None
      elapsed = _from_packed(gl, font[0], rl, checksums=checksums, extra=extra, bitmap=bitmap, row_end=row_end)
    if elapsed is None:
      return None
    result = font[0], elapsed
    if checksums is not None:
      if isinstance(checksums, _MaskBlocks):
        checksums.hashes = bytes(checksums.hashes)
      else:
        checksums = bytes(checksums)
      renderer._fe_extra_masks = extra
      renderer._fe_mask_store = (gl, result[0].texture.id, checksums)
      renderer._fe_hangul = result[0]
      renderer._fe_recent_masks = OrderedDict()
    renderer._owns_korean_font = True
    transferred = True
    return result
  finally:
    try:
      if bitmap is not None:
        bitmap.close()
    finally:
      if not transferred and font.glyphs:
        lib.UnloadFont(font[0])
