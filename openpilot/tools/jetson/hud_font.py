"""Lossless single-channel storage for the Jetson HUD's white Korean font atlas.

Keep raylib's original glyphs, metrics, pixel coordinates, padding and CPU images. Only the
newly loaded, private GL texture can change, before its first draw.
"""
import ctypes as ct
import re

WIDTH, HEIGHT, ROWS = 8192, 4096, 128
TEXTURE_2D, RG8, R8 = 0x0DE1, 0x822B, 0x8229
RED, GREEN, RG, UBYTE = 0x1903, 0x1904, 0x8227, 0x1401
SWIZZLE = (0x8E42, 0x8E43, 0x8E44, 0x8E45)
# Bilinear MIN/MAG, repeat S/T. Other samplers are outside the tested path.
SAMPLER = {0x2801: 0x2601, 0x2800: 0x2601, 0x2802: 0x2901, 0x2803: 0x2901}
# Pack/unpack buffers, row lengths, skip rows/pixels/images and image heights.
# Neither change bindings nor let GL interpret client pointers as buffer offsets.
PIXEL_STATE = (0x88ED, 0x88EF, 0x0D02, 0x0D03, 0x0D04, 0x0CF2, 0x0CF3, 0x0CF4,
               0x806B, 0x806C, 0x806D, 0x806E)


def _desktop_gl():
  gl = ct.CDLL('libGL.so.1')
  u, i, p = ct.c_uint, ct.c_int, ct.c_void_p
  gl.glGetString.argtypes, gl.glGetString.restype = [u], ct.c_char_p
  match = re.match(rb'^(\d+)\.(\d+)\b', gl.glGetString(0x1F02) or b'')
  if not match or tuple(map(int, match.groups())) < (4, 5):
    return None  # Requires desktop direct state access, never GLES or a missing context.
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
  return gl


def _integer(query, *args):
  value = ct.c_int()
  query(*args, ct.byref(value))
  return value.value


def _layout(gl, texture, internal, channels, height):
  return (all(_integer(gl.glGetTextureLevelParameteriv, texture, 0, key) == value
              for key, value in ((0x1000, WIDTH), (0x1001, height), (0x1003, internal)))
          and all(_integer(gl.glGetTextureParameteriv, texture, key) == value
                  for key, value in (*SAMPLER.items(), *zip(SWIZZLE, channels, strict=True)))
          and gl.glGetError() == 0)


def _storage_height(font):
  # All 11,940 FE glyphs must fit, including padding and bilinear sampling.
  # A power-of-two crop keeps normalized coordinates exact. Preserve the last
  # four rows for GL_REPEAT at the top edge and raylib's white corner tile.
  if (getattr(font, 'glyphCount', None) != 11940 or font.glyphPadding != 4
      or not font.recs or HEIGHT % (2*ROWS)):
    return HEIGHT
  for i in range(font.glyphCount):
    rect = font.recs[i]
    if not (4 <= rect.y and 0 <= rect.height and rect.y + rect.height + 5 < HEIGHT//2 - 4):
      return HEIGHT
  return HEIGHT//2


def _copy_mask(gl, source, dest, height):
  import numpy as np  # Already loaded by cluster_renderer.
  # Bounded strips avoid a second 64 MiB host copy. Width is aligned for all
  # legal pack/unpack alignments. Verify every source and destination texel.
  count = WIDTH * ROWS
  pair = np.empty((count, 2), np.uint8)
  alpha = np.empty(count, np.uint8)
  check = np.empty(count, np.uint8)
  # Read the lower half first. Only discard completely transparent rows.
  # The final strip of the retained half takes the original wrap boundary.
  tail = None
  for y in (*range(height, HEIGHT, ROWS), *range(0, height, ROWS)):
    gl.glGetTextureSubImage(source, 0, 0, y, 0, WIDTH, ROWS, 1, RG, UBYTE, pair.nbytes, pair.ctypes.data)
    if gl.glGetError() or pair[:, 0].min() != 255:
      return False
    alpha[:] = pair[:, 1]
    if y >= height:
      if y + ROWS == HEIGHT:
        tail = alpha[-4*WIDTH:].copy()
        if alpha[:-4*WIDTH].any():
          return False
      elif alpha.any():
        return False
      continue
    if tail is not None and y + ROWS == height:
      if alpha[-4*WIDTH:].any():
        return False
      alpha[-4*WIDTH:] = tail
    gl.glTextureSubImage2D(dest, 0, 0, y, WIDTH, ROWS, RED, UBYTE, alpha.ctypes.data)
    gl.glGetTextureSubImage(dest, 0, 0, y, 0, WIDTH, ROWS, 1, RED, UBYTE, count, check.ctypes.data)
    if gl.glGetError() or not np.array_equal(check, alpha):
      return False
  return True


def compact(font, rl):
  old = font.texture
  fmt = rl.PixelFormat
  if not old.id or (old.width, old.height, old.mipmaps, old.format) != (
    WIDTH, HEIGHT, 1, fmt.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA):
    return False
  gl = _desktop_gl()
  if gl is None or any(_integer(gl.glGetIntegerv, key) for key in PIXEL_STATE):
    return False
  if _integer(gl.glGetIntegerv, 0x8069) == old.id:  # GL_TEXTURE_BINDING_2D
    return False
  if not _layout(gl, old.id, RG8, (RED, RED, RED, GREEN), HEIGHT):
    return False
  height = _storage_height(font)
  discard = ct.c_uint()
  gl.glCreateTextures(TEXTURE_2D, 1, ct.byref(discard))
  try:
    new = discard.value
    if not new or gl.glGetError():
      return False
    gl.glTextureStorage2D(new, 1, R8, WIDTH, height)
    for key, value in (*SAMPLER.items(), *zip(SWIZZLE, (1, 1, 1, RED), strict=True)):
      gl.glTextureParameteri(new, key, value)
    if not _layout(gl, new, R8, (1, 1, 1, RED), height) or not _copy_mask(gl, old.id, new, height):
      return False
    # Transfer the verified texture to raylib in one assignment. Until here
    # every failure releases only the candidate, preserving the native atlas.
    previous = old.id
    font.texture = rl.Texture(new, WIDTH, height, 1, fmt.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE)
    discard.value = previous
    return True
  finally:
    if discard.value:
      gl.glDeleteTextures(1, ct.byref(discard))
