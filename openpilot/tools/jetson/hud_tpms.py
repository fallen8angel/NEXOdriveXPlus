"""Cache only the fixed FE tire icon in the private 1920x480 USB renderer.

The original bilinear samples differ slightly between the normal, swapped
and full-width panels. Keep one row set per placement, including both edges
of the half-pixel Y origin. Pressure values and alerts stay live.
"""
import ctypes as ct
import hashlib
from pathlib import Path
import weakref

from openpilot.tools.jetson import hud_font as atlas

OFFSETS = (0, 792, 796)
X, Y, W, H = 1010, 390, 104, 79
_INVERT = bytes(reversed(range(256)))
ICON_SHA = 'e1677020610d90cc99e0f8389b52dfaef9a71efeb39548cce697ae410bef66bd'


def _draw(rl, texture, offset):
  region = rl.Rectangle(0, H*OFFSETS.index(offset), W, H)
  rl.draw_texture_rec(texture, region, rl.Vector2(X, Y), rl.WHITE)


def _clear_sample(gl, rl, offset, color, target=None):
  # The verified 2D pass has no depth test. Clear just the RGBA texels
  # through desktop GL without changing the scissor box or the clear color.
  clear = getattr(gl, 'glClearTexSubImage', None)
  if target is not None and callable(clear):
    u, i = ct.c_uint, ct.c_int
    clear.argtypes, clear.restype = [u, i, i, i, i, i, i, i, u, u, ct.c_void_p], None
    clear(target.texture.id, 0, X+offset, 480-Y-H, 0, W, H, 1, 0x1908, atlas.UBYTE, (ct.c_ubyte * 4)(*color))
    return
  # compact() requires a private 1920x480 target with scissoring off.
  # Keep the original projection and unrestricted draw. Only the clear
  # needs to cover the exact bottom-left readback rectangle.
  api = getattr(rl, 'rl', None)
  if not all(callable(getattr(api, name, None)) for name in ('rlScissor', 'rlEnableScissorTest', 'rlDisableScissorTest')):
    return rl.clear_background(color)
  previous = (ct.c_int * 4)()
  gl.glGetIntegerv(0x0C10, previous)  # GL_SCISSOR_BOX
  if gl.glGetError():
    raise ValueError('Tire icon scissor query failed')
  api.rlEnableScissorTest()
  try:
    api.rlScissor(X+offset, 480-Y-H, W, H)
    rl.clear_background(color)
  finally:
    api.rlDisableScissorTest()
    api.rlScissor(*previous)


def _sample(gl, rl, target, original, offset, color=None, texture=None, expected=None):
  rl.begin_texture_mode(target)
  try:
    _clear_sample(gl, rl, offset, rl.BLANK if color is None else color, target)
    rl.rl_push_matrix()
    try:
      rl.rl_translatef(offset, 0, 0)
      if color is None:
        rl.rl_disable_color_blend()
      if texture is None:
        if not original():
          raise ValueError('Missing tire icon')
      else:
        _draw(rl, texture, offset)
      rl.rl_draw_render_batch_active()
    finally:
      if color is None:
        rl.rl_enable_color_blend()
      rl.rl_pop_matrix()
  finally:
    rl.end_texture_mode()
  # Even a missing black margin byte must fail the candidate comparison.
  pixels = ct.create_string_buffer(W*H*4) if expected is None else ct.create_string_buffer(expected.translate(_INVERT), W*H*4)
  gl.glGetTextureSubImage(target.texture.id, 0, X+offset, 480-Y-H, 0, W, H, 1, 0x1908, atlas.UBYTE, len(pixels), pixels)
  if gl.glGetError():
    raise ValueError('Tire icon readback failed')
  return pixels.raw


def _candidate(gl, rl, target, original):
  import numpy as np
  pixels = np.empty((len(OFFSETS), H, W, 4), np.uint8)
  for slot, offset in zip(pixels, OFFSETS, strict=True):
    data = _sample(gl, rl, target, original, offset)
    slot[:] = np.frombuffer(data, np.uint8).reshape(H, W, 4)[::-1]
    if not slot[:, :, 3].any():
      return None
  view = rl.Image(rl.ffi.cast('void *', pixels.ctypes.data), W, H*len(OFFSETS), 1, 7)
  texture = rl.load_texture_from_image(view)
  if not texture.id:
    return None
  try:
    if (texture.width, texture.height, texture.format) != (W, H*len(OFFSETS), 7):
      return None
    # Verify blending on this driver before releasing the original.
    for offset in OFFSETS:
      for color in (rl.BLACK, rl.WHITE):
        expected = _sample(gl, rl, target, original, offset, color)
        if expected != _sample(gl, rl, target, original, offset, color, texture, expected):
          return None
    result, texture = texture, None
    return result
  finally:
    if texture is not None:
      rl.unload_texture(texture)


def compact(renderer, rl):
  """Called once, before the first frame, only on the pinned hidden GL path."""
  old = getattr(renderer, '_tpms_car_texture', None)
  if not old or not old.id or (old.width, old.height, old.format) != (1448, 1086, 7):
    return False
  if (renderer.width, renderer.height, renderer.hidden) != (1920, 480, True):
    return False
  draw = type(renderer)._draw_tpms_car_icon
  path = draw.__globals__['TPMS_CAR_ICON_PATH']
  if (hashlib.sha256(Path(draw.__code__.co_filename).read_bytes()).hexdigest() != atlas.FE_RENDERER_SHA
      or hashlib.sha256(path.read_bytes()).hexdigest() != ICON_SHA):
    return False
  gl = atlas._desktop_gl()
  if not gl or rl.rl.rlGetActiveFramebuffer() or renderer._capture_target is not None:
    return False
  gl.glIsEnabled.argtypes, gl.glIsEnabled.restype = [ct.c_uint], ct.c_ubyte
  if (not gl.glIsEnabled(0x0BE2) or gl.glIsEnabled(0x0C11) or gl.glIsEnabled(0x0B71)  # Blend, no scissor or depth test.
      or any(atlas._integer(gl.glGetIntegerv, k) for k in atlas.PIXEL_STATE) or gl.glGetError()):
    return False
  target = renderer._get_capture_target()
  if (not target.id or not target.texture.id or (target.texture.width, target.texture.height, target.texture.format) != (1920, 480, 7)
      or not rl.rl.rlFramebufferComplete(target.id)):
    renderer._capture_target = None
    if target.id:
      rl.unload_render_texture(target)
    return False
  owner = weakref.ref(renderer)
  texture = _candidate(gl, rl, target, renderer._draw_tpms_car_icon)
  if texture is None:
    return False

  def icon():
    current = owner()
    if current._tpms_car_texture is not texture:
      return draw(current)
    matrix = rl.rl_get_matrix_transform()
    shift = matrix.m12
    if (shift not in OFFSETS or (current.width, current.height) != (1920, 480)
        or (matrix.m0, matrix.m5, matrix.m1, matrix.m4, matrix.m13) != (1, 1, 0, 0, 0)):
      # An unexpected layout must use the unmodified FE renderer.
      current._tpms_car_texture = current._load_icon_texture(path, 'TPMS NEXO')
      rl.unload_texture(texture)
      return draw(current)
    _draw(rl, texture, shift)
    return True

  renderer._draw_tpms_car_icon = icon
  renderer._tpms_car_texture = texture  # Normal close owns the replacement.
  rl.unload_texture(old)
  return True
