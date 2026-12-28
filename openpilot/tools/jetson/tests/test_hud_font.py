"""Jetson HUD atlas commit / rollback with a tiny simulated desktop GL texture."""
import ctypes as ct
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson import hud, hud_font as atlas
from openpilot.tools.nexo_usb import fe_check


@pytest.mark.parametrize('fault', [
  'ok', 'no_dsa', 'pbo', 'skip_rows', 'bound', 'mipmap', 'rgba', 'swizzle', 'filter',
  'allocation', 'wrong_storage', 'nonwhite', 'lost_alpha', 'driver_error', 'read_exception', 'assignment',
])
def test_only_verified_atlas_replaces_owned_texture(monkeypatch, capsys, fault):
  for key, value in (('WIDTH', 8), ('HEIGHT', 4), ('ROWS', 2)):
    monkeypatch.setattr(atlas, key, value)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  reads, deleted, uploads = [], [], []
  source = NS(id=7, width=8, height=4, mipmaps=2 if fault == 'mipmap' else 1, format=7 if fault == 'rgba' else 2)
  font = NS(texture=source)
  params = {7: {**atlas.SAMPLER, **dict(zip(atlas.SWIZZLE, [atlas.RED]*3 + [atlas.GREEN], strict=True))}, 9: {}}
  if fault == 'swizzle':
    params[7][atlas.SWIZZLE[-1]] = atlas.RED
  if fault == 'filter':
    params[7][0x2800] = 0x2600

  def state(key, out):
    out._obj.value = int((key == 0x88ED and fault == 'pbo') or (key == 0x0CF3 and fault == 'skip_rows'))
    if key == 0x8069 and fault == 'bound':
      out._obj.value = 7

  def level(tex, lod, key, out):
    assert lod == 0
    internal = atlas.RG8 if tex == 7 or fault == 'wrong_storage' else atlas.R8
    out._obj.value = {0x1000: 8, 0x1001: 4, 0x1003: internal}[key]

  def read(tex, lod, x, y, z, w, h, depth, fmt, dtype, size, ptr):
    assert (lod, x, z, w, h, depth, dtype) == (0, 0, 0, 8, 2, 1, atlas.UBYTE)
    assert size == (32 if tex == 7 else 16)
    reads.append((tex, y))
    if tex == 7:
      assert fmt == atlas.RG
      if fault == 'read_exception':
        raise OSError('no readback')
      data = bytearray([255, 0] * 16)
      data[1::2] = bytes(range(y*8, y*8 + 16))
      if fault == 'nonwhite' and y == 2:
        data[-2] = 254
    else:
      assert fmt == atlas.RED
      data = bytearray(uploads[-1])
      if fault == 'lost_alpha' and y == 2:
        data[-1] ^= 1
    ct.memmove(ptr, bytes(data), size)

  def make_texture(*args):
    if fault == 'assignment':
      raise TypeError('unsupported binding')
    return NS(id=args[0], format=args[4])

  gl = NS(glGetIntegerv=state, glGetTextureLevelParameteriv=level,
          glGetTextureParameteriv=lambda t, k, out: setattr(out._obj, 'value', params[t][k]),
          glGetError=lambda: int(fault == 'driver_error' and len(reads) == 3),
          glCreateTextures=lambda target, n, out: setattr(out._obj, 'value', 0 if fault == 'allocation' else 9),
          glTextureStorage2D=lambda *a: None, glTextureParameteri=lambda t, k, v: params[t].update({k: v}),
          glGetTextureSubImage=read, glTextureSubImage2D=lambda *a: uploads.append(ct.string_at(a[-1], 16)),
          glDeleteTextures=lambda n, name: deleted.append(name._obj.value))
  monkeypatch.setattr(atlas, '_desktop_gl', lambda: None if fault == 'no_dsa' else gl)
  rl = NS(Texture=make_texture, PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA=2, PIXELFORMAT_UNCOMPRESSED_GRAYSCALE=1))
  load = hud.observe_font(lambda: font, rl)
  assert load() is font and load() is font
  if fault == 'ok':
    assert deleted == [7] and (font.texture.id, font.texture.format) == (9, 1)
    assert [params[9][key] for key in atlas.SWIZZLE] == [1, 1, 1, atlas.RED]
    assert b''.join(uploads) == bytes(range(32))
  else:
    assert font.texture is source
    if fault in ('wrong_storage', 'nonwhite', 'lost_alpha', 'driver_error', 'read_exception', 'assignment'):
      assert deleted == [9]
    else:
      assert not deleted and not reads
  fe_check.memory_detail(dict(ok=True, performance=dict(read_only=True, processes=[], hud_pipeline=hud.RENDER_TIMING)))
  text = capsys.readouterr().out
  assert ('R8 전환' in text) == (fault == 'ok')
  assert ('기존 형식 유지' in text) == (fault != 'ok')


@pytest.mark.parametrize('version', [None, b'OpenGL ES 3.2', b'4.4', b'4.5beta'])
def test_skip_before_resolving_desktop_calls(monkeypatch, version):
  monkeypatch.setattr(atlas.ct, 'CDLL', lambda path: NS(glGetString=lambda key: version))
  assert atlas._desktop_gl() is None


@pytest.mark.parametrize('fault', ['ok', 'discarded', 'overwritten', 'gray', 'readback', 'padding', 'glyph'])
def test_crop_is_lossless_including_repeat_boundary(monkeypatch, fault):
  # Reduced texture dimensions, original number of glyphs and four-pixel padding.
  width, height, rows = 8, 32, 8
  for key, value in (('WIDTH', width), ('HEIGHT', height), ('ROWS', rows)):
    monkeypatch.setattr(atlas, key, value)
  recs = [NS(y=4., height=1.)] * 11940
  if fault == 'glyph':
    recs[-1] = NS(y=12., height=1.)
  font = NS(glyphCount=len(recs), recs=recs, glyphPadding=3 if fault == 'padding' else 4)
  target = atlas._storage_height(font)
  if fault in ('glyph', 'padding'):
    assert target == height
    return
  assert target == height//2
  src = bytearray(width*height)
  src[width*4] = 220
  src[-3:] = bytes([255, 127, 255])
  if fault == 'discarded':
    src[width*20] = 1
  if fault == 'overwritten':
    src[width*(target-1)] = 1
  dest = bytearray(width*target)

  def read(tex, lod, x, y, z, w, h, depth, fmt, dtype, size, ptr):
    start = y * width
    if tex == 7:
      data = bytearray([255, 0]*w*h)
      data[1::2] = src[start:start+w*h]
      if fault == 'gray' and y == 24:
        data[0] = 254
    else:
      data = dest[start:start+w*h]
      if fault == 'readback' and y == 8:
        data[-1] ^= 1
    assert len(data) == size
    ct.memmove(ptr, bytes(data), size)

  def write(tex, lod, x, y, w, h, fmt, dtype, ptr):
    assert 0 <= y <= target-h
    dest[width*y:width*(y+h)] = ct.string_at(ptr, w*h)

  gl = NS(glGetTextureSubImage=read, glTextureSubImage2D=write, glGetError=lambda: 0)
  assert atlas._copy_mask(gl, 7, 9, target) == (fault == 'ok')
  if fault == 'ok':
    assert dest == src[:width*(target-4)] + src[-width*4:]
