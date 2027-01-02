"""Jetson HUD atlas commit / rollback with a tiny simulated desktop GL texture."""
import ctypes as ct
from copy import copy
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.tools.jetson import hud, hud_font as atlas
from openpilot.tools.nexo_usb import fe_check


@pytest.mark.parametrize('fault', [
  'ok', 'no_dsa', 'pbo', 'skip_rows', 'bound', 'mipmap', 'rgba', 'swizzle', 'filter',
  'allocation', 'wrong_storage', 'nonwhite', 'lost_alpha', 'driver_error', 'read_exception', 'assignment',
])
@pytest.mark.parametrize('latin', [False, True])
def test_only_verified_atlas_replaces_owned_texture(monkeypatch, capsys, fault, latin):
  for key, value in (('WIDTH', 8), ('HEIGHT', 4), ('ROWS', 2)):
    monkeypatch.setattr(atlas, key, value)
  monkeypatch.setattr(atlas, 'LATIN_SIZE', (8, 4))
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  reads, deleted, uploads = [], [], []
  source = NS(id=7, width=8, height=4, mipmaps=2 if fault == 'mipmap' else 1, format=7 if fault == 'rgba' else 2)
  font = NS(texture=source, baseSize=160, glyphCount=95, glyphPadding=4)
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
  if latin:
    monkeypatch.setattr(atlas, 'WIDTH', 32)
    monkeypatch.setattr(atlas, 'HEIGHT', 16)
    monkeypatch.setattr(atlas, '_storage_height', lambda *_: pytest.fail('Latin atlas must never be cropped'))
    monkeypatch.setitem(sys.modules, 'raylib', NS(__version__='5.5.0.4'))
    renderer = NS(_font=font, _owns_font=True)
    load = hud.observe_font(lambda obj: None, rl)
    assert load(renderer) is None and load(renderer) is None
    assert 'start_font_r8' not in hud.RENDER_TIMING
  else:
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
  if latin:
    return
  fe_check.memory_detail(dict(ok=True, performance=dict(read_only=True, processes=[], hud_pipeline=hud.RENDER_TIMING)))
  text = capsys.readouterr().out
  assert ('R8 전환' in text) == (fault == 'ok')
  assert ('기존 형식 유지' in text) == (fault != 'ok')


@pytest.mark.parametrize('version', [None, b'OpenGL ES 3.2', b'4.4', b'4.5beta'])
def test_skip_before_resolving_desktop_calls(monkeypatch, version):
  monkeypatch.setattr(atlas, '_bound_gl', None)
  monkeypatch.setattr(atlas.ct, 'CDLL', lambda path: NS(glGetString=lambda key: version))
  assert atlas._desktop_gl() is None


def test_reuse_only_complete_bindings_and_recheck_current_context(monkeypatch):
  monkeypatch.setattr(atlas, '_bound_gl', None)
  versions = iter((b'4.5', b'4.6', None, b'OpenGL ES 3.2', b'4.4', b'4.5'))
  loaded = []

  def load(path):
    loaded.append(path)
    gl = NS(glGetString=lambda key: next(versions))
    if len(loaded) > 1:
      for name in ('glGetError', 'glGetIntegerv', 'glGetTextureParameteriv', 'glGetTextureLevelParameteriv',
                   'glCreateTextures', 'glTextureStorage2D', 'glTextureParameteri', 'glTextureSubImage2D',
                   'glGetTextureSubImage', 'glDeleteTextures'):
        setattr(gl, name, NS())
    return gl

  monkeypatch.setattr(atlas.ct, 'CDLL', load)
  with pytest.raises(AttributeError):
    atlas._desktop_gl()
  assert atlas._bound_gl is None
  gl = atlas._desktop_gl()
  assert gl is not None
  for _ in range(3):
    assert atlas._desktop_gl() is None
  assert atlas._desktop_gl() is gl
  assert loaded == ['libGL.so.1'] * 2


@pytest.mark.parametrize('fault', ['ok', 'discarded', 'overwritten', 'gray', 'readback', 'padding', 'glyph'])
@pytest.mark.parametrize('direct', [False, True])
def test_crop_is_lossless_including_repeat_boundary(monkeypatch, fault, direct):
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
  pixels = None
  if direct:
    pixels = np.full((width*height, 2), 255, np.uint8)
    pixels[:, 1] = src
    if fault == 'gray':
      pixels[24*width, 0] = 254
  assert atlas._copy_mask(gl, 0 if direct else 7, 9, target, pixels) == (fault == 'ok')
  if fault == 'ok':
    assert dest == src[:width*(target-4)] + src[-width*4:]


@pytest.mark.parametrize('fault', ['ok', 'version', 'font', 'charset', 'glyphs', 'atlas', 'partial', 'upload', 'raised'])
def test_direct_ownership_and_fallback(monkeypatch, fault):
  # Give each image a unique token. A failed halfway conversion must release
  # both the replaced and the still-original images exactly once via raylib.
  released, calls, levels = [], [], []
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  monkeypatch.setattr(atlas, 'WIDTH', 8)
  monkeypatch.setattr(atlas, 'HEIGHT', 32)
  monkeypatch.setattr(atlas, '_storage_height', lambda f: 16)
  gl = NS(glGetIntegerv=lambda *a: None, glGetError=lambda: 0)
  monkeypatch.setattr(atlas, '_desktop_gl', lambda: gl)
  monkeypatch.setattr(atlas, '_replace', lambda *a: fault != 'upload')

  def image(name, valid=True):
    return NS(name=name, width=1, height=1, format=2, data=valid)

  def crop(im, rect):
    if fault == 'raised' and rect.x == 1:
      raise ValueError('simulated binding error')
    return image('crop' + str(rect.x), not (fault == 'partial' and rect.x == 1))

  class Font:
    glyphs = None
    texture = NS(id=0, height=16)
    recs = [NS(x=i, width=1, height=1) for i in range(2)]

    def __getitem__(self, index):
      return self

  def unload(font):
    released.extend(g.image.name for g in font.glyphs)

  def create(kind, *args):
    return {'Font *': Font(), 'Image *': [None], 'int[]': b'cp'}[kind]

  def generate(*args):
    return NS(name='atlas', width=8, height=32, mipmaps=1, format=2, data=None if fault == 'atlas' else bytes(512))

  ffi = NS(new=create, addressof=lambda f, key: f.recs, buffer=lambda x, *a: x, from_buffer=lambda _, x: x)
  glyphs = [NS(image=image(f'old{i}')) for i in range(2)]
  lib = NS(GetFontDefault=lambda: NS(texture=NS(id=5)), LoadFontData=lambda *a: None if fault == 'glyphs' else glyphs,
           GenImageFontAtlas=generate, ImageFromImage=crop, UnloadImage=lambda im: released.append(im.name), UnloadFont=unload)
  rl = NS(ffi=ffi, rl=lib, PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA=2), set_trace_log_level=levels.append,
          TraceLogLevel=NS(LOG_ERROR=5, LOG_WARNING=4))
  monkeypatch.setitem(sys.modules, 'raylib', NS(rl=lib, __version__='other' if fault == 'version' else '5.5.0.4'))
  file = NS(exists=lambda: True, stat=lambda: NS(st_size=11409572), read_bytes=lambda: b'ttf')
  renderer = NS(_font_candidates=lambda: [file], _navi_font_codepoints=lambda: [1, 2], _owns_korean_font=False)
  hashes = {b'ttf': 'e1656b065f0249609b86139a30abba71f0a37edb2f0b325f6f7e9f5d35979de1',
            b'cp': '9fd6886fce63f206a1600d923fe5ffaefaa2378822be07649bfe0f61b79d90ae'}
  hashes.update({k: '' for k, err in [(b'ttf', 'font'), (b'cp', 'charset')] if fault == err})
  monkeypatch.setattr(atlas, 'hashlib', NS(sha256=lambda b: NS(hexdigest=lambda: hashes[b])))
  monkeypatch.setitem(globals(), 'KOREAN_FONT_BASE_SIZE', 32)
  monkeypatch.setattr(atlas, 'compact', lambda *a: False)
  stock = object()

  def load(instance):
    calls.append(instance)
    return stock

  result = hud.observe_font(load, rl)(renderer)
  assert (result is stock) == (fault != 'ok')
  assert len(calls) == int(fault != 'ok') and renderer._owns_korean_font == (fault == 'ok')
  if fault == 'ok':
    assert sorted(released) == ['atlas', 'old0', 'old1']
    unload(result)
  assert levels == ([] if fault in ('version', 'font', 'charset') else [5, 4])
  expected = [] if fault in ('version', 'font', 'charset', 'glyphs') else ['old0', 'old1', 'atlas']
  if fault in ('ok', 'partial', 'upload', 'raised'):
    expected.extend(['crop0'] if fault == 'raised' else ['crop0', 'crop1'])
  assert sorted(released) == sorted(expected)


@pytest.mark.parametrize('owned,pin', [(False, '5.5.0.4'), (None, '5.5.0.4'), (True, None), (True, '5.5.0.3')])
def test_shared_or_unpinned_latin_font_is_untouched(monkeypatch, owned, pin):
  monkeypatch.setitem(sys.modules, 'raylib', NS(__version__=pin))
  monkeypatch.setattr(atlas, 'compact', lambda *a, **kw: pytest.fail('unexpected font rewrite'))
  renderer = NS(_font=object(), _owns_font=owned)
  assert hud.observe_font(lambda obj: None, NS())(renderer) is None


@pytest.mark.parametrize('change', [dict(baseSize=159), dict(glyphCount=94), dict(glyphPadding=3)])
def test_latin_font_requires_exact_metrics(monkeypatch, change):
  font = NS(**(dict(baseSize=160, glyphCount=95, glyphPadding=4) | change))
  assert not atlas.compact(font, None, latin=True)


@pytest.mark.parametrize('fault', ['layout', 'format', 'missing', 'alloc', 'ok', 'abi', 'wide', 'negative', 'height'])
def test_fixed_korean_layout_required_for_streaming(monkeypatch, fault):
  from cffi import FFI
  ffi = FFI()
  pad = 'int extra;' if fault == 'abi' else ''
  ffi.cdef(f'''
    typedef struct {{void *data; int width, height, mipmaps, format;}} Image;
    typedef struct {{int value, offsetX, offsetY, advanceX; Image image; {pad}}} GlyphInfo;
    typedef struct {{float x, y, width, height;}} Rectangle;
  ''')
  glyphs = ffi.new('GlyphInfo[]', 11940)
  font = NS(glyphCount=11940, baseSize=32, glyphPadding=4, glyphs=glyphs, recs=None)
  expected = ffi.new('Rectangle[]', font.glyphCount)
  # Include empty glyphs and force a padded glyph to land exactly on the row boundary.
  pixel = ffi.new('char *')
  x = y = 4
  for i in range(font.glyphCount):
    w = (8 if i != 511 else 4) if i <= 511 else i % 32
    if x + w + 8 >= 8192:
      x, y = 4, y + 40
    glyphs[i].image = (pixel, w, 12, 1, 1)
    expected[i] = (x, y, w, 12)
    x += w + 8
  last = glyphs[11939].image
  if fault == 'format':
    last.format = 2
  elif fault == 'missing':
    last.data = ffi.NULL
  elif fault == 'wide':
    last.width = 65
  elif fault == 'negative':
    last.width = -1
  elif fault == 'height':
    last.height = 41
  pinned = 'ee6f3e533c1937e75237e3e43ae0169d6c2a5ac8f1c2f5c974d9d4ddf6c84d0b'
  monkeypatch.setattr(atlas, 'hashlib', NS(sha256=lambda data: NS(hexdigest=lambda: '' if fault == 'layout' else pinned)))
  owned = ffi.new('Rectangle[]', font.glyphCount)
  lib = NS(MemAlloc=lambda size: ffi.NULL if fault == 'alloc' else owned)
  rl = NS(ffi=ffi, rl=lib, PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAYSCALE=1))
  if fault == 'alloc':
    with pytest.raises(MemoryError):
      atlas._packed_layout(font, rl)
    assert not font.recs
    return
  assert atlas._packed_layout(font, rl) == (fault == 'ok')
  if fault == 'ok':
    assert font.recs == owned
    assert (font.recs[511].x, font.recs[511].y) == (4, 44)
    assert bytes(ffi.buffer(owned)) == bytes(ffi.buffer(expected))
  else:
    assert font.recs is None


@pytest.mark.parametrize('y,h,valid', [
  (4., 0., True), (3.999, 1., False), (4., -1., False), (float('nan'), 1., False),
  (4., float('nan'), False), (2038., .99999, True), (2038., 1., False), (2038., 1.01, False),
])
def test_packed_storage_checks_last_rectangle_without_float32_rounding(y, h, valid):
  from cffi import FFI
  ffi = FFI()
  ffi.cdef('typedef struct { float x, y, width, height; } Rectangle;')
  font = NS(glyphCount=11940, glyphPadding=4, recs=ffi.new('Rectangle[]', 11940))
  rects = np.frombuffer(ffi.buffer(font.recs), np.float32).reshape(-1, 4)
  rects[:] = (4., 4., 30., 30.)
  font.recs[11939] = (4., y, 30., h)
  expected = atlas.HEIGHT//2 if valid else atlas.HEIGHT
  assert atlas._storage_height(font) == atlas._storage_height(font, ffi) == expected


def test_missing_rg_strip_cannot_reuse_previous_white_channel(monkeypatch):
  monkeypatch.setattr(atlas, 'ROWS', 2)
  uploads = []

  def read(tex, level, x, y, z, w, h, depth, fmt, dtype, size, ptr):
    if tex == 7 and y == 0:
      ct.memmove(ptr, bytes([255, 15]) * 16, size)
    elif tex == 9:
      ct.memmove(ptr, uploads[-1], size)
    # The second source strip is missing, without an error flag.

  gl = NS(glGetTextureSubImage=read, glTextureSubImage2D=lambda *a: uploads.append(ct.string_at(a[-1], 16)), glGetError=lambda: 0)
  assert not atlas._copy_mask(gl, 7, 9, 4, size=(8, 4))
  assert uploads == [bytes([15]) * 16]


@pytest.mark.parametrize('fault', ['ok', 'source', 'truncated', 'stride', 'dtype', 'height', 'readback', 'missing', 'partial'])
def test_alpha_plane_upload_verifies_every_byte(monkeypatch, fault):
  monkeypatch.setattr(atlas, 'ROWS', 2)
  data = np.arange(8*4, dtype=np.uint8)
  if fault in ('missing', 'partial'):
    data[16:] = data[:16]  # Previous strip also matches if GL skips the read.
  sent = []

  def read(*args):
    block = bytearray(sent[-1])
    if fault == 'readback' and len(sent) == 2:
      block[-1] ^= 1
    n = {'missing': 0, 'partial': 15}.get(fault, 16) if len(sent) == 2 else 16
    ct.memmove(args[-1], bytes(block), n)

  gl = NS(glGetTextureSubImage=read, glTextureSubImage2D=lambda *a: sent.append(ct.string_at(a[-1], 16)), glGetError=lambda: 0)
  pixels = {'truncated': data[:-1], 'stride': data[::-1], 'dtype': data.astype(np.int16)}.get(fault, data)
  size = (8, 8 if fault == 'height' else 4)
  assert atlas._copy_mask(gl, int(fault == 'source'), 9, 4, pixels, size) == (fault == 'ok')
  assert b''.join(sent) == (data.tobytes() if fault in ('ok', 'readback', 'missing', 'partial') else b'')


@pytest.mark.parametrize('fault', ['ok', 'mixed', 'crop', 'exception', 'rect', 'upload', 'readback', 'partial', 'unused', 'rows'])
def test_packed_glyphs_reuse_strip_and_keep_cpu_copies(monkeypatch, fault):
  for key, value in (('WIDTH', 8), ('HEIGHT', 32), ('GLYPH_ROWS', 4)):
    monkeypatch.setattr(atlas, key, value)
  monkeypatch.setattr(atlas, '_storage_height', lambda *args: 16)
  monkeypatch.setattr(atlas, 'MAX_GLYPH_WIDTH', 1)
  released, strips, sent = [], [], []
  third = b'\0\x80\xffABC' if fault == 'rows' else b'C'

  class Slot(list):
    def __setitem__(self, i, obj):  # CFFI struct assignment copies by value.
      super().__setitem__(i, copy(obj))

  def allocate(kind, init=None):
    return Slot([NS(data=init[0]) if init else None])

  def crop(image, rect):
    if fault == 'mixed':
      assert rect.x == 0 and image.data.shape == (4, 1, 2)
    else:
      assert released == ([b'!', b'"'] if rect.x < 3 else [b'!', b'"', third])
      assert image.data.shape == (4, 8, 2)
    assert rect.y == 0 and image.data[:, :, 0].min() == 255
    strips.append(id(image.data))
    if fault == 'exception' and rect.x == 2:
      raise ValueError
    pixels = image.data[:rect.height, rect.x:rect.x+rect.width].tobytes()
    return NS(data=None if fault == 'crop' and rect.x == 2 else pixels, width=rect.width, height=rect.height, format=2)

  def write(tex, lod, x, y, w, h, fmt, dtype, ptr):
    assert (tex, lod, x, y, w, h, fmt, dtype) == (9, 0, 0, len(sent)*4, 8, 4, atlas.RED, atlas.UBYTE)
    sent.append(ct.string_at(ptr, w*h))

  def read(*args):
    block = bytearray(sent[-1])
    assert args[-2] == len(block)
    if fault == 'readback' and len(sent) == 2:
      block[-1] ^= 1
    # Both strips end with transparent padding.
    n = len(block) - int(fault == 'partial' and len(sent) == 2)
    ct.memmove(args[-1], bytes(block), n)

  recs = [NS(x=i+1, y=y, width=1, height=1) for i, y in enumerate((4, 4, 8))]
  if fault == 'rect':
    recs[1].x = 8
  if fault == 'unused':
    recs[-1].y = 9
  font = NS(recs=recs, glyphCount=3, glyphs=[NS(image=NS(data=v, width=1, height=1)) for v in (b'!', b'"', third)])
  if fault == 'rows':
    recs[2].width = font.glyphs[2].image.width = 3
    recs[2].height = font.glyphs[2].image.height = 2
  ffi = NS(new=allocate, NULL=None, from_buffer=lambda a: a, buffer=lambda data, n: data[:n])
  lib = NS(UnloadImage=lambda image: released.append(image.data), ImageFromImage=crop)
  rl = NS(ffi=ffi, rl=lib, PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA=2))
  gl = NS(glGetTextureSubImage=read, glTextureSubImage2D=write, glGetError=lambda: int(fault == 'upload' and len(sent) == 3))
  monkeypatch.setattr(atlas, '_replace', lambda *a, upload: upload(9))
  if fault == 'mixed':
    import hashlib
    for glyph, code in zip(font.glyphs, ' A?', strict=True):
      glyph.value = ord(code)
    extra = {}
    assert atlas._from_packed(gl, font, rl, checksums=bytearray(), extra=extra) is not None
    assert extra == {ord('A'): (1, hashlib.sha256(b'"').digest())}
  elif fault == 'exception':
    with pytest.raises(ValueError):
      atlas._from_packed(gl, font, rl)
  else:
    assert (atlas._from_packed(gl, font, rl) is not None) == (fault in ('ok', 'rows'))
  # Every slot is either untouched, replaced, or null. No dangling source.
  expected = [b'\xff!', b'\xff"', b''.join(bytes((255, v)) for v in third)]
  if fault in ('crop', 'exception', 'rect', 'mixed'):
    expected[1] = b'"' if fault == 'rect' else None
  if fault not in ('ok', 'upload', 'mixed', 'rows'):
    expected[2] = b'C'
  if fault == 'rect':
    expected[0] = None
  assert [g.image.data for g in font.glyphs] == expected
  assert released == [v for v, r in zip((b'!', b'"', third), expected, strict=True) if v != r]
  assert len(set(strips)) <= 1
  assert [rect.y for rect in recs] == [4, 4, 9 if fault == 'unused' else 8]
  assert [rect.x for rect in recs] == [1, 8 if fault == 'rect' else 2, 3]
  if fault in ('ok', 'mixed', 'rows'):
    mask = np.zeros((16, 8), np.uint8)
    mask[4, 1:3], mask[8, 3], mask[-3:, -3:] = [33, 34], 67, 255
    if fault == 'rows':
      mask[8:10, 3:6] = [[0, 128, 255], [65, 66, 67]]
    assert b''.join(sent) == mask.tobytes()


@pytest.mark.parametrize('failed', [False, True])
def test_preload_drive_icons_once_before_private_korean_font(monkeypatch, failed):
  events = []

  def preload():
    events.append('icons')
    if failed:
      raise RuntimeError

  monkeypatch.setitem(sys.modules, 'raylib', NS(__version__='5.5.0.4'))
  monkeypatch.setattr(atlas, 'compact', lambda *a, **kw: events.append('compact'))
  monkeypatch.setattr(atlas, 'direct', lambda *a: None)
  renderer = NS(_owns_font=True, _font=object(), _load_drive_status_textures=preload)
  wrapped = hud.observe_font(lambda obj: events.append('font'), NS())
  wrapped(renderer)
  wrapped(renderer)
  assert events == ['icons', 'compact', 'font', 'font']


@pytest.mark.parametrize('fault', ['ok', 'active', 'frame', 'texture', 'incomplete', 'filter', 'large'])
def test_depth_free_portrait_rotation_is_private_and_reversible(fault):
  cleanup = []
  lib = NS(rlGetActiveFramebuffer=lambda: int(fault == 'active'), rlLoadFramebuffer=lambda: 0 if fault == 'frame' else 3,
           rlLoadTexture=lambda *args: 0 if fault == 'texture' else 4, rlFramebufferAttach=lambda *args: None,
           rlFramebufferComplete=lambda f: fault != 'incomplete', rlUnloadTexture=cleanup.append, rlUnloadFramebuffer=cleanup.append)
  def filter_texture(*args):
    if fault == 'filter':
      raise RuntimeError

  rl = NS(rl=lib, ffi=NS(NULL=None), PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_R8G8B8A8=7),
          RL_ATTACHMENT_COLOR_CHANNEL0=0, RL_ATTACHMENT_TEXTURE2D=100, Texture=lambda *args: args,
          TextureFilter=NS(TEXTURE_FILTER_BILINEAR=1), set_texture_filter=filter_texture,
          RenderTexture=lambda frame, tex, depth: NS(texture=tex, depth=depth))
  renderer = NS(width=1920, height=480, _portrait_upload_target=None)
  load = hud.portrait_target(lambda *args: 'native', rl)
  target = load(renderer, 480 if fault == 'large' else 462, 1920)
  if fault == 'ok':
    assert renderer._portrait_upload_target is target and renderer._portrait_upload_target_size == (462, 1920)
    assert target.texture == (4, 462, 1920, 1, 7) and not target.depth
    assert load(renderer, 462, 1920) == 'native'
  else:
    assert target == 'native' and renderer._portrait_upload_target is None
  assert cleanup == {'texture': [3], 'incomplete': [4, 3], 'filter': [4, 3]}.get(fault, [])


@pytest.mark.parametrize('fault', ['ok', 'self', 'neighbor', 'order', 'crop', 'short', 'pbo', 'code', 'gl_error', 'count'])
def test_hangul_blocks_verify_every_rectangle_and_pixel_before_restoring(monkeypatch, fault):
  # Nine on the first row exercise the eight-glyph boundary and a partial
  # block. The last glyph belongs to a different row on the same texture.
  monkeypatch.setattr(atlas, 'HANGUL_START', 0)
  monkeypatch.setattr(atlas, 'HANGUL_COUNT', 10)
  monkeypatch.setattr(atlas, 'WIDTH', 128)
  pixels = np.zeros((84, 128), np.uint8)
  rects = np.zeros(10, dtype=[(k, np.float32) for k in ('x', 'y', 'width', 'height')]).view(np.recarray)

  class Rectangles:
    def __getitem__(self, index):
      return rects[index]

    def __add__(self, index):
      return rects[index:]

  glyphs = []
  for i in range(10):
    x, y = 4 + i % 9 * 12, 4 + i // 9 * 40
    rects[i] = (x, y, 4, 2)
    pixels[y:y+2, x:x+4] = i+1
    glyphs.append(NS(value=atlas.HANGUL_FIRST+i, image=NS(width=4, height=2)))
  font = NS(glyphs=glyphs, recs=Rectangles(), texture=NS(id=9, width=128, height=2048), glyphCount=10)
  ffi = NS(buffer=lambda data, size: memoryview(data).cast('B')[:size], sizeof=lambda _: rects.itemsize)
  checks = atlas._MaskBlocks(ffi)
  checks.record(font, 0, 9, pixels[4:44])
  checks.record(font, 9, 10, pixels[44:84])
  assert list(checks.starts) == [0, 8, 9] and len(checks.hashes) == 3*32
  calls = []

  def read(texture, level, x, y, z, width, height, depth, channel, fmt, n, data):
    calls.append(x)
    assert y in (4, 44) and height == 40 and n == width*height and not width % 8
    if fault != 'short':
      ct.memmove(data, pixels[y:y+height, x:x+width].tobytes(), n)

  def state(k, ptr):
    ptr._obj.value = int(fault == 'pbo' and k == 0x88ED)

  gl = NS(glGetTextureSubImage=read, glGetIntegerv=state, glGetError=lambda: int(fault == 'gl_error' and bool(calls)))
  renderer = NS(_fe_mask_store=(gl, 9, checks))
  if fault in ('self', 'neighbor'):
    pixels[4, 28 if fault == 'self' else 4] ^= 1
  elif fault == 'order':
    rects[[3, 4]] = rects[[4, 3]]
  elif fault == 'crop':
    rects[2].x += 1
  elif fault == 'code':
    glyphs[2].value += 1
  elif fault == 'count':
    font.glyphCount += 1
  if fault == 'ok':
    for i in range(10):
      assert atlas._read_mask(renderer, font, i) == bytes([i+1])*8
    assert len(calls) == 10
  else:
    assert atlas._read_mask(renderer, font, 2) is None
    assert len(calls) == int(fault not in ('code', 'count', 'pbo'))


@pytest.mark.parametrize('mode', ['trial', 'native', 'unknown', 'disabled', 'not_owner', 'foreign', 'warm', 'plain'])
def test_atlas_points_do_not_pin_an_unused_tuple(monkeypatch, mode):
  from functools import lru_cache
  import hashlib
  from array import array
  monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if mode == 'not_owner' else '1')
  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0' if mode == 'disabled' else '1')
  if mode == 'native':
    monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL')
  if mode == 'unknown':
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', 'other')
  rl = object()

  @lru_cache(maxsize=1)
  def _navi_font_codepoints():
    return (*range(0x20, 0x0250), *range(0x2000, 0x2070), 0x20A9, *range(0x3131, 0x3190), *range(0xAC00, 0xD7A4))

  load = _navi_font_codepoints
  if mode == 'warm':
    load()
  renderer = NS(_navi_font_codepoints=load.__wrapped__ if mode == 'plain' else load,
                _create_stroked_text_texture=NS(_fe_masks=rl),
                _world_label_texture=NS(_fe_masks=object() if mode == 'foreign' else rl))
  points = atlas._atlas_points(renderer, rl)
  assert len(points) == 11940
  assert hashlib.sha256(array('i', points)).hexdigest() == '9fd6886fce63f206a1600d923fe5ffaefaa2378822be07649bfe0f61b79d90ae'
  assert load.cache_info().currsize == int(mode not in ('trial', 'native', 'plain'))
  assert load.cache_info().hits == int(mode == 'warm')
  assert load() == points


@pytest.mark.parametrize('failure', ['none', 'bound', 'format', 'color', 'read', 'alpha', 'stale'])
def test_compact_lane_keeps_all_alpha_and_only_discards_white_channels(monkeypatch, failure):
  old = NS(id=7, width=256, height=128, mipmaps=1, format=6 if failure == 'format' else 7)
  renderer = NS(_lfa_lane_texture=old)
  if failure == 'stale':
    # Simulate an allocator returning last frame's white icon and a
    # driver leaving the final pixel unread without setting a GL error.
    monkeypatch.setattr(np, 'empty', lambda shape, dtype: np.full(shape, 255, dtype))
  raw = np.full((128 * 256, 4), 255, np.uint8)
  raw[:, 3] = np.arange(len(raw), dtype=np.uint16) % 256
  if failure == 'color':
    raw[-1, 1] = 254
  deleted, uploads = [], []

  def read(tex, lod, x, y, z, w, h, depth, fmt, dtype, size, ptr):
    assert (lod, x, y, z, w, h, depth, dtype) == (0, 0, 0, 0, 256, 128, 1, atlas.UBYTE)
    if tex == 7:
      assert (fmt, size) == (0x1908, raw.nbytes)
      ct.memmove(ptr, raw.ctypes.data, size - 4 if failure == 'stale' else size)
    else:
      assert (fmt, size) == (atlas.RED, len(raw))
      data = bytearray(uploads[-1])
      if failure == 'alpha':
        data[-1] ^= 1
      ct.memmove(ptr, bytes(data), size)

  gl = NS(glGetIntegerv=None, glGetError=lambda: int(failure == 'read'), glGetTextureSubImage=read,
          glCreateTextures=lambda _, _n, p: setattr(p._obj, 'value', 9),
          glDeleteTextures=lambda _n, p: deleted.append(p._obj.value), glTextureStorage2D=lambda *_: None,
          glTextureParameteri=lambda *_: None, glTextureSubImage2D=lambda *a: uploads.append(ct.string_at(a[-1], len(raw))))
  monkeypatch.setattr(atlas, '_desktop_gl', lambda: gl)
  monkeypatch.setattr(atlas, '_layout', lambda *_: True)
  monkeypatch.setattr(atlas, '_integer', lambda _, key: 7 if key == 0x8069 and failure == 'bound' else 0)
  rl = NS(Texture=lambda n, *args: NS(id=n), PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAYSCALE=1))
  assert atlas.compact_lane(renderer, rl) == (failure == 'none')
  if failure == 'none':
    assert renderer._lfa_lane_texture.id == 9 and deleted == [7]
    assert uploads == [raw[:, 3].tobytes()]
  else:
    assert renderer._lfa_lane_texture is old and deleted == ([9] if failure == 'alpha' else [])


@pytest.mark.parametrize('fault', ['native', 'foreign', 'disabled', 'int_width', 'step', 'count'])
def test_navi_codepoints_use_the_same_order_without_boxing(monkeypatch, fault):
  import hashlib
  from cffi import FFI
  ffi = FFI()
  rl = NS(ffi=ffi if fault != 'int_width' else NS(sizeof=lambda _: 8))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  if fault == 'disabled':
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0')
  ordinary = (1, 2)

  class Renderer:
    _navi_font_ranges = (range(32, 592), range(0x2000, 0x2070), range(0x20A9, 0x20AA),
                         range(0x3131, 0x3190), range(0xAC00, 0xD7A4))
    _create_stroked_text_texture = NS(_fe_masks=rl)
    _world_label_texture = NS(_fe_masks=None if fault == 'foreign' else rl)

    @staticmethod
    def _navi_font_codepoints():
      return ordinary

  if fault in ('step', 'count'):
    Renderer._navi_font_ranges = (range(0, 23880, 2) if fault == 'step' else range(11939),)
  codes = atlas._atlas_points(Renderer(), rl)
  if fault != 'native':
    assert codes is ordinary
    return
  points = ffi.from_buffer('int[]', codes)
  del codes
  assert len(points) == 11940
  assert hashlib.sha256(ffi.buffer(points)).hexdigest() == '9fd6886fce63f206a1600d923fe5ffaefaa2378822be07649bfe0f61b79d90ae'


def _bitmap_raylib():
  if sys.byteorder != 'little' or pytest.importorskip('raylib').__version__ != '5.5.0.4':
    pytest.skip('The FE bitmap requires the pinned little-endian raylib build')
  return pytest.importorskip('pyray')


def _bitmap_points(ffi):
  import hashlib
  points = ffi.new('int[]', [cp for block in (range(32, 592), range(0x2000, 0x2070), range(0x20A9, 0x20AA),
                                              range(0x3131, 0x3190), range(0xAC00, 0xD7A4)) for cp in block])
  assert hashlib.sha256(ffi.buffer(points)).hexdigest() == '9fd6886fce63f206a1600d923fe5ffaefaa2378822be07649bfe0f61b79d90ae'
  return points


def glyph_fixture(*, include_index=False):
  """Regenerate hud_glyphs.bin offline from the FE raylib loader, without a GL context."""
  import hashlib
  from pathlib import Path
  import struct
  import zlib
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  points = _bitmap_points(ffi)
  font = ffi.new('Font *')
  font.baseSize, font.glyphCount, font.glyphPadding = 32, len(points), 4
  data = (Path(__file__).resolve().parents[3]/'selfdrive/assets/fonts/KaiGenGothicKR-Bold.ttf').read_bytes()
  assert hashlib.sha256(data).hexdigest() == 'e1656b065f0249609b86139a30abba71f0a37edb2f0b325f6f7e9f5d35979de1'
  font.glyphs = lib.LoadFontData(ffi.from_buffer('unsigned char[]', data), len(data), 32, points, len(points), 0)
  assert font.glyphs
  try:
    assert atlas._packed_layout(font[0], rl)
    fields = np.frombuffer(ffi.buffer(font.glyphs, len(points)*40), np.int32).reshape(-1, 10)
    chunks = [zlib.compress(np.column_stack((fields[:, :4], fields[:, 6:])), 3)]

    def collect(gl, texture, y, width, rows, alpha, check):
      assert alpha.shape == (rows, width)
      chunks.append(zlib.compress(alpha, 3))
      return True

    with pytest.MonkeyPatch.context() as patch:
      patch.setattr(atlas, '_upload_strip', collect)
      patch.setattr(atlas, '_replace', lambda gl, font, rl, height, upload: upload(None))
      checks = atlas._MaskBlocks(ffi)
      assert atlas._from_packed(None, font[0], rl, checksums=checks, extra={}) is not None
    bitmap = b''.join(struct.pack('<I', len(c))+c for c in chunks)
    return (bitmap, checks.starts.tobytes()+checks.hashes) if include_index else bitmap
  finally:
    lib.UnloadFontData(font.glyphs, len(points))
    lib.MemFree(font.recs)


def test_bitmap_records_all_original_metrics_and_pixels():
  rl = _bitmap_raylib()
  bitmap = atlas._bitmap_source(rl.ffi)
  assert bitmap is not None
  generated, index = glyph_fixture(include_index=True)
  restored = atlas._MaskBlocks(rl.ffi)
  assert restored.restore_index()
  assert restored.starts.tobytes()+restored.hashes == index
  assert not restored.restore_index()
  assert restored.starts.tobytes()+restored.hashes == index
  # Different zlib versions need not emit identical compressed streams.
  for actual, expected in zip(bitmap, atlas._bitmap_rows(memoryview(generated)), strict=True):
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize('fault', ['missing', 'short', 'trailing', 'start', 'digest', 'group'])
def test_bitmap_index_failure_keeps_original_recording_path(tmp_path, monkeypatch, fault):
  data = bytearray(atlas._BITMAP.with_suffix('.idx').read_bytes())
  monkeypatch.setattr(atlas, '_BITMAP', tmp_path/'hud_glyphs.bin')
  table = atlas._MaskBlocks(None)
  if fault == 'group':
    monkeypatch.setattr(atlas._MaskBlocks, 'GROUP', 4)
  if fault == 'short':
    data.pop()
  if fault == 'trailing':
    data.append(0)
  if fault in ('start', 'digest'):
    data[0 if fault == 'start' else -1] ^= 1
  if fault != 'missing':
    atlas._BITMAP.with_suffix('.idx').write_bytes(data)
  assert not table.restore_index()
  assert not table.starts and not table.hashes


@pytest.mark.parametrize('fault', ['ok', 'order', 'rectangles'])
def test_bitmap_restore_copies_values_only(fault):
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  font = ffi.new('Font *')
  points = _bitmap_points(ffi)
  font.glyphCount = len(points)
  metrics = next(atlas._bitmap_source(ffi)).copy().view(np.int32).reshape(-1, 8)
  if fault == 'order':
    points[0] ^= 1
  if fault == 'rectangles':
    metrics[5, 4] ^= 1
  try:
    if fault != 'ok':
      with pytest.raises(ValueError):
        atlas._restore_metrics(font, rl, points, iter([metrics]))
      return
    atlas._restore_metrics(font, rl, points, iter([metrics]))
    fields = np.frombuffer(ffi.buffer(font.glyphs, len(points)*40), np.int32).reshape(-1, 10)
    assert np.array_equal(fields[:, :4], metrics[:, :4]) and np.array_equal(fields[:, 6:], metrics[:, 4:])
    assert not fields[:, 4:6].any()
  finally:
    lib.MemFree(font.recs)
    lib.MemFree(font.glyphs)


@pytest.mark.parametrize('fault', ['absent', 'one_bit', 'partial', 'trailing', 'layout'])
def test_unverified_bitmap_falls_back_to_original_loader(tmp_path, monkeypatch, fault):
  ffi = _bitmap_raylib().ffi
  if fault == 'layout':
    assert atlas._bitmap_source(NS(sizeof=lambda name: 36)) is None
    return
  data = bytearray(atlas._BITMAP.read_bytes())
  file = tmp_path/'bitmap'
  if fault == 'one_bit':
    data[-1] ^= 1
  if fault == 'partial':
    del data[-1]
  if fault == 'trailing':
    data.append(0)
  if fault != 'absent':
    file.write_bytes(data)
  monkeypatch.setattr(atlas, '_BITMAP', file)
  assert atlas._bitmap_source(ffi) is None
  if fault in ('partial', 'trailing'):
    with pytest.raises(ValueError):
      list(atlas._bitmap_rows(memoryview(data)))


@pytest.mark.parametrize('mode', ['absent', 'no_symbol', 'no_context', 'native'])
def test_native_strip_decoder_matches_bounded_zlib(monkeypatch, mode):
  def missing(name):
    raise OSError('not installed')
  if mode in ('absent', 'no_symbol'):
    monkeypatch.setattr(atlas.ct, 'CDLL', missing if mode == 'absent' else lambda _: NS())
    assert atlas._bitmap_decoder() is None
  native = atlas._bitmap_decoder()
  if mode == 'no_context':
    native = (lambda: None, pytest.fail, pytest.fail)
  if mode == 'native' and not native:
    pytest.skip('system libdeflate is optional')
  data = memoryview(atlas._BITMAP.read_bytes())
  for row, original in zip(atlas._bitmap_rows(data, native=native), atlas._bitmap_rows(data), strict=True):
    assert np.array_equal(row, original)


@pytest.mark.parametrize('fault', ['size', 'partial', 'short', 'extra', 'pixel', 'cancel', 'close'])
def test_strip_decoder_releases_context_on_failure(fault):
  from zlib import decompress
  released = []
  def inflate(ctx, src, size, dest, n, consumed, actual):
    assert ctx == 123 and actual is None
    if fault == 'cancel':
      raise KeyboardInterrupt
    if fault == 'short':
      return 1
    out = bytearray(decompress(ct.string_at(src, size)))
    assert len(out) == n
    if fault == 'pixel':
      out[-1] ^= 1
    ct.memmove(dest, bytes(out), n)
    consumed._obj.value = size - int(fault == 'partial')
    return 0

  data = atlas._BITMAP.read_bytes()
  if fault == 'size':
    data = b'\xff'*4 + data[4:]
  if fault == 'extra':
    data += b'x'
  rows = atlas._bitmap_rows(memoryview(data), native=(lambda: 123, released.append, inflate))
  if fault == 'close':
    next(rows)
    rows.close()
  else:
    with pytest.raises(KeyboardInterrupt if fault == 'cancel' else ValueError):
      for _ in rows:
        pass
  assert released == [123]


def test_bitmap_strip_offsets_match_verified_rectangles():
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  font = ffi.new('Font *')
  points = _bitmap_points(ffi)
  font.glyphCount = len(points)
  bitmap = atlas._bitmap_source(ffi)
  try:
    ends = atlas._restore_metrics(font, rl, points, bitmap)
    y = np.frombuffer(ffi.buffer(font.recs, len(points)*16), np.float32).reshape(-1, 4)[:, 1]
    rows = (0, *range(4, atlas.HEIGHT//2, atlas.GLYPH_ROWS))
    assert np.array_equal(ends, [np.count_nonzero(y <= top) for top in rows])
    assert ends.base is None and ends.nbytes <= len(rows)*8
  finally:
    bitmap.close()
    lib.MemFree(font.recs)
    lib.MemFree(font.glyphs)


@pytest.mark.parametrize('borrow, corrupt', [(False, False), (True, False), (True, True)])
def test_native_bitmap_scratch_only_for_synchronous_upload(monkeypatch, borrow, corrupt):
  from zlib import decompress
  ffi = _bitmap_raylib().ffi
  released, sizes = [], []

  def inflate(ctx, src, size, dest, n, consumed, actual):
    assert ctx == 123 and actual is None
    out = bytearray(decompress(ct.string_at(src, size)))
    assert len(out) == n
    sizes.append(n)
    if corrupt and len(sizes) == 1 + len(atlas._strip_tops()):
      out[-1] ^= 1
    ct.memmove(dest, bytes(out), n)
    consumed._obj.value = size
    return 0

  monkeypatch.setattr(atlas, '_bitmap_decoder', lambda: (lambda: 123, released.append, inflate))
  rows = atlas._bitmap_source(ffi, borrow_strips=True) if borrow else atlas._bitmap_source(ffi)
  expected = atlas._bitmap_rows(memoryview(atlas._BITMAP.read_bytes()))
  try:
    metrics, ref = next(rows), next(expected)
    first = None
    for i, original in enumerate(expected):
      strip = next(rows)
      assert not np.shares_memory(strip, metrics) and strip.shape == original.shape
      if first is None:
        first = strip
      else:
        assert np.shares_memory(first, strip) == borrow
      assert np.array_equal(strip, original) != (corrupt and i == len(atlas._strip_tops()) - 1)
    assert np.array_equal(metrics, ref)
    if corrupt:
      with pytest.raises(ValueError, match='Unexpected FE bitmap pixels'):
        next(rows)
    else:
      assert next(rows, None) is None
  finally:
    rows.close()
  assert released == [123]


@pytest.mark.parametrize('native', [False, True])
def test_bitmap_drops_decoded_metrics_before_rectangle_allocation(monkeypatch, native):
  from weakref import ref
  from zlib import decompress, decompressobj
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  points = _bitmap_points(ffi)
  font = ffi.new('Font *')
  font.glyphCount = len(points)
  tracked = []
  empty = np.empty

  def allocate(size, dtype):
    out = empty(size, dtype)
    tracked.append(ref(out))
    return out

  def inflate(ctx, src, size, dest, n, consumed, actual):
    raw = decompress(ct.string_at(src, size))
    assert len(raw) == n
    ct.memmove(dest, raw, n)
    consumed._obj.value = size
    return 0

  class Decoder:
    def decompress(self, data, limit):
      decoder = decompressobj()
      out = np.frombuffer(decoder.decompress(data, limit), np.uint8)
      self.eof, self.unused_data = decoder.eof, decoder.unused_data
      tracked.append(ref(out))
      return out

  def reserve(size):
    if size == len(points)*ffi.sizeof('Rectangle'):
      assert len(tracked) == 1 and tracked[0]() is None
    return lib.MemAlloc(size)

  monkeypatch.setattr(atlas, '_bitmap_decoder', lambda: (lambda: 1, lambda _: None, inflate) if native else None)
  monkeypatch.setattr(atlas.zlib, 'decompressobj', Decoder)
  monkeypatch.setattr(np, 'empty', allocate)
  bitmap = atlas._bitmap_source(ffi, borrow_strips=True)
  proxy = NS(ffi=ffi, rl=NS(MemAlloc=reserve, MemFree=lib.MemFree))
  try:
    ends = atlas._restore_metrics(font, proxy, points, bitmap)
    assert ends[-1] == len(points)
    assert next(bitmap).size == 4*atlas.WIDTH
  finally:
    bitmap.close()
    lib.MemFree(font.recs)
    lib.MemFree(font.glyphs)


def test_decoder_releases_discarded_strip_before_allocating_next(monkeypatch):
  from weakref import ref
  original = np.empty
  released = []
  def allocate(*args, **kwargs):
    assert first() is None
    return original(*args, **kwargs)

  def inflate(ctx, src, size, dest, n, consumed, actual):
    ct.memset(dest, 0, n)
    consumed._obj.value = size
    return 0
  rows = atlas._bitmap_rows(memoryview(atlas._BITMAP.read_bytes()), native=(lambda: 123, released.append, inflate))
  try:
    first = ref(next(rows))
    monkeypatch.setattr(np, 'empty', allocate)
    assert len(next(rows)) == 4*atlas.WIDTH
  finally:
    rows.close()
  assert released == [123]


@pytest.mark.parametrize('fault', ['none', 'changed', 'short', 'trailing', 'close', 'verify_count', 'decode_count'])
def test_bitmap_stream_bounds_reads_and_rechecks_before_decoding(monkeypatch, fault):
  from io import BytesIO
  data = atlas._BITMAP.read_bytes()
  ffi = _bitmap_raylib().ffi
  opened, sizes = [], []
  blocks = [[], []]

  class Tracked(BytesIO):
    def read(self, size=-1):
      sizes.append(size)
      return super().read(size)

    def readinto(self, dest):
      sizes.append(len(dest))
      phase = len(opened) - 1
      blocks[phase].append(dest.obj)
      n = super().readinto(dest)
      # The final bytes are correct, but a short count must still fail.
      if self.tell() == len(data) and fault == ('verify_count', 'decode_count')[phase]:
        return n - 1
      return n

  def reopen(mode):
    assert mode == 'rb'
    raw = data
    if opened:
      if fault == 'changed':
        raw = raw[:4] + bytes([raw[4] ^ 1]) + raw[5:]
      elif fault == 'short':
        raw = raw[:100]
      elif fault == 'trailing':
        raw += b'x'
    opened.append(Tracked(raw))
    return opened[-1]

  monkeypatch.setattr(atlas, '_BITMAP', NS(open=reopen))
  monkeypatch.setattr(atlas, '_bitmap_decoder', lambda: None)
  rows = atlas._bitmap_source(ffi)
  if fault == 'verify_count':
    assert rows is None and len(opened) == 1 and opened[0].closed
    return
  assert rows is not None and opened[0].closed
  if fault in ('changed', 'short'):
    monkeypatch.setattr(atlas.zlib, 'decompressobj', lambda: pytest.fail('Unverified data reached zlib'))
    with pytest.raises(ValueError):
      next(rows)
  elif fault in ('trailing', 'decode_count'):
    with pytest.raises(ValueError):
      for _ in rows:
        pass
  elif fault == 'close':
    next(rows)
    rows.close()
  else:
    assert sum(row.nbytes for row in rows) == 11940*32 + atlas.WIDTH*atlas.HEIGHT//2
    verify, decode = blocks
    assert len(verify) == len(decode) == 1 + len(atlas._strip_tops())
    assert all(block is verify[0] for block in verify)
    assert len(decode[0]) < len(decode[1]) <= 65536
    assert all(block is decode[1] for block in decode[1:])
  assert all(0 < size <= 65536 for size in sizes)
  assert len(opened) == 2 and all(stream.closed for stream in opened)


@pytest.mark.parametrize('interrupt', [True, False])
def test_glyph_table_uses_one_owned_block(monkeypatch, interrupt):
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  font = ffi.new('Font *')
  points = _bitmap_points(ffi)
  font.glyphCount = len(points)
  metrics = next(atlas._bitmap_source(ffi)).copy()
  size = font.glyphCount*ffi.sizeof('GlyphInfo')
  allocations, released = [], []
  original = np.frombuffer

  def allocate(n):
    allocations.append(n)
    buf = lib.MemAlloc(n)
    ct.memset(int(ffi.cast('uintptr_t', buf)), 0xA5, n)
    return buf

  def read(buf, *args, **kwargs):
    if len(buf) == size and interrupt:
      raise KeyboardInterrupt
    return original(buf, *args, **kwargs)

  def release(buf):
    if buf:
      released.append(True)
      lib.MemFree(buf)

  monkeypatch.setattr(np, 'frombuffer', read)
  monkeypatch.setattr(np, 'zeros', lambda *a, **kw: pytest.fail('Second glyph table'))
  proxy = NS(ffi=ffi, rl=NS(MemAlloc=allocate, MemFree=release))
  try:
    if interrupt:
      with pytest.raises(KeyboardInterrupt):
        atlas._restore_metrics(font, proxy, points, iter([metrics]))
      assert allocations == [size] and not font.glyphs and released == [True]
    else:
      atlas._restore_metrics(font, proxy, points, iter([metrics]))
      assert allocations == [size, len(points)*16] and not released
      assert not original(ffi.buffer(font.glyphs, size), np.int32).reshape(-1, 10)[:, 4:6].any()
  finally:
    lib.MemFree(font.recs)
    lib.MemFree(font.glyphs)


@pytest.mark.parametrize('fault', ['none', 'corrupt', 'allocation', 'interrupt'])
def test_bitmap_rectangles_fill_one_owned_block(monkeypatch, fault):
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  font = ffi.new('Font *')
  points = _bitmap_points(ffi)
  font.glyphCount = len(points)
  metrics = next(atlas._bitmap_source(ffi)).copy().view(np.int32).reshape(-1, 8)
  if fault == 'corrupt':
    metrics[5, 4] ^= 1
  size = font.glyphCount * ffi.sizeof('Rectangle')
  released, allocated = [], []
  empty, frombuffer = np.empty, np.frombuffer

  def allocate(n):
    allocated.append(n)
    if n == size and fault == 'allocation':
      return ffi.NULL
    return lib.MemAlloc(n)

  def release(buf):
    released.append(buf)
    lib.MemFree(buf)

  def scratch(shape, *args, **kwargs):
    assert shape != (len(points), 4), 'duplicate rectangle table'
    return empty(shape, *args, **kwargs)

  def read(buf, *args, **kwargs):
    if fault == 'interrupt' and len(buf) == size:
      raise KeyboardInterrupt
    return frombuffer(buf, *args, **kwargs)

  monkeypatch.setattr(np, 'empty', scratch)
  monkeypatch.setattr(np, 'frombuffer', read)
  proxy = NS(ffi=ffi, rl=NS(MemAlloc=allocate, MemFree=release))
  try:
    if fault == 'none':
      ends = atlas._restore_metrics(font, proxy, points, iter([metrics]))
      assert font.recs and not released and ends[-1] == len(points)
    else:
      with pytest.raises({'corrupt': ValueError, 'allocation': MemoryError, 'interrupt': KeyboardInterrupt}[fault]):
        atlas._restore_metrics(font, proxy, points, iter([metrics]))
      assert not font.recs and len(released) == int(fault != 'allocation')
    assert allocated == [len(points)*40, size]
  finally:
    lib.MemFree(font.recs)
    lib.MemFree(font.glyphs)


@pytest.mark.parametrize('layout', ['packed', 'odd_address', 'lane'])
def test_white_atlas_keeps_each_alpha_and_rejects_any_lost_white_bit(layout):
  n = 257
  pixels = np.zeros(4*n + 1, np.uint8)
  pair = pixels[:4*n].reshape(n, 4)[:, ::3] if layout == 'lane' else pixels[int(layout == 'odd_address'):][:n*2].reshape(n, 2)
  pair[:, 0] = 255
  pair[:, 1] = np.arange(n, dtype=np.uint8)
  source = pixels.tobytes()
  alpha = np.empty(n, np.uint8)
  assert atlas._white_alpha(pair, alpha) and alpha.tobytes() == bytes(range(256)) + b'\0'
  assert pixels.tobytes() == source
  alpha.fill(37)
  for position in (0, 128, 256):
    for bit in range(8):
      pair[position, 0] = 255 ^ (1 << bit)
      assert not atlas._white_alpha(pair, alpha) and np.all(alpha == 37)
    pair[position, 0] = 255
  assert not atlas._white_alpha(pair[:-1], alpha)
  assert not atlas._white_alpha(pair.astype(np.uint16), alpha)


def test_bitmap_empty_cells_keep_metrics_without_allocating_images(monkeypatch):
  rl = _bitmap_raylib()
  ffi, lib = rl.ffi, rl.rl
  points = _bitmap_points(ffi)
  font = ffi.new('Font *')
  font.baseSize, font.glyphCount, font.glyphPadding = 32, len(points), 4
  bitmap = atlas._bitmap_source(ffi)
  monkeypatch.setattr(atlas, '_upload_strip', lambda *a: True)
  monkeypatch.setattr(atlas, '_replace', lambda *a, upload: upload(None))
  try:
    ends = atlas._restore_metrics(font, rl, points, bitmap)
    extra = {}
    assert atlas._from_packed(None, font[0], rl, checksums=atlas._MaskBlocks(ffi),
                              extra=extra, bitmap=bitmap, row_end=ends) is not None
    empty = 0
    resident = []
    for i in range(atlas.HANGUL_START):
      glyph = font.glyphs[i]
      image = glyph.image
      if image.width == image.height == 0:
        empty += 1
        assert not image.data and glyph.value not in extra
        assert (image.mipmaps, image.format) == (1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA)
      elif image.data:
        resident.append(glyph.value)
    assert empty == 399 and len(extra) == 367
    assert resident == [ord(' '), ord('?')]
  finally:
    bitmap.close()
    lib.UnloadFontData(font.glyphs, len(points))
    lib.MemFree(font.recs)
