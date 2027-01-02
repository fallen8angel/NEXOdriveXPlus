"""CPU text cache paths of the private FE renderer, with no GL or hardware."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS
import zlib

import pytest

from openpilot.tools.jetson import hud_font as atlas


class ImageSlot(list):
  def __setitem__(self, key, value):
    super().__setitem__(key, copy(value))


@pytest.fixture
def masks():
  class Renderer:
    def _create_stroked_text_texture(self, pending):
      return 'stroke', pending.text

    def _world_label_texture(self, text, size, color):
      return 'label', text

  source = Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster/cluster_renderer.py'
  module = NS(ClusterUiRenderer=Renderer, __file__=source)
  renderer = Renderer()
  glyphs = {atlas.HANGUL_START + ord(char) - 0xac00:
            NS(image=NS(width=2, height=1, format=1, data=bytes([i, 255-i]))) for i, char in enumerate('가힣쏘')}
  renderer._fe_hangul = renderer._korean_font = NS(glyphs=glyphs)
  freed = []
  ffi = NS(new=lambda kind, value=None: ImageSlot([copy(value)]), buffer=lambda pixels, size: pixels)
  lib = NS(MemAlloc=bytearray, MemFree=freed.append, UnloadImage=lambda image: freed.append(image.data))
  rl = NS(ffi=ffi, rl=lib, PixelFormat=NS(PIXELFORMAT_UNCOMPRESSED_GRAYSCALE=1, PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA=2))
  return module, renderer, rl, freed


@pytest.mark.parametrize('route', ['stroke', 'label'])
@pytest.mark.parametrize('fault', ['none', 'alloc', 'buffer', 'other_font', 'other_renderer'])
def test_cpu_masks_are_expanded_once_before_either_cache(masks, route, fault):
  module, renderer, rl, freed = masks
  if fault == 'other_renderer':
    module.__file__ = __file__
  atlas.defer_hangul(module, rl)
  hook = module.ClusterUiRenderer._create_stroked_text_texture
  atlas.defer_hangul(module, rl)
  assert module.ClusterUiRenderer._create_stroked_text_texture is hook
  if fault == 'other_font':
    renderer._korean_font = NS(glyphs=None)
  text = '가가힣 100₩🚘'

  def draw():
    if route == 'label':
      return renderer._world_label_texture(text, 24., 'white')
    return renderer._create_stroked_text_texture(NS(font=renderer._korean_font, text=text))

  first = renderer._fe_hangul.glyphs[atlas.HANGUL_START].image
  if fault in ('alloc', 'buffer'):
    if fault == 'alloc':
      rl.rl.MemAlloc = lambda size: None
    else:
      def failed_buffer(*args):
        raise BufferError
      rl.ffi.buffer = failed_buffer
    assert draw() is None  # Existing renderer falls back to drawing the uncached text.
    assert first.data == bytes([0, 255]) and first.format == 1
    assert freed == ([bytearray(4)] if fault == 'buffer' else [])
    rl.rl.MemAlloc = bytearray
    rl.ffi.buffer = lambda pixels, size: pixels
    freed.clear()
  assert draw() == draw() == (route, text)
  if fault in ('other_font', 'other_renderer'):
    assert not freed and first.format == 1
    return
  assert first.format == 2 and first.data == bytes([255, 0, 255, 255])
  assert freed == [bytes([0, 255]), bytes([1, 254])]
  remaining = renderer._fe_hangul.glyphs[atlas.HANGUL_START + ord('쏘') - 0xac00]
  assert remaining.image.format == 1 and remaining.image.data == bytes([2, 253])


@pytest.mark.parametrize('fault', ['ok', 'pbo', 'changed', 'gl_error', 'short', 'wrong_texture', 'oom'])
def test_discarded_mask_restored_only_after_exact_readback(masks, fault):
  import ctypes as ct
  import hashlib
  _, renderer, rl, freed = masks
  font = renderer._fe_hangul
  font.texture = NS(id=9, width=8192, height=2048)
  index = atlas.HANGUL_START
  font.recs = {index: NS(x=50, y=44)}
  image = font.glyphs[index].image
  image.data = None
  reads = []
  def read(texture, level, x, y, z, width, height, depth, channel, fmt, n, data):
    reads.append(texture)
    assert (x, y, width, height, n) == (50, 44, 8, 1, 8)
    if fault != 'short':
      ct.memmove(data, b'\0\xfe' if fault == 'changed' else b'\0\xff', 2)

  def query(k, ptr):
    ptr._obj.value = int(fault == 'pbo' and k == 0x88ED)

  gl = NS(glGetIntegerv=query, glGetTextureSubImage=read, glGetError=lambda: int(bool(reads) and fault == "gl_error"))
  renderer._fe_mask_store = (gl, 8 if fault == 'wrong_texture' else 9, hashlib.sha256(b'\0\xff').digest())
  if fault == 'oom':
    rl.rl.MemAlloc = lambda _: None
  assert atlas._prepare_masks(renderer, font, '가가', rl) is (fault == 'ok')
  assert reads == ([] if fault in ('pbo', 'wrong_texture') else [9])
  assert freed == []
  if fault == 'ok':
    assert image.data == b'\xff\0\xff\xff' and image.format == 2
    assert atlas._prepare_masks(renderer, font, '가', rl) and reads == [9]
  else:
    assert image.data is None and image.format == 1


@pytest.mark.parametrize('fault', ['ok', 'changed', 'wrong_index'])
def test_mixed_script_reuses_verified_atlas_and_keeps_fallback(masks, fault):
  import ctypes as ct
  import hashlib
  from collections import OrderedDict
  _, renderer, rl, _ = masks
  font = renderer._fe_hangul
  font.texture = NS(id=9, width=8192, height=2048)
  font.recs = {33: NS(x=16, y=4)}
  image = NS(width=2, height=1, format=1, data=None)
  font.glyphs[33] = NS(value=ord('A'), image=image)
  font.glyphs[31] = NS(value=ord('?'), image=NS(format=2, data=b'fallback'))
  reads = []

  def read(texture, level, x, y, z, width, height, depth, channel, fmt, n, data):
    reads.append((x, y))
    ct.memmove(data, b'ab' if fault != 'changed' else b'ac', 2)

  gl = NS(glGetIntegerv=lambda k, ptr: None, glGetTextureSubImage=read, glGetError=lambda: 0)
  renderer._fe_mask_store = (gl, 9, b'')
  renderer._fe_extra_masks = {ord('A'): (33, hashlib.sha256(b'ab').digest())}
  renderer._fe_recent_masks = OrderedDict()
  if fault == 'wrong_index':
    font.glyphs[33].value = ord('B')
  assert atlas._prepare_masks(renderer, font, '가AA?🚘', rl) is (fault == 'ok')
  assert reads == [(16, 4)] and font.glyphs[31].image.data == b'fallback'
  if fault == 'ok':
    assert image.data == b'\xffa\xffb' and image.format == 2
    assert list(renderer._fe_recent_masks) == [0, 33-atlas.HANGUL_START]
  else:
    assert image.data is None and image.format == 1


def test_mask_rows_and_partial_failure_reuse(masks):
  import ctypes as ct
  import hashlib
  _, renderer, rl, freed = masks
  font = renderer._fe_hangul
  font.texture = NS(id=11, width=8192, height=2048)
  font.recs = {}
  hashes = bytearray(32 * atlas.HANGUL_COUNT)
  for index, glyph in font.glyphs.items():
    font.recs[index] = NS(x=4 + index % 100, y=44)
    glyph.image.data, glyph.image.height = None, 2
    start = (index - atlas.HANGUL_START)*32
    hashes[start:start+32] = hashlib.sha256(b'abcd').digest()
  reads = []

  def read(texture, level, x, y, z, width, height, depth, channel, fmt, n, data):
    reads.append(x)
    assert (width, height, n) == (8, 2, 16)
    ct.memmove(data, b'ab------cd' if len(reads) != 2 else b'ab------c?', 10)

  gl = NS(glGetIntegerv=lambda k, ptr: None, glGetTextureSubImage=read, glGetError=lambda: 0)
  renderer._fe_mask_store = (gl, 11, bytes(hashes))
  assert not atlas._prepare_masks(renderer, font, '가힣', rl)
  first = font.glyphs[atlas.HANGUL_START].image
  assert first.format == 2 and first.data == b'\xffa\xffb\xffc\xffd'
  assert atlas._prepare_masks(renderer, font, '가힣', rl)
  assert len(reads) == 3 and reads[1] == reads[2] and not freed
  first.data = None
  assert not atlas._prepare_masks(renderer, font, '가', rl)
  font.recs[atlas.HANGUL_START].x = float('nan')
  first.format = 1
  assert not atlas._prepare_masks(renderer, font, '가', rl)
  assert len(reads) == 3


@pytest.mark.parametrize('fault', ['none', 'hook', 'shared', 'slot_oom', 'late_glyph', 'nonwhite', 'allocation', 'copy', 'corrupt', 'wrong_size',
                                   'trailing', 'second_stream'])
def test_latin_images_keep_fallback_and_restore_only_used_glyphs(masks, fault):
  module, renderer, rl, freed = masks
  atlas.defer_hangul(module, rl)
  pixels = [bytes([255, i, 255, 255-i]) for i in range(95)]
  glyphs = [NS(value=i+32, image=NS(data=p, width=2, height=1, mipmaps=1, format=2)) for i, p in enumerate(pixels)]
  renderer._owns_font = fault != 'shared'
  font = renderer._font = NS(baseSize=160, glyphCount=95, glyphPadding=4, glyphs=glyphs)
  renderer._font_for_text = lambda t: font if t.isascii() else renderer._korean_font
  rl.ffi.NULL = None
  rl.ffi.memmove = lambda dst, src, size: dst.__setitem__(slice(size), src)
  if fault == 'hook':
    renderer._world_label_texture = lambda *args: None
  if fault == 'late_glyph':
    glyphs[-1].value = 0
  if fault == 'nonwhite':
    pixels[-1] = glyphs[-1].image.data = b'\xffx\xfey'

  slots = []
  new = rl.ffi.new
  def allocate(kind, value=None):
    if fault == 'slot_oom':
      raise MemoryError
    slots.append(kind)
    return new(kind, value)
  rl.ffi.new = allocate
  atlas.defer_latin(renderer, rl)
  rl.ffi.new = new
  if fault in ('hook', 'shared', 'slot_oom', 'late_glyph', 'nonwhite'):
    assert not freed and [g.image.data for g in glyphs] == pixels
    assert not hasattr(renderer, '_fe_packed_latin') and not hasattr(renderer, '_fe_latin')
    return
  assert slots == ['Image *']
  assert freed == pixels[:31] + pixels[32:]
  assert len(freed) == len(renderer._fe_packed_latin) == 94
  assert glyphs[31].image.data == pixels[31]  # '?'
  index = ord('7') - 32
  pending = NS(font=font, text='77?')
  original = renderer._fe_packed_latin[index]
  if fault == 'none':
    assert all(zlib.decompress(data) == pixels[i][1::2] for i, data in renderer._fe_packed_latin.items())
  if fault == 'wrong_size':
    renderer._fe_packed_latin[index] = zlib.compress(pixels[index])
  if fault in ('trailing', 'second_stream'):
    renderer._fe_packed_latin[index] += b'x' if fault == 'trailing' else original
  alloc, move = rl.rl.MemAlloc, rl.ffi.memmove
  if fault == 'allocation':
    rl.rl.MemAlloc = lambda size: None
  if fault == 'copy':
    def fail(*args):
      raise BufferError
    rl.ffi.memmove = fail
  if fault == 'corrupt':
    renderer._fe_packed_latin[index] = original[:-1]
  if fault != 'none':
    assert renderer._create_stroked_text_texture(pending) is None
    assert glyphs[index].image.data is None and len(freed) == 94 + (fault == 'copy')
    renderer._fe_packed_latin[index] = original
    rl.rl.MemAlloc, rl.ffi.memmove = alloc, move
  assert renderer._create_stroked_text_texture(pending) == ('stroke', '77?')
  first = glyphs[index].image.data
  assert first == pixels[index] and len(renderer._fe_packed_latin) == 93
  assert renderer._world_label_texture('7D', 32, 'white') == ('label', '7D')
  assert first is glyphs[index].image.data and glyphs[36].image.data == pixels[36]
  assert len(renderer._fe_packed_latin) == 92 and glyphs[-1].image.data is None


@pytest.mark.parametrize('route', ['stroke', 'label'])
@pytest.mark.parametrize('fault', ['none', 'late_read', 'builder', 'trim_oom'])
def test_hangul_lru_retains_current_word_and_rechecks_evicted_pixels(masks, monkeypatch, route, fault):
  from collections import OrderedDict
  module, renderer, rl, freed = masks
  monkeypatch.setattr(atlas, 'MASK_LIMIT', 2)
  font = renderer._fe_hangul
  renderer._fe_recent_masks = OrderedDict()
  images = {char: font.glyphs[atlas.HANGUL_START + ord(char) - atlas.HANGUL_FIRST].image for char in '가힣쏘'}
  for image in images.values():
    image.data = None
  reads = []
  def read(owner, current, index):
    char = chr(atlas.HANGUL_FIRST + index - atlas.HANGUL_START)
    reads.append(char)
    return None if fault == 'late_read' and len(reads) == 3 else b'ab'
  monkeypatch.setattr(atlas, '_read_mask', read)
  def allocate(kind, value=None):
    if value is None and fault == 'trim_oom':
      raise MemoryError
    return ImageSlot([copy(value)])
  rl.ffi.new, rl.ffi.NULL = allocate, None
  def cache(text):
    assert all(images[c].data == b'\xffa\xffb' for c in text)
    if fault == 'builder' and len(text) == 4:
      raise RuntimeError('upload')
    return text
  module.ClusterUiRenderer._world_label_texture = lambda self, t, s, c: cache(t)
  module.ClusterUiRenderer._create_stroked_text_texture = lambda self, p: cache(p.text)
  atlas.defer_hangul(module, rl)

  def draw(word):
    if route == 'stroke':
      return renderer._create_stroked_text_texture(NS(font=font, text=word))
    return renderer._world_label_texture(word, 24, 'white')

  if fault == 'builder':
    with pytest.raises(RuntimeError, match='upload'):
      draw('가힣가쏘')
  elif fault == 'late_read':
    assert draw('가힣가쏘') is None and not freed
    assert draw('가힣가쏘') == '가힣가쏘'
  else:
    assert draw('가힣가쏘') == '가힣가쏘'
  if fault == 'trim_oom':
    assert not freed and all(i.data for i in images.values())
    fault = 'none'
    renderer._korean_font = None  # UnloadFont may already have freed the pending masks.
    atlas._trim_masks(renderer, rl)
    assert not freed
    renderer._korean_font = font
    draw('가쏘')
  assert freed == [b'\xffa\xffb'] and images['힣'].data is None and images['힣'].format == 1
  assert draw('힣힣') == '힣힣' and reads[-1] == '힣'
  assert images['가'].data is None and len(renderer._fe_recent_masks) == len(freed) == 2


@pytest.mark.parametrize('fault', ['none', 'allocation', 'copy', 'corrupt', 'draw'])
def test_private_stroke_releases_only_its_own_latin_masks(masks, monkeypatch, fault):
  module, renderer, rl, freed = masks
  rl.ffi.NULL = None
  rl.ffi.memmove = lambda dst, src, size: dst.__setitem__(slice(size), src)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  pixels = [bytes([255, i, 255, 255-i]) for i in range(95)]
  glyphs = [NS(value=i+32, image=NS(data=p, width=2, height=1, mipmaps=1, format=2)) for i, p in enumerate(pixels)]
  font = renderer._font = NS(baseSize=160, glyphCount=95, glyphPadding=4, glyphs=glyphs)
  renderer._owns_font = True
  renderer._font_for_text = lambda _: font
  first, second, hot, fallback = (ord(ch)-32 for ch in '37D?')
  draws = []

  def stroke(obj, pending):
    for index in first, second, hot, fallback:
      assert glyphs[index].image.data == pixels[index]
    draws.append(pending.text)
    if fault == 'draw':
      raise ValueError('draw error')
    return True

  module.ClusterUiRenderer._create_stroked_text_texture = stroke
  atlas.defer_hangul(module, rl)
  atlas.defer_latin(renderer, rl)
  assert renderer._world_label_texture('D', 32, 'white') == ('label', 'D')
  active = glyphs[hot].image.data
  packed = renderer._fe_packed_latin
  saved = packed[second]
  alloc, copy_pixels = rl.rl.MemAlloc, rl.ffi.memmove
  if fault == 'allocation':
    rl.rl.MemAlloc = lambda size: None if glyphs[first].image.data else alloc(size)
  if fault == 'copy':
    def fail(dst, src, size):
      if glyphs[first].image.data:
        raise BufferError
      copy_pixels(dst, src, size)
    rl.ffi.memmove = fail
  if fault == 'corrupt':
    packed[second] = saved[:-1]
  pending = NS(font=font, text='D33?7')
  for _ in range(2):
    start = len(freed)
    if fault == 'draw':
      with pytest.raises(ValueError, match='draw error'):
        renderer._create_stroked_text_texture(pending)
    else:
      assert renderer._create_stroked_text_texture(pending) is (True if fault == 'none' else None)
    assert len(freed) - start == (1 if fault in ('allocation', 'corrupt') else 2)
    assert glyphs[first].image.data is glyphs[second].image.data is None
    assert glyphs[hot].image.data is active and glyphs[fallback].image.data is pixels[fallback]
    assert first in packed and second in packed and hot not in packed
    rl.rl.MemAlloc, rl.ffi.memmove, packed[second] = alloc, copy_pixels, saved
    fault = 'none'
  assert draws and draws[-1] == pending.text


@pytest.mark.parametrize('left,width,height,stride', [(0, 1, 1, 8), (7, 25, 31, 40), (512, 64, 40, 576)])
def test_mask_crop_excludes_adjacent_glyphs_and_alignment(masks, left, width, height, stride):
  # Exercise a short final row, non-zero origin and the largest supported block.
  _, renderer, rl, freed = masks
  src = bytearray(i % 251 for i in range(stride * height))
  expected = bytes(src[y * stride + left + x] for y in range(height) for x in range(width))
  mask = atlas._mask_crop(src, stride, left, width, height)
  src[:] = b'\0' * len(src)
  assert mask == expected
  glyph = renderer._fe_hangul.glyphs[atlas.HANGUL_START]
  glyph.image = NS(data=None, width=width, height=height, format=1)
  atlas._expand_mask(glyph, rl, mask)
  assert glyph.image.data[::2] == b'\xff' * len(expected)
  assert glyph.image.data[1::2] == expected and not freed


@pytest.mark.parametrize('bad_mask', [b'1', b'123'])
def test_partial_mask_does_not_replace_glyph(masks, bad_mask):
  _, renderer, rl, freed = masks
  glyph = renderer._fe_hangul.glyphs[atlas.HANGUL_START]
  with pytest.raises(ValueError):
    atlas._expand_mask(glyph, rl, bad_mask)
  assert glyph.image.format == 1 and glyph.image.data == b'\0\xff'
  assert freed == [bytearray(4)]
