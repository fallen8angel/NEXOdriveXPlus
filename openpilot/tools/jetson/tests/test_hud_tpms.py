"""Fault injection for the dedicated renderer. No display, USB or GPU access."""
import hashlib
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson import hud_tpms as cache


@pytest.mark.parametrize('fault', ['none', 'empty', 'no_id', 'shape', 'bit', 'error'])
def test_keep_original_until_last_placement_verified(monkeypatch, fault):
  texture = NS(width=cache.W, height=cache.H*3, format=7, id=0 if fault == 'no_id' else 91)
  if fault == 'shape':
    texture.width += 1
  unloaded, checks = [], []
  rl = NS(BLACK=0, WHITE=1, ffi=NS(cast=lambda kind, ptr: ptr), Image=lambda *a: a,
          load_texture_from_image=lambda view: texture, unload_texture=unloaded.append)

  def sample(gl, rl, target, original, offset, color=None, candidate=None, expected=None):
    if candidate is not None:
      assert expected == b'\x00'
      checks.append((offset, color))
      if (offset, color) == (796, 1):
        if fault == 'error':
          raise ValueError('readback')
        if fault == 'bit':
          return b'\x01'
    if color is None:
      return bytes([int(fault != 'empty')]) * (cache.W*cache.H*4)
    return b'\x00'

  monkeypatch.setattr(cache, '_sample', sample)
  if fault == 'error':
    with pytest.raises(ValueError, match='readback'):
      cache._candidate(None, rl, None, None)
  else:
    assert cache._candidate(None, rl, None, None) is (texture if fault == 'none' else None)
  if fault == 'none':
    assert checks == [(dx, color) for dx in (0, 792, 796) for color in (0, 1)]
  assert unloaded == ([texture] if fault in ('shape', 'bit', 'error') else [])


def test_restore_gl_state_on_failure():
  events = []
  rl = NS(BLANK=0, begin_texture_mode=lambda t: events.append('begin'), end_texture_mode=lambda: events.append('end'),
          clear_background=lambda c: None, rl_push_matrix=lambda: events.append('push'),
          rl_pop_matrix=lambda: events.append('pop'), rl_translatef=lambda *a: None,
          rl_disable_color_blend=lambda: events.append('disable'), rl_enable_color_blend=lambda: events.append('enable'))
  with pytest.raises(ValueError, match='Missing tire icon'):
    cache._sample(None, rl, None, lambda: False, 0)
  assert events == ['begin', 'push', 'disable', 'enable', 'pop', 'end']


@pytest.mark.parametrize('fault', ['none', 'file', 'layout', 'changed', 'scissor', 'depth', 'blend', 'active', 'mismatch'])
def test_private_renderer_selects_verified_slot_or_reloads_original(monkeypatch, tmp_path, fault):
  original = NS(id=12, width=1448, height=1086, format=7)
  replacement = NS(id=15)
  target = NS(id=18, texture=NS(id=19, width=1920, height=480, format=7))
  matrix = NS(m0=1, m5=1, m1=0, m4=0, m13=0, m12=0)
  unloaded, drawn = [], []
  path = tmp_path/'test-icon'
  path.write_bytes(b'icon')
  monkeypatch.setitem(globals(), 'TPMS_CAR_ICON_PATH', path)
  monkeypatch.setattr(cache, 'ICON_SHA', hashlib.sha256(b'icon').hexdigest())
  if fault != 'file':
    monkeypatch.setattr(cache.atlas, 'FE_RENDERER_SHA', hashlib.sha256(cache.Path(__file__).read_bytes()).hexdigest())
  if fault == 'changed':
    path.write_bytes(b'new icon')

  class Renderer:
    width, height, hidden = 1920, 480, fault != 'layout'
    _capture_target = None
    _tpms_car_texture = original

    def _draw_tpms_car_icon(self):
      assert self._tpms_car_texture is original
      return True

    def _get_capture_target(self):
      return target

    def _load_icon_texture(self, file, label):
      assert file == path
      return original

  enabled = {0x0BE2: fault != 'blend', 0x0C11: fault == 'scissor', 0x0B71: fault == 'depth'}
  gl = NS(glGetError=lambda: 0, glGetIntegerv=lambda *a: None, glIsEnabled=lambda key: enabled[key])
  rl = NS(rl=NS(rlGetActiveFramebuffer=lambda: int(fault == 'active'), rlFramebufferComplete=lambda f: True),
          rl_get_matrix_transform=lambda: matrix, unload_texture=unloaded.append)
  monkeypatch.setattr(cache.atlas, '_desktop_gl', lambda: gl)
  monkeypatch.setattr(cache, '_candidate', lambda *a: None if fault == 'mismatch' else replacement)
  monkeypatch.setattr(cache, '_draw', lambda rl, texture, shift: drawn.append((texture.id, shift)))
  renderer = Renderer()
  assert cache.compact(renderer, rl) is (fault == 'none')
  if fault != 'none':
    assert renderer._tpms_car_texture is original and not unloaded
    return
  assert unloaded == [original]
  for matrix.m12 in (0, 792, 796):
    assert renderer._draw_tpms_car_icon()
  assert drawn == [(15, 0), (15, 792), (15, 796)]
  matrix.m13 = .5
  assert renderer._draw_tpms_car_icon() and renderer._draw_tpms_car_icon()
  assert unloaded == [original, replacement]


@pytest.mark.parametrize('offset', cache.OFFSETS)
@pytest.mark.parametrize('fault', ['draw', 'clear', 'unsupported', 'query'])
def test_tpms_clear_only_inside_verified_sample(offset, fault):
  previous = (3, 7, 20, 40)
  events = []

  def get_box(key, dst):
    assert key == 0x0C10
    dst[:] = previous

  def clear(color):
    events.append(('clear', color))
    if fault == 'clear':
      raise RuntimeError('clear')

  def draw():
    events.append('draw')
    raise RuntimeError('draw')

  gl = NS(glGetIntegerv=get_box, glGetError=lambda: int(fault == 'query'))
  api = NS(rlEnableScissorTest=lambda: events.append('enable'), rlDisableScissorTest=lambda: events.append('disable'),
           rlScissor=lambda *box: events.append(box))
  if fault == 'unsupported':
    del api.rlDisableScissorTest
  rl = NS(rl=api, begin_texture_mode=lambda t: events.append('begin'), end_texture_mode=lambda: events.append('end'),
          clear_background=clear, rl_push_matrix=lambda: None, rl_translatef=lambda *a: None, rl_pop_matrix=lambda: None)
  with pytest.raises((RuntimeError, ValueError), match={'clear': 'clear', 'query': 'scissor'}.get(fault, 'draw')):
    cache._sample(gl, rl, None, draw, offset, 17)
  if fault == 'query':
    assert events == ['begin', 'end']
  elif fault == 'unsupported':
    assert events == ['begin', ('clear', 17), 'draw', 'end']
  else:
    expected = ['begin', 'enable', (1010 + offset, 11, 104, 79), ('clear', 17), 'disable', previous]
    assert events == expected + (['draw'] if fault == 'draw' else []) + ['end']


@pytest.mark.parametrize('offset', cache.OFFSETS)
@pytest.mark.parametrize('color', [(0, 0, 0, 0), (0, 0, 0, 255), (255, 255, 255, 255)])
def test_direct_clear_preserves_texture_origin_and_color(offset, color):
  calls = []

  def clear(*args):
    calls.append((*args[:-1], tuple(args[-1])))

  target = NS(texture=NS(id=85))
  cache._clear_sample(NS(glClearTexSubImage=clear), None, offset, color, target)
  assert calls == [(85, 0, 1010+offset, 11, 0, 104, 79, 1, 0x1908, 0x1401, color)]


@pytest.mark.parametrize('missing', [None, 0, 1, 2, 3, -1])
@pytest.mark.parametrize('byte', [0, 127, 255])
def test_incomplete_candidate_sample_rejects_even_a_black_byte(monkeypatch, missing, byte):
  expected = bytes([byte]) * (cache.W*cache.H*4)
  unloaded = []
  reads = 0

  def nop(*args):
    pass

  def read(*args):
    nonlocal reads
    reads += 1
    buf = args[-1]
    skipped = buf[missing] if missing is not None else None
    # Read all three placements and both blend colors. Omit a single
    # byte on the very last comparison, without reporting a GL error.
    buf[:] = expected if reads > 3 else b'\xff' * len(buf)
    if reads == 15 and missing is not None:
      buf[missing] = skipped

  texture = NS(width=cache.W, height=cache.H*3, format=7, id=91)
  gl = NS(glGetTextureSubImage=read, glGetError=lambda: 0, glClearTexSubImage=nop)
  rl = NS(BLACK=(0, 0, 0, 255), WHITE=(255, 255, 255, 255), BLANK=(0, 0, 0, 0), ffi=NS(cast=nop), Image=nop,
          load_texture_from_image=lambda view: texture, unload_texture=unloaded.append,
          begin_texture_mode=nop, end_texture_mode=nop, clear_background=nop, rl_push_matrix=nop, rl_pop_matrix=nop, rl_translatef=nop,
          rl_disable_color_blend=nop, rl_enable_color_blend=nop, rl_draw_render_batch_active=nop)
  monkeypatch.setattr(cache, '_draw', nop)
  result = cache._candidate(gl, rl, NS(texture=NS(id=85)), lambda: True)
  assert reads == 15
  assert result is (texture if missing is None else None)
  assert unloaded == ([] if missing is None else [texture])


@pytest.mark.parametrize('size', [65535, 65536, 65537, 1183226])
def test_renderer_asset_digest_rechecks_tail_after_replacement(tmp_path, size):
  path = tmp_path / 'icon'
  pixels = b'x' * size
  path.write_bytes(pixels)
  original = cache.atlas.asset_digest(path)
  assert original == hashlib.sha256(pixels).hexdigest()
  path.write_bytes(pixels[:-1] + b'y')
  assert cache.atlas.asset_digest(path) != original
  path.unlink()
  with pytest.raises(FileNotFoundError):
    cache.atlas.asset_digest(path)


@pytest.mark.parametrize('terminal', [0, None])
def test_asset_digest_short_reads_require_real_eof(terminal):
  from contextlib import nullcontext
  chunks = iter([b'large', b'x', b'y'])
  blocks = []

  def readinto(block):
    blocks.append(block)
    data = next(chunks, None)
    if data is None:
      return terminal
    block[:len(data)] = data
    return len(data)

  path = NS(open=lambda *a, **kw: nullcontext(NS(readinto=readinto)))
  if terminal is None:
    with pytest.raises(OSError, match='Incomplete HUD asset'):
      cache.atlas.asset_digest(path)
  else:
    assert cache.atlas.asset_digest(path) == hashlib.sha256(b'largexy').hexdigest()
  assert len(blocks) == 4 and len(blocks[0]) <= 65536 and all(block is blocks[0] for block in blocks)
