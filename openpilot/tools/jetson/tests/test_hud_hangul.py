"""CPU text cache paths of the private FE renderer, with no GL or hardware."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson import hud_font as atlas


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
  ffi = NS(new=lambda kind, value: [copy(value)], buffer=lambda pixels, size: pixels)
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
