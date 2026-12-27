"""Offline FE startup lifecycle. No panel, vehicle, persistent claims or live session."""
from threading import Event, get_ident
import weakref

import pytest

from openpilot.tools.jetson import nexo_n16_parser_memory, startup_animation

FRAME = (b'\x22\x44\x66\xff' * 320 * 80, 320, 80)
SAFE = {'hud_ncm_session': 'a'*32, 'hud_startup': {'safe': True}}


def play(now, enabled=True):
  player = startup_animation.StartupAnimation(claim_cycle=lambda _: True, boot=lambda: 'boot', clock=lambda: now[0],
                                              defer_decode=True, trim_after_playback=enabled)
  assert player.compose(FRAME, SAFE, SAFE) is FRAME
  refs = [weakref.ref(image) for image in player.future.result(timeout=5)[0]]
  assert player.compose(FRAME, SAFE, SAFE) != FRAME
  refs.append(weakref.ref(player.cached))
  return player, refs


def test_release_after_last_live_frame_on_decode_worker(monkeypatch):
  now, calls, decoding = [0.], [], []
  started, resume = Event(), Event()
  decode = startup_animation.decode
  def load(asset):
    decoding.append(get_ident())
    return decode(asset)
  def trim():
    calls.append((get_ident(), all(ref() is None for ref in refs)))
    started.set()
    if not resume.wait(5):
      calls.append('render blocked')
    raise RuntimeError('unsupported heap')

  monkeypatch.setattr(startup_animation, 'decode', load)
  monkeypatch.setattr(nexo_n16_parser_memory, 'trim_glibc_heap', trim)
  player, refs = play(now)
  try:
    now[0] = 2.22
    assert player.compose(FRAME, SAFE, SAFE) != FRAME and not calls
    now[0] = 2.4
    assert player.compose(FRAME, SAFE, SAFE) is FRAME
    assert started.wait(5)
    assert player.compose(FRAME, SAFE, SAFE) is FRAME
    player.close()
  finally:
    resume.set()
    player.pool.shutdown()
  assert decoding[0] != get_ident() and calls == [(decoding[0], True)]


@pytest.mark.parametrize('case', ['default', 'lost', 'alert', 'clock', 'shutdown'])
def test_skip_heap_work_on_interruption_or_disabled(monkeypatch, case):
  now, calls = [0.], []
  monkeypatch.setattr(nexo_n16_parser_memory, 'trim_glibc_heap', lambda: calls.append(True))
  player, _ = play(now, case != 'default')
  current = {'lost': None, 'alert': dict(SAFE, hud_startup={'safe': False})}.get(case, SAFE)
  now[0] = -1 if case == 'clock' else 2.4
  if case == 'shutdown':
    player.pool.shutdown()
  assert player.compose(FRAME, SAFE, current) is FRAME
  player.close()
  player.pool.shutdown()
  assert player.finished and player.future is None and not calls
