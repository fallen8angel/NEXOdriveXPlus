"""Replay the two observed RAM losses. Sub-second process charges are synthetic."""
import json
from collections import deque
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import manage, nexo_n16_diagnostics, performance_history as history
from openpilot.tools.nexo_usb import fe_check as check


def row(t, ram):
  return dict(jetson_mono_s=t, memavailable_kb=round(ram*1024))


def test_window_keeps_first_crossing_and_following_peak(monkeypatch, tmp_path, capsys):
  now = [28.]
  calls = []

  def memory(fields):
    t = now[0]
    calls.append(t)
    mib = 6947 - 250*(t >= 32) - 60.8*(t >= 34) - 68.2*(t >= 38)
    return dict(MemAvailable_bytes=round(mib*1024)*1024, AnonPages_bytes=400<<20,
                NvMapMemUsed_bytes=(10 + 8*(t >= 38))<<20, CmaFree_bytes=217<<20)

  def wait(seconds):
    now[0] += seconds

  stop = SimpleNamespace(is_set=lambda: False, wait=wait)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  monkeypatch.setattr(history, 'service_counters', lambda: dict(hud_anon_kb=(5+145*(now[0]>=32))*1024))
  monkeypatch.setattr(history, 'boot_processes', lambda: dict(hud_encoder_pid=11, hud_encoder_ticks=22,
                      hud_encoder_anon_kb=(8+24*(now[0]>=38))*1024, ignored='private'))
  window = deque(maxlen=24)
  pair = previous = None
  for end in (33., 38., 43., 48.):
    pair, previous = history.wait_with_boot_sample(stop, end, pair, previous, window=window)
  assert [item['jetson_mono_s'] for item in pair] == [33.5, 34.]
  assert calls[-1] == 39. and len(calls) == 23
  peaks = history.boot_peaks(window, pair)
  assert set(peaks) == {'before', 'after'}
  path = tmp_path/'history'
  rows = [row(29.509, 6947.), row(34.508, 6636.2), row(39.514, 6568.), row(44.52, 6560.)]
  path.write_text(json.dumps(dict(read_only=True, schema_version=1, updated=manage.time.monotonic(),
                                  samples=rows, boot_pair=pair, boot_peaks=peaks)))
  response = manage.read_performance_history(path)
  assert 'private' not in str(response)
  info = check.history_summary(response, 1.)
  assert info['samples'] == 4 and info['above'] == 1 and info['tail'] == 0
  check.print_history(info)
  text = capsys.readouterr().out
  assert '379.0 MiB' in text and '31.500~32.000' in text and '37.500~38.000' in text
  assert 'HUD 전체 anon 5.0 → 150.0 (+145.0)' in text
  assert '인코더 RssAnon 8.0 → 32.0 (+24.0)' in text and 'NvMapMemUsed 10.0 → 18.0 (+8.0)' in text


@pytest.mark.parametrize('fault', ['none', 'gap', 'wrong_side', 'missing', 'reset', 'invalid', 'late', 'rising'])
def test_no_false_peaks(fault):
  pair = [row(33.5, 6750.), row(34., 6600.)]
  a, b = row(38., 6580.), row(38.5, 6550.)
  if fault == 'gap':
    a['jetson_mono_s'] -= .251
  if fault == 'wrong_side':
    a['jetson_mono_s'] -= 4.6
  if fault == 'reset':
    b['jetson_mono_s'] = 37.
  if fault == 'invalid':
    a['memavailable_kb'] = True
  if fault == 'late':
    a['jetson_mono_s'], b['jetson_mono_s'] = 38.9, 39.1
  if fault == 'rising':
    b['memavailable_kb'] = 6590*1024
  if fault == 'missing':
    assert history.boot_peaks([a, None, b], pair) == {}
    return
  assert bool(check.boot_peak([a,b], pair, 'after', 45.)) == (fault == 'none')


def test_legacy_history_combines_only_adjacent_drops(capsys):
  rows = [row(29.509, 6947.), row(34.508, 6636.2), row(39.514, 6568.)]
  reply = dict(ok=True, history=dict(read_only=True, fresh=True, available=True, age_s=.1, samples=rows))
  check.print_history(check.history_summary(reply, .2))
  assert '379.0 MiB' in capsys.readouterr().out
  rows.insert(2, row(37., 6640.))
  check.print_history(check.history_summary(reply, .2))
  assert '379.0 MiB' not in capsys.readouterr().out
