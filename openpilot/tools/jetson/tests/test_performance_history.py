"""Synthetic-only Jetson history tests: no live sensors or car controls."""
import json
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import manage, nexo_n16_diagnostics, performance_history as history
from openpilot.tools.jetson.performance_history import MAX_SAMPLES, compact, correlate
from openpilot.tools.nexo_usb import fe_check


@pytest.mark.parametrize('fault', ['ok', 'missing', 'slow', 'clock', 'stopped', 'late', 'exception'])
def test_boot_crossing_between_slow_samples(monkeypatch, tmp_path, capsys, fault):
  now = [91. if fault == 'late' else 36.]
  calls = []

  def memory(fields):
    calls.append(now[0])
    if len(calls) == 2:
      if fault == 'exception':
        raise OSError
      if fault == 'missing':
        return {}
      if fault == 'slow':
        now[0] += .026
      if fault == 'clock':
        now[0] += .8
    return {'MemAvailable_bytes': (6800 if len(calls) == 1 else 6550) << 20, 'AnonPages_bytes': 480 << 20}

  def wait(seconds):
    assert seconds >= 0
    now[0] += seconds

  stop = SimpleNamespace(is_set=lambda: fault == 'stopped', wait=wait)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  monkeypatch.setattr(history, 'service_counters', lambda: {'hud_anon_kb': len(calls)*1024})
  pair, _ = history.wait_with_boot_sample(stop, now[0]+4, None)
  if fault != 'ok':
    assert not pair
    if fault in ('stopped', 'late'):
      assert not calls
    return
  assert calls == [36., 36.5] and now[0] == 40.
  assert history.wait_with_boot_sample(stop, 45., pair)[0] is pair and len(calls) == 2
  pair[0]['secret'] = 'never forward'
  path = tmp_path/'history'
  rows = [dict(jetson_mono_s=35.916, memavailable_kb=7000*1024), dict(jetson_mono_s=40.924, memavailable_kb=6529*1024)]
  path.write_text(json.dumps(dict(samples=rows, schema_version=1, read_only=True, updated=45., boot_pair=pair)))
  monkeypatch.setattr(manage, 'time', SimpleNamespace(monotonic=lambda: 45.))
  response = manage.read_performance_history(path)
  assert 'secret' not in str(response)
  info = fe_check.history_summary(response, 1.)
  assert info['tail'] == 0 and info['samples'] == 2 and info['above'] == 1
  fe_check.print_history(info)
  text = capsys.readouterr().out
  assert '36.000~36.500' in text and 'HUD 전체 anon 1.0 → 2.0' in text
  assert not fe_check.boot_detail(pair, 36.)
  pair[1]['jetson_mono_s'] = 37.
  assert not fe_check.boot_detail(pair, 40.)


@pytest.mark.parametrize('pause', [.24, .251])
def test_boot_crossing_during_full_sample(monkeypatch, pause):
  now = [35.]
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(history, 'boot_point', lambda: dict(jetson_mono_s=now[0], memavailable_kb=(6800 if now[0] < 36 else 6550)*1024))
  stop = SimpleNamespace(is_set=lambda: False, wait=lambda s: now.__setitem__(0, now[0]+s))
  pair, previous = history.wait_with_boot_sample(stop, 36., None)
  assert pair is None and previous['jetson_mono_s'] == 35.5
  now[0] += pause
  pair, _ = history.wait_with_boot_sample(stop, 37., pair, previous)
  assert bool(pair) == (pause <= .25)


def test_hud_gap_and_cpu_overlap_is_not_causation():
  source = {'performance': {'sample_monotonic': 10., 'cpu_busy_pct': {'cpu': 90},
                           'hud_pipeline': {'panel_gap_count': 2},
                           'server_scheduler_threads': [{'runqueue_wait_ms': 100}]}}
  a = compact(source, unix_now=1000)
  assert a['panel_gap_delta'] is None
  source['performance']['hud_pipeline']['panel_gap_count'] = 3
  b = compact(source, a, unix_now=1005)
  assert b['panel_gap_delta'] == 1
  assert correlate([a, b])['gap_with_high_cpu'] == 1
  assert correlate([a, b])['gap_with_scheduler_wait'] == 1
  assert correlate([a, b])['causation_proven'] is False
  assert MAX_SAMPLES <= 48


def test_hud_gap_counter_reset_is_unknown():
  sample = {'performance': {'hud_pipeline': {'panel_gap_count': 1}}}
  assert compact(sample, {'panel_gap_count': 10})['panel_gap_delta'] is None


def test_cached_management_poll_does_not_spawn_service_queries(monkeypatch):
  from pathlib import Path
  from openpilot.tools.jetson import manage
  real_is_file = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda p: str(p) == '/etc/nv_tegra_release' or real_is_file(p))
  monkeypatch.setattr(manage, 'services', lambda: (_ for _ in ()).throw(AssertionError('systemctl in cached poll')))
  monkeypatch.setattr(manage, 'read_performance_history', lambda: {'ok': True, 'history': {'available': False}})
  assert manage.handle('performance_history') == {'ok': True, 'history': {'available': False}}
