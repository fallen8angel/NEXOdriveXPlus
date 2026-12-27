"""Reproduce disjoint HUD observation windows using only the in-memory Jetson producers."""
from copy import deepcopy

import pytest

from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace
from openpilot.tools.jetson.performance_history import compact
from openpilot.tools.nexo_usb import fe_check as check


def history(rows):
  reply = dict(ok=True, history=dict(read_only=True, available=True, fresh=True, age_s=1., samples=rows))
  return check.history_summary(reply, .5)


def sample(hud, stamp, mib=6546):
  return compact(dict(performance=dict(hud_pipeline=hud.snapshot(now=stamp-.2), hud_trace_age_s=.2,
                                       memory=dict(memavailable_kb=mib*1024), sample_monotonic=float(stamp))))


def timeline():
  # Synthetic 85 s history with two gaps and one expiry, all BEFORE the 31.14 s rate window.
  hud = HudPipelineTrace()
  rows = [sample(hud, 10)]
  hud.panel(now=11., mode='vehicle')
  hud.encoded(expired=True, mode='vehicle', now=11.1, wait_ms=38.)
  hud.panel(now=11.2538, mode='vehicle')
  hud.panel(now=11.4147, mode='vehicle')
  rows.extend(sample(hud, t) for t in range(15, 96, 5))
  first = deepcopy(hud.snapshot(now=62.))  # Each HTTP response has independent event dictionaries.
  for i in range(310):
    hud.encoded(expired=False, mode='vehicle', now=62.1+i/10)
  last = hud.snapshot(now=93.14)
  return first, last, rows


def test_disjoint_windows_preserve_order_and_duration(capsys):
  first, last, rows = timeline()
  a, b = (check.trace_point(dict(ok=True, trace_age_s=.1, hud_pipeline_trace=t), .2) for t in (first, last))
  assert check.trace_rate(a, b, 31.14) == (31.14, 310, 9.96, 0, 0, 0)
  info = history(rows)
  assert info['gaps'] == (2, 85.) and info['expired'] == (1, 85.)
  assert info['deficit'] == (18, 85., 0.)
  check.print_history(info)
  check.print_timeline(info, first, last, 3.)
  out = capsys.readouterr().out
  assert '10.000~15.000초 · 패널 지연 +2회' in out
  assert '10.000~15.000초 · 인코더 만료 +1회' in out
  assert out.index('11.1000초 · 인코더 만료 #1 · 대기 38.00ms') < out.index('11.0000~11.2538초') < out.index('11.2538~11.4147초')
  assert out.count('253.8ms') == out.count('160.9ms') == 1
  assert '동일 사건·CPU 원인·실제 화면 정지는 확인할 수 없습니다' in out


def test_evicted_evidence_is_not_counted_as_recent(capsys):
  # Same clock layout as the earlier archive. Every retained event is unrelated.
  hud = HudPipelineTrace()
  hud.encoded(expired=True, mode='vehicle', now=2051.240828)
  hud.panel(now=2513.995190528)
  hud.panel(now=2514.215192544)
  for i in range(48):
    hud.event('gear_input', now=2600+i, reason='not for output')
  rows = [sample(hud, 2893.841), sample(hud, 2898.841)]
  first, last = hud.snapshot(now=2868.), hud.snapshot(now=2899.)
  info = history(rows)
  assert not info['changes']
  check.print_timeline(info, first, last, 1.)
  out = capsys.readouterr().out
  assert 'not for output' not in out and out.count('요약값 · 이력 표본 시각 범위 밖') == 2
  assert '2513.9952~2514.2152초' in out and '220.0ms' in out and '2051.2408초' in out


def test_initial_events_survive_rotation_and_do_not_duplicate(capsys):
  first, last, rows = timeline()
  last['events'] = [dict(kind='gear_input')] * 48
  check.print_timeline(history(rows), first, last, 3.)
  out = capsys.readouterr().out
  assert out.count(' · 이벤트') == 3 and '요약값' not in out


@pytest.mark.parametrize('change', [dict(panel_gap_count=0), dict(hud_trace_age_s=2.), dict(encoder_expired_count=None),
                                    dict(panel_gap_count=2**63), dict(panel_gap_count=True)])
def test_missing_counter_does_not_bridge_or_claim_order(change, capsys):
  first, last, rows = timeline()
  rows[-1].update(change)
  info = history(rows)
  assert not any(key in change for _, _, key, _ in info['changes'])
  check.print_timeline(info, first, last, 4.)
  assert '대조를 생략' in capsys.readouterr().out


@pytest.mark.parametrize('case', ['clock', 'duplicate', 'future', 'old', 'invalid', 'length', 'nan', 'wait', 'invalid_kind'])
def test_bad_evidence_and_unknown_payloads(case, capsys):
  first, last, rows = timeline()
  event = next(e for e in last['events'] if e['kind'] == 'encoder_expired')
  if case == 'clock':
    event['clock_generation'] = 4
  elif case == 'duplicate':
    event['at_mono'] += .001
  elif case == 'future':
    event['at_mono'] = 99
  elif case == 'old':
    rows = rows[:5]
  elif case == 'invalid':
    event['at_mono'] = True
  elif case == 'length':
    last['events'] *= 50
  elif case == 'nan':
    event['at_mono'] = float('nan')
  elif case == 'wait':
    event['wait_ms'] = 'hidden-token'
  elif case == 'invalid_kind':
    event['kind'] = []
  check.print_timeline(history(rows), first, last, 3.)
  out = capsys.readouterr().out
  assert 'hidden-token' not in out
  assert ('인코더 만료 #1' in out) == (case == 'wait')


def test_ram_trend_requires_adjacent_observations():
  hud = HudPipelineTrace()
  rows = [sample(hud, 10, 6550), sample(hud, 15, 6656), sample(hud, 20, 6550), sample(hud, 25, 6546)]
  assert history(rows)['deficit'] == (2, 5., -4.)
  for bad in (dict(memavailable_kb=None), dict(memavailable_kb=False), dict(jetson_mono_s=36)):
    fixture = deepcopy(rows)
    fixture[-1].update(bad)
    assert history(fixture)['deficit'] is None


@pytest.mark.parametrize('changed', [False, True])
def test_profile_uses_existing_reads_only(monkeypatch, capsys, changed):
  first, last, rows = timeline()
  now, reads = [1.], []
  link = ('usb', 'listener', 2, 3)
  def local():
    pid = 8 if changed and 'performance_history' in reads else 7
    return dict(pid=2, connection_id=3, updated=now[0], state='connected', peer=dict(host_pid=5, jetson_boot_id='same',
                hud_pipeline=dict(renderer_running=True, renderer_pid=pid)))
  def observe():
    now[0] += 31.14
    yield 31.14, now[0], 50, local()
  def query(*, token, action):
    assert token == 'token'
    reads.append(action)
    if action == 'hud_trace':
      return dict(ok=True, trace_age_s=.2, hud_pipeline_trace=first if len(reads) == 1 else last)
    if action == 'performance':
      return dict(ok=True, performance=dict(read_only=True, processes=[]))
    assert action == 'performance_history'
    return dict(ok=True, history=dict(available=True, read_only=True, fresh=True, age_s=1., samples=rows))

  monkeypatch.setattr(check, 'link_identity', lambda: link)
  monkeypatch.setattr(check, 'status', local)
  monkeypatch.setattr(check, 'management_token', lambda: 'token')
  monkeypatch.setattr(check, 'observe', observe)
  monkeypatch.setattr(check.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(check, 'query_7000', query)
  assert check.remote_profile()
  assert reads == ['hud_trace', 'hud_trace', 'performance', 'performance_history']
  out = capsys.readouterr().out
  assert 'token' not in out and '초당 9.96 회' in out and '패널 지연 85.0초 동안 2회 증가' in out
  assert ('160.9ms' in out) == (not changed)
