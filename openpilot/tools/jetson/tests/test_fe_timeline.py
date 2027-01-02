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


@pytest.mark.parametrize('fault', ['legacy', 'measured', 'mismatch', 'conflict', 'missing', 'invalid', 'wrong_mode'])
def test_age_at_capture_requires_consistent_same_frame(fault, capsys):
  first, last, rows = timeline()
  for sample in (first, last):
    event = next(e for e in sample['events'] if e['kind'] == 'encoder_expired')
    event.update(wait_ms=31.89, lease_remaining_s=-.0019)
    if fault == 'measured':
      event.update(source_age_ms=470., render_ms=6.1)
    if fault == 'mismatch':
      event.update(source_age_ms=470.1)
    if fault == 'conflict' and sample is first:
      event.update(lease_remaining_s=-.0002)
    if fault == 'missing':
      del event['lease_remaining_s']
    if fault == 'invalid':
      event.update(lease_remaining_s=False)
    if fault == 'wrong_mode':
      event.update(mode='waiting_data')
  check.print_timeline(history(rows), first, last, 3.)
  out = capsys.readouterr().out
  assert '인코더 만료 #1' in out
  assert ('보정 입력 경과 약 470.0ms' in out) == (fault in ('legacy', 'measured'))
  assert ('렌더링 6.10ms' in out) == (fault == 'measured')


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


def test_boot_events_before_first_counter_do_not_create_a_rate_or_causal_claim(capsys):
  hud = HudPipelineTrace()
  a = sample(hud, 35.916, 6839.3)
  a['memavailable_kb'] = round(6839.3*1024)
  hud.encoded(expired=True, mode='vehicle', now=39.3749, wait_ms=32.03)
  hud.panel(now=39.3768, mode='vehicle')
  hud.panel(now=39.5711, mode='vehicle')
  b = sample(hud, 40.924, 6561)
  b['memavailable_kb'] = round(6561.3*1024)
  info = history([a, b, sample(hud, 45.924)])
  first, last = hud.snapshot(now=42.), hud.snapshot(now=46.)
  check.print_timeline(info, first, last, 1.)
  text = capsys.readouterr().out
  assert text.count('RAM 미달 진입 표본 사이') == 2
  assert text.index('39.3749') < text.index('39.3768~39.5711') and '194.3ms' in text
  info['crossing'] = (39.375, 39.49, 7000*1024, 6500*1024)
  check.print_timeline(info, first, last, 1.)
  assert 'RAM 미달 진입 표본 사이' not in capsys.readouterr().out


def test_evicted_evidence_is_not_counted_as_recent(monkeypatch, capsys):
  # Same clock layout as the earlier archive. Every retained event is unrelated.
  # Advance the simulated wall clock with the monotonic one, as in the supplied generation-0 trace.
  wall = [2051.240828]
  monkeypatch.setattr('openpilot.tools.jetson.hud_pipeline_trace.time.time', lambda: wall[0] + 1_800_000_000)
  hud = HudPipelineTrace()
  hud.encoded(expired=True, mode='vehicle', now=2051.240828)
  wall[0] = 2514.215192544
  hud.panel(now=2513.995190528)
  hud.panel(now=2514.215192544)
  for i in range(48):
    wall[0] = 2600+i
    hud.event('gear_input', now=2600+i, reason='not for output')
  rows = [sample(hud, 2893.841), sample(hud, 2898.841)]
  first, last = hud.snapshot(now=2868.), hud.snapshot(now=2899.)
  assert first['clock_generation'] == last['clock_generation'] == 0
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


@pytest.mark.parametrize('fault', ['none', 'no_stamp', 'duplicate', 'restart', 'old', 'other_boot', 'skew', 'other_pid',
                                   'unknown', 'stopped', 'new_generation', 'inconsistent', 'session', 'stale_trace'])
def test_one_missing_renderer_can_only_report_end_snapshot(monkeypatch, capsys, fault):
  # One missing renderer report at +10.5 s on an otherwise connected NCM link.
  # The first trace carries an older event that is absent from the final trace.
  hud = HudPipelineTrace()
  hud.panel(now=61.6462, mode='vehicle')
  hud.panel(now=61.9, mode='vehicle')
  first = hud.snapshot(now=62.)
  rows = [sample(hud, 62.1)]
  for index in range(1, 282):
    at = 61.9 + index * .1
    hud.encoded(expired=False, mode='vehicle', now=at)
    hud.panel(now=at, mode='vehicle')
    if index <= 48:
      hud.event('gear_input', now=at)
    if index % 50 == 0:
      rows.append(sample(hud, at+.2))
  hud.panel(now=90.1602, mode='vehicle')
  last = hud.snapshot(now=90.2)
  rows.append(sample(hud, 90.4))
  if fault == 'new_generation':
    last['clock_generation'] += 1
  if fault == 'inconsistent':
    last['encoder_sent_count'] = 10000000
  now, reads = [100.], []
  def local():
    return dict(pid=2, connection_id=3, updated=now[0], state='connected', hud_rx_confirmed=True,
                peer=dict(host_pid=5, jetson_boot_id='same', jetson_state_mono=now[0]-38,
                          hud_pipeline=dict(renderer_running=True, renderer_pid=7)))
  def observe():
    for i in range(1, 121):
      now[0] += .25
      x = local()
      if i == 42 or (fault == 'duplicate' and i == 43):
        peer = x['peer']
        peer.update(hud_pipeline={}, hud_diagnostics=dict(recovery=dict(report_status='missing')))
        if fault == 'no_stamp':
          del peer['jetson_state_mono']
        if fault == 'restart':
          peer['hud_pipeline'] = dict(renderer_running=True, renderer_pid=22)
        if fault == 'other_boot':
          peer['jetson_boot_id'] = 'different'
        if fault == 'old':
          x['updated'] -= 2
        if fault == 'skew':
          peer['jetson_state_mono'] += 1
        if fault == 'other_pid':
          peer['telemetry'] = dict(nexo_hud_recovery=dict(renderer_pid=8))
        if fault == 'unknown':
          peer['hud_diagnostics'] = {}
        if fault == 'stopped':
          peer['hud_pipeline']['renderer_running'] = False
        if fault == 'session':
          x['connection_id'] += 1
      yield i/4, now[0], 50, x
  def query(*, token, action):
    reads.append(action)
    if action == 'hud_trace':
      closing = reads.count('hud_trace') == 2
      return dict(ok=True, trace_age_s=2 if fault == 'stale_trace' and closing else .2, hud_pipeline_trace=last if closing else first)
    if action == 'performance':
      return dict(ok=True, performance=dict(read_only=True, processes=[]))
    if action == 'offroad_system_status':
      return dict(ok=True)
    return dict(ok=True, history=dict(available=True, read_only=True, fresh=True, age_s=1., samples=rows))
  monkeypatch.setattr(check, 'link_identity', lambda: ('usb', 'listener', 2, 3))
  monkeypatch.setattr(check, 'status', local)
  monkeypatch.setattr(check, 'management_token', lambda: 'token')
  monkeypatch.setattr(check, 'system_evidence', lambda *_: True)
  monkeypatch.setattr(check, 'observe', observe)
  monkeypatch.setattr(check.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(check, 'query_7000', query)
  assert check.remote_profile(fe=True)
  assert reads == ['offroad_system_status', 'performance', 'hud_trace', 'hud_trace', 'performance', 'performance_history']
  out = capsys.readouterr().out
  assert '전송 속도 판정 생략' in out and '초당' not in out and '메모리 변화는 미확인' in out
  assert '253.8ms' not in out and '인코더 만료 #1' not in out
  assert ('90.0000~90.1602초 · 패널 쓰기 간격 #2 160.2ms' in out) == (fault == 'none')
  if fault == 'none':
    assert '72.2500 → 72.5000 → 72.7500초' in out and '종료 시점 추적만' in out


@pytest.mark.parametrize('fault', ['none', 'renderer', 'empty_trace', 'absent', 'invalid'])
def test_panel_gap_cannot_bridge_missing_counter_even_with_live_renderer(capsys, fault):
  # Recreate the observed Jetson timing. The empty trace is a separate
  # injection: a fresh supervisor report does not authenticate the panel PID.
  hud = HudPipelineTrace()
  for at in (106.0414, 106.2414, 106.4414, 106.6414, 106.7414):
    hud.panel(now=at, mode='vehicle')
  rows = []

  def observe(at, *, middle=False):
    trace = hud.snapshot(now=at)
    pipeline = dict(renderer_running=True, renderer_pid=7, trace=trace, encoder_queue_skips=8,
                    jetson_last_panel_send_mono=trace['last_write_mono'])
    if middle:
      if fault == 'renderer':
        pipeline = {}
      elif fault == 'empty_trace':
        pipeline.update(trace={}, encoder_queue_skips=0, jetson_last_panel_send_mono=None)
      elif fault == 'absent':
        del trace['panel_gap_count']
      elif fault == 'invalid':
        trace['panel_gap_count'] = False
    peer = dict(host_pid=5, jetson_boot_id='same', jetson_state_mono=at, hud_pipeline=pipeline)
    rows.append((at, at, 50., dict(pid=2, connection_id=3, updated=at, state='connected', peer=peer)))

  observe(106.75)
  observe(106.7652)
  hud.panel(now=106.8414, mode='vehicle')
  hud.panel(now=106.9414, mode='vehicle')
  observe(107.0333, middle=True)
  hud.panel(now=107.1018, mode='vehicle')
  observe(107.2896)
  observe(107.30)
  check.analyze(rows)
  out = capsys.readouterr().out
  assert '106.9414~107.1018초 · 160.4ms' in out
  assert f"'패널 지연': {int(fault == 'none')}" in out
  assert "'인코더 생략': 0" in out and '재시작·카운터 초기화 0' in out
  assert ('누락 구간은 미확인' in out) == (fault != 'none')


def stepped_timeline(monkeypatch, step):
  # NEXO stores the marker and triggering event together. Both reads are AFTER correction.
  wall = [1100.]
  monkeypatch.setattr('openpilot.tools.jetson.hud_pipeline_trace.time.time', lambda: wall[0])
  hud = HudPipelineTrace()
  hud.panel(now=100.)
  hud.panel(now=100.2)
  hud.encoded(now=101., mode='vehicle', expired=True)
  wall[0] += step + 1.
  hud.encoded(now=102., mode='vehicle', expired=True, wait_ms=38.)
  first = hud.snapshot(now=104.)
  rows = [sample(hud, 104)]
  for i in range(48):
    hud.event('gear_input', now=105+i/10)
  rows.extend(sample(hud, t) for t in range(110, 135, 6))
  return first, hud.snapshot(now=134.), history(rows)


@pytest.mark.parametrize('step', [400., -400., 30.0001])
def test_wall_step_preserves_new_generation_suffix_after_rotation(monkeypatch, capsys, step):
  first, last, info = stepped_timeline(monkeypatch, step)
  a, b = (check.trace_point(dict(ok=True, trace_age_s=.1, hud_pipeline_trace=t), .2) for t in (first, last))
  assert check.trace_rate(a, b, 30.) == (30., 0, 0., 0, 0, 0)
  assert not info['changes']
  check.print_timeline(info, first, last, 1.)
  out = capsys.readouterr().out
  assert out.count('102.0000초 · 인코더 만료 #2 · 대기 38.00ms · 이벤트') == 1
  assert '패널 쓰기 간격 #1' not in out and '만료 #1' not in out and '요약값 · 이력' not in out


@pytest.mark.parametrize('case', ['missing', 'delta', 'time', 'generation', 'unpaired', 'crossed'])
def test_unproven_wall_boundary_withholds_order(monkeypatch, capsys, case):
  first, last, info = stepped_timeline(monkeypatch, 400.)
  marker = next(e for e in first['events'] if e['kind'] == 'wall_clock_step')
  if case == 'missing':
    first['events'].remove(marker)
  elif case == 'delta':
    marker['delta_s'] = 29.9
  elif case == 'time':
    marker['at_mono'] = 102.01
  elif case == 'generation':
    marker['clock_generation'] = True
  elif case == 'unpaired':
    first['events'].pop()
  elif case == 'crossed':
    last['clock_generation'] += 1
  check.print_timeline(info, first, last, 1.)
  out = capsys.readouterr().out
  assert '만료 #' not in out and '패널 쓰기 간격 #' not in out


def test_rotated_summary_after_wall_step_requires_new_counter_and_time(monkeypatch):
  first, last, _ = stepped_timeline(monkeypatch, 400.)
  assert check.trace_events(last, first) == {}
  last['encoder_last_expiry_age_s'] = 3.
  assert check.trace_events(last, first) == {}
  last['encoder_expired_count'] += 1
  assert check.trace_events(last, first) == {('encoder_expired', 3): (131., None, True)}
  last['encoder_last_expiry_age_s'] = 30.
  assert check.trace_events(last, first) == {}


@pytest.mark.parametrize('start,stop,tagged', [(10.9, 11.5, 3), (11.05, 11.5, 2), (11.1, 11.4, 0),
                                              (11.0999, 11.4148, 0), (10.749, 11.5, 0)])
def test_boot_passive_pair_labels_only_complete_trace_events(start, stop, tagged, capsys):
  first, last, rows = timeline()
  pair = [dict(jetson_mono_s=start, memavailable_kb=6900*1024), dict(jetson_mono_s=stop, memavailable_kb=6599*1024)]
  reply = dict(ok=True, history=dict(read_only=True, available=True, fresh=True, age_s=1., samples=rows, boot_pair=pair))
  info = check.history_summary(reply, .5)
  assert info['crossing'] is None and info['tail'] == info['above'] == 0
  check.print_timeline(info, first, last, 3.)
  text = capsys.readouterr().out
  assert text.count('부팅 별도 관측') == tagged
  assert text.count('패널 쓰기 간격 #') == 2 and text.count('인코더 만료 #') == 1
  assert 'CPU 원인·실제 화면 정지는 확인할 수 없습니다' in text
