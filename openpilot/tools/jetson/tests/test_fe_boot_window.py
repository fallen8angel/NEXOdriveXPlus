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


@pytest.mark.parametrize('delay,found', [(.497, True), (.75, True), (.751, False)])
@pytest.mark.parametrize('boundary', ['continuous', 'missing', 'initial'])
def test_first_crossing_during_full_collection(monkeypatch, delay, found, boundary):
  # The 32.154 and 37.151 s endpoints and their RAM are from the FE log.
  # The intra-interval drop, sampling costs and service charges are synthetic.
  now = [34.654 if boundary == 'initial' else 29.654]
  reports = []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(reports) >= 3, wait=lambda s: now.__setitem__(0, now[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)
  monkeypatch.setattr(history, 'service_counters', lambda: {'hud_anon_kb': (30 if now[0] < 36.7 else 210)*1024})
  monkeypatch.setattr(history, 'boot_processes', dict)
  monkeypatch.setattr(history, 'atomic_json', lambda _, data: reports.append(data))

  def memory():
    return round((6912.9 if now[0] < 36.7 else 6573.2)*1024)

  def full_sample(*args, **kwargs):
    now[0] += delay if reports or boundary == 'initial' else .5
    return dict(performance=dict(sample_monotonic=round(now[0], 3), memory=dict(memavailable_kb=memory())))

  monkeypatch.setattr(manage, 'performance_sample', full_sample)
  def passive_sample(fields):
    # Missing prior readings cannot be bridged. Two new, valid observations
    # may still bracket the crossing, just like a late-starting monitor.
    if boundary == 'missing' and 36.15 < now[0] < 36.16:
      return {}
    return dict(MemAvailable_bytes=memory()*1024, AnonPages_bytes=400<<20)

  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', passive_sample)
  monitor.run()
  report = reports[-1]
  assert len(report['samples']) == 3
  result = check.history_summary(dict(ok=True, history=dict(report, available=True, fresh=True, age_s=.1)), .1)
  assert result['above'] == (0 if boundary == 'initial' else 1) and result['tail'] == 0
  assert bool(result['boot_detail']) == found
  if found:
    a, b, high, low, counters = result['boot_detail']
    assert (a, b) == pytest.approx((36.654, 36.654 + delay))
    assert round((high-low)/1024, 1) == 339.7
    assert counters['HUD 전체 anon'] == (30*1024, 210*1024)


@pytest.mark.parametrize('field', ['anon', 'total_rss'])
def test_service_first_seen_at_end_of_boot_drop(field, tmp_path, capsys):
  a, b = row(36.654, 6912.9), row(37.151, 6573.2)
  # A new systemd group might only be readable at the second observation.
  b.update({f'{role}_{field}_kb': size*1024 for role, size in [('hud', 210), ('xorg', 20), ('boot', 38), ('link', 18)]})
  path = tmp_path/'history'
  path.write_text(json.dumps(dict(read_only=True, schema_version=1, updated=manage.time.monotonic(),
                                  samples=[a, b], boot_pair=[a, b])))
  reply = manage.read_performance_history(path)
  info = check.history_summary(reply, .1)
  assert not check.service_pairs([a, b])
  assert info['above'] == 1 and info['tail'] == 0 and info['shortfall_mib'] == 83
  check.print_history(info)
  text = capsys.readouterr().out
  for label, size in [('HUD 전체', 210), ('Xorg', 20), ('부팅 화면', 38), ('Jetlink', 18)]:
    assert f'{label} {field} 구간 끝 {size}.0 MiB' in text
    assert f'→ {size}.0' not in text
  assert '변화량 미확인' in text and '감소 원인 미확인' in text


@pytest.mark.parametrize('before', [dict(hud_anon_kb=False), dict(hud_total_rss_kb=0)])
def test_service_does_not_compare_invalid_or_different_accounting(before):
  assert not check.service_pairs([before, dict(hud_anon_kb=2048)], show_final=True)


@pytest.mark.parametrize('fault', ['sample', 'optional', 'publish', 'none'])
@pytest.mark.parametrize('drops', [True, False])
def test_failed_collection_breaks_ram_and_hud_continuity(monkeypatch, tmp_path, fault, drops):
  from openpilot.tools.jetson.hud_memory import boot_crossing
  # The 5 s monitor must not accidentally join the endpoints 10 s apart.
  # A failed write is different: the observer still holds a valid middle row.
  now = [29.515]
  attempts, reports = [], []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(attempts) >= 3, wait=lambda s: now.__setitem__(0, now[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000))
  monkeypatch.setattr(history, 'boot_point', lambda: None)
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)
  monkeypatch.setattr(manage, 'time', history.time)

  def full_sample(*args, **kwargs):
    now[0] += .25
    attempts.append(now[0])
    if fault == 'sample' and len(attempts) == 2:
      raise OSError
    ram = 6552 if drops and len(attempts) == 3 else 6852.7
    return dict(performance=dict(sample_monotonic=now[0], memory=dict(memavailable_kb=round(ram*1024)),
                                 hud_pipeline=dict(panel_gap_count=len(attempts), encoder_expired_count=len(attempts)),
                                 hud_trace_age_s=.1))

  def charges():
    if fault == 'optional' and len(attempts) == 2:
      raise OSError
    return {}

  def publish(_, data):
    if fault == 'publish' and len(attempts) == 2:
      raise OSError
    reports.append(data)

  monkeypatch.setattr(manage, 'performance_sample', full_sample)
  monkeypatch.setattr(history, 'service_counters', charges)
  monkeypatch.setattr(history, 'atomic_json', publish)
  monitor.run()
  path = tmp_path/'history'
  path.write_text(json.dumps(reports[-1]))
  response = manage.read_performance_history(path)
  rows = response['history']['samples']
  info = check.history_summary(response, .1)
  assert info['available_mib'] == (6552 if drops else 6852)
  if fault == 'sample':
    assert info['crossing'] is None and boot_crossing(rows, now[0]) is None
    assert info['longest'] == 1 and info['valid'] == 2
    assert info['gaps'] is info['expired'] is rows[-1]['panel_gap_delta'] is None
    assert reports[-1]['correlation']['gap_samples'] == 0
    assert list(rows[1]) == ['jetson_mono_s']
  else:
    assert bool(info['crossing']) is drops
    assert info['longest'] == (2 if drops else 3) and info['valid'] == 3
    assert info['gaps'] == info['expired'] == (2, 10.)
    assert reports[-1]['correlation']['gap_samples'] == 2


@pytest.mark.parametrize('failed', ['group', 'process', 'both', 'none'])
@pytest.mark.parametrize('duration', [.01, .026])
def test_optional_boot_charge_fault_preserves_only_timely_memory(monkeypatch, failed, duration):
  now = [33.]
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', lambda fields: {
    'MemAvailable_bytes': 6583 << 20, 'AnonPages_bytes': 350 << 20})

  def read(kind, fields):
    now[0] += duration/2
    if failed in (kind, 'both'):
      raise OSError
    return fields

  monkeypatch.setattr(history, 'service_counters', lambda: read('group', {'hud_anon_kb': 200*1024}))
  monkeypatch.setattr(history, 'boot_processes', lambda: read('process', dict(hud_encoder_pid=15, hud_encoder_ticks=2999)))
  pair, current = history._observe_boot(None, row(32.5, 6800), [])
  if duration > .025:
    assert current is pair is None
    return
  assert pair and current['memavailable_kb'] == 6583*1024
  assert ('hud_anon_kb' in current) == (failed not in ('group', 'both'))
  assert ('hud_encoder_pid' in current) == (failed not in ('process', 'both'))
  perf = dict(sample_monotonic=now[0], memory={'anonpages_kb': 111})
  fields = history.compact(dict(performance=perf), unix_now=1000)
  fields.update(history._service_fields(perf))
  assert fields['anonpages_kb'] == 111
  assert ('hud_anon_kb' in fields) == (failed not in ('group', 'both'))
  assert ('hud_encoder_pid' in fields) == (failed not in ('process', 'both'))


@pytest.mark.parametrize('delay', [.002, .026, .251])
def test_slow_group_read_never_erases_same_meminfo_fields(monkeypatch, delay):
  # Three FE sample times. System and service charges here are synthetic.
  now = [0.]
  calls, rows = [], []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))

  def groups():
    now[0] += delay
    return dict(hud_anon_kb=(21+len(rows)*50)*1024)

  monkeypatch.setattr(history, 'service_counters', groups)
  monkeypatch.setattr(history, 'boot_processes', lambda: calls.append(1) or dict(hud_encoder_pid=10, hud_encoder_ticks=2354))
  for i, (stamp, ram) in enumerate(((31.765, 6880.86), (36.765, 6583.04), (41.769, 6580.16))):
    now[0] = stamp
    perf = dict(sample_monotonic=stamp, memory=dict(memavailable_kb=round(ram*1024),
                anonpages_kb=(200+100*i)*1024, shmem_kb=0, sunreclaim_kb=True, ignored='SECRET'))
    item = history.compact(dict(performance=perf), unix_now=1000)
    item.update(history._service_fields(perf))
    rows.append(item)
  report = check.history_summary(dict(ok=True, history=dict(samples=rows, fresh=True, read_only=True, available=True, age_s=.1)), .1)
  assert report['tail'] == 0 and report['shortfall_mib'] == 76 and round(report['combined'][1]/1024, 1) == 300.7
  for i, fields in enumerate((report['entry'], report['subsequent']['fields'])):
    values = fields['services']
    assert values['시스템 AnonPages'] == ((200+100*i)*1024, (300+100*i)*1024)
    assert values['시스템 Shmem'] == (0, 0)
    assert '시스템 SUnreclaim' not in values and 'SECRET' not in str(rows)
    assert ('HUD 전체 anon' in values) == (delay <= .25)
  assert len(calls) == (3 if delay <= .025 else 0)


@pytest.mark.parametrize('delta,accepted', [(.7499999, True), (.75, True), (.7500001, False), (.7500004, False)])
def test_passive_window_checks_unrounded_monotonic_time(monkeypatch, delta, accepted):
  # Even sub-microsecond rounding can join samples outside the 750 ms window.
  now = [32.]
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(history, 'service_counters', dict)
  monkeypatch.setattr(history, 'boot_processes', dict)
  ram = iter((6881, 6580, 6500))
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes',
                      lambda fields: dict(MemAvailable_bytes=next(ram) << 20, AnonPages_bytes=400 << 20))
  window = []
  _, previous = history._observe_boot(None, None, window)
  now[0] += delta
  pair, current = history._observe_boot(None, previous, window)
  assert bool(pair) == accepted
  assert bool(check.boot_detail(json.loads(json.dumps(window)), 40.)) == accepted
  # A later loss cannot use a rounded interval either.
  now[0] += delta
  history._observe_boot(pair, current, window)
  peaks = history.boot_peaks(window, [row(31.5, 6800), row(32., 6600)])
  assert ('after' in peaks) == accepted


@pytest.mark.parametrize('side', ['before', 'after'])
@pytest.mark.parametrize('fault', ['ok', 'ram', 'pid', 'anon'])
def test_peak_sharing_an_endpoint_must_use_the_same_observation(side, fault):
  # The collector stores the very same sample in the pair and its window.
  pair = [dict(row(t, ram), hud_renderer_pid=19, hud_anon_kb=1200)
          for t, ram in ((33.5, 6700), (34., 6600))]
  shared = dict(pair[int(side == 'after')])
  if fault != 'ok':
    shared[dict(ram='memavailable_kb', pid='hud_renderer_pid', anon='hud_anon_kb')[fault]] += 1
  peak = [row(33., 6820), shared] if side == 'before' else [shared, row(34.5, 6540)]
  assert bool(check.boot_peak(peak, pair, side, 40.)) == (fault == 'ok')
  assert check.boot_detail(pair, 40.)[:2] == (33.5, 34.)


@pytest.mark.parametrize('invalid', [False, True])
def test_file_cache_pressure_is_separate_from_available_ram(monkeypatch, tmp_path, invalid):
  # The sub-second timing and all charges are synthetic. No added procfs poll.
  reads = []
  def memory(fields):
    reads.append(fields)
    i = len(reads) - 1
    fields_kb = {'MemAvailable': (6800 - 260*i)*1024, 'AnonPages': 420*1024,
                 'MemFree': (6380 - 180*i)*1024, 'Active(file)': (110 - 20*i)*1024,
                 'Inactive(file)': (242 - 60*i)*1024, 'SReclaimable': 52*1024}
    if i and invalid:
      fields_kb['Active(file)'] = -1
    return {key+'_bytes': fields_kb[key]*1024 for key in fields if key in fields_kb}

  monkeypatch.setattr(history, 'boot_processes', dict)
  monkeypatch.setattr(history, 'service_counters', dict)
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  # A stable time during each read, including all optional counters.
  pair = []
  for t in (31.5, 32.):
    monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda t=t: t))
    pair.append(history.boot_point())
  path = tmp_path/'history'
  path.write_text(json.dumps(dict(read_only=True, schema_version=1, updated=manage.time.monotonic(),
                                  samples=[row(35., 6540.)], boot_pair=pair)))
  info = check.history_summary(manage.read_performance_history(path), .1)
  assert len(reads) == 2 and info['tail'] == info['above'] == 0
  start, end, high, low, metrics = info['boot_detail']
  assert (start, end, high, low) == (31.5, 32., 6800*1024, 6540*1024)
  assert metrics['시스템 MemFree'] == (6380*1024, 6200*1024)
  assert metrics['시스템 Inactive(file)'] == (242*1024, 182*1024)
  assert metrics['시스템 SReclaimable'] == (52*1024, 52*1024)
  assert metrics.get('시스템 Active(file)') == (None if invalid else (110*1024, 90*1024))
