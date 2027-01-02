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
  source = {'performance': {'sample_monotonic': 10., 'hud_trace_age_s': .1, 'cpu_busy_pct': {'cpu': 90},
                           'hud_pipeline': {'panel_gap_count': 2},
                           'server_scheduler_threads': [{'runqueue_wait_ms': 100}]}}
  a = compact(source, unix_now=1000)
  assert a['panel_gap_delta'] is None
  source['performance']['sample_monotonic'] += 5
  source['performance']['hud_pipeline']['panel_gap_count'] = 3
  b = compact(source, a, unix_now=1005)
  assert b['panel_gap_delta'] == 1
  assert correlate([a, b])['gap_with_high_cpu'] == 1
  assert correlate([a, b])['gap_with_scheduler_wait'] == 1
  assert correlate([a, b])['causation_proven'] is False
  assert MAX_SAMPLES <= 48


@pytest.mark.parametrize('fault', ['same', 'late', 'reversed', 'new_pid', 'lost_pid', 'old_trace', 'stale', 'missing', 'negative'])
def test_boot_ram_is_independent_of_unknown_panel_interval(fault):
  def point(stamp, ram, count, pid, age, last=None):
    return compact(dict(performance=dict(sample_monotonic=stamp, memory=dict(memavailable_kb=ram),
                        cpu_busy_pct=dict(cpu=90), hud_trace_age_s=age, hud_pipeline=dict(panel_gap_count=count),
                        hud_python_gc=dict(available=True, pid=pid, age_s=.1),
                        processes=[dict(service='nexo-hud-renderer', pid=pid)])), last, unix_now=1000)

  old = point(31.765, 7016000, -1 if fault == 'negative' else 2, 17, 2. if fault == 'old_trace' else .1)
  end = {'late': 39.266, 'reversed': 31.765}.get(fault, 36.765)
  new = point(end, 6709043, 3, {'new_pid': 18, 'lost_pid': None}.get(fault, 17),
              {'stale': 2., 'missing': None}.get(fault, .1), old)
  assert new['memavailable_kb'] == 6709043 and new['panel_gap_count'] == 3
  assert new['panel_gap_delta'] == (1 if fault == 'same' else None)
  assert correlate([old, new])['gap_with_high_cpu'] == int(fault == 'same')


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


def test_missing_fast_boot_sample_keeps_same_read_memory_history(monkeypatch, tmp_path):
  # FE timestamps and RAM, with synthetic CMA and NvMap counters.
  lines, rows = [], []
  def meminfo(path, limit):
    assert str(path) == '/proc/meminfo' and limit == 8192
    return lines.pop(0)
  read = manage._safe_text
  monkeypatch.setattr(manage, '_safe_text', meminfo)
  for i, (stamp, mib) in enumerate(((31.765, 6880.86), (36.765, 6583.04), (41.769, 6580.16))):
    lines.append(f'MemAvailable: {round(mib*1024)} kB\nCmaFree: {220000-i*1024} kB\nNvMapMemUsed: {i*2048} kB\nPrivate: 7 kB\n')
    memory = manage._meminfo()
    assert 'private_kb' not in memory
    rows.append(compact(dict(performance=dict(sample_monotonic=stamp, memory=memory)), unix_now=1000))
  assert not lines
  monkeypatch.setattr(manage, '_safe_text', read)
  path = tmp_path/'history'
  history.atomic_json(path, dict(schema_version=1, read_only=True, updated=manage.time.monotonic(), samples=rows, boot_pair=None))
  reply = manage.read_performance_history(path)
  info = fe_check.history_summary(reply, .1)
  assert info['boot_detail'] is None and round(info['combined'][1]/1024, 1) == 300.7
  assert info['tail'] == 0 and info['above'] == 1 and info['shortfall_mib'] == 76
  for i, obs in enumerate((info['entry'], info['subsequent']['fields'])):
    assert obs.get('services') == {'시스템 CmaFree': (220000-i*1024, 220000-(i+1)*1024),
                                   '시스템 NvMapMemUsed': (i*2048, (i+1)*2048)}


@pytest.mark.parametrize('value', ['7000000 MB', '7000000', '7000000 kB extra', '100 kB\nMemAvailable: 7000000 kB'])
def test_bad_meminfo_cannot_count_as_available_ram(monkeypatch, value):
  monkeypatch.setattr(manage, '_safe_text', lambda *_: f'MemAvailable: {value}\nAnonPages: 511 kB\n')
  assert manage._meminfo() == {'anonpages_kb': 511}


@pytest.mark.parametrize('invalid', [True, -1, 1.5, (16 << 20)+1, 'private'])
def test_invalid_system_counters_are_not_forwarded(tmp_path, invalid):
  fields = dict(cmafree_kb=invalid, nvmapmemused_kb=invalid)
  row = compact(dict(performance=dict(sample_monotonic=31.765, memory=fields)), unix_now=1000)
  assert fields.keys().isdisjoint(row)
  path = tmp_path/'history'
  row.update(fields)
  history.atomic_json(path, dict(schema_version=1, read_only=True, updated=manage.time.monotonic(), samples=[row], boot_pair=[row, row]))
  result = manage.read_performance_history(path)['history']
  assert fields.keys().isdisjoint(result['samples'][0])
  assert fields.keys().isdisjoint(result['boot_pair'][0])


def test_bad_fast_boot_reading_does_not_replace_real_crossing(tmp_path, monkeypatch):
  # A malformed unit must break adjacency. A later clean pair can still be retained.
  path = tmp_path/'meminfo'
  read = nexo_n16_diagnostics.meminfo_bytes
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', lambda fields: read(path, fields))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: stamp))
  monkeypatch.setattr(history, 'boot_processes', dict)
  monkeypatch.setattr(history, 'service_counters', dict)
  pair = last = None
  window = []
  for stamp, ram, unit in ((30., 6900., 'kB'), (30.5, 6550., 'MB'), (31., 6550., 'kB'), (31.5, 6880.86, 'kB'), (32., 6583.04, 'kB')):
    path.write_text(f'MemAvailable: {round(ram*1024)} {unit}\nAnonPages: 449092 kB\n')
    pair, last = history._observe_boot(pair, last, window)
    if last is not None:
      assert last['jetson_mono_s'] == stamp
  assert [p['jetson_mono_s'] for p in pair] == [31.5, 32.]
  assert window[1] is None and not history.boot_peaks(window, pair)


@pytest.mark.parametrize('collection,write_delay,passive_delay,case,found', [
  (.70, .06, 0., 'normal', True), (.75, .01, 0., 'normal', True),
  (.751, .01, 0., 'normal', False), (.70, .06, .026, 'normal', False),
  (.70, .06, 0., 'recovered', False), (.70, .06, 0., 'failed_write', True),
])
def test_boot_crossing_precedes_history_publication(monkeypatch, collection, write_delay, passive_delay, case, found):
  # Full collection ends within 750 ms, but a slow history write can
  # otherwise destroy the last opportunity for an adjacent passive pair.
  now = [29.765]
  reports, reads = [], []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(reports) >= 2, wait=lambda s: now.__setitem__(0, now[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000.))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)
  monkeypatch.setattr(history, 'service_counters', dict)
  monkeypatch.setattr(history, 'boot_processes', dict)

  def memory(fields):
    reads.append(now[0])
    if len(reads) == 2:
      now[0] += passive_delay
    return dict(MemAvailable_bytes=(6881 if len(reads) == 1 or case == 'recovered' else 6583) << 20, AnonPages_bytes=400 << 20)

  def full(*args, **kwargs):
    now[0] += collection
    return dict(performance=dict(sample_monotonic=round(now[0], 3), memory=dict(memavailable_kb=6580*1024)))

  def publish(_, value):
    now[0] += write_delay
    if not reports and case == 'failed_write':
      reports.append(None)
      raise OSError
    reports.append(value)

  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  monkeypatch.setattr(manage, 'performance_sample', full)
  monkeypatch.setattr(history, 'atomic_json', publish)
  monitor.run()
  if case != 'failed_write':
    assert reports[1]['boot_pair'] == reports[0]['boot_pair']
  assert bool(reports[1]['boot_pair']) == found
  assert len(reports[1]['samples']) == 2
  assert reads[2] >= reads[1] + .5
  if found:
    before, after = reports[1]['boot_pair']
    assert before['jetson_mono_s'] == 31.765 and after['jetson_mono_s'] == pytest.approx(31.765+collection)
    assert after['memavailable_kb'] == 6583*1024
    assert reports[1]['samples'][0]['memavailable_kb'] == 6580*1024


@pytest.mark.parametrize('delay,age,found,shared', [
  (.74, 0., True, True), (.75, 0., True, True), (.751, 0., False, False),
  (.5, 0., True, True), (.74, -.003, True, False), (.74, .03, True, False), (.74, .26, True, False),
])
def test_first_crossing_before_optional_hud_reads(monkeypatch, delay, age, found, shared):
  # Reading four cgroups for the general report costs 16 ms. If a crossing
  # is imminent the passive poll must read its own RAM before paying this cost.
  clock, reads, reports = [29.765], [], []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: bool(reports), wait=lambda s: clock.__setitem__(0, clock[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1000.))
  monkeypatch.setattr(history, 'atomic_json', lambda _, data: reports.append(data))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)

  def full(*args, **kwargs):
    clock[0] = 31.765 + delay
    return dict(performance=dict(sample_monotonic=round(clock[0]-age, 3),
                                 memory=dict(memavailable_kb=6580*1024, anonpages_kb=120*1024)))

  def charges():
    reads.append(clock[0])
    clock[0] += .016
    return dict(hud_anon_kb=len(reads)*1024)

  def memory(fields):
    return dict(MemAvailable_bytes=(6881 if not reads else 6583) << 20, AnonPages_bytes=400 << 20)

  monkeypatch.setattr(manage, 'performance_sample', full)
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  monkeypatch.setattr(history, 'service_counters', charges)
  monkeypatch.setattr(history, 'boot_processes', lambda: dict(hud_renderer_pid=120+len(reads)))
  monitor.run()
  pair, sample = reports[0]['boot_pair'], reports[0]['samples'][0]
  assert sample['memavailable_kb'] == 6580*1024 and sample['anonpages_kb'] == 120*1024
  assert bool(pair) == found
  if found:
    assert pair[1]['memavailable_kb'] == 6583*1024 and pair[1]['anonpages_kb'] == 400*1024
    assert pair[1]['hud_anon_kb'] == 2048 and pair[1]['hud_renderer_pid'] == 122
  if shared:
    assert len(reads) == 2
    assert sample['hud_anon_kb'] == 2048 and sample['hud_renderer_pid'] == 122
  if age:
    assert 'hud_renderer_pid' not in sample
    assert ('hud_anon_kb' in sample) == (0 <= age <= .25)


@pytest.mark.parametrize('delay,write,case,found', [
  (.25, .51, 'during_write', True), (.499, .26, 'during_write', True),
  (.25, .751, 'during_write', False), (.499, .26, 'missing', False),
  (.25, .06, 'before_write', True), (.499, .26, 'before_write', True),
  (.68, .06, 'during_write', True), (.75, .06, 'during_write', True),
  (.74, .06, 'before_write', True), (.75, .06, 'before_write', True),
  (.751, .06, 'before_write', False), (.74, .751, 'during_write', False),
  (.751, .06, 'during_write', True), (1.2, .06, 'during_write', True),
  (1.2, .06, 'before_write', False), (1.2, .751, 'during_write', False),
  (1.2, .06, 'missing', False), (1.2, .06, 'initial_missing', True),
  (.25, .06, 'initial_missing', True), (.499, .06, 'initial_missing', True),
  (.25, .751, 'initial_missing', False),
  (.74, .06, 'missing', False), (.74, .06, 'stable', False), (.74, .06, 'recovered', False),
])
def test_boot_drop_after_high_full_sample(monkeypatch, delay, write, case, found):
  # The last full reading is still above reserve. The observed 300.7 MiB
  # drop is injected around publication on an otherwise synthetic clock.
  clock, reads, groups, reports = [29.765], [], [], []
  start = 31.765
  transition = start + delay + (.001 if case != 'before_write' else 0)
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(reports) >= 2, wait=lambda s: clock.__setitem__(0, clock[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1000.))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)

  def full(*args, **kwargs):
    clock[0] = start + 5*len(reports) + delay
    # MemAvailable sampled before the rest of the full report is ready.
    high = case != 'recovered' if not reports else case in ('stable', 'recovered')
    return dict(performance=dict(sample_monotonic=round(clock[0]-.001, 3),
                                 memory=dict(memavailable_kb=(6881 if high else 6580)*1024)))

  def passive(fields):
    reads.append(clock[0])
    if (case == 'missing' and len(reads) == 2) or (case == 'initial_missing' and len(reads) == 1):
      return {}
    mib = 6880.86 if clock[0] < transition or case in ('stable', 'recovered') else 6580.16
    return dict(MemAvailable_bytes=round(mib*1024)*1024, AnonPages_bytes=400 << 20)

  def charges():
    groups.append(clock[0])
    clock[0] += .016
    return dict(hud_anon_kb=(22 if groups[-1] < transition or case in ('stable', 'recovered') else 189)*1024)

  def publish(_, data):
    reports.append(data)
    clock[0] += write

  monkeypatch.setattr(manage, 'performance_sample', full)
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', passive)
  monkeypatch.setattr(history, 'service_counters', charges)
  monkeypatch.setattr(history, 'boot_processes', dict)
  monkeypatch.setattr(history, 'atomic_json', publish)
  monitor.run()
  pair = reports[-1]['boot_pair']
  assert bool(pair) == found
  first = reports[-1]['samples'][0]
  assert len(reports[-1]['samples']) == 2 and first['memavailable_kb'] == (6580 if case == 'recovered' else 6881)*1024
  # A missing or contradictory passive sample must not contribute
  # later charges to a full report, even within 25 ms.
  if case in ('recovered', 'missing') or (case == 'before_write' and found):
    assert 'hud_anon_kb' not in first
  elif case in ('stable', 'during_write'):
    assert first['hud_anon_kb'] == 22*1024
  if found:
    a, b = pair
    assert 0 < b['jetson_mono_s'] - a['jetson_mono_s'] <= .75
    assert round((a['memavailable_kb'] - b['memavailable_kb'])/1024, 1) == 300.7
    assert [a['hud_anon_kb'], b['hud_anon_kb']] == [22*1024, 189*1024]
    if delay > .75 or case == 'initial_missing':
      # Only the two fresh passive samples can bracket this drop.
      assert [a['jetson_mono_s'], b['jetson_mono_s']] == pytest.approx(reads[1:3])
    expected = reads[1:3] if case == 'initial_missing' else reads[:3]
    assert groups[:len(expected)] == expected
    assert reads[2] >= reads[1] + .5


@pytest.mark.parametrize('delay,write,missing,found', [
  (.25, .51, None, True), (.499, .26, None, True), (.25, .75, None, True), (.25, .751, None, False),
  (.25, .51, 'first', True), (.25, .51, 'refresh', False), (.25, .51, 'next', False),
])
def test_partial_full_poll_keeps_independent_boot_observations(monkeypatch, delay, write, missing, found):
  # A missing MemAvailable in the full poll must not hide a drop during
  # publication, or count the independent passive observations toward admission.
  now, reads, reports = [30.], [], []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(reports) >= 2, wait=lambda s: now.__setitem__(0, now[0]+s))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000.))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda _: None)
  monkeypatch.setattr(history, 'service_counters', lambda: dict(hud_anon_kb=10 if not reports else 20))
  monkeypatch.setattr(history, 'boot_processes', dict)

  def full(*args, **kwargs):
    now[0] += delay
    memory = dict(memavailable_kb=6540*1024) if reports else dict(anonpages_kb=123)
    return dict(performance=dict(sample_monotonic=now[0], memory=memory))

  def passive(fields):
    reads.append(now[0])
    if len(reads) == {'first': 1, 'refresh': 2, 'next': 3}.get(missing):
      return {}
    return dict(MemAvailable_bytes=(6656 if not reports else 6541) << 20, AnonPages_bytes=400 << 20)

  def publish(_, data):
    reports.append(data)
    now[0] += write

  monkeypatch.setattr(manage, 'performance_sample', full)
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', passive)
  monkeypatch.setattr(history, 'atomic_json', publish)
  monitor.run()
  first, last = reports[-1]['samples']
  assert first['memavailable_kb'] is None and first['anonpages_kb'] == 123
  assert last['memavailable_kb'] == 6540*1024
  info = fe_check.history_summary(dict(ok=True, history=dict(reports[-1], fresh=True, available=True, age_s=.1)), .1)
  assert info['valid'] == 1 and info['above'] == info['tail'] == info['longest'] == 0 and info['crossing'] is None
  assert bool(info['boot_detail']) == found
  if found:
    start, end, high, low, charges = info['boot_detail']
    assert (start, end) == (32 + delay, 32 + delay + max(.5, write))
    assert (high, low) == (6656*1024, 6541*1024) and charges['HUD 전체 anon'] == (10, 20)
    assert 'hud_anon_kb' not in first


@pytest.mark.parametrize('clock, valid, expected', [
  ((35., 35.010, 35.012, 35.024), True, 3),
  ((35., 35.010, 35.010, 35.010), True, 3),
  ((35., 35.010, 35.009, 35.012), False, 2),
  ((35., 35.010, 35.012, 35.011), False, 3),
  ((35., 35.010, 35.012, 35.026), False, 3),
  ((90.001,) * 4, False, 0),
])
def test_boot_charge_reads_must_stay_ordered(monkeypatch, clock, valid, expected):
  reads, charges = [], {}
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=iter(clock).__next__))

  def memory(**kwargs):
    reads.append('ram')
    return dict(MemAvailable_bytes=6536 << 20, AnonPages_bytes=442 << 20)

  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', memory)
  monkeypatch.setattr(history, 'service_counters', lambda: reads.append('service') or dict(hud_anon_kb=247600))
  monkeypatch.setattr(history, 'boot_processes', lambda: reads.append('pid') or dict(hud_renderer_pid=19))
  previous = dict(jetson_mono_s=clock[0] - .5, memavailable_kb=6800 << 10)
  pair, point = history._observe_boot(None, previous, None, charges=charges)
  assert bool(pair) == bool(point) == valid
  assert reads == ['ram', 'service', 'pid'][:expected]
  assert charges == (dict(hud_anon_kb=247600, hud_renderer_pid=19) if valid else {})


@pytest.mark.parametrize('fault', ['same', 'changed', 'missing', 'partial', 'other', 'invalid', 'legacy'])
def test_boot_charges_cannot_bridge_a_renderer_restart(monkeypatch, fault):
  clock, reports = [29.765], []
  monitor = history.PerformanceHistoryMonitor()
  monitor.stop = SimpleNamespace(is_set=lambda: len(reports) >= 2, wait=lambda t: clock.__setitem__(0, clock[0]+t))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 100.))
  monkeypatch.setattr(history, 'atomic_json', lambda path, data: reports.append(data))
  monkeypatch.setattr(manage, 'services', dict)
  monkeypatch.setattr(manage, 'root_for', lambda units: None)
  monkeypatch.setattr(history, 'service_counters', dict)

  def charges():
    if fault == 'legacy' or (reports and fault == 'missing'):
      return {}
    info = {'hud_renderer_pid': 17, 'hud_renderer_ticks': 314}
    if reports:
      if fault == 'partial':
        del info['hud_renderer_ticks']
      elif fault == 'changed':
        info['hud_renderer_ticks'] += 1
      elif fault == 'other':
        info['hud_renderer_pid'] = 18
      elif fault == 'invalid':
        info['hud_renderer_ticks'] = True
    return info

  def sample(units, root, interval):
    clock[0] += interval
    return {'performance': {'sample_monotonic': clock[0], 'cpu_busy_pct': {'cpu': 90},
                            'hud_trace_age_s': .1, 'hud_pipeline': {'panel_gap_count': 2+len(reports)},
                            'hud_python_gc': {'available': True, 'pid': 17, 'age_s': .1},
                            'processes': [{'service': 'nexo-hud-renderer', 'pid': 17}],
                            'memory': {'memavailable_kb': (6500 if reports else 6800)*1024}}}

  monkeypatch.setattr(manage, 'performance_sample', sample)
  monkeypatch.setattr(history, 'boot_processes', charges)
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', lambda **kw: {
    'MemAvailable_bytes': (6500 if reports else 6800) << 20, 'AnonPages_bytes': 400 << 20})
  monitor.run()
  first, second = reports[-1]['samples']
  assert [first['memavailable_kb'], second['memavailable_kb']] == [6800*1024, 6500*1024]
  assert first['renderer_pid'] == second['renderer_pid'] == 17
  assert (first['panel_gap_count'], second['panel_gap_count']) == (2, 3)
  valid = fault in ('same', 'legacy')
  assert second['panel_gap_delta'] == (1 if valid else None)
  assert reports[-1]['correlation']['gap_with_high_cpu'] == int(valid)
