"""In-car timing with synthetic, bounded Linux boot counters. No devices."""
import json
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import hud_memory as hm, manage, performance_history as history
from openpilot.tools.nexo_usb import fe_check as check


def fake_group(root, unified):
  if unified:
    (root/'cgroup.controllers').touch()
  group = root/('' if unified else 'memory')/'system.slice/carrot-jetlink-hud.service'
  group.mkdir(parents=True)
  (group/'cgroup.procs').write_text('11 12')
  for pid, cmd in ((11, b'python\0-m\0openpilot.tools.jetson.hud\0--renderer-child'), (12, b'/usr/bin/ffmpeg')):
    path = root/str(pid)
    path.mkdir()
    (path/'cmdline').write_bytes(cmd+b'\0PRIVATE')
    (path/'stat').write_bytes(str(pid).encode()+b' (name) X) S '+b'0 '*18+b'3112 1')
    (path/'status').write_text('RssAnon: 16384 kB\nRssFile: 1024 kB\nVmHWM: 32000 kB\nPRIVATE: 768 kB\n')
  return group


@pytest.mark.parametrize('unified', [False, True])
def test_in_car_interval_has_independent_process_changes(tmp_path, monkeypatch, capsys, unified):
  fake_group(tmp_path, unified)
  monkeypatch.setattr(history, 'boot_processes', lambda: hm.boot_processes(tmp_path, tmp_path))
  monkeypatch.setattr(history, 'service_counters', dict)
  rows = []
  for t, ram, anon in ((30.788, 6946.1, 16), (35.796, 6579.1, 166)):
    (tmp_path/'11/status').write_text(f'RssAnon: {anon*1024} kB\nRssFile: 1096 kB\n')
    monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda t=t: t+.002))
    perf = dict(sample_monotonic=t, memory=dict(memavailable_kb=round(ram*1024)))
    row = history.compact(dict(performance=perf), unix_now=1000)
    row.update(history._service_fields(perf))
    rows.append(row)
  rows[0]['private'] = 'PRIVATE'
  path = tmp_path/'history'
  path.write_text(json.dumps(dict(read_only=True, schema_version=1, updated=manage.time.monotonic(), samples=rows, boot_pair=rows)))
  reply = manage.read_performance_history(path)
  assert 'PRIVATE' not in str(reply)
  info = check.history_summary(reply, 1)
  assert info['tail'] == 0 and info['above'] == 1 and info['valid'] == 2
  check.print_history(info)
  text = capsys.readouterr().out
  assert '367.0 MiB' in text and '렌더러 RssAnon 16.0 → 166.0 (+150.0)' in text
  assert '인코더 RssAnon 16.0 → 16.0 (+0.0)' in text


@pytest.mark.parametrize('fault', ['pid', 'ticks', 'no_before', 'missing', 'negative', 'bool', 'large'])
def test_different_process_or_unavailable_is_never_zero(fault):
  a = dict(hud_renderer_pid=10, hud_renderer_ticks=100, hud_renderer_anon_kb=30000)
  b = {**a, 'hud_renderer_anon_kb': 60000}
  if fault == 'pid':
    b['hud_renderer_pid'] += 1
  elif fault == 'ticks':
    b['hud_renderer_ticks'] += 1
  elif fault == 'no_before':
    a.clear()
  else:
    b['hud_renderer_anon_kb'] = dict(missing=None, negative=-1, bool=False, large=1<<26)[fault]
  assert not check.service_pairs([a, b])


@pytest.mark.parametrize('before', [{}, {'hud_encoder_pid': 15, 'hud_encoder_ticks': 120, 'hud_encoder_anon_kb': 1024}])
def test_process_first_seen_at_end_is_not_a_delta(before, capsys):
  after = dict(hud_encoder_pid=15, hud_encoder_ticks=3200, hud_encoder_anon_kb=32768)
  check.print_entry(check.entry_observations([before, after], 1))
  text = capsys.readouterr().out
  assert '인코더 RssAnon 구간 끝 32.0 MiB' in text and '변화량 미확인' in text
  assert '→ 32.0' not in text


def test_missing_renderer_report_is_specific_and_bounded():
  peer = dict(jetson_boot_id='test', host_pid=10, hud_pipeline={'renderer_pid': 11},
              hud_diagnostics={'recovery': {'report_status': 'stale', 'secret': 'PRIVATE'}})
  sample = dict(state='connected', peer=peer)
  assert check.renderer(sample) is None
  assert check.renderer_issue(sample) == '실행 상태 미확인 · 복구 기록 stale'
  peer['hud_diagnostics']['recovery']['report_status'] = 'PRIVATE'
  assert check.renderer_issue(sample) == '실행 상태 미확인'


@pytest.mark.parametrize('case', ['normal', 'wall', 'wrong_generation', 'boundary', 'old', 'unknown_mode', 'outside'])
def test_single_trace_does_not_restore_rate(case, capsys):
  info = dict(crossing=(30.788, 35.796, 7112806, 6736998), window=(15., 98.))
  event = dict(kind='panel_content_changed', at_mono=35.334, clock_generation=1, mode='vehicle')
  events = [event]
  if case == 'wall':
    events += [dict(kind='wall_clock_step', at_mono=70., clock_generation=1, delta_s=500),
               dict(kind='input_mode', at_mono=70., clock_generation=1, mode='waiting_data')]
  elif case == 'wrong_generation':
    event['clock_generation'] = 0
  elif case == 'boundary':
    event['at_mono'] = 35.7959
  elif case == 'unknown_mode':
    event['mode'] = 'PRIVATE'
  elif case == 'outside':
    event['at_mono'] = 41.
  trace = dict(updated=80. if case == 'old' else 96., version=2, clock_generation=1,
               panel_gap_count=0, encoder_expired_count=0, events=events)
  check.print_boot_modes(info, trace, 4.)
  out = capsys.readouterr().out
  assert ('Jetson 35.3340초 · 패널 전송 · 차량' in out) == (case == 'normal')
  assert 'PRIVATE' not in out and '초당' not in out


@pytest.mark.parametrize('start,delay,valid', [(34., .02, True), (34., .026, False), (94., .002, False), (89.99, .012, False)])
def test_service_sampling_deadline(monkeypatch, start, delay, valid):
  calls = []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: start + delay))
  monkeypatch.setattr(history, 'service_counters', lambda: {'hud_anon_kb': 500})
  monkeypatch.setattr(history, 'boot_processes', lambda: calls.append(1) or {'hud_renderer_pid': 15})
  perf = dict(sample_monotonic=start, memory={'shmem_kb': 56})
  fields = history.compact(dict(performance=perf), unix_now=1000)
  fields.update(history._service_fields(perf))
  assert bool(calls) is valid
  assert ('hud_renderer_pid' in fields) is valid
  assert (fields['hud_anon_kb'], fields['shmem_kb']) == (500, 56)


@pytest.mark.parametrize('finished', [90., 90.001])
def test_boot_process_read_must_finish_in_first_90_seconds(monkeypatch, finished):
  now = [89.995]
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(history, 'service_counters', lambda: {'hud_anon_kb': 500})

  def roles():
    now[0] = finished
    return {'hud_renderer_pid': 15}

  monkeypatch.setattr(history, 'boot_processes', roles)
  fields = history._service_fields(dict(sample_monotonic=89.99))
  assert fields['hud_anon_kb'] == 500
  assert ('hud_renderer_pid' in fields) == (finished <= 90.)


@pytest.mark.parametrize('fault', ['ambiguous', 'bad_member', 'too_many', 'changed', 'huge', 'unit', 'duplicate'])
def test_boot_reads_are_bounded(tmp_path, monkeypatch, fault):
  group = fake_group(tmp_path, True)
  if fault == 'ambiguous':
    (tmp_path/'12/cmdline').write_bytes((tmp_path/'11/cmdline').read_bytes())
  elif fault in ('bad_member', 'too_many'):
    (group/'cgroup.procs').write_text('12 ../11' if fault == 'bad_member' else '11 '*13)
  elif fault == 'changed':
    ticks = iter((123, 456, 789, 789))
    monkeypatch.setattr(hm, 'start_ticks', lambda _: next(ticks))
  else:
    (tmp_path/'11/status').write_text({'huge': 'RssAnon: 78 kB\n'+'X'*16384, 'unit': 'RssAnon: 3 B\n',
                                     'duplicate': 'RssAnon: 4 kB\nRssAnon: 5 kB\n'}[fault])
  assert 'hud_renderer_anon_kb' not in hm.boot_processes(tmp_path, tmp_path)


@pytest.mark.parametrize('fault', ['none', 'reused', 'other', 'missing', 'bool', 'negative'])
def test_reject_contradictory_renderer_identity_for_pss(fault):
  a = dict(renderer_pid=11, renderer_pss_kb=16384, hud_renderer_pid=11, hud_renderer_ticks=3112)
  b = dict(a, renderer_pss_kb=65536)
  if fault == 'reused':
    b['hud_renderer_ticks'] += 1
  elif fault == 'other':
    a['hud_renderer_pid'] = b['hud_renderer_pid'] = 12
  elif fault == 'missing':
    del b['hud_renderer_ticks']
  elif fault == 'bool':
    a['hud_renderer_ticks'] = b['hud_renderer_ticks'] = True
  elif fault == 'negative':
    a['hud_renderer_ticks'] = b['hud_renderer_ticks'] = -1
  entry = check.entry_observations([a, b], 1)
  assert ('renderer_pss_kb' in entry) == (fault == 'none')


@pytest.mark.parametrize('case', ['recovered', 'overlap', 'missing', 'rolled', 'boundary', 'late', 'stale', 'generation', 'invalid'])
def test_passive_ram_drop_keeps_each_display_event_once(tmp_path, capsys, case):
  # Replay the FE history times and 300.7 MiB total with synthetic half-second
  # readings. The retained faster observations are independent of the streak.
  def row(t, mib):
    return dict(jetson_mono_s=t, memavailable_kb=round(mib*1024))

  rows = [row(31.765, 6880.86), row(36.765, 6583.04), row(41.769, 6580.16), row(46.769, 6570)]
  pair = [row(34., 6690), row(34.5, 6600)]
  peaks = dict(before=[row(33.5, 6840), pair[0]], after=[pair[1], row(35., 6590)])
  if case == 'recovered':
    rows[-1] = row(46.769, 6656)
  elif case == 'rolled':
    rows = [row(50.+5*i, 6580) for i in range(48)]
  elif case != 'overlap':
    rows[1].pop('memavailable_kb')
  if case == 'late':
    rows = rows[:2]
  if case == 'invalid':
    pair[0]['jetson_mono_s'] = 33.749
  path = tmp_path/'history'
  path.write_text(json.dumps(dict(read_only=True, schema_version=1, updated=manage.time.monotonic(),
                                  samples=rows, boot_pair=pair, boot_peaks=peaks)))
  info = check.history_summary(manage.read_performance_history(path), .1)
  assert info['tail'] == int(case == 'recovered')
  assert info['valid'] == sum('memavailable_kb' in r for r in rows)
  assert bool(info['crossing']) == (case == 'overlap')
  stamps = [33.75, 34.35, 34.75]
  if case == 'boundary':
    stamps = [33.5001, 34.0001, 34.9999]
  trace = dict(updated=rows[-1]['jetson_mono_s'] - (10. if case == 'stale' else 1.), version=2,
               clock_generation=1, panel_gap_count=0, encoder_expired_count=0,
               events=[dict(kind='panel_content_changed', clock_generation=int(case != 'generation'), at_mono=t, mode='vehicle')
                       for t in stamps])
  if case == 'late':
    trace['updated'] = 34.4
    trace['events'] = trace['events'][1:2]
  if case == 'overlap':
    trace['events'].append(dict(kind='input_mode', clock_generation=1, at_mono=35.25, mode='waiting_data'))
  check.print_boot_modes(info, trace, 4.)
  text = capsys.readouterr().out
  if case in ('boundary', 'late', 'stale', 'generation', 'invalid'):
    assert not text
  else:
    for t in stamps:
      assert text.count(f'Jetson {t:.4f}초 · 패널 전송 · 차량') == 1
    assert text.count('부팅 별도 관측') == 3
    assert ('35.2500초 · 입력 · 대기' in text) == (case == 'overlap')
    assert '원인 미확인' in text and '초당' not in text


@pytest.mark.parametrize('snapshot', [False, True])
@pytest.mark.parametrize('unified', [False, True])
def test_exec_during_observation_does_not_charge_encoder_to_renderer(tmp_path, monkeypatch, snapshot, unified):
  from openpilot.tools.jetson import fe_study
  group = fake_group(tmp_path, unified)
  (group/'cgroup.procs').write_text('11')
  (tmp_path/'11/smaps_rollup').write_text('Pss: 8192 kB\n')
  role = hm.hud_role

  def changed(path):
    before = role(path)
    # A forked HUD child can exec FFmpeg without changing PID or starttime.
    (path/'cmdline').write_bytes(b'/usr/bin/ffmpeg\0')
    return before

  if snapshot:
    monkeypatch.setattr(fe_study, 'hud_role', changed)
    assert not fe_study.hud_memory(lambda: True, tmp_path, tmp_path)
  else:
    monkeypatch.setattr(hm, 'hud_role', changed)
    assert not hm.boot_processes(tmp_path, tmp_path)


@pytest.mark.parametrize('unified', [False, True])
@pytest.mark.parametrize('snapshot', [False, True])
@pytest.mark.parametrize('change', ['exec', 'reused', 'helper', 'supervisor'])
def test_first_hud_process_changes_while_reading_second(tmp_path, monkeypatch, unified, snapshot, change):
  from openpilot.tools.jetson import fe_study
  fake_group(tmp_path, unified)
  for pid in ('11', '12'):
    (tmp_path/pid/'smaps_rollup').write_text('Pss: 4096 kB\n')
  if change in ('helper', 'supervisor'):
    cmd = b'helper' if change == 'helper' else b'python\0-m\0openpilot.tools.jetson.hud'
    (tmp_path/'11/cmdline').write_bytes(cmd)
  original = hm.hud_role

  def during_encoder(path):
    if path.name == '12':
      if change != 'reused':
        (tmp_path/'11/cmdline').write_bytes(b'/usr/bin/ffmpeg\0')
      else:
        stat = tmp_path/'11/stat'
        stat.write_bytes(stat.read_bytes().replace(b'3112', b'3212'))
    return original(path)

  monkeypatch.setattr(fe_study if snapshot else hm, 'hud_role', during_encoder)
  if snapshot:
    assert not fe_study.hud_memory(lambda: True, tmp_path, tmp_path)
  else:
    assert not hm.boot_processes(tmp_path, tmp_path)


@pytest.mark.parametrize('unified', [False, True])
@pytest.mark.parametrize('pid', ['11', '12'])
def test_unreadable_duplicate_is_not_a_unique_renderer(tmp_path, pid, unified):
  from openpilot.tools.jetson import fe_study
  fake_group(tmp_path, unified)
  (tmp_path/'12/cmdline').write_bytes((tmp_path/'11/cmdline').read_bytes())
  (tmp_path/pid/'smaps_rollup').write_text('Pss: 4096 kB\n')
  assert not fe_study.hud_memory(lambda: True, tmp_path, tmp_path)


@pytest.mark.parametrize('times,expected', [
  ((.003, .011, .021, .024), 'both'),
  ((.003, .011, .026, .026), 'service'),
  ((.012, .010, .013, .014), 'none'),
  ((.010, .011, .010, .013), 'service'),
  ((.010, .011, .012, .011), 'none'),
  ((.010, .011, .012, .251), 'none'),
  ((.010, .251, .016), 'none'),
])
def test_full_boot_service_order(monkeypatch, times, expected):
  clock = iter(35. + offset for offset in times)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic=clock.__next__))
  monkeypatch.setattr(history, 'service_counters', lambda: dict(hud_anon_kb=247600))
  monkeypatch.setattr(history, 'boot_processes', lambda: dict(hud_renderer_pid=19))
  perf = dict(sample_monotonic=35., memory=dict(memavailable_kb=6540*1024))
  row = history.compact(dict(performance=perf), unix_now=1000.)
  row.update(history._service_fields(perf))
  assert row['memavailable_kb'] == 6540*1024
  assert ('hud_anon_kb' in row) == (expected != 'none')
  assert ('hud_renderer_pid' in row) == (expected == 'both')
