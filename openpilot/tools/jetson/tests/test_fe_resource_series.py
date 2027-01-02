"""Five existing parked memory reads, no runtime or device operations."""
import json
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import comma_research_audit, fe_study as study, nexo_n16_candidate_supervisor as supervisor
from openpilot.tools.jetson import manage, nexo_n16_partition_cpu_parity as parity
from openpilot.tools.nexo_usb import fe_bench as cli


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
  return parked_snapshot(tmp_path, monkeypatch)


def parked_snapshot(tmp_path, monkeypatch):
  monkeypatch.setattr(parity, 'ORT_CACHE', tmp_path/'nexo-n16-cpu-ort')
  monkeypatch.setattr(parity, 'ORT_VALIDATION_CACHE', tmp_path/'nexo-ort-validation-deps')
  monkeypatch.setattr(study, 'verify_ort', lambda *_: True)
  monkeypatch.setattr(study, 'service_memory', lambda: {'carrot-jetlink-hud': {'anon': 240640}})
  monkeypatch.setattr(study, 'hud_memory', lambda *_: {'renderer': {'Pss': 204800, 'Pss_File': 1024, 'Pss_Shmem': 0}})
  monkeypatch.setattr(comma_research_audit, 'pss_snapshot', lambda *_: {})
  monkeypatch.setattr(study.select, 'select', lambda *_: ([], [], []))
  rows = [dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=(6546+i) << 20, AnonPages_bytes=value << 10,
               Shmem_bytes=(40000-i) << 10, Dirty_bytes=0, Mlocked_bytes=True)
          for i, value in enumerate((440000, 439000, 445000, 441000, 440100))]
  rows[2].pop('Dirty_bytes')
  monkeypatch.setattr(supervisor, 'memory_attribution', lambda: rows.pop(0))
  report = dict(reverse_code='SSH_VERIFIED', ort_validation=dict(state='missing', matched=0), required_mib=6656,
                model_verified=True, display_only=True, reverse_offroad=False, build_started=False, driving_approved=False,
                production_cache_published=False, synthetic_passed=False)
  study.parked_resources(supervisor, lambda: True, tmp_path, report)
  assert not rows
  return report


def test_ranges_count_intermediate_extremes_without_changing_available(snapshot, capsys):
  cli.show_resources(snapshot)
  out = capsys.readouterr().out
  assert 'AnonPages 439000 ~ 445000 (+100)' in out and 'Shmem 39996 ~ 40000 (-4)' in out
  assert 'Dirty 미확인' in out and 'Mlocked 미확인' in out
  assert '106.0 MiB' in out and 'Pss_File' in out and 'Pss_Shmem' in out and 'HUD 인코더 메모리(MiB) 미확인' in out


def test_in_car_deficit_is_not_the_best_reading_or_a_build_approval(snapshot, capsys):
  # Reconstruct the five rounded values in the 8ec560ee car inspection.
  snapshots = [round(mib * 1024) for mib in (6526.9, 6525.6, 6525.9, 6526.4, 6527.6)]
  snapshot['available_kib'] = snapshots
  for row, kb in zip(snapshot['memory_series_kib'], snapshots, strict=True):
    row['MemAvailable'] = kb
  cli.show_resources(snapshot)
  text = capsys.readouterr().out
  assert '128.4 MiB' in text and '130.4MiB' in text and '최소 131MiB' in text and '미달 5 / 5' in text
  assert not snapshot['build_started'] and not snapshot['reverse_offroad'] and not snapshot['synthetic_passed']


@pytest.mark.parametrize('fault', ['legacy', 'short', 'total', 'available', 'type', 'bounds'])
def test_unverified_samples_never_become_trends(snapshot, capsys, fault):
  series = snapshot['memory_series_kib']
  if fault == 'legacy':
    del snapshot['memory_series_kib']
  elif fault == 'short':
    series.pop()
  else:
    series[1].update({'total': {'MemTotal': 8191 << 10}, 'available': {'MemAvailable': 1},
                      'type': {'AnonPages': False}, 'bounds': {'AnonPages': 9 << 20}}[fault])
  cli.show_resources(snapshot)
  out = capsys.readouterr().out
  assert 'AnonPages 미확인' in out and '106.0 MiB' in out
  if fault in ('type', 'bounds'):
    assert 'Shmem 39996 ~ 40000 (-4)' in out


def test_existing_rollup_includes_file_and_shared_pss(tmp_path):
  base, proc = tmp_path/'groups', tmp_path/'proc'
  service = base/'system.slice/carrot-jetlink-hud.service'
  service.mkdir(parents=True)
  (base/'cgroup.controllers').touch()
  (service/'cgroup.procs').write_text('7\n')
  (proc/'7').mkdir(parents=True)
  (proc/'7/cmdline').write_bytes(b'python\0-m\0openpilot.tools.jetson.hud\0--renderer-child')
  (proc/'7/smaps_rollup').write_text('Pss: 200 kB\nPss_File: 70 kB\nPss_Shmem: 0 kB\nother: 5 kB\n')
  assert study.hud_memory(lambda: True, base, proc) == {'renderer': {'Pss': 200, 'Pss_File': 70, 'Pss_Shmem': 0}}


@pytest.mark.parametrize('case', ['rolled', 'both', 'legacy', 'one', 'future', 'later', 'stale', 'missing', 'gap', 'invalid', 'reset', 'bad_row'])
def test_parked_boot_pair_is_not_a_rolling_sample(tmp_path, monkeypatch, case):
  # The half-second pair is synthetic. A full 48-row window can outlive both endpoints.
  def sample(t, mib):
    return dict(jetson_mono_s=t, memavailable_kb=round(mib * 1024))

  pair = [sample(36.654, 6912.9), sample(37.151, 6573.2)]
  rows = [sample(t, 6550) for t in range(100, 340, 5)]
  if case in ('both', 'legacy', 'bad_row'):
    rows = [sample(30, 6900), sample(35, 6550), rows[-1]]
  if case == 'bad_row':
    rows.insert(1, None)
  if case in ('bad_row', 'legacy'):
    pair = None
  if case == 'one':
    rows = rows[-1:]
  if case == 'future':
    rows = [sample(37., 6550)]
  if case == 'later':
    pair = [sample(89.75, 6800), sample(90.25, 6600)]
  if case == 'stale':
    rows[-1]['jetson_mono_s'] = 316.
  if case == 'missing':
    pair.pop()
  if case == 'gap':
    pair[0]['jetson_mono_s'] = 36.4
  if case == 'invalid':
    pair[1]['memavailable_kb'] = True
  if case == 'reset':
    rows[1]['jetson_mono_s'] = 0.
  now = rows[-1]['jetson_mono_s'] + 1 if case != 'stale' else 336.
  path = tmp_path/'history'
  path.write_text(json.dumps(dict(schema_version=1, read_only=True, updated=now, samples=rows, boot_pair=pair)))
  clock = SimpleNamespace(monotonic=lambda: now)
  monkeypatch.setattr(manage, 'time', clock)
  monkeypatch.setattr(study, 'time', clock)
  reply = manage.read_performance_history(path)
  monkeypatch.setattr(manage, 'read_performance_history', lambda: reply)
  report = parked_snapshot(tmp_path, monkeypatch)
  assert report.get('boot_crossing') == ([30, 35, 6900*1024, 6550*1024] if case in ('both', 'legacy') else None)
  expected = [36.654, 37.151, 7078810, 6730957] if case in ('rolled', 'both', 'one') else None
  assert report.get('boot_pair_crossing') == expected
  assert report['available_kib'] == [(6546+i)*1024 for i in range(5)] and report['build_started'] is False


@pytest.mark.parametrize('interval', [5., 7.5, 7.501, 9.998, 10., 10.004])
def test_parked_boot_summary_rejects_missed_general_sample(interval, capsys):
  # A missing middle observation must not be turned into a single drop.
  from openpilot.tools.nexo_usb import fe_check
  a, b = 31.765, 31.765 + interval
  rows = [dict(jetson_mono_s=t, memavailable_kb=ram*1024) for t, ram in ((a, 6853), (b, 6552))]
  reply = dict(ok=True, history=dict(samples=rows, fresh=True, read_only=True, available=True, age_s=.1))
  valid = bool(fe_check.history_summary(reply, .1)['crossing'])
  assert valid == (interval <= 7.5)
  crossing = study.boot_crossing(rows, b+1)
  # Also exercise the terminal's validation of older worker reports.
  cli.show_boot_interval(dict(boot_crossing=[a, b, 6853*1024, 6552*1024], hud_start_s={'renderer': [33., 33.01]}))
  out = capsys.readouterr().out
  assert (bool(crossing), '일반 이력' in out, '구간 안' in out) == (valid,)*3
