"""FE start reserve evidence. No live device, service, USB or GPU calls."""
import hashlib
import json
import time

import pytest

from openpilot.tools.jetson import hud, manage, performance_history as history, prepare_engine
from openpilot.tools.nexo_usb import fe_check as check


def sample(i):
  # Reconstruct the reported crossing only. Loads and per-process rows are synthetic.
  return dict(jetson_mono_s=13.203 + 5*i if i < 5 else 38.199 + 5*(i-5),
              memavailable_kb=round((6877.7 if i < 5 else 6572.8 - 4.6*(i-5)/12)*1024),
              cpu_busy_pct=10+i, gpu_load_pct=0, max_runqueue_wait_ms=.2, hud_trace_age_s=.4 if i >= 5 else None)


def reply(rows):
  return dict(ok=True, history=dict(available=True, read_only=True, fresh=True, age_s=.5, samples=rows))


@pytest.mark.parametrize('case', ['ok', 'gap', 'invalid', 'stale', 'rising', 'recovered'])
def test_drop_after_an_unobserved_hud_start_is_separate(case, capsys):
  # Initial pair from the vehicle log. Remaining points and mode are synthetic.
  rows = [dict(jetson_mono_s=t, memavailable_kb=round(ram*1024)) for t, ram in
          [(31.093, 6958.6), (36.096, 6630.7), (41.096, 6575), (46.096, 6565.5)]]
  rows[2]['hud_trace_age_s'] = .1
  if case == 'gap':
    rows[2]['jetson_mono_s'] += 6
    rows[3]['jetson_mono_s'] += 6
  elif case == 'invalid':
    rows[2]['memavailable_kb'] = True
  elif case == 'stale':
    rows[2]['hud_trace_age_s'] = 2
  elif case == 'rising':
    rows[2]['memavailable_kb'], rows[3]['memavailable_kb'] = 6631*1024, 6632*1024
  elif case == 'recovered':
    rows[3]['memavailable_kb'] = 6656*1024
  info = check.history_summary(reply(rows), .5)
  check.print_history(info)
  trace = dict(updated=49., version=2, clock_generation=1, panel_gap_count=0, encoder_expired_count=0,
               events=[dict(kind='input_mode', mode='vehicle', at_mono=38., clock_generation=1)])
  check.print_boot_modes(info, trace, 4.)
  out = capsys.readouterr().out
  assert ('최대 감소 55.7 MiB' in out) == (case in ('ok', 'stale'))
  assert ('RAM 추가 감소 구간' in out) == (case in ('ok', 'stale'))
  assert ('최대 부족량 91 MiB' in out) == (case in ('ok', 'gap', 'stale'))
  assert ('처음 보인 표본 41.096초' in out) == (case in ('ok', 'rising'))
  if case == 'ok':
    assert '감소 327.9 MiB' in out and '가용량 변화 -65.2 MiB' in out and '원인 미확인' in out


def test_existing_history_preview(capsys):
  rows = [sample(i) for i in range(18)]
  info = check.history_summary(reply(rows), 1.)
  assert (info['above'], info['tail'], info['shortfall_mib']) == (5, 0, 88)
  assert info['deficit'] == (13, 60., -4.6)
  assert info['entry']['cpu_busy_pct'] == (14, 15)
  assert info['entry']['hud_trace_age_s'] == (None, .4)
  check.print_history(info)
  text = capsys.readouterr().out
  assert '33.203~38.199' in text and '감소 304.9 MiB' in text and '미확인 → 0.4' in text
  assert '메모리 전후 기록이 부족' in text and 'GPU % 0 → 0' in text
  assert '렌더러 PSS' not in text


@pytest.mark.parametrize('fault', ['ok', 'stale', 'invalid', 'pid', 'duplicate', 'missing', 'bool', 'change', 'over', 'gap'])
def test_history_uses_only_bounded_adjacent_renderer_rows(tmp_path, capsys, fault):
  records = []
  for i in range(history.MAX_SAMPLES):
    row = sample(i)
    gc = dict(available=True, age_s=.5, pid=55)
    process = dict(pid=55, service='nexo-hud-renderer', pss_kb=1024*i, private_dirty_kb=512*i,
                   anonymous_kb=1024*i, ignored='SECRET')
    processes = [process]
    if i == 5:
      if fault == 'stale':
        gc['age_s'] = 15.
      elif fault == 'invalid':
        gc['available'] = 1
      elif fault == 'pid':
        gc['pid'] = 56
      elif fault == 'change':
        gc['pid'] = process['pid'] = 57
      elif fault == 'duplicate':
        processes.append(process.copy())
      elif fault == 'missing':
        del process['pss_kb']
      elif fault == 'bool':
        process['pss_kb'] = True
      elif fault == 'over':
        process['pss_kb'] = (16 << 20) + 1
    t = row['jetson_mono_s'] + 6 * (i >= 5 and fault == 'gap')
    value = dict(sample_monotonic=t, processes=processes, hud_python_gc=gc, memory=row, hud_trace_age_s=.5)
    records.append(history.compact(dict(performance=value)))
  path = tmp_path/'h.json'
  path.write_text(json.dumps(dict(updated=time.monotonic(), schema_version=1, read_only=True, samples=records)))
  assert path.stat().st_size < 65536 and 'SECRET' not in path.read_text()
  result = manage.read_performance_history(path)
  info = check.history_summary(result, 1.)
  check.print_history(info)
  text = capsys.readouterr().out
  assert ('렌더러 PSS 4.0 → 5.0 MiB (+1.0)' in text) == (fault == 'ok')
  if fault == 'gap':
    assert info['entry'] is None and 'RAM 미달 전후' not in text


def test_untrusted_readings_are_not_printed(capsys):
  rows = [sample(4), sample(5)]
  rows[0].update(cpu_busy_pct=True, gpu_load_pct=float('nan'), hud_trace_age_s=-1, max_runqueue_wait_ms='SECRET')
  rows[1].update(cpu_busy_pct=101, gpu_load_pct=102, hud_trace_age_s=2, max_runqueue_wait_ms=-1)
  info = check.history_summary(reply(rows), 0.)
  assert all(pair == (None, None) for pair in info['entry'].values())
  check.print_history(info)
  assert 'SECRET' not in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['ok', 'unavailable', 'exception', 'fallback'])
def test_one_startup_measurement_per_asset(monkeypatch, capsys, fault):
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  calls = []
  def point():
    calls.append(1)
    return None if fault == 'unavailable' else (len(calls), len(calls)*1024, 5*1024, 7000*1024)
  monkeypatch.setattr(hud, '_startup_memory', point)
  font = object()
  def load(renderer):
    if fault == 'exception':
      raise RuntimeError('font load')
    return None if fault == 'fallback' else font
  wrapped = hud.trim_after_assets(hud.observe_font(load))
  if fault == 'exception':
    with pytest.raises(RuntimeError, match='font load'):
      wrapped(object())
    assert not hud.RENDER_TIMING
    return
  for _ in range(2):
    assert wrapped(object()) is (None if fault == 'fallback' else font)
  assert len(calls) == 4
  panel = json.loads(json.dumps(hud.RENDER_TIMING))
  assert manage._startup_pair(panel.get('start_font'), 5) == (fault == 'ok')
  check.memory_detail(dict(ok=True, performance=dict(read_only=True, sample_monotonic=5, processes=[], hud_pipeline=panel)))
  text = capsys.readouterr().out
  assert ('한글 글꼴 로드 전후' in text) == (fault == 'ok')
  assert ('렌더러 초기화 전후' in text) == (fault != 'unavailable')


@pytest.mark.parametrize('bad', [None, [], [12, 1, 2, 3], [5, True, 2, 3], [5, 3, 2, 3], [5, 1, 1, 3], [0, 1, 3, 3]])
def test_invalid_startup_pair(bad, capsys):
  pair = [[1, 1, 2, 3], bad]
  assert not manage._startup_pair(pair, 10)
  check.startup_detail(pair, 10, 'test')
  assert not capsys.readouterr().out


@pytest.mark.parametrize('size', [0, 1, 131071, 131072, 131073, 2097161])
def test_model_and_plan_digest_handles_partial_tail(tmp_path, size):
  source = tmp_path/'model'
  data = (bytes(range(256)) * (1 + size//256))[:size]
  source.write_bytes(data)
  assert prepare_engine.digest(str(source)) == hashlib.sha256(data).hexdigest()
  source.unlink()
  with pytest.raises(FileNotFoundError):
    prepare_engine.digest(source)


@pytest.mark.parametrize('interval', [5.002, 7.5, 7.501, 9.998, 10., 10.002])
def test_legacy_sampler_silence_breaks_memory_and_hud_continuity(interval, capsys):
  # A legacy sampler could drop a failed 5 s read without emitting an empty row.
  rows = [dict(jetson_mono_s=t, memavailable_kb=ram*1024, hud_trace_age_s=.1,
               panel_gap_count=count, encoder_expired_count=count)
          for t, ram, count in ((30., 6900, 1), (30.+interval, 6620, 3), (35.+interval, 6550, 3))]
  info = check.history_summary(reply(rows), .1)
  continuous = interval <= 7.5
  assert info['valid'] == 3 and info['shortfall_mib'] == 106
  assert bool(info['crossing']) == bool(info['combined']) == continuous
  assert bool(info['gaps']) == bool(info['expired']) == bool(info['changes']) == continuous
  assert info['deficit'] == (2, 5., -70.)
  check.print_history(info)
  assert ('이력 표본 간격' in capsys.readouterr().out) != continuous
  rows[1]['memavailable_kb'] = 6656*1024
  info = check.history_summary(reply(rows[:2]), .1)
  assert info['tail'] == info['longest'] == (2 if continuous else 1)
  rows[0]['memavailable_kb'] = 6600*1024
  rows[1]['memavailable_kb'] = 6500*1024
  assert bool(check.history_summary(reply(rows[:2]), .1)['deficit']) == continuous


@pytest.mark.parametrize('before', ['legacy', 'pid', 'boot', 'both'])
@pytest.mark.parametrize('after', ['legacy', 'pid', 'boot', 'both'])
def test_remote_counter_continuity_matches_sampler_across_boot_identity_gaps(before, after):
  rows = []
  for i, identity in enumerate((before, after)):
    row = dict(jetson_mono_s=30.+5*i, memavailable_kb=(6800-300*i)*1024, hud_trace_age_s=.1,
               panel_gap_count=3+i, encoder_expired_count=4+i)
    if identity in ('pid', 'both'):
      row['renderer_pid'] = 17
    if identity in ('boot', 'both'):
      row.update(hud_renderer_pid=17, hud_renderer_ticks=314)
    rows.append(row)
  info = check.history_summary(reply(rows), .1)
  assert info['valid'] == 2 and info['crossing'] == (30., 35., 6800*1024, 6500*1024)
  assert info['shortfall_mib'] == 156 and info['tail'] == 0
  expected = before == after
  assert history._panel_delta(*rows) == (1 if expected else None)
  assert info['gaps'] == info['expired'] == ((1, 5.) if expected else None)
  assert len(info['changes']) == (2 if expected else 0)
  if not expected:
    for key in ('panel_gap_count', 'encoder_expired_count'):
      assert info['counter_stops'][key] == (35., '렌더러 식별 정보 누락')


@pytest.mark.parametrize('identity', ['legacy', 'same', 'restart', 'reuse', 'conflict', 'invalid'])
def test_increasing_hud_counters_cannot_hide_renderer_change(identity):
  rows = [dict(jetson_mono_s=30.+5*i, memavailable_kb=6700*1024, hud_trace_age_s=.1,
               panel_gap_count=i+1, encoder_expired_count=i) for i in range(3)]
  if identity != 'legacy':
    for row in rows:
      row.update(renderer_pid=50, hud_renderer_pid=50, hud_renderer_ticks=700)
  if identity == 'restart':
    rows[2].update(renderer_pid=51, hud_renderer_pid=51, hud_renderer_ticks=1100)
  elif identity == 'reuse':
    rows[2]['hud_renderer_ticks'] = 710
  elif identity == 'conflict':
    rows[1]['renderer_pid'] = 52
  elif identity == 'invalid':
    rows[1]['hud_renderer_ticks'] = True
  info = check.history_summary(reply(rows), .1)
  assert info['tail'] == 3
  assert bool(info['gaps']) == bool(info['expired']) == bool(info['changes']) == (identity in ('legacy', 'same'))


@pytest.mark.parametrize('case', ['later_max', 'first_max', 'missing', 'stale', 'restart', 'late', 'clock', 'boundary'])
def test_combined_drop_keeps_next_service_and_trace_observations(case, capsys):
  # Reproduce the 31.765–41.769 s FE pattern and the separate 14.5 MiB
  # loss at 91.768–96.769 s. Sub-MiB details and HUD evidence are synthetic.
  rows = [dict(jetson_mono_s=t, memavailable_kb=round(m*1024)) for t, m in
          ((31.765, 6880.86), (36.765, 6583.04), (41.769, 6580.16))]
  for t in range(46, 92, 5):
    rows.append(dict(jetson_mono_s=t+.768, memavailable_kb=6580*1024))
  if case != 'first_max':
    rows.append(dict(jetson_mono_s=96.769, memavailable_kb=6565*1024+512))
  rows[1].update(hud_encoder_pid=312, hud_encoder_ticks=3350, hud_encoder_anon_kb=8*1024)
  rows[2].update(hud_encoder_pid=312, hud_encoder_ticks=3350, hud_encoder_anon_kb=24*1024)
  event = dict(kind='panel_content_changed', at_mono=39., clock_generation=0, mode='vehicle')
  if case == 'missing':
    del rows[2]['memavailable_kb']
  elif case == 'stale':
    del rows[2]
  elif case == 'restart':
    rows[2]['hud_encoder_ticks'] = 3841
  elif case == 'late':
    for r in rows:
      r['jetson_mono_s'] += 50
    event['at_mono'] += 50
  elif case == 'clock':
    event['clock_generation'] = 1
  elif case == 'boundary':
    event['at_mono'] = 36.765
  info = check.history_summary(reply(rows), .1)
  check.print_history(info)
  trace = dict(updated=rows[-1]['jetson_mono_s']-1, version=2, clock_generation=0,
               panel_gap_count=0, encoder_expired_count=0, events=[event])
  check.print_boot_modes(info, trace, 3.)
  out = capsys.readouterr().out
  both = case not in ('missing', 'stale', 'late')
  assert ('총감소량 300.7 MiB' in out) == both
  assert out.count('인코더 RssAnon 8.0 → 24.0 (+16.0)') == int(both and case != 'restart')
  assert out.count('인코더 RssAnon 구간 끝 24.0 MiB') == int(case == 'restart')
  assert out.count('패널 전송 · 차량') == int(both and case not in ('clock', 'boundary'))
  if case == 'later_max':
    assert '최대 감소 14.5 MiB' in out and '36.765~41.769초' in out
  assert '원인 미확인' in out or not both


@pytest.mark.parametrize('case', ['recovered', 'unknown', 'gap', 'again', 'partial', 'delayed', 'late', 'missing', 'stale', 'current', 'boundary'])
def test_earlier_boot_drop_survives_a_new_suffix(case, capsys):
  from openpilot.tools.jetson.hud_memory import boot_crossing
  # The boot loss follows the FE pattern. Later samples and HUD events are synthetic.
  rows = [dict(jetson_mono_s=t, memavailable_kb=round(ram*1024)) for t, ram in
          ((31.765, 6880.86), (36.765, 6583.04), (41.769, 6580.16), (46.769, 6656))]
  rows[0]['hud_anon_kb'], rows[1]['hud_anon_kb'] = 10*1024, 180*1024
  if case == 'unknown':
    del rows[-1]['memavailable_kb']
  elif case == 'gap':
    rows[-1].update(jetson_mono_s=51.769, memavailable_kb=6536*1024)
  elif case == 'again':
    rows.append(dict(jetson_mono_s=51.769, memavailable_kb=6536*1024))
  elif case == 'partial':
    rows[2]['memavailable_kb'] = True
  elif case == 'delayed':
    rows[2]['jetson_mono_s'] = 44.266
  elif case in ('late', 'boundary'):
    for i, row in enumerate(rows):
      row['jetson_mono_s'] = 80 + 5*i + .001*(case == 'late')
  elif case == 'missing':
    del rows[1]['memavailable_kb']
  elif case == 'stale':
    rows[0]['jetson_mono_s'] = 29.264
  elif case == 'current':
    rows.pop()
  end = rows[-1]['jetson_mono_s']
  info = check.history_summary(reply(rows), .1)
  check.print_history(info)
  event = dict(kind='panel_content_changed', at_mono=rows[1]['jetson_mono_s']+1, clock_generation=0, mode='vehicle')
  trace = dict(updated=end, version=2, clock_generation=0, panel_gap_count=0, encoder_expired_count=0, events=[event])
  check.print_boot_modes(info, trace, .1)
  out = capsys.readouterr().out
  historical = bool(boot_crossing(rows, end)) and case != 'current'
  assert ('부팅 일반 이력' in out) == historical
  assert out.count('HUD 전체 anon 10.0 → 180.0 (+170.0)') == int(historical or case == 'current')
  full = case not in ('missing', 'stale', 'partial', 'delayed', 'late')
  assert out.count('300.7 MiB') == out.count('패널 전송 · 차량') == int(full)
  assert bool(info['crossing']) == (case in ('again', 'current'))
  assert info['tail'] == int(case not in ('unknown', 'gap', 'again', 'current'))
  if case == 'again':
    assert info['crossing'][:2] == (46.769, 51.769) and info['shortfall_mib'] == 120
