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
