import pytest

from openpilot.tools.jetson.tests.test_fe_profile import paced_reply
from openpilot.tools.nexo_usb import fe_bench as bench


def test_budget_overrun_cannot_survive_terminal_check(capsys):
  reply = paced_reply()
  reply['paced']['early_setup_ns'] = 38_000_000
  with pytest.raises(bench.Stop, match='장시간'):
    bench.validate_paced(reply)
  reply['reason'] = 'GPU_9001'
  reply['paced'].update(timing_failure_frame=2, late=1)
  with pytest.raises(bench.Stop, match='GPU_9001'):
    bench.summarize(reply, True, paced=True)
  assert '예정 시각 전 입력 준비 소요 38.000000ms' in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['none', 'malformed', 'span', 'reversed', 'threshold', 'bool'])
def test_distinct_boot_evidence(capsys, fault):
  pair = [36.654, 37.151, 7_078_810, 6_730_957]
  if fault == 'malformed':
    pair.pop()
  elif fault == 'span':
    pair[0] -= 1
  elif fault == 'reversed':
    pair[:2] = pair[1::-1]
  elif fault == 'threshold':
    pair[3] = 6656 * 1024
  elif fault == 'bool':
    pair[3] = True
  bench.show_boot_interval(dict(boot_pair_crossing=pair, boot_crossing=[35., 40., 6800*1024, 6550*1024]))
  text = capsys.readouterr().out
  assert ('부팅 전용 표본' in text and '339.7MiB 감소' in text) is (fault == 'none')
  assert '일반 이력' in text and '250.0MiB 감소' in text and '589.7' not in text
  if fault == 'none':
    assert '합산하지 않습니다' in text
    bench.show_boot_interval(dict(boot_pair_crossing=pair))
    assert '339.7MiB 감소' in capsys.readouterr().out


@pytest.mark.parametrize('work', [None, True, 11_999_999, 50_000_000])
def test_no_pass_with_missing_or_impossible_active_time(work):
  reply = paced_reply(max_work_ns=work)
  assert reply.get('reason') == 'GPU_9001' and not reply['synthetic_passed']


@pytest.mark.parametrize(('checked', 'dispatch', 'charge', 'waited'), [
  (-38_000_000, 87_724_000, '0.000000ms', True),
  (-25_000_000, 0, '13.000000ms', True),
  (4_969_000, 4_969_000, '38.000000ms', False),
  (0, 1, '38.000000ms', False),
  (-38_000_001, 0, None, False),
  (1, 0, None, False),
  (-1, -1, None, False),
  (False, 1, None, False),
  (None, 1, None, False),
])
def test_wait_evidence_requires_ordered_samples(capsys, checked, dispatch, charge, waited):
  reply = paced_reply(late=1, timing_failure_frame=2, ready_offset_ns=-38_000_000,
                      wait_offset_ns=checked, dispatch_offset_ns=dispatch)
  with pytest.raises(bench.Stop, match='GPU_9001'):
    bench.summarize(reply, True, paced=True)
  text = capsys.readouterr().out
  assert ('준비 후 재확인 구간 중 예정 시각 이전' in text) == (charge is not None)
  if charge is not None:
    assert f'준비 후 재확인 구간 중 예정 시각 이전 {charge}' in text
    assert ('예약 대기 생략' in text) == (not waited)
  assert ('대기 후 예정 시각 대비 지연' in text) == waited
  if waited:
    assert f'대기 후 예정 시각 대비 지연 {dispatch / 1e6:.6f}ms' in text


@pytest.mark.parametrize(('setup', 'dispatch', 'checked', 'spent'), [
  (567_608, 63_006_764, -45_486_096, '63.574372ms'),
  (567_608, 49_432_392, -45_486_096, '50.000000ms'),
  (567_608, 49_432_391, -45_486_096, None),
  (567_608, 63_006_764, -45_490_000, None),
  (False, 63_006_764, -45_486_096, None),
  (567_608, 63_006_764, None, None),
  (567_608, 63_006_764, -40_000_000, None),
])
def test_wake_deadline_includes_only_same_frame_work(capsys, setup, dispatch, checked, spent):
  # Unstarted frame 143 was absent from the maximum of dispatched work.
  reply = paced_reply(late=1, timing_failure_frame=143, max_work_ns=34_460_407,
                      ready_offset_ns=-45_487_876, wait_offset_ns=checked,
                      early_setup_ns=setup, dispatch_offset_ns=dispatch)
  with pytest.raises(bench.Stop, match='GPU_9001'):
    bench.summarize(reply, True, paced=True)
  text = capsys.readouterr().out
  assert ('요청 시작 전 시한 소진' in text) == (spent is not None)
  if spent:
    assert f'요청 시작 전 시한 소진 · 입력 준비 포함 {spent}' in text


@pytest.mark.parametrize(('setup', 'ready', 'dispatch', 'spent'), [
  (44_747_656, 34_620_984, 34_630_411, '79.378067ms'),
  (49_999_999, 0, 1, '50.000000ms'),
  (49_999_999, 0, 0, None),
  (44_747_656, 34_630_412, 34_630_411, None),
  (44_747_656, -1, 34_630_411, None),
  (50_000_001, 0, 1, None),
  (True, 0, 50_000_000, None),
  (1, False, 50_000_000, None),
  (1, 0, 2**63 - 1, None),
])
def test_late_input_without_sleep_recheck(capsys, setup, ready, dispatch, spent):
  # Frame 158 finished preparing after its slot began. No wait was requested.
  reply = paced_reply(late=1, timing_failure_frame=158, max_work_ns=17_110_850, ready_offset_ns=ready,
                      early_setup_ns=setup, dispatch_offset_ns=dispatch)
  with pytest.raises(bench.Stop, match='GPU_9001'):
    bench.summarize(reply, True, paced=True)
  text = capsys.readouterr().out
  assert '대기 후 예정 시각 대비 지연' not in text
  assert ('요청 시작 전 시한 소진' in text) == (spent is not None)
  if spent:
    assert f'요청 시작 전 시한 소진 · 입력 준비 포함 {spent}' in text
