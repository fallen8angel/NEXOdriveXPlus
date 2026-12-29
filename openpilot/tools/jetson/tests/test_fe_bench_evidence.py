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
