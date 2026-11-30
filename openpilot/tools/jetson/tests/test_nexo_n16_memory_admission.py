"""CPU tests: low memory must never cause a build or automatic system mutation."""
import pytest

from openpilot.tools.jetson.nexo_n16_memory_admission import (
  START_MIN, RUNTIME_FLOOR, blocked_report, validate_wait, wait_for_reserve,
)


def sample(value):
  return {'MemAvailable_bytes': value, 'MemTotal_bytes': 7989960704,
          'SwapFree_bytes': 3994951680, 'Cached_bytes': 2370284 * 1024}


def simulate(values, guards, seconds):
  now = [0]
  sleeps = []
  data = iter(values)
  states = iter(guards)
  def sleep(value):
    sleeps.append(value)
    now[0] += value
  result = wait_for_reserve(lambda: next(states), seconds,
                            read=lambda: next(data), clock=lambda: now[0], sleep=sleep)
  return result, sleeps


def test_observed_device_stays_blocked_without_counting_swap_or_cache():
  value = 6657980 * 1024
  out, sleeps = simulate([sample(value)] * 3, [True] * 3, 10)
  assert out['status'] == 'blocked_memory_start_reserve'
  assert out['shortfall_bytes'] == (6815744 - 6657980) * 1024
  assert out['runtime_floor_bytes'] == 2 * 1024**3 == RUNTIME_FLOOR
  assert out['samples'] == 3 and sleeps == [5, 5]
  assert out['cache_or_swap_counted_as_extra_ram'] is False
  assert out['services_changed'] is out['cache_dropped'] is out['swap_changed'] is False
  report = blocked_report(out)
  assert report['state'] == 'blocked_preflight'
  assert report['engine_build_attempted'] is report['retry_automatically'] is False


def test_natural_recovery_only_admits_reserve_not_build_fit():
  out, sleeps = simulate([sample(START_MIN - 1), sample(START_MIN)], [True, True], 10)
  assert out['status'] == 'start_reserve_observed'
  assert out['shortfall_bytes'] == 0
  assert out['build_memory_fit_proven'] is False
  assert out['production_activation_allowed'] is False
  assert sleeps == [5]


def test_offroad_loss_stops_even_if_memory_would_recover():
  out, sleeps = simulate([sample(START_MIN - 1)], [True, False], 10)
  assert out['status'] == 'blocked_offroad_guard'
  assert sleeps == [5]


def test_invalid_sample_and_zero_wait_fail_closed():
  out, sleeps = simulate([{'MemAvailable_bytes': START_MIN}], [True], 0)
  assert out['status'] == 'blocked_memory_sample_invalid'
  assert not sleeps
  out, sleeps = simulate([sample(START_MIN - 1)], [True], 0)
  assert out['status'] == 'blocked_memory_start_reserve'
  assert not sleeps


@pytest.mark.parametrize('value', [-1, 121, True, 1.0])
def test_wait_limits(value):
  with pytest.raises(ValueError):
    validate_wait(value, True)


def test_wait_does_not_change_other_profiles():
  validate_wait(0, False)
  with pytest.raises(ValueError, match='restricted'):
    validate_wait(5, False)


def test_memory_admission_reports_progress_with_unchanged_safety():
  messages = []
  now = [0]
  def sleep(seconds):
    now[0] += seconds
  out = wait_for_reserve(lambda: True, 5, read=lambda: sample(6791892992),
                         clock=lambda: now[0], sleep=sleep, on_progress=messages.append)
  assert out['status'] == 'blocked_memory_start_reserve'
  assert out['samples'] == len(messages) == 2
  assert 'remaining=5.0s' in messages[0]
  assert 'remaining=0.0s' in messages[1]
  assert 'shortfall=178.7 MiB' in messages[1]
  assert out['start_reserve_bytes'] == START_MIN
  assert out['runtime_floor_bytes'] == RUNTIME_FLOOR
