import pytest

from openpilot.tools.jetson import carrot_light2_synthetic_cancel_probe as probe


def make_monitor(steps):
  state = {'memory': probe.START_MIN, 'stop': False, 'now': 1.0}
  monitor = probe.ProbeMonitor(steps, lambda: state['memory'], lambda: state['stop'],
                              lambda: state['now'])
  return monitor, state


@pytest.mark.parametrize('value', [True, None, -1, 33, 1.0])
def test_invalid_steps(value):
  with pytest.raises(ValueError):
    probe.validate_steps(value)


def test_synthetic_cancellation_latches_and_records_latency():
  m, state = make_monitor(2)
  assert m.step()
  assert not m.step()
  state['now'] = 2.0
  assert not m.step()
  r = probe.classify_return(m, plan_present=False, returned_at=3.0,
                            available=probe.START_MIN, stopped=False)
  assert r['expected_return_observed']
  assert r['cancel_return_s'] == 2.0
  assert r['request_reason'] == 'synthetic_step_limit'
  assert not r['seed_reuse_authorized']
  assert not r['production_activation_allowed']


def test_control_requires_successful_plan_and_callbacks():
  m, _ = make_monitor(0)
  def classify(plan):
    return probe.classify_return(m, plan_present=plan, returned_at=3.,
                                 available=probe.START_MIN, stopped=False)
  assert not classify(True)['expected_return_observed']
  assert m.step()
  assert classify(True)['expected_return_observed']
  assert not classify(False)['expected_return_observed']


@pytest.mark.parametrize('kind', ['guard', 'early_memory', 'hard_floor', 'bad_sample'])
def test_lost_guard_disqualifies_even_after_recovery(kind):
  m, state = make_monitor(1)
  assert not m.step()
  if kind == 'guard':
    state['stop'] = True
  else:
    state['memory'] = {'early_memory': probe.EARLY_CANCEL,
                       'hard_floor': probe.RUNTIME_FLOOR - 1, 'bad_sample': None}[kind]
  assert not m.step()
  state.update(memory=probe.START_MIN, stop=False)
  assert not m.step()
  r = probe.classify_return(m, plan_present=False, returned_at=3.,
                            available=probe.START_MIN, stopped=False)
  assert not r['expected_return_observed']


@pytest.mark.parametrize('plan,available,stopped', [
  (True, probe.START_MIN, False),
  (False, probe.EARLY_CANCEL, False),
  (False, probe.START_MIN, True),
])
def test_unexpected_return_is_not_eligible(plan, available, stopped):
  m, _ = make_monitor(1)
  assert not m.step()
  r = probe.classify_return(m, plan_present=plan, returned_at=3.,
                            available=available, stopped=stopped)
  assert not r['expected_return_observed']


def test_callback_sample_failure_is_latched():
  m, _ = make_monitor(0)
  def fail():
    raise OSError('sample failed')
  m.sample = fail
  assert not m.step()
  assert m.snapshot()['request_reason'] == 'invalid_or_lost_guard'


def test_cache_observation_is_metadata_only():
  class Cache:
    def serialize(self):
      return b'abc'
  obs, blob = probe.observation(Cache())
  assert blob == b'abc'
  assert obs.size == 3
  assert obs.sha256 == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'


def test_empty_cache_serialization_rejected():
  class Cache:
    def serialize(self):
      return b''
  with pytest.raises(RuntimeError):
    probe.observation(Cache())


def test_vehicle_marker_blocks_probe(monkeypatch, tmp_path):
  monkeypatch.setattr(probe.sys, 'platform', 'linux')
  monkeypatch.setattr(probe, 'VEHICLE_MARKERS', (str(tmp_path),))
  with pytest.raises(RuntimeError, match='independent'):
    probe.require_lab_host()
