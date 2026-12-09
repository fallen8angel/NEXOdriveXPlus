from concurrent.futures import ThreadPoolExecutor

import pytest

from openpilot.tools.jetson.carrot_light2_cancel_study import (
  CacheObservation, CancelStudy, EARLY_CANCEL, MAX_CACHE_BYTES,
  START_MIN, RUNTIME_FLOOR, assess_cache_observation, assess_cancelled_return,
)


@pytest.mark.parametrize('value', [None, True, 0, START_MIN - 1, float(START_MIN)])
def test_admission_rejects(value):
  with pytest.raises(ValueError):
    CancelStudy(value)


def test_early_cancel_latches_across_recovery():
  study = CancelStudy(START_MIN)
  assert study.step_complete(EARLY_CANCEL + 1, guards_ok=True)
  assert not study.step_complete(EARLY_CANCEL, guards_ok=True)
  assert not study.step_complete(START_MIN, guards_ok=True)
  assert study.snapshot()['reason'] == 'early_memory_cancel'
  assert study.snapshot()['minimum_available_bytes'] == EARLY_CANCEL


@pytest.mark.parametrize('value,guard', [(None, True), (True, True), (0, True),
                                         (START_MIN, False), (START_MIN, 1)])
def test_invalid_guard_latches(value, guard):
  study = CancelStudy(START_MIN)
  assert not study.step_complete(value, guards_ok=guard)
  assert study.snapshot()['reason'] == 'invalid_or_lost_guard'
  assert not study.step_complete(START_MIN, guards_ok=True)


def test_concurrent_callbacks_preserve_hard_floor_observation():
  study = CancelStudy(START_MIN)
  with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(lambda n: study.step_complete(n, guards_ok=True),
                  [START_MIN, EARLY_CANCEL, RUNTIME_FLOOR - 1, START_MIN] * 4))
  assert study.snapshot()['hard_floor_seen']
  assert study.snapshot()['minimum_available_bytes'] == RUNTIME_FLOOR - 1
  assert not study.step_complete(START_MIN, guards_ok=True)


def _returned(study, **overrides):
  facts = dict(returned_normally=True, plan_absent=True, hard_guard_triggered=False,
               guards_ok=True, available_bytes=START_MIN)
  facts.update(overrides)
  return assess_cancelled_return(study, **facts)


def test_normal_return_is_evidence_not_authority():
  study = CancelStudy(START_MIN)
  study.step_complete(EARLY_CANCEL, guards_ok=True)
  r = _returned(study)
  assert r['simulated_return_eligible']
  assert not r['serialization_authorized']
  assert not r['gpu_build_authorized']
  assert not r['production_activation_allowed']


@pytest.mark.parametrize('overrides', [
  {'returned_normally': False}, {'plan_absent': False}, {'hard_guard_triggered': True},
  {'guards_ok': False}, {'available_bytes': EARLY_CANCEL}, {'available_bytes': None},
])
def test_return_rejects_missing_evidence(overrides):
  study = CancelStudy(START_MIN)
  study.step_complete(EARLY_CANCEL, guards_ok=True)
  assert not _returned(study, **overrides)['simulated_return_eligible']


def test_hard_floor_and_unrequested_cancel_are_not_eligible():
  study = CancelStudy(START_MIN)
  assert not _returned(study)['simulated_return_eligible']
  study.step_complete(RUNTIME_FLOOR - 1, guards_ok=True)
  assert not _returned(study)['simulated_return_eligible']


@pytest.mark.parametrize('after,accepted,changed', [
  (CacheObservation(200, 'b' * 64), True, True),
  (CacheObservation(100, 'b' * 64), True, True),
  (CacheObservation(64, 'b' * 64), True, False),
  (CacheObservation(200, 'a' * 64), True, False),
  (CacheObservation(200, 'b' * 64), False, False),
  (CacheObservation(MAX_CACHE_BYTES + 1, 'b' * 64), True, False),
  (CacheObservation(200, 'invalid'), True, False),
])
def test_cache_evidence(after, accepted, changed):
  r = assess_cache_observation(CacheObservation(100, 'a' * 64), after,
                               empty_bytes=64, strict_roundtrip_accepted=accepted)
  assert r['changed_accepted_payload_observed'] is changed
  assert not r['tactic_hits_measured']
  assert not r['build_memory_fit_proven']
  assert not r['seed_reuse_authorized']
  assert not r['production_activation_allowed']


def test_guard_loss_after_cancel_cannot_be_cleared():
  study = CancelStudy(START_MIN)
  study.step_complete(EARLY_CANCEL, guards_ok=True)
  study.step_complete(START_MIN, guards_ok=False)
  study.step_complete(START_MIN, guards_ok=True)
  assert study.snapshot()['guard_lost']
  assert not _returned(study)['simulated_return_eligible']
