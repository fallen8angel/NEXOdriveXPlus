from openpilot.selfdrive.carrot.server.services.jetson_connection_health import classify


def test_display_only_is_not_failed_native_handshake():
  evidence = {'jetson_app_recent': True, 'ncm_route_and_carrier_ready': True,
              'display_only_hello_verified': True, 'ncm_hello_verified': False,
              'inference_enabled': False}
  result = classify(evidence, {'stage': 'completed'},
                    {'ok': True, 'status': 'in_sync', 'checked_mono': 100}, now=101)
  assert result['code'] == 'DISPLAY_LINK_READY'
  assert result['live_link_observed_while_job_completed']
  assert result['recent_ssh_clock_check']
  assert not result['post_update_version_verified_by_this_check']
  assert not result['physical_hud_verified']


def test_installing_does_not_fabricate_live_link_and_unknown_is_distinct():
  for stage, code in [('installing', 'UPDATE_IN_PROGRESS'), ('unknown', 'UPDATE_STATE_UNKNOWN'),
                      ('completed', 'LINK_UNVERIFIED')]:
    result = classify({}, {'stage': stage}, {}, now=10)
    assert result['code'] == code
    assert not result['peer_recent']
    assert not result['live_link_observed_while_job_completed']
    assert not result['automatic_restart_performed']


def test_stale_clock_or_old_hello_is_not_current_proof():
  evidence = {'jetson_app_recent': False, 'display_only_hello_verified': True,
              'ncm_hello_verified': True, 'ncm_route_and_carrier_ready': True}
  for stamp in (0, 501, float('nan'), True, None):
    result = classify(evidence, {'stage': 'completed'},
                      {'ok': True, 'status': 'in_sync', 'checked_mono': stamp}, now=500)
    assert result['code'] == 'WAITING_FOR_APP'
    assert not result['display_session_verified']
    assert not result['recent_ssh_clock_check']


def test_post_update_version_and_services_verified_with_bounded_retries():
  from openpilot.selfdrive.carrot.server.services.jetson_connection_health import (
    next_attempt, verify_remote, public_verification, OWNERS)
  job = {'stage': 'completed', 'commit': 'a' * 40, 'updated': 1000, 'pid': 20}
  target = 'jetlink@192.168.100.250'
  assert next_attempt(job, target, None, 100) == 1
  failed = verify_remote(job, target, {'ok': False}, attempt=1, now=100)
  assert next_attempt(job, target, failed, 129) is None
  assert next_attempt(job, target, failed, 130) == 2
  response = {'ok': True, 'status': {'summary': {'jetson_version': 'a' * 40},
              'services': {name: {'ActiveState': 'active'} for name in OWNERS}}}
  verified = verify_remote(job, target, response, attempt=2, now=130)
  assert verified['status'] == 'verified'
  assert next_attempt(job, target, verified, 200) is None
  assert public_verification(job, target, verified, 200)['age_s'] == 70
  assert public_verification({**job, 'pid': 21}, target, verified, 200)['status'] == 'not_checked'
  assert public_verification(job, 'other', verified, 200)['status'] == 'not_checked'
  response['status']['summary']['jetson_version'] = 'b' * 40
  mismatch = verify_remote(job, target, response, attempt=3, now=200)
  assert mismatch['status'] == 'version_mismatch_or_unknown'
  assert next_attempt(job, target, mismatch, 300) is None
  assert next_attempt({**job, 'stage': 'installing'}, target, verified, 300) is None
