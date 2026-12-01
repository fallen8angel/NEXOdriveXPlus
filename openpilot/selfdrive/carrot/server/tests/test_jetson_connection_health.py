from openpilot.selfdrive.carrot.server.services.jetson_connection_health import classify


def test_display_only_is_not_failed_native_handshake():
  evidence = {'jetson_app_recent': True, 'ncm_route_and_carrier_ready': True,
              'display_only_hello_verified': True, 'ncm_hello_verified': False,
              'inference_enabled': False}
  result = classify(evidence, {'stage': 'completed'},
                    {'ok': True, 'status': 'in_sync', 'checked_mono': 100}, now=101)
  assert result['code'] == 'DISPLAY_LINK_READY'
  assert result['post_update_link_observed']
  assert result['recent_ssh_clock_check']
  assert not result['post_update_version_verified_by_this_check']
  assert not result['physical_hud_verified']


def test_installing_does_not_fabricate_live_link_and_unknown_is_distinct():
  for stage, code in [('installing', 'UPDATE_IN_PROGRESS'), ('unknown', 'UPDATE_STATE_UNKNOWN'),
                      ('completed', 'LINK_UNVERIFIED')]:
    result = classify({}, {'stage': stage}, {}, now=10)
    assert result['code'] == code
    assert not result['peer_recent']
    assert not result['post_update_link_observed']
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
