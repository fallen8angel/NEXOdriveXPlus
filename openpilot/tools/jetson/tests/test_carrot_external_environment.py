"""No CUDA, engine deserialization, service control or real device required."""
import hashlib
import json

import pytest

from openpilot.tools.jetson import carrot_external_environment as env


def test_cache_identity_read_only(tmp_path):
  cache = tmp_path / 'cache/engines'
  cache.mkdir(parents=True)
  assert env.timing_seed_identity(tmp_path)['state'] == 'absent'
  seed = cache / env.NAME
  seed.write_bytes(b'timing candidate')
  original = seed.stat()
  result = env.timing_seed_identity(tmp_path)
  assert result['sha256'] == hashlib.sha256(b'timing candidate').hexdigest()
  assert result['bytes'] == 16
  assert result['state'] == 'identity_observed'
  assert seed.stat().st_mtime_ns == original.st_mtime_ns
  assert not result['compatibility_verified'] and not result['reuse_approved']
  seed.unlink()
  seed.symlink_to(cache / 'absent')
  assert env.timing_seed_identity(tmp_path)['state'] == 'unreadable_or_unsafe'
  seed.unlink()
  seed.touch()
  assert env.timing_seed_identity(tmp_path)['state'] == 'unreadable_or_unsafe'
  with seed.open('wb') as f:
    f.truncate(env.MAX_BYTES + 1)
  assert env.timing_seed_identity(tmp_path)['state'] == 'unreadable_or_unsafe'


def test_memory_comparison_does_not_count_swap_or_predict_build_fit():
  before = {'MemTotal_bytes': 8 << 30, 'MemAvailable_bytes': 7 << 30, 'SwapFree_bytes': 4 << 30}
  after = {**before, 'MemAvailable_bytes': 6 << 30}
  history = {'profiles': {'native-140': {'memory_guard_stop': True, 'minimum_available_bytes': env.RUNTIME_FLOOR - 123},
                          'unconfirmed': {}}}
  result = env.memory_comparison(before, after, history)
  assert result['historical_guard_shortfall_bytes'] == {'native-140': 123}
  assert result['minimum_endpoint_available_bytes'] == 6 << 30
  assert not result['start_reserve_observed_at_both_endpoints']
  assert result['current_workspace_preview']['carrot_formula_preview_bytes'] == int((6 << 30) * 0.4)
  assert result['runtime_floor_bytes'] == 2 << 30
  assert not result['build_memory_fit_proven']
  assert not result['cache_or_swap_added_to_ram']
  assert env.memory_comparison(before, {}, history)['minimum_endpoint_available_bytes'] is None


def test_guard_before_and_after_observation(tmp_path, monkeypatch):
  with pytest.raises(RuntimeError, match='Offroad'):
    env.compare(tmp_path, lambda: False)
  (tmp_path / 'current').mkdir()
  (tmp_path / 'updates').mkdir()
  config = tmp_path / 'updates/nexo-ncm.json'
  config.write_text(json.dumps({'display_only': True, 'transport': 'ncm-tcp'}))
  boot = tmp_path / 'boot'
  boot.write_text('same-boot')
  monkeypatch.setattr(env, 'BOOT_ID', boot)
  monkeypatch.setattr(env, 'protected_data', lambda root: None)
  monkeypatch.setattr(env, 'snapshot', lambda: {'MemTotal_bytes': 8 << 30, 'MemAvailable_bytes': 7 << 30})
  monkeypatch.setattr(env.baseline, 'service_snapshot', lambda: {})
  monkeypatch.setattr(env, 'reset_evidence', lambda: {'available': False})
  monkeypatch.setattr(env, 'power_mode', lambda: {'state': 'unavailable', 'power_mode_changed': False})
  monkeypatch.setattr(env, 'source_digest', lambda p: env.SOURCE_DIGEST)
  values = iter((True, False))
  with pytest.raises(RuntimeError, match='identity changed'):
    env.compare(tmp_path, lambda: next(values))
  result = env.compare(tmp_path, lambda: True)
  assert result['reviewed_native_source_matches']
  assert result['memory']['start_reserve_observed_at_both_endpoints']
  assert result['carrot_reference']['successful_build_timing_cache_hit'] is None
  assert not result['inference_hud_inactive_observed']
  assert result['carrot_reference']['usb_boot_gate_verifies_release_not_engine']
  assert result['power_mode']['power_mode_changed'] is False
  assert result['host_review']['retry_authorized'] is False
  assert 'prior_console_unavailable' in result['host_review']['observations_requiring_review']
  for key in ('services_changed', 'cache_changed', 'engine_build_attempted', 'gpu_build_authorized',
              'gpu_inference_verified', 'production_activation_allowed', 'matched_success_environment_verified'):
    assert result[key] is False

  def changed_services():
    config.write_text('{}')
    return {}
  monkeypatch.setattr(env.baseline, 'service_snapshot', changed_services)
  with pytest.raises(RuntimeError, match='identity changed'):
    env.compare(tmp_path, lambda: True)


def test_audit_rejects_unsafe_configuration(tmp_path, monkeypatch):
  (tmp_path / 'current').mkdir()
  (tmp_path / 'updates').mkdir()
  config = tmp_path / 'updates/nexo-ncm.json'
  target = tmp_path / 'settings'
  target.write_text(json.dumps({'display_only': True, 'transport': 'ncm-tcp'}))
  config.symlink_to(target)
  monkeypatch.setattr(env, 'protected_data', lambda root: None)
  monkeypatch.setattr(env, 'power_mode', lambda: pytest.fail('must not inspect unsafe configuration'))
  with pytest.raises(ValueError, match='non-regular'):
    env.compare(tmp_path, lambda: True)
