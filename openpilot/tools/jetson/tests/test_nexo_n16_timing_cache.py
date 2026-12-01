import pytest

from openpilot.tools.jetson import nexo_n16_timing_cache as timing


def fingerprint():
  return {'machine': 'aarch64', 'device_model': 'fixture', 'device_compatible': 'fixture',
          'kernel': '5.15.148-tegra', 'l4t': '36.4.7', 'libc': ['glibc', '2.35'],
          'cuda_version': '12.6.11', 'python_packages': {'tensorrt': '10.3.0'},
          'system_packages': {'nvidia-l4t-core': '36.4.7', 'libnvinfer10': '10.3.0',
                              'libnvonnxparsers10': '10.3.0', 'cuda-cudart-12-6': '12.6.68'}}


def successful():
  return {'state': 'passed', 'phase': 'synthetic_inference', 'model_sha256': timing.SOURCE_SHA,
          'gpu_inference_verified': True, 'whole_builder_exited_before_load': True,
          'checked_prepatch_reused': True, 'cpu_prepatch_skipped': True,
          'tactic128_effective_verified': True, 'compilation_cache_disabled_verified': True,
          'production_engine_published': False, 'production_activation_allowed': False,
          'vehicle_control_enabled': False, 'engine_sha256': 'a' * 64,
          'whole_plan_receipt': {'state': 'whole_plan_built', 'model_sha256': timing.SOURCE_SHA,
                                 'timing_cache_written': True, 'engine_sha256': 'a' * 64}}


def staged(tmp_path):
  stage = tmp_path / 'scratch'
  stage.mkdir()
  (stage / 'whole-carrot-timing.cache').write_bytes(b'timing fixture')
  return stage


def test_private_retention_and_identity(tmp_path):
  stage = staged(tmp_path)
  assert timing.inspect_slot(tmp_path, fingerprint())['status'] == 'missing'
  out = timing.retain(tmp_path, stage, successful(), fingerprint(), lambda: True)
  assert out['retained'] and not out['reuse_approved']
  inspected = timing.inspect_slot(tmp_path, fingerprint())
  assert inspected['status'] == 'verified_private_candidate'
  assert inspected['sha256'] == out['sha256']
  assert inspected['runtime_compatibility_verified'] is False
  different = fingerprint()
  different['python_packages']['tensorrt'] = '10.4.0'
  assert timing.inspect_slot(tmp_path, different)['status'] == 'invalid_or_incompatible'
  with pytest.raises(ValueError, match='already exists'):
    timing.retain(tmp_path, stage, successful(), fingerprint(), lambda: True)
  slot = tmp_path / timing.SLOT / timing.FILENAME
  slot.chmod(0o600)
  slot.write_bytes(b'corrupt')
  assert timing.inspect_slot(tmp_path, fingerprint())['status'] == 'invalid_or_incompatible'


def test_guard_failure_never_publishes(tmp_path):
  stage = staged(tmp_path)
  with pytest.raises(RuntimeError, match='reserve lost'):
    timing.retain(tmp_path, stage, successful(), fingerprint(), lambda: False)
  assert not (tmp_path / timing.SLOT).exists()


@pytest.mark.parametrize('key,value', [('state', 'failed'), ('gpu_inference_verified', False),
                                      ('tactic128_effective_verified', False),
                                      ('production_activation_allowed', True)])
def test_unsafe_receipts_rejected(tmp_path, key, value):
  with pytest.raises(ValueError, match='successful verified'):
    timing.retain(tmp_path, staged(tmp_path), {**successful(), key: value}, fingerprint(), lambda: True)
  assert not (tmp_path / timing.SLOT).exists()


def test_symlink_and_oversized_cache_rejected(tmp_path, monkeypatch):
  stage = staged(tmp_path)
  path = stage / 'whole-carrot-timing.cache'
  monkeypatch.setattr(timing, 'MAX_CACHE_BYTES', 1)
  with pytest.raises(ValueError, match='outside bound'):
    timing.retain(tmp_path, stage, successful(), fingerprint(), lambda: True)
  path.unlink()
  path.symlink_to('/dev/null')
  with pytest.raises(OSError):
    timing.retain(tmp_path, stage, successful(), fingerprint(), lambda: True)
  assert not (tmp_path / timing.SLOT).exists()


def test_explicit_tactic128_required():
  timing.validate_retention_mode(True, tighter=True)
  timing.validate_retention_mode(False, tighter=False)
  with pytest.raises(ValueError, match='explicit isolated'):
    timing.validate_retention_mode(True, tighter=False)
