import hashlib

import pytest

from openpilot.tools.jetson import nexo_n16_prepatch_cache as m


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def checked(tmp_path, monkeypatch):
  stage = tmp_path / 'stage'
  stage.mkdir()
  source = stage / 'n16-prepatched.onnx'
  source.write_bytes(b'checked ONNX fixture')
  monkeypatch.setattr(m, 'PATCHED_BYTES', source.stat().st_size)
  monkeypatch.setattr(m, 'PATCHED_SHA', digest(source))
  return stage, {**m.identity(), 'ok': True}


def test_retain_reuse_exact_identity_and_no_overwrite(tmp_path, checked):
  stage, receipt = checked
  out = m.retain_checked(tmp_path, stage, receipt, digest, lambda: True)
  assert out['retained'] and out['production_activation_allowed'] is False
  model = m.verify_slot(tmp_path, digest)
  assert model.stat().st_mode & 0o222 == 0
  other = tmp_path / 'other'
  other.mkdir()
  reused = m.stage_checked(tmp_path, other, digest)
  assert reused.stat().st_ino == model.stat().st_ino
  with pytest.raises(ValueError, match='refusing overwrite'):
    m.retain_checked(tmp_path, stage, receipt, digest, lambda: True)


def test_guard_failure_does_not_publish(tmp_path, checked):
  stage, receipt = checked
  with pytest.raises(RuntimeError, match='Offroad'):
    m.retain_checked(tmp_path, stage, receipt, digest, lambda: False)
  assert not (tmp_path / m.SLOT).exists()


def test_mismatch_is_not_reused(tmp_path, checked):
  stage, receipt = checked
  m.retain_checked(tmp_path, stage, receipt, digest, lambda: True)
  model = m.verify_slot(tmp_path, digest)
  model.chmod(0o600)
  model.write_bytes(b'x' * m.PATCHED_BYTES)
  model.chmod(0o400)
  with pytest.raises(ValueError, match='identity'):
    m.verify_slot(tmp_path, digest)


def test_symlink_slot_is_refused(tmp_path, checked):
  stage, receipt = checked
  (tmp_path / m.SLOT).symlink_to(stage)
  with pytest.raises(ValueError, match='unsafe'):
    m.verify_slot(tmp_path, digest)


def test_options_require_explicit_offline_modes():
  m.validate_options(True, False, prepatch_only=True, no_compilation_cache=False)
  m.validate_options(False, True, prepatch_only=False, no_compilation_cache=True)
  for retain, reuse in ((True, False), (False, True), (True, True)):
    with pytest.raises(ValueError, match='Checked prepatch'):
      m.validate_options(retain, reuse, prepatch_only=False, no_compilation_cache=False)
