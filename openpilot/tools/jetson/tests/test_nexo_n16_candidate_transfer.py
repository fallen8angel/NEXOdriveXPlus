import hashlib
import json
import struct

import pytest

from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer
from openpilot.tools.jetson import nexo_n16_seed_candidates as candidates


@pytest.fixture
def inventory(tmp_path):
  directory = tmp_path / 'candidates'
  directory.mkdir(mode=0o700)
  raw = b'fixture operator'
  row = {'index': 111, 'name': 'tactic-0111.onnx', 'bytes': len(raw),
         'sha256': hashlib.sha256(raw).hexdigest(), 'signature': '1' * 64,
         'op': 'MatMul', 'matching_nodes': 2}
  (directory / row['name']).write_bytes(raw)
  report = {'scope': 'offline_tactic_candidate_extraction',
            'source_model_sha256': candidates.SOURCE_SHA,
            'patched_model_sha256': candidates.PATCHED_SHA, 'builder_reference': candidates.BUILDER,
            'independent_standard_ops': True, 'shape_similarity_only': True,
            'candidates': [row], 'total_artifact_bytes': len(raw)}
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    report[key] = False
  manifest = json.dumps(report, sort_keys=True).encode()
  (directory / 'candidate-inventory.json').write_bytes(manifest)
  return directory, hashlib.sha256(manifest).hexdigest(), report


def test_round_trip_and_no_overwrite(tmp_path, inventory):
  directory, pin, report = inventory
  bundle = tmp_path / 'private.n16'
  packed = transfer.pack(directory, bundle, pin)
  assert packed['candidate_count'] == 1
  assert bundle.stat().st_mode & 0o777 == 0o600
  destination = tmp_path / 'received'
  destination.mkdir(mode=0o700)
  received = transfer.unpack(bundle, destination, pin, expected_bundle_sha256=packed['bundle_sha256'])
  assert received['bundle_sha256'] == packed['bundle_sha256']
  assert received['bundle_bytes'] == packed['bundle_bytes']
  assert received['candidate_bytes_verified']
  assert received['gpu_build_authorized'] is False
  assert received['production_activation_allowed'] is False
  assert (destination / 'tactic-0111.onnx').read_bytes() == b'fixture operator'
  assert (destination / 'tactic-0111.onnx').stat().st_mode & 0o777 == 0o400
  assert transfer.manifest(destination, pin)[1] == report
  with pytest.raises(FileExistsError):
    transfer.pack(directory, bundle, pin)
  with pytest.raises(ValueError, match='Fresh'):
    transfer.unpack(bundle, destination, pin)
  assert transfer.manifest(destination, pin)[1] == report


@pytest.mark.parametrize('change,match', [('payload', 'payload SHA256'), ('trailing', 'Bundle length'),
    ('truncate', 'Bundle length'), ('magic', 'Unknown'), ('length', 'Oversized')])
def test_corrupt_bundle(tmp_path, inventory, change, match):
  directory, pin, _ = inventory
  bundle = tmp_path / 'private.n16'
  transfer.pack(directory, bundle, pin)
  raw = bundle.read_bytes()
  if change == 'payload':
    raw = raw[:-1] + bytes([raw[-1] ^ 1])
  elif change == 'trailing':
    raw += b'x'
  elif change == 'truncate':
    raw = raw[:-1]
  elif change == 'magic':
    raw = b'wrong!!!' + raw[len(transfer.MAGIC):]
  else:
    raw = transfer.MAGIC + struct.pack('>I', transfer.MAX_MANIFEST + 1) + raw[len(transfer.MAGIC)+4:]
  bundle.write_bytes(raw)
  destination = tmp_path / 'received'
  destination.mkdir()
  with pytest.raises(ValueError, match=match):
    transfer.unpack(bundle, destination, pin)
  with pytest.raises(ValueError, match=match):
    transfer.audit_bundle(bundle, pin)


def test_independent_pin_path_and_symlink(tmp_path, inventory):
  directory, pin, report = inventory
  bundle = tmp_path / 'private.n16'
  with pytest.raises(ValueError, match='Independent'):
    transfer.pack(directory, bundle)
  assert not bundle.exists()
  report['candidates'][0]['name'] = '../outside.onnx'
  raw = json.dumps(report).encode()
  with pytest.raises(ValueError, match='Unsafe candidate'):
    transfer.check_manifest(raw, hashlib.sha256(raw).hexdigest())
  transfer.pack(directory, bundle, pin)
  alias = tmp_path / 'alias'
  alias.symlink_to(bundle)
  dest = tmp_path / 'received'
  dest.mkdir()
  with pytest.raises(OSError):
    transfer.unpack(alias, dest, pin)
  assert not list(dest.iterdir())


def test_transfer_guard_denial(tmp_path, inventory):
  directory, pin, _ = inventory
  bundle = tmp_path / 'private.n16'
  transfer.pack(directory, bundle, pin)
  dest = tmp_path / 'received'
  dest.mkdir()
  with pytest.raises(RuntimeError, match='guard lost'):
    transfer.unpack(bundle, dest, pin, check=lambda: False)
  assert not list(dest.iterdir())


@pytest.fixture
def protected_fixture(tmp_path, monkeypatch, inventory):
  from openpilot.tools.jetson import carrot_external_stage, nexo_n16_candidate_supervisor
  directory, pin, _ = inventory
  # unpack's default pin is deliberately immutable in production; supply the
  # fixture pin explicitly when exercising the protected intake wrapper.
  original_unpack = transfer.unpack
  monkeypatch.setattr(transfer, 'unpack', lambda bundle, staged, **kw: original_unpack(bundle, staged, pin, **kw))
  monkeypatch.setattr(carrot_external_stage, 'protected_data', lambda root: None)
  monkeypatch.setattr(nexo_n16_candidate_supervisor, 'DISK_MIN', 0)
  monkeypatch.setattr(nexo_n16_candidate_supervisor, 'DISK_FLOOR', 0)
  # Do not pretend an actual device is present. Test the transaction only.
  data = tmp_path / 'data'
  root = data / 'runtime'
  (root / 'updates').mkdir(parents=True)
  (root / 'cache').mkdir()
  (root / 'current').mkdir()
  (data / 'nexo-n16-candidate-research').mkdir(mode=0o700)
  (root / 'updates/nexo-ncm.json').write_text(json.dumps({'display_only': True, 'transport': 'ncm-tcp'}))
  bundle = tmp_path / 'private.n16'
  transfer.pack(directory, bundle, pin)
  return data, root, bundle


def test_intake_transaction(protected_fixture):
  data, root, bundle = protected_fixture
  result = transfer.receive(bundle, 'input-test', lambda: True, root, data)
  assert result['state'] == 'verified_private_candidates'
  assert result['gpu_build_authorized'] is False
  base = data / 'nexo-n16-candidate-research'
  assert [p.name for p in base.iterdir()] == ['input-test']
  assert (base / 'input-test/tactic-0111.onnx').read_bytes() == b'fixture operator'
  with pytest.raises(FileExistsError):
    transfer.receive(bundle, 'input-test', lambda: True, root, data)
  assert [p.name for p in base.iterdir()] == ['input-test']


def test_intake_corruption_leaves_no_published_folder(protected_fixture):
  data, root, bundle = protected_fixture
  raw = bundle.read_bytes()
  bundle.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
  with pytest.raises(ValueError, match='payload SHA256'):
    transfer.receive(bundle, 'input-test', lambda: True, root, data)
  assert not list((data / 'nexo-n16-candidate-research').iterdir())


def test_missing_provisioned_directory_is_not_created(protected_fixture):
  data, root, bundle = protected_fixture
  base = data / 'nexo-n16-candidate-research'
  base.rmdir()
  with pytest.raises(RuntimeError, match='not provisioned'):
    transfer.receive(bundle, 'input-test', lambda: True, root, data)
  assert not base.exists()


def test_read_only_bundle_audit(tmp_path, inventory):
  directory, pin, report = inventory
  bundle = tmp_path / 'private.n16'
  packed = transfer.pack(directory, bundle, pin)
  before = bundle.stat()
  names = set(tmp_path.iterdir())
  result = transfer.audit_bundle(bundle, pin)
  after = bundle.stat()
  assert result['state'] == 'verified_private_bundle'
  assert result['bundle_sha256'] == packed['bundle_sha256']
  assert result['bundle_sha256'] == hashlib.sha256(bundle.read_bytes()).hexdigest()
  assert result['inventory_sha256'] == pin
  assert result['bundle_bytes'] == before.st_size
  assert result['candidate_count'] == 1
  assert result['total_artifact_bytes'] == report['total_artifact_bytes']
  assert result['candidate_bytes_verified'] is True
  assert result['gpu_build_authorized'] is False
  assert result['production_activation_allowed'] is False
  assert set(tmp_path.iterdir()) == names
  assert (before.st_ino, before.st_mode, before.st_mtime_ns, before.st_ctime_ns) == (
    after.st_ino, after.st_mode, after.st_mtime_ns, after.st_ctime_ns)


def test_bundle_audit_rejects_wrong_pin_symlink_and_guard(tmp_path, inventory):
  directory, pin, _ = inventory
  bundle = tmp_path / 'private.n16'
  transfer.pack(directory, bundle, pin)
  with pytest.raises(ValueError, match='manifest SHA256 mismatch'):
    transfer.audit_bundle(bundle, '0' * 64)
  alias = tmp_path / 'alias'
  alias.symlink_to(bundle)
  with pytest.raises(OSError):
    transfer.audit_bundle(alias, pin)
  with pytest.raises(RuntimeError, match='guard lost'):
    transfer.audit_bundle(bundle, pin, check=lambda: False)


def test_bundle_audit_requires_final_guard(tmp_path, inventory):
  directory, pin, _ = inventory
  bundle = tmp_path / 'private.n16'
  transfer.pack(directory, bundle, pin)
  checks = iter((True, False))
  with pytest.raises(RuntimeError, match='guard lost'):
    transfer.audit_bundle(bundle, pin, check=lambda: next(checks))


def test_wrong_sender_digest_is_not_published(protected_fixture):
  data, root, bundle = protected_fixture
  base = data / 'nexo-n16-candidate-research'
  with pytest.raises(ValueError, match='whole bundle SHA256 mismatch'):
    transfer.receive(bundle, 'input-test', lambda: True, root, data,
                     expected_bundle_sha256='0' * 64)
  assert not list(base.iterdir())
  with pytest.raises(ValueError, match='Invalid expected bundle SHA256'):
    transfer.receive(bundle, 'input-test', lambda: True, root, data,
                     expected_bundle_sha256='bad')
  assert not list(base.iterdir())
  digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
  receipt = transfer.receive(bundle, 'input-test', lambda: True, root, data,
                             expected_bundle_sha256=digest)
  assert receipt['bundle_sha256'] == digest
  assert receipt['bundle_bytes'] == bundle.stat().st_size
