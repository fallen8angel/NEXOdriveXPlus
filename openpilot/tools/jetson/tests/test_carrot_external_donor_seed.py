import hashlib
from pathlib import Path

import pytest

from openpilot.tools.jetson.carrot_external_donor_seed import (
  check_runtime, copy_verified, donor_directory, validate_proof,
)

MODEL = '1' * 64
PATCH = '2' * 64
BUILDER = '3' * 40
NAME = 'timing.trt10.3.0.Orin-sm87.cache'
DATA = b'fixture timing seed'
RUNTIME = {'device': 'Orin-sm87', 'trt_version': '10.3.0', 'device_model': 'Jetson Orin Nano',
           'l4t_package': '36.4.7-test', 'multiprocessors': 8, 'device_memory_bytes': 7990001664,
           'cuda_runtime': 12090, 'cuda_driver': 12060}
PROOF = {'format': 1, 'model_sha256': MODEL, 'patched_sha256': PATCH, 'builder_commit': BUILDER,
         'producer_commit': '4' * 40, 'fp16': True, 'strongly_typed': False, 'optimization_level': 3,
         'name': NAME, 'bytes': len(DATA), 'sha256': hashlib.sha256(DATA).hexdigest(), 'runtime': RUNTIME}


def validate(proof):
  return validate_proof(proof, model_sha=MODEL, patched_sha=PATCH, builder_commit=BUILDER,
                        name=NAME, max_bytes=32 << 20)


def test_verified_seed_copy_is_private(tmp_path):
  original = tmp_path / NAME
  original.write_bytes(DATA)
  target = tmp_path / 'private'
  receipt = validate(PROOF)
  check_runtime(receipt, RUNTIME)
  with original.open('rb') as source:
    copy_verified(source, target, receipt)
  assert original.read_bytes() == target.read_bytes() == DATA
  with original.open('rb') as source, pytest.raises(FileExistsError):
    copy_verified(source, target, receipt)
  assert target.read_bytes() == DATA


@pytest.mark.parametrize('key,value', [('model_sha256', '0'*64), ('patched_sha256', '0'*64),
  ('builder_commit', '0'*40), ('format', True), ('producer_commit', None), ('bytes', True), ('bytes', 33 << 20),
  ('sha256', 'bad'), ('fp16', False), ('strongly_typed', True), ('optimization_level', 0),
  ('runtime', {**RUNTIME, 'cuda_driver': False}), ('runtime', {**RUNTIME, 'device': 'wrong'})])
def test_incompatible_attestations_rejected(key, value):
  with pytest.raises(ValueError):
    validate({**PROOF, key: value})


@pytest.mark.parametrize('value', ['/tmp/donor', 'cache/engines', 'cache/engine-candidates/../engines',
                                    'cache/engine-candidates/a/b', 'cache/engine-candidates/.'])
def test_donor_path_restricted(value):
  with pytest.raises(ValueError):
    donor_directory(value)


def test_runtime_mismatch_and_hash_failure(tmp_path):
  assert donor_directory('cache/engine-candidates/donor-1') == Path('cache/engine-candidates/donor-1')
  receipt = validate(PROOF)
  with pytest.raises(ValueError, match='runtime mismatch'):
    check_runtime(receipt, {**RUNTIME, 'cuda_driver': 12090})
  src = tmp_path / 'bad'
  src.write_bytes(b'x' * len(DATA))
  dst = tmp_path / 'private'
  with src.open('rb') as source, pytest.raises(ValueError, match='SHA256'):
    copy_verified(source, dst, receipt)
  assert not dst.exists()
  assert src.read_bytes() == b'x' * len(DATA)
