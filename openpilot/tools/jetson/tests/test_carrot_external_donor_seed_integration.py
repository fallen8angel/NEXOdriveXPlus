"""Exercise donor intake using the existing protected DATA file helpers."""
import hashlib
import json

import pytest

from openpilot.tools.jetson import carrot_external_native as native, carrot_external_plan as plan, carrot_external_timing as timing
from openpilot.tools.jetson.carrot_external_donor_seed import snapshot_donor_seed
from openpilot.tools.jetson.carrot_external_trial import trial_spec
from openpilot.tools.jetson.nexo_n16_trt_trial import trial


@pytest.mark.parametrize('fault', [None, 'bad_pin', 'changed_seed', 'seed_link', 'parent_link', 'manifest_link'])
def test_protected_donor_snapshot(tmp_path, fault):
  spec = trial_spec()[1]
  relative = 'cache/engine-candidates/donor-1'
  folder = tmp_path / relative
  folder.mkdir(parents=True)
  stage = tmp_path / 'scratch'
  stage.mkdir()
  data = b'reviewed fixture timing bytes'
  runtime = {'device': 'Orin-sm87', 'trt_version': '10.3.0', 'device_model': 'Jetson Orin Nano',
             'l4t_package': '36.4.7-fixture', 'multiprocessors': 8, 'device_memory_bytes': 7990001664,
             'cuda_runtime': 12090, 'cuda_driver': 12060}
  manifest = {'format': 1, 'model_sha256': spec['sha256'], 'patched_sha256': plan.PATCHED_SHA,
              'builder_commit': native.UPSTREAM, 'producer_commit': '1' * 40,
              'fp16': True, 'strongly_typed': False, 'optimization_level': 3,
              'name': timing.NAME, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
              'runtime': runtime}
  proof = json.dumps(manifest).encode()
  seed = folder / timing.NAME
  seed.write_bytes(data)
  manifest_path = folder / 'timing-provenance.json'
  manifest_path.write_bytes(proof)
  pin = hashlib.sha256(proof).hexdigest()
  if fault == 'bad_pin':
    pin = '0' * 64
  if fault == 'changed_seed':
    seed.write_bytes(b'x' * len(data))
  if fault == 'seed_link':
    seed.rename(tmp_path / 'external-seed')
    seed.symlink_to(tmp_path / 'external-seed')
  if fault == 'manifest_link':
    manifest_path.rename(tmp_path / 'external-proof')
    manifest_path.symlink_to(tmp_path / 'external-proof')
  if fault == 'parent_link':
    folder.rename(tmp_path / 'external-donor')
    folder.symlink_to(tmp_path / 'external-donor')
  if fault:
    with pytest.raises((ValueError, OSError)):
      snapshot_donor_seed(tmp_path, stage, relative, pin, spec)
    assert not (stage / timing.NAME).exists()
    assert not (stage / 'timing-seed.json').exists()
  else:
    receipt = snapshot_donor_seed(tmp_path, stage, relative, pin, spec)
    assert receipt['origin'] == 'independent_donor' and receipt['runtime'] == runtime
    assert receipt['accepted'] is False
    assert seed.read_bytes() == (stage / timing.NAME).read_bytes() == data
    assert not (tmp_path / 'cache/engines').exists()


@pytest.mark.parametrize('mode,frames,donor', [
  (None, 140, ('cache/engine-candidates/donor', '1' * 64)),
  ('native-seeded', 3, ('cache/engine-candidates/donor', '1' * 64)),
  ('native-seeded', 140, ('cache/engines', '1' * 64)),
  ('native-seeded', 140, ('cache/engine-candidates/donor', 'not-a-pin')),
])
def test_donor_rejects_wrong_trial_before_guard(mode, frames, donor):
  def guard():
    pytest.fail('Invalid donor selection must not start preflight')
  with pytest.raises(ValueError):
    trial(guard, external_frames=frames, external_cache_mode=mode, external_donor_seed=donor)
