"""Upstream-first read-only comparison is not engine acceptance."""
import hashlib
import json

import pytest

from openpilot.tools.jetson import carrot_external_catalog as catalog
from openpilot.tools.jetson import carrot_external_native as native
from openpilot.tools.jetson import carrot_external_plan as plan
from openpilot.tools.jetson import nexo_n16_parser_memory as memory


def test_upstream_comparison_reuses_reviewed_source_without_activation(tmp_path, monkeypatch):
  monkeypatch.setattr(memory, 'host_fingerprint', lambda: {
    'machine': 'aarch64', 'system_packages': {
      'nvidia-l4t-core': '36.4.7-1', 'libnvinfer10': '10.3.0.30-1'}})
  monkeypatch.setattr(plan, 'inventory', lambda root: {'plans': [], 'deserialized': False})
  monkeypatch.setattr(native, 'source_digest', lambda root: native.SOURCE_DIGEST)
  row = catalog.upstream_comparison(tmp_path)
  assert row['descriptor_matches_catalog'] is True
  assert row['reviewed_native_source_matches'] is True
  assert all(row['runtime_package_matches'].values())
  assert row['descriptor_signature_verified_here'] is False
  assert row['hardware_compatibility_verified'] is False
  assert row['gpu_build_authorized'] is False
  assert row['production_activation_allowed'] is False
  assert row['recommended_order'][-1] == 'keep_split_research_as_fallback'


def test_mismatched_host_is_not_reported_as_compatible(tmp_path, monkeypatch):
  monkeypatch.setattr(memory, 'host_fingerprint', lambda: {
    'machine': 'x86_64', 'system_packages': {
      'nvidia-l4t-core': None, 'libnvinfer10': '10.10.0-1'}})
  monkeypatch.setattr(plan, 'inventory', lambda root: {'plans': []})
  monkeypatch.setattr(native, 'source_digest', lambda root: 'different')
  row = catalog.upstream_comparison(tmp_path)
  assert not any(row['runtime_package_matches'].values())
  assert row['reviewed_native_source_matches'] is False
  assert row['gpu_build_authorized'] is False


def test_history_preserves_memory_guard_and_model_identity(tmp_path):
  cache = tmp_path / 'cache'
  cache.mkdir()
  _, spec = catalog.candidate('light-speed-2')
  data = {'model_sha256': spec['sha256'], 'state': 'failed', 'phase': 'trt_build',
          'stop_reason': 'host_memory_guard', 'minimum_memory_available_bytes': (2 << 30) - 1,
          'builder_profile': {'upstream': native.UPSTREAM}}
  (cache / 'nexo-carrot-light-speed-2-native-140-result.json').write_text(json.dumps(data))
  (cache / 'nexo-carrot-light-speed-2-3-result.json').write_text(json.dumps({**data, 'model_sha256': 'other'}))
  (cache / 'nexo-carrot-light-speed-2-native-split-140-result.json').write_text(
    json.dumps({**data, 'minimum_memory_available_bytes': 3 << 30}))
  row = catalog.whole_build_history(tmp_path, spec)
  assert row['memory_guard_stops'] == 1
  assert row['native_memory_stop_observed'] is True
  assert row['oom_confirmed'] is False
  assert row['retry_authorized'] is False
  assert row['profiles']['3']['state'] == 'unconfirmed'


def test_producer_metadata_audit_never_claims_plan_verified(tmp_path):
  _, spec = catalog.candidate('light-speed-2')
  target = tmp_path / 'cache' / 'engines'
  target.mkdir(parents=True)
  p = target / 'sample.plan'
  p.write_bytes(b'not a real engine')
  meta = json.dumps({'backend': 'trt', 'spec': spec, 'fp16': True, 'strongly_typed': False,
                     'device': 'Orin-sm87', 'trt_version': '10.3.0'}).encode()
  p.with_suffix('.json').write_bytes(meta)
  proof = json.dumps({'model_sha256': spec['sha256'], 'patched_sha256': plan.PATCHED_SHA,
                      'producer_commit': native.UPSTREAM, 'metadata_sha256': hashlib.sha256(meta).hexdigest(),
                      'plan_sha256': 'a' * 64, 'plan_bytes': p.stat().st_size,
                      'runtime': {'device': 'Orin-sm87', 'trt_version': '10.3.0',
                                  'l4t_package': '36.4.7-1', 'device_model': 'Orin Nano Super',
                                  'multiprocessors': 8, 'device_memory_bytes': 7989993472,
                                  'cuda_runtime': 12090, 'cuda_driver': 12060}}).encode()
  p.with_suffix('.provenance.json').write_bytes(proof)
  pin = hashlib.sha256(proof).hexdigest()
  rel = str(p.relative_to(tmp_path))
  row = plan.audit_reviewed(tmp_path, spec, rel, pin)
  assert row['state'] == 'metadata_checked'
  assert row['deserialized'] is False
  assert row['plan_sha256_verified'] is False
  assert row['production_activation_allowed'] is False
  with pytest.raises(ValueError, match='digest mismatch'):
    plan.audit_reviewed(tmp_path, spec, rel, 'b' * 64)
  p.write_bytes(b'changed size')
  with pytest.raises(ValueError, match='size mismatch'):
    plan.audit_reviewed(tmp_path, spec, rel, pin)


def test_signed_runtime_manifest_exact_pin_and_tampering():
  from openpilot.tools.jetson import carrot_external_bundle as bundle
  _, spec = catalog.candidate('light-speed-2')
  manifest = bundle.manifest_for(spec)
  assert manifest['source_commit'] == native.UPSTREAM
  with pytest.raises(ValueError):
    bundle.verify_signature({**manifest, 'source_commit': 'a' * 40})
  with pytest.raises(ValueError):
    bundle.manifest_for({**spec, 'nbytes': 1})


def runtime_archive(rows):
  import io
  import tarfile
  raw = io.BytesIO()
  with tarfile.open(fileobj=raw, mode='w:gz') as archive:
    for name, payload in rows:
      data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
      item = tarfile.TarInfo(name)
      item.size = len(data)
      archive.addfile(item, io.BytesIO(data))
  raw.seek(0)
  return raw


def test_runtime_archive_inventory_never_loads_plan():
  from openpilot.tools.jetson import carrot_external_bundle as bundle
  _, spec = catalog.candidate('light-speed-2')
  manifest = bundle.manifest_for(spec)
  rows = [(bundle.SOURCE, native.UPSTREAM.encode()), (bundle.SELECTED, spec),
          (bundle.STORAGE, {'protected_storage_format': 1}), ('test/fake.plan', b'not executable')]
  result = bundle.inspect_archive(runtime_archive(rows), manifest, spec)
  assert result['plan_member_count'] == 1
  assert result['plan_members'][0]['load_authorized'] is False
  assert not result['extracted'] and not result['deserialized']
  assert not result['gpu_inference_verified'] and not result['production_activation_allowed']
  assert bundle.inspect_archive(runtime_archive(rows[:-1]), manifest, spec)['plan_member_count'] == 0
  for extra in [('../escape.plan', b'x'), (bundle.SOURCE, b'duplicate')]:
    with pytest.raises(ValueError, match='Unsafe or excessive'):
      bundle.inspect_archive(runtime_archive(rows + [extra]), manifest, spec)
  with pytest.raises(ValueError, match='model contract'):
    bundle.inspect_archive(runtime_archive([(bundle.SOURCE, native.UPSTREAM.encode()),
      (bundle.SELECTED, {'sha256': spec['sha256'], 'nbytes': spec['nbytes']}),
      (bundle.STORAGE, {'protected_storage_format': 1})]), manifest, spec)


def test_reset_evidence_does_not_assign_cause(tmp_path):
  assert catalog.reset_evidence(tmp_path)['available'] is False
  (tmp_path / 'console-ramoops-0').write_text(
    '[322.455118] nvgpu: PMU wait timeout expired.\n[322.456702] reboot: Restarting system\n')
  result = catalog.reset_evidence(tmp_path)
  assert result['gpu_pmu_timeout_observed'] and result['kernel_restart_observed']
  assert result['pmu_precedes_restart_in_console']
  assert result['reboot_cause_confirmed'] is False


def test_bundle_audit_requires_offroad_before_any_access(tmp_path):
  from openpilot.tools.jetson import carrot_external_bundle as bundle
  with pytest.raises(RuntimeError, match='Offroad'):
    bundle.audit_bundle(tmp_path, lambda: False, {})
