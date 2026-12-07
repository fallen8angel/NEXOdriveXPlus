"""Upstream-first read-only comparison is not engine acceptance."""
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
