"""Read-only audit checks; no model, GPU, or network is required."""
import json

from openpilot.tools.jetson import nexo_n16_upstream_audit as audit


def metric():
  return {'elements': 524288, 'outside_tolerance': 0, 'max_abs_error': 0.0, 'passed': True}


def write_receipt(root, stem, target, phase, extra):
  value = {'model_sha256': audit.MODEL_SHA, 'trace_targets': [target], 'phase': phase,
           'state': 'gpu_left_trace_complete', 'partition_cut': 360,
           'vehicle_control_enabled': False, 'production_activation_allowed': False,
           'production_engine_published': False, **extra}
  path = root / 'cache' / (stem + '-result.json')
  path.parent.mkdir(exist_ok=True)
  path.write_text(json.dumps(value))
  return path


def test_missing_evidence_is_not_approval(tmp_path):
  report = audit.audit(tmp_path)
  assert not report['vendor_sources_exact']
  assert not report['mixed_conv_two_case_rounding_exact']
  assert not report['mixed_norm_gpu_handoff_exact']
  assert not report['production_activation_allowed']
  assert not report['whole_model_parity_verified_by_this_audit']


def test_vendor_blob_and_read_only(tmp_path, monkeypatch):
  vendor = tmp_path / 'current' / audit.VENDOR
  vendor.mkdir(parents=True)
  path = vendor / 'onnx_patch.py'
  path.write_bytes(b'example')
  monkeypatch.setattr(audit, 'BLOBS', {'onnx_patch.py': audit.blob_id(b'example')})
  assert audit.audit(tmp_path)['vendor_sources_exact']
  path.write_bytes(b'changed')
  assert not audit.audit(tmp_path)['vendor_sources_exact']
  assert path.read_bytes() == b'changed'


def test_valid_isolated_evidence_does_not_promote_model(tmp_path):
  conv = {'isolated_conv_gpu': {'convmixed': {'cases': [
    {'case': i, 'gpu_vs_rounded_fp32_gpu': metric()} for i in (0, 1)]}}}
  norm = {'isolated_norm_gpu': {
    'convmixed': {'gpu_conv_vs_rounded_conv64': metric()},
    'normmixed': {'cases': {'gpu_conv': {'gpu_vs_cpu': metric(), 'gpu_vs_rounded_ref': metric()}}}}}
  path = write_receipt(tmp_path, 'nexo-n16-mixed-conv', 'conv-mixed',
                       'offline_gpu_isolated_conv_complete', conv)
  write_receipt(tmp_path, 'nexo-n16-isolated-layernorm', 'layernorm-isolated',
                'offline_gpu_isolated_norm_complete', norm)
  result = audit.audit(tmp_path)
  assert result['mixed_conv_two_case_rounding_exact']
  assert result['mixed_norm_gpu_handoff_exact']
  assert not result['whole_model_parity_verified_by_this_audit']
  assert not result['production_activation_allowed']
  value = json.loads(path.read_text())
  value['model_sha256'] = 'wrong'
  path.write_text(json.dumps(value))
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']


def test_reject_partial_and_oversized_evidence(tmp_path):
  path = write_receipt(tmp_path, 'nexo-n16-mixed-conv', 'conv-mixed',
                       'offline_gpu_isolated_conv_complete', {})
  assert not audit.audit(tmp_path)['mixed_conv_two_case_rounding_exact']
  path.write_bytes(b'x' * (audit.MAX_BYTES + 1))
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']
  path.unlink()
  path.symlink_to(tmp_path / 'missing')
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']


def test_metric_requires_exact_zero_not_just_tolerance():
  assert audit.exact(metric())
  assert not audit.exact({**metric(), 'max_abs_error': 0.001})
  assert not audit.exact({**metric(), 'outside_tolerance': False})


def test_deployment_reference_is_not_openpilot_reference(tmp_path, monkeypatch):
  release = tmp_path / 'current'
  vendor = release / audit.VENDOR
  vendor.mkdir(parents=True)
  (vendor / 'onnx_patch.py').write_bytes(b'pinned-jetson')
  monkeypatch.setattr(audit, 'BLOBS', {'onnx_patch.py': audit.blob_id(b'pinned-jetson')})
  monkeypatch.setattr(audit, 'OPENPILOT_BLOBS', {'onnx_patch.py': audit.blob_id(b'openpilot')})
  manifest = release / 'NEXO_RUNTIME.json'
  manifest.write_text(json.dumps({'carrot_commit': audit.PINNED_CARROT_COMMIT,
                                 'model': {'sha256': 'legacy-package-model'}}))
  report = audit.audit(tmp_path)
  assert report['vendor_sources_exact']
  assert report['vendor_reference_verified']
  assert not report['openpilot_reference_sources_exact']
  assert report['installed_package_model_sha256'] == 'legacy-package-model'
  assert report['experiment_model_sha256'] == audit.MODEL_SHA
  assert report['production_activation_allowed'] is False
  manifest.write_text(json.dumps({'carrot_commit': 'other-commit'}))
  report = audit.audit(tmp_path)
  assert report['vendor_sources_exact']
  assert not report['vendor_reference_verified']
  (vendor / 'onnx_patch.py').write_bytes(b'openpilot')
  report = audit.audit(tmp_path)
  assert not report['vendor_sources_exact']
  assert report['openpilot_reference_sources_exact']
  assert not report['vendor_reference_verified']


def test_malformed_manifest_does_not_confirm_provenance(tmp_path):
  release = tmp_path / 'current'
  release.mkdir()
  path = release / 'NEXO_RUNTIME.json'
  for invalid in ('not JSON', '[]', '{"model": []}'):
    path.write_text(invalid)
    report = audit.audit(tmp_path)
    assert not report['vendor_reference_verified']
    assert report['installed_package_model_sha256'] is None
