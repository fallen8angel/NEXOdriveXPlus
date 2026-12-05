import pytest

from openpilot.tools.jetson import comma_research_audit as audit


def test_pss_checkpoint(tmp_path):
  p = tmp_path / '42'
  p.mkdir()
  (p / 'smaps_rollup').write_text('Pss: 123 kB\nPss_Anon: 100 kB\nPss_Shmem: 12 kB\nPss_File: 11 kB\n')
  assert audit.pss_snapshot(42, tmp_path) == {
    'available': True, 'Pss_bytes': 123 * 1024, 'Pss_Anon_bytes': 100 * 1024,
    'Pss_Shmem_bytes': 12 * 1024, 'Pss_File_bytes': 11 * 1024}
  assert audit.pss_snapshot(43, tmp_path)['available'] is False
  assert audit.pss_snapshot(-1, tmp_path)['available'] is False
  (p / 'smaps_rollup').write_bytes(b'x' * 16385)
  assert audit.pss_snapshot(42, tmp_path)['available'] is False


def test_static_inventory_never_claims_gpu_execution(tmp_path, monkeypatch):
  monkeypatch.setattr(audit, 'installed_package', lambda name: {'version': 'test'} if name == 'tinygrad' else None)
  (tmp_path / 'meminfo').write_text('MemAvailable: 1234 kB\nShmem: 456 kB\n')
  (tmp_path / 'nvmap').touch()
  report = audit.platform_inventory(tmp_path, tmp_path)
  assert report['memory']['MemAvailable_bytes'] == 1234 * 1024
  assert report['memory']['Shmem_bytes'] == 456 * 1024
  assert report['gpu_device_nodes'] == ['nvmap']
  assert report['jetson_cuda_compatible'] is None
  assert report['candidate']['sha256'] == audit.COMMA_SHA
  assert report['candidate']['onnx_contract_verified'] is False
  assert report['gpu_inference_verified'] is False
  assert report['production_activation_allowed'] is False


def test_historical_comparison():
  def record(mode, rss, available, cma):
    return {'model_sha256': audit.LIGHT2_SHA, 'cache_mode': mode, 'state': 'failed',
            'stop_reason': 'host_memory_guard', 'maximum_builder_rss_bytes_sampled': rss,
            'minimum_memory_available_bytes': available, 'elapsed_s': 84.0,
            'phase_memory': {'trt_build': {'minimum_cmafree_bytes': cma}}}
  before = record('native', 4990619648, 2144518144, 0)
  after = record('native-split', 4322332672, 2096230400, 6758400)
  rows = {'native-140': before, 'native-split-140': after}
  result = audit.compare_saved_light2(rows)
  assert result['split_minus_native']['peak_builder_rss_bytes'] == -668286976
  assert result['split_minus_native']['min_available_bytes'] == -48287744
  assert result['split_minus_native']['min_cma_bytes'] == 6758400
  assert result['backend_speedup_proven'] is False
  after['model_sha256'] = 'wrong'
  assert not audit.compare_saved_light2(rows)['split_minus_native']
  after['model_sha256'] = audit.LIGHT2_SHA
  after['elapsed_s'] = float('nan')
  assert audit.compare_saved_light2(rows)['records']['native-split-140']['elapsed_s'] is None


def test_inspect_rejects_lfs_pointer_and_symlink(tmp_path):
  path = tmp_path / 'candidate.onnx'
  path.write_text('version https://git-lfs.github.com/spec/v1')
  with pytest.raises(ValueError):
    audit.inspect_comma_model(path)
  link = tmp_path / 'link.onnx'
  link.symlink_to(path)
  with pytest.raises(ValueError):
    audit.inspect_comma_model(link)
