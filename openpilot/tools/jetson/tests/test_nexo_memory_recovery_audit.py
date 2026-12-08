from openpilot.tools.jetson.nexo_memory_recovery_audit import (
  number, parse_client_total, parse_meminfo, read_bounded, snapshot,
)


def test_meminfo_and_client_total_units():
  assert parse_meminfo('MemAvailable: 1024 kB\nCmaFree: 0 kB\nCached: 7 MB\n') == {
    'MemAvailable_bytes': 1048576, 'CmaFree_bytes': 0}
  assert parse_client_total('user Xorg 1389 19800K\ntotal 19800K\n') == 19800 * 1024
  assert parse_client_total('total 1K\ntotal 2K') is None
  assert parse_client_total('total 1M') is None


def test_bounded_invalid_and_missing_reads(tmp_path):
  path = tmp_path / 'value'
  assert number(path) is None
  path.write_bytes(b'1' * 129)
  assert number(path) is None
  path.write_bytes(b'\xff')
  assert read_bounded(path) is None
  path.write_text('-1')
  assert number(path) is None
  path.write_text('0\n')
  assert number(path) == 0


def test_snapshot_missing_does_not_claim_zero_or_cause(tmp_path):
  result = snapshot(tmp_path, tmp_path, tmp_path)
  assert result['meminfo_bytes'] == {}
  assert result['nvmap_client_total_bytes'] is None
  assert result['nvmap_configured_pool_pages'] is None
  assert all(value is None for value in result['nvmap_pool_raw'].values())
  assert result['boot_id'] is None
  assert not result['nvmap_pool_occupancy_verified']
  assert not result['root_cause_confirmed']


def test_snapshot_keeps_pool_counters_separate(tmp_path):
  proc, debug, params = (tmp_path / name for name in ('proc', 'debug', 'params'))
  proc.mkdir()
  params.mkdir()
  (debug / 'pagepool').mkdir(parents=True)
  (debug / 'iovmm').mkdir()
  (proc / 'meminfo').write_text('MemAvailable: 6000000 kB\n')
  (params / 'pool_size').write_text('243835\n')
  (debug / 'pagepool/page_pool_available_pages').write_text('123\n')
  (debug / 'pagepool/page_pool_pages_to_zero').write_text('0\n')
  (debug / 'iovmm/clients').write_text('total 19800K\n')
  result = snapshot(proc, debug, params)
  assert result['nvmap_configured_pool_pages'] == 243835
  assert result['nvmap_pool_raw']['page_pool_available_pages'] == 123
  assert result['nvmap_pool_raw']['page_pool_pages_to_zero'] == 0
  assert result['nvmap_pool_raw']['page_pool_available_big_pages'] is None
  assert result['nvmap_client_total_bytes'] == 19800 * 1024
  assert not result['nvmap_pool_occupancy_verified']
  assert (params / 'pool_size').read_text() == '243835\n'
