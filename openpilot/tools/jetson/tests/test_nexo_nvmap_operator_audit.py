import pytest

from openpilot.tools.jetson.nexo_nvmap_operator_audit import combine, parse_capture

BOOT = '12345678-1234-1234-1234-123456789abc'
BASE = f'boot_before={BOOT}\npage_size=4096\nboot_after={BOOT}\n'.encode()
LOCAL = {'boot_id': BOOT, 'nvmap_configured_pool_pages': 243835}


def test_observed_counts_are_not_total_occupancy():
  data = parse_capture(BASE + b'page_pool_available_pages=35\npage_pool_pages_to_zero=0\n'
                       b'page_pool_available_big_pages=2\npage_pool_big_page_size=65536\n'
                       b'client_total_kib=19800\n')
  report = combine(LOCAL, data, 4096)
  assert report['configured_capacity_bytes'] == 243835 * 4096
  assert report['available_base_page_bytes'] == 35 * 4096
  assert report['pending_zero_base_page_bytes'] == 0
  assert report['operator_client_total_bytes'] == 19800 * 1024
  assert report['operator_pool_raw']['page_pool_available_big_pages'] == 2
  assert not report['nvmap_pool_occupancy_verified']
  assert not report['root_cause_confirmed']
  assert not report['operator_capture_authenticated']


def test_missing_values_remain_unknown():
  report = combine(LOCAL, parse_capture(BASE + b'client_total_kib=unavailable\n'), 4096)
  assert report['operator_client_total_bytes'] is None
  assert report['available_base_page_bytes'] is None
  assert report['pending_zero_base_page_bytes'] is None
  assert len(report['operator_missing_pool_fields']) == 10


@pytest.mark.parametrize('suffix', [b'page_size=4096\n', b'unknown=1\n', b'client_total_kib=-1\n',
                                    b'client_total_kib=18446744073709551616\n', b'\xff', b'x' * 4097])
def test_bad_operator_capture_rejected(suffix):
  with pytest.raises(ValueError):
    parse_capture(BASE + suffix)


def test_reboot_and_page_size_mismatch_rejected():
  data = parse_capture(BASE)
  with pytest.raises(ValueError):
    combine(dict(LOCAL, boot_id='other'), data, 4096)
  with pytest.raises(ValueError):
    combine(LOCAL, data, 16384)
  with pytest.raises(ValueError):
    combine(LOCAL, dict(data, boot_after='other'), 4096)


def test_missing_identity_rejected():
  with pytest.raises(ValueError):
    parse_capture(b'page_size=4096\n')
