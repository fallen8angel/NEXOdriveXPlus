"""Read-only NCM telemetry and preflight regression coverage."""
import pytest

from openpilot.tools.jetson import carrot_external_split as split
from openpilot.tools.jetson import ncm_rx_diagnostics as diag
from openpilot.tools.jetson import protected_ncm as ncm


def test_aggregate_counter_is_not_physical_cause():
  base = {'sample_mono': 20., 'interface_index': 8, 'interval_s': 2.,
          'delta': {'rx_errors': 8, 'rx_packets': 130, 'rx_length_errors': 0,
                    'rx_crc_errors': 0, 'rx_frame_errors': 0, 'rx_fifo_errors': 0, 'rx_over_errors': 0}}
  result = ncm.error_observation(base)
  assert result['classification'] == 'rx_aggregate_only'
  assert result['delta'] == {'rx_errors': 8}
  assert result['root_cause_confirmed'] is False
  base['delta']['rx_crc_errors'] = 1
  assert ncm.error_observation(base)['classification'] == 'rx_subcounter_increase'
  del base['delta']['rx_crc_errors']
  assert ncm.error_observation(base)['classification'] == 'rx_subcounters_incomplete'
  assert ncm.error_observation({'delta': {'rx_errors': 0}}) is None


def test_usb_topology_reads_parent_devices(tmp_path):
  hub = tmp_path / '1-2'
  device = hub / '1-2.2'
  device.mkdir(parents=True)
  for node, vid, pid in ((hub, '0bda', '5489'), (device, '04d8', '1234')):
    for key, value in {'idVendor': vid, 'idProduct': pid, 'speed': '480'}.items():
      (node / key).write_text(value)
  chain = ncm.usb_topology(device)
  assert [r['idVendor'] for r in chain] == ['04d8', '0bda']
  assert all(r['speed'] == '480' for r in chain)


def test_driver_stats_are_allowlisted():
  raw = 'NIC statistics:\n  rx_ntbs: 123\n  rx_overhead: 4096\n  tx_reason_timeout: 3\n  unknown: 1\n  rx_errors: -2\n'
  assert diag.parse_driver_stats(raw) == {'rx_ntbs': 123, 'rx_overhead': 4096, 'tx_reason_timeout': 3}
  assert diag.parse_driver_stats('Operation not supported') == {}


def test_comma_snapshot_does_not_treat_missing_as_zero(tmp_path, monkeypatch):
  base = tmp_path / 'usb0'
  (base / 'statistics').mkdir(parents=True)
  (base / 'ifindex').write_text('11')
  (base / 'carrier').write_text('1')
  (base / 'statistics' / 'rx_errors').write_text('0')
  monkeypatch.setattr(ncm, 'NET', tmp_path)
  result = diag.snapshot('comma')
  assert result['state'] == 'incomplete'
  assert result['totals'] == {'rx_errors': 0}
  (base / 'statistics' / 'tx_dropped').write_text('101')
  assert diag.snapshot('comma')['totals'] == {'rx_errors': 0, 'tx_dropped': 101}


@pytest.mark.parametrize('fault', [None, 'rx_errors', 'tx_dropped', 'stale', 'gap', 'repeat', 'offroad', 'worker'])
def test_thirty_second_preflight(fault):
  now = [100.]
  evidence, report = {}, {}

  def clock():
    return now[0]

  def sleep(seconds):
    now[0] += seconds

  def check():
    elapsed = now[0] - 100.
    stamp = 100. + 2 * int(elapsed / 2)
    if fault == 'repeat':
      stamp = 100.
    if fault == 'stale' and elapsed >= 6:
      stamp = now[0] - 5.
    if fault == 'gap' and elapsed >= 4:
      stamp = 106.
    evidence.update(sampled_mono=now[0], counter_sample_mono=stamp,
                    counter_state='no_new_rx_errors', worker_pid=2 if fault == 'worker' and elapsed >= 6 else 1,
                    totals={'rx_errors': 480 + int(fault == 'rx_errors' and elapsed >= 6),
                            'rx_dropped': 0, 'tx_errors': 0,
                            'tx_dropped': int(fault == 'tx_dropped' and elapsed >= 6)})
    return not (fault == 'offroad' and elapsed >= 6)

  if fault is None:
    split.stable_link_preflight(check, evidence, report, clock=clock, sleep=sleep)
    proof = report['split_link_preflight']
    assert proof['state'] == 'passed'
    assert proof['observed_s'] == 30
    assert proof['distinct_samples'] == 16
  else:
    with pytest.raises(RuntimeError, match='stable link preflight'):
      split.stable_link_preflight(check, evidence, report, clock=clock, sleep=sleep)
    assert report['split_link_preflight']['state'] == 'blocked'
    assert report['stop_reason'] == 'display_link_guard'


def test_preflight_preserves_existing_guard_failure():
  report = {'stop_reason': 'display_link_guard'}
  def check():
    raise split.LinkGuardError('changed counters', {'changed_fields': ['rx_errors']})
  with pytest.raises(split.LinkGuardError):
    split.stable_link_preflight(check, {}, report)
  assert report['split_link_preflight']['state'] == 'blocked'
  assert report['split_link_preflight']['reason'] == 'guard_interrupted'
