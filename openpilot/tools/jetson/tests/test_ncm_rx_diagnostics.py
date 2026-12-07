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


def sample(host, stamp, rx, tx, **extra):
  return {'state': 'observed', 'host': host, 'boot_id': 'a' * 36,
          'interface': 'usb0' if host == 'comma' else 'enx1234', 'interface_index': 4,
          'carrier': '1', 'sample_mono': stamp, 'totals': {'rx_errors': rx, 'tx_dropped': tx}, **extra}


def test_paired_counter_deltas_do_not_require_common_clock_or_assert_cause():
  before = {'comma': sample('comma', 1000, 0, 134), 'jetson': sample('jetson', 30, 4228, 0)}
  after = {'comma': sample('comma', 1002, 0, 136), 'jetson': sample('jetson', 32, 4253, 0)}
  row = diag.paired_interval(before, after)
  assert row['relation'] == 'both_increased'
  assert row['comma']['delta']['tx_dropped'] == 2
  assert row['jetson']['delta']['rx_errors'] == 25
  assert row['root_cause_confirmed'] is False
  assert row['packet_loss_rate_verified'] is False
  after['comma']['totals']['tx_dropped'] = 134
  assert diag.paired_interval(before, after)['relation'] == 'jetson_rx_error_only'
  after['comma']['boot_id'] = 'b' * 36
  assert diag.paired_interval(before, after)['relation'] == 'not_comparable'


def test_counter_deltas_reject_reset_gap_and_device_change():
  before = sample('jetson', 30, 4228, 0, usb_device='first')
  assert diag.counter_delta(before, sample('jetson', 32, 1, 0, usb_device='first'))['state'] == 'counter_reset'
  assert diag.counter_delta(before, sample('jetson', 32, 4253, 0, usb_device='second'))['state'] == 'not_comparable'
  assert diag.counter_delta(before, sample('jetson', 90, 4253, 0, usb_device='first'))['state'] == 'not_comparable'
  after = sample('jetson', 32, 4253, 0, usb_device='first')
  del after['totals']['tx_dropped']
  assert diag.counter_delta(before, after)['state'] == 'incomplete'


def test_quality_summary_does_not_confuse_carrier_with_data_integrity(monkeypatch):
  monkeypatch.setattr(diag.time, 'monotonic', lambda: 100.)
  receipt = {'state': 'ready', 'carrier': '1', 'data_counters': {
    'state': 'rx_errors_increasing', 'sample_mono': 98., 'usb_parameters': {'speed': '480'}},
    'boot_wait_observed_s': {'waiting_usb': 32.7}, 'carrier_loss_observations': 1,
    'data_error_history': [{'delta': {'rx_errors': 25}}, {'delta': {'rx_errors': 2}}]}
  row = diag.quality_summary(receipt)
  assert row['state'] == 'degraded'
  assert row['recent_rx_error_delta_sum'] == 27
  assert row['startup_wait_observed_s'] == 32.7
  assert row['root_cause_confirmed'] is False
  receipt['data_counters']['sample_mono'] = 80.
  assert diag.quality_summary(receipt)['state'] == 'unconfirmed'


def test_paired_observation_stops_without_verified_offroad(monkeypatch):
  monkeypatch.setattr(diag, 'comma_sample', lambda *_: {'offroad_allowed': False})
  monkeypatch.setattr(diag, 'snapshot', lambda *_a, **_k: pytest.fail('should not sample'))
  row = diag.paired_observation('comma@192.168.100.127')
  assert row['state'] == 'blocked'
  assert row['samples'] == []
  with pytest.raises(ValueError):
    diag.paired_observation('comma@192.168.100.127', samples=100)


def test_remote_script_compiles_and_does_not_modify_settings():
  compile(diag.COMMA_SAMPLE, '<remote-read-only>', 'exec')
  assert '.lstat()' in diag.COMMA_SAMPLE
  assert '.write_text(' not in diag.COMMA_SAMPLE


def test_session_health_never_confuses_reconnected_with_stable():
  network = {'state': 'ready', 'carrier': '1', 'updated': 169.,
             'data_counters': {'state': 'rx_errors_increasing', 'sample_mono': 169.}}
  display = {'state': 'connected', 'updated': 169.8, 'transport': 'ncm-tcp',
             'connection_anomalies': 22, 'transport_recoveries': 22,
             'source_state': {'reason': 'snapshot_producer_stalled'},
             'diagnostic_events': [
               {'at': 164., 'state': 'retrying', 'previous': 'connected',
                'error': 'NCM display idle timeout', 'usb_link': {'carrier': '1'}},
               {'at': 158., 'state': 'retrying', 'previous': 'connected',
                'error': 'NCM receive failed: Connection reset by peer'},
               {'at': 100., 'state': 'retrying', 'previous': 'connected',
                'error': 'old fault'},
               {'at': 180., 'state': 'retrying', 'previous': 'connected',
                'error': 'future fault'}]}
  row = diag.session_health(network, display, now=170.)
  assert row['state'] == 'degraded'
  assert row['recent_retry_count'] == 2
  assert row['rx_error_increase'] is True
  assert row['producer_stall_reported'] is True
  assert row['root_cause_confirmed'] is False
  assert diag.session_health(network, display, now=180.)['state'] == 'unconfirmed'
  network['data_counters']['state'] = 'no_new_rx_errors'
  display['diagnostic_events'] = []
  display['source_state'] = {}
  assert diag.session_health(network, display, now=170.)['state'] == 'observed_without_recent_fault'
  network['carrier'] = '0'
  assert diag.session_health(network, display, now=170.)['state'] == 'link_unavailable'


def test_version_mismatch_is_not_root_cause():
  assert diag.version_relation('a'*40, 'a'*40)['state'] == 'match'
  row = diag.version_relation('a'*40, 'b'*40)
  assert row['state'] == 'mismatch'
  assert row['root_cause_confirmed'] is False
  assert diag.version_relation(None, 'b'*40)['state'] == 'unconfirmed'
  assert diag.version_relation('x'*40, 'x'*40)['state'] == 'unconfirmed'
  assert 'USB_ICL/force_active' in diag.COMMA_SAMPLE
  assert '.write_text(' not in diag.COMMA_SAMPLE
