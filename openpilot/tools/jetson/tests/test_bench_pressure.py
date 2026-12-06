"""Bench evidence must not mistake missing/stale observations for proof."""
import json

from openpilot.tools.jetson import bench_pressure as bench


def test_record_rejects_stale_future_and_symlink(tmp_path):
  path = tmp_path / 'status.json'
  path.write_text(json.dumps({'updated': 10, 'state': 'ready'}))
  assert bench.record(path, ('state',), 11, 8)['state'] == 'ready'
  assert bench.record(path, ('state',), 18, 8) == {'quality': 'stale', 'age_s': 8}
  assert bench.record(path, ('state',), 9, 8)['quality'] == 'unconfirmed'
  alias = tmp_path / 'alias'
  alias.symlink_to(path)
  assert bench.record(alias, ('state',), 11, 8)['quality'] == 'unavailable'
  path.write_bytes(b'x' * (bench.MAX_RECORD + 1))
  assert bench.record(path, ('state',), 11, 8)['quality'] == 'unavailable'


def test_memory_and_summary_require_complete_fresh_samples(tmp_path):
  run, hud = tmp_path / 'run', tmp_path / 'hud'
  run.mkdir()
  hud.mkdir()
  mem = tmp_path / 'meminfo'
  mem.write_text('MemAvailable: 6815744 kB\nShmem: 2000 kB\n')
  def write(path, **fields):
    path.write_text(json.dumps({'updated': 10, **fields}))
  write(run / 'nexo-apt-pressure.json', state='reclaimed', removed_bytes=300 * 1024**2)
  write(run / 'nexo-ncm-status.json', state='ready', carrier_loss_observations=1,
        interface_changes=0, ready_recoveries=2)
  write(hud / 'ncm-display.json', transport='ncm-tcp', inference_enabled=False)
  first = bench.sample(run, hud, mem, now=11)
  last = bench.sample(run, hud, mem, now=12)
  result = bench.summarize([first, last])
  assert result['all_samples_at_or_above_reserve']
  assert result['all_samples_ncm_ready']
  assert result['all_samples_display_inference_off']
  assert result['apt_observed_states'] == ['reclaimed']
  assert result['ncm_counter_delta']['carrier_loss_observations'] == 0
  assert result['physical_hud_verified'] is False
  assert result['ai_admission_verified'] is False
  mem.unlink()
  missing = bench.sample(run, hud, mem, now=20)
  result = bench.summarize([first, missing])
  assert not result['all_samples_at_or_above_reserve']
  assert not result['all_samples_ncm_ready']
  assert not result['all_samples_display_inference_off']
  assert result['ncm_counter_delta']['carrier_loss_observations'] is None


def test_counter_reset_never_reports_negative_delta():
  def row(value):
    return {'memory_bytes': {}, 'apt': {'quality': 'unavailable'}, 'display': {},
            'ncm': {'carrier_loss_observations': value}}
  assert bench.summarize([row(3), row(0), row(4)])['ncm_counter_delta']['carrier_loss_observations'] is None
  assert bench.summarize([])['all_samples_at_or_above_reserve'] is False


def test_driver_delta_does_not_compare_renamed_or_reset_counters():
  first = {'quality': 'verified', 'role': 'jetson', 'interface': 'enx1', 'ifindex': 4,
           'mono_s': 10., 'totals': {'rx_errors': 10, 'rx_packets': 200},
           'driver_counters': {'rx_ntbs': 100}}
  last = {**first, 'mono_s': 20., 'totals': {'rx_errors': 15, 'rx_packets': 2},
          'driver_counters': {'rx_ntbs': 120}}
  delta = bench.driver_delta(first, last)
  assert delta['elapsed_s'] == 10.
  assert delta['totals'] == {'rx_errors': 5}
  assert delta['totals_reset'] == ['rx_packets']
  assert delta['driver_counters'] == {'rx_ntbs': 20}
  assert bench.driver_delta(first, {**last, 'ifindex': 5}) == {'quality': 'unconfirmed'}
  assert bench.driver_delta(first, {'quality': 'unavailable'}) == {'quality': 'unconfirmed'}


def test_bench_reports_missing_display_evidence_without_claiming_inference_on():
  def row(display):
    return {'memory_bytes': {}, 'apt': {'quality': 'unavailable'}, 'display': display,
            'ncm': {}, 'hud': {'quality': 'fresh', 'state': 'waiting_data', 'input_requested': False}}
  result = bench.summarize([row({'quality': 'unconfirmed'}),
                           row({'quality': 'fresh', 'state': 'connected', 'inference_enabled': False})])
  assert not result['all_samples_display_inference_off']
  assert result['display_connected_samples'] == 1
  assert result['display_sample_quality']['unconfirmed'] == 1
  assert result['display_inference_on_samples'] == 0
  assert result['renderer_waiting_without_input_samples'] == 2
