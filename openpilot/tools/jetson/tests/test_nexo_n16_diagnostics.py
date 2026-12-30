"""Pure-Python tests for N16 shared-memory and HUD fail-closed integration."""
import json

import pytest

from openpilot.tools.jetson.nexo_n16_diagnostics import (
  Timeline, assess_feasibility, classify_trial, hud_observer_contract, meminfo_bytes,
  proc_memory_bytes, read_report, save_json, summary,
)
from openpilot.tools.jetson.nexo_n16_hud_observer import summarize_raw_model_output


def test_meminfo_is_bytes_and_missing_fields_stay_unknown(tmp_path):
  p = tmp_path / 'meminfo'
  p.write_text('MemTotal: 7802712 kB\nMemAvailable: 6622072 kB\nCmaFree: 206008 kB\nSwapFree: 22 kB\n')
  value = meminfo_bytes(p)
  assert value['MemAvailable_bytes'] == 6622072 * 1024
  assert value['CmaFree_bytes'] == 206008 * 1024
  assert 'cuda_peak_bytes' not in value


def test_process_tree_is_bounded_and_read_only(tmp_path):
  p = tmp_path / 'proc'
  for pid, children, rss in ((123, '124', 10), (124, '', 20)):
    directory = p / str(pid) / 'task' / str(pid)
    directory.mkdir(parents=True)
    (directory / 'children').write_text(children)
    (p / str(pid) / 'status').write_text(f'VmRSS:\t{rss} kB\nVmHWM:\t{rss} kB\nVmSwap:\t0 kB\n')
  got = proc_memory_bytes(123, p)
  assert got['worker_processes_observed'] == 2
  assert got['worker_rss_bytes'] == 30 * 1024
  assert got['worker_rss_highwater_sum_bytes'] == 30 * 1024


def test_timeline_bounded_and_low_water_mark():
  value = Timeline(limit=3)
  for i in range(7):
    value.record({'MemAvailable_bytes': 9_000 - i * 1000, 'worker_rss_bytes': i * 200}, 'tensorrt_build')
  result = value.export()
  assert result['samples_taken'] == 7
  assert len(result['samples']) == 3
  assert result['minimum_memavailable_bytes'] == 3000
  assert result['maximum_worker_rss_bytes'] == 1200
  assert result['cuda_memory_peak_verified'] is False
  with pytest.raises(ValueError):
    Timeline(limit=9999)


@pytest.mark.parametrize('trial,expected', [
  ({}, 'no_verified_gpu_inference'),
  ({'state': 'failed', 'error': 'N16 trial memory reserve below 2 GiB'}, 'host_memory_guard'),
  ({'state': 'failed', 'error': 'Cuda Runtime (out of memory)'}, 'cuda_allocation_failed'),
  ({'state': 'failed', 'error': 'build returned no engine'}, 'engine_build_or_validation_failed'),
  ({'state': 'passed', 'gpu_inference_verified': True}, 'synthetic_only'),
  ({'state': 'cpu_parity_failed', 'cpu_numerical_parity_verified': False}, 'cpu_numerical_parity_failed'),
  ({'state': 'boundary_diagnosis_complete'}, 'cpu_boundary_diagnosis_only'),
])
def test_trial_diagnosis_cannot_approve_production(trial, expected):
  result = classify_trial(trial)
  assert result['diagnosis_code'] == expected
  assert result['production_activation_allowed'] is False
  assert result['repeat_same_build_recommended'] is False


def test_hud_observer_never_renders_even_for_synthetic_gpu_success():
  values = hud_observer_contract({'state': 'passed', 'gpu_inference_verified': True},
                                 numerical_accuracy_verified=True,
                                 camera_geometry_verified=True,
                                 live_camera_verified=True)
  assert values['renderable_objects'] == []
  assert values['physical_hud_feed_enabled'] is False
  assert values['vehicle_control_enabled'] is False
  assert values['traffic_lights_available_from_n16_contract'] is False
  incomplete = hud_observer_contract({'state': 'failed'})
  assert len(incomplete['blockers']) == 4


def test_read_only_status_files_include_offline_hud_and_timeline(tmp_path):
  result = tmp_path / 'result.json'
  timeline = tmp_path / 'memory.json'
  save_json(result, {'state': 'failed', 'phase': 'tensorrt_build'})
  save_json(timeline, {'samples': [{'MemAvailable_bytes': 123}]})
  out = summary(result, timeline)
  assert out['diagnosis']['production_activation_allowed'] is False
  assert out['hud_observer']['physical_hud_feed_enabled'] is False
  assert len(out['memory_timeline']['samples']) == 1
  assert read_report(result)['state'] == 'failed'


def test_refuse_symlinked_status_destination(tmp_path):
  target = tmp_path / 'target'
  target.write_text('unmodified')
  link = tmp_path / 'status'
  link.symlink_to(target)
  with pytest.raises(ValueError):
    save_json(link, {'change': True})
  assert target.read_text() == 'unmodified'


def test_offline_raw_hud_vectors_are_never_projected():
  output = summarize_raw_model_output([0.0] * 18580, source='synthetic')
  assert output['external_hud_render_allowed'] is False
  assert output['controls_allowed'] is False
  assert output['renderable_objects'] == []
  assert output['traffic_lights_detected'] is None
  assert set(output['raw_output_sections']) == {
    'lane_lines', 'road_edges', 'lead', 'lead_prob', 'plan'
  }
  assert all(x['all_values_finite'] for x in output['raw_output_sections'].values())
  with pytest.raises(ValueError):
    summarize_raw_model_output([0.0] * 18)
  with pytest.raises(ValueError):
    summarize_raw_model_output([0.0] * 18580, source='onroad_live')


def test_nonfinite_raw_values_are_not_inferred_as_vehicles():
  output = [0.0] * 18580
  output[1907] = float('nan')
  result = summarize_raw_model_output(output)
  assert result['raw_output_sections']['lead']['all_values_finite'] is False
  assert result['renderable_objects'] == []


def test_n16_feasibility_reports_observed_headroom_without_claiming_cuda_peak():
  receipt = assess_feasibility(
    {'state': 'failed', 'phase': 'tensorrt_build',
     'error': 'N16 trial memory reserve below 2 GiB',
     'available_memory': 6763393024},
    {'minimum_memavailable_bytes': 2115321856})
  assert receipt['observed_available_memory_drop_bytes'] == 4648071168
  assert receipt['peak_cuda_allocation_bytes_measured'] is None
  assert receipt['engine_created_and_loaded'] is False
  assert receipt['production_vehicle_approved'] is False


def test_7000_n16_management_status_cannot_activate_hud(tmp_path):
  from openpilot.tools.jetson.manage import n16_trial_status
  cache = tmp_path / 'cache'
  cache.mkdir()
  (cache / 'nexo-n16-trial-result.json').write_text(json.dumps({
    'state': 'passed', 'phase': 'synthetic_inference',
    'gpu_inference_verified': True, 'split_builder': True,
    'hud_observer': {'physical_hud_feed_enabled': True},
  }))
  (cache / 'nexo-n16-trial-memory.json').write_text(json.dumps({
    'samples_taken': 3, 'minimum_memavailable_bytes': 2400000000,
    'samples': [{'MemAvailable_bytes': 2400000000}],
  }))
  status = n16_trial_status(tmp_path)
  assert status['ok'] is True and status['read_only'] is True
  assert status['trial']['gpu_inference_verified'] is True
  assert status['hud_observer']['physical_hud_feed_enabled'] is False
  assert status['hud_observer']['renderable_objects'] == []
  assert status['diagnosis']['production_activation_allowed'] is False
  assert len(status['memory']['recent_samples']) == 1


def _fake_proc(proc, pid, ppid, group, session, rss, children=''):
  entry = proc / str(pid)
  task = entry / 'task' / str(pid)
  task.mkdir(parents=True)
  (task / 'children').write_text(children)
  (entry / 'stat').write_text(f'{pid} (test name ) with parens) S {ppid} {group} {session} 0 0 0')
  (entry / 'status').write_text(f'VmRSS: {rss} kB\nVmHWM: {rss + 1} kB\nVmSwap: 0 kB\n')


def test_isolated_group_sampling_recovers_missing_builder_and_excludes_other_session(tmp_path):
  proc = tmp_path / 'proc'
  _fake_proc(proc, 123, 10, 123, 123, 20)  # task/children omitted builder
  _fake_proc(proc, 124, 123, 123, 123, 4096)
  with (proc / '124/status').open('a') as builder:
    builder.write('RssAnon: 3500 kB\nRssFile: 496 kB\nRssShmem: 100 kB\n')
  _fake_proc(proc, 125, 1, 123, 123, 100)  # reparented child
  _fake_proc(proc, 456, 10, 456, 456, 8192)
  result = proc_memory_bytes(123, proc, isolated_group=True, expected_builder_pid=124)
  assert result['worker_group_scan_complete'] is True
  assert result['worker_processes_observed'] == 3
  assert result['worker_rss_bytes'] == (20 + 4096 + 100) * 1024
  assert result['builder_rss_bytes'] == 4096 * 1024
  assert result['builder_RssAnon_bytes'] == 3500 * 1024
  assert result['builder_RssFile_bytes'] == 496 * 1024
  assert result['builder_RssShmem_bytes'] == 100 * 1024
  assert result['builder_rss_observed'] is True
  other = proc_memory_bytes(123, proc, isolated_group=True, expected_builder_pid=456)
  assert other['builder_rss_bytes'] is None and 'builder_RssAnon_bytes' not in other
  assert other['builder_rss_observed'] is False


def test_unverified_session_does_not_attribute_external_builder_memory(tmp_path):
  proc = tmp_path / 'proc'
  _fake_proc(proc, 123, 10, 10, 10, 20, '124')
  _fake_proc(proc, 124, 123, 10, 10, 4096)
  result = proc_memory_bytes(123, proc, isolated_group=True, expected_builder_pid=124)
  assert result['worker_group_scan_complete'] is False
  assert result['builder_rss_observed'] is False
  assert result['builder_rss_bytes'] is None


def test_whole_phase_summary_preserves_early_samples_and_unknowns():
  trace = Timeline(limit=2)
  for phase, available, rss, complete in (
      ('onnx_save', 500, None, True),
      ('tensorrt_engine_build', 300, 200, True),
      ('tensorrt_engine_build', 100, 400, True),
      ('tensorrt_engine_build', 150, None, False),
      ('finished', 600, None, False)):
    trace.record({'MemAvailable_bytes': available, 'CmaFree_bytes': available // 2,
                  'worker_rss_bytes': 450, 'worker_group_scan_complete': complete,
                  'builder_rss_observed': rss is not None, 'builder_rss_bytes': rss}, phase)
  result = trace.export()
  assert len(result['samples']) == 2
  assert result['whole_builder_rss_samples'] == 2
  assert result['maximum_whole_builder_rss_bytes_sampled'] == 400
  assert result['group_scan_incomplete_samples'] == 2
  stage = result['whole_phase_memory']['tensorrt_engine_build']
  assert stage['samples'] == 3
  assert stage['minimum_memavailable_bytes'] == 100
  assert stage['minimum_cmafree_bytes'] == 50
  assert stage['maximum_builder_rss_bytes'] == 400
  assert result['whole_phase_memory']['onnx_save']['maximum_builder_rss_bytes'] is None
  assert result['cuda_memory_peak_verified'] is False


def test_fp32_failure_is_cpu_only():
  from openpilot.tools.jetson.nexo_n16_diagnostics import classify_trial
  result = classify_trial({'state': 'failed', 'phase': 'fp32_right_widen',
                           'trace_targets': ['precision-fp32-reference'], 'partition_gpu_parity': True,
                           'error': 'Invalid FP16 constant: val_857'})
  assert result['diagnosis_code'] == 'cpu_fp32_reference_failed'
  assert result['synthetic_gpu_verified'] is False
  assert result['production_activation_allowed'] is False
  assert result['repeat_same_build_recommended'] is False


@pytest.mark.parametrize('field', ['MemAvailable', 'MemTotal'])
@pytest.mark.parametrize('value', [
  '7000000 MB', '7000000', '7000000 kB extra', '+7000000 kB', '7_000_000 kB', '７００００００ kB',
  '7000000\u00a0kB', '7000000 kB\v', '0'*14 + '7000000 kB',
  '100 kB\n{key}: 7000000 kB', '7000000 kB\n{key}: bad kB', '7000000 kB\n{key}: 0 kB\n{key}: 7000000 kB',
])
def test_invalid_meminfo_never_establishes_start_reserve(tmp_path, field, value):
  from openpilot.tools.jetson.nexo_n16_memory_admission import FIELDS, START_MIN, wait_for_reserve
  path = tmp_path/'meminfo'
  data = dict(MemTotal='7802712 kB', MemAvailable='6815744 kB')
  data[field] = value.format(key=field)
  path.write_text(''.join(f'{k}: {v}\n' for k, v in data.items()) + 'CmaFree: 222064 kB\n')
  report = wait_for_reserve(lambda: True, read=lambda: meminfo_bytes(path, FIELDS))
  assert report['status'] == 'blocked_memory_sample_invalid'
  assert report['samples'] == 0 and report['start_reserve_bytes'] == START_MIN == 6656 << 20
  assert report['last_sample']['CmaFree_bytes'] == 222064 << 10


@pytest.mark.parametrize('kib, expected', [(6815743, 'blocked_memory_start_reserve'), (6815744, 'start_reserve_observed')])
def test_valid_memory_at_start_boundary_ignores_bad_optional_counter(tmp_path, kib, expected):
  from openpilot.tools.jetson.nexo_n16_memory_admission import FIELDS, wait_for_reserve
  path = tmp_path/'meminfo'
  path.write_text(f'MemTotal: 7802712 kB\nMemAvailable:\t{kib} kB\nCmaFree: invalid kB\nSwapFree: 12000000 kB\n')
  report = wait_for_reserve(lambda: True, read=lambda: meminfo_bytes(path, FIELDS))
  assert report['status'] == expected
  assert report['last_sample'] == dict(MemAvailable_bytes=kib << 10, MemTotal_bytes=7802712 << 10, SwapFree_bytes=12000000 << 10)
