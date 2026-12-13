"""Offline fixtures for builder-only request counters and independent experiment gates."""
from pathlib import Path
from types import SimpleNamespace
import multiprocessing
import json

import pytest

from openpilot.tools.jetson import nexo_n16_tactic_trace as tt, nexo_n16_trt_trial as trial
from openpilot.tools.jetson import nexo_n16_upstream_audit as audit, nexo_n16_host_allocator as allocator
from openpilot.tools.jetson import nexo_n16_prepatch_cache as cache
from openpilot.tools.jetson.tests.test_nexo_n16_lean_builder import OPT3
from openpilot.tools.jetson.tests.test_nexo_n16_upstream_audit import direct_receipt

MIB = 1024**2


class Monitor:
  def phase_start(self, *args):
    pass

  def phase_finish(self, name):
    pass

  def step_complete(self, *args):
    return True


def make_vendor():
  return SimpleNamespace(_Monitor=Monitor, trt=SimpleNamespace(
    __version__='10.3.0', IGpuAllocator=object, Builder=SimpleNamespace(gpu_allocator=None)))


def test_753_mib_drop_separates_requests_and_rss():
  rows = measured()
  before, after = rows[0], rows[-2]
  before['trt_requests'] = {'live_bytes': 11, 'tactic_requested_bytes': 100}
  after['trt_requests'] = {'live_bytes': 10, 'tactic_requested_bytes': 600}
  result = tt.largest_drop(rows)
  assert result['available_drop_bytes'] / MIB == pytest.approx(753.5)
  assert result['delta']['builder_rss_bytes'] / MIB == pytest.approx(-60.4)
  assert 'nvmap_total_bytes' not in result['delta']
  assert result['request_delta'] == {'live_bytes': -1, 'tactic_requested_bytes': 500}
  assert not result['allocation_cause_confirmed']
  rising = dict(after, MemAvailable_bytes=1900*MIB, builder_rss_bytes=4500*MIB, observed_monotonic=495.0)
  assert tt.largest_drop([before, after, rising], falling_rss=True) == result
  assert not tt.largest_drop([before, rows[-1]])
  assert not tt.largest_drop([before, {}, after])
  assert not tt.largest_drop([after, before])


def measured():
  return [dict(phase='tensorrt_engine_build', builder_rss_observed=True, observed_monotonic=t,
               MemAvailable_bytes=int(ram*MIB), builder_rss_bytes=int(rss*MIB))
          for t, ram, rss in [(492.86, 2852.7, 4055.3), (493.38, 2673.7, 3993.3), (493.9, 2221.7, 4053.3),
                              (494.43, 2099.5, 3994.9), (494.94, 2099.2, 3994.9), (558.77, 2025.0, 4579)]]


def test_matched_guard_stop_only_and_never_overwrite(tmp_path):
  rows = measured()
  peak = rows[-1]['builder_rss_bytes']
  minimum = rows[-1]['MemAvailable_bytes']
  phase = {'tensorrt_engine_build': {'samples': len(rows), 'builder_rss_samples': len(rows)}}
  worker = dict(checked_prepatch_reused=True, cpu_prepatch_skipped=True, serialization_entry_verified=True,
                lean_builder=True, optimization_level=3, effective_optimization_level=3, late_trim_requested=True,
                tactic_dram_mib=256, workspace_mib=256, compilation_cache_disabled_verified=True,
                builder_input_sha256=cache.PATCHED_SHA, strip_refit_requested=True, strip_refit_verified=True)
  stem, profile = audit.EXTRA_PROFILES['strip_refit']
  report = dict(direct_receipt(), whole_carrot_probe=True, builder_profile=profile, lean_builder=True,
                no_compilation_cache=True, compilation_cache_disabled_verified=True, parser_memory_probe=False,
                gpu_parity_verified=False, production_activation_allowed=False, tactic_dram_mib=256,
                late_trim_requested=True, strip_refit_requested=True, optimization_level=3,
                late_trim={'state': 'waiting_for_refit', 'native_return_observed': False},
                timing_cache_scope='private_scratch_no_reuse', checked_prepatch_reuse_requested=True,
                ssh_guard={'code': 'SSH_VERIFIED', 'offroad_allowed': True}, engine_build_attempted=True,
                error='N16 trial memory reserve below 2 GiB', worker_result=worker,
                whole_memory_observations={'phase_memory': phase, 'maximum_builder_rss_bytes_sampled': peak,
                                           'builder_rss_samples': len(rows)},
                minimum_memory_available_bytes=minimum, memory_timeline_samples=len(rows))
  timeline = dict(samples=rows, samples_taken=len(rows), schema_version=1, scope='read_only_shared_RAM_samples_not_cuda_peak',
                  minimum_memavailable_bytes=minimum, whole_builder_rss_samples=len(rows), group_scan_incomplete_samples=0,
                  maximum_whole_builder_rss_bytes_sampled=peak, whole_phase_memory=phase)
  (tmp_path / (stem + '-memory.json')).write_text(json.dumps(timeline))
  path = tmp_path / (stem + '-result.json')
  for bad in (dict(ssh_guard={}), dict(late_trim={}), dict(worker_result=dict(worker, strip_refit_verified=False)),
              dict(model_sha256='0'*64), dict(artifacts_deleted=False), dict(memory_timeline_samples=7)):
    path.write_text(json.dumps(report | bad))
    with pytest.raises(RuntimeError):
      audit.check_tactic_trace(tmp_path)
  path.write_text(json.dumps(report))
  assert audit.check_tactic_trace(tmp_path)['minimum_available_bytes'] == minimum
  with pytest.raises(RuntimeError):
    audit.check_tactic_trace(tmp_path, True)
  next_stem, next_profile = audit.EXTRA_PROFILES['tactic_trace']
  next_path = tmp_path / (next_stem + '-result.json')
  flags = dict(tactic_trace_requested=True, pressure_trim_requested=False)
  next_path.write_text(json.dumps(dict(report, **flags, builder_profile=next_profile,
                                      trt_requests={'allocations': 1, 'failures': 0, 'tactic_starts': 1}, worker_result=worker | flags)))
  with pytest.raises(RuntimeError, match='already exists'):
    audit.check_tactic_trace(tmp_path)
  mem = tmp_path / (next_stem + '-memory.json')
  mem.write_text(json.dumps(timeline))
  with pytest.raises(RuntimeError, match='sufficient'):
    audit.check_tactic_trace(tmp_path, True)
  rows[0].update(trt_requests={'tactic_depth': 1}, last_sampled_trt_subphase={
    'name': tt.TACTIC, 'parent': 'Evaluating tactic times', 'observed_monotonic': 492.7,
    'host_allocator': {'glibc_free_arena_bytes': 256*MIB}})
  mem.write_text(json.dumps(timeline))
  assert audit.check_tactic_trace(tmp_path, True)['profile'] == 'tactic_trace'
  rows[0]['last_sampled_trt_subphase']['observed_monotonic'] -= 3
  assert not tt.eligible_trim(rows[0])
  assert json.loads(path.read_text()) == report
  with pytest.raises(RuntimeError, match='allocator peak'):
    audit.check_tactic_trace(tmp_path, driver_trace=True)
  previous = json.loads(next_path.read_text())
  previous['trt_requests'].update(peak_bytes=68*MIB, tactic_starts=10031)
  next_path.write_text(json.dumps(previous))
  rows[0]['trt_requests'].update(tactic_starts=5)
  rows[-2]['trt_requests'] = {'tactic_starts': 240}
  mem.write_text(json.dumps(timeline))
  assert audit.check_tactic_trace(tmp_path, driver_trace=True)['profile'] == 'tactic_trace'
  driver = tmp_path / (audit.EXTRA_PROFILES['driver_trace'][0] + '-memory.json')
  driver.symlink_to('absent')
  with pytest.raises(RuntimeError, match='already exists'):
    audit.check_tactic_trace(tmp_path, driver_trace=True)
  assert json.loads(next_path.read_text()) == previous
  driver.unlink()
  driver_stem, driver_profile = audit.EXTRA_PROFILES['driver_trace']
  previous.update(builder_profile=driver_profile, driver_trace_requested=True)
  previous['worker_result']['driver_trace_requested'] = True
  previous['trt_requests'].update(cuda_samples=278, cuda_errors=0)
  (tmp_path / (driver_stem + '-result.json')).write_text(json.dumps(previous))
  driver.write_text(json.dumps(timeline))
  with pytest.raises(RuntimeError, match='CUDA or tactic'):
    audit.check_tactic_trace(tmp_path, driver_trace=True, headroom=True)
  for idx, count in ((0, 0), (-2, 374)):
    rows[idx].update(nvmap_clients='permission_denied')
    rows[idx]['trt_requests']['between_allocations'] = count
  driver.write_text(json.dumps(timeline))
  assert audit.check_tactic_trace(tmp_path, driver_trace=True, headroom=True)['target_bytes'] >= 6720*MIB
  (tmp_path / (audit.EXTRA_PROFILES['headroom'][0] + '-memory.json')).write_text('saved')
  with pytest.raises(RuntimeError, match='already exists'):
    audit.check_tactic_trace(tmp_path, driver_trace=True, headroom=True)


def _allocate(shared):
  vendor = make_vendor()
  pointers = iter([256, 512])
  a = tt.instrument(vendor, shared, SimpleNamespace(malloc=lambda _: next(pointers), free=lambda ptr: None))
  m = vendor._Monitor()
  x = a.allocate(100, 256, 0)
  m.phase_start(tt.TACTIC, 'Evaluating tactic times', 1)
  y = a.allocate(70, 256, 0)
  assert a.reallocate(x, 256, 200) == 0
  assert a.deallocate(x)
  m.phase_finish(tt.TACTIC)
  assert a.deallocate(y)


def _worker(shared):
  child = multiprocessing.get_context('spawn').Process(target=_allocate, args=(shared,))
  child.start()
  child.join(15)
  assert child.exitcode == 0


def test_spawned_grandchild_and_transient_allocation():
  shared = tt.counters()
  child = multiprocessing.get_context('spawn').Process(target=_worker, args=(shared,))
  child.start()
  child.join(25)
  assert child.exitcode == 0
  result = tt.read_counts(shared)
  tt.validate_trace(result)
  assert result['live_bytes'] == 0 and result['peak_bytes'] == 170
  assert result['tactic_requested_bytes'] == result['largest_tactic_request_bytes'] == 70
  assert result['frees'] == result['allocations'] == 2


def test_failures_do_not_validate():
  shared = tt.counters()
  vendor = make_vendor()
  ptrs = iter([0, 33, 256])
  a = tt.instrument(vendor, shared, SimpleNamespace(malloc=lambda _: next(ptrs), free=lambda _: None))
  assert not a.allocate(0, 0, 0) and a.deallocate(0)
  assert not a.allocate(1, 1, 0) and not a.allocate(32, 256, 0)
  assert a.allocate(32, 256, 0) == 256
  assert not a.allocate(1, 1, 0)
  assert a.deallocate(256) and not a.deallocate(256)
  assert tt.read_counts(shared)['failures'] == 4
  with pytest.raises(RuntimeError):
    tt.validate_trace(tt.read_counts(shared))
  vendor.trt.__version__ = '10.4'
  with pytest.raises(RuntimeError):
    tt.instrument(vendor, shared)


@pytest.mark.parametrize('free,available,expected', [(256, 2600, 1), (255, 2600, 0), (500, 2047, 0), (500, 3072, 0)])
def test_pressure_trim_is_bounded(tmp_path, monkeypatch, free, available, expected):
  vendor = make_vendor()
  calls = []
  monkeypatch.setattr('openpilot.tools.jetson.nexo_n16_diagnostics.meminfo_bytes',
                      lambda *a, **kw: {'MemAvailable_bytes': available*MIB, 'VmRSS_bytes': 4500*MIB})
  monkeypatch.setattr('openpilot.tools.jetson.nexo_n16_parser_memory.trim_glibc_heap', lambda: calls.append(True) or 1)
  returned = allocator.install_late_trim(vendor, tmp_path, trial.MEMORY_FLOOR,
                                         lambda: {'glibc_free_arena_bytes': free*MIB}, sample_finish=True, pressure_trim=True)
  m = vendor._Monitor()
  for _ in range(2):
    m.phase_start(tt.TACTIC, 'Evaluating tactic times', 1)
  assert len(calls) == expected
  if expected:
    m.phase_start('Determining refit engines', 'Computing profile costs', 1)
    m.phase_finish('Determining refit engines')
    returned(True)
    marker = json.loads((tmp_path / 'late-trim.json').read_text())
    assert marker['trim_trigger'] == tt.TACTIC and 'at_refit_finish' in marker and len(calls) == 1
  if available < 2048:
    assert not m.step_complete(tt.TACTIC, 1)


def test_trace_requires_offroad_and_explicit_selection(monkeypatch):
  with pytest.raises(ValueError, match='Tactic trace'):
    trial.trial(lambda: True, tactic_trace=True)
  with pytest.raises(ValueError, match='Tactic trace'):
    trial.trial(lambda: True, pressure_trim=True)
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda p: p == Path('/etc/nv_tegra_release') or original(p))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, **OPT3, late_trim=True, strip_refit=True, tactic_trace=True)
