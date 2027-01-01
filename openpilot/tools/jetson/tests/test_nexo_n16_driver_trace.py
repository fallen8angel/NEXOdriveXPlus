"""Synthetic replay. No CUDA initialization, SSH or device configuration."""
import gc
from pathlib import Path
from types import SimpleNamespace
import pytest

from openpilot.tools.jetson import nexo_n16_driver_trace as driver, nexo_n16_tactic_trace as trace
from openpilot.tools.jetson import nexo_n16_trt_trial as trial, nexo_n16_host_allocator as allocator
from openpilot.tools.jetson import nexo_n16_parser_memory as parser
from openpilot.tools.jetson.tests.test_nexo_n16_tactic_trace import make_vendor, MIB
from openpilot.tools.jetson.tests.test_nexo_n16_lean_builder import OPT3


@pytest.fixture
def driver_counts():
  shared = trace.counters(True)
  yield shared
  # The local monitor and allocator classes capture the synchronized array.
  # Collect their cycles while this fixture still owns its lock, outside
  # registration of the next spawn semaphore in the resource tracker.
  gc.collect()


def test_window_attribution_and_cuda_sampling(monkeypatch, driver_counts):
  shared = driver_counts
  vendor = make_vendor()
  clock = [1_000_000_000]
  monkeypatch.setattr(driver.time, 'monotonic_ns', lambda: clock[0])
  ptrs = iter([256, 512, 768])
  readings = iter([(500, 1000), (400, 1000)])
  cuda = SimpleNamespace(malloc=lambda _: next(ptrs), free=lambda _: None, check=lambda x: x,
                         _rt=SimpleNamespace(cudaMemGetInfo=lambda: next(readings)))
  a = trace.instrument(vendor, shared, cuda)
  monitor = vendor._Monitor()
  x = a.allocate(20, 256, 0)
  monitor.phase_start(driver.EVALUATION, '', 1)
  y = a.allocate(45, 256, 0)
  monitor.phase_start(trace.TACTIC, driver.EVALUATION, 1)
  clock[0] += 110_000_000
  z = a.allocate(60, 256, 0)
  monitor.phase_finish(trace.TACTIC)
  monitor.phase_finish(driver.EVALUATION)
  for ptr in (x, y, z):
    assert ptr and a.deallocate(ptr)
  counts = trace.read_counts(shared)
  trace.validate_trace(counts)
  assert counts['cuda_samples'] == 2 and counts['cuda_min_free_bytes'] == 400
  assert counts['between_requested_bytes'] == 45 and counts['outside_requested_bytes'] == 20
  assert counts['tactic_requested_bytes'] == 60 and counts['evaluation_starts'] == 1
  with pytest.raises(RuntimeError):
    trace.validate_trace(counts | {'evaluation_depth': 1})
  assert not trace.driver_enabled(trace.counters())


def test_unsupported_query_keeps_pointer_and_marks_missing(driver_counts):
  shared = driver_counts
  a = trace.instrument(make_vendor(), shared, SimpleNamespace(malloc=lambda _: 256, free=lambda _: None))
  assert a.allocate(10, 256, 0) == 256 and a.deallocate(256)
  counts = trace.read_counts(shared)
  assert not counts['failures'] and counts['cuda_errors'] and not counts['cuda_samples']
  assert not counts['live_bytes']


def test_real_drop_with_simulated_cuda_endpoints():
  rows = [dict(phase='tensorrt_engine_build', builder_rss_observed=True, observed_monotonic=t,
               MemAvailable_bytes=ram, builder_rss_bytes=rss, nvmap_clients='missing',
               trt_requests=dict(cuda_sample_ns=ns, cuda_attempt_ns=ns, cuda_free_bytes=gpu, cuda_total_bytes=8000*MIB,
                                 live_bytes=live, tactic_starts=starts, between_allocations=n))
          for t, ram, rss, ns, gpu, live, starts, n in (
            (483.725408041, 3000*MIB, 4000*MIB, 483700000000, 3000*MIB, 0, 1, 0),
            (485.284479622, 3000*MIB-786018304, 4000*MIB+30638080, 485200000000, 2300*MIB, 28*MIB, 236, 361))]
  result = trace.largest_drop(rows)
  assert result['available_drop_bytes'] == 786018304
  assert result['request_delta']['live_bytes'] == 28*MIB
  assert result['driver']['cuda_free_delta_bytes'] == -700*MIB
  assert result['driver']['counter_delta']['between_allocations'] == 361
  assert not result['allocation_cause_confirmed'] and 'nvmap_total_bytes' not in result['delta']
  for bad in ({'cuda_attempt_ns': 485220000000}, {'cuda_total_bytes': 0},
              {'cuda_attempt_ns': 484000000000, 'cuda_sample_ns': 484000000000}):
    end = dict(rows[1], trt_requests=rows[1]['trt_requests'] | bad)
    assert driver.compare(rows[0], end)['cuda_free_delta_bytes'] is None
  assert driver.compare({}, {})['cuda_free_delta_bytes'] is None


def test_optional_nvmap_observation(tmp_path, monkeypatch):
  row = {}
  driver.observe_nvmap(row, tmp_path)
  assert row == {'nvmap_clients': 'missing'}
  (tmp_path / 'iovmm').mkdir()
  (tmp_path / 'pagepool').mkdir()
  (tmp_path / 'pagepool/page_pool_available_pages').write_text('13')
  (tmp_path / 'iovmm/clients').write_text('private 12K\ntotal 0K\n')
  driver.observe_nvmap(row, tmp_path)
  assert row == {'nvmap_clients': 'observed', 'nvmap_total_bytes': 0, 'page_pool_available_pages': 13}
  monkeypatch.setattr(Path, 'stat', lambda p: (_ for _ in ()).throw(PermissionError()))
  denied = {}
  driver.observe_nvmap(denied, tmp_path)
  assert denied['nvmap_clients'] == 'permission_denied' and 'nvmap_total_bytes' not in denied


@pytest.mark.parametrize('free,available', [(42, 3000), (44, 3000), (44, 2047)])
def test_private_supervisor_trim_only_when_eligible(monkeypatch, free, available):
  calls = []
  monkeypatch.setattr(allocator, 'glibc_sampler', lambda: lambda: {'glibc_free_arena_bytes': free*MIB})
  monkeypatch.setattr(parser, 'process_snapshot', lambda: {'VmRSS_bytes': (90-len(calls))*MIB, 'MemAvailable_bytes': available*MIB})
  monkeypatch.setattr(parser, 'trim_glibc_heap', lambda: calls.append(1) or 1)
  if available < 2048:
    with pytest.raises(RuntimeError, match='reserve'):
      driver.reclaim_supervisor(2**31, 2102771712)
    assert not calls
    return
  result = driver.reclaim_supervisor(2**31, 2102771712)
  assert result['attempted'] == (free > 42) and len(calls) == int(result['attempted'])
  if calls:
    assert result['rss_reduction_bytes'] == MIB
  assert not result['full_build_memory_savings_proven']


def test_driver_selection_preserves_guard(monkeypatch):
  for flags in ({}, {'tactic_trace': True, 'pressure_trim': True}):
    with pytest.raises(ValueError, match='Tactic trace'):
      trial.trial(lambda: True, driver_trace=True, **flags)
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda p: p == Path('/etc/nv_tegra_release') or original(p))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, **OPT3, late_trim=True, strip_refit=True, tactic_trace=True, driver_trace=True)


def test_peak_retained_beyond_timeline_tail():
  from openpilot.tools.jetson.tests.test_nexo_n16_tactic_trace import measured
  from openpilot.tools.jetson.nexo_n16_diagnostics import Timeline
  timeline = Timeline(limit=5)
  rows = measured()
  peak = {}
  for row in rows:
    timeline.record(row, row['phase'])
    candidate = trace.largest_drop(timeline.samples, latest_only=True)
    if candidate.get('available_drop_bytes', 0) > peak.get('available_drop_bytes', 0):
      peak = candidate
  assert peak == trace.largest_drop(rows)
  assert trace.largest_drop(timeline.samples) != peak
