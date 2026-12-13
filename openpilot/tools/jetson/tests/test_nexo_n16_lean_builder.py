"""Exercise the isolated N16 builder handoff without CUDA or production artifacts."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import nexo_n16_prepatch_cache as cache
from openpilot.tools.jetson import nexo_n16_trt_trial as trial
from openpilot.tools.jetson.tests.test_nexo_n16_trt_memory import fake_vendor


@pytest.fixture
def checked(tmp_path, monkeypatch):
  source = tmp_path / 'source.onnx'
  source.write_bytes(b'original')
  model = tmp_path / 'n16-prepatched.onnx'
  model.write_bytes(b'checked')
  model.chmod(0o400)
  monkeypatch.setattr(trial, 'N16_SOURCE', source)
  monkeypatch.setattr(cache, 'PATCHED_BYTES', model.stat().st_size)
  monkeypatch.setattr(cache, 'PATCHED_SHA', trial.digest(model))
  monkeypatch.delitem(sys.modules, 'onnx', raising=False)
  monkeypatch.delitem(sys.modules, 'jetlink.onnx_patch', raising=False)
  return source, model


@pytest.mark.parametrize('fault', ['wrong_source', 'changed', 'duplicate', 'skipped', 'symlink', 'writable'])
def test_checked_handoff_rejects_invalid_inputs_and_restores_import(tmp_path, checked, fault):
  source, model = checked
  folder = tmp_path / 'private'
  folder.mkdir()
  destination = folder / 'patched.onnx'
  if fault == 'changed':
    model.chmod(0o600)
    model.write_bytes(b'changed')
    model.chmod(0o400)
  if fault == 'writable':
    model.chmod(0o600)
  if fault == 'symlink':
    model.unlink()
    model.symlink_to(source)
  with pytest.raises((RuntimeError, ValueError)):
    with trial._checked_builder_input(source, model, tmp_path, {}):
      link = sys.modules['jetlink.onnx_patch'].patch_file
      if fault != 'skipped':
        link(model if fault == 'wrong_source' else source, destination)
      if fault == 'duplicate':
        link(source, destination)
  assert 'jetlink.onnx_patch' not in sys.modules
  assert source.read_bytes() == b'original'


@pytest.mark.parametrize('override', [dict(whole_carrot_probe=False), dict(reuse_checked_prepatch=False),
  dict(no_compilation_cache=False), dict(host_arena_bound=True), dict(parser_memory_probe=True),
  dict(tactic_dram_mib=128), dict(optimization_level=3), dict(workspace_mib=512), dict(split_builder=False)])
def test_lean_profile_is_exclusive(override):
  options = dict(whole_carrot_probe=True, lean_builder=True, no_compilation_cache=True, reuse_checked_prepatch=True,
                 optimization_level=0, tactic_dram_mib=256, split_builder=True, workspace_mib=256)
  with pytest.raises(ValueError):
    trial.trial(lambda: pytest.fail('unexpected device access'), **(options | override))


def test_lean_builder_requires_fresh_offroad_state(monkeypatch):
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path == Path('/etc/nv_tegra_release') or original(path))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, whole_carrot_probe=True, lean_builder=True, no_compilation_cache=True,
                reuse_checked_prepatch=True, optimization_level=0, tactic_dram_mib=256,
                split_builder=True, workspace_mib=256)


@pytest.mark.parametrize(('level', 'late', 'strip', 'trace'), [
  (0, False, False, False), (3, False, False, False), (3, True, False, False), (3, True, True, False), (3, True, True, True)])
@pytest.mark.parametrize('available', [trial.MEMORY_FLOOR - 1, trial.MEMORY_FLOOR])
def test_pinned_jetlink_build_with_fake_trt(tmp_path, monkeypatch, checked, available, level, late, strip, trace):
  """Run the real vendor build.py against fake TensorRT and a private tiny file."""
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory
  from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS, blob_id
  import importlib.util
  if not os.environ.get('CARROT_JETSON'):
    pytest.skip('Pinned Jetson vendor required')
  root = Path(os.environ['CARROT_JETSON']) / 'third_party/jetlink'
  file = root / 'jetlink/server/backends/trt/build.py'
  assert blob_id(file.read_bytes()) == BLOBS['server/backends/trt/build.py']
  _, trt = fake_vendor()
  trt.IProgressMonitor = object
  trt.BuilderFlag.FP16 = 42
  trt.BuilderFlag.STRIP_PLAN, trt.BuilderFlag.REFIT_IDENTICAL, trt.BuilderFlag.REFIT = 43, 44, 45
  trt.Refitter = type('Refitter', (), dict(weights_validation=True, get_all_weights=list,
                                           get_missing_weights=list, refit_cuda_engine=bool))
  trt.OnnxParserRefitter = type('Parser', (), dict(refit_from_file=bool))
  class Logger:
    WARNING = 1
    def __init__(self, severity):
      pass
  trt.Logger = Logger
  calls = []
  from openpilot.tools.jetson import nexo_n16_tactic_trace as tt
  shared = tt.counters() if trace else None
  trt.IGpuAllocator = object
  monkeypatch.setattr(tt, 'jetlink_runtime', lambda: SimpleNamespace(malloc=lambda size: 4096, free=lambda ptr: None))
  class Builder(trt.Builder):
    gpu_allocator = None

    def build_serialized_network(self, network, config):
      assert self.max_threads == 1 and config.max_aux_streams == 0
      assert config.get_flag(trt.BuilderFlag.FP16)
      assert config.get_flag(trt.BuilderFlag.STRIP_PLAN) is strip
      assert config.get_flag(trt.BuilderFlag.REFIT_IDENTICAL) is strip
      assert not config.get_flag(trt.BuilderFlag.REFIT)
      assert config.get_flag(trt.BuilderFlag.DISABLE_COMPILATION_CACHE)
      assert config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) == 256 << 20
      assert config.builder_optimization_level == level
      assert config.get_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM) == 256 << 20
      config.progress_monitor.phase_start('Measuring tactic time', 'Evaluating tactic times', 2)
      assert (self.gpu_allocator is not None) is trace
      if trace:
        ptr = self.gpu_allocator.allocate(123, 256, 0)
        assert ptr == 4096 and self.gpu_allocator.deallocate(ptr)
        config.progress_monitor.phase_finish('Measuring tactic time')
      if late:
        for _ in range(2):
          config.progress_monitor.phase_start('Determining refit engines', 'Computing profile costs', 3)
        assert config.progress_monitor.step_complete('Determining refit engines', 1)
        config.progress_monitor.phase_finish('Determining refit engines')
        assert not trial.read_report(tmp_path / 'late-trim.json')['native_return_observed']
      calls.append('serialize')
      return b'fake plan'
  trt.Builder = Builder
  def parse(path):
    assert os.path.samefile(checked[1], path)
    calls.append('parse')
    return True
  monkeypatch.setattr(Builder, 'create_network', lambda self, flags: SimpleNamespace(num_layers=1))
  trt.OnnxParser = lambda *args: SimpleNamespace(parse_from_file=parse)
  monkeypatch.setitem(sys.modules, 'tensorrt', trt)
  monkeypatch.syspath_prepend(str(root))
  spec = importlib.util.spec_from_file_location('test_native_builder', file)
  vendor = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(vendor)
  monkeypatch.setattr(vendor, 'device_tag', lambda: 'mock')
  monkeypatch.setattr(trial, '_vendor_builder', lambda release: vendor)
  monkeypatch.setattr(memory, 'builder_memory_snapshot', lambda: {'MemAvailable_bytes': available})
  status = {'lean_builder': True, 'checked_prepatch_reused': True, 'late_trim_requested': late, 'strip_refit_requested': strip, 'tactic_trace_requested': trace}
  if late:
    from openpilot.tools.jetson import nexo_n16_host_allocator as allocator
    monkeypatch.setattr(allocator, 'glibc_sampler', lambda: lambda: {'glibc_in_use_bytes': 1024, 'glibc_free_arena_bytes': 320 << 20})
    monkeypatch.setattr(memory, 'trim_glibc_heap', lambda: calls.append('trim') or 1)
    monkeypatch.setattr('openpilot.tools.jetson.nexo_n16_diagnostics.meminfo_bytes',
                        lambda *a, **kw: {'MemAvailable_bytes': available, 'VmRSS_bytes': 512 << 20})
  plan = tmp_path / 'test.plan'
  def build():
    trial._build_whole_plan(tmp_path, tmp_path, plan, checked[1], 256 << 20, level, True, 256, status,
                            isolated=True, no_compilation_cache=True, trace=shared)
  if available < trial.MEMORY_FLOOR:
    with pytest.raises(RuntimeError, match='below 2 GiB'):
      build()
    assert calls == ['parse'] and not plan.exists()
  else:
    build()
    if late:
      assert calls == ['parse', 'trim', 'serialize']
      marker = trial.read_report(tmp_path / 'late-trim.json')
      assert marker['native_return_observed'] and marker['plan_returned']
      assert marker['refit_start_s'] <= marker['refit_finish_s'] <= marker['native_return_s']
      assert ('at_refit_finish' in marker) is strip
      if strip:
        assert marker['refit_finish_s'] <= marker['at_refit_finish']['monotonic_s'] <= marker['native_return_s']
      assert marker['measurement']['rss_reduction_bytes'] == 0
      assert not marker['full_build_memory_savings_proven']
    else:
      assert calls == ['parse', 'serialize']
      assert not (tmp_path / 'late-trim.json').exists()
    if trace:
      assert status['trt_requests']['tactic_requested_bytes'] == 123
      assert status['trt_requests']['live_bytes'] == 0
    assert status['effective_optimization_level'] == level
    event = trial.read_report(tmp_path / 'trt-subphase.json')
    assert event['name'] == 'Measuring tactic time'
    if 'host_allocator' in event:
      assert event['host_allocator']['glibc_in_use_bytes'] > 0
    assert status['builder_input_sha256'] == cache.PATCHED_SHA
    assert status['serialization_entry_verified']
    assert status['after_build'] == status['before_serialization'] == status['before_parse'] == status['after_parse']
    receipt = trial.read_report(tmp_path / 'whole-plan-result.json')
    trial.verify_whole_plan_receipt(plan, receipt)
    assert receipt.get('strip_refit_verified', False) is strip
    if strip:
      assert receipt['builder_input_sha256'] == cache.PATCHED_SHA
  assert 'jetlink.onnx_patch' not in sys.modules and vendor.trt is trt
  assert checked[1].read_bytes() == b'checked'


OPT3 = dict(whole_carrot_probe=True, lean_builder=True, lean_opt3=True, no_compilation_cache=True,
            reuse_checked_prepatch=True, split_builder=True, workspace_mib=256, optimization_level=3, tactic_dram_mib=256)


@pytest.mark.parametrize('override', [
  dict(lean_builder=False), dict(lean_opt3=False), dict(optimization_level=0), dict(tactic_dram_mib=512),
  dict(samples=2), dict(parser_memory_probe=True), dict(workspace_mib=512), dict(split_builder=False),
  dict(no_compilation_cache=False), dict(reuse_checked_prepatch=False), dict(partition_gpu_parity=True),
])
def test_one_variable_opt3_rejects_mixed_profiles(override):
  with pytest.raises(ValueError):
    trial.trial(lambda: pytest.fail('unexpected device access'), **(OPT3 | override))


def test_opt3_offroad_guard_before_cache(monkeypatch):
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path == Path('/etc/nv_tegra_release') or original(path))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, **OPT3)


@pytest.mark.parametrize('drift', ['level', 'fp16', 'pool', 'thread', 'streams'])
def test_detect_runtime_override_before_serialization(drift):
  from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder
  vendor, trt = fake_vendor()
  trt.BuilderFlag.FP16 = 42
  with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True,
                              verify_lean_level=3, on_verified=lambda: pytest.fail('unauthorized serialization')):
    builder = vendor.trt.Builder(None)
    config = builder.create_builder_config()
    config.builder_optimization_level = 0 if drift == 'level' else 3
    if drift != 'fp16':
      config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, (512 if drift == 'pool' else 256) << 20)
    if drift == 'streams':
      config.max_aux_streams = 1
    if drift == 'thread':
      builder._native.max_threads = 2
    with pytest.raises(RuntimeError, match='effective TensorRT'):
      builder.build_serialized_network(None, config)
  assert vendor.trt is trt


@pytest.mark.parametrize('mode', ['missing', 'small_arena', 'low_before', 'low_after', 'low_return', 'error'])
def test_late_trim_fails_closed(tmp_path, monkeypatch, mode):
  from openpilot.tools.jetson import nexo_n16_host_allocator as allocator
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory

  class Monitor:
    def phase_start(self, *args):
      pass

    def step_complete(self, *args):
      return True

  vendor = SimpleNamespace(_Monitor=Monitor)
  calls = []
  def trim():
    calls.append(True)
    if mode == 'error':
      raise RuntimeError('allocator unavailable')
    return 0

  floor = trial.MEMORY_FLOOR
  readings = iter([floor - (mode == m) for m in ('low_before', 'low_after', 'low_return')])
  def stats(*args, **kwargs):
    return {'VmRSS_bytes': 42} if args else {'MemAvailable_bytes': next(readings)}

  monkeypatch.setattr('openpilot.tools.jetson.nexo_n16_diagnostics.meminfo_bytes', stats)
  monkeypatch.setattr(memory, 'trim_glibc_heap', trim)
  released = (256 << 20) - (mode == 'small_arena')
  returned = allocator.install_late_trim(vendor, tmp_path, floor, lambda: {'glibc_free_arena_bytes': released})
  monitor = vendor._Monitor()
  monitor.phase_start('Determining refit engines', 'other', 1)
  assert not calls
  if mode != 'missing':
    monitor.phase_start('Determining refit engines', 'Computing profile costs', 1)
    if mode != 'low_return':
      assert not monitor.step_complete('phase', 1)
  with pytest.raises(RuntimeError, match='not verified'):
    returned(True)
  assert len(calls) == int(mode in ('low_after', 'low_return', 'error'))


def test_late_trim_requires_opt3_and_live_guard(monkeypatch):
  with pytest.raises(ValueError, match='Late trim'):
    trial.trial(lambda: pytest.fail('invalid mode'), late_trim=True)
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path == Path('/etc/nv_tegra_release') or original(path))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, late_trim=True, **OPT3)
  with pytest.raises(ValueError, match='Strip/refit'):
    trial.trial(lambda: pytest.fail('invalid mode'), strip_refit=True, **OPT3)
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, late_trim=True, strip_refit=True, **OPT3)


def test_late_trim_terminal_summary_keeps_failure_and_preserves_original():
  report = dict(state='failed', phase='tensorrt_engine_build', error='reserve', late_trim={'state': 'memory_guard'},
                worker_result={'history': 'long'}, tactic_pressure={'largest_builder_jump': {'interval_ms': 519}},
                gpu_inference_verified=False, production_activation_allowed=False)
  short = trial.late_trim_summary(report)
  assert short['state'] == 'failed' and short['error'] == 'reserve'
  assert short['late_trim']['state'] == 'memory_guard' and short['largest_builder_jump']['interval_ms'] == 519
  assert not short['gpu_inference_verified'] and not short['production_activation_allowed']
  assert 'worker_result' not in short and report['worker_result']['history'] == 'long'
