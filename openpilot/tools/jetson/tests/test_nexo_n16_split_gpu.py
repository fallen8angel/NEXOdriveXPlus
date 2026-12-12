"""Cut-360 offline GPU orchestration and strict replay tests; no device claims."""
import json
from types import SimpleNamespace
import sys

import numpy as np
import onnx
import pytest

from openpilot.tools.jetson import nexo_n16_split_gpu as gpu
from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session, widen_boundary
from openpilot.tools.jetson.nexo_n16_cpu_workers import write_reference
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype, save_arrays, synthetic_feeds
from openpilot.tools.jetson.nexo_n16_trt_trial import trial
from openpilot.tools.jetson.tests.test_nexo_n16_cpu_precision import graphs, SPEC


def accepted():
  plan = {'mode': 'resolved_whole_cpu_graph', 'probe_public_outputs_exact': True,
          'boundary': [{'tensor': str(n)} for n in range(9)]}
  return {'state': 'cpu_parity_passed', 'model_sha256': gpu.MODEL_SHA, 'policy': gpu.POLICY,
          'cut_node_index': 360, 'frames_completed': 140, 'distinct_image_frames': 140,
          'cpu_numerical_parity_verified': True, 'stateful_140_frames_verified': True, 'failed_output_count': 0,
          'initializer_integrity_verified': True, 'boundary_transport': plan,
          'first_frame_boundary_max_abs_error': {str(n): 0.0 for n in range(9)},
          'max_abs_error_by_output': dict.fromkeys(list(SPEC['output_shapes']) + ['outputs:' + k for k in SPEC['output_slices']], 0.0), 'ort_version': 'test'}


@pytest.mark.parametrize('change', [{'cut_node_index': 361}, {'model_sha256': 'x'}, {'frames_completed': 139},
                                    {'initializer_integrity_verified': False}, {'state': 'running'},
                                    {'first_frame_boundary_max_abs_error': {}}, {'policy': {'atol': 0.01}},
                                    {'failed_output_count': 1}, {'max_abs_error_by_output': {}}])
def test_ineligible_cpu_receipt_stops_before_any_worker(tmp_path, monkeypatch, change):
  monkeypatch.setattr(gpu, 'load_registry', lambda: (SPEC, None))
  monkeypatch.setattr(gpu, 'isolated_phase', lambda *a, **kw: pytest.fail('worker launched without CPU parity'))
  with pytest.raises(ValueError, match='passing local'):
    gpu.run_offline(tmp_path, tmp_path, tmp_path, {**accepted(), **change}, lambda _: None)


def test_verified_plan_required_before_serial_build_and_replay(tmp_path, monkeypatch):
  monkeypatch.setattr(gpu, 'load_registry', lambda: (SPEC, None))
  receipt = accepted()
  calls = []
  def isolated(target, args, role, *a, **kw):
    calls.append(role)
    assert kw['timeout_s'] == (900 if role.startswith('build_') else None)
    return {'ort_version': 'test', 'frames': 140, 'plan': receipt['boundary_transport'].copy(),
            'controller_and_cpu_worker_rss_bytes_sampled': 1024}
  monkeypatch.setattr(gpu, 'isolated_phase', isolated)
  result = gpu.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None)
  assert calls == ['reference', 'probe', 'build_left', 'build_right', 'gpu_replay']
  assert not result['production_activation_allowed']
  receipt['ort_version'] = 'other'
  calls.clear()
  with pytest.raises(ValueError, match='CPU runtime'):
    gpu.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None)
  assert calls == ['reference']


def test_gpu_mode_requires_exact_cut_and_excludes_other_trials():
  for kwargs in ({'partition_cut': 361}, {'partition_cut': 360, 'partition_stateful_cpu_only': True},
                 {'partition_cut': 360, 'workspace_mib': 256}):
    with pytest.raises(ValueError):
      trial(lambda: pytest.fail('device preflight reached'), partition_gpu_parity=True, **kwargs)


@pytest.mark.parametrize('damage', [False, True])
def test_gpu_replay_with_real_cpu_oracle_and_reused_device_output_buffers(tmp_path, monkeypatch, damage):
  original, left, right, tensors = graphs(stateful=True)
  reference = cpu_session(original)
  spec = {**SPEC, 'input_shapes': {i.name: i.shape for i in reference.get_inputs()}, 'sha256': gpu.MODEL_SHA}
  write_reference(reference, spec, tmp_path / 'reference.xz', lambda _: None)
  sessions = {}
  for side, model in (('left', left), ('right', right)):
    widen_boundary(model, tensors, side)
    onnx.save_model(model, tmp_path / ('left-trt.onnx' if side == 'left' else 'right.onnx'))
    sessions[side] = cpu_session(model)
    plan = tmp_path / (side + '.plan')
    plan.write_bytes(side.encode())
    (tmp_path / ('build_' + side + '-result.json')).write_text(json.dumps({'bytes': len(side), 'sha256': gpu.digest(plan)}))
  lhs = sessions['left']
  save_arrays(tmp_path / 'first-boundary.npz', {'bridge': lhs.run(None, synthetic_feeds(lhs.get_inputs(), 0))[0]})
  (tmp_path / 'probe-result.json').write_text(json.dumps({'plan': {'boundary': [{'tensor': 'bridge'}]}}))
  closed = []
  class Engine:
    def __init__(self, path):
      self.name = 'left' if path.endswith('left.plan') else 'right'
      self.session = sessions[self.name]
      def bindings(items):
        return {i.name: SimpleNamespace(dtype=ort_dtype(i.type), shape=tuple(i.shape), host=np.empty(i.shape, ort_dtype(i.type)))
                for i in items}
      self.inputs = bindings(self.session.get_inputs())
      self.outputs = bindings(self.session.get_outputs())
    def host_input(self, name):
      return self.inputs[name].host
    def run(self):
      out = self.session.run(None, {k: v.host for k, v in self.inputs.items()})
      for binding, array in zip(self.outputs.values(), out, strict=True):
        np.copyto(binding.host, array)
      if damage and self.name == 'right':
        self.outputs['next_state_feat_q'].host += np.float16(0.25)
      return {k: v.host for k, v in self.outputs.items()}
    def close(self):
      closed.append(self.name)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt.engine', SimpleNamespace(TrtEngine=Engine))
  phases = []
  result = gpu.replay_gpu(tmp_path, spec, phases.append)
  assert result['frames_completed'] == len(result['left_ms']) == len(result['right_ms']) == 140
  assert result['gpu_parity_verified'] is not damage
  feedback = result['state_feedback_contract']
  assert feedback['state'] == 'bindings_inspected'
  assert feedback['states']['state_feat_q']['mode'] == 'cross_engine'
  assert feedback['all_state_bindings_match']
  assert not feedback['device_feedback_enabled']
  assert not feedback['gpu_speedup_measured']
  assert result['max_ms'] >= result['p95_ms'] >= result['p50_ms'] > 0
  assert result['paired_engine_fps'] == pytest.approx(1000 / result['mean_ms'])
  stages = result['split_stage_ms']
  assert set(stages) == {'left_input_ms', 'left_call_ms', 'boundary_and_right_input_ms', 'right_call_ms', 'output_and_state_adapter_ms'}
  assert sum(v['mean'] for v in stages.values()) == pytest.approx(result['split_frame_ms']['mean'])
  assert result['split_frame_ms']['p95'] > 0
  assert phases[-1] == 'gpu_frame_139' and closed == ['right', 'left']
  assert sum(result['failure_counts_by_output'].values()) == result['failed_output_count']
  if damage:
    assert result['failed_output_count'] and result['max_abs_error_by_output']['next_state_feat_q'] > 0.005
  (tmp_path / 'right.plan').write_bytes(b'wrong')
  closed.clear()
  with pytest.raises(ValueError, match='engine identity'):
    gpu.replay_gpu(tmp_path, spec, phases.append)
  assert closed == ['left']


def test_missing_cuda_measurements_are_unknown():
  summary = gpu.memory_summary({'build_left': {}, 'gpu_replay': {'samples': {
    'load': {'cuda_memory_available': True, 'cuda_free_bytes': 800, 'cuda_total_bytes': 1000},
    'frame': {'cuda_memory_available': True, 'cuda_free_bytes': 600, 'cuda_total_bytes': 1000}}}})
  assert summary['build_left']['max_device_used_bytes_sampled'] is None
  assert summary['gpu_replay'] == {'cuda_samples': 2, 'min_device_free_bytes': 600, 'max_device_used_bytes_sampled': 400}


@pytest.mark.parametrize('parse_ok', [True, False])
def test_builder_uses_relative_external_weights_and_verified_resource_limits(tmp_path, monkeypatch, parse_ok):
  from collections import deque
  from pathlib import Path
  mib = 1 << 20
  class Config:
    max_aux_streams = 3
    def __init__(self):
      self.limits = {}
    def set_memory_pool_limit(self, pool, count):
      self.limits[pool] = count
    def get_memory_pool_limit(self, pool):
      return self.limits[pool]
    def clear_flag(self, flag):
      assert flag == 'tf32'
  config = Config()
  class Builder:
    max_threads = 8
    def __init__(self, logger): pass
    def create_network(self, flags):
      assert self.max_threads == 1 and flags == 4
      return object()
    def create_builder_config(self):
      return config
    def build_serialized_network(self, network, conf):
      assert conf.max_aux_streams == conf.builder_optimization_level == 0
      assert conf.limits == {'workspace': 256 * mib, 'dram': 512 * mib}
      return b'test-plan'
  class Parser:
    num_errors = 1
    def __init__(self, network, logger): pass
    def parse_from_file(self, filename):
      assert Path(filename) == tmp_path / 'right.onnx'
      return parse_ok
    def get_error(self, index):
      return 'unsupported operator'
  trt = SimpleNamespace(ILogger=object, Builder=Builder, OnnxParser=Parser,
                        BuilderFlag=SimpleNamespace(TF32='tf32'), NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=2),
                        MemoryPoolType=SimpleNamespace(WORKSPACE='workspace', TACTIC_DRAM='dram'),
                        ProfilingVerbosity=SimpleNamespace(DETAILED='detailed'))
  monkeypatch.setattr(gpu.shutil, 'disk_usage', lambda _: SimpleNamespace(free=4 << 30))
  if parse_ok:
    result = gpu.build_half(tmp_path, 'right', trt, lambda _: None, deque())
    assert result['sha256'] == gpu.digest(tmp_path / 'right.plan')
  else:
    with pytest.raises(RuntimeError, match='unsupported operator'):
      gpu.build_half(tmp_path, 'right', trt, lambda _: None, deque())
    assert not (tmp_path / 'right.plan').exists()


@pytest.mark.parametrize('trace', [False, True])
def test_cpu_receipt_preserved_and_gpu_failure_visible_to_diagnostics(tmp_path, monkeypatch, trace):
  from openpilot.tools.jetson import nexo_n16_trt_trial as parent
  from openpilot.tools.jetson.manage import n16_partition_parity_status
  root = tmp_path
  cache = root / 'cache'
  cache.mkdir()
  config = root / 'updates/nexo-ncm.json'
  config.parent.mkdir()
  config.write_bytes(b'display only')
  release = root / 'release'
  release.mkdir()
  (root / 'current').symlink_to(release)
  original = cache / 'nexo-n16-stateful-cpu-parity-result.json'
  original.write_text(json.dumps(accepted()))
  before = original.read_bytes()
  full_gpu = cache / 'nexo-n16-split-gpu-parity-result.json'
  full_gpu.write_text('{"state":"gpu_parity_failed"}')
  prior_gpu = full_gpu.read_bytes()
  class Process:
    pid = 12345
    exitcode = 0
    def __init__(self, target, args):
      self.stage = args[1]
      assert args[-2] is True and bool(args[-1]) == trace
    def start(self):
      (self.stage / 'result.json').write_text(json.dumps({'state': 'failed', 'phase': 'parse_right', 'error': 'unsupported node'}))
      (self.stage / 'build_right-telemetry.json').write_text(json.dumps({'phase': 'parse_right', 'samples': {}, 'warnings': ['node']}))
      (self.stage / 'left.plan').write_bytes(b'trial only')
    def is_alive(self): return False
  monkeypatch.setattr(parent, 'ROOT', root)
  monkeypatch.setattr(parent, 'readiness', lambda *args, **kwargs: (release, config.read_bytes(), 8 << 30, 6 << 30))
  monkeypatch.setattr(parent.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Process))
  result = parent.trial(lambda: True, partition_gpu_parity=True, partition_cut=360, trace_targets=[] if trace else None)
  assert result['state'] == 'failed' and result['diagnosis']['diagnosis_code'] == 'offline_gpu_stage_failed'
  assert not result['gpu_inference_verified'] and not result['production_engine_published']
  if trace:
    assert n16_partition_parity_status(root)['offline_left_gpu_trace']['state'] == 'failed'
    assert full_gpu.read_bytes() == prior_gpu
    assert (cache / 'nexo-n16-left-gpu-trace-result.json').is_file()
    assert original.read_bytes() == before and not list(cache.glob('nexo-n16-trial-*'))
    return
  assert result['gpu_telemetry']['build_right']['warnings'] == ['node']
  assert not list(cache.glob('nexo-n16-trial-*')) and original.read_bytes() == before
  assert n16_partition_parity_status(root)['offline_split_gpu_validation']['phase'] == 'parse_right'


@pytest.mark.parametrize('half', ['left', 'conv16', 'conv32', 'convmixed', 'norm16', 'norm32', 'normmixed'])
def test_builder_lowers_only_worker_priority_and_records_cpu_observations(tmp_path, monkeypatch, half):
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(gpu.os, 'nice', lambda delta: 5 if delta == 5 else pytest.fail('unexpected priority'))
  monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(__version__='10.3.0'))
  monkeypatch.setattr(gpu, 'memory_snapshot', lambda: {'cuda_memory_available': False})
  def build(stage, side, trt, mark, warnings, *, trace, pace_plan_write=False):
    assert not trace and side == half and pace_plan_write == (side != 'left')
    mark(role)
    raise RuntimeError('synthetic build failure')
  monkeypatch.setattr(gpu, 'build_half', build)
  role = 'build_' + half
  with pytest.raises(RuntimeError, match='synthetic build failure'):
    gpu.gpu_child(role, tmp_path, tmp_path)
  sample = json.loads((tmp_path / (role + '-telemetry.json')).read_text())['samples'][role]
  assert sample['worker_nice'] == 5 and sample['elapsed_s'] >= 0 and sample['worker_cpu_s'] >= 0


@pytest.mark.parametrize('carrot_profile,disable_fp16,paced,isolated_side', [
  (False, False, False, None), (True, False, False, None),
  (True, True, False, None), (True, True, True, None),
  (False, False, False, 'conv16'), (False, False, False, 'conv32')])
def test_carrot_builder_uses_upstream_flags_without_relaxing_resource_guards(tmp_path, monkeypatch, carrot_profile, disable_fp16, paced, isolated_side):
  from collections import deque
  from pathlib import Path

  class Config:
    max_aux_streams = 3
    def __init__(self):
      self.limits = {}
      self.flags = {'tf32'}
    def set_memory_pool_limit(self, pool, count):
      self.limits[pool] = count
    def get_memory_pool_limit(self, pool):
      return self.limits[pool]
    def clear_flag(self, flag):
      self.flags.discard(flag)
    def set_flag(self, flag):
      self.flags.add(flag)
    def get_flag(self, flag):
      return flag in self.flags
  config = Config()

  class Builder:
    max_threads = 8
    def __init__(self, logger):
      pass
    def create_network(self, flags):
      assert flags == (0 if carrot_profile else 4)
      assert self.max_threads == 1
      return object()
    def create_builder_config(self):
      return config
    def build_serialized_network(self, network, conf):
      assert conf.max_aux_streams == 0
      assert conf.builder_optimization_level == (3 if carrot_profile else 0)
      assert conf.flags == ({'fp16'} if carrot_profile and not disable_fp16 else set())
      assert conf.limits == {'workspace': 256 << 20, 'dram': 512 << 20}
      return b'unchanged-graph-plan'

  class Parser:
    def __init__(self, network, logger):
      pass
    def parse_from_file(self, filename):
      assert Path(filename) == original
      return True

  side = isolated_side or ('left' if disable_fp16 else 'right')
  original = tmp_path / ('left-trt.onnx' if disable_fp16 else side + '.onnx')
  original.write_bytes(b'original-graph')
  trt = SimpleNamespace(__version__='10.3.0', ILogger=object, Builder=Builder, OnnxParser=Parser,
                        BuilderFlag=SimpleNamespace(TF32='tf32', FP16='fp16'),
                        ProfilingVerbosity=SimpleNamespace(DETAILED='detailed'),
                        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=2),
                        MemoryPoolType=SimpleNamespace(WORKSPACE='workspace', TACTIC_DRAM='dram'))
  monkeypatch.setattr(gpu.shutil, 'disk_usage', lambda _: SimpleNamespace(free=4 << 30))
  phases = []
  result = gpu.build_half(tmp_path, side, trt, phases.append, deque(), carrot_profile=carrot_profile,
                          disable_fp16=disable_fp16, pace_plan_write=paced)
  assert ('write_left_no_fp16_plan' in phases) == paced
  assert ('plan_write_elapsed_ms' in result) == paced
  assert result['strongly_typed'] is not carrot_profile and not result['tf32']
  assert original.read_bytes() == b'original-graph'
  assert result['sha256'] == gpu.digest(tmp_path / (side + '.plan'))
  assert ('profiling_verbosity' in result) == bool(isolated_side)
  if isolated_side:
    assert config.profiling_verbosity == 'detailed'
    assert result['profiling_verbosity'] == 'DETAILED'
    assert result['parsed_onnx_sha256'] == gpu.digest(original)
  if carrot_profile:
    assert result['builder_profile'] == 'carrot_trt10_bounded'
    assert result['upstream_builder_blob'] == gpu.CARROT_BUILDER_BLOB
    assert result['optimization_level'] == 3 and result['fp16_builder_flag'] is not disable_fp16
    assert result['parsed_onnx_sha256'] == gpu.digest(original)


@pytest.mark.parametrize('profile,kwargs', [
  (True, {'partition_gpu_parity': False}), (True, {'partition_gpu_parity': True, 'trace_targets': ['conv-isolated']}),
  (False, {'partition_gpu_parity': True, 'trace_targets': ['precision-pair']}),
  (True, {'partition_gpu_parity': True, 'trace_targets': ['precision-pair', 'other']})])
def test_invalid_precision_mode_never_accesses_device(profile, kwargs):
  with pytest.raises(ValueError):
    trial(lambda: pytest.fail('device access'), partition_cut=360, carrot_builder_profile=profile, **kwargs)


def test_carrot_full_replay_keeps_both_engines(tmp_path, monkeypatch):
  receipt = accepted()
  monkeypatch.setattr(gpu, 'load_registry', lambda: (SPEC, None))
  calls = []
  def fake(target, args, role, *a, **kw):
    calls.append(role)
    if role == 'reference':
      assert not args[-1]
    elif role.startswith('build_'):
      assert args[-1] is True
    elif role == 'gpu_replay':
      assert len(args) == 3
    return {'ort_version': 'test', 'frames': 140, 'plan': receipt['boundary_transport'],
            'controller_and_cpu_worker_rss_bytes_sampled': 1024, 'gpu_parity_verified': False}
  monkeypatch.setattr(gpu, 'isolated_phase', fake)
  result = gpu.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, carrot_profile=True)
  assert calls == ['reference', 'probe', 'build_left', 'build_right', 'gpu_replay']
  assert not result['production_activation_allowed'] and not result['gpu_parity_verified']


@pytest.mark.parametrize('targets,key,stem', [
  (None, 'offline_carrot_builder_validation', 'carrot-builder'),
  ([], 'offline_carrot_left_trace', 'carrot-left-trace'),
  (['encoder-upstream'], 'offline_carrot_encoder_trace', 'carrot-encoder-upstream'),
  (['precision-pair'], 'offline_carrot_precision_pair', 'carrot-precision-pair'),
  (['precision-off'], 'offline_carrot_precision_off', 'carrot-precision-off')])
def test_carrot_profile_keeps_baseline_and_cpu_receipt_separate(tmp_path, monkeypatch, targets, key, stem):
  from openpilot.tools.jetson import nexo_n16_trt_trial as parent
  from openpilot.tools.jetson.manage import n16_partition_parity_status
  cache = tmp_path / 'cache'
  cache.mkdir()
  config = tmp_path / 'updates/nexo-ncm.json'
  config.parent.mkdir()
  config.write_bytes(b'display only')
  release = tmp_path / 'release'
  release.mkdir()
  (tmp_path / 'current').symlink_to(release)
  files = [cache / 'nexo-n16-split-gpu-parity-result.json',
           cache / 'nexo-n16-stateful-cpu-parity-result.json']
  if targets is not None:
    files += [cache / ('nexo-n16-carrot-builder-' + suffix + '.json') for suffix in ('result', 'memory')]
  if targets == ['precision-off']:
    files.append(cache / 'nexo-n16-carrot-precision-pair-result.json')
  if targets == ['encoder-upstream']:
    files += [cache / f'nexo-n16-{prior}-{suffix}.json' for prior in
              ('carrot-left-trace', 'carrot-precision-pair', 'carrot-precision-off', 'isolated-conv')
              for suffix in ('result', 'memory')]
  for p in files:
    p.write_bytes(b'{"state":"prior_evidence"}')
  class Process:
    pid = 12345
    exitcode = 0
    def __init__(self, target, args):
      self.stage = args[1]
      assert args[-1] is True and bool(args[-2]) == (targets is not None)
    def start(self):
      (self.stage / 'result.json').write_text(json.dumps({'state': 'failed', 'phase': 'build_left', 'error': 'synthetic failure'}))
    def is_alive(self):
      return False
  monkeypatch.setattr(parent, 'ROOT', tmp_path)
  monkeypatch.setattr(parent, 'readiness', lambda *a, **kw: (release, config.read_bytes(), 8 << 30, 6 << 30))
  monkeypatch.setattr(parent.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Process))
  result = parent.trial(lambda: True, partition_gpu_parity=True, partition_cut=360, carrot_builder_profile=True, trace_targets=targets)
  assert result['state'] == 'failed' and result['builder_profile'] == 'carrot_trt10_bounded'
  assert not result['gpu_parity_verified'] and not result['production_engine_published']
  assert all(p.read_bytes() == b'{"state":"prior_evidence"}' for p in files)
  assert n16_partition_parity_status(tmp_path)[key]['state'] == 'failed'
  assert all((cache / ('nexo-n16-' + stem + '-' + suffix + '.json')).is_file() for suffix in ('result', 'memory'))


@pytest.mark.parametrize('mode,damage', [('precision-pair', None), ('precision-pair', 'graph'), ('precision-pair', 'boundary'),
                                          ('precision-off', None), ('precision-off', 'boundary')])
def test_precision_pair_uses_same_one_frame_graph_and_all_boundaries(tmp_path, monkeypatch, mode, damage):
  receipt = accepted()
  monkeypatch.setattr(gpu, 'load_registry', lambda: (SPEC, None))
  calls = []
  def isolated(target, args, role, *a, **kw):
    calls.append(role)
    result = {'ort_version': 'test', 'frames': 1, 'controller_and_cpu_worker_rss_bytes_sampled': 100}
    if role == 'reference':
      assert args[-1] == (mode,)
    elif role == 'probe':
      result['plan'] = receipt['boundary_transport']
    elif role.startswith('build_'):
      assert kw['timeout_s'] == 900 and args[-1] is True
      assert not (tmp_path / 'left.plan').exists()
      (tmp_path / 'left.plan').touch()
      result['parsed_onnx_sha256'] = 'changed' if damage == 'graph' and role == 'build_left_no_fp16' else 'same'
    else:
      result['first_frame_left_ms'] = {'total': 1}
      if role == 'gpu_no_fp16' and mode == 'precision-pair':
        result['fp16_on_vs_off'] = {str(n): {'passed': True} for n in range(9)}
      result['boundary_errors'] = {str(n): {'passed': False} for n in range(8 if damage == 'boundary' else 9)}
    return result
  monkeypatch.setattr(gpu, 'isolated_phase', isolated)
  def run():
    return gpu.run_offline(tmp_path, tmp_path, tmp_path, receipt, lambda _: None, (mode,), carrot_profile=True)
  if damage:
    with pytest.raises(ValueError, match='ONNX changed|every approved'):
      run()
    if mode == 'precision-pair':
      assert 'gpu_no_fp16' not in calls
  elif mode == 'precision-off':
    result = run()
    assert calls == ['reference', 'probe', 'build_left_no_fp16', 'gpu_no_fp16']
    assert 'fp16_on_vs_off' not in result and result['gpu_parity_verified'] is False
  else:
    result = run()
    assert calls == ['reference', 'probe', 'build_left', 'gpu_plain', 'build_left_no_fp16', 'gpu_no_fp16']
    assert set(result['precision_boundary_errors']) == {'build_left', 'build_left_no_fp16'}
    assert not result['gpu_parity_verified'] and not result['production_activation_allowed']


@pytest.mark.parametrize('feeds', [{}, {'state': np.zeros((1,), dtype=np.float32)},
                                   {'state': np.zeros((1, 4), dtype=np.float16)}])
def test_gpu_handoff_rejects_stale_broadcast_or_retyped_inputs(feeds):
  session = object.__new__(gpu.GpuSession)
  session.inputs = {'state': None}
  session.engine = SimpleNamespace(host_input=lambda _: np.empty((1, 4), dtype=np.float32),
                                   run=lambda: pytest.fail('invalid input reached GPU'))
  with pytest.raises((TypeError, ValueError)):
    session.run(None, feeds)


@pytest.mark.parametrize('options', [{}, {'carrot_builder_profile': True, 'partition_gpu_parity': True},
                                     {'carrot_builder_profile': True, 'partition_gpu_parity': True, 'trace_targets': ['encoder-stages']}])
def test_management_detach_rejects_anything_except_short_probes(options):
  with pytest.raises(ValueError, match='first-frame'):
    trial(lambda: pytest.fail('access'), detach_short=True, **options)


@pytest.mark.parametrize('preset,stem', [('precision-pair', 'carrot-precision-pair'), ('conv-isolated', 'managed-isolated-conv'), ('conv-mixed', 'mixed-conv'), ('layernorm-isolated', 'isolated-layernorm')])
def test_detached_probe_keeps_lock_and_stops_before_worker_on_lost_offroad(tmp_path, preset, stem):
  import os
  from pathlib import Path
  import subprocess
  import time
  import fcntl
  script = tmp_path / 'launch.py'
  script.write_text("""
import sys, time
from pathlib import Path
from openpilot.tools.jetson import nexo_n16_trt_trial as n
root = Path(__file__).parent
class Guard:
  def __call__(self): return True
  def live_state(self):
    for _ in range(100):
      if (root / 'offroad_lost').exists(): break
      time.sleep(0.05)
    return False
if __name__ == '__main__':
  n.ROOT = root
  n.readiness = lambda guard, **kw: (root, b'config', 6<<30, 6<<30)
  print(n.trial(Guard(), partition_gpu_parity=True, partition_cut=360, carrot_builder_profile=sys.argv[1]=='precision-pair',
                trace_targets=[sys.argv[1]], detach_short=True)['state'])
""")
  cache = tmp_path / 'cache'
  cache.mkdir()
  env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[4]))
  prior = cache / 'nexo-n16-isolated-conv-result.json'
  prior.write_bytes(b'prior CLI measurement')
  managed = cache / 'nexo-n16-managed-isolated-conv-result.json'
  if preset == 'conv-mixed':
    managed.write_bytes(b'previous managed measurement')
  proc = subprocess.run([sys.executable, str(script), preset], env=env, capture_output=True, timeout=10, check=True)
  assert proc.stdout.strip() == b'accepted'
  receipt = cache / f'nexo-n16-{stem}-result.json'
  try:
    assert json.loads(receipt.read_text())['state'] == 'running'
    with (cache / 'nexo-engine-preparation.lock').open('a') as lock, pytest.raises(BlockingIOError):
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  finally:
    (tmp_path / 'offroad_lost').touch()
  for _ in range(100):
    report = json.loads(receipt.read_text())
    if report['state'] == 'failed':
      break
    time.sleep(0.05)
  assert report['state'] == 'failed' and 'Offroad state lost' in report['error']
  assert report['artifacts_deleted'] and not report['production_engine_published']
  assert prior.read_bytes() == b'prior CLI measurement'
  if preset == 'conv-mixed':
    assert managed.read_bytes() == b'previous managed measurement'


@pytest.mark.parametrize('name,expected', [('n16_precision_pair', ['precision-pair']), ('n16_precision_off', ['precision-off']), ('n16_boundary_trace', []),
                                           ('n16_encoder_trace', ['encoder-upstream']), ('n16_conv_isolated', ['conv-isolated']), ('n16_conv_mixed', ['conv-mixed']), ('n16_layernorm', ['layernorm-isolated'])])
def test_management_short_command_uses_installed_cli_and_only_fixed_arguments(monkeypatch, name, expected):
  from pathlib import Path
  from openpilot.tools.jetson import manage
  monkeypatch.setattr(Path, 'is_file', lambda _: True)
  key = '/opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519'
  monkeypatch.setattr(sys, 'argv', ['-', 'start_engine_experiment', '--confirmed-offroad', 'comma', name, '--identity-file', key])
  def launch(cmd, **kw):
    assert cmd == ['/opt/carrot-jetlink/venv/bin/python', '-m', 'openpilot.tools.jetson.nexo_n16_trt_trial',
                   '--comma-ssh', 'comma@192.168.100.127', '--partition-gpu-parity', '--partition-cut', '360',
                   *([] if name in ('n16_conv_isolated', 'n16_conv_mixed', 'n16_layernorm') else ['--carrot-builder-profile']), '--detach-short', '--gpu-trace-left', *expected, '--identity-file', key]
    assert kw['cwd'] == Path('/opt/carrot-jetlink/current')
    return SimpleNamespace(returncode=0, stdout='{"state":"accepted"}')
  monkeypatch.setattr(manage.subprocess, 'run', launch)
  assert manage.handle('start_engine_experiment')['experiment']['state'] == 'accepted'
  sys.argv[2] = '--confirmed-parked'
  with pytest.raises(ValueError):
    manage.handle('start_engine_experiment')


def test_interrupted_precision_receipts_expose_measured_side_and_unreplayed_build(tmp_path):
  from openpilot.tools.jetson.nexo_n16_trt_trial import precision_receipts
  for role, data in [('build_left', {'bytes': 411874052}), ('build_left_no_fp16', {'bytes': 823856068}),
                     ('gpu_plain', {'first_frame_left_ms': {'total': 63.58},
                                    'boundary_errors': {'add_27': {'passed': False}, 'other': {'passed': True}}})]:
    (tmp_path / (role + '-result.json')).write_text(json.dumps(data))
  result = precision_receipts(tmp_path)
  assert set(result['engines']) == {'build_left', 'build_left_no_fp16'}
  assert result['first_frame_left_ms'] == {'build_left': {'total': 63.58}}
  assert result['failing_boundaries'] == {'build_left': ['add_27']}
  assert 'fp16_on_vs_off' not in result


def test_guard_pressure_window_missing_reset_and_gpu_samples(tmp_path, monkeypatch):
  from openpilot.tools.jetson import manage
  from openpilot.tools.jetson.nexo_n16_diagnostics import guard_load_sample, guard_load_window
  monkeypatch.setattr(manage, '_gpu_evidence', lambda: {'gpu': [{'load_pct': 99.9}]})
  (tmp_path / 'cpu').write_text('some avg10=1.00 total=1000\nfull avg10=1.00 total=0')
  (tmp_path / 'io').write_text('some total=80')
  import os
  dev = tmp_path.stat().st_dev
  device = tmp_path / f'{os.major(dev)}:{os.minor(dev)}'
  device.mkdir()
  (device / 'stat').write_text('0 0 80 0 0 0 200 0 0 60')
  meminfo = tmp_path / 'meminfo'
  meminfo.write_text('Dirty: 11 kB\nWriteback: 3 kB\n')
  before = guard_load_sample(tmp_path, tmp_path, tmp_path, meminfo)
  meminfo.unlink()
  (device / 'stat').write_text('0 0 82 0 0 0 203 0 0 80')
  (tmp_path / 'cpu').write_text('some total=2150')
  (tmp_path / 'io').write_text('some total=20')
  monkeypatch.setattr(manage, '_gpu_evidence', lambda: {'gpu': []})
  assert guard_load_window(before, guard_load_sample(tmp_path, tmp_path, tmp_path, meminfo)) == {
    'system_stall_ms': {'cpu': 1.15}, 'data_disk_delta': {'read_bytes': 1024, 'written_bytes': 1536, 'busy_ms': 20},
    'system_writeback_before': {'Dirty_bytes': 11264, 'Writeback_bytes': 3072}, 'system_writeback_after': {},
    'gpu_pct_before': 99.9, 'gpu_pct_after': None}


def test_ssh_timeout_during_second_build_keeps_partial_pair_and_stops_worker(tmp_path, monkeypatch):
  from openpilot.tools.jetson import nexo_n16_trt_trial as parent
  from openpilot.tools.jetson.manage import n16_partition_parity_status
  from openpilot.tools.jetson.ssh_preflight import SSHFailure
  cache = tmp_path / 'cache'
  cache.mkdir()
  class Worker:
    pid = 12345
    def __init__(self, target, args):
      self.stage = args[1]
      self.alive = False
    def start(self):
      self.alive = True
      for name, record in [('result', {'phase': 'build_left_no_fp16'}),
                           ('build_left-result', {'bytes': 100}), ('gpu_plain-result', {
                             'boundary_errors': {'add_27': {'passed': False}}, 'first_frame_left_ms': {'total': 63.58}})]:
        parent.save_json(self.stage / (name + '.json'), record)
    def is_alive(self): return self.alive
    def join(self, timeout=None): pass
    def terminate(self): self.alive = False
  class Guard:
    def live_state(self):
      stage, = cache.glob('nexo-n16-trial-*')
      parent.save_json(stage / 'result.json', {'phase': 'built_left'})
      parent.save_json(stage / 'build_left_no_fp16-result.json', {'bytes': 200})
      self.last = {'code': 'SSH_TIMEOUT', 'recommendation': 'test', 'timeout_s': 7, 'remote_step': 'ssh_before_remote_marker',
                   'ssh_command_ms': 7010, 'elapsed_ms': 9158, 'stderr': 'private'}
      raise SSHFailure(self.last)
  monkeypatch.setattr(parent, 'ROOT', tmp_path)
  monkeypatch.setattr(parent, 'readiness', lambda *a, **kw: (tmp_path, b'config', 6 << 30, 6 << 30))
  monkeypatch.setattr(parent.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Worker))
  monkeypatch.setattr(parent.os, 'getpgid', lambda pid: 1)
  saved_phases = []
  save = parent.save_json
  def observe(path, value):
    if path.name == 'nexo-n16-carrot-precision-pair-result.json':
      saved_phases.append(value.get('phase'))
    save(path, value)
  monkeypatch.setattr(parent, 'save_json', observe)
  report = parent.trial(Guard(), partition_gpu_parity=True, partition_cut=360, carrot_builder_profile=True,
                        trace_targets=['precision-pair'])
  assert 'preflight' in saved_phases and 'build_left_no_fp16' not in saved_phases
  assert report['state'] == 'failed' and report['diagnosis']['diagnosis_code'] == 'offline_gpu_ssh_guard_failed'
  assert report['guard_window']['phase_before'] == 'build_left_no_fp16' and report['guard_window']['phase_after'] == 'built_left'
  assert report['phase'] == 'built_left' and report['artifacts_deleted'] and not list(cache.glob('nexo-n16-trial-*'))
  assert not report['gpu_parity_verified'] and not report['production_engine_published']
  status = n16_partition_parity_status(tmp_path)['offline_carrot_precision_pair']
  assert status['engines']['build_left_no_fp16']['bytes'] == 200 and status['first_frame_left_ms'] == {'build_left': {'total': 63.58}}
  assert status['ssh_guard']['ssh_command_ms'] == 7010 and status['ssh_guard']['elapsed_ms'] == 9158
  assert 'private' not in json.dumps(status)


def test_off_plan_paces_dirty_bytes_and_hashes_serialized_source(tmp_path, monkeypatch):
  block = 256
  data = bytes(range(256)) * 2 + b'last'
  path = tmp_path / 'left.plan'
  sync_offsets, pauses = [], []
  monkeypatch.setattr(gpu, 'PLAN_WRITE_BLOCK', block)
  monkeypatch.setattr(gpu, 'PLAN_WRITE_BYTES_PER_S', block * 2)
  monkeypatch.setattr(gpu.shutil, 'disk_usage', lambda _: SimpleNamespace(free=4 << 30))
  monkeypatch.setattr(gpu.os, 'fdatasync', lambda fd: sync_offsets.append(gpu.os.fstat(fd).st_size))
  monkeypatch.setattr(gpu.time, 'monotonic', lambda: 10.0)
  monkeypatch.setattr(gpu.time, 'sleep', pauses.append)
  receipt = gpu.write_offline_plan(path, memoryview(data))
  assert sync_offsets == [256, 512, 516] and pauses == [0.5, 0.5]
  assert data == path.read_bytes() and receipt['sha256'] == gpu.digest(path)
  with pytest.raises(FileExistsError):
    gpu.write_offline_plan(path, memoryview(b'different'))
  assert data == path.read_bytes()


@pytest.mark.parametrize('problem', ['reserve', 'sync'])
def test_off_plan_stops_without_receipt_on_write_failure(tmp_path, monkeypatch, problem):
  monkeypatch.setattr(gpu, 'PLAN_WRITE_BLOCK', 5)
  monkeypatch.setattr(gpu.time, 'sleep', lambda _: None)
  space = iter([4 << 30, gpu.DISK_FLOOR])
  monkeypatch.setattr(gpu.shutil, 'disk_usage', lambda _: SimpleNamespace(free=next(space)))
  if problem == 'sync':
    def fail(_):
      raise OSError('device error')
    monkeypatch.setattr(gpu.os, 'fdatasync', fail)
  with pytest.raises((RuntimeError, OSError), match='reserve|device error'):
    gpu.write_offline_plan(tmp_path / 'left.plan', memoryview(b'1234567890'))
  assert (tmp_path / 'left.plan').read_bytes() == b'12345'
