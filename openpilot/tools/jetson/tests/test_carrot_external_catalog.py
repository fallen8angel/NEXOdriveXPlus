import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_catalog as catalog, carrot_external_stage as staging
from openpilot.tools.jetson import carrot_external_trial as external, manage, nexo_n16_trt_trial as trial
from openpilot.tools.jetson.carrot_external_replay import replay


def test_reviewed_catalog_preserves_n16_and_platform_identities():
  data = catalog.inventory()
  assert data['external_default'] == 'n16'
  rows = {r['id']: r for r in data['candidates']}
  assert rows['n16']['navigation_inputs'] and rows['n16']['packed_outputs'] == 18580
  assert not rows['light-speed-2']['navigation_inputs'] and rows['light-speed-2']['packed_outputs'] == 18452
  assert rows['light-speed-2']['onnx_sha256'] != rows['light-speed-2']['egpu_sha256']
  assert rows['flip-flop']['onnx_sha256'] == rows['md-v3']['onnx_sha256']
  assert rows['flip-flop']['egpu_sha256'] != rows['md-v3']['egpu_sha256']
  with pytest.raises(ValueError, match='retired'):
    catalog.candidate('md-v3')


def test_catalog_pin_changes_require_review(monkeypatch):
  monkeypatch.setattr(external, 'candidate', lambda key: ({}, {'sha256': '0' * 64}))
  with pytest.raises(ValueError, match='review'):
    external.trial_spec()


def test_read_only_web_inventory_handles_older_install_and_stale_receipts(tmp_path):
  assert manage.carrot_catalog_status(tmp_path)['ok'] is False
  dest = tmp_path / 'current/openpilot/tools/jetson' / catalog.SNAPSHOT.name
  dest.parent.mkdir(parents=True)
  dest.write_bytes(catalog.SNAPSHOT.read_bytes())
  cache = tmp_path / 'cache'
  cache.mkdir()
  (cache / 'nexo-carrot-light-speed-2-3-result.json').write_text(json.dumps(
    {'candidate': 'light-speed-2', 'phase': 'trt_build', 'state': 'failed', 'error': 'reserve', 'upstream_commit': 'old'}))
  status = manage.carrot_catalog_status(tmp_path)
  assert status['recorded_trials']['3']['upstream_commit'] == 'old'
  assert '140' not in status['recorded_trials']
  assert all(row['file_status'] == 'not_observed' for row in status['candidates'])
  assert status['production_activation_allowed'] is False


@pytest.mark.parametrize('opts', [{'external_frames': 1}, {'external_frames': True}, {'external_frames': 4},
  {'external_frames': 3, 'partition_gpu_parity': True}, {'external_frames': 140, 'retain_checked_prepatch': True}])
def test_isolated_mode_rejects_unapproved_options(opts):
  with pytest.raises(ValueError, match='isolated replay'):
    trial.trial(lambda: pytest.fail('No work may start'), **opts)


def test_refuses_unsafe_source_and_avoids_duplicate(tmp_path):
  cache = tmp_path / 'cache/models'
  cache.mkdir(parents=True)
  spec = {'sha256': hashlib.sha256(b'model').hexdigest(), 'nbytes': 5}
  target = cache / (spec['sha256'][:16] + '.onnx')
  target.write_bytes(b'model')
  assert external.source_path(tmp_path, spec) == target
  target.write_bytes(b'other')
  with pytest.raises(ValueError, match='differs'):
    external.source_path(tmp_path, spec)
  target.unlink()
  target.symlink_to(tmp_path / 'missing')
  with pytest.raises(ValueError, match='symlink'):
    external.source_path(tmp_path, spec)


def test_fe_storage_check_does_not_load_the_downloader():
  # Other tests use the management API, which imports urllib.request on its own.
  script = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from openpilot.tools.jetson import carrot_external_stage as stage
stage.read_report = lambda _: {}
try:
  stage.protected_data(Path('/missing'))
except ValueError:
  pass
else:
  raise AssertionError('unprotected storage accepted')
assert 'urllib.request' not in sys.modules
assert 'openpilot.tools.jetson.carrot_external_trial' not in sys.modules
assert 'openpilot.tools.jetson.nexo_n16_trt_trial' not in sys.modules
"""
  subprocess.run([sys.executable, '-ISB', '-c', script, str(Path(__file__).resolve().parents[4])], check=True)


def test_stage_model_requires_offroad_first():
  with pytest.raises(RuntimeError, match='Offroad'):
    staging.stage_model(Path('/missing'), lambda: False)


@pytest.mark.parametrize('condition', ['success', 'digest', 'offroad_lost', 'disk'])
def test_stage_atomic_and_private(tmp_path, monkeypatch, condition):
  class Response(io.BytesIO):
    def geturl(self):
      return 'https://upload.shind0.synology.me/models/test'

  spec = {'sha256': hashlib.sha256(b'model').hexdigest(), 'nbytes': 5}
  monkeypatch.setattr(external, 'trial_spec', lambda: ({'models': {external.MODEL_ID: {'onnx_url': Response().geturl()}}}, spec))
  monkeypatch.setattr(staging, 'protected_data', lambda root: None)
  monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **kw: Response(b'other' if condition == 'digest' else b'model'))
  monkeypatch.setattr(staging.shutil, 'disk_usage', lambda _: SimpleNamespace(free=1 if condition == 'disk' else 5 << 30))
  for path in ('current', 'updates', 'cache/models', 'cache/engines'):
    (tmp_path / path).mkdir(parents=True)
  plan = tmp_path / 'cache/engines/existing.plan'
  plan.write_bytes(b'keep')
  config = tmp_path / 'updates/nexo-ncm.json'
  config.write_text('{"transport":"ncm-tcp","display_only":true}')
  guards = iter((True, True, condition != 'offroad_lost', True, True))
  def call():
    return staging.stage_model(tmp_path, lambda: next(guards))
  if condition == 'success':
    assert call()['state'] == 'verified_research_file'
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('Repeated download'))
    assert call()['state'] == 'already_verified'
  else:
    with pytest.raises((RuntimeError, ValueError)):
      call()
    assert not list((tmp_path / 'cache/nexo-carrot-research').iterdir())
  assert plan.read_bytes() == b'keep'
  assert json.loads(config.read_text())['display_only']


class Session:
  def __init__(self):
    self.states = []
    def port(name):
      return SimpleNamespace(name=name, type='tensor(float)', shape=[1])
    self.inputs = [port('action_t'), port('state_feat_q')]
    self.outputs = [port('outputs'), port('next_state_feat_q')]

  def get_inputs(self):
    return self.inputs

  def get_outputs(self):
    return self.outputs

  def run(self, _, feeds):
    self.states.append(float(feeds['state_feat_q'][0]))
    return [feeds['action_t'].copy(), feeds['state_feat_q'] + 1]


def test_replay_uses_independent_states_and_identical_external_inputs():
  spec = {'input_shapes': {'action_t': [1], 'state_feat_q': [1]}, 'output_shapes': {'outputs': [1], 'next_state_feat_q': [1]}}
  a, b = Session(), Session()
  x, y = replay(a, spec, 140), replay(b, spec, 140)
  assert a.states == b.states == list(range(140))
  assert x['input_sequence_sha256'] == y['input_sequence_sha256']
  assert x['packed_output_sequence_sha256'] == y['packed_output_sequence_sha256']
  assert not x['numerical_parity_verified']
  spec['output_shapes']['outputs'] = [2]
  with pytest.raises(ValueError, match='interface'):
    replay(a, spec, 3)


def test_engine_adapter_checks_pinned_buffers_and_rejects_lossy_bytes():
  class Engine:
    inputs = {'new_img': SimpleNamespace(shape=(2,), dtype=np.dtype('float16'))}
    outputs = {'next_state_img_q': SimpleNamespace(shape=(2,), dtype=np.dtype('float16'))}
    array = np.zeros(2, dtype=np.float16)

    def host_input(self, _):
      return self.array

    def run(self):
      return {'next_state_img_q': self.array}

  engine = Engine()
  ports = {'inputs': [{'name': 'new_img', 'shape': [2], 'type': 'tensor(uint8)'}],
           'outputs': [{'name': 'next_state_img_q', 'shape': [2], 'type': 'tensor(uint8)'}]}
  adapter = external.ReplayEngine(engine, ports)
  pixels = np.array([0, 255], dtype=np.uint8)
  assert np.array_equal(adapter.run(None, {'new_img': pixels})[0], pixels)
  engine.run = lambda: {'next_state_img_q': np.array([0., 1.25], dtype=np.float16)}
  with pytest.raises(ValueError, match='exact'):
    adapter.run(None, {'new_img': pixels})
  ports['inputs'][0]['shape'] = [3]
  with pytest.raises(ValueError, match='binding'):
    external.ReplayEngine(engine, ports)


@pytest.mark.parametrize('frames,offset,accepted', [(3, 0., False), (140, 0., True), (140, 0.01, False)])
def test_gpu_replay_checks_all_frames_and_outputs(tmp_path, monkeypatch, frames, offset, accepted):
  import sys
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import save_arrays
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json, read_report
  session = Session()
  spec = {'input_shapes': {'action_t': [1], 'state_feat_q': [1]},
          'output_shapes': {'outputs': [1], 'next_state_feat_q': [1]}}
  cpu = replay(session, spec, frames, lambda i, v: save_arrays(tmp_path / f'ref-{i}.npz', v))
  save_json(tmp_path / 'cpu_reference.json', cpu)
  save_json(tmp_path / 'ports.json', {'inputs': [vars(p) for p in session.inputs], 'outputs': [vars(p) for p in session.outputs]})
  (tmp_path / 'research.plan').write_bytes(b'offline')
  save_json(tmp_path / 'trt_build.json', {'sha256': hashlib.sha256(b'offline').hexdigest(), 'bytes': 7})

  class FakeEngine:
    def __init__(self, _):
      self.inputs, self.outputs = [
        {p.name: SimpleNamespace(dtype=np.dtype('float32'), shape=(1,), host=np.zeros(1, np.float32)) for p in ports}
        for ports in (session.inputs, session.outputs)]

    def host_input(self, name):
      return self.inputs[name].host

    def run(self):
      return {'outputs': self.inputs['action_t'].host.copy() + np.float32(offset),
              'next_state_feat_q': self.inputs['state_feat_q'].host.copy() + 1}

    def capture_graph(self):
      return True

    def close(self):
      pass

  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt.engine', SimpleNamespace(TrtEngine=FakeEngine))
  monkeypatch.setattr(sys, 'path', list(sys.path))
  external._phase('gpu_replay', tmp_path, tmp_path, spec, tmp_path, frames)
  receipt = read_report(tmp_path / 'gpu_replay.json')
  assert receipt['outside_tolerance'] == (frames if offset else 0)
  assert receipt['numerical_parity_verified'] is accepted
  assert receipt['input_sequence_sha256'] == cpu['input_sequence_sha256']
  for statistic in ('mean', 'p95', 'max'):
    assert receipt['offline_frame_with_observer_ms'][statistic] >= receipt['synthetic_loop_ms'][statistic] >= receipt['session_run_ms'][statistic]


def test_candidate_rechecks_offroad_before_worker(tmp_path, monkeypatch):
  cache, release = tmp_path / 'cache', tmp_path / 'current'
  cache.mkdir()
  release.mkdir()
  (tmp_path / 'updates').mkdir()
  (tmp_path / 'updates/nexo-ncm.json').write_bytes(b'original')
  monkeypatch.setattr(trial, 'ROOT', tmp_path)
  monkeypatch.setattr(trial, 'readiness', lambda *a, **kw: (release, b'original', 8 << 30, 7 << 30))
  result = trial.trial(lambda: False, external_frames=3)
  assert result['state'] == 'failed' and result['gpu_inference_verified'] is False
  assert result['gpu_parity_verified'] is False and result['artifacts_deleted'] is True
  assert not list(cache.glob('nexo-n16*')) and not list(cache.glob('*.plan'))


@pytest.mark.parametrize('captured,perturb,expected', [(False, False, 'plain_enqueue'), (True, False, 'cuda_graph_anchor_matched'),
                                                       (True, True, None)])
def test_capture_requires_exact_matched_anchor(captured, perturb, expected):
  values = iter((1., 2. if perturb else 1.))
  engine = SimpleNamespace(inputs={}, run=lambda: {'outputs': np.array([next(values)])}, capture_graph=lambda: captured)
  if expected:
    assert external.check_cuda_graph(engine) == expected
  else:
    with pytest.raises(ValueError, match='differs'):
      external.check_cuda_graph(engine)


@pytest.mark.parametrize(('state', 'fields', 'frames', 'expected'), [
  ('running', {'boot_id': 'boot', 'observed_monotonic': 89}, 3, 'offline_running'),
  ('running', {'boot_id': 'previous', 'observed_monotonic': 89}, 3, 'progress_unconfirmed'),
  ('running', {'boot_id': 'boot', 'observed_monotonic': 40}, 3, 'progress_unconfirmed'),
  ('failed', {'phase': 'trt_build', 'stop_reason': 'host_memory_guard'}, 3, 'memory_guard'),
  ('failed', {'phase': 'trt_build', 'error': 'N16 trial memory reserve below 2 GiB; stopping'}, 3, 'memory_guard'),
  ('failed', {'phase': 'trt_build', 'stop_reason': 'builder_worker_failed'}, 3, 'engine_build_failed'),
  ('failed', {'phase': 'trt_build', 'error': 'SSH_TIMEOUT'}, 3, 'trial_stopped'),
  ('candidate_short_match', {}, 3, 'gpu_executed'),
  ('candidate_parity_passed', {}, 3, 'gpu_executed'),
  ('candidate_parity_passed', {}, 140, 'offline_parity_verified'),
  ('candidate_accuracy_failed', {'gpu_replay': {'frames': 140, 'outside_tolerance': 2368}}, 140, 'parity_failed'),
])
def test_offline_evidence(state, fields, frames, expected):
  row = {'state': state, 'gpu_inference_verified': True, 'gpu_parity_verified': True,
         'gpu_replay': {'frames': frames, 'outside_tolerance': 0, 'numerical_parity_verified': True}, **fields}
  built = state.startswith('candidate')
  assert manage.offline_stage(row, frames, built, 'boot', 95) == expected


def test_tactic128_preserves_old_receipts_even_on_abort(tmp_path, monkeypatch):
  cache, release = tmp_path / 'cache', tmp_path / 'current'
  cache.mkdir()
  release.mkdir()
  (tmp_path / 'updates').mkdir()
  (tmp_path / 'updates/nexo-ncm.json').write_bytes(b'original')
  baseline = cache / 'nexo-carrot-light-speed-2-3-result.json'
  baseline.write_bytes(b'original evidence')
  monkeypatch.setattr(trial, 'ROOT', tmp_path)
  monkeypatch.setattr(trial, 'readiness', lambda *a, **kw: (release, b'original', 8 << 30, 7 << 30))
  result = trial.trial(lambda: False, external_frames=3, external_tactic128=True)
  assert result['state'] == 'failed' and not result['gpu_inference_verified']
  assert result['tactic_dram_mib'] == 128 and result['after_cleanup_available_bytes'] > 0
  assert (cache / 'nexo-carrot-light-speed-2-3-tactic128-result.json').is_file()
  assert baseline.read_bytes() == b'original evidence'
  for frames in (None, 140):
    with pytest.raises(ValueError, match='isolated replay'):
      trial.trial(lambda: pytest.fail('must refuse before launch'), external_frames=frames, external_tactic128=True)


def test_hash_verified_metadata_not_reused_for_replaced_model(tmp_path, monkeypatch):
  spec = {'sha256': hashlib.sha256(b'model').hexdigest(), 'nbytes': 5}
  cache = tmp_path / 'cache'
  model = cache / 'models' / (spec['sha256'][:16] + '.onnx')
  model.parent.mkdir(parents=True)
  model.write_bytes(b'model')
  identity = []
  external.source_path(tmp_path, spec, verified_identity=identity)
  model.write_bytes(b'wrong')
  with pytest.raises(ValueError, match='changed'):
    staging.record_verified_file(cache, model, spec, 'already_verified', identity)


@pytest.mark.parametrize('build_reserve', [2 << 30, (2 << 30) - 1])
def test_worker_reaps_cpu_and_prepatch_before_build_and_checks_reserve(tmp_path, monkeypatch, build_reserve):
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  for action in ('setsid', 'nice'):
    monkeypatch.setattr(external.os, action, lambda *args: None)
  monkeypatch.setattr(external, 'source_path', lambda *args: tmp_path / 'model')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'pinned')
  readings = iter([5 << 30, 6 << 30, 5 << 30, 6 << 30, build_reserve, 5 << 30, 5 << 30, 5 << 30])
  monkeypatch.setattr(trial, 'mem_available', lambda: next(readings))
  events = []
  class Job:
    pid = 4321
    def __init__(self, target, args):
      self.role = args[0]
      assert args[-1] == 128
    def start(self):
      events.append(('start', self.role))
    def join(self):
      events.append(('exit', self.role))
      self.exitcode = 0
      save_json(tmp_path / (self.role + '.json'), {'outside_tolerance': 0, 'numerical_parity_verified': False})
  monkeypatch.setattr(external.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Job))
  external.worker(tmp_path, tmp_path, tmp_path, 3, 128)
  result = read_report(tmp_path / 'result.json')
  roles = external.PHASES if build_reserve == 2 << 30 else external.PHASES[:2]
  assert events == [(event, role) for role in roles for event in ('start', 'exit')]
  handoffs = read_report(tmp_path / 'phase-handoffs.json')
  assert handoffs['cpu_reference']['exit_code'] == 0 and handoffs['trt_build']['before_spawn_available_bytes'] == build_reserve
  if build_reserve < 2 << 30:
    assert result['stop_reason'] == 'host_memory_guard' and not result['gpu_inference_verified']
    assert 'after_exit_available_bytes' not in handoffs['trt_build']


def test_tighter_builder_reports_effective_entry_and_keeps_parser_evidence(tmp_path, monkeypatch):
  from contextlib import contextmanager
  from openpilot.tools.jetson import nexo_n16_trt_memory as memory
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  patched = tmp_path / 'patched.onnx'
  patched.write_bytes(b'synthetic')
  save_json(tmp_path / 'onnx_prepatch.json', {'sha256': trial.digest(patched)})
  @contextmanager
  def bounded(vendor, limit, **kwargs):
    assert limit == 128 and kwargs['allow_tighter_tactic'] and kwargs['no_compilation_cache']
    vendor.verified = kwargs['on_verified']
    yield
  def build(source, plan, report, **opts):
    assert opts == {'fp16': True, 'optimization_level': 0, 'workspace': 256 << 20}
    for pct in (0, 0, 0.5, 1):
      report('parse', pct, '')
    vendor.verified()
    raise RuntimeError('simulated build failure')
  vendor = SimpleNamespace(build_engine=build)
  monkeypatch.setattr(memory, 'bounded_vendor_builder', bounded)
  monkeypatch.setattr(trial, '_vendor', lambda *args, **kwargs: vendor)
  monkeypatch.setattr(external.sys, 'path', external.sys.path.copy())
  with pytest.raises(RuntimeError, match='simulated'):
    external._phase('trt_build', tmp_path, patched, {}, tmp_path, 3, 128)
  assert read_report(tmp_path / 'builder-profile.json')['tactic_dram_mib'] == 128
  marks = read_report(tmp_path / 'builder-checkpoints.json')['events']
  assert [m['point'] for m in marks] == ['start', 'progress_100pct']
  assert all(m['process_peak_rss_bytes'] > 0 for m in marks)
  assert not (tmp_path / 'trt_build.json').exists()


@pytest.mark.parametrize(('frames', 'builder_role'), [(None, 'parser_memory'), (3, 'trt_build')])
def test_external_supervisor_attributes_only_its_live_trt_child(tmp_path, monkeypatch, frames, builder_role):
  import multiprocessing
  import os
  import time
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json, system_sample, Timeline
  ctx = multiprocessing.get_context('fork')
  release_child = ctx.Event()
  owner_ready = ctx.Event()
  def phase(role, release, source, spec, stage, count, tactic):
    assert role in (('onnx_prepatch', 'parser_memory') if frames is None else external.PHASES)
    if role == builder_role:
      (stage / 'trt-owner').write_text(str(os.getpid()))
      # Signal only after the marker has been written and closed. File existence
      # alone can be observed between open/truncate and write.
      owner_ready.set()
      assert release_child.wait(10)
    save_json(stage / (role + '.json'), {'state': 'parser_memory_probe_complete', 'outside_tolerance': 0,
                                        'numerical_parity_verified': False})
  monkeypatch.setattr(external, '_phase', phase)
  monkeypatch.setattr(external, 'source_path', lambda *_: tmp_path / 'model')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  monkeypatch.setattr(external.multiprocessing, 'get_context', lambda _: ctx)
  controller = ctx.Process(target=external.worker, args=(tmp_path, tmp_path, tmp_path, frames))
  controller.start()
  try:
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
      row = read_report(tmp_path / 'result.json')
      if row.get('builder_pid') and owner_ready.is_set():
        break
      time.sleep(.02)
    else:
      pytest.fail('Timed out waiting for builder PID and completed owner marker')
    assert row['phase'] == builder_role
    assert row['builder_pid'] == int((tmp_path / 'trt-owner').read_text()) != controller.pid
    sample = system_sample(controller.pid, isolated_group=True, expected_builder_pid=row['builder_pid'])
    trace = Timeline()
    trace.record(sample, builder_role)
    assert trace.builder_samples == 1 and trace.maximum_builder_rss_bytes > 0
    assert sample['builder_RssAnon_bytes'] > 0 and sample['builder_RssFile_bytes'] > 0
    alien = system_sample(controller.pid, isolated_group=True, expected_builder_pid=os.getpid())
    assert alien['builder_rss_bytes'] is None
  finally:
    release_child.set()
    controller.join(timeout=10)
    if controller.is_alive():
      controller.kill()
      controller.join()
  assert controller.exitcode == 0
  result = read_report(tmp_path / 'result.json')
  assert 'builder_pid' not in result
  if frames is None:
    assert result['state'] == 'external_parser_memory_complete' and not result['gpu_inference_verified']
    assert not any((tmp_path / (p + '.json')).exists() for p in ('cpu_reference', 'trt_build', 'gpu_replay'))
  else:
    assert result['state'] == 'candidate_short_match'


def test_parser_only_shares_offroad_gate_and_preserves_replay_receipts(tmp_path, monkeypatch):
  release, cache = tmp_path / 'current', tmp_path / 'cache'
  cache.mkdir()
  release.mkdir()
  (tmp_path / 'updates').mkdir()
  (tmp_path / 'updates/nexo-ncm.json').write_bytes(b'original')
  baseline = [cache / f'nexo-carrot-light-speed-2-{suffix}-result.json' for suffix in ('3', '3-tactic128', '140')]
  for path in baseline:
    path.write_bytes(b'previous')
  monkeypatch.setattr(trial, 'ROOT', tmp_path)
  monkeypatch.setattr(trial, 'readiness', lambda *a, **kw: (release, b'original', 8 << 30, 7 << 30))
  result = trial.trial(lambda: False, external_parser_only=True)
  assert result['state'] == 'failed' and result['artifacts_deleted']
  assert result['parser_only'] and result['requested_frames'] == 0
  assert result['builder_rss_samples'] == 0 and result['maximum_builder_rss_bytes_sampled'] is None
  assert not result['engine_build_attempted'] and not result['gpu_inference_verified']
  assert all(path.read_bytes() == b'previous' for path in baseline)
  assert (cache / 'nexo-carrot-light-speed-2-parser-memory-result.json').is_file()
  for opts in ({'external_frames': 3}, {'external_tactic128': True}, {'partition_gpu_parity': True}):
    with pytest.raises(ValueError):
      trial.trial(lambda: pytest.fail('invalid mode'), external_parser_only=True, **opts)


def test_parser_memory_completion_cannot_qualify_inference():
  row = {'state': 'external_parser_memory_complete', 'parser_memory': {'state': 'parser_memory_probe_complete'},
         'engine_build_attempted': False, 'gpu_inference_verified': False, 'parser_only': True}
  assert manage.offline_stage(row, 0, False, 'boot', 12) == 'parser_measured'
  assert manage.offline_stage(row, 0, True, 'boot', 12) == 'unverified'
  assert manage.offline_stage({**row, 'gpu_inference_verified': True}, 0, False, 'boot', 12) == 'unverified'


def test_parser_study_captures_distinct_memory_views_without_serializing(tmp_path, monkeypatch):
  from openpilot.tools.jetson import nexo_n16_parser_memory as parser
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  parsed = []
  class Logger:
    WARNING = 1
    def __init__(self, _):
      pass
  vendor = SimpleNamespace(network_flags=lambda: 0, trt=SimpleNamespace(
    __version__='10.3.0', Logger=Logger, Builder=lambda _: SimpleNamespace(
      create_network=lambda flags: SimpleNamespace(num_layers=5)),
    OnnxParser=lambda *_: SimpleNamespace(parse_from_file=lambda path: parsed.append(path) is None)))
  patched = tmp_path / 'patched.onnx'
  patched.write_bytes(b'synthetic')
  save_json(tmp_path / 'onnx_prepatch.json', {'sha256': trial.digest(patched)})
  monkeypatch.setattr(external.sys, 'path', external.sys.path.copy())
  monkeypatch.setattr(trial, '_vendor', lambda *a, **kw: vendor)
  monkeypatch.setattr(parser, 'host_fingerprint', lambda: {'machine': 'fixture'})
  snapshots = iter(range(4))
  def snapshot():
    return {'VmRSS_bytes': 4000 - 100 * next(snapshots), 'MemAvailable_bytes': 3 << 30,
            'cuda_memory_available': False, 'CmaFree_bytes': 274432}
  monkeypatch.setattr(external, 'builder_memory_snapshot', snapshot)
  measure = parser.measure_heap_trim
  monkeypatch.setattr(parser, 'measure_heap_trim', lambda snapshot: measure(snapshot=snapshot, trim=lambda: 1))
  external._phase('parser_memory', tmp_path, tmp_path / 'model', {}, tmp_path, None)
  row = read_report(tmp_path / 'parser_memory.json')
  assert parsed == [str(patched)] and row['parser_layers'] == 5 and not row['engine_build_attempted']
  assert row['parser_memory_trim']['rss_reduction_bytes'] == 100
  assert not row['parser_memory_trim']['after']['cuda_memory_available']
  assert row['parser_memory_trim']['after']['CmaFree_bytes'] == 274432
  assert not (tmp_path / 'research.plan').exists() and not (tmp_path / 'gpu_replay.json').exists()
  patched.write_bytes(b'changed')
  with pytest.raises(ValueError, match='parser input changed'):
    external._phase('parser_memory', tmp_path, tmp_path / 'model', {}, tmp_path, None)
  assert len(parsed) == 1


@pytest.mark.parametrize('kind', ['missing', 'empty', 'oversized', 'symlink', 'directory_link', 'fifo'])
def test_seed_snapshot_rejects_unsafe_inputs(tmp_path, kind):
  import os
  from openpilot.tools.jetson import carrot_external_timing as timing
  engines = tmp_path / 'cache/engines'
  engines.mkdir(parents=True)
  path = engines / timing.NAME
  if kind == 'symlink':
    path.symlink_to(tmp_path / 'other')
  if kind == 'directory_link':
    engines.rmdir()
    engines.symlink_to(tmp_path)
  if kind == 'fifo':
    os.mkfifo(path)
  if kind in ('oversized', 'empty'):
    with path.open('wb') as f:
      f.truncate(timing.MAX_BYTES + 1 if kind == 'oversized' else 0)
  with pytest.raises((ValueError, OSError)):
    timing.snapshot_seed(tmp_path, tmp_path)
  assert not (tmp_path / 'timing-seed.json').exists()


@pytest.mark.parametrize('mode', ['accepted', 'empty_cache', 'rejected', 'changed', 'wrong_device', 'build_failure'])
def test_seeded_vendor_reuses_private_copy_or_stops_before_serialization(tmp_path, mode):
  from openpilot.tools.jetson import carrot_external_timing as timing
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  engines = tmp_path / 'cache/engines'
  engines.mkdir(parents=True)
  seed = engines / timing.NAME
  seed.write_bytes(b'xyz' if mode == 'empty_cache' else b'abc-containing-timings')
  previous = seed.read_bytes()
  stage = tmp_path / 'scratch'
  stage.mkdir()
  receipt = timing.snapshot_seed(tmp_path, stage)
  assert receipt['sha256'] == hashlib.sha256(previous).hexdigest()
  if mode == 'changed':
    (stage / timing.NAME).write_bytes(b'x' * len(previous))
  loaded, serialized = [], []
  def create(blob):
    loaded.append(blob)
    return SimpleNamespace(serialize=lambda: blob or b'xyz')
  def attach(cache, *, ignore_mismatch):
    assert ignore_mismatch is False
    return mode != 'rejected'
  def original(*args):
    pytest.fail('must not silently fall back to a cold build')
  def build(source, plan, timing_cache, **kwargs):
    obj = vendor._load_timing_cache(SimpleNamespace(builder_optimization_level=3, create_timing_cache=create, set_timing_cache=attach), timing_cache)
    assert obj is not None
    serialized.append(1)
    if mode == 'build_failure':
      raise RuntimeError('guarded build interrupted')
    timing_cache.write_bytes(b'updated by vendor')
  vendor = SimpleNamespace(timing_cache_path=lambda stage: stage / ('other' if mode == 'wrong_device' else timing.NAME),
                           _load_timing_cache=original, build_engine=build)
  def run():
    timing.build_cached(vendor, tmp_path / 'model', stage / 'trial.plan', receipt, lambda: {'VmRSS_bytes': 123}, optimization_level=3)
  if mode == 'accepted':
    run()
  else:
    with pytest.raises((ValueError, RuntimeError)):
      run()
  assert bool(serialized) == (mode in ('accepted', 'build_failure'))
  if serialized:
    proof = read_report(stage / 'timing-seed.json')
    assert loaded == [b'', previous] and proof['accepted'] and not proof['tactic_hits_measured']
    assert proof['before_attach'] == proof['after_attach'] == {'VmRSS_bytes': 123}
  assert seed.read_bytes() == previous and vendor._load_timing_cache is original


def test_missing_timing_seed_never_launches_cold_build_or_cpu(tmp_path, monkeypatch):
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  monkeypatch.setattr(external.os, 'setsid', lambda: None)
  monkeypatch.setattr(external.os, 'nice', lambda n: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(external, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(external.multiprocessing, 'get_context', lambda *_: pytest.fail('unexpected child'))
  for mode, frames in (('existing', 3), ('native-seeded', 140)):
    external.worker(tmp_path, tmp_path, tmp_path, frames, 256, mode)
    result = read_report(tmp_path / 'result.json')
    assert result['state'] == 'failed' and result['phase'] == 'timing_seed_preflight' and not result['gpu_inference_verified']
  for frames, tighter in ((3, True), (140, False), (None, False)):
    with pytest.raises(ValueError, match='Timing cache reuse'):
      trial.trial(lambda: pytest.fail('unexpected admission'), external_cache_mode='existing', external_frames=frames, external_tactic128=tighter)


def test_cache_pair_builds_same_opt3_configuration_and_checks_generated_seed(tmp_path):
  from openpilot.tools.jetson import carrot_external_timing as timing
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  loaded = []
  def create(blob):
    return SimpleNamespace(serialize=lambda: blob or b'header')
  def build(source, plan, timing_cache, **kwargs):
    assert kwargs == {'optimization_level': 3}
    def attach(cache, *, ignore_mismatch):
      assert not ignore_mismatch
      loaded.append(cache.serialize())
      return True
    vendor._load_timing_cache(SimpleNamespace(builder_optimization_level=3, create_timing_cache=create,
                                              set_timing_cache=attach), timing_cache)
    timing_cache.write_bytes(b'header-tactics')
  vendor = SimpleNamespace(timing_cache_path=lambda stage: stage / timing.NAME, _load_timing_cache=None, build_engine=build)
  for level in (0, 3):
    if level == 0:
      with pytest.raises(ValueError, match='optimization level'):
        timing.build_cached(vendor, None, tmp_path / 'cold.plan', None, dict, optimization_level=level)
      continue
    timing.build_cached(vendor, None, tmp_path / 'cold.plan', None, dict, optimization_level=level)
    seed = read_report(tmp_path / 'timing-seed.json')
    assert seed['sha256'] == hashlib.sha256(b'header-tactics').hexdigest()
    timing.build_cached(vendor, None, tmp_path / 'research.plan', seed, dict, optimization_level=level)
  assert loaded == [b'header', b'header-tactics']
  assert read_report(tmp_path / 'timing-cold.json')['initial_cache'] == 'empty'
  assert read_report(tmp_path / 'timing-seed.json')['initial_cache'] == 'seeded'


@pytest.mark.parametrize('fail_at', [None, 'trt_cold', 'replay_cold', 'trt_build', 'no_seed'])
def test_pair_uses_only_one_cpu_reference_and_aborts_on_worker_failure(tmp_path, monkeypatch, fail_at):
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  monkeypatch.setattr(external.os, 'setsid', lambda: None)
  monkeypatch.setattr(external.os, 'nice', lambda n: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(external, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  phases = []
  class Job:
    pid = 1234
    def __init__(self, target, args):
      self.role = args[0]
      if self.role in ('trt_cold', 'trt_build'):
        assert args[-2:] == (256, 'pair')
    def start(self):
      phases.append(self.role)
    def join(self):
      self.exitcode = int(self.role == fail_at)
      if self.role == 'trt_cold':
        (tmp_path / 'cold.plan').touch()
        if fail_at != 'no_seed':
          save_json(tmp_path / 'timing-seed.json', {'sha256': 'fixture'})
      if self.role == 'trt_build':
        assert not (tmp_path / 'cold.plan').exists()
      save_json(tmp_path / (self.role + '.json'), {'outside_tolerance': int(self.role == 'replay_cold'),
                'numerical_parity_verified': False, 'input_sequence_sha256': {'camera': 'same'}, 'frames': 3})
  monkeypatch.setattr(external.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Job))
  external.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'pair')
  expected = ['cpu_reference', 'onnx_prepatch', 'trt_cold', 'replay_cold', 'trt_build', 'gpu_replay']
  last = 'replay_cold' if fail_at == 'no_seed' else fail_at
  assert phases == (expected[:expected.index(last) + 1] if last else expected)
  result = read_report(tmp_path / 'result.json')
  assert not result['gpu_parity_verified'] and not result['production_engine_published']
  if fail_at:
    assert result['state'] == 'failed' and result['phase'] == ('timing_seed_preflight' if fail_at == 'no_seed' else fail_at)
  else:
    assert result['state'] == 'candidate_accuracy_failed'
    assert manage.offline_stage({**result, 'cache_mode': 'pair'}, 3, True, 'boot', 12) == 'parity_failed'


@pytest.mark.parametrize('accepted', [True, False])
def test_native_private_seed_receipt_separate_from_engine_directory(tmp_path, accepted):
  from openpilot.tools.jetson import carrot_external_timing as timing
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  engines = tmp_path / 'engines'
  engines.mkdir()
  seed = b'header-and-tactics'
  (engines / timing.NAME).write_bytes(seed)
  receipt = {'name': timing.NAME, 'bytes': len(seed), 'sha256': hashlib.sha256(seed).hexdigest()}
  entered = []
  def build(source, plan, timing_cache, **options):
    cfg = SimpleNamespace(builder_optimization_level=3,
                          get_memory_pool_limit=lambda _: 512 << 20,
                          create_timing_cache=lambda blob: SimpleNamespace(serialize=lambda: blob or b'header'),
                          set_timing_cache=lambda cache, **kw: accepted)
    vendor._load_timing_cache(cfg, timing_cache)
    entered.append(True)
  vendor = SimpleNamespace(timing_cache_path=lambda stage: stage / timing.NAME,
                           trt=SimpleNamespace(MemoryPoolType=SimpleNamespace(WORKSPACE=1)),
                           _load_timing_cache=None, build_engine=build)
  def run():
    timing.build_cached(vendor, None, engines / 'research.plan', receipt, dict,
                        receipt_dir=tmp_path, verify_workspace=True, optimization_level=3, workspace=512 << 20)
  if accepted:
    run()
  else:
    with pytest.raises(RuntimeError, match='rejected'):
      run()
  proof = read_report(tmp_path / 'timing-seed.json')
  assert proof['accepted'] is accepted and proof['effective_workspace_bytes'] == 512 << 20
  assert bool(entered) is accepted
  assert not (engines / 'timing-seed.json').exists()
  assert vendor._load_timing_cache is None


@pytest.mark.parametrize('fault', [None, 'trt_build', 'short_accuracy'])
def test_cold512_worker_stops_on_build_or_short_parity_failure(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  monkeypatch.setattr(external.os, 'setsid', lambda: None)
  monkeypatch.setattr(external.os, 'nice', lambda n: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(external, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  phases = []
  class Job:
    pid = 1234
    def __init__(self, target, args):
      self.role = args[0]
      self.frames = args[5]
      if self.role in ('onnx_prepatch', 'trt_build'):
        assert args[-2:] == (256, 'native-cold512')
    def start(self):
      phases.append(self.role)
    def join(self):
      self.exitcode = int(fault == self.role)
      save_json(tmp_path / (self.role + '.json'), {
        'frames': self.frames, 'outside_tolerance': int(fault == 'short_accuracy' and self.role == 'short_gpu'),
        'numerical_parity_verified': self.role == 'gpu_replay'})
  monkeypatch.setattr(external.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Job))
  external.worker(tmp_path, tmp_path, tmp_path, 140, 256, 'native-cold512')
  expected = ['onnx_prepatch', 'trt_build', 'short_cpu', 'short_gpu', 'cpu_reference', 'gpu_replay']
  assert phases == expected[:2] if fault == 'trt_build' else phases == expected[:4] if fault == 'short_accuracy' else phases == expected
  result = read_report(tmp_path / 'result.json')
  assert result['production_engine_published'] is False
  assert result['gpu_parity_verified'] is (fault is None)
  assert result['state'] == ('failed' if fault == 'trt_build' else 'candidate_accuracy_failed' if fault == 'short_accuracy' else 'candidate_parity_passed')
  assert not (tmp_path / 'timing-seed.json').exists()
