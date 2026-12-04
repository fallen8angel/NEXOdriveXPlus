import hashlib
import io
import json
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


def test_stage_model_requires_offroad_first():
  with pytest.raises(RuntimeError, match='Offroad'):
    staging.stage_model(Path('/missing'), lambda: False)


@pytest.mark.parametrize('condition', ['success', 'digest', 'offroad_lost', 'disk'])
def test_stage_atomic_and_private(tmp_path, monkeypatch, condition):
  class Response(io.BytesIO):
    def geturl(self):
      return 'https://upload.shind0.synology.me/models/test'

  spec = {'sha256': hashlib.sha256(b'model').hexdigest(), 'nbytes': 5}
  monkeypatch.setattr(staging, 'trial_spec', lambda: ({'models': {external.MODEL_ID: {'onnx_url': Response().geturl()}}}, spec))
  monkeypatch.setattr(staging, 'protected_data', lambda root: None)
  monkeypatch.setattr(staging.urllib.request, 'urlopen', lambda *a, **kw: Response(b'other' if condition == 'digest' else b'model'))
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
    monkeypatch.setattr(staging.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('Repeated download'))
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
