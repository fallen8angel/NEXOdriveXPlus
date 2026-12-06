"""Small graph, strict synthetic replay and read-only link guard tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_split as split


def model_fixture():
  import onnx
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])
  graph = helper.make_graph([
    helper.make_node('Add', ['x', 'w'], ['a']),
    helper.make_node('Identity', ['a'], ['early']),
    helper.make_node('Add', ['a', 'y'], ['late']),
  ], 'split', [port('x'), port('y')], [port('early'), port('late')],
    [helper.make_tensor('w', TensorProto.FLOAT, [1], [2.0])], value_info=[port('a')])
  return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])


def test_cut_preserves_early_public_output_and_exact_boundary():
  import onnx
  model = model_fixture()
  contract = split.partition_contract(model.graph, 2)
  assert contract['boundary'] == ['a']
  assert contract['left_inputs'] == ['x']
  assert contract['right_inputs'] == ['y', 'a']
  assert contract['left_outputs'] == ['early', 'a']
  assert contract['right_outputs'] == ['late']
  for side in split.SIDES:
    half = model_fixture()
    ports = split.extract_graph(half, contract, side)
    onnx.checker.check_model(half)
    assert [p['name'] for p in ports['outputs']] == contract[side + '_outputs']
    assert len(half.graph.initializer) == (1 if side == 'left' else 0)
    assert [n.SerializeToString() for n in half.graph.node] == [
      n.SerializeToString() for n in (list(model.graph.node)[:2] if side == 'left' else list(model.graph.node)[2:])]


def test_unresolved_boundary_refused():
  model = model_fixture()
  contract = split.partition_contract(model.graph, 2)
  del model.graph.value_info[:]
  with pytest.raises(ValueError, match='Missing inferred tensor'):
    split.extract_graph(model, contract, 'left')


def test_non_topological_graph_refused():
  model = model_fixture()
  model.graph.node[0].input[0] = 'late'
  with pytest.raises(ValueError, match='non-topological'):
    split.partition_contract(model.graph, 2)


def test_split_adapter_preserves_public_outputs_and_checks_edges():
  contract = split.partition_contract(model_fixture().graph, 2)
  def ports(names):
    return [SimpleNamespace(name=n, shape=[1], type='tensor(float)') for n in names]
  class Session:
    def __init__(self, side):
      self.side = side
    def get_inputs(self):
      return ports(contract[self.side + '_inputs'])
    def get_outputs(self):
      return ports(contract[self.side + '_outputs'])
    def run(self, names, feeds):
      if self.side == 'left':
        a = feeds['x'] + np.float32(2)
        return [a, a]
      return [feeds['a'] + feeds['y']]
  public = {'inputs': [vars(p) for p in ports(['x', 'y'])],
            'outputs': [vars(p) for p in ports(['early', 'late'])]}
  adapter = split.SplitReplay(Session('left'), Session('right'), public, contract)
  actual = adapter.run(None, {'x': np.array([1], np.float32), 'y': np.array([5], np.float32)})
  assert [x.tolist() for x in actual] == [[3.0], [8.0]]
  right = Session('right')
  right.get_inputs = lambda: [SimpleNamespace(name='y', shape=[1], type='tensor(float)'),
                              SimpleNamespace(name='a', shape=[2], type='tensor(float)')]
  with pytest.raises(ValueError, match='shape mismatch'):
    split.SplitReplay(Session('left'), right, public, contract)


def link_fixture():
  ncm = {'updated': 98., 'state': 'ready', 'carrier': '1', 'interface_index': 4,
         'carrier_loss_observations': 0, 'interface_changes': 0, 'ready_recoveries': 0,
         'data_counters': {'totals': {'rx_errors': 0, 'rx_dropped': 0}}}
  display = {'updated': 99., 'state': 'connected', 'transport': 'ncm-tcp', 'inference_enabled': False,
             'connection_anomalies': 0, 'transport_recoveries': 0, 'hud_clock_reject_count': 0, 'hud_link': {'connection_id': 'fixture'}}
  return ncm, display


@pytest.mark.parametrize('fault', ['stale', 'carrier', 'inference', 'missing_counter'])
def test_link_guard_rejects_unverified_state(fault):
  ncm, display = link_fixture()
  if fault == 'stale':
    ncm['updated'] = 90.
  elif fault == 'carrier':
    ncm['carrier'] = '0'
  elif fault == 'inference':
    display['inference_enabled'] = True
  else:
    del display['connection_anomalies']
  with pytest.raises(RuntimeError, match='Split research'):
    split.link_snapshot(100., ncm, display)


def test_link_guard_rejects_changed_connection(monkeypatch):
  import time
  ncm, display = link_fixture()
  baseline = split.link_snapshot(100., ncm, display)
  monkeypatch.setattr(time, 'monotonic', lambda: 100.)
  monkeypatch.setattr(split, 'read_report', lambda path: ncm if path.name == 'nexo-ncm-status.json' else display)
  assert split.check_link(baseline) == baseline
  display['hud_link']['connection_id'] = 'new'
  with pytest.raises(RuntimeError, match='interruption'):
    split.check_link(baseline)


def test_link_guard_samples_clock_after_both_receipt_reads(monkeypatch):
  import time
  ncm, display = link_fixture()
  now = [100.]
  calls = []

  def read(path):
    calls.append(path.name)
    now[0] += 0.02
    row = ncm if path.name == 'nexo-ncm-status.json' else display
    row['updated'] = now[0]
    return row

  def clock():
    calls.append('clock')
    return now[0]

  monkeypatch.setattr(split, 'read_report', read)
  monkeypatch.setattr(time, 'monotonic', clock)
  baseline = split.check_link()
  assert calls == ['nexo-ncm-status.json', 'ncm-display.json', 'clock']
  assert baseline['connection_id'] == 'fixture'
  assert split.check_link(baseline) == baseline


@pytest.mark.parametrize('source', ['ncm', 'hud'])
@pytest.mark.parametrize('stamp,reason', [(95., 'stale'), (94.99, 'stale'), (100.01, 'future_timestamp'),
                                         (None, 'timestamp_unavailable'), (float('nan'), 'timestamp_unavailable'),
                                         (float('inf'), 'timestamp_unavailable'), (True, 'timestamp_unavailable')])
def test_link_guard_distinguishes_receipt_age_without_relaxing_limit(source, stamp, reason):
  ncm, hud = link_fixture()
  (ncm if source == 'ncm' else hud)['updated'] = stamp
  with pytest.raises(split.LinkGuardError, match='stale') as exc:
    split.link_snapshot(100., ncm, hud)
  detail = exc.value.detail
  assert detail['max_age_s'] == 5
  assert detail['sampled_mono'] == 100.
  assert detail[source]['reason'] == reason
  assert detail['hud' if source == 'ncm' else 'ncm']['reason'] == 'fresh'
  if reason == 'stale':
    assert detail[source]['age_s'] >= 5
  elif reason == 'future_timestamp':
    assert detail[source]['age_s'] < 0
  else:
    assert detail[source]['age_s'] is None


def test_link_guard_accepts_fresh_boundary_but_rejects_unhealthy_state():
  ncm, hud = link_fixture()
  ncm['updated'], hud['updated'] = 95.001, 100.
  assert split.link_snapshot(100., ncm, hud)['connection_id'] == 'fixture'
  hud['inference_enabled'] = True
  with pytest.raises(split.LinkGuardError, match='healthy display-only') as exc:
    split.link_snapshot(100., ncm, hud)
  assert exc.value.detail['inference_off'] is False


def test_link_guard_reports_changed_fields_and_read_error(monkeypatch):
  import time
  ncm, display = link_fixture()
  monkeypatch.setattr(time, 'monotonic', lambda: 100.)
  monkeypatch.setattr(split, 'read_report', lambda path: ncm if path.name == 'nexo-ncm-status.json' else display)
  baseline = split.check_link()
  ncm['data_counters']['totals']['rx_dropped'] += 1
  display['hud_link']['connection_id'] = 'new'
  with pytest.raises(split.LinkGuardError, match='interruption') as exc:
    split.check_link(baseline)
  assert exc.value.detail['changed_fields'] == ['connection_id', 'rx_dropped']

  def unavailable(_path):
    raise FileNotFoundError('replaced during read')

  monkeypatch.setattr(split, 'read_report', unavailable)
  with pytest.raises(split.LinkGuardError, match='unreadable') as exc:
    split.check_link()
  assert exc.value.detail['reason'] == 'read_error'


@pytest.mark.parametrize('mode', ['split-cpu', 'split-gpu'])
def test_split_admission_rejects_full_replay_and_tactic_override(mode):
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode=mode)
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode=mode, external_tactic128=True)


@pytest.mark.parametrize('mode,match', [('split-cpu', True), ('split-gpu', True), ('split-gpu', False)])
def test_worker_stops_before_builder_on_cpu_mismatch(tmp_path, monkeypatch, mode, match):
  from openpilot.tools.jetson import carrot_external_trial as runner
  from openpilot.tools.jetson import nexo_n16_trt_trial as trial
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  for fn in ('setsid', 'nice'):
    monkeypatch.setattr(runner.os, fn, lambda *_: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(runner, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  roles = []
  class Job:
    pid = 1000
    exitcode = 0
    def __init__(self, target, args):
      self.role = args[0]
      assert args[5] == 3
    def start(self):
      roles.append(self.role)
    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'three_frame_match': match, 'frames': 3})
  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, mode)
  expected = ['cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right', 'split_cpu']
  if match and mode == 'split-gpu':
    expected += ['split_build_left', 'split_build_right', 'split_gpu']
  result = read_report(tmp_path / 'result.json')
  assert roles == expected, result.get('error')
  assert result['state'] == ('candidate_accuracy_failed' if not match else
                             'external_split_cpu_complete' if mode == 'split-cpu' else 'candidate_short_match')
  assert result['gpu_parity_verified'] is False
  assert result['production_engine_published'] is False


def test_link_guard_rejects_new_rx_errors(monkeypatch):
  import time
  ncm, display = link_fixture()
  baseline = split.link_snapshot(100., ncm, display)
  monkeypatch.setattr(time, 'monotonic', lambda: 100.)
  monkeypatch.setattr(split, 'read_report', lambda path: ncm if path.name == 'nexo-ncm-status.json' else display)
  ncm['data_counters']['totals']['rx_errors'] += 1
  with pytest.raises(RuntimeError, match='interruption'):
    split.check_link(baseline)


def test_split_builder_insufficient_start_reserve_stops_before_launch(tmp_path, monkeypatch):
  from openpilot.tools.jetson import carrot_external_trial as runner
  from openpilot.tools.jetson import nexo_n16_trt_trial as trial
  from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  for fn in ('setsid', 'nice'):
    monkeypatch.setattr(runner.os, fn, lambda *_: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(runner, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  roles = []
  monkeypatch.setattr(trial, 'mem_available', lambda: START_MIN - 1 if 'split_cpu' in roles else START_MIN)
  # Advance a deterministic clock without sleeping for 30 real seconds.
  tick = iter(range(0, 10000, 31))
  monkeypatch.setattr(runner.time, 'monotonic', lambda: next(tick))
  monkeypatch.setattr(runner.time, 'sleep', lambda *_: None)

  class Job:
    pid = 1000
    exitcode = 0

    def __init__(self, target, args):
      self.role = args[0]

    def start(self):
      roles.append(self.role)

    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'three_frame_match': True, 'frames': 3})

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-gpu')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'failed'
  assert result['stop_reason'] == 'split_stage_start_reserve'
  assert result['phase'] == 'split_build_left'
  assert '6.5 GiB' in result['error']
  assert 'split_build_left' not in roles
  assert result['gpu_inference_verified'] is False
  assert result['production_engine_published'] is False
