"""No CUDA, vehicle, remote system, or engine builds."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import prepare_engine, ssh_preflight
from openpilot.tools.nexo_usb import level5, probe


def write(path, obj):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(obj))


@pytest.fixture
def saved(tmp_path):
  stage = tmp_path / 'cache/nexo-experiment-2019'
  trial = stage / level5.TRIAL
  trial.mkdir(parents=True)
  graph = stage / 'models/native_fp16.onnx'
  graph.parent.mkdir()
  graph.write_bytes(b'TEST GRAPH')
  plan = trial / 'experiment.plan'
  plan.write_bytes(b'TEST PLAN')
  row = dict(name=level5.TRIAL, state='gpu_synthetic_passed', full_model=True, arithmetic_rewrite=False,
             fp16_flag=True, optimization_level=5, measured_runs=20, production_cache_published=False,
             vehicle_approved=False, onnx=str(graph), sha256=prepare_engine.digest(graph), plan_sha256=prepare_engine.digest(plan))
  runtime = dict(device='Orin-sm87', trt_version='10.3.0')
  write(stage / 'result.json', dict(runtime, state='passed', phase='experiment_matrix', trials=[row],
                                   model_sha256=level5.MODEL, production_cache_published=False, driving_activation_performed=False))
  write(trial / 'experiment.json', dict(runtime, source_model_sha256=level5.MODEL, backend='trt', fp16=True, experiment_only=True,
                                       strongly_typed=False, onnx=graph.name, optimization_level=5))
  write(trial / 'result.json', row)
  return trial, graph, plan


def test_shared_parser_bytes(tmp_path, saved):
  _, graph, plan = saved
  assert level5.artifacts(tmp_path) == (graph, plan, prepare_engine.digest(graph), prepare_engine.digest(plan))


@pytest.fixture
def matrix(saved, monkeypatch, tmp_path):
  trial, graph, plan = saved
  monkeypatch.setattr(level5, 'ROOT', tmp_path)
  monkeypatch.setattr(level5, 'LEVEL5_SHA', prepare_engine.digest(plan))
  stage = trial.parent
  record = json.loads((stage / 'result.json').read_text())
  meta = json.loads((trial / 'experiment.json').read_text())
  for name in (level5.NO_FLAG, level5.FP32):
    folder = stage / name
    folder.mkdir()
    model = graph.with_name(name + '.onnx')
    model.write_bytes(graph.read_bytes() if name == level5.NO_FLAG else b'FP32')
    engine = folder / 'experiment.plan'
    engine.write_bytes(name.encode())
    row = dict(record['trials'][0], name=name, onnx=str(model), fp16_flag=False, optimization_level=3,
               strict_fp32=name == level5.FP32, arithmetic_rewrite=name == level5.FP32,
               sha256=prepare_engine.digest(model), plan_sha256=prepare_engine.digest(engine))
    record['trials'].append(row)
    write(folder / 'result.json', row)
    write(folder / 'experiment.json', dict(meta, onnx=model.name, fp16=False, optimization_level=3))
  write(stage / 'result.json', record)
  return stage


@pytest.mark.parametrize('kind', ['unknown_sha', 'wrong_flag', 'wrong_optimization', 'different_input', 'duplicate_plan', 'wrong_fp32'])
def test_comparison_refuses_unverified_matrix(matrix, kind, monkeypatch):
  monkeypatch.setattr(level5, 'validate', lambda *a: pytest.fail('unexpected engine load'))
  if kind == 'unknown_sha':
    monkeypatch.setattr(level5, 'LEVEL5_SHA', '0' * 64)
  else:
    record = json.loads((matrix / 'result.json').read_text())
    row = record['trials'][2 if kind == 'wrong_fp32' else 1]
    if kind == 'wrong_flag':
      row['fp16_flag'] = True
    elif kind == 'wrong_optimization':
      row['optimization_level'] = 5
    elif kind == 'wrong_fp32':
      row['strict_fp32'] = False
    elif kind == 'duplicate_plan':
      plan = matrix / level5.NO_FLAG / 'experiment.plan'
      plan.write_bytes((matrix / level5.TRIAL / plan.name).read_bytes())
      row['plan_sha256'] = prepare_engine.digest(plan)
    else:
      graph = Path(row['onnx'])
      graph.write_bytes(b'other')
      row['sha256'] = prepare_engine.digest(graph)
    write(matrix / row['name'] / 'result.json', row)
    write(matrix / 'result.json', record)
  with pytest.raises(ValueError):
    level5.compare_precision(matrix, {})


@pytest.mark.parametrize('kind', ['plan', 'graph', 'symlink', 'duplicate', 'old_model', 'wrong_level', 'different_device', 'trial'])
def test_wrong_identity_never_loads(tmp_path, saved, kind):
  trial, graph, plan = saved
  if kind == 'plan':
    plan.write_bytes(b'changed')
  elif kind == 'graph':
    graph.write_bytes(b'changed')
  elif kind == 'symlink':
    graph.rename(tmp_path / 'elsewhere')
    graph.symlink_to(tmp_path / 'elsewhere')
  elif kind == 'duplicate':
    write(tmp_path / 'cache/nexo-experiment-2' / level5.TRIAL / plan.name, {})
  else:
    path = trial / ('result.json' if kind == 'trial' else 'experiment.json')
    obj = json.loads(path.read_text())
    obj.update({'old_model': {'source_model_sha256': 'x'}, 'wrong_level': {'optimization_level': 3},
                'different_device': {'device': 'other'}, 'trial': {'arithmetic_rewrite': True}}[kind])
    write(path, obj)
  with pytest.raises(ValueError):
    level5.artifacts(tmp_path)


@pytest.fixture
def spec(monkeypatch):
  root = os.environ.get('CARROT_JETSON')
  if not root:
    pytest.skip('requires pinned Jetlink')
  monkeypatch.syspath_prepend(str(Path(root) / 'third_party/jetlink'))
  from jetlink.spec import spec_from_onnx
  return spec_from_onnx(str(Path(__file__).resolve().parents[4] / prepare_engine.MODEL), frame_skip=4)


class Reference:
  evidence = {}
  def run(self, feeds):
    import numpy as np
    return {'outputs': np.zeros((1, 2576), np.float16)}


def test_feedback_is_independent_and_keeps_first_failure(spec):
  seen = []
  def simulated(feeds):
    seen.append(feeds['features_buffer'].max())
    result = Reference().run(feeds)
    if len(seen) == 2:
      result['outputs'][0, 1064] = .02
    return result
  result = level5.recurrent(spec, Reference(), simulated)
  assert result['first_failed_frame'] == 2 and not result['passed']
  assert result['max_abs_error']['hidden_state'] > .005 and len(seen) == 140 and max(seen) > .005


class Simulated:
  graph_exec = None
  def __init__(self, spec, delta):
    import numpy as np
    self.inputs = {k: np.zeros(shape, np.float16) for k, shape in spec.input_shapes.items()}
    self.delta = delta
  def host_input(self, name):
    return self.inputs[name]
  def load_inputs(self, values):
    for key, value in values.items():
      self.inputs[key][...] = value
  def warm(self):
    pass
  def run(self):
    out = Reference().run(None)
    out['outputs'][0, 100] = self.delta
    return out
  run_without_graph = run


def test_pulse_history_only_changes_desire(spec):
  import numpy as np
  for case in range(8):
    stress = np.zeros((1, 25, 8), np.float16)
    stress[:, :, case] = 1
    base = {'desire_pulse': stress, 'img': object(), 'features_buffer': object()}
    same, quiet, edge = level5.pulse_controls(spec, base, case)
    assert same is base and stress.sum() == 25
    assert not quiet['desire_pulse'].any() and not edge['desire_pulse'][0, :-1].any()
    assert edge['desire_pulse'].sum() == int(case > 0)
    assert edge['desire_pulse'][0, -1, case] == int(case > 0)
    for feeds in (quiet, edge):
      assert feeds['img'] is base['img'] and feeds['features_buffer'] is base['features_buffer']
      assert not feeds['desire_pulse'].flags.writeable


def test_policy_trace_separates_hidden_effect_and_residual(spec, monkeypatch):
  import numpy as np
  contract = {'inputs': [{'name': k, 'shape': list(v), 'dtype': 'UINT8' if k in ('img', 'big_img') else 'FLOAT16'}
                         for k, v in spec.input_shapes.items()]}
  engine = Simulated(spec, 0)
  def run():
    out = Reference().run(None)
    out['outputs'][0, 1064] = .25
    out['outputs'][0, 2573] = engine.host_input('desire_pulse').sum() + 1
    return out
  def replay(feeds, output):
    y = np.zeros(1000, np.float64)
    y[997] = output[1064] * 4
    return y
  monkeypatch.setattr(engine, 'run_without_graph', run)
  rows, digest = level5.trace_cases(spec, engine, Reference(), Reference(), contract, replay)
  assert len(digest) == 64
  for name, count in zip(level5.PULSES, (25, 0, 1), strict=True):
    assert rows[name]['hidden_effect'] == 1 and rows[name]['cpu_replay_error'] == 0
    assert rows[name]['case1_index2573']['gpu'] == count + 1
    assert rows[name]['gpu_replay_error'] == count and rows[name]['over_limit'] == 16
  def changed():
    out = run()
    out['outputs'][0, 0] = engine.host_input('desire_pulse').sum()
    return out
  monkeypatch.setattr(engine, 'run_without_graph', changed)
  with pytest.raises(ValueError, match='vision'):
    level5.trace_cases(spec, engine, Reference(), Reference(), contract, replay)


@pytest.mark.parametrize('fault', ['ok', 'wrong_plan', 'different_cpu'])
def test_trace_requires_retained_plans_and_never_admits(matrix, monkeypatch, fault):
  if fault != 'wrong_plan':
    monkeypatch.setattr(level5, 'FP32_SHA', prepare_engine.digest(matrix / level5.FP32 / 'experiment.plan'))
  def validate(release, progress, name, identity, *, trace):
    assert trace and fault != 'wrong_plan' and name in (level5.TRIAL, level5.FP32)
    progress['cpu_runtime'] = {'cpu_sessions': 2}
    point = dict(original=-1., candidate=-1., gpu=-1., cpu_replay=-1., gpu_hidden_replay=-1.)
    row = dict(case1_index2573=point, over_limit=0, all_outputs=0., vision=0., hidden=0., plan=0., desire=0., gpu_vs_own_policy=0.,
               cpu_replay_error=0., hidden_effect=0., gpu_replay_error=0.)
    return {k: row.copy() for k in level5.PULSES}, name if fault == 'different_cpu' else 'a' * 64
  monkeypatch.setattr(level5, 'validate', validate)
  if fault != 'ok':
    with pytest.raises(ValueError, match='plans required|CPU output changed'):
      level5.trace_policy(matrix, {})
    return
  result = level5.trace_policy(matrix, {})
  assert level5.verify_result(result, level5.TRACE)['numerical_equivalence_verified'] is False
  with pytest.raises(ValueError):
    level5.verify_result(result)
  with pytest.raises(ValueError):
    level5.verify_result(dict(result, status='synthetic_passed'), level5.TRACE)
  stress = result['profiles'][level5.TRIAL]['stress']
  stress['all_outputs'] = 1820.
  with pytest.raises(ValueError, match='Invalid policy metrics'):
    level5.verify_result(result, level5.TRACE)
  stress['over_limit'] = 1
  stress['case1_index2573']['gpu'] = float('nan')
  with pytest.raises(ValueError, match='Invalid policy sample'):
    level5.verify_result(result, level5.TRACE)
  del result['profiles'][level5.TRIAL]['stress']
  with pytest.raises(ValueError, match='Missing pulse'):
    level5.verify_result(result, level5.TRACE)


def test_hybrid_keeps_gpu_vision_and_counts_policy_errors(spec, monkeypatch):
  import numpy as np
  contract = {'inputs': [{'name': k, 'shape': list(v), 'dtype': 'UINT8' if k in ('img', 'big_img') else 'FLOAT16'}
                         for k, v in spec.input_shapes.items()]}
  engine = Simulated(spec, 0)
  def run():
    out = Reference().run(None)
    out['outputs'][0, 0] = 2
    out['outputs'][0, 1064] = .5
    out['outputs'][0, 2573] = 5 + engine.host_input('features_buffer')[0, :8, 0].sum()
    return out
  def replay(feeds, output):
    y = np.zeros(1000, np.float64)
    y[0] = output[1064]
    y[1] = feeds['features_buffer'][0, 16:, 0].sum()
    return y
  monkeypatch.setattr(engine, 'run_without_graph', run)
  row, digest = level5.hybrid_cases(spec, engine, Reference(), Reference(), contract, replay)
  assert len(digest) == 64
  assert row['gpu_slots'] == list(range(8)) and row['cpu_slots'] == list(range(16, 24))
  assert row['gpu_l2'] == [.5] * 8 and row['original_l2'] == [0.] * 8
  assert row['hybrid_over_limit'] >= 24 and row['gpu_over_limit'] >= 16
  assert row['vision'] == row['own_vision'] == 2
  assert row['hidden'] == row['own_hidden'] == .5
  assert row['hybrid_plan'] == row['hybrid_policy'] and row['control'] > 0
  level5.verify_hybrid(row)
  def changed():
    out = run()
    out['outputs'][0, 0] = engine.host_input('features_buffer').sum()
    return out
  monkeypatch.setattr(engine, 'run_without_graph', changed)
  with pytest.raises(ValueError, match='History changed vision'):
    level5.history_response(engine, {k: np.zeros_like(v) for k, v in engine.inputs.items()}, replay)


def test_hybrid_reports_never_authorize_or_hide_errors(matrix, monkeypatch):
  monkeypatch.setattr(level5, 'FP32_SHA', prepare_engine.digest(matrix / level5.FP32 / 'experiment.plan'))
  def validate(release, progress, name, identity, *, trace):
    assert trace == level5.HYBRID
    progress['cpu_runtime'] = {'cpu_sessions': 2}
    return dict(gpu_max=1., hybrid_max=0., vision=0., hidden=0., own_vision=0., own_hidden=0., gpu_policy=1.,
                hybrid_policy=0., hybrid_plan=0., control=0., policy_median_ms=1., gpu_over_limit=1, hybrid_over_limit=0,
                original_l2=[1.] * 8, candidate_l2=[1.] * 8, gpu_l2=[1.] * 8, gpu_slots=[], cpu_slots=list(range(16, 24))), 'f' * 64
  monkeypatch.setattr(level5, 'validate', validate)
  report = level5.trace_policy(matrix, {}, hybrid=True)
  assert level5.verify_result(report, level5.HYBRID)['numerical_equivalence_verified'] is False
  for mode in (False, True, level5.TRACE):
    with pytest.raises(ValueError):
      level5.verify_result(report, mode)
  row = report['profiles'][level5.FP32]
  for fault in (dict(vision=2.), dict(gpu_over_limit=0), dict(gpu_slots=[0, 24]), dict(cpu_slots=[5, 5]),
                dict(candidate_l2=[0.]), dict(gpu_l2=[float('inf')] * 8), dict(policy_median_ms=float('nan'))):
    with pytest.raises(ValueError):
      level5.verify_hybrid(dict(row, **fault))
  with pytest.raises(ValueError):
    level5.verify_result(dict(report, status='synthetic_passed'), level5.HYBRID)
  with pytest.raises(ValueError):
    level5.verify_result(dict(report, outputs_sha256='x' * 64), level5.HYBRID)


def test_head_replays_use_same_hidden_and_preserve_every_output(spec, monkeypatch):
  import hashlib
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  engine = Simulated(spec, 0.)
  def gpu():
    values = Reference().run(None)
    for i, (lo, _) in enumerate(level5.HEAD_GROUPS.values(), 1):
      values['outputs'][0, lo] = i
    return values
  monkeypatch.setattr(engine, 'run_without_graph', gpu)
  feeds = {k: np.zeros_like(v) for k, v in engine.inputs.items()}
  feeds.update({k: feeds[k].astype(np.uint8) for k in ('img', 'big_img')})
  monkeypatch.setattr(model_accuracy, 'feeds_for_case', lambda contract, case: feeds)
  seen = []
  def replay(f, output):
    seen.append(float(output[1064]))
    y = output.astype(np.float64)
    y[117:1064] = y[1064] * 2
    y[1576:] = y[1064] * 3
    return y
  def sample():
    return level5.head_cases(spec, engine, Reference(), Reference(), {}, (replay, replay))
  with pytest.raises(ValueError, match='Changed head baseline'):
    sample()
  for name, pulse in (('EDGE_SHA', 2), ('INPUTS_SHA', 0)):
    hashes = [model_accuracy.input_digest(level5.pulse_controls(spec, feeds, i)[pulse]) for i in range(8)]
    monkeypatch.setattr(level5, name, hashlib.sha256(''.join(hashes).encode()).hexdigest())
  digest = hashlib.sha256(np.zeros((8, 2576), np.float16).tobytes()).hexdigest()
  monkeypatch.setattr(level5, 'L2_BASELINES', dict(stress=digest, edge=digest))
  seen.clear()
  rows = sample()
  assert seen == [0., 0., 7., 7.] * 16
  assert rows['edge'] == rows['stress']
  row = rows['edge']
  assert row['gpu_vs_original'] == [72, *range(1, 10)]
  assert row['fp32_control'] == row['original_control'] == [0] * 10
  assert row['gpu_vs_replay'][1:] == [0, 14, 14, 14, 14, 14, 0, 21, 21]
  assert row['native_replay_vs_original'] == row['wide_replay_vs_original'] == [8 * (1947 + 2), 1, 14, 14, 14, 14, 14, 7, 21, 21]
  counter = iter((gpu(), Reference().run(None)))
  monkeypatch.setattr(engine, 'run_without_graph', lambda: next(counter))
  with pytest.raises(ValueError, match='Unstable head replay'):
    sample()


def test_head_report_requires_fp32_and_all_controls(matrix, monkeypatch):
  import copy
  def validate(release, progress, name, identity, *, trace):
    assert name == level5.FP32 and trace == level5.HEADS
    progress['cpu_runtime'] = dict(cpu_sessions=2)
    return {k: {label: [0] * 10 for label in level5.HEAD_CHECKS} for k in ('edge', 'stress')}, None
  monkeypatch.setattr(level5, 'validate', validate)
  with pytest.raises(ValueError, match='Previously measured FP32'):
    level5.trace_heads(matrix, {})
  monkeypatch.setattr(level5, 'FP32_SHA', prepare_engine.digest(matrix / level5.FP32 / 'experiment.plan'))
  report = level5.trace_heads(matrix, {})
  assert level5.verify_result(report, level5.HEADS)['numerical_equivalence_verified'] is False
  for changes in (dict(numerical_equivalence_verified=True), dict(columns=[]), dict(status='synthetic_passed'),
                  dict(plan_sha256='a' * 64), dict(cases=7)):
    with pytest.raises(ValueError):
      level5.verify_result(dict(report, **changes), level5.HEADS)
  for key, j, v in (('gpu_vs_original', 0, 1), ('gpu_vs_fp32', 2, float('nan')), ('original_control', 7, .001),
                    ('fp32_control', 1, .001), ('wide_replay_vs_original', 7, .001), ('gpu_vs_replay', 2, .01)):
    bad = copy.deepcopy(report)
    bad['rows']['edge'][key][j] = v
    with pytest.raises(ValueError):
      level5.verify_result(bad, level5.HEADS)
  del report['rows']['stress']['hidden_effect']
  with pytest.raises(ValueError):
    level5.verify_result(report, level5.HEADS)


def test_l2_widens_only_reviewed_nodes_and_rounds_after_sqrt():
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper
  from onnx.reference import ReferenceEvaluator
  axis = onnx.numpy_helper.from_array(np.array([-1], np.int64), 'vision/val_123')
  nodes = [helper.make_node('ReduceL2', [x, axis.name], [y], keepdims=1, noop_with_empty_axes=0)
           for y, x in level5.L2_PATHS.items()]
  inputs = [helper.make_tensor_value_info(x, T.FLOAT16, [1, 512]) for x in level5.L2_PATHS.values()]
  outputs = [helper.make_tensor_value_info(y, T.FLOAT16, [1, 1]) for y in level5.L2_PATHS]
  graph = helper.make_model(helper.make_graph(nodes, 'norm', inputs, outputs, [axis]), opset_imports=[helper.make_opsetid('', 20)])
  before = graph.SerializeToString()
  patched = onnx.load_model_from_string(level5.l2_graph(graph))
  assert graph.SerializeToString() == before
  assert [n.op_type for n in patched.graph.node] == ['Cast', 'Mul', 'ReduceSum', 'Sqrt', 'Cast'] * 2
  assert graph.graph.input == patched.graph.input and graph.graph.output == patched.graph.output
  feeds = {x.name: np.full((1, 512), value, np.float16) for x, value in zip(inputs, [12., 1.], strict=True)}
  assert (12 ** 2) * 512 > float(np.finfo(np.float16).max)
  for got, x in zip(ReferenceEvaluator(patched).run(None, feeds), feeds.values(), strict=True):
    assert got.dtype == np.float16 and np.isfinite(got).all()
    np.testing.assert_array_equal(got, np.linalg.norm(x.astype(np.float32), axis=-1, keepdims=True).astype(np.float16))
  graph.graph.node[0].input[0] = 'unexpected'
  with pytest.raises(ValueError, match='Unexpected L2'):
    level5.l2_graph(graph)
  del graph.graph.node[0]
  with pytest.raises(ValueError, match='Missing L2'):
    level5.l2_graph(graph)


def test_l2_anonymous_storage_is_sealed_and_released():
  with pytest.raises(RuntimeError, match='interrupted'):
    with level5.sealed_file(b'isolated') as path:
      assert path.read_bytes() == b'isolated'
      with pytest.raises(OSError):
        path.write_bytes(b'changed')
      raise RuntimeError('interrupted')
  assert not path.exists()


def test_l2_precision_requires_all_six_layers():
  trt = SimpleNamespace(float32=1, LayerType=SimpleNamespace(ELEMENTWISE=2, REDUCE=3, UNARY=4),
                        BuilderFlag=SimpleNamespace(OBEY_PRECISION_CONSTRAINTS=5))
  flags = set()
  config = SimpleNamespace(set_flag=flags.add, get_flag=flags.__contains__)
  layers = []
  for y in level5.L2_PATHS:
    for kind, end in enumerate(('_sq', '_sum', '_sqrt'), 2):
      output = SimpleNamespace(name=y + end, dtype=1)
      layers.append(SimpleNamespace(type=kind, num_outputs=1, get_output=lambda i, o=output: o,
                                    precision_is_set=True, set_output_type=lambda *a: None,
                                    output_type_is_set=lambda i: True, get_output_type=lambda i: 1))
  network = SimpleNamespace(num_layers=len(layers), get_layer=layers.__getitem__)
  level5.constrain_l2(network, config, trt)
  assert flags == {5} and all(layer.precision == 1 for layer in layers)
  layers[-1].precision_is_set = False
  with pytest.raises(ValueError, match='FP32 request rejected'):
    level5.constrain_l2(network, config, trt)
  network.num_layers -= 1
  with pytest.raises(ValueError, match='Missing L2 layers'):
    level5.constrain_l2(network, config, trt)


def test_l2_cpu_rejection_stops_before_builder(monkeypatch):
  import hashlib
  monkeypatch.setattr(level5, 'L2_SHA', hashlib.sha256(b'fixture').hexdigest())
  monkeypatch.setattr(level5, 'cpu_references', lambda *args: (None, None))
  monkeypatch.setattr(level5, 'l2_references', lambda *args: ({}, {'stress': .006, 'edge': 0.}))
  monkeypatch.setattr(level5, 'l2_plan', lambda *args: pytest.fail('builder reached'))
  def trial(data):
    return level5.l2_trial(None, {'original': {}}, None, data, None, None, None, {'cpu_runtime': {'cpu_sessions': 2}})
  with pytest.raises(ValueError, match='candidate hash'):
    trial(b'changed')
  result = trial(b'fixture')
  assert level5.verify_result(result, level5.L2)['engine_built'] is False
  with pytest.raises(ValueError, match='gate failed'):
    level5.verify_result(dict(result, engine_built=True), level5.L2)


def test_layer_order_rounding_and_all_public_outputs():
  import numpy as np
  row = {}
  # A finite FP16 difference can overflow if the operands are not widened before subtraction.
  a = np.full(2576, 65504, np.float16)
  level5.layer_row(row, 'all', a, -a)
  assert row['all'] == [2576, *([131008.] * 5)]
  with pytest.raises(ValueError, match='Invalid layer output'):
    level5.layer_row(row, 'bad', a[:-1], -a[:-1])
  peaks = [[0., 0.], [0., 0.]]
  left = {'a': np.array([3., 4.]), 'b': np.array([0.])}
  right = {'b': np.array([.25]), 'a': np.array([2., 4.])}
  level5.layer_errors(peaks, left, right, ('a', 'b'))
  assert peaks == [[1., .25], [.25, .25]]
  right['a'] = np.array([0., 1.])
  level5.layer_errors(peaks, left, right, ('a', 'b'))
  assert peaks == [[3., 3.], [.25, .25]]


def test_group_bias_replay():
  import numpy as np
  c = 256
  x = np.zeros((1, c, 8, 16), np.float16)
  x[0, 1, 0, 0] = 2
  x[0, 3, 7, 15] = 3
  w = np.zeros((2*c, 1, 7, 7), np.float16)
  w[2, 0, 3, 3] = 5
  w[7, 0, 4, 4] = -3
  b = np.arange(2*c, dtype=np.float16)
  expected = np.broadcast_to(b[None, :, None, None], (1, 512, 4, 8)).copy()
  expected[0, 2, 0, 0] += 10
  expected[0, 7, -1, -1] -= 9
  assert np.array_equal(level5.group_replay(x, w, b), expected)
  assert np.count_nonzero(level5.group_replay(x, w, np.tile(b[:2], c)) != expected) == 510*4*8
  x[0, 0, 0, 0] = np.inf
  with pytest.raises(ValueError, match='operands'):
    level5.group_replay(x, w, b)


def test_group_expansion_keeps_weights_and_bias(monkeypatch):
  import hashlib
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  c = 64
  monkeypatch.setattr(level5, 'GROUPS', (('x', 'y', c),))
  x = h.make_tensor_value_info('x', T.FLOAT16, [1, c, 32, 64])
  out = h.make_tensor_value_info('outputs', T.FLOAT16, [1, c*2, 16, 32])
  params = [nh.from_array(np.ones((2*c, 1, 7, 7), np.float16), 'w'), nh.from_array(np.arange(2*c, dtype=np.float16), 'b')]
  node = h.make_node('Conv', ['x', 'w', 'b'], ['y'], group=c, pads=[3]*4, auto_pad='NOTSET', strides=[2, 2], dilations=[1, 1])
  model = h.make_model(h.make_graph([h.make_node('Identity', ['input'], ['x']), node, h.make_node('Identity', ['y'], ['outputs'])],
                                   'groups', [h.make_tensor_value_info('input', T.FLOAT16, [1, c, 32, 64])], [out], params, value_info=[x]),
                       opset_imports=[h.make_opsetid('', 22)])
  original = model.SerializeToString()
  with pytest.raises(ValueError, match='execution graph'):
    level5.group_graph(model, True)
  assert model.SerializeToString() == original
  # Pin the expected fixture bytes independently of the measured NEXO hashes.
  graph = onnx.load_from_string(original)
  graph.graph.initializer.append(nh.from_array(np.arange(2*c, dtype=np.int64)//2, 'y_expand_index'))
  graph.graph.node[1].input[0] = 'y_expand'
  next(a for a in graph.graph.node[1].attribute if a.name == 'group').i = 2*c
  graph.graph.node.insert(1, h.make_node('Gather', ['x', 'y_expand_index'], ['y_expand'], axis=1))
  info = {v.name: v for v in onnx.shape_inference.infer_shapes(graph).graph.value_info}
  graph.graph.output.extend([info['x'], info['y']])
  monkeypatch.setattr(level5, 'GROUP_HASHES', ('', hashlib.sha256(graph.SerializeToString()).hexdigest()))
  data, shapes = level5.group_graph(model, True)
  assert list(onnx.load_from_string(data).graph.initializer[:2]) == params
  assert shapes['y'] == (1, 128, 16, 32) and original == model.SerializeToString()
  model.graph.node[1].input[0] = 'changed'
  with pytest.raises(ValueError, match='convolution'):
    level5.group_graph(model, True)


@pytest.mark.parametrize('fault', ['none', 'control', 'entry', 'mutated', 'nan'])
def test_group_comparison(monkeypatch, fault):
  import numpy as np
  import onnx
  from openpilot.tools.jetson import model_accuracy
  zero = np.zeros(2576, np.float16)
  samples = {k: [({}, zero, 'input', zero)] * 8 for k in level5.L2_BASELINES}
  shapes = {'outputs': (1, 2576), 'x': (1,), 'y': (1,)}
  model = SimpleNamespace(graph=SimpleNamespace(initializer=[], node=[SimpleNamespace(input=['x'], output=['y'])]))
  monkeypatch.setattr(level5, 'GROUPS', (('x', 'y', 64),))
  monkeypatch.setattr(level5, 'cpu_execution_graph', lambda *a: model)
  monkeypatch.setattr(level5, 'group_graph', lambda *a: (b'test', shapes))
  monkeypatch.setattr(level5, 'l2_references', lambda *a, **kw: (samples, {}))
  monkeypatch.setattr(model_accuracy, 'input_digest', lambda feeds: 'bad' if fault == 'mutated' else 'input')
  monkeypatch.setattr(onnx.numpy_helper, 'to_array', lambda v: np.zeros(1))
  monkeypatch.setattr(level5, 'group_errors', lambda *a: None)
  def run(native):
    out = zero.copy()
    if native and fault == 'control':
      out[0] = -0.
    elif not native:
      out[0] = np.nan if fault == 'nan' else 1.
    return dict(outputs=out[None], x=np.array([not native and fault == 'entry'], np.float16), y=np.zeros(1, np.float16))
  cpu = SimpleNamespace(session=SimpleNamespace(get_session_options=lambda: None), run=lambda v: run(True))
  monkeypatch.setattr(level5, 'cpu_references', lambda *a: (cpu, SimpleNamespace(run=lambda v: run(False))))
  def trial():
    return level5.group_trial(None, {}, None, None, dict(cpu_runtime=dict(cpu_sessions=2, version='1.23.2', arch='aarch64')))
  if fault != 'none':
    with pytest.raises(ValueError, match='reference|entry|inputs|finite'):
      trial()
    return
  result = trial()
  assert level5.verify_result(result, level5.GROUP_BIAS) is result
  assert result['rows']['stress']['expanded_vs_original'][0] == 8
  assert result['engine_built'] is result['numerical_equivalence_verified'] is False
  for bad in (dict(engine_built=True), dict(numerical_equivalence_verified=True), dict(graph_hashes=[]), dict(group_checks={})):
    with pytest.raises(ValueError):
      level5.verify_groups(dict(result, **bad))
  result['group_checks']['y']['original_vs_repeated'] = [0, 1.]
  with pytest.raises(ValueError, match='replay'):
    level5.verify_groups(result)


def test_policy_graph_preserves_public_half_and_history(monkeypatch):
  import hashlib
  import numpy as np
  from onnx import helper as h, TensorProto as T, numpy_helper, load_from_string
  fp = 'InsertedPrecisionFreeCast_'
  def fixture(attention, bridge):
    inputs = [h.make_tensor_value_info('features_buffer', T.FLOAT16, [1, 24, 512])]
    nodes, params = [], []
    for key in ('policy/linear_6', 'policy/matmul_1', 'vision/div_2'):
      inputs.append(h.make_tensor_value_info(fp+key, T.FLOAT, [1, 512]))
      dest = T.FLOAT if attention and key.startswith('policy/') else T.FLOAT16
      nodes.append(h.make_node('Cast', [fp+key], [key], to=dest))
    nodes.append(h.make_node('Concat', ['vision/div_2'], ['vision/outputs'], axis=1))
    if bridge:
      nodes.append(h.make_node('Identity', [fp+'vision/div_2'], ['current_hidden_flat']))
    else:
      names = ['hidden_starts', 'hidden_ends', 'hidden_axes', 'hidden_steps']
      params.extend(numpy_helper.from_array(np.array([x], np.int64), key) for key, x in zip(names, [0, 512, 1, 1], strict=True))
      nodes.append(h.make_node('Slice', ['vision/outputs', *names], ['current_hidden_flat']))
    params.append(numpy_helper.from_array(np.array([1], np.int64), 'axes'))
    nodes.append(h.make_node('Unsqueeze', ['current_hidden_flat', 'axes'], ['current_hidden']))
    if bridge:
      nodes.append(h.make_node('Cast', ['features_buffer'], ['history_fp32'], to=T.FLOAT))
    nodes.append(h.make_node('Concat', ['history_fp32' if bridge else 'features_buffer', 'current_hidden'], ['series'], axis=1))
    out = h.make_tensor_value_info('vision/outputs', T.FLOAT16, [1, 512])
    return h.make_model(h.make_graph(nodes, 'fixture', inputs, [out], params), opset_imports=[h.make_opsetid('', 22)]).SerializeToString()
  source = fixture(False, False)
  expected = [fixture(True, bridge) for bridge in (False, True)]
  with pytest.raises(ValueError, match='input graph'):
    level5.policy_graph(source, False)
  monkeypatch.setattr(level5, 'VISION_HASHES', ('', hashlib.sha256(source).hexdigest()))
  with pytest.raises(ValueError, match='candidate'):
    level5.policy_graph(source, True)
  monkeypatch.setattr(level5, 'POLICY_HASHES', tuple(hashlib.sha256(data).hexdigest() for data in expected))
  assert [level5.policy_graph(source, flag) for flag in (False, True)] == expected
  changed = load_from_string(source)
  changed.graph.node[-1].input[0] = 'unknown'
  data = changed.SerializeToString()
  monkeypatch.setattr(level5, 'VISION_HASHES', ('', hashlib.sha256(data).hexdigest()))
  with pytest.raises(ValueError, match='bridge'):
    level5.policy_graph(data, True)


def test_policy_uses_current_unrounded_features_only():
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  raw = np.full((1, 512), 1.0001, np.float32)
  packed = np.ones((1, 2576), np.float16)
  data = {'outputs': packed, 'vision/div_2': raw}
  def replay(feeds, x):
    assert np.array_equal(raw[0], x[1064:1576])
    return np.zeros(1000)
  out = level5.raw_policy_output(replay, {}, data, input_digest({}))
  assert np.all(out[:1576] == 1) and not out[1576:].any() and np.all(packed == 1)
  with pytest.raises(ValueError, match='replay'):
    level5.raw_policy_output(replay, {}, data, 'wrong')
  with pytest.raises(ValueError, match='replay'):
    level5.raw_policy_output(lambda *a: np.full(1000, np.nan), {}, data, input_digest({}))
  raw[0, 0] = 2
  with pytest.raises(ValueError, match='hidden feature'):
    level5.raw_policy_output(replay, {}, data, input_digest({}))


@pytest.mark.parametrize('fault', ['none', 'repeat', 'vision', 'input', 'reject'])
def test_policy_replay_invariants(monkeypatch, fault):
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  base = np.zeros(2576, np.float16)
  samples = {k: [({}, base, 'pin', base)] * 8 for k in level5.L2_BASELINES}
  monkeypatch.setattr(level5, 'cpu_execution_graph', lambda *a: object())
  monkeypatch.setattr(level5, 'vision_graph', lambda *a: b'original')
  monkeypatch.setattr(level5, 'policy_graph', lambda data, bridge: b'bridge' if bridge else b'attention')
  monkeypatch.setattr(model_accuracy, 'input_digest', lambda feeds: 'changed' if fault == 'input' else 'pin')
  def refs(stack, a, b, progress, c):
    assert [p.read_bytes() for p in (a,b,c)] == [b'original', b'attention', b'bridge']
    def ref(n):
      calls = []
      def run(feeds):
        calls.append(True)
        v = base.copy()
        v[1576:1576+n] = n
        if n == 1 and fault == 'vision':
          v[1064] = 1
        if n == 1 and fault == 'repeat' and len(calls) == 2:
          v[-1] = -0.
        return {'outputs': v[None]}
      return SimpleNamespace(run=run)
    return ref(3), ref(2), ref(2 if fault == 'reject' else 1)
  monkeypatch.setattr(level5, 'cpu_references', refs)
  if fault not in ('none', 'reject'):
    with pytest.raises(ValueError, match='vision|inputs|bridge'):
      level5.policy_precision_replay(None, None, samples, {})
    return
  rows, steps, corrected = level5.policy_precision_replay(None, None, samples, {})
  assert len(corrected) == 16 and steps['edge']['norm_vs_wide'][3] == 24
  assert level5.policy_improved(rows, steps) is (fault == 'none')


def test_vision_steps_do_not_waive_adjacent_half_errors():
  import numpy as np
  a = np.zeros(2576, np.float16)
  a[[0, 117, 1064, 1576, 2566]] = [1., -64., 2., 1357., 128.]
  b = np.nextafter(a, np.full_like(a, np.inf))
  b[2566] = 130
  stats = {}
  level5.vision_steps(stats, 'probe', a, b)
  assert stats['probe'] == [0, 1, 0, 1, 1, 2]
  with pytest.raises(ValueError, match='FP16'):
    level5.vision_steps(stats, 'bad', a.astype(np.float32), b)


def test_vision_graph_isolated_precision(monkeypatch):
  import hashlib
  import numpy as np
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  def fixture(conv, norm):
    nodes, params, inputs = [], [], []
    for i in range(18):
      name = f'vision/entry{i}' if i < 16 else tuple(level5.L2_PATHS)[i-16]
      x = 'InsertedPrecisionFreeCast_' + name
      inputs.append(h.make_tensor_value_info(x, T.FLOAT, [1, 1, 1, 1]))
      nodes.append(h.make_node('Cast', [x], [name], to=T.FLOAT if (conv if i < 16 else norm) else T.FLOAT16))
      if i >= 16:
        nodes.append(h.make_node('Clip', [name, 'min'], [name + '_clipped']))
    params.append(nh.from_array(np.array(.25, np.float32 if norm else np.float16), 'min'))
    for i in range(44):
      dtype = np.float32 if conv else np.float16
      w, b = f'w{i}', f'b{i}'
      params.extend([nh.from_array(np.ones((1, 1, 1, 1), dtype), w), nh.from_array(np.array([i], dtype), b)])
      inp = f'vision/entry{i}' if i < 16 else f'vision/conv2d_{i-1}'
      nodes.append(h.make_node('Conv', [inp, w, b], [f'vision/conv2d_{i}']))
    nodes.append(h.make_node('Cast', ['vision/conv2d_43'], ['outputs'], to=T.FLOAT16))
    out = h.make_tensor_value_info('outputs', T.FLOAT16, [1, 1, 1, 1])
    return h.make_model(h.make_graph(nodes, 'vision', inputs, [out], params), opset_imports=[h.make_opsetid('', 22)])
  monkeypatch.setattr(level5, 'GROUPS', (('x', 'vision/conv2d_11', 1),))
  model = fixture(False, False)
  original = model.SerializeToString()
  with pytest.raises(ValueError, match='ARM export'):
    level5.vision_graph(model, False)
  monkeypatch.setattr(level5, 'ARM_EXPORT', hashlib.sha256(original).hexdigest())
  with pytest.raises(ValueError, match='vision candidate'):
    level5.vision_graph(model, True)
  expected = [fixture(True, norm).SerializeToString() for norm in (False, True)]
  monkeypatch.setattr(level5, 'VISION_HASHES', tuple(hashlib.sha256(x).hexdigest() for x in expected))
  assert [level5.vision_graph(model, norm) for norm in (False, True)] == expected
  assert model.SerializeToString() == original


@pytest.mark.parametrize('fault', ['none', 'repeat', 'nan', 'modified', 'hidden'])
def test_vision_cpu_controls(monkeypatch, fault):
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  base = np.zeros(2576, np.float16)
  wide = base.copy()
  wide[:5] = 2
  samples = {k: [({}, base, 'pin', wide)]*8 for k in level5.L2_BASELINES}
  monkeypatch.setattr(level5, 'cpu_execution_graph', lambda *a: object())
  monkeypatch.setattr(level5, 'vision_graph', lambda model, norm: b'b' if norm else b'a')
  monkeypatch.setattr(model_accuracy, 'input_digest', lambda feeds: 'changed' if fault == 'modified' else 'pin')
  def sessions(stack, a, b, progress):
    assert a.read_bytes() == b'a' and b.read_bytes() == b'b'
    calls = []
    def run(feeds):
      calls.append(1)
      y = wide.copy()
      y[0] += .5
      if fault == 'repeat' and len(calls) == 2:
        y[2] = 1
      if fault == 'nan':
        y[1] = np.nan
      if fault == 'hidden':
        y[1064] = .25
      return {'outputs': y[None]}
    x = wide.copy()
    x[:3] += 1
    return SimpleNamespace(run=lambda feeds: {'outputs': x[None]}), SimpleNamespace(run=run)
  monkeypatch.setattr(level5, 'cpu_references', sessions)
  if fault in ('repeat', 'nan', 'modified'):
    with pytest.raises(ValueError, match='replay|finite|inputs'):
      level5.vision_replay(None, None, samples, {})
    return
  rows, corrected = level5.vision_replay(None, None, samples, {})
  assert len(corrected) == 16 and corrected[-1][0] == 'edge'
  assert rows['stress']['conv_vs_wide'][0] == 24
  assert rows['edge']['norm_vs_original'][1] == 2.5
  assert level5.vision_improved(rows) is (fault == 'none')


def test_cpu_first_conv_fp64_geometry():
  import numpy as np
  from onnx import helper, numpy_helper
  w = np.zeros((64, 24, 3, 3), np.float32)
  w[0, 1, 1, 1] = 2
  w[1, 23, 0, 2] = 3
  params = [numpy_helper.from_array(w, 'w'), numpy_helper.from_array(np.ones(64, np.float32), 'b')]
  node = helper.make_node('Conv', ['vision/div', 'w', 'b'], ['vision/conv2d'], group=1, pads=[1]*4, strides=[2, 2],
                          dilations=[1, 1], auto_pad='NOTSET')
  model = helper.make_model(helper.make_graph([node], 'fixture', [], [], params))
  replay = level5.first_conv(model)
  x = np.zeros((1, 24, 128, 256), np.float16)
  x[0, 1, 126, 254] = 4
  x[0, 23, 1, 3] = -2
  y = replay(x)
  assert y.dtype == np.float64 and y[0, 0, 63, 127] == 9 and y[0, 1, 1, 1] == -5 and np.count_nonzero(y != 1) == 2
  with pytest.raises(ValueError, match='shape'):
    replay(x[0])
  model.graph.node[0].input[0] = 'wrong'
  with pytest.raises(ValueError, match='stem convolution'):
    level5.first_conv(model)


def test_cpu_observers_select_real_operands(spec):
  from onnx import helper, TensorProto as T
  x, y, *rest = level5.CPU_TAPS
  px, py = ('InsertedPrecisionFreeCast_' + k for k in (x, y))
  nodes = [helper.make_node('Div', ['a', 'b'], [x]), helper.make_node('Cast', [x], [px], to=T.FLOAT),
           helper.make_node('Conv', [px, 'w'], [py]), helper.make_node('Cast', [py], [y], to=T.FLOAT16)]
  nodes.extend(helper.make_node('Identity', [y], [k]) for k in rest)
  info = [helper.make_tensor_value_info(k, T.FLOAT if k in (px, py) else T.FLOAT16, [1]) for k in (px, py, *level5.CPU_TAPS)]
  output = helper.make_tensor_value_info('outputs', T.FLOAT16, [1, 2576])
  graph = helper.make_graph(nodes, 'fixture', [], [output], value_info=info)
  extra = [dict(name=k, shape=[1]) for k in level5.CPU_TAPS]
  _, names, bits = level5.cpu_observers(helper.make_model(graph), extra)
  assert names == [px, py, *rest] and bits == [32, 32] + [16] * len(rest)
  graph.node[2].input[0] = x
  assert level5.cpu_observers(helper.make_model(graph), extra)[1][0] == x
  extra[0]['shape'] = [2]
  with pytest.raises(ValueError, match='operand'):
    level5.cpu_observers(helper.make_model(graph), extra)


@pytest.mark.parametrize('fault', ['none', 'drift', 'signed_zero', 'wrong_input', 'nonfinite'])
def test_cpu_precision_gate(monkeypatch, fault):
  import hashlib
  import numpy as np
  import onnx
  from openpilot.tools.jetson import model_accuracy
  data = b'graph'
  monkeypatch.setattr(level5, 'CPU_TRACE_SHA', hashlib.sha256(data).hexdigest())
  monkeypatch.setattr(onnx, 'load', lambda p: None)
  monkeypatch.setattr(level5, 'cpu_execution_graph', lambda *args: None)
  monkeypatch.setattr(level5, 'layer_graph', lambda *a, **kw: (data, [dict(name=k, shape=[1]) for k in level5.CPU_TAPS]))
  monkeypatch.setattr(level5, 'cpu_observers', lambda *args: (data, level5.CPU_TAPS, [32] * len(level5.CPU_TAPS)))
  monkeypatch.setattr(level5, 'first_conv', lambda m: lambda x: x.astype(np.float64))
  zero = np.zeros(2576, np.float16)
  samples = {k: [({}, zero, 'input', zero)] * 8 for k in level5.L2_BASELINES}
  monkeypatch.setattr(model_accuracy, 'input_digest', lambda feeds: 'bad' if fault == 'wrong_input' else 'input')
  monkeypatch.setattr(level5, 'l2_references', lambda *a, **kw: (samples, {}))
  def run(feeds):
    outputs = zero.copy()
    outputs[0] = {'drift': .001, 'signed_zero': -0., 'nonfinite': np.nan}.get(fault, 0.)
    return dict(outputs=outputs[None], **{k: np.zeros(1, np.float32) for k in level5.CPU_TAPS})
  ref = SimpleNamespace(run=run, session=SimpleNamespace(get_session_options=lambda: None))
  monkeypatch.setattr(level5, 'cpu_references', lambda *a: (ref, ref))
  def trial():
    return level5.cpu_trace_trial(None, {}, None, None, dict(cpu_runtime=dict(cpu_sessions=2, version='1.23.2')))
  if fault in ('wrong_input', 'signed_zero', 'nonfinite'):
    with pytest.raises(ValueError, match='inputs|signed zero|finite'):
      trial()
    return
  result = trial()
  assert level5.verify_result(result, level5.CPU_TRACE) is result and len(json.dumps(result)) < 4092
  assert result['engine_built'] is result['numerical_equivalence_verified'] is False
  if fault == 'drift':
    assert result['status'] == 'cpu_trace_rejected' and 'cpu_delta' not in result
    result['cpu_delta'] = []
  else:
    assert result['status'] == 'cpu_trace_measured'
    result['first_conv_max']['native_vs_fp64'] = float('nan')
  with pytest.raises(ValueError):
    level5.verify_result(result, level5.CPU_TRACE)


def test_affine_replay_localizes_own_input():
  import numpy as np
  from onnx import helper, numpy_helper
  w = np.zeros((1024, 512), np.float32)
  w[:, 0] = 2
  b = np.ones(1024, np.float32)
  params = [numpy_helper.from_array(w, 'w'), numpy_helper.from_array(b, 'b')]
  nodes = [helper.make_node('Gemm', [source, 'w', 'b'], [target], alpha=1., beta=1., transA=0, transB=1)
           for source, target in level5.AFFINE_TAPS]
  model = helper.make_model(helper.make_graph(nodes, 'fixture', [], [], params))
  weights = level5.affine_weights(model)
  peaks, values = {}, {}
  for i, (source, target) in enumerate(level5.AFFINE_TAPS):
    values[source] = np.full((1, 512), i, np.float32)
    values[target] = np.full((1, 1024), 2 * i + 1, np.float32)
  level5.affine_errors(peaks, weights, values)
  assert peaks == {'vision/linear_7': 0., 'policy/linear_10': 0.}
  values['vision/linear_7'][0, 1] += .5
  level5.affine_errors(peaks, weights, values)
  assert peaks == {'vision/linear_7': .5, 'policy/linear_10': 0.}
  values['policy/select'][0, 1] = np.nan
  with pytest.raises(ValueError, match='affine replay'):
    level5.affine_errors(peaks, weights, values)
  model.graph.node[0].input[0] = 'different'
  with pytest.raises(ValueError, match='affine operator'):
    level5.affine_weights(model)


@pytest.mark.parametrize('full', [False, True])
def test_split_recomputes_all_heads_and_checks_actual_operands(full):
  import numpy as np
  from onnx import helper, numpy_helper
  nodes, params, ends, values = [], [], [], {}
  def param(name, shape, value):
    params.append(numpy_helper.from_array(np.full(shape, value, np.float32), name))
    return name
  def node(op, x, name, *args, **attrs):
    nodes.append(helper.make_node(op, [x, *args], [name], **attrs))
  widths = (55, 32, 12, 6, 12, 528, 8, 264, 144, 3, 990, 8)
  for i, width in enumerate(widths):
    group = 0 if i < 5 else 1 if i < 10 else 2
    root = level5.ROOTS[group]
    values[root] = np.array([[group+1]], np.float32)
    names = level5.ALL_BRANCHES[i]
    x = root
    for j, name in enumerate(names):
      size = width if j >= 7 else 1
      if j in (0, 2, 4, 7):
        node('Gemm', x, name, param(name+'w', (size, 1), 1), param(name+'b', (size,), 0),
             alpha=1., beta=1., transA=0, transB=1)
      elif j == 5:
        node('Add', names[1], name, x)
      elif j == 8:
        node('Mul', x, name, param(name+'s', (size,), .5))
      else:
        node('Relu', x, name)
      if full or name in level5.SPLIT_TAPS:
        values[name] = np.full((1, size), (group+1) * (2 if 5 <= j <= 7 else 1), np.float32)
      x = name
    ends.append(x)
  node('Concat', ends[0], 'vision/outputs', *ends[1:10], 'vision/div_2', axis=1)
  node('Concat', ends[10], 'policy/outputs', ends[11], param('policy/pad', (1, 2), 0), axis=1)
  model = helper.make_model(helper.make_graph(nodes, 'fixture', [], [], params))
  values['outputs'] = np.full((1, 2576), -5., np.float16)
  if full:
    values['vision/div_2'] = np.full((1, 512), -5., np.float32)
  replay = level5.split_heads(model, full=full)
  peaks = {}
  actual = replay(values, peaks)
  assert set(peaks) == set(level5.ALL_TAPS[3:-1] if full else level5.SPLIT_TAPS[3:]) and not any(peaks.values())
  expected = np.repeat([2, 4, 2, 4, -5, 3, 6, 0], [117, 800, 144, 3, 512, 990, 8, 2])
  assert actual.dtype == np.float16 and np.array_equal(actual, expected)
  if full:
    values['outputs'][0] = actual
    assert level5.check_assembly(values) == 0
    for idx in (0, 116, 117, 1063, 1064, 1575, 1576, 2565, 2566, 2575):
      values['outputs'][0, idx] += 1
      assert level5.check_assembly(values) == 1
      values['outputs'][0, idx] -= 1
    assert len(peaks) == 98
    with pytest.raises(ValueError, match='Incomplete head operations'):
      level5.split_peaks({}, True)
  values['policy/linear_17'] += 1
  assert np.array_equal(replay(values, peaks), expected)
  assert peaks['policy/linear_17'] == peaks['policy/add_7'] == 1
  if full:
    assert level5.split_peaks(peaks, True)[4:6] == [[10, 1.], [10, 1.]]
  values['policy/relu_3'] *= 30000
  with pytest.raises(ValueError, match='Invalid split outputs'):
    replay(values, peaks)
  model.graph.node[5].input[0] = 'different'
  with pytest.raises(ValueError, match='residual path'):
    level5.split_heads(model)


def test_line_graphs_isolate_images_and_preserve_weights(monkeypatch):
  import hashlib
  import numpy as np
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  def fixture(mode):
    inputs = [h.make_tensor_value_info(k, T.FLOAT, [1, 512]) for k in ('img', 'big_img')]
    nodes = [h.make_node('Add', ['img', 'big_img'], ['start'])]
    prev = 'start'
    for i in range(19):
      end = f'InsertedPrecisionFreeCast_vision/gelu_{i}'
      if mode == 'bridge':
        for j, op in enumerate(('Mul', 'Pow', 'Mul', 'Sum', 'Sqrt', 'Mul', 'Tanh', 'Sum', 'Mul')):
          nodes.append(h.make_node(op, [prev, prev], [end if j == 8 else f'x{i}_{j}']))
      else:
        nodes.append(h.make_node('Gelu', [prev], [end], approximate='tanh'))
      prev = end
    nodes.append(h.make_node('Relu', [prev], [level5.LINE_ROOT]))
    if mode == 'tail':
      inputs, nodes = [h.make_tensor_value_info(level5.LINE_ROOT, T.FLOAT, [1, 512])], []
    params, outputs = [], []
    for k, width in zip(('vision/linear_34', 'vision/linear_33'), (528, 264), strict=True):
      w = np.full((512, width), 0.1, np.float16)
      if mode in ('bridge', 'dynamic'):
        params.append(nh.from_array(w, k + '_w'))
        nodes.append(h.make_node('Cast', [k + '_w'], [k + '_fp'], to=T.FLOAT))
      else:
        params.append(nh.from_array(w.astype(np.float32), k + '_fp'))
      nodes.append(h.make_node('MatMul', [level5.LINE_ROOT, k + '_fp'], [k + '_product']))
      nodes.append(h.make_node('Cast', [k + '_product'], [k], to=T.FLOAT16))
      outputs.append(h.make_tensor_value_info(k, T.FLOAT16, [1, width]))
    if mode == 'bridge':
      inputs.append(h.make_tensor_value_info('history', T.FLOAT, [1, 512]))
      nodes.append(h.make_node('Add', [level5.LINE_ROOT, 'history'], ['policy/output']))
    graph = h.make_graph(nodes, 'nexo_lines', inputs, outputs, params)
    return h.make_model(graph, opset_imports=[h.make_opsetid('', 20)]).SerializeToString()

  bridge = fixture('bridge')
  monkeypatch.setattr(level5, 'POLICY_HASHES', ('', hashlib.sha256(bridge).hexdigest()))
  with pytest.raises(ValueError, match='Changed line subgraph'):
    level5.line_graphs(bridge)
  expected = tuple(fixture(k) for k in ('dynamic', 'fixed', 'tail'))
  monkeypatch.setattr(level5, 'LINE_HASHES', tuple(hashlib.sha256(x).hexdigest() for x in expected))
  assert level5.line_graphs(bridge) == expected
  monkeypatch.setattr(level5, 'FOUR_RANGES', level5.LINE_RANGES)
  monkeypatch.setattr(level5, 'FOUR_SHA', level5.LINE_HASHES[1])
  assert level5.line_graphs(bridge, four_only=True) == expected[1]


def test_line_isolation_and_replay():
  import numpy as np
  base = np.arange(2576, dtype=np.float16)
  base[645:653] = -0.
  before = base.tobytes()
  parts = np.ones(528, np.float16), np.ones(264, np.float16)
  result = level5.replace_lines(base, parts)
  assert base.tobytes() == before and np.all(result[117:645] == 1) and np.all(result[653:917] == 1)
  mask = np.ones(2576, bool)
  mask[117:645] = mask[653:917] = False
  assert result[mask].tobytes() == base[mask].tobytes()
  with pytest.raises(ValueError, match='Unexpected ARM bridge'):
    level5.line_graphs(b'unknown')
  with pytest.raises(ValueError, match='Invalid line replacement'):
    level5.replace_lines(base, parts[::-1])
  def outputs(value):
    return {'vision/linear_34': np.full((1, 528), value, np.float16), 'vision/linear_33': parts[1][None]}
  for a, b in ((np.nan, 1.), (0., -0.)):
    it = iter((a, b))
    with pytest.raises(ValueError, match='finite|Unstable'):
      level5.line_parts(SimpleNamespace(run=lambda _, it=it: outputs(next(it))), {})


@pytest.mark.parametrize('fp32_only,drift', [(False, False), (False, True), (True, False), (True, True), (True, 'repeat'),
                                        ('split', False), ('split', True), ('split', 'repeat'),
                                        ('full', False), ('full', True), ('full', 'repeat'), ('full', 'pack'),
                                        ('vision', False), ('vision', 'reject'), ('vision', 'order'),
                                        ('policy', False), ('policy', 'control'), ('policy', 'reject'),
                                        ('lines', False), ('lines', 'reject'), ('lines', 'suffix')])
def test_layer_probe_guard_replay_and_report(monkeypatch, tmp_path, drift, fp32_only):
  import copy
  import hashlib
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  calls = []
  policy = fp32_only == 'policy'
  vision = policy or fp32_only == 'vision'
  lines = fp32_only == 'lines'
  full = vision or lines or fp32_only == 'full'
  split = full or fp32_only == 'split'
  fp32_only = bool(fp32_only)
  taps = level5.ALL_TAPS if full else level5.SPLIT_TAPS if split else level5.TAPS
  raw = b'cpu', b'wide'
  monkeypatch.setattr(level5, 'LAYER_SHAS', tuple(hashlib.sha256(x).hexdigest() for x in raw))
  monkeypatch.setattr(level5, 'SPLIT_SHA', level5.LAYER_SHAS[1])
  monkeypatch.setattr(level5, 'ALL_SHA', level5.LAYER_SHAS[1])
  monkeypatch.setattr(level5, 'check_assembly', lambda values: 1. if drift == 'pack' else 0.)
  def fake_tail(values, peaks):
    peaks.update({name: float(values[name][0]) for branch in (level5.ALL_BRANCHES if full else level5.BRANCHES) for name in branch})
    tail = values['outputs'][0].copy()
    tail[1576] = 7.
    return tail
  monkeypatch.setattr(level5, 'split_heads', lambda model, full: fake_tail)
  plan = tmp_path / 'plan'
  plan.write_bytes(b'archived')
  monkeypatch.setattr(level5, 'FP32_SHA', prepare_engine.digest(plan))
  import onnx
  monkeypatch.setattr(onnx, 'load', lambda path: object())
  def fake_affine(peaks, weights, values):
    peaks.update({target: float(values[target][0]) for _, target in level5.AFFINE_TAPS})
  monkeypatch.setattr(level5, 'affine_weights', lambda model: {})
  monkeypatch.setattr(level5, 'affine_errors', fake_affine)
  def shape(k):
    return (1, 512) if (policy and k == 'vision/div_2') or (lines and k == 'vision/relu_9') else (1,)
  def layer_graph(graph, wide, *, split=False, full=False):
    assert wide or not fp32_only
    return raw[wide], [dict(name=k, shape=shape(k), dtype='FLOAT') for k in (taps if wide else level5.NATIVE_TAPS)]
  monkeypatch.setattr(level5, 'layer_graph', layer_graph)
  opened = []
  def refs(stack, a, b, progress):
    if b is None:
      kind = a.read_bytes().decode()
      assert lines and not opened
      opened.append(kind)
      stack.callback(opened.pop)
      progress['cpu_runtime'] = dict(cpu_sessions=1, arch='aarch64', version='1.23.2')
      if kind == 'bridge':
        packed = wide_out.copy()
        packed[[117, 653]] = 3.
        return (SimpleNamespace(run=lambda _: {'outputs': packed[None]}),)
      assert kind in ('dynamic', 'fixed', 'tail')
      return (Line('control' if kind == 'tail' else kind),)
    assert not fp32_only or a == 'original'
    progress['cpu_runtime'] = dict(cpu_sessions=2, arch='aarch64', version='1.23.2')
    def ref(wide):
      def run(feeds):
        result = Reference().run(feeds)
        if fp32_only and not wide:
          if drift == 'repeat':
            result['outputs'][0, 119] = -0.
          return result
        if fp32_only:
          result['outputs'][0, 10] = 5.
        result.update({k: np.ones(1, np.float32 if wide else np.float16)
                       for k in (taps if wide else level5.NATIVE_TAPS)})
        if policy:
          result['vision/div_2'] = np.zeros((1, 512), np.float32)
        if lines:
          result['vision/relu_9'] = np.ones((1, 512), np.float32)
        if drift and not (vision or lines) and wide == fp32_only:
          result['outputs'][0, 119] = .001 if fp32_only else 1.
        return result
      return SimpleNamespace(run=run, session=SimpleNamespace(get_session_options=lambda: None))
    return ref(False), ref(True)
  monkeypatch.setattr(level5, 'cpu_references', refs)
  zero = np.zeros(2576, np.float16)
  wide_out = zero.copy()
  if fp32_only:
    wide_out[10] = 5.
  feeds = {k: np.ones(1, np.uint8) for k in ('img', 'big_img')} if lines else {}
  sample = (feeds, zero, model_accuracy.input_digest(feeds), wide_out)
  monkeypatch.setattr(level5, 'l2_references', lambda *a, **kw: ({k: [sample] * 8 for k in level5.L2_BASELINES}, {}))

  def vision_replay(original, options, samples, progress):
    out, rows = [], {}
    for k, batch in samples.items():
      rows[k] = {}
      for i, (_, native, digest, ref) in enumerate(batch):
        x, y = ref.copy(), ref.copy()
        if i < 4 or drift == 'reject':
          x[10] -= 1
        if i < 2 or drift == 'reject':
          y[10] -= .5
        for label, left, right in zip(level5.VISION_CPU, (ref, x, x, y, y), (native, ref, native, ref, native), strict=True):
          level5.layer_row(rows[k], label, left, right)
        out.append((k, digest if drift != 'order' else 'wrong', y))
    return rows, out
  monkeypatch.setattr(level5, 'vision_replay', vision_replay)
  def controls(original, options, samples, progress):
    rows, steps, out = {}, {}, []
    for key, batch in samples.items():
      row, counts = {}, {}
      for _, baseline, digest, wide in batch:
        a, b, c = wide.copy(), wide.copy(), wide.copy()
        a[1576:1580], b[1576:1578] = 4., 2.
        if drift == 'reject':
          c = b
        for label, x, y in zip(level5.POLICY_CPU, (wide, a, b, c, c), (baseline, wide, wide, wide, baseline), strict=True):
          level5.layer_row(row, label, x, y)
          if label in level5.POLICY_STEPS:
            level5.vision_steps(counts, label, x, y)
        out.append((key, digest, c, a))
      rows[key], steps[key] = row, counts
    return rows, steps, out
  monkeypatch.setattr(level5, 'policy_precision_replay', controls)
  def suffix(feeds, packed):
    return np.full(1000, float(drift == 'control' or packed[10] == 0))
  monkeypatch.setattr(level5, 'policy_reference', lambda *a: suffix)

  class Line:
    session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])
    def __init__(self, kind):
      self.kind = kind
    def run(self, values):
      if self.kind in ('tail', 'control'):
        assert set(values) == {level5.LINE_ROOT}
        assert np.all(values[level5.LINE_ROOT] == int(self.kind == 'control'))
        error = self.kind == 'tail' or drift == 'suffix'
      else:
        assert set(values) == {'img', 'big_img'}
        error = self.kind == 'dynamic' or drift == 'reject'
      return {'vision/linear_34': np.full((1, 528), float(error), np.float16), 'vision/linear_33': np.zeros((1, 264), np.float16)}
    def close(self):
      calls.append('tail closed')

  class Engine:
    inputs = feeds
    def host_input(self, k):
      return feeds[k]
    def __init__(self, path):
      self.probe = Path(path) != plan
      calls.append(('open', self.probe))
      self.outputs = {'outputs': zero[None, :]}
      if self.probe:
        self.outputs.update({k: np.zeros(shape(k), np.float32) for k in taps})
        if lines:
          self.outputs['outputs'] = zero[None, :].copy()
          self.outputs['outputs'][0, [117, 653, 1576]] = 1.
    def load_inputs(self, values):
      assert values is feeds
    def run_without_graph(self):
      return self.outputs
    def close(self):
      calls.append(('close', self.probe))

  def build(data, *args, layers, split, full):
    assert layers and data == b'wide'
    calls.append('build')
    return b'probe'
  monkeypatch.setattr(level5, 'bench_plan', build)
  contract = dict(inputs=[], outputs=[dict(name='outputs', shape=(1, 2576), dtype='FLOAT16')])
  spec = None
  if lines:
    spec = SimpleNamespace(output_slices=dict(lane_lines=slice(117, 645), lane_lines_prob=slice(645, 653), road_edges=slice(653, 917)))
    contract['inputs'] = [dict(name=k, shape=(1,), dtype='UINT8') for k in feeds]
    monkeypatch.setattr(level5, 'cpu_execution_graph', lambda *a: None)
    monkeypatch.setattr(level5, 'vision_graph', lambda *a: None)
    monkeypatch.setattr(level5, 'policy_graph', lambda *a: b'bridge')
    raw_lines = (b'dynamic', b'fixed', b'tail')
    monkeypatch.setattr(level5, 'line_graphs', lambda data: raw_lines)
    monkeypatch.setattr(level5, 'LINE_HASHES', tuple(hashlib.sha256(x).hexdigest() for x in raw_lines))
    monkeypatch.setattr(model_accuracy, 'CPUReference', lambda path: Line(path.read_bytes().decode()))
  identity = ('graph', plan, None, level5.FP32_SHA)
  progress = {}
  def run():
    return level5.layer_trial(spec, dict(original={}, candidate=contract), 'original', identity, None, None, Engine, progress,
                              fp32_only=fp32_only, split=split, full=full, vision=vision and not policy, policy=policy, lines=lines)
  if lines:
    if drift == 'suffix':
      with pytest.raises(ValueError, match='suffix changed CPU'):
        run()
      assert not calls
      return
    report = run()
    assert level5.verify_result(report, level5.LINES) is report
    assert level5.verify_result(report, level5.LINES_NOW) is report
    assert not opened and report['cpu_runtime']['line_sessions_at_once'] == 1
    assert len(json.dumps(report, separators=(',', ':'))) <= 4092
    assert report['line_over']['edge']['bridge'] == [8, 8]
    if drift:
      assert not calls and report['status'] == 'lines_cpu_rejected'
    else:
      assert calls.count('build') == 1 and calls[-1] == 'tail closed'
      assert report['status'] == 'lines_measured'
      row = report['rows']['stress']
      assert [row[x + '_vs_wide'][0] for x in level5.LINE_GPU] == [32, 4240, 16]
      assert report['line_over']['edge']['image'] == [0, 0]
      for field in ('head_over', 'rows', 'line_over'):
        bad = copy.deepcopy(report)
        if field == 'head_over':
          bad[field]['probe'][5] -= 1
          bad[field]['probe'][7] += 1
        elif field == 'rows':
          bad[field]['edge']['image_vs_wide'][4] = 2.
        else:
          bad[field]['edge']['probe'][1] -= 1
        with pytest.raises(ValueError):
          level5.verify_result(bad, level5.LINES)
    for patch in (dict(line_hashes=[]), dict(line_max={}), dict(tail_cpu_ms=[]), dict(numerical_equivalence_verified=True)):
      with pytest.raises(ValueError):
        level5.verify_result(dict(report, **patch), level5.LINES)
    return
  if policy:
    if drift == 'control':
      with pytest.raises(ValueError, match='Policy control'):
        run()
      assert not calls
      return
    report = run()
    assert level5.verify_result(report, level5.POLICY_PRECISION) is report
    assert len(json.dumps(report, separators=(',', ':'))) <= 4092
    assert report['numerical_equivalence_verified'] is False
    if drift:
      assert not calls and report['status'] == 'policy_precision_cpu_rejected'
    else:
      assert calls.count('build') == 1 and report['status'] == 'policy_precision_measured'
      assert report['rows']['edge']['hybrid_vs_wide'] == [8008, 5., 0., 0., 1., 1.]
      assert report['rows']['edge']['probe_vs_bridge'][0] == 8
      assert report['rows']['edge']['probe_vs_norm'][0] == 40
    for patch in (dict(policy_hashes=[]), dict(policy_cpu_ms=[]), dict(numerical_equivalence_verified=True)):
      with pytest.raises(ValueError):
        level5.verify_result(dict(report, **patch), level5.POLICY_PRECISION)
    with pytest.raises(ValueError):
      level5.verify_result(report, level5.VISION)
    return
  if vision:
    if drift == 'order':
      with pytest.raises(ValueError, match='sample order'):
        run()
      assert not calls
      return
    report = run()
    assert level5.verify_result(report, level5.VISION) is report
    assert len(json.dumps(report, separators=(',', ':'))) <= 4092
    assert report['numerical_equivalence_verified'] is False
    if drift:
      assert not calls and report['status'] == 'vision_cpu_rejected'
    else:
      assert calls.count('build') == 1 and report['status'] == 'vision_measured'
      assert report['rows']['edge']['probe_vs_norm'] == [8, 5., 0., 0., 0., 0.]
    for patch in (dict(engine_built=bool(drift)), dict(vision_hashes=[]), dict(head_over={}), dict(numerical_equivalence_verified=True)):
      with pytest.raises(ValueError):
        level5.verify_result(dict(report, **patch), level5.VISION)
    bad = copy.deepcopy(report)
    bad['over_by_slice_and_adjacent']['edge']['norm_vs_wide'][-1] = 99
    with pytest.raises(ValueError, match='FP16 counts'):
      level5.verify_result(bad, level5.VISION)
    del report['rows']['stress']['norm_vs_original']
    with pytest.raises(ValueError, match='control'):
      level5.verify_result(report, level5.VISION)
    return
  if drift == 'pack':
    with pytest.raises(ValueError, match='CPU assembly'):
      run()
    assert not calls
    return
  if drift == 'repeat':
    with pytest.raises(ValueError, match='Unstable native CPU repeat'):
      run()
    assert not calls
    return
  report = run()
  mode = level5.ALL_HEADS if full else level5.SPLIT if split else level5.FP32_LAYERS if fp32_only else level5.LAYERS
  prefix = 'all_' if full else 'split_' if split else 'fp32_' if fp32_only else ''
  if fp32_only:
    assert report['cpu_delta'] == [None] * (3 if split else 16)
    assert report['rows']['stress']['wide_vs_original'][:2] == [8, 5.]
  with pytest.raises(ValueError):
    level5.verify_result(report, level5.LAYERS if fp32_only else level5.FP32_LAYERS)
  assert len(json.dumps(report, separators=(',', ':'))) <= 4092
  assert level5.verify_result(report, mode)['numerical_equivalence_verified'] is False
  assert report['cpu_delta'][-3:] == [None] * 3
  if drift:
    assert not calls and report['status'] == prefix + 'layers_cpu_rejected'
  else:
    assert calls == [('open', False), ('close', False), 'build', ('open', True), ('close', True)]
    controls = {'native_repeat', 'wide_control', 'wide_vs_original'} if fp32_only else {'native_control', 'wide_control'}
    if split:
      controls.add('cpu_tail_vs_wide')
      assert report['rows']['edge']['gpu_tail_vs_original'] == [8, 0., 0., 0., 7., 0.]
      assert report['rows']['edge']['gpu_tail_vs_cpu_tail'] == [8, 5., 0., 0., 0., 0.]
      for changes in (dict(gpu_local=[]), dict(stages=[]), dict(graph_sha256='')):
        with pytest.raises(ValueError):
          level5.verify_result(dict(report, **changes), mode)
      bad = copy.deepcopy(report)
      bad['rows']['edge']['gpu_tail_vs_probe'][3] = .001
      with pytest.raises(ValueError, match='hidden state'):
        level5.verify_result(bad, mode)
    if full:
      assert report['head_over']['archive'] == report['head_over']['probe'] == [16] + [0] * 13
      for key in ('sync_ms', 'head_over', 'gpu_pack_max', 'cpu_pack_max'):
        with pytest.raises(ValueError):
          level5.verify_result(dict(report, **{key: None}), mode)
      for key, value in (('sync_ms', [2., 1., 3.]), ('head_over', [0]*14)):
        bad = copy.deepcopy(report)
        bad[key]['probe'] = value
        with pytest.raises(ValueError):
          level5.verify_result(bad, mode)
      bad = copy.deepcopy(report)
      bad['gpu_local'][-1][0] = 0
      with pytest.raises(ValueError, match='Invalid stage'):
        level5.verify_result(bad, mode)
    assert set(progress['layer_cpu_only']['controls']['edge']) == controls
    assert report['gpu_delta'] == [[1., 1.]] * (3 if split else 16)
    assert report['status'] == prefix + 'layers_measured'
  for changes in (dict(engine_built=drift), dict(archive_sha256=''), dict(cpu_delta=[]),
                  dict(numerical_equivalence_verified=True), dict(taps=list(reversed(level5.TAPS)))):
    with pytest.raises(ValueError):
      level5.verify_result(dict(report, **changes), mode)
  for val in (float('nan'), -1, True):
    bad = copy.deepcopy(report)
    if split:
      bad['cpu_local'][0][0] = val
    elif fp32_only:
      bad['cpu_affine_max']['vision/linear_7'] = val
    else:
      bad['cpu_delta'][0][0] = val
    with pytest.raises(ValueError):
      level5.verify_layers(bad, fp32_only=fp32_only, split=split, full=full)
  bad = copy.deepcopy(report)
  bad['cpu_delta'][-1] = [0., 0.]
  with pytest.raises(ValueError):
    level5.verify_layers(bad, fp32_only=fp32_only, split=split, full=full)
  bad = copy.deepcopy(report)
  for row in bad['rows'].values():
    row['wide_control' if fp32_only else 'native_control'] = [0] * 6 if drift else [1, 1., 0., 0., 0., 0.]
  with pytest.raises(ValueError, match='CPU gate'):
    level5.verify_layers(bad, fp32_only=fp32_only, split=split, full=full)


@pytest.mark.parametrize('failure', ['parse', 'build', None])
@pytest.mark.parametrize('layers,pooled', [(True, False), (False, False), (True, True), (True, 'cadence')])
def test_memory_builder_bounds_and_failures(monkeypatch, failure, layers, pooled):
  import hashlib
  monkeypatch.setattr(level5, 'L2_SHA', hashlib.sha256(b'fixture').hexdigest())
  monkeypatch.setattr(level5, 'LAYER_SHAS', (None, level5.L2_SHA))
  monkeypatch.setattr(level5, 'POOL_SHA', level5.L2_SHA)
  monkeypatch.setattr(level5, 'STAGE_SHA', level5.L2_SHA)
  flags, limits = ({'tf32'} if layers else set()), {}
  config = SimpleNamespace(set_flag=flags.add, clear_flag=flags.discard, get_flag=flags.__contains__, max_aux_streams=2,
                           set_memory_pool_limit=limits.__setitem__, get_memory_pool_limit=limits.get)
  network = object()
  def serialize(net, cfg):
    assert net is network and cfg is config and failure != 'parse'
    assert limits == {'tactic': 1024 << 20, 'workspace': 2510951219}
    assert cfg.max_aux_streams == 0 and builder.max_threads == 1 and cfg.builder_optimization_level == (3 if layers else 5)
    assert flags == (set() if layers else {'half', 'constrained'})
    return None if failure == 'build' else b'plan'
  builder = SimpleNamespace(max_threads=8, create_network=lambda _: network, create_builder_config=lambda: config,
                            build_serialized_network=serialize)
  def logger(severity):
    return object()
  logger.WARNING = 1
  parser = SimpleNamespace(parse=lambda data: data == b'fixture' and failure != 'parse')
  trt = SimpleNamespace(__version__='10.3.0', Logger=logger, init_libnvinfer_plugins=lambda *a: None, Builder=lambda _: builder,
                        OnnxParser=lambda *a: parser, BuilderFlag=SimpleNamespace(FP16='half', TF32='tf32'),
                        MemoryPoolType=SimpleNamespace(TACTIC_DRAM='tactic', WORKSPACE='workspace'))
  build = SimpleNamespace(network_flags=lambda: 0, configure_precision=lambda cfg, half: cfg.set_flag('half') if half else None)
  monkeypatch.setattr(level5, 'constrain_l2', lambda net, cfg, api: cfg.set_flag('constrained'))
  progress = {}
  if failure:
    with pytest.raises(ValueError, match=failure + ' failed'):
      level5.bench_plan(b'fixture', trt, build, progress, layers=layers, pooled=bool(pooled), cadence=pooled == 'cadence')
    assert not progress.get('engine_built')
  else:
    assert level5.bench_plan(b'fixture', trt, build, progress, layers=layers, pooled=bool(pooled), cadence=pooled == 'cadence') == b'plan'
    assert progress['engine_built']


def test_l2_counts_every_output_and_never_approves(spec):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  gpu = Simulated(spec, .25)
  feeds = {k: np.zeros_like(v) for k, v in gpu.inputs.items()}
  batch = [(feeds, np.zeros(2576, np.float16), input_digest(feeds))] * 8
  rows = level5.l2_measure(gpu, {'stress': batch, 'edge': batch})
  assert rows['stress']['over_limit'] == 8 and rows['edge']['direct'] == .25
  result = dict(status='l2_measured', cases=8, cpu_runtime={'cpu_sessions': 2}, engine_built=True,
                numerical_equivalence_verified=False, cpu_max={'edge': 0., 'stress': 0.},
                graph_sha256=level5.L2_SHA, plan_sha256='f' * 64, rows=rows)
  assert level5.verify_result(result, level5.L2) is result
  with pytest.raises(ValueError):
    level5.verify_result(result)
  with pytest.raises(ValueError):
    level5.verify_result(dict(result, numerical_equivalence_verified=True), level5.L2)
  rows['edge']['over_limit'] = 0
  with pytest.raises(ValueError, match='totals'):
    level5.verify_result(result, level5.L2)


def test_compare_all_plans_without_approval(matrix, monkeypatch):
  import numpy as np
  spec = SimpleNamespace(input_shapes={'action_t': (1, 2)})
  contract = {'inputs': [dict(name='action_t', dtype='FLOAT16', shape=[1, 2])]}
  called = []
  def measure(release, progress, name, identity):
    called.append(name)
    engine = Simulated(spec, 1820 if name == level5.TRIAL else 0)
    samples = level5.precision_samples(engine, Reference(), Reference(), contract)
    progress['cpu_runtime'] = {'cpu_sessions': 2}
    return dict(plan_sha256=identity[3], graph_sha256=identity[2], graph_captured=False), samples
  monkeypatch.setattr(level5, 'validate', measure)
  report = level5.compare_precision(matrix, {})
  assert called == list(level5.PROFILES)
  assert level5.verify_result(report, True)['numerical_equivalence_verified'] is False
  assert report['profiles'][level5.TRIAL]['above_absolute_limit'] == 8
  assert report['profiles'][level5.TRIAL]['worst']['index'] == 100
  assert report['profiles'][level5.NO_FLAG]['gpu_vs_level5'] == 1820
  assert report['profiles'][level5.FP32]['case_max_abs_error'] == [0.] * 8
  assert len(json.dumps(report, separators=(',', ':')).encode()) <= 4092
  with pytest.raises(ValueError):
    level5.verify_result(report)
  with pytest.raises(ValueError):
    level5.verify_result(dict(report, status='synthetic_passed'), True)
  samples = level5.precision_samples(Simulated(spec, 0), Reference(), Reference(), contract)
  changed = [(r[0], np.ones_like(r[1]), *r[2:]) for r in samples]
  with pytest.raises(ValueError, match='CPU reference changed'):
    level5.precision_report(changed, samples)
  with pytest.raises(ValueError, match='Inputs'):
    level5.precision_report(samples[::-1], samples)


def test_compare_copies_pinned_outputs_and_checks_every_input():
  import numpy as np
  engine = Simulated(SimpleNamespace(input_shapes={'action_t': (1, 2)}), 0)
  contract = {'inputs': [dict(name='action_t', dtype='FLOAT16', shape=[1, 2])]}
  pinned = Reference().run(None)
  def run():
    pinned['outputs'][0, 1576] += 1
    return pinned
  engine.run = engine.run_without_graph = run
  samples = level5.precision_samples(engine, Reference(), Reference(), contract)
  stats = level5.precision_report(samples, samples)
  assert stats['worst'] == dict(case=7, index=1576, original=0., candidate=0., gpu=23.)
  assert stats['plain_vs_run'] == stats['replay'] == 1
  assert stats['gpu_vs_original_by_slice']['plan'] == 23
  engine.load_inputs = lambda _: engine.inputs['action_t'].fill(0)
  with pytest.raises(ValueError, match='Pinned input mismatch'):
    level5.precision_samples(engine, Reference(), Reference(), contract)
  pinned['outputs'][0, 0] = np.nan
  with pytest.raises(ValueError, match='finite'):
    level5.precision_samples(engine, Reference(), Reference(), contract)


@pytest.mark.parametrize('delta', [0., .02])
def test_static_gate_and_real_policy_queues(delta, spec):
  contract = {'inputs': [{'name': k, 'shape': list(v), 'dtype': 'UINT8' if k in ('img', 'big_img') else 'FLOAT16'}
                         for k, v in spec.input_shapes.items()]}
  result = level5.screen(spec, Simulated(spec, delta), Reference(), Reference(), contract)
  if delta:
    assert result['status'] == 'accuracy_rejected' and 'recurrent' not in result
  else:
    assert result['status'] == 'synthetic_passed' and result['recurrent']['frames'] == 140
    with pytest.raises(ValueError, match='Missing CPU reference'):
      level5.verify_result(result)
    result['cpu_runtime'] = {'cpu_sessions': 2}
    assert level5.verify_result(result) == result
    result['recurrent']['max_abs_error']['outputs'] = .006
    with pytest.raises(ValueError):
      level5.verify_result(result)


@pytest.mark.parametrize('mode', ['runtime', 'n16', 'legacy', 'missing', 'broken', 'no_cpu', 'mixed', 'adapter_error'])
def test_cpu_reference_runtime_and_cleanup(monkeypatch, tmp_path, mode):
  from openpilot.tools.jetson import model_accuracy, nexo_n16_partition_cpu_parity as parity
  n16, legacy = tmp_path / 'nexo-n16-cpu-ort', tmp_path / 'nexo-ort-validation-deps'
  monkeypatch.setattr(parity, 'ORT_CACHE', n16)
  monkeypatch.setattr(parity, 'ORT_VALIDATION_CACHE', legacy)
  for folder in (n16, legacy):
    if mode != 'missing' and not (mode == 'legacy' and folder == n16):
      write(folder / 'onnxruntime/__init__.py', {})
  before = sys.path.copy()
  def load(name):
    assert name == 'onnxruntime'
    folder = next((p for p in (n16, legacy) if str(p) in sys.path), None)
    if folder is None and mode != 'runtime':
      raise ModuleNotFoundError(name=name)
    if mode == 'broken':
      raise ImportError('incompatible CPU library')
    providers = [] if mode == 'no_cpu' else ['CPUExecutionProvider']
    return SimpleNamespace(__file__=str((folder or tmp_path) / 'onnxruntime/__init__.py'),
                           __version__='1.23.2', get_available_providers=lambda: providers)
  monkeypatch.setattr(parity, 'importlib', SimpleNamespace(import_module=load))
  closed = []
  def reference(path):
    if path == 'adapter' and mode == 'adapter_error':
      raise RuntimeError('bad graph')
    providers = ['CPUExecutionProvider']
    if mode == 'mixed' and path == 'adapter':
      providers.insert(0, 'CUDAExecutionProvider')
    return SimpleNamespace(close=lambda: closed.append(path), session=SimpleNamespace(get_providers=lambda: providers))
  monkeypatch.setattr(model_accuracy, 'CPUReference', reference)
  progress = {}
  with ExitStack() as stack:
    if mode in ('runtime', 'n16', 'legacy'):
      level5.cpu_references(stack, 'original', 'adapter', progress)
      assert progress['cpu_runtime']['source'] == {'runtime': 'runtime', 'n16': n16.name, 'legacy': legacy.name}[mode]
      assert progress['cpu_runtime']['cpu_sessions'] == 2
    else:
      with pytest.raises((ValueError, RuntimeError)):
        level5.cpu_references(stack, 'original', 'adapter', progress)
      assert progress['phase'] == ('cpu_adapter' if mode in ('mixed', 'adapter_error') else 'cpu_runtime')
    assert sys.path == before
  if mode in ('missing', 'broken', 'no_cpu'):
    assert not closed and progress['cpu_runtime']['cpu_sessions'] == 0
  else:
    assert closed == (['original'] if mode == 'adapter_error' else ['adapter', 'original'])


def test_cli_requires_both_confirmations(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research'])
  monkeypatch.setattr(level5, 'client', lambda: pytest.fail('unconfirmed validation'))
  with pytest.raises(SystemExit):
    level5.main()


@pytest.mark.parametrize('ready', [False, True])
def test_line_memory_cli(monkeypatch, capsys, ready):
  def client(mode):
    assert mode == level5.LINES_NOW
    return dict(status='lines_measured' if ready else 'aborted', engine_built=ready, numerical_equivalence_verified=False)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-vision-lines-if-ready'])
  assert level5.main() == int(not ready)
  result = json.loads(capsys.readouterr().out)
  assert result['trial'] == level5.LINES_NOW and result['engine_built'] is ready
  assert not any(result[k] for k in ('driving_approved', 'production_cache_published', 'live_camera', 'usb_inference_measured'))


def test_offroad_block_before_ssh(monkeypatch):
  monkeypatch.setattr(probe, 'guard', lambda: (_ for _ in ()).throw(RuntimeError('onroad')))
  monkeypatch.setattr(probe, 'ssh_command', lambda _: pytest.fail('unexpected command'))
  with pytest.raises(RuntimeError, match='onroad'):
    level5.client()


@pytest.mark.parametrize('compare', [False, True, level5.TRACE, level5.HYBRID, level5.L2, level5.HEADS,
                                      level5.LINES_NOW, level5.RESIDENT, level5.MAPPED, level5.NATIVE_USB, *level5.CPU_MODES, *level5.LAYER_MODES])
def test_remote_script_isolated_and_aborts_on_non_jetson(monkeypatch, compare):
  if Path('/etc/nv_tegra_release').exists():
    pytest.skip('non-Jetson only')
  if compare in (level5.USB, level5.NATIVE_USB):
    pytest.importorskip('zstandard')
    import socket
    from openpilot.tools.nexo_usb import inference
    monkeypatch.setattr(inference, 'photo_planes', lambda _: None)
    monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 1)
  child = probe.child
  def local(command):
    assert len(command[-1].encode()) < 131072
    args = shlex.split(command[-1])
    assert args[1:4] == ['-I', '-B', '-c']
    assert 'def client(' not in args[-1] and args[-1].endswith(f'host_main({compare!r})\n')
    return child([sys.executable, *args[1:]])
  monkeypatch.setattr(probe, 'guard', lambda: None)
  monkeypatch.setattr(probe, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(probe, 'ssh_command', lambda _: ['fake-ssh'])
  monkeypatch.setattr(probe, 'child', local)
  read = probe.read_peer
  def bounded(peer, *, timeout):
    assert timeout == (650 if compare in (level5.ALL_HEADS, level5.VISION, level5.POLICY_PRECISION, level5.LINES,
                                         level5.POOL, level5.CADENCE, *level5.CPU_MODES) else 530)
    return read(peer, timeout=timeout)
  monkeypatch.setattr(probe, 'read_peer', bounded)
  assert level5.client(compare)['error'] == 'Jetson required'


def bench_identity(root):
  key = root / 'cache/nexo-ai-ssh/id_ed25519'
  key.parent.mkdir(parents=True)
  key.touch(mode=0o600)
  return key


@pytest.mark.parametrize('kind', ['missing', 'linked', 'insecure', 'auth_denied', 'ok'])
def test_reverse_preflight_uses_only_bench_identity(tmp_path, monkeypatch, kind):
  monkeypatch.setattr(level5, 'ROOT', tmp_path)
  key = bench_identity(tmp_path)
  if kind == 'missing':
    key.unlink()
  elif kind == 'linked':
    key.rename(tmp_path / 'other')
    key.symlink_to(tmp_path / 'other')
  elif kind == 'insecure':
    key.chmod(0o644)
  connections = []
  def run(args, **kwargs):
    assert 'StrictHostKeyChecking=yes' in args and 'IdentitiesOnly=yes' in args
    assert args[args.index('-i') + 1] == str(key) and 'comma@192.168.100.127' in args
    if '-G' in args:
      return SimpleNamespace(returncode=0, stdout='hostname 192.168.100.127\nuser comma\nport 2222')
    connections.append(args)
    if kind == 'auth_denied':
      return SimpleNamespace(returncode=255, stderr='Permission denied (publickey).')
    return SimpleNamespace(returncode=0, stdout=json.dumps(dict(IsOffroad='1', IsOnroad='0', JetlinkEnabled=False)))
  monkeypatch.setattr(ssh_preflight, 'ncm_check', lambda _: {'ok': True})
  monkeypatch.setattr(ssh_preflight.subprocess, 'run', run)
  if kind == 'ok':
    assert level5.reverse_offroad() == 2222
    assert level5.reverse_offroad(2222) == 2222
    assert connections[1][connections[1].index('-p') + 1] == '2222'
  else:
    reason = {'auth_denied': 'SSH_AUTH_DENIED', 'insecure': 'SSH_KEY_UNREADABLE'}.get(kind, 'missing or linked')
    with pytest.raises(ValueError, match=reason):
      level5.reverse_offroad()
    assert len(connections) == int(kind == 'auth_denied')
  assert not (tmp_path / 'cache/nexo-comma-ssh-preflight.json').exists()


@pytest.mark.parametrize('mode', ['recovered', 'timeout', 'invalid', 'runtime_floor', 'config', 'disk', 'disconnect', 'busy', 'denied'])
def test_all_heads_memory_wait(monkeypatch, tmp_path, mode):
  import fcntl
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  target, low = supervisor.START_MIN, 6795321344
  assert target == 6979321856
  monkeypatch.setattr(supervisor, 'available', lambda: low)
  # Real admission logic and real file locks. Only the 120-second clock and memory samples are synthetic.
  now, samples = [0.], []
  wait = supervisor.wait_for_headroom
  def bounded(*args, **kwargs):
    def advance(seconds):
      now[0] += seconds
    return wait(*args, **kwargs, clock=lambda: now[0], sleep=advance)
  monkeypatch.setattr(supervisor, 'wait_for_headroom', bounded)
  monkeypatch.setattr(level5, 'reverse_offroad', lambda port: None if mode == 'denied' else port)
  sequence = [target, target, low, target, target, target]
  path = tmp_path / 'lock'
  path.touch()
  with path.open('rb') as lock, path.open('rb') as other:
    level5.take_research_lock(lock)
    from openpilot.tools.jetson import nexo_n16_diagnostics
    def snapshot(*, fields):
      assert fields == level5.MEMORY_FIELDS
      if not samples:
        level5.take_research_lock(other)
        if mode != 'busy':
          fcntl.flock(other, fcntl.LOCK_UN)
      samples.append(1)
      current = low if mode == 'timeout' else sequence[len(samples)-1]
      if mode == 'invalid':
        current = True
      if mode == 'runtime_floor':
        current = supervisor.RUNTIME_FLOOR - 1
      return {'MemAvailable_bytes': current, 'MemTotal_bytes': 8 << 30, 'SwapFree_bytes': 16 << 30}
    monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', snapshot)
    evidence = {}
    def run():
      level5.wait_for_all_heads(supervisor, lock, 2222,
                                lambda: not samples or mode not in ('config', 'disconnect'),
                                lambda: not samples or mode != 'disk', evidence)
    if mode == 'recovered':
      run()
      assert evidence['samples'] == 6 and evidence['longest_stable_samples'] == 3
      assert evidence['shortfall_bytes'] == 0 and evidence['initial_shortfall_bytes'] == 184000512
      with pytest.raises(RuntimeError, match='Other research active'):
        level5.take_research_lock(other)
    else:
      error = {'timeout': 'blocked_memory_start_reserve', 'invalid': 'blocked_memory_sample_invalid',
               'runtime_floor': 'blocked_memory_runtime_floor', 'config': 'blocked_installation_changed',
               'disconnect': 'blocked_installation_changed', 'disk': 'blocked_disk_reserve',
               'busy': 'Other research active', 'denied': 'Offroad guard denied'}
      with pytest.raises(RuntimeError, match=error[mode]):
        run()
      if mode == 'timeout':
        assert evidence['first_sample'] == evidence['last_sample']
        assert evidence['elapsed_s'] == 120 and evidence['shortfall_bytes'] == 184000512
        assert evidence['maximum_available_bytes'] == low and evidence['last_sample']['SwapFree_bytes'] == 16 << 30
      elif mode == 'busy':
        with pytest.raises(RuntimeError, match='Other research active'):
          level5.take_research_lock(lock)
      else:
        assert len(samples) <= 1


def test_line_memory_snapshot_is_read_only_and_can_lack_driver_counters(monkeypatch):
  from openpilot.tools.jetson import nexo_n16_diagnostics, nexo_n16_driver_trace as driver
  def host(*, fields):
    assert 'NvMapMemUsed' in fields and 'MemAvailable' in fields
    return {'MemAvailable_bytes': 6196961280, 'NvMapMemUsed_bytes': 862355456, 'unexpected': 'private'}
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', host)
  monkeypatch.setattr(driver, 'observe_nvmap', lambda row: row.update(nvmap_clients='permission_denied'))
  monkeypatch.setattr(driver, 'dma_inventory', lambda: dict(status='observed', nvmap_exports=2, nvmap_export_bytes=1000))
  data = level5.line_memory_snapshot()
  assert data['host']['MemAvailable_bytes'] == 6196961280 and data['host']['NvMapMemFree_bytes'] is None
  assert data['nvmap_clients'] == 'permission_denied' and data['dma']['nvmap_exports'] == 2
  assert 'private' not in json.dumps(data) and data['root_cause_confirmed'] is False
  monkeypatch.delattr(driver, 'observe_nvmap')
  assert level5.line_memory_snapshot()['driver_observation'] == 'unavailable'


@pytest.mark.parametrize('mode', ['native_usb', 'native_low', 'resident', 'mapped', 'pooled', 'cadence', 'usb', 'denied', 'ok', 'live_denied', 'final_denied',
                                  'low_ram', 'disconnect', 'runtime_floor', 'changed_config',
                                  'ram_recovers', 'ram_dips', 'ram_unsafe', 'ram_disconnect', 'ram_ready', 'ram_cpu', 'ram_bias',
                                  'ram_line_now', 'ram_line_blocked', 'ram_line_floor', 'ram_line_drop'])
def test_guarded_supervisor(tmp_path, mode):
  # The Jetson SSH helper runs in a fresh Python interpreter before NumPy or CUDA imports.
  subprocess.run([sys.executable, '-B', '-m', 'openpilot.tools.jetson.tests.test_nexo_level5', str(tmp_path), mode],
                 check=True, timeout=30, cwd=Path(__file__).resolve().parents[4])


def exercise_supervisor(tmp_path, monkeypatch, mode):
  from openpilot.tools.jetson import carrot_external_stage, nexo_n16_candidate_supervisor as supervisor, nexo_n16_trt_trial
  from openpilot.tools.jetson import nexo_n16_upstream_audit as audit
  monkeypatch.setattr(level5, 'ROOT', tmp_path)
  release = tmp_path / 'current'
  release.mkdir()
  config = tmp_path / 'config'
  config.write_bytes(b'test')
  monkeypatch.setattr(carrot_external_stage, 'protected_data', lambda _: None)
  monkeypatch.setattr(nexo_n16_trt_trial, 'verify_whole_vendor', lambda _: None)
  monkeypatch.setattr(audit, 'read_bounded', lambda path: path.name)
  monkeypatch.setattr(audit, 'blob_id', lambda name: {'queues.py': '87095fc02fe557628f18493ac02100295a05e9c2',
                                                     'spec.py': '97e6f48449b34fb8527df20ca5cb4b72f4520221'}[name])
  key = bench_identity(tmp_path)
  ports = []
  def reverse(target, identity_file, *, live_port):
    assert target == 'comma@192.168.100.127' and identity_file == str(key)
    ports.append(live_port)
    if live_port is not None and mode in ('live_denied', 'final_denied'):
      return dict(ok=False, code='SSH_AUTH_DENIED')
    return dict(ok=True, offroad_allowed=mode != 'denied', client={'port': 2222})
  monkeypatch.setattr(ssh_preflight, 'probe', reverse)
  monkeypatch.setattr(supervisor, 'GUARD_INTERVAL_S', .01 if mode == 'live_denied' else 60)
  monkeypatch.setattr(supervisor, 'POLL_S', .01)
  monkeypatch.setattr(level5.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10 << 30))
  calls = []
  def sample():
    calls.append(1)
    if mode == 'changed_config' and len(calls) == 3:
      config.write_bytes(b'changed')
    if mode == 'native_low':
      return level5.RESIDENT_MIN-1
    if mode == 'native_usb':
      return 6210568192
    if mode in ('resident', 'mapped'):
      return 6198005760
    if mode == 'ram_line_blocked' or (mode == 'ram_line_drop' and len(calls) >= 2):
      return 6196961280
    if mode == 'ram_line_floor':
      return supervisor.RUNTIME_FLOOR - 1
    if mode in ('ram_recovers', 'ram_dips', 'ram_disconnect') and (len(calls) == 1 or mode == 'ram_dips'):
      return 6795321344
    return 0 if mode in ('low_ram', 'ram_unsafe') or (len(calls) >= 3 and mode == 'runtime_floor') else supervisor.START_MIN
  monkeypatch.setattr(supervisor, 'available', sample)
  monkeypatch.setattr(level5.select, 'select', lambda *a: ([0] if mode == 'disconnect' else [], [], []))
  from openpilot.tools.jetson import nexo_n16_diagnostics
  def forecast(*, fields):
    if mode == 'ram_disconnect':
      monkeypatch.setattr(level5.select, 'select', lambda *a: ([0], [], []))
    return {'MemTotal_bytes': 8 << 30, 'MemAvailable_bytes': supervisor.START_MIN}
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', forecast)
  monkeypatch.setattr(level5, 'artifacts', lambda *args: ())
  trial = {'ram_cpu': level5.CPU_TRACE, 'ram_bias': level5.GROUP_BIAS}.get(mode, level5.ALL_HEADS)
  if mode.startswith('ram_line_'):
    trial = level5.LINES_NOW
    monkeypatch.setattr(supervisor, 'wait_for_headroom', lambda *a, **kw: pytest.fail('Unexpected memory wait'))
    monkeypatch.setattr(level5, 'line_memory_snapshot', lambda: dict(nvmap_total_bytes=1 << 30, host={'Cached_bytes': 1005051904}))
  def simulated(*args, **kwargs):
    if mode.startswith('ram_'):
      assert kwargs['trace'] == (level5.LINES if trial == level5.LINES_NOW else trial)
      (tmp_path / 'started').touch()
    if mode == 'live_denied':
      level5.time.sleep(2)
    return {'status': 'simulated'}
  monkeypatch.setattr(level5, 'validate', simulated)
  lockfile = tmp_path / 'lock'
  lockfile.touch()
  with lockfile.open('rb') as lock:
    if mode in ('native_usb', 'native_low'):
      scope = {}
      exec(level5.native_usb_source(), scope)
      def cpu(*args):
        assert scope['USB_READY'] >= 0
        return dict(status='cpu_executed')
      scope.update(ROOT=tmp_path, native_usb_trial=cpu,
                   resident_memory=lambda: dict(available_bytes=sample(), page_pool_bytes=998748160))
      level5.take_research_lock(lock)
      result = scope['watch'](release, config, b'test', lock, level5.NATIVE_USB)
      if mode == 'native_low':
        assert result['status'] == 'aborted' and result['phase'] == 'resident_entry' and ports == [None]
      else:
        assert result['status'] == 'cpu_executed' and ports == [None, 2222, 2222]
        assert result['resident_memory']['runtime_floor_bytes'] == 6210568192-level5.RESIDENT_BUDGET
    elif mode in ('resident', 'mapped'):
      # Exercise the actual allowlisted SSH payload in a fresh process without CUDA.
      scope = {}
      exec(level5.resident_source(True, mapped=mode == 'mapped'), scope)
      assert scope['READ_POOL_WITH_SUDO'] is True
      scope.update(ROOT=tmp_path, resident_trial=simulated, resident_memory=lambda: {'available_bytes': 6198005760})
      level5.take_research_lock(lock)
      result = scope['watch'](release, config, b'test', lock, level5.MAPPED if mode == 'mapped' else level5.RESIDENT)
      assert result['status'] == 'simulated' and ports == [None, 2222, 2222]
      assert result['resident_memory']['initial_available_bytes'] == 6198005760
      assert result['resident_memory']['after_worker']['available_bytes'] == 6198005760
    elif mode in ('pooled', 'cadence', 'usb'):
      scope = {}
      selected = {'cadence': level5.CADENCE, 'usb': level5.USB, 'pooled': level5.POOL}[mode]
      exec(level5.pool_source(cadence=mode == 'cadence', usb=mode == 'usb'), scope)
      def check_mode(*args, trace):
        assert trace == selected and args[2] == level5.FP32
        return {'status': 'simulated'}
      scope.update(ROOT=tmp_path, artifacts=lambda *a: (), validate=check_mode)
      level5.take_research_lock(lock)
      result = scope['watch'](release, config, b'test', lock, selected)
      assert result['status'] == 'simulated' and ports == [None, 2222]
      assert result['memory_admission']['start_reserve_bytes'] == supervisor.START_MIN
      assert 'resident_memory' not in result
    elif mode.startswith('ram_'):
      level5.take_research_lock(lock)
      if mode == 'ram_line_drop':
        with pytest.raises(RuntimeError, match='existing 6.5 GiB reserve'):
          level5.watch(release, config, b'test', lock, trial)
        assert not (tmp_path / 'started').exists()
        return
      result = level5.watch(release, config, b'test', lock, trial)
      admission = result['memory_admission']
      if mode == 'ram_line_now':
        assert admission['worker_start_bytes'] == supervisor.START_MIN
        assert admission['after_worker'] == admission['before']
      if mode == 'ram_line_blocked':
        assert admission['shortfall_bytes'] == 782360576 and admission['wait_budget_s'] == 0
        assert admission['samples'] == 1 and admission['before']['nvmap_total_bytes'] == 1 << 30
        assert result['error'] == 'blocked_memory_start_reserve' and len(calls) == 1
      if mode == 'ram_line_floor':
        assert admission['status'] == 'blocked_memory_runtime_floor'
      if mode in ('ram_recovers', 'ram_ready', 'ram_cpu', 'ram_bias', 'ram_line_now'):
        assert result['status'] == 'simulated' and (tmp_path / 'started').exists()
        assert admission['status'] == ('ready' if mode != 'ram_recovers' else 'entry_headroom_observed')
        assert ports == ([None, 2222] if mode != 'ram_recovers' else [None, 2222, 2222, 2222])
      else:
        assert result['phase'] == 'memory_admission' and result['status'] == 'aborted'
        assert result['engine_built'] is False and not (tmp_path / 'started').exists()
        if mode == 'ram_dips':
          assert admission['shortfall_bytes'] == 184000512 and 'reserve lost' in result['error']
    elif mode == 'ok':
      assert level5.watch(release, config, b'test', lock)['status'] == 'simulated'
      assert ports == [None, 2222]
    elif mode in ('live_denied', 'final_denied'):
      with pytest.raises(ValueError, match='SSH_AUTH_DENIED'):
        level5.watch(release, config, b'test', lock)
      assert ports == [None, 2222]
    else:
      with pytest.raises((ValueError, RuntimeError)):
        level5.watch(release, config, b'test', lock)



@pytest.mark.parametrize('fault', ['ok', 'buffer', 'output', 'input'])
def test_resident_replays_single_set_of_bindings(spec, monkeypatch, fault):
  from openpilot.tools.jetson import onnx_contract
  contract = onnx_contract.inspect_model(Path(__file__).resolve().parents[4] / prepare_engine.MODEL, level5.MODEL)
  engine = Simulated(spec, 0)
  engine.bindings = {'img': SimpleNamespace(host_ptr=1, device_ptr=2)}
  start = 6198005760
  calls = []
  def run():
    calls.append(1)
    if len(calls) == 9:
      if fault == 'buffer':
        engine.bindings['img'].device_ptr = 3
      if fault == 'output':
        engine.delta = 1
    return engine.run()
  engine.run_without_graph = run
  monkeypatch.setattr(level5, 'resident_memory', lambda: dict(available_bytes=start))
  if fault == 'input':
    monkeypatch.setattr(level5, 'INPUTS_SHA', '0' * 64)
  if fault != 'ok':
    with pytest.raises(ValueError, match='Buffers or inputs|GPU output|Unexpected synthetic inputs'):
      level5.resident_samples(engine, contract)
    return
  result = level5.resident_samples(engine, contract)
  assert len(calls) == 16 and result['replay_identical'] and result['buffers_reused']
  result.update(plan_sha256=level5.LEVEL5_SHA, adapter_sha256=level5.RESIDENT_GRAPH,
                minimum_available_bytes=start, resident_memory=dict(initial_available_bytes=start,
                runtime_floor_bytes=start - level5.RESIDENT_BUDGET, before_worker=level5.resident_memory(), after_worker=level5.resident_memory()))
  assert level5.verify_result(result, level5.RESIDENT) is result
  for key, value in (('engine_built', True), ('numerical_equivalence_verified', True), ('passes', 1),
                     ('plan_sha256', level5.FP32_SHA), ('status', 'synthetic_passed'), ('minimum_available_bytes', 0)):
    with pytest.raises(ValueError):
      level5.verify_result(dict(result, **{key: value}), level5.RESIDENT)


def test_resident_explicit_opt_in(monkeypatch, capsys):
  monkeypatch.setattr(sys, 'argv', ['bench', '--parked-no-research', '--disconnected-bench', '--read-nvmap-with-sudo'])
  with pytest.raises(SystemExit):
    level5.main()
  def client(mode, *, read_pool):
    assert mode == level5.RESIDENT and read_pool is True
    return {'status': 'resident_measured'}
  monkeypatch.setattr(level5, 'client', client)
  sys.argv.append('--test-resident-nvmap')
  assert level5.main() == 0
  result = json.loads(capsys.readouterr().out)
  assert result['trial'] == level5.RESIDENT
  for key in ('engine_built', 'driving_approved', 'production_cache_published', 'live_camera',
              'usb_inference_measured', 'numerical_equivalence_verified'):
    assert result[key] is False


def test_resident_pinned_archive_only(saved, tmp_path, monkeypatch):
  monkeypatch.setattr(level5, 'ROOT', tmp_path)
  with pytest.raises(ValueError, match='Unexpected resident artifacts'):
    level5.resident_trial(tmp_path, {})
  remote = level5.resident_source()
  for excluded in ('def bench_plan', 'def validate(', 'def worker(', 'def cpu_references', 'def client(', 'build_serialized_network'):
    assert excluded not in remote


@pytest.mark.parametrize('reply', [None, b'243835\n', b'-9', b'1 2', b'9999999999999999999', 'denied'])
def test_resident_bounded_observation(monkeypatch, reply):
  from openpilot.tools.jetson import nexo_n16_driver_trace as driver, nexo_n16_candidate_supervisor as supervisor
  monkeypatch.setattr(supervisor, 'available', lambda: 6198005760)
  monkeypatch.setattr(driver, 'observe_nvmap', lambda row: row.update(nvmap_clients='permission_denied'))
  monkeypatch.setattr(level5, 'READ_POOL_WITH_SUDO', reply is not None)
  def read(cmd, **kwargs):
    assert reply is not None and kwargs['stdin'] == subprocess.DEVNULL and kwargs['timeout'] == 1
    assert cmd == ['/usr/bin/sudo', '-n', '/usr/bin/cat', '/sys/kernel/debug/nvmap/pagepool/page_pool_available_pages']
    if reply == 'denied':
      raise subprocess.CalledProcessError(1, cmd)
    return SimpleNamespace(stdout=reply)
  monkeypatch.setattr(subprocess, 'run', read)
  row = level5.resident_memory()
  assert row['available_bytes'] == 6198005760
  assert row['page_pool_bytes'] == (243835 * os.sysconf('SC_PAGE_SIZE') if reply == b'243835\n' else None)


@pytest.mark.parametrize('fault', ['ok', 'low', 'drop', 'guard', 'disk', 'timeout', 'exit'])
def test_resident_limits(monkeypatch, fault):
  start = 6198005760
  events = []
  def available():
    if not events:
      return level5.RESIDENT_MIN - 1 if fault == 'low' else start
    return start - level5.RESIDENT_BUDGET - int(fault == 'drop')
  supervisor = SimpleNamespace(available=available, RUNTIME_FLOOR=2 << 30, stop_child=lambda c: events.append('stop'))
  child = SimpleNamespace(start=lambda: events.append('start'), is_alive=lambda: False, join=lambda: events.append('join'),
                          exitcode=int(fault == 'exit'))
  monkeypatch.setattr(level5.time, 'monotonic', lambda: 61 if events and fault == 'timeout' else 0)
  def monitor():
    return level5.monitor_resident(supervisor, child, lambda: not events or fault != 'guard', lambda: not events or fault != 'disk')
  if fault == 'ok':
    assert monitor()['minimum_available_bytes'] == start - level5.RESIDENT_BUDGET
    assert events == ['start', 'join', 'stop']
  else:
    with pytest.raises(ValueError):
      monitor()
    assert events == [] if fault == 'low' else events[0] == 'start' and events[-1] == 'stop'


@pytest.mark.parametrize('fault', ['ok', 'device', 'layout', 'address', 'binding', 'execute', 'cleanup', 'pooled', 'cadence'])
def test_mapped_plan_one_synchronized_allocation(spec, tmp_path, monkeypatch, fault):
  from collections import namedtuple
  import numpy as np
  from openpilot.tools.jetson import onnx_contract, model_accuracy
  contract = onnx_contract.inspect_model(Path(__file__).resolve().parents[4] / prepare_engine.MODEL, level5.MODEL)
  feeds = model_accuracy.feeds_for_case(contract, 0)
  for entry in contract['inputs']:
    entry['dtype'] = 'FLOAT16'
  plan = tmp_path / 'test.plan'
  plan.write_bytes(b'mapped test fixture')
  monkeypatch.setattr(level5, 'LEVEL5_SHA', prepare_engine.digest(plan))
  ns = SimpleNamespace
  events, addresses = [], {}
  cadence = fault == 'cadence'
  pooled = cadence or fault == 'pooled'
  output = level5.POOL_TENSOR if pooled else 'outputs'
  if pooled:
    contract['inputs'] = [v for v in contract['inputs'] if v['name'] in level5.IMAGES]
    features = level5.STAGE_SHAPES if cadence else {output: (1, 1024)}
    contract['outputs'] = [dict(name=k, shape=v, dtype='FLOAT') for k, v in features.items()]
    feeds = {k: feeds[k] for k in level5.IMAGES}
  shapes = {v['name']: tuple(v['shape']) for v in contract['inputs'] + contract['outputs']}
  def bind(name, address):
    addresses[name] = address
    return fault != 'binding'
  def execute(stream):
    assert stream == 91
    events.append('execute')
    return fault != 'execute'
  ctx = ns(set_tensor_address=bind, execute_async_v3=execute)
  plan_obj = ns(num_io_tensors=len(shapes), get_tensor_name=list(shapes).__getitem__, get_tensor_shape=shapes.__getitem__,
                get_tensor_location=lambda n: 1, get_tensor_format=lambda n: 1, get_tensor_vectorized_dim=lambda n: 0 if fault == 'layout' else -1,
                get_tensor_dtype=lambda n: 2 if pooled and n in features else 1,
                get_tensor_mode=lambda n: int(n in level5.IMAGES if pooled else n != output), create_execution_context=lambda: ctx)
  def logger(severity):
    return severity
  logger.WARNING = 1
  trt = ns(TensorLocation=ns(DEVICE=1), TensorFormat=ns(LINEAR=1), TensorIOMode=ns(INPUT=1), Logger=logger,
           Runtime=lambda log: ns(deserialize_cuda_engine=lambda b: plan_obj))
  def alloc(n, flag):
    assert n == (2363392 if cadence else 1576960 if pooled else 1603840) and flag == 2
    events.append('alloc')
    return 4096
  def free(ptr):
    assert ptr == 4096
    events.append('free')
    if fault == 'cleanup':
      raise RuntimeError('cleanup')
  rt = ns(cudaGetDevice=lambda: 0, cudaGetDeviceProperties=lambda device: ns(integrated=True, canMapHostMemory=fault != 'device', unifiedAddressing=True),
          cudaHostAlloc=alloc, cudaHostGetDevicePointer=lambda ptr, flags: 3 if fault == 'address' else 8192)
  cuda = ns(_rt=rt, check=lambda x: x, host_free=free, stream_create=lambda: 91, stream_destroy=lambda s: events.append('destroy'),
            stream_sync=lambda s: events.append('sync'))
  vendor = ns(trt=trt, cudart=cuda, TRT_TO_NP={1: np.float16, 2: np.float32}, _np_from_ptr=lambda ptr, shape, dtype: np.empty(shape, dtype),
              Binding=namedtuple('Binding', 'name shape dtype nbytes device_ptr host_ptr host is_input'))
  def trial():
    with level5.mapped_plan(vendor, plan, contract, pool_digest=prepare_engine.digest(plan) if pooled else None, cadence=cadence) as gpu:
      assert set(addresses) == set(shapes)
      ranges = sorted((v.device_ptr, v.device_ptr + v.nbytes) for v in gpu.bindings.values())
      assert all(a % 256 == 0 and 8192 <= a < b <= 8192 + gpu.mapped_bytes for a, b in ranges)
      assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:], strict=False))
      if pooled:
        gpu.load_inputs(feeds)
        onnx_contract.validate_outputs(gpu.run_without_graph(), features)
      else:
        assert not level5.plain_sample(gpu, feeds).any()
      assert events == ['alloc', 'execute', 'sync']
  if fault in ('ok', 'pooled', 'cadence'):
    trial()
  else:
    with pytest.raises((ValueError, RuntimeError)):
      trial()
  if fault in ('device', 'layout'):
    assert events == []
  else:
    assert events.count('alloc') == events.count('free') == 1 and events[-1] == 'free'
    if fault != 'address':
      assert events[-2] == 'destroy'
    if 'execute' in events:
      assert events[-3] == 'sync'


def test_measured_line_gate_and_gpu_hash(monkeypatch):
  import hashlib
  import numpy as np
  samples = [np.zeros(2576, np.float16) for _ in range(8)]
  for x in samples:
    x[[117, 653, 1576]] = 0.5
  target = np.zeros(2576, np.float16)
  refs = [(target, target, tuple(target[s] for s in level5.FOUR_RANGES.values()))] * 8
  lines = dict(rows={'stress': {}, 'edge': {}, 'patterns': {}}, head_over={'stress': {}, 'edge': {}, 'patterns': {}},
               fixed_sha256=level5.FOUR_SHA, cpu_head_ms=[1., 2., 3.], unique_images=16)
  for key in lines['rows']:
    for _ in range(8):
      level5.four_measure(lines, key, 'bridge', target, target, target)
      level5.four_measure(lines, key, 'fixed', target, target, target)
  with pytest.raises(ValueError, match='Mapped output differs'):
    level5.measure_mapped_lines(lines, samples, refs)
  digest = hashlib.sha256(b''.join(x.tobytes() for x in samples)).hexdigest()
  monkeypatch.setattr(level5, 'COLD_OUTPUT', digest)
  level5.measure_mapped_lines(lines, samples, refs)
  assert lines['rows']['stress']['gpu_vs_wide'][0] == 24
  assert lines['rows']['stress']['gpu_fixed_vs_wide'][0] == 8
  mem = dict(available_bytes=6000000000)
  report = dict(status='resident_lines_measured', cases=8, passes=2, lines=lines, inputs_sha256=level5.INPUTS_SHA,
                outputs_sha256=digest, mapped_bytes=1603840, gpu_ms_p50_p95_max=[4, 5, 6], buffers_reused=True,
                replay_identical=True, engine_built=False, numerical_equivalence_verified=False, loaded_pass1_pass2=[mem]*3,
                plan_sha256=level5.LEVEL5_SHA, adapter_sha256=level5.RESIDENT_GRAPH, after_gpu=mem, minimum_available_bytes=6000000000,
                resident_memory=dict(initial_available_bytes=6203572224, runtime_floor_bytes=4592959488, before_worker=mem, after_worker=mem))
  assert level5.verify_result(report, level5.MAPPED) is report
  for k, v in [('outputs_sha256', '1'*64), ('mapped_bytes', 0), ('numerical_equivalence_verified', True), ('status', 'resident_measured')]:
    with pytest.raises(ValueError):
      level5.verify_result(dict(report, **{k: v}), level5.MAPPED)
  lines['rows']['stress']['gpu_fixed_vs_wide'][4] = 0.
  with pytest.raises(ValueError):
    level5.verify_result(report, level5.MAPPED)


def test_four_head_protection_and_patterns(spec):
  import hashlib
  import numpy as np
  from openpilot.tools.jetson import model_accuracy, onnx_contract
  contract = onnx_contract.inspect_model(Path(__file__).resolve().parents[4] / prepare_engine.MODEL, level5.MODEL)
  digest = hashlib.sha256()
  for i in range(8):
    edge = level5.pulse_controls(spec, model_accuracy.feeds_for_case(contract, i), i)[2]
    feeds = level5.pattern_pair(edge, i)
    digest.update(model_accuracy.input_digest(feeds).encode())
    assert all(v is edge[k] for k, v in feeds.items() if k not in ('img', 'big_img'))
  assert digest.hexdigest() == level5.PATTERN_SHA
  raw = np.zeros(2576, np.float16)
  raw[[55, 117, 653, 917, 1064, 1576, 2566]] = 1
  original = raw.copy()
  parts = [np.zeros(s.stop-s.start, np.float16) for s in level5.FOUR_RANGES.values()]
  report = dict(rows={'a': {}}, head_over={'a': {}})
  level5.four_measure(report, 'a', 'fixed', raw, np.zeros_like(raw), original, parts)
  assert report['rows']['a']['fixed_vs_wide'] == [3, 0, 0, 1, 1, 1]
  assert report['rows']['a']['fixed_vs_original'] == [4, 1, 1, 0, 0, 0]
  assert raw.tobytes() == original.tobytes()
  parts[3][0] = np.nan
  with pytest.raises(ValueError, match='Invalid vision part'):
    level5.four_measure(report, 'a', 'fixed', raw, raw, raw, parts)


def test_busy_engine_lock_preserves_other_research(tmp_path, monkeypatch):
  import fcntl
  real = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda p: str(p) == '/etc/nv_tegra_release' or real(p))
  monkeypatch.setattr(level5, 'ROOT', tmp_path)
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  (tmp_path / 'current').mkdir()
  write(tmp_path / 'updates/nexo-ncm.json', {'display_only': True, 'transport': 'ncm-tcp', 'model_sha256': level5.MODEL})
  lock = tmp_path / 'cache/nexo-engine-preparation.lock'
  lock.parent.mkdir()
  lock.write_text('existing lock')
  monkeypatch.setattr(level5, 'watch', lambda *a: pytest.fail('started other worker'))
  with lock.open('rb') as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(RuntimeError, match='research active'):
      level5.host()
  assert lock.read_text() == 'existing lock'


def test_pool_real_partitions_are_pinned_and_image_only():
  import onnx
  from openpilot.tools.jetson import engine_experiments, onnx_inputs
  raw = onnx.load(Path(__file__).resolve().parents[4] / prepare_engine.MODEL)
  with pytest.raises(ValueError, match='FP32 source'):
    level5.pooled_graphs(raw.SerializeToString())
  graph = engine_experiments.fp32_compute(onnx_inputs.adapt(raw))
  prefix, tail = (onnx.load_from_string(part).graph for part in level5.pooled_graphs(graph.SerializeToString()))
  assert [v.name for v in prefix.input] == list(level5.IMAGES)
  assert len(prefix.node) == 118 and len(tail.node) == 240
  assert len(prefix.output) == 1 and prefix.output[0] == tail.input[0]
  assert {v.name for v in tail.input} == {level5.POOL_TENSOR, 'desire_pulse', 'traffic_convention', 'action_t', 'features_buffer'}
  assert not any(n.op_type == 'Conv' for n in tail.node)
  with ExitStack() as files:
    first, bodies = level5.cadence_parts(graph, files)
    assert set(bodies) == {'stem', 'middle', 'view'}
    assert [v.name for v in onnx.load(first).graph.output] == list(level5.STAGE_SHAPES)
    assert [len(onnx.load(bodies[k]).graph.node) for k in ('stem', 'middle', 'view')] == [343, 312, 240]
  scope = {}
  exec(level5.pool_source(usb=True, balanced=True), scope)
  with ExitStack() as files:
    first, bodies = scope['cadence_parts'](graph, files)
    assert [v.name for v in onnx.load(first).graph.output] == list(level5.BALANCED_SHAPES)
    assert [len(onnx.load(bodies[k]).graph.node) for k in ('block6', 'block9', 'view')] == [288, 267, 240]
    assert all(list(onnx.load(b).graph.output) == list(graph.graph.output) for b in bodies.values())
  bridge = {}
  source = level5.pool_source(usb=True, balanced=True, bridge=True)
  assert len(shlex.quote(source).encode()) < 130000
  exec(source, bridge)
  with ExitStack() as files:
    first, bodies = bridge['cadence_parts'](graph, files)
    assert [v.name for v in onnx.load(first).graph.output] == list(level5.BRIDGE_SHAPES)
    assert set(bodies) == {'view', 'block6'}
    assert bridge['tail_input']('arm_first') == 'InsertedPrecisionFreeCast_vision/add_1'
    assert bridge['tail_input']('arm_control') == level5.ARM_TAP
  paired = {}
  exec(level5.pool_source(usb=True, balanced=True, bridge=True, paired=True), paired)
  with ExitStack() as files:
    first, bodies = paired['cadence_parts'](graph, files)
    assert [v.name for v in onnx.load(first).graph.output] == list(level5.PAIRED_SHAPES)
    assert set(bodies) == {'view', 'block6'} and paired['STAGE_BYTES'] == 1708032
  assert list(tail.output) == list(graph.graph.output)


@pytest.mark.parametrize('fault', [None, 'nonfinite', 'dtype', 'unstable', 'changed_cpu', 'input'])
def test_pool_wire_computes_all_outputs_from_own_gpu_feature(fault):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  scope = {}
  exec(level5.pool_source(), scope)
  inputs = {k: np.zeros(1, np.uint8) for k in level5.IMAGES}
  feeds = dict(inputs, features_buffer=np.ones(1, np.float16))
  target = np.zeros(2576, np.float16)
  original = np.full_like(target, -2)
  samples = {k: [(feeds, original, input_digest(feeds), target)]*8 for k in ('stress', 'edge', 'patterns')}
  counter = []
  def vision():
    counter.append(1)
    value = np.nan if fault == 'nonfinite' else len(counter) if fault == 'unstable' else 1.0001
    return {level5.POOL_TENSOR: np.full((1, 1024), value, np.float16 if fault == 'dtype' else np.float32)}
  def suffix(args):
    assert set(args) == {level5.POOL_TENSOR, 'features_buffer'}
    if fault == 'input':
      args['features_buffer'][0] = 2
    out = target.copy()
    if args[level5.POOL_TENSOR][0, 0] == 1:
      out.fill(4)
    else:
      out[[0, 645, 1064, 1576, 2575]] = 1
    return {'outputs': out[None]}
  tail = SimpleNamespace(run=suffix)
  if fault == 'changed_cpu':
    scope['cpu_references'] = lambda *a: (SimpleNamespace(run=lambda _: vision()), tail)
    with pytest.raises(ValueError, match='partition control'):
      scope['pool_controls'](samples, b'p', b's', {})
    return
  gpu = SimpleNamespace(load_inputs=lambda x: None, host_input=inputs.get, run_without_graph=vision)
  if fault:
    with pytest.raises(ValueError):
      scope['pool_replay'](samples, gpu, tail)
    return
  result = scope['pool_replay'](samples, gpu, tail)
  assert len(counter) == 48
  assert result['rows']['edge']['pooled_vs_wide'] == [40, 1, 1, 1, 1, 1]
  assert result['rows']['stress']['fp16_cut_vs_wide'][0] == 8*2576
  assert result['rows']['patterns']['pooled_vs_original'][0] == 8*2576
  result.update(status='pooled_vision_measured', cases=24, passes=2, mapped_bytes=1576960, plan_sha256='e'*64,
                prefix_sha256=level5.POOL_SHA, suffix_sha256=level5.TAIL_SHA, cpu_control_identical=True, replay_identical=True,
                engine_built=True, numerical_equivalence_verified=False, cpu_runtime={'arch': 'aarch64', 'version': '1.23.2'})
  assert len(json.dumps(result).encode()) < 4092
  assert level5.verify_result(result, level5.POOL) is result
  for key, value in [('cpu_control_identical', False), ('numerical_equivalence_verified', True), ('passes', 1), ('mapped_bytes', 1603840)]:
    with pytest.raises(ValueError):
      level5.verify_result(dict(result, **{key: value}), level5.POOL)
  result['head_over']['stress'][0] = 0
  with pytest.raises(ValueError, match='head counts'):
    level5.verify_result(result, level5.POOL)


@pytest.mark.parametrize('key', list(level5.STAGE_TAILS))
def test_cadence_independent_history_and_missed_periods(spec, key):
  import numpy as np
  scope = {}
  exec(level5.pool_source(cadence=True), scope)
  now = 0
  def clock():
    nonlocal now
    now += 1000
    return now
  def sleep(seconds):
    nonlocal now
    now += round(seconds*1e9)
  scope['time'] = SimpleNamespace(perf_counter_ns=clock, sleep=sleep)
  data = {k: np.zeros(spec.input_shapes[k], np.float16) for k in level5.IMAGES}
  features = {k: np.zeros(v, np.float32) for k, v in level5.STAGE_SHAPES.items()}
  gpu = SimpleNamespace(host_input=data.get, run_without_graph=lambda: features)
  history = []
  def run(feeds):
    nonlocal now
    assert not set(level5.IMAGES).intersection(feeds)
    field = level5.ARM_TAP if key == 'arm_control' else level5.STAGE_TAILS[key][0]
    assert feeds[field] is features[level5.STAGE_TAILS[key][0]]
    history.append(feeds['features_buffer'].copy())
    if len(history) == 3:
      now += 111000000
    result = np.zeros((1, 2576), np.float16)
    result[0, 1064] = 2
    return {'outputs': result}
  reference = [np.zeros(2576, np.float16)]*140
  row = scope['cadence_sequence'](spec, SimpleNamespace(run=run), gpu=gpu, key=key,
                                  references={'original': reference, 'wide': reference})
  assert len(history) == 140 and not history[0].any() and history[-1].max() == 2
  assert row['misses'] == 1 and row['skipped'] == 2 and row['ms']['total'][-1] > 110.
  assert row['original'] == row['wide'] == [140, 0, 0, 2, 0, 0, 1]
  target = np.zeros(2576, np.float16)
  feeds = {k: np.full(v.shape, 255, np.uint8) for k, v in data.items()}
  from openpilot.tools.jetson.model_accuracy import input_digest
  samples = {name: [(feeds, target, input_digest(feeds), target)]*8 for name in ('stress', 'edge', 'patterns')}
  def suffix(args):
    assert all(np.all(a == 255) for a in data.values())
    out = target.copy()
    out[[117, 653, 1576]] = .5
    return {'outputs': out[None]}
  fixed = scope['cadence_static'](samples, gpu, SimpleNamespace(run=suffix), key)
  assert fixed['cohort_over'] == [24, 24, 24]
  result = dict(status='cadence_measured', frames=140, cases=24, period_ms=50, mapped_bytes=2363392,
                prefix_sha256=level5.STAGE_SHA, plan_sha256='e'*64, cpu_control_identical=True, replay_identical=True,
                numerical_equivalence_verified=False, engine_built=True, paths={k: dict(fixed, sequence=row) for k in level5.STAGE_TAILS})
  assert len(json.dumps(result, separators=(',', ':')).encode()) < 4092
  assert level5.verify_result(result, level5.CADENCE) is result
  for name, bad in [('frames', 139), ('paths', {}), ('numerical_equivalence_verified', True), ('replay_identical', False)]:
    with pytest.raises(ValueError):
      level5.verify_cadence(dict(result, **{name: bad}))
  row['misses'] = 0
  with pytest.raises(ValueError, match='deadlines'):
    level5.verify_cadence(result)
  features['vision/view'][0, 0] = np.nan
  with pytest.raises(ValueError, match='finite'):
    scope['cadence_static'](samples, gpu, SimpleNamespace(run=suffix), key)


def test_cadence_codec_guard_and_fallback():
  pytest.importorskip('zstandard')
  import numpy as np
  calls = []
  planes = np.random.default_rng(7).integers(0, 256, (6, 128, 256), np.uint8)
  result = level5.cadence_codec(planes, lambda: calls.append(True))
  assert len(calls) == 33
  assert [result[k]['frames'] for k in ('reset', 'photo', 'noise')] == [3, 22, 7]
  assert result['noise']['median_p95_max'][0][:2] == [395352, 395352]
  for source, chosen, cost in result['photo']['median_p95_max']:
    assert 0 < chosen <= source <= 395352 and cost > 0
  with pytest.raises(RuntimeError, match='lost'):
    level5.cadence_codec(planes, lambda: (_ for _ in ()).throw(RuntimeError('lost')))


@pytest.mark.parametrize('key', ['arm_control', 'middle'])
def test_cadence_requires_exact_cut_before_gpu(key):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  scope = {}
  exec(level5.pool_source(cadence=True), scope)
  feeds = dict(img=np.zeros(1, np.uint8), big_img=np.ones(1, np.uint8), action_t=np.zeros(1, np.float16))
  wide = np.zeros(2576, np.float16)
  original = np.ones_like(wide)
  samples = {'stress': [(feeds, original, input_digest(feeds), wide)]}
  name = level5.ARM_TAP if key == 'arm_control' else 'vision/add_3'
  vector = np.zeros(1, np.float32)
  output = (original if key == 'arm_control' else wide).copy()
  def first(args):
    assert set(args) == set(level5.IMAGES)
    return {name: vector}
  def last(args):
    assert set(args) == {name, 'action_t'} and args[name] is vector
    return {'outputs': output[None]}
  scope['cpu_references'] = lambda *a: (SimpleNamespace(run=first), SimpleNamespace(run=last))
  scope['cadence_controls']('front', {key: 'back'}, samples, {})
  output[0] += np.float16(.001)
  with pytest.raises(ValueError, match='Partition control changed'):
    scope['cadence_controls']('front', {key: 'back'}, samples, {})


def test_usb_temporal_roundtrip_limits_and_dictionary():
  pytest.importorskip('zstandard')
  import numpy as np
  rng = np.random.default_rng(2019)
  prior = rng.bytes(level5.IMAGE_SIZE)
  raw = prior + rng.bytes(2096)
  with level5.usb_decode() as decode:
    reset = level5.usb_encode(raw, b'')
    assert reset[0] == 0 and decode(reset, b'') == raw
    packet = level5.usb_encode(raw, prior)
    assert packet[0] == 1 and decode(packet, prior) == raw
    noisy = rng.bytes(len(raw))
    fallback = level5.usb_encode(noisy, prior)
    assert fallback[0] == 0 and decode(fallback, prior) == noisy
    for body, history in [(packet, b''), (packet, prior[::-1]), (packet[:-1], prior), (packet+b'!', prior),
                          (b'\x02'+packet[1:], prior), (bytes(5)+raw, b''), (packet[:5], prior), (reset+b'x', b'')]:
      with pytest.raises(ValueError):
        decode(body, history)


def test_usb_envelope_rejects_tamper_and_accepts_jlnk_padding():
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg, Flag
  payload = b'x'*960
  key = bytes(32)
  tag = level5.usb_tag(key, Msg.INFER_REQ, 1, payload)
  msg = SimpleNamespace(payload=memoryview(tag+payload), flags=Flag.PADDED, msg_type=Msg.INFER_REQ, seq=1)
  link = SimpleNamespace(recv=lambda timeout: msg)
  assert level5.usb_receive(link, key, Msg.INFER_REQ, 1, 960) == payload
  for kind, seq, limit, secret in [(9, 1, 960, key), (8, 2, 960, key), (8, 1, 959, key), (8, 1, 960, b'?')]:
    with pytest.raises(ValueError):
      level5.usb_receive(link, secret, kind, seq, limit)
  msg.flags = 0
  with pytest.raises(ValueError):
    level5.usb_receive(link, key, 8, 1, 960)


@pytest.mark.parametrize('balanced,bridge', [(False, False), (True, False), (True, True)])
def test_usb_authenticated_feedback_loop(spec, monkeypatch, balanced, bridge):
  pytest.importorskip('zstandard')
  import socket
  import numpy as np
  from concurrent.futures import ThreadPoolExecutor
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  scope = {}
  exec(level5.pool_source(usb=True, balanced=balanced, bridge=bridge), scope)
  monkeypatch.setattr(level5, 'FRAMES', 4)
  scope['FRAMES'] = 4
  frames, controls, calls = [], [], []
  def run(image, packed):
    controls.append(packed[12])
    out = np.zeros(2576, np.float16)
    out[1064] = len(controls)
    return out
  secret = os.urandom(32)
  if bridge:
    with socket.socket() as server:
      server.bind(('127.0.0.1', 0))
      server.listen(1)
      b = socket.create_connection(server.getsockname())
      a, _ = server.accept()
  else:
    a, b = socket.socketpair()
  with a, b, scope['usb_decode']() as restore, ThreadPoolExecutor(max_workers=1) as worker:
    remote = worker.submit(scope['usb_serve'], JetlinkNcmTcpTransport(a), secret, spec, run, frames, restore)
    times = level5.usb_stream(JetlinkNcmTcpTransport(b), secret, np.zeros((6,128,256), np.uint8), lambda: calls.append(True),
                              balanced=balanced, bridge=bridge)
    outputs, durations = remote.result(timeout=5)
  count = 9 if balanced else 5
  assert len(outputs) == len(frames) == count and len(calls) == count+1
  assert controls == list(range(count))
  if bridge:
    assert times['trace']['worst']['total_ms'] == times['ms']['total'][2]
    assert times['trace']['first']['total_ms'] == times['first_ms']
  if balanced:
    assert times['steady_raw'] == 0 and times['first_request_bytes'] < 4096
  assert times['request_bytes'][2] < 4096 and 0 < durations[0] <= durations[-1]
  assert times['first_ms'] > 0 and times['ms']['total'][0] > 0
  with pytest.raises(RuntimeError, match='offroad'):
    level5.usb_stream(None, secret, np.zeros((6,128,256), np.uint8), lambda: (_ for _ in ()).throw(RuntimeError('offroad')))


def test_usb_bad_feedback_stops_before_inference(spec):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  raw = bytes(level5.RAW_SIZE)
  tag = level5.usb_tag(b'k', Msg.INFER_REQ, 1, b'data')
  msg = SimpleNamespace(payload=memoryview(tag+b'data'), flags=0, msg_type=Msg.INFER_REQ, seq=1)
  with pytest.raises(ValueError, match='feedback'):
    level5.usb_serve(SimpleNamespace(recv=lambda timeout: msg), b'k', spec,
                     lambda *args: pytest.fail('bad state reached inference'), [], lambda *args: raw)


@pytest.mark.parametrize('key', (*level5.USB_PATHS, 'native2', 'block6', 'block9', 'arm_first'))
def test_usb_runner_preserves_queue_and_uses_own_feature(spec, key):
  import numpy as np
  from jetlink.queues import PolicyQueues
  scope = {}
  exec(level5.pool_source(usb=True, balanced=key not in level5.USB_PATHS, bridge=key == 'arm_first'), scope)
  reference = PolicyQueues(spec)
  gpu_inputs = {k: np.empty(spec.input_shapes[k], np.float16) for k in level5.IMAGES}
  features = {k: np.zeros(shape, np.float32) for k, shape in scope['STAGE_SHAPES'].items()}
  def forward():
    assert key not in ('native4', 'native2')
    for name in level5.IMAGES:
      assert np.array_equal(gpu_inputs[name], expected[name])
    return features
  def finish(feeds):
    for name in expected:
      if key not in ('native4', 'native2') and name in level5.IMAGES:
        assert name not in feeds
        continue
      assert np.array_equal(feeds[name], expected[name])
    if key not in ('native4', 'native2'):
      tap = scope['STAGE_TAILS'][key][0]
      assert feeds[scope['tail_input'](key)] is features[tap]
    else:
      assert feeds['img'].dtype == np.uint8
    return {'outputs': np.zeros((1, 2576), np.float16)}
  gpu = SimpleNamespace(host_input=gpu_inputs.get, run_without_graph=forward)
  run = scope['usb_runner'](spec, SimpleNamespace(run=finish), gpu, key)
  for i in range(6):
    image = np.full(spec.warped_shape, i+1, np.uint8)
    packed = level5.usb_controls(i, i)
    expected = reference.step(image, packed)
    assert not run(image, packed).any()


def test_usb_report_cannot_approve_or_hide_missed_slots():
  row = dict(absolute=0, original=[0]*6, wide=[0]*6, static_original=[0]*6, static_wide=[0]*6, service_ms=[10, 11, 12])
  times = dict(first_ms=180., first_missed=True, request_bytes=[100, 200, 300], misses=1, skipped=1,
               ms=dict(encode=[2, 3, 4], exchange=[11, 20, 50], total=[14, 24, 55]))
  paths = {k: row.copy() for k in level5.USB_PATHS}
  report = dict(status='usb_measured', frames=141, cases=24, period_ms=50, paths=paths, mapped_bytes=2363392, engine_built=True,
                cpu_control_identical=True, prefix_sha256=level5.STAGE_SHA, plan_sha256='1'*64, numerical_equivalence_verified=False)
  timing = {k: times.copy() for k in paths}
  assert level5.verify_usb(report, timing) is report
  for changes in [dict(frames=140), dict(plan_sha256=''), dict(numerical_equivalence_verified=True), dict(paths={})]:
    with pytest.raises(ValueError):
      level5.verify_usb(dict(report, **changes), timing)
  with pytest.raises(ValueError, match='deadlines'):
    level5.verify_usb(report, dict(timing, view=dict(times, misses=0, skipped=0)))


def test_balanced_motion_exact_borders_noise_and_corruption():
  import numpy as np
  zstd = pytest.importorskip('zstandard')
  scope = {}
  exec(level5.pool_source(usb=True, balanced=True), scope)
  assert len(shlex.quote(level5.pool_source(usb=True, balanced=True)).encode()) < 130000
  with pytest.raises(ValueError, match='requires USB'):
    level5.pool_source(balanced=True)
  encoder = zstd.ZstdCompressor(level=1)
  rng = np.random.default_rng(26)
  image = rng.integers(0, 256, (2, 6, 128, 256), np.uint8)
  prior = image.tobytes()
  state = rng.bytes(2096)
  with scope['usb_decode']() as restore, level5.usb_decode() as old:
    first = np.tile(np.arange(256, dtype=np.uint8), level5.IMAGE_SIZE//256).tobytes() + state
    reset = level5.motion_encode(first, b'', encoder)
    assert reset[0] == 2 and restore(reset, b'') == first
    noisy = prior + state
    fallback = level5.motion_encode(noisy, b'', encoder)
    assert fallback[0] == 0 and restore(fallback, b'') == noisy
    for j in range(25):
      dy, dx = divmod(j, 5)
      raw = np.stack([np.roll(cam, (sign*(dy-2), sign*(dx-2)), axis=(1, 2))
                      for cam, sign in zip(image, [1, -1], strict=True)]).tobytes() + state
      packet = level5.motion_encode(raw, prior, encoder)
      assert packet[0] == 3 and packet[5:7] == bytes([j, 24-j]) and restore(packet, prior) == raw
    for block, reference in [(reset, prior), (packet, b''), (packet, bytes(len(prior))), (packet[:-1], prior),
                             (packet + b'x', prior), (packet[:5]+b'\x19'+packet[6:], prior), (level5.usb_encode(noisy, prior), prior)]:
      with pytest.raises(ValueError):
        restore(block, reference)
    with pytest.raises(ValueError):
      old(packet, prior)
    assert restore(packet, prior) == raw


def test_balanced_report_windows_and_thread_control():
  row = dict(original=[1, .01, 0, 0, 0, 0], original_first=142, original_first_window=0,
             wide=[0]*6, wide_first_window=0, static_original=[0]*6, static_wide=[0]*6, service_ms=[10, 11, 12])
  timing = dict(first_ms=60., first_missed=True, first_request_bytes=120, steady_raw=1, request_bytes=[100, 200, 300],
                misses=1, skipped=1, p99_ms=27, worst_steady_frame=280, worst_ms=dict(encode=5, exchange=49, total=55),
                ms=dict(encode=[2, 3, 5], exchange=[11, 20, 49], total=[14, 24, 55]))
  paths = {k: row.copy() for k in level5.BALANCED_PATHS}
  paths['native2']['same_input_4t'] = [0]*6
  report = dict(status='usb_measured', frames=281, cases=24, period_ms=50, paths=paths, mapped_bytes=level5.BALANCED_BYTES,
                engine_built=True, cpu_control_identical=True, prefix_sha256=level5.BALANCED_SHA,
                plan_sha256='1'*64, numerical_equivalence_verified=False)
  times = {k: timing.copy() for k in paths}
  assert level5.verify_usb(report, times, balanced=True) is report
  with pytest.raises(ValueError):
    level5.verify_usb(report, times)
  for changes in [dict(original_first_window=1), dict(same_input_4t=[1]+[0]*5)]:
    with pytest.raises(ValueError):
      level5.verify_usb(dict(report, paths=dict(paths, native2=dict(paths['native2'], **changes))), times, balanced=True)
  for changes in [dict(steady_raw=281), dict(worst_steady_frame=0), dict(p99_ms=56), dict(misses=0, skipped=0)]:
    with pytest.raises(ValueError):
      level5.verify_usb(report, dict(times, view=dict(timing, **changes)), balanced=True)


def test_balanced_cli_never_approves(monkeypatch, capsys):
  def trial(mode, *, balanced):
    assert balanced and mode == level5.USB
    return dict(status='usb_measured', engine_built=True)
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-usb-balanced'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['steady_frames'] == 280 and report['threads'] == dict.fromkeys(level5.BALANCED_PATHS, 2)
  assert report['trial'] == 'usb_balanced' and report['absolute_limit'] == .005
  assert not any(report[k] for k in ('driving_approved', 'production_cache_published', 'numerical_equivalence_verified', 'live_camera'))


def test_bridge_keeps_all_finite_half_values_and_rejects_invalid():
  import numpy as np
  x = np.arange(65536, dtype=np.uint16).view(np.float16)
  finite = x[np.isfinite(x)]
  for offset in range(0, finite.size, 2576):
    part = np.resize(finite[offset:offset+2576], 2576)
    packet = level5.bridge_reply(part, 420001, 9)
    values, elapsed, tx = level5.bridge_values(packet)
    assert (elapsed, tx, len(packet)) == (420001, 9, 5164)
    assert values.astype(np.float16).tobytes() == part.tobytes()
  for bad in (packet[:-1], packet+b'x', bytes(5164), packet[:-2]+b'\x00\x7c'):
    with pytest.raises(ValueError):
      level5.bridge_values(bad)
  for bad in (part.astype(np.float32), part[:-1], np.full(2576, np.nan, np.float16)):
    with pytest.raises(ValueError):
      level5.bridge_reply(bad, 5, 0)


def test_tuned_reply_delta_is_lossless_and_bounded():
  import zlib
  import numpy as np
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  encode = scope['encode_reply_delta']
  previous = np.arange(2576, dtype=np.float16).tobytes()
  current = bytearray(previous)
  current[1] ^= 128  # Negative zero must not collapse to positive zero.
  current[-2] ^= 1
  header = bytes(range(12))
  packet = header + encode(bytes(current), previous)
  assert len(packet) < 5164
  assert level5.restore_reply_delta(packet, previous) == header + current
  for bad in (packet[:-1], packet+b'x', packet[:12]+b'Y'+packet[13:], packet[:17]+zlib.compress(bytes(5151)),
              packet[:17]+zlib.compress(bytes(200000)), packet[:17]+b'corrupt', packet+packet[17:]):
    with pytest.raises(ValueError):
      level5.restore_reply_delta(bad, previous)
  for prior in (bytes(current), b'', previous[:-1]):
    with pytest.raises(ValueError):
      level5.restore_reply_delta(packet, prior)
  noise = np.random.default_rng(56).bytes(5152)
  assert encode(noise, previous) == noise
  with pytest.raises(ValueError):
    encode(noise[:-1], previous)


def test_bridge_state_binds_hidden_and_controls():
  import numpy as np
  packed = level5.usb_controls(2, np.linspace(0, 1, 512))
  baseline = level5.bridge_state(packed)
  assert len(baseline) == 2096 and baseline[:48] == packed[:12].tobytes()
  assert baseline[80:] == bytes(2016)
  for index in (3, 10, 12, 523):
    changed = packed.copy()
    changed[index] += 1
    assert level5.bridge_state(changed) != baseline


def test_bridge_trace_aligns_counters_and_cold_frame():
  # The second server counter belongs to the first response. The receipt covers the last.
  rows = [(0, 2, 8, 100, 500, 600, 1, 0), (1, 4, 3, 200, 400, 700, 1, 2),
          (0, 1, 3, 2_000_000, 56_000_000, 59_000_000, 3, 3)]
  trace = level5.bridge_trace(rows, 7, 1)
  assert trace['first']['jetson_retrans'] == 2 and trace['first']['comma_retrans'] == 1
  assert trace['worst']['frame'] == 2 and trace['worst']['jetson_retrans'] == 4
  assert trace['retransmits'] == dict(comma_retrans=2, jetson_retrans=5)
  assert trace['late_with_retrans'] == trace['late_outside_service_50ms'] == 1
  assert trace['worst']['outside_service_ms'] == 54
  with pytest.raises(ValueError, match='sample'):
    level5.bridge_trace(rows, 2, 1)
  with pytest.raises(ValueError, match='sample'):
    level5.bridge_trace(rows[::-1], 7, 1)


def test_bridge_does_not_approve_or_accept_balanced_receipt(monkeypatch, capsys):
  def trial(mode, *, balanced, bridge):
    assert mode == level5.USB and bridge and balanced
    return dict(status='usb_measured', engine_built=True)
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-usb-bridge'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'usb_bridge' and report['threads'] == dict.fromkeys(level5.BRIDGE_PATHS, 2)
  assert report['steady_frames'] == 280 and report['absolute_limit'] == .005
  assert not any(report[k] for k in ('numerical_equivalence_verified', 'driving_approved', 'production_cache_published', 'live_camera'))
  with pytest.raises(ValueError, match='requires balanced'):
    level5.pool_source(usb=True, bridge=True)
  with pytest.raises(ValueError, match='Missing USB controls'):
    level5.verify_usb(dict(report, prefix_sha256=level5.BALANCED_SHA), {}, balanced=True, bridge=True)


def test_strips_full_shift_grid_is_lossless():
  import numpy as np
  rng = np.random.default_rng(530)
  prior, raw = rng.bytes(level5.IMAGE_SIZE), rng.bytes(level5.RAW_SIZE)
  for i in range(25):
    shifts = bytes([i, 24-i])
    packed = level5.motion_strips(raw, prior, shifts)
    assert packed[level5.IMAGE_SIZE:] == raw[level5.IMAGE_SIZE:]
    assert level5.motion_strips(packed, prior, shifts, restore=True) == raw
  with pytest.raises(ValueError, match='strip'):
    level5.motion_strips(raw, prior, bytes([0, 25]))


def test_strip_initial_luma_reversible_distinct_views():
  import numpy as np
  zstd = pytest.importorskip('zstandard')
  rng = np.random.default_rng(54)
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  planes = rng.integers(0, 256, (2, 6, 128, 1), np.uint8)
  raw = (planes + np.arange(256, dtype=np.uint8)).tobytes() + rng.bytes(2096)
  compressor = zstd.ZstdCompressor(level=1)
  packet = level5.motion_encode(raw, b'', compressor, strips=True)
  assert packet[0] == 5
  with scope['usb_decode'](strips=True) as decode, scope['usb_decode']() as original:
    assert decode(packet, b'') == raw
    for receiver, data, history in ((original, packet, b''), (decode, packet, raw[:level5.IMAGE_SIZE]),
                                    (decode, packet[:-1], b''), (decode, packet[:1]+bytes(4)+packet[5:], b'')):
      with pytest.raises(ValueError):
        receiver(data, history)
    noise = rng.bytes(level5.RAW_SIZE)
    fallback = level5.motion_encode(noise, b'', compressor, strips=True)
    assert fallback[0] == 0 and decode(fallback, b'') == noise


def test_strip_codec_authenticates_borders_and_history():
  from openpilot.tools.nexo_usb.inference import photo_frame
  import numpy as np
  zstd = pytest.importorskip('zstandard')
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  rng = np.random.default_rng(53)
  planes = rng.integers(0, 256, (6, 128, 256), np.uint8)
  prior = photo_frame(planes, 0).tobytes()
  raw = photo_frame(planes, 1).tobytes() + rng.bytes(2096)
  z = zstd.ZstdCompressor(level=1)
  packet = level5.motion_encode(raw, prior, z, strips=True)
  assert packet[0] == 6 and len(packet) < 8192
  with scope['usb_decode'](strips=True) as decode, scope['usb_decode']() as original:
    assert decode(packet, prior) == raw
    with pytest.raises(ValueError):
      decode(packet, bytes(len(prior)))
    with pytest.raises(ValueError):
      original(packet, prior)
    with pytest.raises(ValueError):
      decode(packet[:-1], prior)
    with pytest.raises(ValueError):
      decode(packet[:5] + b'xx' + packet[7:], prior)
    # A change away from luma probes must force the full overlap residual.
    changed = bytearray(raw)
    changed[90012] ^= 1
    residual = level5.motion_encode(bytes(changed), prior, z, [packet[5:7]], strips=True)
    assert residual[0] == 4 and decode(residual, prior) == changed
    with pytest.raises(ValueError):
      decode(b'\x06'+residual[1:], prior)
    noise = rng.bytes(level5.RAW_SIZE)
    fallback = level5.motion_encode(noise, prior, z, strips=True)
    assert fallback[0] == 0 and decode(fallback, prior) == noise


def test_compact_strips_all_shifts_and_one_changed_overlap():
  import numpy as np
  rng = np.random.default_rng(55)
  prev = rng.integers(0, 256, (2, 6, 128, 256), np.uint8)
  history = prev.tobytes()
  for shift in range(25):
    vectors = bytes((shift, 24-shift))
    image = rng.integers(0, 256, prev.shape, np.uint8)
    for i, index in enumerate(vectors):
      y, x = index//5-2, index%5-2
      src = np.roll(prev[i], (y, x), axis=(1, 2))
      region = np.s_[:, max(0, y):128+min(0, y), max(0, x):256+min(0, x)]
      image[i][region] = src[region]
    controls = rng.bytes(2096)
    raw = image.tobytes()+controls
    compact = level5.motion_strips(raw, history, vectors, compact=True)
    assert len(compact) == sum(level5.strip_sizes(vectors))+2096 and compact[-2096:] == controls
    assert level5.motion_strips(compact, history, vectors, compact=True, restore=True) == raw
    with pytest.raises(ValueError):
      level5.motion_strips(compact+b'x', history, vectors, compact=True, restore=True)
    image[1, 5, 63, 127] ^= 1
    assert level5.motion_strips(image.tobytes()+controls, history, vectors, compact=True) is None


def test_paired_hint_still_sends_changed_pixels():
  import numpy as np
  zstd = pytest.importorskip('zstandard')
  scope = {}
  exec(level5.pool_source(usb=True, balanced=True, bridge=True, paired=True), scope)
  prior = np.random.default_rng(19).bytes(level5.IMAGE_SIZE)
  compressor = zstd.ZstdCompressor(level=1)
  hint = []
  with scope['usb_decode']() as restore:
    for offset in (0, 2, 5*256+5, 310002):
      raw = bytearray(prior+bytes(2096))
      raw[offset] ^= 131
      packet = level5.motion_encode(bytes(raw), prior, compressor, hint)
      assert len(hint) == 1 and restore(packet, prior) == raw


def test_paired_partial_header_does_not_block_and_fails_closed():
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    receiver = level5.PairedUSB((b, d), 16)
    tag = os.urandom(32)
    for seq in range(2, 18):
      body = bytes([seq])
      # Hold the main stream for 16 slots, including a partial header.
      if seq == 2:
        a.sock.sendall(b'J')
      level5.usb_send(c, tag+b'pair\x01', Msg.INFER_REQ, seq, body)
      assert level5.usb_receive(receiver, tag, Msg.INFER_REQ, seq, 1) == body
    assert receiver.max_pending == 16
    # A partial stream with invalid framing must fail instead of being silently ignored.
    a.sock.sendall(bytes(128))
    with pytest.raises((ValueError, OSError)):
      level5.usb_receive(receiver, tag, Msg.INFER_REQ, 18, 3)


def test_tuned_idle_duplicate_never_waits_for_readiness(monkeypatch):
  sock = object()
  pair = level5.PairedUSB([SimpleNamespace(sock=sock), SimpleNamespace(sock=object())], 2, eager=True)
  pair.next_rx, pair.next_frame = [2, 3], 3
  pair.pending[2] = level5.hashlib.sha256(b'copy').digest()
  polls = []
  def ready(read, write, error, timeout):
    polls.append((read, timeout))
    return [], [], []
  monkeypatch.setattr(level5.select, 'select', ready)
  monkeypatch.setattr(level5, 'time', SimpleNamespace(perf_counter_ns=lambda: 0))
  assert pair.drain_idle(bytes(32), 9, 50_000_000) == 0
  assert polls == [([sock], 0)] and pair.next_rx == [2, 3] and 2 in pair.pending


@pytest.mark.parametrize('panel', [False, True])
@pytest.mark.parametrize('fragment', [False, True])
@pytest.mark.parametrize('conflict', [False, True])
def test_idle_checks_ready_secondary_after_reserve_reply(monkeypatch, panel, fragment, conflict):
  import time
  from socket import MSG_PEEK, socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  monkeypatch.setattr(level5, 'HOME_HUD', panel)
  transport = level5.bench_tcp if panel else Link
  with ExitStack() as stack:
    a, b, c, d, e, f = [transport(stack.enter_context(s)) for _ in range(3) for s in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True, reserve=f, duplex=True)
    key, kind = os.urandom(32), Msg.INFER_RESP
    level5.usb_send(e, key+b'reserve', kind, 1, (2).to_bytes(4, 'little')+b'body')
    assert level5.usb_receive(rx, key, kind, 2, 4) == b'body'
    assert rx.next_rx == [2, 2] and 2 in rx.pending
    if fragment:
      a.sock.sendall(b'J')
    level5.usb_send(c, key+b'pair\x01', kind, 2, b'diff' if conflict else b'body')
    # Leave a future frame queued on the same lane. Idle must never consume it.
    level5.usb_send(c, key+b'pair\x01', kind, 3, b'next')
    deadline = time.perf_counter_ns() + 100_000_000
    if panel:
      journal = dict(last_frame=1)
      def drain():
        return level5.home_idle(rx, key, kind, deadline, deadline-50_000_000, journal)[0]
    else:
      def drain():
        return rx.drain_idle(key, kind, deadline)
    if conflict:
      with pytest.raises(ValueError, match='Conflicting paired copy'):
        drain()
      if panel:
        assert journal['idle_receive']['lane'] == 1
      return
    assert drain() == 1
    assert rx.next_rx == [2, 3] and rx.next_frame == 3 and 2 in rx.pending
    assert d.sock.recv(1, MSG_PEEK) == b'J'
    assert b.rx.available == int(fragment)


@pytest.mark.parametrize('lane', [0, 1])
@pytest.mark.parametrize('conflict', [False, True])
def test_home_partial_reserve_keeps_ready_duplicate_check(monkeypatch, lane, conflict):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport import base

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b, c, d, e, f = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True, reserve=f, duplex=True)
    key, kind, body = os.urandom(32), Msg.INFER_RESP, b'first'
    senders = (a, c)
    level5.usb_send(senders[1-lane], key+b'pair'+bytes([1-lane]), kind, 2, body)
    assert level5.usb_receive(rx, key, kind, 2, len(body)) == body
    level5.usb_send(senders[lane], key+b'pair'+bytes([lane]), kind, 2, b'other' if conflict else body)
    level5.usb_send(e, key+b'reserve', kind, 1, (2).to_bytes(4, 'little')+body)
    packet = f.sock.recv(4096)
    e.sock.sendall(packet[:1])
    journal = dict(last_frame=1)
    now = time.perf_counter_ns()
    # Only the reserve prefix is incomplete. Do not depend on host scheduling.
    monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: 0))
    if conflict:
      with pytest.raises(ValueError, match='Conflicting paired copy'):
        level5.home_idle(rx, key, kind, now+50_000_000, now, journal)
      assert journal['idle_receive']['lane'] == lane
    else:
      assert level5.home_idle(rx, key, kind, now+50_000_000, now, journal) == (1, 0, 0)
      assert not rx.pending and rx.next_rx == [3, 3]
    assert f.rx.available == 1 and not f.wait_reads and rx.next_frame == 3
    e.sock.sendall(packet[1:])
    assert rx.read_reserve(key, kind, 3) is None and rx.reply_count == 1


@pytest.mark.parametrize('lane', [0, 1])
@pytest.mark.parametrize('conflict', [False, True])
def test_home_primary_timeout_not_renewed_after_other_copy(monkeypatch, lane, conflict):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.protocol import HEADER_SIZE, Msg
  from openpilot.tools.jetson.transport import base

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b, c, d, e, f = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True, reserve=f, duplex=True)
    key, kind, body = os.urandom(32), Msg.INFER_RESP, b'first'
    level5.usb_send(e, key+b'reserve', kind, 1, (2).to_bytes(4, 'little')+body)
    assert level5.usb_receive(rx, key, kind, 2, len(body)) == body
    for j, sender in enumerate((a, c)):
      level5.usb_send(sender, key+b'pair'+bytes([j]), kind, 2, b'other' if conflict and j == lane else body)
    # The first read uses up the entire per-lane allowance while another
    # duplicate is ready. A new outer poll must not restart that clock.
    receiver = rx.links[lane]
    read = receiver._read_into
    elapsed = 0.

    def pause(dest, timeout):
      nonlocal elapsed
      size = read(dest, timeout)
      elapsed = .0008
      return size

    now = time.perf_counter_ns()
    monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: elapsed))
    with monkeypatch.context() as patch:
      patch.setattr(receiver, '_read_into', pause)
      assert level5.home_idle(rx, key, kind, now+50_000_000, now, dict(last_frame=1)) == (1, 0, 0)
    assert rx.next_rx[lane] == 2 and rx.next_rx[1-lane] == 3 and set(rx.pending) == {2}
    assert receiver.rx.available == HEADER_SIZE+33 and not receiver.idle_probe
    if conflict:
      with pytest.raises(ValueError, match='Conflicting paired copy'):
        rx.drain_idle(key, kind, time.perf_counter_ns()+50_000_000)
    else:
      assert rx.drain_idle(key, kind, time.perf_counter_ns()+50_000_000) == 1
      assert not rx.pending and rx.next_rx == [3, 3]


@pytest.mark.parametrize('fault', ['none', 'conflict', 'partial'])
def test_tuned_idle_drain_preserves_deadline_and_checks_duplicate(fault):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True)
    key, kind = os.urandom(32), Msg.INFER_RESP
    for seq in (2, 3):
      level5.usb_send(c, key+b'pair\x01', kind, seq, bytes([seq]))
      assert level5.usb_receive(rx, key, kind, seq, 1) == bytes([seq])
    if fault == 'partial':
      a.sock.sendall(b'J')
      assert rx.drain_idle(key, kind, time.perf_counter_ns()+1_000_000_000) == 0
      assert rx.next_rx == [2, 4] and len(rx.pending) == 2 and b.rx.available == 1
      return
    for seq in (2, 3):
      level5.usb_send(a, key+b'pair\x00', kind, seq, b'x' if fault == 'conflict' else bytes([seq]))
    level5.usb_send(a, key, kind, 4, b'end')
    assert rx.drain_idle(key, kind, time.perf_counter_ns()) == 0 and len(rx.pending) == 2
    if fault == 'conflict':
      with pytest.raises(ValueError, match='Conflicting'):
        rx.drain_idle(key, kind, time.perf_counter_ns()+1_000_000_000)
      return
    assert rx.drain_idle(key, kind, time.perf_counter_ns()+1_000_000_000) == 2
    assert level5.usb_receive(rx, key, kind, 4, 3) == b'end'
    assert rx.summary()['copies_verified'] == 2


@pytest.mark.parametrize('conflict', [False, True])
@pytest.mark.parametrize('expired', [False, True])
def test_idle_duplicate_timeout_cannot_hide_conflict(monkeypatch, conflict, expired):
  from socket import socketpair
  import time
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import HEADER_SIZE, Msg
  from openpilot.tools.jetson.transport import base

  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 1, eager=True)
    key, kind = os.urandom(32), Msg.INFER_RESP
    level5.usb_send(c, key+b'pair\x01', kind, 2, b'ok')
    assert level5.usb_receive(rx, key, kind, 2, 2) == b'ok'
    level5.usb_send(a, key+b'pair\x00', kind, 2, b'no' if conflict else b'ok')
    level5.usb_send(a, key, kind, 3, b'end')

    # Simulate a preemption just after reading the duplicate's header.
    # Keep both the real parser and the normal final receive on local sockets.
    now = 0.
    read = b._read_into
    def pause(dest, timeout):
      nonlocal now
      count = read(dest, timeout)
      now = .000800000 if expired else .000799999
      return count

    with monkeypatch.context() as patch:
      patch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: now))
      patch.setattr(b, '_read_into', pause)
      until = time.perf_counter_ns() + 1_000_000_000
      if conflict and not expired:
        with pytest.raises(ValueError, match='Conflicting'):
          rx.drain_idle(key, kind, until)
        return
      assert rx.drain_idle(key, kind, until) == int(not expired)
    if expired:
      assert rx.next_rx == [2, 3] and set(rx.pending) == {2} and b.rx.available == HEADER_SIZE
    if conflict:
      with pytest.raises(ValueError, match='Conflicting'):
        level5.usb_receive(rx, key, kind, 3, 3)
    else:
      assert level5.usb_receive(rx, key, kind, 3, 3) == b'end'
      assert not rx.pending and rx.summary()['copies_verified'] == 1


def test_paired_duplicate_must_match_even_on_final_receipt():
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    receiver = level5.PairedUSB((b, d), 1)
    tag = os.urandom(32)
    level5.usb_send(c, tag+b'pair\x01', Msg.INFER_REQ, 2, b'first')
    assert level5.usb_receive(receiver, tag, Msg.INFER_REQ, 2, 20) == b'first'
    level5.usb_send(a, tag+b'pair\x00', Msg.INFER_REQ, 2, b'different')
    with pytest.raises(ValueError, match='Conflicting'):
      level5.usb_receive(receiver, tag, Msg.INFER_REQ, 3, 3)
    with pytest.raises(ValueError, match='Oversized'):
      level5.usb_send(receiver, tag, Msg.INFER_REQ, 2, bytes(8193))


@pytest.mark.parametrize('gap', [0, 5])
def test_paired_tcp_feedback_and_complete_drain(spec, monkeypatch, gap):
  pytest.importorskip('zstandard')
  import socket
  import numpy as np
  from concurrent.futures import ThreadPoolExecutor
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  scope = {}
  source = level5.pool_source(usb=True, balanced=True, bridge=True, paired=True, spaced=bool(gap))
  assert len(shlex.quote(source).encode()) < 130000
  exec(source, scope)
  monkeypatch.setattr(level5, 'FRAMES', 3)
  scope['FRAMES'] = 3
  frames, calls = [], []
  def run(image, packed):
    assert packed[12] == len(calls)
    calls.append(True)
    out = np.zeros(2576, np.float16)
    out[1064] = len(calls)
    return out
  with ExitStack() as stack:
    server = stack.enter_context(socket.socket())
    server.bind(('127.0.0.1', 0))
    server.listen(2)
    clients, peers = [], []
    for _ in range(2):
      clients.append(Link(stack.enter_context(socket.create_connection(server.getsockname()))))
      peers.append(Link(stack.enter_context(server.accept()[0])))
    tx, rx = level5.PairedUSB(clients, 6, gap_ms=gap), scope['PairedUSB'](peers, 6, gap_ms=gap)
    key = os.urandom(32)
    with ThreadPoolExecutor(max_workers=1) as worker, scope['usb_decode']() as restore:
      remote = worker.submit(scope['usb_serve'], rx, key, spec, run, frames, restore)
      times = level5.usb_stream(tx, key, np.zeros((6,128,256), np.uint8), lambda: None, balanced=True, bridge=True, reuse_motion=True)
      results, _ = remote.result(timeout=5)
    assert len(calls) == len(results) == len(frames) == 7
    assert rx.summary()['copies_verified'] == times['response_pair']['copies_verified'] == 6
    for stats in (rx.summary(), times['response_pair']):
      assert stats['gap_ms'] == gap and len(stats['lane_retrans']) == 2
      if gap:
        assert stats['copy_wait_range_ms'][0] >= 4.9


def test_paired_native_screen_rejects_even_one_ulp(monkeypatch):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  feeds = {'img': np.ones(1, np.uint8)}
  target = np.zeros(2576, np.float16)
  samples = {'fixed': [(feeds, target, input_digest(feeds), None)]*24}
  def build(path, profile):
    out = target.copy()
    if profile != level5.NATIVE_PROFILES[0]:
      out[0] = np.float16(.0001)
    return SimpleNamespace(run=lambda _: {'outputs': out[None]})
  monkeypatch.setattr(level5, 'native_session', build)
  chosen, scores = level5.screen_native(None, samples, {})
  assert chosen == 0 and scores[0][0] == 24 and all(row == [0, 0] for row in scores[1:])
  target[1] = np.nan
  with pytest.raises(ValueError):
    level5.screen_native(None, samples, {})


def test_paired_cli_keeps_gates_closed(monkeypatch, capsys):
  def trial(mode, **kwargs):
    assert mode == level5.USB and kwargs == dict(balanced=True, bridge=True, paired=True)
    return dict(status='usb_measured', engine_built=True, paths=dict(native_checked=dict(selected_profile=(3, 'ENABLE_BASIC'))))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-usb-paired'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'usb_paired' and report['threads']['native_checked'] == 3
  assert report['steady_frames'] == 280 and report['absolute_limit'] == .005
  assert not any(report[k] for k in ('numerical_equivalence_verified', 'driving_approved', 'production_cache_published', 'live_camera'))


def test_paired_summary_separates_latency_from_accuracy():
  def make_row(missed, peak):
    timing = dict(first_missed=True, misses=missed, skipped=missed, ms={'total': [23, 35, peak]}, p99_ms=37, request_bytes=[3000])
    return dict(usb=timing, static_original=[1], static_wide=[0], original=[42], wide=[0], original_first_window=20, wide_first_window=0)
  paths = dict(view=make_row(3, 720), view_pair=make_row(0, 41))
  result = level5.paired_comparison(paths)
  assert result['misses_delta'] == -3 and result['max_delta_ms'] == -679
  assert paths['view_pair']['sample_checks'] == dict(original_within_limit=False, steady_deadlines_met=True, first_deadline_met=False)
  paths['view_pair']['wide'] = [1]
  with pytest.raises(ValueError, match='accuracy'):
    level5.paired_comparison(paths)


@pytest.mark.parametrize('eager', [False, True])
def test_paired_late_valid_copies_are_all_checked(eager):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    receiver = level5.PairedUSB((b, d), 14, eager=eager)
    tag = os.urandom(32)
    for seq in range(2, 16):
      level5.usb_send(c, tag+b'pair\x01', Msg.INFER_REQ, seq, bytes([seq]))
      assert level5.usb_receive(receiver, tag, Msg.INFER_REQ, seq, 1) == bytes([seq])
    for seq in range(2, 16):
      level5.usb_send(a, tag+b'pair\x00', Msg.INFER_REQ, seq, bytes([seq]))
    level5.usb_send(a, tag, Msg.INFER_REQ, 16, b'end')
    assert level5.usb_receive(receiver, tag, Msg.INFER_REQ, 16, 3) == b'end'
    stats = receiver.summary()
    if eager:
      assert stats.pop('early_copies') == 0
    assert stats == dict(secondary_first=14, max_pending=14, copies_verified=14)


@pytest.mark.parametrize('bad', [1, 40, None])
def test_arm_chain_screen_includes_sixteenth_feedback(spec, monkeypatch, bad):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  base = Reference()
  calls = []
  def candidate(feeds):
    calls.append(True)
    output = base.run(feeds)
    if len(calls) == bad:
      output['outputs'][0, 1064] = .0001  # Sub-limit drift must also disqualify this session.
    return output
  monkeypatch.setattr(level5, 'arm_chain', lambda paths: SimpleNamespace(run=candidate))
  monkeypatch.setattr(level5, 'native_session', lambda *args: base)
  samples = {'fixed': [({}, np.zeros(2576, np.float16), input_digest({}), None)] * 24}
  frames = [bytes(level5.IMAGE_SIZE)]*24
  actual, proof = level5.qualify_chain(spec, [], None, samples, frames, {})
  assert len(calls) == (bad or 48)
  assert proof['photo_exact'] == (0 if bad == 1 else 15 if bad else 24)
  assert (actual is base) == bool(bad)
  assert proof['selected'] == ('native2' if bad else 'arm_chain')
  with pytest.raises(ValueError, match='recurrent controls'):
    level5.qualify_chain(spec, [], None, samples, frames[:-1], {})


def test_spaced_cli_does_not_claim_fallback_as_chain(monkeypatch, capsys):
  def trial(mode, **kwargs):
    assert mode == level5.USB and kwargs == dict(balanced=True, bridge=True, paired=True, spaced=True)
    return dict(status='usb_measured', engine_built=True, paths=dict(native_screened=dict(screen=dict(selected='native2'))))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-usb-spaced'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'usb_spaced' and report['threads']['native_screened'] == 2 and report['copy_gap_ms'] == 5
  assert report['steady_frames'] == 280 and report['absolute_limit'] == .005
  assert not any(report[k] for k in ('numerical_equivalence_verified', 'driving_approved', 'production_cache_published', 'live_camera'))


def test_spaced_requires_both_links_and_separates_resets(monkeypatch):
  with pytest.raises(ValueError, match='two streams'):
    level5.pool_source(usb=True, balanced=True, bridge=True, spaced=True)
  links = [SimpleNamespace(sock=object(), retrans=4) for _ in range(2)]
  with pytest.raises(ValueError, match='spacing'):
    level5.PairedUSB(links, 1, gap_ms=50)
  rx = level5.PairedUSB(links, 1)
  monkeypatch.setattr(level5, 'tcp_retrans', lambda lane: lane.retrans)
  assert rx.sample_lanes() == 8
  links[0].retrans += 1
  assert rx.sample_lanes() == 9 and rx.both_retrans == 0
  for link in links:
    link.retrans += 1
  assert rx.sample_lanes() == 11 and rx.both_retrans == 1
  links[0].retrans -= 1
  links[1].retrans += 1
  with pytest.raises(ValueError, match='reset'):
    rx.sample_lanes()
  counts = level5.gadget_delta(dict(tx_dropped=3, rx_errors=2), dict(tx_dropped=5, rx_errors=0))
  assert counts['tx_dropped'] == 2 and counts['rx_errors'] is None and counts['tx_throttle'] is None


def test_spaced_comparison_keeps_accuracy_and_timing_independent():
  def row():
    return dict(usb=dict(first_missed=True, misses=0, skipped=0, p99_ms=32, ms=dict(total=[26, 30, 40]), request_bytes=[4044]),
                static_original=[2], original=[8], wide=[1], static_wide=[1], original_first_window=5, wide_first_window=1)
  paths = {k: row() for k in level5.SPACED_PATHS}
  paths['view_pair']['usb'].update(misses=3, skipped=7, p99_ms=44, ms=dict(total=[27, 31, 256]))
  paths['native_screened'].update(static_original=[0], original=[0], screen=dict(first_byte_drift=16))
  diff = level5.paired_comparison(paths, spaced=True)
  assert (diff['misses_delta'], diff['skipped_delta'], diff['max_delta_ms']) == (-3, -7, -216)
  assert paths['view_spaced']['sample_checks']['steady_deadlines_met'] and not paths['view_spaced']['sample_checks']['original_within_limit']
  assert not paths['native_screened']['sample_byte_identical']
  paths['view_spaced']['wide'] = [0]
  with pytest.raises(ValueError, match='accuracy'):
    level5.paired_comparison(paths, spaced=True)


def test_native_usb_command(monkeypatch, capsys):
  def trial(mode):
    assert mode == level5.NATIVE_USB
    return dict(status='native_usb_measured', paths={'native_screened': {'screen': {'selected': 'arm_chain'}}})
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-native-usb'])
  assert level5.main() == 0
  result = json.loads(capsys.readouterr().out)
  assert result['threads'] == {'native2': 2, 'native_screened': [4, 2, 6, 2]}
  assert result['transport_only'] == ['transport_pair', 'transport_spaced']
  assert result['usb_inference_measured'] and result['absolute_limit'] == .005 and result['steady_frames'] == 280
  assert not any(result[k] for k in ('engine_built', 'gpu_inference_measured', 'production_cache_published', 'driving_approved',
                                    'numerical_equivalence_verified', 'live_camera', 'hud_concurrency_verified'))
  monkeypatch.setattr(level5, 'client', lambda mode: dict(status='aborted', phase='resident_entry'))
  assert level5.main() == 1
  failed = json.loads(capsys.readouterr().out)
  assert not failed['usb_inference_measured'] and failed['threads']['native_screened'] is None
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--test-native-usb'])
  with pytest.raises(SystemExit):
    level5.main()


def test_native_usb_guarded_deadline(monkeypatch):
  now = [0]
  child = SimpleNamespace(start=lambda: now.append(301), is_alive=lambda: False, exitcode=0, join=lambda: None)
  stopped = []
  supervisor = SimpleNamespace(available=lambda: 6210568192, RUNTIME_FLOOR=2 << 30, stop_child=stopped.append)
  monkeypatch.setattr(level5.time, 'monotonic', lambda: now[-1])
  with pytest.raises(ValueError, match='deadline'):
    level5.monitor_resident(supervisor, child, lambda: True, lambda: True, native_usb=True)
  assert stopped == [child]


def test_native_usb_no_build_source():
  src = level5.native_usb_source()
  assert len(shlex.quote(src).encode()) < 130000
  for excluded in ('def artifacts(', 'def worker(', 'def resident_trial(', 'def validate(', 'def bench_plan(', 'import tensorrt',
                   'build_serialized_network', 'def mapped_plan(', 'def client('):
    assert excluded not in src
  scope = {}
  exec(src, scope)
  assert not scope['READ_POOL_WITH_SUDO']
  assert scope['DUAL_PATHS'] == level5.NATIVE_PATHS
  assert scope['RESIDENT_MIN'] == 5632 << 20 and scope['RESIDENT_BUDGET'] == 1536 << 20


@pytest.mark.parametrize('fault', ['none', 'engine', 'floor', 'missing', 'gap', 'checksum', 'replay', 'screen', 'drift',
                                   'folded', 'folded_late', 'folded_missing', 'folded_drift',
                                   'tuned', 'tuned_rank', 'tuned_aux', 'tuned_late', 'tuned_count', 'tuned_gap', 'tuned_server_gap', 'tuned_vision',
                                   'tuned_reload', 'tuned_duplicate', 'tuned_stage', 'tuned_cpu', 'tuned_compact', 'tuned_counter',
                                   'tuned_volume', 'tuned_delta_control', 'tuned_images', 'tuned_rescue', 'tuned_wins', 'tuned_bytes',
                                   'tuned_late_peak', 'tuned_hints', 'tuned_followups', 'tuned_outq',
                                   'tuned_stem_policy', 'tuned_stem_late',
                                   'tuned_stem', 'tuned_stem_short', 'tuned_stem_false', 'tuned_stem_peak', 'tuned_stem_pin',
                                   'tuned_paced_stage', 'tuned_reply_count', 'tuned_silence', 'tuned_recheck', 'tuned_front_peak', 'tuned_front_frame',
                                   'tuned_reply_size', 'tuned_reply_wins', 'tuned_reply_frame', 'tuned_reply_time', 'tuned_reply_missing'])
def test_native_usb_report(fault):
  init = 6210568192
  monitor = dict(initial_available_bytes=init, runtime_floor_bytes=init-level5.RESIDENT_BUDGET, minimum_available_bytes=init-1000000000,
                 before_worker={'available_bytes': init}, after_worker={'available_bytes': init})
  report = dict(status='native_usb_measured', frames=281, cases=24, period_ms=50, model_sha256=level5.MODEL, engine_built=False,
                gpu_inference_measured=False, numerical_equivalence_verified=False, cpu_runtime=dict(arch='aarch64', version='1.23.2'),
                resident_memory=monitor, minimum_available_bytes=monitor['minimum_available_bytes'], paths={})
  timings = {}
  for key in level5.NATIVE_PATHS:
    stats = dict(copies_verified=280, max_pending=1, secondary_first=3, gap_ms=0 if key == 'transport_pair' else 5,
                 lane_retrans=[1, 2], both_retrans_intervals=0)
    report['paths'][key] = dict(request_pair=stats.copy(), service_ms=[8, 9, 10], output_sha256='1'*64)
    timings[key] = dict(received_sha256='1'*64, response_pair=stats, first_ms=80, first_missed=True, request_bytes=[4000, 5000, 6000],
                        first_request_bytes=102000, steady_raw=0, misses=0, skipped=0, p99_ms=40, worst_steady_frame=2,
                        ms={'total': [25, 33, 41], 'encode': [2, 3, 4], 'exchange': [18, 25, 35]},
                        worst_ms=dict(total=41, encode=2, exchange=35),
                        trace=dict(first=dict(total_ms=80), worst=dict(frame=2, total_ms=41), slowest=[], late_with_retrans=0, late_outside_service_50ms=0))
  tested = report['paths']['native_screened']
  tested.update(static_original=[0]*6, original=[0]*6, original_first_window=0,
                screen=dict(first_byte_drift=0, selected='arm_chain', fixed_exact=24, photo_exact=24, stages_ms=[[1, 2, 3]]*4))
  if fault.startswith('tuned'):
    report['paths'] = dict(zip(level5.TUNED_PATHS, list(report['paths'].values())[:2], strict=True))
    timings = dict(zip(level5.TUNED_PATHS, list(timings.values())[:2], strict=True))
    for k, v in timings.items():
      delta = 280 if k == 'native_tuned' else 0
      v.update(service_over_50ms=0, outside_service_total_ms=[9, 10, 12], compact_frames=delta, delta_replies=delta,
               paired_reply_payload_bytes=2*(280*5164-delta*500))
      for stats in (v['response_pair'], report['paths'][k]['request_pair']):
        stats.update(early_copies=5, early_aux=0, silence_copies=0, gap_ms=0)
      report['paths'][k]['image_sha256'] = v['image_sha256'] = '2'*64
      report['paths'][k]['request_pair'].update(rescue_count=1, rescue_first=1, reply_rescues=2, reply_rescue_bytes=5500, reserve_retrans=0)
      v['response_pair'].update(gap_ms=5, copy_wait_range_ms=[5.01, 5.13], rescue_count=1, rescue_bytes=512, reserve_retrans=0)
      v['response_pair'].update(reply_rescues=2, reply_rescue_first=1)
      v['slow_reserve_replies'] = [dict(frame=i, first=i == 1, service_ms=8, total_ms=20-i, missed=False) for i in (1, 2)]
    for side in (tested['request_pair'], timings['native_tuned']['response_pair']):
      side.update(ack_hints=560, quick_ack_supported=True, followups=0, recheck_copies=0, outq_copies=0, fast_outq=0)
    if fault == 'tuned_outq':
      tested['request_pair']['outq_copies'] = 1
    if fault == 'tuned_hints':
      tested['request_pair']['ack_hints'] = 559
    if fault == 'tuned_followups':
      timings['native_tuned']['response_pair']['followups'] = 1
    if fault == 'tuned_recheck':
      v['response_pair']['recheck_copies'] = 2
    if fault == 'tuned_silence':
      v['response_pair']['silence_copies'] = 2
    if fault == 'tuned_reply_frame':
      v['slow_reserve_replies'][0]['frame'] = 2
    if fault == 'tuned_reply_time':
      v['slow_reserve_replies'][0]['service_ms'] = 20
    if fault == 'tuned_reply_missing':
      v['slow_reserve_replies'].pop()
    if fault == 'tuned_reply_count':
      tested['request_pair']['reply_rescues'] = 1
    if fault == 'tuned_reply_size':
      tested['request_pair']['reply_rescue_bytes'] = 11000
    if fault == 'tuned_reply_wins':
      timings['native_tuned']['response_pair']['reply_rescue_first'] = 3
    if fault == 'tuned_images':
      timings['native_control']['image_sha256'] = '3'*64
    if fault == 'tuned_rescue':
      tested['request_pair']['rescue_count'] = 2
    if fault == 'tuned_wins':
      tested['request_pair']['rescue_first'] = 2
    if fault == 'tuned_bytes':
      timings['native_tuned']['response_pair']['rescue_bytes'] = 0
    scores = [[24, 48, 10+i, 10+i, 12+i] for i in range(len(level5.ARM_SCHEDULES))]
    tested['screen'].update(schedule_index=0, scores=scores, rematch=[], reload_score=[24, 48, 12, 12, 14],
                            paced_stage_median_ms=[[1, 1, 2, 1] for _ in scores], paced_front_p95_max_ms=[[1, 2] for _ in scores],
                            paced_late_p95_max_ms=[[2, 3] for _ in scores],
                            front_slow=[[i, ms, 2, 0, 0] for i, ms in [(2, 3), (8, 2), (12, 1)]],
                            cpu_median=[3, 1, 1, 0], slow_cpu=[[i, 2, 1, 0, 0] for i in (7, 2, 51)],
                            slow_stage_frames_ms=[[i, 1, 1, 1, 1] for i in (7, 2, 51)])
    if fault.startswith('tuned_stem'):
      report['gpu_inference_measured'] = True
      for name in ('scores', 'paced_stage_median_ms', 'paced_front_p95_max_ms', 'paced_late_p95_max_ms'):
        tested['screen'][name] = tested['screen'][name][:1]
      gpu = tested['cuda_stem'] = dict(prefix=level5.ARM_STEM[0], fixed_exact=24, graph_replay_equal=True, frames=281, ms=[.5, 1., 1.5])
      if fault == 'tuned_stem_policy':
        args = dict(tuned=True, stem=True, policy_gpu=True)
        with pytest.raises(ValueError, match='Unexpected GPU policy'):
          level5.verify_native_usb(report, timings, **args)
        evidence = dict(pin=level5.POLICY_PIN, checked=1248, graphs=2, blocks=26, frames=281, graph_replay_equal=True, ms=[1., 2., 3.])
        for bad in (dict(pin='0'*64), dict(checked=1247), dict(graphs=1), dict(blocks=22), dict(frames=280),
                    dict(ms=[1, 2, 4]), dict(graph_replay_equal=False)):
          tested['cuda_policy'] = evidence | bad
          with pytest.raises(ValueError, match='GPU policy'):
            level5.verify_native_usb(report, timings, **args)
        tested['cuda_policy'] = evidence
        with pytest.raises(ValueError, match='Unexpected GPU policy'):
          level5.verify_native_usb(report, timings, tuned=True, stem=True)
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        args['front_gpu'] = True
        with pytest.raises(ValueError, match='Unexpected GPU front'):
          level5.verify_native_usb(report, timings, **args)
        front = dict(pin=level5.FRONT_PIN, checked=72, activations=3, frames=281, transfer_bytes=524288)
        tested['request_pair']['front_rescues'] = 1
        for bad in (dict(pin='0'*64), dict(checked=71), dict(activations=2), dict(frames=280), dict(transfer_bytes=2097152)):
          tested['cuda_front'] = front | bad
          with pytest.raises(ValueError, match='Invalid GPU front'):
            level5.verify_native_usb(report, timings, **args)
        tested['cuda_front'] = front
        for invalid in (True, -1, 3, None):
          tested['request_pair']['front_rescues'] = invalid
          with pytest.raises(ValueError, match='front reply count'):
            level5.verify_native_usb(report, timings, **args)
        tested['request_pair']['front_rescues'] = 1
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        args['bundle'] = True
        with pytest.raises(ValueError, match='Unexpected GPU bundle'):
          level5.verify_native_usb(report, timings, **args)
        tested['request_pair']['partial_acks'] = 12
        bundle = dict(pin=level5.BUNDLE_PIN, graphs=2, checked=384, frames=281, blocks=8, ms=[.1, .2, .3], graph_replay_equal=True)
        for bad in (dict(pin='0'*64), dict(checked=383), dict(graphs=1), dict(blocks=7), dict(frames=280),
                    dict(ms=[.1, .2, 100]), dict(ms=[.1, .3, .2]), dict(graph_replay_equal=False)):
          tested['cuda_bundle'] = bundle | bad
          with pytest.raises(ValueError, match='GPU bundle'):
            level5.verify_native_usb(report, timings, **args)
        tested['cuda_bundle'] = bundle
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        for invalid in (-1, True, 280):
          tested['request_pair']['partial_acks'] = invalid
          with pytest.raises(ValueError, match='partial ACK'):
            level5.verify_native_usb(report, timings, **args)
        tested['request_pair']['partial_acks'] = 0
        args['middle'] = True
        with pytest.raises(ValueError, match='Unexpected GPU middle'):
          level5.verify_native_usb(report, timings, **args)
        mid = dict(pin=level5.MIDDLE_PIN, checked=192, convs=18, frames=281, graph_replay_equal=True)
        for bad in (dict(pin='0'*64), dict(checked=191), dict(convs=17), dict(frames=280), dict(graph_replay_equal=False)):
          tested['cuda_middle'] = mid | bad
          with pytest.raises(ValueError, match='GPU middle'):
            level5.verify_native_usb(report, timings, **args)
        tested['cuda_middle'] = mid
        timings['native_tuned'].update(reflected_first=False, verified_predictions=0)
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        for bad in (True, -1, 280):
          timings['native_tuned']['verified_predictions'] = bad
          with pytest.raises(ValueError, match='encoder evidence'):
            level5.verify_native_usb(report, timings, **args)
        args['fused'] = True
        with pytest.raises(ValueError, match='GPU bundle'):
          level5.verify_native_usb(report, timings, **args)
        tested['cuda_bundle']['graphs'] = 1
        timings['native_tuned'].update(verified_predictions=0, first_encode_ms=3.5)
        for bad in (None, [51000], [51000, 51001], [50990, 51010], [True, 101999]):
          timings['native_tuned']['first_lanes'] = bad
          with pytest.raises(ValueError, match='split evidence'):
            level5.verify_native_usb(report, timings, **args)
        timings['native_tuned']['first_lanes'] = [51000, 51000]
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        assert not tested['sample_20hz_exact']
        return
      if fault == 'tuned_stem_late':
        args = dict(tuned=True, stem=True, late_gpu=True)
        with pytest.raises(ValueError, match='Unexpected GPU projections'):
          level5.verify_native_usb(report, timings, **args)
        evidence = dict(pin=level5.LATE_PIN, checked=384, blocks=8, frames=281, graph_replay_equal=True, ms=[1., 2., 3.])
        for bad in (dict(pin='0'*64), dict(checked=383), dict(blocks=7), dict(frames=280), dict(ms=[1, 2, 4]), dict(graph_replay_equal=False)):
          tested['cuda_late'] = evidence | bad
          with pytest.raises(ValueError, match='GPU projection'):
            level5.verify_native_usb(report, timings, **args)
        tested['cuda_late'] = evidence
        with pytest.raises(ValueError, match='Unexpected GPU projections'):
          level5.verify_native_usb(report, timings, tuned=True, stem=True)
        assert level5.verify_native_usb(report, timings, **args)['gpu_inference_measured']
        return
      if fault == 'tuned_stem':
        with pytest.raises(ValueError):
          level5.verify_native_usb(report, timings, tuned=True)
        result = level5.verify_native_usb(report, timings, tuned=True, stem=True)
        assert result['gpu_inference_measured'] and len(result['vision_profiles']) == 1 and not tested['sample_20hz_exact']
        return
      if fault == 'tuned_stem_short':
        gpu['frames'] -= 1
      if fault == 'tuned_stem_false':
        gpu['graph_replay_equal'] = False
      if fault == 'tuned_stem_peak':
        gpu['ms'][-1] = 3.1
      if fault == 'tuned_stem_pin':
        gpu['prefix'] = '0'*64
      with pytest.raises(ValueError, match='GPU stem'):
        level5.verify_native_usb(report, timings, tuned=True, stem=True)
      return
    if fault == 'tuned_late_peak':
      tested['screen']['paced_late_p95_max_ms'][2] = [1, 3]
    if fault == 'tuned_front_peak':
      tested['screen']['paced_front_p95_max_ms'][2] = [2, 1]
    if fault == 'tuned_front_frame':
      tested['screen']['front_slow'][1][0] = 2
    if fault == 'tuned_paced_stage':
      tested['screen']['paced_stage_median_ms'][0] = None
    if fault == 'tuned_cpu':
      tested['screen']['slow_cpu'][0][0] = 4
    if fault == 'tuned_counter':
      tested['screen']['slow_cpu'][0][3] = -1
    if fault == 'tuned_compact':
      timings['native_tuned']['compact_frames'] = 281
    if fault == 'tuned_delta_control':
      timings['native_control'].update(delta_replies=1, paired_reply_payload_bytes=2*(280*5164-100))
    if fault == 'tuned_volume':
      timings['native_tuned']['paired_reply_payload_bytes'] = 2*280*5164
    if fault == 'tuned_vision':
      scores[2][2:] = [9, 9, 11]
      tested['screen'].update(schedule_index=2, rematch=[scores[0], scores[2]], reload_score=scores[2])
      result = level5.verify_native_usb(report, timings, tuned=True)
      assert result['folded_casts'] == 46 and result['vision_profiles'][2][12:] == ((), (1, 2), 9, 8, False, (True, 0), 0)
      return
    if fault == 'tuned_reload':
      tested['screen']['reload_score'][1] = 47
    if fault == 'tuned_duplicate':
      tested['screen']['slow_stage_frames_ms'][0][0] = 2
    if fault == 'tuned_stage':
      tested['screen']['slow_stage_frames_ms'][0][-1] = 7
    if fault == 'tuned_gap':
      timings['native_tuned']['response_pair']['copy_wait_range_ms'] = [0, 1]
    if fault == 'tuned_server_gap':
      tested['request_pair']['gap_ms'] = 5
    if fault == 'tuned':
      result = level5.verify_native_usb(report, timings, tuned=True)
      assert result['folded_casts'] == 46 and not tested['sample_20hz_exact']
      assert tested['sample_byte_identical'] and all(p['inference_executed'] for p in report['paths'].values())
      return
    if fault == 'tuned_aux':
      timings['native_tuned']['response_pair']['early_aux'] = 1
    if fault == 'tuned_rank':
      tested['screen']['schedule_index'] = 1
    if fault == 'tuned_late':
      timings['native_tuned']['first_ms'] = timings['native_tuned']['trace']['first']['total_ms'] = 700
    if fault == 'tuned_count':
      timings['native_tuned']['service_over_50ms'] = 1
    with pytest.raises(ValueError):
      level5.verify_native_usb(report, timings, tuned=True)
    return
  if fault.startswith('folded'):
    from copy import deepcopy
    for key in level5.NATIVE_PATHS[2:]:
      del report['paths'][key], timings[key]
    eager = report['paths']['native_eager'] = deepcopy(tested)
    data = timings['native_eager'] = deepcopy(timings['native_screened'])
    for stats in (eager['request_pair'], data['response_pair']):
      stats.update(early_copies=3, gap_ms=0)
    if fault == 'folded_missing':
      del eager['request_pair']['early_copies']
      with pytest.raises(ValueError, match='eager'):
        level5.verify_native_usb(report, timings, folded=True)
      return
    if fault != 'folded_late':
      data.update(first_ms=40, first_missed=False)
      data['trace']['first']['total_ms'] = 40
    if fault == 'folded_drift':
      eager['screen']['first_byte_drift'] = 281
      eager['output_sha256'] = data['received_sha256'] = '2'*64
    result = level5.verify_native_usb(report, timings, folded=True)
    assert eager['inference_executed'] and result['folded_casts'] == 224
    assert eager['sample_20hz_exact'] is (fault == 'folded')
    assert not tested['sample_20hz_exact']
    return
  if fault == 'none':
    result = level5.verify_native_usb(report, timings)
    assert result['paths']['native_screened']['sample_byte_identical']
    assert result['paths']['native2']['inference_executed']
    for key in ('transport_pair', 'transport_spaced'):
      assert not result['paths'][key]['inference_executed'] and 'original_within_limit' not in result['paths'][key]
    return
  if fault == 'engine':
    report['engine_built'] = True
  if fault == 'floor':
    monitor['runtime_floor_bytes'] -= 1
  if fault == 'missing':
    timings.pop('transport_spaced')
  if fault == 'gap':
    timings['transport_pair']['response_pair']['gap_ms'] = 5
  if fault == 'checksum':
    timings['native_screened']['received_sha256'] = '2'*64
  if fault == 'replay':
    report['paths']['transport_pair']['output_sha256'] = timings['transport_pair']['received_sha256'] = '2'*64
  if fault == 'screen':
    tested['screen']['photo_exact'] = 15
  if fault == 'drift':
    tested['screen']['first_byte_drift'] = 16
  with pytest.raises(ValueError):
    level5.verify_native_usb(report, timings)


def test_folded_source_and_command(monkeypatch, capsys):
  scope = {}
  src = level5.native_usb_source(folded=True)
  exec(src, scope)
  assert scope['NATIVE_PATHS'] == scope['DUAL_PATHS'] == level5.FOLDED_PATHS
  assert 'import tensorrt' not in src and len(shlex.quote(src).encode()) < 130000
  assert sum(n for n, _ in scope['FOLDED_PARTS']) == 224
  with pytest.raises(ValueError, match='Changed ARM source'):
    scope['fold_arm_constants'](b'changed', 0)

  def client(mode, **kwargs):
    assert mode == level5.NATIVE_USB and kwargs == {'folded': True}
    return dict(status='native_usb_measured', paths={'native_screened': {'screen': {'selected': 'arm_chain'}}})
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-native-folded'])
  assert not level5.main()
  data = json.loads(capsys.readouterr().out)
  assert data['trial'] == 'native_folded' and data['transport_only'] == []
  assert data['copy_gap_ms'] == {'native2': 5, 'native_screened': 5, 'native_eager': 0}
  assert data['threads']['native_eager'] == [4, 2, 6, 2]
  assert not any(data[k] for k in ('driving_approved', 'production_cache_published', 'engine_built', 'gpu_inference_measured',
                                    'numerical_equivalence_verified', 'hud_concurrency_verified'))
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--test-native-folded'])
  with pytest.raises(SystemExit):
    level5.main()


@pytest.mark.parametrize('lane', [0, 1])
@pytest.mark.parametrize('case', ['match', 'conflict', 'fragment', 'timeout', 'late'])
def test_eager_reserve_checks_ready_requests_before_prediction(monkeypatch, lane, case):
  from socket import MSG_PEEK, socketpair
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport import base

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b, c, d, e, f = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True, reserve=f, receive_reserve=True, duplex=True, recovery=True)
    key, kind, body = os.urandom(32), Msg.INFER_REQ, b'first'
    level5.usb_send(e, key+b'reserve', kind, 1, (2).to_bytes(4, 'little')+body)
    for j, sender in enumerate((a, c)):
      payload = b'wrong' if j == lane and case == 'conflict' else body
      level5.usb_send(sender, key+b'pair'+bytes([j]), kind, 2, payload)
      if j == lane and case == 'fragment':
        packet = rx.links[j].sock.recv(4096)
        sender.sock.sendall(packet[:1])
      else:
        # A new request may already follow the duplicate on this lane.
        level5.usb_send(sender, key+b'pair'+bytes([j]), kind, 3, b'next')
    assert rx.next_frame == 2
    target = rx.links[lane]
    receive = target.recv
    calls = []
    now = 0.

    def checked(timeout):
      nonlocal now
      calls.append(timeout)
      if case == 'timeout':
        raise base.LinkTimeout('preempted with a complete duplicate queued')
      result = receive(timeout=timeout)
      if case == 'late':
        now = .0005
      return result

    with monkeypatch.context() as patch:
      patch.setattr(target, 'recv', checked)
      patch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now))
      patch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: now))
      if case in ('conflict', 'timeout', 'late'):
        reason = {'conflict': 'Conflicting paired copy', 'timeout': 'Unverified paired copy', 'late': 'Paired USB receive expired'}
        with pytest.raises(ValueError, match=reason[case]):
          rx.paired_receive(key, kind, 2, len(body), until=.0005)
        assert calls == [.0005]
        return
      assert rx.paired_receive(key, kind, 2, len(body), until=.0005) == body
    assert rx.rescue_first == 1 and rx.early_copies == 0 and rx.next_frame == 3
    assert rx.next_rx[1-lane] == 3 and rx.links[1-lane].sock.recv(1, MSG_PEEK) == b'J'
    if case == 'fragment':
      assert not calls and rx.next_rx[lane] == 2 and set(rx.pending) == {2}
      assert target.sock.recv(1, MSG_PEEK) == packet[:1]
      (a, c)[lane].sock.sendall(packet[1:])
      level5.usb_send((a, c)[lane], key+b'pair'+bytes([lane]), kind, 3, b'next')
    else:
      assert calls == [.0005] and rx.next_rx == [3, 3] and not rx.pending
    assert rx.paired_receive(key, kind, 3, len(body)) == b'next'


@pytest.mark.parametrize('reserve_first', [False, True])
@pytest.mark.parametrize('buffered', [0, 1, 32])
def test_eager_short_request_is_not_a_fragment(monkeypatch, reserve_first, buffered):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport import base

  with ExitStack() as stack:
    a, b, c, d, e, f = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 1, eager=True, reserve=f, receive_reserve=True, duplex=True, recovery=True)
    rx.three_way = True
    key, kind = os.urandom(32), Msg.INFER_REQ
    if reserve_first:
      level5.usb_send(e, key+b'reserve', kind, 1, (2).to_bytes(4, 'little')+b'first')
    else:
      level5.usb_send(a, key+b'pair\x00', kind, 2, b'first')
    level5.usb_send(c, key+b'pair\x01', kind, 2, b'xx')
    if buffered:
      d.rx.writable()[:buffered] = d.sock.recv(buffered)
      d.rx.committed(buffered)
    monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: 0.))
    with pytest.raises(ValueError, match='Conflicting paired copy'):
      rx.paired_receive(key, kind, 2, 5)


@pytest.mark.parametrize('prefix', [0, 1, 20, None, 'fragment'])
@pytest.mark.parametrize('second', [b'one', b'two'])
def test_eager_timeout_never_returns_while_complete_duplicate_is_unverified(monkeypatch, prefix, second):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkTimeout
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    key, kind = os.urandom(32), Msg.INFER_REQ
    rx = level5.PairedUSB((b, d), 1, eager=True)
    level5.usb_send(a, key+b'pair\x00', kind, 2, b'one')
    calls, deferred = [], []
    receive, duplicate = b.recv, d.recv

    def primary(timeout):
      # Establish which lane won before injecting the duplicate timeout.
      message = receive(timeout=timeout)
      level5.usb_send(c, key+b'pair\x01', kind, 2, second)
      if prefix == 'fragment':
        packet = d.sock.recv(4096)
        c.sock.sendall(packet[:1])
        deferred.append(packet[1:])
      elif prefix:
        d._fill(prefix, timeout)
      return message

    if prefix is None:
      def unavailable(*_):
        raise OSError
      monkeypatch.setattr(level5.fcntl, 'ioctl', unavailable)

    def preempted(timeout):
      calls.append(timeout)
      raise LinkTimeout('preempted before duplicate verification')

    monkeypatch.setattr(b, 'recv', primary)
    monkeypatch.setattr(d, 'recv', preempted)
    if prefix == 'fragment':
      import time
      assert level5.usb_receive(rx, key, kind, 2, 3) == b'one'
      assert calls == [.0008] and rx.early_copies == 0 and 2 in rx.pending
      monkeypatch.setattr(d, 'recv', duplicate)
      c.sock.sendall(deferred.pop())
      until = time.perf_counter_ns() + 100_000_000
      if second == b'one':
        assert rx.drain_idle(key, kind, until) == 1 and not rx.pending
      else:
        with pytest.raises(ValueError, match='Conflicting paired copy'):
          rx.drain_idle(key, kind, until)
      return
    with pytest.raises(ValueError, match='Unverified paired copy'):
      level5.usb_receive(rx, key, kind, 2, 3)
    assert calls == [.0008] and rx.early_copies == 0 and 2 in rx.pending
    assert d.rx.available == (prefix or 0) and rx.next_rx == [3, 2]


@pytest.mark.parametrize('conflict', [False, True])
def test_eager_authenticates_both_ready_copies(conflict):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    tag = os.urandom(32)
    rx = level5.PairedUSB((b, d), 1, eager=True)
    level5.usb_send(a, tag+b'pair\x00', Msg.INFER_REQ, 2, b'one')
    level5.usb_send(c, tag+b'pair\x01', Msg.INFER_REQ, 2, b'two' if conflict else b'one')
    if conflict:
      with pytest.raises(ValueError, match='Conflicting'):
        level5.usb_receive(rx, tag, Msg.INFER_REQ, 2, 3)
      return
    assert level5.usb_receive(rx, tag, Msg.INFER_REQ, 2, 3) == b'one'
    assert not rx.pending and rx.summary()['early_copies'] == 1


@pytest.mark.parametrize('folded', [False, True])
def test_only_folded_output_session_disables_prepacking(monkeypatch, folded):
  options = []
  weights = {str(i): None for i in range(43)}
  class Options:
    def add_session_config_entry(self, key, value):
      setattr(self, key, value)

  def create(path, sess_options, providers):
    options.append(sess_options)
    count = 2 if path in ('p0', 'p2') else 1
    class Session:
      def get_inputs(self):
        return [SimpleNamespace(name=k) for k in [*range(5), *weights]] if path == '3' else []
      def get_outputs(self):
        return [SimpleNamespace(name='outputs')]*count
      def get_providers(self):
        return providers
    return Session()

  module = SimpleNamespace(__version__='1.23.2', SessionOptions=Options, InferenceSession=create,
                           GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL=0))
  monkeypatch.setitem(sys.modules, 'onnxruntime', module)
  level5.arm_chain(range(4), folded=folded)
  module.ExecutionMode = SimpleNamespace(ORT_PARALLEL=1)
  assert [getattr(o, 'session.disable_prepacking', None) for o in options] == [None, None, None, '1' if folded else None]
  assert [o.intra_op_num_threads for o in options] == [4, 2, 6, 2]
  class FakeBinding:
    def __init__(self, session):
      self.io = SimpleNamespace(bind_cpu_input=lambda *args: None)
  monkeypatch.setattr(level5, 'BoundCPU', FakeBinding)
  for schedule in level5.ARM_SCHEDULES:
    options.clear()
    split = schedule[2]
    heads, inter, active, late = schedule[3:7]
    final = (3, weights) if schedule[9] else 3
    stem = schedule[11]
    level5.arm_chain([('s0', 's1') if stem else 0, ('p0', 'p1', 'p2', 'p3') if split else 1, ('l0', 'l1') if late else 2, final], schedule=schedule)
    middle = [6, 2, 6, 2] if split else [2]
    widths, spins = zip(*(late or [(6, schedule[16])]), strict=True)
    assert [o.intra_op_num_threads for o in options] == [*([stem[0]] if stem else []), 4, *middle, *widths, heads]
    assert [o.inter_op_num_threads for o in options] == [1]*(len(options)-1)+[inter]
    assert all(not hasattr(o, 'execution_mode') for o in options[:-1])
    assert getattr(options[-1], 'execution_mode', None) == (1 if inter > 1 else None)
    assert getattr(options[-1], 'session.inter_op.allow_spinning', None) == ('0' if inter > 1 else None)
    front_spin, block_base = schedule[17]
    assert getattr(options[0], 'session.dynamic_block_base', None) == (str(block_base) if block_base else None)
    for i, o in enumerate(options[1:], 1):
      base = schedule[18] if i == len(options)-2 else 0
      assert getattr(o, 'session.dynamic_block_base', None) == (str(base) if base else None)
    expected = [*([stem[1]] if stem else []), front_spin, *[schedule[10]]*len(middle), *spins, active]
    for o, spin in zip(options, expected, strict=True):
      assert getattr(o, 'session.intra_op.allow_spinning') == str(int(spin))
      assert getattr(o, 'session.force_spinning_stop', None) == ('1' if spin else None)
      assert not hasattr(o, 'session.disable_prepacking')


@pytest.mark.parametrize('corrupt', [None, 'p0', 'l0'])
def test_tuned_split_preserves_residual_branches(monkeypatch, corrupt):
  import numpy as np
  class Options:
    def add_session_config_entry(self, key, value):
      pass
  routes = {'first': ('x', 'a'), 'p0': ('a', 'bc'), 'p1': ('bc', 'd'), 'p2': ('d', 'ef'),
            'p3': ('ef', 'g'), 'l0': ('g', ['mid']), 'l1': (['mid'], 'h'), 'heads': ('h', ['outputs'])}
  def create(path, sess_options, providers):
    names, outs = routes[path]
    def run(outputs, feeds):
      assert outputs == list(outs) and list(feeds) == list(names)
      total = sum(feeds.values())
      if path == corrupt:
        return [total]*(len(outs)-1) + [np.array(np.inf)]
      return [total+i for i in range(len(outs))]
    session = type('Session', (), {})()
    session.get_providers = lambda: providers
    session.get_inputs = lambda: [SimpleNamespace(name=n) for n in names]
    session.get_outputs = lambda: [SimpleNamespace(name=n) for n in outs]
    session.run = run
    return session
  module = SimpleNamespace(__version__='1.23.2', SessionOptions=Options, InferenceSession=create,
                           GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL=0))
  monkeypatch.setitem(sys.modules, 'onnxruntime', module)
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  scope['BoundCPU'] = lambda session: SimpleNamespace(run=lambda feeds: session.run([out.name for out in session.get_outputs()], feeds))
  paths = ['first', ['p0', 'p1', 'p2', 'p3'], ['l0', 'l1'], 'heads']
  chain = scope['arm_chain'](paths, schedule=level5.ARM_SCHEDULES[4])
  if corrupt:
    with pytest.raises(ValueError, match='Invalid ARM intermediate'):
      chain.run({'x': np.array(1.)})
  else:
    assert [chain.run({'x': np.array(v)})['outputs'] for v in (1., 2.)] == [7., 11.]
    assert [len(row) for row in chain.durations] == [2]*4
    assert len(chain.front_cpu) == 2 and all(len(row) == 3 and min(row) >= 0 for row in chain.front_cpu)
  with pytest.raises(ValueError, match='stem source'):
    scope['split_stem'](b'untrusted', None)
  with pytest.raises(ValueError, match='middle vision source'):
    scope['split_middle'](b'untrusted', None)
  with pytest.raises(ValueError, match='late vision source'):
    scope['split_late'](b'untrusted', None)
  with pytest.raises(ValueError):
    scope['arm_chain']([*paths[:2], ['l0'], 'heads'], schedule=level5.ARM_SCHEDULES[4])


def test_tuned_widened_half_cubes_and_bound_buffers():
  import numpy as np
  onnx = pytest.importorskip('onnx')
  ort = pytest.importorskip('onnxruntime')
  h = onnx.helper
  def desc(name):
    return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [65536])
  graph = h.make_graph([h.make_node('Pow', ['x', 'power'], ['ref']), h.make_node('Mul', ['x', 'x'], ['square']),
                        h.make_node('Mul', ['square', 'x'], ['cube'])], 'test', [desc('x')], [desc('ref'), desc('cube')],
                       [onnx.numpy_helper.from_array(np.array(3., np.float32), 'power')])
  model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid('', 17)])
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 2
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  session = ort.InferenceSession(model.SerializeToString(), opts, providers=['CPUExecutionProvider'])
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with pytest.raises(ValueError, match='cube source'):
    scope['vision_cubes'](model.SerializeToString())
  runner = scope['BoundCPU'](session)
  half = np.arange(65536, dtype=np.uint16).view(np.float16)
  half[~np.isfinite(half)] = 0
  data = half.astype(np.float32)
  ref, cube = runner.run({'x': data})
  assert ref.tobytes() == cube.tobytes() == session.run(['ref'], {'x': data})[0].tobytes()
  # Reuse buffers across different feeds and repeated writes to a noncontiguous input.
  other = data[::-1]
  for view in (other, other, data):
    view[0] = 2 if view[0] != 2 else -3
    a, b = runner.run({'x': view})
    assert a is ref and b is cube and a[0] == b[0] == view[0]**3
  with pytest.raises(ValueError, match='Unexpected bound tensor'):
    bad = SimpleNamespace(type='tensor(float)', shape=[1, 999999])
    scope['BoundCPU'](SimpleNamespace(io_binding=lambda: None, get_outputs=lambda: [bad]))


def test_tuned_pixel_table_and_shape_guards():
  import numpy as np
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  lookup = scope['pixel_normalizer']()
  image = np.broadcast_to(np.arange(256, dtype=np.uint8), (1, 12, 128, 256)).copy()
  big = 255-image
  for src, other in ((image, big), (big, image)):
    expected = (np.concatenate((src, other), axis=1).astype(np.float16).astype(np.float32)-127.5)/63.75
    actual = lookup({'img': src, 'big_img': other})
    assert actual.dtype == np.float32 and actual.tobytes() == expected.tobytes()
  for bad in (image[:, :1], image.astype(np.int16)):
    with pytest.raises(ValueError, match='raw vision'):
      lookup({'img': bad, 'big_img': image})
  for key in level5.VISION_PINS:
    with pytest.raises(ValueError, match='vision source'):
      scope['vision_variant'](b'changed', *key)


def test_fold_constants_preserves_mask_and_dynamic_cast(monkeypatch):
  import hashlib
  import numpy as np
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  original = np.array([1.5, -0., .25], np.float16)
  mask = nh.from_array(np.array(-np.inf, np.float16), 'policy/val_51')
  def cast(src, dst):
    return h.make_node('Cast', [src], [dst], to=T.FLOAT)

  def encode(folded):
    weight = nh.from_array(original.astype(np.float32), 'w32') if folded else nh.from_array(original, 'w')
    nodes = [] if folded else [cast('w', 'w32')]
    nodes += [cast('policy/val_51', 'mask'), cast('x', 'x32'), h.make_node('Add', ['x32', 'w32'], ['y'])]
    graph = h.make_graph(nodes, 'test', [h.make_tensor_value_info('x', T.FLOAT16, [3])],
                         [h.make_tensor_value_info('y', T.FLOAT, [3])], [weight, mask])
    return h.make_model(graph, opset_imports=[h.make_opsetid('', 20)]).SerializeToString()

  raw, expected = encode(False), encode(True)
  monkeypatch.setattr(level5, 'ARM_CHAIN', [('test', 2, hashlib.sha256(raw).hexdigest())])
  monkeypatch.setattr(level5, 'FOLDED_PARTS', [(1, hashlib.sha256(expected).hexdigest())])
  assert level5.fold_arm_constants(raw, 0) == expected
  monkeypatch.setattr(level5, 'FOLDED_PARTS', [(1, '0'*64)])
  with pytest.raises(ValueError, match='Changed folded ARM'):
    level5.fold_arm_constants(raw, 0)


def test_tuned_command_and_source(monkeypatch, capsys):
  scope = {}
  source = level5.native_usb_source(tuned=True)
  exec(source, scope)
  assert scope['NATIVE_PATHS'] == scope['DUAL_PATHS'] == ('native_control', 'native_tuned')
  assert 'import tensorrt' not in source and len(shlex.quote(source).encode()) < 130000
  for name in scope['NATIVE_PATHS']:
    assert scope['PairedUSB'].options(name, True) == dict(gap_ms=0, eager=True, recovery=name == 'native_tuned')
    assert level5.PairedUSB.options(name, True, request=True) == dict(gap_ms=5, eager=True, recovery=name == 'native_tuned')
  with pytest.raises(ValueError, match='Conflicting'):
    level5.native_usb_source(tuned=True, folded=True)

  def client(mode, **options):
    assert mode == level5.NATIVE_USB and options == {'tuned': True}
    return dict(status='native_usb_measured', paths={'native_tuned': {'screen': {'schedule_index': 4}}})
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-native-tuned'])
  assert level5.main() == 0
  result = json.loads(capsys.readouterr().out)
  assert result['trial'] == 'native_tuned' and result['run_spin'] == [True, True, [False, True], False]
  assert result['widened_cubes'] == 0 and result['cpu_binding'] is True
  assert result['policy_bound_casts'] == result['policy_bound_bytes'] == 0
  assert result['reply_check_ms'] == 7 and result['reserve_wait_ms'] == 2
  assert level5.schedule_details(0)['policy_bound_casts'] == 43
  assert level5.schedule_details(0)['run_spin'] == [True, True, False, False]
  assert [level5.schedule_details(i)['nhwc_convs'] for i in range(8)] == [0]*8
  assert [level5.schedule_details(i)['depthwise_groups'] for i in range(8)] == [3, 3, 3, 3, 0, 3, 3, 3]
  assert [level5.schedule_details(i)['policy_tail_rows'] for i in range(8)] == [9]*8
  assert [level5.schedule_details(i)['projection_blocks'] for i in range(8)] == [0, 0, 8, 0, 0, 0, 0, 0]
  assert [level5.schedule_details(i)['front_block_base'] for i in range(8)] == [0, 0, 0, 2, 0, 1, 0, 2]
  assert [level5.schedule_details(i)['run_spin'][0] for i in range(8)] == [True]*8
  assert [level5.schedule_details(i)['projected_convs'] for i in range(8)] == [0, 0, 6, 0, 0, 0, 0, 0]
  assert [level5.schedule_details(i)['threads'][2] for i in (1, 2, 6, 7)] == [[6, 4], [6, 4], 6, 6]
  assert [level5.schedule_details(i)['late_block_base'] for i in range(8)] == [0]*6+[1, 1]
  assert result['late_block_base'] == 0 and result['recheck_ms'] == 16
  assert result['front_block_base'] == 0 and result['followup_ms'] == 12
  assert result['projection_blocks'] == 0
  assert (result['request_silence_ms'], result['next_request_ms'], result['reply_silence_ms']) == (110, 120, 15)
  with pytest.raises(ValueError, match='projection source'):
    scope['late_projections'](b'wrong', 8)
  assert result['policy_tail_rows'] == 9
  with pytest.raises(ValueError, match='tail source'):
    scope['policy_tail'](b'untrusted', 2)
  assert result['nhwc_convs'] == 0 and result['rescued_check_ms'] == 2 and result['late_check_ms'] == 12
  with pytest.raises(ValueError, match='NHWC source'):
    scope['arm_nhwc'](b'untrusted')
  assert level5.schedule_details(5)['policy_bound_bytes'] == 92649472
  assert level5.schedule_details(5)['run_spin'] == [True, True, False, False]
  with pytest.raises(ValueError, match='policy source'):
    scope['policy_bindings'](b'wrong')
  assert result['threads']['native_tuned'] == [4, [6, 2, 6, 2], [6, 4], 4] and result['head_inter_op'] == 1
  assert result['input_path'] == 'u8' and result['binary_adds'] == 0
  assert result['outage_limit_ms'] == 250 and result['absolute_limit'] == .005 and result['steady_frames'] == 280
  assert not any(result[k] for k in ('driving_approved', 'engine_built', 'numerical_equivalence_verified', 'live_camera',
                                     'hud_concurrency_verified', 'production_cache_published', 'gpu_inference_measured'))
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--test-native-tuned'])
  with pytest.raises(SystemExit):
    level5.main()


@pytest.mark.parametrize('bad', [[], [[24, 24, 1]], [[24, 47, 0, 1, 1]], [[0, 1, 0, 0, 0]], [[24, 48, float('nan'), 1, 1]],
                                 [[24, 48, 1, 0, 1]], [[24, 48, 2, 1, 1]], [[24, 48, 1, 1, float('inf')]]])
def test_schedule_rejects_missing_or_inexact_scores(bad):
  with pytest.raises(ValueError):
    level5.select_schedule(bad * len(level5.ARM_SCHEDULES))


def test_schedule_prefers_lower_peak_only_within_one_ms():
  scores = [[24, 48, 55, 55, 93], [24, 48, 55, 56, 60], [24, 48, 55, 56.01, 57]]
  scores += [[24, 47, 0, 0, 0]]*(len(level5.ARM_SCHEDULES)-len(scores))
  assert level5.select_schedule(scores) == 1
  assert level5.read_schedule(json.dumps(dict(scores=scores, rematch=scores[:2])).encode())['schedule_index'] == 1
  scores[0][-1] = 60
  assert level5.select_schedule(scores) == 0


@pytest.mark.parametrize('reload_drift', [False, True])
def test_schedule_rechecks_fastest_exact_chain(monkeypatch, reload_drift):
  order = []
  def qualify(*args, schedule, targets):
    assert args[1] == 'vision'
    order.append(schedule)
    i = level5.ARM_SCHEDULES.index(schedule)
    if i == 1:
      return None, dict(fixed_exact=24, photo_exact=15)
    return SimpleNamespace(index=i, durations=[[777]*48+[i+1]*24]*4), dict(fixed_exact=24, photo_exact=24, selected='arm_chain', busy_ms=[i+1]*24)

  def paced(spec, session, frames, expected):
    if session.index == 2 or (reload_drift and len(order) > len(level5.ARM_SCHEDULES)):
      return [1]*23
    return [abs(session.index-4)*3+4]*24
  monkeypatch.setattr(level5, 'qualify_chain', qualify)
  monkeypatch.setattr(level5, 'paced_profile', paced)
  args = (None, dict.fromkeys(level5.ARM_SCHEDULES, 'vision'), None, {}, [], {}, [])
  if reload_drift:
    with pytest.raises(ValueError, match='after reload'):
      level5.tune_chain(*args)
    return
  _, screen = level5.tune_chain(*args)
  assert screen['scores'][1] == [24, 15, 0, 0, 0] and screen['scores'][2] == [24, 47, 0, 0, 0]
  assert screen['paced_stage_median_ms'][1:4] == [None, None, [4]*4]
  assert screen['paced_late_p95_max_ms'][1:4] == [None, None, [4, 4]]
  assert screen['scores'][4] == screen['reload_score'] == [24, 48, 5, 4, 5]
  assert screen['schedule_index'] == 4 and order == [*level5.ARM_SCHEDULES, level5.ARM_SCHEDULES[0], level5.ARM_SCHEDULES[4]]
  assert screen['rematch'] == [screen['scores'][0], screen['scores'][4]]


def test_paced_profile_independent_feedback_and_no_catchup(spec, monkeypatch):
  import numpy as np
  now = [0]
  starts = []
  def run(image, packed):
    i = len(starts)
    starts.append(now[0])
    assert packed[12] == i
    now[0] += (120 if i == 1 else 30)*1_000_000
    out = np.zeros(2576, np.float16)
    out[1064] = i+1
    return out
  def sleep(t):
    now[0] += round(t*1e9)
  monkeypatch.setattr(level5, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0], sleep=sleep))
  monkeypatch.setattr(level5, 'usb_runner', lambda *a: run)
  expected = np.zeros((24, 2576), np.float16)
  expected[:, 1064] = np.arange(1, 25)
  expected[4, 0] = -0.
  actual = level5.paced_profile(spec, None, [bytes(level5.IMAGE_SIZE)]*24, expected)
  assert actual == [30, 120, 30, 30]
  assert starts == [0, 100_000_000, 220_000_000, 320_000_000, 420_000_000]


@pytest.mark.parametrize('seq', [1, 2])
def test_bounded_exchange_never_returns_stale_data(monkeypatch, seq):
  now = [0]
  deadlines = []
  def send(*args, until):
    deadlines.append(until)
    now[0] += 5_000_000
  def receive(*args, until):
    deadlines.append(until)
    now[0] += 700_000_000
    return b'late'
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now[0]/1e9, perf_counter_ns=lambda: now[0]))
  link = SimpleNamespace(paired_send=send, paired_receive=receive, lane_last=(1, 2), links=(1, 5))
  monkeypatch.setattr(level5, 'tcp_retrans', lambda socket: socket)
  with pytest.raises(ValueError, match=r'reply aborted.*comma_retrans=\[0, 3\].*Late reply'):
    level5.bounded_exchange(link, bytes(32), seq, b'request', 0)
  assert deadlines == [.25, .25]


def test_receipt_drain_cannot_restart_outage_budget(monkeypatch):
  now = [10.]
  sock = object()
  pair = level5.PairedUSB([SimpleNamespace(sock=sock), SimpleNamespace(sock=object())], 1)
  pair.next_rx = [2, 3]
  pair.next_frame = 3
  pair.pending = {2: level5.hashlib.sha256(b'copy').digest()}
  def ready(*args):
    now[0] += .2
    return [sock], [], []
  def receive(link, key, kind, seq, maximum, *, timeout):
    if seq == 2:
      return b'copy'
    assert timeout == pytest.approx(.05)
    return b'done'
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(level5.select, 'select', ready)
  monkeypatch.setattr(level5, 'usb_receive', receive)
  assert pair.paired_receive(bytes(32), 9, 3, 4, until=10.25) == b'done'
  assert not pair.pending


@pytest.mark.parametrize('lane', ['primary', 'reserve', 'duplicate', 'fragment', 'receipt', 'initial'])
@pytest.mark.parametrize('boundary', ['poll', 'last_ns', 'read', 'late'])
def test_paired_read_checks_absolute_deadline(monkeypatch, lane, boundary):
  # Both ends use the same PairedUSB source. Control only the receive clock
  # and the transport boundary, without replacing the frame accounting.
  from openpilot.tools.jetson.transport.base import LinkTimeout
  now = [10.]
  end = 10.25
  left = 0 if boundary == 'poll' else .00025
  finish = {'last_ns': end-1e-9, 'read': end, 'late': end+1e-9, 'poll': end}[boundary]
  links = [SimpleNamespace(sock=object()) for _ in range(3)]
  second = lane in ('duplicate', 'fragment')
  pair = level5.PairedUSB(links[:2], 1, reserve=links[2] if lane == 'reserve' else None,
                          receive_reserve=lane == 'reserve', eager=second)
  seq = 1 if lane == 'initial' else 3 if lane == 'receipt' else 2
  if lane == 'receipt':
    pair.next_frame = 3
    pair.next_rx = [3, 3]
  target = links[2 if lane == 'reserve' else int(second)]
  calls = []
  def ready(sockets, *_):
    if second and len(sockets) == 2:
      return [links[0].sock], [], []
    now[0] = end-left
    return [target.sock], [], []
  def receive(link, secret, kind, frame, maximum, *, timeout):
    if link is target:
      calls.append(timeout)
      now[0] = finish
      if lane == 'fragment':
        raise LinkTimeout('partial duplicate')
    return (b'\x02\x00\x00\x00' if lane == 'reserve' else b'') + b'ok'
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=ready))
  monkeypatch.setattr(level5, 'usb_receive', receive)
  if lane in ('initial', 'receipt'):
    now[0] = end-left
  if boundary == 'last_ns':
    assert pair.paired_receive(b'k', 9, seq, 4, until=end) == b'ok'
  else:
    with pytest.raises(ValueError, match='[Ee]xpired'):
      pair.paired_receive(b'k', 9, seq, 4, until=end)
    if not second:
      assert not pair.pending and not pair.history and not pair.rescue_count
  assert calls == ([] if not left else [pytest.approx(left)])


def test_partial_copy_cannot_restart_shared_receive_deadline(monkeypatch):
  from openpilot.tools.jetson.transport.base import LinkTimeout
  times = [10.]
  budgets = []
  def ready(reads, writes, errors, timeout):
    budgets.append(timeout)
    times[0] += .1
    return reads, [], []
  def receive(timeout):
    raise LinkTimeout('partial')
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: times[0]))
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=ready))
  links = [SimpleNamespace(sock=object(), recv=receive) for _ in range(2)]
  pair = level5.PairedUSB(links, 10, eager=True)
  with pytest.raises(ValueError, match='expired'):
    pair.paired_receive(bytes(32), 9, 2, 5164, until=10.25)
  assert budgets == pytest.approx([.25, .15, .05])


@pytest.mark.parametrize('raw', [b'{}', b'[]', b'0'*1025, b'invalid', b'[[24,24,NaN]]', b'[1,2]'])
def test_reject_malformed_cpu_announcement(raw):
  with pytest.raises(ValueError):
    level5.read_schedule(raw)


def test_tuned_strip_retry_thresholds_and_fallback():
  pytest.importorskip('zstandard')
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  # Account for a JLNK padding byte at the exact packet boundary.
  n = wire.PACKET_MULTIPLE - wire.HEADER_SIZE - 32 - 7
  fast = SimpleNamespace(compress=lambda _: bytes(n))
  encoder = level5.StripCompressor(fast, [1448, wire.PACKET_MULTIPLE])
  encoder.dense = SimpleNamespace(compress=lambda _: bytes(n-1))
  assert encoder.compress(bytes(level5.RAW_SIZE)) == bytes(n)
  assert encoder.retries == 0
  assert encoder.compress(bytes(2096)) == bytes(n-1)
  assert (encoder.retries, encoder.fitted, encoder.saved) == (1, 1, 2)
  encoder.dense = SimpleNamespace(compress=lambda _: bytes(n+2))
  assert encoder.compress(bytes(2096)) == bytes(n)
  assert (encoder.retries, encoder.fitted, encoder.saved) == (2, 1, 2)
  for mss in (None, [1448, 1448]):
    encoder = level5.StripCompressor(fast, mss)
    assert encoder.compress(bytes(2096)) == bytes(n) and encoder.retries == 0


def test_tuned_strip_retry_decodes_on_original_receiver():
  zstd = pytest.importorskip('zstandard')
  import numpy as np
  rng = np.random.default_rng(57)
  prior = rng.bytes(level5.IMAGE_SIZE)
  controls = rng.bytes(1024)*2+bytes(48)
  raw = prior+controls
  encoder = level5.StripCompressor(zstd.ZstdCompressor(level=1), [1024, 1448])
  packet = level5.motion_encode(raw, prior, encoder, strips=True)
  assert packet[0] == 6 and encoder.retries == 1
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with scope['usb_decode'](strips=True) as restore:
    assert restore(packet, prior) == raw
    with pytest.raises(ValueError):
      restore(packet[:-1], prior)


def test_tuned_view_encoding_matches_contiguous_packets():
  import numpy as np
  zstd = pytest.importorskip('zstandard')
  rng = np.random.default_rng(59)
  image = np.zeros((2, 6, 128, 256), np.uint8)
  prior = memoryview(image.copy()).cast('B').toreadonly()
  state = rng.bytes(2096)
  compressor = level5.StripCompressor(zstd.ZstdCompressor(level=1), [1448, 1448])
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with scope['usb_decode'](strips=True) as restore:
    for kind in (6, 4, 0):
      if kind == 4:
        image.flat[132] = 1
      if kind == 0:
        image[:] = rng.integers(256, size=image.shape, dtype=np.uint8)
      raw = image.tobytes()+state
      view = memoryview(image).cast('B').toreadonly()
      payload = level5.motion_encode(view, prior, compressor, strips=True, state=state)
      assert payload[0] == kind and restore(payload, bytes(prior)) == raw
      assert payload == level5.motion_encode(raw, bytes(prior), compressor, strips=True)
  with pytest.raises(ValueError, match='separate image'):
    level5.motion_encode(view, prior, compressor, strips=True, state=state[:-1])


def test_tuned_send_evidence_excludes_stale_and_private_fields():
  previous = SimpleNamespace(last_send=dict(seq=6, bytes_written=123))
  failed = SimpleNamespace(last_send=dict(seq=7, bytes_written=42, elapsed_s=.024, budget_s=.02, failed=True, secret=b'sensitive'))
  evidence = level5.send_evidence(SimpleNamespace(links=[previous, failed]), 6)
  assert evidence == dict(frame=6, lanes=[None, dict(bytes_written=42, elapsed_s=.024, budget_s=.02, failed=True)])


def test_pair_volume_uses_one_copy_per_mss():
  def lane(mss):
    return SimpleNamespace(sock=SimpleNamespace(getsockopt=lambda *a: mss))
  link = SimpleNamespace(links=[lane(1448), lane(1460)])
  sizes = [2896, 2900, 2920, 2922]
  assert level5.request_volume(link, sizes) == dict(paired_bytes=sum(sizes), end_mss=[1448, 1460], copies_over_mss=[3, 1])
  assert level5.request_volume(None, sizes) == dict(paired_bytes=sum(sizes), end_mss=None, copies_over_mss=None)
  with pytest.raises(ValueError):
    level5.request_volume(link, [209])


def test_outage_counters_are_optional():
  import struct
  raw = bytearray(104)
  struct.pack_into('=8I', raw, 8, 206000, 1, 1448, 1448, 3, 0, 2, 1)
  a = SimpleNamespace(sock=SimpleNamespace(getsockopt=lambda *args: raw), rx=SimpleNamespace(available=127))
  assert level5.tcp_outage(SimpleNamespace(links=[a, None])) == [
    dict(rto_us=206000, unacked=3, lost=2, retrans_out=1, buffered=127), None]


@pytest.mark.parametrize('fault', ['late', 'drift'])
def test_tuned_aborted_prefix_and_schedule(spec, monkeypatch, capsys, fault):
  pytest.importorskip('zstandard')
  import socket
  import time
  import numpy as np
  from concurrent.futures import ThreadPoolExecutor
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  from openpilot.tools.jetson.transport.base import LinkError
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  monkeypatch.setattr(level5, 'FRAMES', 2)
  scope['FRAMES'] = 2
  for obj, name in ((ncm, 'JETSON_ADDR'), (ncm, 'COMMA_ADDR'), (probe, 'COMMA'), (probe, 'JETSON')):
    monkeypatch.setattr(obj, name, '127.0.0.1')
  for obj, name in ((ncm, 'require_usb_route'), (ncm, 'bind_device'), (probe, 'guard'), (probe, 'require_usb_route')):
    monkeypatch.setattr(obj, name, lambda *args, **kwargs: None)
  monkeypatch.setattr(level5, 'gadget_counts', lambda: {'tx_errors': 0})
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 1)
  scope['usb_interface'] = lambda: 'lo'
  scores = [[24, 48, abs(i-4)+1, 1, abs(i-4)+2] for i in range(len(level5.ARM_SCHEDULES))]
  calls = []
  def serve():
    frames = []
    for i, key in enumerate(level5.TUNED_PATHS):
      calls.append([])
      # First baseline, then pre-response samples for frames 0..4 and the final receipt.
      counters = iter((0, 0, 1, 3, 6, 10, 15, 0))  # Last value is the server reserve socket.
      scope['tcp_retrans'] = lambda _, values=counters: next(values)
      def infer(image, packed, candidate=i):
        n = len(calls[-1])
        calls[-1].append(n)
        assert packed[12] == n
        out = np.zeros(2576, np.float16)
        out[1064] = n+1
        if candidate and n == 2:
          if fault == 'late':
            time.sleep(.7)
          else:
            out[0] = np.float16(-0.)  # numerically equal, different output bytes
        return out
      try:
        schedule = dict(scores=scores, rematch=[scores[0], scores[4]]) if i else None
        with scope['usb_listener'](key, schedule=schedule) as (peer, secret), scope['usb_decode'](strips=True) as restore:
          scope['usb_serve'](peer, secret, spec, infer, frames, restore, delta_replies=bool(i))
      except LinkError:
        assert i == 1
        return
    pytest.fail('Expected disconnect before the third candidate feedback')

  def client(mode, **options):
    return level5.usb_exchange(reader, np.zeros((6, 128, 256), np.uint8), 10, native=True, tuned=True, bridge=True, balanced=True,
                               paired=True, spaced=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-native-tuned'])
  r, w = os.pipe()
  scope['USB_READY'] = w
  with os.fdopen(r, 'rb') as stream, os.fdopen(w, 'wb'), ThreadPoolExecutor(max_workers=1) as worker:
    reader = SimpleNamespace(stdout=stream)
    task = worker.submit(serve)
    assert level5.main() == 1
    task.result(timeout=4)
  report = json.loads(capsys.readouterr().out)
  assert report['status'] == 'aborted' and not report['sample_20hz_exact'] and not report['usb_inference_measured']
  assert ('expired' if fault == 'late' else 'drift at frame 2') in report['error']
  assert calls == [list(range(5)), [0, 1, 2]]
  assert report['threads']['native_tuned'] == [4, [6, 2, 6, 2], [6, 4], 4] and report['run_spin'] == [True, True, [False, True], False]
  assert report['input_path'] == 'u8' and report['binary_adds'] == 0 and report['head_inter_op'] == 1
  proof = report['partial']
  assert proof['selection']['folded_casts'] == 46 and proof['selection']['scores'] == scores
  assert proof['completed_paths']['native_control']['response_pair']['copies_verified'] == 4
  peak = proof['completed_paths']['native_control']['peak_pair_write']
  assert 1 <= peak['frame'] <= 4 and peak['jetson_retrans'] == peak['frame']+1
  assert proof['current']['matched'] == proof['current']['completed'] == 2 and proof['current']['last_frame'] == 1
  assert proof['current']['in_flight']['frame'] == 2 and proof['current']['in_flight']['request_payload_bytes'] > 0
  assert all(lane['bytes_written'] > 0 for lane in proof['current']['in_flight']['request_write']['lanes'])
  if fault == 'late':
    stalls = proof['current']['in_flight']['request_write']['ack_probe']['stalls']
    assert stalls[0]['elapsed_ms'] >= 119 and len(stalls[0]['lanes']) == 2
  assert proof['current']['usb0_delta']['tx_errors'] == 0
  assert proof['current']['steady_ms']['total'] == [proof['current']['last_total_ms']]*3
  assert proof['current']['steady_ms']['service'] == [proof['current']['last_service_ms']]*3
  assert len(proof['current']['tcp_info']) == 2 and all(row['rto_us'] > 0 for row in proof['current']['tcp_info'])



@pytest.mark.parametrize('fault', ['none', 'first', 'second', 'late', 'repeat', 'future', 'auth', 'missing'])
def test_reserve_delayed_primary_copies(fault):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = scope['PairedUSB']((b, d), 2, reserve=f, receive_reserve=True)
    key, kind = os.urandom(32), Msg.INFER_REQ
    def spare(n, seq, data):
      level5.usb_send(e, key+(b'wrong' if fault == 'auth' else b'reserve'), kind, n, seq.to_bytes(4, 'little')+data)
    spare(1, 3 if fault == 'future' else 2, b'A')
    if fault in ('future', 'auth'):
      with pytest.raises(ValueError):
        rx.paired_receive(key, kind, 2, 1)
      return
    assert rx.paired_receive(key, kind, 2, 1) == b'A'
    for j, lane in enumerate((a, c)):
      level5.usb_send(lane, key+b'pair'+bytes([j]), kind, 2, b'X' if fault == ('first', 'second')[j] else b'A')
      level5.usb_send(lane, key+b'pair'+bytes([j]), kind, 3, b'B')
    level5.usb_send(a, key, kind, 4, b'end')
    def finish():
      assert rx.paired_receive(key, kind, 3, 1) == b'B'
      spare(2, 2 if fault == 'repeat' else 3, b'C' if fault == 'late' else b'B')
      if fault != 'missing':
        level5.usb_send(e, key+b'reserve', kind, 3, b'end')
      assert rx.paired_receive(key, kind, 4, 3, until=level5.time.monotonic()+.1) == b'end'
    if fault != 'none':
      with pytest.raises(ValueError, match='expired' if fault == 'missing' else 'Conflicting|Invalid reserve'):
        finish()
      return
    finish()
    assert rx.summary()['rescue_first'] == 1 and rx.summary()['rescue_count'] == 2


def test_reserve_fourteen_slots_then_drain():
  # 700 ms at 20 Hz. Delay both regular streams and deliver their copies only after all reserve requests.
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    rx = level5.PairedUSB((b, d), 14, reserve=f, receive_reserve=True)
    key, kind = os.urandom(32), Msg.INFER_REQ
    for seq in range(2, 16):
      level5.usb_send(e, key+b'reserve', kind, seq-1, seq.to_bytes(4, 'little')+bytes([seq]))
      assert rx.paired_receive(key, kind, seq, 1) == bytes([seq])
    assert len(rx.pending) == 14
    for j, lane in enumerate((a, c)):
      for seq in range(2, 16):
        level5.usb_send(lane, key+b'pair'+bytes([j]), kind, seq, bytes([seq]))
    level5.usb_send(a, key, kind, 16, b'end')
    level5.usb_send(e, key+b'reserve', kind, 15, b'end')
    assert rx.paired_receive(key, kind, 16, 3) == b'end'
    assert rx.summary()['rescue_first'] == 14 and not rx.pending


@pytest.mark.parametrize('state', ['both', 'acked', 'unknown', 'recovered', 'reply', 'stale', 'expired'])
def test_reserve_decision(monkeypatch, state):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, _, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    seq = 3 if state == 'stale' else 2
    tx = level5.PairedUSB((a, c), seq-1, reserve=e)
    counters = iter(([None, 1] if state == 'unknown' else [int(state != 'acked'), 1], [1, int(state != 'recovered')]))
    monkeypatch.setattr(level5, 'tcp_outage', lambda _: [None if n is None else dict(unacked=n) for n in next(counters)])
    if state in ('reply', 'stale'):
      b.sock.sendall(b'J')
    if state == 'stale':
      tx.next_rx = [2, 3]
    deadline = level5.time.monotonic() + (-1 if state == 'expired' else 1)
    key, kind = os.urandom(32), Msg.INFER_REQ
    if state == 'expired':
      with pytest.raises(ValueError, match='Expired'):
        level5.reserve_request(tx, key, kind, 2, b'A', deadline)
      return
    level5.reserve_request(tx, key, kind, seq, b'A', deadline)
    rescued = state in ('both', 'stale')
    assert tx.last_probe['rescued'] is rescued
    if rescued:
      assert level5.usb_receive(f, key+b'reserve', kind, 1, 5) == seq.to_bytes(4, 'little')+b'A'
    level5.reserve_request(tx, key, kind, seq+1, b'end', deadline)
    assert level5.usb_receive(f, key+b'reserve', kind, 1+int(rescued), 3) == b'end'



@pytest.mark.parametrize('state', ['recover', 'acked', 'unknown', 'ready', 'conflict', 'missing'])
def test_reserve_reply_reuses_encoded_output_once(state):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  key = os.urandom(32)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    client = level5.PairedUSB((a, c), 1, reserve=e, duplex=True)
    server = scope['PairedUSB']((b, d), 1, reserve=f, receive_reserve=True, duplex=True)
    scope['tcp_retrans'] = lambda _: 0
    scope['tcp_outage'] = lambda _: [dict(unacked=1), None if state == 'unknown' else dict(unacked=int(state != 'acked'))]
    # Hold the primary responses until after the timer. Do not run the model again.
    held = []
    for link in (b, d):
      def enqueue(*args, lane=link, **kwargs):
        held.append((lane, args, kwargs))
        lane.last_send = dict(bytes_written=72)
      link.send = enqueue
    client.paired_send(key, Msg.INFER_REQ, 2, b'input')
    assert server.paired_receive(key, Msg.INFER_REQ, 2, 8) == b'input'
    server.paired_send(key, Msg.INFER_RESP, 2, b'encoded')
    assert len(held) == 2
    if state == 'ready':
      # Simulate receipt of the next request before the retry timer fires.
      server.REPLY_CHECK_MS = 1000
      server.reply_due = (time.monotonic()+1, *server.reply_due[1:])
      level5.usb_send(e, key+b'reserve', Msg.INFER_REQ, 1, b'end')
      level5.usb_send(a, key, Msg.INFER_REQ, 3, b'end')
      assert server.paired_receive(key, Msg.INFER_REQ, 3, 3) == b'end'
      assert server.reply_count == 0
      return
    with pytest.raises(ValueError, match='expired'):
      server.paired_receive(key, Msg.INFER_REQ, 3, 3, until=time.monotonic()+.08)
    if state in ('acked', 'unknown'):
      assert server.reply_count == 0
      return
    assert client.paired_receive(key, Msg.INFER_RESP, 2, 8) == b'encoded'
    assert client.reply_count == client.rescue_first == server.reply_count == 1
    assert client.reply_frames == {1: True}
    for lane, args, kwargs in held:
      del lane.send
      if lane is d and state == 'missing':
        continue
      if lane is d and state == 'conflict':
        level5.usb_send(lane, key+b'pair\x01', Msg.INFER_RESP, 2, b'changed')
      else:
        lane.send(*args, **kwargs)
    if state == 'conflict':
      with pytest.raises(ValueError, match='Conflicting'):
        client.drain_idle(key, Msg.INFER_RESP, time.perf_counter_ns()+1000000000)
      return
    client.drain_idle(key, Msg.INFER_RESP, time.perf_counter_ns()+1000000000)
    if state == 'recover':
      level5.usb_send(e, key+b'reserve', Msg.INFER_REQ, 1, b'end')
      level5.usb_send(a, key, Msg.INFER_REQ, 3, b'end')
      assert server.paired_receive(key, Msg.INFER_REQ, 3, 3) == b'end'
      scope['tcp_retrans'] = lambda link: 7 if link.sock.fileno() >= 0 else pytest.fail('Closed reserve socket')
    server.paired_send(key, Msg.INFER_RESP, 3, b'end')
    if state == 'missing':
      with pytest.raises(ValueError, match='expired'):
        client.paired_receive(key, Msg.INFER_RESP, 3, 3, until=time.monotonic()+.08)
    else:
      assert client.paired_receive(key, Msg.INFER_RESP, 3, 3) == b'end'
      assert not client.pending and client.reserve_done
      f.sock.close()
      assert server.summary()['reserve_retrans'] == 7


def test_reply_history_keeps_actual_frame_and_checks_deadline():
  link = SimpleNamespace(reply_count=4, rescue_first=2, reply_frames={1: True, 2: False, 3: True, 4: False})
  trace = [(0, 0, 0, 20_000_000, 0, total) for total in (0, 50_000_000, 50_000_001, 42_000_000, 81_000_000)]
  rows = level5.reply_evidence(link, trace)
  assert [(row['frame'], row['first'], row['missed']) for row in rows] == [(4, False, True), (2, False, True), (1, True, False)]
  assert rows[1]['total_ms'] == 50.000001 and rows[1]['service_ms'] == 20
  with pytest.raises(ValueError, match='Invalid reply history'):
    level5.reply_evidence(link, trace[:-1])
  link.reply_count = 3
  with pytest.raises(ValueError, match='Incomplete reply history'):
    level5.reply_evidence(link, trace)


def test_schedule_avoids_noisy_split_when_paced_p95_regresses():
  scores = [[24, 47, 0, 0, 0] for _ in level5.ARM_SCHEDULES]
  scores[0] = [24, 48, 58.542407, 54.368888, 65.493369]
  scores[5] = [24, 48, 57.798802, 58.391814, 65.335635]
  assert level5.select_schedule(scores) == 0
  scores[5][3] = 54
  assert level5.select_schedule(scores) == 0
  scores[5][2:] = [54, 53, 71]
  assert level5.select_schedule(scores) == 0
  scores[5][4] = 61
  assert level5.select_schedule(scores) == 5
  scores[0] = [24, 44, 0, 0, 0]
  assert level5.select_schedule(scores) == 5


def test_arm_layout_keeps_both_residual_consumers():
  import hashlib
  onnx = pytest.importorskip('onnx')
  h, half = onnx.helper, onnx.TensorProto.FLOAT16
  def desc(name):
    return h.make_tensor_value_info(name, half, [1, 2, 4, 6])
  def conv(x, y, nhwc=False):
    return h.make_node('NhwcFusedConv' if nhwc else 'Conv', [x, 'w', 'b'], [y], group=2,
                       **({'domain': 'com.microsoft'} if nhwc else {}))
  def model(nodes):
    graph = h.make_graph(nodes, 'arm', [desc('x')], [desc('skip'), desc('y')],
                         [h.make_tensor('w', half, [2, 1, 1, 1], [1, 2]), h.make_tensor('b', half, [2], [3, 4])])
    return h.make_model(graph, opset_imports=[h.make_opsetid('', 20), h.make_opsetid('com.microsoft', 1)]).SerializeToString()

  skip = h.make_node('Identity', ['a'], ['skip'])
  out = h.make_node('Identity', ['c'], ['y'])
  source = model([conv('x', 'a'), skip, conv('a', 'b1'), conv('b1', 'c'), out])
  expected = model([h.make_node('Transpose', ['x'], ['x.nhwc'], perm=[0, 2, 3, 1]),
                    conv('x.nhwc', 'a.nhwc', True), h.make_node('Transpose', ['a.nhwc'], ['a'], perm=[0, 3, 1, 2]),
                    skip, conv('a.nhwc', 'b1.nhwc', True), conv('b1.nhwc', 'c.nhwc', True),
                    h.make_node('Transpose', ['c.nhwc'], ['c'], perm=[0, 3, 1, 2]), out])
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  source_sha = hashlib.sha256(source).hexdigest()
  scope['NHWC_PINS'] = {source_sha: (3, '0'*64)}
  with pytest.raises(ValueError, match='Changed NHWC'):
    scope['arm_nhwc'](source)
  scope['NHWC_PINS'][source_sha] = (3, hashlib.sha256(expected).hexdigest())
  assert scope['arm_nhwc'](source) == expected


@pytest.mark.parametrize('route,ms', [('primary', 7), ('late', 12), ('near_cutoff', 2), ('reserve', 2)])
def test_reply_timer_tracks_delivering_lane_and_elapsed_time(route, ms):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  key = os.urandom(32)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    server = scope['PairedUSB']((b, d), 2, reserve=f, receive_reserve=True, duplex=True)
    if route == 'reserve':
      level5.usb_send(e, key+b'reserve', Msg.INFER_REQ, 1, (2).to_bytes(4, 'little')+b'input')
    else:
      level5.usb_send(a, key+b'pair'+bytes([0]), Msg.INFER_REQ, 2, b'input')
    assert server.paired_receive(key, Msg.INFER_REQ, 2, 8) == b'input'
    assert (server.primary_received is None) == (route == 'reserve')
    start = (server.primary_received or 1.) + {'late': .06, 'near_cutoff': .21}.get(route, .03)
    scope['time'] = SimpleNamespace(monotonic=lambda: start)
    server.paired_send(key, Msg.INFER_RESP, 2, b'encoded')
    assert (server.reply_due[0]-start)*1000 == pytest.approx(ms)


def test_rematch_rejects_transient_winner_and_reloads_control(monkeypatch):
  scores = [[24, 47, 0, 0, 0] for _ in level5.ARM_SCHEDULES]
  scores[0] = [24, 48, 58.759003, 53.323065, 61.171379]
  scores[2] = [24, 48, 53.129757, 53.07754, 56.813144]
  repeat = [24, 48, 55.417701, 60.615815, 63.093857]
  assert level5.select_schedule(scores) == 2
  for invalid in [[], [scores[0]], [scores[0], scores[1]], [scores[0], [24, 48, 0, 1, 2]]]:
    with pytest.raises(ValueError):
      level5.confirmed_schedule(scores, invalid)
  assert level5.confirmed_schedule(scores, [scores[0], repeat]) == 0
  # Use controlled timings to exercise the actual reload branch, including the last fresh session.
  order = []
  def qualify(*args, schedule, targets):
    i = level5.ARM_SCHEDULES.index(schedule)
    order.append(i)
    if i not in (0, 2):
      return None, dict(fixed_exact=24, photo_exact=0)
    ms = 60 if i == 0 else 53 if order.count(i) == 1 else 65
    return SimpleNamespace(index=i, ms=ms, durations=[[ms]*24]*4), dict(fixed_exact=24, photo_exact=24, busy_ms=[ms]*24)
  monkeypatch.setattr(level5, 'qualify_chain', qualify)
  monkeypatch.setattr(level5, 'paced_profile', lambda spec, session, *args: [session.ms]*24)
  session, screen = level5.tune_chain(None, dict.fromkeys(level5.ARM_SCHEDULES), None, {}, [], {}, [])
  assert session.index == screen['schedule_index'] == 0 and order[-3:] == [0, 2, 0]
  assert screen['rematch'][1][-1] == 65 and screen['reload_score'][-1] == 60


@pytest.mark.parametrize('nhwc', [False, True])
def test_depthwise_replays_arm_bias_pairs_and_preserves_weights(nhwc):
  import hashlib
  import numpy as np
  onnx = pytest.importorskip('onnx')
  h, nh = onnx.helper, onnx.numpy_helper
  suffix = '.nhwc' if nhwc else ''
  def desc(name, channels):
    return h.make_tensor_value_info(name+suffix, onnx.TensorProto.FLOAT16, [1, 3, 5, channels] if nhwc else [1, channels, 3, 5])
  w = nh.from_array(np.arange(6, dtype=np.float16).reshape(6, 1, 1, 1), 'w')
  b = nh.from_array(np.arange(10, 16, dtype=np.float16), 'b')
  def model(expand):
    args = dict(domain='com.microsoft') if nhwc else {}
    op = 'NhwcFusedConv' if nhwc else 'Conv'
    nodes, init = [], [w, b]
    if expand:
      init.extend([nh.from_array(np.array([0, 0, 1, 1, 2, 2], np.int64), 'y_depth_index'),
                   nh.from_array(np.array([0, 1, 0, 1, 0, 1], np.int64), 'y_depth_pair')])
      nodes.extend([h.make_node('Gather', ['x'+suffix, 'y_depth_index'], ['y_depth'], axis=3 if nhwc else 1),
                    h.make_node('Gather', ['b', 'y_depth_pair'], ['y_depth_bias'], axis=0)])
    feed = ['y_depth', 'w', 'y_depth_bias'] if expand else ['x'+suffix, 'w', 'b']
    nodes.append(h.make_node(op, feed, ['y'+suffix], group=6 if expand else 3, **args))
    graph = h.make_graph(nodes, 'test', [desc('x', 3)], [desc('y', 6)], init)
    return h.make_model(graph, opset_imports=[h.make_opsetid('', 20), h.make_opsetid('com.microsoft', 1)]).SerializeToString()
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  source, expected = model(False), model(True)
  with pytest.raises(ValueError, match='depthwise source'):
    scope['arm_depthwise'](source)
  scope['GROUPS'] = [('x', 'y', 3)]
  sha = hashlib.sha256(source).hexdigest()
  scope['DEPTH_PINS'] = {sha: (0, 1, nhwc, '0'*64)}
  with pytest.raises(ValueError, match='Changed depthwise'):
    scope['arm_depthwise'](source)
  scope['DEPTH_PINS'][sha] = (0, 1, nhwc, hashlib.sha256(expected).hexdigest())
  assert scope['arm_depthwise'](source) == expected


@pytest.mark.parametrize('server', [False, True])
@pytest.mark.parametrize('previous,unacked,early', [(2, [1, 1], True), (2, [0, 1], False), (2, [1, None], False), (0, [1, 1], False)])
def test_sustained_outage_reserves_before_pair_once(monkeypatch, server, previous, unacked, early):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  order = []
  def record(lane, secret, kind, seq, payload, **kwargs):
    order.append((lane.name, seq, payload))
    lane.last_send = dict(bytes_written=70)
  def lane(index):
    return SimpleNamespace(name=index, sock=object())
  tx = level5.PairedUSB([lane(0), lane(1)], 2, reserve=lane(2), duplex=True, receive_reserve=server)
  tx.last_aux_sent = previous
  if previous:
    if server:
      tx.reply_count = 1
    else:
      tx.rescue_count = 1
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [None if v is None else dict(unacked=v) for v in unacked])
  monkeypatch.setattr(level5, 'usb_send', record)
  kind = Msg.INFER_RESP if server else Msg.INFER_REQ
  tx.paired_send(bytes(32), kind, 3, b'frame')
  expected = [(0, 3, b'frame'), (1, 3, b'frame')]
  if early:
    expected.insert(0, (2, 2, (3).to_bytes(4, 'little')+b'frame'))
    if not server:
      level5.reserve_request(tx, bytes(32), kind, 3, b'frame', level5.time.monotonic()+.25)
    with pytest.raises(ValueError, match='reserve transmission'):
      tx.send_aux(bytes(32), kind, 3, b'frame')
  assert order == expected and tx.early_aux == int(early)
  assert (tx.reply_due is not None) == (server and not early)


if __name__ == '__main__':
  with pytest.MonkeyPatch.context() as patch:
    exercise_supervisor(Path(sys.argv[1]), patch, sys.argv[2])


@pytest.mark.parametrize('rows', [2, 4])
def test_policy_tail_retains_attention_and_selects_same_residual(monkeypatch, rows):
  import hashlib
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h
  from onnx.reference import ReferenceEvaluator
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  # Make every row contribute to the last row through a temporal matrix before the cut.
  view, skip = ('InsertedPrecisionFreeCast_policy/'+key for key in ('view_2', 'add_2'))
  nodes = [h.make_node('MatMul', ['attention', skip], [view]),
           h.make_node('MatMul', [view, 'weight'], ['projection'], name='policy/node_MatMul_56'),
           h.make_node('Add', [skip, 'projection'], ['residual'], name='policy/node_add_3'),
           h.make_node('Gather', ['residual', 'policy/val_65'], ['y'], axis=1, name='policy/node_select')]
  inputs = [h.make_tensor_value_info(key, T.FLOAT, shape) for key, shape in
            [(skip, [1, 9, 2]), ('attention', [9, 9]), ('weight', [2, 2])]]
  graph = h.make_graph(nodes, 'tail', inputs, [h.make_tensor_value_info('y', T.FLOAT, [1, 2])],
                       [h.make_tensor('policy/val_65', T.INT64, [], [8])])
  raw = h.make_model(graph, opset_imports=[h.make_opsetid('', 20)]).SerializeToString()
  scope['BOUND_POLICY_SHA'] = hashlib.sha256(raw).hexdigest()
  with pytest.raises(ValueError, match='tail source'):
    scope['policy_tail'](raw, 1)
  with pytest.raises(ValueError, match='Changed policy tail'):
    scope['policy_tail'](raw, rows)
  # Capture the generated test graph only after the real ONNX checker accepts it.
  checker = onnx.checker.check_model
  def check(model, **kwargs):
    checker(model, **kwargs)
    scope['TAIL_PINS'][rows] = hashlib.sha256(model.SerializeToString()).hexdigest()
  monkeypatch.setattr(onnx.checker, 'check_model', check)
  short = scope['policy_tail'](raw, rows)
  shapes = onnx.shape_inference.infer_shapes(onnx.load_from_string(short)).graph.value_info
  dims = {v.name: v.type.tensor_type.shape.dim[1].dim_value for v in shapes}
  assert dims[view] == 9 and dims['projection'] == dims['residual'] == rows
  values = {skip: np.arange(18, dtype=np.float32).reshape(1, 9, 2), 'attention': np.ones((9, 9), np.float32),
            'weight': np.eye(2, dtype=np.float32)}
  for x in (0, 100):
    values[skip][0, 0, 0] = x
    a, b = (ReferenceEvaluator(blob).run(None, values)[0] for blob in (raw, short))
    assert a.tobytes() == b.tobytes() and a[0, 0] == 88+x


@pytest.mark.parametrize('elapsed,expected', [(.005, .002), (.0065, .0005), (.011, 0.)])
@pytest.mark.parametrize('event', ['outstanding', 'reply', 'acked'])
def test_reserve_ack_budget_includes_writes_and_oversleep(monkeypatch, elapsed, expected, event):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  tx = level5.PairedUSB(lanes[:2], 1, gap_ms=5, reserve=lanes[2], duplex=True)
  now = [1.]
  monkeypatch.setattr(level5.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(level5.time, 'sleep', lambda delay: now.__setitem__(0, now[0]+elapsed))
  sent = []
  def record(link, *args, **kwargs):
    sent.append(link.sock)
    link.last_send = {'bytes_written': 90}
  def poll(readable, _, __, wait):
    assert wait == pytest.approx(expected)
    return (readable if event == 'reply' else [], [], [])
  monkeypatch.setattr(level5.select, 'select', poll)
  monkeypatch.setattr(level5, 'usb_send', record)
  states = iter(([1, 1], [1, int(event != 'acked')]))
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=v) for v in next(states)])
  tx.paired_send(bytes(32), 1, 2, b'image')
  level5.reserve_request(tx, bytes(32), 1, 2, b'image', 1.25)
  assert sent == [lane.sock for lane in (lanes if event == 'outstanding' else lanes[:2])]


@pytest.mark.parametrize('blocks', [8, 16])
def test_projection_splits_only_output_axis(monkeypatch, blocks):
  import hashlib
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  nodes, inputs, outputs, params = [], [], [], []
  for i, c in enumerate([256]*6+[512]*2):
    height = 8 if c == 256 else 4
    x, y, w, b = f'in{i}', f'out{i}', f'{i}.mlp.fc2.weight', f'bias{i}'
    inputs.append(h.make_tensor_value_info(x, T.FLOAT, [1, 3*c, height, height*2]))
    outputs.append(h.make_tensor_value_info(y, T.FLOAT, [1, c, height, height*2]))
    params.extend((nh.from_array(np.arange(3*c*c, dtype=np.float32).reshape(c, 3*c, 1, 1), w),
                   nh.from_array(np.arange(c, dtype=np.float32), b)))
    nodes.append(h.make_node('Conv', [x, w, b], [y]))
  model = h.make_model(h.make_graph(nodes, 'projections', inputs, outputs, params), opset_imports=[h.make_opsetid('', 20)])
  raw = model.SerializeToString()
  scope['DEPTH_PINS'][scope['FOLDED_PARTS'][2][1]] = (0, 2, False, hashlib.sha256(raw).hexdigest())
  with pytest.raises(ValueError, match='projection source'):
    scope['late_projections'](raw, 3)
  with pytest.raises(ValueError, match='Changed late projections'):
    scope['late_projections'](raw, blocks)
  checker = onnx.checker.check_model
  def check(candidate, **kwargs):
    checker(candidate, **kwargs)
    scope['PROJECTION_PINS'][blocks] = hashlib.sha256(candidate.SerializeToString()).hexdigest()
  monkeypatch.setattr(onnx.checker, 'check_model', check)
  g = onnx.load_from_string(scope['late_projections'](raw, blocks)).graph
  assert [n.op_type for n in g.node] == ['Reshape', 'MatMul', 'Reshape', 'Add']*8
  assert list(g.output) == outputs
  for old, new in zip(params, g.initializer[:16], strict=True):
    c = old.dims[0]
    assert list(new.dims) == ([blocks, c//blocks, 3*c] if len(old.dims) == 4 else [1, c, 1, 1])
    assert old.raw_data == new.raw_data and old.name == new.name


@pytest.mark.parametrize('delay', ['requests', 'responses', 'both', 'queued'])
def test_silent_primary_recovery_without_tcp_info(monkeypatch, delay):
  from concurrent.futures import ThreadPoolExecutor
  from socket import socketpair
  from threading import Event
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    client = level5.PairedUSB((a, c), 1, reserve=e, duplex=True)
    server = scope['PairedUSB']((b, d), 1, reserve=f, receive_reserve=True, duplex=True)
    # Short timers for this test. No evidence of loss is available on either side.
    client.REQUEST_SILENCE_MS = server.REPLY_SILENCE_MS = 5
    server.NEXT_REQUEST_MS = 15
    monkeypatch.setattr(level5, 'tcp_outage', lambda _: [None, None])
    scope['tcp_outage'] = lambda _: [dict(unacked=0), dict(unacked=0)]
    monkeypatch.setattr(level5, 'tcp_retrans', lambda _: 0)
    scope['tcp_retrans'] = lambda _: 0
    held = []
    for lane in {'requests': (a, c), 'responses': (b, d), 'queued': (b, d), 'both': (a, b, c, d)}[delay]:
      def hold(*args, dst=lane, **kwargs):
        held.append((dst, args, kwargs))
        dst.last_send = dict(bytes_written=72)
      lane.send = hold
    key = bytes(32)
    ready, queued = Event(), Event()
    if delay == 'queued':
      # Force both authenticated requests to be ready on the first poll.
      # The reserve stream wins, but both ordinary copies still need checking.
      send = e.send
      def enqueue(*args, **kwargs):
        send(*args, **kwargs)
        queued.set()
      e.send = enqueue
    def serve():
      ready.set()
      if delay == 'queued':
        assert queued.wait(timeout=2)
      assert server.paired_receive(key, Msg.INFER_REQ, 2, 8) == b'input'
      server.paired_send(key, Msg.INFER_RESP, 2, b'encoded')
      assert server.paired_receive(key, Msg.INFER_REQ, 3, 3) == b'end'
      server.paired_send(key, Msg.INFER_RESP, 3, b'done')
    with ThreadPoolExecutor(1) as worker:
      task = worker.submit(serve)
      # Do not charge worker startup to an exchange that has not yet begun.
      assert ready.wait(timeout=2)
      assert level5.bounded_exchange(client, key, 2, b'input', level5.time.perf_counter_ns())[1] == b'encoded'
      for lane, args, kwargs in held:
        del lane.send
        lane.send(*args, **kwargs)
      assert level5.bounded_exchange(client, key, 3, b'end', level5.time.perf_counter_ns())[1] == b'done'
      task.result(timeout=2)
    assert not server.pending and server.next_rx == [3, 3]
    assert client.summary()['silence_copies'] == server.rescue_count == 1
    assert server.summary()['silence_copies'] == client.reply_count == int(delay != 'requests')
    assert client.rescue_first == int(delay != 'requests') and server.rescue_first == int(delay != 'responses')


@pytest.mark.parametrize('scenario', ['gap', 'late', 'conflict'])
def test_silence_requires_authenticated_duplicate(scenario):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  scope['tcp_outage'] = lambda _: [None, None]
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    server = scope['PairedUSB']((b, d), 2, reserve=f, receive_reserve=True, duplex=True)
    key = bytes(32)
    for j, lane in enumerate((a, c)):
      level5.usb_send(lane, key+b'pair'+bytes([j]), Msg.INFER_REQ, 2, b'image')
    assert server.paired_receive(key, Msg.INFER_REQ, 2, 5) == b'image'
    server.paired_send(key, Msg.INFER_RESP, 2, b'encoded')
    # Both timers have already elapsed before the next receive. A normal skipped
    # slot must not cause a third reply. A late duplicate still has to match.
    server.REPLY_SILENCE_MS = 0
    server.primary_received -= .2
    server.reply_due = (0., *server.reply_due[1:])
    if scenario != 'gap':
      repeat = b'other' if scenario == 'conflict' else b'image'
      level5.usb_send(e, key+b'reserve', Msg.INFER_REQ, 1, (2).to_bytes(4, 'little')+repeat)
    level5.usb_send(a, key+b'pair\x00', Msg.INFER_REQ, 3, b'next')
    if scenario == 'conflict':
      with pytest.raises(ValueError, match='Conflicting reserve'):
        server.paired_receive(key, Msg.INFER_REQ, 3, 5)
    else:
      assert server.paired_receive(key, Msg.INFER_REQ, 3, 5) == b'next'
    assert server.reply_count == server.silence_copies == int(scenario == 'late')
    if scenario == 'late':
      data = level5.usb_receive(e, key+b'reserve', Msg.INFER_RESP, 1, 11)
      assert data == (2).to_bytes(4, 'little')+b'encoded'


@pytest.mark.parametrize('server,lagging,ready', [(False, False, False), (False, True, False), (False, True, True),
                                                  (True, False, False), (True, True, False)])
def test_early_reserve_uses_two_missing_copies_only(monkeypatch, server, lagging, ready):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  link = level5.PairedUSB(lanes[:2], 2, reserve=lanes[2], duplex=True, receive_reserve=server)
  link.last_aux_sent = 2
  frame = 3 if server else 2
  link.last_rescue = frame
  link.pending[frame] = bytes(32)
  link.next_rx = [frame, frame if lagging else frame+1]
  sent = []
  def record(lane, *args, **kwargs):
    sent.append(lane.sock)
    lane.last_send = dict(bytes_written=72)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [None, None])
  monkeypatch.setattr(level5, 'usb_send', record)
  def poll(readers, _, __, timeout):
    assert not server and timeout == 0 and readers == [lanes[0].sock, lanes[1].sock]
    return (readers[:1] if ready else [], [], [])
  monkeypatch.setattr(level5.select, 'select', poll)
  link.paired_send(bytes(32), 1, 3, b'data')
  early = lagging and not ready
  assert sent == [lanes[i].sock for i in ([2, 0, 1] if early else [0, 1])]
  assert link.early_aux == int(early)


@pytest.mark.parametrize('supported', [True, False])
def test_transient_ack_hint_is_candidate_only(supported, monkeypatch):
  import socket
  calls = []
  def hint(*args):
    calls.append(args)
    if not supported:
      raise OSError('not available')
  monkeypatch.setattr(socket, 'TCP_QUICKACK', 12, raising=False)
  links = [SimpleNamespace(sock=SimpleNamespace(setsockopt=hint)) for _ in range(3)]
  for mode in ('native_control', 'native_tuned'):
    link = level5.PairedUSB(links[:2], 2, reserve=links[2], duplex=True, **level5.PairedUSB.options(mode, True))
    for lane in links[:2]:
      link.acknowledge(lane)
    assert link.ack_hints == (2 if supported and mode == 'native_tuned' else 0)
    if mode == 'native_control':
      assert not calls
  assert calls == [(socket.IPPROTO_TCP, 12, 1)]*(2 if supported else 1)


@pytest.mark.parametrize('recovery,ack,delays', [(True, None, [110, 12, 110, 12]), (True, 0, [110]*4), (False, None, [110]*4)])
def test_blind_followup_cannot_self_rearm(monkeypatch, recovery, ack, delays):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 4, reserve=lanes[2], duplex=True, recovery=recovery)
  sent = []
  def record(lane, key, kind, seq, payload, **kwargs):
    sent.append((seq, payload))
    lane.last_send = dict(bytes_written=72)
  monkeypatch.setattr(level5, 'usb_send', record)
  monkeypatch.setattr(level5.time, 'monotonic', lambda: 10.)
  for seq, delay in enumerate(delays, 2):
    pair.last_probe = dict(after_pair=[ack, ack])
    when, retry = pair.request_timer(bytes(32), 1, seq, b'image', 10.25, 10.)
    assert when == pytest.approx(10.+delay*.001)
    retry()
    retry()
  assert pair.followups == delays.count(12) and pair.silence_copies == 4
  assert sent == [(i, (i+1).to_bytes(4, 'little')+b'image') for i in range(1, 5)]


def test_late_candidates_share_native_tail_and_policy():
  class Graph:
    def __init__(self, data):
      self.read_bytes = lambda: data

  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  def split(data, stack):
    return [Graph(data+b'8x16'), Graph(data+b'4x8')]
  scope.update(vision_variant=lambda data, *args: data, split_middle=lambda data, stack: [Graph(data)],
               arm_depthwise=lambda data: b'depth'+data, policy_bindings=lambda data: (data, {}),
               split_late=split, late_projections=lambda data, blocks: b'batch'+data)
  class Files:
    def enter_context(self, data):
      return data
  scope['sealed_file'] = Graph
  candidates = scope['vision_candidates']([Graph(a) for a in (b'first', b'middle', b'late', b'policy')], Files())
  control = candidates[level5.ARM_SCHEDULES[0]]
  for i in (6, 7):
    assert candidates[level5.ARM_SCHEDULES[i]] == control
  for i in (1, 2):
    first, middle, (prefix, tail), policy = candidates[level5.ARM_SCHEDULES[i]]
    assert first is control[0] and middle is control[1] and policy is control[3]
    assert prefix.read_bytes() == (b'batch' if i == 2 else b'')+b'depthlate8x16'
    assert tail is candidates[level5.ARM_SCHEDULES[1]][2][1] and tail.read_bytes() == b'depthlate4x8'


def test_chain_finite_preserves_all_half_patterns_and_nested_shapes():
  import numpy as np
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  finite = scope['ChainFinite']()
  values = np.arange(65536, dtype=np.uint16).view(np.float16)
  for chunk in values.reshape(-1, 1, 256):
    assert finite.check(chunk) == np.isfinite(chunk).all()
  bad = values[~np.isfinite(values)]
  buf = np.zeros((1, 2576), np.float16)
  for v in bad:
    buf[0, -1] = v
    assert not finite.check(buf)
  buf.fill(-0.)
  assert finite.check(buf)
  for size in (384*16*32, 64*64*128):
    x = np.zeros((1, size), np.float32)
    x[0, -1] = -np.inf
    assert not finite.check(x)
    assert finite.check(x[:, :-1])


def test_tuned_decoder_reuses_two_disjoint_images():
  zstd = pytest.importorskip('zstandard')
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  prior = bytes(level5.IMAGE_SIZE)
  compressor = zstd.ZstdCompressor(level=1)
  ids = []
  with scope['usb_decode'](strips=True, reuse=True) as restore:
    for i in range(8):
      data = bytearray(prior)
      data[137] ^= i % 2
      raw = bytes(data)+bytes([i])*2096
      packet = level5.motion_encode(raw, prior, compressor, strips=True)
      assert packet[0] == (4 if i % 2 else 6)
      baseline = bytes(prior)
      current = restore(packet, prior)
      assert current == raw and bytes(prior) == baseline
      ids.append(id(current))
      prior = memoryview(current)[:level5.IMAGE_SIZE].toreadonly()
    assert ids[0] != ids[1] and ids == ids[:2]*4
    with pytest.raises(ValueError, match='destination'):
      level5.motion_strips(raw, prior, bytes([12, 12]), restore=True, dest=current)
    with pytest.raises(ValueError, match='checksum'):
      restore(packet[:1]+bytes([packet[1]^1])+packet[2:], prior)


@pytest.mark.parametrize('direction', ['requests', 'responses'])
def test_delayed_tcp_info_rechecks_once_before_silence(monkeypatch, direction):
  from concurrent.futures import ThreadPoolExecutor
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  scope = {}
  exec(level5.native_usb_source(tuned=True), scope)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    client = level5.PairedUSB((a, c), 1, reserve=e, duplex=True, recovery=True)
    server = scope['PairedUSB']((b, d), 1, reserve=f, receive_reserve=True, duplex=True, recovery=True)
    seen = []
    def info(link):
      if (link is server) == (direction == 'responses'):
        seen.append(link)
        return [None, None] if len(seen) == 1 else [dict(unacked=1)]*2
      return [dict(unacked=0)]*2
    monkeypatch.setattr(level5, 'tcp_outage', info)
    scope['tcp_outage'] = info
    monkeypatch.setattr(level5, 'tcp_retrans', lambda _: 0)
    scope['tcp_retrans'] = lambda _: 0
    held = []
    for lane in ((a, c) if direction == 'requests' else (b, d)):
      def hold(*args, dst=lane, **kwargs):
        held.append((dst, args, kwargs))
        dst.last_send = dict(bytes_written=72)
      lane.send = hold
    key = bytes(32)
    def serve():
      assert server.paired_receive(key, Msg.INFER_REQ, 2, 8) == b'input'
      server.paired_send(key, Msg.INFER_RESP, 2, b'encoded')
      assert server.paired_receive(key, Msg.INFER_REQ, 3, 3) == b'end'
      server.paired_send(key, Msg.INFER_RESP, 3, b'done')
    with ThreadPoolExecutor(1) as pool:
      task = pool.submit(serve)
      assert level5.bounded_exchange(client, key, 2, b'input', level5.time.perf_counter_ns())[1] == b'encoded'
      for lane, args, kwargs in held:
        del lane.send
        lane.send(*args, **kwargs)
      assert level5.bounded_exchange(client, key, 3, b'end', level5.time.perf_counter_ns())[1] == b'done'
      task.result(timeout=2)
    assert len(seen) == 2 and client.silence_copies == server.silence_copies == 0
    assert client.summary()['recheck_copies'] == server.rescue_count == int(direction == 'requests')
    assert server.summary()['recheck_copies'] == client.reply_count == int(direction == 'responses')


def test_cuda_stem_is_opt_in_and_isolated(monkeypatch, capsys):
  with pytest.raises(ValueError, match='requires tuned'):
    level5.native_usb_source(stem=True)
  assert 'cuLaunchKernel' not in level5.native_usb_source(tuned=True)
  src = level5.native_usb_source(tuned=True, stem=True)
  assert len(shlex.quote(src).encode()) < 130000 and 'build_serialized_network' not in src
  scope = {}
  exec(src, scope)
  assert scope['JETLINK_STEM'] and scope['STEM_KERNEL'] == level5.STEM_KERNEL
  with pytest.raises(ValueError, match='source'):
    scope['stem_parameters'](b'wrong')
  raw = b'{"scores":[[24,48,12,13,14]],"rematch":[]}'
  assert level5.read_schedule(raw, stem=True)['schedule_index'] == 0
  with pytest.raises(ValueError):
    level5.read_schedule(raw)
  with pytest.raises(ValueError):
    level5.read_schedule(raw.replace(b'48', b'47'), stem=True)
  def client(mode, **options):
    assert mode == level5.NATIVE_USB and options == {'tuned': True, 'stem': True}
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-stem'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['gpu_scope'] == 'first_conv_only' and report['gpu_inference_measured']
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published', 'numerical_equivalence_verified'))


@pytest.mark.parametrize('fault', ['none', 'front', 'front_drift', 'capture', 'replay', 'drift', 'input', 'short'])
def test_cuda_stem_buffers_and_fail_closed(monkeypatch, fault):
  import ctypes as c
  import numpy as np
  scope = {}
  extended = fault.startswith('front')
  exec(level5.native_usb_source(tuned=True, stem=True, policy_gpu=extended, front_gpu=extended), scope)
  sizes = []
  allocated, events = {}, []
  def alloc(n):
    block = c.create_string_buffer(n)
    allocated[c.addressof(block)] = block
    return c.addressof(block)
  def copy(dst, src, n, stream):
    assert stream == 7
    sizes.append(n)
    c.memmove(dst, src, n)
  def enqueue(image, weights, output, stream):
    assert all(k in allocated for k in (image, weights, output))
    events.append('kernel')
    if fault == 'capture' and len(events) == 2:
      raise RuntimeError('bad capture')
  def activate(src, weights, dst, stream, grid, extra):
    assert src in allocated and dst in allocated and stream == 7
    assert c.sizeof(allocated[weights-14144*4]) == 18944*4
    assert grid == (4096 if extra == (0,) else 1024, 1, 128)
    events.append(extra)
  def end_capture(stream):
    if extended:
      assert sizes == [786432, 524288]
    return 8
  def replay(graph, stream):
    assert (graph, stream) == (9, 7)
    events.append('replay')
    if fault == 'replay':
      raise RuntimeError('bad replay')
  cuda = SimpleNamespace(host_alloc=alloc, malloc=alloc, host_free=allocated.pop, free=allocated.pop,
                         stream_create=lambda: 7, stream_sync=lambda _: None, stream_destroy=lambda _: events.append('closed'),
                         memcpy_h2d_async=copy, memcpy_d2h_async=copy, stream_begin_capture=lambda _: sizes.clear(),
                         stream_end_capture=end_capture, graph_instantiate=lambda _: 9, graph_launch=replay,
                         graph_destroy=lambda _: events.append('graph'), graph_exec_destroy=lambda _: events.append('exec'))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=cuda))
  expected = np.zeros((1, 64, 64, 128), np.float32)
  if fault == 'drift':
    expected.flat[-1] = -0.
  taps = [np.zeros((1, 64, h, 2*h), np.float32) for h in (64, 32, 32)]
  if fault == 'front_drift':
    taps[1].flat[-1] = -0.
  ort = SimpleNamespace(SessionOptions=SimpleNamespace, GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL=0),
                        InferenceSession=lambda path, **kwargs: SimpleNamespace(run=lambda *a: taps if path == 'reference' else [expected]))
  monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
  scope.update(stem_parameters=lambda _: np.ones(14144, np.float32), compile_stem=lambda *_, front=False: activate if front else enqueue)
  feeds = {name: np.zeros((1, 12, 128, 256), np.uint8)[:, :, :, ::-1] for name in level5.IMAGES}
  if fault == 'input':
    feeds['img'] = feeds['img'].astype(np.float32)
  def attempt():
    samples = {'fixed': [(feeds,)]*(23 if fault == 'short' else 24)}
    front = (np.ones(4800, np.float32), 'reference') if extended else None
    with scope['jetlink_stem'](SimpleNamespace(read_bytes=lambda: b'pin'), samples, {}, front=front) as gpu:
      assert gpu.checked == 24 and len(gpu.times) == 26
      sizes.clear()
      assert gpu.run(feeds) is gpu.run(feeds)
      if extended:
        assert gpu.front_checks == 72 and not sizes  # replay has no extra host copies
        assert [v for v in events if isinstance(v, tuple)] == [(0,), (1,), (2,)]*2
  if fault in ('none', 'front'):
    attempt()
    assert events.count('kernel') == 2 and events.count('replay') == 27
  else:
    with pytest.raises((ValueError, RuntimeError), match='bad capture|bad replay|Stem mismatch|camera tensor|Missing ARM'):
      attempt()
  assert not allocated and events[-1] == 'closed'
  assert events.count('exec') == int(fault not in ('capture', 'input'))


@pytest.mark.parametrize('ack,queue,expected', [([None, None], [1, 2], 1), ([1, None], [1, 0], 0),
                                             ([0, None], [1, 2], 0), ([None, None], [None, 1], 0)])
def test_queue_probe_requires_two_positive_queues(monkeypatch, ack, queue, expected):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], duplex=True, recovery=True)
  pair.last_probe = dict(frame=1, after_pair=ack, rescued=False)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=n) if n is not None else None for n in ack])
  monkeypatch.setattr(pair, 'queued_bytes', lambda lane: queue[lanes.index(lane)])
  monkeypatch.setattr(level5, 'usb_send', lambda lane, *args, **kw: setattr(lane, 'last_send', dict(bytes_written=72)))
  for recheck in (False, True, True):
    pair.recover_outstanding(bytes(32), 1, 2, b'input', level5.time.monotonic()+1, recheck=recheck)
  assert pair.outq_copies == pair.recheck_copies == pair.rescue_count == expected


def test_tuned_queue_probe_reads_own_inet_socket(monkeypatch):
  import socket
  import struct
  import termios
  calls = []
  def ioctl(sock, code, size):
    calls.append((sock, code, size))
    return struct.pack('=i', 1441)
  monkeypatch.setattr(level5.fcntl, 'ioctl', ioctl)
  lane = SimpleNamespace(sock=SimpleNamespace(family=socket.AF_INET))
  assert level5.PairedUSB.queued_bytes(lane) == 1441
  assert calls == [(lane.sock, termios.TIOCOUTQ, bytes(4))]
  lane.sock.family = socket.AF_UNIX
  assert level5.PairedUSB.queued_bytes(lane) is None and len(calls) == 1


def test_cuda_late_command_and_boundaries(monkeypatch, capsys):
  import numpy as np
  with pytest.raises(ValueError, match='requires stem'):
    level5.native_usb_source(tuned=True, late_gpu=True)
  assert '__global__ void nexo_project' not in level5.native_usb_source(tuned=True, stem=True)
  src = level5.native_usb_source(tuned=True, stem=True, late_gpu=True)
  assert len(shlex.quote(src).encode()) < 130000 and 'build_serialized_network' not in src
  scope = {}
  exec(src, scope)
  assert scope['JETLINK_LATE'] and scope['JETLINK_STEM'] and scope['LATE_KERNEL'] == level5.LATE_KERNEL
  with pytest.raises(ValueError, match='projection source'):
    scope['projection_parts'](b'untrusted')
  check = scope['check_projection']
  a = np.zeros((1, 256, 8, 16), np.float32)
  check(383, 7, a, a)
  for b in (-a, a.astype(np.float16), a.ravel(), a+1e-9):
    with pytest.raises(ValueError):
      check(0, 0, a, b)
  with pytest.raises(ValueError):
    check(7, 1, a, a)
  def client(mode, **opts):
    assert mode == level5.NATIVE_USB and opts == dict(tuned=True, stem=True, late_gpu=True)
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-late'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['gpu_scope'] == 'first_conv_and_eight_projections' and report['trial'] == 'jetlink_cuda_late'
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


@pytest.mark.parametrize('ack,queues,expected', [([None, None], [1, 2], 1), ([0, None], [1, 2], 0),
                                                ([None, None], [1, 0], 0), ([None, None], [None, 2], 0)])
def test_fast_queue_single_copy(monkeypatch, ack, queues, expected):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], duplex=True, recovery=True)
  pair.last_probe = dict(frame=1, after_pair=[None, None], rescued=False)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=n) if n is not None else None for n in ack])
  monkeypatch.setattr(pair, 'queued_bytes', lambda lane: queues[lanes.index(lane)])
  monkeypatch.setattr(level5, 'usb_send', lambda lane, *args, **kw: setattr(lane, 'last_send', dict(bytes_written=72)))
  args = (bytes(32), 1, 2, b'input', level5.time.monotonic()+1)
  pair.early_queue(*args)
  pair.early_queue(*args)
  pair.recover_outstanding(*args, recheck=True)
  assert pair.fast_outq == pair.outq_copies == pair.recheck_copies == pair.rescue_count == expected


def test_cuda_policy_command(monkeypatch, capsys):
  for opts in ({}, dict(stem=True, late_gpu=True)):
    with pytest.raises(ValueError, match='requires stem alone'):
      level5.native_usb_source(tuned=True, policy_gpu=True, **opts)
  assert 'void nexo_policy' not in level5.native_usb_source(tuned=True, stem=True, late_gpu=True)
  src = level5.native_usb_source(tuned=True, stem=True, policy_gpu=True)
  assert len(shlex.quote(src).encode()) < 130000 and 'build_serialized_network' not in src and 'void nexo_project' not in src
  assert 'NHWC_PINS' not in src and 'def arm_nhwc(' not in src
  cpu = level5.native_usb_source(tuned=True, stem=True)
  assert 'NHWC_PINS = ' in cpu and 'def arm_nhwc(' in cpu
  scope = {}
  exec(src, scope)
  assert scope['JETLINK_POLICY'] and scope['JETLINK_STEM'] and not scope['JETLINK_LATE']
  assert scope['POLICY_KERNEL'] == level5.POLICY_KERNEL and scope['POLICY_PIN'] == level5.POLICY_PIN
  with pytest.raises(ValueError, match='policy source'):
    scope['policy_parts'](b'untrusted', {})
  def client(mode, **opts):
    assert mode == level5.NATIVE_USB and opts == dict(tuned=True, stem=True, policy_gpu=True)
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-policy'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['gpu_scope'] == 'first_conv_and_22_vision_4_temporal' and report['trial'] == 'jetlink_cuda_policy'
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


def test_policy_runner_exact_boundaries(monkeypatch):
  import numpy as np
  def zeros(n):
    return [np.zeros((1, 2), np.float32) for _ in range(n)]
  temporal = zeros(4)
  p = SimpleNamespace(parts=[28, 2, 1], times=[], checked=0, vision=lambda _: zeros(22), temporal=lambda _: temporal)
  calls = []
  def create(path, threads, spin, *, outputs):
    assert path == outputs and threads == 4 and not spin
    return SimpleNamespace(run=lambda _: calls.append(path) or zeros(path)), [], []
  monkeypatch.setattr(level5, 'BoundCPU', lambda session: session)
  run = level5.policy_runner(p, {}, create)
  for _ in range(25):
    run({'InsertedPrecisionFreeCast_vision/view': None})
  assert calls.count(28) == 24 and p.checked == 624 and len(p.times) == 25
  temporal[2][0, 1] = -0.
  with pytest.raises(ValueError, match='case 0, output 26'):
    level5.policy_runner(p, {}, create)({'InsertedPrecisionFreeCast_vision/view': None})
  assert p.checked == 624


@pytest.mark.parametrize('ack,queues,prior,early', [([None, None], [1, 2], 2, True), ([None, None], [1, 2], 0, False),
                                                   ([None, None], [0, 2], 2, False), ([None, None], [1, None], 2, False),
                                                   ([0, None], [1, 2], 2, False)])
def test_queue_followup_requires_prior_copy_and_fresh_evidence(monkeypatch, ack, queues, prior, early):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 4, reserve=lanes[2], duplex=True, recovery=True)
  pair.last_aux_sent = 2
  pair.queue_seq = prior
  sent = []
  def send(link, *args, **kwargs):
    sent.append(link)
    link.last_send = dict(bytes_written=72)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=n) if n is not None else None for n in ack])
  monkeypatch.setattr(pair, 'queued_bytes', lambda link: queues[lanes.index(link)])
  monkeypatch.setattr(level5, 'usb_send', send)
  pair.paired_send(bytes(32), 1, 3, b'input')
  assert sent == ([lanes[2]] if early else []) + lanes[:2]
  queues[0] = 0
  pair.paired_send(bytes(32), 1, 4, b'input')
  assert pair.early_aux == pair.rescue_count == int(early)


def test_policy_graph_reuse_and_replay(monkeypatch):
  import ctypes as c
  import numpy as np
  owners = []
  def buffers(shape, dtype):
    host = np.empty(shape, dtype)
    dev = np.empty_like(host)
    owners.extend([host, dev])
    return host, host.ctypes.data, dev.ctypes.data
  def copy(dst, src, size, stream):
    assert stream == 3
    c.memmove(dst, src, size)
  def launch(src, params, dst, stream, grid, rows, extra):
    assert stream == 3 and grid == (4, 1, 32) and rows == 1
    x, y = owners[1], owners[5]
    assert src == x.ctypes.data and dst == y.ctypes.data and extra == (0, 1)
    assert params == owners[3].ctypes.data
    np.testing.assert_array_equal(owners[3][128:].reshape(128, 128), weight.T)
    y[:] = x[0]+owners[3][:128]
  def replay(graph, stream):
    graph()
    if corrupt:
      owners[4][0] += 1
  monkeypatch.setattr(level5, 'capture_launch', lambda cuda, stack, stream, enqueue: enqueue)
  cuda = SimpleNamespace(stream_sync=lambda _: None, graph_launch=replay, memcpy_h2d_async=copy, memcpy_d2h_async=copy)
  weight = np.arange(128*128, dtype=np.float32).reshape(128, 128)
  layers = [('x', weight, np.ones(128, np.float32), None, True, 'y')]
  data = np.ones((1, 128), np.float32)
  with ExitStack() as stack:
    gpu = SimpleNamespace(stack=stack, buffers=buffers, stream=3)
    run = level5.cuda_policy_graph(gpu, cuda, launch, layers)
    corrupt = True
    with pytest.raises(ValueError, match='replay drift'):
      run(data)
    corrupt = False
    out, = run(data)
    assert (out == 2).all()
    assert run(data*2)[0] is out and (out == 3).all() and len(owners) == 6
    with pytest.raises(ValueError, match='policy input'):
      run(data.astype(np.float16))


def test_cuda_front_command(monkeypatch, capsys):
  with pytest.raises(ValueError, match='requires policy'):
    level5.native_usb_source(tuned=True, stem=True, front_gpu=True)
  opts = dict(tuned=True, stem=True, policy_gpu=True)
  assert 'void nexo_front' not in level5.native_usb_source(**opts)
  opts['front_gpu'] = True
  src = level5.native_usb_source(**opts)
  assert len(shlex.quote(src).encode()) < 130000 and 'build_serialized_network' not in src
  scope = {}
  exec(src, scope)
  assert scope['JETLINK_FRONT'] and scope['JETLINK_POLICY'] and not scope['JETLINK_LATE']
  assert scope['FRONT_KERNEL'] == level5.FRONT_KERNEL and scope['FRONT_PIN'] == level5.FRONT_PIN
  with pytest.raises(ValueError, match='front source'):
    scope['front_parts'](b'untrusted')
  def client(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == opts
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-front'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'jetlink_cuda_front' and report['front_reply_ms'] == 4
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


@pytest.mark.parametrize('pending,queued,expected', [([1, 1], [1, 1], 1), ([1, 0], [1, 1], 0),
                                                     ([1, None], [1, 1], 0), ([1, 1], [1, None], 0), ([1, 1], [0, 1], 0)])
def test_early_front_reply_requires_tcp_and_queue_evidence(monkeypatch, pending, queued, expected):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], receive_reserve=True, duplex=True, recovery=True)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [None if n is None else dict(unacked=n) for n in pending])
  monkeypatch.setattr(pair, 'queued_bytes', lambda lane: queued[lanes.index(lane)])
  monkeypatch.setattr(level5, 'usb_send', lambda lane, *args, **kw: setattr(lane, 'last_send', dict(bytes_written=72)))
  args = (bytes(32), 2, 2, b'output', level5.time.monotonic()+1)
  pair.primary_received = 1.
  pair.check_front_reply(*args, sent_at=1.003)
  assert pair.reply_count == 0
  pair.check_front_reply(*args, sent_at=1.030)
  pair.check_front_reply(*args, sent_at=1.030)
  assert pair.reply_count == pair.front_rescues == expected
  pair.recover_outstanding(*args)
  pair.silence_copy(*args)
  assert pair.reply_count == 1


def test_cuda_bundle_command(monkeypatch, capsys):
  with pytest.raises(ValueError, match='requires front'):
    level5.native_usb_source(tuned=True, stem=True, policy_gpu=True, bundle=True)
  opts = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True)
  src = level5.native_usb_source(**opts)
  assert 'build_serialized_network' not in src
  wrapped = level5.bundle_source(src)
  assert len(shlex.quote(wrapped)) < 130000
  scope = {}
  exec(wrapped, scope)
  assert scope['JETLINK_BUNDLE'] and scope['JETLINK_FRONT'] and scope['JETLINK_POLICY'] and not scope['JETLINK_LATE']
  assert scope['BUNDLE_KERNEL'] == level5.BUNDLE_KERNEL and scope['LATE_KERNEL'] == level5.LATE_KERNEL
  assert scope['BUNDLE_PIN'] == level5.BUNDLE_PIN
  with pytest.raises(ValueError, match='bundle source'):
    scope['bundle_parts'](b'bad')
  def client(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == opts
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-bundle'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'jetlink_cuda_bundle' and report['outage_limit_ms'] == 250
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


@pytest.mark.parametrize('queued,early,deferred', [([3700, 3700], 1, 0), ([3700, 900], 0, 1), ([0, 3700], 0, 0), ([None, 3700], 0, 0)])
def test_bundle_keeps_recovery_after_tail_ack(monkeypatch, queued, early, deferred):
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  pair = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], receive_reserve=True, duplex=True, recovery=True)
  monkeypatch.setattr(level5, 'JETLINK_BUNDLE', True)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
  monkeypatch.setattr(pair, 'queued_bytes', lambda lane: queued[lanes.index(lane)])
  monkeypatch.setattr(level5, 'usb_send', lambda lane, *args, **kw: setattr(lane, 'last_send', dict(bytes_written=3764)))
  args = (bytes(32), 2, 2, bytes(3700), level5.time.monotonic()+1)
  pair.primary_received = 1.
  pair.check_front_reply(*args, sent_at=1.030)
  assert (pair.front_rescues, pair.partial_acks) == (early, deferred)
  pair.recover_outstanding(*args)
  assert pair.reply_count == 1


def test_bundle_graph_keeps_intermediate_checks(monkeypatch):
  from contextlib import ExitStack
  import numpy as np
  owners = []
  def buffers(shape, dtype):
    v = np.zeros(shape, dtype)
    owners.append(v)
    return v, len(owners), len(owners)
  launches = []
  def launch(*a, kernel, **kw):
    launches.append(kernel)
  monkeypatch.setattr(level5, 'capture_launch', lambda cuda, stack, stream, enqueue: enqueue)
  cuda = SimpleNamespace(stream_sync=lambda *_: None, memcpy_h2d_async=lambda *_: None, memcpy_d2h_async=lambda *_: None,
                         graph_launch=lambda fn, _: fn())
  with ExitStack() as stack:
    gpu = SimpleNamespace(stack=stack, buffers=buffers, stream=1)
    run = level5.bundle_graph(gpu, cuda, launch, [[np.zeros(1)]*5]*2, 512, 4)
    x = np.zeros((1, 512, 4, 8), np.float16)
    y = np.zeros_like(x, dtype=np.float32)
    assert run(x, [y, y], True).tobytes() == y.tobytes()
    assert launches == ['depth', 'depth', 'expand', 'project', 'skip']*6
    wrong = y.copy()
    wrong.flat[0] = -0.
    with pytest.raises(ValueError, match='Bundle drift'):
      run(x, [wrong, y], False)
    with pytest.raises(ValueError, match='bundle input'):
      run(y, None, False)


def test_jetlink_middle_command(monkeypatch, capsys):
  opts = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, middle=True)
  with pytest.raises(ValueError, match='requires bundle'):
    level5.native_usb_source(**opts)
  opts['bundle'] = True
  src = level5.native_usb_source(**opts)
  assert 'build_serialized_network' not in src
  worker = level5.bundle_source(src)
  assert len(shlex.quote(worker)) < 130000
  ns = {}
  exec(worker, ns)
  assert ns['JETLINK_MIDDLE'] and ns['JETLINK_BUNDLE'] and ns['MIDDLE_PIN'] == level5.MIDDLE_PIN
  assert ns['PairedUSB'].FRONT_REPLY_MS == 6 and level5.PairedUSB.FRONT_REPLY_MS == 4
  assert ns['PairedUSB'].NEXT_REQUEST_MS == 42 and ns['PairedUSB'].REPLY_SILENCE_MS == 4
  with pytest.raises(ValueError, match='middle source'):
    ns['middle_parameters']([b'bad'])
  def client(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == opts
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-middle'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'jetlink_cuda_middle' and report['outage_limit_ms'] == 250 and report['request_silence_ms'] == 41
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


def test_middle_exact_encoder(monkeypatch):
  import numpy as np
  import zstandard as zstd
  monkeypatch.setattr(level5, 'USB_BALANCED', True)
  monkeypatch.setattr(level5, 'JETLINK_MIDDLE', True)
  enc = level5.StreamEncoder(zstd.ZstdCompressor(level=1))
  left = np.random.default_rng(42).integers(0, 256, (6, 128, 256), np.uint8)
  pair = np.stack((left, left[..., ::-1]))
  state = bytes(level5.RAW_SIZE-level5.IMAGE_SIZE)
  raw = pair.tobytes()+state
  packet = enc.initial(raw)
  assert enc.initial(memoryview(pair).cast('B'), state) == packet
  assert packet[0] == 7 and len(packet) < len(raw)*.6
  with level5.usb_decode(strips=True, reuse=False) as legacy, level5.usb_decode(strips=True, reuse=True) as read:
    with pytest.raises(ValueError, match='temporal block'):
      legacy(packet, b'')
    with pytest.raises(ValueError, match='checksum'):
      read(packet[:1]+bytes([packet[1]^1])+packet[2:], b'')
    assert read(packet, b'') == raw
    with pytest.raises(ValueError, match='temporal block'):
      read(packet, raw[:level5.IMAGE_SIZE])
    pair[1, 5, 60, 88] ^= 1
    other = enc.initial(pair.tobytes()+state)
    assert enc.initial(memoryview(pair).cast('B'), state) == other
    assert other[0] != 7 and read(other, b'') == pair.tobytes()+state
    prior = pair.tobytes()
    for i in range(4):
      pair[0] = np.roll(pair[0], 1, axis=2)
      pair[1] = np.roll(pair[1], -1, axis=1)
      if i == 3:
        pair[0, 5, 91, 84] ^= 1
      image = pair.tobytes()
      encoded = enc.encode(image, prior, state)
      assert read(encoded, prior) == image+state
      assert (encoded[0] == 6) is (i != 3)
      prior = image
    assert enc.hits == 2


def test_middle_runs_reference_only_during_checks():
  calls = []
  def create(path, threads, spin, outputs):
    calls.append((path, threads, spin, outputs))
    def run(_, inputs):
      if path == 'front':
        return [2, 1]
      return [3, 4] if path in (0, 2) else [3 if path == 1 else 4]
    return SimpleNamespace(run=run), list(range(2 if path in (1, 3) else 1)), None
  seen = []
  def graph(value, controls, first):
    seen.append((controls, first))
    return value
  region = SimpleNamespace(graph=graph, reference='front', checked=0, frames=0)
  for _ in range(2):
    run = level5.middle_runner(region, range(4), create)
    for i in range(25):
      assert run(i) == i
      assert seen[-1] == (None if i == 24 else [1, 2, 3, 4], i == 0)
  assert region.checked == 192 and region.frames == 50
  assert [row[1] for row in calls] == [4, 6, 2, 6, 2]*2


def test_fused_worker_and_command(monkeypatch, capsys):
  opts = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, fused=True)
  with pytest.raises(ValueError, match='requires middle'):
    level5.native_usb_source(**opts)
  opts['middle'] = True
  source = level5.native_usb_source(**opts)
  worker = level5.bundle_source(source)
  assert len(shlex.quote(worker)) < 130000 and 'build_serialized_network' not in source
  scope = {}
  exec(worker, scope)
  assert scope['JETLINK_FUSED'] and scope['PairedUSB'].NEXT_REQUEST_MS == 32
  assert 'atomicOr(bad, 1u)' in scope['BUNDLE_KERNEL']
  with pytest.raises(ValueError, match='transition source'):
    scope['late_transitions'](b'changed')

  def client(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == opts
    return dict(status='native_usb_measured', gpu_inference_measured=True)
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-fused'])
  assert level5.main() == 0
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'jetlink_cuda_fused' and report['outage_limit_ms'] == 250
  assert report['request_silence_ms'] == 36 and report['next_request_ms'] == 32
  assert not any(report[k] for k in ('driving_approved', 'full_gpu_inference', 'engine_built', 'production_cache_published'))


@pytest.mark.parametrize('mode', ['valid', 'swapped', 'expired', 'uneven'])
def test_split_first_authentication_and_budget(monkeypatch, mode):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    client = level5.PairedUSB((a, c), 1, reserve=e, duplex=True, recovery=True)
    assert not client.split_first
    client.split_first = True
    monkeypatch.setattr(level5, 'JETLINK_FUSED', True)
    server = level5.PairedUSB((b, d), 1, reserve=f, duplex=True, eager=True, recovery=True, receive_reserve=True)
    key, kind = os.urandom(32), Msg.INFER_REQ
    data = os.urandom(47205)
    if mode == 'expired':
      with pytest.raises(ValueError, match='Expired split'):
        client.paired_send(key, kind, 1, data, until=time.monotonic()-1)
      return
    if mode == 'uneven':
      for j, lane in enumerate((a, c)):
        level5.usb_send(lane, key+b'first'+bytes([j]), kind, 1, bytes(10+j*4))
      with pytest.raises(ValueError, match='split lengths'):
        server.paired_receive(key, kind, 1, level5.RAW_SIZE+5)
      return
    client.paired_send(key, kind, 1, data, until=time.monotonic()+.25)
    assert client.last_send['bytes_written'] == sum(client.last_send['first_lanes']) == 47333
    if mode == 'swapped':
      server.links = (d, b)
      with pytest.raises(ValueError, match='authentication'):
        server.paired_receive(key, kind, 1, level5.RAW_SIZE+5)
      return
    assert server.paired_receive(key, kind, 1, level5.RAW_SIZE+5) == data
    server.paired_send(key, Msg.INFER_RESP, 1, b'first')
    assert client.paired_receive(key, Msg.INFER_RESP, 1, 5) == b'first'
    client.paired_send(key, kind, 2, b'next')
    assert server.paired_receive(key, kind, 2, 4) == b'next'
    assert server.next_rx == [3, 3] and not server.pending


def test_fused_transition_checks(monkeypatch):
  import numpy as np
  owners = []
  def buffers(shape, dtype):
    v = np.zeros(shape, dtype)
    owners.append(v)
    return v, len(owners), len(owners)
  scans = []
  def launch(src, width, out, stream, grid, *, kernel, **kw):
    if kernel == 'finite':
      assert grid[0]*grid[2] == (32768 if width == 4 else scans_expected[len(scans)%3])
      scans.append(width)
      if corrupt:
        owners[out-1][0] = 1
  corrupt = False
  scans_expected = (32768, 32768, 16384)
  monkeypatch.setattr(level5, 'capture_launch', lambda cuda, stack, stream, enqueue: enqueue)
  cuda = SimpleNamespace(stream_sync=lambda *_: None, memcpy_h2d_async=lambda *_: None, memcpy_d2h_async=lambda *_: None,
                         graph_launch=lambda fn, _: fn())
  with ExitStack() as stack:
    gpu = SimpleNamespace(stack=stack, buffers=buffers, stream=1)
    blocks = [[np.zeros(1)]*5]*8
    with pytest.raises(ValueError, match='fused layout'):
      level5.bundle_graph(gpu, cuda, launch, blocks, 256, 8, fused={})
    run = level5.bundle_graph(gpu, cuda, launch, blocks, 256, 8, fused={k: [np.zeros(1)]*2 for k in (0, 6)})
    x = np.zeros((1, 128, 16, 32), np.float32)
    controls = [np.zeros((1, 256, 8, 16) if j < 6 else (1, 512, 4, 8), np.float32) for j in range(8)]
    assert run(x, controls, True).tobytes() == controls[-1].tobytes()
    assert scans == [2, 4, 2]*3
    controls[5].flat[0] = -0.
    with pytest.raises(ValueError, match='Bundle drift'):
      run(x, controls, False)
    corrupt = True
    with pytest.raises(ValueError, match='Invalid bundle output'):
      run(x, None, False)


@pytest.mark.parametrize('passed', [False, True])
def test_soak_command(monkeypatch, capsys, passed):
  opts = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True, soak=True)
  with pytest.raises(ValueError, match='requires fused'):
    level5.native_usb_source(soak=True)
  source = level5.bundle_source(level5.native_usb_source(**opts))
  scope = {}
  exec(source, scope)
  assert len(shlex.quote(source)) < 130000
  assert scope['JETLINK_SOAK'] and scope['usb_count'](True) == level5.usb_count(True, soak=True) == 6000
  assert level5.usb_count(True) == 280 and 'HudWindow' in scope and 'send_intake' in scope

  def client(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == opts
    return dict(status='native_usb_measured', gpu_inference_measured=True, soak=dict(simultaneous_pass=passed))
  monkeypatch.setattr(level5, 'client', client)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-soak'])
  assert level5.main() == int(not passed)
  report = json.loads(capsys.readouterr().out)
  assert report['trial'] == 'jetlink_cuda_soak' and report['steady_frames'] == 6000
  assert report['hud_concurrency_verified'] is passed and report['intake_ms'] == 14 and report['outage_limit_ms'] == 250
  assert not any(report[k] for k in ('physical_hud_verified', 'driving_approved', 'live_camera', 'engine_built', 'production_cache_published'))


@pytest.mark.parametrize('noise', [True, False])
def test_soak_opening_blocks(monkeypatch, noise):
  import time
  from socket import socketpair
  import numpy as np
  import zstandard as zstd
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(level5, 'JETLINK_MIDDLE', True)
  monkeypatch.setattr(level5, 'JETLINK_SOAK', True)
  monkeypatch.setattr(level5, 'USB_BALANCED', True)
  enc = level5.StreamEncoder(level5.StripCompressor(zstd.ZstdCompressor(level=1), None))
  left = np.random.default_rng(78).integers(0, 256 if noise else 1, (6, 128, 256), np.uint8)
  raw = np.stack((left, left[..., ::-1])).tobytes()
  state = os.urandom(level5.RAW_SIZE-level5.IMAGE_SIZE)
  blocks = enc.initial(raw, state, pipeline=True)
  assert isinstance(blocks, level5.OpeningBlocks)
  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socketpair()]
    client = SimpleNamespace(links=[a, c])
    key = os.urandom(32)
    deadline = time.monotonic()+1
    level5.split_send(client, key, Msg.INFER_REQ, blocks, deadline)
    assert client.last_send['tail_encode_ns'] > 0
    packet = level5.split_receive([b, d], key, Msg.INFER_REQ, level5.RAW_SIZE+5, deadline)
    assert packet.startswith(blocks.first)
    with level5.usb_decode(strips=True, reuse=True) as read:
      assert read(packet, b'') == raw+state
      independent = raw[:-1]+bytes([raw[-1]^1])
      full = enc.initial(independent, state, pipeline=True)
      assert isinstance(full, bytes) and read(full, b'') == independent+state


def test_soak_intake_is_not_a_prediction(monkeypatch):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(level5, 'JETLINK_SOAK', True)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    tx = level5.PairedUSB((a, c), 2, reserve=e, duplex=True, recovery=True)
    rx = level5.PairedUSB((b, d), 2, reserve=f, duplex=True, recovery=True, receive_reserve=True)
    key, kind = os.urandom(32), Msg.INFER_RESP
    level5.send_intake(rx, key, kind, 2)
    assert tx.read_reserve(key, kind, 2) is None
    assert tx.last_intake == 2 and tx.next_frame == 2 and tx.reply_count == 0 and not tx.pending
    assert f.last_send['bytes_written'] == 68
    with pytest.raises(ValueError, match='Invalid intake'):
      level5.send_intake(rx, key, kind, 2)
    rx.last_rescue = 3
    rx.paired_send(key, kind, 3, b'fresh')
    assert tx.read_reserve(key, kind, 3) == b'fresh'
    assert tx.receipts == rx.receipts == tx.reply_count == rx.reply_count == 1
    level5.usb_send(f, key+b'reserve', kind, 3, (4).to_bytes(4, 'little'))
    with pytest.raises(ValueError, match='intake receipt'):
      tx.read_reserve(key, kind, 3)


@pytest.mark.parametrize('mode', ['ok', '10fps', 'burst', 'stale', 'restart', 'gap', 'waiting', 'missing', 'no_ai', 'lost_ack', 'nan'])
def test_soak_hud_counters(mode):
  window = level5.HudWindow()
  for i in range(1201):
    now = 100.+i*.25
    t = now-i%2*.25
    n = i//2*(5 if mode == '10fps' else 10)
    if mode == 'burst' and i in (600, 601):
      n -= 2
    trace = dict(updated=t, input_mode='vehicle', version=2, last_vehicle_write_mono=t, panel_gap_count=0,
                 encoder_expired_count=0, waiting_episodes=0, encoder_sent_count=n)
    panel = dict(updated=t, display_mode='vehicle', output_final_chunk=True, last_panel_send_mono=t, hud_pipeline_trace=trace, pid=10)
    link = dict(state='connected', hello_complete=True, transport='ncm-tcp', updated=now, last_hud_rx=now, pid=11,
                connection_anomalies=0, hud_link=dict(connection_id='a'*32), hud_clock_recovery_pending=False, hud_clock_reject_count=0)
    if i == 600:
      if mode == 'restart':
        link['hud_link']['connection_id'] = 'b'*32
      if mode == 'stale':
        link['last_hud_rx'] -= .6
      if mode == 'gap':
        trace['panel_gap_count'] += 1
      if mode == 'waiting':
        panel['display_mode'] = 'waiting_data'
    window.record(now, None if mode == 'missing' else panel, link)
  data = window.result()
  path = dict(hud_window=data, usb=dict(response_pair=dict(receipts=5999), steady_elapsed_s=300.04,
                                      steady_slot_hz=20, service_over_50ms=0),
              request_pair=dict(receipts=5999, rescue_first=1), sample_20hz_exact=mode != 'no_ai', sample_byte_identical=True)
  if mode in ('lost_ack', 'nan'):
    if mode == 'lost_ack':
      path['request_pair']['receipts'] -= 1
    else:
      data['span_s'] = float('nan')
    with pytest.raises(ValueError, match='intake|HUD'):
      level5.soak_verdict(path, 6000)
    return
  verdict = level5.soak_verdict(path, 6000)
  assert verdict['simultaneous_pass'] is (mode == 'ok') and verdict['physical_hud_verified'] is False
  assert verdict['hud_20fps_writes'] is (mode in ('ok', 'no_ai'))
  if mode == '10fps':
    assert verdict['hud_write_fps'] == 10


def test_soak_controls_continue_past_second_cycle():
  import numpy as np
  state = np.arange(512, dtype=np.float32)
  for i in (0, 140, 141, 280, 281, 5999, 6000):
    actual = level5.usb_controls(i, state)
    assert np.array_equal(actual[12:], state) and actual[i%8] == 1.
    assert actual[10] == np.float32((i % 140 or (140 if i else 0))/140)


@pytest.mark.parametrize('receipt', [False, True])
def test_soak_request_intake_timer_shares_reserve_quota(monkeypatch, receipt):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  link = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], duplex=True, recovery=True)
  link.intake = True
  link.REQUEST_SILENCE_MS = 36
  sent = []
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=0)]*2)
  def send(lane, secret, kind, seq, payload, *, timeout):
    lane.last_send = dict(bytes_written=len(payload)+64)
    if lane is link.reserve:
      sent.append((seq, payload))
  monkeypatch.setattr(level5, 'usb_send', send)
  def receive(secret, kind, seq, length, *, until, observations):
    assert kind == Msg.INFER_RESP
    if receipt:
      link.last_intake = seq
    assert [round(250-(until-t)*1000) for t, _ in observations] == [14, 36, 120, 230]
    observations[0][1]()
    assert len(sent) == int(not receipt)
    observations[1][1]()
    assert sent == [(1, seq.to_bytes(4, 'little')+b'current')]
    return b'actual'
  link.paired_receive = receive
  assert level5.bounded_exchange(link, bytes(32), 2, b'current', level5.time.perf_counter_ns())[1] == b'actual'
  assert link.rescue_count == link.silence_copies == 1


@pytest.mark.parametrize('result', ['measured', 'missing', 'abort', 'unverified', 'late'])
def test_panel20_cli_and_shipping(monkeypatch, capsys, result):
  options = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True, soak=True, panel=True)
  with pytest.raises(ValueError, match='requires soak'):
    level5.native_usb_source(panel=True)
  src = level5.native_usb_source(**options)
  assert 'build_serialized_network' not in src
  scope = {}
  exec(level5.bundle_source(src), scope)
  assert scope['JETLINK_PANEL'] and scope['JETLINK_SOAK'] and scope['usb_count'](True) == 6000
  assert scope['PairedUSB'].FRONT_REPLY_MS == 6 and scope['OUTAGE_MS'] == 250 and scope['PANEL_WARMUPS'] == 10
  assert all(k in scope for k in ('diagnostic_hud', 'run_panel_clock', 'panel_session', 'panel_picture', 'PanelClock'))
  plain = level5.native_usb_source(**dict(options, panel=False))
  for helper in ('diagnostic_hud', 'bench_tcp', 'panel_copy_slot', 'panel_reply_window', 'serve_warmup',
                 'panel_seed', 'panel_cpu_trial', 'panel_reference', 'send_reference'):
    assert callable(scope[helper]) and f'def {helper}(' not in plain
  def trial(mode, **kw):
    assert mode == level5.NATIVE_USB and kw == options
    if result == 'abort':
      raise RuntimeError('guard lost')
    proof = {} if result == 'unverified' else {'recovery': {'before_700ms': result != 'late'}}
    return dict(status='native_usb_measured', diagnostic_panel=dict(simultaneous_pass=result != 'missing'),
                paths=dict(native_control=proof))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-panel20'])
  assert level5.main() == int(result != 'measured')
  data = json.loads(capsys.readouterr().out)
  assert data['diagnostic_only'] and data['trial'] == 'jetlink_panel20'
  assert (data['front_reply_ms'], data['risk_front_reply_ms'], data['risk_service_ms']) == (6, 2, 23)
  assert data['request_gap_ms'] == dict(native_control=None, native_tuned=0) and data['candidate_ack_check_ms'] == 15 and data['intake_latest_ms'] == 18
  assert data['request_stagger_target_ms'] == 3 and data['normal_reply_stagger_target_ms'] == 2
  assert data['outage_limit_ms'] == 250 and data['steady_frames'] == 6000
  assert not any(data[k] for k in ('physical_hud_verified', 'hud_concurrency_verified', 'driving_approved', 'production_cache_published'))


def panel20_idle():
  return dict(params=dict(IsOnroad='MA==', ClusterHudDebug='MA=='), hud_ncm_session='a'*32)


@pytest.mark.parametrize('mode', ['stale', 'unknown', 'onroad', 'debug', 'missing', 'invalid', 'live', 'no_boot', 'busy', 'unsupported'])
def test_panel20_respects_owners(monkeypatch, tmp_path, mode):
  from contextlib import contextmanager
  from openpilot.tools.jetson import boot_display, display_owner, snapshot, state
  sample = panel20_idle()
  if mode == 'unknown':
    del sample['params']['IsOnroad']
  if mode == 'onroad':
    sample['params']['IsOnroad'] = 'MQ=='
  if mode == 'debug':
    sample['params']['ClusterHudDebug'] = 'MQ=='
  if mode == 'missing':
    sample.pop('hud_ncm_session')
  if mode == 'invalid':
    sample['params']['IsOnroad'] = '?'
  opened = []
  @contextmanager
  def owner(**kwargs):
    assert mode == 'busy' and kwargs['hud']
    opened.append('intent')
    yield False
  monkeypatch.setattr(snapshot, 'read_snapshot', lambda: None if mode == 'stale' else sample)
  monkeypatch.setattr(display_owner, 'hud_requested', lambda: mode == 'live')
  monkeypatch.setattr(display_owner, 'panel_owner', owner)
  monkeypatch.setattr(display_owner, 'DIRECTORY', tmp_path)
  tmp_path.chmod(0o700)
  monkeypatch.setattr(state, 'read_fresh', lambda path, *_: {'updated': 1} if path.name == 'boot-panel-write.json' and mode != 'no_boot' else None)
  monkeypatch.setattr(boot_display, 'prepare', lambda: None)
  monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=b'avi libx264'))
  monkeypatch.setitem(sys.modules, 'cluster_usb_display', SimpleNamespace(find_supported_usb_product=lambda n: n if mode == 'busy' else None))
  monkeypatch.setitem(sys.modules, 'cluster_h264_pipeline', SimpleNamespace(H264UsbPipeline=object))
  with level5.diagnostic_hud() as evidence:
    assert not level5.panel_score(evidence, 300, True)['simultaneous_pass']
  assert opened == (['intent'] if mode == 'busy' else [])


@pytest.mark.parametrize('case', ['ok', 'slip', 'late', 'missing', 'short', 'skipped', 'ai_failed', 'forged'])
def test_panel20_completed_writes(case):
  clock = level5.PanelClock()
  clock.start, clock.end = 0, 300_000_000_000
  clock.rows = [(t, t+10_000_000) for t in range(0, clock.end, 50_000_000)]
  if case == 'slip':
    del clock.rows[300:304]
  if case == 'late':
    clock.rows[99] = (clock.rows[99][0], 5_000_000_001)
  if case == 'skipped':
    clock.missing += 1
  if case == 'missing':
    clock.rows.clear()
    with pytest.raises(ValueError, match='No completed'):
      clock.summary()
    return
  data = clock.summary()
  if case in ('short', 'forged'):
    if case == 'short':
      data['duration_ns'] -= 1_000_000_000
    else:
      data['writes'] = True
    with pytest.raises(ValueError, match='Invalid panel timing'):
      level5.panel_score(data, 300., True)
    return
  proof = level5.panel_score(data, 300., case != 'ai_failed')
  assert proof['writes_20fps'] is (case in ('ok', 'ai_failed'))
  assert proof['simultaneous_pass'] is (case == 'ok')


@pytest.mark.parametrize('mode', ['reflected', 'independent', 'bad_lane', 'missing'])
@pytest.mark.parametrize('home', [True, False])
def test_panel20_triple_opening(monkeypatch, mode, home):
  monkeypatch.setattr(level5, 'HOME_HUD', home)
  from socket import socketpair
  import time
  import numpy as np
  import zstandard as zstd
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(level5, 'JETLINK_PANEL', True)
  monkeypatch.setattr(level5, 'JETLINK_SOAK', True)
  monkeypatch.setattr(level5, 'JETLINK_MIDDLE', True)
  monkeypatch.setattr(level5, 'USB_BALANCED', True)
  monkeypatch.setattr(level5, 'JETLINK_FUSED', True)
  enc = level5.StreamEncoder(level5.StripCompressor(zstd.ZstdCompressor(level=1), None))
  x = np.random.default_rng(79).integers(0, 16, (6, 128, 256), np.uint8)
  raw = np.stack((x, x if mode == 'independent' else x[..., ::-1])).tobytes()
  state = os.urandom(level5.RAW_SIZE-level5.IMAGE_SIZE)
  payload = enc.initial(raw, state, pipeline=True, three_way=True)
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    tx = level5.PairedUSB((a, c), 2, reserve=e, duplex=True, recovery=True)
    rx = level5.PairedUSB((b, d), 2, reserve=f, duplex=True, recovery=True, receive_reserve=True)
    tx.split_first = True
    key = os.urandom(32)
    if mode == 'missing':
      with pytest.raises(ValueError, match='Expired split reception'):
        level5.split_receive([b, d, f], key, Msg.INFER_REQ, level5.RAW_SIZE+5, time.monotonic()-1)
      return
    tx.paired_send(key, Msg.INFER_REQ, 1, payload, until=time.monotonic()+1)
    assert len(tx.last_send['first_lanes']) == 3 and tx.rescue_count == 0
    if mode == 'bad_lane':
      rx.links, rx.reserve = (b, f), d
      with pytest.raises(ValueError, match='authentication'):
        rx.paired_receive(key, Msg.INFER_REQ, 1, level5.RAW_SIZE+5)
      return
    packet = rx.paired_receive(key, Msg.INFER_REQ, 1, level5.RAW_SIZE+5)
    with level5.usb_decode(strips=True, reuse=True) as read:
      assert read(packet, b'') == raw+state
    level5.send_intake(rx, key, Msg.INFER_RESP, 2)
    assert tx.read_reserve(key, Msg.INFER_RESP, 2) is None and tx.receipts == 1


@pytest.mark.parametrize('after', [0., .008, .019])
def test_panel20_intake_budget(monkeypatch, after):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  link = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], duplex=True, recovery=True)
  link.three_way = link.intake = True
  link.REQUEST_SILENCE_MS = 36
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=0)]*2)
  def sent(secret, kind, seq, payload, *, until):
    link.request_started = (seq, until-.25+after)
  def receive(secret, kind, seq, maximum, *, until, observations):
    assert kind == Msg.INFER_RESP
    due = round(250-(until-observations[0][0])*1000)
    assert due == min(18, round(after*1000)+15)
    return b'response'
  link.paired_send, link.paired_receive = sent, receive
  assert level5.bounded_exchange(link, bytes(32), 2, b'test', level5.time.perf_counter_ns())[1] == b'response'


def test_panel20_resident_report_preserves_pipe_budget(monkeypatch):
  import zlib
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  record = dict(status='native_usb_measured', paths={'native_tuned': {'panel20': {'state': 'measured'}}},
                trace='12345678'*600)
  sent = []
  monkeypatch.setattr(level5, 'JETLINK_PANEL', True)
  monkeypatch.setattr(supervisor, 'child_session', lambda _: None)
  monkeypatch.setattr(level5, 'USB_READY', None, raising=False)
  monkeypatch.setattr(level5, 'os', SimpleNamespace(dup=lambda _: 11, dup2=lambda *_: None, nice=lambda _: None, environ={}))
  monkeypatch.setattr(level5, 'native_usb_trial', lambda *_: record)
  out = SimpleNamespace(send_bytes=sent.append)
  level5.resident_worker(1, None, out, level5.NATIVE_USB)
  assert len(sent) == 1 and len(sent[0]) <= 4092
  assert json.loads(zlib.decompress(sent[0])) == record
  record['trace'] *= 2
  with pytest.raises(ValueError, match='Oversized panel report'):
    level5.resident_worker(1, None, out, level5.NATIVE_USB)
  assert len(sent) == 1


def test_panel20_guard_lost_during_render():
  from collections import deque
  import time
  clock = level5.PanelClock()
  clock.pending = deque()
  events = []
  def check():
    if events:
      raise ValueError('NCM display owner changed')
  def submit(*args):
    events.append('write')
    clock.rows.append((clock.pending.popleft(), time.monotonic_ns()))
  pipe = SimpleNamespace(width=462, height=1920, submit_rgba=submit, check_error=lambda: None)
  with pytest.raises(RuntimeError, match='Diagnostic HUD stopped'):
    with level5.run_panel_clock(clock, pipe, {}, lambda *_: None, check):
      deadline = time.monotonic()+2.
      while time.monotonic() < deadline:
        time.sleep(.01)
        clock.check()
  assert events == ['write']


@pytest.mark.parametrize('ack,receipt,earlier_ns,expected', [
  ([1, 1], False, None, 1), ([0, 1], False, None, 0), ([1, 1], True, None, 0),
  ([1, 1], False, 10_000_000, 1), ([None, None], False, None, 0),
  ([1, 1], False, 250_000_000, 0), ([1, 1], False, 255_220_000, 0)])
def test_panel20_immediate_pair_and_deferred_ack(monkeypatch, ack, receipt, earlier_ns, expected):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  # No actual I/O here. Drive both clocks together so host preemption
  # cannot turn the ordering check into an unplanned timeout.
  now = [10_000_000_000]
  clock = SimpleNamespace(monotonic=lambda: now[0]/1e9, perf_counter_ns=lambda: now[0])
  monkeypatch.setattr(level5, 'time', clock)
  lanes = [SimpleNamespace(sock=object()) for _ in range(3)]
  options = level5.PairedUSB.options('native_tuned', True, request=True, immediate=True)
  assert options['gap_ms'] == 0
  assert level5.PairedUSB.options('native_control', True, request=True, immediate=True)['gap_ms'] == 5
  assert level5.PairedUSB.options('native_tuned', True, request=True)['gap_ms'] == 5
  tx = level5.PairedUSB(lanes[:2], 1, reserve=lanes[2], duplex=True, **options)
  tx.intake = tx.three_way = True
  tx.REQUEST_SILENCE_MS = 36
  calls = []
  samples = iter(([1, 1], ack))
  def send(lane, secret, kind, seq, payload, *, timeout):
    lane.last_send = dict(bytes_written=len(payload)+64)
    calls.append(lane.sock)
  def receive(secret, kind, seq, maximum, *, until, observations):
    assert calls == [lanes[0].sock, lanes[1].sock]
    assert tx.copy_gap_ns >= 0 and tx.rescue_count == 0
    assert observations[0][0] == pytest.approx(min(tx.request_started[1]+.015, until-.232), abs=1e-6, rel=0)
    assert [when for when, _ in observations] == sorted(when for when, _ in observations)
    if receipt:
      tx.last_intake = seq
    if earlier_ns is not None:
      now[0] += earlier_ns
      tx.silence_copy(secret, Msg.INFER_REQ, seq, b'input', until)
    now[0] = max(now[0], round(observations[0][0]*1e9))
    observations[0][1]()
    observations[0][1]()
    assert tx.rescue_count == expected
    assert ('aux_start_ms' in tx.last_probe) == (expected == 1 and earlier_ns is None)
    return b'output'
  monkeypatch.setattr(level5, 'usb_send', send)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=v) if v is not None else None for v in next(samples)])
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=lambda *_: pytest.fail('blocked before receiving')))
  monkeypatch.setattr(tx, 'paired_receive', receive)
  if earlier_ns is not None and earlier_ns >= 250_000_000:
    with pytest.raises(ValueError, match=r'frame 1 reply aborted .*limit 250 ms.*Expired before reserve write'):
      level5.bounded_exchange(tx, bytes(32), 2, b'input', clock.perf_counter_ns())
    assert tx.rescue_count == tx.silence_copies == 0
  else:
    assert level5.bounded_exchange(tx, bytes(32), 2, b'input', clock.perf_counter_ns())[1] == b'output'
  assert calls.count(lanes[2].sock) == expected


@pytest.mark.parametrize('paced', [False, True])
def test_panel20_all_lanes_silent(monkeypatch, paced):
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  with ExitStack() as sockets:
    a, _, c, _, e, _ = [Link(sockets.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    tx = level5.PairedUSB((a, c), 1, reserve=e, duplex=True, recovery=True)
    tx.three_way = tx.intake = True
    tx.REQUEST_SILENCE_MS = 36
    if paced:
      # Drive only the panel timers deterministically. A descheduled test process can
      # wake past 250 ms and must then abort instead of sampling a late 230 ms probe.
      tx.pace_copy = level5.panel_copy_slot
      clock = [10.]
      def expire(read, write, errors, timeout):
        clock[0] += timeout
        return [], [], []
      monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: clock[0], perf_counter_ns=lambda: round(clock[0]*1e9)))
      monkeypatch.setattr(level5, 'select', SimpleNamespace(select=expire))
    monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
    monkeypatch.setattr(probe, 'read', lambda _: None)
    with pytest.raises(ValueError, match=r'frame 1 reply aborted .*limit 250 ms'):
      level5.bounded_exchange(tx, bytes(32), 2, b'input', level5.time.perf_counter_ns())
    assert tx.rescue_count == 1 and tx.next_frame == 2
    assert len(tx.last_probe['stalls']) == (3 if paced else 2)
    if paced:
      assert [row['elapsed_ms'] for row in tx.last_probe['stalls']] == [50, 120, 230]
      assert tx.last_probe['aux_start_ms'] == 15 and clock[0] == pytest.approx(10.25)
    for sample in tx.last_probe['stalls']:
      assert sample['reserve_tcp_info'] == {'unacked': 1} and sample['aux_sent'] and not sample['intake_seen']


def test_panel20_two_way_blackout_then_validate_every_copy(monkeypatch):
  # 14 consecutive slots = 700 ms at 20 Hz. Keep both directions parked until the reserve has carried every slot.
  from concurrent.futures import ThreadPoolExecutor
  from socket import socketpair
  from threading import Event
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    tx = level5.PairedUSB((a, c), 14, reserve=e, duplex=True, recovery=True)
    rx = level5.PairedUSB((b, d), 14, reserve=f, receive_reserve=True, duplex=True, recovery=True)
    tx.pace_copy = level5.panel_copy_slot
    for pair in (tx, rx):
      pair.three_way = pair.intake = True
      pair.REQUEST_SILENCE_MS = 36
    monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
    monkeypatch.setattr(level5, 'tcp_retrans', lambda _: 0)
    held = []
    for lane in (a, b, c, d):
      def hold(*args, dest=lane, **kwargs):
        held.append((dest, args, kwargs))
        dest.last_send = dict(bytes_written=65)
      lane.send = hold
    key = os.urandom(32)
    flushed = Event()
    def serve():
      for seq in range(2, 16):
        assert rx.paired_receive(key, Msg.INFER_REQ, seq, 1) == bytes([seq])
        rx.paired_send(key, Msg.INFER_RESP, seq, bytes([seq+1]))
      flushed.set()
      assert rx.paired_receive(key, Msg.INFER_REQ, 16, 3) == b'end'
      rx.paired_send(key, Msg.INFER_RESP, 16, b'done')
    with ThreadPoolExecutor(1) as worker:
      job = worker.submit(serve)
      for seq in range(2, 16):
        assert level5.bounded_exchange(tx, key, seq, bytes([seq]), level5.time.perf_counter_ns())[1] == bytes([seq+1])
      assert flushed.wait(2) and len(held) == 56
      assert tx.rescue_first == rx.rescue_first == 14
      for lane in (a, b, c, d):
        del lane.send
      for lane, args, kwargs in held:
        lane.send(*args, **kwargs)
      assert level5.bounded_exchange(tx, key, 16, b'end', level5.time.perf_counter_ns())[1] == b'done'
      job.result(timeout=2)
    for pair in (tx, rx):
      assert pair.summary()['copies_verified'] == 14 and not pair.pending
    assert tx.rescue_count == rx.reply_count == 14


@pytest.mark.parametrize('case', ['noise', 'edges', 'zero', 'changed_pixel', 'checksum', 'late', 'nonpanel'])
@pytest.mark.parametrize('early', [False, True])
def test_panel_raster_exact_and_isolated(monkeypatch, case, early):
  import numpy as np
  import zstandard as zstd
  rng = np.random.default_rng(81)
  plane = rng.integers(0, 256, (6, 128, 256), np.uint8)
  if case == 'zero':
    plane.fill(0)
  if case == 'edges':
    plane[..., ::2] = 255
    plane[..., 1::2] = 0
  image = np.stack((plane, plane[..., ::-1]))
  if case == 'changed_pixel':
    image[1, -1, -1, -1] ^= 1
  raw = image.tobytes()
  state = rng.bytes(level5.RAW_SIZE-level5.IMAGE_SIZE)
  for k in ('JETLINK_PANEL', 'JETLINK_MIDDLE', 'USB_BALANCED'):
    monkeypatch.setattr(level5, k, True)
  enc = level5.StreamEncoder(level5.StripCompressor(zstd.ZstdCompressor(level=1), None))
  enc.early = early
  enc.prepare_opening()
  blocks = enc.initial(raw, state, pipeline=True, three_way=True)
  if case == 'changed_pixel':
    assert isinstance(blocks, bytes) and blocks[0] in (0, 5)
    packet = blocks
  else:
    assert blocks.first[0] == 8 and enc.opening is None
    assert blocks.rows.shape == (160 if early else 120, 512)
    packet = blocks.first+blocks.finish()
  with level5.usb_decode(strips=True, reuse=True) as decode:
    if case == 'checksum':
      with pytest.raises(ValueError, match='checksum'):
        decode(packet[:1]+bytes([packet[1]^1])+packet[2:], b'')
    elif case in ('late', 'nonpanel'):
      monkeypatch.setattr(level5, 'JETLINK_PANEL', case != 'nonpanel')
      with pytest.raises(ValueError, match='Invalid temporal block'):
        decode(packet, raw if case == 'late' else b'')
    else:
      assert decode(packet, b'') == raw+state


@pytest.mark.parametrize('case', ['none', 'exact', 'short', 'wrong', 'missing', 'negative', 'duplicate', 'extra', 'overflow', 'ack', 'idle', 'wake',
                                  'switch', 'stale', 'long_gap', 'no_probe', 'sum', 'finish', 'reply'])
def test_panel_window_and_late_accounting(case):
  import struct
  import numpy as np
  def info(*args):
    buf = bytearray(104)
    struct.pack_into('=I', buf, 16, 1448)
    struct.pack_into('=I', buf, 80, 10)
    return buf
  lane = SimpleNamespace(sock=SimpleNamespace(getsockopt=info))
  windows = level5.opening_windows(SimpleNamespace(links=[lane, lane], reserve=SimpleNamespace()))
  assert windows == [dict(mss=1448, cwnd=10)]*2+[None]
  trace = [(1, 2, 3, 4, 10, 15, 0, 0)]
  for i in range(1, 20):
    trace.append((1, 2, 3, 4, 10, (50_000_000 if case == 'none' else 50_000_000+i), i, i-1))
  lanes = [14480, 14481, 11000]
  evidence = level5.panel_observations(trace, np.zeros((20, 9), dtype=np.int64), windows, lanes, 19)
  assert evidence['above_initial_cwnd'] == [False, True, None]
  for slot in evidence['slots'][1:]:
    slot['transport'] = dict(frame=slot['frame'], total_ns=slot['total_ns'], copy_gap_ns=1, request_bytes=700,
                             aux_sent=True, intake_seen=False, primary_after_reply=[None, None], ack_probe=dict(frame=slot['frame']))
  report = dict(misses=0 if case == 'none' else 19, trace=level5.bridge_trace(trace, 19, 0 if case == 'none' else 18), panel_timing=evidence, first_lanes=lanes,
                idle_reserve_replies=1, idle_intake_receipts=0,
                response_pair=dict(reply_rescues=1, reply_rescue_first=0, receipts=19, reserve_ack_hints=20, reserve_quick_ack_supported=True))
  evidence['slots'][0].update(reply_ns=6, finish_ns=1)
  level5.verify_panel_observations(report)
  if case == 'none':
    assert len(evidence['slots']) == 1 and evidence['omitted'] == 0
    return
  assert len(evidence['slots']) == 17 and evidence['omitted'] == 3
  assert evidence['slots'][1]['frame'] == 19 and evidence['slots'][1]['jetson_retrans'] == 1
  if case == 'exact':
    return
  if case == 'short':
    evidence['initial_tcp'].pop()
  if case == 'wrong':
    evidence['above_initial_cwnd'][0] = True
  if case == 'missing':
    evidence['slots'].pop()
  if case == 'negative':
    evidence['slots'][0]['guard_cpu_ns'] = -1
  if case == 'duplicate':
    evidence['slots'][2]['frame'] = 19
  if case == 'extra':
    evidence['omitted'] = 0
  if case == 'ack':
    report['response_pair']['reserve_ack_hints'] = 19
  if case == 'stale':
    evidence['slots'][1]['transport']['ack_probe']['frame'] -= 1
  if case == 'long_gap':
    evidence['slots'][1]['transport']['copy_gap_ns'] = 4
  if case == 'no_probe':
    evidence['slots'][1]['transport'].pop('ack_probe')
  if case == 'wake':
    evidence['slots'][1]['prep_late_ns'] += 1
  if case == 'switch':
    evidence['slots'][1]['encode_preemptions'] += 1
  if case == 'idle':
    report['response_pair']['reply_rescue_first'] = 1
  if case == 'sum':
    evidence['slots'][0]['finish_ns'] += 1
  if case in ('finish', 'reply'):
    evidence['slots'][0].pop(case+'_ns')
  if case == 'overflow':
    evidence['slots'][1]['probe_ns'] = 3
  with pytest.raises(ValueError):
    level5.verify_panel_observations(report)


@pytest.mark.parametrize('case', ['valid', 'stale', 'short', 'nan', 'inf', 'disconnect', 'timeout'])
def test_nexo_local_jetlink_reply_guard(case):
  """Exercise the installed IPC contract without modeld, USB, camera or a fault file."""
  import socket
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink import link
  with ExitStack() as stack:
    a, b = [stack.enter_context(s) for s in socket.socketpair()]
    client = link.Client.__new__(link.Client)
    client.spec = SimpleNamespace(warped_shape=(2,), packed_nelem=1, output_nelem=1, output_nbytes=4)
    client.sock = a
    client.timeout = .03
    client.reader = link.PacketReader(link.REPLY.size+4)
    if case == 'disconnect':
      b.shutdown(socket.SHUT_WR)
    elif case != 'timeout':
      out = np.array([float(case) if case in ('nan', 'inf') else 1], np.float32)
      link.send_parts(b, link.REPLY.pack(6 if case == 'stale' else 7, 1, 2, 3), b'' if case == 'short' else out)
    args = np.zeros(2, np.uint8), np.zeros(1, np.float32), 7
    if case == 'valid':
      assert client.infer(*args).tolist() == [1.]
    else:
      with pytest.raises({'timeout': TimeoutError, 'disconnect': ConnectionError}.get(case, ValueError)):
        client.infer(*args)


@pytest.mark.parametrize('panel, supported', [(True, True), (True, False), (False, True)])
def test_panel_reserve_ack_is_independent(monkeypatch, panel, supported):
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(socket, 'TCP_QUICKACK', 12, raising=False)
  calls = []
  def hint(*args):
    calls.append(args)
    if not supported:
      raise OSError('unavailable')
  lanes = [SimpleNamespace(sock=object()) for _ in range(2)]
  aux = SimpleNamespace(sock=SimpleNamespace(setsockopt=hint))
  client = level5.PairedUSB(lanes, 2, reserve=aux, duplex=True, recovery=True)
  client.three_way, client.intake = panel, True
  packet = (2).to_bytes(4, 'little')
  packets = iter([packet, packet+b'answer', b'end'])
  monkeypatch.setattr(level5, 'usb_receive', lambda *a, **kw: next(packets))
  assert client.read_reserve(b's', Msg.INFER_RESP, 2) is None
  assert client.read_reserve(b's', Msg.INFER_RESP, 2) == b'answer'
  assert client.read_reserve(b's', Msg.INFER_RESP, 4) is None
  assert len(calls) == (2 if supported else 1) * panel
  assert client.quick_ack and client.ack_hints == 0
  assert client.reserve_ack_hints == (2 if supported and panel else 0)
  assert client.reserve_quick_ack is (supported or not panel)


@pytest.mark.parametrize('conflict', [False, True])
def test_panel_incomplete_duplicate_remains_authenticated(conflict):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d, src, dst = [Link(stack.enter_context(sock)) for _ in range(3) for sock in socketpair()]
    tag = os.urandom(32)
    rx = level5.PairedUSB((b, d), 1, eager=True)
    rx.three_way = True
    level5.usb_send(a, tag+b'pair\0', Msg.INFER_REQ, 2, b'one')
    level5.usb_send(src, tag+b'pair\1', Msg.INFER_REQ, 2, b'two' if conflict else b'one')
    packet = dst.sock.recv(4096)
    c.sock.sendall(packet[:1])
    assert level5.usb_receive(rx, tag, Msg.INFER_REQ, 2, 3) == b'one'
    assert rx.partial_deferred == 1 and rx.early_copies == 0 and 2 in rx.pending
    assert not d.rx.available
    c.sock.sendall(packet[1:])
    if conflict:
      with pytest.raises(ValueError, match='Conflicting'):
        rx.drain_idle(tag, Msg.INFER_REQ, time.perf_counter_ns()+100_000_000)
    else:
      assert rx.drain_idle(tag, Msg.INFER_REQ, time.perf_counter_ns()+100_000_000) == 1
      assert not rx.pending


def test_panel_duplicate_padding_and_missing_hint(monkeypatch):
  import struct
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  size = wire.PACKET_MULTIPLE - wire.HEADER_SIZE - 32
  lane = SimpleNamespace(sock=None, rx=SimpleNamespace(available=0))
  monkeypatch.setattr(level5.fcntl, 'ioctl', lambda *_: struct.pack('=i', wire.PACKET_MULTIPLE))
  assert not level5.PairedUSB.duplicate_available(lane, size)
  lane.rx.available = 1
  assert level5.PairedUSB.duplicate_available(lane, size)
  def unavailable(*_):
    raise OSError
  monkeypatch.setattr(level5.fcntl, 'ioctl', unavailable)
  assert level5.PairedUSB.duplicate_available(lane, size)


def test_panel_recovery_six_faults_and_cross_check():
  import numpy as np
  items = [np.full(2576, i, np.float16) for i in range(3)]
  reference = [v.tobytes() for v in items]
  calls = []
  def replay(i, reset):
    calls.append((i, reset))
    return items[i]
  row = level5.panel_recovery(items, replay)
  assert calls == [(1, True), (2, False)] * 6
  assert level5.verify_recovery(row, reference) == (max(row['elapsed_ms'].values()) < 700)
  assert not level5.verify_recovery(dict(row, elapsed_ms=dict(row['elapsed_ms'], stale=700)), reference)
  with pytest.raises(ValueError, match='reference drift'):
    level5.verify_recovery(row, [reference[0], reference[0], reference[2]])
  for bad in (dict(vehicle_fallback_verified=True), dict(deadline_ms=151), dict(cooldown_ms=0), dict(elapsed_ms={}),
              dict(elapsed_ms=dict(row['elapsed_ms'], late=149.99)), dict(elapsed_ms=dict(row['elapsed_ms'], closed=float('inf')))):
    with pytest.raises(ValueError, match='Invalid recovery'):
      level5.verify_recovery(dict(row, **bad), reference)
  with pytest.raises(ValueError, match='Indistinguishable'):
    level5.panel_recovery(items[:1]*3, replay)


def test_panel_recovery_requires_fresh_link_after_cooldown(monkeypatch):
  state = dict(next_join=5., active=False, fault=True)
  monkeypatch.setattr(level5.time, 'monotonic', lambda: 4.999)
  assert level5.recovery_step(None, b'', 3, state, lambda seq, reset: (seq, reset)) == (3, False)
  monkeypatch.setattr(level5.time, 'monotonic', lambda: 5.)
  with pytest.raises(ValueError, match='fresh replay'):
    level5.recovery_step(None, b'', 4, state, None)


@pytest.mark.parametrize('native', [False, True])
def test_panel_replay_checks_each_recomputed_output(spec, native):
  import numpy as np
  from openpilot.tools.jetson.fe_gelu import recurrent_buffers
  expected = [np.full(2576, i, np.float16) for i in range(3)]
  frames = [bytes(level5.IMAGE_SIZE)]*3
  history = []
  def fresh(model):
    return recurrent_buffers(model, original=True)

  def run(image, packed, queue):
    if native:
      rings, dest = queue
      rings.step_into(image, packed, dest)
      assert all(dest[key].dtype == np.uint8 for key in ('img', 'big_img'))
      assert np.all(packed[12:] == float(len(history) % 3 == 2))
    history.append(queue)
    return expected[(len(history)-1) % 3]
  factory = fresh if native else None
  replay = level5.recovery_replay(spec, frames, expected, run, new_history=factory)
  for _ in range(2):
    assert replay(1, True) is expected[1]
    assert replay(2, False) is expected[2]
  assert history[0] is history[2] and history[2] is not history[3]
  if native:
    for key in history[0][1]:
      assert not np.shares_memory(history[0][1][key], history[3][1][key])
  bad = level5.recovery_replay(spec, frames, expected, lambda *_: expected[2], new_history=factory)
  with pytest.raises(ValueError, match='feedback drift'):
    bad(1, True)


@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('failure', ['timeout', 'stale', 'disconnect', 'fault_write_denied'])
def test_existing_joining_model_failure_boundary(tmp_path, monkeypatch, active, failure):
  """Execute NEXO's current run/reset code with a private fault path and no messaging, cameras or publications."""
  import ast
  import socket
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink import link
  source = Path(link.__file__).with_name('model.py')
  tree = ast.parse(source.read_text())
  node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'JoiningModel')
  clock = SimpleNamespace(monotonic=lambda: 101.)
  fault = tmp_path / 'marker'
  if failure == 'fault_write_denied':
    fault.mkdir()
  monkeypatch.setattr(link, 'FAULT', fault)
  monkeypatch.setattr(link, 'time', clock)
  scope = dict(np=np, time=clock, FAULT=fault, cloudlog=SimpleNamespace(warning=lambda *_: None))
  exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
  joined = scope['JoiningModel']
  model = joined.__new__(joined)
  calls = []
  def small_run(*args):
    calls.append(args)
    return 'local'
  model.sm = SimpleNamespace(update=lambda _: None)
  model._write_status = lambda: None
  model.small = SimpleNamespace(run=small_run, prev_desire=np.ones(1), npy={'state': np.ones(2)}, input_queues={})
  model.small_runs = 3
  model.active, model.frame, model.reset = active, 6, False
  model.packed, model.prev_desire = np.zeros(1, np.float32), np.zeros(1, np.float32)
  model.views = {k: np.zeros(1) for k in ('desire', 'traffic_convention', 'action_t')}
  model.warp = lambda *_: np.zeros(2, np.uint8)
  args = object(), object(), dict(desire_pulse=np.ones(1), traffic_convention=np.ones(1), action_t=np.ones(1)), False
  with ExitStack() as stack:
    a, b = [stack.enter_context(s) for s in socket.socketpair()]
    model.client = client = link.Client.__new__(link.Client)
    client.spec = SimpleNamespace(warped_shape=(2,), packed_nelem=1, output_nelem=1, output_nbytes=4)
    client.sock, client.timeout = a, .03
    client.reader = link.PacketReader(link.REPLY.size+4)
    if failure == 'disconnect':
      b.shutdown(socket.SHUT_WR)
    elif failure != 'timeout':
      link.send_parts(b, link.REPLY.pack(6, 1, 2, 3), np.ones(1, np.float32))
    if active:
      with pytest.raises(RuntimeError, match='forcing safe modeld restart') as exc:
        model.run(*args)
      assert isinstance(exc.value.__cause__, {'timeout': TimeoutError, 'disconnect': ConnectionError}.get(failure, ValueError))
      assert not calls
      assert not model.small.prev_desire.any() and not model.small.npy['state'].any()
      assert link.fault_active() == (failure != 'fault_write_denied')
    else:
      assert model.run(*args) == 'local'
      assert calls == [args]
      assert model.small_runs == 4 and not link.fault_active() and model.small.npy['state'].all()
    assert a.fileno() == -1 and model.client is None and not model.active and model.next_join == 106.
    clock.monotonic = lambda: 106.
    assert not link.fault_active()


@pytest.mark.parametrize('case', ['full', 'xor', 'wrong_tag', 'short', 'invalid_time', 'on_time'])
def test_late_response_keeps_only_timing_and_never_feeds_back(monkeypatch, case):
  import struct
  now = [0]
  clock = SimpleNamespace(monotonic=lambda: now[0]/1e9, perf_counter_ns=lambda: now[0])
  monkeypatch.setattr(level5, 'time', clock)
  header = struct.pack('<QI', 0 if case == 'invalid_time' else 23_000_000, 3)
  body = b'Xprivate' if case == 'xor' else b'?'*10 if case == 'wrong_tag' else b'' if case == 'short' else bytes(5152)
  def send(*args, until):
    now[0] = 1_000_000
  def receive(*args, until):
    now[0] = 25_000_000 if case == 'on_time' else 700_000_000
    return header + body
  link = SimpleNamespace(paired_send=send, paired_receive=receive)
  evidence = {}
  if case == 'on_time':
    assert level5.bounded_exchange(link, b'', 2, b'current', 0, evidence=evidence) == (1_000_000, header+body)
    assert not evidence
    return
  with pytest.raises(ValueError, match='Late reply'):
    level5.bounded_exchange(link, b'', 2, b'current', 0, evidence=evidence)
  expected = dict(after_write_ns=699_000_000, overrun_ns=450_000_000, accepted=False)
  if case in ('full', 'xor'):
    expected['reported_service_ns'] = 23_000_000
  assert evidence == dict(late_reply=expected)


@pytest.mark.parametrize('initially_enabled', [True, False])
@pytest.mark.parametrize('fail', [False, True])
def test_panel_gc_scope_is_nested_and_reversible(initially_enabled, fail):
  import gc
  original = gc.isenabled()
  thresholds = gc.get_threshold()
  try:
    (gc.enable if initially_enabled else gc.disable)()
    with ExitStack() as stack:
      if fail:
        stack.enter_context(pytest.raises(ValueError, match='panel failure'))
      with level5.panel_gc_window():
        with level5.panel_gc_window():
          assert not gc.isenabled()
        assert not gc.isenabled()
        if fail:
          raise ValueError('panel failure')
    assert gc.isenabled() == initially_enabled and gc.get_threshold() == thresholds
  finally:
    (gc.enable if original else gc.disable)()


def test_immediate_request_releases_unused_reply_timer_without_collection():
  import socket
  import time
  import weakref
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  class Marker:
    pass

  with ExitStack() as stack:
    a, b, c, d = [Link(stack.enter_context(sock)) for _ in range(2) for sock in socket.socketpair()]
    rx = level5.PairedUSB((b, d), 1, eager=True)
    tag = os.urandom(32)
    for i, sender in enumerate((a, c)):
      level5.usb_send(sender, tag+b'pair'+bytes([i]), Msg.INFER_REQ, 2, b'current')
    with level5.panel_gc_window():
      prior = Marker()
      held = weakref.ref(prior)
      rx.reply_due = (time.monotonic()+1., Msg.INFER_RESP, 1, prior, 7)
      del prior
      assert held() is not None
      assert level5.usb_receive(rx, tag, Msg.INFER_REQ, 2, 7) == b'current'
      assert held() is None


def test_panel_cpu_rebuilds_images_not_recurrent_state(spec, monkeypatch):
  import hashlib
  import numpy as np
  from openpilot.tools.nexo_usb.inference import photo_frame
  planes = np.random.default_rng(13).integers(256, size=(6, 128, 256), dtype=np.uint8)
  frames, counter = [], []
  def run(image, packed):
    i = len(counter)
    assert image.tobytes() == photo_frame(planes, i).tobytes()
    assert np.all(packed[12:] == i)
    counter.append(i)
    return np.full(2576, i+1, np.float16)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 260)
  outputs, row = level5.panel_reference(planes, spec, frames, run)
  assert row['frames'] == len(counter) == len(frames) == len(outputs) == 261
  assert frames[256] is frames[0] and outputs[0][0] != outputs[256][0]
  assert row['output_sha256'] == hashlib.sha256(b''.join(x.tobytes() for x in outputs)).hexdigest()
  digest = hashlib.sha256()
  for frame in frames:
    digest.update(frame)
  assert row['image_sha256'] == digest.hexdigest()


@pytest.mark.parametrize('count', [3, 4, 5, 51])
def test_panel_seed_then_reference_roundtrip(monkeypatch, count):
  from concurrent.futures import ThreadPoolExecutor
  import hashlib
  import socket
  import numpy as np
  monkeypatch.setattr(level5, 'SOAK_FRAMES', count-1)
  key = os.urandom(32)
  checks, reference = [], []
  planes = np.arange(6*128*256, dtype=np.uint8).reshape(6, 128, 256)
  expected = [np.full(2576, i, np.float16) for i in range(count)]
  raw = [x.tobytes() for x in expected]
  with ExitStack() as stack:
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    a, b, c, d = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(2) for sock in socket.socketpair()]
    worker = pool.submit(level5.panel_seed, a, key)
    seed = level5.panel_seed(b, key, planes)
    assert np.array_equal(worker.result(timeout=2), planes)
    assert seed == hashlib.sha256(planes).hexdigest() and b.direct_writes >= 12
    recovery = dict(scope='jetson_cpu_socketpair', deadline_ms=150, cooldown_ms=5000, delayed_ms=700,
                    elapsed_ms=dict(late=300, closed=10, stale=20, short=20, nan=20, auth=20),
                    same_frame_sha256=hashlib.sha256(raw[1]*6).hexdigest(), vehicle_fallback_verified=False)
    row = dict(mode='local_cpu', frames=count, seed_sha256=seed, recovery=recovery,
               output_sha256=hashlib.sha256(b''.join(raw)).hexdigest())
    worker = pool.submit(level5.send_reference, c, key, expected, row)
    verified = level5.receive_reference(d, key, seed, reference, lambda: checks.append(True))
    worker.result(timeout=2)
    assert verified['recovery']['before_700ms'] and reference == raw
    assert len(checks) >= (count+47)//48 + 1


@pytest.mark.parametrize('fault', ['count', 'seed', 'size', 'changed', 'guard', 'auth', 'order'])
def test_reject_panel_reference_before_candidate(monkeypatch, fault):
  import hashlib
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 2)
  key = os.urandom(32)
  body = bytes(5152*3)
  row = dict(mode='local_cpu', frames=4 if fault == 'count' else 3, seed_sha256='expected',
             output_sha256=hashlib.sha256(body).hexdigest())
  def check():
    if fault == 'guard':
      raise ValueError('Offroad lost')
  with ExitStack() as stack:
    a, b = [level5.bench_tcp(stack.enter_context(sock)) for sock in socket.socketpair()]
    level5.usb_send(a, key, Msg.INFER_RESP, 1, json.dumps(row).encode())
    data = body[:-1] if fault == 'size' else body[:-1]+b'x' if fault == 'changed' else body
    level5.usb_send(a, b'other' if fault == 'auth' else key, Msg.INFER_RESP, 3 if fault == 'order' else 2, data)
    with pytest.raises(ValueError, match='session|block|drift|Offroad|authentication|sequence'):
      level5.receive_reference(b, key, 'wrong' if fault == 'seed' else 'expected', [], check)
    with pytest.raises(BlockingIOError):
      a.sock.recv(1)


@pytest.mark.parametrize('failure', [None, 'partial', 'busy', 'interrupt', 'broken'])
def test_direct_panel_send_preserves_deadline_and_framing(failure):
  import socket
  from openpilot.tools.jetson.transport.base import LinkError
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  class Sender(socket.socket):
    calls = 0
    def sendmsg(self, parts):
      self.calls += 1
      if self.calls == 1:
        if failure == 'partial':
          return super().sendmsg([parts[0][:4]])
        if failure == 'busy':
          raise BlockingIOError
        if failure == 'interrupt':
          raise InterruptedError
        if failure == 'broken':
          raise BrokenPipeError
      return super().sendmsg(parts)
  with ExitStack() as stack:
    left, right = socket.socketpair()
    a = level5.bench_tcp(stack.enter_context(Sender(fileno=left.detach())))
    b = level5.bench_tcp(stack.enter_context(right))
    if failure == 'broken':
      with pytest.raises(LinkError):
        level5.usb_send(a, b'key', Msg.INFER_REQ, 4, b'payload', timeout=.02)
      assert a.sock.fileno() == -1 and a.last_send['failed']
      return
    level5.usb_send(a, b'key', Msg.INFER_REQ, 4, b'payload', timeout=.02)
    assert level5.usb_receive(b, b'key', Msg.INFER_REQ, 4, 7) == b'payload'
    assert a.last_send['bytes_written'] == 71 and a.last_send['budget_s'] == .02
    assert a.wait_writes == int(failure in ('busy', 'interrupt'))
    assert a.direct_writes == (2 if failure == 'partial' else 1-a.wait_writes)


def test_seed_abort_before_send_and_reject_short():
  import numpy as np
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  def denied():
    raise ValueError('Offroad lost')
  with ExitStack() as stack:
    a, b = [level5.bench_tcp(stack.enter_context(sock)) for sock in socket.socketpair()]
    with pytest.raises(ValueError, match='Offroad lost'):
      level5.panel_seed(a, b'key', np.zeros((6, 128, 256), np.uint8), check=denied)
    assert not a.direct_writes
    level5.usb_send(a, b'key', Msg.INFER_REQ, 1, b'bad')
    with pytest.raises(ValueError, match='Short panel seed'):
      level5.panel_seed(b, b'key')


@pytest.mark.parametrize('home', [False, True])
def test_panel_reset_trip_then_first_real_frame(spec, monkeypatch, home):
  monkeypatch.setattr(level5, 'HOME_HUD', home)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', home)
  from concurrent.futures import ThreadPoolExecutor
  import socket
  import time
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.nexo_usb.inference import photo_frame
  for flag in ('JETLINK_PANEL', 'JETLINK_MIDDLE', 'USB_BALANCED'):
    monkeypatch.setattr(level5, flag, True)
  checks, calls = [], []
  gpu = SimpleNamespace(times=[], middle=SimpleNamespace(frames=0), policy=SimpleNamespace(times=[]), bundle=SimpleNamespace(times=[]))
  session = SimpleNamespace(durations=[[] for _ in range(4)], front_cpu=[])

  def forward(feeds):
    assert not any(np.any(x) for x in feeds.values())
    calls.append(tuple(id(v) for v in feeds.values()))
    for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
      row.append(1.)
    gpu.middle.frames += 1
    return {'outputs': np.ones((1, 2576), np.float16)}

  session.run = forward
  run = level5.usb_runner(spec, session, None, 'native2')
  reset = run.reset
  resets = []
  def clear():
    resets.append(len(calls))
    reset()
  run.reset = clear
  with ExitStack() as stack:
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    a, b, c, d, e, f = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(3) for sock in socket.socketpair()]
    tx = level5.PairedUSB((a, c), 2, reserve=e, duplex=True, recovery=True)
    rx = level5.PairedUSB((b, d), 2, reserve=f, duplex=True, recovery=True, receive_reserve=True)
    restore = stack.enter_context(level5.usb_decode(strips=True, reuse=True))
    key = os.urandom(32)
    prepared = level5.prepare_home_codec(lambda: checks.append(True)) if home else None
    assert not calls and len(checks) == 3*home
    worker = pool.submit(level5.serve_warmup, rx, key, restore, spec, session, gpu, run)
    record = level5.warm_candidate(tx, key, lambda: checks.append(True), prepared=prepared)
    digest = worker.result(timeout=2)
    level5.verify_warmup(record, digest)
    assert ('local_codec_warmup_ms' in record) == home
    if home:
      assert record['strip_zstd_min_match'] == 7 and record['strip_self_check'] is True
      assert record['prepared_before_resets'] and record['overlap']['mode'] in ('bytes', 'native', 'words')
      assert 0 < record['local_codec_warmup_ms'] <= level5.OUTAGE_MS
    assert len(calls) == 10 and len(set(calls)) == 1 and len(checks) == 11+3*home and resets == list(range(11))
    assert not gpu.middle.frames and not any((*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times))
    assert tx.next_frame == rx.next_frame == 2 and not tx.pending and not rx.pending
    assert tx.last_aux_sent == rx.last_aux_sent == 0
    raw = photo_frame(np.arange(6*128*256, dtype=np.uint8).reshape(6, 128, 256), 0).tobytes()
    state = level5.bridge_state(level5.usb_controls(0, np.zeros(512, np.float32)))
    block = tx.warm_encoder.initial(raw, state, pipeline=True, three_way=True)
    level5.split_send(tx, key, Msg.INFER_REQ, block, time.monotonic()+1)
    assert restore(level5.split_receive((b, d, f), key, Msg.INFER_REQ, level5.RAW_SIZE+5, time.monotonic()+1), b'') == raw+state


@pytest.mark.parametrize('fault', ['digest', 'count', 'short', 'overdue', 'nan', 'missing'])
def test_panel_warmup_rejects_incomplete_proof(fault):
  digest = 'a'*64
  row = dict(reset_frames=10, output_sha256=digest, roundtrip_ms=[22.]*10)
  if fault == 'digest':
    row['output_sha256'] = 'b'*64
  if fault == 'count':
    row['reset_frames'] = 9
  if fault == 'short':
    row['roundtrip_ms'].pop()
  if fault == 'overdue':
    row['roundtrip_ms'][-1] = 250.01
  if fault == 'nan':
    row['roundtrip_ms'][0] = float('nan')
  with pytest.raises(ValueError, match='reset warm-up'):
    level5.verify_warmup(None if fault == 'missing' else row, digest)


@pytest.mark.parametrize('fault', ['guard', 'drift', 'invalid', 'late'])
def test_panel_warmup_aborts_before_live_stream(monkeypatch, fault):
  import numpy as np
  link = SimpleNamespace(links=[None, None])
  monkeypatch.setattr(level5, 'request_mss', lambda link: None)
  tags = []
  def send(link, key, kind, block, until):
    block.finish()
    tags.append(key)
  def guard():
    if fault == 'guard' and tags:
      raise ValueError('guard')
  def read(*args, **kwargs):
    if fault == 'invalid':
      return bytes(5164)
    if fault == 'late':
      monkeypatch.setattr(level5, 'OUTAGE_MS', 0)
    return level5.bridge_reply(np.full(2576, len(tags), np.float16), 1, 0)
  monkeypatch.setattr(level5, 'split_send', send)
  monkeypatch.setattr(level5, 'usb_receive', read)
  with pytest.raises(ValueError, match={'guard': 'guard', 'drift': 'output drift', 'invalid': 'bridge interval', 'late': 'Expired warm-up'}[fault]):
    level5.warm_candidate(link, b'key', guard)
  assert len(tags) == len(set(tags)) == (2 if fault == 'drift' else 1)
  assert not hasattr(link, 'warm_encoder')


def test_panel_reply_window_reverts_after_pressure():
  link = SimpleNamespace(both_retrans=0)
  for frame, (service, both, expected) in enumerate([(22_999_999, 0, 6), (23_000_000, 0, 2), (19, 0, 6),
                                                     (23_000_000, 1, 2), (19, 1, 6), (19, 2, 2)], 1):
    link.both_retrans = both
    level5.panel_reply_window(link, frame, service)
    assert link.FRONT_REPLY_MS == expected
    assert link.pace_copy is (level5.panel_copy_slot if expected == 6 else None)
  assert link.reply_windows == dict(normal=3, slow_service=1, paired_retrans=2)
  path = dict(reply_windows=link.reply_windows, request_pair=dict(both_retrans_intervals=2))
  level5.verify_reply_windows(path, 6)
  with pytest.raises(ValueError, match='window counts'):
    level5.verify_reply_windows(path, 7)
  path['request_pair']['both_retrans_intervals'] = 1
  with pytest.raises(ValueError, match='window counts'):
    level5.verify_reply_windows(path, 6)


@pytest.mark.parametrize('case', ['copy', 'conflict', 'future', 'intake', 'late_intake', 'future_intake', 'partial', 'deadline', 'end'])
def test_panel_idle_verifies_old_frames_only(case):
  import time
  from socket import socketpair
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  with ExitStack() as stack:
    a, b, c, d, e, f = [Link(stack.enter_context(s)) for _ in range(3) for s in socketpair()]
    rx = level5.PairedUSB((b, d), 2, eager=True, reserve=f, duplex=True, recovery=True)
    rx.three_way = rx.intake = True
    key, kind = os.urandom(32), Msg.INFER_RESP
    level5.usb_send(a, key+b'pair\x00', kind, 2, b'body')
    assert level5.usb_receive(rx, key, kind, 2, 4) == b'body'
    level5.usb_send(c, key+b'pair\x01', kind, 2, b'body')
    frame = 3 if case.startswith('future') else 2
    data = frame.to_bytes(4, 'little')+(b'' if case.endswith('intake') else b'bad' if case == 'conflict' else b'body')
    if case == 'partial':
      e.sock.sendall(b'J')
    else:
      level5.usb_send(e, key+b'reserve', kind, 1, b'end' if case == 'end' else data)
    deadline = time.perf_counter_ns() + (0 if case == 'deadline' else 25_000_000)
    if case in ('conflict', 'future', 'future_intake', 'end'):
      with pytest.raises(ValueError, match='Conflicting reserve|Unsolicited idle|Early reserve'):
        level5.panel_idle(rx, key, kind, deadline)
      return
    if case == 'late_intake':
      # Stall immediately after the authenticated receipt. Preserve the
      # duplicate for the next idle slot, never for the next prediction.
      now = [deadline-25_000_000]
      read = rx.read_reserve
      def stall(*args, **kwargs):
        data = read(*args, **kwargs)
        now[0] += 26_000_000
        return data
      with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(level5, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0], monotonic=time.monotonic))
        monkeypatch.setattr(rx, 'read_reserve', stall)
        assert level5.panel_idle(rx, key, kind, deadline) == (0, 0, 1)
        assert 2 in rx.pending and rx.next_rx == [3, 2] and rx.next_frame == 3
        assert level5.panel_idle(rx, key, kind, now[0]+25_000_000) == (1, 0, 0)
        assert not rx.pending and rx.next_rx == [3, 3] and rx.next_frame == 3
      return
    counts = level5.panel_idle(rx, key, kind, deadline)
    assert rx.next_frame == 3 and rx.rescue_first == 0
    if case in ('partial', 'deadline'):
      assert counts == (0, 0, 0) and 2 in rx.pending and f.rx.available == int(case == 'partial')
    else:
      assert counts == (1, int(case == 'copy'), int(case == 'intake'))
      assert not rx.pending and rx.next_rx == [3, 3]


@pytest.mark.parametrize('rows', [60, 68])
def test_panel_direct_luma_matches_interleaved_predictor(rows):
  import numpy as np
  source = np.random.default_rng(22).integers(0, 256, (6, rows, 256), dtype=np.uint8)
  raster = source[:4].reshape(2, 2, rows, 256).transpose(2, 0, 3, 1).reshape(rows*2, 512)
  expected = raster.copy()
  expected[:, 1:] = raster[:, 1:]-raster[:, :-1]
  actual = np.empty_like(expected)
  level5.OpeningBlocks.luma(source, actual)
  assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('server,elapsed,budget,readable,wait,front', [
  (False, .0004, .2, False, .0026, None),
  (False, .004, .2, False, 0., None),
  (False, .001, .0015, True, .0005, None),
  (True, .0003, None, False, .0017, 4),
  (True, .0005, None, True, .0015, 5.5),
  (True, .006, None, False, 0., 2)])
def test_panel_copy_slot_includes_first_write(monkeypatch, server, elapsed, budget, readable, wait, front):
  clock = [100.+elapsed]
  lane = object()
  link = SimpleNamespace(last_aux_sent=1, receive_reserve=server, request_started=(2, 100.), reply_start=100.,
                         reserve=SimpleNamespace(sock=lane))
  calls = []
  def select(read, write, errors, timeout):
    assert read == [lane] and not write and not errors
    calls.append(timeout)
    if not readable:
      clock[0] += timeout
    return (read if readable else []), [], []
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=select))
  level5.panel_copy_slot(link, 2, None if budget is None else 100.+budget)
  assert calls == pytest.approx([wait] if wait else [])
  if server:
    assert link.FRONT_REPLY_MS == pytest.approx(front)
  else:
    with pytest.raises(ValueError, match='Stale copy slot'):
      level5.panel_copy_slot(link, 3, None)
  link.last_aux_sent = 2
  level5.panel_copy_slot(link, 2, None)
  assert calls == pytest.approx([wait] if wait else [])


def test_panel_frames_alternate_without_mutating_prior():
  import numpy as np
  from openpilot.tools.nexo_usb.inference import photo_frame
  seed = np.random.default_rng(20).integers(0, 256, (6, 128, 256), dtype=np.uint8)
  photos = level5.PanelFrames(seed)
  prior = expected = None
  for i in [*range(258), 5998, 5999, 6000, 8999, 9000]:
    current = photos(i)
    if prior is not None:
      assert not np.shares_memory(current, prior) and np.array_equal(prior, expected)
    expected = photo_frame(seed, i)
    assert current.flags.c_contiguous and np.array_equal(current, expected)
    prior = current
  with pytest.raises(ValueError, match='fixture'):
    level5.PanelFrames(seed[..., :-1])


@pytest.mark.parametrize('direct', [False, True])
def test_panel_overlap_every_row_boundary(direct):
  import numpy as np
  encoder = level5.StreamEncoder(None)
  seed = np.random.default_rng(21).integers(0, 256, (6, 128, 256), dtype=np.uint8)
  assert encoder.matches.nbytes == 24576
  if direct:
    encoder.byte_flags = np.empty(seed.size, np.bool_)
  for x in range(-2, 3):
    for y in range(-2, 3):
      current = np.roll(seed, (y, x), axis=(1, 2))
      a = current[:, max(0, y):128+min(0, y), max(0, x):256+min(0, x)]
      b = seed[:, max(0, -y):128-max(0, y), max(0, -x):256-max(0, x)]
      assert encoder.overlap_equal(a, b)
      for column in (0, 7, 8, 127, 247, 248, -2, -1):
        a[-1, -1, column] ^= 1
        assert not encoder.overlap_equal(a, b)
        a[-1, -1, column] ^= 1


@pytest.mark.parametrize('case', ['ok', 'missing', 'order', 'fast', 'duplicate', 'wall', 'cpu', 'queue', 'arrival', 'finish',
                                  'guard_sum', 'guard_bool', 'guard_missing', 'wake_sum', 'wake_bool', 'wake_missing',
                                  'split_sum', 'split_bool', 'split_missing'])
def test_panel_tight_slots(case):
  import numpy as np
  times = [49_000_000, 44_999_999, 45_000_000, 48_000_000, 50_000_000, 47_000_000]
  trace = [(1, 2, 3, 4, 10, ns, 0, 0) for ns in times]
  evidence = level5.panel_observations(trace, np.zeros((6, 9), dtype=int), [None]*3, [70]*3, 0)
  report = dict(misses=0, trace=level5.bridge_trace(trace, 0, 3), panel_timing=evidence, first_lanes=[70]*3,
                idle_reserve_replies=0, idle_intake_receipts=0,
                response_pair=dict(reply_rescues=0, reply_rescue_first=0, receipts=5, reserve_ack_hints=5, reserve_quick_ack_supported=True))
  rows = evidence['tight_slots']
  assert evidence['tight_count'] == 4 and [r['frame'] for r in rows] == [4, 3, 5]
  assert len(evidence['slots']) == 1
  cost = rows[0]['write_cost'] = dict(wall_ns=3, cpu_ns=2, runqueue_ns=None)
  rows[0]['runqueue_split'] = dict(send_to_reply_ns=6, send_to_arrival_ns=2 if case == 'arrival' else 4,
                                  finish_ns=True if case == 'finish' else 2)
  split = rows[0]['runqueue_split']
  split.update(idle_to_send_ns=5, idle_through_guard_ns=3, guard_to_send_ns=2)
  split.update(idle_to_wake_ns=2, wake_to_guard_ns=1)
  split.update(wait_entry_late_ns=0, final_wake_late_ns=rows[0]['wake_ns'])
  if case == 'split_sum':
    split['wait_entry_late_ns'] = 1
  if case == 'split_bool':
    split['wait_entry_late_ns'] = False
  if case == 'split_missing':
    del split['final_wake_late_ns']
  if case == 'wake_sum':
    split.update(idle_to_wake_ns=3)
  if case == 'wake_bool':
    split.update(wake_to_guard_ns=True)
  if case == 'wake_missing':
    del split['idle_to_wake_ns']
  if case == 'guard_sum':
    split.update(guard_to_send_ns=1)
  if case == 'guard_bool':
    split.update(idle_through_guard_ns=4, guard_to_send_ns=True)
  if case == 'guard_missing':
    del split['idle_through_guard_ns']
  if case == 'wall':
    cost.update(wall_ns=4)
  if case == 'cpu':
    cost.update(cpu_ns=True)
  if case == 'queue':
    cost.update(runqueue_ns=-1)
  if case == 'ok':
    level5.verify_panel_observations(report)
    return
  if case == 'missing':
    evidence.update(tight_count=0, tight_slots=[])
  if case == 'order':
    rows.reverse()
  if case == 'fast':
    rows[-1].update(total_ns=44_999_999, encode_ns=44_999_986)
  if case == 'duplicate':
    rows[2] = rows[1]
  with pytest.raises(ValueError):
    level5.verify_panel_observations(report)


@pytest.mark.parametrize('result', ['ok', 'changed', 'missing', 'aborted'])
def test_panel_endurance_command(monkeypatch, capsys, result):
  def trial(mode, **options):
    assert mode == level5.NATIVE_USB and options['panel'] and options['soak']
    if result == 'aborted':
      raise RuntimeError('guard lost')
    usb = {} if result == 'missing' else dict(prefix_6001_sha256='0'*64 if result == 'changed' else level5.PANEL_BASELINE_SHA)
    return dict(status='native_usb_measured', diagnostic_panel=dict(simultaneous_pass=True),
                paths=dict(native_control=dict(recovery=dict(before_700ms=True)), native_tuned=dict(usb=usb)))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-panel-endurance'])
  assert level5.main() == int(result != 'ok')
  data = json.loads(capsys.readouterr().out)
  assert data['trial'] == 'jetlink_panel_endurance' and data['steady_frames'] == 9000
  assert data['previous_6001_identical'] is (result == 'ok')
  assert data['diagnostic_only'] and not data['driving_approved'] and level5.SOAK_FRAMES == 6000


def test_panel_endurance_worker(monkeypatch):
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  src = level5.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True,
                                 fused=True, soak=True, panel=True)
  scope = {}
  exec(level5.bundle_source(src), scope)
  assert scope['usb_count'](True) == level5.usb_count(True, soak=True) == 9000
  assert scope['PANEL_WARMUPS'] == 10 and scope['OUTAGE_MS'] == 250
  assert 'PanelFrames' not in scope and 'PANEL_BASELINE_SHA' not in scope


def test_panel_renderer_worker_opt_in(monkeypatch):
  options = dict(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True, soak=True, panel=True)
  assert 'renderer_worker' not in level5.native_usb_source(**options)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  scope = {}
  exec(level5.bundle_source(level5.native_usb_source(**options)), scope)
  assert scope['JETLINK_RENDERER'] and scope['SOAK_FRAMES'] == 9000
  assert scope['RENDERER_AUTH'] == level5.RENDERER_AUTH
  code = scope['RENDERER_CODE']
  compile(code, 'renderer', 'exec')
  assert 'hud.install_adapters(native=True)' in code and 'cluster.main(exit_on_error=False)' in code
  assert 'systemctl' not in code and 'setparam' not in code and 'panel_picture' not in code
  assert scope['RendererClock'].__base__ is scope['PanelClock']
  assert callable(scope['renderer_process']) and callable(scope['renderer_preflight'])


@pytest.mark.parametrize('fault', ['ok', 'stale', 'short', 'future', 'duplicate', 'exit', 'skip', 'regression', 'expired'])
def test_panel_renderer_receipts(monkeypatch, fault):
  import socket
  import struct
  monkeypatch.setattr(level5.time, 'monotonic_ns', lambda: 1_000_000_000)
  a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  with a, b:
    a.setblocking(False)
    clock = level5.RendererClock(a, SimpleNamespace(poll=lambda: 1 if fault == 'exit' else None))
    clock.start, clock.end = 880_000_000, 980_000_000
    b.send(struct.pack('!QQQQ', 850_000_000, 870_000_000, 1, 1))
    b.send(struct.pack('!QQQQ', 900_000_000, 915_000_000, 1, 11_000_000))
    last = (950_000_000, 965_000_000, 1, 14_000_000)
    if fault == 'skip':
      last = (*last[:2], 2, last[3])
    if fault == 'regression':
      last = (*last[:2], 0, last[3])
    if fault == 'future':
      last = (last[0], 1_000_000_001, *last[2:])
    if fault == 'expired':
      last = (*last[:3], 500_000_000)
    if fault == 'duplicate':
      last = (900_000_000, 915_000_000, 1, 11_000_000)
    b.send(b'x' if fault == 'short' else struct.pack('!QQQQ', *last))
    if fault == 'stale':
      monkeypatch.setattr(level5.time, 'monotonic_ns', lambda: 1_215_000_000)
    if fault not in ('ok', 'skip'):
      with pytest.raises(ValueError):
        clock.check()
      return
    clock.check()
    summary = clock.summary()
    assert summary['writes'] == 2 and summary['peak_render_and_output_ns'] == 29_000_000
    assert level5.panel_score(summary, .1, True)['simultaneous_pass'] is (fault == 'ok')


def test_panel_renderer_pacer_preserves_absolute_slots(monkeypatch):
  now = [10.]
  sleeps = []
  monkeypatch.setattr(level5.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(level5.time, 'sleep', sleeps.append)
  pacer = level5.RendererPacer()
  pacer.sleep(.02)
  now[0] += .053
  pacer.sleep(.02)
  now[0] += .2
  pacer.sleep(.02)
  assert sleeps == pytest.approx([.02, .017, .02])


@pytest.mark.parametrize('fault', ['ok', 'old', 'new', 'panel', 'recovery', 'abort'])
def test_panel_live_hud_command(monkeypatch, capsys, fault):
  def trial(mode, **options):
    assert mode == level5.NATIVE_USB and options['panel'] and level5.JETLINK_RENDERER and level5.SOAK_FRAMES == 9000
    if fault == 'abort':
      raise ValueError('Offroad lost')
    usb = dict(prefix_6001_sha256='0'*64 if fault == 'old' else level5.PANEL_BASELINE_SHA,
               received_sha256='0'*64 if fault == 'new' else level5.RENDERER_BASELINE)
    return dict(status='native_usb_measured', renderer_bench=dict(simultaneous_pass=fault != 'panel'),
                diagnostic_panel=dict(simultaneous_pass=True), paths=dict(native_control=dict(recovery=dict(before_700ms=fault != 'recovery')),
                                                                          native_tuned=dict(usb=usb)))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-live-hud'])
  assert level5.main() == int(fault != 'ok')
  result = json.loads(capsys.readouterr().out)
  assert result['trial'] == 'jetlink_live_hud' and result['diagnostic_only'] and not result['operating_service_changed']
  assert not result['physical_hud_verified'] and not result['vehicle_fallback_verified'] and not result['driving_approved']
  assert not level5.JETLINK_RENDERER and level5.SOAK_FRAMES == 6000


def test_panel_live_recovery_and_rejoin(monkeypatch):
  import numpy as np
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  items = [np.full(2576, i, np.float16) for i in range(4)]
  reference = [v.tobytes() for v in items]
  calls = []
  def replay(i, reset):
    calls.append((i, reset))
    return items[i]
  row = level5.panel_recovery(items, replay)
  assert calls == [(0, True), (1, False), (2, False)]*7
  assert level5.verify_recovery(row, reference)
  for bad in (dict(rejoin_sha256=''), dict(prepared_cpu=False), dict(attempt_ms={'late': 700, 'late237': 100}),
              dict(elapsed_ms=dict(row['elapsed_ms'], late237=149))):
    with pytest.raises(ValueError, match='Invalid recovery'):
      level5.verify_recovery(dict(row, **bad), reference)


def test_panel_renderer_prime_before_last_zero(monkeypatch):
  import numpy as np
  link = SimpleNamespace(links=[0, 1], reserve=2)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5, 'request_mss', lambda _: None)
  sends = []
  def send(lane, key, kind, seq, payload, *, timeout):
    assert 0 < timeout <= .25 and seq == 1
    sends.append((lane, key, payload))
  monkeypatch.setattr(level5, 'usb_send', send)
  monkeypatch.setattr(level5, 'split_send', lambda *args: sends.append('warm'))
  monkeypatch.setattr(level5, 'usb_receive', lambda *a, **kw: level5.bridge_reply(np.zeros(2576, np.float16), 100, 0))
  result = level5.warm_candidate(link, b'key', lambda: None)
  assert result['reset_frames'] == 10
  assert sends == ['warm']*9+[(i, b'keyprime'+bytes([i]), bytes(12288)) for i in range(3)]+['warm']


@pytest.mark.parametrize('mode', ['ok', 'requested', 'active', 'standby', 'auth', 'socket', 'onroad'])
def test_panel_live_renderer_preflight(monkeypatch, mode):
  from openpilot.tools.jetson import display_owner, snapshot, state
  sample = panel20_idle()
  if mode == 'onroad':
    sample['params']['IsOnroad'] = 'MQ=='
  monkeypatch.setattr(snapshot, 'read_snapshot', lambda: sample)
  monkeypatch.setattr(display_owner, 'hud_requested', lambda: mode == 'requested')
  monkeypatch.setattr(state, 'read_fresh', lambda path, *_: mode == 'active' if path.name == 'hud-status.json' else mode != 'standby')
  monkeypatch.setattr(os, 'access', lambda path, flag: path == level5.RENDERER_AUTH and flag == os.R_OK and mode != 'auth')
  monkeypatch.setattr(Path, 'is_socket', lambda path: mode != 'socket')
  if mode == 'ok':
    assert level5.renderer_preflight() == sample['hud_ncm_session']
  else:
    with pytest.raises(ValueError):
      level5.renderer_preflight()


@pytest.mark.parametrize('vehicle', [dict(gear_view=dict(gear='drive')), dict(gear_view=dict(gear='park')),
                                     dict(gear_view=dict(can_ok=True)), dict(alive=dict(can=True))])
def test_panel_home_vehicle_veto(monkeypatch, vehicle):
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  idle = panel20_idle()
  assert level5.panel_session(idle) == idle['hud_ncm_session']
  with pytest.raises(ValueError, match='Vehicle signal'):
    level5.panel_session(dict(idle, **vehicle))
  with pytest.raises(ValueError, match='display_requested'):
    level5.panel_session(dict(idle, params=dict(IsOnroad='MQ==')))


def test_panel_home_draw_only(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from openpilot.selfdrive.carrot.cluster import cluster_simulator
  scenes, labels, modes = [], [], []
  class Renderer:
    def _draw_text(self, text, *_args, **_kwargs):
      labels.append(text)

    def set_screen_mode(self, mode):
      modes.append(mode)
  evidence = dict(seq=0)
  def draw(ui, state):
    assert modes[-1] == 0
    scenes.append(state)
  ui = level5.home_renderer(Renderer, draw, cluster_simulator.ClusterSimulator(), cluster_simulator.RandomInputSource(), evidence)()
  source = dict(onroad=False, gear='unknown')
  for _ in range(160):
    ui.render(source)
  assert source == dict(onroad=False, gear='unknown') and not hasattr(Renderer, 'render')
  assert len(scenes) == evidence['seq'] == 160 and labels == ['모의 주행  /  SIM']*160
  assert all(not frame.onroad and frame.gear_text == 'D' and frame.lanes for frame in scenes)
  assert evidence['speed'] > 0 and any(frame.left_signal for frame in scenes)


@pytest.mark.parametrize('fault', ['ok', 'sequence', 'wrong_source', 'stuck', 'encode', 'range', 'late', 'peak', 'write', 'empty',
                                   'drift', 'missing', 'cpu', 'cpu_report', 'old_size', 'drain', 'chunks', 'partial_write', 'volume', 'unit'])
def test_panel_home_scene_receipts(monkeypatch, fault):
  import socket
  import struct
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5.time, 'monotonic_ns', lambda: 1_000_000_000)
  with ExitStack() as stack:
    read, write = [stack.enter_context(sock) for sock in socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)]
    read.setblocking(False)
    clock = level5.RendererClock(read, SimpleNamespace(poll=lambda: None))
    clock.start, clock.end = 900_000_000, 1_000_000_000
    for i in range(2):
      at = clock.start + i*50_000_000
      receipt = struct.pack('!QQQQ', at, at+20_000_000, 0, 9_000_000)
      if fault != 'wrong_source':
        receipt += struct.pack('!QIIQII', at+(25_000_000 if fault == 'encode' else 12_000_000),
                               1 if fault == 'sequence' else i+1, 5000 if fault == 'stuck' else 5000+i,
                               8_000_001 if fault == 'write' else 5_000_000+i, 0 if fault == 'empty' else 23400+i,
                               9_000_000 if fault == 'cpu' else 300000+i)
        if fault != 'old_size':
          receipt += struct.pack('!IQQ', 0 if fault == 'chunks' else 1, 4_000_000 if fault == 'drain' else 1_000_000, 3_000_000)
      write.send(receipt)
    if fault in ('sequence', 'wrong_source', 'encode', 'write', 'empty', 'cpu', 'old_size', 'drain', 'chunks'):
      with pytest.raises(ValueError):
        clock.check()
      return
    clock.check()
    row = clock.summary()
    assert row['source'] == 'cluster_sim_drive' and row['peak_output_ns'] == 8_000_000
    assert row['peak_encode_wait_ns'] == 12_000_000 and row['late_total'] == 0
    assert row['worst_scene_write'] == dict(send_ns=5_000_001, send_bytes=23401, output_cpu_ns=300001,
                                            chunks=1, drain_ns=1_000_000, payload_write_ns=3_000_000)
    assert (row['encoded_bytes'], row['largest_unit_bytes']) == (46801, 23401)
    if fault == 'volume':
      row['encoded_bytes'] = 23400
    if fault == 'unit':
      del row['largest_unit_bytes']
    if fault == 'partial_write':
      del row['worst_scene_write']['drain_ns']
    assert row['peak_send_ns'] == 5_000_001
    if fault == 'cpu_report':
      row['worst_scene_write']['output_cpu_ns'] = True
    if fault == 'drift':
      row['peak_send_ns'] = 5_000_000
    if fault == 'missing':
      del row['worst_scene_write']
    if fault == 'ok':
      level5.validate_home_scene(row)
      return
    if fault == 'range':
      row['speed_range_centi_kph'][0] = -1
    if fault == 'late':
      row['late_total'] = 1
    if fault == 'peak':
      row['peak_encode_wait_ns'] = 1
    with pytest.raises(ValueError):
      level5.validate_home_scene(row)


@pytest.mark.parametrize('case', ['pass', 'delay', 'old', 'drift', 'renderer', 'abort', 'slow', 'wrong', 'offroad_view', 'partial',
                                  'peak', 'first', 'equal_peak', 'equal_first', 'skip', 'service', 'late_panel', 'short_panel', 'static', 'original'])
def test_panel_home_cli(monkeypatch, capsys, case):
  def trial(mode, **options):
    assert mode == level5.NATIVE_USB and options['panel'] and level5.HOME_HUD and level5.JETLINK_RENDERER
    assert level5.SOAK_FRAMES == 9000
    if case == 'abort':
      raise ValueError('Offroad lost')
    usb = dict(prefix_6001_sha256='0'*64 if case == 'old' else level5.PANEL_BASELINE_SHA,
               received_sha256='0'*64 if case == 'drift' else level5.RENDERER_BASELINE)
    renderer = dict(source='cluster_live_offroad' if case == 'offroad_view' else 'cluster_sim_drive', writes_20fps=True,
                    render_and_output_within_50ms=True, simultaneous_pass=case != 'renderer')
    usb.update(steady_slot_hz=20, misses=0, skipped=int(case == 'skip'), service_over_50ms=int(case == 'service'),
               first_ms={'first': 50.000001, 'equal_first': 50}.get(case, 49.999999),
               worst_ms=dict(total={'peak': 50.000001, 'equal_peak': 50}.get(case, 49.999999)))
    panel = dict(missed=0, skipped=0, late_total=0, writes=8999 if case == 'short_panel' else 9000,
                 peak_render_and_output_ns=50_000_000+int(case == 'late_panel'))
    tuned = dict(usb=usb, panel20=panel, sample_20hz_exact=case != 'slow', sample_byte_identical=case != 'wrong',
                 original=[int(case == 'original')]+[0]*5, static_original=[int(case == 'static')]+[0]*5)
    return dict(status='native_usb_measured', frames=9000 if case == 'partial' else 9001, renderer_bench=renderer,
                paths=dict(native_control=dict(recovery=dict(before_700ms=True, before_237ms=case != 'delay')), native_tuned=tuned))
  monkeypatch.setattr(level5, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-home-hud'])
  assert level5.main() == int(case != 'pass')
  report = json.loads(capsys.readouterr().out)
  assert report['home_bench']['passed'] is (case == 'pass')
  assert report['simulated_drive'] and report['trial'] == 'jetlink_home_hud'
  assert not any(report[k] for k in ('operating_service_changed', 'vehicle_data_published', 'driving_approved',
                                      'physical_hud_verified', 'vehicle_fallback_verified', 'hud_concurrency_verified'))
  assert not level5.HOME_HUD and not level5.JETLINK_RENDERER and level5.SOAK_FRAMES == 6000


def test_panel_home_worker(monkeypatch):
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  scope = {}
  raw = level5.native_usb_source(tuned=True, stem=True, front_gpu=True, policy_gpu=True, bundle=True, middle=True,
                                fused=True, soak=True, panel=True)
  worker = level5.bundle_source(raw)
  assert len(shlex.quote(worker).encode()) < 130000
  exec(worker, scope)
  code = scope['RENDERER_CODE']
  compile(code, 'home', 'exec')
  assert scope['HOME_HUD'] and 'HOME_HUD = True' in code and 'def home_renderer(' in code
  assert 'ClusterSimulator()' in code and 'RandomInputSource()' in code and 'panel_session(read_snapshot())' in code
  assert code.index("evidence['seq'] == 1") < code.index('super().submit_rgba') and 'seq-1, speed' in code
  assert not any(word in code for word in ('systemctl', 'PubMaster', 'put_bool', 'setparam', 'IsOnroad ='))


def test_panel_home_recovery_deadline(monkeypatch):
  import numpy as np
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  items = [np.full(2576, i, np.float16) for i in range(4)]
  reference = [v.tobytes() for v in items]
  row = level5.panel_recovery(items, lambda i, reset: items[i])
  assert level5.verify_recovery(row, reference) and row['deadline_ms'] == 50
  assert row['before_237ms'] and set(row['attempt_ms']) == {'late', 'late237'}
  assert set(row['recompute_ms']) == set(row['quarantine_ms']) == set(row['elapsed_ms'])
  with pytest.raises(ValueError, match='recovery stages'):
    level5.verify_recovery(dict(row, recompute_ms=dict(row['recompute_ms'], late=999)), reference)
  row['elapsed_ms']['late'] = 237
  row['recompute_ms']['late'] = 237-row['quarantine_ms']['late']
  assert level5.verify_recovery(row, reference) and not row['before_237ms']
  with pytest.raises(ValueError):
    level5.verify_recovery(dict(row, deadline_ms=150), reference)


@pytest.mark.parametrize('head', [136, 124, 104])
@pytest.mark.parametrize('fault', ['length', 'short', 'outside_home', 'body', 'legacy', 'ok'])
def test_home_three_block_raster(monkeypatch, fault, head):
  import time
  import zstandard as zstd
  from openpilot.tools.nexo_usb.inference import photo_planes, photo_frame
  for name in ('HOME_HUD', 'JETLINK_RENDERER', 'JETLINK_PANEL', 'JETLINK_MIDDLE', 'USB_BALANCED'):
    monkeypatch.setattr(level5, name, True)
  photo = photo_frame(photo_planes(Path(__file__).resolve().parents[4] / 'tinygrad_repo/test/models/efficientnet/car.jpg'), 0).tobytes()
  state = bytes(level5.RAW_SIZE-level5.IMAGE_SIZE)
  encoder = level5.StreamEncoder(zstd.ZstdCompressor(level=1))
  encoder.short_head = head == 104
  encoder.medium_head = head == 124
  blocks = encoder.initial(photo, state, pipeline=True, three_way=True)
  blocks.release_ns = time.perf_counter_ns()
  pieces = []
  def send(lane, secret, kind, seq, payload, timeout):
    # The next stage is not transformed until the preceding write.
    assert len(blocks.rows) == (120 if not pieces else 72)
    pieces.append(payload)
    lane.last_send = dict(bytes_written=len(payload)+64)
  monkeypatch.setattr(level5, 'usb_send', send)
  monkeypatch.setattr(level5, 'usb_receive', lambda *args, **kw: pieces.pop(0))
  lanes = [SimpleNamespace() for _ in range(3)]
  link = SimpleNamespace(links=lanes[:2], reserve=lanes[2], three_way=True)
  level5.split_send(link, b'key', 1, blocks, time.monotonic()+1)
  assert pieces[0][0] == 10 and link.last_send['tail_encode_ns'] > 0
  writes = link.last_send['opening_write_ns']
  assert 0 < writes[0] < writes[1] < writes[2]
  decoder = zstd.ZstdDecompressor().decompressobj()
  assert len(decoder.decompress(pieces[0][1:])) == head*512
  assert len(decoder.decompress(pieces[1])) == (184-head)*512
  if fault == 'legacy':
    pieces[0] = b'\x09'+pieces[2][8:12]+pieces[0][1:]
    pieces[2] = len(pieces[0]).to_bytes(4, 'little')+pieces[2][4:8]+pieces[2][12:]
  if fault == 'short':
    pieces[2] = pieces[2][:8]
  if fault == 'length':
    pieces[1] += b'x'
  if fault == 'outside_home':
    monkeypatch.setattr(level5, 'HOME_HUD', False)
  if fault == 'body':
    pieces[2] = pieces[2][:8]+bytes([pieces[2][8]^1])+pieces[2][9:]
  def restore():
    packet = level5.split_receive(lanes, b'key', 1, level5.RAW_SIZE+5, time.monotonic()+1)
    checksum, proof = level5.home_receiver_crc()
    with level5.usb_decode(strips=True, reuse=True, checksum=checksum) as decode:
      raw = decode(packet, b'')
      assert proof['checked'] == 1 and proof['accelerated'] == int(proof['backend'] == 'libdeflate')
      return raw
  if fault in ('ok', 'legacy'):
    assert restore() == photo+state
  else:
    with pytest.raises(ValueError, match='checksum' if fault == 'body' else 'Invalid staged raster'):
      restore()


@pytest.mark.parametrize('mirror', [True, False])
def test_home_gpu_pack_mirror_and_padding(mirror):
  from contextlib import contextmanager
  import numpy as np
  data = np.zeros((2880, 464), np.uint8)
  data[:, 462:] = 255
  data[1920:, :462] = 128
  class UI:
    @contextmanager
    def render_to_nv12_buffer(self, state, *layout, flip_x):
      assert layout == (462, 1920, 464, 1920, 960, 464*1920, data.size)
      assert flip_x is not mirror
      yield data
  source = object()
  def guard(fn, current):
    assert current() is source
    return fn
  level5.home_nv12_capture(UI, SimpleNamespace(guarded_capture=guard, _vehicle_source=source))
  ui = UI()
  for _ in range(2):
    with ui.render_to_rgba_buffer(None, portrait_upload=True, output_width=462, output_height=1920, flip_x=mirror) as (raw, w, h):
      assert len(raw) == w*h*3//2 and raw.obj is ui._sim_planes
      assert raw == data[:, :462].tobytes()
  with pytest.raises(ValueError, match='panel layout'), ui.render_to_rgba_buffer(
      None, portrait_upload=False, output_width=1920, output_height=462, flip_x=mirror):
    pass


def test_home_nv12_encoder_layout():
  class Pipeline:
    encoder_width, encoder_height = 462, 1920
    def _ffmpeg_command(self, ffmpeg, encoder, output_muxer):
      return [ffmpeg, '-pix_fmt', 'rgba', '-i', 'pipe:0', '-pix_fmt', 'yuv420p', '-g', '1']
    def _write_all(self, fd, data, size):
      assert size == len(data) == 462*1920*3//2
  pipe = level5.home_nv12_pipeline(Pipeline)()
  assert pipe._ffmpeg_command('ffmpeg', 'libx264', 'avi')[2:] == ['nv12', '-i', 'pipe:0', '-pix_fmt', 'nv12', '-g', '1']
  with pytest.raises(ValueError, match='encoder layout'):
    pipe._ffmpeg_command('ffmpeg', 'other', 'avi')
  pipe._write_all(1, bytes(462*1920*3//2), 462*1920*4)
  with pytest.raises(ValueError, match='Incomplete'):
    pipe._write_all(1, b'x', 462*1920*4)


@pytest.mark.parametrize('server,remaining,expected', [
  (True, .24, .002), (True, .231, .002), (False, .245, .003), (False, .241000001, .003),
  (False, .241, .001), (False, .236000001, .001), (False, .236, 0), (False, .231, 0), (False, .2275, 0),
  (False, .234895753, 0), (False, .225751753, 0),  # 1284a3b2 frames 4970 and 8413
])
def test_home_copy_budget(monkeypatch, server, remaining, expected):
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  link = SimpleNamespace(last_aux_sent=0, receive_reserve=server, request_started=(2, 100.), reply_start=100.,
                         home_probe_ms=4, reserve=SimpleNamespace(sock=object()))
  waits = []
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: 100.+sum(waits)))
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=lambda *args: waits.append(args[-1])))
  level5.panel_copy_slot(link, 2, 100.+remaining)
  assert waits == pytest.approx([expected] if expected else [])
  if server:
    assert link.FRONT_REPLY_MS == pytest.approx(2)


@pytest.mark.parametrize('mask', [{0, 1, 2, 3}, {0}, {1, 2}, None])
def test_home_sender_inherits_affinity(monkeypatch, mask):
  def read(tid):
    assert tid == 0
    if mask is None:
      raise PermissionError
    return mask
  monkeypatch.setattr(os, 'sched_setaffinity', lambda *_: pytest.fail('sender changed affinity'))
  monkeypatch.setattr(os, 'sched_getaffinity', read)
  expected = dict(mode='unavailable') if mask is None else dict(mode='inherited', active=sorted(mask))
  assert level5.home_sender_status() == expected


@pytest.mark.parametrize('delay', [0, 18_133_619, -100_000])
def test_home_wake_preserves_target(monkeypatch, delay):
  target = 50_000_000
  clock = [0]
  sleeps = []
  def sleep(seconds):
    sleeps.append(round(seconds*1e9))
    clock[0] += sleeps[-1]+(delay if len(sleeps) == 1 else 0)
  def now():
    clock[0] += 10_000
    return clock[0]
  monkeypatch.setattr(level5.time, 'perf_counter_ns', now)
  monkeypatch.setattr(level5.time, 'sleep', sleep)
  level5.home_wait(target)
  assert sleeps[0] == target-10_000 and clock[0] >= target
  assert len(sleeps) == (2 if delay < 0 else 1)
  if delay > 0:
    assert clock[0] >= target+delay
  level5.home_wait(target)
  assert len(sleeps) == (2 if delay < 0 else 1)


@pytest.mark.parametrize(('value', 'expected'), [(b'438 800 20\n', 800), (b'3 0 9', 0), (b'3 bad 8', None), (b'', None), (None, None)])
def test_home_scheduler_evidence(monkeypatch, value, expected):
  def read(path):
    assert str(path) == '/proc/thread-self/schedstat'
    if value is None:
      raise PermissionError
    return value
  monkeypatch.setattr(Path, 'read_bytes', read)
  assert level5.home_runqueue_ns() == expected


@pytest.fixture
def home_index(monkeypatch):
  import hashlib
  import numpy as np
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(level5, flag, True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  rows = [np.full(2576, i % 251, np.float16) for i in range(9001)]
  digest = hashlib.sha256()
  for v in rows:
    digest.update(v)
  monkeypatch.setattr(level5, 'RENDERER_BASELINE', digest.hexdigest())
  times = dict(late=130, late237=130, closed=80, stale=80, short=80, nan=80, auth=80)
  recovery = dict(scope='jetson_cpu_socketpair', deadline_ms=50, cooldown_ms=5000, delayed_ms=700,
                  elapsed_ms=times, rejoin_sha256=hashlib.sha256(rows[3]).hexdigest(), rejoin_frame=3,
                  prepared_cpu=True, attempt_ms=dict(late=700, late237=237), vehicle_fallback_verified=False,
                  quarantine_ms={k: t-80 for k, t in times.items()}, recompute_ms=dict.fromkeys(times, 80),
                  same_frame_sha256=hashlib.sha256(rows[1].tobytes()*7).hexdigest())
  return rows, dict(mode='local_cpu', frames=len(rows), seed_sha256='seed', recovery=recovery, output_sha256=digest.hexdigest())


def test_home_index_round_trip_with_shipped_worker(home_index):
  from concurrent.futures import ThreadPoolExecutor
  import hashlib
  import socket
  rows, record = home_index
  scope = {}
  exec(level5.bundle_source(level5.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True,
                                                    bundle=True, middle=True, fused=True, soak=True, panel=True)), scope)
  packet = scope['home_reference_packet'](rows, record)
  assert len(packet) == 308512 and record['reference_transfer']['blocks'] == 19
  results, checks = [], []
  with ExitStack() as stack:
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    a, b = [level5.bench_tcp(stack.enter_context(sock)) for sock in socket.socketpair()]
    key = os.urandom(32)
    task = pool.submit(scope['send_home_reference'], a, key, packet, record)
    output = level5.receive_home_reference(b, key, 'seed', results, lambda: checks.append(1))
    task.result(timeout=2)
    assert output['recovery']['before_237ms'] and output['recovery']['before_700ms']
    assert len(checks) == 21
    assert results[:4] == [v.tobytes() for v in rows[:4]]
    assert results[4:] == [hashlib.sha256(v).digest() for v in rows[4:]]
    assert all(level5.home_output_token(i, row.tobytes()) == results[i] for i, row in enumerate(rows))
    rows[251][0] = -0.
    assert rows[251][0] == 0 and level5.home_output_token(251, rows[251].tobytes()) != results[251]
    with pytest.raises(ValueError, match='history'):
      scope['home_reference_packet'](rows, record)


@pytest.mark.parametrize('fault', ['header', 'disconnect', 'timeout', 'receipt', 'digest', 'short', 'count',
                                  'seed', 'guard', 'layout', 'baseline', 'recovery', 'auth', 'sequence'])
def test_home_index_failure_is_atomic(monkeypatch, home_index, fault):
  from openpilot.tools.jetson.transport.base import LinkError, LinkTimeout
  rows, record = home_index
  payload = level5.home_reference_packet(rows, record)
  if fault == 'count':
    record['frames'] -= 1
  if fault == 'seed':
    record['seed_sha256'] = 'other'
  if fault == 'layout':
    record['reference_transfer']['blocks'] -= 1
  if fault == 'baseline':
    record['output_sha256'] = 'a'*64
  if fault == 'recovery':
    record['recovery']['rejoin_sha256'] = 'a'*64
  if fault == 'digest':
    payload = payload[:-1]+bytes([payload[-1]^1])
  key = os.urandom(32)
  sent, results = [], []
  def check():
    if fault == 'guard':
      raise RuntimeError('Offroad lost')
  def recv(timeout):
    assert timeout == .25
    seq = len(sent)+1
    sent.append(seq)
    if (fault == 'header' and seq == 1) or (fault == 'disconnect' and seq == 3):
      raise LinkError('private data')
    if fault == 'timeout' and seq == 3:
      raise LinkTimeout('private data')
    body = json.dumps(record).encode() if seq == 1 else payload[(seq-2)*16384:(seq-1)*16384]
    if fault == 'short' and seq == 20:
      body = body[:-1]
    from openpilot.selfdrive.modeld.jetlink.protocol import Msg
    if fault == 'sequence' and seq == 2:
      seq += 1
    tag = level5.usb_tag(b'wrong' if fault == 'auth' and seq == 2 else key, Msg.INFER_RESP, seq, body)
    return SimpleNamespace(msg_type=Msg.INFER_RESP, seq=seq, payload=memoryview(tag+body), flags=0)
  def send(*args, **kwargs):
    assert fault == 'receipt'
    raise LinkError('private data')
  with pytest.raises((ValueError, RuntimeError)) as exc:
    level5.receive_home_reference(SimpleNamespace(recv=recv, send=send), key, 'seed', results, check)
  assert results == [] and 'private data' not in str(exc.value)
  if fault in ('disconnect', 'timeout'):
    assert 'block 2/19' in str(exc.value) and 'received=16384/308512' in str(exc.value)
  if fault in ('receipt', 'header'):
    assert fault in str(exc.value)
  if fault in ('digest', 'short', 'recovery', 'receipt'):
    assert sent[-1] == 20


def test_home_jetson_rejects_byte_drift_before_feedback(monkeypatch):
  import numpy as np
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  expected = np.zeros(2576, np.float16)
  changed = expected.copy()
  changed[0] = -0.
  image = bytes(level5.IMAGE_SIZE)
  raw = image+level5.usb_controls(0, np.zeros(512, np.float32)).tobytes()
  monkeypatch.setattr(level5, 'usb_receive', lambda *args: b'data')
  monkeypatch.setattr(level5, 'usb_send', lambda *args: pytest.fail('sent a changed result'))
  monkeypatch.setattr(level5, 'usb_count', lambda _: 0)
  with pytest.raises(ValueError, match='Jetson original output drift at frame 0'):
    level5.usb_serve(None, b'key', spec, lambda *_: changed, [image], lambda *_: raw, original=[expected])


@pytest.mark.parametrize('cause,code', [('timeout', 'timeout'), ('socket', 'errno=104'), ('closed', 'peer_closed')])
def test_home_sender_failure_diagnostic(monkeypatch, capsys, cause, code):
  from openpilot.tools.jetson.transport.base import LinkError
  def send(link, key, kind, seq, payload, *, timeout):
    assert timeout == .25
    if seq == 2:
      errors = {'timeout': LinkError('NCM message send deadline expired'), 'socket': ConnectionResetError(104, 'private'),
                'closed': LinkError('NCM peer disconnected')}
      raise LinkError('private') from errors[cause]
  monkeypatch.setattr(level5, 'usb_send', send)
  with pytest.raises(RuntimeError, match='block 1: '+code):
    level5.send_home_reference(None, b'private', b'data', {})
  assert capsys.readouterr().err.strip() == 'Jetson panel_reference block 1: '+code


@pytest.mark.parametrize('failure', ['scalar', 'shape', 'nan', 'exception'])
def test_panel_recurrent_fault_blocks_continuation_until_clean_reset(spec, monkeypatch, failure):
  import numpy as np
  from jetlink.queues import PolicyQueues

  monkeypatch.setattr(level5, 'JETLINK_PANEL', True)
  resets = []
  reset = PolicyQueues.reset
  def observe(queue):
    reset(queue)
    for ring in (queue.img_q, queue.big_img_q, queue.feat_q, queue.desire_q):
      assert ring.head == 0 and not ring.buf.any()
    resets.append(True)
  monkeypatch.setattr(PolicyQueues, 'reset', observe)

  calls = []
  def forward(feeds):
    calls.append(tuple(id(value) for value in feeds.values()))
    if len(calls) == 6 and not resets:
      if failure == 'exception':
        raise RuntimeError('injected')
      return {'outputs': np.full((1, 2576), np.nan, np.float16)}
    if resets:
      assert not any(x.any() for x in feeds.values())
    return Reference().run(feeds)

  run = level5.usb_runner(spec, SimpleNamespace(run=forward), None, 'native2')
  image = np.ones(spec.warped_shape, np.uint8)
  packed = np.ones(spec.packed_nelem, np.float32)
  for _ in range(5):
    run(image, packed)
  if failure == 'scalar':
    packed[-1] = np.inf
  with pytest.raises((ValueError, RuntimeError), match='Invalid panel|injected|finite contract'):
    run(image, packed[:-1] if failure == 'shape' else packed)
  assert resets == [True] and len(calls) == (5 if failure in ('scalar', 'shape') else 6)
  image.fill(0)
  packed.fill(0)
  with pytest.raises(ValueError, match='explicit reset'):
    run(image, packed)
  run.reset()
  assert not run(image, packed).any()
  assert resets == [True, True] and len(set(calls)) == 1


@pytest.mark.parametrize(('relative', 'mode'), [(80, 'bytes'), (95, 'words'), (110, 'words')])
def test_home_overlap_selection(monkeypatch, relative, mode):
  import numpy as np
  enc = level5.StreamEncoder(None)
  clock = iter(v for i in range(8) for j in (i % 2, 1-i % 2) for v in (0, relative if j else 100))
  monkeypatch.setattr(level5.time, 'thread_time_ns', lambda: next(clock))
  noise = np.random.default_rng(3).integers(0, 256, (6, 128, 256), dtype=np.uint8)
  assert enc.tune_overlap(noise) == dict(mode=mode, words_cpu_ns=100, bytes_cpu_ns=relative)
  assert (enc.byte_flags is not None) == (mode == 'bytes')
  assert not enc.hits and not enc.prediction


@pytest.mark.parametrize(('home', 'ready_ns', 'expected'), [(True, None, 50), (False, None, 50),
                                                           (True, 46, 46), (True, 45, 45)])
def test_home_idle_single_release(monkeypatch, home, ready_ns, expected):
  monkeypatch.setattr(level5, 'HOME_HUD', home)
  now, calls = [0], []
  link = SimpleNamespace(reply_count=0, receipts=0, reserve=SimpleNamespace(sock=object()), pending={})
  def poll(sockets, _, unused, seconds):
    calls.append(round(seconds*1e9))
    now[0] += ready_ns*1_000_000 if ready_ns else calls[-1]
    return (sockets if ready_ns else [], [], [])
  monkeypatch.setattr(level5.select, 'select', poll)
  monkeypatch.setattr(level5.time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(level5.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+round(seconds*1e9)))
  assert level5.panel_idle(link, None, None, 50_000_000) == (0, 0, 0)
  assert calls == [50_000_000] and now[0] == expected*1_000_000
  level5.home_wait(50_000_000)
  assert now[0] == 50_000_000


@pytest.mark.parametrize('case', ['limited', 'root', 'rt', 'deny', 'boost', 'limit28', 'limit29', 'limit30', 'unlimited', 'abort', 'restore_error'])
def test_home_sender_restores_ordinary_priority(monkeypatch, case):
  import resource
  writes = []
  def set_nice(kind, pid, value):
    assert (kind, pid) == (os.PRIO_PROCESS, 0)
    if case == 'deny':
      raise PermissionError
    writes.append(value)
  limit = {'limited': 23, 'limit28': 28, 'limit29': 29, 'limit30': 30, 'unlimited': resource.RLIM_INFINITY}.get(case, 24)
  monkeypatch.setattr(resource, 'getrlimit', lambda _: (limit, limit))
  monkeypatch.setattr(os, 'geteuid', lambda: 0 if case == 'root' else 1000)
  monkeypatch.setattr(os, 'sched_getscheduler', lambda pid: os.SCHED_FIFO if case == 'rt' else os.SCHED_OTHER)
  monkeypatch.setattr(os, 'setpriority', set_nice)
  monkeypatch.setattr(os, 'getpriority', lambda *_: -4 if case == 'restore_error' and len(writes) == 2 else (writes or [0])[-1])
  status = {}
  def run():
    with level5.home_sender_window(status):
      if case == 'abort':
        raise RuntimeError('Offroad lost')
  if case == 'abort':
    with pytest.raises(RuntimeError, match='Offroad lost'):
      run()
  elif case == 'restore_error':
    with pytest.raises(ValueError, match='restore failed'):
      run()
  else:
    run()
  if case in ('boost', 'limit28', 'limit29', 'limit30', 'unlimited', 'abort', 'restore_error'):
    assert writes == [{'limit28': -8, 'limit29': -8, 'limit30': -10, 'unlimited': -10}.get(case, -4), 0]
    assert ('restored_nice' in status) == (case != 'restore_error')
  else:
    assert not writes and status['priority'] == ('denied' if case == 'deny' else 'inherited')


@pytest.mark.parametrize(('frame', 'wake', 'guard', 'encode', 'phase'),
                         [(1727, 102374, 863412, 19886381, 'encode'), (2360, 3259089, 14171947, 10049942, 'guard'),
                          (8333, 43281727, 134513, 66125, 'wake')])
def test_home_sender_gaps(frame, wake, guard, encode, phase):
  gaps = level5.home_sender_gaps(dict(frame=frame, prep_late_ns=0, wait_late_ns=wake, guard_ns=guard+100,
                                     encode_ns=encode+200, guard_cpu_ns=100, encode_cpu_ns=200,
                                     idle_through_reply_runqueue_ns=45_185_103))
  assert gaps == dict(prep=0, wake=wake, guard=guard, encode=encode)
  assert max(gaps, key=gaps.get) == phase


def test_home_native_crop_validation():
  import numpy as np
  compare = level5.home_native_overlap()
  if compare is None:
    pytest.skip('Host compiler or executable temp storage unavailable')
  seed = np.random.default_rng(102).integers(0, 256, (6, 128, 256), dtype=np.uint8)
  readonly = np.frombuffer(seed.tobytes(), np.uint8).reshape(seed.shape)
  for x in range(-2, 3):
    for y in range(-2, 3):
      shifted = np.roll(seed, (y, x), axis=(1, 2))
      a = shifted[:, max(y, 0):128+min(y, 0), max(x, 0):256+min(x, 0)]
      b = readonly[:, max(-y, 0):128-max(y, 0), max(-x, 0):256-max(x, 0)]
      assert compare(a, b) and compare(b, a)
      for idx in [(0, 0, 0), (3, 61, 128), (5, -1, -1)]:
        a[idx] ^= 1
        assert not compare(a, b)
        a[idx] ^= 1
  for bad in (seed[1:], seed[:, :-3], seed[:, :, :-3], seed[:, ::-1], seed.astype(np.int8), seed.ravel()):
    with pytest.raises(ValueError, match='layout'):
      compare(bad, bad)


@pytest.mark.parametrize(('speed', 'mode'), [(70, 'native'), (79, 'bytes'), (105, 'bytes')])
def test_home_native_requires_measured_win(monkeypatch, speed, mode):
  import numpy as np
  enc = level5.StreamEncoder(None)
  clock = iter(v for i in range(8) for j in range(i, i+3) for v in (0, (100, 80, speed)[j%3]))
  monkeypatch.setattr(level5.time, 'thread_time_ns', lambda: next(clock))
  noise = np.random.default_rng(10).integers(0, 256, (6, 128, 256), dtype=np.uint8)
  result = enc.tune_overlap(noise, np.array_equal)
  assert result['mode'] == mode and result['native_cpu_ns'] == speed
  assert (enc.native_equal is not None) == (mode == 'native')
  assert (enc.byte_flags is not None) == (mode == 'bytes')


def test_home_codec_absent_compiler_or_incorrect_overlap(monkeypatch):
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5.shutil, 'which', lambda _: None)
  enc, report = level5.prepare_home_codec(lambda: None)
  assert report['overlap']['mode'] in ('bytes', 'words') and enc.native_equal is None
  monkeypatch.setattr(level5, 'home_native_overlap', lambda: lambda *_: False)
  with pytest.raises(ValueError, match='Overlap warm-up mismatch'):
    level5.prepare_home_codec(lambda: None)
  with pytest.raises(ValueError, match='Missing home codec'):
    level5.warm_candidate(None, None, lambda: None)


@pytest.mark.parametrize('lost', [1, 2, 3])
def test_home_codec_protection_loss(monkeypatch, lost):
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5, 'home_native_overlap', lambda: None)
  calls = []
  def guard():
    calls.append(True)
    if len(calls) == lost:
      raise RuntimeError('Offroad lost')
  with pytest.raises(RuntimeError, match='Offroad lost'):
    level5.prepare_home_codec(guard)
  assert len(calls) == lost


def test_home_runqueue_preopened_split(monkeypatch):
  rows = iter([b'1 500 1', b'2 700 2', b'3 1700 3', b'4 bad 4'])
  def read(fd, n, offset):
    assert (fd, n, offset) == (8, 128, 0)
    return next(rows)
  monkeypatch.setattr(os, 'pread', read)
  assert level5.home_queue_split(*(level5.home_runqueue_ns(8) for _ in range(3))) == dict(idle_to_send_ns=200, send_to_reply_ns=1000)
  assert level5.home_runqueue_ns(8) is None
  for values in ((1, None, 3), (10, 9, 11), (0, 0, 0), (None, 4, 5), (4, 5, 3), (4, 5, None)):
    assert level5.home_queue_split(*values) is None


@pytest.mark.parametrize('mode', ['ready', 'short', 'again', 'interrupt', 'closed', 'io_error', 'legacy'])
def test_home_direct_receive_preserves_boundaries(monkeypatch, mode):
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkError

  class Receiver(socket.socket):
    calls = 0

    def recv_into(self, dest, n):
      self.calls += 1
      if self.calls == 1:
        if mode == 'short':
          n = 3
        if mode == 'again':
          raise BlockingIOError
        if mode == 'interrupt':
          raise InterruptedError
        if mode == 'io_error':
          raise ConnectionResetError
      return super().recv_into(dest, n)

  monkeypatch.setattr(level5, 'HOME_HUD', mode != 'legacy')
  with ExitStack() as stack:
    left, right = socket.socketpair()
    a = level5.bench_tcp(stack.enter_context(left))
    b = level5.bench_tcp(stack.enter_context(Receiver(fileno=right.detach())))
    if mode == 'closed':
      a.sock.close()
    else:
      for seq in (1, 2):
        level5.usb_send(a, b'key', Msg.INFER_RESP, seq, bytes([seq])*20)
    if mode in ('closed', 'io_error'):
      with pytest.raises(LinkError, match='disconnected|receive failed'):
        level5.usb_receive(b, b'key', Msg.INFER_RESP, 1, 20)
      return
    for seq in (1, 2):
      assert level5.usb_receive(b, b'key', Msg.INFER_RESP, seq, 20) == bytes([seq])*20
    assert not b.sock.getblocking() and not b.rx.available
    assert b.wait_reads == int(mode in ('again', 'interrupt'))
    assert b.direct_reads == (0 if mode == 'legacy' else 4+int(mode == 'short')-b.wait_reads)


@pytest.mark.parametrize('timeout,expected', [(None, None), (.02, .012), (.005, 0), (0, 0)])
def test_home_receive_fallback_spends_one_deadline(monkeypatch, timeout, expected):
  import socket
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  clock = iter((10., 10.008))
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: next(clock)))
  waits = []

  def fallback(self, dest, left):
    waits.append(left)
    return 0

  monkeypatch.setattr(JetlinkNcmTcpTransport, '_read_into', fallback)
  left, right = socket.socketpair()
  with left, right:
    receiver = level5.bench_tcp(left)
    assert receiver._read_into(memoryview(bytearray(8)), timeout) == 0
    assert waits == ([] if expected == 0 else [None] if expected is None else [pytest.approx(expected)])
    assert receiver.wait_reads == int(timeout != 0)


def test_home_receive_timeout_preserves_partial_frame_and_auth(monkeypatch):
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkTimeout
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, relay, peer, b = [level5.bench_tcp(stack.enter_context(sock)) for _ in range(2) for sock in socket.socketpair()]
    level5.usb_send(a, b'key', Msg.INFER_RESP, 1, b'body')
    frame = relay.sock.recv(1024)
    assert len(frame) == 68
    peer.sock.sendall(frame[:7])
    with pytest.raises(LinkTimeout):
      level5.usb_receive(b, b'key', Msg.INFER_RESP, 1, 4, timeout=.005)
    assert b.rx.available == 7 and b.wait_reads == 1
    peer.sock.sendall(frame[7:])
    assert level5.usb_receive(b, b'key', Msg.INFER_RESP, 1, 4) == b'body'
    peer.sock.sendall(frame)
    with pytest.raises(ValueError, match='authentication'):
      level5.usb_receive(b, b'other', Msg.INFER_RESP, 1, 4)


@pytest.mark.parametrize('home, oversleep_ns, overrun_ns', [
  (True, 368_512, 0), (True, 4_000_000, 0), (True, 6_000_000, 2_000_000), (False, 0, None),
])
def test_home_silent_pair_keeps_stop_margin(monkeypatch, home, oversleep_ns, overrun_ns):
  scheduled = 10_000_000_000
  now = [scheduled+2_185_313]
  clock = SimpleNamespace(monotonic=lambda: now[0]*1e-9, perf_counter_ns=lambda: now[0], thread_time_ns=lambda: 0)
  monkeypatch.setattr(level5, 'time', clock)
  monkeypatch.setattr(level5, 'HOME_HUD', home)
  waits = []
  def silent(sockets, w, x, left):
    assert len(sockets) == 2 and not waits
    waits.append(round(left*1e9))
    now[0] += waits[-1]+oversleep_ns
    return [], [], []
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=silent))

  def send(*args, until):
    assert until == pytest.approx(10.250)
    now[0] = scheduled+5_456_278
  link = level5.PairedUSB([SimpleNamespace(sock=object()) for _ in range(2)], 2)
  link.paired_send = send
  record = {}
  with pytest.raises(ValueError, match='Paired USB receive expired'):
    level5.bounded_exchange(link, b'k', 2, b'data', scheduled, evidence=record)
  deadline = 246_000_000 if home else 250_000_000
  assert waits == [deadline-5_456_278]
  assert link.next_frame == 2 and not link.pending
  if home:
    assert record['frame_to_abort_ns'] == deadline+oversleep_ns
    assert record['outage_overrun_ns'] == overrun_ns
    assert record['through_write_ns'] == 5_456_278 and record['failed_phase'] == 'reply'
    assert level5.home_reply_failure(None, lambda: pytest.fail('waited after abort'), scheduled+deadline) is None
  else:
    assert not record


@pytest.mark.parametrize('stage', ['send', 'reply', 'late', 'normal'])
def test_home_exchange_timing_stops_before_diagnostics(monkeypatch, stage):
  now = [0]
  clock = SimpleNamespace(monotonic=lambda: now[0]*1e-9, perf_counter_ns=lambda: now[0], thread_time_ns=lambda: now[0]//2)
  monkeypatch.setattr(level5, 'time', clock)
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'home_runqueue_ns', lambda fd: 13 if fd == 7 else None)

  def send(*args, until):
    now[0] = 3_000_000
    if stage == 'send':
      raise OSError('send failed')

  def receive(*args, until):
    now[0] = 26_000_000 if stage == 'normal' else 285_000_000
    if stage == 'reply':
      raise ValueError('expired')
    return bytes(5164)

  def counters(sock):
    now[0] += 10_000_000
    return 0

  monkeypatch.setattr(level5, 'tcp_retrans', counters)
  link = SimpleNamespace(paired_send=send, paired_receive=receive, lane_last=[0, 0], links=[None]*2, queue_fd=7)
  evidence = {}
  if stage == 'normal':
    assert level5.bounded_exchange(link, b'k', 2, b'data', 0, evidence=evidence) == (3_000_000, bytes(5164))
    assert evidence == dict(reply_ns=23_000_000, arrived_queue_ns=13)
    return
  with pytest.raises(ValueError, match='aborted'):
    level5.bounded_exchange(link, b'k', 2, b'data', 0, evidence=evidence)
  assert evidence['failed_phase'] == ('send' if stage == 'send' else 'reply')
  assert evidence['stopped_ns'] == now[0]-20_000_000
  assert evidence['frame_to_abort_ns'] == evidence['stopped_ns']
  assert evidence['outage_overrun_ns'] == (0 if stage == 'send' else 35_000_000)
  assert evidence['stopped_cpu_ns'] == evidence['stopped_ns']//2 and evidence['stopped_queue_ns'] == 13
  assert ('through_write_ns' in evidence) == (stage != 'send')
  assert ('reply_ns' in evidence) == (stage == 'late')
  if stage == 'late':
    assert evidence['late_reply'] == dict(accepted=False, after_write_ns=282_000_000, overrun_ns=35_000_000)


def test_home_reply_probe_uses_only_preceding_tcp_sample(monkeypatch):
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  now = [100.]
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=lambda *args: now.__setitem__(0, now[0]+args[-1])))
  link = SimpleNamespace(lane_start=(8, 11), both_retrans=0, last_aux_sent=0, receive_reserve=True, reserve=SimpleNamespace(sock=object()))
  # First probe target, in ms from reply start, including spacing on the normal path.
  rows = [((8, 11), 0, 20, 4), ((9, 11), 0, 21, 3), ((9, 11), 0, 21, 4), ((10, 12), 1, 19, 2),
          ((10, 13), 1, 23, 2), ((10, 13), 1, 20, 4), ((10, 15), 1, 19, 3)]
  for frame, (link.lane_last, link.both_retrans, service, target) in enumerate(rows, 1):
    level5.panel_reply_window(link, frame, service*1_000_000)
    if link.pace_copy:
      link.pace_copy(link, frame+1, None)
    assert (now[0]-link.reply_start)*1000 + link.FRONT_REPLY_MS == pytest.approx(target)
  assert link.single_retrans_windows == 2
  path = dict(reply_windows=link.reply_windows, request_pair=dict(both_retrans_intervals=1, lane_retrans=[2, 4]),
              single_retrans_windows=link.single_retrans_windows)
  level5.verify_reply_windows(path, len(rows))
  for invalid in (-1, True, 6):
    with pytest.raises(ValueError, match='single-lane'):
      level5.verify_reply_windows(dict(path, single_retrans_windows=invalid), len(rows))


@pytest.mark.parametrize('changed', [False, True])
def test_home_fast_strip_roundtrip_and_changed_overlap(monkeypatch, changed):
  import numpy as np
  for option in ('HOME_HUD', 'JETLINK_RENDERER', 'USB_BALANCED'):
    monkeypatch.setattr(level5, option, True)
  monkeypatch.setattr(level5, 'home_native_overlap', lambda: None)
  encoder, _ = level5.prepare_home_codec(lambda: None)
  rng = np.random.default_rng(64)
  old = rng.integers(0, 8, (2, 6, 128, 256), dtype=np.uint8)
  shifted = np.stack((np.roll(old[0], 1, axis=-1), np.roll(old[1], -1, axis=-2)))
  if changed:
    shifted[1, -1, 125, -1] ^= 1
  state = level5.bridge_state(level5.usb_controls(1, rng.standard_normal(512).astype(np.float32)))
  encoder.prediction[:] = [bytes((13, 7))]
  calls = []
  impl = encoder.strip_codec

  def compact(data):
    calls.append(len(data))
    return impl.compress(data)

  encoder.strip_codec = SimpleNamespace(compress=compact)
  packet = encoder.encode(shifted.tobytes(), old.tobytes(), state)
  assert len(calls) == encoder.hits == int(not changed)
  assert packet[0] == (4 if changed else 6)
  with level5.usb_decode(strips=True, reuse=True) as restore:
    assert restore(packet, old.tobytes()) == shifted.tobytes()+state
    with pytest.raises(ValueError, match='checksum'):
      restore(packet[:1]+bytes([packet[1]^1])+packet[2:], old.tobytes())


@pytest.mark.parametrize('mode, written, stage, calls', [
  ('full', 673, 'complete', 1), ('partial', 4, 'partial', 1), ('two', 673, 'complete', 2),
  ('wait', 0, 'writable_wait', 1), ('finish', 673, 'finish', 1), ('fast_partial', 673, None, 2),
  ('busy', 673, None, 2), ('interrupt', 673, None, 2), ('exact', 673, 'complete', 1),
])
def test_home_write_deadline(monkeypatch, mode, written, stage, calls):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport import base

  now = [0]
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])

  class Sender(socket.socket):
    attempts = 0

    def sendmsg(self, parts):
      self.attempts += 1
      if self.attempts == 1:
        if mode in ('busy', 'wait'):
          raise BlockingIOError
        if mode == 'interrupt':
          raise InterruptedError
        if mode in ('partial', 'two', 'fast_partial'):
          now[0] += 83_933_739 if mode == 'partial' else 12_000_000
          return super().sendmsg([parts[0][:4]])
      n = super().sendmsg(parts)
      now[0] += dict(full=83_933_739, two=9_000_000, exact=20_000_000).get(mode, 1_000_000)
      return n

  if mode == 'wait':
    def oversleep(readers, writers, errors, timeout):
      assert timeout == pytest.approx(.02)
      now[0] += 237_000_000
      return [], writers, []
    monkeypatch.setattr(level5.select, 'select', oversleep)
  left, right = socket.socketpair()
  with Sender(fileno=left.detach()) as sock, right:
    tx, rx = level5.bench_tcp(sock), level5.bench_tcp(right)
    if mode == 'finish':
      # A complete small send no longer needs base.advance. Preempt after the
      # socket deadline check, before the enclosing send can report success.
      write = tx._write
      def delayed(parts):
        n = write(parts)
        now[0] += 700_000_000
        return n
      monkeypatch.setattr(tx, '_write', delayed)
    if stage:
      with pytest.raises(base.LinkError):
        level5.usb_send(tx, b'k', Msg.INFER_REQ, 5999, bytes(609), timeout=.02)
      assert sock.fileno() == -1 and len(right.recv(1024)) == written and right.recv(1) == b''
    else:
      level5.usb_send(tx, b'k', Msg.INFER_REQ, 5999, bytes(609), timeout=.02)
      assert level5.usb_receive(rx, b'k', Msg.INFER_REQ, 5999, 609) == bytes(609)
    info = level5.send_evidence(SimpleNamespace(links=[tx]), 5998)['lanes'][0]
    assert sock.attempts == calls and info['bytes_written'] == written
    assert info['failed'] is bool(stage) and info.get('late_stage') == stage
    assert info['elapsed_s'] == pytest.approx(now[0]*1e-9) and info['budget_s'] == .02
    assert info['cpu_ns'] >= 0 and info['sendmsg_ns'] == dict(wait=0, finish=1_000_000).get(mode, now[0])
    if stage:
      assert info['overrun_ns'] == now[0]-20_000_000


@pytest.mark.parametrize('delay', [83_933_739, 237_000_000, 700_000_000])
@pytest.mark.parametrize('where', ['auth', 'complete'])
def test_home_send_late_lane_quarantined(monkeypatch, delay, where):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  now = [0]
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(time, 'thread_time_ns', lambda: now[0]//100)
  monkeypatch.setattr(level5, 'home_runqueue_ns', lambda fd: now[0]//2)

  original = level5.usb_tag
  def delayed(*args):
    tag = original(*args)
    if where == 'auth' and args[2] == 2:
      now[0] += delay
    return tag
  monkeypatch.setattr(level5, 'usb_tag', delayed)

  class Late(socket.socket):
    def sendmsg(self, parts):
      assert where == 'complete'
      n = super().sendmsg(parts)
      now[0] += delay
      return n

  with ExitStack() as stack:
    first, second = socket.socketpair()
    stack.enter_context(second)
    failed = level5.bench_tcp(stack.enter_context(Late(fileno=first.detach())))
    spare, peer = [level5.bench_tcp(stack.enter_context(s)) for s in socket.socketpair()]
    pair = level5.PairedUSB([failed, spare], 1)
    pair.queue_fd = 42
    pair.paired_receive = lambda *a, **kw: pytest.fail('No response may advance the failed exchange')
    evidence = {}
    with pytest.raises(ValueError, match='frame 1 send aborted'):
      level5.bounded_exchange(pair, b'k', 2, b'data', 0, evidence=evidence, send_start=(0, 0, 0))
    assert evidence['failed_phase'] == 'send' and evidence['stopped_ns'] == delay
    assert evidence['write_cost'] == dict(cpu_ns=delay//100, wall_ns=delay, runqueue_ns=delay//2)
    record, unused = level5.send_evidence(pair, 1)['lanes']
    assert unused is None and pair.next_frame == 2
    assert record['auth_ns'] == (delay if where == 'auth' else 0)
    assert record['late_stage'] == where and record['bytes_written'] == (0 if where == 'auth' else 68)
    assert failed.sock.fileno() == -1 and not level5.select.select([peer.sock], [], [], 0)[0]
    # Only a fresh stream can carry the next authenticated exchange.
    a, b = [level5.bench_tcp(stack.enter_context(s)) for s in socket.socketpair()]
    level5.usb_send(a, b'k', Msg.INFER_REQ, 3, b'fresh', timeout=.02)
    assert level5.usb_receive(b, b'k', Msg.INFER_REQ, 3, 5) == b'fresh'


@pytest.mark.parametrize('before,after,expected', [(1, 8, 7), (None, 8, None), (8, 7, None), (0, 0, None), (8, 8, 0)])
def test_home_write_cost_excludes_reply_wait(monkeypatch, before, after, expected):
  now = [0]
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'time', SimpleNamespace(monotonic=lambda: now[0]*1e-9, perf_counter_ns=lambda: now[0],
                                                      thread_time_ns=lambda: now[0]//3))
  monkeypatch.setattr(level5, 'home_runqueue_ns', lambda fd: after if now[0] == 12 else 500)

  def receive(*args, **kwargs):
    now[0] = 100
    return b'reply'

  link = SimpleNamespace(queue_fd=7, paired_send=lambda *a, **kw: now.__setitem__(0, 12), paired_receive=receive)
  evidence = {}
  assert level5.bounded_exchange(link, b'k', 2, b'data', 0, evidence=evidence, send_start=(0, 0, before)) == (12, b'reply')
  assert evidence == dict(reply_ns=88, arrived_queue_ns=500, write_cost=dict(cpu_ns=4, wall_ns=12, runqueue_ns=expected))


def test_home_send_reserve_aborts_without_advancing(monkeypatch):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkError

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  worker = {}
  exec(level5.bundle_source(level5.native_usb_source(tuned=True, stem=True, front_gpu=True, policy_gpu=True,
                                                    bundle=True, middle=True, fused=True, soak=True, panel=True)), worker)
  now = [0.]
  monkeypatch.setattr(time, 'monotonic', lambda: now[0])

  class Late(socket.socket):
    def sendmsg(self, parts):
      now[0] += .021
      return super().sendmsg([parts[0][:5]])

  with ExitStack() as stack:
    a, b = socket.socketpair()
    stack.enter_context(b)
    reserve = worker['bench_tcp'](stack.enter_context(Late(fileno=a.detach())))
    lanes = [level5.bench_tcp(stack.enter_context(s)) for s in socket.socketpair()]
    pair = level5.PairedUSB(lanes, 20, reserve=reserve, duplex=True, recovery=True)
    pair.three_way = True
    with pytest.raises(LinkError):
      pair.send_aux(b'k', Msg.INFER_REQ, 12, b'current')
    assert not pair.rescue_count and pair.last_aux_sent < 12 and reserve.sock.fileno() == -1
    failed = level5.send_evidence(pair, 11)['failed_reserve_write']
    assert failed['bytes_written'] == 5 and failed['late_stage'] == 'partial' and failed['failed']
    reserve.last_send['seq'] = 11
    assert 'failed_reserve_write' not in level5.send_evidence(pair, 11)


@pytest.mark.parametrize('mode,lane,frame', [('before', 1, 221), ('partial', 2, 1184), ('complete', 0, 1184),
                                            ('slow', 2, 1184), ('missing_fd', 0, 1184), ('no_reader', 1, 221)])
def test_home_jetson_write_evidence(monkeypatch, mode, lane, frame):
  import socket
  import time
  from openpilot.tools.jetson.transport.base import LinkError
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  now = [0]
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(time, 'thread_time_ns', lambda: now[0]//3)

  def sample(fd):
    if mode == 'before' and not now[0]:
      now[0] += 23_592_168
      return 1
    return now[0]//4+1
  monkeypatch.setattr(level5, 'home_runqueue_ns', sample)

  class Writer(socket.socket):
    def sendmsg(self, parts):
      now[0] += 12_000_000 if mode == 'slow' else 58_475_328
      return super().sendmsg([parts[0][:3]] if mode == 'partial' else parts)

  with ExitStack() as scope:
    r, w = os.pipe()
    reader = scope.enter_context(os.fdopen(r, 'rb'))
    scope.enter_context(os.fdopen(w, 'wb'))
    monkeypatch.setattr(level5, 'USB_READY', w, raising=False)
    if mode == 'no_reader':
      reader.close()
    links = []
    for _ in range(3):
      a, b = socket.socketpair()
      scope.enter_context(b)
      links.append(level5.bench_tcp(scope.enter_context(Writer(fileno=a.detach()))))
    pair = level5.PairedUSB(links[:2], 9000, reserve=links[2], duplex=True, receive_reserve=True)
    level5.watch_home_replies(pair, level5.home_reply_fd(scope))
    tx = links[lane]
    if mode == 'missing_fd':
      tx.reply_fd = None
    seq = 14 if lane == 2 else frame+1
    body = ((frame+1).to_bytes(4, 'little') if lane == 2 else b'') + b'private result'
    def send():
      level5.usb_send(tx, b'private key', Msg.INFER_RESP, seq, body, timeout=.02)
    if mode == 'slow':
      send()
      assert not level5.select.select([reader], [], [], 0)[0]
      pair.reply_windows = dict(normal=1, slow_service=0, paired_retrans=0)
      pair.single_retrans_windows = 0
      stats = level5.panel_statistics(pair, {}, 'warm')
      assert stats['writes_over_10ms'] == 1 and stats['peak_reply_write']['frame'] == frame
      stats['request_pair'] = dict(both_retrans_intervals=0, lane_retrans=[0, 0])
      stats['reply_windows']['normal'] = 9000
      level5.verify_reply_windows(stats, 9000)
      stats['peak_reply_write']['wall_ns'] = 25_000_000
      with pytest.raises(ValueError, match='Jetson write'):
        level5.verify_reply_windows(stats, 9000)
      return
    with pytest.raises(LinkError):
      send()
    assert tx.sock.fileno() == -1
    if mode == 'no_reader':
      return
    row = level5.home_reply_failure(SimpleNamespace(stdout=reader), lambda: None, now[0]+1_000_000)
    assert (row['lane'], row['seq'], row['frame']) == (lane, seq, frame)
    assert row['budget_ns'] == 20_000_000 and row['wall_ns'] == now[0] and row['cpu_ns'] == now[0]//3
    assert row['runqueue_ns'] == (None if mode == 'missing_fd' else now[0]//4)
    assert row['bytes_written'] == {'partial': 3, 'before': 0}.get(mode, len(body)+64)
    assert row['stage'] == {'before': 'before_write', 'partial': 'partial'}.get(mode, 'complete')
    assert row['sendmsg_ns'] == (0 if mode == 'before' else now[0])
    assert 'private' not in json.dumps(row)


@pytest.mark.parametrize('tag_ms, write_ms, partial, stage, size', [
  (4, 2, False, None, 68), (19, 0, False, None, 68),
  (20, 0, False, 'auth', 0), (61.7, 0, False, 'auth', 0),
  (237, 0, False, 'auth', 0), (700, 0, False, 'auth', 0),
  (19, 2, True, 'partial', 3), (19, 2, False, 'complete', 68),
])
def test_home_jetson_intake_one_budget(monkeypatch, tag_ms, write_ms, partial, stage, size):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkError

  now = [0]
  original = level5.usb_tag
  def delayed(*args):
    tag = original(*args)
    now[0] += round(tag_ms*1e6)
    return tag

  class Writer(socket.socket):
    attempts = 0

    def sendmsg(self, parts):
      self.attempts += 1
      now[0] += write_ms*1_000_000
      return super().sendmsg([parts[0][:3]] if partial else parts)

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  monkeypatch.setattr(level5, 'usb_tag', delayed)
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(time, 'thread_time_ns', lambda: now[0]//4)
  monkeypatch.setattr(level5, 'home_runqueue_ns', lambda fd: 1+now[0]//3)
  with ExitStack() as stack:
    r, w = os.pipe()
    reader = stack.enter_context(os.fdopen(r, 'rb'))
    stack.enter_context(os.fdopen(w, 'wb'))
    monkeypatch.setattr(level5, 'USB_READY', w)
    a, b = socket.socketpair()
    peer = level5.bench_tcp(stack.enter_context(b))
    lane = level5.bench_tcp(stack.enter_context(Writer(fileno=a.detach())))
    lane.last_send = dict(seq=70, bytes_written=68, failed=False)
    rx = SimpleNamespace(links=(SimpleNamespace(), SimpleNamespace()), reserve=lane, last_intake=69, count=9000,
                         intake=True, receive_reserve=True, reply_count=2, receipts=68)
    level5.watch_home_replies(rx, 12)
    key = b'private'
    if stage:
      with pytest.raises(LinkError, match='deadline'):
        level5.send_intake(rx, key, Msg.INFER_RESP, 70)
      assert lane.sock.fileno() == -1 and len(peer.sock.recv(128)) == size
      assert (rx.last_intake, rx.receipts, rx.reply_count) == (69, 68, 2)
      event = level5.home_reply_failure(SimpleNamespace(stdout=reader), lambda: None, now[0]+1_000_000)
      assert (event['lane'], event['frame'], event['seq'], event['stage']) == (2, 69, 71, stage)
      assert event['auth_ns'] == round(tag_ms*1e6) and event['wall_ns'] == now[0]
      assert event['cpu_ns'] == now[0]//4 and event['runqueue_ns'] == now[0]//3
      assert event['sendmsg_ns'] == write_ms*1_000_000 and event['bytes_written'] == size
    else:
      assert level5.send_intake(rx, key, Msg.INFER_RESP, 70) is None
      assert (rx.last_intake, rx.receipts, rx.reply_count) == (70, 69, 2)
      monkeypatch.setattr(level5, 'usb_tag', original)
      assert level5.usb_receive(peer, key+b'reserve', Msg.INFER_RESP, 71, 4) == (70).to_bytes(4, 'little')
      assert not level5.select.select([reader], [], [], 0)[0]
    assert lane.sock.attempts == int(size != 0)
    assert lane.last_send['failed'] is bool(stage)
    assert lane.last_send['budget_s'] == .02 and lane.last_send['elapsed_s'] == pytest.approx(now[0]*1e-9)


def test_home_jetson_late_intake_blocks_feedback(monkeypatch):
  import socket
  import time
  import numpy as np
  from openpilot.tools.jetson.transport.base import LinkError

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  worker = {}
  exec(level5.bundle_source(level5.native_usb_source(tuned=True, stem=True, front_gpu=True, policy_gpu=True,
                                                    bundle=True, middle=True, fused=True, soak=True, panel=True)), worker)
  now = [0.]
  monkeypatch.setattr(time, 'monotonic', lambda: now[0])
  original = worker['usb_tag']
  def late(*args):
    tag = original(*args)
    now[0] += .237
    return tag

  calls = []
  image = bytes(level5.IMAGE_SIZE)
  raw = image + level5.usb_controls(0, np.zeros(512, np.float32)).tobytes()
  def restore(*_):
    calls.append('restore')
    return raw
  def run(*_):
    calls.append('inference')
    return np.zeros(2576, np.float16)
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  worker.update(usb_count=lambda _: 1, USB_BRIDGE=False, usb_tag=late, usb_receive=lambda *_: b'request',
                HudWindow=lambda: SimpleNamespace(observe=lambda: None))
  a, b = socket.socketpair()
  with a, b:
    lane = worker['bench_tcp'](a)
    link = SimpleNamespace(reserve=lane, primary_received=0., last_intake=0, count=1, intake=True, receive_reserve=True,
                           reply_count=0, receipts=0, paired_send=lambda *_: calls.append('reply'))
    with pytest.raises(LinkError, match='authentication'):
      worker['usb_serve'](link, b'key', spec, run, [image, image], restore, delta_replies=True)
    assert calls == ['restore', 'inference', 'reply']
    assert link.receipts == link.last_intake == 0 and b.recv(128) == b''


@pytest.mark.parametrize('change', [dict(lane=3), dict(frame=4), dict(seq=True), dict(bytes_written=-1), dict(wall_ns=19_000_000),
                                    dict(stage='unknown'), dict(secret='unexpected'), dict(runqueue_ns=-5), dict(sendmsg_ns=1.5),
                                    dict(auth_ns=-1), dict(auth_ns=True), dict(auth_ns=23_000_001), dict(stage='auth'),
                                    dict(stage='auth', auth_ns=21_000_000, bytes_written=1), dict(stage='auth', auth_ns=1, sendmsg_ns=1)])
def test_home_jetson_fault_rejects_untrusted_fields(change):
  row = dict(lane=1, seq=4, frame=3, bytes_written=0, budget_ns=20_000_000, cpu_ns=1100, wall_ns=23_000_000,
             runqueue_ns=None, sendmsg_ns=0, stage='before_write')
  row.update(change)
  packet = b'NEXO_TX1 ' + json.dumps(row).encode() + b'\n'
  assert level5.home_reply_failure(None, None, 0, packet) is None


@pytest.mark.parametrize('case', ['expired', 'truncated', 'split', 'guard', 'oversized', 'handshake'])
def test_home_jetson_fault_respects_abort_window(monkeypatch, case):
  now = [0]
  monkeypatch.setattr(level5, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0]))
  waits = []
  def check():
    if case == 'guard':
      raise RuntimeError('Offroad lost')
    now[0] += 200_000
  def ready(r, w, x, remaining):
    waits.append(remaining)
    now[0] += 300_000
    return r, [], []

  row = dict(lane=1, seq=4, frame=3, bytes_written=0, budget_ns=20_000_000, cpu_ns=1100, wall_ns=23_000_000,
             runqueue_ns=None, sendmsg_ns=0, stage='before_write')
  chunks = iter([b'NEXO_', b'TX1 '+json.dumps(row).encode()+b'\n{"status":"aborted"}\n'])
  def read(fd, n):
    if case == 'split':
      return next(chunks)
    if case == 'oversized':
      return b'x'*n
    return b'NEXO1 key\n' if case == 'handshake' else b'x'
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=ready))
  monkeypatch.setattr(level5, 'os', SimpleNamespace(read=read))
  peer = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: 1))
  if case == 'guard':
    with pytest.raises(RuntimeError, match='Offroad lost'):
      level5.home_reply_failure(peer, check, 5_000_000)
    return
  end = 0 if case == 'expired' else 50_000_000 if case == 'oversized' else 2_000_000
  result = level5.home_reply_failure(peer, check, end)
  assert result == (row if case == 'split' else None)
  assert all(0 < v <= min(end*1e-9, .02) for v in waits)
  assert now[0] <= min(end, 20_000_000) and len(waits) == (4 if case == 'truncated' else 2 if case == 'split' else int(case != 'expired'))


@pytest.mark.parametrize('receipt', [False, True])
@pytest.mark.parametrize('stop', [False, True])
def test_home_jetson_fault_crosses_worker_pipe(monkeypatch, receipt, stop):
  import socket
  import time
  from contextlib import nullcontext

  for name in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(level5, name, True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  worker = {}
  exec(level5.bundle_source(level5.native_usb_source(tuned=True, stem=True, front_gpu=True, policy_gpu=True,
                                                    bundle=True, middle=True, fused=True, soak=True, panel=True)), worker)
  for name in ('COMMA', 'JETSON'):
    monkeypatch.setattr(probe, name, '127.0.0.1')
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 1)
  monkeypatch.setattr(probe, 'guard', lambda: None)
  monkeypatch.setattr(probe, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(level5, 'gadget_counts', dict)
  monkeypatch.setattr(level5, 'home_sender_window', lambda status: nullcontext())
  monkeypatch.setattr(level5, 'prepare_home_codec', lambda check: None)
  monkeypatch.setattr(level5, 'warm_candidate', lambda *a, **kw: {'roundtrip_ms': [1]})
  with ExitStack() as scope:
    listener = scope.enter_context(socket.socket())
    listener.bind(('127.0.0.1', 0))
    listener.listen(8)
    port = listener.getsockname()[1]
    r, w = os.pipe()
    peer = SimpleNamespace(stdout=scope.enter_context(os.fdopen(r, 'rb')))
    scope.enter_context(os.fdopen(w, 'wb'))
    worker['USB_READY'] = w
    def announce(name, schedule=''):
      os.write(w, f'NEXO1 {name} {port} {bytes(32).hex()}{schedule}\n'.encode())
      return 'seed'
    def reference(*a):
      scores = [[24, 48, abs(i-4)+1, 1, abs(i-4)+2] for i in range(len(level5.ARM_SCHEDULES))]
      announce('native_tuned', ' '+json.dumps(dict(scores=scores, rematch=[scores[0], scores[4]]), separators=(',', ':')))
      return dict(recovery=dict(elapsed_ms={}))
    def fail(link, *args, journal, **kwargs):
      lane = SimpleNamespace(reply_lane=1, last_send=dict(failed=True, seq=9002 if receipt else 222, bytes_written=0,
                             elapsed_s=.023592168, budget_s=.02, cpu_ns=23_587_978, late_stage='before_write'))
      if stop:
        count = 9001 if receipt else 222
        link.received = link.replied = count
        link.panel_clock = SimpleNamespace(rows=[None]*count, missing=1, late_total=2)
        with pytest.raises(ValueError, match='Renderer stalled'), ExitStack() as stack:
          stack.push(worker['home_stop_observer'](link))
          raise ValueError('Renderer stalled')
      else:
        worker['home_reply_event'](lane, (b'session-key', b'tensor'), None)
      os.write(w, b'{"status":"aborted"}\n')
      if receipt:
        return {}
      link.fault_until_ns = time.perf_counter_ns()+250_000_000
      journal.update(matched=222, in_flight=dict(frame=222))
      raise ValueError('local connection reset')
    announce('panel_seed')
    monkeypatch.setattr(level5, 'panel_seed', lambda *a, **kw: announce('panel_reference'))
    monkeypatch.setattr(level5, 'receive_home_reference', reference)
    monkeypatch.setattr(level5, 'usb_stream', fail)
    report = level5.usb_exchange(peer, None, 5, balanced=True, bridge=True, paired=True, spaced=True,
                                 native=True, tuned=True, middle=True, soak=True, panel=True)
    assert report['status'] == 'aborted' and not report['sample_20hz_exact'] and not level5.home_verdict(report)['passed']
    assert 'session-key' not in json.dumps(report) and 'tensor' not in json.dumps(report)
    if stop:
      record = report if receipt else report['partial']['current']
      assert 'jetson_write_failure' not in record
      count = 9001 if receipt else 222
      assert record['jetson_stop'] == dict(reason='renderer_stall', received=count, replied=count, rows=count,
                                           pending=0, skipped=1, late=2, errno=0)
      assert report['phase'] == ('jetson_worker' if receipt else 'comma')
    elif receipt:
      assert report['phase'] == 'jetson_send' and report['jetson_write_failure']['frame'] == 9001
    else:
      current = report['partial']['current']
      assert current['matched'] == current['in_flight']['frame'] == 222 and 'local connection reset' in report['error']
      assert current['jetson_write_failure']['frame'] == 221 and current['jetson_write_failure']['wall_ns'] == 23_592_168


@pytest.mark.parametrize('case', ['primary', 'reserve', 'intake', 'intake_only', 'fragment', 'bad_seq', 'wrong_key', 'silent'])
def test_home_overdue_probe_checks_ready_reply_once(monkeypatch, case):
  """A late wake must not pay for an unnecessary third write or suppress real recovery."""
  import select
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  now = [0]
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(time, 'thread_time_ns', lambda: now[0]//10)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
  tag, current, reply = os.urandom(32), (2).to_bytes(4, 'little'), b'prediction'
  with ExitStack() as stack:
    a, p, b, q, reserve, other = [level5.bench_tcp(stack.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    pair = level5.PairedUSB([a, b], 2, reserve=reserve, duplex=True, recovery=True)
    pair.intake = pair.three_way = True
    pair.REQUEST_SILENCE_MS = 36
    polls = []
    if case == 'fragment':
      read_into = a._read_into
      def partial(dest, timeout):
        n = read_into(dest, timeout)
        if not n:
          # Also advance the fake monotonic clock when the real socket read times out.
          now[0] += round(timeout*1e9)+1
        return n
      monkeypatch.setattr(a, '_read_into', partial)

    def ready(read, write, exc, left):
      if left == 0:
        polls.append(now[0])
        assert len(polls) <= 3
      elif now[0] == 0:
        # select timed out, then the Comma thread was descheduled before dispatching the timer.
        now[0] = 19_000_000
        if case in ('primary', 'bad_seq', 'wrong_key'):
          key = b'wrong' if case == 'wrong_key' else tag
          level5.usb_send(p, key+b'pair\x00', Msg.INFER_RESP, 3 if case == 'bad_seq' else 2, reply)
        elif case in ('reserve', 'intake', 'intake_only'):
          level5.usb_send(other, tag+b'reserve', Msg.INFER_RESP, 1, current+(reply if case == 'reserve' else b''))
        elif case == 'fragment':
          p.sock.sendall(b'J')
        return [], [], []
      elif case == 'intake_only' and not pair.rescue_count:
        assert now[0]+round(left*1e9) == 36_000_000
        now[0] = 36_000_000
        return [], [], []
      else:
        now[0] += 2_000_000
        level5.usb_send(q, tag+b'pair\x01', Msg.INFER_RESP, 2, reply)
      return select.select(read, write, exc, 0)

    monkeypatch.setattr(level5, 'select', SimpleNamespace(select=ready))
    evidence = {}
    if case in ('bad_seq', 'wrong_key'):
      with pytest.raises(ValueError, match='Invalid bench (sequence|authentication)'):
        level5.bounded_exchange(pair, tag, 2, b'input', 0, evidence=evidence)
      assert pair.next_frame == 2 and not pair.rescue_count and not pair.receipts
      return
    assert level5.bounded_exchange(pair, tag, 2, b'input', 0, evidence=evidence)[1] == reply
    assert polls and pair.next_frame == 3 and pair.receipts == int(case.startswith('intake'))
    assert pair.reply_count == int(case == 'reserve')
    if case in ('fragment', 'intake_only', 'silent'):
      assert pair.rescue_count == 1
      assert level5.usb_receive(other, tag+b'reserve', Msg.INFER_REQ, 1, 32) == current+b'input'
      attempt = evidence['aux_attempt']
      assert attempt['completed'] and attempt['silence'] == (case == 'intake_only')
      start = {'fragment': 19_800_001, 'intake_only': 36_000_000}.get(case, 19_000_000)
      assert attempt['since_request_ns'] == start
      assert attempt['late_start_ns'] == (0 if case == 'intake_only' else start-15_000_000)
    else:
      assert 'aux_attempt' not in evidence and not pair.rescue_count
    assert not select.select([other.sock], [], [], 0)[0]


@pytest.mark.parametrize('wake_ms,delay_ms', [(19, 106), (19, 237), (19, 700), (244, 3)])
def test_home_auxiliary_time_during_reply_is_local(monkeypatch, wake_ms, delay_ms):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg

  now = [0]
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(time, 'monotonic', lambda: now[0]*1e-9)
  monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(time, 'thread_time_ns', lambda: now[0]//10)
  monkeypatch.setattr(level5, 'home_runqueue_ns', lambda _: now[0]//4)
  monkeypatch.setattr(level5, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
  original = level5.usb_tag
  def pause(key, kind, seq, data):
    result = original(key, kind, seq, data)
    if kind == Msg.INFER_REQ and key == b'kreserve':
      now[0] += delay_ms*1_000_000
    return result
  monkeypatch.setattr(level5, 'usb_tag', pause)
  def oversleep(*args):
    now[0] = wake_ms*1_000_000
    return [], [], []
  monkeypatch.setattr(level5, 'select', SimpleNamespace(select=oversleep))
  with ExitStack() as stack:
    a, _, b, _, reserve, peer = [level5.bench_tcp(stack.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    pair = level5.PairedUSB([a, b], 2, reserve=reserve, duplex=True, recovery=True)
    pair.intake = pair.three_way = True
    pair.queue_fd = 42
    evidence = {}
    with pytest.raises(ValueError, match='frame 1 reply aborted'):
      level5.bounded_exchange(pair, b'k', 2, b'input', 0, evidence=evidence, send_start=(0, 0, 0))
    cost = evidence['aux_attempt']
    assert not cost['completed'] and not cost['silence']
    assert cost['wall_ns'] == delay_ms*1_000_000 and cost['cpu_ns'] == delay_ms*100_000
    assert cost['runqueue_ns'] == delay_ms*250_000 and cost['late_start_ns'] == (wake_ms-15)*1_000_000
    assert evidence['write_cost']['wall_ns'] == 0 and evidence['frame_to_abort_ns'] == (wake_ms+delay_ms)*1_000_000
    assert evidence['outage_overrun_ns'] == max(0, wake_ms+delay_ms-250)*1_000_000
    assert pair.next_frame == 2 and not pair.rescue_count and peer.sock.recv(1) == b''
    failed = level5.send_evidence(pair, 1)['failed_reserve_write']
    assert failed['late_stage'] == 'auth' and failed['auth_ns'] == cost['wall_ns'] and failed['bytes_written'] == 0
    assert failed['budget_s'] == pytest.approx(.002 if wake_ms == 244 else .020)


@pytest.mark.parametrize('short_head', [False, True])
def test_home_native_packing_bounds_and_byte_exactness(monkeypatch, short_head):
  import numpy as np
  import zstandard as zstd
  native = level5.home_native_overlap()
  if native is None:
    pytest.skip('Host compiler or executable temp storage unavailable')
  rng = np.random.default_rng(108)
  for option in ('HOME_HUD', 'JETLINK_RENDERER', 'USB_BALANCED', 'JETLINK_PANEL', 'JETLINK_MIDDLE'):
    monkeypatch.setattr(level5, option, True)
  src = rng.integers(0, 256, (6, 128, 256), np.uint8)
  state = rng.bytes(level5.RAW_SIZE-level5.IMAGE_SIZE)
  enc = level5.StreamEncoder(level5.StripCompressor(zstd.ZstdCompressor(level=1), None))
  enc.short_head = short_head
  image = src.tobytes()+src[..., ::-1].tobytes()
  def opening(raw, pack):
    enc.head_pack = pack
    enc.pack_rest = native.rest if pack else None
    enc.prepare_opening()
    blocks = enc.initial(raw, state, pipeline=True, three_way=True)
    if isinstance(blocks, bytes):
      return blocks
    return blocks.first, blocks.middle_block(), blocks.finish()
  assert opening(image, native.pack) == opening(image, None)
  for last, length in ((False, 48*512), (True, 72*512+2*128*256)):
    buf = bytearray(length+2)
    source = memoryview(b'!'+src.tobytes())[1:]
    native.rest(source, memoryview(buf)[1:-1], last)
    assert buf[0] == buf[-1] == 0
    alias = bytearray(source)
    for a, b in [(source[:-1], buf), (source, bytes(length)), (source, buf[:length-1]), (alias, alias)]:
      with pytest.raises(ValueError, match='Invalid opening tail'):
        native.rest(a, b, last)
  if native.crc is not None:
    import zlib
    assert native.crc(image) == zlib.crc32(image)
    with pytest.raises(ValueError, match='Invalid CRC image'):
      native.crc(image[:-1])
  dst = bytearray(136*512+1)
  off = memoryview(b'!'+image)[1:]
  assert native.pack(off, None, dst) and not dst[-1]
  for pos in (0, 7, 255, 256, len(image)//2-1, len(image)//2, -1):
    invalid = bytearray(image)
    invalid[pos] ^= 1
    assert not native.pack(invalid, None, dst)
  assert opening(invalid, native.pack) == opening(invalid, None)
  prior = src.tobytes()*2
  shifted = np.stack([np.roll(src, 1, axis=2), np.roll(src, -1, axis=1)])
  size = 6*(128+256)
  for b, out in [(None, dst[:-2]), (prior, bytes(size)), (prior, bytearray(size-1)), (prior[:-1], dst)]:
    with pytest.raises(ValueError):
      native.pack(image, b, out)
  shared = bytearray(image)
  for a, b in ((shared, None), (shared, prior), (image, shared)):
    with pytest.raises(ValueError):
      native.pack(a, b, shared)

  with level5.usb_decode(strips=True, reuse=True) as restore:
    for pos in [None, (0, 0, 0, 1), (0, 5, 127, 255), (1, 0, 0, 0), (1, 5, 126, 255), (0, 2, 0, 0), (1, 3, 127, 255)]:
      test = shifted.copy()
      if pos:
        test[pos] ^= 1
      packets = []
      for pack in (None, native.pack):
        enc.pack = pack
        enc.prediction[:] = [bytes((13, 7))]
        packets.append(enc.encode(test.tobytes(), prior, state))
      assert packets[0] == packets[1] and restore(packets[1], prior) == test.tobytes()+state
  assert enc.packed_hits == 3  # unchanged, changed new column, changed new row


@pytest.mark.parametrize('conflict', [False, True])
def test_home_overdue_with_deferred_duplicate(monkeypatch, conflict):
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkTimeout

  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, p, b, q, reserve, _ = [level5.bench_tcp(stack.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    pair = level5.PairedUSB([a, b], 1, reserve=reserve, eager=True, duplex=True, recovery=True)
    pair.three_way = pair.intake = True
    tag = os.urandom(32)
    level5.usb_send(p, tag+b'pair\x00', Msg.INFER_RESP, 2, b'first')
    level5.usb_send(q, tag+b'pair\x01', Msg.INFER_RESP, 2, b'other' if conflict else b'first')
    due = time.monotonic()-.005
    with monkeypatch.context() as patch:
      def pause(*args, **kwargs):
        raise LinkTimeout('deferred duplicate')
      patch.setattr(b, 'recv', pause)
      alarm = (due, lambda: pytest.fail('Ready response bypassed'))
      assert pair.paired_receive(tag, Msg.INFER_RESP, 2, 5, observations=[alarm], poll_at=(due,)) == b'first'
    assert pair.next_rx == [3, 2] and 2 in pair.pending and not pair.rescue_count
    if conflict:
      with pytest.raises(ValueError, match='Conflicting paired copy'):
        pair.drain_idle(tag, Msg.INFER_RESP, time.perf_counter_ns()+100_000_000)
    else:
      assert pair.drain_idle(tag, Msg.INFER_RESP, time.perf_counter_ns()+100_000_000) == 1
      assert not pair.pending and pair.next_rx == [3, 3]


@pytest.mark.parametrize('feature, supported', [(0, False), (64, False), (128, True), (255, True)])
def test_home_arm_crc_feature(monkeypatch, feature, supported):
  import ctypes
  def aux(key):
    assert key == 16
    return feature
  monkeypatch.setattr(level5.sys, 'platform', 'linux')
  monkeypatch.setattr(level5.os, 'uname', lambda: SimpleNamespace(machine='aarch64'))
  monkeypatch.setattr(ctypes, 'CDLL', lambda _: SimpleNamespace(getauxval=aux))
  assert level5.home_crc_capable() is supported
  monkeypatch.setattr(ctypes, 'CDLL', lambda _: SimpleNamespace())
  assert not level5.home_crc_capable()


@pytest.mark.parametrize('mode', ['fast', 'slow_crc', 'slow_rows', 'bad_crc', 'bad_rows'])
def test_home_tail_and_crc_independent_selection(monkeypatch, mode):
  import numpy as np
  import zlib
  raw = np.random.default_rng(847).bytes(level5.IMAGE_SIZE)
  clock = [0]
  def rows(image, result, last):
    clock[0] += 2 if mode == 'slow_rows' else 0
    if last:
      level5.OpeningBlocks.last_rows(image, result[:72*512].reshape(72, 512), result[72*512:].reshape(2, 128, 256))
    else:
      level5.OpeningBlocks.luma(image[:, 68:92], result.reshape(48, 512))
    if mode == 'bad_rows':
      result[-1] ^= 1

  def crc(image):
    clock[0] += 5 if mode == 'slow_crc' else 0
    return zlib.crc32(image) ^ int(mode == 'bad_crc')

  # Give both reference paths a fixed cost outside the candidate clock.
  times = iter([0, 12, 20, 30, 40, 50, 60, 72, 80, 92, 100, 110]*2)
  monkeypatch.setattr(level5.time, 'thread_time_ns', lambda: next(times)+clock[0])
  encoder = SimpleNamespace(pack_rest=None, image_crc=None)
  native = SimpleNamespace(rest=rows, crc=crc)
  if mode.startswith('bad'):
    with pytest.raises(ValueError, match='mismatch'):
      level5.tune_home_tail(encoder, native, raw)
    return
  level5.tune_home_tail(encoder, native, raw)
  assert (encoder.pack_rest is rows) == (mode != 'slow_rows')
  assert (encoder.image_crc is crc) == (mode != 'slow_crc')


@pytest.mark.parametrize('bad', [False, True])
def test_home_crc_covers_image_and_feedback(monkeypatch, bad):
  import numpy as np
  import zlib
  import zstandard as zstd
  for flag in ('HOME_HUD', 'JETLINK_MIDDLE', 'JETLINK_PANEL', 'USB_BALANCED', 'JETLINK_RENDERER'):
    monkeypatch.setattr(level5, flag, True)
  enc = level5.StreamEncoder(level5.StripCompressor(zstd.ZstdCompressor(level=1), None))
  calls = []
  def crc(image):
    calls.append(len(image))
    return zlib.crc32(image) ^ int(bad)
  enc.image_crc = crc
  enc.prediction[:] = [bytes((13, 7))]
  planes = np.random.default_rng(12).integers(0, 8, (6, 128, 256), np.uint8)
  photos = level5.PanelFrames(planes)
  prior, raw = photos(0).tobytes(), photos(1).tobytes()
  state = os.urandom(level5.RAW_SIZE-level5.IMAGE_SIZE)
  packet = enc.encode(raw, prior, state)
  assert calls == [level5.IMAGE_SIZE]
  with level5.usb_decode(strips=True, reuse=True) as restore:
    if bad:
      with pytest.raises(ValueError, match='checksum'):
        restore(packet, prior)
    else:
      assert restore(packet, prior) == raw+state
      assert int.from_bytes(packet[1:5], 'little') == zlib.crc32(raw+state)


@pytest.mark.parametrize('guarded', [None, 4, 5, 8, 17, 18])
@pytest.mark.parametrize('awake', [None, 4, 5, 6, 8, 18])
def test_home_guard_queue_evidence(guarded, awake):
  split = level5.home_queue_split(5, 17, 20, guarded=guarded, awake=awake)
  assert split['idle_to_send_ns'] == 12 and split['send_to_reply_ns'] == 3
  if guarded in (5, 8, 17):
    assert split['idle_through_guard_ns'] == guarded-5 and split['guard_to_send_ns'] == 17-guarded
    if awake is not None and 5 <= awake <= guarded:
      assert split['idle_to_wake_ns'] == awake-5 and split['wake_to_guard_ns'] == guarded-awake
    else:
      assert len(split) == 4
  else:
    assert len(split) == 2


@pytest.mark.parametrize('delay_ms', [55, 237, 700])
def test_home_peer_lost_between_requests(monkeypatch, delay_ms):
  import socket
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  journal = dict(last_frame=69, matched=70)
  release = 1_000_000_000
  now = release+delay_ms*1_000_000
  monkeypatch.setattr(level5.time, 'perf_counter_ns', lambda: now)
  with ExitStack() as stack:
    a, b, c, d, reserve, peer = [level5.bench_tcp(stack.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    link = level5.PairedUSB([a, c], 90, reserve=reserve, duplex=True, recovery=True)
    link.three_way = link.intake = True
    peer.close()
    with pytest.raises(OSError):
      level5.home_idle(link, b'k', Msg.INFER_RESP, now+30_000_000, release, journal)
    assert journal['idle_failure'] == dict(last_sent=69, since_release_ns=delay_ms*1_000_000, until_next_ns=30_000_000)
    detail = journal['idle_receive']
    assert (detail['stage'], detail['lane'], detail['reason']) == ('reserve', 2, 'peer_closed')
    assert not any(s.idle_probe for s in (a, c, reserve))
    assert journal['matched'] == 70 and 'in_flight' not in journal
    assert link.fault_until_ns == release+level5.OUTAGE_MS*1_000_000-level5.HOME_ABORT_RESERVE_NS
    if delay_ms == 700:
      assert level5.home_reply_failure(None, lambda: pytest.fail('waited'), link.fault_until_ns, last_sent=69) is None
    for frame in (69, 70):
      event = dict(lane=0, frame=frame, seq=frame+1, stage='complete', bytes_written=5008, wall_ns=delay_ms*1_000_000,
                   budget_ns=20_000_000, cpu_ns=20, runqueue_ns=10, sendmsg_ns=delay_ms*1_000_000-30)
      line = b'NEXO_TX1 '+json.dumps(event).encode()+b'\n'
      assert level5.home_reply_failure(None, None, 0, line, last_sent=69) == (event if frame == 69 else None)


@pytest.mark.parametrize('change', [dict(replied=71), dict(received=71), dict(received=True), dict(replied=68),
                                    dict(pending=-1), dict(late=71), dict(errno=104), dict(reason='unknown'),
                                    dict(reason=['io']), dict(payload='secret')])
def test_home_stop_rejects_untrusted_progress(change):
  row = dict(reason='renderer_stall', received=70, replied=70, pending=1, rows=70, skipped=0, late=0, errno=0)
  line = b'NEXO_STOP1 '+json.dumps(row | change).encode()+b'\n'
  assert level5.home_reply_failure(None, None, 0, line, last_sent=69) is None


@pytest.mark.parametrize(('error', 'reason'), [('Resident memory budget exceeded: 5 bytes', 'memory_floor'),
                                               ('Resident guard or deadline lost', 'guard_or_deadline'),
                                               ('sensitive', 'supervisor')])
def test_home_supervisor_abort_is_distinct_from_tx(error, reason):
  row = dict(status='aborted', phase='preflight_or_monitor', error=error)
  def parse(record):
    return level5.home_reply_failure(None, None, 0, json.dumps(record).encode()+b'\n')
  assert parse(row) == dict(reason=reason)
  assert parse(dict(row, status='ok')) is None
  assert parse(dict(row, phase='unknown')) is None
  assert parse(dict(row, error='x'*512)) is None


@pytest.mark.parametrize('sent', [False, True])
def test_home_stop_preserves_original_exception(monkeypatch, sent):
  from openpilot.tools.jetson.transport.base import LinkError
  lane = SimpleNamespace(last_send=dict(failed=sent))
  link = SimpleNamespace(links=[lane, lane], reserve=lane, received=70, replied=69, pending={})
  lines = []
  monkeypatch.setattr(level5, 'home_fault_line', lambda marker, event: lines.append(marker+json.dumps(event).encode()+b'\n'))
  with pytest.raises(LinkError, match='private'), ExitStack() as stack:
    stack.push(level5.home_stop_observer(link))
    raise LinkError('private') from ConnectionResetError(104, 'sensitive')
  if sent:
    assert not lines
  else:
    assert b'private' not in lines[0] and b'sensitive' not in lines[0]
    assert level5.home_reply_failure(None, None, 0, lines[0], last_sent=69) == dict(
      reason='io', errno=104, received=70, replied=69, pending=0, rows=0, skipped=0, late=0)


@pytest.mark.parametrize('lane', [0, 1, 2])
@pytest.mark.parametrize('cut', [1, 35, 65])
@pytest.mark.parametrize('ready_ns', [None, 44_999_999, 45_000_000])
def test_home_idle_fragment_never_waits_or_discards(monkeypatch, lane, cut, ready_ns):
  import hashlib
  import socket
  import time
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import NonblockingSocketIO
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(NonblockingSocketIO, '_read_into', lambda *_: pytest.fail('waited on a redundant fragment'))
  with ExitStack() as stack:
    a, p, b, q, reserve, r = [level5.bench_tcp(stack.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    link = level5.PairedUSB([a, b], 90, reserve=reserve, duplex=True, recovery=True)
    link.three_way = link.intake = True
    link.next_frame, link.next_rx = 71, [71, 71]
    key, kind, payload = b'test', wire.Msg.INFER_RESP, b'validated response'
    if lane == 2:
      seq, auth, body = 1, key+b'reserve', (70).to_bytes(4, 'little')
    else:
      link.next_rx[lane] = 70
      link.pending[70] = hashlib.sha256(payload).digest()
      seq, auth, body = 70, key+b'pair'+bytes([lane]), payload
    packet = wire.pack_header(kind, seq, len(body)+32, 0)+level5.usb_tag(auth, kind, seq, body)+body
    sender = [p, q, r][lane].sock
    receiver = [a, b, reserve][lane]
    sender.sendall(packet[:cut])
    now = time.perf_counter_ns()
    journal = dict(last_frame=69)
    if ready_ns is not None:
      # Real socketpair, deterministic preemption after select. The
      # original case still uses the live clock for the entire exchange.
      stamps = iter([now])
      clock = SimpleNamespace(perf_counter_ns=lambda: next(stamps, now + ready_ns), monotonic=time.monotonic)
      monkeypatch.setattr(level5, 'time', clock)
    assert level5.home_idle(link, key, kind, now+50_000_000, now, journal) == (0, 0, 0)
    assert not receiver.idle_probe and link.next_frame == 71
    if ready_ns == 45_000_000:
      # At the 3 ms wake reserve plus 2 ms drain limit the prefix must
      # still be in the socket. Prove its bytes without consuming it.
      assert not receiver.rx.available and receiver.direct_reads == 0
      assert receiver.sock.recv(cut, socket.MSG_PEEK) == packet[:cut]
    else:
      assert receiver.rx.available == cut
    sender.sendall(packet[cut:])
    assert level5.usb_receive(receiver, auth, kind, seq, 1024) == body and not receiver.rx.available


@pytest.mark.parametrize('size', [4, 960, 961, 1377, 5164, 8192, 8193])
@pytest.mark.parametrize('cut', [3, 31, 32, 33, 63, 64, 65])
def test_home_small_send_identical_across_partial_writes(monkeypatch, size, cut):
  import socket
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  class Split(socket.socket):
    attempts = 0
    def sendmsg(self, parts):
      self.attempts += 1
      return super().sendmsg([b''.join(parts)[:cut]] if self.attempts == 1 else parts)
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b, c, d = [stack.enter_context(s) for _ in range(2) for s in socket.socketpair()]
    fast = level5.bench_tcp(stack.enter_context(Split(fileno=a.detach())))
    slow = JetlinkNcmTcpTransport(c)
    payload = bytes(size)
    for lane in (fast, slow):
      level5.usb_send(lane, b'k', wire.Msg.INFER_REQ, 3, payload)
    assert fast.sock.attempts == 2 and fast._send_deadline is None
    assert fast.last_send['bytes_written'] == slow.last_send['bytes_written']
    assert b.recv(10000) == d.recv(10000)


def test_home_complete_small_send_skips_partial_advance(monkeypatch):
  import socket
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  from openpilot.tools.jetson.transport import base
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(base, 'advance', lambda *_: pytest.fail('unexpected partial send'))
  with ExitStack() as stack:
    a, b = [stack.enter_context(s) for s in socket.socketpair()]
    lane = level5.bench_tcp(a)
    payload = bytes(1377)
    level5.usb_send(lane, b'k', wire.Msg.INFER_REQ, 3, payload)
    assert not lane.last_send['failed'] and lane._send_deadline is None
    assert b.recv(2048)[64:] == payload


@pytest.mark.parametrize('weak', [0, 1, 2])
@pytest.mark.parametrize('window', [None, 17, 18, 23, 24, 25])
def test_home_opening_window_floor(weak, window):
  windows = [dict(mss=1448, cwnd=20) for _ in range(3)]
  windows[weak] = dict(mss=1024, cwnd=window) if window else None
  head = 104 if (window or 0) >= 24 else 124 if (window or 0) >= 18 else 136
  assert level5.home_opening_rows(windows) == [head, 184-head, 72]


@pytest.mark.parametrize('fault', ['none', 'order', 'early', 'late', 'missing', 'window', 'mode', 'fallback', 'bool', 'fraction'])
def test_home_opening_timing_cannot_hide_latency(monkeypatch, fault):
  import numpy as np
  monkeypatch.setattr(level5, 'HOME_HUD', fault != 'mode')
  windows = [dict(mss=1448, cwnd=20) for _ in range(3)]
  trace = [(1, 2, 5, 2, 9, 15, 0, 0)] * 2
  lanes = [6803, 21714, 14489]
  panel = level5.panel_observations(trace, np.zeros((2, 9), dtype=int), windows, lanes, 0)
  report = dict(misses=0, trace=level5.bridge_trace(trace, 0, 0), panel_timing=panel, first_lanes=lanes,
                idle_reserve_replies=0, idle_intake_receipts=0, reflected_first=fault != 'fallback',
                opening_luma_rows=[104, 80, 72], opening_write_ns=[7, 9, 11],
                response_pair=dict(reply_rescues=0, reply_rescue_first=0, receipts=0, reserve_ack_hints=0, reserve_quick_ack_supported=True))
  if fault == 'none':
    level5.verify_panel_observations(report)
    return
  if fault == 'window':
    windows[0]['cwnd'] = 10
  if fault == 'fraction':
    report['opening_luma_rows'][0] = 104.0
  if fault == 'missing':
    del report['opening_write_ns']
  if fault in ('order', 'early', 'late', 'bool'):
    report['opening_write_ns'] = {'order': [7, 7, 9], 'early': [5, 9, 11], 'late': [7, 9, 12], 'bool': [True, 9, 11]}[fault]
  with pytest.raises(ValueError, match='opening dispatch|Opening writes'):
    level5.verify_panel_observations(report)


@pytest.mark.parametrize('reason', ['unavailable', 'probe_mismatch', 'clock_unavailable', 'no_gain', 'faster'])
def test_home_receiver_crc_choice(monkeypatch, reason):
  import ctypes
  import zlib
  class Library:
    def __call__(self, seed, data, size):
      assert seed == 0
      return zlib.crc32(ctypes.string_at(data, size)) ^ int(reason == 'probe_mismatch')

  def load(name):
    assert name == 'libdeflate.so.0'
    if reason == 'unavailable':
      raise OSError
    return SimpleNamespace(libdeflate_crc32=Library())

  with monkeypatch.context() as patch:
    patch.setattr(ctypes, 'CDLL', load)
    native = {'clock_unavailable': 0, 'no_gain': 95}.get(reason, 94)
    times = iter([tick for cost in (100, native, native, 100, 100, native) for tick in (0, cost)])
    patch.setattr(level5, 'time', SimpleNamespace(thread_time_ns=lambda: next(times)))
    check, report = level5.home_receiver_crc()
  assert report['reason'] == reason
  assert report['backend'] == ('libdeflate' if reason == 'faster' else 'zlib')
  raw = bytearray(level5.RAW_SIZE)
  for i in range(level5.PANEL_WARMUPS+1):
    raw[-1] = i
    assert check(raw) == zlib.crc32(raw)
  assert check(bytes(raw)) == zlib.crc32(raw)
  assert report['accelerated'] == ((level5.PANEL_WARMUPS+1) if reason == 'faster' else 0)
  level5.verify_receiver_crc(report, 1)


@pytest.mark.parametrize('change', [dict(checked=9001), dict(checked=True), dict(accelerated=-1), dict(accelerated=9012),
                                    dict(backend='zlib'), dict(reason='no_gain'), dict(four_calls_cpu_ns=[100, 95]),
                                    dict(four_calls_cpu_ns=[True, 1]), dict(four_calls_cpu_ns=None)])
def test_home_receiver_crc_evidence(change):
  valid = dict(backend='libdeflate', reason='faster', checked=9011, accelerated=9011, four_calls_cpu_ns=[100, 94])
  level5.verify_receiver_crc(valid, 9000)
  with pytest.raises(ValueError, match='receiver CRC'):
    level5.verify_receiver_crc({**valid, **change}, 9000)


@pytest.mark.parametrize('bad', [None, '-profile:v', '-g', '-bf', '-preset', '-maxrate', '-b:v', '-bufsize'])
def test_bulk_sim_encoder_budget(monkeypatch, bad):
  from pathlib import Path
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_h264_pipeline import H264UsbPipeline
  from openpilot.tools.jetson.hud_encoder import pipeline_class

  class Base(H264UsbPipeline):
    def _ffmpeg_command(self, *args):
      cmd = super()._ffmpeg_command(*args)
      if bad:
        cmd[cmd.index(bad)+1] = 'invalid'
      return cmd

  def command(target):
    cls = pipeline_class(level5.home_nv12_pipeline(Base, bulk_rate=target), {})
    pipe = cls(None, 462, 1920, 16, 20, target or '4667k', 1, 'ffmpeg', '', 'ffmpeg', 'libx264', '', '', 0, '', False, 0,
               False, False, '', False, ffmpeg_threads=2)
    return pipe._ffmpeg_command('ffmpeg', 'libx264', 'avi')

  if bad:
    with pytest.raises(ValueError, match='SIM Bulk encoder'):
      command(level5.SIM_BULK_RATE)
    return
  old = command(None)
  new = command(level5.SIM_BULK_RATE)
  assert level5.SIM_BULK_RATE == '3800k'
  assert new == [{'4667k': '3800k', 'ultrafast': 'superfast'}.get(arg, arg) for arg in old]
  assert all(new[new.index(arg)+1] == val for arg, val in [('-framerate', '20'), ('-preset', 'superfast'), ('-g', '1'),
                                                           ('-threads:v', '2'), ('-profile:v', 'baseline'), ('-bf', '0')])
  assert 'repeat-headers=1' in new[new.index('-x264-params')+1]


@pytest.mark.parametrize('bulk', [None, (0x04d8, 0x1234)])
def test_home_encoder_settings_scoped_to_bulk(monkeypatch, bulk):
  monkeypatch.setattr(level5, 'HOME_BULK', bulk)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'SOAK_FRAMES', 9000)
  scope = {}
  worker = level5.native_usb_source(tuned=True, stem=True, front_gpu=True, policy_gpu=True, bundle=True,
                                    middle=True, fused=True, soak=True, panel=True)
  exec(level5.bundle_source(worker), scope)
  code = scope['RENDERER_CODE']
  compile(code, 'sim-renderer', 'exec')
  assert f'SIM_BULK_RATE = {level5.SIM_BULK_RATE if bulk else None!r}' in code.splitlines()
  assert "if HOME_HUD and SIM_BULK_RATE is not None:" in code
  assert "['--usb-h264-bitrate', SIM_BULK_RATE]" in code
