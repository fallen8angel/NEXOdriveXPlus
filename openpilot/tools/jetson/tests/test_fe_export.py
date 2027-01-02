"""Single-graph export must retain the FE file, interface and numerical checks."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import onnx
import pytest

from openpilot.tools.jetson import fe_gelu, onnx_contract, onnx_inputs, prepare_engine
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA

MODEL = Path(__file__).resolve().parents[4] / prepare_engine.MODEL


def test_contract_checks_same_bytes_after_releasing_graph(tmp_path, monkeypatch):
  # The checker accepts the original bytes. Passing a ModelProto triggers
  # another full serialization while the graph and its weights are live.
  vi = onnx.helper.make_tensor_value_info
  graph = onnx.helper.make_graph([onnx.helper.make_node('Identity', ['x'], ['y'])], 'test',
                                 [vi('x', onnx.TensorProto.FLOAT16, [1])], [vi('y', onnx.TensorProto.FLOAT16, [1])])
  path = tmp_path / 'model.onnx'
  raw = onnx.helper.make_model(graph).SerializeToString()
  path.write_bytes(raw)
  read, check = onnx.load_model_from_string, onnx.checker.check_model
  parsed, checked = [], []

  class GraphOwner:
    def __init__(self, model):
      self.graph, self.metadata_props = model.graph, model.metadata_props

  def observe_load(data):
    owner = GraphOwner(read(data))
    parsed.append((weakref.ref(owner), data))
    path.write_bytes(b'changed after the digest check')
    return owner

  def observe_check(data, *, full_check):
    assert len(parsed) == 1 and parsed[0][0]() is None
    assert data is parsed[0][1] and data == raw and full_check is True
    checked.append(True)
    check(data, full_check=full_check)

  monkeypatch.setattr(onnx, 'load_model_from_string', observe_load)
  monkeypatch.setattr(onnx.checker, 'check_model', observe_check)
  sha = hashlib.sha256(raw).hexdigest()
  contract = onnx_contract.inspect_model(path, sha)
  assert checked == [True] and contract['nbytes'] == len(raw) and contract['sha256'] == sha
  assert contract['outputs'] == [{'name': 'y', 'dtype': 'FLOAT16', 'shape': [1]}]
  with pytest.raises(ValueError, match='SHA-256 mismatch'):
    onnx_contract.inspect_model(path, sha)


def _session():
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_mem_pattern=False, enable_cpu_mem_arena=False)
  return SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options)


def test_reference_reuses_contract_with_vendor_spec_and_independent_digest(monkeypatch):
  vendor = pytest.importorskip('jetlink.spec')
  from openpilot.tools.jetson import model_accuracy

  expected = vendor.spec_from_onnx(str(MODEL), frame_skip=4)
  calls = []
  digest, from_meta = vendor.sha256_file, vendor.spec_from_meta
  monkeypatch.setattr(vendor, 'sha256_file', lambda path: calls.append('hash') or digest(path))
  monkeypatch.setattr(vendor, 'spec_from_meta', lambda *a, **kw: calls.append('spec') or from_meta(*a, **kw))
  monkeypatch.setattr(vendor, 'parse_file', lambda *_: pytest.fail('duplicate model parse'))
  monkeypatch.setattr(fe_gelu, 'require_reserve', lambda: calls.append('reserve'))
  memory = dict(available_before_kib=2 << 20, available_after_kib=2 << 20)
  monkeypatch.setattr(fe_gelu, 'release_unused', lambda: calls.append('release') or memory)
  monkeypatch.setattr(fe_gelu, '_sequence', lambda *a, **kw: None)
  monkeypatch.setattr(model_accuracy, 'CPUReference',
                      lambda *a, **kw: SimpleNamespace(evidence=dict(version='1.23.2', graph_optimization='disabled'),
                                                        session=_session(), fp16_images=set(), close=lambda: calls.append('close')))
  contract, spec, _, _ = fe_gelu.reference(MODEL)
  assert spec.to_dict() == expected.to_dict()
  assert calls == ['reserve', 'hash', 'reserve', 'spec', 'reserve', 'release', 'reserve', 'close']
  monkeypatch.setattr(onnx_contract, 'inspect_model', lambda *a: contract)
  for bad in (('0' * 64, expected.nbytes), (MODEL_SHA, expected.nbytes - 1)):
    monkeypatch.setattr(vendor, 'sha256_file', lambda _, answer=bad: answer)
    with pytest.raises(ValueError, match='changed during contract'):
      fe_gelu.reference(MODEL)
  assert calls.count('close') == 1


def test_export_checks_files_and_compares_only_image_prefixes(tmp_path, monkeypatch):
  checks, heads = [], []
  check = onnx.checker.check_model
  verify = onnx_inputs._verify_prefixes

  def observe_check(path, *, full_check):
    assert isinstance(path, str) and full_check is True
    checks.append(Path(path))
    check(path, full_check=full_check)

  def observe_heads(before, after):
    for prefix in (before, after):
      assert not prefix.graph.initializer
      assert {vi.name for vi in prefix.graph.input} == set(onnx_inputs.IMAGES)
    assert all(v.type.tensor_type.elem_type == onnx.TensorProto.UINT8 for v in before.graph.input)
    assert all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for v in after.graph.input)
    verify(before, after)
    heads.append(True)

  monkeypatch.setattr(onnx_inputs, 'copy', SimpleNamespace(deepcopy=lambda _: pytest.fail('full graph copy')))
  monkeypatch.setattr(onnx.checker, 'check_model', observe_check)
  monkeypatch.setattr(onnx_inputs, '_verify_prefixes', observe_heads)
  trial = fe_gelu.export(MODEL, tmp_path/'models')
  assert checks == [MODEL, Path(trial['onnx'])] and heads == [True]
  assert prepare_engine.digest(MODEL) == MODEL_SHA
  assert prepare_engine.digest(trial['onnx']) == fe_gelu.CANDIDATE


def test_reordered_images_stop_before_export(tmp_path, monkeypatch):
  apply = onnx_inputs._apply_plan
  def swap(model, raw, casts):
    apply(model, raw, casts)
    first, second = (model.graph.node[i] for i in casts)
    first.input[0], second.input[0] = second.input[0], first.input[0]

  monkeypatch.setattr(onnx_inputs, '_apply_plan', swap)
  with pytest.raises(ValueError, match='image head numerical parity'):
    fe_gelu.export(MODEL, tmp_path/'models')
  assert not list((tmp_path/'models').iterdir())
  assert prepare_engine.digest(MODEL) == MODEL_SHA


@pytest.mark.parametrize('side', ['original', 'candidate'])
@pytest.mark.parametrize('fault', ['none', 'write', 'session', 'recreated', 'provider', 'version', 'optimization', 'threads', 'image'])
def test_cpu_prebuild_guards_last_call(monkeypatch, side, fault):
  vendor = pytest.importorskip('jetlink.spec')
  from openpilot.tools.jetson import model_accuracy
  spec = SimpleNamespace(sha256=MODEL_SHA, nbytes=1, to_dict=dict)
  contract = dict(inputs=[], outputs=[], metadata={}, sha256=MODEL_SHA, nbytes=1)
  monkeypatch.setattr(onnx_contract, 'inspect_model', lambda *args: contract)
  monkeypatch.setattr(vendor, 'sha256_file', lambda _: (MODEL_SHA, 1))
  monkeypatch.setattr(vendor, 'spec_from_meta', lambda *args, **kwargs: spec)
  monkeypatch.setattr(prepare_engine, 'digest', lambda _: fe_gelu.CANDIDATE)
  memory = dict(available_before_kib=2 << 20, available_after_kib=2 << 20)
  monkeypatch.setattr(fe_gelu, 'release_unused', lambda: memory)
  monkeypatch.setattr(fe_gelu, 'require_reserve', lambda: None)
  closed = []

  def sequence(contract, spec, step, *, original):
    for n in range(148):
      step('static' if n < 8 else 'recurrent', {'features_buffer': np.zeros((1, 512), np.float16)})

  class Session:
    def __init__(self, path, **kwargs):
      self.role = 'original' if path == MODEL else 'candidate'
      self.session = _session()
      self.evidence = dict(version='1.23.2', graph_optimization='disabled')
      self.fp16_images = set() if self.role == 'original' else {'img', 'big_img'}
      self.count = 0

    def run(self, feeds):
      self.count += 1
      # A constant prediction can hide a changed input or even a different session.
      if self.count == 148 and self.role == side:
        if fault == 'write':
          feeds['features_buffer'].view(np.uint16)[0, -1] ^= 1
        elif fault == 'session':
          self.session = _session()
        elif fault == 'recreated':
          # set_providers() on ORT 1.23.2 replaces the native session and
          # its options even with the same Python wrapper and CPU provider.
          self.session.get_session_options = _session().get_session_options
        elif fault == 'provider':
          self.session.get_providers = lambda: ['CUDAExecutionProvider']
        elif fault == 'version':
          self.evidence['version'] = 'other'
        elif fault == 'optimization':
          self.session.get_session_options().graph_optimization_level = 99
        elif fault == 'threads':
          self.session.get_session_options().intra_op_num_threads = 2
        elif fault == 'image':
          self.fp16_images = {'img'}
      return {'outputs': np.zeros((1, 2576), np.float16)}

    def close(self):
      closed.append((self.role, self.count))

  monkeypatch.setattr(model_accuracy, 'CPUReference', Session)
  monkeypatch.setattr(fe_gelu, '_sequence', sequence)

  def compare():
    baseline = fe_gelu.reference(MODEL)
    return fe_gelu.cpu_check(dict(onnx='candidate'), baseline=baseline)

  if fault == 'none':
    key = 'available_before_kib' if side == 'original' else 'available_after_kib'
    memory[key] -= 1
    with pytest.raises(MemoryError, match='FE CPU reserve'):
      compare()
    assert not closed
    memory[key] += 1
    assert compare()['bit_exact']
  else:
    with pytest.raises(ValueError, match='read-only|backend'):
      compare()
  assert closed == [('original', 148)] + ([('candidate', 148)] if side == 'candidate' or fault == 'none' else [])


@pytest.mark.parametrize('images', [set(), {'img', 'big_img'}])
def test_cpu_recreated_before_dispatch_does_not_run(images):
  session = _session()
  cpu = SimpleNamespace(session=session, fp16_images=images, evidence=dict(version='1.23.2', graph_optimization='disabled'),
                        run=lambda _: pytest.fail('recreated session dispatched'))
  run = fe_gelu.checked_cpu_runner(cpu, images, '1.23.2')
  session.get_session_options = _session().get_session_options
  with pytest.raises(ValueError, match='backend'):
    run({})
