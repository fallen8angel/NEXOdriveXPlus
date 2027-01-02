"""Bounded FE conversion, child RSS and exact output evidence. No GPU or vehicle."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import onnx
from onnx import TensorProto, helper
import pytest

from openpilot.tools.jetson import fe_gelu, fe_study, model_accuracy, trt_conv_gelu_experiment as island
from openpilot.tools.jetson.tests.test_fe_study import proof
from openpilot.tools.nexo_usb import fe_bench


@pytest.mark.parametrize('fault', ['none', 'original_type', 'island_type', 'changed', 'collision', 'disk', 'link'])
def test_strict_conversion_uses_private_files(tmp_path, monkeypatch, fault):
  shape = [1, 1, 2, 2]
  def value(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
  conv = helper.make_node('Conv', ['x', 'kernel'], ['conv'], name=island.CONV)
  act = helper.make_node('Gelu', ['conv'], ['y'], name=island.GELU, approximate='tanh')
  kernel = helper.make_tensor('kernel', TensorProto.FLOAT16, [1, 1, 1, 1], [1.])
  graph = helper.make_graph([conv, act], 'mini', [value('x')], [value('y')], [kernel])
  source, dst = tmp_path/'source', tmp_path/'dest'
  onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 20)]), str(source))
  original = source.read_bytes()
  monkeypatch.setattr(island, 'MODEL_SHA', hashlib.sha256(original).hexdigest())
  infer = onnx.shape_inference.infer_shapes_path
  calls = []

  def check(src, output, **kwargs):
    assert kwargs == dict(check_type=True, strict_mode=True)
    assert Path(output).parent.parent == tmp_path and not Path(output).exists()
    calls.append(src)
    if len(calls) == 2:
      if fault == 'disk':
        raise OSError('disk')
      if fault == 'collision':
        dst.write_bytes(b'other')
      if fault == 'changed':
        source.write_bytes(b'changed')
    infer(src, output, **kwargs)
    if fault == ('original_type' if len(calls) == 1 else 'island_type'):
      graph = onnx.load(output)
      del graph.graph.value_info[:]
      onnx.save(graph, output)

  monkeypatch.setattr(onnx.shape_inference, 'infer_shapes_path', check)
  if fault == 'none':
    result = island.make_candidate(source, dst)
    assert result['candidate_sha256'] == hashlib.sha256(dst.read_bytes()).hexdigest()
    assert not result['vehicle_approved'] and dst.stat().st_nlink == 1 and len(calls) == 2
    assert [node.op_type for node in onnx.load(dst).graph.node] == ['Conv', 'Cast', 'Gelu', 'Cast']
  else:
    if fault == 'link':
      dst.symlink_to(tmp_path/'elsewhere')
    error = FileExistsError if fault in ('collision', 'link') else OSError if fault == 'disk' else ValueError
    with pytest.raises(error):
      island.make_candidate(source, dst)
    if fault == 'collision':
      assert dst.read_bytes() == b'other'
    else:
      assert not dst.exists() and not (tmp_path/'elsewhere').exists()
  assert not list(tmp_path.glob('.shape-*'))
  if fault != 'changed':
    assert source.read_bytes() == original


@pytest.mark.parametrize('bounded', [True, False])
def test_ort_memory_policy_is_opt_in(monkeypatch, bounded):
  options = SimpleNamespace(enable_cpu_mem_arena=True, enable_mem_pattern=True)
  session = SimpleNamespace(get_inputs=list, get_outputs=list, get_providers=lambda: ['CPUExecutionProvider'])
  mock = SimpleNamespace(SessionOptions=lambda: options, GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL='none'),
                         __version__='test', InferenceSession=lambda *a, **kw: session)
  monkeypatch.setitem(sys.modules, 'onnxruntime', mock)
  model_accuracy.CPUReference('unused', threads=1, **({'bounded_memory': True} if bounded else {})).close()
  assert (options.enable_cpu_mem_arena, options.enable_mem_pattern) == (not bounded, not bounded)
  assert options.intra_op_num_threads == options.inter_op_num_threads == 1 and options.graph_optimization_level == 'none'


@pytest.mark.parametrize('providers', [[], ['CUDAExecutionProvider'], ['CUDAExecutionProvider', 'CPUExecutionProvider']])
@pytest.mark.parametrize('bounded', [True, False])
def test_cpu_reference_checks_loaded_provider(monkeypatch, providers, bounded):
  session = SimpleNamespace(get_inputs=list, get_outputs=list, get_providers=lambda: providers)
  mock = SimpleNamespace(SessionOptions=SimpleNamespace, GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL='none'),
                         __version__='test', InferenceSession=lambda *a, **kw: session)
  monkeypatch.setitem(sys.modules, 'onnxruntime', mock)
  with pytest.raises(ValueError, match='CPU provider'):
    model_accuracy.CPUReference('unused', threads=1, bounded_memory=bounded)


@pytest.mark.parametrize('peak', [None, True, 3.14, -1, 0, 17 << 20, 300 << 10])
def test_peak_is_diagnostic_only(peak, capsys):
  result = fe_study.verdict(dict(proof(), cpu_peak_kib=peak))
  assert result['synthetic_passed'] and ('cpu_peak_kib' in result) == (peak == 300 << 10)
  with pytest.raises(fe_bench.Stop):
    fe_bench.summarize(dict(result, reason='OFFROAD_DENIED'), True)
  assert ('최대 RSS 300.0 MiB' in capsys.readouterr().out) == (peak == 300 << 10)


@pytest.mark.parametrize('key,value', [('hidden_differences', 1), ('signed_zeros', 1), ('signed_zeros', False), ('first_index', 0)])
def test_contradictory_zero_report_rejected_in_both_modes(key, value):
  data = proof()
  gpu = data['trials'][0]['gpu_replay']
  gpu['repeat_vs_replay'][key] = value
  assert not fe_study.verdict(data)['gpu_bit_exact']
  output = dict(gpu['repeat_vs_replay'], frames=9001, elements=9001*2576)
  paced = dict(io_readbacks=9001, outputs=output, replay_sha256='c'*64, late=0, max_slot_ns=100, max_work_ns=200, max_gap_ns=50000000,
               physical_hud_verified=False, vehicle_fallback_verified=False)
  assert not fe_gelu.paced_passed(paced)
  del output[key]
  assert fe_gelu.paced_passed(paced)


def test_gpu_must_use_same_reference_as_cpu():
  data = proof()
  gpu = data['trials'][0]['gpu_replay']
  gpu['reference'] = dict(gpu['reference'], version='different')
  assert not fe_study.verdict(data)['gpu_bit_exact']
