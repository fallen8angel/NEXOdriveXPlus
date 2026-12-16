"""CPU-only tests for the explicit strong graph and native API admission."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from onnx import helper, TensorProto, numpy_helper
from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import INPUT_SHAPE, OUTPUT_SHAPE


def fixture():
  weight = numpy_helper.from_array(np.full((1024, 4096), .03125, dtype=np.float16), 'w')
  graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'])], 'candidate',
      [helper.make_tensor_value_info('x', TensorProto.FLOAT16, INPUT_SHAPE)],
      [helper.make_tensor_value_info('y', TensorProto.FLOAT16, OUTPUT_SHAPE)], [weight])
  return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])


def test_explicit_graph_preserves_bytes_and_io():
  original = fixture()
  before = original.SerializeToString()
  derived = strong.derive_model(original)
  assert original.SerializeToString() == before
  assert [node.op_type for node in derived.graph.node] == ['Cast', 'Cast', 'MatMul', 'Cast']
  assert derived.graph.initializer[0].SerializeToString() == original.graph.initializer[0].SerializeToString()
  assert derived.graph.input[0] == original.graph.input[0] and derived.graph.output[0] == original.graph.output[0]
  assert [node.attribute[0].i for node in derived.graph.node if node.op_type == 'Cast'] == [1, 1, 10]
  from onnx.reference import ReferenceEvaluator
  x = np.full(INPUT_SHAPE, .03125, dtype=np.float16)
  y, = ReferenceEvaluator(derived).run(None, {'x': x})
  assert y.dtype == np.float16 and y.shape == OUTPUT_SHAPE
  np.testing.assert_array_equal(y, np.ones(OUTPUT_SHAPE, dtype=np.float16))


def test_wrong_graph_rejected():
  m = fixture()
  m.graph.node[0].op_type = 'Add'
  with pytest.raises(ValueError, match='MatMul'):
    strong.derive_model(m)


class Config:
  def __init__(self):
    self.flags = {'tf32', 'fp16', 'prefer', 'obey'}
    self.profiling_verbosity = None
  def clear_flag(self, flag): self.flags.discard(flag)
  def get_flag(self, flag): return flag in self.flags


def test_strong_config_and_types():
  trt = NS(BuilderFlag=NS(TF32='tf32', FP16='fp16', PREFER_PRECISION_CONSTRAINTS='prefer',
                          OBEY_PRECISION_CONSTRAINTS='obey'), ProfilingVerbosity=NS(DETAILED='detailed'),
           LayerType=NS(MATRIX_MULTIPLY='mm', CONSTANT='const', SHUFFLE='shuffle', IDENTITY='id', CAST='cast'),
           float16='half', float32='float')
  config = Config()
  strong.configure(trt, config)
  assert not config.flags
  mm = NS(type='mm', num_inputs=2, num_outputs=1, get_input=lambda i: NS(dtype='float'),
          get_output=lambda i: NS(dtype='float'))
  net = NS(num_inputs=1, num_outputs=1, num_layers=1, get_layer=lambda i: mm,
           get_input=lambda i: NS(shape=INPUT_SHAPE, dtype='half'),
           get_output=lambda i: NS(shape=OUTPUT_SHAPE, dtype='half'))
  assert strong.constrain(trt, net, config) == strong.EVIDENCE
  mm.get_input = lambda i: NS(dtype='half')
  with pytest.raises(ValueError, match='tensor types'):
    strong.constrain(trt, net, config)
  config.flags.add('tf32')
  with pytest.raises(RuntimeError, match='flags'):
    strong.verify_flags(trt, config)


def bindings():
  trt = NS(ProfilingVerbosity=NS(DETAILED='detailed'), TensorFormat=NS(LINEAR='linear'),
           TensorIOMode=NS(INPUT='in', OUTPUT='out'), float16='half', float32='float',
           TensorLocation=NS(DEVICE='device'), LayerInformationFormat=NS(JSON='json'))
  shape = (1, 2, 4)
  items = {}
  for name, addr in (('x', 256), ('y', 512)):
    host = np.zeros(shape, dtype=np.float16)
    items[name] = NS(name=name, shape=shape, nbytes=16, device_ptr=addr, host=host,
                     dtype=host.dtype, host_ptr=host.ctypes.data, is_input=name == 'x')
  native = NS(profiling_verbosity='detailed', num_io_tensors=2, get_tensor_name='xy'.__getitem__,
              get_tensor_mode=lambda n: 'in' if n == 'x' else 'out',
              get_tensor_shape=lambda n: shape, get_tensor_dtype=lambda n: 'half',
              get_tensor_format=lambda n: 'linear', get_tensor_vectorized_dim=lambda n: -1,
              get_tensor_components_per_element=lambda n: 1, get_tensor_bytes_per_component=lambda n: 2,
              get_tensor_location=lambda n: 'device', create_engine_inspector=lambda: NS(
                get_engine_information=lambda f: '{"Layers":[{"Name":"MatMul","TacticName":"test"}]}'))
  context = NS(get_tensor_strides=lambda n: (8, 4, 1), get_tensor_shape=lambda n: shape,
               get_tensor_address=lambda n: np.uint64(items[n].device_ptr))
  return NS(engine=native, context=context, bindings=items, inputs={'x': items['x']}, outputs={'y': items['y']}), trt


def test_engine_inspection_rejects_bad_layout_and_addresses():
  engine, trt = bindings()
  native, context = engine.engine, engine.context
  out = strong.inspect_engine(engine, trt)
  assert out['io']['x']['device_address_verified'] and out['inspector']['Layers'][0]['TacticName'] == 'test'
  native.get_tensor_vectorized_dim = lambda n: 1
  with pytest.raises(ValueError, match='non-dense'):
    strong.inspect_engine(engine, trt)
  native.get_tensor_vectorized_dim = lambda n: -1
  context.get_tensor_address = lambda n: 124
  with pytest.raises(ValueError, match='binding address'):
    strong.inspect_engine(engine, trt)


@pytest.mark.parametrize('count,width', [(-1, -1), (-1, 2), (1, -1), (1, 2)])
def test_linear_scalar_trt_103_sentinels(count, width):
  engine, trt = bindings()
  engine.context.get_tensor_strides = lambda n: (0, 4, 1)
  engine.engine.get_tensor_components_per_element = lambda n: count
  engine.engine.get_tensor_bytes_per_component = lambda n: width
  out = strong.inspect_engine(engine, trt)['io']['y']
  assert out['reported_components'] == count and out['reported_component_bytes'] == width
  assert out['bytes_per_component'] == 2 and out['bytes'] == 16


@pytest.mark.parametrize('method,value', [
  ('get_tensor_name', 'x'), ('get_tensor_name', 'unknown'), ('get_tensor_shape', (2, 4)),
  ('get_tensor_mode', 'out'), ('get_tensor_dtype', 'float'), ('get_tensor_format', 'chw4'),
  ('get_tensor_location', 'host'), ('get_tensor_components_per_element', 0),
  ('get_tensor_components_per_element', True), ('get_tensor_bytes_per_component', 4),
  ('get_tensor_strides', (8, 5, 1)), ('get_tensor_strides', (-1, 4, 1)),
  ('get_tensor_strides', (4, 1)), ('get_tensor_address', None), ('get_tensor_address', 0),
  ('get_tensor_address', 256.1), ('get_tensor_address', True)])
def test_reject_malformed_tensor_metadata(method, value):
  engine, trt = bindings()
  setattr(engine.context if hasattr(engine.context, method) else engine.engine, method, lambda n: value)
  with pytest.raises(ValueError):
    strong.inspect_engine(engine, trt)


@pytest.mark.parametrize('field,value', [('device_ptr', 262), ('host_ptr', 10), ('nbytes', 15), ('dtype', np.float32)])
def test_reject_overlap_or_stale_host_metadata(field, value):
  engine, trt = bindings()
  setattr(engine.outputs['y'], field, value)
  with pytest.raises(ValueError, match='y:'):
    strong.inspect_engine(engine, trt)


def test_error_location_and_digest():
  cpu = np.zeros((2, 3), dtype=np.float16)
  gpu = cpu.copy()
  gpu[1, 2] = .01
  out = strong.error_detail(cpu, gpu, cpu.astype(np.float64))
  assert out['worst_index'] == [1, 2] and out['over_tolerance_count'] == 1
  assert out['max_abs_error'] == float(gpu[1, 2])
  assert out['gpu_output_sha256'] != out['oracle_output_sha256']


def test_strong_native_builder_passes_creation_flag_and_requires_callback():
  from openpilot.tools.jetson.nexo_n16_trt_memory import _BoundedBuilder, bounded_vendor_builder
  calls = []
  native = NS(max_threads=8, create_network=lambda flags: calls.append(flags) or object())
  trt = NS(NetworkDefinitionCreationFlag=NS(STRONGLY_TYPED=1))
  bounded = _BoundedBuilder(native, trt, 256 << 20, strong_precision=True)
  bounded.create_network(0)
  assert calls == [2]
  with pytest.raises(ValueError, match='network flags'):
    bounded.create_network(2)
  with pytest.raises(ValueError, match='explicit candidate callback'):
    with bounded_vendor_builder(NS(), 256, strong_precision=True):
      pass


@pytest.mark.parametrize('fault', [None, 'stale_input', 'missing_output'])
def test_private_sibling_ort_and_mocked_device_buffers(tmp_path, monkeypatch, fault):
  """Run real CPU/FP64 and the synchronized worker path without GPU hardware."""
  import sys
  from pathlib import Path
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_upstream_audit as audit
  from openpilot.tools.jetson.carrot_light2_seed_candidates import source_digest
  source, plan = tmp_path / 'model.onnx', tmp_path / 'mock.plan'
  weights = numpy_helper.from_array(np.eye(4, dtype=np.float16), 'w')
  shape = [1, 2, 4]
  graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'])], 'mock',
      [helper.make_tensor_value_info('x', TensorProto.FLOAT16, shape)],
      [helper.make_tensor_value_info('y', TensorProto.FLOAT16, shape)], [weights])
  source.write_bytes(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9).SerializeToString())
  plan.write_bytes(b'mock')
  row = {'index': 111, 'op': 'MatMul', 'sha256': source_digest(source),
         'inputs': [[10, shape, False], [10, [4, 4], True]], 'outputs': [[10, shape, False]]}
  study = {'candidate': row, 'inventory_sha256': parity.INVENTORY_SHA}
  engine, trt = bindings()
  x, y = engine.inputs['x'].host, engine.outputs['y'].host
  engine.host_input = lambda name: engine.inputs[name].host
  engine.stream = 1
  closed = []
  engine.close = lambda: closed.append(True)
  engine.last_gpu_us = 73
  def run():
    engine.device_copy = x.copy()
    if fault != 'missing_output':
      y[:] = x
    return {'y': y}
  engine.run = run
  def readback(dst, src, size, stream):
    assert dst == x.ctypes.data and src == 256 and size == x.nbytes and stream == engine.stream
    if fault != 'stale_input':
      x[:] = engine.device_copy
  backend = NS(engine=NS(__file__=__file__, TrtEngine=lambda p: engine, trt=trt),
               cudart=NS(memcpy_d2h_async=readback, stream_sync=lambda stream: None))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', backend)
  monkeypatch.setitem(audit.BLOBS, 'server/backends/trt/engine.py', audit.blob_id(audit.read_bounded(Path(__file__))))
  def execute():
    return parity.execute_private(study, source, plan, lambda: None, batch=True)
  if fault:
    with pytest.raises(ValueError, match='readback' if fault == 'stale_input' else 'finite'):
      execute()
  else:
    out = execute()
    assert parity.validate_receipt(out, sibling=row)
    assert out['synchronized_run_us'] == dict.fromkeys(parity.CASES, 73)
  assert closed == [True]
