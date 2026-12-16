"""CPU-only tests for the explicit strong graph and native API admission."""
from types import SimpleNamespace as NS
import numpy as np
import onnx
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


def test_engine_inspection_rejects_bad_layout_and_addresses():
  trt = NS(ProfilingVerbosity=NS(DETAILED='detailed'), TensorFormat=NS(LINEAR='linear'),
           TensorLocation=NS(DEVICE='device'), LayerInformationFormat=NS(JSON='json'))
  shape = (1, 2, 4)
  b = NS(shape=shape, nbytes=16, device_ptr=123, host=np.zeros(shape, dtype=np.float16))
  native = NS(profiling_verbosity='detailed', num_io_tensors=1,
              get_tensor_format=lambda n: 'linear', get_tensor_vectorized_dim=lambda n: -1,
              get_tensor_components_per_element=lambda n: 1, get_tensor_bytes_per_component=lambda n: 2,
              get_tensor_location=lambda n: 'device', create_engine_inspector=lambda: NS(
                get_engine_information=lambda f: '{"Layers":[{"Name":"MatMul","TacticName":"test"}]}'))
  context = NS(get_tensor_strides=lambda n: (8,4,1), get_tensor_address=lambda n: 123)
  engine = NS(engine=native, context=context, bindings={'x': b})
  out = strong.inspect_engine(engine, trt)
  assert out['io']['x']['device_address_verified'] and out['inspector']['Layers'][0]['TacticName'] == 'test'
  native.get_tensor_vectorized_dim = lambda n: 1
  with pytest.raises(ValueError, match='non-dense'):
    strong.inspect_engine(engine, trt)
  native.get_tensor_vectorized_dim = lambda n: -1
  context.get_tensor_address = lambda n: 124
  with pytest.raises(ValueError, match='binding address'):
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
