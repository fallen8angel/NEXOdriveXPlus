"""Explicit candidate-114 FP32 MatMul diagnostic, never a live model profile.

The serialized ONNX and FP16 bindings remain unchanged. Only the disposable
worker's weakly typed TensorRT build receives these strict layer constraints.
"""
PROFILE_ID = 'candidate114_fp32_matmul_tf32_off_fp16_io'
EVIDENCE = {
    'profile_id': PROFILE_ID,
    'matmul_layers': 1,
    'network_input_dtype': 'float16',
    'network_output_dtype': 'float16',
    'matmul_precision_constraint': 'float32',
    'matmul_output_type_constraint': 'float32',
    'tf32_enabled': False,
    'obey_precision_constraints': True,
    'prefer_precision_constraints': False,
    'native_accumulation_measured': False,
}


def configure(trt, config):
  """Configure before the fresh timing cache is created."""
  flags = trt.BuilderFlag
  config.clear_flag(flags.TF32)
  config.clear_flag(flags.PREFER_PRECISION_CONSTRAINTS)
  config.set_flag(flags.OBEY_PRECISION_CONSTRAINTS)
  verify_flags(trt, config)


def verify_flags(trt, config):
  flags = trt.BuilderFlag
  if (config.get_flag(flags.TF32) or config.get_flag(flags.PREFER_PRECISION_CONSTRAINTS)
      or not config.get_flag(flags.OBEY_PRECISION_CONSTRAINTS)):
    raise RuntimeError('Strict FP32 MatMul flags not applied')


def constrain(trt, network, config):
  """Fail closed on different graph, IO, flags or constraint readback."""
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import INPUT_SHAPE, OUTPUT_SHAPE
  verify_flags(trt, config)
  def io_ok():
    return (network.num_inputs == network.num_outputs == 1
            and tuple(network.get_input(0).shape) == INPUT_SHAPE
            and tuple(network.get_output(0).shape) == OUTPUT_SHAPE
            and network.get_input(0).dtype == network.get_output(0).dtype == trt.float16)
  if not io_ok() or not 1 <= network.num_layers <= 8:
    raise ValueError('Unexpected candidate network IO or layer count')
  types = trt.LayerType
  allowed = {types.MATRIX_MULTIPLY, types.CONSTANT, types.SHUFFLE, types.IDENTITY}
  layers = [network.get_layer(i) for i in range(network.num_layers)]
  matmuls = [layer for layer in layers if layer.type == types.MATRIX_MULTIPLY]
  if (any(layer.type not in allowed for layer in layers) or len(matmuls) != 1
      or matmuls[0].num_inputs != 2 or matmuls[0].num_outputs != 1):
    raise ValueError('Unexpected candidate MatMul parser topology')
  layer = matmuls[0]
  layer.precision = trt.float32
  layer.set_output_type(0, trt.float32)
  if (not layer.precision_is_set or layer.precision != trt.float32
      or not layer.output_type_is_set(0) or layer.get_output_type(0) != trt.float32
      or not io_ok()):
    raise RuntimeError('Strict FP32 MatMul constraint or FP16 network IO not applied')
  verify_flags(trt, config)
  return dict(EVIDENCE)


def validate_probe_record(record, baseline_seed):
  """Keep changed-profile evidence separate from the original FP16 seed."""
  if (record.get('mode') != 'precision_probe'
      or record.get('precision_evidence') != EVIDENCE
      or record.get('baseline_seed_sha256') != baseline_seed['sha256']
      or record.get('baseline_seed_used') is not False
      or record.get('input_seed_sha256') is not None
      or record.get('output_seed') is not None
      or record.get('initial_cache') != 'empty'
      or record.get('fresh_cache_retained') is not False
      or record.get('production_activation_allowed') is not False):
    raise ValueError('Invalid isolated precision probe receipt')
