"""Private candidate 114 explicit cast/strongly typed precision study."""
import json
import math

PROFILE_ID = 'candidate114_strong_explicit_fp32_tf32_off_fp16_io'
MODE = 'strong_explicit_fp32'
EVIDENCE = {'profile_id': PROFILE_ID, 'strongly_typed_network_requested': True,
            'matmul_input_types': ['float32', 'float32'], 'matmul_output_type': 'float32',
            'network_input_dtype': 'float16', 'network_output_dtype': 'float16',
            'tf32_enabled': False, 'fp16_builder_flag': False,
            'profiling_verbosity': 'detailed', 'native_accumulation_measured': False}
MAX_INSPECTOR_BYTES = 32 << 10


def derive_model(model):
  """Only one FP16 MatMul with stored FP16 weights; keep original IO and values."""
  import onnx
  from onnx import helper, TensorProto
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import INPUT_SHAPE, OUTPUT_SHAPE
  from openpilot.tools.jetson.carrot_light2_seed_candidates import port
  g = model.graph
  if (model.functions or g.sparse_initializer or len(g.node) != 1
      or len(g.input) != 1 or len(g.output) != 1 or len(g.initializer) != 1
      or len(model.opset_import) != 1 or model.opset_import[0].domain
      or model.opset_import[0].version < 13
      or port(g.input[0]) != (10, list(INPUT_SHAPE))
      or port(g.output[0]) != (10, list(OUTPUT_SHAPE))):
    raise ValueError('Unexpected original candidate graph')
  node, weight = g.node[0], g.initializer[0]
  inp, out = g.input[0].name, g.output[0].name
  if (node.op_type != 'MatMul' or node.domain or node.attribute or getattr(node, 'overload', '')
      or list(node.input) != [inp, weight.name] or list(node.output) != [out]
      or len({inp, out, weight.name}) != 3 or weight.data_type != TensorProto.FLOAT16
      or list(weight.dims) != [1024, 4096] or weight.external_data or weight.data_location != 0):
    raise ValueError('Unexpected original MatMul or weight')
  onnx.checker.check_model(model, full_check=True)
  derived = onnx.ModelProto()
  derived.CopyFrom(model)
  graph = derived.graph
  names = {inp, out, weight.name, *(v.name for v in g.value_info)}
  a, b, c = ('nexo_probe_input_fp32', 'nexo_probe_weight_fp32', 'nexo_probe_result_fp32')
  if names.intersection((a, b, c)):
    raise ValueError('Derived graph name collision')
  del graph.node[:]
  del graph.value_info[:]
  graph.node.extend([
      helper.make_node('Cast', [inp], [a], name='nexo_input_cast', to=TensorProto.FLOAT),
      helper.make_node('Cast', [weight.name], [b], name='nexo_weight_cast', to=TensorProto.FLOAT),
      helper.make_node('MatMul', [a, b], [c], name='nexo_fp32_matmul'),
      helper.make_node('Cast', [c], [out], name='nexo_output_cast', to=TensorProto.FLOAT16)])
  onnx.checker.check_model(derived, full_check=True)
  return derived


def write_derived(source, target):
  import onnx
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import CANDIDATE_SHA
  from openpilot.tools.jetson.carrot_light2_seed_candidates import source_digest
  if source_digest(source) != CANDIDATE_SHA or target.exists() or target.is_symlink():
    raise ValueError('Unreviewed source or unsafe derived path')
  derived = derive_model(onnx.load(source, load_external_data=False))
  with target.open('xb') as stream:
    stream.write(derived.SerializeToString())
  return source_digest(target)


def configure(trt, config):
  for name in ('TF32', 'FP16', 'PREFER_PRECISION_CONSTRAINTS', 'OBEY_PRECISION_CONSTRAINTS'):
    config.clear_flag(getattr(trt.BuilderFlag, name))
  config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
  verify_flags(trt, config)


def verify_flags(trt, config):
  if (any(config.get_flag(getattr(trt.BuilderFlag, name)) for name in
          ('TF32', 'FP16', 'PREFER_PRECISION_CONSTRAINTS', 'OBEY_PRECISION_CONSTRAINTS'))
      or config.profiling_verbosity != trt.ProfilingVerbosity.DETAILED):
    raise RuntimeError('Strong precision flags or inspector verbosity changed')


def constrain(trt, network, config):
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import INPUT_SHAPE, OUTPUT_SHAPE
  verify_flags(trt, config)
  if (network.num_inputs != 1 or network.num_outputs != 1
      or tuple(network.get_input(0).shape) != INPUT_SHAPE
      or tuple(network.get_output(0).shape) != OUTPUT_SHAPE
      or network.get_input(0).dtype != trt.float16 or network.get_output(0).dtype != trt.float16
      or not 1 <= network.num_layers <= 12):
    raise ValueError('Strong graph IO differs')
  layers = [network.get_layer(i) for i in range(network.num_layers)]
  types = trt.LayerType
  allowed = {types.MATRIX_MULTIPLY, types.CONSTANT, types.SHUFFLE, types.IDENTITY}
  if hasattr(types, 'CAST'):
    allowed.add(types.CAST)
  mm = [layer for layer in layers if layer.type == types.MATRIX_MULTIPLY]
  if (any(layer.type not in allowed for layer in layers) or len(mm) != 1
      or mm[0].num_inputs != 2 or mm[0].num_outputs != 1
      or any(mm[0].get_input(i).dtype != trt.float32 for i in range(2))
      or mm[0].get_output(0).dtype != trt.float32):
    raise ValueError('Strong parsed MatMul tensor types or topology differ')
  return dict(EVIDENCE)


def dense_strides(shape):
  result, stride = [], 1
  for size in reversed(shape):
    result.append(stride)
    stride *= size
  return tuple(reversed(result))


def check_scalar_storage(native, trt, name, itemsize):
  """Call only after validating tensor name, mode, shape and scalar dtype."""
  if (native.get_tensor_format(name) != trt.TensorFormat.LINEAR
      or native.get_tensor_location(name) != trt.TensorLocation.DEVICE
      or native.get_tensor_vectorized_dim(name) != -1):
    raise ValueError(f'{name}: non-dense format, vectorization or location')
  # TRT 10.3 NvInferRuntime.h also documents -1 for *unknown* names.
  # Infer scalar storage only after positive identity, dtype and layout checks.
  components = native.get_tensor_components_per_element(name)
  width = native.get_tensor_bytes_per_component(name)
  if (type(components) is not int or type(width) is not int
      or components not in (-1, 1) or width not in (-1, itemsize)):
    raise ValueError(f'{name}: invalid components={components}, bytes_per_component={width}')
  return components, width


def check_dense_strides(context, name, shape):
  strides = tuple(context.get_tensor_strides(name))
  expected = dense_strides(shape)
  # Strides are in elements. A singleton coordinate can only be zero.
  if (len(strides) != len(shape) or any(type(s) is not int or s < 0 or (d > 1 and s != e)
                                       for d, s, e in zip(shape, strides, expected, strict=True))):
    raise ValueError(f'{name}: non-dense strides={strides}, expected={expected}, shape={shape}')
  return strides


def inspect_bindings(engine, trt, *, dtype='float16', input_count=1):
  """Validate static, scalar Jetlink buffers before any H2D or enqueue."""
  import numpy as np
  native, context = engine.engine, engine.context
  dtype = np.dtype(dtype)
  scalar = {'float16': trt.float16, 'float32': trt.float32}[dtype.name]
  # One candidate input by default. The complete FE graph has six, with the
  # same scalar layout checks and exactly one output in both cases.
  if type(input_count) is not int or input_count not in (1, 6) or native.num_io_tensors != input_count + 1:
    raise ValueError('Unexpected TensorRT IO count')
  names = [native.get_tensor_name(i) for i in range(native.num_io_tensors)]
  if (any(not isinstance(n, str) or not n for n in names)
      or len(set(names)) != input_count + 1 or set(names) != set(engine.bindings)
      or len(engine.inputs) != input_count or len(engine.outputs) != 1
      or set(engine.inputs) | set(engine.outputs) != set(names)):
    raise ValueError('Unexpected TensorRT IO names or count')
  rows = {}
  ranges = {'host': [], 'device': []}
  for name in names:
    b = engine.bindings[name]
    is_input = name in engine.inputs
    mode = trt.TensorIOMode.INPUT if is_input else trt.TensorIOMode.OUTPUT
    if ((engine.inputs if is_input else engine.outputs)[name] is not b
        or b.name != name or b.is_input is not is_input or native.get_tensor_mode(name) != mode):
      raise ValueError(f'{name}: invalid binding direction')
    shape = tuple(b.shape)
    host = b.host
    if (not shape or any(type(d) is not int or d <= 0 for d in shape)
        or shape != tuple(native.get_tensor_shape(name)) or shape != tuple(context.get_tensor_shape(name))
        or shape != host.shape or native.get_tensor_dtype(name) != scalar
        or b.dtype != dtype or host.dtype != dtype):
      raise ValueError(f'{name}: inconsistent static shape or dtype')
    components, width = check_scalar_storage(native, trt, name, dtype.itemsize)
    strides = check_dense_strides(context, name, shape)
    size = math.prod(shape) * dtype.itemsize
    if b.nbytes != size or host.nbytes != size or not host.flags.c_contiguous or not host.flags.writeable:
      raise ValueError(f'{name}: invalid host layout or byte count, expected={size}')
    for kind, pointer, registered in (('device', b.device_ptr, context.get_tensor_address(name)),
                                      ('host', b.host_ptr, host.ctypes.data)):
      if (any(isinstance(p, bool) or not isinstance(p, (int, np.integer)) for p in (pointer, registered))
          or not 0 < int(pointer) <= (1 << 64) - size or int(registered) != int(pointer)):
        raise ValueError(f'{name}: invalid {kind} binding address ({type(registered).__name__})')
      start = int(pointer)
      if any(start < end and start + size > begin for begin, end in ranges[kind]):
        raise ValueError(f'{name}: overlapping {kind} buffers')
      ranges[kind].append((start, start + size))
    rows[name] = {'shape': list(shape), 'strides': list(strides), 'format': 'LINEAR',
                  'dtype': dtype.name, 'is_input': is_input, 'bytes': size, 'vectorized_dim': -1,
                  'reported_components': components, 'reported_component_bytes': width,
                  'components_per_element': 1, 'bytes_per_component': dtype.itemsize,
                  'device_address_verified': True, 'host_address_verified': True}
  return rows


def inspect_engine(engine, trt):
  native, context = engine.engine, engine.context
  if native.profiling_verbosity != trt.ProfilingVerbosity.DETAILED:
    raise ValueError('Detailed native inspector unavailable')
  rows = inspect_bindings(engine, trt)
  inspector = native.create_engine_inspector()
  inspector.execution_context = context
  raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
  if not isinstance(raw, str) or not 0 < len(raw.encode()) <= MAX_INSPECTOR_BYTES:
    raise ValueError('Missing or oversized native inspector')
  info = json.loads(raw)
  layers = info.get('Layers') if isinstance(info, dict) else None
  if not isinstance(layers, list) or not 0 < len(layers) <= 32 or any(not isinstance(x, dict) for x in layers):
    raise ValueError('Unexpected native inspector layer evidence')
  return {'io': rows, 'inspector': info, 'native_accumulation_measured': False}


def error_detail(cpu, gpu, high):
  import hashlib
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_candidate_numeric import ATOL, rounded_reference
  oracle = rounded_reference(high, gpu.shape, gpu.dtype)
  diff = np.abs(gpu.astype(np.float64) - oracle.astype(np.float64))
  flat = int(np.argmax(diff))
  index = np.unravel_index(flat, gpu.shape)
  def digest(x):
    return hashlib.sha256(x.tobytes(order='C')).hexdigest()
  return {'worst_index': [int(i) for i in index], 'gpu_value': float(gpu[index]),
          'cpu_value': float(cpu[index]), 'oracle_value': float(oracle[index]),
          'max_abs_error': float(diff[index]), 'over_tolerance_count': int(np.count_nonzero(diff > ATOL)),
          'output_element_count': int(diff.size), 'gpu_output_sha256': digest(gpu),
          'cpu_output_sha256': digest(cpu), 'oracle_output_sha256': digest(oracle)}


def validate_probe_record(record, baseline_seed):
  from openpilot.tools.jetson.nexo_n16_candidate_cache import valid_sha
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import CANDIDATE_SHA, CASES, OUTPUT_SHAPE, ATOL
  if (record.get('mode') != 'precision_probe' or record.get('precision_evidence') != EVIDENCE
      or record.get('baseline_seed_sha256') != baseline_seed['sha256']
      or record.get('baseline_seed_used') is not False or record.get('input_seed_sha256') is not None
      or record.get('output_seed') is not None or record.get('initial_cache') != 'empty'
      or record.get('fresh_cache_retained') is not False or record.get('production_activation_allowed') is not False
      or not valid_sha(record.get('derived_graph_sha256')) or record['derived_graph_sha256'] == CANDIDATE_SHA):
    raise ValueError('Invalid explicit precision probe receipt')
  parity = record.get('parity')
  if not isinstance(parity, dict):
    raise ValueError('Missing strong parity evidence')
  diag = parity.get('strong_diagnostics')
  if (not isinstance(diag, dict) or diag.get('derived_graph_sha256') != record['derived_graph_sha256']
      or diag.get('native_accumulation_measured') is not False
      or not isinstance(diag.get('engine'), dict) or not diag['engine'].get('io')
      or not diag['engine'].get('inspector') or set(diag.get('cases', {})) != set(CASES)):
    raise ValueError('Incomplete strong engine diagnostics')
  for name, row in diag['cases'].items():
    index = row.get('worst_index')
    error = row.get('max_abs_error')
    if (row.get('device_input_readback_verified') is not True
        or not isinstance(index, list) or len(index) != len(OUTPUT_SHAPE)
        or any(type(i) is not int or not 0 <= i < size for i, size in zip(index, OUTPUT_SHAPE, strict=True))
        or row.get('output_element_count') != math.prod(OUTPUT_SHAPE)
        or type(row.get('over_tolerance_count')) is not int
        or not 0 <= row['over_tolerance_count'] <= math.prod(OUTPUT_SHAPE)
        or type(error) not in (float, int) or not math.isfinite(error)
        or error != parity['cases'][name]['max_abs_errors']['gpu_vs_oracle']
        or (row['over_tolerance_count'] == 0) != (error <= ATOL)
        or type(row.get('derived_cpu_vs_oracle')) not in (int, float)
        or not 0 <= row['derived_cpu_vs_oracle'] <= ATOL
        or any(not valid_sha(row.get(k)) for k in
               ('gpu_output_sha256', 'cpu_output_sha256', 'oracle_output_sha256'))):
      raise ValueError('Invalid strong case diagnostics')
