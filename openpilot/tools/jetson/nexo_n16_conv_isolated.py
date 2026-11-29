"""Scratch-only first Conv: independent FP64 oracle and separate typed engines."""
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array, load_arrays, save_arrays

from openpilot.tools.jetson.nexo_n16_matmul import PRESET as MATMUL_PRESET, SIDES as MATMUL_SIDES
from openpilot.tools.jetson.nexo_n16_residual import PRESET as RESIDUAL_PRESET, SIDES as RESIDUAL_SIDES

PRESET = ('conv-isolated',)
SIDES = ('conv16', 'conv32')
MIXED_PRESET = ('conv-mixed',)
NORM_PRESET = ('layernorm-isolated',)
NORM_SIDES = ('norm16', 'norm32', 'normmixed')
# (scratch ONNX/plan stem, replay phase); one plan is resident at a time.
REPLAYS = {PRESET: (('conv16', 'gpu_conv16'), ('conv32', 'gpu_conv32')),
           MIXED_PRESET: (('conv32', 'gpu_control32'), ('convmixed', 'gpu_convmixed')),
           NORM_PRESET: (('convmixed', 'gpu_norm_handoff'), *((side, 'gpu_' + side) for side in NORM_SIDES)),
           MATMUL_PRESET: tuple((side, 'gpu_' + side) for side in MATMUL_SIDES),
           RESIDUAL_PRESET: tuple((side, 'gpu_' + side) for side in RESIDUAL_SIDES)}


def independent_conv(x, weight, bias):
  """Reference for the pinned non-overlapping NCHW stem, not a general Conv."""
  import numpy as np

  if (x.ndim != 4 or weight.ndim != 4 or x.shape[0] != 1
      or x.shape[1] != weight.shape[1] or min(*x.shape, *weight.shape) <= 0
      or bias.shape != (weight.shape[0],)):
    raise ValueError('Unsupported isolated Conv dimensions')
  n, c, height, width = x.shape
  out, _, kh, kw = weight.shape
  if height % kh or width % kw:
    raise ValueError('Isolated Conv requires complete nonoverlapping patches')
  oh, ow = height // kh, width // kw
  if (x.size * 8 > 16 << 20 or weight.size * 8 > 16 << 20
      or n * out * oh * ow * 8 > 16 << 20 or oh * ow * out * c * kh * kw > 300_000_000):
    raise ValueError('Isolated Conv exceeds bounded oracle work')
  if not all(np.isfinite(v).all() for v in (x, weight, bias)):
    raise ValueError('Nonfinite isolated Conv operand')
  patches = x.reshape(n, c, oh, kh, ow, kw).transpose(0, 2, 4, 1, 3, 5)
  patches = patches.reshape(-1, c * kh * kw)
  w = weight.reshape(out, -1).astype(np.float64)
  result = np.empty((oh * ow, out), dtype=np.float64)
  for start in range(0, len(patches), 128):
    result[start:start + 128] = patches[start:start + 128].astype(np.float64) @ w.T + bias.astype(np.float64)
  return result.reshape(n, oh, ow, out).transpose(0, 3, 1, 2).copy()


def stem_operands(model, stage, original):
  """Validate the first Conv contract and read its observed ports and pinned constants."""
  import numpy as np
  from onnx import TensorProto as T, helper as h
  from openpilot.tools.jetson.nexo_n16_gpu_trace import conv_precision_evidence, read_fp16_initializer

  evidence = conv_precision_evidence(model)
  node = next(v for v in model.graph.node if v.name == evidence['producer'])
  attrs = evidence['attributes']
  if set(attrs) - {'auto_pad', 'dilations', 'group', 'kernel_shape', 'pads', 'strides'}:
    raise ValueError('Unexpected isolated Conv attributes')
  port_type = evidence['input'].get('dtype')
  if port_type not in ('FLOAT16', 'FLOAT') or evidence['output'].get('dtype') != port_type:
    raise ValueError('Unsupported resolved first Conv port type')
  port_dtype = np.float16 if port_type == 'FLOAT16' else np.float32
  constants = {v.name: v for v in model.graph.initializer}

  def original_constant(name):
    # ORT can widen the stem to FP32. Accept only a single exact widening
    # Cast from its original FP16 initializer, never a computed weight.
    if port_type == 'FLOAT':
      casts = [n for n in model.graph.node if name in n.output]
      if (len(casts) != 1 or casts[0].op_type != 'Cast' or casts[0].domain or len(casts[0].input) != 1
          or {a.name: h.get_attribute_value(a) for a in casts[0].attribute} not in
             ({'to': T.FLOAT}, {'to': T.FLOAT, 'saturate': 1})):
        raise ValueError('Unverified FP32 Conv constant origin: ' + name)
      name = casts[0].input[0]
    if name not in constants:
      raise ValueError('Missing original FP16 Conv constant: ' + name)
    return read_fp16_initializer(constants[name], external_dir=stage)

  weight = original_constant(node.input[1])
  bias = (original_constant(node.input[2])
          if len(node.input) == 3 and node.input[2] else np.zeros(weight.shape[0], np.float16))
  kernel = list(weight.shape[2:])
  if (len(kernel) != 2 or attrs.get('auto_pad', 'NOTSET') != 'NOTSET'
      or attrs.get('group', 1) != 1 or list(attrs.get('pads', [0] * 4)) != [0] * 4
      or list(attrs.get('dilations', [1, 1])) != [1, 1]
      or list(attrs.get('strides', [1, 1])) != kernel
      or list(attrs.get('kernel_shape', kernel)) != kernel):
    raise ValueError('Unsupported isolated Conv geometry')
  x, original_output = original[node.input[0]], original[node.output[0]]
  if (x.dtype != port_dtype or original_output.dtype != port_dtype
      or list(x.shape) != evidence['input']['shape']
      or list(original_output.shape) != evidence['output']['shape']):
    raise ValueError('Isolated Conv source input/output mismatch')
  return evidence, x, original_output, weight, bias


def write_scratch_conv(stage, side, x_shape, output_shape, weight, bias):
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper
  kernel = list(weight.shape[2:])
  dtype, tensor_type = (np.float16, T.FLOAT16) if side == 'conv16' else (np.float32, T.FLOAT)
  output_type = T.FLOAT16 if side == 'convmixed' else tensor_type
  nodes = [h.make_node('Conv', ['conv_input', 'weight', 'bias'],
                       ['sum_fp32' if side == 'convmixed' else 'conv_output'],
                       name='isolated_first_conv', kernel_shape=kernel, strides=kernel)]
  if side == 'convmixed':
    nodes.append(h.make_node('Cast', ['sum_fp32'], ['conv_output'], to=T.FLOAT16))
  graph = h.make_graph(nodes, side, [h.make_tensor_value_info('conv_input', tensor_type, list(x_shape))],
     [h.make_tensor_value_info('conv_output', output_type, list(output_shape))],
     initializer=[numpy_helper.from_array(weight.astype(dtype), name='weight'),
                  numpy_helper.from_array(bias.astype(dtype), name='bias')])
  small = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])
  onnx.checker.check_model(small)
  path = stage / (side + '.onnx')
  if path.exists() or path.is_symlink():
    raise ValueError('Refusing overwrite of isolated Conv graph')
  onnx.save_model(small, path)
  return path


def prepare_isolated_conv(stage, *, mixed=False):
  """Use the verified CPU trace's actual input; no modification of the left graph."""
  import hashlib
  import numpy as np
  import onnx
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session

  model = onnx.load(stage / 'left.onnx', load_external_data=False)
  evidence, x, original_output, weight, bias = stem_operands(model, stage, load_arrays(stage / 'trace-original.npz'))
  port_type = evidence['input']['dtype']
  # One real intermediate from the verified synthetic frame, plus one
  # deterministic nonuniform artificial tensor. Neither uses live cameras.
  probe = ((np.arange(x.size, dtype=np.int32) % 31 - 15).reshape(x.shape) / 16).astype(np.float16)
  cases = (x, probe)
  if any(not np.isfinite(a).all() or np.max(np.abs(a)) > np.finfo(np.float16).max for a in cases):
    raise ValueError('Invalid isolated Conv FP16 input')
  oracle = [independent_conv(a.astype(np.float16), weight, bias) for a in cases]
  if any(v.shape != original_output.shape for v in oracle):
    raise ValueError('Isolated Conv output geometry mismatch')
  if any(np.max(np.abs(v)) > np.finfo(np.float16).max for v in oracle):
    raise ValueError('Isolated Conv FP16 reference overflow')
  archive = {'original_graph_cpu0': original_output}
  report = {'scope': 'first_conv_only_two_synthetic_inputs', 'policy_scope': 'diagnostic_only',
            'conv_precision_evidence': evidence, 'cases': [], 'production_activation_allowed': False,
            'fp16_weight_payload_sha256': hashlib.sha256(weight.tobytes()).hexdigest(),
            'fp16_bias_payload_sha256': hashlib.sha256(bias.tobytes()).hexdigest()}
  for index, (a, ref) in enumerate(zip(cases, oracle, strict=True)):
    archive[f'input{index}'] = a
    archive[f'oracle{index}'] = ref
    report['cases'].append({'case': index, 'input_kind': 'verified_frame_zero_conv_operand' if index == 0 else 'nonuniform_synthetic_operand',
      'fp16_rounding_only_vs_fp64_oracle': compare_array(ref, ref.astype(np.float16).astype(np.float64), 'fp16_rounding_only')})
  # Keep the exact FP32 operand when ORT widened the graph. Never compare a
  # GPU fed a rounded operand against an oracle computed on a different input.
  for index, a in enumerate(cases):
    narrowed = a.astype(np.float16).astype(a.dtype)
    report['cases'][index]['input_fp16_rounding'] = compare_array(a, narrowed, 'input_rounding')
    if not np.array_equal(a, narrowed):
      archive[f'oracle32_{index}'] = independent_conv(a, weight, bias)
  for side in (*SIDES, 'convmixed') if mixed else SIDES:
    dtype = np.float16 if side == 'conv16' else np.float32
    path = write_scratch_conv(stage, side, x.shape, original_output.shape, weight, bias)
    session = cpu_session(path)
    for index, a in enumerate(cases):
      ref = archive.get(f'oracle32_{index}', oracle[index]) if side != 'conv16' else oracle[index]
      out = session.run(['conv_output'], {'conv_input': a.astype(dtype)})[0]
      if side == 'convmixed':
        report['cases'][index]['mixed_output_rounding_only_vs_fp64'] = compare_array(
          ref, ref.astype(np.float16).astype(np.float64), side)
        report['cases'][index]['mixed_cpu_vs_rounded_fp32_cpu'] = compare_array(
          archive[f'conv32_cpu{index}'].astype(np.float16), out, side)
      archive[f'{side}_cpu{index}'] = out
      report['cases'][index][side + '_cpu_vs_oracle'] = compare_array(ref, out.astype(np.float64), side)
      report['cases'][index][side + '_cpu_vs_rounded_oracle'] = compare_array(ref.astype(out.dtype), out, side)
    del session
  native = '16' if port_type == 'FLOAT16' else '32'
  report[f'original_graph_cpu_vs_isolated_fp{native}_cpu'] = compare_array(original_output, archive[f'conv{native}_cpu0'], 'original_vs_isolated')
  report['original_graph_cpu_vs_fp64_oracle'] = compare_array(archive.get('oracle32_0', oracle[0]), original_output.astype(np.float64), 'original_vs_oracle')
  save_arrays(stage / 'conv-isolated-inputs.npz', archive)
  return report


def replay_isolated_conv(stage, side, *, save_control=False):
  import numpy as np
  from jetlink.server.backends.trt.engine import TrtEngine
  from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest

  if side not in (*SIDES, 'convmixed') or (save_control and side != 'conv32'):
    raise ValueError('Unknown isolated Conv precision')
  plan = stage / (side + '.plan')
  receipt = read_report(stage / ('build_' + side + '-result.json'))
  if receipt['bytes'] != plan.stat().st_size or receipt['sha256'] != digest(plan):
    raise ValueError('Isolated Conv plan identity changed')
  arrays = load_arrays(stage / 'conv-isolated-inputs.npz')
  dtype = np.float16 if side == 'conv16' else np.float32
  control_path = stage / 'rounded-fp32-control.npz'
  control = {}
  if side == 'convmixed':
    control_receipt = read_report(stage / 'gpu_control32-result.json')
    if control_path.is_symlink() or not control_path.is_file() or control_receipt.get('control_sha256') != digest(control_path):
      raise ValueError('Paired FP32 GPU control identity changed')
    control = load_arrays(control_path)
    if set(control) != {'0', '1'}:
      raise ValueError('Incomplete paired FP32 GPU control')
  engine = TrtEngine(str(plan))
  cases = []
  try:
    session = GpuSession(engine, stage / (side + '.onnx'))
    for index in range(2):
      x = arrays[f'input{index}'].astype(dtype)
      cpu = arrays[f'{side}_cpu{index}']
      ref = arrays[f'oracle{index}']
      if side != 'conv16':
        ref = arrays.get(f'oracle32_{index}', ref)
      gpu = session.run(['conv_output'], {'conv_input': x})[0]
      metrics = {'case': index,
                 'gpu_vs_cpu': compare_array(cpu, gpu, side),
                 'gpu_vs_fp64_oracle': compare_array(ref, gpu.astype(np.float64), side),
                 'gpu_vs_rounded_oracle': compare_array(ref.astype(gpu.dtype), gpu, side)}
      # Simulate the FP16 interface of a possible future FP32 stem without
      # changing the original model, downstream tensors or acceptance policy.
      if np.max(np.abs(gpu.astype(np.float64))) <= np.finfo(np.float16).max:
        rounded = gpu.astype(np.float16)
        if save_control:
          control[str(index)] = rounded
        if side == 'convmixed':
          metrics['gpu_vs_rounded_fp32_gpu'] = compare_array(control[str(index)], gpu, side)
          if index == 0:
            metrics['gpu_vs_rounded_original_graph_cpu'] = compare_array(
              arrays['original_graph_cpu0'].astype(np.float16), gpu, side)
        if side == 'conv16' or f'oracle32_{index}' not in arrays:
          metrics['gpu_rounded_fp16_vs_isolated_cpu_fp16'] = compare_array(arrays[f'conv16_cpu{index}'], rounded, side)
        if side != 'convmixed' and index == 0 and arrays['original_graph_cpu0'].dtype == np.float16:
          metrics['gpu_rounded_fp16_vs_original_graph_cpu'] = compare_array(arrays['original_graph_cpu0'], rounded, side)
      else:
        if save_control or side == 'convmixed':
          raise ValueError('Mixed comparison exceeds the FP16 output range')
        metrics['fp16_interface_overflow'] = True
      if index == 0 and gpu.dtype == arrays['original_graph_cpu0'].dtype:
        metrics['gpu_vs_original_graph_cpu'] = compare_array(arrays['original_graph_cpu0'], gpu, side)
      cases.append(metrics)
  finally:
    engine.close()
  result = {'precision': side, 'cases': cases, 'production_activation_allowed': False}
  if save_control:
    save_arrays(control_path, control)
    result['control_sha256'] = digest(control_path)
  return result
