"""Synthetic first-stem LayerNorm only. All arrays and engines are private trial artifacts."""
import hashlib
import math

from openpilot.tools.jetson.nexo_n16_conv_isolated import NORM_SIDES, independent_conv, stem_operands, write_scratch_conv
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array, load_arrays, save_arrays

CASES = ('observed_conv', 'fp64_conv_rounded')


def norm_path(graph):
  """Resolve only the verified NCHW Conv -> optional FP16 Cast -> NHWC path."""
  from onnx import TensorProto as T, helper
  matches = [n for n in graph.node if n.name == 'node_layer_norm' and n.op_type == 'LayerNormalization' and not n.domain]
  if len(matches) != 1 or len(matches[0].input) != 3 or not matches[0].output or not matches[0].output[0]:
    raise ValueError('Missing N16 first LayerNormalization contract')
  norm = matches[0]
  producers = {o: n for n in graph.node for o in n.output if o}
  transpose = producers.get(norm.input[0])
  if (transpose is None or transpose.op_type != 'Transpose' or transpose.domain
      or {a.name: helper.get_attribute_value(a) for a in transpose.attribute} != {'perm': [0, 2, 3, 1]}):
    raise ValueError('Unsupported Conv to LayerNorm layout')
  parent = producers.get(transpose.input[0])
  if parent is not None and parent.op_type == 'Cast' and not parent.domain:
    if {a.name: helper.get_attribute_value(a) for a in parent.attribute} not in ({'to': T.FLOAT16}, {'to': T.FLOAT16, 'saturate': 1}):
      raise ValueError('Unsupported Conv to LayerNorm Cast')
    parent = producers.get(parent.input[0])
  if parent is None or parent.name != 'node_conv2d' or parent.op_type != 'Conv' or parent.domain:
    raise ValueError('First LayerNorm disconnected from first Conv')
  return parent, norm


def reference64(x, scale, bias, epsilon):
  """Independent two-pass population variance over the NHWC channel axis."""
  import numpy as np
  if (x.ndim != 4 or x.size == 0 or x.size > 1 << 20 or scale.shape != (x.shape[-1],) or bias.shape != scale.shape
      or not math.isfinite(epsilon) or epsilon <= 0):
    raise ValueError('Unsupported first LayerNorm reference geometry or epsilon')
  x = x.astype(np.float64)
  centered = x - x.mean(axis=-1, keepdims=True)
  variance = np.mean(centered * centered, axis=-1, keepdims=True)
  return centered / np.sqrt(variance + epsilon) * scale + bias


def prepare_layernorm(stage):
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_gpu_trace import read_fp16_initializer

  graph = onnx.load(stage / 'left.onnx', load_external_data=False)
  arrays = load_arrays(stage / 'trace-original.npz')
  _, norm = norm_path(graph.graph)
  attrs = {a.name: h.get_attribute_value(a) for a in norm.attribute}
  if set(attrs) - {'axis', 'epsilon', 'stash_type'} or attrs.get('axis', -1) not in (-1, 3) or attrs.get('stash_type', 1) != 1:
    raise ValueError('Unsupported first LayerNorm axes or stash type')
  epsilon = attrs.get('epsilon', 1e-5)
  constants = {v.name: v for v in graph.graph.initializer}
  scale, bias = [read_fp16_initializer(constants[n], external_dir=stage) for n in norm.input[1:]]
  _, conv_input, observed, weight, conv_bias = stem_operands(graph, stage, arrays)
  x = arrays[norm.input[0]]
  y = arrays[norm.output[0]]
  if (x.dtype != np.float16 or y.dtype != x.dtype or y.shape != x.shape
      or not np.array_equal(x, observed.astype(np.float16).transpose(0, 2, 3, 1))):
    raise ValueError('Observed Conv to LayerNorm handoff changed')
  ideal = independent_conv(conv_input, weight, conv_bias)
  if np.max(np.abs(ideal)) > np.finfo(np.float16).max:
    raise ValueError('FP64 Conv outside the model handoff range')
  inputs = (np.ascontiguousarray(x), np.ascontiguousarray(ideal.astype(np.float16).transpose(0, 2, 3, 1)))
  refs = [reference64(a, scale, bias, epsilon) for a in inputs]
  report = {'axis': attrs.get('axis', -1), 'epsilon': epsilon, 'stash_type': 1,
            'conv_handoff_delta': compare_array(inputs[1], inputs[0], 'conv_handoff'),
            'propagated_delta_fp64': compare_array(refs[1], refs[0], 'upstream_only'),
            'original_cpu_vs_fp64': compare_array(refs[0], y.astype(np.float64), 'original_cpu'),
            'cases': {}, 'production_activation_allowed': False}
  # Both GPU candidates must see the same exactly representable source operand.
  if not np.isfinite(conv_input).all() or not np.array_equal(conv_input, conv_input.astype(np.float16).astype(conv_input.dtype)):
    raise ValueError('Stem chain requires an exactly representable FP16 Conv operand')
  report['shared_conv_operand_sha256'] = hashlib.sha256(conv_input.astype(np.float16).tobytes()).hexdigest()
  report['original_norm_output_sha256'] = hashlib.sha256(y.tobytes()).hexdigest()
  for side in ('conv16', 'convmixed'):
    write_scratch_conv(stage, side, conv_input.shape, observed.shape, weight, conv_bias)
  archive = {'conv_operand': conv_input.astype(np.float32), 'scale': scale, 'bias': bias,
             'original_norm_output': y}
  for name, a, ref in zip(CASES, inputs, refs, strict=True):
    archive[name], archive['ref_' + name] = a, ref
    report['cases'][name] = {'input_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                             'output_rounding_only': compare_array(ref, ref.astype(np.float16).astype(np.float64), name)}
  for side in NORM_SIDES:
    half = side == 'norm16'
    mixed = side == 'normmixed'
    input_type = T.FLOAT if side == 'norm32' else T.FLOAT16
    nodes = [h.make_node('Cast', ['x'], ['wide'], to=T.FLOAT)] if mixed else []
    nodes.append(h.make_node('LayerNormalization', ['wide' if mixed else 'x', 'scale', 'bias'],
                             ['wide_y' if mixed else 'y'], **attrs))
    if mixed:
      nodes.append(h.make_node('Cast', ['wide_y'], ['y'], to=T.FLOAT16))
    affine_type = np.float16 if half else np.float32
    small = h.make_model(h.make_graph(nodes, side, [h.make_tensor_value_info('x', input_type, list(x.shape))],
                         [h.make_tensor_value_info('y', input_type, list(x.shape))],
                         initializer=[numpy_helper.from_array(scale.astype(affine_type), name='scale'),
                                      numpy_helper.from_array(bias.astype(affine_type), name='bias')]),
                         ir_version=10, opset_imports=[h.make_opsetid('', 17)])
    onnx.checker.check_model(small)
    path = stage / (side + '.onnx')
    with path.open('xb') as stream:
      stream.write(small.SerializeToString())
    session = cpu_session(path)
    for name in CASES:
      feed = archive[name].astype(np.float32) if side == 'norm32' else archive[name]
      out = session.run(['y'], {'x': feed})[0]
      archive[side + '_' + name] = out
      report['cases'][name][side] = compare_array(archive['ref_' + name], out.astype(np.float64), side)
      if name == CASES[0] and half:
        report['isolated_cpu_vs_original'] = compare_array(y, out, side)
    del session
  save_arrays(stage / 'norm-inputs.npz', archive)
  return report


def verified_engine(stage, side):
  from jetlink.server.backends.trt.engine import TrtEngine
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest

  plan = stage / (side + '.plan')
  built = read_report(stage / ('build_' + side + '-result.json'))
  if built.get('bytes') != plan.stat().st_size or built.get('sha256') != digest(plan):
    raise ValueError('LayerNorm engine identity changed')
  return TrtEngine(str(plan))


def measure_gpu_handoff(stage, *, native=False):
  """Measure one scratch Conv before any LayerNorm GPU plan is built."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession
  arrays = load_arrays(stage / 'norm-inputs.npz')
  cpu = read_report(stage / 'trace_original-result.json')['isolated_norm_cpu']
  conv_side = 'conv16' if native else 'convmixed'
  case = 'gpu_conv_native' if native else 'gpu_conv'
  source = arrays['conv_operand']
  operand_half = source.astype(np.float16)
  operand_sha = hashlib.sha256(operand_half.tobytes()).hexdigest()
  if not np.array_equal(source, operand_half.astype(source.dtype)) or operand_sha != cpu['shared_conv_operand_sha256']:
    raise ValueError('Stem chain shared Conv operand identity changed')
  operand = operand_half if native else source
  engine = verified_engine(stage, conv_side)
  try:
    session = GpuSession(engine, stage / (conv_side + '.onnx'))
    y = session.run(['conv_output'], {'conv_input': operand})[0]
  finally:
    engine.close()
  x = np.ascontiguousarray(y.transpose(0, 2, 3, 1))
  ref = reference64(x, arrays['scale'], arrays['bias'], cpu['epsilon'])
  report = {'conv_precision': conv_side, 'shared_conv_operand_sha256': operand_sha,
            'input_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'gpu_conv_vs_observed_cpu': compare_array(arrays['observed_conv'], x, 'handoff'),
            'gpu_conv_vs_rounded_conv64': compare_array(arrays['fp64_conv_rounded'], x, 'handoff'),
            'propagated_delta_fp64': compare_array(arrays['ref_fp64_conv_rounded'], ref, 'upstream_only'),
            'output_rounding_only': compare_array(ref, ref.astype(np.float16).astype(np.float64), 'rounding')}
  data = {case: x, 'ref_' + case: ref}
  for side in NORM_SIDES:
    model = cpu_session(stage / (side + '.onnx'))
    out = model.run(['y'], {'x': x.astype(np.float32) if side == 'norm32' else x})[0]
    data[side + '_' + case] = out
    report[side] = compare_array(ref, out.astype(np.float64), side)
    del model
  save_arrays(stage / ('norm-gpu-handoff-native.npz' if native else 'norm-gpu-handoff.npz'), data)
  return report


def replay_layernorm(stage, side):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession

  if side not in NORM_SIDES:
    raise ValueError('Unknown first LayerNorm precision')
  arrays = load_arrays(stage / 'norm-inputs.npz')
  cpu = read_report(stage / 'trace_original-result.json')['isolated_norm_cpu']
  arrays.update(load_arrays(stage / 'norm-gpu-handoff.npz'))
  arrays.update(load_arrays(stage / 'norm-gpu-handoff-native.npz'))
  cases = {**cpu['cases'], 'gpu_conv': read_report(stage / 'gpu_norm_handoff-result.json'),
           'gpu_conv_native': read_report(stage / 'gpu_norm_handoff_native-result.json')}
  if cases['gpu_conv'].get('conv_precision') != 'convmixed' or cases['gpu_conv_native'].get('conv_precision') != 'conv16':
    raise ValueError('LayerNorm Conv precision receipt changed')
  if any(cases[name].get('shared_conv_operand_sha256') != cpu['shared_conv_operand_sha256'] for name in ('gpu_conv', 'gpu_conv_native')):
    raise ValueError('Stem chain shared Conv operand identity changed')
  if hashlib.sha256(arrays['original_norm_output'].tobytes()).hexdigest() != cpu['original_norm_output_sha256']:
    raise ValueError('Stem chain original CPU output identity changed')
  engine = verified_engine(stage, side)
  measurements, chain_outputs = {}, {}
  try:
    session = GpuSession(engine, stage / (side + '.onnx'))
    for name in (*CASES, 'gpu_conv', 'gpu_conv_native'):
      x = arrays[name]
      if x.dtype != np.float16 or hashlib.sha256(x.tobytes()).hexdigest() != cases[name]['input_sha256']:
        raise ValueError('LayerNorm shared input identity changed')
      feed = x.astype(np.float32) if side == 'norm32' else x
      out = session.run(['y'], {'x': feed})[0]
      ref = arrays['ref_' + name]
      measurements[name] = {'gpu_vs_cpu': compare_array(arrays[side + '_' + name], out, side),
                            'gpu_vs_fp64': compare_array(ref, out.astype(np.float64), side),
                            'gpu_vs_rounded_ref': compare_array(ref.astype(out.dtype), out, side)}
      if name in ('gpu_conv', 'gpu_conv_native'):
        # Keep the original CPU result distinct from the mathematical oracle.
        # Only the public half handoff is compared, including norm32's final rounding.
        rounded = out.astype(np.float16)
        chain_outputs[name] = rounded
        measurements[name]['chain_vs_original_cpu'] = compare_array(arrays['original_norm_output'], rounded, 'stem_chain')
        measurements[name]['chain_vs_ideal_rounded'] = compare_array(
          arrays['ref_fp64_conv_rounded'].astype(np.float16), rounded, 'stem_chain_ideal')
  finally:
    engine.close()
  return {'precision': side, 'cases': measurements,
          'chain_scope': 'sequential_scratch_conv_and_layernorm_same_synthetic_operand',
          'mixed_vs_native_conv_chain': compare_array(chain_outputs['gpu_conv_native'], chain_outputs['gpu_conv'], 'stem_chain_ab'),
          'production_activation_allowed': False}
