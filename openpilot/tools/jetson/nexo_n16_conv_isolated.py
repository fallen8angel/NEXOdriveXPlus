"""Scratch-only first Conv: independent FP64 oracle and separate typed engines."""
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import POLICY, compare_array, load_arrays, save_arrays

from openpilot.tools.jetson.nexo_n16_matmul import PRESET as MATMUL_PRESET, SIDES as MATMUL_SIDES
from openpilot.tools.jetson.nexo_n16_residual import PRESET as RESIDUAL_PRESET, SIDES as RESIDUAL_SIDES

PRESET = ('conv-isolated',)
CPU_BIAS_PRESET = ('conv-cpu-bias',)
SIDES = ('conv16', 'conv32')
MIXED_PRESET = ('conv-mixed',)
NORM_PRESET = ('layernorm-isolated',)
NORM_SIDES = ('norm16', 'norm32', 'normmixed')
FP16_ACCUMULATION_CANDIDATES = (
  'fp32_fma_to_fp16', 'fp32_accum_fp16_product_to_fp16',
  'fp16_fma', 'fp16_separate',
  'fp16_bias_first', 'fp16_reverse_order', 'fp32_sum_half_then_bias',
)
# (scratch ONNX/plan stem, replay phase); one plan is resident at a time.
REPLAYS = {PRESET: (('conv16', 'gpu_conv16'), ('conv32', 'gpu_conv32')),
           MIXED_PRESET: (('conv32', 'gpu_control32'), ('convmixed', 'gpu_convmixed')),
           NORM_PRESET: (('conv16', 'gpu_norm_handoff_native'), ('convmixed', 'gpu_norm_handoff'), *((side, 'gpu_' + side) for side in NORM_SIDES)),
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


def channel_error_profile(expected, actual, *, limit=8):
  """Full NCHW output, not a sample-based claim of channel concentration."""
  import numpy as np

  if (expected.shape != actual.shape or expected.ndim != 4 or expected.shape[0] != 1
      or not 0 < expected.size <= 1_000_000 or type(limit) is not int or not 1 <= limit <= 8
      or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
    raise ValueError('Invalid bounded Conv channel comparison')
  channels = expected.shape[1]
  ref = expected.astype(np.float64).reshape(channels, -1)
  delta = actual.astype(np.float64).reshape(channels, -1) - ref
  absolute = np.abs(delta)
  failures = (absolute > POLICY['atol'] + POLICY['rtol'] * np.abs(ref)).sum(axis=1)
  maxima = absolute.max(axis=1)
  worst_error = np.argsort(-maxima, kind='stable')[:limit]
  worst_count = np.argsort(-failures, kind='stable')[:limit]
  selected = list(dict.fromkeys([int(i) for i in (*worst_error, *worst_count)]))
  if channels > 170 and 170 not in selected:
    selected.append(170)  # Explicit follow-up of the 2026-12-11 hypothesis.
  rows = {str(i): {'channel': i, 'elements': int(ref.shape[1]),
                   'outside_tolerance': int(failures[i]), 'max_abs_error': float(maxima[i]),
                   'mean_signed_error': float(delta[i].mean()),
                   'rmse': float(np.sqrt(np.mean(delta[i] ** 2)))} for i in selected}
  return {'scope': 'all_output_elements_nchw', 'channels': channels,
          'total_outside_tolerance': int(failures.sum()),
          'channels_with_failures': int(np.count_nonzero(failures)),
          'worst_by_max_error': [int(i) for i in worst_error],
          'worst_by_failure_count': [int(i) for i in worst_count],
          'selected_channels': rows, 'production_activation_allowed': False}


def bias_rounding_reference(oracle, bias):
  """Full-tensor counterfactual: ideal sum rounded to half before adding bias.

  The oracle already contains the bias. This is a mathematical sensitivity
  reference, not an actual split TensorRT kernel or a replacement CPU baseline.
  """
  import numpy as np

  if (oracle.ndim != 4 or oracle.shape[0] != 1 or not 0 < oracle.size <= 1_000_000
      or oracle.dtype != np.float64 or bias.dtype != np.float16
      or bias.shape != (oracle.shape[1],)
      or not np.isfinite(oracle).all() or not np.isfinite(bias).all()):
    raise ValueError('Invalid bounded Conv bias rounding reference')
  b = bias.astype(np.float64).reshape(1, -1, 1, 1)
  summed = oracle - b
  with np.errstate(over='ignore', invalid='ignore'):
    rounded_sum = summed.astype(np.float16)
    split = (rounded_sum.astype(np.float64) + b).astype(np.float16)
  if not np.isfinite(rounded_sum).all() or not np.isfinite(split).all():
    return None
  return split


def conv_accumulation_attribution(x, weight, bias, observed, oracle, *, sample_limit=128, observed_label='cpu_fp16'):
  """Compare bounded FP16/FP32 Conv accumulation hypotheses on observed samples.

  This is arithmetic emulation, not TensorRT/ORT kernel disassembly. It never
  changes the source graph, weights, production engine or activation policy.
  """
  import math
  import numpy as np

  x, weight, bias = (np.asarray(v) for v in (x, weight, bias))
  observed, oracle = np.asarray(observed), np.asarray(oracle)
  if observed_label not in ('cpu_fp16', 'gpu_fp16'):
    raise ValueError('Invalid Conv attribution observed label')
  if (x.ndim != 4 or weight.ndim != 4 or x.shape[0] != 1
      or min(*x.shape, *weight.shape) <= 0
      or x.shape[1] != weight.shape[1] or bias.shape != (weight.shape[0],)):
    raise ValueError('Invalid isolated Conv attribution operands')
  n, _, height, width = x.shape
  out_channels, _, kh, kw = weight.shape
  expected = (n, out_channels, height // kh, width // kw) if kh and kw else ()
  if (not kh or not kw or height % kh or width % kw
      or observed.shape != expected or oracle.shape != expected
      or observed.dtype != np.float16):
    raise ValueError('Invalid isolated Conv attribution output geometry or dtype')
  if (type(sample_limit) is not int or not 2 <= sample_limit <= 256
      or x.size > 1_000_000 or weight.size > 1_000_000 or observed.size > 1_000_000):
    raise ValueError('Conv attribution exceeds bounded sample profile')
  if not all(np.isfinite(v).all() for v in (x, weight, bias, observed, oracle)):
    raise ValueError('Nonfinite Conv attribution operand')

  x16, weight16, bias16 = x.astype(np.float16), weight.astype(np.float16), bias.astype(np.float16)
  if not all(np.isfinite(v).all() for v in (x16, weight16, bias16)):
    raise ValueError('FP16 Conv attribution operand overflow')

  flat_error = np.abs(observed.astype(np.float64).ravel() - oracle.astype(np.float64).ravel())
  cohort_size = min(sample_limit // 2, observed.size)
  uniform = np.linspace(0, observed.size - 1, cohort_size, dtype=np.int64)
  # One worst coordinate per channel first, then fill with worst remaining
  # coordinates. Avoid allowing a constant feature map to consume the cohort.
  by_channel = flat_error.reshape(out_channels, -1)
  spatial = by_channel.shape[1]
  worst_pixels = by_channel.argmax(axis=1)
  worst_channels = np.argsort(-by_channel.max(axis=1), kind='stable')
  diverse = (worst_channels * spatial + worst_pixels[worst_channels])[:cohort_size]
  chosen = list(dict.fromkeys(int(i) for i in diverse))
  if len(chosen) < cohort_size:
    chosen_set = set(chosen)
    for i in np.argsort(-flat_error, kind='stable'):
      if int(i) not in chosen_set:
        chosen.append(int(i))
        if len(chosen) == cohort_size:
          break
  indices = np.unique(np.concatenate((uniform, np.asarray(chosen, dtype=np.int64))))

  names = (
    'fp32_fma', 'fp32_accum_fp16_product',
    *FP16_ACCUMULATION_CANDIDATES,
  )
  values = {name: [] for name in names}
  exact_values = []
  for flat in indices:
    batch, out_channel, out_y, out_x = np.unravel_index(int(flat), observed.shape)
    patch = x16[batch, :, out_y * kh:(out_y + 1) * kh, out_x * kw:(out_x + 1) * kw].reshape(-1)
    kernel = weight16[out_channel].reshape(-1)
    if patch.size != kernel.size:
      raise ValueError('Invalid Conv patch geometry')
    exact_values.append(math.fsum(float(a) * float(b) for a, b in zip(patch, kernel, strict=True))
                        + float(bias16[out_channel]))

    acc32_fma = np.float32(0.0)
    acc32_half_product = np.float32(0.0)
    acc16_fma = np.float16(0.0)
    acc16_separate = np.float16(0.0)
    acc16_bias_first = bias16[out_channel]
    acc16_reverse = np.float16(0.0)
    with np.errstate(over='ignore', invalid='ignore'):
      for a, b in zip(patch, kernel, strict=True):
        product64 = float(a) * float(b)
        product32 = np.float32(product64)
        product16 = np.float16(product32)
        # FMA-like: exact FP16 product plus accumulator, rounded once per step.
        acc32_fma = np.float32(float(acc32_fma) + product64)
        acc16_fma = np.float16(float(acc16_fma) + product64)
        # The FP16 product is exactly representable in FP32; only the
        # explicitly rounded-half-product hypothesis differs from FP32 FMA.
        acc32_half_product = np.float32(float(acc32_half_product) + float(product16))
        acc16_separate = np.float16(float(acc16_separate) + float(product16))
        acc16_bias_first = np.float16(float(acc16_bias_first) + product64)
      for a, b in zip(patch[::-1], kernel[::-1], strict=True):
        acc16_reverse = np.float16(float(acc16_reverse) + float(a) * float(b))
      channel_bias = float(bias16[out_channel])
      sum_half_then_bias = np.float16(float(np.float16(acc32_fma)) + channel_bias)
      acc32_fma = np.float32(float(acc32_fma) + channel_bias)
      acc32_half_product = np.float32(float(acc32_half_product) + channel_bias)
      acc16_fma = np.float16(float(acc16_fma) + channel_bias)
      acc16_separate = np.float16(float(acc16_separate) + channel_bias)
      row = {
        'fp32_fma': acc32_fma,
        'fp32_accum_fp16_product': acc32_half_product,
        'fp32_fma_to_fp16': np.float16(acc32_fma),
        'fp32_accum_fp16_product_to_fp16': np.float16(acc32_half_product),
        'fp16_fma': acc16_fma,
        'fp16_separate': acc16_separate,
        'fp16_bias_first': acc16_bias_first,
        'fp16_reverse_order': np.float16(float(acc16_reverse) + channel_bias),
        'fp32_sum_half_then_bias': sum_half_then_bias,
      }
    for name, value in row.items():
      values[name].append(value)

  half_outputs = set(FP16_ACCUMULATION_CANDIDATES)
  candidate_outputs = {
    name: np.asarray(row, dtype=np.float16 if name in half_outputs else np.float32)
    for name, row in values.items()
  }
  observed_samples = observed.reshape(-1)[indices]
  exact_samples = np.asarray(exact_values, dtype=np.float64)
  oracle_samples = oracle.reshape(-1)[indices].astype(np.float64)
  candidate_metrics = {}
  finite_candidates = []
  finite_half_candidates = []
  for name, candidate in candidate_outputs.items():
    if not np.isfinite(candidate).all():
      candidate_metrics[name] = {
        'state': 'nonfinite_candidate',
        'nonfinite_count': int((~np.isfinite(candidate)).sum()),
      }
      continue
    finite_candidates.append(name)
    if name in half_outputs:
      finite_half_candidates.append(name)
    candidate_metrics[name] = {
      'state': 'measured',
      'vs_fp64_fsum': compare_array(exact_samples, candidate.astype(np.float64), name),
    }
    candidate_metrics[name]['vs_' + observed_label] = compare_array(
      observed_samples, candidate.astype(observed_samples.dtype), name)
  if not finite_half_candidates:
    raise ValueError('No finite FP16-output Conv accumulation candidates')
  closest = min(finite_half_candidates, key=lambda name: (
    candidate_metrics[name]['vs_' + observed_label]['outside_tolerance'],
    candidate_metrics[name]['vs_' + observed_label]['max_abs_error'],
    candidate_metrics[name]['vs_' + observed_label]['rmse'],
  ))
  report = {
    'scope': 'sampled_first_conv_arithmetic_emulation',
    'sample_count': int(indices.size),
    'uniform_cohort_count': int(uniform.size),
    'largest_observed_vs_fp64_error_cohort_count': len(chosen),
    'observed_role': observed_label,
    'sample_selection_basis': observed_label + '_vs_fp64_oracle',
    'error_cohort_policy': 'worst_coordinate_per_channel_then_global_error',
    'error_cohort_distinct_channels': len({i // spatial for i in chosen}),
    'sample_distinct_channels': int(np.unique(indices // spatial).size),
    'sample_indices': indices.tolist(),
    'candidate_metrics': candidate_metrics,
    'candidate_overflow_names': [name for name in candidate_outputs if name not in finite_candidates],
    'fp64_fsum_vs_independent_oracle': compare_array(oracle_samples, exact_samples, 'fp64_fsum'),
    'kernel_precision_identified': False,
    'actual_kernel_precision_measured': False,
    'production_activation_allowed': False,
    'note': 'Candidate similarity is diagnostic only; it does not identify the implementation of an ORT or TensorRT kernel.',
  }
  if observed_label == 'cpu_fp16':
    report['largest_cpu_fp16_vs_fp64_error_cohort_count'] = len(chosen)
  report['closest_candidate_to_' + observed_label] = closest
  report['closest_candidate_passes_' + observed_label + '_tolerance'] = candidate_metrics[closest]['vs_' + observed_label]['passed']
  return {'report': report, 'indices': indices, 'candidate_outputs': candidate_outputs}


def gpu_error_cohort_attribution(x, weight, bias, cpu, gpu, oracle, *, sample_limit=128):
  """Select arithmetic samples from GPU errors, then compare the same candidates to CPU.

  The candidates are numerical emulations only; this does not identify a TensorRT
  kernel's accumulator or change the engine, graph, tolerance, or activation policy.
  """
  import numpy as np

  cpu, gpu, oracle = np.asarray(cpu), np.asarray(gpu), np.asarray(oracle)
  if (cpu.dtype != np.float16 or gpu.dtype != np.float16 or cpu.shape != gpu.shape
      or oracle.shape != gpu.shape or not np.isfinite(cpu).all()):
    raise ValueError('GPU error cohort requires matching finite FP16 CPU/GPU outputs and oracle geometry')
  attribution = conv_accumulation_attribution(
    x, weight, bias, gpu, oracle, sample_limit=sample_limit, observed_label='gpu_fp16')
  indices = attribution['indices']
  cpu_samples = cpu.reshape(-1)[indices]
  gpu_samples = gpu.reshape(-1)[indices]
  candidate_metrics = {}
  for name, candidate in attribution['candidate_outputs'].items():
    row = attribution['report']['candidate_metrics'][name]
    if row['state'] != 'measured':
      candidate_metrics[name] = row
      continue
    candidate_metrics[name] = {
      'state': 'measured',
      'vs_gpu_fp16': row['vs_gpu_fp16'],
      'vs_cpu_fp16': compare_array(cpu_samples, candidate.astype(np.float16), name + '_vs_cpu'),
      'vs_fp64_fsum': row['vs_fp64_fsum'],
    }
  finite_half_candidates = [name for name in FP16_ACCUMULATION_CANDIDATES
                            if candidate_metrics[name].get('state') == 'measured']
  if not finite_half_candidates:
    raise ValueError('No finite FP16-output candidates for GPU-selected error cohort')
  closest_gpu = attribution['report']['closest_candidate_to_gpu_fp16']
  closest_cpu = min(finite_half_candidates, key=lambda name: (
    candidate_metrics[name]['vs_cpu_fp16']['outside_tolerance'],
    candidate_metrics[name]['vs_cpu_fp16']['max_abs_error'],
    candidate_metrics[name]['vs_cpu_fp16']['rmse'],
  ))
  return {
    'scope': 'gpu_error_selected_first_conv_arithmetic_emulation',
    'selection_basis': attribution['report']['sample_selection_basis'],
    'sample_count': int(indices.size),
    'sample_indices': indices.tolist(),
    'sample_distinct_channels': attribution['report']['sample_distinct_channels'],
    'gpu_vs_cpu_fp16_same_cohort': compare_array(gpu_samples, cpu_samples, 'gpu_cpu_same_cohort'),
    'candidate_metrics': candidate_metrics,
    'candidate_overflow_names': attribution['report']['candidate_overflow_names'],
    'closest_candidate_to_gpu_fp16': closest_gpu,
    'closest_candidate_passes_gpu_fp16_tolerance': candidate_metrics[closest_gpu]['vs_gpu_fp16']['passed'],
    'closest_candidate_to_cpu_fp16_on_gpu_error_cohort': closest_cpu,
    'closest_candidate_passes_cpu_fp16_tolerance_on_gpu_error_cohort': candidate_metrics[closest_cpu]['vs_cpu_fp16']['passed'],
    'kernel_precision_identified': False,
    'actual_kernel_precision_measured': False,
    'production_activation_allowed': False,
    'note': 'GPU-selected samples improve error localization only; candidate similarity does not identify TensorRT kernel arithmetic.',
  }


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


def write_scratch_conv(stage, side, x_shape, output_shape, weight, bias, *, omit_bias=False):
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper
  kernel = list(weight.shape[2:])
  dtype, tensor_type = (np.float16, T.FLOAT16) if side == 'conv16' else (np.float32, T.FLOAT)
  output_type = T.FLOAT16 if side == 'convmixed' else tensor_type
  conv_inputs = ['conv_input', 'weight'] + ([] if omit_bias else ['bias'])
  nodes = [h.make_node('Conv', conv_inputs,
                       ['sum_fp32' if side == 'convmixed' else 'conv_output'],
                       name='isolated_first_conv', kernel_shape=kernel, strides=kernel)]
  if side == 'convmixed':
    nodes.append(h.make_node('Cast', ['sum_fp32'], ['conv_output'], to=T.FLOAT16))
  graph = h.make_graph(nodes, side, [h.make_tensor_value_info('conv_input', tensor_type, list(x_shape))],
     [h.make_tensor_value_info('conv_output', output_type, list(output_shape))],
     initializer=[numpy_helper.from_array(weight.astype(dtype), name='weight')] +
                 ([] if omit_bias else [numpy_helper.from_array(bias.astype(dtype), name='bias')]))
  small = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 17)])
  onnx.checker.check_model(small)
  path = stage / (side + '.onnx')
  if path.exists() or path.is_symlink():
    raise ValueError('Refusing overwrite of isolated Conv graph')
  onnx.save_model(small, path)
  return path


def measure_cpu_bias(stage, x, weight, bias, observed):
  """Actual CPU Conv bias ablation on the same bounded synthetic operand."""
  import hashlib
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session

  if (x.dtype not in (np.float16, np.float32) or observed.dtype not in (np.float16, np.float32)
      or weight.dtype != np.float16 or bias.dtype != np.float16
      or not all(np.isfinite(a).all() for a in (x, weight, bias, observed))
      or not np.array_equal(x, x.astype(np.float16).astype(x.dtype))):
    raise ValueError('CPU bias ablation requires exact FP16-representable operands')
  ideal = independent_conv(x, weight, bias)
  ideal_sum = independent_conv(x, weight, np.zeros_like(bias))
  if (ideal.shape != observed.shape or not np.isfinite(ideal).all()
      or np.max(np.abs(ideal)) > np.finfo(np.float16).max
      or np.max(np.abs(observed)) > np.finfo(np.float16).max):
    raise ValueError('CPU bias ablation output geometry or FP16 range changed')
  rows, outputs = {}, {}
  b = bias.astype(np.float64).reshape(1, -1, 1, 1)
  target = observed.astype(np.float16)
  rounded_ideal = ideal.astype(np.float16)
  for name, side, use_bias, omit in (
      ('native_fused', 'conv16', bias, False),
      ('native_omitted', 'conv16', np.zeros_like(bias), True),
      ('native_zero_bias', 'conv16', np.zeros_like(bias), False),
      ('wide_fused', 'conv32', bias, False),
      ('wide_omitted', 'conv32', np.zeros_like(bias), True)):
    scratch = stage / ('cpu-bias-' + name)
    scratch.mkdir()
    path = write_scratch_conv(scratch, side, x.shape, observed.shape, weight, use_bias, omit_bias=omit)
    dtype = np.float16 if side == 'conv16' else np.float32
    session = cpu_session(path)
    out = session.run(['conv_output'], {'conv_input': x.astype(dtype)})[0]
    del session
    if out.shape != observed.shape or out.dtype != dtype or not np.isfinite(out).all():
      raise ValueError('CPU bias ablation produced invalid output: ' + name)
    outputs[name] = out
    ref = ideal if name.endswith('fused') else ideal_sum
    rows[name] = {'vs_fp64': compare_array(ref, out.astype(np.float64), name),
                  'output_sha256': hashlib.sha256(out.tobytes()).hexdigest(),
                  'output_dtype': str(out.dtype)}
  native, wide = outputs['native_fused'], outputs['wide_fused']
  anchor = compare_array(observed, native if observed.dtype == np.float16 else wide, 'trace_anchor')
  candidates = {}
  with np.errstate(over='ignore', invalid='ignore'):
    variants = {
      'native_fused': native,
      'wide_fused_rounded': wide.astype(np.float16),
      'native_omitted_then_bias': (outputs['native_omitted'].astype(np.float64) + b).astype(np.float16),
      'native_zero_then_bias': (outputs['native_zero_bias'].astype(np.float64) + b).astype(np.float16),
      'wide_omitted_then_bias': (outputs['wide_omitted'].astype(np.float64) + b).astype(np.float16),
      'wide_omitted_rounded_then_bias': (outputs['wide_omitted'].astype(np.float16).astype(np.float64) + b).astype(np.float16),
    }
  for name, result in variants.items():
    if not np.isfinite(result).all():
      candidates[name] = {'state': 'nonfinite_candidate'}
      continue
    candidates[name] = {'state': 'measured', 'vs_observed_cpu_half': compare_array(target, result, name),
                        'vs_rounded_fp64': compare_array(rounded_ideal, result, name)}
  return {'scope': 'actual_ort_cpu_first_conv_bias_ablation_one_synthetic_frame',
          'input_sha256': hashlib.sha256(x.astype(np.float16).tobytes()).hexdigest(),
          'weight_sha256': hashlib.sha256(weight.tobytes()).hexdigest(),
          'bias_sha256': hashlib.sha256(bias.tobytes()).hexdigest(),
          'trace_output_sha256': hashlib.sha256(observed.tobytes()).hexdigest(),
          'trace_anchor': anchor, 'trace_anchor_exact': anchor['max_abs_error'] == 0,
          'native_omitted_vs_zero_bias': compare_array(outputs['native_omitted'], outputs['native_zero_bias'], 'omitted_vs_zero'),
          'runs': rows, 'candidates': candidates,
          'actual_kernel_precision_measured': False, 'production_activation_allowed': False}


def prepare_cpu_bias(stage):
  import onnx
  model = onnx.load(stage / 'left.onnx', load_external_data=False)
  _, x, observed, weight, bias = stem_operands(model, stage, load_arrays(stage / 'trace-original.npz'))
  return measure_cpu_bias(stage, x, weight, bias, observed)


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
  archive = {'original_graph_cpu0': original_output, 'conv_weight_fp16': weight, 'conv_bias_fp16': bias}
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
  for index, a in enumerate(cases):
    attribution = conv_accumulation_attribution(
      a.astype(np.float16), weight, bias, archive[f'conv16_cpu{index}'], oracle[index], sample_limit=128)
    report['cases'][index]['fp16_accumulation_attribution'] = attribution['report']
    report['cases'][index]['fp16_cpu_channel_error_vs_fp64'] = channel_error_profile(
      oracle[index], archive[f'conv16_cpu{index}'])
    report['cases'][index]['fp16_cpu_channel_error_vs_rounded_fp64'] = channel_error_profile(
      oracle[index].astype(np.float16), archive[f'conv16_cpu{index}'])
    report['cases'][index]['channel_constant_summary'] = {
      channel: {'bias': float(bias[int(channel)]),
                'weight_l1': float(np.abs(weight[int(channel)].astype(np.float64)).sum()),
                'weight_max_abs': float(np.abs(weight[int(channel)].astype(np.float64)).max())}
      for channel in report['cases'][index]['fp16_cpu_channel_error_vs_fp64']['selected_channels']
    }
    split = bias_rounding_reference(oracle[index], bias)
    bias_report = {'scope': 'full_tensor_ideal_sum_rounded_before_bias',
                   'state': 'nonfinite_counterfactual' if split is None else 'measured',
                   'actual_kernel_precision_measured': False, 'production_activation_allowed': False}
    if split is not None:
      archive[f'conv16_bias_rounding_reference{index}'] = split
      rounded = oracle[index].astype(np.float16)
      bias_report.update(cpu_vs_split=compare_array(archive[f'conv16_cpu{index}'], split, 'bias_split'),
                         split_vs_final_rounding=compare_array(rounded, split, 'bias_split'))
    report['cases'][index]['bias_rounding_reference'] = bias_report
    archive[f'conv16_attribution_indices{index}'] = attribution['indices']
    for name in FP16_ACCUMULATION_CANDIDATES:
      candidate = attribution['candidate_outputs'][name]
      finite = np.isfinite(candidate)
      archive[f'conv16_attribution_finite_{name}_{index}'] = np.asarray([bool(finite.all())], dtype=np.bool_)
      archive[f'conv16_attribution_nonfinite_count_{name}_{index}'] = np.asarray([int((~finite).sum())], dtype=np.int32)
      if finite.all():
        archive[f'conv16_attribution_{name}_{index}'] = candidate
  report['fp16_accumulation_attribution_scope'] = {
    'candidate_modes': list(attribution['candidate_outputs']),
    'actual_kernel_precision_measured': False,
    'production_activation_allowed': False,
  }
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
  graph_path = stage / (side + '.onnx')
  detailed = receipt.get('profiling_verbosity') == 'DETAILED'
  if detailed and (side not in SIDES or receipt.get('parsed_onnx_sha256') != digest(graph_path)):
    raise ValueError('Isolated Conv inspector graph identity changed')
  engine = TrtEngine(str(plan))
  cases = []
  inspector = None
  try:
    session = GpuSession(engine, graph_path)
    if detailed:
      from openpilot.tools.jetson.nexo_n16_engine_inspector import inspect_engine
      inspector = inspect_engine(engine, graph_path, isolated_conv=True)
      inspector.update(plan_sha256=receipt['sha256'], parsed_onnx_sha256=receipt['parsed_onnx_sha256'],
                       scope='exact_scratch_conv_plan', profiling_verbosity='DETAILED')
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
      if side == 'conv16':
        metrics['fp16_gpu_channel_error_vs_fp64'] = channel_error_profile(ref, gpu)
        metrics['fp16_gpu_channel_error_vs_cpu'] = channel_error_profile(cpu, gpu)
        metrics['fp16_gpu_channel_error_vs_rounded_fp64'] = channel_error_profile(ref.astype(np.float16), gpu)
        split = arrays.get(f'conv16_bias_rounding_reference{index}')
        bias_report = {'scope': 'full_tensor_ideal_sum_rounded_before_bias',
                       'state': 'nonfinite_counterfactual' if split is None else 'measured',
                       'actual_kernel_precision_measured': False, 'production_activation_allowed': False}
        if split is not None:
          bias_report.update(gpu_vs_split=compare_array(split, gpu, 'bias_split'),
                             gpu_vs_final_rounding=compare_array(ref.astype(np.float16), gpu, 'bias_final'))
        metrics['bias_rounding_reference'] = bias_report
        indices_key = f'conv16_attribution_indices{index}'
        if indices_key not in arrays or gpu.dtype != np.float16:
          raise ValueError('Missing sampled FP16 attribution or unexpected GPU output dtype')
        indices = np.asarray(arrays[indices_key])
        if (indices.ndim != 1 or not 0 < indices.size <= 256 or indices.dtype.kind not in 'iu'
            or int(indices.min()) < 0 or int(indices.max()) >= gpu.size):
          raise ValueError('Invalid sampled FP16 attribution indices')
        gpu_samples = gpu.reshape(-1)[indices]
        candidate_metrics = {}
        for name in FP16_ACCUMULATION_CANDIDATES:
          key = f'conv16_attribution_{name}_{index}'
          finite_key = f'conv16_attribution_finite_{name}_{index}'
          count_key = f'conv16_attribution_nonfinite_count_{name}_{index}'
          if finite_key not in arrays or count_key not in arrays:
            raise ValueError('Missing FP16 arithmetic candidate status: ' + name)
          finite = np.asarray(arrays[finite_key])
          nonfinite_count = np.asarray(arrays[count_key])
          if (finite.shape != (1,) or finite.dtype != np.bool_
              or nonfinite_count.shape != (1,) or nonfinite_count.dtype != np.int32
              or int(nonfinite_count[0]) < 0 or int(nonfinite_count[0]) > indices.size):
            raise ValueError('Invalid FP16 arithmetic candidate status: ' + name)
          if not bool(finite[0]):
            if key in arrays or int(nonfinite_count[0]) == 0:
              raise ValueError('Inconsistent nonfinite FP16 arithmetic candidate: ' + name)
            candidate_metrics[name] = {
              'state': 'nonfinite_candidate',
              'nonfinite_count': int(nonfinite_count[0]),
            }
            continue
          if key not in arrays:
            raise ValueError('Missing finite FP16 arithmetic candidate: ' + name)
          candidate = np.asarray(arrays[key])
          if candidate.dtype != np.float16 or candidate.shape != indices.shape or not np.isfinite(candidate).all():
            raise ValueError('FP16 arithmetic candidate contract changed: ' + name)
          if int(nonfinite_count[0]) != 0:
            raise ValueError('Finite FP16 arithmetic candidate has nonfinite count: ' + name)
          candidate_metrics[name] = {
            'state': 'measured',
            **compare_array(candidate, gpu_samples, name),
          }
        finite_candidates = [name for name, row in candidate_metrics.items() if row.get('state') == 'measured']
        if not finite_candidates:
          raise ValueError('No finite FP16 arithmetic candidates for GPU comparison')
        closest = min(finite_candidates, key=lambda name: (
          candidate_metrics[name]['outside_tolerance'],
          candidate_metrics[name]['max_abs_error'],
          candidate_metrics[name]['rmse'],
        ))
        metrics['fp16_accumulation_attribution'] = {
          'sample_count': int(indices.size),
          'sample_selection_basis': 'cpu_fp16_vs_fp64_oracle',
          'sample_indices': indices.tolist(),
          'gpu_vs_candidates': candidate_metrics,
          'candidate_overflow_names': [name for name in candidate_metrics if name not in finite_candidates],
          'closest_candidate_to_gpu_fp16': closest,
          'closest_candidate_passes_gpu_tolerance': candidate_metrics[closest]['passed'],
          'kernel_precision_identified': False,
          'actual_kernel_precision_measured': False,
          'production_activation_allowed': False,
        }
        if 'conv_weight_fp16' not in arrays or 'conv_bias_fp16' not in arrays:
          raise ValueError('Missing pinned FP16 Conv operands for GPU error cohort')
        metrics['fp16_gpu_error_cohort_attribution'] = gpu_error_cohort_attribution(
          x, arrays['conv_weight_fp16'], arrays['conv_bias_fp16'], cpu, gpu, ref, sample_limit=128)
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
  if inspector is not None:
    result['engine_inspector'] = inspector
  if save_control:
    save_arrays(control_path, control)
    result['control_sha256'] = digest(control_path)
  return result
