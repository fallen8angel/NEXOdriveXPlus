"""Bounded original-ONNX CPU reference checks, independent of TensorRT builds.

Thresholds are an engineering screening policy, never vehicle-control approval.
No inputs, outputs, weights or running model are persisted or changed here.
"""
import hashlib
import time

POLICY = {'id': 'nexo-gelu-observation-v1', 'atol': .005, 'rtol': .005,
          'vehicle_acceptance_policy': False}
SLICES = {'outputs': (0, 2576), 'lead': (917, 1061), 'lead_prob': (1061, 1064),
          'hidden_state': (1064, 1576), 'plan': (1576, 2566)}
CASES = 8
_FP16_IMAGE_BLOCK = 16384
_IMAGE_LEVELS = 256
# int64 draws and the FP16 lookup table coexist with the output image.
FP16_IMAGE_SCRATCH_BYTES = 8 * _FP16_IMAGE_BLOCK + 2 * _IMAGE_LEVELS


class CPUReference:
  """Execute the unchanged graph with explicit CPU provider and no graph fusion."""
  def __init__(self, path, *, threads=2, bounded_memory=False, disable_prepacking=False):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if type(threads) is not int or threads not in (1, 2):
      raise ValueError('Unbounded reference thread count')
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if bounded_memory:
      # Same opt-in CPU allocator policy as the N16 partition comparison.
      options.enable_cpu_mem_arena = False
      options.enable_mem_pattern = False
    if disable_prepacking:
      # Workstation trial only. Prepacking a formerly dynamic Gemm weight
      # changes the CPU accumulation order on some ORT builds.
      options.add_session_config_entry('session.disable_prepacking', '1')
    self.session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    try:
      # Check the live session, as in the N16 CPU parity harness. Requesting
      # a provider alone does not establish the origin of the reference.
      if disable_prepacking and self.session.get_session_options().get_session_config_entry('session.disable_prepacking') != '1':
        raise ValueError('FE CPU prepacking still enabled')
      providers = self.session.get_providers()
      if providers != ['CPUExecutionProvider']:
        raise ValueError('FE reference requires an exclusive CPU provider')
      self.names = [v.name for v in self.session.get_outputs()]
      self.fp16_images = {v.name for v in self.session.get_inputs()
                          if v.name in ('img', 'big_img') and v.type == 'tensor(float16)'}
      self.evidence = {'backend': 'onnxruntime', 'version': ort.__version__, 'provider': providers[0],
                       'graph_optimization': 'disabled', 'original_gpu_reference': False,
                       'checked_uint8_to_fp16_images': sorted(self.fp16_images)}
    except BaseException:
      # Construction failed before the caller could enter closing().
      self.close()
      raise

  def run(self, feeds):
    import numpy as np
    # The existing TensorRT parser adapter has FP16 image bindings. Preserve
    # source UINT8 values exactly rather than changing the public model input.
    adapted = {k: v.astype(np.float16) if k in self.fp16_images and v.dtype == np.uint8 else v for k, v in feeds.items()}
    return dict(zip(self.names, self.session.run(self.names, adapted), strict=True))

  def close(self):
    self.session = None


def random_image(rng, shape, dtype, *, candidate=False):
  """Preserve the original int64 draw sequence. Direct uint8 draws differ."""
  import numpy as np
  values = np.empty(shape, dtype)
  flat = values.reshape(-1)
  # Only the fixed FE candidate uses this shortcut. Keep the independent
  # CPU oracle on integers(0, 256) and check the candidate digest before use.
  if (candidate and values.dtype == np.uint8 and values.shape == (1, 12, 128, 256) and np.little_endian
      and type(rng) is np.random.Generator and type(rng.bit_generator) is np.random.PCG64
      and not rng.bit_generator.state['has_uint32']):
    # NumPy draws one uint32 per int64 in this range, selecting its high
    # byte. Two draws share a PCG64 word. Let NumPy consume the final pair
    # so the cached uint32 and subsequent draws also match the oracle.
    for start in range(0, flat.size - 2, 65536):
      part = flat[start:min(start + 65536, flat.size - 2)]
      part[:] = rng.bit_generator.random_raw(part.size // 2).view(np.uint8)[3::4]
    flat[-2:] = rng.integers(0, _IMAGE_LEVELS, 2)
    return values
  # FE warmup uses the Jetlink queues.py lookup pattern. Keep the same
  # int64 draws, bounded to 128 KiB, and an independent table as in the
  # FE reference digest. The original UINT8 stimulus stays unchanged.
  table = np.arange(_IMAGE_LEVELS, dtype=np.float16) if values.dtype == np.float16 else None
  block = _FP16_IMAGE_BLOCK if table is not None else 65536
  for start in range(0, flat.size, block):
    part = flat[start:start+block]
    if table is None:
      part[:] = rng.integers(0, _IMAGE_LEVELS, part.size)
    else:
      np.take(table, rng.integers(0, _IMAGE_LEVELS, part.size), out=part, mode='clip')
  return values


def feeds_for_case(contract, index, *, bounded_memory=False, candidate=False):
  """Diverse but synthetic frames/contexts; never described as recorded driving."""
  import numpy as np
  if type(index) is not int or not 0 <= index < CASES:
    raise ValueError('Unknown bounded synthetic case')
  if not bounded_memory:
    import onnx
  rng = np.random.default_rng(20261118 + index)
  feeds = {}
  for item in sorted(contract['inputs'], key=lambda v: v['name']):
    name, shape = item['name'], tuple(item['shape'])
    image = name in ('img', 'big_img')
    if bounded_memory:
      # FE replays the checked original contract after the ONNX worker exits.
      if item['dtype'] != ('UINT8' if image else 'FLOAT16'):
        raise ValueError('Unexpected FE reference input dtype')
      dtype = np.uint8 if image else np.float16
    else:
      dtype = onnx.helper.tensor_dtype_to_np_dtype(getattr(onnx.TensorProto, item['dtype']))
    if image and bounded_memory:
      values = (np.full(shape, 0 if index == 0 else 255, dtype=dtype) if index < 2
                else random_image(rng, shape, dtype, candidate=candidate))
    elif image:
      values = np.full(shape, 0 if index == 0 else 255) if index < 2 else rng.integers(0, 256, shape)
    elif name == 'features_buffer':
      values = np.zeros(shape) if index == 0 else rng.uniform(-1, 1, shape)
    elif name == 'desire_pulse':
      values = np.zeros(shape)
      values[..., index % shape[-1]] = 1
    elif name == 'traffic_convention':
      values = np.zeros(shape)
      values[..., index % 2] = 1
    elif name == 'action_t':
      values = np.full(shape, 0 if index == 0 else (index / CASES))
    else:
      raise ValueError('Unexpected NEXO model input')
    feeds[name] = np.asarray(values, dtype=dtype)
    feeds[name].setflags(write=False)
  return feeds


def input_digest(feeds):
  """Bind names, dtype, shape and exact shared inputs without recording images."""
  digest = hashlib.sha256()
  for name, value in sorted(feeds.items()):
    digest.update(f'{name}:{value.dtype}:{value.shape}\0'.encode())
    digest.update(value.tobytes(order='C'))
  return digest.hexdigest()


def comparison(observed, reference):
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  from openpilot.tools.jetson.engine_experiments import compare_outputs
  for values in (observed, reference):
    validate_outputs(values, {'outputs': (1, 2576)}, {'outputs': np.float16})
  result = {}
  for label, (start, end) in SLICES.items():
    value, expected = observed['outputs'][:, start:end], reference['outputs'][:, start:end]
    delta = np.abs(value.astype(np.float64) - expected.astype(np.float64))
    limit = POLICY['atol'] + POLICY['rtol'] * np.abs(expected.astype(np.float64))
    base = compare_outputs({'outputs': value}, {'outputs': expected})['outputs']
    failures = int(np.count_nonzero(delta > limit))
    # Validate FP16 before reinterpreting the bits. Signed zeros compare
    # numerically equal but differ on the wire and in the recurrent state.
    different = int(np.count_nonzero(value.view(np.uint16) != expected.view(np.uint16)))
    result[label] = {**base, 'different_values': different, 'p95_abs_error': float(np.percentile(delta, 95)),
                     'max_tolerance_ratio': float(np.max(delta / limit)),
                     'outside_tolerance': failures, 'passed': failures == 0}
  return result


def validate_cases(original, candidate, gpu, contract, samples=20):
  """Three-way comparison on identical inputs; all cases must pass, no averaging away failures."""
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import benchmark_engine
  comparisons = ('candidate_cpu_vs_original_cpu', 'candidate_gpu_vs_original_cpu', 'candidate_gpu_vs_candidate_cpu')
  rows, worst = [], {key: {} for key in comparisons}
  for index in range(CASES):
    feeds = feeds_for_case(contract, index)
    feed_sha = input_digest(feeds)
    reference = {k: v.copy() for k, v in original.run(feeds).items()}
    expected = {k: v.copy() for k, v in candidate.run(feeds).items()}
    actual = {k: v.copy() for k, v in gpu(feeds).items()}
    if input_digest(feeds) != feed_sha:
      raise ValueError('A validation backend changed the shared comparison inputs')
    row = {'case': index, 'input_sha256': feed_sha}
    for name, values in zip(comparisons, ((expected, reference), (actual, reference), (actual, expected)), strict=True):
      row[name] = comparison(*values)
      for label, metrics in row[name].items():
        aggregate = worst[name].setdefault(label, {'passed': True, 'outside_tolerance': 0})
        aggregate['passed'] &= metrics['passed']
        for count in ('outside_tolerance', 'different_values', 'elements'):
          aggregate[count] = aggregate.get(count, 0) + metrics[count]
        for key in ('max_abs_error', 'rmse', 'p95_abs_error', 'max_tolerance_ratio'):
          aggregate[key] = max(aggregate.get(key, 0.), metrics[key])
    rows.append(row)
  # Reuse the existing synchronized benchmark, varying inputs every measured run.
  # References are excluded from timing. GPU callable must synchronize engine.run().
  current = {}
  def prepare(index):
    current.clear()
    current.update(feeds_for_case(contract, index % CASES))
  class Engine:
    def run(self):
      return gpu(current)
  timing = benchmark_engine(Engine(), prepare, {'outputs': (1, 2576)}, {'outputs': np.float16}, samples=samples)
  passed = all(metrics['passed'] for groups in worst.values() for metrics in groups.values())
  return {'numerical_validation_passed': passed, 'policy': dict(POLICY), 'case_count': CASES,
          'dataset_scope': 'synthetic_v1_not_recorded_driving', 'cases': rows, 'worst_by_slice': worst,
          'reference': dict(original.evidence), 'candidate_cpu_reference': dict(candidate.evidence),
          'timing': timing, 'synthetic_fps': 1000 / timing['synchronized_inference_ms']['mean']
              if timing['synchronized_inference_ms']['mean'] > 0 else None,
          'numerical_equivalence_verified': False, 'vehicle_approved': False,
          'validated_monotonic': time.monotonic()}
