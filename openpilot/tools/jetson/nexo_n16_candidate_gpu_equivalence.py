"""Offline comparison contract for the pinned N16 operator inventory.

Only the explicitly supervised disconnected warm worker may load a disposable plan.
A comparison alone is not GPU execution provenance or vehicle authorization.
"""
from openpilot.tools.jetson.nexo_n16_candidate_numeric import (
  ATOL, CASES, absolute_error, rounded_reference, precision_reference, case_inputs,
)
from openpilot.tools.jetson.model_accuracy import input_digest

CANDIDATE_SHA = 'd0f950ce67d40c5352df9d634d8dcd29169cb46f9b4ef788073e5354282f74f4'
INVENTORY_SHA = '594362a09431de59413f069fabb621f96ef31975fe5e36ef2c67e89437efc871'
INPUT_SHAPE = (1, 8, 16, 1024)
OUTPUT_SHAPE = (1, 8, 16, 4096)


def reviewed_io(row):
  """Read the static contract from the SHA-pinned inventory verified by prepare()."""
  from openpilot.tools.jetson.nexo_n16_candidate_transfer import REVIEWED_INDICES
  from openpilot.tools.jetson.nexo_n16_candidate_cache import valid_sha
  from openpilot.tools.jetson.carrot_light2_seed_candidates import OPS, tensor_bytes
  if row is None:
    return INPUT_SHAPE, OUTPUT_SHAPE, 'float16', CANDIDATE_SHA, 114
  index = row['index']
  if (type(index) is not int or index not in REVIEWED_INDICES or index == 114 or row['op'] not in OPS
      or not valid_sha(row['sha256']) or row['sha256'] == CANDIDATE_SHA):
    raise ValueError('Unreviewed sibling candidate')
  kind, shape, fixed = row['inputs'][0]
  (out_kind, out_shape, out_fixed), = row['outputs']
  if fixed is not False or out_fixed is not False or kind != out_kind or kind not in (1, 10):
    raise ValueError('Unsupported candidate IO')
  for dims in (shape, out_shape):
    tensor_bytes(kind, dims)
  return tuple(shape), tuple(out_shape), {1: 'float32', 10: 'float16'}[kind], row['sha256'], index


def compare_case(cpu, gpu, high, cpu_feeds, gpu_feeds, *, sibling=None):
  """Use P0's rounded FP64 oracle and unchanged absolute tolerance."""
  import numpy as np
  input_shape, output_shape, kind, _, _ = reviewed_io(sibling)
  dtype = np.dtype(kind)
  for feeds in (cpu_feeds, gpu_feeds):
    if not isinstance(feeds, dict) or len(feeds) != 1:
      raise ValueError('Expected one candidate input')
    value = next(iter(feeds.values()))
    if (not isinstance(value, np.ndarray) or value.shape != input_shape
        or value.dtype != dtype or not np.isfinite(value).all()):
      raise ValueError('Invalid candidate input')
  digest = input_digest(cpu_feeds)
  if digest != input_digest(gpu_feeds):
    raise ValueError('Candidate inputs differ')
  oracle = rounded_reference(high, output_shape, dtype)
  errors = {
    'cpu_vs_oracle': absolute_error(oracle, cpu, output_shape, dtype),
    'gpu_vs_oracle': absolute_error(oracle, gpu, output_shape, dtype),
    'gpu_vs_cpu': absolute_error(cpu, gpu, output_shape, dtype),
  }
  return {'input_sha256': digest, 'max_abs_errors': errors,
          'passed': all(error <= ATOL for error in errors.values())}


def compare_suite(cases, *, inventory_sha256, candidate_sha256, sibling=None):
  """Reject partial suites; report every numerical failure, never average."""
  if inventory_sha256 != INVENTORY_SHA or candidate_sha256 != reviewed_io(sibling)[3]:
    raise ValueError('Unreviewed candidate identity')
  if not isinstance(cases, dict) or set(cases) != set(CASES):
    raise ValueError('All four P0 synthetic cases required')
  rows = {name: compare_case(**cases[name], sibling=sibling) for name in CASES}
  if len({row['input_sha256'] for row in rows.values()}) != len(CASES):
    raise ValueError('Repeated synthetic input')
  return {'scope': f'isolated_candidate_{reviewed_io(sibling)[4]}_output_comparison',
          'inventory_sha256': inventory_sha256, 'candidate_sha256': candidate_sha256,
          'absolute_tolerance': ATOL, 'relative_tolerance': 0.0,
          'cases': rows, 'case_count': len(rows),
          'failed_cases': [name for name, row in rows.items() if not row['passed']],
          'numerical_comparison_passed': all(row['passed'] for row in rows.values()),
          'gpu_execution_provenance_verified': False, 'gpu_parity_verified': False,
          'full_model_equivalence_verified': False, 'production_activation_allowed': False,
          'vehicle_control_enabled': False}


def require_reviewed(study, *, batch=False):
  if batch:
    if study.get('inventory_sha256') != INVENTORY_SHA:
      raise ValueError('Batch requires pinned inventory')
    reviewed_io(study['candidate'])
    return
  if (study.get('inventory_sha256') != INVENTORY_SHA
      or study.get('candidate', {}).get('index') != 114
      or study['candidate'].get('sha256') != CANDIDATE_SHA):
    raise ValueError('Only reviewed N16 candidate 114 is admitted for parity')


def execute_private(study, source, plan, checkpoint, *, derived=None, derived_sha=None, batch=False):
  """Only inside the existing monitored warm worker. Never publish/load a live plan."""
  import numpy as np
  import onnx
  from pathlib import Path
  from openpilot.tools.jetson.carrot_light2_seed_candidates import source_digest, port
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_cpu_ort
  from openpilot.tools.jetson.nexo_n16_upstream_audit import blob_id, read_bounded, BLOBS
  from jetlink.server.backends.trt import engine as vendor_engine

  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  from jetlink.server.backends.trt import cudart
  require_reviewed(study, batch=batch)
  sibling = study['candidate'] if batch else None
  if batch and derived is not None:
    raise ValueError('Only candidate 114 admits the reviewed derived graph')
  input_shape, output_shape, kind, digest, index = reviewed_io(sibling)
  dtype = np.dtype(kind)
  elem_type = 10 if kind == 'float16' else 1
  checkpoint()
  if source_digest(source) != digest:
    raise ValueError('Staged candidate bytes changed')
  if blob_id(read_bounded(Path(vendor_engine.__file__))) != BLOBS['server/backends/trt/engine.py']:
    raise ValueError('Unexpected loaded vendor engine')
  plan_sha = source_digest(plan)
  model = onnx.load(source, load_external_data=False)
  graph = model.graph
  if (model.functions or graph.sparse_initializer or len(graph.node) != 1
      or len(graph.input) != 1 or len(graph.output) != 1
      or len(graph.initializer) != (len(sibling['inputs']) - 1 if batch else 1) or len(model.opset_import) != 1
      or model.opset_import[0].domain or graph.node[0].domain
      or graph.node[0].op_type != (sibling['op'] if batch else 'MatMul') or getattr(graph.node[0], 'overload', '')
      or any(t.external_data or t.data_location != 0 for t in graph.initializer)
      or port(graph.input[0]) != (elem_type, list(input_shape))
      or port(graph.output[0]) != (elem_type, list(output_shape))):
    raise ValueError('Unexpected candidate operator or IO contract')
  onnx.checker.check_model(model, full_check=True)
  name, output = graph.input[0].name, graph.output[0].name
  ort = load_cpu_ort()
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  session = ort.InferenceSession(str(source), sess_options=options, providers=['CPUExecutionProvider'])
  if session.get_providers() != ['CPUExecutionProvider']:
    raise ValueError('CPUExecutionProvider required')
  reference = precision_reference(model)
  diagnostics = None
  if derived is not None:
    from onnx.reference import ReferenceEvaluator
    if source_digest(derived) != derived_sha or derived_sha == CANDIDATE_SHA:
      raise ValueError('Derived graph digest changed')
    derived_model = onnx.load(derived, load_external_data=False)
    if derived_model.SerializeToString() != strong.derive_model(model).SerializeToString():
      raise ValueError('Derived graph differs from reviewed explicit casts')
    derived_reference = ReferenceEvaluator(derived_model)
    diagnostics = {'derived_graph_sha256': derived_sha, 'native_accumulation_measured': False, 'cases': {}}
  cases = {}
  for case, data in case_inputs(input_shape, dtype, index):
    checkpoint()
    feeds = {name: data}
    sha = input_digest(feeds)
    cpu, = session.run([output], feeds)
    high, = reference.run(None, {name: data.astype(np.float64)})
    if input_digest(feeds) != sha:
      raise ValueError('CPU reference mutated input')
    cases[case] = {'cpu': cpu.copy(), 'high': high.copy(), 'cpu_feeds': {name: data.copy()}}
    if diagnostics is not None:
      transformed, = derived_reference.run(None, feeds)
      error = absolute_error(rounded_reference(high, output_shape, dtype), transformed, output_shape, dtype)
      if error > ATOL or input_digest(feeds) != sha:
        raise ValueError('Derived CPU graph is not equivalent to pinned oracle')
      diagnostics['cases'][case] = {'derived_cpu_vs_oracle': error}
  if diagnostics is not None:
    del derived_reference, derived_model
  del reference, session, model, graph
  checkpoint()
  if source_digest(plan) != plan_sha:
    raise ValueError('Disposable plan changed before loading')
  engine = vendor_engine.TrtEngine(str(plan))
  try:
    if (set(engine.inputs) != {name} or set(engine.outputs) != {output}
        or tuple(engine.inputs[name].shape) != input_shape
        or tuple(engine.outputs[output].shape) != output_shape
        or engine.inputs[name].dtype != dtype or engine.outputs[output].dtype != dtype):
      raise ValueError('TensorRT IO differs from pinned candidate')
    if diagnostics is not None:
      diagnostics['engine'] = strong.inspect_engine(engine, vendor_engine.trt)
      io = diagnostics['engine']['io']
    else:
      io = strong.inspect_bindings(engine, vendor_engine.trt, dtype=kind)
    synchronized_us = {}
    for case in CASES:
      checkpoint()
      feeds = cases[case]['cpu_feeds']
      target = engine.host_input(name)
      np.copyto(target, feeds[name], casting='no')
      cases[case]['gpu_feeds'] = {name: target.copy()}
      engine.outputs[output].host.fill(np.nan)
      values = engine.run()
      synchronized_us[case] = engine.last_gpu_us
      if set(values) != {output} or values[output] is not engine.outputs[output].host:
        raise ValueError('Unexpected TensorRT outputs')
      cases[case]['gpu'] = values[output].copy()
      # Read device input back after synchronized execution; host copy alone is insufficient.
      binding = engine.inputs[name]
      target.fill(np.nan)
      cudart.memcpy_d2h_async(binding.host_ptr, binding.device_ptr, binding.nbytes, engine.stream)
      cudart.stream_sync(engine.stream)
      if input_digest({name: target}) != input_digest(feeds):
        raise ValueError('Device input readback differs')
      if diagnostics is not None:
        diagnostics['cases'][case].update(strong.error_detail(cases[case]['cpu'], cases[case]['gpu'], cases[case]['high']),
                                         device_input_readback_verified=True)
      checkpoint()
  finally:
    engine.close()
  checkpoint()
  if source_digest(source) != digest or source_digest(plan) != plan_sha:
    raise ValueError('Private trial source or plan changed')
  result = compare_suite(cases, inventory_sha256=INVENTORY_SHA, candidate_sha256=digest, sibling=sibling)
  result.update(gpu_execution_provenance_verified=True, gpu_inference_verified=True,
                gpu_parity_verified=result['numerical_comparison_passed'],
                io=io, synchronized_run_us=synchronized_us, device_input_readback_verified=True,
                plan_sha256=plan_sha, cpu_backend='onnxruntime_cpu',
                oracle_backend='onnx_reference_fp64_rounded', ort_version=ort.__version__,
                gpu_backend='pinned_carrot_trt_synchronized', synthetic_only=True)
  if diagnostics is not None:
    if source_digest(derived) != derived_sha:
      raise ValueError('Derived graph changed during inference')
    result['strong_diagnostics'] = diagnostics
  return result


def validate_receipt(result, *, sibling=None):
  """Check all bounded worker metrics independently before final guard."""
  import math
  from openpilot.tools.jetson.nexo_n16_candidate_cache import valid_sha
  if (not isinstance(result, dict)
      or result.get('scope') != f'isolated_candidate_{reviewed_io(sibling)[4]}_output_comparison'
      or result.get('inventory_sha256') != INVENTORY_SHA
      or result.get('candidate_sha256') != reviewed_io(sibling)[3]
      or not valid_sha(result.get('plan_sha256'))
      or result.get('absolute_tolerance') != ATOL or result.get('relative_tolerance') != 0.0
      or result.get('case_count') != len(CASES)
      or any(result.get(k) is not True for k in ('gpu_execution_provenance_verified', 'gpu_inference_verified', 'synthetic_only'))
      or any(result.get(k) is not False for k in ('full_model_equivalence_verified', 'production_activation_allowed', 'vehicle_control_enabled'))):
    raise ValueError('Invalid private parity receipt')
  timings = result.get('synchronized_run_us')
  if (result.get('device_input_readback_verified') is not True or not isinstance(timings, dict)
      or set(timings) != set(CASES) or any(type(t) is not int or t < 0 for t in timings.values())):
    raise ValueError('Incomplete readback or timing evidence')
  rows = result.get('cases')
  if not isinstance(rows, dict) or set(rows) != set(CASES):
    raise ValueError('Incomplete parity receipt cases')
  failed, digests = [], set()
  for name in CASES:
    row = rows[name]
    if not isinstance(row, dict) or not valid_sha(row.get('input_sha256')):
      raise ValueError('Invalid parity input digest')
    digests.add(row['input_sha256'])
    errors = row.get('max_abs_errors')
    if (not isinstance(errors, dict) or set(errors) != {'cpu_vs_oracle', 'gpu_vs_oracle', 'gpu_vs_cpu'}
        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in errors.values())):
      raise ValueError('Invalid parity error metric')
    passed = all(v <= ATOL for v in errors.values())
    if row.get('passed') is not passed:
      raise ValueError('Inconsistent parity case result')
    if not passed:
      failed.append(name)
  if (len(digests) != len(CASES) or result.get('failed_cases') != failed
      or result.get('numerical_comparison_passed') is not (not failed)
      or result.get('gpu_parity_verified') is not (not failed)):
    raise ValueError('Inconsistent private parity result')
  return not failed
