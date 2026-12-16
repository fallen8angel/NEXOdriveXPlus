"""Offline comparison contract for reviewed N16 candidate 114.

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


def compare_case(cpu, gpu, high, cpu_feeds, gpu_feeds):
  """Use P0's rounded FP64 oracle and unchanged absolute tolerance."""
  import numpy as np
  dtype = np.dtype('float16')
  for feeds in (cpu_feeds, gpu_feeds):
    if not isinstance(feeds, dict) or len(feeds) != 1:
      raise ValueError('Expected one candidate input')
    value = next(iter(feeds.values()))
    if (not isinstance(value, np.ndarray) or value.shape != INPUT_SHAPE
        or value.dtype != dtype or not np.isfinite(value).all()):
      raise ValueError('Invalid candidate input')
  digest = input_digest(cpu_feeds)
  if digest != input_digest(gpu_feeds):
    raise ValueError('Candidate inputs differ')
  oracle = rounded_reference(high, OUTPUT_SHAPE, dtype)
  errors = {
    'cpu_vs_oracle': absolute_error(oracle, cpu, OUTPUT_SHAPE, dtype),
    'gpu_vs_oracle': absolute_error(oracle, gpu, OUTPUT_SHAPE, dtype),
    'gpu_vs_cpu': absolute_error(cpu, gpu, OUTPUT_SHAPE, dtype),
  }
  return {'input_sha256': digest, 'max_abs_errors': errors,
          'passed': all(error <= ATOL for error in errors.values())}


def compare_suite(cases, *, inventory_sha256, candidate_sha256):
  """Reject partial suites; report every numerical failure, never average."""
  if inventory_sha256 != INVENTORY_SHA or candidate_sha256 != CANDIDATE_SHA:
    raise ValueError('Unreviewed candidate identity')
  if not isinstance(cases, dict) or set(cases) != set(CASES):
    raise ValueError('All four P0 synthetic cases required')
  rows = {name: compare_case(**cases[name]) for name in CASES}
  if len({row['input_sha256'] for row in rows.values()}) != len(CASES):
    raise ValueError('Repeated synthetic input')
  return {'scope': 'isolated_candidate_114_output_comparison',
          'inventory_sha256': inventory_sha256, 'candidate_sha256': candidate_sha256,
          'absolute_tolerance': ATOL, 'relative_tolerance': 0.0,
          'cases': rows, 'case_count': len(rows),
          'failed_cases': [name for name, row in rows.items() if not row['passed']],
          'numerical_comparison_passed': all(row['passed'] for row in rows.values()),
          'gpu_execution_provenance_verified': False, 'gpu_parity_verified': False,
          'full_model_equivalence_verified': False, 'production_activation_allowed': False,
          'vehicle_control_enabled': False}


def require_reviewed(study):
  if (study.get('inventory_sha256') != INVENTORY_SHA
      or study.get('candidate', {}).get('index') != 114
      or study['candidate'].get('sha256') != CANDIDATE_SHA):
    raise ValueError('Only reviewed N16 candidate 114 is admitted for parity')


def execute_private(study, source, plan, checkpoint, *, derived=None, derived_sha=None):
  """Only inside the existing monitored warm worker. Never publish/load a live plan."""
  import numpy as np
  import onnx
  from pathlib import Path
  from openpilot.tools.jetson.carrot_light2_seed_candidates import source_digest, port
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_cpu_ort
  from openpilot.tools.jetson.nexo_n16_upstream_audit import blob_id, read_bounded, BLOBS
  from jetlink.server.backends.trt import engine as vendor_engine

  require_reviewed(study)
  checkpoint()
  if source_digest(source) != CANDIDATE_SHA:
    raise ValueError('Staged candidate bytes changed')
  if blob_id(read_bounded(Path(vendor_engine.__file__))) != BLOBS['server/backends/trt/engine.py']:
    raise ValueError('Unexpected loaded vendor engine')
  plan_sha = source_digest(plan)
  model = onnx.load(source, load_external_data=False)
  graph = model.graph
  if (model.functions or graph.sparse_initializer or len(graph.node) != 1
      or len(graph.input) != 1 or len(graph.output) != 1
      or len(graph.initializer) != 1 or len(model.opset_import) != 1
      or model.opset_import[0].domain or graph.node[0].domain
      or graph.node[0].op_type != 'MatMul' or getattr(graph.node[0], 'overload', '')
      or any(t.external_data or t.data_location != 0 for t in graph.initializer)
      or port(graph.input[0]) != (10, list(INPUT_SHAPE))
      or port(graph.output[0]) != (10, list(OUTPUT_SHAPE))):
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
    from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
    if source_digest(derived) != derived_sha or derived_sha == CANDIDATE_SHA:
      raise ValueError('Derived graph digest changed')
    derived_model = onnx.load(derived, load_external_data=False)
    if derived_model.SerializeToString() != strong.derive_model(model).SerializeToString():
      raise ValueError('Derived graph differs from reviewed explicit casts')
    derived_reference = ReferenceEvaluator(derived_model)
    diagnostics = {'derived_graph_sha256': derived_sha, 'native_accumulation_measured': False, 'cases': {}}
  dtype = np.dtype('float16')
  cases = {}
  for case, data in case_inputs(INPUT_SHAPE, dtype, 114):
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
      error = absolute_error(rounded_reference(high, OUTPUT_SHAPE, dtype), transformed, OUTPUT_SHAPE, dtype)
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
        or tuple(engine.inputs[name].shape) != INPUT_SHAPE
        or tuple(engine.outputs[output].shape) != OUTPUT_SHAPE
        or engine.inputs[name].dtype != dtype or engine.outputs[output].dtype != dtype):
      raise ValueError('TensorRT IO differs from pinned candidate')
    if diagnostics is not None:
      from jetlink.server.backends.trt import cudart
      diagnostics['engine'] = strong.inspect_engine(engine, vendor_engine.trt)
    for case in CASES:
      checkpoint()
      feeds = cases[case]['cpu_feeds']
      target = engine.host_input(name)
      np.copyto(target, feeds[name], casting='no')
      cases[case]['gpu_feeds'] = {name: target.copy()}
      values = engine.run()
      if set(values) != {output}:
        raise ValueError('Unexpected TensorRT outputs')
      cases[case]['gpu'] = values[output].copy()
      if diagnostics is not None:
        # Read device input back after synchronized execution; host copy alone is insufficient.
        binding = engine.inputs[name]
        cudart.memcpy_d2h_async(binding.host_ptr, binding.device_ptr, binding.nbytes, engine.stream)
        cudart.stream_sync(engine.stream)
        if input_digest({name: target}) != input_digest(feeds):
          raise ValueError('Device input readback differs')
        diagnostics['cases'][case].update(strong.error_detail(cases[case]['cpu'], cases[case]['gpu'], cases[case]['high']),
                                         device_input_readback_verified=True)
      checkpoint()
  finally:
    engine.close()
  checkpoint()
  if source_digest(source) != CANDIDATE_SHA or source_digest(plan) != plan_sha:
    raise ValueError('Private trial source or plan changed')
  result = compare_suite(cases, inventory_sha256=INVENTORY_SHA, candidate_sha256=CANDIDATE_SHA)
  result.update(gpu_execution_provenance_verified=True, gpu_inference_verified=True,
                gpu_parity_verified=result['numerical_comparison_passed'],
                plan_sha256=plan_sha, cpu_backend='onnxruntime_cpu',
                oracle_backend='onnx_reference_fp64_rounded', ort_version=ort.__version__,
                gpu_backend='pinned_carrot_trt_synchronized', synthetic_only=True)
  if diagnostics is not None:
    if source_digest(derived) != derived_sha:
      raise ValueError('Derived graph changed during inference')
    result['strong_diagnostics'] = diagnostics
  return result


def validate_receipt(result):
  """Check all bounded worker metrics independently before final guard."""
  import math
  from openpilot.tools.jetson.nexo_n16_candidate_cache import valid_sha
  if (not isinstance(result, dict)
      or result.get('scope') != 'isolated_candidate_114_output_comparison'
      or result.get('inventory_sha256') != INVENTORY_SHA
      or result.get('candidate_sha256') != CANDIDATE_SHA
      or not valid_sha(result.get('plan_sha256'))
      or result.get('absolute_tolerance') != ATOL or result.get('relative_tolerance') != 0.0
      or result.get('case_count') != len(CASES)
      or any(result.get(k) is not True for k in ('gpu_execution_provenance_verified', 'gpu_inference_verified', 'synthetic_only'))
      or any(result.get(k) is not False for k in ('full_model_equivalence_verified', 'production_activation_allowed', 'vehicle_control_enabled'))):
    raise ValueError('Invalid private parity receipt')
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
