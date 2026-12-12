"""Offroad trial internals. Build cut 360 in scratch and compare against raw CPU replay."""
from collections import deque
from contextlib import ExitStack
import hashlib
import os
import shutil
import sys
import time
from types import SimpleNamespace

from openpilot.tools.jetson.engine_experiments import memory_snapshot
from openpilot.tools.jetson.nexo_n16_conv_isolated import CPU_BIAS_PRESET, NORM_PRESET, NORM_SIDES, REPLAYS
from openpilot.tools.jetson.nexo_n16_matmul import PRESET as MATMUL_PRESET, SIDES as MATMUL_SIDES
from openpilot.tools.jetson.nexo_n16_residual import PRESET as RESIDUAL_PRESET, SIDES as RESIDUAL_SIDES
from openpilot.tools.jetson.nexo_n16_integrated_precision import PRESETS as INTEGRATED_PRESETS, TAIL_PRESET, INSPECT_PRESET
from openpilot.tools.jetson.nexo_n16_precision_origin import PRESET as ORIGIN_PRESET, PHASE as ORIGIN_PHASE, origin_worker
from openpilot.tools.jetson.nexo_n16_precision_rounding import PRESET as ROUNDING_PRESET, PHASE as ROUNDING_PHASE, rounding_worker
from openpilot.tools.jetson.nexo_n16_precision_accumulation import PRESET as ACCUMULATION_PRESET, PHASE as ACCUMULATION_PHASE, accumulation_worker
from openpilot.tools.jetson.nexo_n16_final_output_impact import PRESET as FINAL_OUTPUT_PRESET, PHASE as FINAL_OUTPUT_PHASE, impact_worker
from openpilot.tools.jetson.nexo_n16_fp32_reference import PRESET as FP32_PRESET, PHASE as FP32_PHASE, THREE_WAY_PRESET, THREE_WAY_PHASE, fp32_worker
from openpilot.tools.jetson.nexo_n16_cpu_precision import FRAMES, compare_sequence
from openpilot.tools.jetson.nexo_n16_cpu_workers import ReferenceReplay, _cpu_child, isolated_phase
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import POLICY, load_arrays
from openpilot.tools.jetson.nexo_n16_registry import load_registry
from openpilot.tools.jetson.nexo_n16_trt_trial import DISK_FLOOR, MODEL_SHA, TRIAL_TIMEOUT_S, digest, patch_stateful_images


def accepted_cpu_plan(report, spec):
  plan = report.get('boundary_transport') or {}
  edges = report.get('first_frame_boundary_max_abs_error') or {}
  errors = report.get('max_abs_error_by_output') or {}
  expected = set(spec['output_shapes']) | {'outputs:' + name for name in spec['output_slices']}
  if not (report.get('state') == 'cpu_parity_passed' and report.get('model_sha256') == MODEL_SHA
          and report.get('cut_node_index') == 360 and report.get('policy') == POLICY
          and report.get('frames_completed') == report.get('distinct_image_frames') == FRAMES
          and report.get('cpu_numerical_parity_verified') is True and report.get('stateful_140_frames_verified') is True
          and report.get('initializer_integrity_verified') is True and report.get('failed_output_count') == 0
          and plan.get('mode') == 'resolved_whole_cpu_graph' and plan.get('probe_public_outputs_exact') is True
          and len(edges) == 9 and set(edges) == {edge['tensor'] for edge in plan.get('boundary', [])}
          and set(errors) == expected and all(type(v) in (float, int) and 0 <= v <= POLICY['atol']
                                               for v in (*errors.values(), *edges.values()))):
    raise ValueError('A passing local cut-360 resolved CPU receipt for the pinned N16 and all 140 frames is required')
  return plan


def half_contract(path):
  import onnx
  model = onnx.load(path, load_external_data=False)
  def descriptors(items):
    return {v.name: SimpleNamespace(name=v.name, shape=[d.dim_value for d in v.type.tensor_type.shape.dim],
                                    type='tensor(' + onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type).lower() + ')')
            for v in items}
  return descriptors(model.graph.input), descriptors(model.graph.output)


def prepare_half(stage, side):
  import onnx
  path = stage / (side + '.onnx')
  if side == 'left':
    # TRT 10.3 cannot compute the UINT8 image queue. Retype only the exact
    # byte-valued queue in a scratch copy AFTER resolving the original CPU edges.
    model = onnx.load(path, load_external_data=False)
    patch_stateful_images(model)
    path = stage / 'left-trt.onnx'
    onnx.save_model(model, path)
  return path


# Upstream ajouatom/openpilot@2e8908ef8d1686d176b86c2770abd5b1b051a6a1
# third_party/jetlink/jetlink/server/backends/trt/build.py: network_flags,
# configure_precision and build_engine. TRT 10 uses weak typing + FP16, opt 3.
# NEXO retains its conservative workspace, tactic DRAM, TF32 and Offroad guards.
CARROT_BUILDER_SOURCE = '2e8908ef8d1686d176b86c2770abd5b1b051a6a1'
CARROT_BUILDER_BLOB = 'cd750be7aa5fa4639451d03346f1797950458270'


# Short offline diagnostics can request paced writes. The FP16-off plan was ~786 MiB
# on Orin. Limit this worker's dirty data without changing the system IO policy.
PLAN_WRITE_BLOCK = 8 << 20
PLAN_WRITE_BYTES_PER_S = 16 << 20


def write_offline_plan(path, data):
  data = data.cast('B')
  checksum = hashlib.sha256()
  started = time.monotonic()
  with path.open('xb', buffering=0) as stream:
    for offset in range(0, len(data), PLAN_WRITE_BLOCK):
      block = data[offset:offset + PLAN_WRITE_BLOCK]
      if shutil.disk_usage(path.parent).free < DISK_FLOOR + len(block):
        raise RuntimeError('N16 trial storage reserve below safe floor during plan write')
      block_started = time.monotonic()
      if stream.write(block) != len(block):
        raise OSError('Incomplete scratch plan write')
      os.fdatasync(stream.fileno())
      checksum.update(block)
      if offset + len(block) < len(data):
        time.sleep(max(0.0, len(block) / PLAN_WRITE_BYTES_PER_S - (time.monotonic() - block_started)))
  return {'sha256': checksum.hexdigest(), 'plan_write_elapsed_ms': round((time.monotonic() - started) * 1000),
          'plan_write_block_bytes': PLAN_WRITE_BLOCK, 'plan_write_target_bytes_per_s': PLAN_WRITE_BYTES_PER_S}


def build_half(stage, side, trt, mark, warnings, *, trace=False, carrot_profile=False, disable_fp16=False, pace_plan_write=False, integrated_precision=False, tail_only=False, inspect_layers=False):
  from openpilot.tools.jetson.nexo_n16_trt_memory import _BoundedBuilder, MIB
  if type(inspect_layers) is not bool or (inspect_layers and (not carrot_profile or side != 'left' or trace or disable_fp16)):
    raise ValueError('Inspector requires original Carrot left graph')
  if type(tail_only) is not bool or (tail_only and not integrated_precision):
    raise ValueError('Tail precision requires explicit integrated trial')
  if integrated_precision and (not carrot_profile or trace or disable_fp16 or side != 'left'):
    raise ValueError('Integrated precision requires original Carrot FP16 left graph')
  if disable_fp16 and (not carrot_profile or trace or side != 'left'):
    raise ValueError('FP16 tactic comparison requires the uninstrumented Carrot left graph')
  if carrot_profile and (side not in ('left', 'right') or (trace and side != 'left') or trt.__version__ != '10.3.0'):
    raise ValueError('Carrot builder profile requires original cut-360 halves on TensorRT 10.3')
  mark('prepare_' + side)
  if disable_fp16 or integrated_precision:
    path = stage / 'left-trt.onnx'  # Replay exactly the file parsed by the first builder.
  else:
    path = stage / 'left-trace-trt.onnx' if trace else prepare_half(stage, side)

  class Logger(trt.ILogger):
    def log(self, severity, message):
      if severity in (trt.Logger.INTERNAL_ERROR, trt.Logger.ERROR, trt.Logger.WARNING):
        warnings.append(str(message)[:400])

  logger = Logger()
  builder = _BoundedBuilder(trt.Builder(logger), trt, 512 * MIB)
  flags = 0 if carrot_profile else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
  network = builder.create_network(flags)
  parser = trt.OnnxParser(network, logger)
  mark('parse_' + side)
  if not parser.parse_from_file(str(path)):
    details = [str(parser.get_error(i))[:500] for i in range(min(parser.num_errors, 4))]
    raise RuntimeError('TensorRT parse: ' + ' | '.join(details))
  config = builder.create_builder_config()
  config.builder_optimization_level = 3 if carrot_profile else 0
  if carrot_profile:
    if disable_fp16:
      config.clear_flag(trt.BuilderFlag.FP16)
    else:
      config.set_flag(trt.BuilderFlag.FP16)
    if bool(config.get_flag(trt.BuilderFlag.FP16)) == disable_fp16 or config.builder_optimization_level != 3:
      raise RuntimeError('TensorRT rejected Carrot FP16 builder profile')
  config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * MIB)
  if config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) != 256 * MIB:
    raise RuntimeError('TensorRT rejected workspace bound')
  config.clear_flag(trt.BuilderFlag.TF32)
  # Scratch-only Conv plans now collect the same bounded inspector evidence
  # as the existing tail audit; no precision flag or resource limit changes.
  isolated_inspection = side in ('conv16', 'conv32') and not trace and not carrot_profile
  if inspect_layers or isolated_inspection:
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if config.profiling_verbosity != trt.ProfilingVerbosity.DETAILED:
      raise RuntimeError('TensorRT rejected detailed inspector metadata')
  constraints = None
  if integrated_precision:
    from openpilot.tools.jetson.nexo_n16_integrated_precision import apply_constraints
    mark('constrain_left_precision')
    constraints = apply_constraints(path, network, config, trt, tail_only=tail_only)
  mark('build_left_precision' if integrated_precision else 'build_left_no_fp16' if disable_fp16 else 'build_' + side)
  serialized = builder.build_serialized_network(network, config)
  if serialized is None:
    raise RuntimeError('TensorRT builder returned no plan: ' + ' | '.join(list(warnings)[-3:]))
  data = memoryview(serialized)
  if not data.nbytes or shutil.disk_usage(stage).free < DISK_FLOOR + data.nbytes:
    raise RuntimeError('Insufficient scratch plan or disk reserve')
  plan = stage / ('left-trace.plan' if trace else side + '.plan')
  if pace_plan_write:
    mark('write_left_no_fp16_plan' if disable_fp16 else ('write_left_trace_plan' if trace else 'write_' + side + '_plan'))
    identity = write_offline_plan(plan, data)
  else:
    with plan.open('xb') as stream:
      stream.write(data)
    identity = {'sha256': digest(plan)}
  mark('built_' + side)
  receipt = {'bytes': data.nbytes, **identity, 'strongly_typed': not carrot_profile, 'tf32': False,
             'workspace_mib': 256, 'tactic_dram_mib': 512, 'aux_streams': 0}
  if carrot_profile:
    receipt.update(builder_profile='carrot_trt10_bounded', upstream_commit=CARROT_BUILDER_SOURCE,
                   upstream_builder_blob=CARROT_BUILDER_BLOB, fp16_builder_flag=not disable_fp16, optimization_level=3,
                   parsed_onnx_sha256=digest(path))
  if inspect_layers or isolated_inspection:
    receipt['profiling_verbosity'] = 'DETAILED'
  if isolated_inspection:
    receipt['parsed_onnx_sha256'] = digest(path)
    receipt['timing_scope'] = 'scratch_detailed_metadata_not_production_benchmark'
  if constraints is not None:
    receipt['integrated_precision'] = constraints
  return receipt


class GpuSession:
  """Static ORT-shaped IO contract for the existing strict recurrent comparator."""
  def __init__(self, engine, model):
    from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
    self.engine = engine
    self.inputs, self.outputs = half_contract(model)
    for expected, actual in ((self.inputs, engine.inputs), (self.outputs, engine.outputs)):
      if (expected.keys() != actual.keys() or any(tuple(x.shape) != actual[name].shape or
          ort_dtype(x.type) != actual[name].dtype for name, x in expected.items())):
        raise ValueError('GPU engine IO differs from staged ONNX: ' + model.name)
    self.times = []

  def get_inputs(self):
    return list(self.inputs.values())

  def get_outputs(self):
    return list(self.outputs.values())

  def run(self, names, feeds):
    import numpy as np
    start = time.perf_counter()
    if feeds.keys() != self.inputs.keys():
      raise ValueError('Incomplete or unexpected GPU input binding')
    for name, array in feeds.items():
      target = self.engine.host_input(name)
      if target.shape != array.shape:
        raise ValueError('GPU input shape differs from pinned buffer: ' + name)
      np.copyto(target, array, casting='no')
    staged = time.perf_counter()
    values = self.engine.run()  # Vendor synchronizes the stream before returning pinned views.
    synchronized = time.perf_counter()
    self.times.append((synchronized - start) * 1000)
    # Recurrent state must outlive the next write to the engine's pinned buffers.
    copied = [values[name].copy() for name in (names or self.outputs)]
    self.last_call_ms = {'stage_inputs': (staged - start) * 1000, 'engine_and_sync': (synchronized - staged) * 1000,
                         'copy_outputs': (time.perf_counter() - synchronized) * 1000}
    return copied


def replay_gpu(stage, spec, mark):
  import numpy as np
  from jetlink.server.backends.trt.engine import TrtEngine
  with ExitStack() as stack:
    sessions = []
    for side in ('left', 'right'):
      plan = stage / (side + '.plan')
      built = read_report(stage / ('build_' + side + '-result.json'))
      if plan.stat().st_size != built['bytes'] or digest(plan) != built['sha256']:
        raise ValueError('Staged engine identity mismatch: ' + side)
      mark('load_' + side)
      engine = TrtEngine(str(plan))
      stack.callback(engine.close)
      sessions.append(GpuSession(engine, stage / ('left-trt.onnx' if side == 'left' else 'right.onnx')))
    # Inspect actual binding ownership with the original Carrot host-feedback
    # helper. This never configures feedback or changes the strict replay.
    from openpilot.tools.jetson.nexo_n16_feedback_contract import binding_contract
    feedback = binding_contract(spec, dict(zip(('left', 'right'), (s.engine for s in sessions), strict=True)))
    reference = ReferenceReplay(stage / 'reference.xz', spec)
    stack.callback(reference.close)
    boundary = load_arrays(stage / 'first-boundary.npz')
    proof = read_report(stage / 'probe-result.json')['plan']
    if set(boundary) != {e['tensor'] for e in proof['boundary']}:
      raise ValueError('Missing GPU boundary comparison')
    result = compare_sequence(reference, *sessions, spec, on_frame=lambda i: mark('gpu_frame_' + str(i)),
                              first_boundary=boundary)
    reference.finish()
    left, right = (s.times for s in sessions)
    durations = np.asarray(left) + np.asarray(right)
    if len(durations) != FRAMES or not np.isfinite(durations).all() or min(durations) <= 0:
      raise RuntimeError('Incomplete synchronized GPU timings')
    passed = result['stateful_140_frames_verified']
    return {**{k: result[k] for k in ('frames_completed', 'failed_outputs', 'failed_output_count',
             'policy', 'distinct_image_frames', 'first_frame_output_max_abs_error', 'later_frames_output_max_abs_error',
             'failure_counts_by_output', 'max_abs_error_by_output', 'first_frame_boundary_max_abs_error')},
            'state': 'gpu_parity_passed' if passed else 'gpu_parity_failed', 'gpu_parity_verified': passed,
            'gpu_inference_verified': True, 'state_feedback_contract': feedback,
            'left_ms': left, 'right_ms': right,
            'timing_scope': 'host_copy_enqueue_transfers_and_stream_sync_both_engines',
            'mean_ms': float(np.mean(durations)), 'p50_ms': float(np.median(durations)),
            'p95_ms': float(np.percentile(durations, 95)), 'max_ms': float(max(durations)),
            'paired_engine_fps': float(1000 / np.mean(durations)),
            'split_frame_ms': result['performance_cpu_only_ms']['split_ms'],
            'split_stage_ms': {k: v for k, v in result['performance_cpu_only_ms'].items() if k not in ('split_ms', 'reference_ms')},
            'cpu_oracle_ms': result['performance_cpu_only_ms']['reference_ms']}


def gpu_child(role, release, stage, carrot_profile=False, off_only=False, pace_plan_write=False, tail_only=False, inspect_layers=False, verify_first_frame=False):
  sys.path.insert(0, str(release / 'carrot-server/third_party/jetlink'))
  os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
  phase = role
  started = time.monotonic()
  warnings = deque(maxlen=8)
  metrics = {}
  path = stage / (role + '-telemetry.json')
  def mark(name):
    nonlocal phase
    phase = name
    snapshot = memory_snapshot()
    snapshot['worker_nice'] = worker_nice
    if role.startswith('build_'):
      snapshot.update(worker_cpu_s=round(time.process_time(), 3), elapsed_s=round(time.monotonic() - started, 3))
    metrics[name] = snapshot
    save_json(stage / 'phase.json', {'phase': name})
    save_json(path, {'phase': name, 'samples': metrics, 'warnings': list(warnings)})
  try:
    # Give the SSH supervisor scheduling priority throughout build and replay.
    worker_nice = os.nice(5 if role.startswith('build_') or role in ('gpu_plain', 'gpu_no_fp16', 'gpu_precision') else 0)
    import tensorrt as trt
    if trt.__version__ != '10.3.0':
      raise ValueError('Requires TensorRT 10.3.0')
    if type(tail_only) is not bool or (tail_only and role != 'build_left_precision'):
      raise ValueError('Unexpected tail precision worker role')
    if type(inspect_layers) is not bool or (inspect_layers and role not in ('build_left', 'build_left_precision', 'gpu_plain', 'gpu_precision')):
      raise ValueError('Unexpected inspector worker role')
    mark(role + '_start')
    if role.startswith('build_'):
      side = 'left' if role in ('build_left_trace', 'build_left_no_fp16', 'build_left_precision') else role.removeprefix('build_')
      options = {'carrot_profile': True} if carrot_profile else {}
      if pace_plan_write or side in ('conv16', 'conv32', 'convmixed', *NORM_SIDES, *MATMUL_SIDES, *RESIDUAL_SIDES):
        options['pace_plan_write'] = True
      if inspect_layers:
        options['inspect_layers'] = True
      if role == 'build_left_precision':
        options.update(integrated_precision=True, pace_plan_write=True, tail_only=tail_only)
      if role == 'build_left_no_fp16':
        if off_only:
          mark('prepare_left_no_fp16_onnx')
          prepare_half(stage, side)
          options['pace_plan_write'] = True
        options['disable_fp16'] = True
      result = build_half(stage, side, trt, mark, warnings, trace=role == 'build_left_trace', **options)
      result['worker_nice'] = worker_nice
    elif role.startswith('gpu_') and role.removeprefix('gpu_') in RESIDUAL_SIDES:
      from openpilot.tools.jetson.nexo_n16_residual import replay_residual
      result = replay_residual(stage, role.removeprefix('gpu_'))
    elif role.startswith('gpu_') and role.removeprefix('gpu_') in MATMUL_SIDES:
      from openpilot.tools.jetson.nexo_n16_matmul import replay_matmul
      result = replay_matmul(stage, role.removeprefix('gpu_'))
    elif role in ('gpu_norm_handoff', 'gpu_norm_handoff_native'):
      from openpilot.tools.jetson.nexo_n16_layernorm import measure_gpu_handoff
      result = measure_gpu_handoff(stage, native=role == 'gpu_norm_handoff_native')
    elif role.startswith('gpu_') and role.removeprefix('gpu_') in NORM_SIDES:
      from openpilot.tools.jetson.nexo_n16_layernorm import replay_layernorm
      result = replay_layernorm(stage, role.removeprefix('gpu_'))
    elif role in ('gpu_conv16', 'gpu_conv32', 'gpu_control32', 'gpu_convmixed'):
      from openpilot.tools.jetson.nexo_n16_conv_isolated import replay_isolated_conv
      result = (replay_isolated_conv(stage, 'conv32', save_control=True) if role == 'gpu_control32' else
                replay_isolated_conv(stage, role.removeprefix('gpu_')))
    elif role == 'gpu_precision':
      from openpilot.tools.jetson.nexo_n16_gpu_trace import replay_trace
      result = replay_trace(stage, baseline=True, build_role='build_left_precision', compare_control=False, inspect_layers=inspect_layers)
    elif role == 'gpu_no_fp16':
      from openpilot.tools.jetson.nexo_n16_gpu_trace import replay_trace
      result = replay_trace(stage, baseline=True, build_role='build_left_no_fp16', compare_control=not off_only)
    elif role in ('gpu_plain', 'gpu_trace'):
      from openpilot.tools.jetson.nexo_n16_gpu_trace import replay_trace
      result = replay_trace(stage, baseline=role == 'gpu_plain', inspect_layers=inspect_layers,
                            verify_first_frame=verify_first_frame)
    elif role == 'gpu_replay':
      result = replay_gpu(stage, load_registry()[0], mark)
    else:
      raise ValueError('Unknown offline GPU replay phase: ' + role)
    mark(role + '_complete')
    save_json(stage / (role + '-result.json'), result)
  except Exception as error:
    save_json(path, {'phase': phase, 'samples': metrics, 'warnings': list(warnings)})
    save_json(stage / (role + '-failure.json'), {'error': f'{phase}: {type(error).__name__}: {error}'[:1200]})
    raise


def run_offline(stage, release, source, cpu_report, on_phase, trace_targets=(), carrot_profile=False):
  off_only = tuple(trace_targets or ()) == ('precision-off',)
  precision_pair = tuple(trace_targets or ()) == ('precision-pair',)
  encoder_trace = tuple(trace_targets or ()) == ('encoder-upstream',)
  origin = tuple(trace_targets or ()) == ORIGIN_PRESET
  rounding = tuple(trace_targets or ()) == ROUNDING_PRESET
  accumulation = tuple(trace_targets or ()) == ACCUMULATION_PRESET
  cpu_bias = tuple(trace_targets or ()) == CPU_BIAS_PRESET
  final_output = tuple(trace_targets or ()) == FINAL_OUTPUT_PRESET
  three_way = tuple(trace_targets or ()) == THREE_WAY_PRESET
  fp32_reference = tuple(trace_targets or ()) in (FP32_PRESET, THREE_WAY_PRESET)
  integrated = tuple(trace_targets or ()) in INTEGRATED_PRESETS
  inspect_layers = tuple(trace_targets or ()) == INSPECT_PRESET
  tail_only = tuple(trace_targets or ()) in (TAIL_PRESET, INSPECT_PRESET)
  if (type(carrot_profile) is not bool or ((precision_pair or off_only or encoder_trace or integrated or origin or rounding or accumulation or final_output or fp32_reference) and not carrot_profile)
      or (carrot_profile and (tuple(trace_targets or ()) in REPLAYS or cpu_bias))):
    raise ValueError('Invalid original-graph Carrot precision trial')
  spec, _ = load_registry()
  approved = accepted_cpu_plan(cpu_report, spec)
  rss = {}
  def run(target, args, role):
    on_phase(role)
    result = isolated_phase(target, args, role, stage, on_phase, sample_path=stage / 'stateful-cpu-rss.json',
                            timeout_s=TRIAL_TIMEOUT_S if role.startswith('build_') else None)
    rss[role] = result['controller_and_cpu_worker_rss_bytes_sampled']
    return result
  for role in ('reference', 'probe'):
    result = run(_cpu_child, (role, source, release, 360, stage, True, trace_targets), role)
    if result['ort_version'] != cpu_report['ort_version']:
      raise ValueError('CPU runtime differs from accepted receipt')
    if role == 'reference' and result['frames'] != (1 if trace_targets else FRAMES):
      raise ValueError('Incomplete CPU oracle')
  if result['plan'] != approved:
    raise ValueError('Regenerated cut-360 boundary or first-frame identity differs from accepted CPU receipt')
  if fp32_reference:
    halves = {}
    for side in ('left', 'right'):
      measured = run(fp32_worker, (stage, side, three_way), 'fp32_' + side)
      if (measured['ort_version'] != cpu_report['ort_version'] or
          measured['first_frame_input_sha256'] != approved['first_frame_input_sha256']):
        raise ValueError('FP32 reference runtime or input provenance differs')
      halves[side] = measured
    if (set(halves['left']['boundary_metrics']) != {e['tensor'] for e in approved['boundary']}
        or set(halves['right']['public_output_metrics']) != set(spec['output_shapes']) | {'outputs:' + n for n in spec['output_slices']}):
      raise ValueError('Incomplete widened CPU reference outputs')
    if three_way:
      built = run(gpu_child, ('build_left', release, stage, True, False, True), 'build_left')
      measured = run(gpu_child, ('gpu_plain', release, stage, False, False, False, False, False, True), 'gpu_plain')
      if (set(measured['boundary_errors']) != {edge['tensor'] for edge in approved['boundary']}
          or measured.get('first_frame_input_sha256') != approved['first_frame_input_sha256']):
        raise ValueError('Three-way GPU boundary or input identity differs')
      (stage / 'left.plan').unlink()
      impact = run(impact_worker, (stage, True), 'final_output_impact')
      if not impact.get('three_way'):
        raise ValueError('Three-way comparison incomplete')
      return {'state': 'gpu_left_trace_complete', 'phase': THREE_WAY_PHASE, 'trace_frame': 0,
              'policy': dict(POLICY), 'policy_scope': 'same_first_frame_three_way_counterfactual_only',
              'fp32_reference': halves, 'engines': {'left': built},
              'first_frame_left_ms': measured['first_frame_left_ms'],
              'gpu_bound_input_sha256': measured['gpu_bound_input_sha256'],
              'first_frame_input_sha256': approved['first_frame_input_sha256'],
              'final_output_impact': impact, 'stage_controller_and_worker_rss_bytes_sampled': rss,
              'canonical_model_oracle_verified': False, 'independent_original_graph_fp32_verified': False,
              'engine_build_attempted': True, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
              'production_activation_allowed': False}
    return {'state': 'cpu_fp32_reference_complete', 'phase': FP32_PHASE, 'trace_frame': 0,
            'policy': dict(POLICY), 'policy_scope': 'widened_resolved_cpu_graph_counterfactual_only',
            'fp32_reference': halves, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'canonical_model_oracle_verified': False, 'independent_original_graph_fp32_verified': False,
            'engine_build_attempted': False, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if final_output:
    built = run(gpu_child, ('build_left', release, stage, True, False, True), 'build_left')
    measured = run(gpu_child, ('gpu_plain', release, stage), 'gpu_plain')
    if set(measured['boundary_errors']) != {edge['tensor'] for edge in approved['boundary']}:
      raise ValueError('Final-output impact requires every approved first-frame boundary')
    (stage / 'left.plan').unlink()
    impact = run(impact_worker, (stage,), 'final_output_impact')
    return {'state': 'gpu_left_trace_complete', 'phase': FINAL_OUTPUT_PHASE, 'trace_frame': 0,
            'policy': dict(POLICY), 'policy_scope': 'gpu_left_cpu_right_counterfactual_only',
            'engines': {'left': built}, 'first_frame_left_ms': measured['first_frame_left_ms'],
            'final_output_impact': impact, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'engine_build_attempted': True, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if cpu_bias:
    prepared = run(_cpu_child, ('trace_original', source, release, 360, stage, True, trace_targets), 'trace_original')
    return {'state': 'cpu_bias_ablation_complete', 'phase': 'offline_cpu_bias_ablation_complete',
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'actual_cpu_first_conv_bias_ablation',
            'cpu_bias_ablation': prepared['cpu_bias_ablation'], 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'first_frame_input_sha256': approved['first_frame_input_sha256'],
            'engine_build_attempted': False, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if accumulation:
    evidence = run(accumulation_worker, (source, stage), 'accumulation')
    return {'state': 'cpu_precision_accumulation_complete', 'phase': ACCUMULATION_PHASE,
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'three_node_residual_cpu_storage_counterfactual',
            'precision_accumulation': evidence, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'first_frame_input_sha256': approved['first_frame_input_sha256'],
            'engine_build_attempted': False, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if rounding:
    evidence = run(rounding_worker, (source, stage), 'rounding')
    return {'state': 'cpu_precision_rounding_complete', 'phase': ROUNDING_PHASE,
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'local_observed_cpu_operand_rounding_only',
            'precision_rounding': evidence, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'first_frame_input_sha256': approved['first_frame_input_sha256'],
            'engine_build_attempted': False, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if origin:
    evidence = run(origin_worker, (source, stage), 'origin')
    return {'state': 'cpu_precision_origin_complete', 'phase': ORIGIN_PHASE,
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'declared_graph_types_and_first_frame_output_rounding_only',
            'precision_origin': evidence, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'first_frame_input_sha256': approved['first_frame_input_sha256'],
            'engine_build_attempted': False, 'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  conv_replays = REPLAYS.get(tuple(trace_targets or ()))
  if conv_replays:
    prepared = run(_cpu_child, ('trace_original', source, release, 360, stage, True, trace_targets), 'trace_original')
    kind = ('residual' if tuple(trace_targets) == RESIDUAL_PRESET else 'matmul' if tuple(trace_targets) == MATMUL_PRESET
            else 'norm' if tuple(trace_targets) == NORM_PRESET else 'conv')
    comparisons, builds = {}, {}
    for side, role in conv_replays:
      build = 'build_' + side
      builds[side] = run(gpu_child, (build, release, stage), build)
      comparisons[side] = run(gpu_child, (role, release, stage), role)
      (stage / (side + '.plan')).unlink()
    return {'state': 'gpu_left_trace_complete', 'phase': f'offline_gpu_isolated_{kind}_complete',
            'policy_scope': f'isolated_first_{kind}_only', 'trace_frame': 0,
            f'isolated_{kind}_cpu': prepared[f'isolated_{kind}_cpu'], f'isolated_{kind}_gpu': comparisons,
            'engines': builds, 'engine_build_attempted': True,
            'stage_controller_and_worker_rss_bytes_sampled': rss,
            'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  builder_args = (True,) if carrot_profile else ()
  if integrated:
    from openpilot.tools.jetson.nexo_n16_integrated_precision import summarize_comparison
    builds, errors, timings, metadata = {}, {}, {}, {}
    for build, replay in (('build_left', 'gpu_plain'), ('build_left_precision', 'gpu_precision')):
      args = (build, release, stage, True, False, True)
      if inspect_layers:
        args += (build == 'build_left_precision', True)
      elif tail_only and build == 'build_left_precision':
        args += (True,)
      builds[build] = run(gpu_child, args, build)
      if builds[build]['parsed_onnx_sha256'] != builds['build_left']['parsed_onnx_sha256']:
        raise ValueError('Integrated comparison must use identical staged ONNX')
      replay_args = (replay, release, stage, False, False, False, False, True) if inspect_layers else (replay, release, stage)
      measured = run(gpu_child, replay_args, replay)
      if inspect_layers:
        metadata[build] = measured['engine_inspector']
      errors[build] = measured['boundary_errors']
      timings[build] = measured['first_frame_left_ms']
      if set(errors[build]) != {edge['tensor'] for edge in approved['boundary']}:
        raise ValueError('Integrated comparison requires every approved first-frame boundary')
      (stage / 'left.plan').unlink()
    return {'state': 'gpu_left_trace_complete', 'phase': 'offline_gpu_integrated_precision_complete',
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'left_boundary_first_frame_only',
            'precision_subset': 'four_tail_layers' if tail_only else 'six_layers',
            **({'engine_inspector': metadata, 'timing_scope': 'detailed_metadata_build_first_frame_not_production_benchmark'} if inspect_layers else {}),
            'engines': builds, 'integrated_boundary_errors': errors, 'first_frame_left_ms': timings,
            'integrated_comparison': summarize_comparison(errors['build_left'], errors['build_left_precision']),
            'engine_build_attempted': True, 'stage_controller_and_worker_rss_bytes_sampled': rss,
            'gpu_inference_verified': False, 'gpu_parity_verified': False, 'production_activation_allowed': False}
  if precision_pair or off_only:
    builds, errors, timings = {}, {}, {}
    roles = [('build_left_no_fp16', 'gpu_no_fp16')]
    if precision_pair:
      roles.insert(0, ('build_left', 'gpu_plain'))
    for build, replay in roles:
      build_args = (build, release, stage, True, True) if off_only else (build, release, stage, True)
      builds[build] = run(gpu_child, build_args, build)
      if precision_pair and builds[build]['parsed_onnx_sha256'] != builds['build_left']['parsed_onnx_sha256']:
        raise ValueError('Left ONNX changed between precision builds')
      replay_args = (replay, release, stage, True, True) if off_only else (replay, release, stage)
      measurement = run(gpu_child, replay_args, replay)
      errors[build] = measurement['boundary_errors']
      timings[build] = measurement['first_frame_left_ms']
      if set(errors[build]) != {edge['tensor'] for edge in approved['boundary']}:
        raise ValueError('Precision trial requires every approved first-frame boundary')
      (stage / 'left.plan').unlink()
    return {'state': 'gpu_left_trace_complete', 'phase': 'offline_gpu_precision_off_complete' if off_only else 'offline_gpu_precision_pair_complete',
            'trace_frame': 0, 'policy': dict(POLICY), 'policy_scope': 'left_boundary_first_frame_only',
            'engines': builds, 'precision_boundary_errors': errors, 'first_frame_left_ms': timings,
            **({'fp16_on_vs_off': measurement['fp16_on_vs_off']} if precision_pair else {}),
            'failing_boundaries': {build: [name for name, metric in metrics.items() if not metric['passed']]
                                   for build, metrics in errors.items()}, 'engine_build_attempted': True,
            'stage_controller_and_worker_rss_bytes_sampled': rss, 'gpu_parity_verified': False,
            'production_activation_allowed': False}
  if trace_targets:
    for role in ('trace_original', 'trace_patched'):
      run(_cpu_child, (role, source, release, 360, stage, True, trace_targets, *builder_args), role)
    trace_build_args = (True, False, True) if encoder_trace else builder_args
    plain = run(gpu_child, ('build_left', release, stage, *trace_build_args), 'build_left')
    baseline = run(gpu_child, ('gpu_plain', release, stage), 'gpu_plain')
    (stage / 'left.plan').unlink()  # Only this trial's scratch plan. Keep one engine on DATA at a time.
    traced = run(gpu_child, ('build_left_trace', release, stage, *trace_build_args), 'build_left_trace')
    result = run(gpu_child, ('gpu_trace', release, stage), 'gpu_trace')
    return {**result, 'first_frame_left_ms': {'plain': baseline['first_frame_left_ms'], 'instrumented': result['first_frame_left_ms']},
            'engines': {'left': plain, 'left_instrumented': traced},
            'plain_gpu_to_cpu_boundary_errors': baseline['boundary_errors'], 'engine_build_attempted': True,
            'stage_controller_and_worker_rss_bytes_sampled': rss}
  builds = {}
  for side in ('left', 'right'):
    role = 'build_' + side
    args = (role, release, stage, *builder_args)
    builds[side] = run(gpu_child, args, role)
  result = run(gpu_child, ('gpu_replay', release, stage), 'gpu_replay')
  return {**result, 'phase': 'offline_gpu_replay_complete', 'engines': builds, 'cut_node_index': 360,
          'model_sha256': MODEL_SHA, 'stage_controller_and_worker_rss_bytes_sampled': rss,
          'engine_build_attempted': True, 'production_activation_allowed': False}


def memory_summary(telemetry):
  """CUDA observations include other GPU users and unified RAM on Jetson."""
  result = {}
  for role, entry in telemetry.items():
    samples = [s for s in entry.get('samples', {}).values() if s.get('cuda_memory_available')]
    result[role] = {'cuda_samples': len(samples),
                    'min_device_free_bytes': min((s['cuda_free_bytes'] for s in samples), default=None),
                    'max_device_used_bytes_sampled': max((s['cuda_total_bytes'] - s['cuda_free_bytes']
                                                          for s in samples), default=None)}
  return result
