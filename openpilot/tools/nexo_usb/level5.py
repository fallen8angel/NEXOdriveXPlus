"""Disconnected Offroad bench only. L2 and layer experiments build RAM-only plans. Never publish."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import select
import shlex
import shutil
import stat
import sys
import time

ROOT = Path('/opt/carrot-jetlink')
MODEL = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
TRIAL = 'native_tactic_level5'
NO_FLAG = 'native_no_fp16_flag'
FP32 = 'fp32_compute'
PROFILES = (TRIAL, NO_FLAG, FP32)
LEVEL5_SHA = '041c4bde33e0ab63de6ab957e444c99e4f370bd21f3074dcbf6a2e9d365b4693'
FP32_SHA = 'fb1db9b28c779469e26326bec3b4fc7a3fe8257b6e5f621a2775a6de7cf3be60'
INPUTS_SHA = '347a845e303eddaf69d27f1ee70917d8f92af1c4da2033fdf1e1224bde81a2d3'
TRACE = 'policy_boundary'
HYBRID = 'hybrid_check'
HEADS = 'head_replay'
EDGE_SHA = '421c8fc58a11deab7db69d942675ae4307ab8fa03ace13982d5ca892b3acb7c3'
HISTORY_SLOTS = 24
PULSES = ('stress', 'quiet', 'edge')
FRAMES = 140
LIMIT = .005
RESIDENT = 'resident_nvmap'
MAPPED = 'resident_lines'
POOL = 'pooled_vision'
CADENCE = 'vision_cadence'
USB = 'usb_roundtrip'
NATIVE_USB = 'native_usb'
USB_READY = -1
JETLINK_STEM = False
JETLINK_LATE = False
JETLINK_POLICY = False
JETLINK_FRONT = False
JETLINK_BUNDLE = False
JETLINK_MIDDLE = False
JETLINK_FUSED = False
JETLINK_SOAK = False
JETLINK_PANEL = False
SOAK_FRAMES = 6000
INTAKE_MS = 14
MIDDLE_SILENCE_MS = 41
MIDDLE_REPLY_MS = 6
MIDDLE_RETRY_MS = 42
MIDDLE_GRACE_MS = 4
FUSED_SILENCE_MS = 36
FUSED_RETRY_MS = 32
READ_POOL_WITH_SUDO = False
RESIDENT_GRAPH = '53dd704e98270b70d3745dd906b3225ee592386cea51a45edf484e79a9548850'
RESIDENT_MIN = 5632 << 20
RESIDENT_BUDGET = 1536 << 20
L2 = 'l2_fp32'
L2_SHA = '17951fa25a2ac0b813c0f426867eb0445ffa96de21aaa1d5d4e39edae44e3bc0'
L2_PATHS = {'vision/linalg_vector_norm': 'vision/linear_6', 'vision/linalg_vector_norm_1': 'vision/linear_73'}
L2_BASELINES = {'stress': '0f0c91a91d4997254e19e09cf2f94c5b037842c3b6df74c43c703b88412b5240',
                'edge': 'f4314dbeffc22cfbc9139e4657c1f736c0fa79e05350b27f13b68d6779fb2be8'}


def require(ok, message):
  if not ok:
    raise ValueError(message)


def artifacts(root, name=TRIAL):
  """Level 5 deliberately shares native_fp16.onnx with the baseline experiment."""
  from openpilot.tools.jetson.engine_candidates import cache_directory, read_json
  from openpilot.tools.jetson.prepare_engine import digest
  stages = [p for p in (root / 'cache').glob('nexo-experiment-*') if (p / TRIAL / 'experiment.plan').exists()]
  require(len(stages) == 1, f'Expected one retained level5 plan, found {len(stages)}')
  stage = cache_directory(root, stages[0], 'nexo-experiment-')
  require(name in PROFILES, 'Unknown archived profile')
  level, fp16 = (5, True) if name == TRIAL else (3, False)
  trial = stage / name
  graph = stage / 'models' / ('native_fp16.onnx' if name == TRIAL else name + '.onnx')
  plan = trial / 'experiment.plan'
  matrix, result, metadata = stage / 'result.json', trial / 'result.json', trial / 'experiment.json'
  for path in (graph, plan, matrix, result, metadata):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1, 'Linked or invalid artifact')
  require(0 < plan.stat().st_size <= 2 << 30 and 0 < graph.stat().st_size <= 128 << 20, 'Unexpected artifact size')
  run, row, meta = (read_json(path) for path in (matrix, result, metadata))
  require(run.get('state') == 'passed' and run.get('phase') == 'experiment_matrix' and run.get('model_sha256') == MODEL
          and run.get('production_cache_published') is False and run.get('driving_activation_performed') is False
          and [r for r in run['trials'] if r.get('name') == name] == [row], 'Experiment record mismatch')
  require(row.get('state') == 'gpu_synthetic_passed' and row.get('full_model') is True and row.get('arithmetic_rewrite') is (name == FP32)
          and row.get('strict_fp32', False) is (name == FP32)
          and row.get('fp16_flag') is fp16 and row.get('optimization_level') == level and row.get('measured_runs', 0) >= 20
          and row.get('production_cache_published') is False and row.get('vehicle_approved') is False
          and not row.get('cleanup_error') and row.get('onnx') == str(graph), 'Unverified archived trial')
  require(meta.get('source_model_sha256') == MODEL and meta.get('experiment_only') is True and meta.get('backend') == 'trt'
          and meta.get('onnx') == graph.name and meta.get('optimization_level') == level and meta.get('fp16') is fp16
          and meta.get('strongly_typed') is False and run.get('device') == meta.get('device') == 'Orin-sm87'
          and run.get('trt_version') == meta.get('trt_version') == '10.3.0', 'Archived builder contract mismatch')
  require(digest(graph) == row['sha256'] and digest(plan) == row['plan_sha256'], 'Candidate hash mismatch')
  return graph, plan, row['sha256'], row['plan_sha256']


def recurrent(spec, cpu, gpu):
  """Independent client feedback and server queues. Never feed reference features to GPU."""
  import numpy as np
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson.model_accuracy import comparison
  queues = [PolicyQueues(spec), PolicyQueues(spec)]
  states = np.zeros((2, spec.packed_nelem), np.float32)
  rng = np.random.default_rng(2019)
  worst = {}
  first = None
  for i in range(FRAMES):
    frame = rng.integers(0, 256, spec.warped_shape, dtype=np.uint8)
    if i % 5 == 0:
      frame.fill((i * 17) % 256)
    states[:, :8] = 0
    states[:, i % 8] = 1
    states[:, 8:12] = [1, 0, i / FRAMES, -.125]
    results = []
    for k, run in enumerate((cpu.run, gpu)):
      feeds = queues[k].step(frame, states[k])
      if k == 0:
        for key in ('img', 'big_img'):
          feeds[key] = feeds[key].astype(np.uint8)
      values = run(feeds)
      results.append(values)
      states[k, -spec.feat_dim:] = values['outputs'][0, spec.output_slices['hidden_state']]
    for name, metrics in comparison(results[1], results[0]).items():
      err = metrics['max_abs_error']
      worst[name] = max(worst.get(name, 0.), err)
      if first is None and (not metrics['passed'] or err > LIMIT):
        first = i + 1
  return dict(frames=FRAMES, first_failed_frame=first, max_abs_error=worst, passed=first is None)


def screen(spec, engine, original, adapted, contract):
  from openpilot.tools.jetson import engine_candidates as candidates, model_accuracy as accuracy
  check = candidates.diagnose_gpu_execution(engine, original, adapted, accuracy.feeds_for_case(contract, 0))
  def gpu(feeds):
    engine.load_inputs(feeds)
    return engine.run()
  validation = accuracy.validate_cases(original, adapted, gpu, contract, samples=20)
  errors = {name: groups['outputs']['max_abs_error'] for name, groups in validation['worst_by_slice'].items()}
  by_output = validation['worst_by_slice']['candidate_gpu_vs_original_cpu']
  result = dict(status='accuracy_rejected', cases=validation['case_count'], static_max_abs_error=errors,
                gpu_vs_original_by_slice={k: v['max_abs_error'] for k, v in by_output.items()},
                plain_gpu_vs_adapter=check['plain_gpu_vs_candidate_cpu']['outputs']['max_abs_error'],
                plain_gpu_max_abs_error=check['plain_gpu_vs_original_cpu']['outputs']['max_abs_error'],
                replay_max_abs_error=check['replay_max_abs_error'], plain_vs_graph_max_abs_error=check['plain_vs_graph_max_abs_error'],
                graph_captured=check['cuda_graph_captured'], gpu_ms=validation['timing']['synchronized_inference_ms'])
  if (validation['numerical_validation_passed'] is not True or validation['case_count'] != 8
      or check['plain_vs_graph_within_tolerance'] is not True or check['replay_within_tolerance'] is not True
      or max(*errors.values(), result['plain_gpu_max_abs_error'], result['plain_gpu_vs_adapter'], result['replay_max_abs_error'],
             result['plain_vs_graph_max_abs_error']) > LIMIT):
    return result
  result['recurrent'] = recurrent(spec, original, gpu)
  if result['recurrent']['passed']:
    result['status'] = 'synthetic_passed'
  return result


def cpu_references(stack, original, graph, progress, *additional):
  """Load the existing isolated CPU dependency only in the guarded worker."""
  progress['phase'] = 'cpu_runtime'
  from openpilot.tools.jetson import model_accuracy, nexo_n16_partition_cpu_parity as parity
  caches = (parity.ORT_CACHE, parity.ORT_VALIDATION_CACHE)
  info = progress['cpu_runtime'] = dict(python=platform.python_version(), arch=platform.machine(), cpu_sessions=0,
                                      cache_entries={p.name: (p / 'onnxruntime/__init__.py').is_file() for p in caches})
  # The shared loader appends a DATA path when needed. Keep it out of subsequent GPU imports.
  before = sys.path.copy()
  try:
    ort = parity.load_cpu_ort(parity.ORT_CACHE)
    source = next((p.name for p in caches if Path(ort.__file__).is_relative_to(p)), 'runtime')
    info.update(source=source, version=ort.__version__)
    def reference(path, phase):
      progress['phase'] = phase
      ref = model_accuracy.CPUReference(path)
      stack.callback(ref.close)
      require(ref.session.get_providers() == ['CPUExecutionProvider'], 'Expected CPU-only reference session')
      info['cpu_sessions'] += 1
      return ref
    if graph is None:
      require(not additional, 'Unexpected extra single-session graph')
      return (reference(original, 'cpu_reference'),)
    return (reference(original, 'cpu_reference'), reference(graph, 'cpu_adapter'),
            *(reference(path, 'cpu_candidate') for path in additional))
  finally:
    sys.path[:] = before


def snapshot(outputs):
  """A TensorRT output view expires on the next enqueue."""
  import numpy as np
  from openpilot.tools.jetson import onnx_contract
  onnx_contract.validate_outputs(outputs, {'outputs': (1, 2576)}, {'outputs': np.float16})
  return outputs['outputs'][0].copy()


def plain_sample(engine, feeds, *, times=None):
  import numpy as np
  engine.load_inputs(feeds)
  require(set(feeds) == set(engine.inputs) and all(np.array_equal(engine.host_input(k), v) for k, v in feeds.items()),
          'Pinned input mismatch')
  return snapshot(timed_inference(engine, times))


def precision_samples(engine, original, adapted, contract):
  from openpilot.tools.jetson import model_accuracy as accuracy
  samples = []
  for i in range(8):
    feeds = accuracy.feeds_for_case(contract, i)
    digest = accuracy.input_digest(feeds)
    cpu = snapshot(original.run(feeds))
    candidate = snapshot(adapted.run(feeds))
    plain = plain_sample(engine, feeds)
    if i == 0:
      engine.warm()
    gpu = snapshot(engine.run())
    replay = snapshot(engine.run())
    require(accuracy.input_digest(feeds) == digest, 'Modified shared inputs')
    samples.append((digest, cpu, candidate, plain, gpu, replay))
  return samples


def precision_report(samples, baseline):
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import SLICES
  require(len(samples) == len(baseline) == 8 and all(a[0] == b[0] and a[1].tobytes() == b[1].tobytes()
          for a, b in zip(samples, baseline, strict=True)), 'Inputs or CPU reference changed between engines')
  cpu, candidate, plain, gpu, replay = (np.stack([r[i] for r in samples]).astype(np.float64) for i in range(1, 6))
  delta = np.abs(gpu - cpu)
  case, index = map(int, np.unravel_index(delta.argmax(), delta.shape))
  def maximum(values):
    return float(np.max(np.abs(values)))
  return dict(gpu_vs_original_by_slice={k: maximum(delta[:, a:b]) for k, (a, b) in SLICES.items()},
              case_max_abs_error=delta.max(axis=1).tolist(), above_absolute_limit=int(np.count_nonzero(delta > LIMIT)),
              worst=dict(case=case, index=index, original=float(cpu[case, index]), candidate=float(candidate[case, index]),
                         gpu=float(gpu[case, index])),
              candidate_cpu_vs_original=maximum(candidate - cpu), gpu_vs_candidate_cpu=maximum(gpu - candidate),
              plain_vs_run=maximum(plain - gpu), replay=maximum(replay - gpu),
              gpu_vs_level5=maximum(gpu - np.stack([r[4] for r in baseline])))


def compare_precision(release, progress):
  """The archived profiles differ in more than one builder setting. No candidate selection."""
  identities = {}
  for name in PROFILES:
    progress['phase'] = 'archive_' + name
    identities[name] = artifacts(ROOT, name)
  require(identities[TRIAL][3] == LEVEL5_SHA and identities[NO_FLAG][2] == identities[TRIAL][2]
          and len({item[1].parent.parent for item in identities.values()}) == 1
          and len({item[3] for item in identities.values()}) == 3, 'Expected distinct plans from the reviewed level5 matrix')
  rows, baseline = {}, None
  for name in PROFILES:
    progress['profile'] = name
    result, samples = validate(release, progress, name, identities[name])
    if baseline is None:
      baseline = samples
    rows[name] = dict(result, **precision_report(samples, baseline))
  reference = dict(inputs_sha256=hashlib.sha256(''.join(r[0] for r in baseline).encode()).hexdigest(),
                   outputs_sha256=hashlib.sha256(b''.join(r[1].tobytes() for r in baseline)).hexdigest(),
                   case_ranges=[[float(r[1].min()), float(r[1].max())] for r in baseline])
  return dict(status='precision_measured', cases=8, profiles=rows, cpu_runtime=progress['cpu_runtime'],
              original_cpu=reference, numerical_equivalence_verified=False)


def pulse_controls(spec, feeds, case):
  """Hold every other input fixed. The last four frames contain one sustained request."""
  import numpy as np
  from jetlink.queues import RingQueue, sample_desire
  stress = feeds['desire_pulse']
  require(spec.frame_skip == 4 and stress.shape == (1, 25, 8) and stress.dtype == np.float16, 'Unexpected desire contract')
  history = RingQueue(spec.desire_q_shape, stress.dtype)
  quiet = sample_desire(history, spec.frame_skip)
  previous = np.zeros(8, np.float32)
  for _ in range(spec.frame_skip):
    request = np.zeros_like(previous)
    request[case] = 1
    request[0] = 0
    history.push(np.where(request - previous > .99, request, 0).reshape(1, 8))
    previous = request
  edge = sample_desire(history, spec.frame_skip)
  require(edge.shape == stress.shape and not quiet.any() and edge.sum() == int(case != 0)
          and edge[0, -1, case] == int(case != 0), 'Unexpected Jetlink pulse reduction')
  quiet.setflags(write=False)
  edge.setflags(write=False)
  return (feeds, dict(feeds, desire_pulse=quiet), dict(feeds, desire_pulse=edge))


def policy_reference(graph, wide):
  """Extract the policy suffix from the verified in-memory graph. No model writes."""
  import numpy as np
  import onnx
  from onnx.utils import Extractor
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  names = ['desire_pulse', 'traffic_convention', 'action_t', 'features_buffer']
  hidden = 'current_hidden_flat'
  suffix = Extractor(onnx.shape_inference.infer_shapes(graph)).extract_model([hidden, *names], ['policy/outputs'])
  session = cpu_session(suffix)
  dtype = np.float32 if wide else np.float16
  def replay(feeds, output):
    values = {k: feeds[k] for k in names}
    values[hidden] = output[None, 1064:1576].astype(dtype)
    y, = session.run(['policy/outputs'], values)
    require(y.shape == (1, 1000) and y.dtype == dtype, 'Unexpected policy outputs')
    rounded = y[0].astype(np.float16)
    require(np.isfinite(rounded).all(), 'Nonfinite policy replay')
    return rounded.astype(np.float64)
  return replay


def trace_cases(spec, engine, original, adapted, contract, replay):
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  require(spec.output_slices['plan'] == slice(1576, 2566) and spec.output_slices['desire_state'] == slice(2566, 2574),
          'Unexpected policy slices')
  rows = {k: dict(over_limit=0) for k in PULSES}
  inputs, outputs = hashlib.sha256(), hashlib.sha256()
  for i in range(8):
    base = accuracy.feeds_for_case(contract, i)
    inputs.update(accuracy.input_digest(base).encode())
    for label, feeds in zip(PULSES, pulse_controls(spec, base, i), strict=True):
      digest = accuracy.input_digest(feeds)
      cpu = snapshot(original.run(feeds))
      candidate = snapshot(adapted.run(feeds))
      gpu = plain_sample(engine, feeds)
      cpu_tail, gpu_tail = replay(feeds, candidate), replay(feeds, gpu)
      require(accuracy.input_digest(feeds) == digest, 'Modified diagnostic input')
      if label == 'stress':
        outputs.update(cpu.tobytes())
        vision = np.stack([cpu[:1576], candidate[:1576], gpu[:1576]])
      require(np.array_equal(vision, np.stack([cpu[:1576], candidate[:1576], gpu[:1576]])), 'Desire changed vision outputs')
      delta = np.abs(gpu.astype(np.float64) - cpu)
      row = rows[label]
      row['over_limit'] += int(np.count_nonzero(delta > LIMIT))
      metrics = dict(all_outputs=delta, vision=delta[:1064], hidden=delta[1064:1576], plan=delta[1576:2566],
                     desire=delta[2566:2574], gpu_vs_own_policy=gpu[1576:].astype(np.float64) - candidate[1576:],
                     cpu_replay_error=cpu_tail - candidate[1576:], hidden_effect=gpu_tail - cpu_tail,
                     gpu_replay_error=gpu_tail - gpu[1576:])
      for key, values in metrics.items():
        row[key] = max(row.get(key, 0.), float(np.abs(values).max()))
      if i == 1:
        row['case1_index2573'] = dict(original=float(cpu[2573]), candidate=float(candidate[2573]), gpu=float(gpu[2573]),
                                      cpu_replay=float(cpu_tail[997]), gpu_hidden_replay=float(gpu_tail[997]))
  require(inputs.hexdigest() == INPUTS_SHA, 'Stress input digest changed')
  return rows, outputs.hexdigest()


def history_response(engine, feeds, replay):
  """Change one history row at a time. Report even an unexpected dependency."""
  import numpy as np
  history = feeds['features_buffer']
  require(history.shape == (1, HISTORY_SLOTS, 512) and history.dtype == np.float16, 'Unexpected feature history')
  blank = np.zeros_like(history)
  base = dict(feeds, features_buffer=blank)
  gpu = plain_sample(engine, base)
  cpu = replay(base, gpu)
  slots = {'cpu_slots': [], 'gpu_slots': []}
  # The same unit-length pulse at every position isolates the row index.
  for i in range(HISTORY_SLOTS):
    pulse = blank.copy()
    pulse[0, i, 0] = 1
    test = dict(feeds, features_buffer=pulse)
    observed = plain_sample(engine, test)
    require(np.array_equal(gpu[:1576], observed[:1576]), 'History changed vision outputs')
    if not np.array_equal(cpu, replay(test, gpu)):
      slots['cpu_slots'].append(i)
    if not np.array_equal(gpu[1576:], observed[1576:]):
      slots['gpu_slots'].append(i)
  require(np.array_equal(gpu, plain_sample(engine, base)), 'History baseline changed on repeat')
  return slots


def hybrid_cases(spec, engine, original, adapted, contract, replay):
  """Use the original policy on each retained engine's vision result. Never publish."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  inputs, outputs = hashlib.sha256(), hashlib.sha256()
  row = dict(gpu_over_limit=0, hybrid_over_limit=0, original_l2=[], candidate_l2=[], gpu_l2=[])
  durations = []
  for i in range(8):
    base = accuracy.feeds_for_case(contract, i)
    feeds = pulse_controls(spec, base, i)[2]
    digest = accuracy.input_digest(feeds)
    inputs.update(digest.encode())
    cpu = snapshot(original.run(feeds))
    candidate = snapshot(adapted.run(feeds))
    gpu = plain_sample(engine, feeds)
    outputs.update(cpu.tobytes())
    for key, values in (('original_l2', cpu), ('candidate_l2', candidate), ('gpu_l2', gpu)):
      row[key].append(round(float(np.linalg.norm(values[1064:1576].astype(np.float64))), 7))
    control = replay(feeds, cpu)
    started = time.monotonic()
    policy = replay(feeds, gpu)
    durations.append(1000 * (time.monotonic() - started))
    hybrid = np.concatenate((gpu[:1576], policy))
    raw = gpu.astype(np.float64) - cpu
    diff = hybrid - cpu
    own = gpu.astype(np.float64) - candidate
    metrics = dict(gpu_max=raw, hybrid_max=diff, vision=diff[:1064], hidden=diff[1064:1576],
                   own_vision=own[:1064], own_hidden=own[1064:1576], gpu_policy=raw[1576:],
                   hybrid_policy=diff[1576:], hybrid_plan=diff[1576:2566], control=control - cpu[1576:])
    for key, values in metrics.items():
      row[key] = max(row.get(key, 0.), float(np.abs(values).max()))
    row['gpu_over_limit'] += int(np.count_nonzero(np.abs(raw) > LIMIT))
    row['hybrid_over_limit'] += int(np.count_nonzero(np.abs(diff) > LIMIT))
    if i == 1:
      row.update(history_response(engine, feeds, replay))
    require(accuracy.input_digest(feeds) == digest, 'Modified hybrid input')
  require(inputs.hexdigest() == EDGE_SHA, 'Hybrid input digest changed')
  row['policy_median_ms'] = round(float(np.median(durations)), 4)
  return row, outputs.hexdigest()


def trace_policy(release, progress, *, hybrid=False):
  pins = {TRIAL: LEVEL5_SHA, FP32: FP32_SHA}
  identities = {name: artifacts(ROOT, name) for name in pins}
  require(all(identities[name][3] == sha for name, sha in pins.items()), 'Previously measured plans required')
  profiles, hashes = {}, set()
  for name, identity in identities.items():
    progress['profile'] = name
    profiles[name], digest = validate(release, progress, name, identity, trace=HYBRID if hybrid else True)
    hashes.add(digest)
  require(len(hashes) == 1, 'CPU output changed between profiles')
  return dict(status='hybrid_measured' if hybrid else 'policy_measured', cases=8, profiles=profiles,
              inputs_sha256=EDGE_SHA if hybrid else INPUTS_SHA, outputs_sha256=hashes.pop(),
              plan_sha256=pins, cpu_runtime=progress['cpu_runtime'], numerical_equivalence_verified=False)


def head_reference(graph, wide):
  """Recompute five normalized vision outputs and policy from the exposed hidden vector."""
  import numpy as np
  import onnx
  from jetlink.onnx_patch import vision_nodes
  from onnx.utils import Extractor
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  # Both summarizers share their input and have byte-identical weights in this pinned model.
  # Do not assume that the runtime computes their intermediate tensors identically.
  names = ['vision/' + name for name in ('linear_34', 'linear_32', 'linear_33', 'mul_14', 'linear_31')]
  concat, = [node for node in graph.graph.node if 'vision/outputs' in node.output]
  require(concat.op_type == 'Concat' and list(concat.input[5:]) == [*names, 'vision/div_2']
          and concat.name in vision_nodes(graph), 'Unexpected vision output order')
  hidden = 'vision/div_1'
  head = Extractor(onnx.shape_inference.infer_shapes(graph)).extract_model([hidden], names)
  session = cpu_session(head)
  policy = policy_reference(graph, wide)
  dtype = np.float32 if wide else np.float16

  def replay(feeds, output):
    parts = session.run(names, {hidden: output[None, 1064:1576].astype(dtype)})
    require(len(parts) == len(names) and all(v.shape == (1, n) and v.dtype == dtype
            for v, n in zip(parts, (528, 8, 264, 144, 3), strict=True)), 'Invalid vision head outputs')
    vision = np.concatenate(parts, axis=1)[0].astype(np.float16)
    require(np.isfinite(vision).all(), 'Nonfinite vision replay')
    return np.concatenate((output[:117], vision, output[1064:1576], policy(feeds, output)))
  return replay


HEAD_GROUPS = {'direct': (0, 117), 'lanes': (117, 645), 'lane_prob': (645, 653), 'road': (653, 917),
               'lead': (917, 1061), 'lead_prob': (1061, 1064), 'hidden': (1064, 1576),
               'plan': (1576, 2566), 'desire_pad': (2566, 2576)}
HEAD_CHECKS = ('gpu_vs_original', 'fp32_vs_original', 'gpu_vs_fp32', 'original_control', 'fp32_control',
               'gpu_vs_replay', 'hidden_effect', 'native_replay_vs_original', 'wide_replay_vs_original')


def head_cases(spec, engine, original, adapted, contract, replays):
  """Same CPU head with two inputs, then two CPU heads with the same input."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  names = ('lane_lines', 'lane_lines_prob', 'road_edges', 'lead', 'lead_prob', 'hidden_state', 'plan')
  require(all(spec.output_slices[name] == slice(*bounds)
              for name, bounds in zip(names, list(HEAD_GROUPS.values())[1:-1], strict=True)), 'Head contract mismatch')
  native, wide = replays
  rows = {}
  for key, pulse, pin in (('edge', 2, EDGE_SHA), ('stress', 0, INPUTS_SHA)):
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    row = rows[key] = {}
    for case in range(8):
      feeds = pulse_controls(spec, accuracy.feeds_for_case(contract, case), case)[pulse]
      digest = accuracy.input_digest(feeds)
      cpu = snapshot(original.run(feeds))
      fp32 = snapshot(adapted.run(feeds))
      gpu = plain_sample(engine, feeds)
      require(np.array_equal(gpu, plain_sample(engine, feeds)), 'Unstable head replay')
      control, reference = native(feeds, cpu), wide(feeds, fp32)
      first, second = native(feeds, gpu), wide(feeds, gpu)
      require(accuracy.input_digest(feeds) == digest, 'Modified head input')
      inputs.update(digest.encode())
      outputs.update(cpu.tobytes())
      pairs = ((gpu, cpu), (fp32, cpu), (gpu, fp32), (control, cpu), (reference, fp32),
               (gpu, second), (second, reference), (first, cpu), (second, cpu))
      for label, (left, right) in zip(HEAD_CHECKS, pairs, strict=True):
        error = np.abs(left.astype(np.float64) - right)
        require(error.shape == (2576,) and np.isfinite(error).all(), 'Invalid head comparison')
        values = row.setdefault(label, [0] + [0.] * len(HEAD_GROUPS))
        values[0] += int(np.count_nonzero(error > LIMIT))
        for j, (lo, hi) in enumerate(HEAD_GROUPS.values(), 1):
          values[j] = max(values[j], float(error[lo:hi].max()))
    require(inputs.hexdigest() == pin and outputs.hexdigest() == L2_BASELINES[key], 'Changed head baseline: ' + key)
  return rows


def trace_heads(release, progress):
  identity = artifacts(ROOT, FP32)
  require(identity[3] == FP32_SHA, 'Previously measured FP32 plan required')
  rows, _ = validate(release, progress, FP32, identity, trace=HEADS)
  return dict(status='heads_measured', cases=8, replay_sessions=4, columns=['over_limit', *HEAD_GROUPS], rows=rows,
              plan_sha256=FP32_SHA, cpu_runtime=progress['cpu_runtime'], numerical_equivalence_verified=False)


def verify_heads(result):
  require(result.get('status') == 'heads_measured' and result.get('cases') == 8 and result.get('replay_sessions') == 4
          and result.get('plan_sha256') == FP32_SHA and result.get('numerical_equivalence_verified') is False
          and result.get('columns') == ['over_limit', *HEAD_GROUPS] and result.get('cpu_runtime', {}).get('cpu_sessions') == 2
          and set(result.get('rows', {})) == set(L2_BASELINES), 'Incomplete head report')
  for row in result['rows'].values():
    require(isinstance(row, dict) and set(row) == set(HEAD_CHECKS), 'Missing head comparison')
    for values in row.values():
      require(isinstance(values, list) and len(values) == len(HEAD_GROUPS) + 1
              and all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 131008 for v in values[1:]),
              'Invalid head maxima')
      counts = [hi - lo for peak, (lo, hi) in zip(values[1:], HEAD_GROUPS.values(), strict=True) if peak > LIMIT]
      require(type(values[0]) is int and len(counts) <= values[0] <= 8 * sum(counts), 'Invalid head count')
    for label, values in row.items():
      if label in ('original_control', 'fp32_control', 'gpu_vs_replay'):
        require(values[1] == values[7] == 0, 'Unchanged head values differ')
      if label in ('native_replay_vs_original', 'wide_replay_vs_original', 'hidden_effect'):
        raw = row['gpu_vs_fp32' if label == 'hidden_effect' else 'gpu_vs_original']
        require((values[1], values[7]) == (raw[1], raw[7]), 'Changed direct or hidden values')
  return result


def l2_graph(model):
  """Widen only the two sums of squares and roots. Retain the FP16 norm boundary."""
  import copy
  import onnx
  from onnx import TensorProto as T, helper
  graph = copy.deepcopy(model)
  nodes, seen = [], set()
  for node in graph.graph.node:
    if node.op_type != 'ReduceL2':
      nodes.append(node)
      continue
    x, axis = node.input
    y, = node.output
    require(not node.domain and y not in seen and L2_PATHS.get(y) == x and axis == 'vision/val_123'
            and {a.name: helper.get_attribute_value(a) for a in node.attribute} == {'noop_with_empty_axes': 0, 'keepdims': 1},
            'Unexpected L2 node')
    seen.add(y)
    nodes.extend([helper.make_node('Cast', [x], [y + '_in'], to=T.FLOAT),
                  helper.make_node('Mul', [y + '_in'] * 2, [y + '_sq']),
                  helper.make_node('ReduceSum', [y + '_sq', axis], [y + '_sum'], keepdims=1),
                  helper.make_node('Sqrt', [y + '_sum'], [y + '_sqrt']),
                  helper.make_node('Cast', [y + '_sqrt'], [y], to=T.FLOAT16)])
  require(seen == set(L2_PATHS), 'Missing L2 path')
  del graph.graph.node[:]
  graph.graph.node.extend(nodes)
  onnx.checker.check_model(graph, full_check=True)
  return graph.SerializeToString()


@contextmanager
def sealed_file(data):
  """Read-only anonymous bytes for path-based ORT and pinned Carrot loaders."""
  fd = os.memfd_create('nexo-l2', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
  with os.fdopen(fd, 'wb', buffering=0) as stream:
    os.fchmod(fd, 0o600)
    require(stream.write(data) == len(data), 'Short anonymous file write')
    # Linux UAPI linux/fcntl.h. Some Python builds omit the named constants.
    seals = 0x0f  # SEAL | SHRINK | GROW | WRITE
    fcntl.fcntl(fd, getattr(fcntl, 'F_ADD_SEALS', 1033), seals)
    actual = fcntl.fcntl(fd, getattr(fcntl, 'F_GET_SEALS', 1034))
    require(actual & seals == seals, 'Unsealed candidate')
    yield Path(f'/proc/self/fd/{fd}')


def constrain_l2(network, config, trt):
  types = {'_sq': trt.LayerType.ELEMENTWISE, '_sum': trt.LayerType.REDUCE, '_sqrt': trt.LayerType.UNARY}
  targets = {y + suffix: kind for y in L2_PATHS for suffix, kind in types.items()}
  config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
  require(config.get_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS), 'Mandatory precision unavailable')
  seen = set()
  for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.num_outputs != 1 or layer.get_output(0) is None:
      continue
    name = layer.get_output(0).name
    if name not in targets:
      continue
    require(name not in seen and layer.type == targets[name] and layer.get_output(0).dtype == trt.float32,
            'Unexpected L2 layer: ' + name)
    layer.precision = trt.float32
    layer.set_output_type(0, trt.float32)
    require(layer.precision_is_set and layer.precision == trt.float32 and layer.output_type_is_set(0)
            and layer.get_output_type(0) == trt.float32, 'FP32 request rejected: ' + name)
    seen.add(name)
  require(seen == set(targets), 'Missing L2 layers: ' + ','.join(sorted(set(targets) - seen)))


LAYERS = 'layer_trace'
FP32_LAYERS = 'fp32_layer_trace'
SPLIT = 'split_heads'
SPLIT_SHA = 'eb172ce7faf78c9d9b823d3e2a3525bbf657737355389c2d1447d259ab4466fc'
ROOTS = ('vision/relu_36', 'vision/relu_9', 'policy/relu_3')
# Output order is the model's Concat order, not node numbering.
ALL_HEADS = 'all_heads'
ALL_SHA = '6734ade64bbe9d53b0077e8f1031fb1b28f0e79af44ffc00353e288c58e09af1'
WIDTHS = (55, 32, 12, 6, 12, 528, 8, 264, 144, 3, 990, 8)
STAGES = ('project', 'relu', 'inner', 'relu_inner', 'residual', 'add', 'relu_out', 'final', 'scale')
ALL_BRANCHES = tuple(tuple(('vision/' if i < 10 else 'policy/') + name for name in row.split()) for i, row in enumerate((
  'linear_44 relu_37 linear_50 relu_43 linear_51 add_26 relu_44 linear_62',
  'linear_45 relu_38 linear_52 relu_45 linear_53 add_27 relu_46 linear_63',
  'linear_47 relu_40 linear_56 relu_49 linear_57 add_29 relu_50 linear_65',
  'linear_48 relu_41 linear_58 relu_51 linear_59 add_30 relu_52 linear_66',
  'linear_46 relu_39 linear_54 relu_47 linear_55 add_28 relu_48 linear_64',
  'linear_16 relu_15 linear_27 relu_26 linear_28 add_21 relu_27 linear_34',
  'linear_14 relu_13 linear_23 relu_22 linear_24 add_19 relu_23 linear_32',
  'linear_15 relu_14 linear_25 relu_24 linear_26 add_20 relu_25 linear_33',
  'linear_12 relu_11 linear_19 relu_18 linear_20 add_17 relu_19 linear_30 mul_14',
  'linear_13 relu_12 linear_21 relu_20 linear_22 add_18 relu_21 linear_31',
  'linear_14 relu_4 linear_16 relu_6 linear_17 add_7 relu_7 linear_20 mul_1',
  'linear_15 relu_5 linear_18 relu_8 linear_19 add_8 relu_9 linear_21',
)))
ALL_TAPS = ROOTS + sum(ALL_BRANCHES, ()) + ('vision/div_2',)
BRANCHES = tuple(ALL_BRANCHES[i] for i in (0, 8, 10))
SPLIT_TAPS = ROOTS + sum(BRANCHES, ())
SPLIT_PAIRS = ('cpu_tail_vs_wide', 'gpu_tail_vs_probe', 'gpu_tail_vs_archive', 'gpu_tail_vs_cpu_tail', 'gpu_tail_vs_original')


def split_heads(model, *, full=False):
  """Compile just the twelve dense branches of the pinned graph into independent NumPy operations."""
  import numpy as np
  import onnx
  nodes = {y: n for n in model.graph.node for y in n.output}
  params = {p.name: p for p in model.graph.initializer}
  def constant(name):
    a = onnx.numpy_helper.to_array(params[name])
    require(a.dtype == np.float32 and np.isfinite(a).all(), 'Invalid head constant')
    return a.astype(np.float64)
  def inputs(name, op, count):
    n = nodes[name]
    require(not n.domain and n.op_type == op and len(n.input) == count, 'Unexpected head operator: ' + name)
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    expected = {'Gemm': dict(alpha=1., beta=1., transA=0, transB=1), 'Concat': dict(axis=1)}
    require(attrs == expected.get(op, {}), 'Unexpected head attributes: ' + name)
    return tuple(n.input)
  def gemm(name):
    x, w, b = inputs(name, 'Gemm', 3)
    w, b = constant(w), constant(b)
    require(w.ndim == 2 and b.shape == (len(w),), 'Invalid head weights')
    return x, (w, b)
  vision = inputs('vision/outputs', 'Concat', 11)
  policy = inputs('policy/outputs', 'Concat', 3)
  pad = constant(policy[-1])
  require(vision[-1] == 'vision/div_2' and pad.shape == (1, 2) and not pad.any(), 'Unexpected hidden or padding')
  compiled = []
  for i, end in enumerate(vision[:-1] + policy[:-1]):
    root = ROOTS[0 if i < 5 else 1 if i < 10 else 2]
    scaled = end in ('vision/mul_14', 'policy/mul_1')
    final, scale = inputs(end, 'Mul', 2) if scaled else (end, None)
    out, d = gemm(final)
    require(len(d[1]) == WIDTHS[i], 'Unexpected head width')
    add, = inputs(out, 'Relu', 1)
    skip, residual = inputs(add, 'Add', 2)
    active, c = gemm(residual)
    inner, = inputs(active, 'Relu', 1)
    shared, b = gemm(inner)
    require(shared == skip, 'Unexpected head residual path')
    project, = inputs(skip, 'Relu', 1)
    start, a = gemm(project)
    names = (project, skip, inner, active, residual, add, out, final) + ((end,) if scaled else ())
    require(start == root, 'Unexpected head residual path')
    if full:
      require(names == ALL_BRANCHES[i], 'Unexpected full branch order')
    elif end in (branch[-1] for branch in BRANCHES):
      require(names == BRANCHES[ROOTS.index(root)], 'Unexpected sampled branch')
    compiled.append((root, names, (a, None, b, None, c, None, None, d, constant(scale) if scaled else None)))
  require({entry[1] for entry in compiled}.issuperset(BRANCHES), 'Missing sampled branch')

  def step(index, x, skip, arg):
    if index in (0, 2, 4, 7):
      w, b = arg
      return np.einsum('bi,oi->bo', x, w, dtype=np.float64) + b
    if index == 5:
      return x + skip
    if index == 8:
      return x * arg
    return np.maximum(x, 0.)

  def replay(values, peaks):
    require(set(values) == {'outputs', *(ALL_TAPS if full else SPLIT_TAPS)}, 'Incomplete split operands')
    parts = []
    for root, names, args in compiled:
      x = values[root].astype(np.float64)
      skip = None
      for i, name in enumerate(names):
        x = step(i, x, skip, args[i])
        if i == 1:
          skip = x
        if name in values:
          # Re-evaluate this operation with the actual operands, independently of accumulated error.
          prev = values[names[i - 1] if i else root].astype(np.float64)
          actual_skip = values[names[1]].astype(np.float64) if i == 5 else None
          local = step(i, prev, actual_skip, args[i])
          require(local.shape == values[name].shape and np.isfinite(local).all(), 'Invalid head operation')
          error = float(np.max(np.abs(local - values[name])))
          require(math.isfinite(error), 'Nonfinite head operation')
          peaks[name] = max(peaks.get(name, 0.), error)
      parts.append(x)
    # The exposed hidden vector is passed through. It is not an input to these twelve branches.
    raw = np.concatenate([*parts[:10], values['outputs'][:, 1064:1576], *parts[10:], pad], axis=1)
    require(raw.shape == (1, 2576) and np.isfinite(raw).all() and np.max(np.abs(raw)) <= 65504., 'Invalid split outputs')
    return raw[0].astype(np.float16)
  return replay


VISION = 'vision_precision'
POLICY_PRECISION = 'policy_precision'
LINES = 'vision_lines'
LINES_NOW = 'vision_lines_if_ready'
LAYER_MODES = (LAYERS, FP32_LAYERS, SPLIT, ALL_HEADS, VISION, POLICY_PRECISION, LINES, POOL, CADENCE, USB)
RESERVE_MODES = (ALL_HEADS, VISION, POLICY_PRECISION, LINES, POOL, CADENCE, USB)
TAPS = ('vision/div', 'vision/conv2d', 'vision/gelu_2', 'vision/add_3', 'vision/add_11', 'vision/linear',
        'vision/linear_6', 'vision/div_1', 'vision/linear_7', 'vision/relu_9', 'vision/relu_36', 'vision/div_2',
        'policy/add_2', 'policy/select', 'policy/linear_10', 'policy/relu_3')
# Exposing policy/select as an extra FP16 output changed 320 public values on the stress cohort.
# Compare these three late policy points only between the FP32 CPU and FP32 GPU.
NATIVE_TAPS = TAPS[:13]


CPU_TAPS = (*TAPS[:2], 'vision/gelu', *TAPS[2:])
CPU_TRACE_SHA = '7b1767ad7db032c53480475728a22f8af3fa83d6bf033f3c767a8ba54696216c'


def layer_graph(model, wide, *, split=False, full=False, cpu_trace=False):
  """Append only static outputs on a private copy. Keep every operator and initializer intact."""
  import copy
  import onnx
  from jetlink.onnx_patch import _static_info, vision_nodes
  graph = copy.deepcopy(model)
  require(not full or split, 'Full trace requires split heads')
  require(not cpu_trace or (wide and not split), 'CPU trace requires FP32 control')
  taps = ALL_TAPS if full else SPLIT_TAPS if split else CPU_TAPS if cpu_trace else TAPS
  require(not split or wide, 'FP32 split required')
  dims, types = _static_info(graph, set(taps))
  vision = vision_nodes(graph)
  producers = {y: n.name for n in graph.graph.node for y in n.output}
  dtype = onnx.TensorProto.FLOAT if wide else onnx.TensorProto.FLOAT16
  expected = 102 if full else 29 if split else 17 if cpu_trace else 16
  require([v.name for v in graph.graph.output] == ['outputs'] and len(set(taps)) == expected, 'Unexpected layer contract')
  outputs = []
  total = 0
  for name in (taps if wide else NATIVE_TAPS):
    shape = dims[name]
    require((producers[name] in vision) == name.startswith('vision/') and types[name] == dtype
            and shape and min(shape) > 0, 'Unexpected trace tensor: ' + name)
    total += math.prod(shape) * 4
    require(total <= 8 << 20, 'Oversized layer trace')
    graph.graph.output.append(onnx.helper.make_tensor_value_info(name, dtype, shape))
    outputs.append(dict(name=name, shape=shape, dtype='FLOAT' if wide else 'FLOAT16'))
  onnx.checker.check_model(graph, full_check=True)
  return graph.SerializeToString(), outputs


LAYER_SHAS = ('74ea71bccf430fc059eb1f7bb3b57379d4f744af95f49fae4c45109c6263f825',
              '6d2d1b59118c8e3891fe9ae88d8d9c41ae241776a701c013d828b2bffdb4d102')
LAYER_COLUMNS = ('over_limit', 'direct', 'normalized', 'hidden', 'plan', 'desire_pad')
LAYER_PAIRS = ('native_control', 'wide_control', 'archive_vs_original', 'probe_vs_original', 'probe_vs_archive', 'probe_vs_wide')


def layer_row(row, key, left, right):
  import numpy as np
  delta = np.abs(left.astype(np.float64) - right)
  require(delta.shape == (2576,) and np.isfinite(delta).all(), 'Invalid layer output')
  values = row.setdefault(key, [0] + [0.] * 5)
  values[0] += int(np.count_nonzero(delta > LIMIT))
  for i, part in enumerate(np.split(delta, (117, 1064, 1576, 2566)), 1):
    values[i] = max(values[i], float(part.max()))


def check_layers(result, extra, dtype):
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  shapes = {'outputs': (1, 2576), **{item['name']: item['shape'] for item in extra}}
  validate_outputs(result, shapes, {'outputs': np.float16, **{item['name']: dtype for item in extra}})
  return result['outputs'][0]


def layer_errors(peaks, left, right, names):
  import numpy as np
  for i, name in enumerate(names):
    # Compare before any FP16 rounding. Accumulate absolute and peak-normalized error separately.
    delta = float(np.max(np.abs(left[name].astype(np.float64) - right[name])))
    scale = max(1., float(np.max(np.abs(right[name]))))
    peaks[i][0] = max(peaks[i][0], delta)
    peaks[i][1] = max(peaks[i][1], delta / scale)


@contextmanager
def layer_engine(path, checked, contract):
  from contextlib import ExitStack
  from openpilot.tools.jetson import engine_candidates, trt_observation
  with ExitStack() as stack:
    engine = checked(str(path))
    stack.callback(trt_observation.verify_cleanup, engine)
    stack.callback(engine.close)
    engine_candidates.check_bindings(engine, contract)
    yield engine


AFFINE_TAPS = (('vision/div_1', 'vision/linear_7'), ('policy/select', 'policy/linear_10'))


def affine_weights(model):
  """Only the two Gemms whose exact operands are already visible in the pinned FP32 graph."""
  import numpy as np
  import onnx
  nodes = {y: n for n in model.graph.node for y in n.output}
  params = {p.name: p for p in model.graph.initializer}
  weights = {}
  for source, target in AFFINE_TAPS:
    node = nodes[target]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    require(node.op_type == 'Gemm' and len(node.input) == 3 and node.input[0] == source
            and attrs == dict(alpha=1., beta=1., transA=0, transB=1), 'Unexpected affine operator')
    w, b = (onnx.numpy_helper.to_array(params[k]) for k in node.input[1:])
    require(w.shape == (1024, 512) and b.shape == (1024,) and w.dtype == b.dtype == np.float32
            and np.isfinite(w).all() and np.isfinite(b).all(), 'Unexpected affine parameters')
    weights[target] = w.astype(np.float64), b.astype(np.float64)
  return weights


def affine_errors(peaks, weights, values):
  import numpy as np
  for source, target in AFFINE_TAPS:
    w, b = weights[target]
    expected = np.einsum('bi,oi->bo', values[source].astype(np.float64), w) + b
    require(expected.shape == values[target].shape and np.isfinite(expected).all(), 'Invalid affine replay')
    error = float(np.max(np.abs(expected - values[target])))
    require(math.isfinite(error), 'Nonfinite affine error')
    peaks[target] = max(peaks.get(target, 0.), error)


def check_assembly(values):
  """Compare the twelve observed endpoints, hidden state and pad to the public FP16 vector."""
  import numpy as np
  ends = [values[branch[-1]] for branch in ALL_BRANCHES]
  raw = np.concatenate([*ends[:10], values['vision/div_2'], *ends[10:], np.zeros((1, 2), np.float32)], axis=1)
  require(raw.shape == (1, 2576) and np.isfinite(raw).all() and np.max(np.abs(raw)) <= 65504., 'Invalid head assembly')
  delta = np.abs(raw.astype(np.float16).astype(np.float64) - values['outputs'])
  require(np.isfinite(delta).all(), 'Nonfinite packed output')
  return float(delta.max())


PACK_WIDTHS = (*WIDTHS[:10], 512, *WIDTHS[10:], 2)


def head_counts(counts, actual, reference):
  import numpy as np
  delta = np.abs(actual.astype(np.float64) - reference)
  require(delta.shape == (2576,) and np.isfinite(delta).all(), 'Invalid head comparison')
  start = 0
  for i, width in enumerate(PACK_WIDTHS):
    counts[i] += int(np.count_nonzero(delta[start:start+width] > LIMIT))
    start += width


def timed_inference(engine, times):
  if times is None:
    return engine.run_without_graph()
  start = time.perf_counter_ns()
  result = engine.run_without_graph()
  times.append((time.perf_counter_ns() - start) * 1e-6)
  return result


def timing_summary(times, *, count=16):
  import numpy as np
  require(len(times) == count and min(times) > 0, 'Incomplete head timings')
  return [round(float(v), 6) for v in np.percentile(times, (50, 95, 100))]


def verify_all_heads(result, built, valid):
  for key in ('cpu_local', 'gpu_local'):
    if not built and key == 'gpu_local':
      require(key not in result, 'Unexpected GPU operands')
      continue
    values = result.get(key)
    require(isinstance(values, list) and len(values) == len(STAGES), 'Incomplete stage peaks')
    for i, pair in enumerate(values):
      require(isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and 0 <= pair[0] < len(ALL_BRANCHES)
              and i < len(ALL_BRANCHES[pair[0]]) and valid(pair[1]), 'Invalid stage peak')
  require(valid(result.get('cpu_pack_max')) and result['cpu_pack_max'] == 0, 'Inconsistent CPU assembly')
  if not built:
    require(not {'head_over', 'sync_ms', 'gpu_pack_max'}.intersection(result), 'Premature GPU report')
    return
  verify_head_measurements(result, valid)


def verify_head_measurements(result, valid):
  require(valid(result.get('gpu_pack_max')) and result['gpu_pack_max'] <= 131008, 'Invalid GPU assembly')
  for field in ('sync_ms', 'head_over'):
    require(isinstance(result.get(field), dict) and set(result[field]) == {'archive', 'probe'}, 'Missing head evidence')
  for kind in ('archive', 'probe'):
    times = result['sync_ms'][kind]
    require(isinstance(times, list) and len(times) == 3 and all(valid(v) for v in times)
            and 0 < times[0] <= times[1] <= times[2] <= 480000, 'Invalid synchronized timings')
    counts = result['head_over'][kind]
    require(isinstance(counts, list) and len(counts) == len(PACK_WIDTHS)
            and all(type(n) is int and 0 <= n <= 16*w for n, w in zip(counts, PACK_WIDTHS, strict=True))
            and sum(counts) == sum(row[kind + '_vs_wide'][0] for row in result['rows'].values()), 'Invalid head counts')


def split_peaks(peaks, full=False):
  if full:
    # Worst branch per stage. Keep unrounded comparisons for the 0.005 output limit.
    require(set(peaks) == set(ALL_TAPS[3:-1]), 'Incomplete head operations')
    worst = []
    for stage in range(len(STAGES)):
      peak, index = max((peaks[b[stage]], i) for i, b in enumerate(ALL_BRANCHES) if stage < len(b))
      worst.append([index, float(f'{peak:.7g}')])
    return worst
  return [[float(f'{peaks[name]:.7g}') for name in branch] for branch in BRANCHES]


# Pinned ORT ARM export, then Conv only and Conv + both L2 denominators.
ARM_EXPORT = '85d346dbad0d1efb081c4597efdcb17076fccd0d8e6cd2ca63d35d179bc0f786'
VISION_HASHES = ('a59c0eb86d09fa7d1c49fe541e6b68ff10ce26468e9f6d6b2ca9d3c12d87cd47',
                 '70dfb3c150d280cfcff4cf70079bb69bc4d3c2852ca103fe234be519ecbef709')
VISION_CPU = ('wide_vs_original', 'conv_vs_wide', 'conv_vs_original', 'norm_vs_wide', 'norm_vs_original')
VISION_GPU = ('archive_vs_original', 'archive_vs_wide', 'probe_vs_original', 'probe_vs_wide', 'archive_vs_norm', 'probe_vs_norm')


def vision_graph(model, norm):
  """Widen only the remaining half Conv chains and optionally the two post-ReduceL2 casts."""
  import copy
  import numpy as np
  import onnx
  from onnx import TensorProto as T
  require(hashlib.sha256(model.SerializeToString()).hexdigest() == ARM_EXPORT, 'Changed ARM export')
  candidate = copy.deepcopy(model)
  g = candidate.graph
  weights = {v.name: v for v in g.initializer}
  nodes = {y: n for n in g.node for y in n.output}
  conv = [n for n in g.node if n.op_type == 'Conv' and n.input[1] in weights and weights[n.input[1]].data_type == T.FLOAT16]
  constants = {key for n in conv for key in n.input[1:]}
  # The last pair of convolutions is joined by a type-preserving Relu.
  entries = {n.input[0] for n in conv} - {n.output[0] for n in conv} - {'vision/relu'}
  require(len(conv) == 44 and len(constants) == 88 and len(entries) == 16
          and all(n.output[0].startswith('vision/') for n in conv)
          and {target for _, target, _ in GROUPS} <= {n.output[0] for n in conv}, 'Unexpected ARM convolutions')
  if norm:
    clips = [n for n in g.node if n.op_type == 'Clip']
    require({n.input[0] for n in clips} == set(L2_PATHS) and len(clips) == 2, 'Unexpected L2 denominators')
    entries.update(L2_PATHS)
    constants.update(n.input[1] for n in clips)
  for key in constants:
    v = weights[key]
    require(v.data_type == T.FLOAT16, 'Unexpected vision constant')
    v.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(v).astype(np.float32), key))
  for key in entries:
    node = nodes[key]
    require(node.op_type == 'Cast' and node.input[0] == 'InsertedPrecisionFreeCast_' + key, 'Unexpected vision boundary')
    dest = next(a for a in node.attribute if a.name == 'to')
    require(dest.i == T.FLOAT16, 'Unexpected vision precision')
    dest.i = T.FLOAT
  onnx.checker.check_model(candidate, full_check=True)
  data = candidate.SerializeToString()
  require(hashlib.sha256(data).hexdigest() == VISION_HASHES[int(norm)], 'Changed vision candidate')
  return data


def vision_replay(original, options, samples, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  progress['phase'] = 'vision_graph'
  model = cpu_execution_graph(original, options, samples)
  rows, corrected = {}, []
  with ExitStack() as stack:
    paths = [stack.enter_context(sealed_file(vision_graph(model, norm))) for norm in (False, True)]
    del model
    conv, norm = cpu_references(stack, *paths, progress)
    progress['phase'] = 'vision_replay'
    for key, batch in samples.items():
      row = rows[key] = {}
      for feeds, baseline, digest, wide in batch:
        a, b = snapshot(conv.run(feeds)), snapshot(norm.run(feeds))
        require(b.tobytes() == snapshot(norm.run(feeds)).tobytes(), 'Unstable vision replay')
        require(model_accuracy.input_digest(feeds) == digest, 'Changed vision inputs')
        for label, x, y in zip(VISION_CPU, (wide, a, a, b, b), (baseline, wide, baseline, wide, baseline), strict=True):
          layer_row(row, label, x, y)
        corrected.append((key, digest, b))
  return rows, corrected


def vision_improved(rows):
  # This gates a diagnostic build only. It can never approve the candidate.
  for row in rows.values():
    a, b, c = (row[k] for k in ('wide_vs_original', 'conv_vs_wide', 'norm_vs_wide'))
    if not (c[0] < b[0] < a[0] and max(c[1:]) <= max(b[1:]) < max(a[1:]) and c[3] <= LIMIT):
      return False
  return True


def vision_steps(stats, label, left, right):
  """For samples already over LIMIT, count adjacent half values without relaxing the gate."""
  import numpy as np
  require(left.shape == right.shape == (2576,) and left.dtype == right.dtype == np.float16, 'Expected packed FP16')
  over = np.abs(left.astype(np.float64) - right) > LIMIT
  counts = stats.setdefault(label, [0]*6)
  for i, part in enumerate(np.split(over, (117, 1064, 1576, 2566))):
    counts[i] += int(part.sum())
  with np.errstate(under='ignore'):
    counts[5] += int(np.count_nonzero(np.nextafter(left[over], right[over]) == right[over]))


POLICY_HASHES = ('e44cbba25cccb9ba9ddf5f456cca4903339c0e3580bb35c0972080331d9f2641',
                 '4e71fab002b79d6cb50c6436bd87e759c1f1d9c5cbd2be0514ada6678859898d')
POLICY_CPU = ('wide_vs_original', 'norm_vs_wide', 'attention_vs_wide', 'bridge_vs_wide', 'bridge_vs_original')
POLICY_GPU = ('probe_vs_original', 'probe_vs_wide', 'archive_vs_wide', 'probe_vs_bridge', 'probe_vs_norm',
              'hybrid_vs_wide', 'hybrid_vs_original')
POLICY_STEPS = ('norm_vs_wide', 'attention_vs_wide', 'bridge_vs_wide')


def policy_graph(data, bridge):
  """Keep attention in float, then optionally feed the unsliced FP32 current feature to policy only."""
  import onnx
  from onnx import TensorProto as T, helper
  require(hashlib.sha256(data).hexdigest() == VISION_HASHES[1], 'Unexpected policy input graph')
  model = onnx.load_from_string(data)
  g = model.graph
  positions = {v: i for i, n in enumerate(g.node) for v in n.output}
  for name in ('policy/linear_6', 'policy/matmul_1'):
    n = g.node[positions[name]]
    require(n.op_type == 'Cast' and list(n.input) == ['InsertedPrecisionFreeCast_' + name], 'Changed attention boundary')
    to = next(a for a in n.attribute if a.name == 'to')
    require(to.i == T.FLOAT16, 'Changed attention precision')
    to.i = T.FLOAT
  if bridge:
    i = positions['current_hidden_flat']
    source = 'InsertedPrecisionFreeCast_vision/div_2'
    bounds = ['hidden_starts', 'hidden_ends', 'hidden_axes', 'hidden_steps']
    require(g.node[i].op_type == 'Slice' and list(g.node[i].input) == ['vision/outputs', *bounds]
            and g.node[positions['vision/outputs']].input[-1] == 'vision/div_2'
            and g.node[positions['vision/div_2']].input[0] == source
            and g.node[i+1].op_type == 'Unsqueeze' and g.node[i+2].op_type == 'Concat'
            and list(g.node[i+2].input) == ['features_buffer', 'current_hidden'], 'Unexpected feature bridge')
    g.node[i].CopyFrom(helper.make_node('Identity', [source], ['current_hidden_flat']))
    g.node[i+2].input[0] = 'history_fp32'
    g.node.insert(i+2, helper.make_node('Cast', ['features_buffer'], ['history_fp32'], to=T.FLOAT))
    for v in list(g.initializer):
      if v.name in bounds:
        g.initializer.remove(v)
  onnx.checker.check_model(model, full_check=True)
  result = model.SerializeToString()
  require(hashlib.sha256(result).hexdigest() == POLICY_HASHES[int(bridge)], 'Changed policy candidate')
  return result


def policy_precision_replay(original, options, samples, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  progress['phase'] = 'policy_graph'
  data = vision_graph(cpu_execution_graph(original, options, samples), True)
  rows, steps, corrected = {}, {}, []
  with ExitStack() as stack:
    control = stack.enter_context(sealed_file(data))
    paths = [stack.enter_context(sealed_file(policy_graph(data, bridge))) for bridge in (False, True)]
    del data
    norm, attention, bridge = cpu_references(stack, control, paths[0], progress, paths[1])
    progress['phase'] = 'policy_precision_replay'
    for key, batch in samples.items():
      row, counts = {}, {}
      rows[key], steps[key] = row, counts
      for feeds, baseline, digest, wide in batch:
        a, b, c = (snapshot(ref.run(feeds)) for ref in (norm, attention, bridge))
        require(a[:1576].tobytes() == b[:1576].tobytes() == c[:1576].tobytes(), 'Policy changed packed vision')
        require(c.tobytes() == snapshot(bridge.run(feeds)).tobytes(), 'Unstable policy bridge')
        require(model_accuracy.input_digest(feeds) == digest, 'Changed policy inputs')
        for label, x, y in zip(POLICY_CPU, (wide, a, b, c, c), (baseline, wide, wide, wide, baseline), strict=True):
          layer_row(row, label, x, y)
          if label in POLICY_STEPS:
            vision_steps(counts, label, x, y)
        corrected.append((key, digest, c, a))
  return rows, steps, corrected


def policy_improved(rows, steps):
  for key, row in rows.items():
    before, attention, bridge = (row[name] for name in POLICY_STEPS)
    plans = [steps[key][name][3] for name in POLICY_STEPS]
    if not (bridge[0] < attention[0] < before[0] and plans[2] < plans[1] < plans[0]
            and bridge[4] <= before[4] and bridge[5] <= before[5] and bridge[3] <= LIMIT):
      return False
  return True


def raw_policy_output(replay, feeds, tensors, digest):
  """Consume only this execution's own pre-cast hidden feature. Preserve all public vision bytes."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  out = tensors['outputs'][0].copy()
  raw = tensors['vision/div_2']
  require(raw.dtype == np.float32 and raw.shape == (1, 512) and np.isfinite(raw).all()
          and raw.astype(np.float16).tobytes() == out[1064:1576].tobytes(), 'Mismatched policy hidden feature')
  packed = out.astype(np.float32)
  packed[1064:1576] = raw[0]
  tail = replay(feeds, packed)
  require(tail.shape == (1000,) and np.isfinite(tail).all() and (np.abs(tail) <= 65504).all()
          and model_accuracy.input_digest(feeds) == digest, 'Invalid policy replay')
  out[1576:] = tail
  return out


def vision_report(report, rows, steps, built, *, policy=False, durations=None):
  result = {key: report[key] for key in ('cases', 'columns', 'graph_sha256', 'archive_sha256', 'cpu_runtime',
                                         'numerical_equivalence_verified', 'engine_built')}
  if built:
    if policy:
      result['policy_cpu_ms'] = timing_summary(durations)
    for key, row in rows.items():
      row.update({name: report['rows'][key][name] for name in (POLICY_GPU[:3] if policy else VISION_GPU[:4])})
    result.update(plan_sha256=report['plan_sha256'], sync_ms=report['sync_ms'], head_over=report['head_over'],
                  gpu_pack_max=report['gpu_pack_max'])
  if policy:
    result['policy_hashes'] = list(POLICY_HASHES)
  status = ('policy_precision' if policy else 'vision') + ('_measured' if built else '_cpu_rejected')
  return dict(result, status=status, total_cpu_sessions=9 if policy else 7, vision_hashes=list(VISION_HASHES),
              rows=rows, over_by_slice_and_adjacent=steps)


# Output intervals are pinned by both the original spec and the Concat order.
LINE_RANGES = {'vision/linear_34': slice(117, 645), 'vision/linear_33': slice(653, 917)}
LINE_ROOT = 'InsertedPrecisionFreeCast_vision/relu_9'
LINE_HASHES = ('8d94d9370ebf4994d72c61aaa72ab918c819f723d7fc704f87e5a860d9c2c38e',
               '1e30aa0dd2f20b401a1a24cf893c3300bbc28678c21e9807712e92bfd1d9055f',
               'b58aae0d862c15a8bfdac4641391edc562f51e17e78733f1173090adcfb037d8')
LINE_CPU = ('bridge', 'dynamic', 'fixed')
LINE_GPU = ('probe', 'tail', 'image')


def line_graphs(bridge, *, four_only=False):
  """Extract image heads from the ARM graph. Never read reference activations or outputs."""
  import numpy as np
  import onnx
  from onnx import TensorProto as T, helper as h, numpy_helper as nh
  require(hashlib.sha256(bridge).hexdigest() == POLICY_HASHES[1], 'Unexpected ARM bridge')
  arm = onnx.load_from_string(bridge)
  g = arm.graph
  # ORT expanded each original tanh Gelu into nine operations. Restore it only in this private subgraph.
  positions = [i for i, n in enumerate(g.node) if n.output[0].startswith('InsertedPrecisionFreeCast_vision/gelu')]
  require(len(positions) == 19, 'Unexpected vision Gelu count')
  for i in reversed(positions):
    chain = g.node[i-8:i+1]
    require([n.op_type for n in chain] == ['Mul', 'Pow', 'Mul', 'Sum', 'Sqrt', 'Mul', 'Tanh', 'Sum', 'Mul']
            and chain[0].input[1] == chain[1].input[0], 'Unexpected vision Gelu path')
    node = h.make_node('Gelu', [chain[0].input[1]], [chain[-1].output[0]], approximate='tanh')
    del g.node[i-8:i+1]
    g.node.insert(i-8, node)

  def extract(index):
    tail = index == 2
    ranges = FOUR_RANGES if four_only else LINE_RANGES
    wanted, keep = set(ranges), []
    for node in reversed(g.node):
      if wanted.intersection(node.output) and not (tail and node.output[0] == LINE_ROOT):
        keep.append(node)
        wanted.update(node.input)
    params = {v.name: v for v in g.initializer if v.name in wanted}
    nodes = []
    for n in reversed(keep):
      if index and n.op_type == 'Cast' and n.input[0] in params:
        raw = nh.to_array(params[n.input[0]])
        require(raw.dtype == np.float16 and next(a.i for a in n.attribute if a.name == 'to') == T.FLOAT,
                'Unexpected line constant cast')
        params[n.output[0]] = nh.from_array(raw.astype(np.float32), n.output[0])
      else:
        nodes.append(n)
    used = {key for n in nodes for key in n.input}
    inputs = [h.make_tensor_value_info(LINE_ROOT, T.FLOAT, [1, 512])] if tail else [v for v in g.input if v.name in used]
    require({v.name for v in inputs} == ({LINE_ROOT} if tail else {'img', 'big_img'}), 'Unexpected line inputs')
    outs = [h.make_tensor_value_info(k, T.FLOAT16, [1, s.stop-s.start]) for k, s in ranges.items()]
    graph = h.make_graph(nodes, 'nexo_lines', inputs, outs, [v for k, v in params.items() if k in used])
    model = h.make_model(graph, ir_version=arm.ir_version, opset_imports=[h.make_opsetid('', 20)])
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString()
    require(hashlib.sha256(data).hexdigest() == (FOUR_SHA if four_only else LINE_HASHES[index]), 'Changed line subgraph')
    return data

  return extract(1) if four_only else tuple(extract(i) for i in range(3))


def line_parts(session, inputs, durations=None, *, ranges=LINE_RANGES):
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  shapes = {k: (1, s.stop-s.start) for k, s in ranges.items()}
  def once():
    result = session.run(inputs)
    validate_outputs(result, shapes, dict.fromkeys(shapes, np.float16))
    return tuple(result[k][0].copy() for k in shapes)
  a = once()
  started = time.perf_counter_ns()
  b = once()
  if durations is not None:
    durations.append((time.perf_counter_ns() - started)*1e-6)
  require(all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True)), 'Unstable line replay')
  return a


def replace_lines(base, parts):
  import numpy as np
  require(base.shape == (2576,) and base.dtype == np.float16 and np.isfinite(base).all(), 'Invalid packed line baseline')
  out = base.copy()
  for region, x in zip(LINE_RANGES.values(), parts, strict=True):
    require(x.shape == out[region].shape and x.dtype == np.float16 and np.isfinite(x).all(), 'Invalid line replacement')
    out[region] = x
  for region in (slice(0, 117), slice(645, 653), slice(917, None)):
    require(out[region].tobytes() == base[region].tobytes(), 'Non-line output changed')
  return out


def line_measure(report, key, path, actual, wide, original=None):
  row = report['rows'][key]
  layer_row(row, path + '_vs_wide', actual, wide)
  if original is not None:
    layer_row(row, path + '_vs_original', actual, original)
  counts = report['line_over'][key].setdefault(path, [0, 0])
  maxima = report['line_max'].setdefault(path, [0., 0.])
  for i, region in enumerate(LINE_RANGES.values()):
    delta = abs(actual[region].astype('float64') - wide[region])
    counts[i] += int((delta > LIMIT).sum())
    maxima[i] = max(maxima[i], float(delta.max()))


def lines_ready(result):
  return all(row['fixed_vs_wide'][0] == 0 and not any(result['line_over'][key]['fixed'])
             for key, row in result['rows'].items())


def line_controls(spec, original, options, samples, points, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  require(spec.output_slices['lane_lines'] == LINE_RANGES['vision/linear_34']
          and spec.output_slices['lane_lines_prob'] == slice(645, 653)
          and spec.output_slices['road_edges'] == LINE_RANGES['vision/linear_33'], 'Line contract changed')
  progress['phase'] = 'line_graphs'
  bridge = policy_graph(vision_graph(cpu_execution_graph(original, options, samples), True), True)
  report = dict(status='lines_cpu_rejected', cases=8, engine_built=False, numerical_equivalence_verified=False,
                columns=list(LAYER_COLUMNS), rows={k: {} for k in samples}, line_over={k: {} for k in samples}, line_max={},
                bridge_sha256=POLICY_HASHES[1], line_hashes=list(LINE_HASHES), total_cpu_sessions=9)
  # Only retain the small packed values between runs. Release each ORT arena and sealed file before the next.
  graphs = [bridge, *line_graphs(bridge)]
  del bridge
  suffix = graphs[-1]
  baselines, images, times = [], [], []
  for stage in (*LINE_CPU, 'control'):
    with ExitStack() as stack:
      path = stack.enter_context(sealed_file(graphs.pop(0)))
      session, = cpu_references(stack, path, None, progress)
      runtime = progress['cpu_runtime']
      require(runtime['cpu_sessions'] == 1 and runtime == report.setdefault('cpu_runtime', runtime), 'Line CPU runtime changed')
      progress['phase'] = 'line_cpu_' + stage
      for i, (key, feeds, cpu, digest, ref) in enumerate(points):
        wide = ref['outputs'][0]
        if stage == 'bridge':
          packed = snapshot(session.run(feeds))
          require(packed.tobytes() == snapshot(session.run(feeds)).tobytes(), 'Unstable line baseline')
          baselines.append(packed)
          line_measure(report, key, stage, packed, wide, cpu)
        elif stage == 'control':
          check = line_parts(session, {LINE_ROOT: ref['vision/relu_9'].copy()})
          require(replace_lines(wide, check).tobytes() == wide.tobytes(), 'Line suffix changed CPU control')
        else:
          raw = {k: feeds[k] for k in ('img', 'big_img')}
          parts = line_parts(session, raw, times if stage == 'fixed' else None)
          if stage == 'fixed':
            images.append(parts)
          line_measure(report, key, stage, replace_lines(baselines[i], parts), wide, cpu if stage == 'fixed' else None)
        require(model_accuracy.input_digest(feeds) == digest, 'Changed line inputs')
  report['image_cpu_ms'] = timing_summary(times)
  report['cpu_runtime'] = dict(runtime, cpu_sessions=len(LINE_CPU) + 1, line_sessions_at_once=1)
  return report, images, suffix


def line_finish(result, images, suffix, observed, points, report, progress):
  from openpilot.tools.jetson import model_accuracy
  progress['phase'] = 'line_gpu_features'
  require(hashlib.sha256(suffix).hexdigest() == LINE_HASHES[2], 'Line suffix changed')
  durations = []
  with sealed_file(suffix) as path:
    tail = model_accuracy.CPUReference(path)
    try:
      require(tail.session.get_providers() == ['CPUExecutionProvider'], 'Expected CPU line suffix')
      for (key, feeds, cpu, digest, ref), (out, feature), parts in zip(points, observed, images, strict=True):
        wide = ref['outputs'][0]
        local = line_parts(tail, {LINE_ROOT: feature.copy()}, durations)
        require(model_accuracy.input_digest(feeds) == digest, 'Line inputs changed')
        line_measure(result, key, 'probe', out, wide, cpu)
        line_measure(result, key, 'tail', replace_lines(out, local), wide, cpu)
        line_measure(result, key, 'image', replace_lines(out, parts), wide, cpu)
        require(result['rows'][key]['image_vs_wide'][4:] == result['rows'][key]['probe_vs_wide'][4:], 'Changed GPU policy')
    finally:
      tail.close()
  for key, row in result['rows'].items():
    require(row['probe_vs_wide'] == report['rows'][key]['probe_vs_wide'], 'Changed probe baseline')
    row['archive_vs_wide'] = report['rows'][key]['archive_vs_wide']
  result.update({k: report[k] for k in ('sync_ms', 'head_over', 'gpu_pack_max', 'plan_sha256', 'archive_sha256', 'graph_sha256')})
  result.update(status='lines_measured', engine_built=True, total_cpu_sessions=10, tail_cpu_ms=timing_summary(durations))
  return result




def layer_trial(spec, pair, original, identity, trt, build, checked, progress, *,
                fp32_only=False, split=False, full=False, vision=False, policy=False, lines=False):
  from contextlib import ExitStack
  import numpy as np
  import onnx
  from openpilot.tools.jetson import model_accuracy, prepare_engine
  graph, plan, _, plan_sha = identity
  vision = vision or policy
  full = full or vision or lines
  split = split or full
  fp32_only = fp32_only or split
  taps = ROOTS if split else TAPS
  graph_pin = ALL_SHA if full else SPLIT_SHA if split else LAYER_SHAS[1]
  require(plan_sha == FP32_SHA, 'Previously measured FP32 plan required')
  progress.update(phase='layer_baseline', engine_built=False)
  with ExitStack() as stack:
    cpu, wide = cpu_references(stack, original, graph, progress)
    samples, _ = l2_references(spec, pair['original'], cpu, wide, keep_candidate=True)
    if vision or lines:
      options = cpu.session.get_session_options()
  progress['phase'] = 'layer_graph'
  model = onnx.load(graph)
  data, extra = layer_graph(model, True, split=split, full=full)
  require(hashlib.sha256(data).hexdigest() == graph_pin, 'Changed trace graph')
  if policy:
    suffix, durations = policy_reference(model, True), []
  if split:
    replay = split_heads(model, full=full)
    if full:
      cpu_pack = gpu_pack = 0.
      times = {'archive': [], 'probe': []}
      counts = {kind: [0] * len(PACK_WIDTHS) for kind in times}
    cpu_local, gpu_local, tails = {}, {}, []
  elif fp32_only:
    weights = affine_weights(model)
    cpu_affine, gpu_affine = {}, {}
  else:
    native, native_meta = layer_graph(onnx.load(original), False)
    require(hashlib.sha256(native).hexdigest() == LAYER_SHAS[0]
            and all(a['shape'] == b['shape'] for a, b in zip(native_meta, extra[:len(NATIVE_TAPS)], strict=True)),
            'Changed trace graph')
  del model
  rows = {key: {} for key in samples}
  cpu_peaks = [] if fp32_only else [[0., 0.] for _ in NATIVE_TAPS]
  gpu_peaks = [[0., 0.] for _ in taps]
  points = []
  progress['phase'] = 'layer_cpu'
  with ExitStack() as stack:
    a = original if fp32_only else stack.enter_context(sealed_file(native))
    b = stack.enter_context(sealed_file(data))
    traced, traced_wide = cpu_references(stack, a, b, progress)
    for key, batch in samples.items():
      for feeds, cpu_out, digest, wide_out in batch:
        x, y = traced.run(feeds), traced_wide.run(feeds)
        layer_row(rows[key], 'wide_control', check_layers(y, extra, np.float32), wide_out)
        if fp32_only:
          repeat = snapshot(x)
          require(repeat.tobytes() == cpu_out.tobytes(), 'Unstable native CPU repeat')
          layer_row(rows[key], 'native_repeat', repeat, cpu_out)
          layer_row(rows[key], 'wide_vs_original', wide_out, cpu_out)
          if split:
            if full:
              cpu_pack = max(cpu_pack, check_assembly(y))
              require(cpu_pack == 0., 'Inconsistent CPU assembly')
            tail = replay(y, cpu_local)
            tails.append(tail)
            layer_row(rows[key], 'cpu_tail_vs_wide', tail, y['outputs'][0])
          else:
            affine_errors(cpu_affine, weights, y)
        else:
          layer_row(rows[key], 'native_control', check_layers(x, native_meta, np.float16), cpu_out)
          layer_errors(cpu_peaks, y, x, NATIVE_TAPS)
        require(model_accuracy.input_digest(feeds) == digest, 'Changed layer input')
        points.append((key, feeds, cpu_out, digest, y))
  del x, y
  if not fp32_only:
    del native
  prefix = 'all_' if full else 'split_' if split else 'fp32_' if fp32_only else ''
  def compact(peaks):
    return [[float(f'{v:.7g}') for v in pair] for pair in peaks]
  report = dict(status=prefix + 'layers_cpu_rejected', cases=8, columns=list(LAYER_COLUMNS), taps=list(taps), rows=rows,
                cpu_runtime=progress['cpu_runtime'], total_cpu_sessions=4, graph_sha256=graph_pin,
                archive_sha256=plan_sha, cpu_delta=compact(cpu_peaks) + [None] * (len(taps) - len(cpu_peaks)),
                engine_built=False, numerical_equivalence_verified=False)
  if split:
    report.update(stages=list(STAGES), cpu_local=split_peaks(cpu_local, full))
    if full:
      report['cpu_pack_max'] = cpu_pack
  elif fp32_only:
    report['cpu_affine_max'] = cpu_affine
  # Cross-precision drift is a measurement, never a control or a pass for numerical equivalence.
  if any(layer_control_changed(row, fp32_only) for row in rows.values()):
    require(not (vision or lines), 'Vision reference control failed')
    return report
  if vision:
    if policy:
      controls, steps, corrected = policy_precision_replay(original, options, samples, progress)
    else:
      controls, corrected = vision_replay(original, options, samples, progress)
      steps = {k: {} for k in controls}
    require(len(corrected) == len(points) == 16 and all(controls[k]['wide_vs_original'] == rows[k]['wide_vs_original']
            for k in rows), 'Vision baseline changed')
    for (key, feeds, _, digest, ref), sample in zip(points, corrected, strict=True):
      require((key, digest) == sample[:2], 'Vision sample order changed')
      if policy:
        require(raw_policy_output(suffix, feeds, ref, digest).tobytes() == ref['outputs'][0].tobytes(), 'Policy control changed')
      else:
        vision_steps(steps[key], 'norm_vs_wide', sample[2], ref['outputs'][0])
    improved = policy_improved(controls, steps) if policy else vision_improved(controls)
    if not improved:
      return vision_report(report, controls, steps, False, policy=policy)
    progress['vision_cpu_only'] = {k: dict(row) for k, row in controls.items()}
  if lines:
    result, images, suffix = line_controls(spec, original, options, samples, points, progress)
    if not lines_ready(result):
      return result
    progress['vision_cpu_only'] = {k: dict(row) for k, row in result['rows'].items()}
    observed = []
  # A failed TensorRT build must not erase completed CPU measurements or imply GPU success.
  progress['layer_cpu_only'] = dict(taps=report['taps'], cpu_delta=report['cpu_delta'],
                                    controls={key: dict(row) for key, row in rows.items()})
  if split:
    progress['layer_cpu_only'].update(stages=list(STAGES), cpu_local=report['cpu_local'])
  elif fp32_only:
    progress['layer_cpu_only']['cpu_affine_max'] = cpu_affine
  progress['phase'] = 'layer_archive'
  require(prepare_engine.digest(plan) == plan_sha, 'Archive changed')
  saved = []
  with layer_engine(plan, checked, pair['candidate']) as archive:
    for key, feeds, cpu_out, digest, ref in points:
      old = plain_sample(archive, feeds)
      repeat = plain_sample(archive, feeds, times=times['archive'] if full else None)
      require(np.array_equal(old, repeat) and model_accuracy.input_digest(feeds) == digest,
              'Unstable archive')
      layer_row(rows[key], 'archive_vs_original', old, cpu_out)
      if full:
        layer_row(rows[key], 'archive_vs_wide', old, ref['outputs'][0])
        head_counts(counts['archive'], old, ref['outputs'][0])
      if vision and not policy:
        layer_row(controls[key], 'archive_vs_norm', old, corrected[len(saved)][2])
      saved.append(old)
  progress['phase'] = 'layer_parse'
  blob = bench_plan(data, trt, build, progress, layers=True, split=split, full=full)
  progress['phase'] = 'layer_compare'
  contract = dict(pair['candidate'], outputs=[*pair['candidate']['outputs'], *extra])
  with sealed_file(blob) as path, layer_engine(path, checked, contract) as engine:
    def read(feeds, durations=None):
      engine.load_inputs(feeds)
      require(set(feeds) == set(engine.inputs) and all(np.array_equal(engine.host_input(k), v) for k, v in feeds.items()),
              'Layer input mismatch')
      result = timed_inference(engine, durations)
      check_layers(result, extra, np.float32)
      return result
    for idx, ((key, feeds, cpu_out, digest, ref), old) in enumerate(zip(points, saved, strict=True)):
      first = {k: v.copy() for k, v in read(feeds).items()}
      second = read(feeds, times['probe'] if full else None)
      require(all(np.array_equal(first[k], second[k]) for k in first) and model_accuracy.input_digest(feeds) == digest,
              'Unstable layer replay')
      layer_errors(gpu_peaks, first, ref, taps)
      if split:
        if full:
          gpu_pack = max(gpu_pack, check_assembly(first))
          head_counts(counts['probe'], first['outputs'][0], ref['outputs'][0])
        candidate = replay(first, gpu_local)
        for label, target in zip(SPLIT_PAIRS[1:], (first['outputs'][0], old, tails[idx], cpu_out), strict=True):
          layer_row(rows[key], label, candidate, target)
      elif fp32_only:
        affine_errors(gpu_affine, weights, first)
      out = first['outputs'][0]
      if lines:
        observed.append((out.copy(), first['vision/relu_9'].copy()))
      if vision:
        if policy:
          start = time.perf_counter_ns()
          hybrid = raw_policy_output(suffix, feeds, first, digest)
          durations.append((time.perf_counter_ns() - start) * 1e-6)
          require(raw_policy_output(suffix, feeds, second, digest).tobytes() == hybrid.tobytes(), 'Unstable policy suffix')
          layer_row(controls[key], 'probe_vs_bridge', out, corrected[idx][2])
          layer_row(controls[key], 'hybrid_vs_wide', hybrid, ref['outputs'][0])
          layer_row(controls[key], 'hybrid_vs_original', hybrid, cpu_out)
          vision_steps(steps[key], 'probe_vs_bridge', out, corrected[idx][2])
          vision_steps(steps[key], 'hybrid_vs_wide', hybrid, ref['outputs'][0])
        layer_row(controls[key], 'probe_vs_norm', out, corrected[idx][-1])
        vision_steps(steps[key], 'probe_vs_norm', out, corrected[idx][-1])
        vision_steps(steps[key], 'probe_vs_wide', out, ref['outputs'][0])
      for label, target in zip(LAYER_PAIRS[3:], (cpu_out, old, ref['outputs'][0]), strict=True):
        layer_row(rows[key], label, out, target)
  if split:
    report['gpu_local'] = split_peaks(gpu_local, full)
    if full:
      report.update(gpu_pack_max=gpu_pack, head_over=counts, sync_ms={k: timing_summary(v) for k, v in times.items()})
  elif fp32_only:
    report['gpu_affine_max'] = gpu_affine
  report.update(status=prefix + 'layers_measured', engine_built=True, plan_sha256=hashlib.sha256(blob).hexdigest(),
                gpu_delta=compact(gpu_peaks))
  if lines:
    verify_layers(report, full=True)
    return line_finish(result, images, suffix, observed, points, report, progress)
  if vision:
    verify_layers(report, full=True)
    return vision_report(report, controls, steps, True, policy=policy, durations=durations if policy else None)
  return report


def layer_control_changed(row, fp32_only):
  if fp32_only:
    return any(row['wide_control'][1:]) or any(row['native_repeat'][1:])
  return bool(row['wide_control'][0] or row['native_control'][0])


def valid_peak(v):
  return type(v) in (float, int) and math.isfinite(v) and v >= 0


def check_layer_row(values, *, cases=8):
  require(isinstance(values, list) and len(values) == 6 and all(valid_peak(v) and v <= 131008 for v in values[1:]),
          'Invalid layer peaks')
  counts = [n for n, v in zip((117, 947, 512, 990, 10), values[1:], strict=True) if v > LIMIT]
  require(type(values[0]) is int and len(counts) <= values[0] <= cases * sum(counts), 'Invalid layer counts')


def verify_layers(result, *, fp32_only=False, split=False, full=False):
  split = split or full
  fp32_only = fp32_only or split
  taps = ROOTS if split else TAPS
  valid = valid_peak
  prefix = 'all_' if full else 'split_' if split else 'fp32_' if fp32_only else ''
  built = result.get('status') == prefix + 'layers_measured'
  require((built or result.get('status') == prefix + 'layers_cpu_rejected') and result.get('engine_built') is built
          and result.get('numerical_equivalence_verified') is False and result.get('cases') == 8
          and result.get('total_cpu_sessions') == 4 and result.get('cpu_runtime', {}).get('cpu_sessions') == 2
          and result.get('graph_sha256') == (ALL_SHA if full else SPLIT_SHA if split else LAYER_SHAS[1]) and result.get('archive_sha256') == FP32_SHA
          and result.get('columns') == list(LAYER_COLUMNS) and result.get('taps') == list(taps)
          and set(result.get('rows', {})) == set(L2_BASELINES), 'Incomplete layer report')
  digest = result.get('plan_sha256')
  require((built and isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest))
          or (not built and 'plan_sha256' not in result and 'gpu_delta' not in result), 'Invalid trace plan')
  if split:
    require(result.get('stages') == list(STAGES), 'Invalid head stages')
  else:
    require('stages' not in result, 'Unexpected head stages')
  if not full:
    require(not {'sync_ms', 'head_over', 'cpu_pack_max', 'gpu_pack_max'}.intersection(result), 'Unexpected full report')
  for key in (() if full else ('cpu_local', 'gpu_local')):
    if split and (built or key == 'cpu_local'):
      peaks = result.get(key)
      require(isinstance(peaks, list) and len(peaks) == len(BRANCHES)
              and all(isinstance(row, list) and len(row) == len(branch) and all(valid(v) for v in row)
                      for branch, row in zip(BRANCHES, peaks, strict=True)), 'Invalid local replay')
    else:
      require(key not in result, 'Unexpected local replay')
  for key in ('cpu_affine_max', 'gpu_affine_max'):
    if not split and fp32_only and (built or key == 'cpu_affine_max'):
      peaks = result.get(key)
      require(isinstance(peaks, dict) and set(peaks) == {target for _, target in AFFINE_TAPS}
              and all(valid(v) for v in peaks.values()), 'Invalid affine errors')
    else:
      require(key not in result, 'Unexpected affine errors')
  for key in (('cpu_delta', 'gpu_delta') if built else ('cpu_delta',)):
    values = result.get(key)
    require(isinstance(values, list) and len(values) == len(taps), 'Invalid layer count')
    for name, p in zip(taps, values, strict=True):
      if key == 'cpu_delta' and (fp32_only or name not in NATIVE_TAPS):
        require(p is None, 'Unobserved native tensor')
      else:
        require(isinstance(p, list) and len(p) == 2 and all(valid(v) for v in p) and p[1] <= p[0], 'Invalid layer errors')
  changed = False
  for row in result['rows'].values():
    controls = ('native_repeat', 'wide_control', 'wide_vs_original') if fp32_only else LAYER_PAIRS[:2]
    if split:
      controls += SPLIT_PAIRS if built else SPLIT_PAIRS[:1]
    if full and built:
      controls += ('archive_vs_wide',)
    require(set(row) == set(controls + (LAYER_PAIRS[2:] if built else ())), 'Missing layer control')
    for values in row.values():
      check_layer_row(values)
    if split:
      require(row['cpu_tail_vs_wide'][3] == 0, 'Changed CPU hidden state')
      if built:
        for lhs, rhs in zip(SPLIT_PAIRS[1:], (None, 'probe_vs_archive', 'probe_vs_wide', 'probe_vs_original'), strict=True):
          require(row[lhs][3] == (row[rhs][3] if rhs else 0), 'Changed GPU hidden state')
    if fp32_only:
      require(not any(row['native_repeat']), 'Unstable native CPU repeat')
    changed |= layer_control_changed(row, fp32_only)
  require(changed != built, 'Invalid layer CPU gate')
  if full:
    verify_all_heads(result, built, valid)
  return result


CPU_TRACE = 'cpu_precision'
CPU_CONV = ('native_vs_fp64', 'wide_vs_fp64', 'input_effect_fp64')


def cpu_execution_graph(original, options, samples):
  """Inspect ORT's actual cast placement. Adding FP16 outputs before ORT planning changed the baseline."""
  import onnx
  import onnxruntime as ort
  from openpilot.tools.jetson import model_accuracy
  require(ort.__version__ == '1.23.2' and options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
          'Unexpected CPU reference runtime')
  with os.fdopen(os.memfd_create('nexo-cpu', os.MFD_CLOEXEC), 'rb') as stream:
    path = Path(f'/proc/self/fd/{stream.fileno()}')
    options.optimized_model_filepath = str(path)
    session = ort.InferenceSession(str(original), sess_options=options, providers=['CPUExecutionProvider'])
    require(session.get_providers() == ['CPUExecutionProvider'], 'Expected CPU-only export')
    for batch in samples.values():
      for feeds, cpu, digest, _ in batch:
        outputs = snapshot({'outputs': session.run(['outputs'], feeds)[0]})
        require(outputs.tobytes() == cpu.tobytes() and model_accuracy.input_digest(feeds) == digest, 'CPU export changed reference')
    del session
    require(0 < path.stat().st_size <= 128 << 20, 'Invalid CPU export size')
    model = onnx.load(path, load_external_data=False)
    require(not any(v.external_data for v in model.graph.initializer), 'External CPU weights')
    return model


def cpu_observers(model, extra):
  import onnx
  from jetlink.onnx_patch import _static_info
  nodes = {v: n for n in model.graph.node for v in n.output}
  require([v.name for v in model.graph.output] == ['outputs'] and [v['name'] for v in extra] == list(CPU_TAPS), 'CPU trace contract')
  names = []
  for key in CPU_TAPS:
    # ORT may retain both a promoted operator output and its downcast. Observe the producer.
    promoted = 'InsertedPrecisionFreeCast_' + key
    names.append(promoted if promoted in nodes and nodes[promoted].op_type != 'Cast' else key)
  require(all(name in nodes for name in names), 'Missing CPU execution operand')
  conv = nodes[names[1]]
  require(conv.op_type == 'Conv' and conv.input[0] in (CPU_TAPS[0], 'InsertedPrecisionFreeCast_' + CPU_TAPS[0]), 'Unexpected Conv input')
  names[0] = conv.input[0]
  dims, types = _static_info(model, set(names))
  bits = []
  for name, item in zip(names, extra, strict=True):
    require(name in nodes and dims.get(name) == tuple(item['shape']) and types.get(name) in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16),
            'Unexpected CPU operand: ' + name)
    bits.append(32 if types[name] == onnx.TensorProto.FLOAT else 16)
    model.graph.output.append(onnx.helper.make_tensor_value_info(name, types[name], dims[name]))
  return model.SerializeToString(), names, bits


def first_conv(model):
  """Independent FP64 evaluation of every position in the first convolution with the observed input."""
  import numpy as np
  import onnx
  node, = (n for n in model.graph.node if CPU_TAPS[1] in n.output)
  attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
  require(node.op_type == 'Conv' and node.input[0] == CPU_TAPS[0] and attrs == dict(group=1, pads=[1]*4, strides=[2, 2],
          dilations=[1, 1], auto_pad=b'NOTSET'), 'Changed stem convolution')
  weights = {p.name: p for p in model.graph.initializer}
  w, b = (onnx.numpy_helper.to_array(weights[k]).astype(np.float64) for k in node.input[1:])
  require(w.shape == (64, 24, 3, 3) and b.shape == (64,), 'Changed stem weights')

  def evaluate(data):
    require(data.shape == (1, 24, 128, 256), 'Changed stem shape')
    padded = np.pad(data[0].astype(np.float64), ((0, 0), (1, 1), (1, 1)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
    cols = patches.transpose(0, 3, 4, 1, 2).reshape(216, -1)
    result = (w.reshape(64, 216) @ cols + b[:, None]).reshape(1, 64, 64, 128)
    require(np.isfinite(result).all(), 'Invalid stem replay')
    return result
  return evaluate


def cpu_trace_trial(spec, contract, original, graph, progress):
  from contextlib import ExitStack
  import numpy as np
  import onnx
  from openpilot.tools.jetson import model_accuracy, onnx_contract
  with ExitStack() as stack:
    cpu, wide = cpu_references(stack, original, graph, progress)
    samples, _ = l2_references(spec, contract, cpu, wide, keep_candidate=True)
    options = cpu.session.get_session_options()
  progress['phase'] = 'cpu_execution_graph'
  model = onnx.load(graph)
  data, extra = layer_graph(model, True, cpu_trace=True)
  require(hashlib.sha256(data).hexdigest() == CPU_TRACE_SHA, 'Changed FP32 control')
  replay = first_conv(model)
  del model
  native, names, bits = cpu_observers(cpu_execution_graph(original, options, samples), extra)
  rows = {key: {} for key in samples}
  report = dict(status='cpu_trace_rejected', engine_built=False, numerical_equivalence_verified=False, cases=8,
                columns=list(LAYER_COLUMNS), rows=rows, total_cpu_sessions=5, taps=list(CPU_TAPS), native_bits=bits,
                observed_sha256=hashlib.sha256(native).hexdigest(), graph_sha256=CPU_TRACE_SHA)
  peaks = [[0., 0.] for _ in CPU_TAPS]
  errors = dict.fromkeys(CPU_CONV, 0.)
  with ExitStack() as stack:
    traced, traced_wide = cpu_references(stack, stack.enter_context(sealed_file(native)), stack.enter_context(sealed_file(data)), progress)
    report['cpu_runtime'] = progress['cpu_runtime']
    progress['phase'] = 'cpu_trace_control'
    shapes = {'outputs': (1, 2576), **{k: v['shape'] for k, v in zip(names, extra, strict=True)}}
    types = {'outputs': np.float16, **{k: np.float16 if v == 16 else np.float32 for k, v in zip(names, bits, strict=True)}}
    for key, batch in samples.items():
      for feeds, cpu_out, digest, wide_out in batch:
        x, y = traced.run(feeds), traced_wide.run(feeds)
        require(model_accuracy.input_digest(feeds) == digest, 'Changed CPU trace inputs')
        onnx_contract.validate_outputs(x, shapes, types)
        check_layers(y, extra, np.float32)
        layer_row(rows[key], 'native_control', x['outputs'][0], cpu_out)
        layer_row(rows[key], 'wide_control', y['outputs'][0], wide_out)
        layer_row(rows[key], 'wide_vs_original', wide_out, cpu_out)
        if x['outputs'].tobytes() != cpu_out.tobytes() or y['outputs'].tobytes() != wide_out.tobytes():
          require(not (np.array_equal(x['outputs'][0], cpu_out) and np.array_equal(y['outputs'][0], wide_out)),
                  'Changed signed zero in CPU control')
          continue
        observed = {tap: x[name] for tap, name in zip(CPU_TAPS, names, strict=True)}
        layer_errors(peaks, observed, y, CPU_TAPS)
        a, b = replay(observed[CPU_TAPS[0]]), replay(y[CPU_TAPS[0]])
        for label, delta in zip(CPU_CONV, (a - observed[CPU_TAPS[1]], b - y[CPU_TAPS[1]], a - b), strict=True):
          errors[label] = max(errors[label], float(np.max(np.abs(delta))))
  if not any(any(row[k]) for row in rows.values() for k in ('native_control', 'wide_control')):
    report.update(status='cpu_trace_measured', first_conv_max=errors, cpu_delta=peaks)
  return report


GROUP_BIAS = 'group_bias'
CPU_MODES = (CPU_TRACE, GROUP_BIAS)
# Reverse graph order allows insertions without disturbing earlier nodes.
GROUPS = (('vision/add_9', 'vision/conv2d_47', 256), ('vision/add_3', 'vision/conv2d_21', 128),
          ('vision/add_1', 'vision/conv2d_11', 64))
GROUP_HASHES = ('bfc073ad02a1751251e51a9d9dc67ec29868303c8366ca39463c36900359fb60',
                'f4c28729e79dcf81378d8404b4cfad33b5ae49a5d9bba29e787925de5fca2c91')
BIAS_CHECKS = ('original_vs_repeated', 'original_vs_declared', 'expanded_vs_declared')


def group_graph(model, expand):
  """On a private ORT graph only, give each output its own input channel and unchanged kernel and bias."""
  import copy
  import numpy as np
  import onnx
  graph = copy.deepcopy(model) if expand else model
  g = graph.graph
  positions = {y: i for i, n in enumerate(g.node) for y in n.output}
  require([v.name for v in g.output] == ['outputs'], 'Unexpected group output')
  for source, target, channels in GROUPS:
    i = positions[target]
    n = g.node[i]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    require(n.op_type == 'Conv' and not n.domain and len(n.input) == 3 and n.input[0] == source
            and attrs == dict(group=channels, pads=[3]*4, auto_pad=b'NOTSET', strides=[2, 2], dilations=[1, 1]),
            'Unexpected group convolution: ' + target)
    if expand:
      prefix = target + '_expand'
      index = prefix + '_index'
      g.initializer.append(onnx.numpy_helper.from_array(np.repeat(np.arange(channels, dtype=np.int64), 2), index))
      next(a for a in n.attribute if a.name == 'group').i = 2 * channels
      n.input[0] = prefix
      g.node.insert(i, onnx.helper.make_node('Gather', [source, index], [prefix], axis=1))
  info = {v.name: v for v in onnx.shape_inference.infer_shapes(graph).graph.value_info}
  shapes = {'outputs': (1, 2576)}
  for source, target, channels in GROUPS:
    for key, c in ((source, channels), (target, 2 * channels)):
      tt = info[key].type.tensor_type
      shapes[key] = (1, c, 2048 // c, 4096 // c)
      require(tt.elem_type == onnx.TensorProto.FLOAT16 and tuple(d.dim_value for d in tt.shape.dim) == shapes[key],
              'Unexpected ARM FP16 tensor: ' + key)
      g.output.append(info[key])
  onnx.checker.check_model(graph, full_check=True)
  data = graph.SerializeToString()
  require(hashlib.sha256(data).hexdigest() == GROUP_HASHES[int(expand)], 'Changed ARM execution graph')
  return data, shapes


def group_replay(x, weight, bias):
  """Replay bias-first 7x7 FMA, rounding once per tap to half. Inputs are the actual FP16 operands."""
  import numpy as np
  c = x.shape[1]
  require(x.shape == (1, c, 2048 // c, 4096 // c) and weight.shape == (2*c, 1, 7, 7) and bias.shape == (2*c,)
          and all(v.dtype == np.float16 and np.isfinite(v).all() for v in (x, weight, bias)), 'Invalid group operands')
  padded = np.pad(x[0].astype(np.float64), ((0, 0), (3, 3), (3, 3)))[:, None]
  w = weight.reshape(c, 2, 7, 7).astype(np.float64)
  y = bias.reshape(c, 2, 1, 1).astype(np.float64)
  with np.errstate(over='raise', invalid='raise'):
    for row in range(7):
      for col in range(7):
        patch = padded[:, :, row:row+x.shape[2]:2, col:col+x.shape[3]:2]
        y = (y + patch * w[:, :, row, col, None, None]).astype(np.float16).astype(np.float64)
  return y.reshape(1, 2*c, x.shape[2]//2, x.shape[3]//2)


def group_errors(checks, weights, native, expanded):
  import numpy as np
  for source, target, channels in GROUPS:
    w, b = weights[target]
    repeated = np.tile(b[:2], channels)
    for label, values, offset in zip(BIAS_CHECKS, (native, native, expanded), (repeated, b, b), strict=True):
      delta = np.abs(group_replay(values[source], w, offset) - values[target])
      stat = checks[target][label]
      stat[0] += int(np.count_nonzero(delta))
      stat[1] = max(stat[1], float(delta.max()))


def group_trial(spec, contract, original, graph, progress):
  from contextlib import ExitStack
  import numpy as np
  import onnx
  from openpilot.tools.jetson import model_accuracy, onnx_contract
  with ExitStack() as stack:
    cpu, wide = cpu_references(stack, original, graph, progress)
    samples, _ = l2_references(spec, contract, cpu, wide, keep_candidate=True)
    options = cpu.session.get_session_options()
  progress['phase'] = 'group_graph'
  model = cpu_execution_graph(original, options, samples)
  expanded, shapes = group_graph(model, True)
  control, meta = group_graph(model, False)
  require(meta == shapes, 'Group trace shapes changed')
  params = {v.name: v for v in model.graph.initializer}
  nodes = {v: n for n in model.graph.node for v in n.output}
  weights = {k: tuple(onnx.numpy_helper.to_array(params[v]).copy() for v in nodes[k].input[1:]) for _, k, _ in GROUPS}
  del nodes, params, model
  checks = {k: {label: [0, 0.] for label in BIAS_CHECKS} for _, k, _ in GROUPS}
  rows = {key: {} for key in samples}
  with ExitStack() as stack:
    a, b = cpu_references(stack, stack.enter_context(sealed_file(control)), stack.enter_context(sealed_file(expanded)), progress)
    progress['phase'] = 'group_compare'
    for key, batch in samples.items():
      for feeds, baseline, digest, wide_out in batch:
        native, trial = a.run(feeds), b.run(feeds)
        for v in (native, trial):
          onnx_contract.validate_outputs(v, shapes, dict.fromkeys(shapes, np.float16))
        require(native['outputs'].tobytes() == baseline.tobytes(), 'Group instrumentation changed reference')
        require(native[GROUPS[-1][0]].tobytes() == trial[GROUPS[-1][0]].tobytes(), 'Group entry changed')
        require(model_accuracy.input_digest(feeds) == digest, 'Changed group inputs')
        group_errors(checks, weights, native, trial)
        layer_row(rows[key], 'wide_vs_original', wide_out, baseline)
        layer_row(rows[key], 'expanded_vs_original', trial['outputs'][0], baseline)
        layer_row(rows[key], 'expanded_vs_wide', trial['outputs'][0], wide_out)
  return dict(status='group_bias_measured', engine_built=False, numerical_equivalence_verified=False, cases=8,
              columns=list(LAYER_COLUMNS), rows=rows, total_cpu_sessions=5, cpu_runtime=progress['cpu_runtime'],
              graph_hashes=list(GROUP_HASHES), group_checks=checks)


def l2_plan(data, trt, build, progress):
  return bench_plan(data, trt, build, progress, layers=False)


def bench_plan(data, trt, build, progress, *, layers, split=False, full=False, pooled=False, cadence=False):
  from openpilot.tools.jetson.nexo_n16_trt_memory import _BoundedBuilder
  require((not split or layers) and (not full or split), 'Split requires layer profile')
  require(not pooled or (layers and not split), 'Invalid pooled profile')
  require(not cadence or pooled, 'Invalid cadence profile')
  pin = STAGE_SHA if cadence else POOL_SHA if pooled else ALL_SHA if full else SPLIT_SHA if split else LAYER_SHAS[1] if layers else L2_SHA
  require(hashlib.sha256(data).hexdigest() == pin and trt.__version__ == '10.3.0' and build.network_flags() == 0,
          'Unexpected parser input or runtime')
  logger = trt.Logger(trt.Logger.WARNING)
  trt.init_libnvinfer_plugins(logger, '')
  builder = _BoundedBuilder(trt.Builder(logger), trt, 1024 << 20)
  network = builder.create_network(build.network_flags())
  parser = trt.OnnxParser(network, logger)
  require(parser.parse(data), 'TensorRT parse failed')
  config = builder.create_builder_config()
  build.configure_precision(config, not layers)
  if layers:
    config.clear_flag(trt.BuilderFlag.TF32)
    require(not config.get_flag(trt.BuilderFlag.TF32), 'TF32 active')
  level = 3 if layers else 5
  config.builder_optimization_level = level
  pool = trt.MemoryPoolType.WORKSPACE
  config.set_memory_pool_limit(pool, 2510951219)
  require(config.get_flag(trt.BuilderFlag.FP16) == (not layers) and config.builder_optimization_level == level
          and config.get_memory_pool_limit(pool) == 2510951219, 'Builder profile rejected')
  if not layers:
    progress['phase'] = 'l2_precision'
    constrain_l2(network, config, trt)
  progress['phase'] = 'layer_build' if layers else 'l2_build'
  plan = builder.build_serialized_network(network, config)
  require(plan is not None, 'TensorRT build failed')
  progress['engine_built'] = True
  require(0 < memoryview(plan).nbytes <= 256 << 20, 'Unexpected plan size')
  return bytes(plan)


def l2_references(spec, contract, original, adapted, *, keep_candidate=False):
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  samples = {}
  errors = {}
  for key, pulse, pin in (('stress', 0, INPUTS_SHA), ('edge', 2, EDGE_SHA)):
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    samples[key] = []
    for i in range(8):
      feeds = pulse_controls(spec, accuracy.feeds_for_case(contract, i), i)[pulse]
      digest = accuracy.input_digest(feeds)
      cpu = snapshot(original.run(feeds))
      wide = snapshot(adapted.run(feeds))
      require(accuracy.input_digest(feeds) == digest, 'Modified L2 input')
      inputs.update(digest.encode())
      outputs.update(cpu.tobytes())
      errors[key] = max(errors.get(key, 0.), float(np.max(np.abs(cpu.astype(np.float64) - wide))))
      samples[key].append((feeds, cpu, digest, wide) if keep_candidate else (feeds, cpu, digest))
    require(inputs.hexdigest() == pin and outputs.hexdigest() == L2_BASELINES[key], 'Changed Jetson baseline: ' + key)
  return samples, errors


def l2_measure(engine, samples):
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  groups = {'direct': (0, 117), 'normalized': (117, 1064), 'hidden': (1064, 1576),
            'plan': (1576, 2566), 'desire_pad': (2566, 2576)}
  rows = {}
  for key, batch in samples.items():
    row = rows[key] = dict(over_limit=0, gpu_l2=[], case_max=[])
    for feeds, cpu, digest in batch:
      gpu = plain_sample(engine, feeds)
      require(np.array_equal(gpu, plain_sample(engine, feeds)) and accuracy.input_digest(feeds) == digest,
              'Unstable L2 replay or input')
      delta = np.abs(gpu.astype(np.float64) - cpu)
      row['gpu_l2'].append(round(float(np.linalg.norm(gpu[1064:1576].astype(np.float64))), 7))
      row['case_max'].append(float(delta.max()))
      row['over_limit'] += int(np.count_nonzero(delta > LIMIT))
      for name, (lo, hi) in groups.items():
        row[name] = max(row.get(name, 0.), float(delta[lo:hi].max()))
  return rows


def l2_trial(spec, pair, original, data, trt, build, checked, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import engine_candidates, trt_observation
  require(hashlib.sha256(data).hexdigest() == L2_SHA, 'Unexpected L2 candidate hash')
  progress['engine_built'] = False
  with ExitStack() as stack:
    graph = stack.enter_context(sealed_file(data))
    cpu, adapted = cpu_references(stack, original, graph, progress)
    progress['phase'] = 'l2_cpu'
    samples, errors = l2_references(spec, pair['original'], cpu, adapted)
  report = dict(status='l2_cpu_rejected', cases=8, cpu_max=errors, graph_sha256=L2_SHA, cpu_runtime=progress['cpu_runtime'],
                numerical_equivalence_verified=False, engine_built=False)
  if max(errors.values()) > LIMIT:
    return report
  progress['phase'] = 'l2_parse'
  plan = l2_plan(data, trt, build, progress)
  progress['phase'] = 'l2_load'
  with ExitStack() as stack:
    path = stack.enter_context(sealed_file(plan))
    gpu = checked(str(path))
    stack.callback(trt_observation.verify_cleanup, gpu)
    stack.callback(gpu.close)
    engine_candidates.check_bindings(gpu, pair['candidate'])
    progress['phase'] = 'l2_comparison'
    rows = l2_measure(gpu, samples)
    progress['phase'] = 'l2_cleanup'
  report.update(status='l2_measured', engine_built=True, plan_sha256=hashlib.sha256(plan).hexdigest(), rows=rows)
  return report


def validate(release, progress, name=TRIAL, expected=None, *, trace=False):
  from contextlib import ExitStack
  from openpilot.tools.jetson import engine_candidates, onnx_contract, prepare_engine, trt_observation
  progress['phase'] = 'archived_plan'
  identity = artifacts(ROOT, name)
  require(identity == expected if expected is not None else name == TRIAL, 'Experiment identity changed')
  graph, plan, graph_sha, plan_sha = identity
  progress['phase'] = 'native_model'
  import onnx
  from openpilot.tools.jetson.onnx_inputs import adapt
  from jetlink.spec import spec_from_onnx
  original = release / prepare_engine.MODEL
  marker = engine_candidates.read_json(release / 'NEXO_RUNTIME.json')
  require(prepare_engine.digest(original) == MODEL, 'Installed model mismatch')
  spec = spec_from_onnx(str(original), frame_skip=4)
  require(spec.to_dict() == marker['model'] and spec.output_slices['hidden_state'] == slice(1064, 1576)
          and spec.packed_nelem == 524 and spec.feat_dim == 512, 'Native contract mismatch')
  expected_graph = adapt(onnx.load(original))
  # Preserve the original policy for both hybrid runs. fp32_compute makes a deep copy.
  policy_graph = expected_graph if trace in (HYBRID, HEADS) else None
  if name == FP32:
    from openpilot.tools.jetson.engine_experiments import fp32_compute
    expected_graph = fp32_compute(expected_graph)
  require(hashlib.sha256(expected_graph.SerializeToString()).hexdigest() == graph_sha, 'Unexpected experiment graph')
  if trace == L2:
    require(name == TRIAL and plan_sha == LEVEL5_SHA, 'Expected retained level 5 baseline')
    progress['phase'] = 'l2_graph'
    data = l2_graph(expected_graph)
  elif trace in (*LAYER_MODES, *CPU_MODES):
    require(name == FP32 and plan_sha == FP32_SHA, 'Unexpected layer profile')
  elif trace:
    progress['phase'] = 'policy_reference'
    before = sys.path.copy()
    try:
      if trace == HEADS:
        require(name == FP32 and plan_sha == FP32_SHA, 'Unexpected head profile')
        progress['phase'] = 'head_reference'
        replay = head_reference(policy_graph, False), head_reference(expected_graph, True)
      else:
        replay = policy_reference(policy_graph, False) if trace == HYBRID else policy_reference(expected_graph, name == FP32)
    finally:
      sys.path[:] = before
  del expected_graph, policy_graph
  pair = onnx_contract.verify_pair(original, graph, MODEL, graph_sha)
  if trace in CPU_MODES:
    trial = group_trial if trace == GROUP_BIAS else cpu_trace_trial
    result = trial(spec, pair['original'], original, graph, progress)
    require(artifacts(ROOT, name) == identity and prepare_engine.digest(original) == MODEL, 'CPU baseline changed')
    return result
  progress['phase'] = 'abi'
  import tensorrt as trt
  from jetlink.server.backends.trt import engine, build
  prepare_engine.runtime_preflight(marker, sys.version_info[:2], platform.machine(), trt.__version__)
  require(build.device_tag() == 'Orin-sm87', 'Device mismatch')
  checked = trt_observation.engine_class(engine)
  if trace in (POOL, CADENCE, USB):
    args = spec, original, pair['original'], identity, engine, build, progress
    result = pool_trial(*args) if trace == POOL else cadence_trial(*args, usb=trace == USB)
    require(artifacts(ROOT, name) == identity and prepare_engine.digest(original) == MODEL, 'Pool baseline changed')
    return result
  if trace in LAYER_MODES:
    result = layer_trial(spec, pair, original, identity, trt, build, checked, progress,
                         fp32_only=trace == FP32_LAYERS, split=trace == SPLIT, full=trace == ALL_HEADS,
                         vision=trace == VISION, policy=trace == POLICY_PRECISION, lines=trace == LINES)
    require(artifacts(ROOT, name) == identity and prepare_engine.digest(original) == MODEL, 'Layer baseline changed')
    return result
  if trace == L2:
    result = l2_trial(spec, pair, original, data, trt, build, checked, progress)
    require(artifacts(ROOT, name) == identity and prepare_engine.digest(original) == MODEL, 'Baseline changed during L2 trial')
    return result
  with ExitStack() as stack:
    cpu, adapted = cpu_references(stack, original, graph, progress)
    progress['phase'] = 'gpu_load'
    require(prepare_engine.digest(plan) == plan_sha, 'Plan changed')
    gpu = checked(str(plan))
    stack.callback(trt_observation.verify_cleanup, gpu)
    stack.callback(gpu.close)
    engine_candidates.check_bindings(gpu, pair['candidate'])
    progress['phase'] = 'comparison'
    if trace == HEADS:
      progress['phase'] = HEADS
      result, samples = head_cases(spec, gpu, cpu, adapted, pair['original'], replay), None
    elif trace == HYBRID:
      progress['phase'] = HYBRID
      result, samples = hybrid_cases(spec, gpu, cpu, adapted, pair['original'], replay)
    elif trace:
      progress['phase'] = 'policy_trace'
      result, samples = trace_cases(spec, gpu, cpu, adapted, pair['original'], replay)
    elif expected is None:
      result = screen(spec, gpu, cpu, adapted, pair['original'])
    else:
      samples = precision_samples(gpu, cpu, adapted, pair['original'])
      result = dict(plan_sha256=plan_sha, graph_sha256=graph_sha, graph_captured=gpu.graph_exec is not None)
    progress['phase'] = 'cleanup'
  require(artifacts(ROOT, name) == identity and prepare_engine.digest(original) == MODEL, 'Artifact changed during validation')
  if expected is not None:
    return result, samples
  return dict(result, plan_sha256=plan_sha, adapter_sha256=graph_sha, cpu_runtime=progress['cpu_runtime'])


def failure(exc, phase):
  message = str(exc)[:200] if isinstance(exc, (ValueError, RuntimeError, ModuleNotFoundError)) else type(exc).__name__
  return dict(status='aborted', phase=phase, error=message)


def worker(parent, release, out, compare):
  from openpilot.tools.jetson.nexo_n16_candidate_supervisor import child_session
  child_session(parent)
  global USB_READY
  if compare == USB:
    USB_READY = os.dup(1)
  os.dup2(2, 1)  # Preserve the SSH JSON channel even if a native library writes stdout.
  os.nice(5)
  os.environ.update(CUDA_CACHE_DISABLE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
  progress = {'phase': 'imports'}
  try:
    if compare in (*LAYER_MODES, *CPU_MODES):
      report = validate(release, progress, FP32, artifacts(ROOT, FP32), trace=compare)
    elif compare == HEADS:
      report = trace_heads(release, progress)
    elif compare == L2:
      report = validate(release, progress, trace=L2)
    elif compare in (TRACE, HYBRID):
      report = trace_policy(release, progress, hybrid=compare == HYBRID)
    else:
      report = compare_precision(release, progress) if compare else validate(release, progress)
  except Exception as exc:
    report = failure(exc, progress['phase'])
    if compare in (L2, *CPU_MODES, *LAYER_MODES):
      report['engine_built'] = progress.get('engine_built', False)
    if compare in (VISION, POLICY_PRECISION, LINES) and 'vision_cpu_only' in progress:
      report.update(vision_cpu_only=progress['vision_cpu_only'], numerical_equivalence_verified=False)
    elif compare in LAYER_MODES and 'layer_cpu_only' in progress:
      report.update(layer_cpu_only=progress['layer_cpu_only'], numerical_equivalence_verified=False)
    if 'cpu_runtime' in progress:
      report['cpu_runtime'] = progress['cpu_runtime']
    if 'profile' in progress:
      report['profile'] = progress['profile']
  payload = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
  require(len(payload) <= 4092, 'Oversized worker report')
  out.send_bytes(payload)


def reverse_offroad(live_port=None):
  """Use the same Jetson-local identity as the NEXO display bench, without saving diagnostics."""
  from openpilot.tools.jetson import ssh_preflight
  identity = ROOT / 'cache/nexo-ai-ssh/id_ed25519'
  require(identity.resolve() == identity and identity.is_file(), 'Reverse Offroad check: missing or linked bench identity')
  reply = ssh_preflight.probe('comma@192.168.100.127', str(identity), live_port=live_port)
  require(reply.get('ok') is True, 'Reverse Offroad check: ' + str(reply.get('code')))
  require(reply.get('offroad_allowed') is True, 'Reverse Offroad check: Offroad or AI state denied')
  port = reply['client']['port'] if live_port is None else live_port
  require(type(port) is int and 1 <= port <= 65535, 'Invalid reverse SSH port')
  return port


# Bound the read-only preflight separately from the 480 s TensorRT supervisor.
HEADROOM_LIMIT_S = 120
MEMORY_FIELDS = ('MemAvailable', 'MemTotal', 'MemFree', 'AnonPages', 'Shmem', 'Cached', 'SReclaimable',
                 'SUnreclaim', 'Unevictable', 'CmaTotal', 'CmaFree', 'SwapTotal', 'SwapFree')


def take_research_lock(lock):
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError as exc:
    raise RuntimeError('Other research active') from exc


def line_memory_snapshot():
  # These views can overlap. Never add them to the Linux admission sample.
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
  fields = MEMORY_FIELDS + ('NvMapMemUsed', 'NvMapMemFree', 'Slab', 'KernelStack', 'PageTables', 'Mlocked',
                            'VmallocUsed', 'Dirty', 'Writeback', 'Buffers')
  memory = meminfo_bytes(fields=fields)
  row = dict(host={k + '_bytes': memory.get(k + '_bytes') for k in fields},
             page_size_bytes=os.sysconf('SC_PAGE_SIZE'), root_cause_confirmed=False)
  try:
    from openpilot.tools.jetson import nexo_n16_driver_trace as driver
    driver.observe_nvmap(row)
    row['dma'] = driver.dma_inventory()
  except (ImportError, AttributeError, OSError, ValueError):
    row['driver_observation'] = 'unavailable'
  return row


def wait_for_all_heads(supervisor, lock, port, unchanged, disk_ok, evidence, *, immediate=False):
  """Wait once, without reserving the shared research lock or starting any worker."""
  initial = supervisor.available()
  target = supervisor.START_MIN
  evidence.update(initial_available_bytes=initial, start_reserve_bytes=target, runtime_floor_bytes=supervisor.RUNTIME_FLOOR,
                  shortfall_bytes=max(0, target - initial), elapsed_s=0, status='ready')
  if initial >= target:
    return
  evidence['status'] = 'blocked_memory_runtime_floor'
  require(initial >= supervisor.RUNTIME_FLOOR, 'Below existing runtime memory floor')
  if immediate:
    evidence.update(status='blocked_memory_start_reserve', wait_budget_s=0, samples=1)
    raise RuntimeError(evidence['status'])
  evidence['status'] = 'waiting'
  evidence['initial_shortfall_bytes'] = target - initial
  require(0 < supervisor.MAX_WAIT_S <= HEADROOM_LIMIT_S, 'Unexpected wait budget')
  fcntl.flock(lock, fcntl.LOCK_UN)
  def refresh():
    return unchanged() and reverse_offroad(port) == port
  def read_memory():
    from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
    return meminfo_bytes(fields=MEMORY_FIELDS)
  def progress(message):
    print(message.replace('N16 entry', 'NEXO bench'), file=sys.stderr, flush=True)
  lease = supervisor.GuardLease(refresh)
  try:
    lease.start()
    result = supervisor.wait_for_headroom(lease.allowed, unchanged, disk_ok, read=read_memory, on_progress=progress)
    evidence.update({k: result[k] for k in ('status', 'wait_budget_s', 'elapsed_s', 'samples', 'minimum_available_bytes',
                                             'maximum_available_bytes', 'stable_samples_required', 'longest_stable_samples')})
    last = result['last_sample'].get('MemAvailable_bytes')
    if type(last) is int and last > 0:
      evidence.update(last_available_bytes=last, shortfall_bytes=max(0, target - last))
    # Only aggregate counters. Never add cache, swap or driver pools to MemAvailable.
    if result['status'] != 'entry_headroom_observed':
      for key in ('first_sample', 'last_sample'):
        evidence[key] = {k: v for k, v in result[key].items() if type(v) is int and v >= 0}
      raise RuntimeError(result['status'])
    require(lease.allowed() and unchanged() and disk_ok(), 'Entry guard changed during memory wait')
  finally:
    require(lease.close(), 'Memory wait guard did not close')
  # Another trial may have acquired the lock while we waited. Never queue behind it.
  take_research_lock(lock)
  require(unchanged() and disk_ok(), 'Entry guard changed after memory wait')


def watch(release, config, config_bytes, lock, compare=False):
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  from openpilot.tools.jetson.nexo_n16_upstream_audit import VENDOR, blob_id, read_bounded
  def unchanged():
    return (not select.select([0], [], [], 0)[0] and (ROOT / 'current').resolve() == release and config.read_bytes() == config_bytes
            and os.path.samestat(os.fstat(lock.fileno()), os.stat(lock.name, follow_symlinks=False)))
  def disk_ok():
    return shutil.disk_usage(ROOT).free >= supervisor.DISK_FLOOR
  def verify_install():
    protected_data(ROOT)
    verify_whole_vendor(release)
    for name, blob in (('queues.py', '87095fc02fe557628f18493ac02100295a05e9c2'),
                       ('spec.py', '97e6f48449b34fb8527df20ca5cb4b72f4520221')):
      require(blob_id(read_bounded(release / VENDOR / name)) == blob, 'Unexpected Carrot queue or contract source')
  verify_install()
  port = reverse_offroad()
  first_check = time.monotonic()
  evidence = {}
  resident = compare in (RESIDENT, MAPPED, NATIVE_USB)
  immediate = not resident and compare == LINES_NOW
  if immediate:
    compare = LINES
  if resident:
    require(unchanged() and disk_ok(), 'Resident preflight denied')
    before = resident_memory()
    if before['available_bytes'] < RESIDENT_MIN:
      return dict(status='aborted', phase='resident_entry', error='Resident start reserve unavailable',
                  resident_memory=dict(before_worker=before, start_reserve_bytes=RESIDENT_MIN))
    require(reverse_offroad(port) == port, 'Resident reverse guard lost')
    first_check = time.monotonic()
  elif compare in (*RESERVE_MODES, *CPU_MODES):
    try:
      require(unchanged() and disk_ok(), 'Memory preflight guard denied')
      if immediate:
        evidence['before'] = line_memory_snapshot()
        require(unchanged() and disk_ok(), 'Memory observation guard denied')
      wait_for_all_heads(supervisor, lock, port, unchanged, disk_ok, evidence, immediate=immediate)
      if evidence['status'] == 'entry_headroom_observed':
        verify_install()
        require(reverse_offroad(port) == port and unchanged() and disk_ok(), 'Final memory guard denied')
        first_check = time.monotonic()
        current = supervisor.available()
        evidence.update(rechecked_available_bytes=current, shortfall_bytes=max(0, supervisor.START_MIN - current))
        require(current >= supervisor.START_MIN, 'Start reserve lost after memory wait')
    except Exception as exc:
      if not evidence.get('status', '').startswith('blocked_'):
        evidence['status'] = 'blocked_recheck'
      return dict(failure(exc, 'memory_admission'), engine_built=False, numerical_equivalence_verified=False,
                  memory_admission=evidence)
  else:
    available = supervisor.available()
    require(available >= supervisor.START_MIN, f'Available bytes {available}, start reserve {supervisor.START_MIN}')
  refresh_error = None
  def refresh():
    nonlocal refresh_error
    if lease.thread is None:
      return time.monotonic() - first_check < 2
    try:
      reverse_offroad(port)
      return True
    except Exception as exc:
      refresh_error = exc
      return False
  lease = supervisor.GuardLease(refresh)
  # Fork the single-threaded, CUDA-free supervisor before starting its SSH refresh thread.
  require(len(os.listdir('/proc/self/task')) == 1 and 'tensorrt' not in sys.modules, 'Clean supervisor required')
  context = multiprocessing.get_context('fork')
  rx, tx = context.Pipe(duplex=False)
  child = context.Process(target=resident_worker if resident else worker, args=(os.getpid(), release, tx, compare))
  def check():
    if not unchanged():
      return False
    if child.pid is None:
      return time.monotonic() - first_check < 2
    if lease.thread is None:
      lease.start()
    return lease.allowed()
  with rx, tx:
    try:
      if resident:
        monitor = monitor_resident(supervisor, child, check, disk_ok, native_usb=compare == NATIVE_USB)
      else:
        monitor = supervisor.supervise(child, check, supervisor.available, disk_ok, MODEL, TRIAL, timeout=480)
      require(check() and rx.poll(1), 'Offroad check or result unavailable')
      data = rx.recv_bytes(4096)
      if JETLINK_PANEL:
        import zlib
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, 8193)
        require(decoder.eof and not decoder.unused_data and len(data) <= 8192, 'Invalid panel report')
      result = json.loads(data)
    finally:
      require(lease.close(), 'Offroad monitor did not close')
      if refresh_error is not None:
        raise refresh_error
  reverse_offroad(port)
  require((ROOT / 'current').resolve() == release and config.read_bytes() == config_bytes,
          'Final Offroad or installation check failed')
  if resident:
    require(unchanged() and disk_ok(), 'Resident final guard denied')
    result['resident_memory'] = dict(monitor, before_worker=before, after_worker=resident_memory())
    require(unchanged() and disk_ok(), 'Resident observation guard lost')
  if immediate:
    evidence['after_worker'] = line_memory_snapshot()
    evidence['worker_start_bytes'] = monitor['initial_available_bytes']
  if evidence:
    result['memory_admission'] = evidence
  return dict(result, minimum_available_bytes=monitor['minimum_available_bytes'])


def host(compare=False):
  require(Path('/etc/nv_tegra_release').is_file(), 'Jetson required')
  release = (ROOT / 'current').resolve(strict=True)
  sys.path[:0] = [str(release), str(release / 'carrot-server/third_party/jetlink')]
  config = ROOT / 'updates/nexo-ncm.json'
  original = config.read_bytes()
  settings = json.loads(original)
  require(settings.get('display_only') is True and settings.get('transport') == 'ncm-tcp'
          and settings.get('model_sha256') == MODEL, 'Protected native Display Only required')
  cache = ROOT / 'cache'
  require(not cache.is_symlink() and cache.stat().st_dev == ROOT.stat().st_dev, 'Unsafe cache')
  def open_lock(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
  with open(cache / 'nexo-engine-preparation.lock', 'rb', opener=open_lock) as lock:
    require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode) and not Path(lock.name).is_symlink(), 'Invalid shared lock')
    take_research_lock(lock)
    return watch(release, config, original, lock, compare)


def host_main(compare):
  try:
    result = host(compare)
  except Exception as exc:
    result = failure(exc, 'preflight_or_monitor')
  print(json.dumps(result, allow_nan=False))


# Comma-only report readers follow. Do not include them in the SSH command.
def verify_hybrid(row):
  def valid(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0
  metrics = ('gpu_max', 'hybrid_max', 'vision', 'hidden', 'own_vision', 'own_hidden', 'gpu_policy',
             'hybrid_policy', 'hybrid_plan', 'control', 'policy_median_ms')
  require(all(valid(row.get(k)) for k in metrics) and row['hybrid_plan'] <= row['hybrid_policy'], 'Invalid hybrid metrics')
  for key in ('original_l2', 'candidate_l2', 'gpu_l2'):
    values = row.get(key)
    require(isinstance(values, list) and len(values) == 8 and all(valid(v) for v in values), 'Invalid hidden norms')
  for key in ('cpu_slots', 'gpu_slots'):
    slots = row.get(key)
    require(isinstance(slots, list) and all(type(i) is int and 0 <= i < HISTORY_SLOTS for i in slots)
            and slots == sorted(set(slots)), 'Invalid history positions')
  for k in ('gpu', 'hybrid'):
    count = row.get(k + '_over_limit')
    peak = row[k + '_max']
    require(type(count) is int and 0 <= count <= 8 * 2576 and (count > 0) == (peak > LIMIT)
            and peak == max(row['vision'], row['hidden'], row[k + '_policy']), 'Invalid hybrid totals')


def verify_l2(result):
  def valid(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0
  errors = result.get('cpu_max', {})
  require(result.get('graph_sha256') == L2_SHA and result.get('cases') == 8
          and result.get('numerical_equivalence_verified') is False and result.get('cpu_runtime', {}).get('cpu_sessions') == 2
          and set(errors) == set(L2_BASELINES) and all(valid(v) for v in errors.values()), 'Invalid L2 CPU evidence')
  if max(errors.values()) > LIMIT:
    require(result.get('status') == 'l2_cpu_rejected' and result.get('engine_built') is False
            and 'rows' not in result and 'plan_sha256' not in result, 'L2 CPU gate failed')
    return result
  digest = result.get('plan_sha256')
  require(result.get('status') == 'l2_measured' and result.get('engine_built') is True
          and isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
          and set(result.get('rows', {})) == set(L2_BASELINES), 'Incomplete L2 report')
  for row in result['rows'].values():
    for key in ('gpu_l2', 'case_max'):
      values = row.get(key)
      require(isinstance(values, list) and len(values) == 8 and all(valid(v) for v in values), 'Invalid L2 samples')
    maxima = [row.get(k) for k in ('direct', 'normalized', 'hidden', 'plan', 'desire_pad')]
    count = row.get('over_limit')
    failed = sum(x > LIMIT for x in row['case_max'])
    require(all(valid(v) for v in maxima) and max(maxima) == max(row['case_max'])
            and type(count) is int and failed <= count <= failed * 2576, 'Invalid L2 totals')
  return result


def verify_cpu_trace(result):
  measured = result.get('status') == 'cpu_trace_measured'
  runtime, bits = result.get('cpu_runtime', {}), result.get('native_bits')
  digest = result.get('observed_sha256')
  require((measured or result.get('status') == 'cpu_trace_rejected') and result.get('engine_built') is False
          and result.get('numerical_equivalence_verified') is False and result.get('cases') == 8
          and result.get('total_cpu_sessions') == 5 and runtime.get('cpu_sessions') == 2 and runtime.get('version') == '1.23.2'
          and result.get('graph_sha256') == CPU_TRACE_SHA and isinstance(digest, str) and len(digest) == 64
          and all(c in '0123456789abcdef' for c in digest) and result.get('columns') == list(LAYER_COLUMNS)
          and result.get('taps') == list(CPU_TAPS) and isinstance(bits, list) and len(bits) == len(CPU_TAPS)
          and all(type(b) is int and b in (16, 32) for b in bits)
          and set(result.get('rows', {})) == set(L2_BASELINES), 'Incomplete CPU trace')
  changed = False
  for row in result['rows'].values():
    require(set(row) == {'native_control', 'wide_control', 'wide_vs_original'}, 'Missing CPU trace controls')
    for values in row.values():
      check_layer_row(values)
    changed |= any(row['native_control']) or any(row['wide_control'])
  require(changed != measured, 'Invalid CPU trace gate')
  if measured:
    peaks = result.get('cpu_delta')
    require(isinstance(peaks, list) and len(peaks) == len(CPU_TAPS) and
            all(isinstance(p, list) and len(p) == 2 and all(valid_peak(v) for v in p) and p[1] <= p[0] for p in peaks),
            'Invalid CPU trace peaks')
    conv = result.get('first_conv_max', {})
    require(set(conv) == set(CPU_CONV) and all(valid_peak(v) for v in conv.values()), 'Invalid CPU convolution replay')
  else:
    require('first_conv_max' not in result and 'cpu_delta' not in result, 'Rejected CPU measurements')
  return result


def verify_groups(result):
  runtime = result.get('cpu_runtime', {})
  checks = result.get('group_checks', {})
  require(result.get('status') == 'group_bias_measured' and result.get('engine_built') is False
          and result.get('numerical_equivalence_verified') is False and result.get('cases') == 8
          and runtime.get('cpu_sessions') == 2 and runtime.get('arch') == 'aarch64' and runtime.get('version') == '1.23.2'
          and result.get('total_cpu_sessions') == 5 and result.get('graph_hashes') == list(GROUP_HASHES)
          and result.get('columns') == list(LAYER_COLUMNS) and set(result.get('rows', {})) == set(L2_BASELINES)
          and set(checks) == {k for _, k, _ in GROUPS}, 'Incomplete group comparison')
  for _, k, channels in GROUPS:
    require(set(checks[k]) == set(BIAS_CHECKS), 'Missing group replay')
    for row in checks[k].values():
      require(isinstance(row, list) and len(row) == 2 and type(row[0]) is int and 0 <= row[0] <= 16*2*channels*(1024//channels)*(2048//channels)
              and valid_peak(row[1]) and row[1] <= 131008 and (row[0] == 0) == (row[1] == 0), 'Invalid group replay')
  for row in result['rows'].values():
    require(set(row) == {'wide_vs_original', 'expanded_vs_original', 'expanded_vs_wide'}, 'Missing group control')
    for values in row.values():
      check_layer_row(values)
  return result


def verify_vision(result, *, policy=False):
  prefix = 'policy_precision' if policy else 'vision'
  built = result.get('status') == prefix + '_measured'
  cpu, gpu = (POLICY_CPU, POLICY_GPU) if policy else (VISION_CPU, VISION_GPU)
  runtime = result.get('cpu_runtime', {})
  require((built or result.get('status') == prefix + '_cpu_rejected') and result.get('engine_built') is built
          and result.get('numerical_equivalence_verified') is False and result.get('cases') == 8
          and result.get('total_cpu_sessions') == (9 if policy else 7) and runtime.get('cpu_sessions') == 2
          and runtime.get('arch') == 'aarch64' and runtime.get('version') == '1.23.2'
          and result.get('graph_sha256') == ALL_SHA and result.get('archive_sha256') == FP32_SHA
          and result.get('vision_hashes') == list(VISION_HASHES) and result.get('columns') == list(LAYER_COLUMNS)
          and set(result.get('rows', {})) == set(L2_BASELINES), 'Incomplete vision comparison')
  if policy:
    require(result.get('policy_hashes') == list(POLICY_HASHES), 'Missing policy graphs')
    if built:
      ms = result.get('policy_cpu_ms')
      require(isinstance(ms, list) and len(ms) == 3 and all(valid_peak(v) for v in ms)
              and 0 < ms[0] <= ms[1] <= ms[2] <= 480000, 'Invalid policy latency')
  if not (policy and built):
    require('policy_cpu_ms' not in result, 'Unexpected policy latency')
  steps = result.get('over_by_slice_and_adjacent', {})
  require(set(steps) == set(L2_BASELINES), 'Missing FP16 counts')
  for key, row in result['rows'].items():
    require(set(row) == set(cpu + (gpu if built else ())), 'Missing vision control')
    for values in row.values():
      check_layer_row(values)
    labels = {'norm_vs_wide', 'probe_vs_wide', 'probe_vs_norm'} if built else {'norm_vs_wide'}
    if policy:
      labels.update(POLICY_STEPS)
      if built:
        labels.update(('probe_vs_bridge', 'hybrid_vs_wide'))
    require(set(steps[key]) == labels, 'Missing FP16 pairs')
    for label, counts in steps[key].items():
      require(isinstance(counts, list) and len(counts) == 6 and all(type(n) is int and n >= 0 for n in counts)
              and counts[5] <= sum(counts[:5]) == row[label][0]
              and all(n <= 8*w and (n > 0) == (v > LIMIT)
                      for n, w, v in zip(counts[:5], (117, 947, 512, 990, 10), row[label][1:], strict=True)),
              'Invalid FP16 counts')
    if policy:
      pairs = [('attention_vs_wide', 'norm_vs_wide'), ('bridge_vs_wide', 'norm_vs_wide')]
      if built:
        pairs.extend([('probe_vs_bridge', 'probe_vs_norm'), ('hybrid_vs_wide', 'probe_vs_wide'),
                      ('hybrid_vs_original', 'probe_vs_original')])
      for lhs, rhs in pairs:
        require(row[lhs][1:4] == row[rhs][1:4] and (lhs not in labels or steps[key][lhs][:3] == steps[key][rhs][:3]),
                'Policy changed vision metrics')
  improved = policy_improved(result['rows'], steps) if policy else vision_improved(result['rows'])
  require(improved == built, 'Invalid vision CPU gate')
  if built:
    digest = result.get('plan_sha256')
    require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid vision plan')
    verify_head_measurements(result, valid_peak)
  else:
    require(not {'sync_ms', 'plan_sha256', 'head_over', 'gpu_pack_max'}.intersection(result), 'Premature GPU evidence')
  return result


def verify_lines(result):
  built = result.get('status') == 'lines_measured'
  runtime = result.get('cpu_runtime')
  rows, counts = result.get('rows'), result.get('line_over')
  require((built or result.get('status') == 'lines_cpu_rejected') and result.get('engine_built') is built
          and result.get('numerical_equivalence_verified') is False and result.get('cases') == 8
          and result.get('total_cpu_sessions') == (10 if built else 9) and isinstance(runtime, dict)
          and runtime.get('cpu_sessions') == 4 and runtime.get('line_sessions_at_once') == 1
          and runtime.get('arch') == 'aarch64' and runtime.get('version') == '1.23.2'
          and result.get('bridge_sha256') == POLICY_HASHES[1] and result.get('line_hashes') == list(LINE_HASHES)
          and result.get('columns') == list(LAYER_COLUMNS) and isinstance(rows, dict) and isinstance(counts, dict)
          and set(rows) == set(counts) == set(L2_BASELINES), 'Incomplete line comparison')
  paths = LINE_CPU + (LINE_GPU if built else ())
  labels = {p + '_vs_wide' for p in paths} | {p + '_vs_original' for p in paths if p != 'dynamic'}
  if built:
    labels.add('archive_vs_wide')
  for key, row in rows.items():
    require(isinstance(row, dict) and set(row) == labels and isinstance(counts[key], dict)
            and set(counts[key]) == set(paths), 'Missing line control')
    for values in row.values():
      check_layer_row(values)
    outside = {}
    for p in paths:
      pair = counts[key][p]
      peaks = row[p + '_vs_wide']
      require(isinstance(pair, list) and len(pair) == 2 and all(type(n) is int and 0 <= n <= 8*w
              for n, w in zip(pair, (528, 264), strict=True)) and (not any(pair) or peaks[2] > LIMIT), 'Invalid line counts')
      outside[p] = peaks[0] - sum(pair)
      base = 'bridge' if p in LINE_CPU else 'probe'
      require(0 <= outside[p] == outside[base] <= 8*1784, 'Changed non-line counts')
      for ref in ('_vs_wide',) if p == 'dynamic' else ('_vs_wide', '_vs_original'):
        a, b = row[p + ref], row[base + ref]
        require(a[1] == b[1] and a[3:] == b[3:], 'Changed non-line peaks')
    if built:
      require(counts[key]['fixed'] == counts[key]['image'], 'Inconsistent image replay')
  maxima = result.get('line_max')
  require(isinstance(maxima, dict) and set(maxima) == set(paths), 'Missing line maxima')
  for p, pair in maxima.items():
    require(isinstance(pair, list) and len(pair) == 2 and all(valid_peak(v) and v <= max(r[p + '_vs_wide'][2] for r in rows.values())
            and (v > LIMIT) == any(c[p][i] for c in counts.values()) for i, v in enumerate(pair)), 'Invalid line maxima')
  require(lines_ready(result) == built, 'Invalid line CPU gate')
  for field in ('image_cpu_ms', 'tail_cpu_ms') if built else ('image_cpu_ms',):
    ms = result.get(field)
    require(isinstance(ms, list) and len(ms) == 3 and all(valid_peak(v) for v in ms)
            and 0 < ms[0] <= ms[1] <= ms[2] <= 480000, 'Invalid line latency')
  if built:
    digest = result.get('plan_sha256')
    require(result.get('graph_sha256') == ALL_SHA and result.get('archive_sha256') == FP32_SHA
            and isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid line probe')
    verify_head_measurements(result, valid_peak)
    require(result['gpu_pack_max'] == 0 and all(result['head_over']['probe'][idx] == sum(c['probe'][i] for c in counts.values())
            for i, idx in enumerate((5, 7))), 'Inconsistent line assembly')
  else:
    require(not {'tail_cpu_ms', 'sync_ms', 'plan_sha256', 'head_over', 'gpu_pack_max', 'graph_sha256', 'archive_sha256'}.intersection(result),
            'Premature line probe')
  return result


# Resident-only helpers. Sent separately so no builder or CPU reference runs in this mode.
def resident_memory():
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  from openpilot.tools.jetson.nexo_n16_driver_trace import observe_nvmap
  row = {'available_bytes': supervisor.available()}
  observe_nvmap(row)
  # A single optional fixed counter, never a privileged Python or shell command.
  key = 'page_pool_available_pages'
  if key not in row and READ_POOL_WITH_SUDO:
    import subprocess
    try:
      data = subprocess.run(['/usr/bin/sudo', '-n', '/usr/bin/cat', '/sys/kernel/debug/nvmap/pagepool/page_pool_available_pages'],
                            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=1).stdout.strip()
      if len(data) <= 10 and data.isdigit():
        row[key] = int(data)
    except (OSError, subprocess.SubprocessError):
      pass
  row['page_size_bytes'] = os.sysconf('SC_PAGE_SIZE')
  row['page_pool_bytes'] = row[key] * row['page_size_bytes'] if key in row else None
  return row


# The replay below is restricted to the measured engine, device and synthetic input hashes.
COLD_OUTPUT = '67fa2a29f46379cc4d6c04754e933b5a5493558ce0e14fa0fda3ef3fb375a44b'
WIDE_GRAPH = '67483a6034adecfcbebcdd9507078a4f24fcc88834ad7a17595ccdcfe4ea57f2'


def mapped_layout(engine, vendor, *, pooled=False, cadence=False):
  """One allocation, non-overlapping static linear buffers aligned for TensorRT."""
  import numpy as np
  trt = vendor.trt
  layout, size = {}, 0
  for index in range(engine.num_io_tensors):
    name = engine.get_tensor_name(index)
    shape = tuple(engine.get_tensor_shape(name))
    require(name not in layout and shape and all(d > 0 for d in shape)
            and engine.get_tensor_location(name) == trt.TensorLocation.DEVICE
            and engine.get_tensor_format(name) == trt.TensorFormat.LINEAR
            and engine.get_tensor_vectorized_dim(name) == -1, 'Unsupported mapped tensor')
    dtype = np.dtype(vendor.TRT_TO_NP[engine.get_tensor_dtype(name)])
    feature = name in STAGE_SHAPES if cadence else pooled and name == 'vision/view'
    require(dtype == (np.float32 if feature else np.float16), 'Unexpected mapped dtype')
    length = math.prod(shape) * dtype.itemsize
    layout[name] = size, length, shape, dtype, engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
    size += (length + 255) & ~255
  require(size == (STAGE_BYTES if cadence else 1576960 if pooled else 1603840), 'Invalid mapped capacity')
  return layout, size


@contextmanager
def mapped_plan(vendor, path, contract, *, pool_digest=None, cadence=False):
  """Private Orin experiment. The CPU only touches mapped buffers between synchronized executions."""
  from contextlib import ExitStack
  from types import SimpleNamespace
  from openpilot.tools.jetson.engine_candidates import check_bindings
  from jetlink.server.backends.base import load_inputs
  trt, cuda = vendor.trt, vendor.cudart
  rt = cuda._rt
  props = cuda.check(rt.cudaGetDeviceProperties(cuda.check(rt.cudaGetDevice())))
  require(props.integrated and props.canMapHostMemory and props.unifiedAddressing, 'Mapped host access unavailable')
  logger = trt.Logger(trt.Logger.WARNING)
  runtime = trt.Runtime(logger)
  data = path.read_bytes()
  pooled = pool_digest is not None
  require(hashlib.sha256(data).hexdigest() == (pool_digest if pooled else LEVEL5_SHA), 'Changed mapped plan')
  engine = runtime.deserialize_cuda_engine(data)
  del data
  require(engine is not None, 'Mapped plan load failed')
  layout, size = mapped_layout(engine, vendor, pooled=pooled, cadence=cadence)
  with ExitStack() as cleanup:
    # cudaHostAllocMapped is flag 2 in the CUDA Runtime API. No cudaSetDeviceFlags or device resets.
    host = int(cuda.check(rt.cudaHostAlloc(size, 2)))
    require(host > 0, 'Mapped host allocation failed')
    cleanup.callback(cuda.host_free, host)
    dev = int(cuda.check(rt.cudaHostGetDevicePointer(host, 0)))
    require(dev > 0 and dev % 256 == host % 256 == 0, 'Invalid mapped address')
    stream = cuda.stream_create()
    cleanup.callback(cuda.stream_destroy, stream)
    ctx = engine.create_execution_context()
    require(ctx is not None, 'Mapped context failed')
    bindings = {}
    for name, (offset, n, shape, dtype, is_input) in layout.items():
      view = vendor._np_from_ptr(host + offset, shape, dtype)
      view.fill(0)
      bindings[name] = vendor.Binding(name, shape, dtype, n, dev + offset, host + offset, view, is_input)
      require(ctx.set_tensor_address(name, dev + offset) is True, 'Mapped tensor binding failed')
    inputs = {k: v for k, v in bindings.items() if v.is_input}
    outputs = {k: v for k, v in bindings.items() if not v.is_input}
    gpu = SimpleNamespace(inputs=inputs, outputs=outputs, bindings=bindings, mapped_bytes=size,
                          host_input=lambda k: inputs[k].host)
    check_bindings(gpu, contract)
    def run():
      require(ctx.execute_async_v3(stream) is True, 'Mapped execution failed')
      cuda.stream_sync(stream)
      return {k: v.host for k, v in outputs.items()}
    gpu.load_inputs = lambda feeds: load_inputs(gpu, feeds)
    gpu.run_without_graph = run
    try:
      yield gpu
    finally:
      gpu.load_inputs = gpu.run_without_graph = None
      inputs.clear()
      outputs.clear()
      bindings.clear()
      cuda.stream_sync(stream)
      ctx = None


FOUR_SHA = '034e6f33abbb5071ff3203ef3d6a903417981cd44a57f26f06970d5145491c46'
FOUR_RANGES = {**LINE_RANGES, 'vision/linear_63': slice(55, 87), 'vision/mul_14': slice(917, 1061)}
PATTERN_SHA = '0199a8240500f931ebbc18f0d7bae915362133df560bf9df1305e419ef8b280a'


def pattern_pair(feeds, case):
  """Separate spatial stress inputs. No reference values are used to choose or compute corrections."""
  import numpy as np
  shape = (12, 128, 256)
  c, y, x = np.indices(shape, dtype=np.int16, sparse=True)
  result = feeds.copy()
  rng = np.random.default_rng(20261219)
  for _ in range(max(0, case - 5) * 2):
    rng.integers(0, 256, shape)
  for name, shift in (('img', 0), ('big_img', 53)):
    if case < 5:
      raw = (x + shift, 2*y + shift, ((x//8 + y//8 + c + shift) % 2)*255, 127 + c%2 + shift, 17*x + 7*y + c + shift)[case]
    else:
      raw = rng.integers(0, 256, shape)
    result[name] = np.broadcast_to(raw, shape).astype(np.uint8)[None]
    result[name].setflags(write=False)
  return result


def four_measure(report, key, path, raw, wide, original, parts=None):
  import numpy as np
  actual = raw
  if parts is not None:
    actual = raw.copy()
    protected = np.ones(2576, dtype=bool)
    for region, part in zip(FOUR_RANGES.values(), parts, strict=True):
      require(part.shape == raw[region].shape and part.dtype == np.float16 and np.isfinite(part).all(), 'Invalid vision part')
      actual[region] = part
      protected[region] = False
    require(raw[protected].tobytes() == actual[protected].tobytes(), 'Changed protected outputs')
  row = report['rows'][key]
  layer_row(row, path + '_vs_wide', actual, wide)
  layer_row(row, path + '_vs_original', actual, original)
  counts = report['head_over'][key].setdefault(path, [0]*4)
  for i, region in enumerate(FOUR_RANGES.values()):
    counts[i] += int(np.count_nonzero(abs(actual[region].astype(np.float64) - wide[region]) > LIMIT))


def line_samples(spec, original, wide_graph, contract, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy as accuracy
  samples = {k: [] for k in (*L2_BASELINES, 'patterns')}
  with ExitStack() as stack:
    cpu, = cpu_references(stack, original, None, progress)
    require(progress['cpu_runtime']['version'] == '1.23.2' and platform.machine() == 'aarch64', 'ARM CPU baseline required')
    options = cpu.session.get_session_options()
    for case in range(8):
      stress, _, edge = pulse_controls(spec, accuracy.feeds_for_case(contract, case), case)
      for key, feeds in (('stress', stress), ('edge', edge), ('patterns', pattern_pair(edge, case))):
        digest = accuracy.input_digest(feeds)
        samples[key].append([feeds, snapshot(cpu.run(feeds)), digest, None])
    require(hashlib.sha256(''.join(row[2] for row in samples['patterns']).encode()).hexdigest() == PATTERN_SHA, 'Changed patterns')
    for key, pin in (('stress', INPUTS_SHA), ('edge', EDGE_SHA)):
      batch = samples[key]
      require(hashlib.sha256(''.join(row[2] for row in batch).encode()).hexdigest() == pin
              and hashlib.sha256(b''.join(row[1].tobytes() for row in batch)).hexdigest() == L2_BASELINES[key],
              'Changed original reference')
  if wide_graph is None:
    return samples, options
  with ExitStack() as stack:
    wide, = cpu_references(stack, wide_graph, None, progress)
    for batch in samples.values():
      for row in batch:
        row[3] = snapshot(wide.run(row[0]))
  return samples, options


def resident_cpu_lines(spec, original, contract, progress):
  """One CPU session at a time. Share the same image pair across both policy inputs."""
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy as accuracy
  wide_graph, _, graph_pin, plan_pin = artifacts(ROOT, FP32)
  require(graph_pin == WIDE_GRAPH and plan_pin == FP32_SHA, 'Unexpected wide archive')
  require(spec.output_slices['lane_lines'] == slice(117, 645) and spec.output_slices['road_edges'] == slice(653, 917)
          and spec.output_slices['lane_lines_prob'] == slice(645, 653) and spec.output_slices['desire_pred'] == slice(55, 87)
          and spec.output_slices['lead'] == slice(917, 1061), 'Unexpected line slices')
  samples, options = line_samples(spec, original, wide_graph, contract, progress)
  progress['phase'] = 'resident_line_graph'
  bridge = policy_graph(vision_graph(cpu_execution_graph(original, options, samples), True), True)
  report = dict(rows={k: {} for k in samples}, head_over={k: {} for k in samples})
  baselines = []
  with sealed_file(bridge) as path, ExitStack() as stack:
    control, = cpu_references(stack, path, None, progress)
    for key, batch in samples.items():
      for feeds, cpu_out, _, wide_out in batch:
        out = snapshot(control.run(feeds))
        require(out.tobytes() == snapshot(control.run(feeds)).tobytes(), 'Unstable bridge')
        four_measure(report, key, 'bridge', out, wide_out, cpu_out)
        baselines.append(out)
  fixed = line_graphs(bridge, four_only=True)
  del bridge
  parts, times = [], []
  with sealed_file(fixed) as path, ExitStack() as stack:
    session, = cpu_references(stack, path, None, progress)
    for key in ('stress', 'patterns'):
      for feeds, *_ in samples[key]:
        parts.append(line_parts(session, {k: feeds[k] for k in ('img', 'big_img')}, times, ranges=FOUR_RANGES))
  for offset, (key, batch) in enumerate(samples.items()):
    for i, (feeds, cpu_out, digest, wide_out) in enumerate(batch):
      if key == 'edge':
        require(all(feeds[k] is samples['stress'][i][0][k] for k in ('img', 'big_img')), 'Mismatched line images')
      require(accuracy.input_digest(feeds) == digest, 'Mismatched line input')
      four_measure(report, key, 'fixed', baselines[8*offset+i], wide_out, cpu_out, parts[i + (8 if key == 'patterns' else 0)])
  report.update(fixed_sha256=FOUR_SHA, cpu_head_ms=timing_summary(times), unique_images=16)
  # Retain only small packed values for comparison with the measured GPU output.
  return report, [(row[1], row[3], columns) for row, columns in zip(samples['stress'], parts[:8], strict=True)]


def measure_mapped_lines(report, outputs, references):
  require(len(outputs) == len(references) == 8 and hashlib.sha256(b''.join(x.tobytes() for x in outputs)).hexdigest() == COLD_OUTPUT,
          'Mapped output differs from measured GPU baseline')
  for raw, (original, wide, parts) in zip(outputs, references, strict=True):
    four_measure(report, 'stress', 'gpu', raw, wide, original)
    four_measure(report, 'stress', 'gpu_fixed', raw, wide, original, parts)


def resident_samples(engine, contract, *, capture=None):
  from openpilot.tools.jetson import model_accuracy as accuracy
  def allocations():
    return {name: (v.host_ptr, v.device_ptr) for name, v in engine.bindings.items()}
  buffers = allocations()
  require(buffers and all(h and d for h, d in buffers.values()), 'Missing pinned bindings')
  def sample():
    row = resident_memory()
    require(row['available_bytes'] >= RESIDENT_MIN - RESIDENT_BUDGET, 'Resident sample below 4 GiB')
    return row
  memory = [sample()]
  outputs, times = [], []
  for _ in range(2):
    inputs, digest = hashlib.sha256(), hashlib.sha256()
    for case in range(8):
      feeds = accuracy.feeds_for_case(contract, case)
      before = accuracy.input_digest(feeds)
      inputs.update(before.encode())
      value = plain_sample(engine, feeds, times=times)
      require(allocations() == buffers and accuracy.input_digest(feeds) == before, 'Buffers or inputs changed')
      if capture is not None and not outputs:
        capture.append(value)
      digest.update(value.tobytes())
      del feeds, value
    require(inputs.hexdigest() == INPUTS_SHA, 'Unexpected synthetic inputs')
    outputs.append(digest.hexdigest())
    memory.append(sample())
  require(outputs[0] == outputs[1], 'GPU output changed on replay')
  return dict(status='resident_measured', cases=8, passes=2, inputs_sha256=INPUTS_SHA, outputs_sha256=outputs[0],
              gpu_ms_p50_p95_max=timing_summary(times), buffers_reused=True, replay_identical=True,
              loaded_pass1_pass2=memory, numerical_equivalence_verified=False, engine_built=False)


def resident_trial(release, progress, *, mapped=False):
  from openpilot.tools.jetson import engine_candidates, onnx_contract, prepare_engine, trt_observation
  progress['phase'] = 'resident_archive'
  identity = artifacts(ROOT)
  graph, plan, graph_sha, plan_sha = identity
  require((graph_sha, plan_sha) == (RESIDENT_GRAPH, LEVEL5_SHA), 'Unexpected resident artifacts')
  original = release / prepare_engine.MODEL
  marker = engine_candidates.read_json(release / 'NEXO_RUNTIME.json')
  pair = onnx_contract.verify_pair(original, graph, MODEL, graph_sha)
  from jetlink.spec import spec_from_onnx
  spec = spec_from_onnx(str(original), frame_skip=4)
  require(spec.to_dict() == marker['model'], 'Native contract mismatch')
  progress['phase'] = 'resident_load'
  import tensorrt as trt
  from jetlink.server.backends.trt import engine, build
  prepare_engine.runtime_preflight(marker, sys.version_info[:2], platform.machine(), trt.__version__)
  require(build.device_tag() == 'Orin-sm87' and prepare_engine.digest(plan) == LEVEL5_SHA, 'Device or plan changed')
  checked = trt_observation.engine_class(engine)  # Verify pinned vendor and TRT ABI for both modes.
  if mapped:
    require(prepare_engine.digest(Path(engine.cudart.__file__)) == 'e125ce6092d4945270e2abb4beb9eb697885db18f613627c76badd813ee6f4c7',
            'Unexpected CUDA wrapper')
  observed = [] if mapped else None
  runner = mapped_plan(engine, plan, pair['candidate']) if mapped else layer_engine(plan, checked, pair['candidate'])
  with runner as gpu:
    progress['phase'] = 'resident_replay'
    result = resident_samples(gpu, pair['original'], capture=observed)
    if mapped:
      require(result['outputs_sha256'] == COLD_OUTPUT, 'Mapped output differs from measured GPU baseline')
      result['mapped_bytes'] = gpu.mapped_bytes
    progress['phase'] = 'resident_cleanup'
  if mapped:
    # No CPU sessions during the GPU run. Only keep the eight copied output vectors.
    del gpu
    progress['phase'] = 'resident_lines'
    result['after_gpu'] = resident_memory()
    progress['mapped_replay'] = result.copy()
    report, references = resident_cpu_lines(spec, original, pair['original'], progress)
    measure_mapped_lines(report, observed, references)
    result.update(lines=report, status='resident_lines_measured' if all(row['fixed_vs_wide'][0] == 0 for row in report['rows'].values())
                  else 'resident_lines_cpu_rejected')
  require(artifacts(ROOT) == identity and prepare_engine.digest(original) == MODEL, 'Resident artifact changed')
  return dict(result, plan_sha256=plan_sha, adapter_sha256=graph_sha)


def resident_worker(parent, release, out, mode):
  from openpilot.tools.jetson.nexo_n16_candidate_supervisor import child_session
  child_session(parent)
  global USB_READY
  if mode == NATIVE_USB:
    USB_READY = os.dup(1)
  os.dup2(2, 1)
  os.nice(5)
  os.environ.update(CUDA_MODULE_LOADING='LAZY', CUDA_CACHE_DISABLE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
  progress = {'phase': 'resident_entry'}
  try:
    if mode == NATIVE_USB:
      report = native_usb_trial(release, progress)
    else:
      require(mode in (RESIDENT, MAPPED), 'Only pinned resident replay supported')
      report = resident_trial(release, progress, mapped=True) if mode == MAPPED else resident_trial(release, progress)
  except Exception as exc:
    report = failure(exc, progress['phase'])
    if 'mapped_replay' in progress:
      report['mapped_replay'] = progress['mapped_replay']
  payload = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
  if JETLINK_PANEL:
    import zlib
    require(len(payload) <= 8192, 'Oversized panel report')
    payload = zlib.compress(payload)
  require(len(payload) <= 4092, 'Oversized resident report')
  out.send_bytes(payload)


def monitor_resident(supervisor, child, check, disk_ok, *, native_usb=False):
  # Fixed no-build trials only. Never add NvMap pages to Linux headroom.
  from openpilot.tools.jetson.nexo_n16_trt_trial import MEMORY_MIN, MEMORY_FLOOR
  require(check() and disk_ok(), 'Resident entry guard denied')
  initial = supervisor.available()
  require(type(initial) is int and initial >= max(MEMORY_MIN, RESIDENT_MIN), f'Resident start reserve unavailable: {initial} bytes')
  floor = max(MEMORY_FLOOR, supervisor.RUNTIME_FLOOR, initial - RESIDENT_BUDGET)
  # Only the explicit long trial needs the longer ceiling. All guard checks stay active.
  deadline = time.monotonic() + (1500 if native_usb and JETLINK_SOAK else 300 if native_usb else 60)
  minimum = initial
  try:
    child.start()
    while True:
      current = supervisor.available()
      require(type(current) is int and current >= floor, f'Resident memory budget exceeded: {current} bytes, floor {floor}')
      minimum = min(current, minimum)
      require(check(), 'Resident guard lost')
      require(disk_ok(), 'Resident disk lost')
      require(time.monotonic() < deadline, 'Resident deadline lost')
      if not child.is_alive():
        child.join()
        require(child.exitcode == 0, 'Resident worker failed')
        return dict(initial_available_bytes=initial, runtime_floor_bytes=floor, minimum_available_bytes=minimum)
      time.sleep(supervisor.POLL_S)
  except Exception as exc:
    if native_usb and JETLINK_PANEL and HOME_HUD:
      home_monitor_stop(exc, child)
    raise
  finally:
    supervisor.stop_child(child)


def resident_source(read_pool=False, *, mapped=False):
  # Keep the SSH argument small and the experiment build-free. Only ship the allowlisted helpers.
  import inspect
  preamble, boundary, _ = Path(__file__).read_text().partition('\ndef recurrent(')
  require(boundary, 'Missing resident source boundary')
  functions = (snapshot, plain_sample, layer_engine, timed_inference, timing_summary, failure, reverse_offroad,
               take_research_lock, resident_memory, resident_samples, resident_trial, resident_worker,
               monitor_resident, watch, host, host_main)
  if mapped:
    for name in ('COLD_OUTPUT', 'WIDE_GRAPH', 'LINE_RANGES', 'LINE_HASHES', 'L2_PATHS', 'GROUPS', 'ARM_EXPORT',
                 'PATTERN_SHA', 'FOUR_SHA', 'FOUR_RANGES',
                 'VISION_HASHES', 'POLICY_HASHES'):
      preamble += f'{name} = {globals()[name]!r}\n'
    functions += (mapped_layout, mapped_plan, line_samples, resident_cpu_lines, measure_mapped_lines, cpu_references, cpu_execution_graph,
                  vision_graph, policy_graph, line_graphs, pulse_controls, sealed_file, line_parts, layer_row,
                  pattern_pair, four_measure)
  if read_pool is True:
    preamble += '\nREAD_POOL_WITH_SUDO = True\n'
  return preamble + '\n'.join(inspect.getsource(f) for f in functions)


# Cut before the first dense layer. Keep the only crossing tensor in FP32.
POOL_SHA = '3c254a2be685993c4a5e870e3158bba9fa6c74d24e18e3bcc0b5e22dd9a04a57'
TAIL_SHA = 'c341f64ee30a1c04f68f40cadae1bcd980ceeb133be8f4fbb86a21b800229095'
POOL_TENSOR = 'vision/view'
IMAGES = ('img', 'big_img')


def partition_bytes(model, name, inputs, outputs):
  import onnx
  from onnx import helper as h
  g = model.graph
  stop = {v.name for v in inputs}
  wanted = {v.name for v in outputs}
  keep = []
  for n in reversed(g.node):
    if wanted.intersection(n.output) - stop:
      keep.append(n)
      wanted.update(n.input)
  graph = h.make_graph(list(reversed(keep)), name, inputs, outputs, [v for v in g.initializer if v.name in wanted])
  part = h.make_model(graph, ir_version=model.ir_version, opset_imports=list(model.opset_import))
  onnx.checker.check_model(part, full_check=True)
  return part.SerializeToString()


def cut_stage(model, name, inputs, outputs, pin):
  raw = partition_bytes(model, name, inputs, outputs)
  require(hashlib.sha256(raw).hexdigest() == pin, 'Unexpected pooled partition')
  return raw


def pooled_graphs(data):
  """Extract both sides without changing the order of operations or the model's weights."""
  import onnx
  from onnx import helper as h
  require(hashlib.sha256(data).hexdigest() == WIDE_GRAPH, 'Unexpected FP32 source')
  model = onnx.load_from_string(data)
  g = model.graph
  cut = h.make_tensor_value_info(POOL_TENSOR, onnx.TensorProto.FLOAT, [1, 1024])
  images = [v for v in g.input if v.name in IMAGES]
  other = [v for v in g.input if v.name not in IMAGES]

  return cut_stage(model, 'nexo_pool', images, [cut], POOL_SHA), cut_stage(model, 'nexo_heads', [cut, *other], list(g.output), TAIL_SHA)


def pooled_vector(values):
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  validate_outputs(values, {POOL_TENSOR: (1, 1024)})
  return values[POOL_TENSOR].copy()


def pooled_output(tail, feeds, feature):
  args = {k: v for k, v in feeds.items() if k not in IMAGES}
  args[POOL_TENSOR] = feature
  return snapshot(tail.run(args))


def pool_controls(samples, prefix, tail, progress):
  """Prove the cut is byte-exact on the target before any build. No reference features reach the GPU trial."""
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  with ExitStack() as stack:
    first, last = cpu_references(stack, stack.enter_context(sealed_file(prefix)), stack.enter_context(sealed_file(tail)), progress)
    progress['phase'] = 'pool_cpu_control'
    for batch in samples.values():
      for feeds, _, digest, wide in batch:
        vector = pooled_vector(first.run({k: feeds[k] for k in IMAGES}))
        actual = pooled_output(last, feeds, vector)
        require(model_accuracy.input_digest(feeds) == digest and actual.tobytes() == wide.tobytes(), 'FP32 partition control changed')


def pool_replay(samples, gpu, tail):
  """Measure the full path twice per input. Round a separate copy only for the FP16 boundary control."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy
  rows, heads = {}, {}
  times = {'gpu': [], 'cpu': [], 'combined': []}
  outputs = hashlib.sha256()
  for label, batch in samples.items():
    row, counts = {}, [0] * len(PACK_WIDTHS)
    for feeds, original, digest, wide in batch:
      images = {k: feeds[k] for k in IMAGES}
      for attempt in range(2):
        start = time.perf_counter_ns()
        gpu.load_inputs(images)
        require(all(np.array_equal(gpu.host_input(k), v) for k, v in images.items()), 'Changed mapped image')
        vector = pooled_vector(gpu.run_without_graph())
        boundary = time.perf_counter_ns()
        actual = pooled_output(tail, feeds, vector)
        end = time.perf_counter_ns()
        if not attempt:
          prior = vector.tobytes(), actual.tobytes()
        else:
          require(prior == (vector.tobytes(), actual.tobytes()), 'Unstable pooled replay')
          for key, ns in (('gpu', boundary-start), ('cpu', end-boundary), ('combined', end-start)):
            times[key].append(ns * 1e-6)
      require(np.max(np.abs(vector)) <= 65504, 'FP16 boundary overflow')
      rounded = pooled_output(tail, feeds, vector.astype(np.float16).astype(np.float32))
      require(model_accuracy.input_digest(feeds) == digest, 'Changed pooled inputs')
      layer_row(row, 'fp16_cut_vs_wide', rounded, wide)
      layer_row(row, 'pooled_vs_wide', actual, wide)
      layer_row(row, 'pooled_vs_original', actual, original)
      head_counts(counts, actual, wide)
      outputs.update(actual.tobytes())
    rows[label], heads[label] = row, counts
  return dict(rows=rows, head_over=heads, outputs_sha256=outputs.hexdigest(),
              ms={k: timing_summary(v, count=24) for k, v in times.items()})


def pool_trial(spec, original, contract, identity, vendor, build, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import onnx_contract, prepare_engine
  graph, _, graph_sha, plan_sha = identity
  require((graph_sha, plan_sha) == (WIDE_GRAPH, FP32_SHA), 'Unexpected FP32 archive')
  require(prepare_engine.digest(Path(vendor.cudart.__file__)) == 'e125ce6092d4945270e2abb4beb9eb697885db18f613627c76badd813ee6f4c7',
          'Unexpected CUDA wrapper')
  samples, _ = line_samples(spec, original, graph, contract, progress)
  progress['phase'] = 'pool_extract'
  prefix, tail = pooled_graphs(graph.read_bytes())
  pool_controls(samples, prefix, tail, progress)
  progress['phase'] = 'pool_build'
  with sealed_file(prefix) as path:
    bindings = onnx_contract.inspect_model(path, POOL_SHA)
  plan = bench_plan(prefix, vendor.trt, build, progress, layers=True, pooled=True)
  del prefix
  pin = hashlib.sha256(plan).hexdigest()
  with ExitStack() as stack:
    last, = cpu_references(stack, stack.enter_context(sealed_file(tail)), None, progress)
    progress['phase'] = 'pool_load'
    gpu = stack.enter_context(mapped_plan(vendor, stack.enter_context(sealed_file(plan)), bindings, pool_digest=pin))
    del plan, tail
    progress['phase'] = 'pool_replay'
    result = pool_replay(samples, gpu, last)
    progress['phase'] = 'pool_cleanup'
  return dict(result, status='pooled_vision_measured', cases=24, passes=2, mapped_bytes=gpu.mapped_bytes,
              prefix_sha256=POOL_SHA, suffix_sha256=TAIL_SHA, plan_sha256=pin, cpu_runtime=progress['cpu_runtime'],
              cpu_control_identical=True, replay_identical=True, engine_built=True, numerical_equivalence_verified=False)


# One temporary FP32 engine exposes all cuts. The ARM suffix is a control for the original runtime only.
STAGE_BYTES = 2363392
USB_BALANCED = False
STAGE_SHA = 'cd78934050b9c234ab852bbc78f9634407ff60457682dff429454d43bfb38147'
ARM_STEM_SHA = 'b9e49b82f1d0b7020e1256c20f6a339e7ea01cc2d9b7d29449c25b67bba8ed17'
ARM_TAP = 'InsertedPrecisionFreeCast_vision/gelu_2'
STAGE_SHAPES = {'vision/gelu_2': (1, 64, 32, 64), 'vision/add_3': (1, 128, 16, 32), POOL_TENSOR: (1, 1024)}
STAGE_TAILS = {
  'view': (POOL_TENSOR, 'nexo_heads', TAIL_SHA),
  'middle': ('vision/add_3', 'middle', '5c0f2eeeb37b954a62a63b734fb537dd1dc6d1db5a4c9db17519f97527417aa6'),
  'stem': ('vision/gelu_2', 'stem', '5e7e868710fdf5e810abe10c0829689ae8775b82775d466ebaaf53aeb3b269bb'),
  'arm_control': ('vision/gelu_2', 'armbody', '79b312625ad2e4aad32b549de41b857c201580300ceab0cf9f398a80e76d66bb'),
}


BALANCED_SHA = '137884b6d0a3f924838063b1a30a5e7c89d18e113001f543d0c6328dc2d18bc2'
BALANCED_BYTES = 1839104
BALANCED_SHAPES = {'vision/add_6': (1, 256, 8, 16), 'vision/add_9': (1, 256, 8, 16), POOL_TENSOR: (1, 1024)}
BALANCED_TAILS = {
  'view': STAGE_TAILS['view'],
  'block9': ('vision/add_9', 'block9', '057846b4e9e0b67224607157073c43beab032b657e12e272c67a2c7f7fc64a22'),
  'block6': ('vision/add_6', 'block6', 'dc1162e80946a10778bb5fd2a51c76bffc52157233290b5d5060da822859f37e'),
}
BALANCED_PATHS = (*BALANCED_TAILS, 'native2')


USB_SPACED = False
SPACED_PATHS = ('view_pair', 'view_spaced', 'native_screened')
COPY_GAP_MS = 5
USB_PAIRED = False
PAIRED_SHA = 'fa5e5e10836310d6f010b250d0edf15185b37d8c625b8edb57ec071452c65f33'
PAIRED_BYTES = 1708032
PAIRED_PATHS = ('view', 'view_pair', 'block6', 'native_checked')
DUAL_PATHS = ('view_pair', 'block6')
USB_BRIDGE = False
BRIDGE_SHA = '8d4417674c15c67ba57179c41d2899524e59e08794d7b871e83918a24b76954c'
BRIDGE_BYTES = 2756608
BRIDGE_SHAPES = {'vision/gelu_2': (1, 64, 32, 64), 'vision/add_1': (1, 64, 32, 64),
                 'vision/add_6': (1, 256, 8, 16), POOL_TENSOR: (1, 1024)}
PAIRED_SHAPES = {k: BRIDGE_SHAPES[k] for k in ('vision/add_6', POOL_TENSOR)}
BRIDGE_TAILS = {
  'view': STAGE_TAILS['view'],
  'block6': BALANCED_TAILS['block6'],
  'arm_control': STAGE_TAILS['arm_control'],
  'arm_first': ('vision/add_1', 'armrest', 'bd4c35582f88b6725614d093ef4be408a9ce98076affc69775fa2472976c9a41'),
}
BRIDGE_PATHS = tuple(BRIDGE_TAILS)


def tail_input(key):
  tap = STAGE_TAILS[key][0]
  return 'InsertedPrecisionFreeCast_' + tap if key in ('arm_control', 'arm_first') else tap


def cadence_parts(model, stack, *, arm=False, arm_key='arm_control'):
  """Keep immutable halves in sealed RAM. Use the exact ORT export for the native control."""
  from onnx import TensorProto, helper
  require(hashlib.sha256(model.SerializeToString()).hexdigest() == (ARM_EXPORT if arm else WIDE_GRAPH), 'Unexpected cadence model')
  images, other = model.graph.input[:2], model.graph.input[2:]
  require(tuple(v.name for v in images) == IMAGES, 'Unexpected cadence images')
  keys = [arm_key] if arm else [key for key in STAGE_TAILS if key not in ('arm_control', 'arm_first')]
  taps = {k: helper.make_tensor_value_info(tail_input(arm_key) if arm else k, TensorProto.FLOAT, shape)
          for k, shape in STAGE_SHAPES.items() if not arm or k == STAGE_TAILS[arm_key][0]}
  def part(name, inputs, outputs, pin):
    return stack.enter_context(sealed_file(cut_stage(model, name, inputs, outputs, pin)))
  stage_name, stage_sha = ('bridge' if USB_BRIDGE else 'balance' if USB_BALANCED else 'stages'), STAGE_SHA
  if USB_PAIRED:
    stage_name = 'paired'
  if arm:
    stage_name, stage_sha = ('armstem', ARM_STEM_SHA) if arm_key == 'arm_control' else (
      'armfirst', '5e016579f730febb459e2efe92f745343b9c5b877b41126a3c2cb9ea54583e8d')
  stage = part(stage_name, images, list(taps.values()), stage_sha)
  tails = {key: part(name, [taps[tap], *other], list(model.graph.output), pin)
           for key, (tap, name, pin) in STAGE_TAILS.items() if key in keys}
  return stage, tails


def cadence_controls(prefix, tails, samples, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  for key, path in tails.items():
    with ExitStack() as stack:
      first, last = cpu_references(stack, prefix, path, progress)
      progress['phase'] = 'cpu_control_' + key
      native = key in ('arm_control', 'arm_first')
      name = tail_input(key)
      for batch in samples.values():
        for feeds, original, digest, wide in batch:
          vector = first.run({k: feeds[k] for k in IMAGES})[name]
          args = {k: v for k, v in feeds.items() if k not in IMAGES}
          args[name] = vector
          actual = snapshot(last.run(args))
          require(actual.tobytes() == (original if native else wide).tobytes()
                  and model_accuracy.input_digest(feeds) == digest, 'Partition control changed: ' + key)


def cadence_static(samples, gpu, tail, key):
  import numpy as np
  from jetlink.queues import _U8_TO_F16_BITS
  from openpilot.tools.jetson import model_accuracy
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  tap = STAGE_TAILS[key][0]
  counts, rows, per_set = [0]*len(PACK_WIDTHS), {}, []
  for batch in samples.values():
    before = sum(counts)
    for feeds, original, digest, wide in batch:
      args = {k: v for k, v in feeds.items() if k not in IMAGES}
      for name in IMAGES:
        src, dst = feeds[name], gpu.host_input(name)
        require(src.dtype == np.uint8 and dst.dtype == np.float16 and src.shape == dst.shape, 'Unexpected image contract')
        np.take(_U8_TO_F16_BITS, src, out=dst.view(np.uint16), mode='clip')
        require(dst.tobytes() == src.astype(np.float16).tobytes(), 'Image conversion changed')
      for attempt in range(2):
        result = gpu.run_without_graph()
        validate_outputs(result, STAGE_SHAPES)
        args[tail_input(key)] = result[tap]
        actual = snapshot(tail.run(args))
        current = result[tap].tobytes(), actual.tobytes()
        if not attempt:
          prior = current
        else:
          require(prior == current, 'Unstable boundary or output')
      require(model_accuracy.input_digest(feeds) == digest, 'Changed cadence input')
      layer_row(rows, 'wide', actual, wide)
      layer_row(rows, 'original', actual, original)
      head_counts(counts, actual, wide)
    per_set.append(sum(counts) - before)
  return dict(rows, head_over=counts, cohort_over=per_set)


def cadence_sequence(spec, session, *, gpu=None, key=None, references=None):
  """Fresh independent feedback per run. Measure delivery from release time, including wakeup jitter."""
  import numpy as np
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  queue = PolicyQueues(spec)
  packed = np.zeros(spec.packed_nelem, np.float32)
  rng = np.random.default_rng(2019)
  measured = gpu is not None
  results = []
  if measured:
    tap = STAGE_TAILS[key][0]
    dest = {k: gpu.host_input(k) if k in IMAGES else np.empty(shape, np.float16) for k, shape in spec.input_shapes.items()}
    args = {k: v for k, v in dest.items() if k not in IMAGES}
    timing = {k: [] for k in ('queue', 'gpu', 'tail', 'total')}
    period, misses, skipped = 50000000, 0, 0
    deadline = None
  for i in range(FRAMES):
    frame = rng.integers(0, 256, spec.warped_shape, dtype=np.uint8)
    if i % 5 == 0:
      frame.fill((i*17) % 256)
    packed[:8] = 0
    packed[i % 8] = 1
    packed[8:12] = [1, 0, i/FRAMES, -.125]
    if measured:
      if deadline is None:
        deadline = time.perf_counter_ns()
      left = deadline - time.perf_counter_ns()
      if left > 0:
        time.sleep(left * 1e-9)
      start = time.perf_counter_ns()
      queue.step_into(frame, packed, dest)
      prepared = time.perf_counter_ns()
      features = gpu.run_without_graph()
      synced = time.perf_counter_ns()
      validate_outputs(features, STAGE_SHAPES)
      args[tail_input(key)] = features[tap]
      actual = snapshot(session.run(args))
    else:
      feeds = queue.step(frame, packed)
      for name in IMAGES:
        feeds[name] = feeds[name].astype(np.uint8)
      actual = snapshot(session.run(feeds))
    packed[-spec.feat_dim:] = actual[spec.output_slices['hidden_state']]
    results.append(actual)
    if measured:
      end = time.perf_counter_ns()
      for name, ns in (('queue', prepared-start), ('gpu', synced-prepared), ('tail', end-synced), ('total', end-deadline)):
        timing[name].append(ns * 1e-6)
      deadline += period
      if end > deadline:
        misses += 1
        lost = (end-deadline + period-1)//period
        skipped += lost
        deadline += lost*period
  if not measured:
    return results
  report = {}
  for name, baseline in references.items():
    first = 0
    for i, (actual, expected) in enumerate(zip(results, baseline, strict=True), 1):
      layer_row(report, name, actual, expected)
      if not first and report[name][0]:
        first = i
    report[name].append(first)
  return dict(report, misses=misses, skipped=skipped, ms={k: timing_summary(v, count=FRAMES) for k, v in timing.items()})


def cadence_trial(spec, original, contract, identity, vendor, build, progress, *, usb=False):
  from contextlib import ExitStack
  import onnx
  from openpilot.tools.jetson import onnx_contract, prepare_engine
  graph, _, graph_sha, plan_sha = identity
  require((graph_sha, plan_sha) == (WIDE_GRAPH, FP32_SHA), 'Unexpected cadence archive')
  require(prepare_engine.digest(Path(vendor.cudart.__file__)) == 'e125ce6092d4945270e2abb4beb9eb697885db18f613627c76badd813ee6f4c7',
          'Unexpected CUDA wrapper')
  if usb:
    progress['phase'] = 'usb_preflight'
    with usb_decode():
      usb_interface()
  samples, options = line_samples(spec, original, graph, contract, progress)
  with ExitStack() as files:
    progress['phase'] = 'cadence_partitions'
    prefix, tails = cadence_parts(onnx.load(graph), files)
    cadence_controls(prefix, tails, samples, progress)
    if USB_SPACED:
      progress['phase'] = 'arm_partitions'
      tails['native_screened'] = arm_files(cpu_execution_graph(original, options, samples), files)
    if not USB_PAIRED and (not USB_BALANCED or USB_BRIDGE):
      arm_model = cpu_execution_graph(original, options, samples)
      for key in (('arm_control', 'arm_first') if USB_BRIDGE else ('arm_control',)):
        stem, control = cadence_parts(arm_model, files, arm=True, arm_key=key)
        cadence_controls(stem, control, samples, progress)
        tails.update(control)
      del arm_model
    if not usb:
      references = {}
      for name, path in (('original', original), ('wide', graph)):
        with ExitStack() as stack:
          ref, = cpu_references(stack, path, None, progress)
          progress['phase'] = 'sequence_' + name
          references[name] = cadence_sequence(spec, ref)
    progress['phase'] = 'cadence_build'
    bindings = onnx_contract.inspect_model(prefix, STAGE_SHA)
    plan = bench_plan(prefix.read_bytes(), vendor.trt, build, progress, layers=True, pooled=True, cadence=True)
    pin = hashlib.sha256(plan).hexdigest()
    progress['phase'] = 'cadence_load'
    paths = {}
    with sealed_file(plan) as sealed, mapped_plan(vendor, sealed, bindings, pool_digest=pin, cadence=True) as gpu:
      del plan
      if usb:
        paths = usb_paths(spec, gpu, tails, original, graph, samples, progress)
      else:
        for key, path in tails.items():
          with ExitStack() as stack:
            tail, = cpu_references(stack, path, None, progress)
            progress['phase'] = 'static_' + key
            row = cadence_static(samples, gpu, tail, key)
            progress['phase'] = 'sequence_' + key
            row['sequence'] = cadence_sequence(spec, tail, gpu=gpu, key=key, references=references)
            paths[key] = row
      progress['phase'] = 'cadence_cleanup'
  if usb:
    return dict(status='usb_measured', cases=24, frames=usb_count(USB_BALANCED)+1, period_ms=50, paths=paths, mapped_bytes=gpu.mapped_bytes,
                prefix_sha256=STAGE_SHA, plan_sha256=pin, cpu_control_identical=True, engine_built=True, numerical_equivalence_verified=False)
  return dict(status='cadence_measured', cases=24, frames=FRAMES, period_ms=50, paths=paths, mapped_bytes=gpu.mapped_bytes,
              prefix_sha256=STAGE_SHA, plan_sha256=pin, cpu_control_identical=True, replay_identical=True,
              engine_built=True, numerical_equivalence_verified=False)


# Separate disconnected-bench protocol. Never negotiate temporal dependencies on a production connection.
USB_PATHS = ('view', 'middle', 'stem', 'arm_control', 'native4')
IMAGE_SIZE = 393216
RAW_SIZE = IMAGE_SIZE + 2096


def usb_tag(secret, kind, seq, payload):
  import hmac
  import struct
  # Keep the JLNK tag domain intact without allocating another full raw image.
  signer = hmac.new(secret, struct.pack('<II', kind, seq), 'sha256')
  signer.update(payload)
  return signer.digest()


class PairedUSB:
  """Two independent JLNK streams for a single synthetic feedback loop. Never enqueue a second inference."""
  @staticmethod
  def options(key, spaced, *, request=False, immediate=False):
    eager = key in ('native_eager', 'native_control', 'native_tuned')
    gap = COPY_GAP_MS if spaced and not eager and key not in ('view_pair', 'transport_pair') else 0
    # Separate the two gadget writes while Jetson can already run the first copy.
    if request and key in ('native_control', 'native_tuned') and not (immediate and key == 'native_tuned'):
      gap = COPY_GAP_MS
    return dict(gap_ms=gap, eager=eager, recovery=key == 'native_tuned')

  pace_copy = None
  RESCUED_QUEUE_MS = 3
  QUEUE_CHECK_MS = 9
  RECHECK_MS = 16
  FRONT_REPLY_MS = MIDDLE_REPLY_MS if JETLINK_MIDDLE else 4
  REPLY_CHECK_MS = 7
  RESCUED_CHECK_MS = 2
  LATE_CHECK_MS = 12
  # Last resort for missed TCP_INFO samples. Neither deadline replaces the 250 ms cutoff.
  REQUEST_SILENCE_MS = 110
  FOLLOWUP_MS = 12
  NEXT_REQUEST_MS = FUSED_RETRY_MS if JETLINK_FUSED else MIDDLE_RETRY_MS if JETLINK_MIDDLE else 120
  REPLY_SILENCE_MS = MIDDLE_GRACE_MS if JETLINK_MIDDLE else 15

  def __init__(self, links, count, *, gap_ms=0, eager=False, reserve=None, receive_reserve=False, duplex=False, recovery=False):
    require(len(links) == 2 and links[0].sock is not links[1].sock, 'Expected two TCP streams')
    require(gap_ms in (0, COPY_GAP_MS), 'Unsupported copy spacing')
    self.eager = eager
    self.early_copies = 0
    self.partial_deferred = 0
    self.gap_ms = gap_ms
    self.links = links
    self.lane_start = self.lane_last = None
    self.gap_range = [float('inf'), 0.]
    self.both_retrans = 0
    self.count = count
    self.next_rx = [2, 2]
    self.pending = {}
    self.next_frame = 2
    self.secondary_first = self.max_pending = 0
    require(not (receive_reserve or duplex) or reserve is not None, 'Missing request reserve')
    require(reserve is None or all(reserve.sock is not lane.sock for lane in links), 'Reserve must be independent')
    self.reserve = reserve
    self.receive_reserve = receive_reserve
    self.duplex = duplex
    require(not recovery or duplex, 'Recovery requires paired reserve')
    self.recovery = recovery
    self.split_first = JETLINK_FUSED and recovery and receive_reserve
    self.intake = JETLINK_SOAK and recovery
    self.three_way = JETLINK_PANEL and recovery
    self.receipts, self.last_intake = 0, 1
    self.intake_retries = 0
    self.quick_ack = recovery
    self.reserve_quick_ack = recovery
    self.reserve_ack_hints = 0
    self.ack_hints = self.followups = self.followup_seq = self.recheck_copies = 0
    self.outq_copies = self.fast_outq = self.queue_seq = 0
    self.front_rescues = self.partial_acks = 0
    self.unknown_pair = False
    self.last_aux_sent = self.early_aux = 0
    self.request_started = None
    self.silence_copies = 0
    self.reply_due = None
    self.primary_received = None
    self.reply_count = self.reply_bytes = 0
    self.reply_retrans = None
    self.reply_frames = {}  # Comma only, keyed by zero-based frame, including late copies.
    self.reserve_done = not (receive_reserve or duplex)
    self.rescue_count = self.rescue_first = self.rescue_bytes = 0
    self.last_rescue = 1
    self.history = {}  # hashes only, one entry per steady request
    self.last_probe = None

  @staticmethod
  def _read_lane(link, secret, kind, seq, maximum, deadline, cap=.0008):
    # Readiness can outlive the absolute deadline. A fragment must not
    # restart the per-lane allowance, even on the last or reserve stream.
    timeout = cap
    if deadline is not None:
      left = deadline-time.monotonic()
      require(left > 0, 'Paired USB receive expired')
      timeout = left if cap is None else min(cap, left)
    payload = usb_receive(link, secret, kind, seq, maximum, timeout=timeout)
    if deadline is not None:
      require(time.monotonic() < deadline, 'Paired USB receive expired')
    return payload

  def read_reserve(self, secret, kind, seq, *, deadline=None):
    # The auxiliary stream has a contiguous authenticated sequence of its own.
    # Include the original request ID inside the authenticated payload.
    count = self.rescue_count if self.receive_reserve else self.reply_count+self.receipts
    packet = self._read_lane(self.reserve, secret+b'reserve', kind, count+1, 8196, deadline)
    if packet == b'end':
      require(seq == self.count+2, 'Early reserve receipt')
      self.reserve_done = True
      return None
    frame = int.from_bytes(packet[:4], 'little')
    if len(packet) == 4 and self.intake and not self.receive_reserve:
      require(self.last_intake < frame <= min(seq, self.count+1), 'Invalid intake receipt')
      if self.three_way:
        self.acknowledge(self.reserve, auxiliary=True)
      self.last_intake = frame
      self.receipts += 1
      return None
    require(len(packet) > 4 and self.last_rescue < frame <= min(seq, self.count+1), 'Invalid reserve frame')
    self.last_rescue = frame
    if self.receive_reserve:
      self.rescue_count += 1
    else:
      self.reply_count += 1
      if self.three_way:
        self.acknowledge(self.reserve, auxiliary=True)
      self.reply_frames[frame-1] = frame == seq
    data = packet[4:]
    digest = hashlib.sha256(data).digest()
    if frame < seq:
      require(self.history.get(frame) == digest, 'Conflicting reserve copy')
      return None
    require(len(self.pending) < 20, 'Reserve backlog exceeded')
    self.history[seq] = self.pending[seq] = digest
    self.max_pending = max(self.max_pending, len(self.pending))
    self.primary_received = None
    self.rescue_first += 1
    self.next_frame += 1
    return data

  def send_aux(self, secret, kind, seq, payload, until=None):
    require(self.last_aux_sent < seq and 2 <= seq <= self.count+1 and 0 < len(payload) <= 8192,
            'Invalid reserve transmission')
    timeout = .02 if until is None else min(.02, until-time.monotonic())
    require(timeout > 0, 'Expired before reserve write')
    count = self.reply_count+self.receipts if self.receive_reserve else self.rescue_count
    usb_send(self.reserve, secret+b'reserve', kind, count+1, seq.to_bytes(4, 'little')+payload, timeout=timeout)
    self.last_aux_sent = seq
    if self.receive_reserve:
      self.reply_bytes += self.reserve.last_send['bytes_written']
      self.reply_count += 1
    else:
      self.rescue_count += 1
      self.rescue_bytes += self.reserve.last_send['bytes_written']
      self.last_probe['rescued'] = True

  def silence_copy(self, secret, kind, seq, payload, deadline):
    # Called only while still awaiting the current reply (Comma) or the next request (Jetson).
    # One identical copy, sharing the ordinary reserve sequence and quota with ACK-based recovery.
    if self.duplex and not self.reserve_done and self.last_aux_sent < seq:
      self.send_aux(secret, kind, seq, payload, deadline)
      self.silence_copies += 1

  def acknowledge(self, link, *, auxiliary=False):
    # A transient hint on this bench socket only. Never let reserve support affect primary ACKs.
    import socket
    if not (self.reserve_quick_ack if auxiliary else self.quick_ack):
      return
    try:
      link.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
    except (AttributeError, OSError):
      if auxiliary:
        self.reserve_quick_ack = False
      else:
        self.quick_ack = False
    else:
      if auxiliary:
        self.reserve_ack_hints += 1
      else:
        self.ack_hints += 1

  def request_timer(self, secret, kind, seq, payload, until, start):
    # Without TCP_INFO, one slow silence rescue earns at most one earlier follow-up.
    # Never rearm on that follow-up, a known ACK state, or an unrelated sequence.
    blind = self.recovery and self.last_probe.get('after_pair') == [None, None]
    fast = blind and self.followup_seq == seq
    def retry():
      if self.last_aux_sent < seq and not self.reserve_done:
        self.silence_copy(secret, kind, seq, payload, until)
        if fast:
          self.followups += 1
        elif blind:
          self.followup_seq = seq+1
    delay = self.FOLLOWUP_MS if fast else self.REQUEST_SILENCE_MS
    return start+delay*.001, retry

  @staticmethod
  def queued_bytes(lane):
    # Linux TCP SIOCOUTQ includes unacknowledged and unsent bytes. Sample only our own test connections.
    import socket
    import struct
    import termios
    try:
      if lane.sock.family == socket.AF_INET:
        queued, = struct.unpack('=i', fcntl.ioctl(lane.sock, termios.TIOCOUTQ, bytes(4)))
        return max(0, queued)
    except (AttributeError, ValueError, OSError, struct.error):
      pass
    return None

  def check_front_reply(self, secret, kind, seq, payload, deadline, sent_at):
    # A fast reply can precede the second request. Do not mistake the intentional copy gap for a stall.
    if self.primary_received is None or sent_at-self.primary_received < COPY_GAP_MS*.001:
      return
    if self.last_aux_sent >= seq or self.reserve_done:
      return
    pending = tcp_outage(self)
    if len(pending) != 2 or not all(row and row['unacked'] for row in pending):
      return
    queued = [self.queued_bytes(lane) for lane in self.links]
    if all(queued):
      # SIOCOUTQ covers unsent and unacknowledged bytes. A short tail suggests progress.
      # Preserve the 7 ms recheck and all later recovery timers.
      if JETLINK_BUNDLE and min(queued) < len(payload):
        self.partial_acks += 1
        return
      self.send_aux(secret, kind, seq, payload, deadline)
      self.front_rescues += 1

  def early_queue(self, secret, kind, seq, payload, deadline):
    # Both TCP_INFO samples were missing. Only act if they are still missing and BOTH queues are nonempty.
    # Leave the 16 ms check armed for ambiguous samples. send_aux shares one quota with every other timer.
    if self.last_aux_sent >= seq or self.reserve_done:
      return
    if all(self.queued_bytes(lane) for lane in self.links) and not any(tcp_outage(self)):
      self.send_aux(secret, kind, seq, payload, deadline)
      self.queue_seq = seq
      self.fast_outq += 1
      self.outq_copies += 1
      self.recheck_copies += 1

  def recover_outstanding(self, secret, kind, seq, payload, deadline, *, recheck=False):
    # Timers expire inside the receive loop. Never repeat an early or silence copy.
    if self.last_aux_sent >= seq or self.reserve_done:
      return False
    pending = [row['unacked'] if row else None for row in tcp_outage(self)]
    self.unknown_pair = pending == [None, None]
    use_queue = recheck and None in pending and 0 not in pending
    if use_queue:
      # Never override a known ACK. Both primary queues need positive evidence.
      pending = [self.queued_bytes(lane) for lane in self.links]
    if not all(pending):
      return pending != [0, 0]
    self.send_aux(secret, kind, seq, payload, deadline)
    if recheck:
      self.recheck_copies += 1
      self.outq_copies += int(use_queue)
      if use_queue:
        self.queue_seq = seq
    return False

  def paired_send(self, secret, kind, seq, payload, *, until=None):
    if seq == 1 and self.split_first and not self.receive_reserve:
      return split_send(self, secret, kind, payload, until)
    # Startup replies and final receipts stay on one connection.
    if seq in (1, self.count+2):
      timeout = 1 if until is None else until-time.monotonic()
      require(timeout > 0, 'Expired before initial transfer')
      usb_send(self.links[0], secret, kind, seq, payload, timeout=timeout)
      self.last_send = self.links[0].last_send
      if self.duplex and self.receive_reserve and seq == self.count+2:
        usb_send(self.reserve, secret+b'reserve', kind, self.reply_count+self.receipts+1, b'end', timeout=.02)
        # native_usb_trial builds its report after usb_listener closes the sockets.
        self.reply_retrans = tcp_retrans(self.reserve)
      return
    require(2 <= seq <= self.count+1 and len(payload) <= 8192, 'Oversized paired frame')
    if self.duplex and not self.receive_reserve:
      self.request_started = (seq, time.monotonic())
    # A previous reserve winner can expose a two-lane stall even without TCP_INFO.
    # Stop following the reserve as soon as one primary catches up.
    # Still send and authenticate both ordinary copies. Do not retry the model or reuse a stale result.
    if self.intake and self.receive_reserve and self.last_rescue == seq:
      # Both primaries lost the request race. Do not wait on those same queues for the response.
      self.send_aux(secret, kind, seq, payload, until)
    if self.duplex and self.last_aux_sent == seq-1:
      previous = [row['unacked'] if row else None for row in tcp_outage(self)]
      # The server has already read this request. The client has read the prior reply.
      received = seq if self.receive_reserve else seq-1
      behind = (self.last_rescue == received and received in self.pending and
                all(n <= received for n in self.next_rx))
      # On Comma, unread primary replies may already be queued after recovery.
      # Let them catch up instead of creating a self-sustaining reserve loop.
      if behind and not self.receive_reserve:
        behind = not select.select([lane.sock for lane in self.links], [], [], 0)[0]
      # A request-only stall leaves no missing replies. Reconfirm both queues on every frame.
      queued = (self.recovery and not self.receive_reserve and not self.reserve_done and self.queue_seq == seq-1
                and previous == [None, None] and all(self.queued_bytes(lane) for lane in self.links))
      if behind or queued or (len(previous) == 2 and all(previous)):
        if not self.receive_reserve:
          self.last_probe = dict(frame=seq-1, before_pair=previous, missing_pair=behind, rescued=False)
        self.send_aux(secret, kind, seq, payload, until)
        if queued:
          self.queue_seq = seq
        self.early_aux += 1
    immediate = self.three_way and not self.receive_reserve and not self.gap_ms
    first_done = 0
    for lane, link in enumerate(self.links):
      if lane and self.pace_copy:
        self.pace_copy(self, seq, until)
      if lane and immediate:
        self.copy_gap_ns = time.perf_counter_ns()-first_done
      if lane and self.gap_ms:
        since = time.perf_counter_ns()
        time.sleep(self.gap_ms / 1000)
        gap = (time.perf_counter_ns()-since)*1e-6
        self.gap_range = [min(gap, self.gap_range[0]), max(gap, self.gap_range[1])]
      timeout = .02 if until is None else min(.02, until-time.monotonic())
      require(timeout > 0, 'Expired before paired send')
      usb_send(link, secret + b'pair' + bytes([lane]), kind, seq, payload, timeout=timeout)
      if not lane and immediate:
        first_done = time.perf_counter_ns()
    self.last_send = dict(bytes_written=sum(link.last_send['bytes_written'] for link in self.links))
    if self.duplex and self.receive_reserve and self.last_aux_sent != seq:
      # Reuse the exact encoded response. Never start another inference or delay a ready request.
      now = time.monotonic()
      delay = self.REPLY_CHECK_MS
      if self.primary_received is None or now-self.primary_received >= .200:
        # Both primary lanes may still be stalled, or the 250 ms outage limit is approaching.
        delay = self.RESCUED_CHECK_MS
      elif now-self.primary_received >= .050:
        # Already over budget. Allow delayed ACKs before adding a third copy.
        delay = self.LATE_CHECK_MS
      self.reply_due = (now+delay*.001, kind, seq, payload, delay)

  @staticmethod
  def duplicate_available(lane, payload_size):
    # Only eagerly consume a redundant NCM copy when the whole expected frame is queued.
    import struct
    from openpilot.selfdrive.modeld.jetlink import protocol as wire
    size = wire.HEADER_SIZE + 32 + payload_size
    try:
      import termios
      queued, = struct.unpack('=i', fcntl.ioctl(lane.sock, termios.FIONREAD, bytes(4)))
      return queued + lane.rx.available >= size + int(size % wire.PACKET_MULTIPLE == 0)
    except (AttributeError, ImportError, OSError, TypeError, ValueError, struct.error):
      return True  # Try a bounded read, but never assume a fragment after an unverified timeout.

  def paired_receive(self, secret, kind, seq, maximum, *, until=None, observations=None, poll_at=()):
    deadline = time.monotonic() + 2 if until is None else until
    result = self._receive_pair(secret, kind, seq, maximum, deadline, observations, poll_at)
    # The optional duplicate path may have timed out or inspected a
    # partial frame after the first read. Never release a late response.
    require(time.monotonic() < deadline, 'Paired USB receive expired')
    return result

  def _receive_pair(self, secret, kind, seq, maximum, deadline, observations, poll_at):
    from openpilot.tools.jetson.transport.base import LinkTimeout
    if seq == 1:
      if self.split_first and self.receive_reserve:
        links = (*self.links, self.reserve) if self.three_way else self.links
        return split_receive(links, secret, kind, maximum, deadline)
      return self._read_lane(self.links[0], secret, kind, seq, maximum, deadline, cap=None)
    require(seq == self.next_frame and seq <= self.count+2, 'Invalid paired sequence')
    final = seq == self.count+2
    check_reply = retry_reply = polled = None
    if self.reply_due is not None:
      when, response_kind, previous, payload, delay = self.reply_due
      self.reply_due = None
      require(previous == seq-1 and observations is None, 'Invalid reply recovery sequence')
      # Taking the timer list as an argument avoids a cycle that retains early replies.
      def check_reply(remaining):
        unclear = self.recover_outstanding(secret, response_kind, previous, payload, deadline)
        if self.recovery and unclear:
          second = when + (self.RECHECK_MS-delay)*.001
          if second < retry:
            remaining.insert(0, (second, lambda: self.recover_outstanding(
              secret, response_kind, previous, payload, deadline, recheck=True)))
          # A reserve-first request has already spent a recovery interval on the same USB link.
          queue_ms = self.RESCUED_QUEUE_MS if self.primary_received is None else self.QUEUE_CHECK_MS
          early = when + (queue_ms-delay)*.001
          if self.unknown_pair and when < early < min(second, retry):
            remaining.insert(0, (early, lambda: self.early_queue(secret, response_kind, previous, payload, deadline)))
      observations = [(when, check_reply)]
      if JETLINK_FRONT and self.recovery and delay == self.REPLY_CHECK_MS:
        early_at = when - (delay-self.FRONT_REPLY_MS)*.001
        observations.insert(0, (early_at, lambda: self.check_front_reply(secret, response_kind, previous, payload, deadline, when-delay*.001)))
      # A lost ACK observation used to leave no further chance to rescue the reply.
      # Allow the normal two-slot interval for the next request. An auxiliary winner
      # may already have spent 110 ms waiting, so count from the reply in that case.
      retry = time.monotonic() + self.REPLY_SILENCE_MS*.001
      if self.primary_received is not None:
        retry = max(retry, self.primary_received + self.NEXT_REQUEST_MS*.001)
      def retry_reply():
        # A 150 ms slot gap is normal after a >100 ms frame. Require the authenticated
        # duplicate of this exact request before treating silence as a missing response.
        if self.last_rescue == previous and time.monotonic() >= retry:
          self.silence_copy(secret, response_kind, previous, payload, deadline)
      observations.append((retry, retry_reply))
    while self.pending or not final or not self.reserve_done:
      # TCP transport reads exactly one message and keeps partial data on timeout.
      # Give the other connection a turn even if only a header reached the first.
      lanes = sorted((j for j in (0, 1) if self.next_rx[j] < seq or not final), key=self.next_rx.__getitem__)
      left = deadline - time.monotonic()
      sockets = [self.links[j].sock for j in lanes]
      if not self.reserve_done:
        sockets.append(self.reserve.sock)
      require(sockets and left > 0, 'Paired USB receive expired')
      if observations:
        when, capture = observations[0]
        left = min(left, when-time.monotonic())
        # When Comma wakes late, service an already queued reply before sending a redundant request.
        # One nonblocking poll per due time. A fragment, old copy or missing reply cannot starve recovery.
        if left <= 0 and when != polled and when in poll_at:
          polled, left = when, 0
        elif left <= 0:
          observations.pop(0)
          if capture is check_reply:
            capture(observations)
          else:
            capture()
          continue
      ready, _, _ = select.select(sockets, [], [], left)
      if not self.reserve_done and self.reserve.sock in ready:
        try:
          rescued = self.read_reserve(secret, kind, seq, deadline=deadline)
        except LinkTimeout:
          rescued = None
        else:
          # The authenticated copy can arrive after the timer has already fired.
          if rescued is None and retry_reply is not None:
            retry_reply()
        if rescued is not None:
          require(len(rescued) <= maximum, 'Oversized reserve request')
          # A reserve winner still owes both ordinary requests. Check
          # complete, queued copies before the caller can run inference.
          if self.eager and self.receive_reserve:
            for lane in lanes:
              self._eager_copy(secret, kind, seq, maximum, deadline, lane, len(rescued), reserve_first=True)
          return rescued
      for j in lanes:
        link, expected = self.links[j], self.next_rx[j]
        if link.sock not in ready:
          continue
        try:
          data = self._read_lane(link, secret + b'pair' + bytes([j]), kind, expected, 8192, deadline)
        except LinkTimeout:
          continue
        self.acknowledge(link)
        self.next_rx[j] += 1
        digest = hashlib.sha256(data).digest()
        if expected < seq:
          require(self.pending.get(expected) == digest, 'Conflicting paired copy')
          # A reserve winner still owes BOTH normal copies.
          if min(self.next_rx) > expected:
            del self.pending[expected]
          continue
        require(len(data) <= maximum and len(self.pending) < 20, 'Paired USB backlog or length exceeded')
        if self.receive_reserve or self.duplex:
          self.history[seq] = digest
        self.pending[seq] = digest
        self.max_pending = max(self.max_pending, len(self.pending))
        if self.duplex and self.receive_reserve:
          self.primary_received = time.monotonic()
        self.secondary_first += j
        self.next_frame += 1
        if self.eager:
          self._eager_copy(secret, kind, seq, maximum, deadline, 1-j, len(data))
        return data
    require(self.next_rx == [seq, seq], 'Incomplete paired replay')
    return self._read_lane(self.links[0], secret, kind, seq, maximum, deadline, cap=None)

  def _eager_copy(self, secret, kind, seq, maximum, deadline, lane, size, *, reserve_first=False):
    from openpilot.tools.jetson.transport.base import LinkTimeout
    # Do not wait for readiness or consume an older or future request.
    link = self.links[lane]
    if self.next_rx[lane] != seq or not select.select([link.sock], [], [], 0)[0]:
      return
    if (self.three_way or reserve_first) and not self.duplicate_available(link, size):
      # A complete but shorter copy is not a fragment. Inspect only the
      # header without consuming a prefix needed for a later receive.
      import socket
      from openpilot.selfdrive.modeld.jetlink import protocol as wire
      rx = link.rx
      header = bytes(rx.view[rx.start:min(rx.end, rx.start + wire.HEADER_SIZE)])
      if len(header) < wire.HEADER_SIZE:
        try:
          header += link.sock.recv(wire.HEADER_SIZE - len(header), socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except (BlockingIOError, InterruptedError):
          pass
      if len(header) == wire.HEADER_SIZE:
        require(wire.unpack_header(header)[5] == size + 32, 'Conflicting paired copy length')
      # A fragment still owes its digest on the next receive or final receipt.
      if not reserve_first:
        self.partial_deferred += 1
      return
    try:
      copy = self._read_lane(link, secret + b'pair' + bytes([lane]), kind, seq, maximum, deadline)
    except LinkTimeout:
      from openpilot.selfdrive.modeld.jetlink.protocol import Msg
      # Do not start inference or renew the read window after preemption
      # with a complete request still queued.
      if kind == Msg.INFER_REQ:
        require(not self.duplicate_available(link, size), 'Unverified paired copy')
      return
    require(self.pending[seq] == hashlib.sha256(copy).digest(), 'Conflicting paired copy')
    self.acknowledge(link)
    self.next_rx[lane] += 1
    if min(self.next_rx) > seq:
      del self.pending[seq]
    if not reserve_first:  # Reserve winners are counted separately by rescue_first.
      self.early_copies += 1

  def _idle_lanes(self):
    # A reserve winner owes both ordinary copies. Neither lane can
    # block verification of the other or expose the next request.
    return sorted((j for j in (0, 1) if self.next_rx[j] < self.next_frame), key=self.next_rx.__getitem__)

  def drain_idle(self, secret, kind, scheduled, *, deferred=None):
    # Verify delayed copies in the existing inter-frame slack. Never consume a new frame.
    from openpilot.tools.jetson.transport.base import LinkTimeout
    verified = 0
    if deferred is None:
      deferred = set()
    while self.pending:
      self.idle_lane = None
      if scheduled-time.perf_counter_ns() <= 2_000_000:
        break
      lanes = self._idle_lanes()
      require(lanes and all(self.next_rx[j] in self.pending for j in lanes), 'Invalid idle duplicate sequence')
      sockets = [self.links[j].sock for j in lanes if j not in deferred]
      # Never wait for a redundant response. Leave the next wake-up to the normal frame clock.
      ready = select.select(sockets, [], [], 0)[0] if sockets else []
      if not ready or scheduled-time.perf_counter_ns() <= 2_000_000:
        break
      lane = self.idle_lane = next(j for j in lanes if self.links[j].sock in ready)
      seq = self.next_rx[lane]
      link = self.links[lane]
      try:
        data = usb_receive(link, secret + b'pair' + bytes([lane]), kind, seq, 8192, timeout=.0008)
      except LinkTimeout:
        deferred.add(lane)  # Keep its prefix. Never restart its allowance in this drain.
        continue
      require(self.pending[seq] == hashlib.sha256(data).digest(), 'Conflicting paired copy')
      self.acknowledge(link)
      self.next_rx[lane] += 1
      if min(self.next_rx) > seq:
        del self.pending[seq]
      verified += 1
    return verified

  def sample_lanes(self):
    now = tuple(tcp_retrans(link) for link in self.links)
    if self.lane_start is None:
      self.lane_start = now
    else:
      delta = [a-b for a, b in zip(now, self.lane_last, strict=True)]
      require(min(delta) >= 0, 'TCP counter reset')
      self.both_retrans += int(all(delta))
    self.lane_last = now
    return sum(now)

  def summary(self):
    require(not self.pending and self.next_rx == [self.count+2]*2, 'Missing paired copies')
    result = dict(secondary_first=self.secondary_first, max_pending=self.max_pending, copies_verified=self.count)
    if self.recovery:
      if JETLINK_FRONT and self.receive_reserve:
        result['front_rescues'] = self.front_rescues
        if JETLINK_BUNDLE:
          result['partial_acks'] = self.partial_acks
      if self.intake:
        result['receipts'] = self.receipts
      result.update(ack_hints=self.ack_hints, quick_ack_supported=self.quick_ack, followups=self.followups,
                    recheck_copies=self.recheck_copies, outq_copies=self.outq_copies, fast_outq=self.fast_outq)
    if self.reserve is not None:
      require(self.reserve_done, 'Unverified reserve stream')
      result.update(rescue_count=self.rescue_count)
      if self.duplex:
        result.update(reply_rescues=self.reply_count, early_aux=self.early_aux, silence_copies=self.silence_copies)
        if self.receive_reserve:
          require(self.reply_retrans is not None, 'Missing reserve receipt counters')
          result.update(reply_rescue_bytes=self.reply_bytes, reserve_retrans=self.reply_retrans)
        else:
          result.update(reply_rescue_first=self.rescue_first)
          if self.three_way:
            result.update(reserve_ack_hints=self.reserve_ack_hints, reserve_quick_ack_supported=self.reserve_quick_ack)
      if self.receive_reserve:
        result.update(rescue_first=self.rescue_first)
      else:
        result.update(rescue_bytes=self.rescue_bytes, reserve_retrans=tcp_retrans(self.reserve))
    if self.eager:
      result['early_copies'] = self.early_copies
      if self.three_way:
        result['partial_deferred'] = self.partial_deferred
        if self.reserve is not None and hasattr(self.reserve, 'direct_writes'):
          lanes = (*self.links, self.reserve)
          result['sendmsg'] = dict(direct=sum(x.direct_writes for x in lanes), waited=sum(x.wait_writes for x in lanes))
    if self.lane_start is not None:
      totals = [a-b for a, b in zip(self.lane_last, self.lane_start, strict=True)]
      result.update(lane_retrans=totals, both_retrans_intervals=self.both_retrans, gap_ms=self.gap_ms)
    if self.gap_ms:
      result['copy_wait_range_ms'] = [round(v, 6) for v in self.gap_range]
    return result


class OpeningBlocks:
  """One lossless Zstd frame. Queue a complete first block before compressing the remaining rows."""
  pack_rest = image_crc = None

  def __init__(self, raw, state, compressor, *, three_way=False, early=False, packed_head=False, short_head=False, medium_head=False):
    import numpy as np
    import zlib
    import zstandard as zstd
    if three_way:
      self.short_head = short_head
      self.medium_head = medium_head
      self.raster(raw, state, compressor, early, packed_head)
      return
    data = bytearray(raw[:IMAGE_SIZE//2])
    data.extend(state)
    planes = np.frombuffer(data, np.uint8, IMAGE_SIZE//2).reshape(6, 128, 256)
    planes[3] -= planes[2]
    planes[2] -= planes[0]
    planes[1] -= planes[0]
    rows = planes.reshape(-1, 256)
    cut = 320
    self.tail = memoryview(data)[cut*256:]
    self.rows = rows[cut:]
    self.ctx = compressor.compressobj(size=len(data))
    head = rows[:cut]
    np.subtract(head[:, 1:], head[:, :-1], out=head[:, 1:])
    crc = zlib.crc32(state, zlib.crc32(raw))
    self.first = b'\x07'+crc.to_bytes(4, 'little')+self.ctx.compress(head)+self.ctx.flush(zstd.COMPRESSOBJ_FLUSH_BLOCK)

  def raster(self, raw, state, workspace, early, packed_head):
    """Keep adjacent luma samples together. Send the first rows before transforming chroma."""
    import numpy as np
    import zlib
    import zstandard as zstd
    data, codec = workspace
    source = np.frombuffer(raw, np.uint8, IMAGE_SIZE//2).reshape(6, 128, 256)
    y = np.frombuffer(data, np.uint8, 256*512).reshape(256, 512)
    # Keep the tail view fixed. For a wide TCP window defer packing 32 rows
    # until the first authenticated write, including on the NumPy path.
    cut = 96 if early else 136
    head = y[:104 if self.short_head else cut]
    if self.short_head:
      require(HOME_HUD and not early, 'Invalid short opening')
      self.middle = y[104:184]
    self.rows = y[cut:]
    self.source = source
    self.chroma = np.frombuffer(data, np.uint8, 2*128*256, y.size).reshape(2, 128, 256)
    data[IMAGE_SIZE//2:] = state
    self.tail = memoryview(data)[cut*512:]
    self.ctx = codec.compressobj(size=len(data))
    if not packed_head:
      self.luma(source[:, :len(head)//2], head)
    if self.medium_head:
      # Keep the C packer's 136-row layout. Only move the streaming Zstd boundary.
      require(HOME_HUD and not early and not self.short_head, 'Invalid medium opening')
      self.middle = y[124:184]
      head = head[:124]
    body = self.ctx.compress(head)+self.ctx.flush(zstd.COMPRESSOBJ_FLUSH_BLOCK)
    if HOME_HUD and not early:
      # The third lane authenticates the original checksum, after both earlier writes.
      self.checksum_input = raw, state
      self.first = b'\x0a'+body
    else:
      crc = zlib.crc32(state, zlib.crc32(raw))
      self.first = b'\x08'+crc.to_bytes(4, 'little')+body

  @staticmethod
  def luma(source, target):
    """Emit adjacent pixel differences directly from the four row/column parity planes."""
    import numpy as np
    for j in (0, 1):
      a, b = source[j*2], source[j*2+1]
      rows = target[j::2]
      rows[:, 0] = a[:, 0]
      np.subtract(b, a, out=rows[:, 1::2])
      np.subtract(a[:, 1:], b[:, :-1], out=rows[:, 2::2])

  def middle_block(self):
    # Two complete luma blocks can already be on the wire during chroma compression.
    import zstandard as zstd
    require(len(self.rows) == 120, 'Invalid opening boundary')
    rows = self.middle if self.short_head else self.rows[:48]
    if self.pack_rest:
      self.pack_rest(self.source, rows, False, short=self.short_head)
    else:
      self.luma(self.source[:, 52 if self.short_head else 68:92], rows)
    self.rows = self.rows[48:]
    self.tail = self.tail[48*512:]
    return self.ctx.compress(self.middle if self.medium_head else rows)+self.ctx.flush(zstd.COMPRESSOBJ_FLUSH_BLOCK)

  @staticmethod
  def last_rows(source, rows, uv):
    import numpy as np
    uv[:, :, 0] = source[4:, :, 0]
    np.subtract(source[4:, :, 1:], source[4:, :, :-1], out=uv[:, :, 1:])
    np.subtract(uv[:, 1:], uv[:, :-1], out=uv[:, 1:])
    OpeningBlocks.luma(source[:, -len(rows)//2:], rows)

  def finish(self):
    import numpy as np
    if self.pack_rest:
      require(len(self.rows) == 72, 'Missing middle block')
      self.pack_rest(self.source, self.tail, True)
    elif hasattr(self, 'chroma'):
      self.last_rows(self.source, self.rows, self.chroma)
    else:
      np.subtract(self.rows[:, 1:], self.rows[:, :-1], out=self.rows[:, 1:])
    return self.ctx.compress(self.tail)+self.ctx.flush()


def split_send(link, secret, kind, payload, until):
  """Use independent initial windows. Sequence and authentication domains are separate from retries."""
  streamed = isinstance(payload, OpeningBlocks)
  require(until is not None and (streamed or 5 < len(payload) <= RAW_SIZE+5), 'Invalid split request')
  sizes = []
  extra_ns = 0
  links = (*link.links, link.reserve) if getattr(link, 'three_way', False) else link.links
  pieces = [payload.first] if streamed else [payload[j*len(payload)//len(links):(j+1)*len(payload)//len(links)] for j in range(len(links))]
  staged = streamed and len(links) == 3 and HOME_HUD and hasattr(payload, 'chroma') and len(payload.rows) == 120
  writes = [] if staged and hasattr(payload, 'release_ns') else None
  if staged:
    require(pieces[0][:1] == b'\x0a', 'Invalid home opening')
  for j, lane in enumerate(links):
    if staged and j:
      started = time.perf_counter_ns()
      if j == 1:
        pieces.append(payload.middle_block())
      else:
        # Bind both earlier boundaries into the final authenticated lane.
        sizes_ab = b''.join(len(part).to_bytes(4, 'little') for part in pieces)
        import zlib
        raw, state = payload.checksum_input
        checksum = zlib.crc32(state, (payload.image_crc or zlib.crc32)(raw))
        pieces.append(sizes_ab+checksum.to_bytes(4, 'little')+payload.finish())
        require(sum(map(len, pieces)) <= RAW_SIZE+5, 'Oversized opening')
      extra_ns += time.perf_counter_ns()-started
    elif streamed and j == 1:
      started = time.perf_counter_ns()
      tail = payload.finish()
      require(len(payload.first)+len(tail) <= RAW_SIZE+5, 'Oversized opening')
      pieces.extend((tail[:len(tail)//2], tail[len(tail)//2:]) if len(links) == 3 else (tail,))
      extra_ns = time.perf_counter_ns()-started
    piece = pieces[j]
    require(0 < len(piece) <= (RAW_SIZE+5+j)//2, 'Oversized split piece')
    remaining = until-time.monotonic()
    require(remaining > 0, 'Expired split request')
    usb_send(lane, secret+b'first'+bytes([j]), kind, 1, piece, timeout=remaining)
    sizes.append(lane.last_send['bytes_written'])
    if writes is not None:
      writes.append(time.perf_counter_ns()-payload.release_ns)
  link.last_send = dict(bytes_written=sum(sizes), first_lanes=sizes, tail_encode_ns=extra_ns)
  if writes:
    link.last_send['opening_write_ns'] = writes


def split_receive(links, secret, kind, maximum, deadline):
  pieces = []
  for j, lane in enumerate(links):
    remaining = deadline-time.monotonic()
    require(remaining > 0, 'Expired split reception')
    pieces.append(usb_receive(lane, secret+b'first'+bytes([j]), kind, 1, (maximum+j)//2, timeout=remaining))
  if len(pieces) == 3:
    a, b, c = pieces
    if a[:1] in (b'\x09', b'\x0a'):
      deferred = a[0] == 10
      require(JETLINK_PANEL and HOME_HUD and len(a) > (1 if deferred else 5) and len(b) > 0 and len(c) > (12 if deferred else 8)
              and len(a)+len(b)+len(c) <= maximum
              and c[:8] == len(a).to_bytes(4, 'little')+len(b).to_bytes(4, 'little'), 'Invalid staged raster')
      if deferred:
        return b'\x08'+c[8:12]+a[1:]+b+c[12:]
      return bytes([8])+a[1:]+b+c[8:]
    require(JETLINK_PANEL and len(c)-len(b) in (0, 1) and 5 < len(a)+len(b)+len(c) <= maximum
            and (a[:1] in (b'\x07', b'\x08') or max(map(len, pieces))-min(map(len, pieces)) <= 1), 'Invalid triple split')
    return a+b+c
  a, b = pieces
  require(((JETLINK_SOAK and a[:1] == b'\x07') or len(b)-len(a) in (0, 1)) and 5 < len(a)+len(b) <= maximum, 'Invalid split lengths')
  return a+b


def usb_send(link, secret, kind, seq, payload, *, timeout=1):
  if hasattr(link, 'paired_send'):
    return link.paired_send(secret, kind, seq, payload)
  if tagged := getattr(link, 'send_tagged', None):
    return tagged(secret, kind, seq, payload, timeout)
  link.send(kind, seq, (usb_tag(secret, kind, seq, payload), payload), timeout=timeout)


def usb_receive(link, secret, kind, seq, maximum, *, timeout=2):
  if hasattr(link, 'paired_receive'):
    return link.paired_receive(secret, kind, seq, maximum)
  import hmac
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  message = link.recv(timeout=timeout)
  padded = (wire.HEADER_SIZE + message.payload.nbytes) % wire.PACKET_MULTIPLE == 0
  require((message.msg_type, message.seq, message.flags) == (kind, seq, wire.Flag.PADDED if padded else 0)
          and 32 < message.payload.nbytes <= maximum + 32, 'Invalid bench sequence or length')
  payload = bytes(message.payload[32:])
  require(hmac.compare_digest(usb_tag(secret, kind, seq, payload), message.payload[:32]), 'Invalid bench authentication')
  return payload


def motion_xor(raw, prior, shifts):
  """Predict overlapping pixels only. Borders and recurrent controls stay literal."""
  import numpy as np
  require(len(prior) == IMAGE_SIZE and len(shifts) == 2 and max(shifts) < 25, 'Invalid motion reference')
  data = bytearray(raw)
  target = np.frombuffer(data, np.uint8, IMAGE_SIZE).reshape(2, 6, 128, 256)
  source = np.frombuffer(prior, np.uint8).reshape(target.shape)
  for j, index in enumerate(shifts):
    dy, dx = divmod(index, 5)
    y, x = dy-2, dx-2
    dst = target[j, :, max(0, y):128+min(0, y), max(0, x):256+min(0, x)]
    src = source[j, :, max(0, -y):128-max(0, y), max(0, -x):256-max(0, x)]
    np.bitwise_xor(dst, src, out=dst)
  return data


def strip_sizes(shifts):
  require(len(shifts) == 2 and max(shifts) < 25, 'Invalid strip vectors')
  return [6*(128*256-(128-abs(v//5-2))*(256-abs(v%5-2))) for v in shifts]


def motion_strips(raw, prior, shifts, *, restore=False, compact=False, state=None, dest=None, workspace=None):
  """Compact form may omit a zero residual only after comparing every overlapping pixel."""
  import numpy as np
  sizes = strip_sizes(shifts)
  controls = RAW_SIZE-IMAGE_SIZE
  size = sum(sizes)+controls if compact else RAW_SIZE
  if state is not None:
    require(not restore and len(state) == controls and len(raw) == IMAGE_SIZE, 'Invalid detached state')
  else:
    require(len(raw) == (size if restore else RAW_SIZE), 'Invalid strip reference')
  require(len(prior) == IMAGE_SIZE, 'Invalid strip reference')
  if dest is not None:
    require(restore and isinstance(dest, bytearray) and len(dest) == RAW_SIZE
            and memoryview(prior).obj is not dest and memoryview(raw).obj is not dest, 'Invalid strip destination')
  if workspace is not None:
    require(compact and not restore and dest is None and size <= len(workspace.scratch), 'Invalid encoder scratch')
    result = memoryview(workspace.scratch)[:size]
  else:
    result = dest if dest is not None else bytearray(RAW_SIZE if restore else size)
  result[-controls:] = raw[-controls:] if state is None else state
  images, packed = (result, raw) if restore else (raw, result)
  views, prev = (np.frombuffer(buf, np.uint8, IMAGE_SIZE).reshape(2, 6, 128, 256) for buf in (images, prior))
  stream = np.frombuffer(packed, np.uint8, size-controls)
  for j, index in enumerate(shifts):
    y, x = index//5-2, index%5-2
    y0, y1 = max(0, y), 128+min(0, y)
    x0, x1 = max(0, x), 256+min(0, x)
    pixels = views[j]
    overlap = pixels[:, y0:y1, x0:x1]
    reference = prev[j, :, y0-y:y1-y, x0-x:x1-x]
    if compact:
      if restore:
        overlap[:] = reference
      elif workspace is not None:
        if not workspace.overlap_equal(overlap, reference):
          return None
      elif not np.array_equal(overlap, reference):
        return None
    edges = []
    if y:
      edges.append(pixels[:, :y0] if y > 0 else pixels[:, y1:])
    if x:
      columns = pixels[:, y0:y1, :x0] if x > 0 else pixels[:, y0:y1, x1:]
      edges.append(columns.transpose(0, 2, 1))
    for edge in edges:
      block = stream[:edge.size].reshape(edge.shape)
      stream = stream[edge.size:]
      if restore:
        if compact:
          block = block.copy()
          block[1] += block[0]
          block[2] += block[0]
          block[3] += block[2]
        np.cumsum(block, axis=-1, dtype=np.uint8, out=edge)
      else:
        block[..., 0] = edge[..., 0]
        np.subtract(edge[..., 1:], edge[..., :-1], out=block[..., 1:])
        if compact:
          block[3] -= block[2]
          block[2] -= block[0]
          block[1] -= block[0]
    if not compact:
      residual = stream[:overlap.size].reshape(overlap.shape)
      stream = stream[overlap.size:]
      np.bitwise_xor(residual if restore else overlap, reference, out=overlap if restore else residual)
  require(not stream.size, 'Trailing strip bytes')
  return result


def motion_encode(raw, prior, compressor, prediction=None, *, strips=False, state=None):
  """Private bench frames. Estimate two shifts from sparse luma samples without knowing the synthetic trajectory."""
  import numpy as np
  if state is not None:
    require(strips and len(prior) == len(raw) == IMAGE_SIZE and len(state) == RAW_SIZE-IMAGE_SIZE, 'Invalid separate image')
  else:
    require(len(raw) == RAW_SIZE and len(prior) in (0, IMAGE_SIZE), 'Invalid sender input')
  if prior:
    curr, prev = (np.frombuffer(v, np.uint8, IMAGE_SIZE).reshape(2, 6, 128, 256) for v in (raw, prior))
    yy, xx = np.arange(5, 124, 14), np.arange(5, 252, 14)
    if prediction:
      # Skip only the vector search here. motion_packet still checks every overlap pixel.
      vectors = prediction[0]
      if all(np.array_equal(curr[j, 0, yy[:, None], xx], prev[j, 0, yy[:, None]+2-index//5, xx+2-index%5])
             for j, index in enumerate(vectors)):
        return motion_packet(raw, prior, vectors, compressor, strips=strips, state=state)
    shifts = np.arange(-2, 3)
    a = curr[:, 0, yy[:, None], xx].astype(np.int16)
    b = prev[:, 0, yy[None, None, :, None]-shifts[:, None, None, None], xx[None, None, None, :]-shifts[None, :, None, None]]
    cost = np.abs(b-a[:, None, None]).sum(axis=(-2, -1), dtype=np.int32)
    cost[:, 2, 2] -= 1  # Prefer no motion on ties.
    vectors = bytes(cost.reshape(2, -1).argmin(axis=1).astype(np.uint8))
    if prediction is not None:
      prediction[:] = [vectors]
    return motion_packet(raw, prior, vectors, compressor, strips=strips, state=state)
  data = bytearray(raw)
  rows = np.frombuffer(data, np.uint8, IMAGE_SIZE).reshape(-1, 256)
  if strips:
    # Predict the four interleaved luma planes within each view, without a previous image.
    planes = rows.reshape(2, 6, 128, 256)
    planes[:, 3] -= planes[:, 2]
    planes[:, 2] -= planes[:, 0]
    planes[:, 1] -= planes[:, 0]
  np.subtract(rows[:, 1:], rows[:, :-1], out=rows[:, 1:])
  return motion_packet(raw, prior, b'', compressor, initial=data, strips=strips)


def home_crc_capable():
  """Linux arm64 AT_HWCAP.HWCAP_CRC32. Do not infer CRC support from the board name."""
  import ctypes
  if sys.platform != 'linux' or sys.byteorder != 'little' or os.uname().machine != 'aarch64':
    return False
  try:
    aux = ctypes.CDLL(None).getauxval
    aux.argtypes, aux.restype = [ctypes.c_ulong], ctypes.c_ulong
    return bool(aux(16) & (1 << 7))
  except (OSError, AttributeError):
    return False


def home_native_overlap():
  """Carrot input_cast load-time pattern, adapted for fixed-pitch C4 crops. No model inputs or output buffers."""
  import ctypes
  import subprocess
  import tempfile
  import numpy as np
  compiler = shutil.which('cc') or shutil.which('clang')
  if not compiler or sys.platform != 'linux':
    return None
  # Both crops are views into six 128 x 256 uint8 planes. Never compare padding.
  source = b"""
#include <stdint.h>
#include <string.h>
int same_rows(const unsigned char *a, const unsigned char *b, int rows, int cols) {
  for (int p = 0; p < 6; ++p)
    for (int y = 0; y < rows; ++y) {
      int i = (p * 128 + y) * 256;
      if (memcmp(a+i, b+i, cols)) return 0;
    }
  return 1;
}

// 13 and 7 encode one column to the right and one row up, respectively.
// Compare every retained pixel before emitting either edge. Never accept a sampled match.
int pack_edges(const unsigned char *a, const unsigned char *b, unsigned char *out) {
  const int plane = 128 * 256;
  if (!same_rows(a + 1, b, 128, 255)) return 0;
  for (int p = 6; p < 12; ++p)
    if (memcmp(a + p*plane, b + p*plane + 256, plane - 256)) return 0;
  for (int view = 0; view < 2; ++view) {
    int width = view ? 256 : 128;
    int step = view ? 1 : 256;
    for (int p = 0; p < 6; ++p) {
      const unsigned char *src = a + (view*6+p)*plane + (view ? plane-256 : 0);
      unsigned char *dst = out + p*width;
      dst[0] = src[0];
      for (int i = 1; i < width; ++i) dst[i] = src[i*step] - src[(i-1)*step];
    }
    for (int i = 0; i < width; ++i) {
      out[3*width+i] -= out[2*width+i];
      out[2*width+i] -= out[i];
      out[width+i] -= out[i];
    }
    out += 6*width;
  }
  return 1;
}

static void luma(const unsigned char *restrict src, unsigned char *restrict out, int start, int end) {
  for (int y = start; y < end; ++y) {
    const unsigned char *a = src + (y%2)*2*128*256 + (y/2)*256;
    const unsigned char *b = a + 128*256;
    out[0] = a[0];
    out[1] = b[0] - a[0];
    for (int x = 1; x < 256; ++x) {
      out[2*x] = a[x] - b[x-1];
      out[2*x+1] = b[x] - a[x];
    }
    out += 512;
  }
}

int first_rows(const unsigned char *restrict src, unsigned char *restrict out, int early) {
  for (int base = 0; base < 6*128*256; base += 256)
    for (int x = 0; x < 256; x += 8) {
      uint64_t a, b;
      memcpy(&a, src+base+x, 8);
      memcpy(&b, src+6*128*256+base+248-x, 8);
      if (a != __builtin_bswap64(b)) return 0;
    }
  luma(src, out, 0, early ? 104 : 136);
  return 1;
}

// Only transform a block after the previous authenticated lane has been sent.
void rest_rows(const unsigned char *restrict src, unsigned char *restrict out, int last, int early) {
  if (!last) {
    luma(src, out, early ? 104 : 136, 184);
    return;
  }
  luma(src, out, 184, 256);
  out += 72*512;
  for (int p = 4; p < 6; ++p)
    for (int y = 0; y < 128; ++y) {
      const unsigned char *row = src + (p*128+y)*256;
      const unsigned char *up = y ? row-256 : NULL;
      out[0] = row[0] - (up ? up[0] : 0);
      for (int x = 1; x < 256; ++x)
        out[x] = row[x] - row[x-1] - (up ? up[x] - up[x-1] : 0);
      out += 256;
    }
}

#ifdef NEXO_CRC
#include <arm_acle.h>
uint32_t image_crc(const unsigned char *src) {
  uint32_t crc = UINT32_MAX;
  for (int i = 0; i < 12*128*256; i += 8) {
    uint64_t word;
    memcpy(&word, src+i, sizeof word);
    crc = __crc32d(crc, word);  // IEEE, not CRC32C.
  }
  return ~crc;
}
#endif
"""
  try:
    with tempfile.TemporaryDirectory(prefix='nexo-overlap-', dir='/tmp') as directory:
      library = Path(directory)/'overlap.so'
      flags = ['-march=armv8-a+crc', '-DNEXO_CRC'] if home_crc_capable() else []
      build = [compiler, '-O3', '-shared', '-fPIC', '-x', 'c', '-', '-o', str(library)]
      try:
        subprocess.run(build+flags, input=source, capture_output=True, check=True, timeout=2)
      except subprocess.CalledProcessError:
        if not flags:
          raise
        flags = []
        subprocess.run(build, input=source, capture_output=True, check=True, timeout=2)
      lib = ctypes.CDLL(str(library))
      compare = lib.same_rows
    lib.pack_edges.argtypes = (ctypes.c_void_p,)*3
    lib.first_rows.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    lib.rest_rows.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    lib.rest_rows.restype = None
    if flags:
      lib.image_crc.argtypes, lib.image_crc.restype = [ctypes.c_void_p], ctypes.c_uint32
    lib.pack_edges.restype = lib.first_rows.restype = ctypes.c_int
    compare.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    compare.restype = ctypes.c_int
  except (OSError, AttributeError, subprocess.SubprocessError):
    return None

  def equal(a, b):
    require(a.dtype == b.dtype == np.uint8 and a.shape == b.shape and a.ndim == 3 and a.shape[0] == 6
            and 126 <= a.shape[1] <= 128 and 254 <= a.shape[2] <= 256
            and a.strides == b.strides == (32768, 256, 1), 'Invalid overlap layout')
    return bool(compare(a.ctypes.data, b.ctypes.data, a.shape[1], a.shape[2]))
  # Check every shift, offset and last byte against the existing exact implementation.
  seed = np.arange(6*128*256, dtype=np.uint8).reshape(6, 128, 256)
  for y in range(-2, 3):
    for x in range(-2, 3):
      a = seed[:, max(y, 0):128+min(y, 0), max(x, 0):256+min(x, 0)]
      b = np.empty_like(seed)[:, max(-y, 0):128-max(y, 0), max(-x, 0):256-max(x, 0)]
      b.fill(0)
      b[:] = a
      require(equal(a, b), 'Native overlap rejected equal bytes')
      for pos in ((0, 0, 0), (3, 64, 127), (-1, -1, -1)):
        b[pos] ^= 1
        require(not equal(a, b), 'Native overlap accepted changed bytes')
        b[pos] ^= 1
  def pack(image, prior, dest, *, short=False):
    # Keep the exported buffers alive through the call, including read-only views.
    a = np.frombuffer(image, np.uint8)
    b = np.frombuffer(prior, np.uint8) if prior is not None else None
    dst = np.frombuffer(dest, np.uint8)
    require(a.size == IMAGE_SIZE and dst.flags.writeable and not np.shares_memory(a, dst), 'Invalid packing buffers')
    if b is None:
      require(type(short) is bool and dst.size >= (104 if short else 136)*512, 'Short opening buffer')
      return bool(lib.first_rows(a.ctypes.data, dst.ctypes.data, short))
    require(b.size == IMAGE_SIZE and dst.size >= 6*(128+256) and not np.shares_memory(b, dst), 'Invalid edge buffers')
    return bool(lib.pack_edges(a.ctypes.data, b.ctypes.data, dst.ctypes.data))

  def rest(image, dest, last, *, short=False):
    src, dst = np.frombuffer(image, np.uint8), np.frombuffer(dest, np.uint8)
    require(type(last) is bool and type(short) is bool and src.size == IMAGE_SIZE//2 and dst.flags.writeable and not np.shares_memory(src, dst)
            and dst.size >= (72*512+2*128*256 if last else (80 if short else 48)*512), 'Invalid opening tail')
    lib.rest_rows(src.ctypes.data, dst.ctypes.data, last, short)

  def crc(image):
    src = np.frombuffer(image, np.uint8)
    require(src.size == IMAGE_SIZE, 'Invalid CRC image')
    return lib.image_crc(src.ctypes.data)

  equal.pack, equal.rest, equal.crc = pack, rest, crc if flags else None
  return equal


class StreamEncoder:
  """Private bench only. Check the whole overlap before dropping any bytes."""
  def __init__(self, compressor):
    import numpy as np
    self.compressor = compressor
    self.prediction = []
    self.scratch = bytearray(sum(strip_sizes(bytes(2))) + RAW_SIZE-IMAGE_SIZE)
    self.matches = np.empty(IMAGE_SIZE//16, np.bool_)
    self.byte_flags = self.native_equal = self.strip_codec = None
    self.hits = 0
    self.pack = self.head_pack = None
    self.pack_rest = self.image_crc = None
    self.packed_hits = 0
    self.opening = None
    self.early = False
    self.short_head = False
    self.medium_head = False

  def overlap_equal(self, pixels, previous):
    # uint8 rows have 254..256 columns. Compare eight bytes per flag, including
    # the last full word again for a ragged row. No padding or sampled pixels.
    import numpy as np
    if self.native_equal is not None:
      return self.native_equal(pixels, previous)
    width = pixels.shape[-1]
    if self.byte_flags is not None and width != 256:
      flags = self.byte_flags[:pixels.size].reshape(pixels.shape)
      return np.equal(pixels, previous, out=flags).all()
    end = width - width % 8
    words = pixels[..., :end].view(np.uint64)
    flags = self.matches[:words.size].reshape(words.shape)
    np.equal(words, previous[..., :end].view(np.uint64), out=flags)
    return flags.all() and (end == width or np.array_equal(pixels[..., -8:].view(np.uint64), previous[..., -8:].view(np.uint64)))

  def tune_overlap(self, noise, native=None):
    """Compare strided bytes vs unaligned words on this CPU, using warm-up data only."""
    import numpy as np
    flags = np.empty(noise.size, np.bool_)
    flags.fill(False)
    # Horizontal shifts in either direction, including both possible ragged widths.
    pairs = []
    for shift in (1, 2):
      left, right = noise[..., shift:], np.roll(noise, -shift, axis=-1)[..., :-shift]
      pairs.extend(((left, right), (right, left)))
    order = (0, 1, 2) if native is not None else (0, 1)
    samples = [[] for _ in order]
    for i in range(8):
      offset = i % len(order)
      for mode in order[offset:]+order[:offset]:
        self.native_equal = native if mode == 2 else None
        self.byte_flags = flags if mode == 1 else None
        start = time.thread_time_ns()
        for a, b in pairs:
          require(self.overlap_equal(a, b), 'Overlap warm-up mismatch')
        elapsed = time.thread_time_ns()-start
        if i:
          samples[mode].append(elapsed)
    words, direct, *compiled = (sorted(row)[3] for row in samples)
    use_native = bool(compiled and compiled[0]*100 < min(words, direct)*95)
    use_bytes = not use_native and direct*100 < words*95
    self.native_equal = native if use_native else None
    self.byte_flags = flags if use_bytes else None
    report = dict(mode='native' if use_native else 'bytes' if use_bytes else 'words', words_cpu_ns=words, bytes_cpu_ns=direct)
    if compiled:
      report['native_cpu_ns'] = compiled[0]
    return report

  def prepare_opening(self):
    import zstandard as zstd
    params = zstd.ZstdCompressionParameters.from_level(1, strategy=zstd.STRATEGY_FAST if JETLINK_RENDERER else zstd.STRATEGY_DFAST,
                                                        min_match=7, window_log=15 if JETLINK_RENDERER else 16)
    codec = zstd.ZstdCompressor(compression_params=params)
    data = bytearray(RAW_SIZE-IMAGE_SIZE//2)
    codec.compress(data)  # Zeroed workspace only. No photo or recurrent inputs.
    self.opening = data, codec

  def initial(self, raw, state=None, *, pipeline=False, three_way=False):
    import numpy as np
    import zlib
    separate = state is not None
    require((len(raw) == IMAGE_SIZE and len(state) == RAW_SIZE-IMAGE_SIZE) if separate else len(raw) == RAW_SIZE, 'Invalid initial frame')
    frames = np.frombuffer(raw, np.uint8, IMAGE_SIZE).reshape(2, 6, 128, 256)
    # Only for genuinely reflected pairs. Independent cameras always have the full fallback.
    # Reverse both word order and byte order without allocating a reflected image.
    packed_head = self.head_pack is not None and separate and pipeline and three_way and not self.early and self.opening is not None
    if packed_head:
      reflected = self.head_pack(raw, None, self.opening[0], short=self.short_head)
    else:
      np.equal(frames[0].view('<u8'), frames[1].view('>u8')[..., ::-1], out=self.matches.reshape(6, 128, 32))
      reflected = self.matches.all()
    if not reflected:
      return motion_encode(bytes(raw)+state if separate else raw, b'', self.compressor, strips=True)
    if pipeline:
      require(separate, 'Opening needs separate state')
      if three_way:
        if self.opening is None:
          self.prepare_opening()
        workspace, self.opening = self.opening, None
        blocks = OpeningBlocks(raw, state, workspace, three_way=True, early=self.early, packed_head=packed_head,
                               short_head=self.short_head, medium_head=self.medium_head)
        if HOME_HUD and not self.early:
          blocks.pack_rest, blocks.image_crc = self.pack_rest, self.image_crc
        return blocks
      return OpeningBlocks(raw, state, self.compressor.fast)
    data = bytearray(raw[:IMAGE_SIZE//2])
    data.extend(state if separate else raw[IMAGE_SIZE:])
    rows = np.frombuffer(data, np.uint8, IMAGE_SIZE//2).reshape(6, 128, 256)
    rows[3] -= rows[2]
    rows[2] -= rows[0]
    rows[1] -= rows[0]
    np.subtract(rows[..., 1:], rows[..., :-1], out=rows[..., 1:])
    body = self.compressor.compress(data)
    if len(body) > RAW_SIZE-1024:
      return motion_encode(bytes(raw)+state if separate else raw, b'', self.compressor, strips=True)
    checksum = zlib.crc32(raw)
    if separate:
      checksum = zlib.crc32(state, checksum)
    return bytes([7]) + checksum.to_bytes(4, 'little') + body

  def encode(self, image, prior, state):
    if self.prediction:
      vectors = self.prediction[0]
      if self.pack is not None and vectors == b'\x0d\x07':
        require(len(state) == RAW_SIZE-IMAGE_SIZE and prior is not None, 'Invalid compact state')
        block = memoryview(self.scratch)[:6*(128+256)+len(state)]
        if self.pack(image, prior, block):
          block[-len(state):] = state
          self.packed_hits += 1
        else:
          block = None
      else:
        block = motion_strips(image, prior, vectors, compact=True, state=state, workspace=self)
      if block is not None:
        self.hits += 1
        codec = self.compressor if self.strip_codec is None else self.strip_codec
        return motion_packet(image, prior, vectors, codec, initial=block, strips=True, state=state, image_crc=self.image_crc)
      self.prediction.clear()
    return motion_encode(image, prior, self.compressor, self.prediction, strips=True, state=state)


def restore_reflected(dest, *, raster=False, target=None):
  import numpy as np
  data = bytearray(RAW_SIZE) if target is None else target
  data[IMAGE_SIZE:] = dest[IMAGE_SIZE//2:RAW_SIZE-IMAGE_SIZE//2]
  views = np.frombuffer(data, np.uint8, IMAGE_SIZE).reshape(2, 6, 128, 256)
  source = np.frombuffer(dest, np.uint8, IMAGE_SIZE//2).reshape(6, 128, 256)
  if raster:
    # The decoder owns dest until the next packet. Undo both modulo-256 differences in place.
    y = source[:4].reshape(256, 512)
    np.cumsum(y, axis=1, dtype=np.uint8, out=y)
    views[0, :4].reshape(2, 2, 128, 256)[:] = y.reshape(128, 2, 256, 2).transpose(1, 3, 0, 2)
    uv = source[4:]
    np.cumsum(uv, axis=1, dtype=np.uint8, out=uv)
    np.cumsum(uv, axis=2, dtype=np.uint8, out=views[0, 4:])
  else:
    np.cumsum(source, axis=-1, dtype=np.uint8, out=views[0])
    views[0, 1] += views[0, 0]
    views[0, 2] += views[0, 0]
    views[0, 3] += views[0, 2]
  views[1] = views[0, :, :, ::-1]
  return data


def motion_packet(raw, prior, vectors, compressor, *, initial=None, strips=False, state=None, image_crc=None):
  import zlib
  data, kind = initial, (5 if strips else 2)
  if vectors and strips:
    data, kind = (initial if initial is not None else motion_strips(raw, prior, vectors, compact=True, state=state)), 6
    if data is None:
      data, kind = motion_strips(raw, prior, vectors, state=state), 4
  elif vectors:
    data, kind = motion_xor(raw, prior, vectors), 3
  body = vectors + compressor.compress(data)
  if len(body) > RAW_SIZE-1024:
    body, kind = raw if state is None else bytes(raw)+state, 0
  crc = (image_crc or zlib.crc32)(raw)
  if state is not None:
    crc = zlib.crc32(state, crc)
  return bytes([kind]) + crc.to_bytes(4, 'little') + body


def usb_count(balanced, *, soak=False):
  if balanced and (JETLINK_SOAK or soak):
    return SOAK_FRAMES
  return FRAMES * (2 if balanced else 1)


def home_receiver_crc():
  """Carrot request_chunks receiver CRC, adapted for owned Jetson buffers. See tools/jetson/LICENSE.jetlink."""
  import ctypes as c
  import zlib
  report = dict(backend='zlib', reason='unavailable', checked=0, accelerated=0)
  method = zlib.crc32
  try:
    crc = c.CDLL('libdeflate.so.0').libdeflate_crc32
    crc.argtypes = c.c_uint32, c.c_void_p, c.c_size_t
    crc.restype = c.c_uint32
  except (OSError, AttributeError):
    pass
  else:
    def fast(buf):
      return crc(0, c.byref(c.c_ubyte.from_buffer(buf)), len(buf))

    sample = bytearray(range(256))*(RAW_SIZE//256+1)
    sample = sample[:RAW_SIZE]
    if all(fast(buf) == zlib.crc32(buf) for buf in (bytearray(range(255)), bytearray(RAW_SIZE), sample)):
      costs = [[], []]
      for j in (0, 1, 1, 0, 0, 1):
        start = time.thread_time_ns()
        for _ in range(4):
          (zlib.crc32, fast)[j](sample)
        costs[j].append(time.thread_time_ns()-start)
      base, native = [sorted(row)[1] for row in costs]
      if min(base, native) <= 0:
        report['reason'] = 'clock_unavailable'
      elif native*100 < base*95:
        method = fast
        report.update(backend='libdeflate', reason='faster')
      else:
        report['reason'] = 'no_gain'
      if min(base, native) > 0:
        report['four_calls_cpu_ns'] = [base, native]
    else:
      report['reason'] = 'probe_mismatch'

  def checksum(raw):
    report['checked'] += 1
    if method is not zlib.crc32 and isinstance(raw, bytearray):
      report['accelerated'] += 1
      return method(raw)
    return zlib.crc32(raw)
  return checksum, report


def usb_decode(*, strips=False, reuse=False, checksum=None):
  """Use JetPack's libzstd directly. Fixed output allocation, one context per stream, no pip installs."""
  import ctypes as c
  import zlib
  if checksum is None:
    checksum = zlib.crc32
  from contextlib import contextmanager
  z = c.CDLL('libzstd.so.1')
  ptr, size = c.c_void_p, c.c_size_t
  z.ZSTD_createDCtx.argtypes, z.ZSTD_createDCtx.restype = [], ptr
  z.ZSTD_freeDCtx.argtypes, z.ZSTD_freeDCtx.restype = [ptr], size
  z.ZSTD_decompress_usingDict.argtypes = [ptr, ptr, size, ptr, size, ptr, size]
  z.ZSTD_decompress_usingDict.restype = size
  z.ZSTD_findFrameCompressedSize.argtypes, z.ZSTD_findFrameCompressedSize.restype = [ptr, size], size
  @contextmanager
  def decoder():
    # Only on the second pass. The original replay must own its entire image history.
    require(not reuse or strips, 'Buffer reuse requires strips')
    images = [bytearray(RAW_SIZE), bytearray(RAW_SIZE)] if reuse else None
    dest = c.create_string_buffer(RAW_SIZE)
    ctx = z.ZSTD_createDCtx()
    require(ctx, 'Zstd decoder unavailable')
    def restore(payload, prior):
      require(5 < len(payload) <= RAW_SIZE + 5, 'Invalid bench block size')
      flag, crc, body = payload[0], int.from_bytes(payload[1:5], 'little'), payload[5:]
      if flag == 0:
        raw = body
      else:
        allowed = ((4, 6) if strips else (3,)) if prior else ((5,) if strips else (2,))
        if not prior and strips and reuse and JETLINK_MIDDLE:
          allowed = (*allowed, 7)
          if JETLINK_PANEL:
            allowed = (*allowed, 8)
        require(flag in (allowed if USB_BALANCED else (1,)) and len(body) <= RAW_SIZE-1024
                and (flag in (2, 5, 7, 8) or len(prior) == IMAGE_SIZE), 'Invalid temporal block')
        if flag in (3, 4, 6):
          vectors, body = body[:2], body[2:]
        require(body and z.ZSTD_findFrameCompressedSize(body, len(body)) == len(body), 'Invalid temporal block')
        history = prior if flag == 1 else b''
        size = sum(strip_sizes(vectors))+RAW_SIZE-IMAGE_SIZE if flag == 6 else RAW_SIZE
        if flag in (7, 8):
          size -= IMAGE_SIZE//2
        n = z.ZSTD_decompress_usingDict(ctx, dest, size, body, len(body), history, len(history))
        require(n == size, 'Temporal decode failed')
        if flag in (2, 5):
          import numpy as np
          rows = np.frombuffer(dest, np.uint8, IMAGE_SIZE).reshape(-1, 256)
          np.cumsum(rows, axis=1, dtype=np.uint8, out=rows)
          if flag == 5:
            planes = rows.reshape(2, 6, 128, 256)
            planes[:, 1] += planes[:, 0]
            planes[:, 2] += planes[:, 0]
            planes[:, 3] += planes[:, 2]
        if flag in (7, 8):
          raw = restore_reflected(dest, raster=flag == 8, target=images[0] if flag == 8 else None)
        elif flag in (4, 6):
          if images is not None:
            target = images[int(memoryview(prior).obj is images[0])]
            raw = motion_strips(memoryview(dest).cast('B')[:size], prior, vectors, restore=True, compact=flag == 6, dest=target)
          else:
            raw = bytes(motion_strips(dest[:size], prior, vectors, restore=True, compact=flag == 6))
        else:
          raw = bytes(motion_xor(dest.raw, prior, vectors)) if flag == 3 else dest.raw
      require(len(raw) == RAW_SIZE and checksum(raw) == crc, 'Temporal checksum failed')
      return raw
    try:
      yield restore
    finally:
      z.ZSTD_freeDCtx(ctx)
  return decoder()


def usb_controls(i, hidden, *, out=None):
  import numpy as np
  packed = np.zeros(524, np.float32) if out is None else out
  if out is not None:
    packed[:8] = 0
  packed[i % 8] = 1
  packed[8:12] = [1, 0, ((i-1) % FRAMES + 1 if i else 0) / FRAMES, -.125]
  packed[12:] = hidden
  return packed


def usb_runner(spec, session, gpu, key):
  """One fresh recurrent history. Keep raw UINT8 rings for the unmodified CPU model."""
  import numpy as np
  from jetlink.queues import PolicyQueues, RingQueue
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  queue = PolicyQueues(spec)
  native = key in ('native2', 'native4', 'native_checked')
  if native:
    queue.img_q = RingQueue(spec.img_buf_shape, np.uint8)
    queue.big_img_q = RingQueue(spec.img_buf_shape, np.uint8)
  else:
    tap = STAGE_TAILS[key][0]
  dest = {k: np.empty(shape, np.float16) for k, shape in spec.input_shapes.items() if k not in IMAGES}
  args = dest.copy()
  for name in IMAGES:
    dest[name] = np.empty(spec.input_shapes[name], np.uint8) if native else gpu.host_input(name)
  def run(image, packed):
    queue.step_into(image, packed, dest)
    if native:
      return snapshot(session.run(dest))
    features = gpu.run_without_graph()
    validate_outputs(features, STAGE_SHAPES)
    args[tail_input(key)] = features[tap]
    return snapshot(session.run(args))
  return panel_history(run, queue, spec) if JETLINK_PANEL else run


def panel_history(run, queue, spec):
  import numpy as np
  # As in Carrot's StatefulQueues, discard recurrent history on a failed
  # step. This bench owns four PolicyQueues rings, not device state taps.
  # Never resume at the next frame with stale or silently zeroed history.
  ready = True
  def reset():
    nonlocal ready
    ready = False
    queue.reset()
    ready = True

  def checked(image, packed):
    nonlocal ready
    require(ready, 'Panel history requires explicit reset')
    ready = False
    try:
      require(image.dtype == np.uint8 and packed.dtype == np.float32 and packed.shape == (spec.packed_nelem,)
              and np.isfinite(packed).all(), 'Invalid panel image or feedback')
      result = run(image, packed)
    except Exception:
      queue.reset()
      raise
    ready = True
    return result

  checked.reset = reset
  return checked


def bridge_state(packed):
  """Confirm the server retained exactly the feedback returned over this stream."""
  raw = packed.tobytes()
  require(len(raw) == 2096, 'Invalid bridge controls')
  # Keep the bounded decoder layout. Zstd collapses this zero run.
  return raw[:48] + hashlib.sha256(raw[48:]).digest() + bytes(2016)


def tcp_retrans(link):
  """Same Linux TCP_INFO layout as nexo_usb.probe. Read only the current test socket."""
  import socket
  import struct
  if hasattr(link, 'paired_receive'):
    return link.sample_lanes()
  info = link.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
  require(len(info) == 104, 'Missing TCP retransmit counters')
  return struct.unpack_from('=I', info, 100)[0]


def encode_reply_delta(current, previous):
  """Shorter replies contain a lossless byte-plane XOR against the last locally computed output."""
  import zlib
  require(len(current) == len(previous) == 5152, 'Invalid reply history')
  delta = (int.from_bytes(current, 'little') ^ int.from_bytes(previous, 'little')).to_bytes(5152, 'little')
  packed = b'X' + zlib.crc32(current).to_bytes(4, 'little') + zlib.compress(delta[::2] + delta[1::2], 1)
  return packed if len(packed) < len(current) else current


def restore_reply_delta(payload, previous):
  """Authenticate both copies upstream. Bound expansion, then verify the reconstructed FP16 bytes."""
  import zlib
  require(17 < len(payload) < 5164 and payload[12:13] == b'X' and len(previous) == 5152, 'Invalid compressed reply')
  stream = zlib.decompressobj()
  try:
    planes = stream.decompress(payload[17:], 5153)
  except zlib.error as exc:
    raise ValueError('Damaged reply delta') from exc
  require(len(planes) == 5152 and stream.eof and not stream.unused_data and not stream.unconsumed_tail, 'Invalid reply size')
  delta = bytearray(5152)
  delta[::2], delta[1::2] = planes[:2576], planes[2576:]
  raw = (int.from_bytes(delta, 'little') ^ int.from_bytes(previous, 'little')).to_bytes(5152, 'little')
  require(zlib.crc32(raw) == int.from_bytes(payload[13:17], 'little'), 'Reply history mismatch')
  return payload[:12] + raw


def bridge_reply(actual, service_ns, retrans, *, encoded=None):
  import struct
  import numpy as np
  require(actual.dtype == np.float16 and actual.shape == (2576,) and np.isfinite(actual).all(), 'Invalid native output')
  return struct.pack('<QI', service_ns, retrans) + (actual.tobytes() if encoded is None else encoded)


def bridge_values(payload):
  import struct
  import numpy as np
  require(len(payload) == 5164, 'Invalid bridge reply')
  service_ns, retrans = struct.unpack_from('<QI', payload)
  require(0 < service_ns < 2_000_000_000, 'Invalid bridge interval')
  values = np.frombuffer(payload, '<f2', offset=12).astype(np.float32)
  require(np.isfinite(values).all(), 'Invalid bridge values')
  return values, service_ns, retrans


def bridge_trace(rows, last, worst):
  """Align the server's *next* counter with this response. Never subtract clocks on different machines."""
  events = []
  for i, (wake, guard, send, service, exchange, total, tx, prior_rx) in enumerate(rows):
    rx = rows[i+1][-1] if i+1 < len(rows) else last
    prev_tx = rows[i-1][-2] if i else 0
    require(tx >= prev_tx and rx >= prior_rx and 0 < service <= exchange, 'Invalid bridge sample')
    events.append(dict(frame=i, wake_ms=round(wake*1e-6, 6), guard_ms=round(guard*1e-6, 6), send_ms=round(send*1e-6, 6),
                       service_ms=round(service*1e-6, 6), outside_service_ms=round((exchange-service)*1e-6, 6),
                       total_ms=round(total*1e-6, 6), comma_retrans=tx-prev_tx, jetson_retrans=rx-prior_rx))
  steady = events[1:]
  late = [r for r in steady if r['total_ms'] > 50]
  return dict(first=events[0], worst=events[worst+1], peak_outside_service=max(steady, key=lambda v: v['outside_service_ms']),
              slowest=sorted(late, key=lambda v: -v['total_ms'])[:3],
              retransmits={k: sum(r[k] for r in steady) for k in ('comma_retrans', 'jetson_retrans')},
              late_with_retrans=sum(bool(r['comma_retrans'] or r['jetson_retrans']) for r in late),
              late_outside_service_50ms=sum(r['outside_service_ms'] > 50 for r in late))


class HudWindow:
  """Read Jetson renderer counters after replies. A completed write is not optical proof."""
  def __init__(self):
    self.first = self.last = self.identity = None
    self.samples = self.faults = self.updates = 0
    self.reason = ''
    self.start = self.end = None
    self.max_period = self.lag = self.max_lag = 0.
    self.connection = None

  def observe(self):
    from openpilot.tools.jetson.state import RUNTIME, read_fresh
    try:
      panel = read_fresh(RUNTIME / 'hud-status.json', 1.25, limit=65536)
      link = read_fresh(RUNTIME / 'ncm-display.json', 1., limit=65536)
    except (OSError, ValueError, TypeError, OverflowError):
      panel = link = None
    self.record(time.monotonic(), panel, link)

  def record(self, now, panel, link):
    self.samples += 1
    self.start = now if self.start is None else self.start
    self.end = now
    def fresh(t, limit):
      return type(t) in (int, float) and 0 <= now-t < limit

    try:
      require(isinstance(link, dict) and link.get('state') == 'connected' and link.get('hello_complete') is True
              and link.get('transport') == 'ncm-tcp' and fresh(link.get('updated'), 1.)
              and fresh(link.get('last_hud_rx'), .5), 'hud_link_stale')
      require(isinstance(panel, dict) and fresh(panel.get('updated'), 1.25), 'hud_status_missing_or_stale')
      require(panel.get('display_mode') == 'vehicle', 'hud_not_vehicle')
      require(panel.get('output_final_chunk') is True, 'hud_not_final_chunk')
      trace = panel['hud_pipeline_trace']
      stamp = panel['last_panel_send_mono']
      require(fresh(stamp, 1.25) and stamp == panel['updated'] == trace['updated'] == trace['last_vehicle_write_mono']
              and trace['input_mode'] == 'vehicle' and trace['version'] == 2, 'hud_stale')
      connection = link['hud_link']['connection_id']
      require(isinstance(connection, str) and len(connection) == 32 and link['hud_clock_recovery_pending'] is False, 'hud_session')
      identity = (panel['pid'], link['pid'], link['connection_anomalies'], trace['panel_gap_count'],
                  trace['encoder_expired_count'], trace['waiting_episodes'], link['hud_clock_reject_count'], panel.get('encoder_queue_skips', 0))
      count = trace['encoder_sent_count']
      require(all(type(v) is int and 0 <= v < 2**63 for v in (*identity, count)) and min(identity[:2]) > 0, 'hud_counters')
      if self.identity is None:
        self.connection, self.identity, self.first = connection, identity, (stamp, count)
      else:
        require(identity == self.identity and connection == self.connection, 'hud_restart_gap_or_expiry')
        t, n = self.last
        if stamp == t:
          require(count == n, 'hud_counter_changed')
          return
        require(t < stamp <= t+1.25 and count > n, 'hud_discontinuity')
        # Count missed writes across any series of snapshots. A burst cannot erase an earlier deficit.
        self.lag = max(0., self.lag+20*(stamp-t)-(count-n))
        self.max_lag = max(self.max_lag, self.lag)
        self.max_period = max(self.max_period, (stamp-t)/(count-n))
      self.last = stamp, count
      self.updates += 1
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
      self.faults += 1
      self.reason = self.reason or (str(exc) if type(exc) is ValueError else 'hud_schema')

  def result(self):
    start, before = self.first or (0., 0)
    end, after = self.last or (0., 0)
    return dict(samples=self.samples, updates=self.updates, faults=self.faults, reason=self.reason,
                observed_s=round(self.end-self.start, 6), span_s=round(end-start, 6), writes=after-before,
                max_deficit_frames=round(self.max_lag, 6), worst_interval_mean_ms=round(1000*self.max_period, 6))


def soak_verdict(path, count):
  """Use timestamps in each device's clock domain. Never extrapolate from a requested FPS."""
  row = path['hud_window']
  usb = path['usb']
  require(count == SOAK_FRAMES and type(count) is int and count % 5 == 0, 'Invalid soak length')
  require(all(type(row[k]) is int and 0 <= row[k] < 2**31 for k in ('samples', 'updates', 'faults', 'writes'))
          and row['samples'] == count//5+1 and row['updates']+row['faults'] <= row['samples']
          and isinstance(row['reason'], str) and bool(row['faults']) == bool(row['reason'])
          and all(valid_peak(row[k]) for k in ('span_s', 'observed_s', 'max_deficit_frames', 'worst_interval_mean_ms'))
          and row['span_s'] <= row['observed_s']+1.25, 'Invalid HUD window')
  acks = 0
  if HOME_BULK:
    require(usb.get('transport') == 'ffs_bulk' and path['bulk']['frames'] == count+1, 'Missing bulk receipt')
  else:
    acks = path['request_pair']['receipts']
    require(type(acks) is int and type(usb['response_pair']['receipts']) is int
            and acks == usb['response_pair']['receipts'] == count-path['request_pair']['rescue_first'], 'Missing intake receipts')
  duration = usb['steady_elapsed_s']
  require(valid_peak(duration) and duration >= (count-1)*.05 and abs(duration-row['observed_s']) < 1, 'Invalid soak interval')
  fps = row['writes']/row['span_s'] if row['span_s'] else 0.
  covered = (row['faults'] == 0 and row['updates'] > 1 and row['span_s'] >= duration-1.5 and
             row['updates'] >= row['span_s']/1.25 and 0 < row['worst_interval_mean_ms'] <= 100)
  # Allow only the one frame of endpoint quantization over the entire observation.
  hud = covered and row['writes'] >= 20*row['span_s']-1 and fps <= 21 and row['max_deficit_frames'] <= 1
  ai = path['sample_20hz_exact'] and path['sample_byte_identical'] and usb['steady_slot_hz'] == 20 and usb['service_over_50ms'] == 0
  return dict(ai_20hz_exact=ai, intake_wire_bytes=acks*68, hud_stream_continuous=covered, hud_write_fps=round(fps, 4) if row['span_s'] else None,
              hud_20fps_writes=hud, simultaneous_pass=ai and hud, physical_hud_verified=False)


def panel_session(snapshot):
  """Only an idle, fresh, Offroad NCM snapshot can lend the standby display."""
  import base64
  from openpilot.tools.jetson.hud import hud_requested
  require(isinstance(snapshot, dict) and isinstance(snapshot.get('params'), dict), 'missing_snapshot')
  if HOME_HUD:
    gear = snapshot.get('gear_view') or {}
    require(not gear.get('can_ok') and gear.get('gear') in (None, 'unknown')
            and not (snapshot.get('alive') or {}).get('can'), 'Vehicle signal present during home simulation')
  params = snapshot['params']
  require(base64.b64decode(params.get('IsOnroad', ''), validate=True) in (b'0', b'False')
          and base64.b64decode(params.get('ClusterHudDebug', ''), validate=True) in (b'', b'0', b'False')
          and not hud_requested(snapshot), 'display_requested_or_unknown')
  session = snapshot.get('hud_ncm_session')
  require(isinstance(session, str) and len(session) == 32, 'no_ncm_session')
  return session


class PanelClock:
  """Record only completed access units, with a deadline for every submitted test frame."""
  def __init__(self):
    self.rows = []
    self.missing = 0
    self.start = self.end = None
    self.frame = 0

  def summary(self):
    period = 50_000_000
    require(self.end > self.start, 'Missing HUD timing window')
    rows = [(at, done) for at, done in self.rows if self.start <= done <= self.end]
    require(rows and all(done >= at for at, done in rows), 'No completed diagnostic HUD writes')
    gaps = [b-a for a, b in zip([self.start]+[v for _, v in rows], [v for _, v in rows]+[self.end], strict=True)]
    require(min(gaps) >= 0, 'Invalid HUD write order')
    return dict(state='measured', writes=len(rows), duration_ns=self.end-self.start, max_gap_ns=max(gaps),
                missed=sum(done-at > period for at, done in rows), skipped=self.missing,
                peak_ns=max(done-at for at, done in rows))


def panel_score(row, elapsed, exact):
  require(isinstance(row, dict), 'Missing diagnostic panel report')
  if row.get('state') != 'measured':
    require(row.get('state') in ('no_standby', 'active_renderer', 'missing_snapshot', 'display_requested_or_unknown',
                                 'no_ncm_session', 'no_lease', 'unsupported_panel', 'invalid_snapshot', 'missing_adapter', 'missing_ffmpeg'),
            'Unknown diagnostic panel status')
    return dict(state=row['state'], write_fps=None, writes_20fps=False, simultaneous_pass=False)
  duration, writes, gap, late, skipped, peak = (row[k] for k in ('duration_ns', 'writes', 'max_gap_ns', 'missed', 'skipped', 'peak_ns'))
  require(all(type(n) is int and 0 <= n < 2**60 for n in (duration, writes, gap, late, skipped, peak))
          and abs(duration*1e-9-elapsed) < .5 and 0 < gap <= duration and 0 < peak and 0 <= late <= writes
          and (peak > 50_000_000) == bool(late) and writes > 0 and gap*(writes+1) >= duration, 'Invalid panel timing')
  passed = not late and not skipped and gap <= 100_000_000 and abs(writes*50_000_000-duration) <= 50_000_000
  return dict(state='measured', write_fps=round(writes*1e9/duration, 4), writes_20fps=passed,
              simultaneous_pass=passed and exact is True)


JETLINK_RENDERER = False
HOME_HUD = False
SIM_BULK_RATE = '3800k'
HOME_BULK = None
JETSON_AI_FD = False
AI_FD_SOURCE = None  # Only the explicitly selected, isolated worker receives this source.
RENDERER_CODE = None
RENDERER_AUTH = '/run/carrot-jetlink-xorg/Xauthority'
RENDERER_BASELINE = 'db52a029e527326ae2e1bc7e1134578aad5120c3fc97499c593346f88f8195b3'


def home_ai_path(report):
  """Classify completed, verified transactions, never the preference or enumeration alone."""
  if report.get('status') != 'native_usb_measured' or report.get('frames') != 9001 or report.get('usb_inference_measured') is not True:
    return None
  row = report.get('paths', {}).get('native_tuned', {})
  usb = row.get('usb', {})
  if not row.get('output_sha256') or row['output_sha256'] != usb.get('received_sha256'):
    return None
  if 'bulk' in row or 'transport' in usb:
    bulk = row.get('bulk', {})
    if (usb.get('transport') == 'ffs_bulk' and bulk.get('frames') == usb.get('frames') == 9001
        and type(bulk.get('interface')) is int and 0 <= bulk['interface'] <= 255 and valid_bulk_hello(usb, bulk['interface'])
        and 'request_pair' not in row and 'response_pair' not in usb and 'first_lanes' not in usb):
      return 'ffs_bulk'
  else:
    tx, rx = row.get('request_pair', {}), usb.get('response_pair', {})
    if (len(usb.get('first_lanes', [])) == 3 and tx.get('copies_verified') == rx.get('copies_verified') == 9000
        and type(tx.get('rescue_first')) is int and 0 <= tx['rescue_first'] <= 9000
        and tx.get('receipts') == rx.get('receipts') == 9000-tx['rescue_first']):
      return 'ncm_tcp'
  return None


def home_ncm_snapshot(net=Path('/sys/class/net/usb0'), proc=Path('/proc/net')):
  """Passive endpoint samples only. No connection, service restart, or claim about HTTP health."""
  import socket
  from openpilot.tools.nexo_usb.probe import COMMA
  try:
    index = int((net / 'ifindex').read_text())
    carrier = (net / 'carrier').read_text().strip() == '1'
    changes = int((net / 'carrier_changes').read_text())
  except (OSError, ValueError):
    index = carrier = changes = None
  local = f'{int.from_bytes(socket.inet_aton(COMMA), sys.byteorder):08X}'
  listeners = set()
  observed = []
  for name, hosts in (('tcp', ('00000000', local)), ('tcp6', ('0'*32,))):
    try:
      rows = (proc / name).read_text().splitlines()
    except FileNotFoundError:
      continue  # An optional table can be absent on this kernel.
    except OSError:
      # A partial set cannot establish a baseline or prove preservation.
      listeners.clear()
      break
    observed.append(name)
    for row in rows:
      cols = row.split()
      if len(cols) > 9 and cols[3] == '0A' and cols[1] in (f'{addr}:1B58' for addr in hosts) and cols[9].isdigit() and int(cols[9]) > 0:
        listeners.add(int(cols[9]))
  return dict(usb0_ifindex=index, carrier=carrier, carrier_changes=changes, tables=observed, port7000_listeners=sorted(listeners))


def home_preservation(before, after):
  # Like fe_check, reject a recovered carrier or a partially replaced listener set.
  index, changes = before['usb0_ifindex'], before.get('carrier_changes')
  listeners = before['port7000_listeners']
  return dict(before=before, after=after, scope='boundary_samples_only',
              same_usb0=type(index) is int and index > 0 and index == after['usb0_ifindex'] and before['carrier'] is after['carrier'] is True
                        and type(changes) is int and changes >= 0 and changes == after.get('carrier_changes'),
              same_listener=bool(listeners) and listeners == after['port7000_listeners']
                            and set(before.get('tables', ())).issubset(after.get('tables', ())))


@contextmanager
def home_bulk_monitor(proof, frame_check, evidence):
  """Sample the original NCM listener and EP0 out of the frame loop. Never probe HTTP or write USB."""
  import threading
  before = home_ncm_snapshot()
  require(before['carrier'] and before['port7000_listeners'], 'No active NCM/7000 baseline')
  stop = threading.Event()
  due = threading.Event()
  errors = []
  stamp_lock = threading.Lock()
  last = seen = time.monotonic_ns()
  first = None
  evidence.update(samples=0, max_gap_ns=0, passed=False, baseline=before, span_ns=0)
  def stamp(*, sampled):
    nonlocal first, last, seen
    # The frame and monitor threads share one time line. Keep I/O outside
    # the lock, and never let a frame check refresh the sample deadline.
    with stamp_lock:
      now = time.monotonic_ns()
      require(now >= seen, 'NCM monitor clock reversed')
      seen = now
      gap = now-last
      if sampled:
        if first is None:
          first = now
        evidence['span_ns'] = now-first
        evidence['max_gap_ns'] = max(evidence['max_gap_ns'], gap)
        evidence['samples'] += 1
        last = now
      require(gap <= 3_000_000_000, 'NCM monitor stalled')
  def sample():
    status = home_preservation(before, home_ncm_snapshot())
    require(status['same_usb0'] and status['same_listener'], 'NCM or 7000 listener changed')
    require(agnos_owner_proof(3) == proof, 'AGNOS holder changed')
    stamp(sampled=True)
  def monitor():
    try:
      while not stop.is_set():
        # Prefer the Jetson compute window. Continue checking on a wall clock
        # even when no request is submitted or the endpoint stops returning.
        due.wait(1)
        due.clear()
        if not stop.is_set():
          sample()
    except Exception as exc:
      errors.append(exc)
  def checked():
    if errors:
      raise RuntimeError(str(errors[0])) from errors[0]
    stamp(sampled=False)
    return frame_check()
  checked.request_sample = due.set
  sample()
  thread = threading.Thread(target=monitor, daemon=True)
  thread.start()
  try:
    yield checked
  finally:
    stop.set()
    due.set()
    thread.join(2)
  require(not thread.is_alive(), 'Unconfirmed NCM monitor cleanup')
  checked()
  sample()
  evidence['passed'] = True


def home_monitor_window(keep, monitor, elapsed):
  """Tie the in-stream monitor to the same endpoints and the measured replay duration."""
  # The outer samples can agree with each other even if a different listener
  # set was present for the entire monitored interval.
  baseline = monitor.get('baseline')
  for row in (baseline, keep.get('before'), keep.get('after')):
    if not (isinstance(row, dict) and row == baseline and row.get('carrier') is True
            and type(row.get('usb0_ifindex')) is int and row['usb0_ifindex'] > 0
            and type(row.get('carrier_changes')) is int and row['carrier_changes'] >= 0
            and row.get('tables') in (['tcp'], ['tcp6'], ['tcp', 'tcp6'])
            and isinstance(row.get('port7000_listeners'), list) and row['port7000_listeners']
            and all(type(v) is int and v > 0 for v in row['port7000_listeners'])):
      return False
  span = monitor.get('span_ns')
  return (type(span) is int and 0 < span <= (monitor['samples']-1) * monitor['max_gap_ns']
          and valid_peak(elapsed) and 450 < elapsed <= span*1e-9)


def home_verdict(report):
  """Strict detached result, independent of service status and driving approval."""
  paths = report.get('paths', {})
  recovery = paths.get('native_control', {}).get('recovery', {})
  tuned = paths.get('native_tuned', {})
  renderer = report.get('renderer_bench', {})
  usb, panel = tuned.get('usb', {}), tuned.get('panel20', {})
  # A success flag cannot override a missed deadline or a nonzero difference.
  peaks = (usb.get('first_ms'), usb.get('worst_ms', {}).get('total'))
  clean = all(tuned.get(k) == [0]*6 for k in ('static_original', 'original'))
  checks = dict(complete=report.get('status') == 'native_usb_measured' and report.get('frames') == 9001,
                exact=clean and tuned.get('sample_byte_identical') is True and report.get('previous_6001_identical') is True
                      and report.get('previous_9001_identical') is True,
                ai_20hz=tuned.get('sample_20hz_exact') is True and usb.get('steady_slot_hz') == 20
                        and all(usb.get(k) == 0 for k in ('misses', 'skipped', 'service_over_50ms'))
                        and all(valid_peak(t) and 0 < t < 50 for t in peaks),
                sim_20fps=renderer.get('source') == 'cluster_sim_drive' and renderer.get('writes_20fps') is True
                          and renderer.get('render_and_output_within_50ms') is True
                          and all(panel.get(k) == 0 for k in ('missed', 'skipped', 'late_total'))
                          and panel.get('writes', 0) >= 9000 and 0 < panel.get('peak_render_and_output_ns', 0) <= 50_000_000,
                together=renderer.get('simultaneous_pass') is True,
                recovery=recovery.get('before_237ms') is True and recovery.get('before_700ms') is True)
  if 'bulk_probe' in report:
    path = home_ai_path(report)
    keep = report.get('ncm_preservation', {})
    if report.get('agnos_owner_required'):
      continuity = usb.get('ncm_monitor')
      checks['ncm_during_bulk'] = (isinstance(continuity, dict) and continuity.get('passed') is True
                                   and type(continuity.get('samples')) is int and continuity['samples'] >= 151
                                   and type(continuity.get('max_gap_ns')) is int and 0 < continuity['max_gap_ns'] <= 3_000_000_000)
      if checks['ncm_during_bulk']:
        # First and last samples enclose the stream. Even with every gap
        # at its maximum, they must cover 9000 slots plus the final work.
        span_limit = (continuity['samples']-1) * continuity['max_gap_ns']
        elapsed = usb.get('steady_elapsed_s')
        checks['ncm_during_bulk'] = (span_limit > 450_000_000_000 and
                                     ('steady_elapsed_s' not in usb or valid_peak(elapsed) and 450 < elapsed <= span_limit*1e-9))
      checks['ncm_window'] = checks['ncm_during_bulk'] and home_monitor_window(keep, continuity, elapsed)
      hello = usb.get('bulk_hello')
      proof = hello.get('agnos_owner') if isinstance(hello, dict) else None
      checks['boot_mapping'] = (path == 'ffs_bulk' and isinstance(proof, dict) and proof.get('mapped') is True
                                and proof.get('profile') == '18.4' and type(proof.get('mapped_since_ns')) is int
                                and proof['mapped_since_ns'] > 0 and type(proof.get('interface')) is int
                                and proof.get('interface') == tuned.get('bulk', {}).get('interface') == 3)
    checks.update(transport=path is not None and report.get('ai_path_measured') == report.get('ai_path_requested') == path,
                  ncm=keep.get('same_usb0') is True, listener_7000=keep.get('same_listener') is True)
    if path == 'ncm_tcp':
      checks['opening'] = (valid_window_primes(usb.get('warmup', {}).get('window_primes'))
                           and report.get('prime_bytes_per_lane') == sum(HOME_PRIMES))
  return dict(checks, passed=all(checks.values()))


def validate_home_scene(row):
  low, high = row['speed_range_centi_kph']
  late, peak = row['late_total'], row['peak_ns']
  encode, output = row['peak_encode_wait_ns'], row['peak_output_ns']
  worst = row.get('worst_scene_render_encode_output_ns')
  require(isinstance(worst, list) and len(worst) == 4 and all(type(v) is int and v >= 0 for v in worst)
          and worst[0] > 0 and sum(worst[1:]) == row['peak_render_and_output_ns']
          and worst[1] <= row['peak_render_ns'] and worst[2] <= encode and worst[3] <= output, 'Invalid SIM stage timing')
  write, peak_send = row.get('worst_scene_write'), row.get('peak_send_ns')
  require(isinstance(write, dict) and type(peak_send) is int and type(write.get('send_ns')) is int
          and type(write.get('send_bytes')) is int and write['send_bytes'] > 0
          and 0 < write['send_ns'] <= min(worst[3], peak_send) and peak_send <= output, 'Invalid SIM write timing')
  if any(k in write for k in ('chunks', 'drain_ns', 'payload_write_ns')):
    require(all(type(write.get(k)) is int and write[k] >= 0 for k in ('chunks', 'drain_ns', 'payload_write_ns'))
            and 0 < write['chunks'] <= write['send_bytes'] and write['drain_ns']+write['payload_write_ns'] <= write['send_ns'],
            'Invalid SIM transfer timing')
  if 'encoded_bytes' in row or 'largest_unit_bytes' in row:
    require(all(type(row.get(k)) is int for k in ('encoded_bytes', 'largest_unit_bytes', 'writes'))
            and write['send_bytes'] <= row['largest_unit_bytes'] <= row['encoded_bytes'] <= row['largest_unit_bytes']*row['writes'],
            'Invalid SIM encoded volume')
  if 'output_cpu_ns' in write:  # Older offline reports have no per-thread clock.
    require(type(write['output_cpu_ns']) is int and 0 <= write['output_cpu_ns'] <= worst[3]+100_000, 'Invalid SIM CPU evidence')
  require(all(type(v) is int for v in (low, high, late, encode, output)) and 0 <= low < high < 40000
          and 0 < max(encode, output) <= peak <= encode+output and min(encode, output) >= 0
          and row['missed'] <= late <= row['writes'] and bool(late) == (row['peak_render_and_output_ns'] > 50_000_000),
          'Invalid home HUD evidence')


class RendererPacer:
  """Local to cluster.main's one frame sleep, with real clocks and no catch-up bursts."""
  def __init__(self):
    self.due = None

  def __getattr__(self, name):
    return getattr(time, name)

  def sleep(self, remaining):
    now = time.monotonic()
    if self.due is None or self.due <= now or self.due > now+.05:
      self.due = now+remaining
    time.sleep(max(0., self.due-now))
    self.due += .05


def start_panel(scope):
  import gc
  if gc.isenabled():
    gc.collect()
  scope.enter_context(panel_gc_window())
  panel = scope.enter_context(diagnostic_hud())
  if JETLINK_RENDERER:
    require(isinstance(panel, RendererClock), f'Live renderer unavailable: {panel}')
  label = 'SIM driving 20 FPS' if HOME_HUD else 'live cluster 20 FPS' if JETLINK_RENDERER else 'diagnostic 20 FPS'
  print('NEXO HUD:', panel['state'] if isinstance(panel, dict) else label, file=sys.stderr, flush=True)
  return panel


def home_renderer(base, draw, simulator, commands, evidence):
  """Private display subclass. No synthetic events, parameters, gear samples or model inputs."""
  class HomeCluster(base):
    def render(self, state, signal_lights=None):
      scene = simulator.update(commands.update(.05), .05)
      require(scene.gear_text == 'D' and scene.lanes and not scene.onroad and 0 <= scene.speed_kph < 400,
              'Invalid home simulation')
      self.set_screen_mode(0)  # Local default 3D scene even if the device's saved view is navigation.
      draw(self, scene)
      self._draw_text('모의 주행  /  SIM', 960., 40., 30, (255, 185, 44), anchor='center')
      evidence['seq'] += 1
      evidence['speed'] = round(scene.speed_kph*100)
  return HomeCluster


def home_nv12_capture(ui, hud):
  """Reuse Carrot's portrait shader, including its mirror, only in the isolated SIM process."""
  from contextlib import contextmanager
  import numpy as np

  @contextmanager
  def capture(self, state, *, portrait_upload, output_width, output_height, flip_x):
    w, h = output_width, output_height
    require(portrait_upload and h == 1920 and w in (462, 464, 480), 'Unexpected SIM panel layout')
    # The GPU packs four bytes per texel. Strip padding, never crop visible columns.
    stride, rows = (w+3) & ~3, h+h//2
    # The packed texture readback reverses the portrait Y axis relative to the RGBA path.
    with self.render_to_nv12_buffer(state, w, h, stride, h, h//2, stride*h, stride*rows, flip_x=not flip_x) as packed:
      if stride == w:
        # submit_rgba writes to the encoder synchronously within this context.
        # Keep the raylib image alive until the last write, including on failure.
        with memoryview(packed).cast('B').toreadonly() as view:
          require(view.nbytes == rows*w, 'Invalid packed SIM readback')
          yield view, w, h
        return
      if not hasattr(self, '_sim_planes'):
        self._sim_planes = np.empty((rows, w), np.uint8)
      self._sim_planes[:] = np.frombuffer(packed, np.uint8).reshape(rows, stride)[:, :w]
    yield memoryview(self._sim_planes).cast('B'), w, h

  ui.render_to_rgba_buffer = hud.guarded_capture(capture, lambda: hud._vehicle_source)


def home_nv12_pipeline(base, *, bulk_rate=None):
  """Keep the HUD expiry queue, neutral IDR, H264 framing and USB writes in the original pipeline."""
  class NV12Pipeline(base):
    def _ffmpeg_command(self, ffmpeg, encoder, output_muxer):
      cmd = super()._ffmpeg_command(ffmpeg, encoder, output_muxer)
      formats = [i+1 for i, arg in enumerate(cmd) if arg == '-pix_fmt']
      require(encoder == 'libx264' and len(formats) == 2 and formats[0] < cmd.index('-i') < formats[1] < len(cmd)
              and [cmd[i] for i in formats] == ['rgba', 'yuv420p'], 'Unexpected SIM encoder layout')
      # libx264 accepts interleaved UV directly. Keep the existing baseline H.264 stream.
      for index in formats:
        cmd[index] = 'nv12'
      if bulk_rate is not None:
        # Spend more work on independent intra pictures to reduce panel OUT
        # traffic. Never use a predictive frame or change the expiry policy.
        flags = (('-b:v', bulk_rate), ('-maxrate', bulk_rate), ('-bufsize', bulk_rate),
                 ('-g', '1'), ('-bf', '0'), ('-profile:v', 'baseline'), ('-preset', 'ultrafast'))
        require(all(cmd.count(k) == 1 and cmd[cmd.index(k)+1:cmd.index(k)+2] == [v] for k, v in flags),
                'Unexpected SIM Bulk encoder settings')
        cmd[cmd.index('-preset')+1] = 'superfast'
      return cmd

    def _write_all(self, fd, data, byte_count):
      w, h = self.encoder_width, self.encoder_height
      size = w*h*3//2
      require(h == 1920 and w in (462, 464, 480) and byte_count == w*h*4, 'Incorrect SIM frame size')
      if memoryview(data).nbytes == byte_count:
        # The existing expiry guard supplies a neutral RGBA prime, never a SIM picture.
        import subprocess
        from openpilot.tools.jetson.hud import waiting_frame
        require(data == waiting_frame(*self._sim_layout), 'Unexpected SIM fallback pixels')
        cmd = ['/usr/bin/ffmpeg', '-loglevel', 'error', '-filter_threads', '1', '-f', 'rawvideo',
               '-pix_fmt', 'rgba', '-s:v', f'{w}x{h}', '-i', 'pipe:0', '-frames:v', '1',
               '-threads:v', '1', '-f', 'rawvideo', '-pix_fmt', 'nv12', 'pipe:1']
        data = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True, timeout=2).stdout
      require(memoryview(data).nbytes == size, 'Incomplete SIM NV12 frame')
      super()._write_all(fd, data, size)
  return NV12Pipeline


def home_panel(base):
  """Time only SIM H.264 transfers. Keep command replies, chunk boundaries and write checks intact."""
  import threading
  class SimPanel(base):
    _sim_owner = None

    def send_h264_chunk(self, *args, **kwargs):
      self.sim_drain_ns = self.sim_write_ns = 0
      self._sim_owner = threading.get_ident()
      try:
        return super().send_h264_chunk(*args, **kwargs)
      finally:
        self._sim_owner = None

    def _drain_input(self, attempts=3, timeout_ms=20):
      if self._sim_owner != threading.get_ident():
        return super()._drain_input(attempts, timeout_ms)
      # Only the optional no-ACK IN drain uses this wait. Never set a zero
      # libusb timeout (unbounded), change the OUT timeout or drop attempts.
      start = time.monotonic_ns()
      result = super()._drain_input(attempts, 1 if timeout_ms == 2 else timeout_ms)
      self.sim_drain_ns += time.monotonic_ns()-start
      return result

    def _write_h264_payload(self, payload):
      start = time.monotonic_ns()
      result = super()._write_h264_payload(payload)
      if self._sim_owner == threading.get_ident():
        self.sim_write_ns += time.monotonic_ns()-start
      return result
  return SimPanel


def renderer_worker():
  """Isolate real cluster adapters and raylib in a fresh process under the detached standby lease."""
  import ctypes
  import signal
  import socket
  import struct
  import sys
  parent, fd, session = sys.argv[1:]
  require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == int(parent), 'Lost renderer parent')
  def stop(*_):
    raise SystemExit(0)
  signal.signal(signal.SIGTERM, stop)
  receipts = socket.socket(fileno=int(fd))
  receipts.setblocking(False)
  root = Path('/opt/carrot-jetlink/current').resolve(strict=True)
  sys.path[:0] = [str(root), str(root / 'carrot-server/third_party/jetlink')]
  os.environ['CARROT_JETSON'] = str(root / 'carrot-server')
  from openpilot.tools.jetson import boot_display, hud, hud_encoder
  from openpilot.tools.jetson.snapshot import read_snapshot
  def check():
    require(panel_session(read_snapshot()) == session and os.getppid() == int(parent), 'Lost renderer session')
  check()
  boot_display.prepare()
  import cluster_usb_display as usb
  usb._set_cluster_hud_connected = lambda _: None
  # No operating status/connection markers from the experimental renderer.
  hud.atomic_json = lambda *args: None
  if HOME_HUD:
    # Capture the standard D scene before the live-specific gear dispatcher is installed.
    import cluster_renderer
    draw = cluster_renderer.ClusterUiRenderer.render
  hud.install_adapters(native=True)
  import main as cluster
  evidence = dict(seq=0, speed=0)
  if HOME_HUD:
    from cluster_simulator import ClusterSimulator, RandomInputSource
    simulator = ClusterSimulator()
    simulator.speed_kph = 45.
    cluster.ClusterUiRenderer = home_renderer(cluster.ClusterUiRenderer, draw, simulator, RandomInputSource(), evidence)
    home_nv12_capture(cluster.ClusterUiRenderer, hud)
    cluster.H264UsbPipeline = home_nv12_pipeline(cluster.H264UsbPipeline, bulk_rate=SIM_BULK_RATE)
    print('NEXO HUD: SIM only, no vehicle signals published', file=sys.stderr, flush=True)
  timing = hud.RENDER_TIMING
  render_times = {}
  def find(_):
    require(usb.find_supported_usb_product(0x0092) == 0x0092, 'Unsupported HUD panel')
    return 0x0092

  class Panel(usb.TuringUsbDisplay):
    def __init__(self, *args, **kwargs):
      check()
      kwargs['expected_product_id'] = find(None)
      super().__init__(*args, **kwargs)

    def _reset_and_reconnect(self):
      raise RuntimeError('Renderer USB reset prohibited')

    def close(self):
      self._disconnected = True
      super().close()

  class Pipeline(hud_encoder.pipeline_class(cluster.H264UsbPipeline, timing)):
    def submit_rgba(self, *args, **kwargs):
      check()
      require(self.fps == 20 and self.gop == 1, 'Unexpected renderer format')
      if HOME_HUD and evidence['seq'] == 1:
        # Shader compilation can outlive the first input. Discard this single dry render
        # before the encoder, then require all twenty fresh panel writes as usual.
        print('NEXO HUD: SIM shader warm-up (no USB write)', file=sys.stderr, flush=True)
        return
      if HOME_HUD:
        require(timing['display_mode'] == 'vehicle', 'Expired SIM source')
        self._sim_layout = (self.encoder_width, self.encoder_height, timing['portrait_upload'], timing['flip_x'])
      stamp = timing['capture_mono']
      before = timing.get('encoder_queue_skips', 0)
      render_times[stamp] = (round(timing['render_ms']*1e6), evidence['seq'], evidence['speed'])
      super().submit_rgba(*args, **kwargs)
      if timing.get('encoder_queue_skips', 0) != before:
        render_times.pop(stamp)
      require(len(render_times) <= 6, 'Unbounded renderer queue')

    def _record_h264_send(self, source, byte_count, milliseconds):
      # Reuse the pipeline's measurement around each display.send_h264_chunk call.
      if HOME_HUD:
        self._sim_send_ns += round(milliseconds*1e6)
        self._sim_send_bytes += byte_count
        self._sim_chunks += 1
        self._sim_drain_ns += self.usb_display.sim_drain_ns
        self._sim_write_ns += self.usb_display.sim_write_ns
      super()._record_h264_send(source, byte_count, milliseconds)

    def _hud_access_unit(self, raw):
      encoded = time.monotonic_ns()
      if HOME_HUD:
        cpu_start = time.thread_time_ns()
        self._sim_chunks = self._sim_drain_ns = self._sim_write_ns = 0
      self._sim_send_ns = self._sim_send_bytes = 0
      check()
      with self._hud_lock:
        frame = self._hud_frames[0]
      super()._hud_access_unit(raw)
      if frame.get('prime'):
        return
      if HOME_HUD:
        cpu_ns = time.thread_time_ns()-cpu_start
      done = time.monotonic_ns()
      require(timing.get('output_final_chunk') is True and timing.get('last_encoded_mode') == 'vehicle'
              and frame['display_mode'] == 'vehicle' and done*1e-9 < frame['frame_expires_mono'], 'Missing fresh vehicle write')
      # No pixels or vehicle data cross the private receipt channel.
      render, seq, speed = render_times.pop(frame['capture_mono'])
      receipt = struct.pack('!QQQQ', round(frame['capture_mono']*1e9), done, timing.get('encoder_queue_skips', 0), render)
      if HOME_HUD:
        receipt += struct.pack('!QIIQII', encoded, seq-1, speed, self._sim_send_ns, self._sim_send_bytes, cpu_ns)
        receipt += struct.pack('!IQQ', self._sim_chunks, self._sim_drain_ns, self._sim_write_ns)
      receipts.send(receipt)

  cluster.time = RendererPacer()
  cluster.find_supported_usb_product = find
  cluster.TuringUsbDisplay = home_panel(Panel) if HOME_HUD else Panel
  cluster.resolved_usb_brightness = hud.hud_brightness(cluster.resolved_usb_brightness)
  cluster.current_wall_clock_text = hud.hud_clock_text
  cluster.H264UsbPipeline = Pipeline
  sys.argv = ['nexo-renderer-bench', '--input', 'live', '--output', 'usb', '--fps', '20', '--usb-codec', 'h264',
              '--usb-h264-backend', 'ffmpeg', '--usb-h264-ffmpeg-encoder', 'libx264', '--usb-h264-ffmpeg-threads', '2' if HOME_HUD else '1',
              '--usb-h264-gop', '1', '--usb-h264-ffmpeg', '/usr/bin/ffmpeg']
  if HOME_HUD and SIM_BULK_RATE is not None:
    sys.argv.extend(['--usb-h264-bitrate', SIM_BULK_RATE])
  check()
  cluster.main(exit_on_error=False)
  require(receipts.recv(8) == b'stop', 'Renderer exited early')


def renderer_preflight():
  from openpilot.tools.jetson import display_owner
  from openpilot.tools.jetson.snapshot import read_snapshot
  from openpilot.tools.jetson.state import RUNTIME, read_fresh
  session = panel_session(read_snapshot())
  require(not display_owner.hud_requested() and not read_fresh(RUNTIME / 'hud-status.json', 2), 'HUD already active')
  require(read_fresh(RUNTIME / 'boot-panel-write.json', 8.), 'Standby panel not ready')
  require(os.access(RENDERER_AUTH, os.R_OK) and Path('/tmp/.X11-unix/X1').is_socket(), 'Protected Xorg unavailable')
  return session


class RendererClock(PanelClock):
  def __init__(self, channel, process):
    super().__init__()
    self.channel, self.process = channel, process
    self.skips = 0
    self.peak_render = self.peak_total = 0
    self.last_scene = self.peak_encoder = self.peak_output = self.late_total = 0
    self.low, self.high = 40000, 0
    self.worst_stages = self.worst_write = None
    self.peak_send = self.sent_bytes = self.largest_unit = 0

  def check(self):
    import struct
    require(self.process.poll() is None, 'Renderer process exited')
    for _ in range(64):
      try:
        data = self.channel.recv(85)
      except BlockingIOError:
        break
      require(len(data) == (84 if HOME_HUD else 32), 'Bad renderer receipt')
      capture, done, skips, render = struct.unpack_from('!QQQQ', data)
      if HOME_HUD:
        encoded, seq, speed, send_ns, send_bytes, cpu_ns = struct.unpack_from('!QIIQII', data, 32)
        chunks, drain_ns, write_ns = struct.unpack_from('!IQQ', data, 64)
        require(0 < chunks <= send_bytes and drain_ns+write_ns <= send_ns, 'Invalid SIM transfer breakdown')
        require(cpu_ns <= done-encoded+100_000, 'Invalid SIM output CPU time')
        require(0 < send_ns <= done-encoded and send_bytes > 0, 'Invalid SIM panel write')
        require(capture <= encoded <= done and seq == self.last_scene+1+skips-self.skips and speed < 40000,
                'Unverified simulated driving scene')
        self.last_scene = seq
      require(0 < capture <= done <= time.monotonic_ns() and skips >= self.skips and render < 500_000_000
              and (not self.rows or (self.rows[-1][0] < capture and self.rows[-1][1] < done)), 'Stale renderer receipt')
      if self.start is not None and self.start <= done and (self.end is None or done <= self.end):
        self.missing += skips-self.skips
        self.peak_render = max(self.peak_render, render)
        self.peak_total = max(self.peak_total, done-capture+render)
        if HOME_HUD:
          self.low, self.high = min(self.low, speed), max(self.high, speed)
          self.peak_encoder = max(self.peak_encoder, encoded-capture)
          self.peak_output = max(self.peak_output, done-encoded)
          self.peak_send = max(self.peak_send, send_ns)
          self.sent_bytes += send_bytes
          self.largest_unit = max(self.largest_unit, send_bytes)
          self.late_total += int(done-capture+render > 50_000_000)
          if done-capture+render == self.peak_total:
            self.worst_stages = [seq, render, encoded-capture, done-encoded]
            self.worst_write = dict(send_ns=send_ns, send_bytes=send_bytes, output_cpu_ns=cpu_ns,
                                    chunks=chunks, drain_ns=drain_ns, payload_write_ns=write_ns)
      self.skips = skips
      self.rows.append((capture, done))
    require(self.rows and time.monotonic_ns()-self.rows[-1][1] < 250_000_000, 'Renderer stalled')

  def summary(self):
    row = dict(super().summary(), source='cluster_live_offroad', target_fps=20, clock='capture_to_last_chunk',
               peak_render_ns=self.peak_render, peak_render_and_output_ns=self.peak_total)
    if HOME_HUD:
      row.update(source='cluster_sim_drive', speed_range_centi_kph=[self.low, self.high], late_total=self.late_total,
                 peak_encode_wait_ns=self.peak_encoder, peak_output_ns=self.peak_output,
                 worst_scene_render_encode_output_ns=self.worst_stages, worst_scene_write=self.worst_write,
                 peak_send_ns=self.peak_send, encoded_bytes=self.sent_bytes, largest_unit_bytes=self.largest_unit)
    return row


@contextmanager
def renderer_process(session, auth):
  import socket
  import subprocess
  env = dict(os.environ, DISPLAY=':1', XAUTHORITY=auth, NEXO_PANEL_OWNER='1', XDG_CACHE_HOME='/dev/null',
             MESA_SHADER_CACHE_DISABLE='true', __GL_SHADER_DISK_CACHE='0')
  reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  with reader, writer:
    reader.setblocking(False)
    cmd = [sys.executable, '-I', '-B', '-c', RENDERER_CODE, str(os.getpid()), str(writer.fileno()), session]
    child = subprocess.Popen(cmd, pass_fds=(writer.fileno(),), env=env, cwd='/run/carrot-jetlink-display',
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    writer.close()
    try:
      clock = RendererClock(reader, child)
      deadline = time.monotonic()+15
      # Prime one second of real rendering, including first shader compilation, before AI qualification.
      while len(clock.rows) < 20:
        left = deadline-time.monotonic()
        require(left > 0 and select.select([reader], [], [], min(left, .25) if clock.rows else left)[0], 'Renderer startup timeout')
        clock.check()
      yield clock
      clock.check()
    finally:
      if child.poll() is None:
        try:
          stop_sent = reader.send(b'stop') == 4
        except OSError:
          stop_sent = False
        child.terminate()
      else:
        stop_sent = False
      try:
        child.wait(timeout=3)
      except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        raise RuntimeError('Renderer shutdown timeout') from None
      if sys.exc_info()[0] is None:
        require(stop_sent and child.returncode == 0, f'Renderer exit {child.returncode}')


def panel_picture(width, height, mirror):
  """Offroad status only. No vehicle pixels, signals, predictions or changes to Params."""
  from PIL import Image, ImageDraw, ImageFont
  from openpilot.tools.jetson.boot_display import panel_frame
  face = str(ROOT / 'current/openpilot/selfdrive/assets/fonts/KaiGenGothicKR-Bold.ttf')
  font = ImageFont.truetype(face, 40)
  canvas = Image.new('RGB', (width, height), '#101821')
  draw = ImageDraw.Draw(canvas)
  draw.text((64, 46), 'NEXO FE    /    JETLINK USB    /    OFFROAD', font=font, fill='#65d7bb')
  draw.text((64, 134), 'AI 추론 및 HUD 동시 전송 시험 중', font=font, fill='white')
  draw.text((64, 213), '주행 불가    ·    진단 전용 화면', font=font, fill='#ffbf75')
  draw.rectangle((64, 334, width-65, 365), fill='#26394a')
  import numpy as np
  pixels = np.array(panel_frame(canvas, mirror).convert('RGBA'))
  view = memoryview(pixels).cast('B')
  # Portrait upload. Reuse the buffer once FFmpeg's synchronous stdin write has consumed it.
  bar = pixels[64:width-64, height-366:height-334, :3]
  if not mirror & 1:
    bar = bar[::-1]
  def render(tick, frame):
    y = round(len(bar)*min(frame, SOAK_FRAMES)/SOAK_FRAMES)
    bar[:y] = (101, 215, 187)
    bar[y:] = (38, 57, 74)
    mark = (tick*12)%(len(bar)-15)
    bar[mark:mark+15] = 255
    return view
  return render


@contextmanager
def run_panel_clock(clock, pipeline, timing, render, check):
  import threading
  stop, ready = threading.Event(), threading.Event()
  errors = []
  def drive():
    try:
      period = 50_000_000
      due = time.monotonic_ns()
      tick = 0
      while not stop.wait(max(0., (due-time.monotonic_ns())*1e-9)):
        check()
        now = time.monotonic_ns()
        lost = max(0, (now-due)//period)
        if clock.start is not None and clock.end is None:
          clock.missing += lost
        due += lost*period
        timing.update(capture_mono=due*1e-9, display_mode='bench')
        clock.pending.append(due)
        pipeline.submit_rgba(render(tick, clock.frame), pipeline.width, pipeline.height)
        require(not timing.get('encoder_queue_skips') and len(clock.pending) <= 4, 'HUD encoder backlog')
        if clock.rows:
          require(now-clock.rows[-1][1] < 250_000_000, 'HUD output stalled')
          ready.set()
        tick += 1
        due += period
    except Exception as exc:
      errors.append(exc)
      ready.set()
  def healthy():
    if errors:
      raise RuntimeError('Diagnostic HUD stopped') from errors[0]
    pipeline.check_error()
    require(clock.rows and time.monotonic_ns()-clock.rows[-1][1] < 250_000_000, 'No current panel write')
  thread = threading.Thread(target=drive, daemon=True)
  thread.start()
  try:
    require(ready.wait(4), 'HUD startup timeout')
    healthy()
    clock.check = healthy
    yield clock
    healthy()
  finally:
    stop.set()
    thread.join(1)
    require(not thread.is_alive(), 'HUD submit did not stop')


@contextmanager
def diagnostic_hud():
  """Temporary protected standby lease, only for the explicit detached-panel test."""
  from collections import deque
  from contextlib import ExitStack
  from openpilot.tools.jetson.state import RUNTIME, read_fresh
  try:
    from openpilot.tools.jetson import display_owner, boot_display, hud_encoder
    from openpilot.tools.jetson.snapshot import read_snapshot
    session = panel_session(read_snapshot())
  except ImportError:
    yield dict(state='missing_adapter')
    return
  except (ValueError, TypeError) as exc:
    reason = str(exc)
    yield dict(state=reason if reason in ('missing_snapshot', 'display_requested_or_unknown', 'no_ncm_session') else 'invalid_snapshot')
    return
  if display_owner.hud_requested() or read_fresh(RUNTIME / 'hud-status.json', 2):
    yield dict(state='active_renderer')
    return
  import subprocess
  try:
    muxers = subprocess.run(['/usr/bin/ffmpeg', '-hide_banner', '-muxers'], capture_output=True, timeout=4, check=True)
    encoders = subprocess.run(['/usr/bin/ffmpeg', '-hide_banner', '-encoders'], capture_output=True, timeout=4, check=True)
    if b'avi' not in muxers.stdout.split() or b'libx264' not in encoders.stdout.split():
      raise ValueError('Missing AVI or libx264')
  except (ValueError, OSError, subprocess.SubprocessError):
    yield dict(state='missing_ffmpeg')
    return
  directory = display_owner.DIRECTORY
  if (not read_fresh(RUNTIME / 'boot-panel-write.json', 8.) or directory.is_symlink() or not directory.is_dir()
      or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077):
    yield dict(state='no_standby')
    return

  def check():
    require(panel_session(read_snapshot()) == session, 'NCM display owner changed')
  clock = PanelClock()
  clock.pending = deque()
  timing = {}
  with ExitStack() as stack:
    # Reuse the protected boot path, including the no-reset panel adapter and RAM bus lock.
    boot_display.prepare()
    import cluster_usb_display as usb
    from cluster_h264_pipeline import H264UsbPipeline
    if usb.find_supported_usb_product(0x0092) != 0x0092:
      yield dict(state='unsupported_panel')
      return
    check()
    if not stack.enter_context(display_owner.panel_owner(hud=True, timeout=4.)):
      yield dict(state='no_lease')
      return
    check()
    if JETLINK_RENDERER:
      with renderer_process(session, RENDERER_AUTH) as clock:
        yield clock
      return
    stack.callback(setattr, usb, '_set_cluster_hud_connected', usb._set_cluster_hud_connected)
    usb._set_cluster_hud_connected = lambda _: None  # Same private diagnostic policy as Carrot boot_display.
    class Panel(usb.TuringUsbDisplay):
      def _reset_and_reconnect(self):
        raise RuntimeError('Diagnostic USB reset prohibited')

      def close(self):
        self._disconnected = True  # Preserve the last status until the normal boot display resumes.
        super().close()

    class Pipeline(hud_encoder.pipeline_class(H264UsbPipeline, timing)):
      def _hud_access_unit(self, raw):
        check()
        super()._hud_access_unit(raw)
        require(timing.get('output_final_chunk') is True and timing.get('last_encoded_mode') == 'bench', 'Missing final panel chunk')
        clock.rows.append((clock.pending.popleft(), time.monotonic_ns()))

    panel = Panel(brightness=65, display_fps=20, expected_product_id=0x0092)
    stack.callback(panel.close)
    panel.open()
    width, height = panel.landscape_width, panel.landscape_height
    require(width == 1920 and height in (462, 480), 'Unsupported diagnostic size')
    snapshot = read_snapshot()
    check()
    import base64
    mirror = int(base64.b64decode(snapshot['params'].get('ClusterHudMirror', ''), validate=True) or b'0')
    render = panel_picture(width, height, mirror)
    pipe = Pipeline(panel, height, width, 1, 20, '2333k', 1, 'ffmpeg', '', '/usr/bin/ffmpeg', 'libx264',
                    '', 'nv12', 0, 'vbr-cfr', False, 0, False, False, '', False, ffmpeg_threads=1)
    stack.callback(pipe.close)
    check()
    pipe.start()
    yield stack.enter_context(run_panel_clock(clock, pipe, timing, render, check))


def send_intake(link, secret, kind, seq):
  # A four-byte authenticated frame number carries no model output and cannot complete a request.
  require(link.intake and link.receive_reserve and link.last_intake < seq <= link.count+1, 'Invalid intake')
  usb_send(link.reserve, secret+b'reserve', kind, link.reply_count+link.receipts+1, seq.to_bytes(4, 'little'), timeout=.02)
  link.receipts += 1
  link.last_intake = seq


# Private to the panel trial. Other SSH workers do not use these delays.
PANEL_RISK_MS = 2
PANEL_SERVICE_MS = 23
PANEL_WARMUPS = 10
HOME_PRIMES = (16*1024, 24*1024)
PANEL_REQUEST_MS = 3
PANEL_RESPONSE_MS = 2
PANEL_ACK_MS = 15
PANEL_ACK_CAP_MS = 18


def panel_copy_slot(link, seq, until):
  """Separate writes on the shared gadget without adding a fixed sleep after a slow first write."""
  if link.last_aux_sent == seq:
    return
  if link.receive_reserve:
    start = link.reply_start
    gap = PANEL_RESPONSE_MS
  else:
    frame, start = link.request_started
    require(frame == seq, 'Stale copy slot')
    gap = PANEL_REQUEST_MS
    if HOME_HUD and until is not None:
      # Charge wake, safety checks and encoding to the original release.
      # Only shorten the second copy's stagger, never extend a lane deadline.
      spent_ns = OUTAGE_MS*1_000_000 - round((until-start)*1e9)
      if spent_ns >= 9_000_000:
        gap = 0 if spent_ns >= 14_000_000 else 1
  due = start + gap*.001
  remaining = (due if until is None else min(due, until))-time.monotonic()
  if remaining > 0:
    # A pending receipt or recovery must take priority. Only the authenticated reader can consume it.
    select.select([link.reserve.sock], [], [], remaining)
  if link.receive_reserve:
    # Count the stagger against the first probe. A probe still requires both
    # complete queues and outstanding ACKs before sending an auxiliary copy.
    elapsed = (time.monotonic()-start)*1000
    target = link.home_probe_ms if HOME_HUD else MIDDLE_REPLY_MS
    link.FRONT_REPLY_MS = max(1 if HOME_HUD else PANEL_RISK_MS, target-elapsed)


def panel_reply_window(link, frame, service_ns):
  """Select the first queue probe, never a blind third write. Current TCP samples cover the preceding reply."""
  if frame == 1:
    link.reply_windows = dict(normal=0, slow_service=0, paired_retrans=0)
    link.previous_both = 0
  reason = 'normal'
  if link.both_retrans > link.previous_both:
    reason = 'paired_retrans'
  elif service_ns >= PANEL_SERVICE_MS*1_000_000:
    reason = 'slow_service'
  if HOME_HUD:
    # Reuse the TCP_INFO snapshots already taken for this reply. A single
    # increase affects just this window. Two-lane loss and slow service keep
    # their existing immediate pair and earlier risk probe.
    if frame == 1:
      link.previous_tx = link.lane_start
      link.single_retrans_windows = 0
    single = reason == 'normal' and link.lane_last != link.previous_tx
    link.home_probe_ms = 3 if single else 4
    link.single_retrans_windows += int(single)
    link.previous_tx = link.lane_last
  link.previous_both = link.both_retrans
  link.reply_windows[reason] += 1
  link.FRONT_REPLY_MS = MIDDLE_REPLY_MS if reason == 'normal' else PANEL_RISK_MS
  link.pace_copy = panel_copy_slot if reason == 'normal' else None
  link.reply_start = time.monotonic()


def usb_serve(link, secret, spec, run, frames, restore, *, delta_replies=False, original=None):
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  results, durations = [], []
  prior = b''
  keep = not frames
  hud = HudWindow() if JETLINK_SOAK and delta_replies else None
  active = getattr(link, 'panel_clock', None)
  if USB_BRIDGE:
    initial_tx = tcp_retrans(link)
  hidden = np.zeros(512, np.float32)
  count = usb_count(USB_BALANCED)
  if original is not None:
    require(len(original) == count+1, 'Incomplete Jetson reference')
  for i in range(count + 1):
    payload = usb_receive(link, secret, Msg.INFER_REQ, i+1, RAW_SIZE+5)
    if JETLINK_PANEL:
      link.received = i+1
    if hud and i and link.primary_received is not None:
      send_intake(link, secret, Msg.INFER_RESP, i+1)
    start = time.perf_counter_ns()
    raw = restore(payload, prior)
    if keep:
      if JETLINK_SOAK and i >= 256:
        # The synthetic shifts repeat every 256 images. Never reset recurrent state.
        prior = frames[i % 256]
        require(raw.startswith(prior), 'Nonperiodic photo input')
      else:
        prior = raw[:IMAGE_SIZE]
      frames.append(prior)
    else:
      # Compare every byte before queue feedback. Hold just a view until the next decode.
      fixture = frames[i]
      require(len(fixture) == IMAGE_SIZE and raw.startswith(fixture), 'Changed USB replay images')
      prior = memoryview(raw)[:IMAGE_SIZE].toreadonly() if delta_replies else raw[:IMAGE_SIZE]
    packed = usb_controls(i, hidden)
    require((bridge_state(packed) if USB_BRIDGE else packed.tobytes()) == raw[IMAGE_SIZE:], 'Remote feedback mismatch')
    image = np.frombuffer(prior, np.uint8).reshape(spec.warped_shape)
    actual = run(image, packed)
    if original is not None:
      # Compare before returning any candidate result or using its recurrent state.
      require(actual.tobytes() == original[i].tobytes(), f'Jetson original output drift at frame {i}')
    hidden = actual[spec.output_slices['hidden_state']]
    results.append(actual)
    encoded = encode_reply_delta(actual.tobytes(), results[-2].tobytes()) if delta_replies and i else None
    service_ns = time.perf_counter_ns()-start
    if USB_BRIDGE:
      response = bridge_reply(actual, service_ns, tcp_retrans(link)-initial_tx, encoded=encoded)
    else:
      response = actual.astype(np.float32).tobytes()
    if JETLINK_PANEL and i:
      panel_reply_window(link, i, service_ns)
    usb_send(link, secret, Msg.INFER_RESP, i+1, response)
    if JETLINK_PANEL:
      link.replied = i+1
    # Exclude the deliberate second write delay from service, but never from the client deadline.
    durations.append((service_ns if USB_SPACED else time.perf_counter_ns()-start)*1e-6)
    if active is not None:
      if i == 0:
        active.start = time.monotonic_ns()
      if i == count:
        active.end = time.monotonic_ns()
      active.frame = i
      active.check()
    if hud and i % 5 == 0:
      hud.observe()
      if i == count:
        link.hud_window = hud.result()
  if USB_BRIDGE:
    # Receipt makes even the last response's retransmits observable, outside the timed interval.
    require(usb_receive(link, secret, Msg.INFER_REQ, count+2, 3) == b'end', 'Missing bridge receipt')
    usb_send(link, secret, Msg.INFER_RESP, count+2, (tcp_retrans(link)-initial_tx).to_bytes(4, 'little'))
  return results, timing_summary(durations[1:], count=count)


def usb_interface():
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  iface = ncm.host_interface('enxf65282d69e40')
  ncm.require_usb_route(iface, ncm.JETSON_ADDR, ncm.COMMA_ADDR, host=True)
  return iface


@contextmanager
def usb_listener(key, *, schedule=None):
  import socket
  from contextlib import ExitStack
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  host, peer = ncm.JETSON_ADDR, ncm.COMMA_ADDR
  iface = usb_interface()
  index = socket.if_nametoindex(iface)
  secret = os.urandom(32)
  paired = USB_PAIRED and key in DUAL_PATHS
  with ExitStack() as sockets, socket.socket() as listener:
    ncm.bind_device(listener, iface)
    listener.bind((host, 0))
    connections = 3 if paired and key in ('native_control', 'native_tuned') else 2 if paired else 1
    listener.listen(connections)
    listener.settimeout(8)
    port = listener.getsockname()[1]
    # Only the verified SSH controller receives the session key. Never include it in a report.
    extra = '' if schedule is None else ' ' + json.dumps(schedule, separators=(',', ':'), allow_nan=False)
    line = f'NEXO1 {key} {port} {secret.hex()}{extra}\n'.encode()
    require(os.write(USB_READY, line) == len(line), 'Controller unavailable')
    peers = {}
    for _ in range(connections):
      conn, address = listener.accept()
      sockets.enter_context(conn)
      require(address[0] == peer and socket.if_nametoindex(iface) == index, 'Unexpected USB peer')
      peers[address[1]] = bench_tcp(conn) if JETLINK_PANEL else ncm.JetlinkNcmTcpTransport(conn)
    listener.close()
    ncm.require_usb_route(iface, host, peer, host=True)
    links = [peers[k] for k in sorted(peers)]
    require(len(links) == connections, 'Missing USB connection')
    reserve = dict(reserve=links[2], receive_reserve=True, duplex=True) if connections == 3 else {}
    yield (PairedUSB(links[:2], usb_count(True), **reserve, **PairedUSB.options(key, USB_SPACED)) if paired else links[0]), secret
    require(socket.if_nametoindex(iface) == index, 'USB link changed')
    ncm.require_usb_route(iface, host, peer, host=True)


def usb_four_threads(path, *, spin=False):
  import onnxruntime as ort
  from types import SimpleNamespace
  opts = ort.SessionOptions()
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  opts.intra_op_num_threads = 4
  opts.inter_op_num_threads = 1
  if not spin:
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
  session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
  require(session.get_providers() == ['CPUExecutionProvider'] and [v.name for v in session.get_outputs()] == ['outputs'],
          'Unexpected CPU worker')
  return SimpleNamespace(run=lambda args: {'outputs': session.run(['outputs'], args)[0]})


def usb_compare(spec, frames, ref, runs, records, name, thread_control=None):
  """Independent CPU queues and feedback. Never use any candidate's hidden state as a reference."""
  import numpy as np
  from jetlink.queues import PolicyQueues
  queue = PolicyQueues(spec)
  hidden = np.zeros(512, np.float32)
  for i, frame in enumerate(frames):
    image = np.frombuffer(frame, np.uint8).reshape(spec.warped_shape)
    feeds = queue.step(image, usb_controls(i, hidden))
    for k in IMAGES:
      feeds[k] = feeds[k].astype(np.uint8)
    expected = snapshot(ref.run(feeds))
    hidden = expected[spec.output_slices['hidden_state']]
    if thread_control is not None:
      # Identical feeds, original graph, default spin, change only intra-op thread count.
      layer_row(records['native2'], 'same_input_4t', snapshot(thread_control.run(feeds)), expected)
    for key, results in runs.items():
      compare_photo(records[key], key, name, i, results[i], expected)


def compare_photo(record, key, name, i, actual, expected):
  layer_row(record, name, actual, expected)
  if key == 'native_screened' and name == 'original':
    screen = record['screen']
    screen.setdefault('first_byte_drift', 0)
    if actual.tobytes() != expected.tobytes() and not screen['first_byte_drift']:
      screen['first_byte_drift'] = i+1
  if USB_BALANCED and i == FRAMES:
    record[name + '_first_window'] = record[name][0]
  if record[name][0]:
    record.setdefault(name + '_first', i+1)


# ORT session-local settings only. Preserve the installed graph, original outputs and independent reference sessions.
NATIVE_PROFILES = ((2, 'DISABLE_ALL'), (3, 'DISABLE_ALL'), (2, 'ENABLE_BASIC'), (3, 'ENABLE_BASIC'),
                   (4, 'ENABLE_BASIC'), (2, 'ENABLE_EXTENDED'), (2, 'ENABLE_ALL'), (4, 'ENABLE_ALL'))


def native_session(path, profile):
  import onnxruntime as ort
  from types import SimpleNamespace
  require(profile in NATIVE_PROFILES and ort.__version__ == '1.23.2', 'Unexpected native profile')
  opts = ort.SessionOptions()
  opts.intra_op_num_threads, level = profile
  opts.inter_op_num_threads = 1
  opts.graph_optimization_level = getattr(ort.GraphOptimizationLevel, 'ORT_' + level)
  session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
  require(session.get_providers() == ['CPUExecutionProvider'] and [v.name for v in session.get_outputs()] == ['outputs'],
          'Unexpected native session')
  return SimpleNamespace(run=lambda feeds: {'outputs': session.run(['outputs'], feeds)[0]})


def screen_native(path, samples, progress):
  """Use the fastest exact session on the fixed set. The recurrent photo sequence is held out."""
  from openpilot.tools.jetson.model_accuracy import input_digest
  rows = [row for batch in samples.values() for row in batch]
  require(len(rows) == 24, 'Missing native controls')
  scores = []
  for index, profile in enumerate(NATIVE_PROFILES):
    progress['phase'] = 'native_profile_' + str(index)
    try:
      session = native_session(path, profile)
    except (RuntimeError, ValueError):
      if not index:
        raise
      scores.append([-1, 0])
      continue
    durations = []
    for feeds, baseline, digest, _ in rows:
      start = time.perf_counter_ns()
      actual = snapshot(session.run(feeds))
      elapsed = time.perf_counter_ns()-start
      require(input_digest(feeds) == digest, 'Changed native input')
      if actual.tobytes() != baseline.tobytes():
        break
      durations.append(elapsed*1e-6)
    del session
    scores.append([len(durations), timing_summary(durations, count=24)[1] if len(durations) == 24 else 0])
    require(scores[0][0] == 24, 'Native profile changed original')
  selected = min((i for i, (n, _) in enumerate(scores) if n == 24), key=lambda i: scores[i][1])
  return selected, scores


# Thread-sensitive FP32 intermediates were observed between the first and third residual blocks.
# Each file is an exact cut from the pinned CPU execution graph, held only in a sealed memfd.
ARM_CHAIN = (
  ('armfirst', 4, '5e016579f730febb459e2efe92f745343b9c5b877b41126a3c2cb9ea54583e8d'),
  ('armmid', 2, '1ac33028ec99705f47bdc668d9d4a6be460fbf9d242277a1657207a7b5f8ad80'),
  ('armlate', 6, 'e84e90c5e342e6dedfb2f31d1bbd04efd242208ec8516fc8c13a7488de61e58d'),
  ('armheads', 2, '14b3e574ffd73c0ac9ec737487f5532f65eb1b6547b07a3ea7a7538c57d86fbc'),
)


def arm_files(model, stack):
  from onnx import TensorProto, helper
  require(hashlib.sha256(model.SerializeToString()).hexdigest() == ARM_EXPORT, 'Unverified CPU graph')
  g = model.graph
  a, b, c = (helper.make_tensor_value_info('InsertedPrecisionFreeCast_vision/' + name, TensorProto.FLOAT, shape)
             for name, shape in (('add_1', (1, 64, 32, 64)), ('add_3', (1, 128, 16, 32)), ('view', (1, 1024))))
  cuts = ((g.input[:2], [a]), ([a], [b]), ([b], [c]), ([c, *g.input[2:]], g.output))
  return [stack.enter_context(sealed_file(cut_stage(model, name, inputs, outputs, pin)))
          for (name, _, pin), (inputs, outputs) in zip(ARM_CHAIN, cuts, strict=True)]


class ChainFinite:
  """One synchronous chain. Adapted from Jetlink StatefulQueues._all_finite (see ../jetson/LICENSE.jetlink)."""
  def __init__(self):
    import numpy as np
    self.bits = np.empty(32768 if JETLINK_BUNDLE else 2576, np.uint16)
    self.flags = np.empty(384*16*32, np.bool_)

  def check(self, value):
    import numpy as np
    if value.size > self.flags.size:
      return np.isfinite(value).all()
    flags = self.flags[:value.size].reshape(value.shape)
    if value.dtype == np.float16 and value.size <= self.bits.size:
      bits = self.bits[:value.size].reshape(value.shape)
      np.bitwise_and(value.view(np.uint16), 0x7c00, out=bits)
      np.equal(bits, 0x7c00, out=flags)
      return not flags.any()
    return np.isfinite(value, out=flags).all()


class BoundCPU:
  """Reuse CPU tensors only within one synchronous chain. The caller snapshots the final result."""
  def __init__(self, session):
    import numpy as np
    import onnxruntime as ort
    self.session = session
    self.io = session.io_binding()
    self.inputs = {}
    self.outputs = []
    self.owners = []
    types = {'tensor(float)': np.float32, 'tensor(float16)': np.float16}
    for desc in session.get_outputs():
      require(desc.type in types and desc.shape and all(type(d) is int and d > 0 for d in desc.shape)
              and (math.prod(desc.shape) <= 384*16*32 or
                   (getattr(desc, 'name', None) == 'InsertedPrecisionFreeCast_vision/conv2d'
                    and desc.type == 'tensor(float)' and list(desc.shape) == [1, 64, 64, 128])), 'Unexpected bound tensor')
      data = np.empty(desc.shape, types[desc.type])
      owner = ort.OrtValue.ortvalue_from_numpy(data)
      self.owners.append(owner)
      self.io.bind_ortvalue_output(desc.name, owner)
      self.outputs.append(data)

  def run(self, feeds):
    import numpy as np
    for name, value in feeds.items():
      # Rebind fixed test cases and fresh feedback queues. Never cache an implicit contiguous copy by source identity.
      if self.inputs.get(name) is not value:
        contiguous = np.ascontiguousarray(value)
        self.io.bind_cpu_input(name, contiguous)
        self.inputs[name] = contiguous
    self.session.run_with_iobinding(self.io)
    return self.outputs


def arm_chain(paths, *, folded=False, schedule=None, gpu=None):
  import numpy as np
  import onnxruntime as ort
  from types import SimpleNamespace
  require(ort.__version__ == '1.23.2', 'Unverified ORT')
  import resource
  def create(path, threads, spin, *, unpack=False, outputs=1, inter=1, block_base=0):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, inter
    if inter > 1:
      # Schedule independent head operators inside this one inference only.
      opts.execution_mode = ort.ExecutionMode.ORT_PARALLEL
      opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry('session.intra_op.allow_spinning', '1' if spin else '0')
    if spin:
      # Only the active session can spin.
      opts.add_session_config_entry('session.force_spinning_stop', '1')
    if block_base:
      # Finer partitions can change Tanh rounding. Never apply to middle or policy sessions.
      require((threads == 4 and block_base in (1, 2)) or (threads == 6 and block_base == 1), 'Unexpected ARM partition')
      opts.add_session_config_entry('session.dynamic_block_base', str(block_base))
    if unpack:
      # Static Gemm weights otherwise select a different accumulation path on ARM.
      opts.add_session_config_entry('session.disable_prepacking', '1')
    s = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
    require(s.get_providers() == ['CPUExecutionProvider'] and len(s.get_outputs()) == outputs, 'Invalid ARM chain')
    return s, [v.name for v in s.get_inputs()], [v.name for v in s.get_outputs()]

  if gpu is not None:
    require(schedule == ARM_SCHEDULES[0] and not folded, 'Unsupported GPU suffix')
  policy_run = middle_run = None
  project = getattr(gpu, 'late', None)
  bundle = getattr(gpu, 'bundle', None)
  reference = None
  lookup = pixel_normalizer() if schedule is not None and schedule[0] == 'lut' else None
  chain = []
  bindings = {}
  for path, (stage, threads, _) in zip(paths, ARM_CHAIN, strict=True):
    spin = False
    inter = 1
    block_base = 0
    if schedule is not None:
      require(not folded and schedule in ARM_SCHEDULES, 'Unexpected ARM schedule')
      _, _, split, head_threads, head_inter, head_spin, late, _, bound, cached, middle_spin, stem, _, _, _, _, late_spin, front, late_base = schedule
      spin = stage != 'armlate' or late_spin
      if stage == 'armlate' and not late:
        block_base = late_base
      if stage == 'armfirst':
        spin, block_base = front
      if getattr(gpu, 'middle', None) is not None and stage in ('armfirst', 'armmid'):
        if stage == 'armmid':
          middle_run = middle_runner(gpu.middle, path, create)
        chain.append([])
        continue
      if stage == 'armfirst' and stem:
        # Tanh can change at a parallel chunk boundary. Keep GELU and both residuals on the proven path.
        prefix, suffix = path
        chain.append([create(prefix, *stem), create(suffix, threads, spin)])
        continue
      if stage == 'armheads':
        threads, inter, spin = head_threads, head_inter, head_spin
        if cached:
          require(bound and isinstance(path, tuple) and len(path) == 2, 'Missing policy bindings')
          graph, constants = path
          if getattr(gpu, 'policy', None) is not None:
            policy_run = policy_runner(gpu.policy, constants, create)
            chain.append([])
            continue
          session, names, outputs = create(graph, threads, spin, inter=inter)
          live = [name for name in names if name not in constants]
          require(len(live) == 5 and names == live + list(constants) and len(constants) == 43, 'Changed policy inputs')
          runner = BoundCPU(session)
          for name, weight in constants.items():
            runner.io.bind_cpu_input(name, weight)
          bindings[session] = runner
          chain.append([(session, live, outputs)])
          continue
      if stage == 'armmid' and split:
        chain.append([create(part, n, middle_spin, outputs=2 if i % 2 == 0 else 1)
                      for i, (part, n) in enumerate(zip(path, (6, 2, 6, 2), strict=True))])
        continue
      if stage == 'armlate' and bundle is not None:
        require(threads == 6 and not spin and not late and not block_base and len(bundle.parts) == (1 if JETLINK_FUSED else 3), 'Unexpected bundle schedule')
        reference = create(bundle.reference, threads, False, outputs=9)[0]
        chain.append([create(part, threads, False) for part in bundle.parts])
        continue
      if stage == 'armlate' and project is not None:
        require(len(project.parts) == 9 and threads == 6 and not spin and not late, 'Unexpected GPU chain')
        reference = create(project.reference, threads, False, outputs=9)[0]
        chain.append([create(part, threads, False, outputs=2 if i < 8 else 1) for i, part in enumerate(project.parts)])
        continue
      if stage == 'armlate' and late:
        chain.append([create(part, n, active) for part, (n, active) in zip(path, late, strict=True)])
        continue
    chain.append([create(path, threads, spin, inter=inter, unpack=folded and stage == 'armheads', block_base=block_base)])
  durations = [[] for _ in chain]
  finite = ChainFinite() if schedule is not None else None
  front_cpu = []
  def run(feeds):
    nonlocal reference
    values = feeds.copy()
    for index, (stage, row) in enumerate(zip(chain, durations, strict=True)):
      start = time.perf_counter_ns()
      if index == 0 and schedule is not None:
        before = resource.getrusage(resource.RUSAGE_SELF)
      if index == 0 and gpu is not None:
        values['InsertedPrecisionFreeCast_vision/gelu_2' if middle_run else stage[0][1][0]] = gpu.run(feeds)
      if index == 1 and middle_run:
        values['InsertedPrecisionFreeCast_vision/add_3'] = middle_run(values['InsertedPrecisionFreeCast_vision/gelu_2'])
      if index == 0 and lookup is not None:
        values['InsertedPrecisionFreeCast_vision/div'] = lookup(feeds)
      controls = None
      if index == 3 and policy_run is not None:
        values['outputs'] = policy_run(values)
        require(finite.check(values['outputs']), 'Invalid policy output')
      if index == 2 and JETLINK_FUSED and bundle is not None:
        key = 'InsertedPrecisionFreeCast_vision/add_3'
        if reference is not None:
          controls = reference.run(None, {key: values[key]})
        values[stage[0][1][0]] = bundle.run(0, values[key], controls)
      elif index == 2 and reference is not None:
        controls = reference.run(None, {k: values[k] for k in stage[0][1]})
      for block, (session, names, outputs) in enumerate(stage):
        inputs = {k: values[k] for k in names}
        if schedule is not None and schedule[8]:
          if session not in bindings:
            bindings[session] = BoundCPU(session)
          results = bindings[session].run(inputs)
        else:
          results = session.run(outputs, inputs)
        for out, value in zip(outputs, results, strict=True):
          require(finite.check(value) if finite else np.isfinite(value).all(), 'Invalid ARM intermediate')
          values[out] = value
        if index == 2 and bundle is not None and not JETLINK_FUSED and block < 2:
          values[stage[block+1][1][0]] = bundle.run(block, results[0], controls)
        if index == 2 and project is not None and block < 8:
          # Next CPU part consumes this projection and the unchanged FP32 residual.
          key = stage[block+1][1][0]
          values[key] = project.run(block, results[0], None if controls is None else controls[block+1])
      if controls is not None:
        require(results[0].tobytes() == controls[0].tobytes(), 'Late vision boundary drift')
        if len(row) == 23:
          reference = None
      row.append((time.perf_counter_ns()-start)*1e-6)
      if index == 0 and schedule is not None:
        after = resource.getrusage(resource.RUSAGE_SELF)
        cpu = (after.ru_utime-before.ru_utime) + (after.ru_stime-before.ru_stime)
        front_cpu.append([round(1000*cpu, 3), after.ru_nivcsw-before.ru_nivcsw, after.ru_majflt-before.ru_majflt])
    return {'outputs': values['outputs']}
  return SimpleNamespace(run=run, durations=durations, front_cpu=front_cpu)


def qualify_chain(spec, paths, original, samples, frames, progress, *, folded=False, schedule=None, targets=None, gpu=None):
  """First 24 photo inputs include the previously missed 16th request. Never supply reference state to the candidate."""
  import numpy as np
  from openpilot.tools.jetson.model_accuracy import input_digest
  require(len(frames) >= 24, 'Missing recurrent controls')
  progress['phase'] = 'arm_chain_screen'
  if schedule is None:
    baseline = native_session(original, NATIVE_PROFILES[0])
    candidate = arm_chain(paths, folded=True) if folded else arm_chain(paths)
  else:
    require(not folded and len(targets) == len(frames), 'Missing original photo outputs')
    baseline = None
    candidate = arm_chain(paths, schedule=schedule, gpu=gpu) if gpu is not None else arm_chain(paths, schedule=schedule)
  evidence = dict(fixed_exact=0, photo_exact=0, selected='native2')
  for batch in samples.values():
    for feeds, expected, digest, _ in batch:
      actual = snapshot(candidate.run(feeds))
      require(input_digest(feeds) == digest, 'Changed chain inputs')
      if actual.tobytes() != expected.tobytes():
        return baseline, evidence
      evidence['fixed_exact'] += 1
  require(evidence['fixed_exact'] == 24, 'Incomplete fixed controls')
  reference = usb_runner(spec, baseline, None, 'native2') if baseline is not None else None
  trial = usb_runner(spec, candidate, None, 'native2')
  left, right = np.zeros((2, 512), np.float32)
  for i, raw in enumerate(frames[:24]):
    image = np.frombuffer(raw, np.uint8).reshape(spec.warped_shape)
    expected = reference(image, usb_controls(i, left)) if reference is not None else targets[i]
    started = time.perf_counter_ns()
    actual = trial(image, usb_controls(i, right))
    if schedule is not None:
      evidence.setdefault('busy_ms', []).append((time.perf_counter_ns()-started)*1e-6)
    if actual.tobytes() != expected.tobytes():
      return baseline, evidence
    if reference is not None:
      left = expected[spec.output_slices['hidden_state']]
    right = actual[spec.output_slices['hidden_state']]
    evidence['photo_exact'] += 1
  evidence['selected'] = 'arm_chain'
  return candidate, evidence


def usb_paths(spec, gpu, tails, original, graph, samples, progress):
  from contextlib import ExitStack
  from openpilot.tools.jetson import model_accuracy
  frames, runs, records = [], {}, {}
  for key in USB_PATHS:
    progress['phase'] = 'prepare_' + key
    with ExitStack() as stack:
      native = key in ('native2', 'native4', 'native_checked', 'native_screened')
      compute = 'view' if key in ('view_pair', 'view_spaced') else 'native2' if key == 'native_screened' else key
      path = original if native else tails[compute]
      if key == 'native_screened':
        session, screen = qualify_chain(spec, tails[key], original, samples, frames, progress)
      elif key == 'native_checked':
        chosen, scores = screen_native(path, samples, progress)
        session = native_session(path, NATIVE_PROFILES[chosen])
      elif key == 'view' or USB_BALANCED:
        session, = cpu_references(stack, path, None, progress)
      else:
        session = usb_four_threads(path)
      if native:
        fixed = {}
        for batch in samples.values():
          for feeds, baseline, digest, wide in batch:
            actual = snapshot(session.run(feeds))
            require(model_accuracy.input_digest(feeds) == digest, 'Changed native input')
            if key in ('native_checked', 'native_screened'):
              require(actual.tobytes() == baseline.tobytes(), 'Selected session changed on reload')
            layer_row(fixed, 'original', actual, baseline)
            layer_row(fixed, 'wide', actual, wide)
      else:
        fixed = cadence_static(samples, gpu, session, compute)
      progress['phase'] = 'wire_' + key
      if key == 'native_screened' and screen['selected'] == 'arm_chain':
        for row in session.durations:
          row.clear()
      run = usb_runner(spec, session, gpu, compute)
      with usb_decode() as restore, usb_listener(key) as (link, secret):
        outputs, service = usb_serve(link, secret, spec, run, frames, restore)
      runs[key] = outputs
      records[key] = dict(static_original=fixed['original'], static_wide=fixed['wide'], service_ms=service)
      if key == 'native_checked':
        records[key].update(profile_index=chosen, profile_scores=scores)
      if key == 'native_screened':
        records[key]['screen'] = screen
        if screen['selected'] == 'arm_chain':
          screen['stages_ms'] = [timing_summary(row[1:], count=usb_count(True)) for row in session.durations]
      if USB_PAIRED and key in DUAL_PATHS:
        records[key]['request_pair'] = link.summary()
      if key == ('view_spaced' if USB_SPACED else 'view_pair'):
        control = runs['view_pair' if USB_SPACED else 'view']
        require(all(a.tobytes() == b.tobytes() for a, b in zip(outputs, control, strict=True)), 'Paired inference drift')
        records[key]['same_outputs'] = True
      del run, session
  for name, path in (('original', original), ('wide', graph)):
    with ExitStack() as stack:
      ref, = cpu_references(stack, path, None, progress)
      progress['phase'] = 'photo_reference_' + name
      control = usb_four_threads(original, spin=True) if 'native2' in records and name == 'original' else None
      usb_compare(spec, frames, ref, runs, records, name, control)
      del control
  return records


def usb_encode(raw, prior):
  import zlib
  import zstandard as zstd
  require(len(raw) == RAW_SIZE and len(prior) in (0, IMAGE_SIZE), 'Invalid sender input')
  body = raw
  if prior:
    history = zstd.ZstdCompressionDict(prior, dict_type=zstd.DICT_TYPE_RAWCONTENT)
    compressed = zstd.ZstdCompressor(level=2, dict_data=history, write_checksum=True).compress(raw)
    if len(compressed) <= RAW_SIZE - 1024:
      body = compressed
  return bytes([int(body is not raw)]) + zlib.crc32(raw).to_bytes(4, 'little') + body


# Limit a dual-stream outage to five periods. Keep the actual 50 ms pass criterion separate.
OUTAGE_MS = 250
# The last select can wake late. Leave time for up to three 0.8 ms partial
# reads and scheduling. This never extends the frame or retimes recovery probes.
HOME_ABORT_RESERVE_NS = 4_000_000
RESCUE_WAIT_MS = 2


def panel_ack_deadline(link, until):
  # The last hardware P95 exchange was 30.28 ms. Schedule by slot +18 ms
  # even after a late encoder, leaving a nominal 32 ms for the recovery path.
  return min(link.request_started[1]+PANEL_ACK_MS*.001, until-(OUTAGE_MS-PANEL_ACK_CAP_MS)*.001)


def reserve_request(link, secret, kind, seq, payload, until):
  """Comma only. Try once before Linux RTO, only while both primary sockets still have unacked data."""
  if seq == 1:
    return
  final = seq == link.count+2
  if not final:
    if link.last_aux_sent == seq:
      return
    def outstanding():
      return [row['unacked'] if row else None for row in tcp_outage(link)]
    probe = link.last_probe = dict(frame=seq-1, after_pair=outstanding(), rescued=False)
    if not all(probe['after_pair']):
      return
    if getattr(link, 'three_way', False) and link.intake and not link.gap_ms:
      # A short shared outage can swallow both primary copies and a 7 ms rescue.
      # Keep the auxiliary request separate and cancel it on an authenticated intake.
      require(link.request_started[0] == seq, 'Stale ACK budget')
      def recheck_pair():
        if 'after_wait' in probe or link.last_intake >= seq or link.last_aux_sent >= seq or link.reserve_done:
          return
        probe['after_wait'] = outstanding()
        if all(probe['after_wait']):
          probe['aux_start_ms'] = round((time.monotonic()-link.request_started[1])*1000, 6)
          link.send_aux(secret, kind, seq, payload, until-HOME_ABORT_RESERVE_NS*1e-9 if HOME_HUD else until)
      return panel_ack_deadline(link, until), recheck_pair
    now = time.monotonic()
    require(until > now, 'Expired before ACK check')
    left = min(RESCUE_WAIT_MS*.001, until-now)
    # Charge the first write, actual spacing and the second write to one ACK budget.
    # Even if preempted past it, poll current replies and recheck both ACKs before sending.
    if link.request_started is not None:
      started_seq, start = link.request_started
      require(started_seq == seq, 'Stale ACK budget')
      left = min(left, max(0., start+(link.gap_ms+RESCUE_WAIT_MS)*.001-now))
    # A readable duplicate of an older reply cannot confirm delivery of this request.
    current = [lane.sock for lane, expected in zip(link.links, link.next_rx, strict=True) if expected == seq]
    if select.select(current, [], [], left)[0]:
      return
    probe['after_wait'] = outstanding()
    if not all(probe['after_wait']):
      return
    link.send_aux(secret, kind, seq, payload, until)
    return
  timeout = min(.02, until-time.monotonic())
  require(timeout > 0, 'Expired before reserve write')
  usb_send(link.reserve, secret+b'reserve', kind, link.rescue_count+1, b'end', timeout=timeout)


def stall_observations(link, seq, scheduled, until):
  # Sample only *after* a missed steady deadline, before and after the observed 210 ms RTO.
  def capture():
    from openpilot.tools.nexo_usb import probe
    drops = probe.read(probe.NET / 'usb0/statistics/tx_dropped')
    sample = dict(frame=seq-1, elapsed_ms=round((time.perf_counter_ns()-scheduled)*1e-6, 3),
                  tx_dropped_total=int(drops) if drops and drops.isdecimal() else None, lanes=tcp_outage(link))
    if getattr(link, 'three_way', False):
      sample.update(reserve_evidence(link, seq-1))
    link.last_probe.setdefault('stalls', []).append(sample)
  times = (50, 120, 230) if getattr(link, 'pace_copy', None) else (120, 230)
  return [(until-(OUTAGE_MS-ms)*.001, capture) for ms in times]


def home_write_cost(start, wall, cpu, queued):
  # schedstat counts runnable wait only. Never equate wall minus CPU with network delay.
  sent, cpu_start, queue_send = start
  delta = queued-queue_send if queued and queue_send is not None and queued >= queue_send else None
  return dict(wall_ns=wall-sent, cpu_ns=cpu-cpu_start, runqueue_ns=delta)


def home_request_probe(link, seq, timer, silence, evidence):
  """Charge a Comma recovery attempt separately from Jetson service and the initial pair."""
  due, check = timer

  def fire():
    # A verified intake cancels request delivery probes only. It is not a prediction.
    # The later silence probe still needs to prompt a missing response on the reserve lane.
    if link.last_aux_sent >= seq or link.reserve_done or (not silence and link.last_intake >= seq):
      return
    fd = getattr(link, 'queue_fd', None)
    start = time.monotonic()
    cpu = time.thread_time_ns()
    queued = home_runqueue_ns(fd) if fd is not None else None
    completed = False
    try:
      check()
      completed = True
    finally:
      if not completed or link.last_aux_sent == seq:
        end = time.monotonic()
        end_cpu = time.thread_time_ns()
        end_queue = home_runqueue_ns(fd) if fd is not None else None
        cost = home_write_cost((0, cpu, queued), round((end-start)*1e9), end_cpu, end_queue)
        cost.update(silence=silence, completed=completed, late_start_ns=max(0, round((start-due)*1e9)),
                    since_request_ns=round((start-link.request_started[1])*1e9))
        link.last_probe['aux_attempt'] = cost
        if evidence is not None:
          evidence['aux_attempt'] = cost

  return due, fire


def bounded_exchange(link, secret, seq, payload, scheduled, *, evidence=None, send_start=None):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  limit = scheduled + OUTAGE_MS*1000000
  until = time.monotonic() + (limit-time.perf_counter_ns())*1e-9
  phase = 'send'
  try:
    options = {}
    wait_until = until-HOME_ABORT_RESERVE_NS*1e-9 if HOME_HUD else until
    link.paired_send(secret, Msg.INFER_REQ, seq, payload, until=until)
    if getattr(link, 'reserve', None) is not None:
      phase = 'reserve'
      ack_check = reserve_request(link, secret, Msg.INFER_REQ, seq, payload, until)
      if 2 <= seq <= link.count+1:
        stalls = stall_observations(link, seq, scheduled, until)
        timers = options['observations'] = []
        if link.duplex and link.last_aux_sent < seq:
          first = link.request_timer(secret, Msg.INFER_REQ, seq, payload, wait_until, until-OUTAGE_MS*.001)
          timers.insert(0, first)
          # If a lane was acknowledged or TCP_INFO was unavailable, recheck once before silence recovery.
          if link.recovery and link.last_probe.get('after_wait', link.last_probe['after_pair']) != [0, 0]:
            check_at = link.request_started[1] + link.RECHECK_MS*.001
            if check_at < first[0]:
              timers.insert(0, (check_at, lambda: link.recover_outstanding(
                secret, Msg.INFER_REQ, seq, payload, wait_until, recheck=True)))
              early = link.request_started[1] + link.QUEUE_CHECK_MS*.001
              if link.last_probe['after_pair'] == [None, None] and early < check_at:
                timers.insert(0, (early, lambda: link.early_queue(secret, Msg.INFER_REQ, seq, payload, wait_until)))
          if getattr(link, 'intake', False):
            def check_intake():
              if link.last_intake < seq and link.last_aux_sent < seq:
                if link.three_way:
                  link.last_probe['aux_start_ms'] = round((time.monotonic()-link.request_started[1])*1000, 6)
                link.silence_copy(secret, Msg.INFER_REQ, seq, payload, wait_until)
                link.intake_retries += 1
            due = until-(OUTAGE_MS-INTAKE_MS)*.001
            if link.three_way:
              due = panel_ack_deadline(link, until)
            if ack_check is not None:
              timers.append(ack_check)
            timers.append((due, check_intake))
            if HOME_HUD and link.three_way:
              options['poll_at'] = tuple(when for when, _ in timers)
              timers[:] = [home_request_probe(link, seq, timer, timer is first, evidence) for timer in timers]
        timers.extend(stalls)
        timers.sort(key=lambda item: item[0])
    if send_start is not None:
      fd = getattr(link, 'queue_fd', None)
      queued = home_runqueue_ns(fd) if fd is not None else None
      cpu = time.thread_time_ns()
    written = time.perf_counter_ns()
    if send_start is not None:
      evidence['write_cost'] = home_write_cost(send_start, written, cpu, queued)
    phase = 'reply'
    reply = link.paired_receive(secret, Msg.INFER_RESP, seq, 4 if payload == b'end' else 5164, until=wait_until, **options)
    arrived = time.perf_counter_ns()
    if HOME_HUD and evidence is not None:
      evidence['reply_ns'] = arrived-written
    if arrived > limit:
      if evidence is not None:
        # The authenticated full and XOR replies share a 12-byte timing header.
        # Do not decode predictions, advance recurrent state or retain any tensor.
        late = dict(after_write_ns=arrived-written, overrun_ns=arrived-limit, accepted=False)
        if len(reply) == 5164 or (17 < len(reply) < 5164 and reply[12:13] == b'X'):
          service_ns = int.from_bytes(reply[:8], 'little')
          if 0 < service_ns < 2_000_000_000:
            late['reported_service_ns'] = service_ns
        evidence['late_reply'] = late
      raise ValueError('Late reply')
    if HOME_HUD and evidence is not None and getattr(link, 'queue_fd', None) is not None:
      # The older send_to_reply counter runs through output verification. Sample the
      # arrival boundary too, to isolate preemption during reconstruction and comparison.
      evidence['arrived_queue_ns'] = home_runqueue_ns(link.queue_fd)
    if hasattr(link, 'reserve_arrivals') and link.reply_frames.get(seq-1) and link.request_started[0] == seq:
      link.reserve_arrivals[seq-1] = round((time.monotonic()-link.request_started[1])*1000, 6)
    return written, reply
  except (ValueError, OSError) as exc:
    stopped = time.perf_counter_ns()
    elapsed = (stopped-scheduled)*1e-6
    if HOME_HUD and evidence is not None:
      # Stop timing before TCP_INFO, formatting the error or unwinding the stack.
      evidence.update(failed_phase=phase, stopped_ns=stopped, stopped_cpu_ns=time.thread_time_ns(),
                      frame_to_abort_ns=stopped-scheduled, outage_overrun_ns=max(0, stopped-limit))
      if phase == 'reply':
        evidence['through_write_ns'] = written-scheduled
      fd = getattr(link, 'queue_fd', None)
      if fd is not None:
        evidence['stopped_queue_ns'] = home_runqueue_ns(fd)
      if send_start is not None and phase != 'reply':
        evidence['write_cost'] = home_write_cost(send_start, stopped, evidence['stopped_cpu_ns'], evidence.get('stopped_queue_ns'))
    # Local counters only. A missing response provides no Jetson-side service timing.
    delta = None
    if getattr(link, 'lane_last', None) is not None:
      try:
        delta = [tcp_retrans(sock)-old for sock, old in zip(link.links, link.lane_last, strict=True)]
      except (OSError, ValueError):
        pass
    raise ValueError(f'USB frame {seq-1} {phase} aborted at {elapsed:.2f} ms, limit {OUTAGE_MS} ms, comma_retrans={delta}, {exc}') from exc


def tcp_outage(link):
  """Best effort, local Linux TCP_INFO only. Counters may cover a previous outstanding duplicate."""
  import socket
  import struct
  lanes = []
  for lane in link.links:
    try:
      raw = lane.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
      rto, _, _, _, unacked, _, lost, retrans = struct.unpack_from('=8I', raw, 8)
      lanes.append(dict(rto_us=rto, unacked=unacked, lost=lost, retrans_out=retrans, buffered=lane.rx.available))
    except (AttributeError, OSError, struct.error):
      lanes.append(None)
  return lanes


def home_tcp_close(link):
  # Snapshot only on failure. SO_ERROR would consume the pending socket error.
  import socket
  rows = []
  for lane in (*link.links, getattr(link, 'reserve', None)):
    try:
      state = lane.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)[0]
    except (AttributeError, OSError, IndexError):
      state = None
    rows.append(dict(eof=getattr(lane, 'peer_eof', False), tcp_state=state))
  return rows


def reserve_evidence(link, frame):
  from types import SimpleNamespace
  return dict(reserve_tcp_info=tcp_outage(SimpleNamespace(links=[link.reserve]))[0],
              intake_seen=link.last_intake == frame+1, aux_sent=link.last_aux_sent == frame+1)


def send_evidence(link, frame):
  """Keep lane-local write evidence even if the transport closed a partially written socket."""
  def observation(info):
    row = {key: info.get(key) for key in ('bytes_written', 'elapsed_s', 'budget_s', 'failed')}
    row.update({k: info[k] for k in ('cpu_ns', 'auth_ns', 'sendmsg_ns', 'late_stage', 'overrun_ns') if k in info})
    return row

  lanes = []
  for lane in link.links:
    info = getattr(lane, 'last_send', None)
    lanes.append(observation(info) if info and info.get('seq') == frame+1 else None)
  result = dict(frame=frame, lanes=lanes)
  probe = getattr(link, 'last_probe', None)
  if probe and probe['frame'] == frame:
    result['ack_probe'] = probe
  if getattr(link, 'three_way', False) and link.reserve is not None:
    result.update(reserve_evidence(link, frame))
    # Auxiliary numbering is independent. A failed write terminates this session
    # before rescue_count can advance. Never use an older successful reserve write.
    aux = getattr(link.reserve, 'last_send', None)
    if HOME_HUD and aux and aux.get('failed') and aux.get('seq') == link.rescue_count+1:
      result['failed_reserve_write'] = observation(aux)
  return result


def opening_windows(link):
  """Linux TCP_INFO before the timed request. The congestion window is not a throughput guarantee."""
  import socket
  import struct
  result = []
  for lane in (*link.links, link.reserve):
    try:
      info = lane.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
      mss, = struct.unpack_from('=I', info, 16)
      cwnd, = struct.unpack_from('=I', info, 80)
      result.append(dict(mss=mss, cwnd=cwnd) if mss and cwnd else None)
    except (AttributeError, OSError, struct.error):
      result.append(None)
  return result


# dc89d66, detached bench, all 6001 received FP16 outputs matched the original.
PANEL_BASELINE_SHA = 'b7d3b78c0746cc739bc83967fe1bc27bd13a0be5c7e0d12ea790f16f65324058'


class PanelFrames:
  """Two Comma fixture buffers. Jetson independently generates the reference with photo_frame."""
  def __init__(self, planes, *, wire=None):
    import numpy as np
    require(planes.shape == (6, 128, 256) and planes.dtype == np.uint8, 'Invalid fixture shape')
    self.planes = planes
    self.reverse = planes[..., ::-1].copy()
    shape = (2, 2, 6, 128, 256)
    self.pairs = np.empty(shape, np.uint8) if wire is None else wire[:, :2*planes.size].reshape(shape)
    if wire is not None:
      require(np.shares_memory(self.pairs, wire), 'Bulk frame storage copied')

  def __call__(self, index):
    pair = self.pairs[index % 2]
    x, y = index % 256, index % 128
    pair[0, ..., :x] = self.planes[..., 256-x:]
    pair[0, ..., x:] = self.planes[..., :256-x]
    pair[1, :, :128-y] = self.reverse[:, y:]
    pair[1, :, 128-y:] = self.reverse[:, :y]
    return pair


class BulkInputs:
  """Comma only. Bind two packet destinations and wrap the fixed source, never cache an input frame."""
  def __init__(self, planes):
    import numpy as np
    require(planes.shape == (6, 128, 256) and planes.dtype == np.uint8, 'Invalid bulk fixture')
    horizontal = np.concatenate((planes, planes), axis=2)
    reverse = planes[..., ::-1]
    vertical = np.concatenate((reverse, reverse), axis=1)
    horizontal.flags.writeable = vertical.flags.writeable = False
    self.views = tuple((horizontal[..., 256-x:512-x], vertical[:, x%128:x%128+128]) for x in range(256))
    self.controls = np.empty(524, np.float32)
    self.slots = []
    for _ in range(2):
      packet = memoryview(bytearray(RAW_SIZE))
      pixels = packet[:IMAGE_SIZE]
      a, b = np.frombuffer(pixels, np.uint8).reshape(2, 6, 128, 256)
      self.slots.append((a, b, packet[IMAGE_SIZE:], pixels.toreadonly(), packet.toreadonly()))

  def fill(self, i, hidden):
    a, b, state, pixels, packet = self.slots[i % 2]
    left, right = self.views[i % 256]
    # Fill both views and all recurrent bytes after this slot's fresh Offroad check.
    a[:] = left
    b[:] = right
    state[:] = bridge_state(usb_controls(i, hidden, out=self.controls))
    return pixels, packet


class HomeReplay:
  """Generate a bounded fixture instead of ever allocating the 96 MiB photo history."""
  def __init__(self, planes, count):
    self.count = count
    seed = planes.copy()
    self.photo = PanelFrames(seed)
    self.retained = seed.nbytes + self.photo.reverse.nbytes + self.photo.pairs.nbytes

  def __len__(self):
    return self.count

  def __getitem__(self, index):
    if isinstance(index, slice):
      # Qualification keeps its batch. Individual frames are consumed before the next read.
      return [bytes(self[i]) for i in range(*index.indices(self.count))]
    if not 0 <= index < self.count:
      raise IndexError(index)
    return memoryview(self.photo(index)).cast('B').toreadonly()


def agnos_profile(root=Path('/')):
  """Identify the boot sequence by exact files, independently of the OS version string."""
  setup = {'18.4': 'b462441a757330bc3c560a6e3b3cdc3eaf80fe0d8f987e7f5f61ead67f63e6a9',
           '20.8': '4a3a5eb41a270ebc104f9b3aca54dc7cb26ea8d32c1197507244811373ca2515'}
  units = {'18.4': '5ae7cc3640554e0a6715a35b1f8b22912c918f4aa2d18a4856b91bdb39abece3',
           '20.8': '99d6c5c2bfba692a3bb00710738db2b5bd28eaeffe67cb8b0d5878ef3bfd6abe'}
  watcher = {'shared': '418d17916a3f793e1b96d1ab41cc48fca6e1b0619950cd037a7c5b844e194bcb'}
  def read(name):
    path = root / name
    try:
      if path.is_file() and not path.is_symlink():
        with path.open('rb') as f:
          return f.read(16385)
    except OSError:
      pass
    return None
  def identify(name, table):
    data = read(name)
    if data is None:
      return 'unavailable'
    digest = hashlib.sha256(data).hexdigest()
    return next((k for k, v in table.items() if v == digest), 'different')
  directory = 'usr/lib/systemd/system/'
  version = (read('VERSION') or b'').strip()
  result = dict(version=version.decode() if version in (b'18.4', b'20.8') else 'unknown',
                setup=identify('usr/comma/set_adb.sh', setup),
                watcher=identify(directory+'adb-param-watcher.service', watcher),
                adbd=identify(directory+'adbd.service', units), bind_sequence='unknown')
  profile = result['setup']
  if profile in setup and result['adbd'] == profile and result['watcher'] == 'shared':
    result['bind_sequence'] = 'set_adb_after_adbd' if profile == '18.4' else 'adbd_restart'
  return result


def bulk_gadget(root=Path('/sys/kernel/config/usb_gadget/g1'), mount=Path('/dev/ffs-nexo-ai'),
                mounts=Path('/proc/self/mountinfo'), udc=Path('/sys/class/udc')):
  """Inspect a provisioned composite. Never open ep0 or change the active gadget."""
  name = (root / 'UDC').read_text().strip()
  require(name == 'a600000.dwc3' and (udc / name / 'state').read_text().strip() == 'configured'
          and (udc / name / 'current_speed').read_text().strip() in ('super-speed', 'super-speed-plus'),
          'No active SuperSpeed g1')
  configs = list((root / 'configs').iterdir())
  require(len(configs) == 1, 'Ambiguous g1 configuration')
  links = {p.name: p.resolve(strict=True) for p in configs[0].iterdir() if p.is_symlink()}
  targets = links.values()
  functions = (root / 'functions').resolve(strict=True)
  ncm = [p for p in targets if p.parent == functions and p.name.startswith('ncm.')]
  require(len(ncm) == 1 and (ncm[0] / 'ifname').read_text().strip() == 'usb0', 'Missing or ambiguous co-resident usb0')
  if functions / 'ffs.nexo-ai' not in targets:
    return None
  # Match the prebind owner's two distinct FunctionFS links even after enumeration.
  ffs = [p for p in targets if p.name.startswith('ffs.')]
  require(len(ffs) == 2 and functions / 'ffs.adb' in ffs, 'Missing ADB or ambiguous FunctionFS owner')
  # A bind mount over ep1 or ep2 can redirect data to the owner's ep0 without
  # changing the parent mount, source name or any symlink.
  endpoints = tuple(mount / ep for ep in ('ep0', 'ep1', 'ep2'))
  points = {str(ep) for ep in endpoints}
  records = []
  for line in mounts.read_text().splitlines():
    point = line.split()[4]
    require(point not in points, 'Shadowed FunctionFS endpoint')
    if point == str(mount):
      records.append(line.split(' - ', 1)[1].split()[:2])
  require(not mount.is_symlink() and records == [['functionfs', 'nexo-ai']], 'Untrusted FunctionFS mount')
  require(all(ep.is_file() and not ep.is_symlink() for ep in endpoints), 'Missing dedicated FunctionFS endpoints')
  ids = tuple(int((root / field).read_text(), 16) for field in ('idVendor', 'idProduct'))
  require(all(0 < v <= 65535 for v in ids), 'Invalid gadget identity')
  if ids == (0x04d8, 0x1234):
    # Keep the published bulk_prebind layout even when usb0 and the endpoints survive.
    require(configs[0].name == 'c.1' and not configs[0].is_symlink()
            and links == {n: functions / n for n in ('ncm.0', 'ffs.adb', 'ffs.nexo-ai')}, 'Changed AGNOS layout')
  return ids


def agnos_owner_proof(interface, run=Path('/run/nexo-fe-bulk'), mount=Path('/dev/ffs-nexo-ai'), mounts=Path('/proc/self/mountinfo')):
  """Correlate the resident owner's EP0 mapping with the host challenge, never write to EP0 here."""
  record = run / 'mapped.json'
  for path in (run, record):
    info = path.lstat()
    require(info.st_uid == 0 and not info.st_mode & 0o022 and not path.is_symlink(), 'Untrusted AGNOS holder')
  require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 512, 'Invalid AGNOS mapping record')
  # retain() atomically replaces or withdraws mapped.json without unbinding g1.
  # Keep the same bounded receipt through its read, then recheck it after ep0.
  with open(record, 'rb', opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK | os.O_NOFOLLOW)) as source:
    require(os.path.samestat(info, os.fstat(source.fileno())), 'Changed AGNOS receipt')
    raw = source.read(513)
    require(len(raw) == info.st_size, 'Changed AGNOS receipt size')
  data = json.loads(raw)
  control = (mount / 'ep0').lstat()
  rows = [row for row in mounts.read_text().splitlines() if row.split()[4] == str(mount)]
  require(len(rows) == 1 and not mount.is_symlink() and rows[0].split(' - ', 1)[1].split()[:2] == ['functionfs', 'nexo-ai'],
          'Ambiguous AGNOS FunctionFS mount')
  require(isinstance(data, dict) and data.get('profile') == '18.4' and data.get('mapped') is True
          and type(data.get('interface')) is int and data['interface'] == interface == 3
          and type(data.get('mapped_since_ns')) is int and 0 < data['mapped_since_ns'] <= time.monotonic_ns()
          and type(data.get('pid')) is int and data['pid'] > 1 and Path(f"/proc/{data['pid']}").is_dir()
          and type(data.get('mount_id')) is int and data['mount_id'] == int(rows[0].split()[0])
          and stat.S_ISREG(control.st_mode) and data.get('ep0') == [control.st_dev, control.st_ino]
          and all(type(n) is int for n in data['ep0']), 'Stale or mismatched AGNOS mapping')
  require(os.path.samestat(control, (mount / 'ep0').lstat()), 'Changed AGNOS control endpoint')
  current = record.lstat()
  require(os.path.samestat(info, current) and info.st_ctime_ns == current.st_ctime_ns, 'Changed AGNOS receipt')
  return data


def bulk_target(net, ids, *, claimed=False):
  """Check the dedicated AI mapping on the same physical device as cdc_ncm."""
  from os.path import samestat
  ncm = net.resolve(strict=True)
  device = ncm.parent
  def number(path):
    return int(path.read_text().strip(), 16)
  ncm_driver = (ncm / 'driver').resolve(strict=True)
  require(ncm_driver.name == 'cdc_ncm' and float((device / 'speed').read_text()) >= 5000
          and tuple(number(device / field) for field in ('idVendor', 'idProduct')) == ids, 'Unexpected NCM parent')
  choices = [p for p in device.glob(device.name + ':*') if (p / 'interface').is_file()
             and (p / 'interface').read_text().strip() == 'NEXO FE AI bench']
  require(len(choices) == 1, 'Missing or ambiguous dedicated AI interface')
  target, = choices
  identity = target.lstat()
  driver = target / 'driver'
  def bound(link, owner):
    return link.is_symlink() and link.is_dir() and link.resolve(strict=True) == owner
  def ai_binding():
    # Linux registers usbfs and cdc_ncm under the same USB bus drivers directory.
    return bound(driver, ncm_driver.with_name('usbfs')) if claimed else not driver.is_symlink() and not driver.exists()
  require(target != ncm and target.parent == device and not target.is_symlink() and ai_binding()
          and all(number(target / field) == 255 for field in ('bInterfaceClass', 'bInterfaceSubClass', 'bInterfaceProtocol'))
          and number(target / 'bAlternateSetting') == 0, 'Reserved or active interface')
  def endpoint_ids(path):
    entries = {}
    for ep in path.glob('ep_*'):
      info = ep.lstat()
      entries[ep] = (info.st_dev, info.st_ino)
    return entries
  endpoints = endpoint_ids(target)
  scanned = {target: endpoints}
  require(number(target / 'bNumEndpoints') == len(endpoints) == 2
          and all(number(p / 'bmAttributes') == 2 and number(p / 'wMaxPacketSize') == 1024 for p in endpoints),
          'Invalid AI SS bulk endpoints')
  addresses = [number(p / 'bEndpointAddress') for p in endpoints]
  require(all(not p.is_symlink() and p.name == f'ep_{addr:02x}' for p, addr in zip(endpoints, addresses, strict=True)),
          'Changed bulk endpoint path')
  out_addr, in_addr = sorted(addresses)
  require(1 <= out_addr <= 15 and 129 <= in_addr <= 143, 'Invalid bulk directions')
  # libusb claims a number, not a sysfs path. The two must still identify the same interface.
  config = int((device / 'bConfigurationValue').read_text())
  interface = number(target / 'bInterfaceNumber')
  require(target.name == f'{device.name}:{config}.{interface}'
          and (ids != (0x04d8, 0x1234) or (config, interface) == (1, 3)), 'Changed AI interface mapping')
  companions = ()
  data_driver = None
  if ids == (0x04d8, 0x1234):
    # The detached AGNOS owner publishes precisely NCM control/data, ADB and AI.
    # Check the decimal sysfs counts even if all four interface paths still exist.
    require(int((device / 'bNumConfigurations').read_text()) == 1 and int((device / 'bNumInterfaces').read_text()) == 4,
            'Changed AGNOS USB layout')
    peers = set(device.glob(device.name + ':*')) - {target}
    require(len(peers) == 3 and ncm in peers, 'Missing AGNOS companion interfaces')
    slots, occupied = {}, set(addresses)
    for peer in peers:
      slot = number(peer / 'bInterfaceNumber')
      require(not peer.is_symlink() and 0 <= slot < 3 and peer.name == f'{device.name}:1.{slot}', 'Changed AGNOS companion slot')
      cls = number(peer / 'bInterfaceClass')
      if peer == ncm or cls == 10:
        # AGNOS f_ncm exposes the two NTB endpoints only on data alt 1. A
        # directory listing can still reflect the previous alternate setting.
        fields = ('bInterfaceSubClass', 'bInterfaceProtocol', 'bAlternateSetting', 'bNumEndpoints')
        descriptor = (cls, *(number(peer / name) for name in fields))
        expected = (2, 13, 0, 0, 1) if peer == ncm else (10, 0, 1, 1, 2)
        require(descriptor == expected, 'Changed NCM control or active data interface')
      if cls == 10:
        # Active endpoints can outlive a data interface unbind. cdc_ncm owns both interfaces.
        data_driver = peer / 'driver'
        require(bound(data_driver, ncm_driver), 'Changed NCM data driver')
      elif cls == 255:
        require(number(peer / 'bInterfaceSubClass') == 0x42 and number(peer / 'bInterfaceProtocol') == 1
                and number(peer / 'bAlternateSetting') == 0 and number(peer / 'bNumEndpoints') == 2, 'Changed ADB interface')
      # IN and OUT may share a number, but never the full endpoint address.
      active = []
      scanned[peer] = endpoint_ids(peer)
      for ep in scanned[peer]:
        addr = number(ep / 'bEndpointAddress')
        require(not ep.is_symlink() and ep.name == f'ep_{addr:02x}' and addr not in occupied, 'Ambiguous AGNOS endpoint')
        # Match the complete AGNOS descriptor, including the upper bits.
        # The NCM notification endpoint uses the periodic interrupt type.
        transfer = number(ep / 'bmAttributes')
        if peer == ncm:
          require(transfer == 3 and 129 <= addr <= 143 and number(ep / 'wMaxPacketSize') == 16,
                  'Invalid NCM notification endpoint')
        else:
          require(transfer == 2 and number(ep / 'wMaxPacketSize') == 1024, 'Invalid NCM or ADB SS bulk endpoint')
        occupied.add(addr)
        active.append(addr)
      if peer == ncm:
        require(len(active) == 1, 'Missing or ambiguous NCM notification endpoint')
      else:
        active.sort()
        require(len(active) == 2 and 1 <= active[0] <= 15 and 129 <= active[1] <= 143, 'Missing active NCM or ADB endpoints')
      slots[cls] = (slot, *active)
    require(slots.keys() == {2, 10, 255}, 'Missing NCM data or ADB interface')
    # f_ncm assigns consecutive control/data IDs for a single association.
    require(slots[10][0] == slots[2][0] + 1, 'Changed NCM interface pair')
    # A second valid enumeration can keep the same AI addresses while
    # exchanging NCM and ADB endpoints. Preserve ownership in class order.
    companions = slots[2], slots[10], slots[255]
  bus, address = int((device / 'busnum').read_text()), int((device / 'devnum').read_text())
  # An unbind during the descriptor walk can be hidden by releaseInterface().
  # A missing driver is only evidence of an unclaimed interface if the
  # same interface is still present at the end of the scan.
  require(target.is_dir() and samestat(identity, target.lstat())
          and net.resolve(strict=True) == ncm and bound(ncm / 'driver', ncm_driver)
          and (data_driver is None or bound(data_driver, ncm_driver)) and ai_binding(), 'USB binding changed during scan')
  if data_driver is not None:
    # cdc_ncm can stay bound while the data interface switches to its idle alternate.
    require(number(data_driver.parent / 'bAlternateSetting') == 1 and number(data_driver.parent / 'bNumEndpoints') == 2,
            'NCM data interface changed during scan')
  # A reset can recreate the same endpoint addresses without changing
  # the interface path. Never combine descriptors from different scans.
  require(all(endpoint_ids(path) == entries for path, entries in scanned.items()), 'USB endpoints changed during scan')
  return (bus, address, config, interface, in_addr, out_addr, *companions)


def send_ai_fd():
  """Short-lived isolated system Python. No model, venv, persistent files or USB configuration writes."""
  import fcntl
  import os
  import re
  import socket
  import stat
  import struct
  import sys
  require(os.geteuid() == 0 and sys.flags.isolated and sys.flags.no_site and len(sys.argv) == 8,
          'Invalid AI descriptor helper')
  iface = sys.argv[1]
  require(re.fullmatch(r'[a-zA-Z0-9_-]{1,15}', iface), 'Invalid NCM name')
  net = Path('/sys/class/net') / iface / 'device'
  target = tuple(map(int, sys.argv[2:]))
  bus, address, config, interface, _, _ = target
  ids = (0x04d8, 0x1234)
  require(1 <= bus <= 255 and 1 <= address <= 127 and (config, interface) == (1, 3), 'Invalid AGNOS AI target')
  mapping = bulk_target(net, ids)
  require(mapping[:6] == target, 'Invalid AGNOS AI target')
  with socket.socket(fileno=1) as channel:
    require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET, 'Invalid descriptor channel')
    fd = os.open(f'/dev/bus/usb/{bus:03d}/{address:03d}', os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
      node = os.fstat(fd)
      require(stat.S_ISCHR(node.st_mode) and node.st_rdev == os.makedev(189, (bus-1)*128 + address-1),
              'Unexpected usbfs node')
      # Linux arm64 USBDEVFS_DROP_PRIVILEGES = _IOW("U", 30, __u32). Only AI can be claimed.
      fcntl.ioctl(fd, 0x4004551e, struct.pack('=I', 1 << interface))
      require(bulk_target(net, ids) == mapping, 'USB changed before handoff')
      try:
        if socket.send_fds(channel, [b'AI3'], [fd]) != 3:
          raise SystemExit(73)
      except OSError:
        raise SystemExit(73) from None
    finally:
      os.close(fd)


@contextmanager
def ai_usb_fd(iface, target):
  import socket
  import subprocess
  require(JETSON_AI_FD and HOME_HUD and HOME_BULK == (0x04d8, 0x1234) and target[2:4] == (1, 3),
          'Restricted USB access requires AGNOS AI interface 3')
  # No named socket, file permissions, shell or inherited SSH descriptors. Never retry unrestricted.
  rx, tx = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  with rx:
    with tx:
      try:
        result = subprocess.run(['/usr/bin/sudo', '-n', '/usr/bin/python3', '-I', '-S', '-B', '-c', AI_FD_SOURCE,
                                 iface, *map(str, target)], stdin=subprocess.DEVNULL, stdout=tx, stderr=subprocess.DEVNULL,
                                timeout=3, env={'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'})
      except subprocess.TimeoutExpired:
        raise RuntimeError('AI descriptor helper timeout') from None
      if result.returncode:
        stage = {71: 'USB identity or descriptor channel', 72: 'usbfs open or privilege mask', 73: 'descriptor handoff'}
        reason = stage.get(result.returncode, 'sudo policy or isolated Python')
        raise RuntimeError(f'Restricted usbfs helper failed: {reason} (exit {result.returncode})')
    rx.settimeout(.2)
    msg, fds, flags, _ = socket.recv_fds(rx, 4, 2)
    try:
      require(msg == b'AI3' and len(fds) == 1 and not flags, 'Invalid AI descriptor receipt')
      os.set_inheritable(fds[0], False)
      yield fds[0]
    finally:
      for fd in fds:
        os.close(fd)


@contextmanager
def bulk_host(ids, *, expected=None):
  import usb1
  from socket import if_nametoindex
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  from openpilot.tools.jetson.transport.usbbulk import UsbBulkTransport

  class TimedBulk(UsbBulkTransport):
    frame_until = None
    io_floor_ns = 0

    def _check_io(self):
      # libusb rounds the timeout up to at least 1 ms and can return
      # partial progress on timeout. Check completion before accepting it.
      if self.frame_until is not None:
        now = time.perf_counter_ns()
        require(self.io_floor_ns <= now < self.frame_until, 'Bulk deadline exceeded')
        self.io_floor_ns = now

    def _ms(self, timeout):
      # Jetlink starts each relative timeout after dispatch. Recheck the
      # original deadline at every libusb call, including fragmented I/O.
      if self.frame_until is not None:
        self._check_io()
        left = (self.frame_until - self.io_floor_ns) * 1e-9
        timeout = left if timeout is None else min(left, timeout)
      return super()._ms(timeout)

    def _read_into(self, dest, timeout):
      n = super()._read_into(dest, timeout)
      self._check_io()
      return n

    def _write(self, bufs):
      n = super()._write(bufs)
      self._check_io()
      return n

  iface = usb_interface()
  index = if_nametoindex(iface)
  net = Path('/sys/class/net') / iface / 'device'

  def check_ncm(stage):
    require(usb_interface() == iface and if_nametoindex(iface) == index, 'NCM changed ' + stage)

  target = bulk_target(net, ids)
  # The seed claim is released while the CPU computes its reference. Match
  # the original host route and all endpoint owners before reopening libusb.
  mapping = (ids, iface, index, target)
  require(expected is None or expected == mapping, 'USB mapping changed since bulk challenge')
  bus, address, config, interface, ep_in, ep_out = target[:6]
  from contextlib import ExitStack
  with usb1.USBContext() as context, ExitStack() as scope:
    devices = [d for d in context.getDeviceIterator(skip_on_error=True)
               if (d.getBusNumber(), d.getDeviceAddress(), d.getVendorID(), d.getProductID()) == (bus, address, *ids)]
    require(len(devices) == 1 and devices[0].getDeviceSpeed() >= usb1.SPEED_SUPER, 'Bulk device changed')
    # Enumeration and descriptor reads can outlive a route even when every
    # USB attribute stays unchanged. Recheck before opening and claiming AI.
    check_ncm('before AI open')
    if JETSON_AI_FD:
      require(ids == (0x04d8, 0x1234) and callable(getattr(context, 'wrapSysDevice', None)),
              'AGNOS requires libusb1 wrapSysDevice')
      fd = scope.enter_context(ai_usb_fd(net.parent.name, target[:6]))
      handle = context.wrapSysDevice(fd)
    else:
      handle = devices[0].open()
    try:
      if JETSON_AI_FD:
        dev = handle.getDevice()
        require((dev.getVendorID(), dev.getProductID(), dev.getDeviceAddress()) == (*ids, address)
                and dev.getBusNumber() in (0, bus), 'Wrapped USB identity changed')
      # A fallback route to another cdc_ncm adapter must not attest this claim.
      check_ncm('after AI open')
      require(handle.getConfiguration() == config and bulk_target(net, ids) == target, 'Changed USB configuration')
      check_ncm('before AI claim')
      handle.claimInterface(interface)
      try:
        # A blocking claim may span a configuration or endpoint change.
        # Linux binds the claimed interface to usbfs until release.
        def check_claim():
          require(handle.getConfiguration() == config and bulk_target(net, ids, claimed=True) == target,
                  'USB changed during AI claim')
          check_ncm('during AI claim')
        check_claim()
        link = TimedBulk(handle, timeout_ms=OUTAGE_MS, interface=interface, ep_in=ep_in, ep_out=ep_out)
        link.wire_protocol = wire
        link.mapping = mapping
        yield link
        # Release hides a lost usbfs binding, so also sample while still claimed.
        check_claim()
      finally:
        handle.releaseInterface(interface)
    finally:
      if JETSON_AI_FD:
        # wrapSysDevice creates a device that owns the handle. In python-libusb1 3.3.1,
        # closing the handle first re-enters the device's still-pending handle finalizer.
        handle.getDevice().close()
      else:
        handle.close()
  require(bulk_target(net, ids) == target, 'USB changed during AI replay')
  check_ncm('during AI replay')


def bulk_ffs(reader, writer):
  from openpilot.tools.jetson.transport.base import StreamTransport
  from openpilot.selfdrive.modeld.jetlink import protocol as wire

  class BorrowedEndpoints(StreamTransport):
    wire_protocol = wire
    read_chunk = read_slack = 16384
    write_chunk = 512 * 1024
    tx_align = wire.GADGET_TX_ALIGN
    frame_until = None
    writev_ns = 0
    first_write_ns = last_read_ns = None
    # A later fragment must not hide a reversed tag or syscall boundary.
    io_floor_ns = 0

    def send_tagged(self, secret, kind, seq, payload, timeout):
      started = time.perf_counter_ns()
      until = self.frame_until if self.frame_until is not None else started + int(timeout*1e9)
      # The worker may resume after the dispatch check. A late or
      # reversed tag interval must never reach the frame writer.
      require(self.io_floor_ns <= started < until, 'Bulk deadline exceeded')
      tag = usb_tag(secret, kind, seq, payload)
      ended = time.perf_counter_ns()
      require(started <= ended < until, 'Bulk deadline exceeded')
      self.io_floor_ns = ended
      self.auth_ns = ended-started
      self.writev_ns = 0
      self.first_write_ns = self.last_read_ns = None
      self.send(kind, seq, (tag, payload), timeout=bulk_remaining(until))

    def _read_limit(self, missing):
      return self.read_chunk

    def _read_into(self, dest, timeout):
      # A delayed recv can start its relative timeout after the frame budget has expired.
      until = self.frame_until
      if until is not None:
        bulk_remaining(until)
      bufs = [dest]
      # Match the write path. A worker can resume after the budget
      # check, and a reversed completion cannot validate this fragment.
      if until is not None:
        started = time.perf_counter_ns()
        require(self.io_floor_ns <= started < until, 'Bulk deadline exceeded')
      n = os.readv(reader, bufs)
      if until is not None:
        self.last_read_ns = time.perf_counter_ns()
        require(started <= self.last_read_ns < until, 'Bulk deadline exceeded')
        self.io_floor_ns = self.last_read_ns
      require(n > 0, 'Bulk disconnected')
      return n

    def _write(self, bufs):
      if self.frame_until is not None:
        bulk_remaining(self.frame_until)
      started = time.perf_counter_ns()
      # The worker can resume late even after the budget check. Test the
      # measured syscall boundaries before issuing or crediting the write.
      if self.frame_until is not None:
        require(self.io_floor_ns <= started < self.frame_until, 'Bulk deadline exceeded')
      n = os.writev(writer, bufs)
      ended = time.perf_counter_ns()
      if self.first_write_ns is None:
        self.first_write_ns = started
      self.writev_ns += ended-started
      if self.frame_until is not None:
        require(started <= ended < self.frame_until, 'Bulk deadline exceeded')
        self.io_floor_ns = ended
      require(n == sum(b.nbytes for b in bufs), 'Short FunctionFS transfer')
      return n

    def close(self):
      # The I/O thread owns the two data descriptors. No UDC watchdog or ep0 access.
      pass

  return BorrowedEndpoints(rx_size=32768)


@contextmanager
def bulk_endpoints(ids):
  """Keep data fd ownership in the worker even if a FunctionFS syscall ignores O_NONBLOCK."""
  from contextlib import ExitStack
  require(bulk_gadget() == ids, 'Changed g1 identity')
  # Identical VID/PID and endpoint names do not prove that both opens
  # borrowed the same FunctionFS instance. Never open the owner's ep0.
  mount = Path('/dev/ffs-nexo-ai')
  expected = {name: (mount / name).lstat() for name in ('ep0', 'ep1', 'ep2')}
  require(all(stat.S_ISREG(info.st_mode) for info in expected.values()), 'Invalid FunctionFS endpoint')

  def verify():
    # Stable FunctionFS files alone cannot attest the active NCM/ADB composite.
    require(bulk_gadget() == ids, 'Changed FunctionFS mount')
    require(all(os.path.samestat(info, (mount / name).lstat()) for name, info in expected.items()),
            'Changed FunctionFS endpoint')

  with ExitStack() as stack:
    def endpoint(name, mode):
      fd = os.open(mount / name, mode | os.O_NOFOLLOW | os.O_CLOEXEC)
      stack.callback(os.close, fd)
      require(os.path.samestat(expected[name], os.fstat(fd)), 'Changed FunctionFS descriptor')
      fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      return fd
    stream = bulk_ffs(endpoint('ep1', os.O_RDONLY), endpoint('ep2', os.O_WRONLY))
    verify()
    yield stream
    verify()


def bulk_remaining(until):
  remaining = (until-time.perf_counter_ns())*1e-9
  require(remaining > 0, 'Bulk deadline exceeded')
  return remaining


@contextmanager
def bulk_io(ids, secret, opener=bulk_endpoints):
  """One in-flight request. A stuck endpoint ends the bench without detaching g1."""
  import queue
  import threading
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  jobs, results = queue.Queue(1), queue.Queue(1)
  stop = threading.Event()

  deadline = 0

  def pump():
    import signal
    from contextlib import ExitStack
    try:
      # Keep the signal mask, endpoint fds and recurrent state in one worker.
      signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
      with opener(ids) as stream, ExitStack() as scope:
        fd = home_reply_fd(scope)

        def progress(stage, started):
          # A timeout between frames belongs to the new slot, not the last reply.
          roundtrip.started_ns = started
          transfer.stage = roundtrip.stage = stage
          return deadline

        def stamp(previous, until):
          # A later read can hide a reversed clock during the image digest.
          now = time.perf_counter_ns()
          require(previous <= now < until, 'Bulk deadline exceeded')
          return now

        def transfer(seq, packet, until, after_write=None):
          nonlocal deadline
          entered = time.perf_counter_ns()
          progress('dispatch', entered)
          require(not stop.is_set() and entered < deadline, 'Abandoned bulk session')
          deadline = until
          transfer.stage = roundtrip.stage = 'write'
          write_queue = home_runqueue_ns(fd) if fd is not None else None
          write_cpu = time.thread_time_ns()
          if hasattr(stream, 'frame_until'):
            stream.frame_until = until
          usb_send(stream, secret, Msg.INFER_REQ, seq, packet, timeout=bulk_remaining(until))
          written = ready = stamp(entered, until)
          transfer.write_parts = (stream.auth_ns, stream.writev_ns) if hasattr(stream, 'auth_ns') else None
          read_cpu = time.thread_time_ns()
          read_queue = home_runqueue_ns(fd) if fd is not None else None
          if after_write is not None:
            transfer.stage = roundtrip.stage = 'image_digest'
            require(not stop.is_set(), 'Abandoned bulk session')
            digesting = stamp(written, until)
            after_write()
            ready = stamp(digesting, until)
          transfer.after_write_ns = ready-written
          require(not stop.is_set(), 'Abandoned bulk session')
          reading = stamp(ready, until)
          transfer.stage = roundtrip.stage = 'read'
          reply = usb_receive(stream, secret, Msg.INFER_RESP, seq, 5164, timeout=(until-reading)*1e-9)
          received = stamp(reading, until)
          finish_cpu = time.thread_time_ns()
          finish_queue = home_runqueue_ns(fd) if fd is not None else None
          bulk_remaining(until)
          # A FunctionFS reply must belong to this request, including
          # when the transport split the write or read into fragments.
          transfer.io_bounds = None
          if hasattr(stream, 'first_write_ns'):
            require(not stream.rx.available, 'Unexpected bulk read-ahead')
            begin, end = stream.first_write_ns, stream.last_read_ns
            require(begin is not None and end is not None and entered + stream.auth_ns <= begin <= written - stream.writev_ns
                    and written + transfer.after_write_ns <= end <= received, 'Invalid bulk syscall interval')
            transfer.io_bounds = (begin-entered, received-end)
          transfer.stage = roundtrip.stage = 'verify'
          transfer.timing = (entered, written, received, write_cpu, read_cpu, finish_cpu, write_queue, read_queue, finish_queue)
          return reply

        def verified(end):
          # A fully matched response ends its own watchdog. Bound the idle
          # interval separately, without changing either request's absolute limit.
          nonlocal deadline
          now = time.perf_counter_ns()
          require(transfer.stage == 'verify' and not stop.is_set() and end <= now < deadline,
                  'Abandoned bulk session')
          deadline = end + OUTAGE_MS*1_000_000
          progress('idle', end)

        transfer.verified = verified
        transfer.progress = progress
        while not stop.is_set():
          job = jobs.get()
          if job is None or stop.is_set():
            return
          results.put_nowait(job(transfer, fd))
    except Exception as exc:
      results.put_nowait(exc)

  def run(job, until):
    # Only the final result crosses threads. The controller still enforces an
    # absolute per-frame deadline even if a FunctionFS syscall never returns.
    nonlocal deadline
    require(not stop.is_set(), 'Abandoned bulk session')
    deadline = until
    jobs.put_nowait(job)
    try:
      while True:
        observed = deadline
        try:
          reply = results.get(timeout=bulk_remaining(observed))
          break
        except queue.Empty as exc:
          if deadline == observed:
            raise TimeoutError('FunctionFS data endpoint timeout') from exc
      if isinstance(reply, Exception):
        raise RuntimeError(f'Bulk worker stopped: {reply}') from reply
      bulk_remaining(deadline)
      return reply
    except BaseException:
      stop.set()
      raise

  def roundtrip(seq, packet, until):
    return run(lambda transfer, fd: transfer(seq, packet, until), until)

  roundtrip.run = run
  roundtrip.stage = 'open'
  roundtrip.started_ns = time.perf_counter_ns()
  thread = threading.Thread(target=pump, daemon=True)
  thread.start()
  try:
    yield roundtrip
  finally:
    stop.set()
    try:
      jobs.put_nowait(None)
    except queue.Full:
      pass
    thread.join(.02)
  require(not thread.is_alive() and results.empty(), 'Unconfirmed bulk cleanup')


@contextmanager
def bulk_ready(progress, *, replay=False):
  """Open before advertising the NCM port so SSH delivers host failures instead of a TCP EOF."""
  from contextlib import ExitStack
  with ExitStack() as scope:
    stream = None
    if HOME_BULK:
      progress['phase'] = 'bulk_host_open'
      try:
        # An unsuccessful reopen also consumes the challenge.
        expected = progress.pop('bulk_mapping', None)
        require((expected is not None) == replay, 'Missing or repeated bulk challenge')
        stream = scope.enter_context(bulk_host(HOME_BULK, expected=expected))
      except Exception as exc:
        code = getattr(exc, 'value', None) or getattr(exc, 'errno', None)
        reason = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
        raise RuntimeError(f'Jetson USB open/claim: {reason[:120]} (code {code})') from None
      print(f'NEXO Jetson AI interface {stream.interface} claimed, restricted_fd={JETSON_AI_FD}', file=sys.stderr, flush=True)
    yield stream
    if stream is not None:
      progress['phase'] = 'bulk_host_release'
  # Only retain a seed mapping after the challenge and clean release.
  if stream is not None and not replay:
    progress['bulk_mapping'] = stream.mapping


def bulk_reply(stream, secret, seq, payload, until, panel=None):
  # On the Jetson libusb path, include authentication in the same absolute
  # budget as receive and inference. Never start a stale response write.
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  started = time.perf_counter_ns()
  require(started < until, 'Bulk deadline exceeded')
  tag = usb_tag(secret, Msg.INFER_RESP, seq, payload)
  tagged = time.perf_counter_ns()
  require(started <= tagged < until, 'Bulk deadline exceeded')
  if panel is not None:
    panel.check()
  sending = time.perf_counter_ns()
  require(tagged <= sending < until, 'Bulk deadline exceeded')
  stream.send(Msg.INFER_RESP, seq, (tag, payload), timeout=(until-sending)*1e-9)
  completed = time.perf_counter_ns()
  require(sending <= completed < until, 'Bulk deadline exceeded')
  return completed


def bulk_hello_host(control, secret, stream):
  """Claim only the co-resident AI interface. No seed or inference on this domain."""
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  usb_send(control, secret, Msg.HELLO_RESP, 0, b'ffs1'+bytes([stream.interface]))
  until = stream.frame_until = time.perf_counter_ns()+OUTAGE_MS*1_000_000
  domain = secret+b'ffs-test'
  packet = usb_receive(stream, domain, Msg.INFER_REQ, 1, 16319, timeout=bulk_remaining(until))
  require(len(packet) == 16319, 'Short bulk challenge')
  bulk_reply(stream, domain, 1, hashlib.sha256(packet).digest(), until)


def bulk_hello(control, secret, check):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  check()
  packet = os.urandom(16319)  # JLNK header + tag + one alignment byte = one SS burst.
  ready = usb_receive(control, secret, Msg.HELLO_RESP, 0, 5, timeout=2)
  require(len(ready) == 5 and ready[:4] == b'ffs1', 'Missing dedicated AI interface')
  start = time.perf_counter_ns()
  until = start+OUTAGE_MS*1_000_000
  check()  # The control reply may have taken up to two seconds.
  hello = dict(interface=ready[4], request_wire_bytes=16384)
  if HOME_BULK == (0x04d8, 0x1234):
    # Bind both ends of this challenge to the same EP0 owner before trusting its receipt.
    require(ready[4] == 3, 'Unexpected AGNOS AI interface')
    hello['agnos_owner'] = agnos_owner_proof(3)
  bulk_remaining(until)
  with bulk_io(HOME_BULK, secret+b'ffs-test') as exchange:
    reply = exchange(1, packet, until)
    require(reply == hashlib.sha256(packet).digest(), 'Bulk challenge mismatch')
    bulk_remaining(until)
  check()
  if 'agnos_owner' in hello:
    require(agnos_owner_proof(3) == hello['agnos_owner'], 'AGNOS holder changed during bulk challenge')
  elapsed = time.perf_counter_ns()-start
  require(0 < elapsed <= OUTAGE_MS*1_000_000, 'Late bulk challenge')
  return dict(hello, elapsed_ns=elapsed)


def valid_bulk_hello(usb, interface):
  hello = usb.get('bulk_hello')
  return (type(hello) is dict and type(hello.get('interface')) is int and hello['interface'] == interface
          and hello.get('request_wire_bytes') == 16384 and type(hello.get('elapsed_ns')) is int
          and 0 < hello['elapsed_ns'] <= OUTAGE_MS*1_000_000)


def bulk_warm_output(previous, raw):
  # Like warm_candidate, bind every zero-input reset to the same FP16
  # output. The 12-byte timing header can differ on each round trip.
  current = hashlib.sha256(raw).hexdigest()
  require(previous is None or current == previous, 'Bulk warm-up output drift')
  return current


def bulk_serve(control, secret, spec, run, frames, expected, session, gpu, samples, panel, panel_scope, records, stream):
  """NCM setup only. All resets, recurrent images, controls and results travel on bulk."""
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  count = usb_count(True)
  require(len(frames) == len(expected) == count+1 and panel is not None, 'Incomplete bulk trial')
  outputs, durations = [], []
  images, results = hashlib.sha256(), hashlib.sha256()
  zero = np.zeros(524, np.float32)
  warm = bytes(IMAGE_SIZE) + bridge_state(zero)
  hidden = zero[12:]
  warm_digest = None
  hud = HudWindow()
  usb_send(control.links[0], secret, Msg.HELLO_RESP, 0, b'bulk-1', timeout=.15)
  for i in range(-PANEL_WARMUPS, count+1):
    panel.check()
    seq = i + PANEL_WARMUPS + 1
    started = time.perf_counter_ns()
    until = stream.frame_until = started+OUTAGE_MS*1_000_000
    raw = usb_receive(stream, secret, Msg.INFER_REQ, seq, RAW_SIZE, timeout=bulk_remaining(until))
    arrived = guarded = time.perf_counter_ns()
    require(started <= arrived < until, 'Bulk deadline exceeded')
    require(len(raw) == RAW_SIZE, 'Invalid bulk length')
    if i < 0:
      require(raw == warm, 'Invalid bulk warm-up')
      # Reset mutates recurrent history. Guard it separately from the model call.
      panel.check()
      guarded = time.perf_counter_ns()
      require(arrived <= guarded < until, 'Bulk deadline exceeded')
      run.reset()
      controls = zero
    else:
      require(raw.startswith(frames[i]), f'Bulk photo drift at {i}')
      controls = usb_controls(i, hidden)
      require(raw[IMAGE_SIZE:] == bridge_state(controls), f'Bulk feedback drift at {i}')
      images.update(memoryview(raw)[:IMAGE_SIZE])
    image = np.frombuffer(raw, np.uint8, IMAGE_SIZE).reshape(spec.warped_shape)
    panel.check()
    require(guarded <= time.perf_counter_ns() < until, 'Bulk deadline exceeded')
    actual = run(image, controls)
    del image, raw
    encoded = actual.tobytes()
    if i >= 0:
      require(encoded == expected[i].tobytes(), f'Jetson original output drift at frame {i}')
      hidden = actual[spec.output_slices['hidden_state']]
      outputs.append(actual)
      results.update(encoded)
    service = time.perf_counter_ns()-arrived
    reply = bridge_reply(actual, service, 0, encoded=encoded)
    if i < 0:
      warm_digest = bulk_warm_output(warm_digest, memoryview(reply)[12:])
    completed = bulk_reply(stream, secret, seq, reply, until, panel)
    if i == -1:
      del warm
      # The last write can block while the HUD exits. Keep the queue
      # reset in this warm-up budget before opening the first frame.
      panel.check()
      handoff = time.perf_counter_ns()
      require(completed <= handoff < until, 'Bulk deadline exceeded')
      reset_warm_session(run, session, gpu)
      require(handoff <= time.perf_counter_ns() < until, 'Bulk deadline exceeded')
      run = observe_cpu(run, samples)
    if i >= 0:
      durations.append(service*1e-6)
      if i == 0:
        panel.start = time.monotonic_ns()
      if i == count:
        panel.end = time.monotonic_ns()
      panel.frame = i
      panel.check()
      if i % 5 == 0:
        hud.observe()
  until = stream.frame_until = time.perf_counter_ns()+OUTAGE_MS*1_000_000
  require(usb_receive(stream, secret, Msg.INFER_REQ, seq+1, 32, timeout=bulk_remaining(until)) == results.digest(),
          'Unconfirmed bulk result stream')
  bulk_reply(stream, secret, seq+1, images.digest(), until, panel)
  interface = stream.interface
  panel_scope.close()
  records['native_tuned'] = dict(bulk=dict(interface=interface, frames=len(outputs)), service_ms=timing_summary(durations[1:], count=count),
                                 output_sha256=results.hexdigest(), image_sha256=images.hexdigest(), hud_window=hud.result(),
                                 warmup_sha256=warm_digest, panel20=panel.summary())
  return outputs


def bulk_stream(control, secret, planes, check, reference, journal):
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  count = usb_count(True, soak=True)
  require(len(reference) == count+1, 'Missing bulk references')
  zero = np.zeros(524, np.float32)
  warm = bytes(IMAGE_SIZE) + bridge_state(zero)
  inputs = BulkInputs(planes)
  images, results = hashlib.sha256(), hashlib.sha256()
  resets = []
  period = 50_000_000
  journal.update(phase='bulk_ready')
  check()
  require(usb_receive(control, secret, Msg.HELLO_RESP, 0, 6, timeout=2) == b'bulk-1', 'Missing bulk ready')

  def replay(exchange, queue_fd):
    hidden = zero[12:]
    request_sample = getattr(check, 'request_sample', None)
    worker = home_sender_status()
    try:
      worker.update(nice=os.getpriority(os.PRIO_PROCESS, 0), policy=os.sched_getscheduler(0))
    except (AttributeError, OSError):
      pass

    def after_write():
      # writev is complete, so this exact slot stays immutable until the
      # authenticated response. Hash it while the host performs inference.
      if request_sample is not None and i % 18 == 1:
        request_sample()
      images.update(image)

    first = worst = verify_peak = post_write_peak = None
    warm_digest = None
    missed = skipped = slow = end = 0
    for i in range(-PANEL_WARMUPS, count+1):
      seq = i + PANEL_WARMUPS + 1
      if i <= 0:
        wait_entry = released = time.perf_counter_ns()
      else:
        # No intermediate wake-up. Keep the original absolute release and count
        # the entire oversleep against this frame, even after a skipped slot.
        wait_entry = time.perf_counter_ns()
        exchange.progress('wait', wait_entry)
        home_wait(released)
      awake = time.perf_counter_ns()
      until = released + OUTAGE_MS*1_000_000
      # The previous reply's idle deadline still applies until dispatch.
      # Check every slot here, including those not retained as timing peaks.
      preparing = min(until, exchange.progress('guard', awake))
      require(end <= wait_entry <= awake and released <= awake < preparing, 'Abandoned bulk session during wake')
      guard_queue = home_runqueue_ns(queue_fd) if queue_fd is not None else None
      cpu = time.thread_time_ns()
      check()
      guard_cpu = time.thread_time_ns()-cpu
      checked = time.perf_counter_ns()
      require(awake <= checked < preparing, 'Abandoned bulk session during guard')
      exchange.progress('pack', checked)
      pack_queue = home_runqueue_ns(queue_fd) if queue_fd is not None else None
      cpu = time.thread_time_ns()
      journal.update(phase='bulk', frame=i, completed=max(0, i), matched=max(0, i), misses=missed, skipped=skipped,
                     wake_ns=awake-released, guard_ns=checked-awake)
      if i >= 0:
        image, packet = inputs.fill(i, hidden)
      else:
        packet = warm
      pack_cpu = time.thread_time_ns()-cpu
      send_queue = home_runqueue_ns(queue_fd) if queue_fd is not None else None
      sent = time.perf_counter_ns()
      require(checked <= sent < preparing, 'Abandoned bulk session during pack')
      try:
        reply = exchange(seq, packet, until, after_write if i >= 0 else None)
      except Exception:
        journal.update(io_stage=getattr(exchange, 'stage', 'unknown'), exchange_ns=time.perf_counter_ns()-sent)
        raise
      validating = time.perf_counter_ns()
      values, service, reserved = bridge_values(reply)
      require(reserved == 0, 'Unexpected bulk metadata')
      # Jetson service can overlap the first write and in-flight image
      # digest, but not local preparation or checking the completed read.
      entered, written, received, write_cpu, read_cpu, finish_cpu, write_q, read_q, finish_q = exchange.timing
      auth = exchange.write_parts[0] if exchange.write_parts is not None else 0
      before, after = exchange.io_bounds or (auth, 0)
      require(sent <= entered <= written <= received <= validating < until
              and 0 <= auth <= before <= written-entered and service <= received-entered-before-after,
              'Bulk transaction exceeded budget')
      raw = memoryview(reply)[12:]
      if i < 0:
        warm_digest = bulk_warm_output(warm_digest, raw)
      else:
        require(home_output_token(i, raw) == reference[i], f'Original output drift at frame {i}')
        results.update(raw)
        if i == min(6000, count):
          prefix = results.hexdigest()
        hidden = values[1064:1576].copy()
      # Close each authenticated reset under its own deadline before the next guard.
      end = time.perf_counter_ns()
      end_cpu = time.thread_time_ns()
      require(validating <= end < until, 'Bulk transaction exceeded budget')
      exchange.verified(end)
      total = end-released
      if i < 0:
        resets.append(total*1e-6)
        continue
      # Bound retained measurements independently of the run length. Every
      # frame still goes through the same validation, digest and deadline gates.
      # A scheduling stall on a different frame can hide a late image digest
      # or output check. Retain their steady peaks without changing slot timing.
      if (worst is None or total > worst['total_ns'] or end-validating > verify_peak['verify_ns']
          or exchange.after_write_ns > post_write_peak['post_write_ns']):
        end_q = home_runqueue_ns(queue_fd) if queue_fd is not None else None
        rec = dict(frame=i, wake_ns=awake-released, guard_ns=checked-awake, pack_ns=sent-checked,
                   wait_entry_late_ns=max(0, wait_entry-released), final_wake_late_ns=awake-max(wait_entry, released),
                   dispatch_ns=entered-sent, write_ns=written-entered, read_ns=received-written, finish_ns=end-received,
                   post_write_ns=exchange.after_write_ns, verify_ns=end-validating, finish_cpu_ns=end_cpu-finish_cpu,
                   guard_cpu_ns=guard_cpu, pack_cpu_ns=pack_cpu,
                   write_cpu_ns=read_cpu-write_cpu, read_cpu_ns=finish_cpu-read_cpu,
                   exchange_ns=end-sent, service_ns=service, total_ns=total)
        if exchange.write_parts is not None:
          rec['auth_ns'], rec['writev_ns'] = exchange.write_parts
        if exchange.io_bounds is not None:
          rec['pre_write_ns'], rec['after_read_ns'] = exchange.io_bounds
        if None not in (guard_queue, pack_queue, send_queue) and guard_queue <= pack_queue <= send_queue:
          rec.update(guard_queue_ns=pack_queue-guard_queue, pack_queue_ns=send_queue-pack_queue)
        if None not in (write_q, read_q, finish_q, end_q) and write_q <= read_q <= finish_q <= end_q:
          rec.update(write_queue_ns=read_q-write_q, read_queue_ns=finish_q-read_q, finish_queue_ns=end_q-finish_q)
        if not i:
          first = rec
          started = end
          released = end+period
          continue
        if worst is None or total > worst['total_ns']:
          worst = rec
        if verify_peak is None or rec['verify_ns'] > verify_peak['verify_ns']:
          verify_peak = rec
        if post_write_peak is None or rec['post_write_ns'] > post_write_peak['post_write_ns']:
          post_write_peak = rec
      slow += int(service > period)
      released += period
      if end > released:
        missed += 1
        lost = (end-released+period-1)//period
        skipped += lost
        released += lost*period
      if i % 600 == 0:
        print(f'NEXO Bulk {i}/{count} misses={missed} skipped={skipped}', file=sys.stderr, flush=True)
    journal.update(phase='bulk_digest', completed=count+1, matched=count+1, misses=missed, skipped=skipped)
    require(exchange(seq+1, results.digest(), end+OUTAGE_MS*1_000_000) == images.digest(), 'Unconfirmed bulk images')
    return dict(transport='ffs_bulk', frames=count+1, endpoint_worker=worker,
                first_ms=first['total_ns']*1e-6, first_missed=first['total_ns'] > period,
                misses=missed, skipped=skipped, service_over_50ms=slow, steady_elapsed_s=(end-started)*1e-9,
                steady_slot_hz=round(20*count/(count+skipped), 4), worst_ms=dict(total=worst['total_ns']*1e-6),
                trace=dict(first=first, worst=worst, verify_peak=verify_peak, post_write_peak=post_write_peak),
                received_sha256=results.hexdigest(), prefix_6001_sha256=prefix,
                image_sha256=images.hexdigest(), warmup=dict(reset_frames=len(resets), roundtrip_ms=resets, output_sha256=warm_digest))

  until = time.perf_counter_ns()+OUTAGE_MS*1_000_000
  with bulk_io(HOME_BULK, secret) as exchange:
    try:
      result = exchange.run(replay, until)
    except TimeoutError:
      # A wedged syscall cannot update its own journal before the watchdog fires.
      journal.update(io_stage=exchange.stage, exchange_ns=time.perf_counter_ns()-exchange.started_ns)
      raise
  check()
  return result


def verify_bulk(row, data, control, count):
  require(count == 9000 and data['transport'] == 'ffs_bulk' and data['frames'] == row['bulk']['frames'] == count+1
          and type(row['bulk']['interface']) is int and 0 <= row['bulk']['interface'] <= 255
          and valid_bulk_hello(data, row['bulk']['interface'])
          and 'request_pair' not in row and 'response_pair' not in data, 'Mixed USB evidence')
  for name, source in (('image_sha256', 'image_sha256'), ('output_sha256', 'received_sha256')):
    digest = row[name]
    require(digest == control[name] == data[source] and isinstance(digest, str) and len(digest) == 64
            and all(c in '0123456789abcdef' for c in digest), 'Changed bulk digest')
  first, worst = data['trace']['first'], data['trace']['worst']
  verify_peak, post_write_peak = data['trace'].get('verify_peak'), data['trace'].get('post_write_peak')
  steady = (worst, verify_peak, post_write_peak)
  io = ('dispatch_ns', 'write_ns', 'read_ns', 'finish_ns')
  required = {'frame', 'wake_ns', 'guard_ns', 'pack_ns', 'exchange_ns', 'service_ns', 'total_ns', *io,
              'wait_entry_late_ns', 'final_wake_late_ns', 'post_write_ns', 'verify_ns', 'finish_cpu_ns'}
  for rec in (first, *steady):
    require(type(rec) is dict and required <= rec.keys(), 'Missing bulk stage evidence')
    require(all(type(v) is int and v >= 0 for v in rec.values())
            and 0 < rec['service_ns'] <= rec['write_ns'] + rec['read_ns'] - rec.get('auth_ns', 0)
            and rec['total_ns'] == sum(rec[k] for k in ('wake_ns', 'guard_ns', 'pack_ns', 'exchange_ns'))
            and rec['total_ns'] < OUTAGE_MS*1_000_000, 'Invalid bulk timing')
    if 'auth_ns' in rec or 'writev_ns' in rec:
      require('auth_ns' in rec and 'writev_ns' in rec and rec['auth_ns']+rec['writev_ns'] <= rec.get('write_ns', -1),
              'Invalid bulk send timing')
    # Keep complete legacy traces readable. Do not mix endpoint timing
    # with unbounded records or add the local intervals to elapsed time.
    if 'pre_write_ns' in first or 'pre_write_ns' in rec or 'after_read_ns' in rec:
      require({'pre_write_ns', 'after_read_ns', 'auth_ns', 'writev_ns'} <= rec.keys() and 'pre_write_ns' in first
              and rec['auth_ns'] <= rec['pre_write_ns'] <= rec['write_ns'] - rec['writev_ns']
              and rec['after_read_ns'] <= rec['read_ns'] - rec['post_write_ns']
              and rec['service_ns'] <= rec['write_ns'] + rec['read_ns'] - rec['pre_write_ns'] - rec['after_read_ns'],
              'Invalid bulk syscall interval')
    require(rec['post_write_ns'] <= rec['read_ns'], 'Invalid bulk post-write timing')
    require(rec['verify_ns'] <= rec['finish_ns'], 'Invalid bulk validation timing')
    # The remote service overlaps this interval. Never count it twice.
    require(rec['exchange_ns'] == sum(rec[k] for k in io)
            and rec['wake_ns'] == rec['wait_entry_late_ns']+rec['final_wake_late_ns'], 'Inconsistent bulk I/O timing')
  require(all(1 <= rec['frame'] <= count and rec['total_ns'] <= worst['total_ns']
              and rec['verify_ns'] <= verify_peak['verify_ns'] and rec['post_write_ns'] <= post_write_peak['post_write_ns']
              and all(rec == other for other in steady if rec['frame'] == other['frame']) for rec in steady),
          'Inconsistent bulk stage peaks')
  service = row['service_ms']
  require(first['frame'] == 0 and 1 <= worst['frame'] <= count and first['total_ns']*1e-6 == data['first_ms']
          and worst['total_ns']*1e-6 == data['worst_ms']['total'] and data['first_missed'] is (first['total_ns'] > 50_000_000)
          and len(service) == 3 and all(valid_peak(v) for v in service) and 0 < service[0] <= service[1] <= service[2]
          and service[2] <= data['worst_ms']['total']+.000001, 'Invalid bulk peaks')
  require(all(type(data[k]) is int and data[k] >= 0 for k in ('misses', 'skipped', 'service_over_50ms'))
          and data['service_over_50ms'] <= data['misses'] <= count and data['misses'] <= data['skipped'] <= 4*data['misses']
          and bool(data['misses']) == (worst['total_ns'] > 50_000_000)
          and data['steady_slot_hz'] == round(20*count/(count+data['skipped']), 4)
          and valid_peak(data['steady_elapsed_s']) and data['steady_elapsed_s'] <= (count+data['skipped']+2)*.05,
          'Inconsistent bulk slot evidence')
  # Both elapsed time and the release grid start at the end of frame zero.
  # Skips include the final overrun. A finish exactly on a slot boundary
  # leaves a full period, never a zero-length final frame.
  period = 50_000_000
  tail = round(data['steady_elapsed_s']*1e9) - (count+data['skipped'])*period
  require(0 < tail <= min(period, worst['total_ns'])
          and all(tail == (rec['total_ns']-1) % period + 1 for rec in steady if rec['frame'] == count),
          'Inconsistent bulk final slot')
  # A single frame may hold several peaks. Charge its exact number of
  # skipped slots once. No omitted miss can skip more than the worst frame.
  retained = {rec['frame']: rec for rec in steady}.values()
  losses = [(rec['total_ns']-1)//period for rec in retained]
  unseen = data['misses'] - sum(n > 0 for n in losses)
  unseen_slots = data['skipped'] - sum(losses)
  require(0 <= unseen <= count-len(retained)
          and unseen <= unseen_slots <= unseen*max(losses), 'Inconsistent bulk skip count')
  # A service overrun must also be a missed slot. Compare the integer
  # maximum without allowing a millisecond conversion to add a nanosecond.
  peak_ns = round(service[2]*1e6)
  known_peak = max(rec['service_ns'] for rec in retained)
  unseen_slow = data['service_over_50ms'] - sum(rec['service_ns'] > period for rec in retained)
  require(known_peak <= peak_ns <= worst['total_ns'] and 0 <= unseen_slow <= unseen
          and (peak_ns <= period or unseen_slow or peak_ns == known_peak)
          and bool(data['service_over_50ms']) == (peak_ns > period), 'Inconsistent bulk service peak')
  # If no retained frame accounts for the service peak, at least one
  # omitted miss consumed that many slots, plus one per other miss.
  if peak_ns > max(period, known_peak):
    require(unseen_slots >= (peak_ns-1)//period + unseen-1, 'Inconsistent bulk service skips')
  # The existing overrun counters record work past a slot. Ending exactly
  # at the next release still fails the stricter sub-50 ms FE criterion.
  row.update(usb=data, inference_executed=True, first_deadline_met=first['total_ns'] < 50_000_000,
             steady_deadlines_met=data['misses'] == data['skipped'] == 0 and worst['total_ns'] < 50_000_000)


def home_opening_rows(windows):
  """Launch sooner only when the middle lane has headroom for the larger second block."""
  if len(windows) == 3 and all(w and w['mss']*w['cwnd'] >= 24*1024 for w in windows):
    return [104, 80, 72]
  if len(windows) == 3 and all(w and w['mss']*w['cwnd'] >= 18*1024 for w in windows):
    return [124, 60, 72]
  return [136, 48, 72]


def panel_observations(trace, metrics, windows, first_lanes, last):
  """Summarize slack after the run, without extra socket or clock reads on the hot path."""
  late = sorted((i for i in range(1, len(trace)) if trace[i][5] > 50_000_000), key=lambda i: -trace[i][5])
  tight = sorted((i for i in range(1, len(trace)) if 45_000_000 <= trace[i][5] <= 50_000_000), key=lambda i: -trace[i][5])
  slots = []
  for i in [0, *late[:16], *tight[:3]]:
    wake, guard, write, service, exchange, total, tx, prev_rx = trace[i]
    cpu, check, encode_cpu, payload, voluntary, forced, prep_late, guard_switches, encode_switches = map(int, metrics[i])
    rx = trace[i+1][-1] if i+1 < len(trace) else last
    slots.append(dict(frame=i, total_ns=total, wake_ns=wake, guard_ns=guard, guard_cpu_ns=cpu,
                      probe_ns=check, encode_ns=total-wake-guard-exchange, encode_cpu_ns=encode_cpu,
                      send_ns=write, exchange_ns=exchange, service_ns=service,
                      prep_late_ns=prep_late, wait_late_ns=wake-prep_late,
                      guard_preemptions=guard_switches, encode_preemptions=encode_switches,
                      voluntary_switches=voluntary, involuntary_switches=forced,
                      comma_retrans=tx-(trace[i-1][-2] if i else 0), jetson_retrans=rx-prev_rx))
  split = 1+min(16, len(late))
  return dict(slots=slots[:split], omitted=max(0, len(late)-16), initial_tcp=windows,
              tight_count=len(tight), tight_slots=slots[split:],
              above_initial_cwnd=[n > w['mss']*w['cwnd'] if w else None for w, n in zip(windows, first_lanes, strict=True)])


def verify_warmup(row, digest):
  require(isinstance(row, dict) and isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
          and row.get('output_sha256') == digest and type(row.get('reset_frames')) is int and row['reset_frames'] == PANEL_WARMUPS
          and isinstance(row.get('roundtrip_ms'), list) and len(row['roundtrip_ms']) == PANEL_WARMUPS
          and all(valid_peak(t) and 0 < t <= OUTAGE_MS for t in row['roundtrip_ms']), 'Invalid reset warm-up')


def valid_home_reply_event(row, count, *, failed):
  keys = {'lane', 'seq', 'frame', 'bytes_written', 'wall_ns', 'budget_ns', 'cpu_ns', 'runqueue_ns', 'sendmsg_ns'}
  if not isinstance(row, dict):
    return False
  if 'auth_ns' in row:
    keys.add('auth_ns')
  if set(row) != (keys | {'stage'} if failed else keys):
    return False
  for key in keys:
    if key == 'runqueue_ns' and row[key] is None:
      continue
    if type(row[key]) is not int or not 0 <= row[key] <= 2**63-1:
      return False
  if row.get('auth_ns', 0) > row['wall_ns']:
    return False
  if not (row['lane'] <= 2 and 1 <= row['seq'] <= 2*count+2 and row['frame'] <= count+1
          and (row['lane'] == 2 or row['frame'] == row['seq']-1) and row['bytes_written'] <= 8192
          and 0 < row['budget_ns'] <= 1_000_000_000):
    return False
  if not failed:
    return row['bytes_written'] > 0 and 10_000_000 < row['wall_ns'] <= row['budget_ns']
  if row['stage'] == 'auth':
    return 'auth_ns' in row and row['bytes_written'] == row['sendmsg_ns'] == 0 and row['wall_ns'] >= row['budget_ns']
  return row['stage'] == 'io' or (row['stage'] in ('framing', 'before_write', 'writable_wait', 'partial', 'complete', 'finish')
                                  and row['wall_ns'] >= row['budget_ns'])


def valid_home_stop(row, last_sent):
  keys = {'received', 'replied', 'pending', 'rows', 'skipped', 'late', 'errno'}
  if not isinstance(row, dict) or set(row) != keys | {'reason'}:
    return False
  if any(type(row[k]) is not int or not 0 <= row[k] <= 2**31-1 for k in keys):
    return False
  limit = SOAK_FRAMES+1 if last_sent is None else min(last_sent+1, SOAK_FRAMES+1)
  return (row['replied'] <= row['received'] <= limit and row['received']-row['replied'] <= 1
          and row['pending'] <= 20 and row['late'] <= row['rows'] and row['errno'] <= 4095
          and row['reason'] in ('timeout', 'peer_closed', 'io', 'renderer_exit', 'renderer_stall', 'renderer_receipt',
                                'authentication', 'sequence', 'output_drift', 'validation', 'worker')
          and (not row['errno'] or row['reason'] == 'io'))


def home_reply_failure(peer, check, until_ns, initial=b'', *, last_sent=None):
  """Read at most one fault record. Never wait beyond the failed frame or interpret a handshake as evidence."""
  line = bytearray(initial)
  end = min(until_ns, time.perf_counter_ns()+20_000_000)
  while b'\n' not in line and len(line) < 512:
    if time.perf_counter_ns() >= end:
      return None
    check()
    try:
      left = end-time.perf_counter_ns()
      if left <= 0 or not select.select([peer.stdout], [], [], left*1e-9)[0]:
        return None
      if time.perf_counter_ns() >= end:
        return None
      chunk = os.read(peer.stdout.fileno(), 512-len(line))
      if not chunk:
        return None
      line.extend(chunk)
    except (OSError, ValueError):
      return None
  try:
    marker, sep, _ = line.partition(b'\n')
    if sep and len(marker) < 512 and marker.startswith(b'{'):
      # A supervisor can stop the worker without running its ExitStack.
      row = json.loads(marker)
      if (isinstance(row, dict) and row.get('status') == 'aborted' and row.get('phase') == 'preflight_or_monitor'
          and isinstance(row.get('error'), str)):
        reason = 'supervisor'
        if row['error'].startswith('Resident memory budget exceeded:'):
          reason = 'memory_floor'
        elif row['error'] in ('Resident guard lost', 'Resident disk lost', 'Resident deadline lost'):
          reason = row['error'].split()[1]
        elif row['error'] == 'Resident guard or deadline lost':
          reason = 'guard_or_deadline'
        return dict(reason=reason)
    if sep and len(marker) < 512 and marker.startswith(b'NEXO_MON1 '):
      row = json.loads(marker[10:])
      if (type(row) is dict and set(row) == {'reason', 'exitcode'}
          and row['reason'] in ('monitor', 'guard', 'disk', 'deadline', 'memory_floor', 'worker')
          and (row['exitcode'] is None or (type(row['exitcode']) is int and -127 <= row['exitcode'] <= 255))):
        return dict(source='supervisor', **row)
      return None
    if sep and len(marker) < 512 and marker.startswith(b'NEXO_STOP1 '):
      row = json.loads(marker[11:])
      if valid_home_stop(row, last_sent):
        return row
    if sep and len(marker) < 512 and marker.startswith(b'NEXO_TX1 '):
      row = json.loads(marker[9:])
      if valid_home_reply_event(row, SOAK_FRAMES, failed=True) and (last_sent is None or row['frame'] <= last_sent):
        return row
  except ValueError:
    pass
  return None


def verify_reply_windows(path, count):
  if 'writes_over_10ms' in path or 'peak_reply_write' in path:
    slow = path.get('writes_over_10ms')
    require(type(slow) is int and 0 <= slow <= 4*(count+2) and ('peak_reply_write' in path) == bool(slow)
            and (not slow or valid_home_reply_event(path['peak_reply_write'], count, failed=False)), 'Invalid Jetson write evidence')
  windows = path.get('reply_windows')
  require(isinstance(windows, dict) and set(windows) == {'normal', 'slow_service', 'paired_retrans'}
          and all(type(n) is int and n >= 0 for n in windows.values()) and sum(windows.values()) == count
          and windows['paired_retrans'] <= path['request_pair']['both_retrans_intervals'], 'Invalid reply window counts')
  if 'single_retrans_windows' in path:
    single = path['single_retrans_windows']
    require(type(single) is int and 0 <= single <= min(windows['normal'], sum(path['request_pair']['lane_retrans'])),
            'Invalid single-lane reply window count')


def valid_windows(windows):
  return isinstance(windows, list) and len(windows) == 3 and all(w is None or
          (isinstance(w, dict) and all(type(w.get(k)) is int and 0 < w[k] < 2**32 for k in ('mss', 'cwnd'))) for w in windows)


def valid_window_primes(samples):
  return (isinstance(samples, list) and len(samples) == 2
          and all(isinstance(sample, dict) and sample.get('reset') == i+1
                  and sample.get('bytes_per_lane') == HOME_PRIMES[i-PANEL_WARMUPS]
                  and valid_windows(sample.get('before')) and valid_windows(sample.get('after'))
                  for i, sample in enumerate(samples, PANEL_WARMUPS-2)))


def verify_panel_observations(data):
  pair = data['response_pair']
  hints = pair.get('reserve_ack_hints')
  received = pair['reply_rescues']+pair['receipts']
  require(type(hints) is int and 0 <= hints <= received and pair.get('reserve_quick_ack_supported') is (hints == received),
          'Invalid reserve ACK evidence')
  for key, limit in (('idle_reserve_replies', pair['reply_rescues']-pair['reply_rescue_first']), ('idle_intake_receipts', pair['receipts'])):
    require(type(data.get(key)) is int and 0 <= data[key] <= limit, 'Invalid idle receipt counts')
  report = data.get('panel_timing')
  require(isinstance(report, dict), 'Missing panel timing')
  slots, windows = report.get('slots'), report.get('initial_tcp')
  require(valid_windows(windows), 'Invalid opening TCP evidence')
  if 'window_primes' in data.get('warmup', {}):
    require(HOME_HUD and valid_window_primes(data['warmup']['window_primes']), 'Invalid home window primes')
  if 'opening_luma_rows' in data or 'opening_write_ns' in data:
    writes = data.get('opening_write_ns')
    require(HOME_HUD and data.get('reflected_first') is True and data.get('opening_luma_rows') == home_opening_rows(windows)
            and all(type(n) is int for n in data['opening_luma_rows'])
            and isinstance(writes, list) and len(writes) == 3 and all(type(v) is int for v in writes)
            and 0 < writes[0] < writes[1] < writes[2], 'Invalid opening dispatch')
  above = report.get('above_initial_cwnd')
  require(isinstance(above, list) and len(above) == 3 and all(flag is (n > w['mss']*w['cwnd'] if w else None)
          for flag, n, w in zip(above, data['first_lanes'], windows, strict=True)), 'Invalid opening window comparison')
  require(isinstance(slots, list) and len(slots) == 1+min(data['misses'], 16) and type(report.get('omitted')) is int
          and report['omitted'] == max(0, data['misses']-16), 'Incomplete panel timing')
  tight, count = report.get('tight_slots'), report.get('tight_count')
  require(type(count) is int and 0 <= count <= SOAK_FRAMES-data['misses'] and isinstance(tight, list)
          and len(tight) == min(count, 3), 'Invalid tight slot count')
  seen = set()
  ordered = slots+tight
  for j, row in enumerate(ordered):
    fields = ('prep_late_ns', 'wait_late_ns', 'guard_preemptions', 'encode_preemptions',
              'frame', 'wake_ns', 'guard_ns', 'guard_cpu_ns', 'probe_ns', 'encode_ns', 'encode_cpu_ns', 'send_ns', 'exchange_ns',
              'service_ns', 'total_ns', 'voluntary_switches', 'involuntary_switches', 'comma_retrans', 'jetson_retrans')
    require(isinstance(row, dict) and all(type(row.get(k)) is int and row[k] >= 0 for k in fields), 'Invalid panel counters')
    i, total = row['frame'], row['total_ns']
    if not j and 'opening_write_ns' in data:
      before = row['wake_ns']+row['guard_ns']+row['encode_ns']
      require(before <= writes[0] and writes[2] <= before+row['send_ns'], 'Opening writes outside send interval')
    duration_ok = total > 50_000_000 if j < len(slots) else 45_000_000 <= total <= 50_000_000
    require((i == 0 if not j else 1 <= i <= SOAK_FRAMES and duration_ok) and i not in seen
            and row['prep_late_ns']+row['wait_late_ns'] == row['wake_ns']
            and row['guard_preemptions']+row['encode_preemptions'] <= row['involuntary_switches']
            and total <= OUTAGE_MS*1_000_000 and row['probe_ns'] <= row['guard_ns']
            and 0 < row['service_ns'] <= row['exchange_ns'] and row['send_ns'] <= row['exchange_ns']
            and total == sum(row[k] for k in ('wake_ns', 'guard_ns', 'encode_ns', 'exchange_ns'))
            and (j <= 1 or total <= ordered[j-1]['total_ns']), 'Inconsistent panel timing')
    split = row.get('runqueue_split')
    if isinstance(split, dict) and ('wait_entry_late_ns' in split or 'final_wake_late_ns' in split):
      require(all(type(split.get(k)) is int and split[k] >= 0 for k in ('wait_entry_late_ns', 'final_wake_late_ns'))
              and split['wait_entry_late_ns']+split['final_wake_late_ns'] == row['wake_ns'], 'Invalid split wake latency')
    if isinstance(split, dict) and ('idle_to_wake_ns' in split or 'wake_to_guard_ns' in split):
      require(all(type(split.get(k)) is int and split[k] >= 0 for k in ('idle_to_wake_ns', 'wake_to_guard_ns', 'idle_through_guard_ns'))
              and split['idle_to_wake_ns']+split['wake_to_guard_ns'] == split['idle_through_guard_ns'], 'Invalid wake queue timing')
    if isinstance(split, dict) and ('idle_through_guard_ns' in split or 'guard_to_send_ns' in split):
      require(all(type(split.get(k)) is int and split[k] >= 0 for k in ('idle_through_guard_ns', 'guard_to_send_ns', 'idle_to_send_ns'))
              and split['idle_through_guard_ns']+split['guard_to_send_ns'] == split['idle_to_send_ns'], 'Invalid guard queue timing')
    if isinstance(split, dict) and ('send_to_arrival_ns' in split or 'finish_ns' in split):
      require(all(type(split.get(k)) is int and split[k] >= 0 for k in ('send_to_arrival_ns', 'finish_ns', 'send_to_reply_ns'))
              and split['send_to_arrival_ns']+split['finish_ns'] == split['send_to_reply_ns'], 'Invalid arrival queue timing')
    if 'write_cost' in row:
      cost = row['write_cost']
      require(isinstance(cost, dict) and all(type(cost.get(k)) is int and cost[k] >= 0 for k in ('wall_ns', 'cpu_ns'))
              and cost['wall_ns'] == row['send_ns'] and 'runqueue_ns' in cost
              and (cost['runqueue_ns'] is None or type(cost['runqueue_ns']) is int and cost['runqueue_ns'] >= 0),
              'Invalid request write timing')
    if 'reply_ns' in row or 'finish_ns' in row:
      require(all(type(row.get(k)) is int and row[k] >= 0 for k in ('reply_ns', 'finish_ns'))
              and row['send_ns']+row['reply_ns']+row['finish_ns'] == row['exchange_ns'], 'Invalid reply breakdown')
    if 0 < j < len(slots):
      event = row.get('transport')
      require(isinstance(event, dict) and event.get('frame') == i and event.get('total_ns') == total
              and type(event.get('copy_gap_ns')) is int and 0 <= event['copy_gap_ns'] <= row['send_ns']
              and type(event.get('request_bytes')) is int and 0 < event['request_bytes'] <= 8192
              and type(event.get('intake_seen')) is bool and type(event.get('aux_sent')) is bool
              and isinstance(event.get('primary_after_reply'), list) and len(event['primary_after_reply']) == 2
              and isinstance(event.get('ack_probe'), dict) and event['ack_probe'].get('frame') == i,
              'Invalid late transport evidence')
    seen.add(i)
    if j < 2:
      source = data['trace']['worst' if j else 'first']
      require(i == source['frame'] and round(total*1e-6, 6) == source['total_ms'], 'Changed panel frame')
  if not data['misses']:
    require(bool(count) == (data['trace']['worst']['total_ms'] >= 45), 'Missing tight slot evidence')


def request_mss(link):
  import socket
  try:
    mss = [lane.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG) for lane in link.links]
    return mss if len(mss) == 2 and min(mss) > 0 else None
  except (AttributeError, OSError):
    return None


class StripCompressor:
  """Retry only small, verified compact strips which would span multiple TCP segments."""
  def __init__(self, fast, mss):
    import zstandard as zstd
    self.fast = fast
    self.target = min(mss) if mss else None
    self.dense = zstd.ZstdCompressor(level=16, write_content_size=False) if mss else None
    self.retries = self.fitted = self.saved = 0

  def compress(self, data):
    from openpilot.selfdrive.modeld.jetlink import protocol as wire
    result = self.fast.compress(data)
    # Initial and nonzero-residual packets use the full input, never the slower encoder.
    if self.dense is None or len(data) > RAW_SIZE-IMAGE_SIZE+sum(strip_sizes(b'\0\0')):
      return result
    def length(body):
      size = wire.HEADER_SIZE + 32 + 5 + 2 + len(body)  # authentication, kind/CRC, two vectors
      return size + int(size % wire.PACKET_MULTIPLE == 0)
    before = length(result)
    if before > self.target:
      self.retries += 1
      alternative = self.dense.compress(data)
      after = length(alternative)
      if after < before:
        self.saved += before-after
        self.fitted += int(after <= self.target)
        return alternative
    return result


def request_volume(link, sizes):
  """Steady JLNK bytes on both connections. A single MSS sample estimates size, not packet loss."""
  require(sizes and all(n > 0 and n % 2 == 0 for n in sizes), 'Invalid paired lengths')
  mss = request_mss(link)
  return dict(paired_bytes=sum(sizes), end_mss=mss,
              copies_over_mss=[sum(n > 2*m for n in sizes) for m in mss] if mss else None)


def home_sender_status():
  """Observe the inherited Comma mask without changing the scheduler."""
  try:
    return dict(mode='inherited', active=sorted(os.sched_getaffinity(0)))
  except (AttributeError, OSError):
    return dict(mode='unavailable')


@contextmanager
def home_sender_window(status):
  """Only a detached sender under its existing Linux nice allowance. Never change RT policy or limits."""
  import resource
  status['priority'] = 'inherited'
  try:
    soft = resource.getrlimit(resource.RLIMIT_NICE)[0]
    original = os.getpriority(os.PRIO_PROCESS, 0)
    status.update(nice=original, nice_limit=soft)
    target = -10 if soft == resource.RLIM_INFINITY or soft >= 30 else (-8 if soft >= 28 else -4)
    eligible = (os.geteuid() != 0 and os.sched_getscheduler(0) == os.SCHED_OTHER and original == 0
                and (soft == resource.RLIM_INFINITY or soft >= 24))
  except (AttributeError, OSError, ValueError):
    eligible = False
  changed = False
  try:
    if eligible:
      try:
        os.setpriority(os.PRIO_PROCESS, 0, target)
        changed = True
      except PermissionError:
        status['priority'] = 'denied'
      if changed:
        require(os.getpriority(os.PRIO_PROCESS, 0) == target, 'Unexpected sender priority')
        status.update(priority='normal_boost', nice=target)
    yield
  finally:
    if changed:
      os.setpriority(os.PRIO_PROCESS, 0, original)
      require(os.getpriority(os.PRIO_PROCESS, 0) == original, 'Sender priority restore failed')
      status['restored_nice'] = original


def home_frame_guard(probe, index, deadline, *, params='/data/params/d', enabled='/data/nexo_jetlink_enabled'):
  """Fresh per-frame checks on the detached bench. Do not retain a value or fd across atomic parameter changes."""
  import socket
  off, on = (os.path.join(params, k) for k in ('IsOffroad', 'IsOnroad'))
  speed, state, carrier = map(os.fspath, (probe.UDC / 'current_speed', probe.UDC / 'state', probe.NET / 'usb0/carrier'))

  def read(path):
    # No buffered text conversion or persistent sysfs descriptors. Reject short/oversized evidence.
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
      data = os.read(fd, 64)
      if len(data) >= 64 or os.read(fd, 1):
        raise RuntimeError('Invalid frame guard value')
      return data.strip()
    finally:
      os.close(fd)

  def check():
    start = time.perf_counter_ns()
    if read(off) != b'1' or read(on) != b'0':
      raise RuntimeError('Offroad required')
    try:
      os.lstat(enabled)
    except FileNotFoundError:
      pass
    else:
      raise RuntimeError('Jetlink enabled')
    if read(speed) not in (b'super-speed', b'super-speed-plus') or read(state) != b'configured':
      raise RuntimeError('SuperSpeed UDC required')
    if read(carrier) != b'1':
      raise RuntimeError('carrier lost')
    elapsed = time.perf_counter_ns()-start
    require(socket.if_nametoindex('usb0') == index and time.monotonic() < deadline, 'USB deadline or interface changed')
    return elapsed
  return check


def home_runqueue_ns(fd=None):
  """Linux scheduler statistics can be absent or disabled. Never enable them here."""
  try:
    counters = (Path('/proc/thread-self/schedstat').read_bytes() if fd is None else os.pread(fd, 128, 0)).split()
    if len(counters) == 3 and counters[1].isdigit():
      return int(counters[1])
  except OSError:
    pass
  return None


def home_queue_split(start, send, end, *, guarded=None, awake=None):
  if start is None or send is None or end is None or not start <= send <= end or not end:
    return None
  split = dict(idle_to_send_ns=send-start, send_to_reply_ns=end-send)
  if guarded is not None and start <= guarded <= send:
    split.update(idle_through_guard_ns=guarded-start, guard_to_send_ns=send-guarded)
    if awake is not None and start <= awake <= guarded:
      split.update(idle_to_wake_ns=awake-start, wake_to_guard_ns=guarded-awake)
  return split


def home_sender_gaps(slot):
  # Wall minus thread CPU includes blocking and clock overhead. schedstat spans
  # the whole slot and must not be added to, or attributed to, these intervals.
  return dict(prep=slot['prep_late_ns'], wake=slot['wait_late_ns'],
              guard=max(0, slot['guard_ns']-slot['guard_cpu_ns']),
              encode=max(0, slot['encode_ns']-slot['encode_cpu_ns']))


def home_wait(scheduled):
  """Sleep to the original release without spinning or shifting the deadline."""
  while (left := scheduled-time.perf_counter_ns()) > 0:
    time.sleep(left*1e-9)


def home_idle(link, secret, kind, scheduled, previous_release, journal):
  """The peer can close after a complete reply and before the next request exists."""
  lanes = (*link.links, link.reserve)
  for lane in lanes:
    lane.idle_probe = True
  link.idle_stage = 'select'
  link.early_wake = True
  try:
    return panel_idle(link, secret, kind, scheduled)
  except (OSError, ValueError, RuntimeError) as exc:
    if journal is not None:
      now = time.perf_counter_ns()
      journal['idle_failure'] = dict(last_sent=journal['last_frame'], since_release_ns=now-previous_release,
                                     until_next_ns=scheduled-now)
      # Never borrow time from the next, unsent frame for a diagnostic.
      link.fault_until_ns = previous_release+OUTAGE_MS*1_000_000-HOME_ABORT_RESERVE_NS
      lane = 2 if link.idle_stage == 'reserve' else None
      if link.idle_stage == 'primary':
        lane = link.idle_lane
      journal['idle_receive'] = dict(reason=home_reference_error(exc), stage=link.idle_stage, lane=lane,
                                     pending=len(link.pending), next_rx=list(link.next_rx), last_intake=link.last_intake,
                                     buffered=[s.rx.available for s in lanes], **reserve_evidence(link, journal['last_frame']))
    raise
  finally:
    for lane in lanes:
      lane.idle_probe = False


def panel_idle(link, secret, kind, scheduled):
  """Use the absolute slot wait to verify stragglers. Never accept a response to an unsent request."""
  from openpilot.tools.jetson.transport.base import LinkTimeout
  # A home sender may reserve the existing quiet window for a second, absolute wait.
  drain_until = scheduled - (3_000_000 if HOME_HUD else 0)
  primary = 0
  replies, receipts = link.reply_count, link.receipts
  deferred = set()
  for _ in range(4):
    now = time.perf_counter_ns()
    if drain_until-now <= 2_000_000:
      break
    left = (drain_until if HOME_HUD and getattr(link, 'early_wake', False) else scheduled)-now
    sockets = [link.reserve.sock]
    if link.pending:
      sockets.extend(link.links[j].sock for j in link._idle_lanes())
    if HOME_HUD:
      link.idle_stage = 'select'
    ready = select.select(sockets, [], [], left*1e-9)[0]
    if not ready or drain_until-time.perf_counter_ns() <= 2_000_000:
      break
    if link.reserve.sock in ready:
      if HOME_HUD:
        link.idle_stage = 'reserve'
      seq = link.next_frame
      try:
        data = link.read_reserve(secret, kind, seq)
      except LinkTimeout:
        # Nonblocking home probes retain a partial reserve prefix. Check
        # already readable primary duplicates before leaving this slot.
        if not (HOME_HUD and getattr(link.reserve, 'idle_probe', False)):
          break
        deferred.add(2)
      else:
        require(data is None and link.last_intake < seq and not link.reserve_done, 'Unsolicited idle response')
    if any(sock in ready for sock in sockets[1:]):
      if HOME_HUD:
        link.idle_stage = 'primary'
      drained = link.drain_idle(secret, kind, drain_until, deferred=deferred)
      primary += drained
      if not drained:
        break
    if deferred:
      break  # Do not renew a timed-out lane's allowance after its peer succeeded.
  return primary, link.reply_count-replies, link.receipts-receipts


def usb_stream(link, secret, planes, guard, *, balanced=False, bridge=False, reuse_motion=False, hash_outputs=False, bounded=False,
               journal=None, reference=None, candidate=False, middle=False, soak=False):
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.nexo_usb.inference import photo_frame
  period = 50000000
  prior = b''
  received = hashlib.sha256() if hash_outputs else None
  hidden = np.zeros(512, np.float32)
  times = {k: [] for k in ('encode', 'exchange', 'total')}
  sizes = []
  require(not bridge or balanced, 'Bridge requires motion blocks')
  count = usb_count(balanced, soak=soak)
  if bridge:
    trace = []
    initial_tx = tcp_retrans(link)
  require(not middle or (candidate and bounded and balanced and bridge and reuse_motion), 'Invalid middle stream')
  accelerated = middle and getattr(link, 'three_way', False)
  encoder = getattr(link, 'warm_encoder', None) if accelerated else None
  if encoder is not None:
    compressor = encoder.compressor
  elif balanced:
    import zstandard as zstd
    compressor = zstd.ZstdCompressor(level=1)
    if bounded:
      compressor = StripCompressor(compressor, request_mss(link))
    if middle:
      encoder = StreamEncoder(compressor)
  if accelerated:
    # Keep all pixel checks and CRCs. No level-16 re-encoding in the 50 ms slot.
    compressor.dense = None
    import resource
    # One fixed array instead of retaining a Python tuple and integer objects for every encode.
    if JETLINK_RENDERER:
      # Initial motion hint only. The encoder still checks every pixel and falls back on any mismatch.
      encoder.prediction[:] = [bytes((13, 7))]
    metrics = np.zeros((count+1, 9), dtype=np.int64)
    idle_responses = idle_receipts = 0
    link.pace_copy = panel_copy_slot
    link.reserve_arrivals = {}
    late_transport = []
    runqueue = {} if HOME_HUD else None
    queue_fd = getattr(link, 'queue_fd', None)
    windows = opening_windows(link)
    if HOME_HUD and link.split_first and link.intake:
      head_rows = home_opening_rows(windows)[0]
      encoder.short_head = head_rows == 104
      encoder.medium_head = head_rows == 124
    peak_gap = (0, 0)
  split = middle and link.split_first
  if split:
    # Allocate the Zstd workspace before timing, with no photo, history or inference state.
    compressor.fast.compress(bytes(RAW_SIZE))
    if accelerated and encoder.opening is None:
      encoder.prepare_opening()
  prediction = [] if reuse_motion else None
  scheduled = misses = skipped = cold = fallbacks = compact_frames = 0
  previous_reply = b''
  delta_frames = reply_bytes = idle_verified = 0
  peak_write = slow_probe = None
  image_digest = hashlib.sha256() if bounded else None
  if journal is not None:
    require(bounded and bridge and hash_outputs and len(reference) == (count+1 if candidate else 0), 'Missing original replies')
    journal.update(completed=0, matched=0 if candidate else None, misses=0, skipped=0, service_over_50ms=0, steady_ns=[])
  prefix = None
  photos = PanelFrames(planes) if accelerated else None
  previous_release = 0
  for i in range(count + 1):
    image = photos(i) if accelerated else photo_frame(planes, i)
    if bounded:
      image_digest.update(image)
    if accelerated and HOME_HUD:
      # Include waiting for dispatch at release. Split late wakes from guard contention.
      queue_start = home_runqueue_ns(queue_fd)
    if i:
      if accelerated:
        metrics[i, 6] = max(0, time.perf_counter_ns()-scheduled)
      if accelerated and i > 1:
        if HOME_HUD:
          primary, auxiliary, receipts = home_idle(link, secret, Msg.INFER_RESP, scheduled, previous_release, journal)
        else:
          primary, auxiliary, receipts = panel_idle(link, secret, Msg.INFER_RESP, scheduled)
        idle_verified += primary
        idle_responses += auxiliary
        idle_receipts += receipts
      elif bounded and link.pending:
        idle_verified += link.drain_idle(secret, Msg.INFER_RESP, scheduled)
      if accelerated and HOME_HUD:
        wait_entry = time.perf_counter_ns()
        home_wait(scheduled)
      else:
        left = scheduled - time.perf_counter_ns()
        if left > 0:
          time.sleep(left*1e-9)
    else:
      scheduled = time.perf_counter_ns()
    awake = time.perf_counter_ns()
    previous_release = scheduled
    if accelerated:
      before = resource.getrusage(resource.RUSAGE_THREAD)
      guard_cpu = time.thread_time_ns()
      if HOME_HUD:
        queue_wake = home_runqueue_ns(queue_fd) if queue_fd is not None else None
    checked = guard()
    if accelerated:
      if HOME_HUD:
        queue_guard = home_runqueue_ns(queue_fd) if queue_fd is not None else None
      guard_cpu = time.thread_time_ns()-guard_cpu
    start = time.perf_counter_ns()
    if accelerated:
      guard_switches = resource.getrusage(resource.RUSAGE_THREAD).ru_nivcsw
      cpu_start = time.thread_time_ns()
    packed = usb_controls(i, hidden)
    if split and not i:
      image_bytes = memoryview(np.ascontiguousarray(image)).cast('B').toreadonly()
      payload = encoder.initial(image_bytes, bridge_state(packed), pipeline=link.intake, three_way=link.three_way)
      if HOME_HUD and accelerated and isinstance(payload, OpeningBlocks):
        payload.release_ns = scheduled
      reflected = isinstance(payload, OpeningBlocks) or payload[0] == 7
    elif bounded and i:
      # Retain the previous pair through the overlap check. Only overwrite the older buffer.
      image_bytes = memoryview(np.ascontiguousarray(image)).cast('B').toreadonly()
      state = bridge_state(packed)
      payload = encoder.encode(image_bytes, prior, state) if encoder else motion_encode(image_bytes, prior, compressor, prediction, strips=True, state=state)
    else:
      image_bytes = image.tobytes()
      raw = image_bytes + (bridge_state(packed) if bridge else packed.tobytes())
      if encoder:
        payload = encoder.initial(raw)
        reflected = payload[0] == 7
      else:
        payload = motion_encode(raw, prior, compressor, prediction, strips=bounded) if balanced else usb_encode(raw, prior)
    if accelerated and HOME_HUD:
      queue_send = home_runqueue_ns(queue_fd) if queue_fd is not None else None
    sent = time.perf_counter_ns()
    if accelerated:
      encode_cpu = time.thread_time_ns()-cpu_start
      metrics[i, 7:] = (guard_switches-before.ru_nivcsw, resource.getrusage(resource.RUSAGE_THREAD).ru_nivcsw-guard_switches)
    if journal is not None:
      journal['in_flight'] = dict(frame=i, wake_ms=round((awake-scheduled)*1e-6, 6), guard_ms=round((start-awake)*1e-6, 6),
                                  encode_ms=round((sent-start)*1e-6, 6), request_payload_bytes=None if isinstance(payload, OpeningBlocks) else len(payload))
    if bounded:
      evidence = journal['in_flight'] if accelerated and journal is not None else None
      try:
        send_start = (sent, cpu_start+encode_cpu, queue_send) if HOME_HUD and evidence is not None else None
        written, response = bounded_exchange(link, secret, i+1, payload, scheduled, evidence=evidence, send_start=send_start)
      except (ValueError, OSError, RuntimeError):
        if evidence is not None:
          after = resource.getrusage(resource.RUSAGE_THREAD)
          stopped = evidence.pop('stopped_ns', None)
          if stopped is not None:
            # Do not spend the stop margin waiting for an optional diagnostic.
            link.fault_until_ns = scheduled+OUTAGE_MS*1_000_000-HOME_ABORT_RESERVE_NS
            split_at_error = home_queue_split(queue_start, queue_send, evidence.pop('stopped_queue_ns', None), guarded=queue_guard, awake=queue_wake)
            if split_at_error:
              evidence.update(idle_to_send_runqueue_ns=split_at_error['idle_to_send_ns'],
                              send_to_abort_runqueue_ns=split_at_error['send_to_reply_ns'])
              if 'guard_to_send_ns' in split_at_error:
                evidence['guard_to_send_runqueue_ns'] = split_at_error['guard_to_send_ns']
              if 'idle_to_wake_ns' in split_at_error:
                evidence['idle_to_wake_runqueue_ns'] = split_at_error['idle_to_wake_ns']
                evidence['wake_to_guard_runqueue_ns'] = split_at_error['wake_to_guard_ns']
          evidence.update(exchange_wall_ns=(stopped if stopped is not None else time.perf_counter_ns())-sent,
                          exchange_cpu_ns=(evidence.pop('stopped_cpu_ns') if stopped is not None else time.thread_time_ns())-cpu_start-encode_cpu,
                          frame_voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,
                          frame_involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)
        raise
      if accelerated and i:
        peak_gap = max(peak_gap, (link.copy_gap_ns, i))
    else:
      usb_send(link, secret, Msg.INFER_REQ, i+1, payload)
      written = time.perf_counter_ns()
      response = usb_receive(link, secret, Msg.INFER_RESP, i+1, 5164 if bridge else 2576*4)
    if bridge:
      if bounded and i:
        reply_bytes += 2*len(response)
        if candidate and len(response) < 5164:
          response = restore_reply_delta(response, previous_reply)
          delta_frames += 1
      values, service, remote_tx = bridge_values(response)
      if candidate:
        previous_reply = response[12:]
      if received is not None:
        received.update(response[12:])
      local_tx = tcp_retrans(link)-initial_tx
    else:
      values = np.frombuffer(response, np.float32)
      require(values.shape == (2576,) and np.isfinite(values).all(), 'Invalid USB inference')
    if journal is not None:
      # Compare the reconstructed output independently before advancing the Comma history.
      if candidate:
        observed = home_output_token(i, previous_reply) if HOME_HUD else previous_reply
        require(observed == reference[i], f'Original output drift at frame {i}')
      else:
        reference.append(response[12:])
    hidden = values[1064:1576].copy()
    prior = image_bytes
    end = time.perf_counter_ns()
    if accelerated:
      after = resource.getrusage(resource.RUSAGE_THREAD)
      if HOME_HUD and (not i or end-scheduled >= 45_000_000):
        queue_end = home_runqueue_ns(queue_fd)
        total = queue_end-queue_start if queue_start is not None and queue_end is not None and queue_end > queue_start else None
        # The receive interval includes remote service. It is not a USB-only measurement.
        reply_ns = evidence.get('reply_ns') if evidence is not None else None
        cost = evidence.get('write_cost') if evidence is not None else None
        split_queue = home_queue_split(queue_start, queue_send, queue_end, guarded=queue_guard, awake=queue_wake)
        if split_queue and i and 'idle_to_wake_ns' in split_queue:
          # Partition wake latency only. Scheduler counters can overlap both intervals.
          split_queue['wait_entry_late_ns'] = max(0, wait_entry-scheduled)
          split_queue['final_wake_late_ns'] = awake-max(wait_entry, scheduled)
        if split_queue and evidence is not None:
          arrival = evidence.get('arrived_queue_ns')
          if arrival is not None and queue_send <= arrival <= queue_end:
            split_queue.update(send_to_arrival_ns=arrival-queue_send, finish_ns=queue_end-arrival)
        runqueue[i] = (total, split_queue, reply_ns, cost)
        if journal is not None and (not i or end-scheduled > journal.get('peak_steady_ns', 0)):
          if i:
            journal['peak_steady_ns'] = end-scheduled
          journal['tight_steady' if i else 'opening'] = dict(
            frame=i, total_ns=end-scheduled, wake_ns=awake-scheduled, guard_ns=start-awake, guard_cpu_ns=guard_cpu,
            encode_ns=sent-start, encode_cpu_ns=encode_cpu, service_ns=service, exchange_ns=end-sent,
            send_ns=written-sent, runqueue_split=split_queue, write_cost=cost)
      if i == 6000 and received is not None:
        prefix = received.copy().hexdigest()
      metrics[i, :6] = (guard_cpu, checked or 0, encode_cpu, len(payload) if i else 0,
                        after.ru_nvcsw-before.ru_nvcsw, after.ru_nivcsw-before.ru_nivcsw)
    if bounded:
      require(end-scheduled <= OUTAGE_MS*1000000, f'USB frame {i} expired during decode')
    if bridge:
      trace.append((awake-scheduled, start-awake, written-sent, service, end-sent, end-scheduled, local_tx, remote_tx))
    if accelerated and i and end-scheduled > period:
      # Bounded even when every frame is late. Take socket snapshots only on misses.
      if len(late_transport) < 16 or end-scheduled > late_transport[-1]['total_ns']:
        event = dict(send_evidence(link, i), total_ns=end-scheduled, copy_gap_ns=link.copy_gap_ns,
                     request_bytes=len(payload), primary_after_reply=tcp_outage(link))
        late_transport.append(event)
        late_transport.sort(key=lambda row: -row['total_ns'])
        del late_transport[16:]
    if journal is not None:
      if i and (peak_write is None or written-sent > peak_write['pair_ns']):
        peak_write = dict(send_evidence(link, i), pair_ns=written-sent, total_ns=end-scheduled,
                          service_ns=service, comma_retrans=local_tx-trace[-2][6])
        if HOME_HUD and accelerated and evidence is not None:
          peak_write['write_cost'] = evidence['write_cost']
          journal['peak_pair_write'] = peak_write
      if i and link.last_probe and 'stalls' in link.last_probe and (slow_probe is None or end-scheduled > slow_probe['total_ns']):
        slow_probe = dict(link.last_probe, total_ns=end-scheduled, service_ns=service)
        journal['slow_probe'] = slow_probe
      journal.pop('in_flight')
      journal.update(completed=i+1, matched=i+1 if candidate else None, last_frame=i,
                     last_total_ms=round((end-scheduled)*1e-6, 6), last_service_ms=round(service*1e-6, 6))
      if HOME_HUD and accelerated and encoder:
        journal['native_packed_frames'] = encoder.packed_hits
        journal['native_steady_crc_frames'] = encoder.hits if encoder.image_crc is not None else 0
      if not i:
        journal['first_ms'] = journal['last_total_ms']
    if not i:
      if split:
        first_lanes = link.last_send['first_lanes']
        if HOME_HUD and accelerated and reflected:
          first_writes = link.last_send['opening_write_ns']
          if journal is not None:
            journal.update(opening_luma_rows=home_opening_rows(windows), opening_write_ns=first_writes)
        tail_ns = link.last_send['tail_encode_ns']
        first_encode_ms = round((sent-start+tail_ns)*1e-6, 6)
      first_size = link.last_send['bytes_written']
      first_end = end
      cold = end-scheduled
      scheduled = end + period
      continue
    fallbacks += payload[0] == 0
    compact_frames += payload[0] == 6
    sizes.append(link.last_send['bytes_written'])
    for k, interval in (('encode', sent-start), ('exchange', end-sent), ('total', end-scheduled)):
      times[k].append(interval*1e-6)
    scheduled += period
    if end > scheduled:
      misses += 1
      lost = (end-scheduled+period-1)//period
      skipped += lost
      scheduled += lost*period
    if journal is not None:
      if count == SOAK_FRAMES and i % 600 == 0:
        status = f'candidate {i}/{count} misses={misses} skipped={skipped}' if candidate else f'CPU reference {i}/{count} (accuracy only)'
        print(f'NEXO {status}', file=sys.stderr, flush=True)
      journal.update(misses=misses, skipped=skipped)
      journal['steady_ns'].append((trace[-1][5], service))
      journal['service_over_50ms'] += int(service > period)
  guard()
  result = dict(first_ms=round(cold*1e-6, 6), first_missed=cold > period, misses=misses, skipped=skipped,
                request_bytes=timing_summary(sizes, count=count),
                ms={k: timing_summary(v, count=count) for k, v in times.items()})
  if accelerated:
    result['peak_encodes'] = [dict(frame=i+1, payload_bytes=int(metrics[i+1, 3]), wall_ms=times['encode'][i],
                                   thread_ms=int(metrics[i+1, 2])*1e-6)
                              for i in sorted(range(count), key=times['encode'].__getitem__, reverse=True)[:5]]
    result['intake_retries'] = link.intake_retries
    result['peak_copy_gap'] = dict(ns=peak_gap[0], frame=peak_gap[1])
  if encoder:
    result.update(verified_predictions=encoder.hits, reflected_first=reflected)
    if HOME_HUD and accelerated:
      result['native_packed_frames'] = encoder.packed_hits
      result['native_steady_crc_frames'] = encoder.hits if encoder.image_crc is not None else 0
    if split:
      result.update(first_lanes=first_lanes, first_encode_ms=first_encode_ms)
      if HOME_HUD and accelerated and reflected:
        result.update(opening_luma_rows=home_opening_rows(windows), opening_write_ns=first_writes)
      if link.intake:
        result.update(tail_encode_ms=round(tail_ns*1e-6, 6), steady_elapsed_s=round((end-first_end)*1e-9, 6))
  if balanced:
    worst = int(np.argmax(times['total']))
    result.update(first_request_bytes=first_size, steady_raw=fallbacks, p99_ms=round(float(np.percentile(times['total'], 99)), 6),
                  worst_steady_frame=worst+1, worst_ms={k: round(v[worst], 6) for k, v in times.items()})
  if bridge:
    if bounded:
      # Flushing outstanding dual copies and reading the receipt share one outage budget.
      _, receipt = bounded_exchange(link, secret, count+2, b'end', time.perf_counter_ns())
    else:
      usb_send(link, secret, Msg.INFER_REQ, count+2, b'end')
      receipt = usb_receive(link, secret, Msg.INFER_RESP, count+2, 4)
    require(len(receipt) == 4, 'Invalid bridge receipt')
    if received is not None:
      result['received_sha256'] = received.hexdigest()
    result['trace'] = bridge_trace(trace, int.from_bytes(receipt, 'little'), worst)
    if accelerated:
      result.update(idle_reserve_replies=idle_responses, idle_intake_receipts=idle_receipts)
      if prefix is not None:
        result['prefix_6001_sha256'] = prefix
      result['panel_timing'] = panel_observations(trace, metrics, windows, first_lanes, int.from_bytes(receipt, 'little'))
      if HOME_HUD:
        result['recv_into'] = home_read_counts(link)
        for slot in result['panel_timing']['slots'] + result['panel_timing']['tight_slots']:
          slot['idle_through_reply_runqueue_ns'], slot['runqueue_split'], reply_ns, cost = runqueue[slot['frame']]
          if cost is not None:
            slot['write_cost'] = cost
          if reply_ns is not None:
            slot['reply_ns'] = reply_ns
            slot['finish_ns'] = slot['exchange_ns']-slot['send_ns']-reply_ns
          slot['sender_gaps_ns'] = home_sender_gaps(slot)
      for slot, event in zip(result['panel_timing']['slots'][1:], late_transport, strict=True):
        require(event['frame'] == slot['frame'] and event['total_ns'] == slot['total_ns'], 'Changed late frame')
        slot['transport'] = event
    if bounded:
      # Each duration is local to one device. No synchronized clocks required.
      residual = [(total-service)*1e-6 for _, _, _, service, _, total, _, _ in trace[1:]]
      result['outside_service_total_ms'] = timing_summary(residual, count=count)
      result['service_over_50ms'] = sum(row[3] > period for row in trace[1:])
      if link.duplex:
        result['slow_reserve_replies'] = reply_evidence(link, trace)
      result['request_volume'] = request_volume(link, sizes)
      result['image_sha256'] = image_digest.hexdigest()
      result['request_volume']['with_reserve_bytes'] = sum(sizes) + link.rescue_bytes
      if slow_probe:
        result['slow_probe'] = slow_probe
      if peak_write is not None:
        # Jetson samples before each reply. Its next sample (or the final receipt) covers this response.
        frame = peak_write['frame']
        following = trace[frame+1][-1] if frame < count else int.from_bytes(receipt, 'little')
        peak_write['jetson_retrans'] = following-trace[frame][-1]
        result['peak_pair_write'] = peak_write
      result['idle_verified_replies'] = idle_verified
      result['request_volume'].update(target_mss=compressor.target, compact_retries=compressor.retries,
                                      fitted_frames=compressor.fitted, paired_bytes_saved=2*compressor.saved)
      result['compact_frames'] = compact_frames
      result.update(delta_replies=delta_frames, paired_reply_payload_bytes=reply_bytes)
    if hasattr(link, 'paired_receive'):
      result['response_pair'] = link.summary()
  return result


def reply_evidence(link, trace):
  """Join authenticated reserve frame numbers to client timings, even after a late duplicate."""
  require(len(link.reply_frames) == link.reply_count and sum(link.reply_frames.values()) == link.rescue_first,
          'Incomplete reply history')
  events = []
  for frame, first in link.reply_frames.items():
    require(1 <= frame < len(trace), 'Invalid reply history')
    service, total = trace[frame][3], trace[frame][5]
    events.append(dict(frame=frame, first=first, service_ms=round(service*1e-6, 6),
                       total_ms=round(total*1e-6, 6), missed=total > 50_000_000))
    if frame in getattr(link, 'reserve_arrivals', {}):
      events[-1]['reserve_after_request_ms'] = link.reserve_arrivals[frame]
  return sorted(events, key=lambda row: -row['total_ms'])[:3]


def gadget_counts():
  """Read outside timed inference. These counters include other traffic on usb0."""
  from openpilot.tools.nexo_usb import probe
  counts = {}
  for key in ('tx_dropped', 'rx_dropped', 'tx_errors', 'rx_errors'):
    value = probe.read(probe.NET / 'usb0/statistics' / key)
    if value and value.isdecimal():
      counts[key] = int(value)
  try:
    counts.update(probe.uether_stats())
  except (OSError, RuntimeError, ValueError):
    pass
  return counts


def gadget_delta(before, after):
  return {k: after[k]-before[k] if k in after and k in before and after[k] >= before[k] else None
          for k in ('tx_dropped', 'rx_dropped', 'tx_errors', 'rx_errors', 'tx_pkts_rcvd', 'tx_throttle')}


def usb_exchange(peer, planes, timeout, *, balanced=False, bridge=False, paired=False, spaced=False, native=False, folded=False,
                 tuned=False, stem=False, late_gpu=False, policy_gpu=False, front_gpu=False, bundle=False, middle=False, fused=False, soak=False, panel=False):
  from contextlib import ExitStack
  paths = SPACED_PATHS if spaced else PAIRED_PATHS if paired else BRIDGE_PATHS if bridge else BALANCED_PATHS if balanced else USB_PATHS
  if native:
    require(spaced and paired and bridge and balanced, 'Native USB requires guarded paired streams')
    paths = TUNED_PATHS if tuned else FOLDED_PATHS if folded else NATIVE_PATHS
  import socket
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  from openpilot.tools.nexo_usb import probe
  deadline = time.monotonic() + timeout
  index = socket.if_nametoindex('usb0')
  def check():
    if panel:
      start = time.perf_counter_ns()
    probe.guard()
    if panel:
      elapsed = time.perf_counter_ns()-start
    require(time.monotonic() < deadline and socket.if_nametoindex('usb0') == index, 'USB deadline or interface changed')
    return elapsed if panel else None
  # Retain probe.guard at setup, warm-up and every control-plane check.
  frame_check = home_frame_guard(probe, index, deadline) if panel and HOME_HUD else check
  timings = {}
  reference = []
  seed = prepared = hello = None
  selection = {}
  line = bytearray()
  while True:
    check()
    if not select.select([peer.stdout], [], [], .05)[0]:
      continue
    chunk = os.read(peer.stdout.fileno(), 8192)
    require(chunk and len(line)+len(chunk) < 65536, 'Missing or excessive SSH reply')
    line.extend(chunk)
    if b'\n' not in line:
      continue
    if panel and HOME_HUD and line.startswith((b'NEXO_TX1 ', b'NEXO_STOP1 ', b'NEXO_MON1 ')):
      # Even a late failure on the final receipt must veto the entire run.
      fault = home_reply_failure(peer, check, 0, line)
      require(fault is not None, 'Invalid Jetson write fault')
      if 'reason' in fault:
        return dict(status='aborted', phase='jetson_worker', error='Jetson worker stopped',
                    jetson_stop=fault, sample_20hz_exact=False)
      return dict(status='aborted', phase='jetson_send', error='Jetson reply write failed',
                  jetson_write_failure=fault, sample_20hz_exact=False)
    require(line.count(b'\n') == 1 and line.endswith(b'\n'), 'Unexpected SSH data')
    if line.startswith(b'{'):
      result = json.loads(line)
      require(peer.wait(timeout=5) == 0, 'SSH controller failed')
      check()
      if result.get('status') == 'aborted':
        return result
      require(len(timings) == len(paths), 'Incomplete USB trial')
      if native:
        if tuned:
          proof = result['paths']['native_tuned']['screen']
          require(all(selection[k] == proof[k] for k in ('scores', 'rematch', 'schedule_index')), 'Changed schedule evidence')
        if panel:
          evidence = result['paths']['native_control'].get('recovery')
          require(verify_recovery(evidence, reference), 'Isolated recovery exceeded 700ms')
          evidence['before_700ms'] = True
        return verify_native_usb(result, timings, folded=folded, tuned=tuned, stem=stem, late_gpu=late_gpu,
                                 policy_gpu=policy_gpu, front_gpu=front_gpu, bundle=bundle, middle=middle, fused=fused, soak=soak, panel=panel)
      return verify_usb(result, timings, balanced=balanced, bridge=bridge, paired=paired, spaced=spaced)
    parts = line.split()
    line.clear()
    candidate = tuned and len(timings) == 1
    require(len(parts) == (5 if candidate else 4) and parts[0] == b'NEXO1' and len(timings) < len(paths), 'Unexpected SSH handshake')
    setup = panel and not candidate
    key = ('panel_seed' if seed is None else 'panel_reference') if setup else paths[len(timings)]
    require(parts[1] == key.encode() and parts[2].isdigit() and len(parts[2]) <= 5
            and len(parts[3]) == 64 and all(v in b'0123456789abcdef' for v in parts[3]), 'Invalid USB handshake')
    port, secret = int(parts[2]), bytes.fromhex(parts[3].decode())
    require(1024 <= port <= 65535 and port not in (ncm.PORT, 7000), 'Unexpected USB test port')
    if candidate:
      selection = read_schedule(parts[4], stem=stem)
      label = 'CUDA stem + policy + CPU' if policy_gpu else 'CUDA stem + 8 projections + CPU' if late_gpu else 'CUDA stem + CPU' if stem else 'CPU'
      if front_gpu:
        label = 'CUDA front + 6+2 residuals + policy + CPU' if bundle else 'CUDA front + policy + CPU'
      if fused:
        label = 'CUDA front + middle + fused late + policy + CPU'
      elif middle:
        label = 'CUDA front + middle + 6+2 residuals + policy + CPU'
      print(f'NEXO {label}: {json.dumps(selection)}', file=sys.stderr, flush=True)
    probe.require_usb_route('usb0')
    label = key if setup else f'{key} (1 + {usb_count(balanced, soak=soak)})'
    print(f'NEXO USB: {label}', file=sys.stderr, flush=True)
    dual = spaced or (paired and key in DUAL_PATHS)
    with ExitStack() as sockets:
      if panel and candidate:
        sockets.enter_context(panel_gc_window())
      peers = {}
      connections = 1 if setup else 3 if tuned else 2 if dual else 1
      for _ in range(connections):
        sock = sockets.enter_context(socket.socket())
        sock.settimeout(3)
        sock.bind((probe.COMMA, 0))
        sock.connect((probe.JETSON, port))
        require(sock.getsockname()[0] == probe.COMMA and sock.getpeername() == (probe.JETSON, port), 'USB endpoints changed')
        peers[sock.getsockname()[1]] = bench_tcp(sock) if panel else ncm.JetlinkNcmTcpTransport(sock)
      links = [peers[k] for k in sorted(peers)]
      require(len(links) == connections, 'Missing USB connection')
      if setup:
        check()
        if seed is None:
          if HOME_HUD and HOME_BULK:
            try:
              hello = bulk_hello(links[0], secret, check)
            except (OSError, ValueError, RuntimeError) as exc:
              return failure(exc, 'bulk_challenge')
            print(f'NEXO dedicated Bulk round trip confirmed {hello}', file=sys.stderr, flush=True)
          seed = panel_seed(links[0], secret, planes, check=check)
          if HOME_HUD and not HOME_BULK:
            prepared = prepare_home_codec(check)
          print('NEXO seed confirmed, awaiting Jetson CPU reference (no timed USB requests)', file=sys.stderr, flush=True)
        else:
          if HOME_HUD:
            try:
              timings['native_control'] = receive_home_reference(links[0], secret, seed, reference, check)
            except (OSError, ValueError, RuntimeError) as exc:
              return failure(exc, 'panel_reference_transfer')
          else:
            timings['native_control'] = receive_reference(links[0], secret, seed, reference, check)
          checks = len(timings['native_control']['recovery']['elapsed_ms'])
          label = 'reference index' if HOME_HUD else 'reference bytes'
          print(f'NEXO verified {label}: {len(reference)} frames, {checks} recovery checks', file=sys.stderr, flush=True)
        check()
        probe.require_usb_route('usb0')
        continue
      reserve = links[2] if tuned else None
      link = PairedUSB(links[:2], usb_count(True, soak=soak), reserve=reserve,
                        duplex=tuned, **PairedUSB.options(key, spaced, request=True, immediate=panel)) if dual else links[0]
      probe.require_usb_route('usb0')
      if spaced:
        before = gadget_counts()
      if middle and candidate:
        link.split_first = fused
        link.intake = soak
        link.three_way = panel
        link.REQUEST_SILENCE_MS = FUSED_SILENCE_MS if fused else MIDDLE_SILENCE_MS
      journal = {} if tuned else None
      try:
        if panel:
          journal['phase'] = 'panel_warmup'
          if HOME_HUD:
            check()
            journal['comma_sender'] = home_sender_status()
            if not HOME_BULK:
              sockets.enter_context(home_sender_window(journal['comma_sender']))
              link.queue_fd = home_reply_fd(sockets)
          if HOME_HUD and HOME_BULK:
            require(hello is not None, 'Missing bulk challenge')
            journal['bulk_hello'] = hello
            if 'agnos_owner' in hello:
              evidence = journal['ncm_monitor'] = {}
              # Start the monitor before the temporary sender boost so the
              # background reader does not inherit the frame worker's nice.
              with home_bulk_monitor(hello['agnos_owner'], frame_check, evidence) as monitored, home_sender_window(journal['comma_sender']):
                timings[key] = bulk_stream(links[0], secret, planes, monitored, reference, journal)
              timings[key]['ncm_monitor'] = evidence
            else:
              with home_sender_window(journal['comma_sender']):
                timings[key] = bulk_stream(links[0], secret, planes, frame_check, reference, journal)
            timings[key]['bulk_hello'] = hello
            timings[key].update(comma_sender=journal['comma_sender'], usb0_delta=gadget_delta(before, gadget_counts()))
            probe.require_usb_route('usb0')
            continue
          warm = warm_candidate(link, secret, check, prepared=prepared)
          print(f'NEXO USB warm-up: {PANEL_WARMUPS} zero resets, max={max(warm["roundtrip_ms"]):.2f} ms', file=sys.stderr, flush=True)
          journal.update(phase='measured', warmup=warm)
        timings[key] = usb_stream(link, secret, planes, frame_check, balanced=balanced, bridge=bridge, reuse_motion=paired, hash_outputs=native,
                                  bounded=tuned, journal=journal, reference=reference, candidate=candidate,
                                  **({'middle': True} if middle and candidate else {}), **({'soak': True} if soak else {}))
        if panel:
          timings[key]['warmup'] = warm
          if HOME_HUD:
            timings[key]['comma_sender'] = journal['comma_sender']
        if spaced:
          timings[key]['usb0_delta'] = gadget_delta(before, gadget_counts())
      except (ValueError, OSError, RuntimeError) as exc:
        if tuned:
          failed = failure(exc, 'comma')
          failed['error'] = f"{key}: {failed['error']}"
          journal.update(tcp_info=tcp_outage(link), usb0_delta=gadget_delta(before, gadget_counts()))
          if 'in_flight' in journal:
            journal['in_flight']['request_write'] = send_evidence(link, journal['in_flight']['frame'])
          if panel and HOME_HUD and hasattr(link, 'fault_until_ns'):
            last_sent = journal.get('idle_failure', {}).get('last_sent', journal.get('in_flight', {}).get('frame'))
            if not HOME_BULK:
              journal['ncm_close'] = home_tcp_close(link)
            fault = home_reply_failure(peer, check, link.fault_until_ns, last_sent=last_sent)
            if fault is None:
              journal['stop_evidence'] = 'not_received'
            if fault is not None:
              journal['jetson_stop' if 'reason' in fault else 'jetson_write_failure'] = fault
          rows = journal.pop('steady_ns', [])
          if rows:
            journal['steady_ms'] = {k: timing_summary([r[j]*1e-6 for r in rows], count=len(rows))
                                    for j, k in enumerate(('total', 'service'))}
          return dict(failed, partial=dict(path=key, selection=selection, completed_paths=timings, current=journal),
                      sample_20hz_exact=False)
        if isinstance(exc, OSError):
          raise RuntimeError(f'USB exchange failed for {key}: {type(exc).__name__}') from exc
        raise
    probe.require_usb_route('usb0')


def verify_usb_timing(k, path, data, count, *, balanced, bridge, paired, spaced, immediate=False):
  for values in (path['service_ms'], data['request_bytes'], *data['ms'].values()):
    require(len(values) == 3 and all(valid_peak(v) for v in values) and 0 < values[0] <= values[1] <= values[2],
            'Invalid USB timing')
  require(set(data['ms']) == {'encode', 'exchange', 'total'} and valid_peak(data['first_ms']) and data['first_ms'] > 0
          and (data['first_ms'] > 50) is data['first_missed'] and data['request_bytes'][2] <= RAW_SIZE+70
          and type(data['misses']) is int and type(data['skipped']) is int and 0 <= data['misses'] <= count and data['skipped'] >= data['misses']
          and (data['ms']['total'][2] > 50) == bool(data['misses']) == bool(data['skipped']), 'Invalid USB deadlines')
  if balanced:
    worst = data['worst_ms']
    lanes = data.get('first_lanes')
    overhead = 200 if isinstance(lanes, list) and len(lanes) == 3 else 135 if 'first_lanes' in data else 70
    require(0 < data['first_request_bytes'] <= RAW_SIZE+overhead and 0 <= data['steady_raw'] <= count
            and 1 <= data['worst_steady_frame'] <= count and data['ms']['total'][1] <= data['p99_ms'] <= data['ms']['total'][2]
            and worst['total'] == data['ms']['total'][2] and 0 < worst['encode'] + worst['exchange'] <= worst['total']+.000002,
            'Invalid balanced timing')
  if bridge:
    trace = data['trace']
    require(trace['first']['total_ms'] == data['first_ms'] and trace['worst']['frame'] == data['worst_steady_frame']
            and trace['worst']['total_ms'] == data['worst_ms']['total'] and len(trace['slowest']) == min(data['misses'], 3)
            and 0 <= trace['late_with_retrans'] <= data['misses'] and 0 <= trace['late_outside_service_50ms'] <= data['misses'],
            'Invalid bridge timing')
  if spaced or (paired and k in DUAL_PATHS):
    # Pair names describe receives. Send pacing and TCP counters belong to the opposite direction.
    for request, stats in ((False, path['request_pair']), (True, data['response_pair'])):
      require(stats['copies_verified'] == count and 1 <= stats['max_pending'] <= 20
              and 0 <= stats['secondary_first'] <= count, 'Incomplete paired trace')
      if spaced:
        if request and immediate and k == 'native_tuned':
          gap = data.get('peak_copy_gap')
          require('copy_wait_range_ms' not in stats and isinstance(gap, dict)
                  and type(gap.get('ns')) is int and 0 <= gap['ns'] <= OUTAGE_MS*1000000
                  and type(gap.get('frame')) is int and 1 <= gap['frame'] <= count, 'Invalid immediate copy evidence')
        elif request and k in TUNED_PATHS:
          low, high = stats.get('copy_wait_range_ms', (None, None))
          require(valid_peak(low) and valid_peak(high) and COPY_GAP_MS <= low <= high <= OUTAGE_MS, 'Invalid request spacing')
        lanes, both = stats['lane_retrans'], stats['both_retrans_intervals']
        require(stats['gap_ms'] == PairedUSB.options(k, spaced, request=request, immediate=immediate)['gap_ms'] and len(lanes) == 2
                and all(type(n) is int and n >= 0 for n in lanes) and type(both) is int and 0 <= both <= min(*lanes, count+1),
                'Invalid paired retransmissions')
    require(data['request_bytes'][2] <= 2*(8192+70), 'Unbounded paired traffic')


def verify_screen(path, count):
  screen = path['screen']
  fixed, photo, drift = (screen[name] for name in ('fixed_exact', 'photo_exact', 'first_byte_drift'))
  require(all(type(n) is int for n in (fixed, photo, drift)) and 0 <= fixed <= 24 and 0 <= photo <= 24
          and (fixed == 24 or not photo) and 0 <= drift <= count+1 and not any(path['static_original'])
          and (not path['original'][0] or 0 < drift <= path['original_first']), 'Invalid native replay')
  if fixed == photo == 24:
    stages = screen['stages_ms']
    require(screen['selected'] == 'arm_chain' and len(stages) == len(ARM_CHAIN) and
            all(len(t) == 3 and all(valid_peak(v) for v in t) and 0 < t[0] <= t[1] <= t[2] for t in stages), 'Invalid stage timing')
  else:
    require(screen['selected'] == 'native2' and 'stages_ms' not in screen, 'Rejected ARM chain used')


def verify_usb(result, timings, *, balanced=False, bridge=False, paired=False, spaced=False):
  count = usb_count(balanced)
  paths, prefix, capacity = (BALANCED_PATHS, BALANCED_SHA, BALANCED_BYTES) if balanced else (USB_PATHS, STAGE_SHA, STAGE_BYTES)
  if bridge:
    require(balanced, 'Missing bridge length')
    paths, prefix, capacity = BRIDGE_PATHS, BRIDGE_SHA, BRIDGE_BYTES
  if paired:
    require(bridge, 'Missing paired control')
    paths, prefix, capacity = PAIRED_PATHS, PAIRED_SHA, PAIRED_BYTES
  if spaced:
    require(paired, 'Spacing requires paired control')
    paths = SPACED_PATHS
  pin = result.get('plan_sha256')
  require(isinstance(pin, str) and len(pin) == 64 and all(c in '0123456789abcdef' for c in pin)
          and result.get('status') == 'usb_measured' and result.get('frames') == count+1 and result.get('cases') == 24
          and result.get('period_ms') == 50
          and result.get('prefix_sha256') == prefix and result.get('mapped_bytes') == capacity
          and result.get('engine_built') is True and result.get('numerical_equivalence_verified') is False
          and result.get('cpu_control_identical') is True and set(timings) == set(result['paths']) == set(paths),
          'Missing USB controls')
  for k, path in result['paths'].items():
    for name in ('original', 'wide'):
      check_layer_row(path['static_' + name], cases=24)
      check_layer_row(path[name], cases=count+1)
      first = path.get(name + '_first', 0)
      require(type(first) is int and 0 <= first <= count+1 and bool(first) == bool(path[name][0]), 'Invalid USB drift')
      if balanced:
        window = path[name + '_first_window']
        require(type(window) is int and 0 <= window <= min(path[name][0], (FRAMES+1)*2576)
                and bool(window) == (0 < first <= FRAMES+1), 'Invalid comparison window')
    if balanced and k == 'native2':
      check_layer_row(path['same_input_4t'], cases=count+1)
    data = timings[k]
    verify_usb_timing(k, path, data, count, balanced=balanced, bridge=bridge, paired=paired, spaced=spaced)
    if spaced and k == 'native_screened':
      verify_screen(path, count)
    if paired and k == ('view_spaced' if spaced else 'view_pair'):
      require(path.get('same_outputs') is True, 'Missing paired parity')
    if paired and k == 'native_checked':
      scores, chosen = path['profile_scores'], path['profile_index']
      require(len(scores) == len(NATIVE_PROFILES) and type(chosen) is int and 0 <= chosen < len(scores)
              and all(type(n) is int and -1 <= n <= 24 and valid_peak(ms) and (ms > 0) == (n == 24) for n, ms in scores)
              and scores[0][0] == 24 and chosen == min((i for i, (n, _) in enumerate(scores) if n == 24), key=lambda i: scores[i][1])
              and not any(path['static_original']), 'Invalid native selection')
      path['selected_profile'] = NATIVE_PROFILES[chosen]
    path['usb'] = data
  if paired:
    result['spaced_minus_immediate' if spaced else 'paired_minus_single'] = paired_comparison(result['paths'], spaced=spaced)
  return result


def paired_comparison(paths, *, spaced=False):
  single, dual = (paths['view_pair'], paths['view_spaced']) if spaced else (paths['view'], paths['view_pair'])
  for k in ('original', 'wide', 'static_original', 'static_wide', 'original_first_window', 'wide_first_window'):
    require(single[k] == dual[k], 'Inconsistent paired accuracy')
  for row in paths.values():
    u = row['usb']
    if spaced and 'screen' in row:
      row['sample_byte_identical'] = row['screen']['first_byte_drift'] == 0
    row['sample_checks'] = dict(original_within_limit=row['original'][0] == row['static_original'][0] == 0,
                                steady_deadlines_met=u['misses'] == u['skipped'] == 0, first_deadline_met=not u['first_missed'])
  return timing_delta(single['usb'], dual['usb'])


def timing_delta(a, b):
  return dict(misses_delta=b['misses']-a['misses'], skipped_delta=b['skipped']-a['skipped'],
              p99_delta_ms=round(b['p99_ms']-a['p99_ms'], 6), max_delta_ms=round(b['ms']['total'][2]-a['ms']['total'][2], 6),
              request_median_delta_bytes=b['request_bytes'][0]-a['request_bytes'][0])


def verify_cadence(result):
  require(isinstance(result, dict) and result.get('status') in ('cadence_measured', 'aborted'), 'Invalid cadence report')
  if result['status'] == 'aborted':
    return result
  pin = result['plan_sha256']
  require(result['cases'] == 24 and result['frames'] == FRAMES and result['period_ms'] == 50
          and result['mapped_bytes'] == 2363392 and set(result['paths']) == set(STAGE_TAILS)
          and result['prefix_sha256'] == STAGE_SHA and isinstance(pin, str) and len(pin) == 64
          and all(c in '0123456789abcdef' for c in pin) and result['engine_built'] is True
          and result['replay_identical'] is True and result['cpu_control_identical'] is True
          and result['numerical_equivalence_verified'] is False, 'Missing cadence controls')
  for row in result['paths'].values():
    seq = row['sequence']
    for name in ('original', 'wide'):
      check_layer_row(row[name], cases=24)
      check_layer_row(seq[name][:-1], cases=FRAMES)
      first = seq[name][-1]
      require(type(first) is int and 0 <= first <= FRAMES and bool(first) == bool(seq[name][0]), 'Invalid recurrent drift')
    heads, groups = row['head_over'], row['cohort_over']
    require(len(heads) == 14 and len(groups) == 3 and sum(groups) == sum(heads) == row['wide'][0]
            and all(type(v) is int and 0 <= v <= 24*w for v, w in zip(heads, PACK_WIDTHS, strict=True))
            and all(type(v) is int and 0 <= v <= 8*2576 for v in groups), 'Invalid cadence counts')
    require(set(seq['ms']) == {'queue', 'gpu', 'tail', 'total'} and type(seq['misses']) is int and type(seq['skipped']) is int
            and 0 <= seq['misses'] <= FRAMES and seq['skipped'] >= seq['misses']
            and bool(seq['misses']) == bool(seq['skipped']), 'Invalid deadlines')
    for times in seq['ms'].values():
      require(len(times) == 3 and all(valid_peak(t) for t in times) and 0 < times[0] <= times[1] <= times[2], 'Invalid cadence timing')
    require((seq['ms']['total'][2] > 50) == bool(seq['misses']), 'Inconsistent deadline count')
  return result


def pool_source(*, cadence=False, usb=False, balanced=False, bridge=False, paired=False, spaced=False):
  """Ship only the pooled trial and its normal build supervisor, below the SSH argument limit."""
  import inspect
  preamble, boundary, _ = Path(__file__).read_text().partition('\ndef recurrent(')
  require(boundary, 'Missing pooled source boundary')
  for name in ('POOL_SHA', 'TAIL_SHA', 'WIDE_GRAPH', 'POOL_TENSOR', 'IMAGES', 'PATTERN_SHA', 'PACK_WIDTHS',
               'HEADROOM_LIMIT_S', 'MEMORY_FIELDS', 'LINES_NOW', 'VISION', 'POLICY_PRECISION', 'LINES',
               'LAYER_MODES', 'CPU_MODES', 'RESERVE_MODES'):
    preamble += f'{name} = {globals()[name]!r}\n'
  functions = (snapshot, cpu_references, sealed_file, pulse_controls, pattern_pair, line_samples, bench_plan,
               partition_bytes, cut_stage, pooled_graphs, pooled_vector, pooled_output, pool_controls, mapped_layout, mapped_plan, pool_replay,
               layer_row, head_counts, timing_summary, pool_trial, validate, failure, worker, reverse_offroad,
               take_research_lock, wait_for_all_heads, watch, host, host_main)
  require(not balanced or usb, 'Balanced mode requires USB')
  profile = dict(USB_BALANCED=True, STAGE_SHA=BALANCED_SHA, STAGE_SHAPES=BALANCED_SHAPES, STAGE_BYTES=BALANCED_BYTES,
                 STAGE_TAILS=BALANCED_TAILS, USB_PATHS=BALANCED_PATHS) if balanced else {}
  if bridge:
    require(usb and balanced, 'Bridge requires balanced USB')
    profile = dict(USB_BRIDGE=True, USB_BALANCED=True, STAGE_SHA=BRIDGE_SHA, STAGE_SHAPES=BRIDGE_SHAPES,
                   STAGE_BYTES=BRIDGE_BYTES, STAGE_TAILS=BRIDGE_TAILS, USB_PATHS=BRIDGE_PATHS)
  if paired:
    require(bridge, 'Paired mode requires bridge')
    profile.update(USB_PAIRED=True, STAGE_SHA=PAIRED_SHA, STAGE_BYTES=PAIRED_BYTES, USB_PATHS=PAIRED_PATHS,
                   STAGE_SHAPES=PAIRED_SHAPES,
                   STAGE_TAILS={k: BRIDGE_TAILS[k] for k in ('view', 'block6')})
  if spaced:
    require(paired, 'Spacing requires two streams')
    profile.update(USB_SPACED=True, USB_PATHS=SPACED_PATHS)
    preamble += f'ARM_CHAIN = {ARM_CHAIN!r}\n'
    functions += (arm_files, arm_chain, qualify_chain)
  if cadence or usb:
    for name in ('ARM_EXPORT', 'STAGE_SHA', 'STAGE_SHAPES', 'STAGE_TAILS', 'ARM_STEM_SHA', 'ARM_TAP',
                 'STAGE_BYTES', 'USB_BALANCED', 'USB_BRIDGE', 'USB_PAIRED', 'USB_SPACED', 'COPY_GAP_MS'):
      preamble += f'{name} = {profile.get(name, globals()[name])!r}\n'
    functions += (cpu_execution_graph, tail_input, cadence_parts, cadence_controls, cadence_static, cadence_sequence, cadence_trial)
  if usb:
    for name in ('USB_PATHS', 'IMAGE_SIZE', 'RAW_SIZE'):
      preamble += f'{name} = {profile.get(name, globals()[name])!r}\n'
    if bridge:
      functions += (tcp_retrans, bridge_state, bridge_reply)
    if paired:
      preamble += f'DUAL_PATHS = {SPACED_PATHS if spaced else DUAL_PATHS!r}\nNATIVE_PROFILES = {NATIVE_PROFILES!r}\n'
      functions += (PairedUSB, native_session, screen_native)
    functions += (motion_xor, usb_count, usb_tag, usb_send, usb_receive, usb_decode, usb_controls, usb_runner, usb_serve, usb_interface, usb_listener,
                  usb_four_threads, compare_photo, usb_compare, usb_paths)
  return preamble + '\n'.join(inspect.getsource(f) for f in functions)


def verify_pool(result):
  require(isinstance(result, dict) and result.get('status') in ('aborted', 'pooled_vision_measured'), 'Invalid pooled report')
  if result['status'] == 'aborted':
    return result
  runtime = result['cpu_runtime']
  require(result['cases'] == 24 and result['passes'] == 2 and result['mapped_bytes'] == 1576960
          and result['numerical_equivalence_verified'] is False and result['engine_built'] is True
          and result['cpu_control_identical'] is True and result['replay_identical'] is True
          and runtime['arch'] == 'aarch64' and runtime['version'] == '1.23.2'
          and result['prefix_sha256'] == POOL_SHA and result['suffix_sha256'] == TAIL_SHA
          and set(result['rows']) == set(result['head_over']) == {'stress', 'edge', 'patterns'}
          and set(result['ms']) == {'gpu', 'cpu', 'combined'}, 'Missing pooled controls')
  for digest in (result['outputs_sha256'], result['plan_sha256']):
    require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid pooled hash')
  for times in result['ms'].values():
    require(len(times) == 3 and all(valid_peak(t) for t in times) and 0 < times[0] <= times[1] <= times[2], 'Invalid pooled times')
  for key, row in result['rows'].items():
    require(set(row) == {'fp16_cut_vs_wide', 'pooled_vs_wide', 'pooled_vs_original'}, 'Missing pooled comparisons')
    for values in row.values():
      check_layer_row(values)
    counts = result['head_over'][key]
    values = row['pooled_vs_wide']
    require(len(counts) == len(PACK_WIDTHS) and all(type(n) is int and 0 <= n <= 8*w for n, w in zip(counts, PACK_WIDTHS, strict=True))
            and sum(counts) == values[0] and all((sum(counts[a:b]) > 0) == (peak > LIMIT)
            for (a, b), peak in zip(((0, 5), (5, 10), (10, 11), (11, 12), (12, 14)), values[1:], strict=True)),
            'Invalid pooled head counts')
  return result


def verify_mapped(result):
  require(isinstance(result, dict) and result.get('status') in ('resident_lines_measured', 'resident_lines_cpu_rejected', 'aborted'),
          'Invalid mapped report')
  if result['status'] == 'aborted':
    return result
  verify_resident(dict(result, status='resident_measured'))
  report = result['lines']
  require(result['outputs_sha256'] == COLD_OUTPUT and type(result['mapped_bytes']) is int and result['mapped_bytes'] == 1603840
          and result['after_gpu']['available_bytes'] >= result['resident_memory']['runtime_floor_bytes']
          and report['fixed_sha256'] == FOUR_SHA and report['unique_images'] == 16 and len(report['cpu_head_ms']) == 3
          and all(valid_peak(t) and t > 0 for t in report['cpu_head_ms']) and sorted(report['cpu_head_ms']) == report['cpu_head_ms']
          and set(report['rows']) == set(report['head_over']) == {'stress', 'edge', 'patterns'}, 'Invalid line experiment')
  for key, row in report['rows'].items():
    paths = {'bridge', 'fixed'} | ({'gpu', 'gpu_fixed'} if key == 'stress' else set())
    over = report['head_over'][key]
    require(set(over) == paths and set(row) == {p + '_vs_' + ref for p in paths for ref in ('wide', 'original')},
            'Missing line comparisons')
    for values in row.values():
      check_layer_row(values)
    for path, counts in over.items():
      require(len(counts) == 4 and all(type(c) is int and 0 <= c <= 8*w and (not c or row[path + '_vs_wide'][i] > LIMIT)
              for c, w, i in zip(counts, (528, 264, 32, 144), (2, 2, 1, 2), strict=True)), 'Invalid line counts')
    for raw, corrected in [('bridge', 'fixed')] + ([('gpu', 'gpu_fixed')] if key == 'stress' else []):
      for ref in ('_vs_wide', '_vs_original'):
        require(row[raw + ref][3:] == row[corrected + ref][3:], 'Changed unrelated output')
      require(8*1608 >= row[raw + '_vs_wide'][0] - sum(over[raw]) == row[corrected + '_vs_wide'][0] - sum(over[corrected]) >= 0
              and over[corrected] == over['fixed'], 'Line correction mismatch')
  passed = all(row['fixed_vs_wide'][0] == 0 for row in report['rows'].values())
  require(passed == (result['status'] == 'resident_lines_measured'), 'Changed line gate')
  return result


def verify_resident(result):
  require(isinstance(result, dict) and result.get('status') in ('resident_measured', 'aborted'), 'Invalid resident result')
  if result['status'] == 'aborted':
    return result
  output = result.get('outputs_sha256')
  times = result.get('gpu_ms_p50_p95_max')
  monitor = result['resident_memory']
  initial, floor = monitor['initial_available_bytes'], monitor['runtime_floor_bytes']
  samples = result['loaded_pass1_pass2']
  require(result.get('numerical_equivalence_verified') is False and result.get('engine_built') is False
          and result.get('plan_sha256') == LEVEL5_SHA and result.get('adapter_sha256') == RESIDENT_GRAPH
          and result.get('inputs_sha256') == INPUTS_SHA and result.get('cases') == 8 and result.get('passes') == 2
          and result.get('buffers_reused') is True and result.get('replay_identical') is True
          and isinstance(output, str) and len(output) == 64 and all(c in '0123456789abcdef' for c in output)
          and isinstance(times, list) and len(times) == 3 and all(type(t) in (int, float) and math.isfinite(t) for t in times)
          and 0 < times[0] <= times[1] <= times[2] and type(initial) is int and initial >= RESIDENT_MIN
          and type(floor) is int and floor >= initial - RESIDENT_BUDGET
          and initial >= result['minimum_available_bytes'] >= floor and len(samples) == 3
          and type(monitor['before_worker']['available_bytes']) is int and monitor['before_worker']['available_bytes'] >= RESIDENT_MIN
          and all(type(r.get('available_bytes')) is int and r['available_bytes'] >= floor
                  for r in [*samples, monitor['after_worker']]), 'Incomplete resident evidence')
  return result


def verify_result(result, compare=False):
  if compare == CADENCE:
    return verify_cadence(result)
  if compare == POOL:
    return verify_pool(result)
  if compare == MAPPED:
    return verify_mapped(result)
  if compare == RESIDENT:
    return verify_resident(result)
  if compare in (LINES, LINES_NOW) and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_lines(result)
  if compare in (VISION, POLICY_PRECISION) and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_vision(result, policy=compare == POLICY_PRECISION)
  if compare == GROUP_BIAS and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_groups(result)
  if compare == CPU_TRACE and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_cpu_trace(result)
  if compare in LAYER_MODES and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_layers(result, fp32_only=compare == FP32_LAYERS, split=compare == SPLIT, full=compare == ALL_HEADS)
  if compare == HEADS and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_heads(result)
  if compare == L2 and isinstance(result, dict) and result.get('status') != 'aborted':
    return verify_l2(result)
  if compare in (TRACE, HYBRID) and isinstance(result, dict) and result.get('status') != 'aborted':
    status = 'hybrid_measured' if compare == HYBRID else 'policy_measured'
    require(result.get('status') == status and result.get('numerical_equivalence_verified') is False
            and result.get('cases') == 8 and result.get('inputs_sha256') == (EDGE_SHA if compare == HYBRID else INPUTS_SHA)
            and isinstance(result.get('outputs_sha256'), str) and len(result['outputs_sha256']) == 64
            and all(c in '0123456789abcdef' for c in result['outputs_sha256'])
            and result.get('cpu_runtime', {}).get('cpu_sessions') == 2
            and result.get('plan_sha256') == {TRIAL: LEVEL5_SHA, FP32: FP32_SHA}
            and set(result.get('profiles', {})) == {TRIAL, FP32}, 'Incomplete policy trace')
    for rows in result['profiles'].values():
      if compare == HYBRID:
        verify_hybrid(rows)
        continue
      require(set(rows) == set(PULSES), 'Missing pulse control')
      for row in rows.values():
        metrics = ('all_outputs', 'vision', 'hidden', 'plan', 'desire', 'gpu_vs_own_policy',
                   'cpu_replay_error', 'hidden_effect', 'gpu_replay_error')
        require(type(row['over_limit']) is int and 0 <= row['over_limit'] <= 8 * 2576
                and all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0 for k in metrics)
                and (row['over_limit'] > 0) == (row['all_outputs'] > LIMIT), 'Invalid policy metrics')
        point = row.get('case1_index2573', {})
        require(set(point) == {'original', 'candidate', 'gpu', 'cpu_replay', 'gpu_hidden_replay'}
                and all(type(x) in (float, int) and math.isfinite(x) for x in point.values()), 'Invalid policy sample')
    return result
  if compare and isinstance(result, dict) and result.get('status') != 'aborted':
    require(result.get('status') == 'precision_measured' and result.get('numerical_equivalence_verified') is False
            and result.get('cases') == 8 and result.get('cpu_runtime', {}).get('cpu_sessions') == 2
            and set(result.get('profiles', {})) == set(PROFILES) and result['profiles'][TRIAL]['plan_sha256'] == LEVEL5_SHA,
            'Incomplete precision comparison')
    for row in result['profiles'].values():
      errors = row['case_max_abs_error']
      require(len(errors) == 8 and all(type(e) in (float, int) and math.isfinite(e) and e >= 0 for e in errors)
              and max(errors) == row['gpu_vs_original_by_slice']['outputs'], 'Invalid case maxima')
    return result
  require(isinstance(result, dict) and result.get('status') in ('aborted', 'accuracy_rejected', 'synthetic_passed'), 'Invalid result')
  if result['status'] == 'synthetic_passed':
    require(result.get('cpu_runtime', {}).get('cpu_sessions') == 2, 'Missing CPU reference sessions')
    seq = result['recurrent']
    groups = result['static_max_abs_error']
    require(seq['frames'] == FRAMES and seq['passed'] is True and seq['first_failed_frame'] is None and result['cases'] == 8
            and set(seq['max_abs_error']) == {'outputs', 'plan', 'lead', 'lead_prob', 'hidden_state'}
            and set(groups) == {'candidate_cpu_vs_original_cpu', 'candidate_gpu_vs_original_cpu', 'candidate_gpu_vs_candidate_cpu'},
            'Incomplete validation')
    for error in (*groups.values(), *seq['max_abs_error'].values(), result['plain_gpu_max_abs_error'],
                  result['plain_gpu_vs_adapter'], result['replay_max_abs_error'], result['plain_vs_graph_max_abs_error']):
      require(type(error) in (int, float) and math.isfinite(error) and 0 <= error <= LIMIT, 'Invalid numeric result')
  return result


# Fixed CPU experiment. The two timed replays are transport controls, never inference results.
NATIVE_PATHS = ('native2', 'native_screened', 'transport_pair', 'transport_spaced')


FOLDED_PATHS = ('native2', 'native_screened', 'native_eager')
FOLDED_PARTS = (
  (14, '4fa58cb0f8c55e7ecd79db849b0891be9bb041cc75c484e5f58e6c67dbae299c'),
  (6, '15a8c5048c54b10fb29ab84f8d8f9afd3fc5b979992c677ad7cdf8e1d0262db1'),
  (26, '3d613b9e82158592d7d517d2165baae404bd68d23077983e3d92f99901202878'),
  (178, 'e68554229eb8b90347a765e588d973e3b8e56f3c8b0d8c3980f0675cd3bb7fec'),
)


def fold_arm_constants(data, index):
  """Only precompute immutable, finite FP16 -> FP32 casts. Keep the attention mask and live values intact."""
  import numpy as np
  import onnx
  from onnx import numpy_helper as nh
  require(hashlib.sha256(data).hexdigest() == ARM_CHAIN[index][2], 'Changed ARM source')
  count, pin = FOLDED_PARTS[index]
  model = onnx.load_from_string(data)
  graph = model.graph
  weights = {w.name: w for w in graph.initializer}
  casts = [n for n in graph.node if n.op_type == 'Cast' and n.input[0] in weights and n.input[0] != 'policy/val_51']
  require(len(casts) == count, 'Unexpected static cast count')
  for node in casts:
    weight = weights[node.input[0]]
    raw = nh.to_array(weight)
    require(raw.dtype == np.float16 and next(a.i for a in node.attribute if a.name == 'to') == onnx.TensorProto.FLOAT
            and np.isfinite(raw).all(), 'Invalid ARM constant')
    weight.CopyFrom(nh.from_array(raw.astype(np.float32), node.output[0]))
    graph.node.remove(node)
  onnx.checker.check_model(model, full_check=True)
  result = model.SerializeToString()
  require(hashlib.sha256(result).hexdigest() == pin, 'Changed folded ARM graph')
  return result


TUNED_PATHS = ('native_control', 'native_tuned')
# Input path, binary Add, split middle, head intra-op, head inter-op, head intra-op spinning.
# Then late parts (threads, spinning), exact cubing of widened FP16 values, CPU I/O binding.
# Then prebound policy matrices, middle spinning, and optional first convolution (threads, spinning).
# NHWC, depthwise, temporal rows, FP32 projection blocks, late intra-op spinning.
# 0 is the Jetson winner. 4 is the historical split without the depthwise or policy changes.
# Last two fields are front (spin, dynamic block base) and unsplit late dynamic block base.
# 6 and 7 share the same six-thread late graph and differ only in front partitioning.
ARM_SCHEDULES = tuple(('u8', False, True, 4, 1, False, late, False, True, bool(depth), True, None, (), depth, 9, blocks, False, (True, base), tail_base)
                      for late, depth, blocks, base, tail_base in (
                        (None, (1, 2), 0, 0, 0),
                        (((6, True), (4, False)), (1, 2), 0, 0, 0),
                        (((6, True), (4, False)), (1, 2), 8, 0, 0),
                        (None, (1, 2), 0, 2, 0),
                        (((6, False), (4, True)), (), 0, 0, 0),
                        (None, (1, 2), 0, 1, 0),
                        (None, (1, 2), 0, 0, 1),
                        (None, (1, 2), 0, 2, 1)))
ARM_STEM = (
  'b6e13c31971584abc36b6ca57413309b86123a4e9c94cc525e234e49d9192309',
  '992d4829682d59584ae3aae1c12b447688cfbd2a792611fa5d45f002863a55cf',
)
ARM_LATE = (
  'aeb8131cede2c0a908c2a6a8d1af8ce3c3b53cf9b6ba0e4a8627876548570ddf',
  '9656ea795acb6b6a167e75b8bee6371d9a3293884de127892318c3ca238de7eb',
)
VISION_PINS = {
  (0, 'ref', True): '0eda53d67518241a15864d85cfa6801677113e34c75a3991dc814b04b17d75a3',
  (0, 'u8', False): '5fc8cce40c897425f4ecd6f825752b7c60e2f123efa52b74a780fcf7a3ea2b81',
  (0, 'u8', True): 'ed2aac9c0e10f248e14efa6e6b09d89b5437f92ab1082b9f5d3345521ed3ea12',
  (0, 'lut', False): '76249f88de9095380df3038ac8d379a28e47e7a3c57c4545b6aaeac8fb808678',
  (0, 'lut', True): 'e4371f9e244e75eef4b8899c2aaf5449cba8a767b4e4397bfc9742f8e8787e80',
  (1, 'ref', True): '748e6b8455d194a96c1f6afacbdcffd921a34069eefcf0a99d7d1c909dfee1dc',
  (2, 'ref', True): '2211a71cc9d44db9382fd58baec621f5daa198662bf077e626a07b0db87665cd',
}


def pixel_table():
  import numpy as np
  return (np.arange(256, dtype=np.float32)-np.float32(127.5))/np.float32(63.75)


def pixel_normalizer():
  """Use the pinned stem's FP32 Sub then Div for each possible uint8 value, without a reciprocal approximation."""
  import numpy as np
  table = pixel_table()
  dest = np.empty((1, 24, 128, 256), np.float32)
  def normalize(feeds):
    for i, key in enumerate(('img', 'big_img')):
      image = feeds[key]
      require(image.dtype == np.uint8 and image.shape == (1, 12, 128, 256), 'Invalid raw vision input')
      np.take(table, image, out=dest[:, 12*i:12*(i+1)], mode='clip')
    return dest
  return normalize


def vision_variant(data, index, mode, add):
  import onnx
  from onnx import TensorProto, helper
  pin = VISION_PINS.get((index, mode, add))
  require(pin and hashlib.sha256(data).hexdigest() == FOLDED_PARTS[index][1], 'Unexpected vision source')
  model = onnx.load_from_string(data)
  g = model.graph
  if add:
    sums = [n for n in g.node if n.op_type == 'Sum']
    require(len(sums) == (10, 6, 22)[index] and all(len(n.input) == 2 for n in sums), 'Unexpected vision sums')
    for node in sums:
      node.op_type = 'Add'
  if mode != 'ref':
    require([n.op_type for n in g.node[:8]] == ['Identity', 'Cast', 'Identity', 'Cast', 'Concat', 'Cast', 'Sub', 'Div'],
            'Changed vision normalization')
    if mode == 'u8':
      # Every integer from 0 to 255 is exactly representable in both FP16 and FP32.
      del g.node[:4]
      g.node[0].input[:] = ['img', 'big_img']
    else:
      div = g.node[7].output[0]
      del g.node[:8]
      del g.input[:]
      g.input.append(helper.make_tensor_value_info(div, TensorProto.FLOAT, [1, 24, 128, 256]))
      for weight in list(g.initializer):
        if weight.name.endswith(('._mean', '._std')):
          g.initializer.remove(weight)
  onnx.checker.check_model(model, full_check=True)
  raw = model.SerializeToString()
  require(hashlib.sha256(raw).hexdigest() == pin, 'Changed temporary vision graph')
  return raw


def vision_cubes(data):
  """Only rewrite pinned FP16 -> FP32 -> Pow(x, 3) sites. A binary16 square fits exactly in binary32."""
  import onnx
  pins = {
    VISION_PINS[0, 'u8', False]: (2, '857ffba3759e3dcb816d52e0e3061f5c4faa31b89a712322d6a8567f52c7f933'),
    ARM_RESIDUAL[0]: (1, '6a8493b6547456a5da791be3f09e0f2482b498f5a6ea4636b0c58ac2aa28f5ac'),
    ARM_RESIDUAL[1]: (1, '378115991f5b60e3b7ac1ebd8be0f0d8f332ec37de2dbd33730c71163d2cc7ad'),
    ARM_RESIDUAL[3]: (1, 'd79300110c02e418efb3a6b4796ba2f9fa40a8a57ef28f3cf20f9894cf11b39c'),
    FOLDED_PARTS[2][1]: (10, '2fb40d63f4649725655b2bdcfb93b3008112e1d5c60fc4069bfabbdbcbbe3215'),
    ARM_LATE[0]: (7, '5247407b87eb04623bc02858f11ccfe2c09e4000f0e40871a4ec4fa7935dec56'),
    ARM_LATE[1]: (3, '76fa84da16b4aa5a1924627e446a54cc25b22c0d0404588a1997b3e7c09e9c6b'),
  }
  digest = hashlib.sha256(data).hexdigest()
  require(digest in pins, 'Unexpected cube source')
  expected, pin = pins[digest]
  model = onnx.load_from_string(data)
  g = model.graph
  init = {v.name: v for v in g.initializer}
  casts = {n.output[0] for n in g.node if n.op_type == 'Cast' and next(a.i for a in n.attribute if a.name == 'to') == onnx.TensorProto.FLOAT}
  # These two casts occur at the end of the preceding pinned middle fragments.
  casts.update(('InsertedPrecisionFreeCast_vision/conv2d_15', 'InsertedPrecisionFreeCast_vision/conv2d_19'))
  count = 0
  for node in list(g.node):
    if node.op_type != 'Pow' or node.input[0] not in casts:
      continue
    x, power = node.input
    require(onnx.numpy_helper.to_array(init[power]).item() == 3.0, 'Unexpected exponent')
    square = node.output[0]+'_square'
    g.node.insert(list(g.node).index(node), onnx.helper.make_node('Mul', [x, x], [square]))
    node.op_type = 'Mul'
    node.input[:] = [square, x]
    count += 1
  used = {name for node in g.node for name in node.input}
  for weight in list(g.initializer):
    if weight.name not in used:
      g.initializer.remove(weight)
  onnx.checker.check_model(model, full_check=True)
  raw = model.SerializeToString()
  require(count == expected and hashlib.sha256(raw).hexdigest() == pin, 'Changed cube graph')
  return raw


BOUND_POLICY_SHA = 'a4223ce5932de41272ab582486f5a926b68f29be671c65907c4daa7466ccd68b'
TAIL_PINS = {
  2: '4bb16ddc3193d263701e2b6202059c798d417ba4a404c9481300bcc7e5a101ac',
  4: '64de2bba7bcc26b16d82822d667278611b2638e54c9547f4c0d0c7ccba8d9c88',
}


def policy_tail(data, rows):
  """Keep all nine attention inputs. Only the final row survives the row-local projection and MLP."""
  import onnx
  from onnx import TensorProto as T, helper as h
  require(type(rows) is int and rows in TAIL_PINS and hashlib.sha256(data).hexdigest() == BOUND_POLICY_SHA,
          'Unexpected policy tail source')
  model = onnx.load_from_string(data)
  g = model.graph
  nodes = list(g.node)
  # One row selects a different ARM matrix kernel and failed the output comparison.
  for name, value in [('row_start', 9-rows), ('row_end', 9), ('row_axis', 1)]:
    g.initializer.append(h.make_tensor(name, T.INT64, [1], [value]))
  slices = []
  by_name = {node.name: node for node in nodes}
  projection = by_name['policy/node_MatMul_56']
  offset = nodes.index(projection)
  for src, dst in (('view_2', projection), ('add_2', by_name['policy/node_add_3'])):
    x = 'InsertedPrecisionFreeCast_policy/' + src
    require(dst.input[0] == x, 'Changed temporal branch')
    slices.append(h.make_node('Slice', [x, 'row_start', 'row_end', 'row_axis'], [x+'_tail']))
    dst.input[0] = x+'_tail'
  index = next(w for w in g.initializer if w.name == 'policy/val_65')
  select_row = by_name['policy/node_select']
  require(select_row.op_type == 'Gather' and select_row.input[1] == index.name
          and onnx.numpy_helper.to_array(index).item() == 8, 'Changed temporal selection')
  index.CopyFrom(h.make_tensor(index.name, T.INT64, [], [rows-1]))
  del g.node[:]
  g.node.extend(nodes[:offset]+slices+nodes[offset:])
  onnx.checker.check_model(model, full_check=True)
  result = model.SerializeToString()
  require(hashlib.sha256(result).hexdigest() == TAIL_PINS[rows], 'Changed policy tail')
  return result


def policy_bindings(data):
  """Feed immutable large casts once via I/O binding, not initializers that change ARM prepacking."""
  import numpy as np
  import onnx
  require(hashlib.sha256(data).hexdigest() == ARM_CHAIN[3][2], 'Unexpected policy source')
  model = onnx.load_from_string(data)
  g = model.graph
  weights = {v.name: v for v in g.initializer}
  constants = {}
  for node in list(g.node):
    if node.op_type != 'Cast' or node.input[0] not in weights:
      continue
    weight = weights[node.input[0]]
    if math.prod(weight.dims) < 65536:
      continue
    raw = onnx.numpy_helper.to_array(weight)
    require(raw.dtype == np.float16 and np.isfinite(raw).all()
            and next(a.i for a in node.attribute if a.name == 'to') == onnx.TensorProto.FLOAT, 'Invalid policy weight')
    name = node.output[0]
    constants[name] = raw.astype(np.float32)
    constants[name].setflags(write=False)
    g.input.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, list(weight.dims)))
    g.node.remove(node)
    g.initializer.remove(weight)
  require(len(constants) == 43 and sum(v.nbytes for v in constants.values()) == 92649472, 'Invalid policy storage')
  onnx.checker.check_model(model, full_check=True)
  blob = model.SerializeToString()
  require(hashlib.sha256(blob).hexdigest() == BOUND_POLICY_SHA,
          'Changed policy graph')
  return blob, constants


def split_stem(data, files):
  import onnx
  require(hashlib.sha256(data).hexdigest() == VISION_PINS[0, 'u8', False], 'Unexpected stem source')
  model = onnx.load_from_string(data)
  cut = onnx.helper.make_tensor_value_info('InsertedPrecisionFreeCast_vision/conv2d', onnx.TensorProto.FLOAT, [1, 64, 64, 128])
  cuts = (model.graph.input, [cut], model.graph.output)
  return tuple(files.enter_context(sealed_file(cut_stage(model, f'stem{i}', cuts[i], cuts[i+1], pin)))
               for i, pin in enumerate(ARM_STEM))


def arm_nhwc(data):
  """Leave the FP32 path and residual tap order intact. Only change storage between pinned FP16 convolutions."""
  import onnx
  source = hashlib.sha256(data).hexdigest()
  require(source in NHWC_PINS, 'Unexpected NHWC source')
  count, pin = NHWC_PINS[source]
  model = onnx.load_from_string(data)
  graph = model.graph
  nodes = list(graph.node)
  del graph.node[:]
  weights = {w.name for w in graph.initializer if w.data_type == onnx.TensorProto.FLOAT16}
  converted, restored = {}, set()
  for node in nodes:
    # The two isolated convolutions after spatial pooling have no layout to share.
    if node.op_type == 'Conv' and node.input[1] in weights and node.output[0] not in ('vision/conv2d_58', 'vision/conv2d_59'):
      name = node.input[0]
      if name not in converted:
        graph.node.append(onnx.helper.make_node('Transpose', [name], [name+'.nhwc'], perm=[0, 2, 3, 1]))
      node.input[0] = name+'.nhwc'
      node.op_type, node.domain = 'NhwcFusedConv', 'com.microsoft'
      converted[node.output[0]] = node.output[0]+'.nhwc'
      node.output[0] += '.nhwc'
    else:
      for name in node.input:
        # A residual Cast and a subsequent Conv can consume the same tensor in different layouts.
        if name in converted and name not in restored:
          graph.node.append(onnx.helper.make_node('Transpose', [converted[name]], [name], perm=[0, 3, 1, 2]))
          restored.add(name)
    graph.node.append(node)
  onnx.checker.check_model(model, full_check=True)
  raw = model.SerializeToString()
  require(len(converted) == count and hashlib.sha256(raw).hexdigest() == pin, 'Changed NHWC graph')
  return raw


def arm_depthwise(data):
  """Bench only. Reproduce ARM ORT 1.23.2 grouped bias indexing, not portable ONNX semantics."""
  import numpy as np
  import onnx
  sha = hashlib.sha256(data).hexdigest()
  require(sha in DEPTH_PINS, 'Unexpected depthwise source')
  start, end, nhwc, pin = DEPTH_PINS[sha]
  model = onnx.load_from_string(data)
  g = model.graph
  positions = {v: i for i, n in enumerate(g.node) for v in n.output}
  suffix = '.nhwc' if nhwc else ''
  # GROUPS is in reverse order. Earlier indices remain valid after each insertion.
  for source, target, channels in GROUPS[start:end]:
    i = positions[target+suffix]
    node = g.node[i]
    group = next(a for a in node.attribute if a.name == 'group')
    require(node.input[0] == source+suffix and group.i == channels and len(node.input) == 3
            and node.op_type == ('NhwcFusedConv' if nhwc else 'Conv'), 'Unexpected depthwise target')
    name = target+'_depth'
    # Each pair uses one input plane. Keep output order and weights. Native HalfGemm
    # starts at Bdata for every group, as independently checked by group_replay.
    g.initializer.append(onnx.numpy_helper.from_array(np.repeat(np.arange(channels, dtype=np.int64), 2), name+'_index'))
    g.initializer.append(onnx.numpy_helper.from_array(np.tile(np.arange(2, dtype=np.int64), channels), name+'_pair'))
    expand = onnx.helper.make_node('Gather', [node.input[0], name+'_index'], [name], axis=3 if nhwc else 1)
    bias = onnx.helper.make_node('Gather', [node.input[2], name+'_pair'], [name+'_bias'], axis=0)
    group.i = 2*channels
    node.input[0], node.input[2] = name, name+'_bias'
    g.node.insert(i, expand)
    g.node.insert(i+1, bias)
  onnx.checker.check_model(model, full_check=True)
  raw = model.SerializeToString()
  require(hashlib.sha256(raw).hexdigest() == pin, 'Changed depthwise graph')
  return raw


PROJECTION_PINS = {
  8: '5c5089481bbb55ccf100870a16a0d298c98e9a91007d2af4847e917da266d398',
  16: '22456934f82d38673f5b240bdc0ef51d1cfcd7af38c659449dc448e997490232',
}


def late_projections(data, blocks):
  """Batch independent output channels. Never partition the reduction or transpose the operands."""
  import onnx
  from onnx import TensorProto as T, helper as h
  require(type(blocks) is int and blocks in PROJECTION_PINS
          and hashlib.sha256(data).hexdigest() == DEPTH_PINS[FOLDED_PARTS[2][1]][3], 'Unexpected late projection source')
  model = onnx.load_from_string(data)
  g = model.graph
  weights = {v.name: v for v in g.initializer}
  nodes = list(g.node)
  del g.node[:]
  def reshape(value, key, dims, out):
    g.initializer.append(h.make_tensor(key, T.INT64, [len(dims)], dims))
    g.node.append(h.make_node('Reshape', [value, key], [out]))
  widths = []
  for node in nodes:
    if node.op_type != 'Conv' or not node.input[1].endswith('mlp.fc2.weight'):
      g.node.append(node)
      continue
    x, w, b = node.input
    y = node.output[0]
    weight, bias = weights[w], weights[b]
    c, k = weight.dims[:2]
    require(c in (256, 512) and list(weight.dims) == [c, 3*c, 1, 1] and list(bias.dims) == [c]
            and weight.data_type == bias.data_type == T.FLOAT, 'Unexpected projection shape')
    widths.append(c)
    height = 8 if c == 256 else 4
    weight.dims[:] = [blocks, c//blocks, k]
    bias.dims[:] = [1, c, 1, 1]
    reshape(x, y+'_in', [k, 2*height*height], y+'_flat')
    g.node.append(h.make_node('MatMul', [w, y+'_flat'], [y+'_product']))
    reshape(y+'_product', y+'_out', [1, c, height, 2*height], y+'_image')
    g.node.append(h.make_node('Add', [y+'_image', b], [y]))
  require(widths == [256]*6+[512]*2, 'Unexpected projection count')
  onnx.checker.check_model(model, full_check=True)
  blob = model.SerializeToString()
  require(hashlib.sha256(blob).hexdigest() == PROJECTION_PINS[blocks], 'Changed late projections')
  return blob


def vision_candidates(paths, files, *, stem_only=False):
  """Keep the winning vision path and share one immutable set of prebound weights."""
  first, middle, late, heads = paths
  first = files.enter_context(sealed_file(vision_variant(first.read_bytes(), 0, 'u8', False)))
  parts = split_middle(middle.read_bytes(), files)
  late_parts = None if stem_only else split_late(late.read_bytes(), files)
  blob, constants = policy_bindings(heads.read_bytes())
  policies = {9: (files.enter_context(sealed_file(blob)), constants)}
  for rows in {profile[14] for profile in ARM_SCHEDULES} - {9}:
    policies[rows] = (files.enter_context(sealed_file(policy_tail(blob, rows))), constants)
  def transform(fn, path):
    return files.enter_context(sealed_file(fn(path.read_bytes())))
  middle_depth = [transform(arm_depthwise, parts[0]), *parts[1:]]
  last = transform(arm_depthwise, late)
  if stem_only:
    return {ARM_SCHEDULES[0]: (first, middle_depth, last, policies[9])}
  # Share a single 4x8 tail. It still uses native Conv, even with the 8-block 8x16 prefix.
  optimized = split_late(last.read_bytes(), files)
  batched = split_late(late_projections(last.read_bytes(), 8), files)
  candidates = {}
  for profile in ARM_SCHEDULES:
    layout, depth, rows, blocks = profile[12:16]
    split = profile[6]
    require(not layout and not profile[11] and depth in ((), (1, 2)) and bool(depth) == profile[9]
            and (depth or split) and (not blocks or (blocks == 8 and split and depth)), 'Unexpected late schedule')
    tail = last
    if split:
      tail = (batched[0] if blocks else optimized[0], optimized[1]) if depth else late_parts
    candidates[profile] = (first, middle_depth if depth else parts, tail, policies[rows] if profile[9] else heads)
  return candidates


ARM_RESIDUAL = (
  '5d4fda33dea3c7def95fae6b2640d81fcdc1aff55b184e6e4b3343c1acd8dd2b',
  'cc0b625c419a0eed7210f700404fd15c8d6fd881d98d5661fd484a7914ada076',
  'bddd4296627dfa01d4638f5d352f1f819a53314b61f14697a9f764764acfd618',
  '0c09bcfbadc5bb08be6f6ea203720f5f6f127a8d0137c0fb8aaaecffa0e97c77',
)


NHWC_PINS = {
  VISION_PINS[0, 'u8', False]: (6, 'b1f4e9189b1f397a4f1128a72825723f7747233b06e58f23e2d8e24b1eb1ac3e'),
  ARM_RESIDUAL[0]: (5, '77163d3dc208e22857619d0fbedc1cf40a84f7ef1763d910f49117b0e929a60a'),
  ARM_RESIDUAL[2]: (3, '902917ed3dfaffeca8b2069f0f7017cdd77c2e65d11893f8839998453884ba2d'),
  FOLDED_PARTS[2][1]: (28, '28cf51d07564205a2aee798ed1ce642a15f49331f6effd8e032bf785bb83c8dc'),
}


DEPTH_PINS = {
  ARM_RESIDUAL[0]: (2, 3, False, 'b418ca690ce35707440394f5f8abb0584e1d14146da4a396163d5d8f567804d7'),
  FOLDED_PARTS[2][1]: (0, 2, False, 'd412fa1895011482602bba84afe14919a37472563edce744f486d8e6ace3fa04'),
  NHWC_PINS[FOLDED_PARTS[2][1]][1]: (0, 2, True, '486c4b86b8e48d43757c76e8b79e61f44d25e6eed65ac92db63cc8617ae71288'),
}


def split_middle(data, files):
  """Keep the residual addition and its preceding GELU on the original two-thread path."""
  import onnx
  require(hashlib.sha256(data).hexdigest() == FOLDED_PARTS[1][1], 'Unexpected middle vision source')
  model = onnx.load_from_string(data)
  def tap(name, channels=128):
    return onnx.helper.make_tensor_value_info('InsertedPrecisionFreeCast_vision/'+name, onnx.TensorProto.FLOAT, [1, channels, 16, 32])
  cuts = (model.graph.input, [tap('conv2d_15', 384), tap('conv2d_13')], [tap('add_2')],
          [tap('conv2d_19', 384), tap('conv2d_17')], model.graph.output)
  return [files.enter_context(sealed_file(cut_stage(model, f'armres{i}', cuts[i], cuts[i+1], pin)))
          for i, pin in enumerate(ARM_RESIDUAL)]


def split_late(data, files):
  """Keep the 8x16 residual stack intact. Pass its FP32 output directly into the downsampling stage."""
  import onnx
  pins = {
    FOLDED_PARTS[2][1]: ARM_LATE,
    DEPTH_PINS[FOLDED_PARTS[2][1]][3]: ('3fec862b7cfc58a6f366eeaf5f61d4047d2ace5b5194172ca9226444bba78764',
                                      '609447487e66e8066f5fb2599bf92a3e232dfb9766434f8f85a66d35e75a67b3'),
    # Only retain the first six projections. The last two run on the shared native tail.
    PROJECTION_PINS[8]: ('20019ed34188f03bacf6d8c2ce503b0ee07975041ca2bb765bada867aff572ff',),
  }.get(hashlib.sha256(data).hexdigest())
  require(pins, 'Unexpected late vision source')
  model = onnx.load_from_string(data)
  cut = onnx.helper.make_tensor_value_info('InsertedPrecisionFreeCast_vision/add_9', onnx.TensorProto.FLOAT, [1, 256, 8, 16])
  cuts = (model.graph.input, [cut], model.graph.output)
  return [files.enter_context(sealed_file(cut_stage(model, f'armlate{i}', cuts[i], cuts[i+1], pin)))
          for i, pin in enumerate(pins)]


def schedule_details(index):
  (mode, add, split, heads, inter, spin, late, cubes, bound, cached, mid_spin, stem, layout, depth, rows, blocks,
   active_late, front, late_base) = ARM_SCHEDULES[index]
  return dict(threads=[[stem[0], 4] if stem else 4, [6, 2, 6, 2] if split else 2, [n for n, _ in late] if late else 6, heads],
              run_spin=[[stem[1], front[0]] if stem else front[0], mid_spin, [active for _, active in late] if late else active_late, spin],
              head_inter_op=inter, front_block_base=front[1], late_block_base=late_base,
              folded_casts=46, input_path=mode, binary_adds=38 if add else 0, widened_cubes=15 if cubes else 0, cpu_binding=bound,
              projection_blocks=blocks, projected_convs=6 if blocks else 0, policy_tail_rows=rows, depthwise_groups=sum((0, 1, 2)[i] for i in depth),
              nhwc_convs=sum((6, 8, 28)[i] for i in layout),
              policy_bound_casts=43 if cached else 0, policy_bound_bytes=92649472 if cached else 0)


def read_schedule(raw, *, stem=False):
  require(len(raw) <= 1024, 'Excessive scheduling data')
  try:
    proof = json.loads(raw)
    require(isinstance(proof, dict) and set(proof) == {'scores', 'rematch'}, 'Invalid score rows')
    index = confirmed_schedule(proof['scores'], proof['rematch'], stem=stem)
  except (ValueError, TypeError, OverflowError) as exc:
    raise ValueError('Invalid CPU schedule announcement') from exc
  return dict(schedule_index=index, **proof, **schedule_details(index))


def select_schedule(scores, *, finalists=False, stem=False):
  """Break near ties in the worse P95 by the slowest screened frame. Never rank on held-out frames."""
  require(len(scores) == (1 if stem else 2 if finalists else len(ARM_SCHEDULES)), 'Missing scheduling evidence')
  eligible = []
  for i, row in enumerate(scores):
    require(isinstance(row, list) and len(row) == 5, 'Missing timing pair or peak')
    fixed, photo, busy, paced, peak = row
    exact = fixed == 24 and photo == 48
    require(type(fixed) is type(photo) is int and 0 <= fixed <= 24 and 0 <= photo <= 48 and (fixed == 24 or photo == 0)
            and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 and (v > 0) == exact for v in (busy, paced, peak))
            and peak >= max(busy, paced),
            'Invalid scheduling evidence')
    if exact:
      eligible.append((max(busy, paced), peak, paced, i))
  require(eligible, 'No exact ARM schedule')
  if eligible[0][-1] == 0:
    # Do not trade away paced latency for a noisy win on back-to-back inputs.
    ref, worst, paced_ref, _ = eligible[0]
    eligible = [row for row in eligible if row[3] == 0 or
                (row[2] <= paced_ref+1 and row[1] <= worst+1 and
                 (row[0] <= ref-1 or row[1] <= worst-2))]
  cutoff = min(eligible)[0] + 1.0
  return min((peak, p95, paced, i) for p95, peak, paced, i in eligible if p95 <= cutoff)[-1]


def confirmed_schedule(scores, rematch, *, stem=False):
  """Recheck the screening winner against a freshly loaded reference under the same late-run conditions."""
  require(isinstance(scores, list) and isinstance(rematch, list), 'Invalid scheduling evidence')
  winner = select_schedule(scores, stem=stem)
  if not winner or scores[0][:2] != [24, 48]:
    require(not rematch, 'Unexpected schedule rematch')
    return winner
  require(len(rematch) == 2 and all(isinstance(r, list) and r[:2] == [24, 48] for r in rematch), 'Missing exact rematch')
  # Run identical validation and thresholds, with only the two finalists eligible.
  return winner if select_schedule(rematch, finalists=True) else 0


def paced_profile(spec, session, frames, expected):
  """Fresh feedback at the observed two-slot cadence. Only the final USB trial awards deadlines."""
  import numpy as np
  trial = usb_runner(spec, session, None, 'native2')
  hidden = np.zeros(512, np.float32)
  ms = []
  due = 0
  for i, raw in enumerate(frames[:24]):
    image = np.frombuffer(raw, np.uint8).reshape(spec.warped_shape)
    left = due-time.perf_counter_ns()
    if left > 0:
      time.sleep(left*1e-9)
    start = time.perf_counter_ns()
    actual = trial(image, usb_controls(i, hidden))
    elapsed = time.perf_counter_ns()-start
    if actual.tobytes() != expected[i].tobytes():
      break
    ms.append(elapsed*1e-6)
    hidden = actual[spec.output_slices['hidden_state']]
    due = start+100_000_000
  return ms


def tune_chain(spec, vision_paths, original, samples, frames, progress, expected, *, gpu=None):
  def measure(profile):
    session, screen = qualify_chain(spec, vision_paths[profile], original, samples, frames, progress, schedule=profile,
                                    targets=expected, **({'gpu': gpu} if gpu is not None else {}))
    if gpu is not None:
      require(session is not None, f"GPU suffix drift after {screen['fixed_exact']} fixed, {screen['photo_exact']} recurrent")
    busy = screen.pop('busy_ms', [])
    paced = paced_profile(spec, session, frames, expected) if session is not None else []
    score = [screen['fixed_exact'], screen['photo_exact']+len(paced), 0, 0, 0]
    if len(paced) != 24:
      return None, screen, score
    busy_ms, paced_ms = (timing_summary(ms, count=24) for ms in (busy, paced))
    score[2:] = [busy_ms[1], paced_ms[1], max(busy_ms[2], paced_ms[2])]
    return session, screen, score

  scores, stages, front_tail, late_tail = [], [], [], []
  for profile in (ARM_SCHEDULES[:1] if gpu is not None else ARM_SCHEDULES):
    trial, _, score = measure(profile)
    scores.append(score)
    # Last 24 samples are the paced run only. Do not retain another session or rank on these medians.
    stages.append(None if trial is None else [timing_summary(row[-24:], count=24)[0] for row in trial.durations])
    front_tail.append(None if trial is None else timing_summary(trial.durations[0][-24:], count=24)[1:])
    late_tail.append(None if trial is None else timing_summary(trial.durations[2][-24:], count=24)[1:])
    del trial
  winner = select_schedule(scores, stem=gpu is not None)
  rematch = []
  if winner and scores[0][:2] == [24, 48]:
    reference, _, reference_score = measure(ARM_SCHEDULES[0])
    require(reference is not None, 'ARM reference drift after reload')
    del reference
    rematch.append(reference_score)
  session, screen, repeat = measure(ARM_SCHEDULES[winner])
  require(session is not None, 'ARM schedule drift after reload')
  if rematch:
    rematch.append(repeat)
  selected = confirmed_schedule(scores, rematch, stem=gpu is not None)
  if selected != winner:
    del session
    session, screen, repeat = measure(ARM_SCHEDULES[selected])
    require(session is not None, 'ARM fallback drift after reload')
  screen.update(schedule_index=selected, scores=scores, rematch=rematch, reload_score=repeat,
                paced_stage_median_ms=stages, paced_front_p95_max_ms=front_tail, paced_late_p95_max_ms=late_tail)
  return session, screen


def observe_cpu(run, samples):
  """Read only this worker's CPU accounting. Process CPU includes all ORT threads."""
  import resource
  def measured(image, packed):
    before = resource.getrusage(resource.RUSAGE_SELF)
    cpu = time.process_time_ns()
    calling = time.thread_time_ns()
    output = run(image, packed)
    caller_ms = (time.thread_time_ns()-calling)*1e-6
    cpu_ms = (time.process_time_ns()-cpu)*1e-6
    after = resource.getrusage(resource.RUSAGE_SELF)
    samples.append([round(cpu_ms, 6), round(caller_ms, 6), after.ru_nivcsw-before.ru_nivcsw, after.ru_majflt-before.ru_majflt])
    return output
  return measured


# Adapted from Jetlink trt/device_state.py (NVRTC and Driver API) and trt/engine.py
# (fixed buffers and CUDA graph replay). Copyright (c) 2026 Zeph Leggett, MIT, see ../jetson/LICENSE.jetlink.
STEM_KERNEL = r"""
extern "C" __global__ void nexo_stem(const unsigned char *image, const float *params, float *out) {
  const int x = threadIdx.x, y = blockIdx.x, group = blockIdx.y;
  const float *weight = params + 256 + group * 8 * 216;
  const float *bias = params + 256 + 64 * 216 + group * 8;
  float sum[8] = {};
  // Match the ARM CPU tile boundary. No reassociation, TF32 or approximate division.
  for (int base = 0; base < 216; base += 128) {
    float acc[8] = {};
    for (int k = base; k < 216 && k < base + 128; ++k) {
      int iy = y * 2 + (k / 3) % 3 - 1, ix = x * 2 + k % 3 - 1;
      float pixel = (ix < 0 || iy < 0) ? 0.f : params[image[((k / 9) * 128 + iy) * 256 + ix]];
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[j] = __fmaf_rn(weight[j * 216 + k], pixel, acc[j]);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] = __fadd_rn(sum[j], acc[j]);
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    out[((group * 8 + j) * 64 + y) * 128 + x] = __fadd_rn(sum[j], bias[j]);
}
"""


# Reproduce the two reduction widths observed on the pinned ARM64 ORT path.
LATE_KERNEL = r"""
extern "C" __global__ void nexo_project(const float *x, const float *params, float *out) {
  const int p = blockDim.x * gridDim.y, k = gridDim.x * 12, tile = p == 32 ? 512 : 128;
  const int row = 4 * blockIdx.x, q = blockIdx.y * blockDim.x + threadIdx.x;
  float sum[4] = {};
  for (int start = 0; start < k; start += tile) {
    float acc[4] = {};
    #pragma unroll 4
    for (int i = start; i < start + tile && i < k; ++i) {
      const float pixel = x[i * p + q];
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] = __fmaf_rn(params[(row + j) * k + i], pixel, acc[j]);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = __fadd_rn(sum[j], acc[j]);
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    out[(row + j) * p + q] = __fadd_rn(sum[j], params[(k / 3) * k + row + j]);
}
"""
LATE_PIN = 'ad67deb7b1d8bd1a55f69941301953af94c28069bb91bb4daad9f52e8f325bb7'


# Rational Tanh coefficients adapted from ORT 1.23.2 mlas/lib/tanh.cpp.
# Copyright (c) Microsoft Corporation. MIT, see LICENSE.onnxruntime.
FRONT_PIN = 'c10595189d638ed1f7a19a7bb76fb90978916411d411e027cee62824ba97e3c7'
FRONT_KERNEL = r"""
__device__ float panel(float p, float t, float c, bool tail) {
  return tail ? __fmaf_rn(p, t, c) : __fadd_rn(__fmul_rn(p, t), c);
}

__device__ float gelu(float x, bool tail) {
  float cube = __fmul_rn(__fmul_rn(x, x), x);
  float v = __fmul_rn(0.7978845f, __fadd_rn(x, __fmul_rn(0.044715f, cube)));
  v = v < -9.f ? -9.f : (v > 9.f ? 9.f : v);
  float t = __fmul_rn(v, v);
  float p = panel(-2.76076847742355e-16f, t, 2.00018790482477e-13f, tail);
  p = panel(p, t, -8.60467152213735e-11f, tail);
  p = panel(p, t, 5.12229709037114e-08f, tail);
  p = panel(p, t, 1.48572235717979e-05f, tail);
  p = panel(p, t, 6.37261928875436e-04f, tail);
  p = panel(p, t, 4.89352455891786e-03f, tail);
  float q = panel(1.19825839466702e-06f, t, 1.18534705686654e-04f, tail);
  q = panel(q, t, 2.26843463243900e-03f, tail);
  q = panel(q, t, 4.89352518554385e-03f, tail);
  return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.f, __fdiv_rn(__fmul_rn(p, v), q)));
}

// ORT 1.23.2 ARM64, four threads, fixed partition. The last two positions
// of each 16842-element group and the shortened final group use scalar Tanh.
extern "C" __global__ void nexo_front(const float *x, const float *w, float *out, unsigned long long stage) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (!stage) {
    out[i] = gelu(x[i], false);
    return;
  }
  const int ch = i / 2048, s = i % 2048;
  float a = 0.f;
  if (stage == 1) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      int y = (s / 64) * 2 + k / 3 - 1, col = (s % 64) * 2 + k % 3 - 1;
      float pixel = y < 0 || col < 0 ? 0.f : x[(ch * 64 + y) * 128 + col];
      a = __fmaf_rn(pixel, w[ch * 9 + k], a);
    }
    a = __fadd_rn(a, w[576 + ch]);
  } else {
    #pragma unroll 4
    for (int k = 0; k < 64; ++k) a = __fmaf_rn(x[k * 2048 + s], w[640 + ch * 64 + k], a);
    a = __fadd_rn(a, w[4736 + ch]);
  }
  out[i] = gelu(a, i % 16842 >= 16840 || i >= 131070);
}
"""


BUNDLE_PIN = '9f2b0d5b4988ba8a6278db7677b62ca43c9788e6424ae1e312a2f1e4b23e71fe'
BUNDLE_KERNEL = r"""
typedef unsigned short Half;
__device__ Half narrow(float v) {
  Half h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return h;
}
__device__ float widen(Half h) {
  float v;
  asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
  return v;
}
__device__ Half mac(Half a, Half b, Half c) {
  Half h;
  asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(h) : "h"(a), "h"(b), "h"(c));
  return h;
}

// ARM FP16 depthwise and pointwise paths accumulate starting with the bias.
extern "C" __global__ void nexo_depth(const Half *x, const Half *w, Half *out, unsigned long long side) {
  int ch = blockIdx.x, p = blockDim.x*gridDim.y, s = blockIdx.y*blockDim.x + threadIdx.x;
  int cols = p == 2048 ? 64 : p == 512 ? 32 : p == 128 ? 16 : 8;
  int k = side ? int(side) : 7, stride = side ? 1 : 2, width = cols*stride;
  int plane = side ? ch : ch/2;
  Half a = w[gridDim.x*k*k + ch];
  for (int j = 0; j < k*k; ++j) {
    int y = (s/cols)*stride + j/k - k/2, col = (s%cols)*stride + j%k - k/2;
    Half v = y < 0 || y >= width/2 || col < 0 || col >= width ? 0 : x[(plane*(width/2)+y)*width + col];
    a = mac(v, w[ch*k*k+j], a);
  }
  out[ch*p+s] = a;
}

extern "C" __global__ void nexo_expand(const Half *x, const Half *w, float *out) {
  int p = blockDim.x*gridDim.y, s = blockIdx.y*blockDim.x + threadIdx.x, row = blockIdx.x*4;
  int c = p == 2048 ? 64 : p == 512 ? 128 : p == 128 ? 256 : 512;
  Half a[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) a[j] = w[gridDim.x*4*c + row+j];
  #pragma unroll 4
  for (int i = 0; i < c; ++i) {
    Half pixel = x[i*p+s];
    #pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = mac(pixel, w[(row+j)*c+i], a[j]);
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int i = (row+j)*p+s;
    // Six-thread ORT Tanh has 12 scalar positions at 98304, none at 49152.
    out[i] = gelu(widen(a[j]), p == 128 && gridDim.x == 192 && (i % 16842 >= 16840 || i >= 98302));
  }
}

extern "C" __global__ void nexo_skip(const float *x, const float *gamma, float *out, const Half *skip, Half *next) {
  int i = (blockIdx.x * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
  float a = __fadd_rn(widen(skip[i]), __fmul_rn(x[i], gamma[blockIdx.x]));
  out[i] = a;
  next[i] = narrow(a);
}

// Adapted from Carrot Jetlink device_state.py FINITE_SOURCE (../jetson/LICENSE.jetlink).
extern "C" __global__ void nexo_finite(const void *data, unsigned long long width, unsigned int *bad) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int bits = width == 2 ? ((const unsigned short *)data)[i] : ((const unsigned int *)data)[i];
  unsigned int mask = width == 2 ? 0x7c00u : 0x7f800000u;
  if ((bits & mask) == mask) atomicOr(bad, 1u);
}

extern "C" __global__ void nexo_cast(const float *x, const Half *, Half *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] = narrow(x[i]);
}
"""


def bundle_parts(data):
  """Keep the two downsamplers and final SE/pooling in their original six-thread sessions."""
  import numpy as np
  import onnx
  require(hashlib.sha256(data).hexdigest() == DEPTH_PINS[FOLDED_PARTS[2][1]][3], 'Changed bundle source')
  model = onnx.load_from_string(data)
  g = model.graph
  shapes = {v.name: v for v in onnx.shape_inference.infer_shapes(model).graph.value_info}
  params = {v.name: onnx.numpy_helper.to_array(v) for v in g.initializer}
  inputs = list(g.input)
  parts, taps, groups = [], [], []
  for start, count, c in ((16, 6, 256), (139, 2, 512)):
    first = shapes[g.node[start].input[0]]
    parts.append(partition_bytes(model, 'bundle'+str(start), inputs, [first]))
    blocks = []
    for i in range(start, start+count*18, 18):
      block = []
      for offset, size in ((0, 9*c), (2, 49*c), (3, 3*c*c), (14, 3*c*c), (15, c)):
        node = g.node[i+offset]
        values = [params[k].ravel() for k in node.input[1:]]
        dtype = np.float16 if offset < 14 else np.float32
        require([v.size for v in values] == ([size] if offset == 15 else [size, 3*c if offset == 3 else c])
                and all(v.dtype == dtype and np.isfinite(v).all() for v in values), 'Invalid bundle weights')
        block.append(np.concatenate(values))
      blocks.append(block)
      taps.append(shapes[g.node[i+16].output[0]])
    groups.append(blocks)
    inputs = [taps[-1]]
  parts.append(partition_bytes(model, 'bundle_pool', inputs, g.output))
  g.output.extend(taps)
  ref = model.SerializeToString()
  pin = hashlib.sha256(b''.join(hashlib.sha256(b).digest() for b in [*parts, ref])).hexdigest()
  require(pin == BUNDLE_PIN, 'Changed bundle cuts '+pin)
  return parts, groups, ref


MIDDLE_PIN = '4c74bc2624885fc4e67ad31e8852321f771278419213c605687d704a2f898c2a'


def middle_parameters(blobs):
  """Pinned ORT 1.23.2 graphs from gelu_2 through add_3. No model or plan writes."""
  import numpy as np
  import onnx
  pin = hashlib.sha256(b''.join(hashlib.sha256(b).digest() for b in blobs)).hexdigest()
  require(pin == MIDDLE_PIN, 'Changed middle source')
  graphs = [onnx.load_from_string(b).graph for b in blobs]
  tables = [{v.name: onnx.numpy_helper.to_array(v) for v in g.initializer} for g in graphs]

  def pack(part, index, size, dtype):
    node = graphs[part].node[index]
    table = tables[part]
    if (part, index) == (1, 3):
      # Use the pinned Gather indices, including the ARM grouped bias convention.
      ix, pair = graphs[1].node[1:3]
      require(np.array_equal(table[ix.input[1]], np.arange(128)//2), 'Unexpected depth indexing')
      values = [table[node.input[1]], table[pair.input[0]][table[pair.input[1]]]]
    else:
      values = [table[v] for v in node.input[1:]]
    data = np.concatenate([v.ravel() for v in values])
    require(data.size == size and data.dtype == dtype and np.isfinite(data).all(), 'Invalid middle weights')
    return data

  blocks = []
  for a, i, b, j, c in ((0, 1, 0, 15, 64), (0, 19, 0, 33, 64), (1, 16, 2, 9, 128), (3, 1, 4, 9, 128)):
    blocks.append([pack(a, i, 10*c, np.float16), pack(a, i+2, 50*c, np.float16), pack(a, i+3, 3*c*(c+1), np.float16),
                   pack(b, j, c*(3*c+1), np.float32), pack(b, j+1, c, np.float32)])
  transition = [pack(1, 3, 50*128, np.float16), pack(1, 4, 129*128, np.float16)]
  graphs[0].output.append(onnx.helper.make_tensor_value_info(graphs[0].node[17].output[0], onnx.TensorProto.FLOAT, [1, 64, 32, 64]))
  first = onnx.load_from_string(blobs[0])
  first.graph.CopyFrom(graphs[0])
  return blocks, transition, first.SerializeToString()


def prepare_middle(suffix, paths, files, gpu):
  from types import SimpleNamespace
  from jetlink.server.backends.trt import cudart as cuda
  blocks, transition, reference = middle_parameters([p.read_bytes() for p in (suffix, *paths)])
  graph = bundle_graph(gpu, cuda, gpu.bundle.launch, blocks, 64, 32, transition=transition)
  return SimpleNamespace(graph=graph, checked=0, frames=0, reference=files.enter_context(sealed_file(reference)))


def middle_runner(middle, paths, create):
  # During qualification feed the CPU chain only its own residuals.
  front = create(middle.reference, 4, True, outputs=2)
  parts = [create(p, n, True, outputs=count) for p, n, count in zip(paths, (6, 2, 6, 2), (2, 1, 2, 1), strict=True)]
  remaining = 24

  def run(source):
    nonlocal remaining, front, parts
    controls = None
    if remaining:
      session, names, _ = front
      second, first = session.run(None, {names[0]: source})
      controls = [first, second]
      inputs = [second]
      for session, names, _ in parts:
        inputs = session.run(None, dict(zip(names, inputs, strict=True)))
        if len(inputs) == 1:
          controls.append(inputs[0])
    result = middle.graph(source, controls, remaining == 24)
    if remaining:
      middle.checked += 4
      remaining -= 1
      if not remaining:
        front = parts = None
    middle.frames += 1
    return result
  return run


def late_transitions(data):
  """Pinned ARM depth-index and pair-bias gathers at the 256/512 channel boundaries."""
  import numpy as np
  import onnx
  require(hashlib.sha256(data).hexdigest() == DEPTH_PINS[FOLDED_PARTS[2][1]][3], 'Changed transition source')
  graph = onnx.load_from_string(data).graph
  params = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
  bridges = {}
  for block, start, c in ((0, 1, 256), (6, 124, 512)):
    ix, pair, depth, point = graph.node[start:start+4]
    require(np.array_equal(params[ix.input[1]], np.arange(c)//2), 'Invalid transition channels')
    bias = params[pair.input[0]][params[pair.input[1]]]
    weights = [np.concatenate((params[depth.input[1]].ravel(), bias)),
               np.concatenate([params[k].ravel() for k in point.input[1:]])]
    require([v.size for v in weights] == [50*c, c*(c+1)] and
            all(v.dtype == np.float16 and np.isfinite(v).all() for v in weights), 'Invalid transition weights')
    bridges[block] = weights
  return bridges


def bundle_graph(gpu, cuda, launch, blocks, c, h, *, transition=None, fused=None):
  import numpy as np
  shape = (1, c, h, h*2)
  middle = transition is not None
  require(not middle or (c == 64 and h == 32 and len(blocks) == 4 and len(transition) == 2), 'Invalid middle layout')
  joined = fused is not None
  require(not joined or (not middle and (c, h, len(blocks)) == (256, 8, 8) and set(fused) == {0, 6}), 'Invalid fused layout')
  initial = (1, 128, 16, 32) if joined else shape
  x, hx, dx = gpu.buffers(initial, np.float32 if middle or joined else np.float16)
  work = gpu.buffers(initial, np.float16)[2] if middle or joined else dx
  if joined:
    bad, hbad, dbad = gpu.buffers((1,), np.uint32)
  skip, temp = (gpu.buffers(shape, np.float16)[2] for _ in range(2))
  expanded = gpu.buffers((3, *shape), np.float32)[2]
  projected = gpu.buffers(shape, np.float32)[2]
  def layout(i):
    if joined and i >= 6:
      return (1, 512, 4, 8)
    return (1, 128, 16, 32) if middle and i >= 2 else shape
  taps = [gpu.buffers(layout(i), np.float32) for i in range(len(blocks))]
  y, hy, dy = taps[-1]
  params = []
  transitions = {2: transition} if middle else fused or {}
  for block in [*blocks, *transitions.values()]:
    params.append([])
    for data in block:
      host, src, dst = gpu.buffers(data.shape, data.dtype)
      np.copyto(host, data)
      cuda.memcpy_h2d_async(dst, src, data.nbytes, gpu.stream)
      cuda.stream_sync(gpu.stream)
      params[-1].append(dst)
  bridges = dict(zip(transitions, params[len(blocks):], strict=True))
  del params[len(blocks):]
  gpu.stack.callback(cuda.stream_sync, gpu.stream)

  def enqueue():
    cuda.memcpy_h2d_async(dx, hx, x.nbytes, gpu.stream)
    if joined:
      cuda.memcpy_h2d_async(dbad, hbad, bad.nbytes, gpu.stream)
    if middle or joined:
      launch(dx, work, work, gpu.stream, (x.size//128, 1, 128), kernel='cast')
    for i, ((tap, _, out), (a, b, up, down, gamma)) in enumerate(zip(taps, params, strict=True)):
      width = tap.shape[1]
      p = tap.size//width
      grid = (max(1, p//128), min(128, p))
      if i in bridges:
        depth, point = bridges[i]
        launch(work, depth, temp, gpu.stream, (width, *grid), kernel='depth', extra=(0,))
        launch(temp, point, expanded, gpu.stream, (width//4, *grid), kernel='expand')
        launch(expanded, work, work, gpu.stream, (tap.size//128, 1, 128), kernel='cast')
        if joined:
          launch(work, 2, dbad, gpu.stream, (tap.size//128, 1, 128), kernel='finite')
      launch(work, a, skip, gpu.stream, (width, *grid), kernel='depth', extra=(3,))
      launch(skip, b, temp, gpu.stream, (width, *grid), kernel='depth', extra=(7,))
      launch(temp, up, expanded, gpu.stream, (3*width//4, *grid), kernel='expand')
      launch(expanded, down, projected, gpu.stream, (width//4, *grid), kernel='project')
      launch(projected, gamma, out, gpu.stream, (width, *grid), kernel='skip', extra=(skip, work))
      if joined and i == 5:
        launch(out, 4, dbad, gpu.stream, (tap.size//128, 1, 128), kernel='finite')
    if joined:
      cuda.memcpy_d2h_async(hbad, dbad, bad.nbytes, gpu.stream)
    cuda.memcpy_d2h_async(hy, dy, y.nbytes, gpu.stream)

  if joined:
    bad.fill(0)
  x.fill(0)
  enqueue()
  cuda.stream_sync(gpu.stream)
  graph = capture_launch(cuda, gpu.stack, gpu.stream, enqueue)

  def run(source, controls, first):
    if joined:
      bad.fill(0)
    require(source.shape == x.shape and source.dtype == x.dtype, 'Unexpected bundle input')
    np.copyto(x, source)
    if first:
      enqueue()
      cuda.stream_sync(gpu.stream)
      require(not joined or bad[0] == 0, 'Invalid plain transition')
      plain = y.tobytes()
    cuda.graph_launch(graph, gpu.stream)
    if controls is not None:
      for v, host, dev in taps[:-1]:
        cuda.memcpy_d2h_async(host, dev, v.nbytes, gpu.stream)
    cuda.stream_sync(gpu.stream)
    require((not joined or bad[0] == 0) and np.isfinite(y).all(), 'Invalid bundle output')
    if first:
      require(plain == y.tobytes(), 'Bundle graph replay drift')
    if controls is not None:
      for i, ((v, _, _), expected) in enumerate(zip(taps, controls, strict=True)):
        require(v.shape == expected.shape and v.dtype == expected.dtype and v.tobytes() == expected.tobytes(),
                f'Bundle drift channels={c} block={i}')
    return y
  return run


def prepare_bundle(path, files, gpu):
  from types import SimpleNamespace
  from jetlink.server.backends.trt import cudart as cuda
  parts, groups, ref = bundle_parts(path.read_bytes())
  launch = compile_stem(gpu.stack, cuda, bundle=True)
  if JETLINK_FUSED:
    graphs = [bundle_graph(gpu, cuda, launch, groups[0]+groups[1], 256, 8, fused=late_transitions(path.read_bytes()))]
    parts = parts[-1:]
  else:
    graphs = [bundle_graph(gpu, cuda, launch, group, c, h) for group, c, h in zip(groups, (256, 512), (8, 4), strict=True)]
  region = SimpleNamespace(times=[], checked=0, parts=[files.enter_context(sealed_file(b)) for b in parts],
                           reference=files.enter_context(sealed_file(ref)))

  def run(index, source, controls):
    start = time.perf_counter_ns()
    window = slice(1, 9) if JETLINK_FUSED else slice(1, 7) if index == 0 else slice(7, 9)
    output = graphs[index](source, None if controls is None else controls[window], region.checked < 8)
    if controls is not None:
      region.checked += window.stop-window.start
    region.times.append((time.perf_counter_ns()-start)*1e-6)
    return output
  region.run = run
  region.launch = launch
  return region


def front_parts(data):
  import numpy as np
  import onnx
  require(hashlib.sha256(data).hexdigest() == ARM_STEM[1], 'Changed front source')
  model = onnx.load_from_string(data)
  g = model.graph
  init = {v.name: onnx.numpy_helper.to_array(v) for v in g.initializer}
  weights = [init[name] for i in (9, 19) for name in g.node[i].input[1:]]
  require([v.shape for v in weights] == [(64, 1, 3, 3), (64,), (64, 64, 1, 1), (64,)]
          and all(v.dtype == np.float32 and np.isfinite(v).all() for v in weights), 'Changed front weights')
  taps = [onnx.helper.make_tensor_value_info(g.node[i].output[0], onnx.TensorProto.FLOAT, [1, 64, h, 2*h])
          for i, h in ((8, 64), (18, 32), (28, 32))]
  ref = partition_bytes(model, 'front_reference', g.input, taps)
  suffix = partition_bytes(model, 'front_cpu', taps[-1:], g.output)
  pin = hashlib.sha256(hashlib.sha256(ref).digest()+hashlib.sha256(suffix).digest()).hexdigest()
  require(pin == FRONT_PIN, 'Changed front cuts '+pin)
  return np.concatenate([v.ravel() for v in weights]), ref, suffix


POLICY_PIN = '741e16076a13d257609bf174dd5cc693325418917e8722aa86a8bf8f9d0f5ca3'
POLICY_KERNEL = r"""
extern "C" __global__ void nexo_policy(const float *x, const float *params, float *y,
                                      const float *skip, unsigned long long relu) {
  // One warp per ARM K panel. Preserve the sequential FMA order inside each panel.
  __shared__ float sums[16][32];
  const int row = blockIdx.x * 32 + threadIdx.x, width = gridDim.x * 32;
  const int panel = threadIdx.y;
  float part = 0.f;
  #pragma unroll 4
  for (int j = panel * 128; j < (panel + 1) * 128; ++j)
    part = __fmaf_rn(x[j], params[(j + 1) * width + row], part);
  sums[panel][threadIdx.x] = part;
  __syncthreads();
  if (panel == 0) {
    float value = params[row];
    for (int i = 0; i < blockDim.y; ++i) value = __fadd_rn(value, sums[i][threadIdx.x]);
    if (skip) value = __fadd_rn(skip[row], value);
    y[row] = relu && value < 0.f ? 0.f : value;
  }
}
"""


def policy_parts(data, constants):
  """Cut only the two single-row FP32 regions of the pinned ARM policy graph."""
  import numpy as np
  import onnx
  require(hashlib.sha256(data).hexdigest() == BOUND_POLICY_SHA, 'Changed policy source')
  model = onnx.load_from_string(data)
  g = model.graph
  require(list(constants) == [v.name for v in g.input[5:]], 'Changed policy bindings')
  values = {v.name: v for v in onnx.shape_inference.infer_shapes(model).graph.value_info}
  init = {v.name: v for v in g.initializer}
  casts = {n.output[0]: n.input[0] for n in g.node if n.op_type == 'Cast'}
  ends = (42, 44, 46, 49, 51, 54, 55, 169, 171, 174, 176, 179, 181, 184, 186, 189, 268, 270, 273, 275, 278, 279, 373, 375, 378, 380, 383)
  taps = [values[g.node[i].output[0]] for i in ends]
  layers = []
  for end in ends:
    if end == 373:  # temporal selection stays on the CPU
      continue
    relu = g.node[end].op_type == 'Relu'
    i = end - int(relu)
    skip = None
    if g.node[i].op_type == 'Add':
      skip = g.node[i].input[0]
      i -= 1
    n = g.node[i]
    x, w, b = n.input
    weight = constants[w]
    bias = onnx.numpy_helper.to_array(init[casts[b]]).astype(np.float32)
    m, k = weight.shape
    require(n.op_type == 'Gemm' and weight.dtype == np.float32 and m in (512, 1024, 2048)
            and k in (512, 1024, 2048) and bias.shape == (m,) and np.isfinite(bias).all(), 'Invalid policy layer')
    layers.append((x, weight, bias, skip, relu, g.node[end].output[0]))
  vision = values['vision/outputs']
  middle = partition_bytes(model, 'policy_history', [taps[6], taps[15], taps[21], *g.input[1:5], *g.input[9:19], *g.input[41:44]],
                           [vision, taps[22]])
  tail = partition_bytes(model, 'policy_output', [vision, taps[-1], *g.input[44:]], g.output)
  g.output.extend(taps)
  parts = (model.SerializeToString(), middle, tail)
  pin = hashlib.sha256(b''.join(hashlib.sha256(v).digest() for v in parts)).hexdigest()
  require(pin == POLICY_PIN, 'Changed policy cuts '+pin)
  return layers, parts


def cuda_policy_graph(gpu, cuda, launch, layers):
  """Upload once. Make one synchronous host crossing for the whole dependent region."""
  import numpy as np
  x, hx, dx = gpu.buffers((1, layers[0][1].shape[1]), np.float32)
  packed, hp, dp = gpu.buffers((sum(w.size+b.size for _, w, b, *_ in layers),), np.float32)
  y, hy, dy = gpu.buffers((sum(b.size for _, _, b, *_ in layers),), np.float32)
  gpu.stack.callback(cuda.stream_sync, gpu.stream)
  pointers = {layers[0][0]: (dx, x.size)}
  commands, views = [], []
  p = offset = 0
  for name, weight, bias, skip, relu, out in layers:
    m, k = weight.shape
    require(pointers[name][1] == k and (skip is None or pointers[skip][1] == m), 'Invalid policy dependency')
    packed[p:p+m] = bias
    packed[p+m:p+m+weight.size].reshape(k, m)[:] = weight.T
    dst = dy + offset*4
    pointers[out] = (dst, m)
    commands.append((pointers[name][0], dp + p*4, dst, m, k, 0 if skip is None else pointers[skip][0], int(relu)))
    views.append(y[offset:offset+m].reshape(1, m))
    offset += m
    p += m + weight.size
  cuda.memcpy_h2d_async(dp, hp, packed.nbytes, gpu.stream)
  cuda.stream_sync(gpu.stream)

  def enqueue():
    cuda.memcpy_h2d_async(dx, hx, x.nbytes, gpu.stream)
    for src, params, dest, width, size, residual, active in commands:
      launch(src, params, dest, gpu.stream, grid=(width//32, 1, 32), rows=size//128, extra=(residual, active))
    cuda.memcpy_d2h_async(hy, dy, y.nbytes, gpu.stream)
  x.fill(0)
  enqueue()
  cuda.stream_sync(gpu.stream)
  graph = capture_launch(cuda, gpu.stack, gpu.stream, enqueue)
  first = True
  def run(value):
    nonlocal first
    require(value.shape == x.shape and value.dtype == x.dtype, 'Invalid policy input')
    np.copyto(x, value)
    if first:
      enqueue()
      cuda.stream_sync(gpu.stream)
      plain = y.tobytes()
    cuda.graph_launch(graph, gpu.stream)
    cuda.stream_sync(gpu.stream)
    require(np.isfinite(y).all(), 'Invalid GPU policy result')
    if first:
      require(y.tobytes() == plain, 'GPU policy replay drift')
      first = False
    return views
  return run


def prepare_policy(path, files, gpu):
  from types import SimpleNamespace
  from jetlink.server.backends.trt import cudart as cuda
  model, constants = path
  layers, parts = policy_parts(model.read_bytes(), constants)
  launch = compile_stem(gpu.stack, cuda, policy=True)
  return SimpleNamespace(parts=[files.enter_context(sealed_file(v)) for v in parts], times=[], checked=0,
                         vision=cuda_policy_graph(gpu, cuda, launch, layers[:22]), temporal=cuda_policy_graph(gpu, cuda, launch, layers[22:]))


def policy_runner(policy, constants, create):
  import numpy as np
  def bind(path, count):
    session, names, _ = create(path, 4, False, outputs=count)
    runner = BoundCPU(session)
    for k in names:
      if k in constants:
        runner.io.bind_cpu_input(k, constants[k])
    live = [k for k in names if k not in constants]
    return lambda values: runner.run({k: values[k] for k in live})

  ref, middle, tail = (bind(path, count) for path, count in zip(policy.parts, (28, 2, 1), strict=True))
  remaining = 24
  def run(values):
    nonlocal remaining, ref
    start = time.perf_counter_ns()
    vision = policy.vision(values['InsertedPrecisionFreeCast_vision/view'])
    elapsed = time.perf_counter_ns()-start
    for i, name in ((6, 'linear_6'), (15, 'relu_36'), (21, 'linear_73')):
      values['InsertedPrecisionFreeCast_vision/'+name] = vision[i]
    heads, selected = middle(values)
    require(np.isfinite(heads).all() and np.isfinite(selected).all(), 'Invalid policy history')
    start = time.perf_counter_ns()
    temporal = policy.temporal(selected)
    policy.times.append((elapsed + (time.perf_counter_ns()-start))*1e-6)
    result, = tail({'vision/outputs': heads, 'InsertedPrecisionFreeCast_policy/relu_3': temporal[-1]})
    if remaining:
      expected = ref(values)
      for i, (a, b) in enumerate(zip([result, *vision, selected, *temporal], expected, strict=True)):
        require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
                f'Policy boundary drift at case {24-remaining}, output {i}')
      policy.checked += 26
      remaining -= 1
      if not remaining:
        ref = None
    return result
  return run


def projection_parts(data):
  """Keep GELU, gamma, skips and grouped convolutions on the original six-thread path."""
  import numpy as np
  import onnx
  from onnx import helper as h
  require(hashlib.sha256(data).hexdigest() == DEPTH_PINS[FOLDED_PARTS[2][1]][3], 'Changed projection source')
  model = onnx.load_from_string(data)
  g = model.graph
  weights = {v.name: v for v in g.initializer}
  inputs = list(g.input)
  parts, params, taps = [], [], []
  for i, n in enumerate(g.node):
    if n.op_type != 'Conv' or not n.input[1].endswith('mlp.fc2.weight'):
      continue
    w, b = (onnx.numpy_helper.to_array(weights[k]) for k in n.input[1:])
    c, height = (256, 8) if len(parts) < 6 else (512, 4)
    require(w.shape == (c, 3*c, 1, 1) and b.shape == (c,) and w.dtype == b.dtype == np.float32
            and g.node[i+2].op_type == 'Add', 'Changed projection weights')
    params.append(np.concatenate((w.ravel(), b)))
    def tensor(name, width, height=height):
      return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, width, height, 2*height])
    skip = tensor(g.node[i+2].input[0], c)
    tap = tensor(n.output[0], c)
    parts.append(partition_bytes(model, f'late{len(parts)}', inputs, [tensor(n.input[0], 3*c), skip]))
    inputs = [tap, skip]
    taps.append(tap)
  parts.append(partition_bytes(model, 'late8', inputs, g.output))
  g.output.extend(taps)
  reference = model.SerializeToString()
  pin = hashlib.sha256(b''.join(hashlib.sha256(b).digest() for b in [*parts, reference])).hexdigest()
  require(len(params) == 8 and pin == LATE_PIN, 'Changed projection cuts '+pin)
  return parts, params, reference


def prepare_late(path, files, gpu):
  from types import SimpleNamespace
  import numpy as np
  from jetlink.server.backends.trt import cudart as cuda
  parts, params, ref = projection_parts(path.read_bytes())
  kernels = []
  launch = compile_stem(gpu.stack, cuda, projection=True)
  for i, weights in enumerate(params):
    c, h = (256, 8) if i < 6 else (512, 4)
    x, host_x, dev_x = gpu.buffers((1, 3*c, h, 2*h), np.float32)
    y, host_y, dev_y = gpu.buffers((1, c, h, 2*h), np.float32)
    w, host_w, dev_w = gpu.buffers(weights.shape, np.float32)
    gpu.stack.callback(cuda.stream_sync, gpu.stream)
    np.copyto(w, weights)
    cuda.memcpy_h2d_async(dev_w, host_w, w.nbytes, gpu.stream)
    cuda.stream_sync(gpu.stream)
    def enqueue(x=x, y=y, host_x=host_x, dev_x=dev_x, dev_w=dev_w, host_y=host_y, dev_y=dev_y, c=c, h=h):
      cuda.memcpy_h2d_async(dev_x, host_x, x.nbytes, gpu.stream)
      launch(dev_x, dev_w, dev_y, gpu.stream, grid=(c//4, 1, 2*h*h))
      cuda.memcpy_d2h_async(host_y, dev_y, y.nbytes, gpu.stream)
    x.fill(0)
    enqueue()
    cuda.stream_sync(gpu.stream)
    graph = capture_launch(cuda, gpu.stack, gpu.stream, enqueue)
    kernels.append((x, y, graph, enqueue))
  late = SimpleNamespace(times=[], checked=0, parts=[files.enter_context(sealed_file(b)) for b in parts],
                         reference=files.enter_context(sealed_file(ref)))
  def project(index, source, expected):
    start = time.perf_counter_ns()
    x, y, graph, plain = kernels[index]
    require(source.shape == x.shape and source.dtype == x.dtype, 'Unexpected projection input')
    np.copyto(x, source)
    if late.checked < 8:
      plain()
      cuda.stream_sync(gpu.stream)
      baseline = y.copy()
    cuda.graph_launch(graph, gpu.stream)
    cuda.stream_sync(gpu.stream)
    require(np.isfinite(y).all(), 'Invalid GPU projection')
    if late.checked < 8:
      require(baseline.tobytes() == y.tobytes(), 'GPU projection replay drift')
    if expected is not None:
      check_projection(late.checked, index, y, expected)
      late.checked += 1
    late.times.append((time.perf_counter_ns()-start)*1e-6)
    return y
  late.run = project
  return late


def check_projection(count, index, actual, expected):
  import numpy as np
  require(count % 8 == index and actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32,
          'Invalid projection boundary')
  diff = int(np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32)))
  if diff:
    raise ValueError(f'Projection drift frame={count//8} block={index} changed={diff} max_abs={np.abs(actual-expected).max()}')


def stem_parameters(data):
  import numpy as np
  import onnx
  from onnx import numpy_helper
  require(hashlib.sha256(data).hexdigest() == ARM_STEM[0], 'Changed CUDA stem source')
  g = onnx.load_from_string(data).graph
  weights = {w.name: numpy_helper.to_array(w) for w in g.initializer}
  mean, std, kernel = (weights[n.input[1]] for n in g.node[2:5])
  bias = weights[g.node[4].input[2]]
  require([v.name for v in g.input] == list(IMAGES) and np.all(mean == 127.5) and np.all(std == 63.75)
          and kernel.shape == (64, 24, 3, 3) and bias.shape == (64,)
          and all(a.dtype == np.float32 and np.isfinite(a).all() for a in (mean, std, kernel, bias)), 'Changed stem constants')
  return np.concatenate((pixel_table(), kernel.ravel(), bias))


def compile_stem(stack, cuda, *, projection=False, policy=False, front=False, bundle=False):
  import ctypes as c
  try:
    from cuda.bindings import driver, nvrtc
  except ImportError:
    from cuda import cuda as driver, nvrtc

  def checked(result):
    error, *values = result
    require(int(error) == 0, f'Jetlink CUDA stem failed: {error}')
    return values[0] if len(values) == 1 else tuple(values)

  device = cuda.check(cuda._rt.cudaGetDevice())
  _, major, minor = cuda.device_name(device)
  require((major, minor) == (8, 7) and cuda.check(cuda._rt.cudaGetDeviceProperties(device)).integrated, 'Expected Orin GPU')
  source = FRONT_KERNEL if front else POLICY_KERNEL if policy else LATE_KERNEL if projection else STEM_KERNEL
  if bundle:
    source = FRONT_KERNEL + LATE_KERNEL + BUNDLE_KERNEL
  program = checked(nvrtc.nvrtcCreateProgram(source.encode(), b'nexo_stem.cu', 0, [], []))
  try:
    options = [b'--gpu-architecture=compute_87', b'--fmad=false', b'--ftz=false']
    checked(nvrtc.nvrtcCompileProgram(program, len(options), options))
    size = checked(nvrtc.nvrtcGetPTXSize(program))
    require(0 < size <= 1 << 20, 'Invalid stem PTX size')
    ptx = bytes(size)
    checked(nvrtc.nvrtcGetPTX(program, ptx))
  finally:
    checked(nvrtc.nvrtcDestroyProgram(program))
  module = checked(driver.cuModuleLoadData(ptx))
  stack.callback(lambda: checked(driver.cuModuleUnload(module)))
  name = b'nexo_front' if front else b'nexo_policy' if policy else b'nexo_project' if projection else b'nexo_stem'
  names = {k: ('nexo_'+k).encode() for k in ('depth', 'expand', 'project', 'skip', 'cast', 'finite')} if bundle else {None: name}
  functions = {k: checked(driver.cuModuleGetFunction(module, symbol)) for k, symbol in names.items()}

  def launch(image, weights, output, stream, grid=(64, 8, 128), *, rows=1, extra=(), kernel=None):
    args = tuple(c.c_uint64(v) for v in (image, weights, output, *extra))
    pointers = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
    checked(driver.cuLaunchKernel(functions[kernel], grid[0], grid[1], 1, grid[2], rows, 1, 0, stream, c.addressof(pointers), 0))
  return launch


def capture_launch(cuda, stack, stream, enqueue):
  cuda.stream_begin_capture(stream)
  try:
    enqueue()
  except BaseException:
    try:
      cuda.graph_destroy(cuda.stream_end_capture(stream))
    finally:
      raise
  graph = cuda.stream_end_capture(stream)
  try:
    graph_exec = cuda.graph_instantiate(graph)
    require(graph_exec is not None, 'Missing CUDA graph')
    stack.callback(cuda.graph_exec_destroy, graph_exec)
  finally:
    cuda.graph_destroy(graph)
  return graph_exec


@contextmanager
def jetlink_stem(prefix, samples, progress, *, front=None):
  import ctypes as c
  from contextlib import ExitStack
  from types import SimpleNamespace
  import numpy as np
  import onnxruntime as ort
  from jetlink.server.backends.trt import cudart as cuda
  params = stem_parameters(prefix.read_bytes())
  with ExitStack() as stack:
    progress['phase'] = 'stem_nvrtc'
    stream = cuda.stream_create()
    stack.callback(cuda.stream_destroy, stream)
    launch = compile_stem(stack, cuda)

    def buffers(shape, dtype):
      size = math.prod(shape)*np.dtype(dtype).itemsize
      host = cuda.host_alloc(size)
      stack.callback(cuda.host_free, host)
      dev = cuda.malloc(size)
      stack.callback(cuda.free, dev)
      require(int(host) > 0 and int(dev) > 0, 'Invalid CUDA stem buffers')
      view = np.frombuffer((c.c_ubyte*size).from_address(int(host)), dtype=dtype).reshape(shape)
      return view, int(host), int(dev)

    image, ih, idata = buffers((2, 12, 128, 256), np.uint8)
    stages = [buffers((1, 64, 64, 128), np.float32)]
    if front is not None:
      extra, reference = front
      activate = compile_stem(stack, cuda, front=True)
      stages.extend(buffers((1, 64, h, 2*h), np.float32) for h in (64, 32, 32))
      params = np.concatenate((params, extra))
    weights, wh, wdata = buffers(params.shape, np.float32)
    output, oh, odata = stages[-1]
    stack.callback(cuda.stream_sync, stream)
    np.copyto(weights, params, casting='no')
    cuda.memcpy_h2d_async(wdata, wh, weights.nbytes, stream)
    cuda.stream_sync(stream)
    times = []
    graph_exec = None

    def enqueue():
      cuda.memcpy_h2d_async(idata, ih, image.nbytes, stream)
      launch(idata, wdata, stages[0][2], stream)
      if front is not None:
        for i in range(3):
          target, _, ptr = stages[i+1]
          activate(stages[i][2], wdata + (params.size-extra.size)*4, ptr, stream, grid=(target.size//128, 1, 128), extra=(i,))
      cuda.memcpy_d2h_async(oh, odata, output.nbytes, stream)

    def run(feeds):
      start = time.perf_counter_ns()
      for i, name in enumerate(IMAGES):
        a = feeds[name]
        require(a.shape == (1, 12, 128, 256) and a.dtype == np.uint8, 'Invalid GPU camera tensor')
        np.copyto(image[i], a[0], casting='no')
      if graph_exec is None:
        enqueue()
      else:
        cuda.graph_launch(graph_exec, stream)
      cuda.stream_sync(stream)
      require(np.isfinite(output).all(), 'Nonfinite GPU stem')
      times.append((time.perf_counter_ns()-start)*1e-6)
      return output

    def controls(feeds):
      run(feeds)
      if front is not None:
        # Inspect intermediate tensors only during qualification. Timed replay returns the last activation.
        for a, host, dev in stages[:-1]:
          cuda.memcpy_d2h_async(host, dev, a.nbytes, stream)
        cuda.stream_sync(stream)
      return [a for a, _, _ in stages]

    progress['phase'] = 'stem_capture'
    first = next(iter(samples.values()))[0][0]
    plain = [a.tobytes() for a in controls(first)]
    graph_exec = capture_launch(cuda, stack, stream, enqueue)
    require(plain == [a.tobytes() for a in controls(first)], 'CUDA graph replay drift')
    del plain
    progress['phase'] = 'stem_boundary'
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    ref = ort.InferenceSession(str(prefix), sess_options=options, providers=['CPUExecutionProvider'])
    check = None if front is None else ort.InferenceSession(str(reference), sess_options=options, providers=['CPUExecutionProvider'])
    count = 0
    for batch in samples.values():
      for feeds, *_ in batch:
        targets = list(ref.run(None, {k: feeds[k] for k in IMAGES}))
        if check is not None:
          targets.extend(check.run(None, {'InsertedPrecisionFreeCast_vision/conv2d': targets[0]}))
        for i, (expected, actual) in enumerate(zip(targets, controls(feeds), strict=True)):
          require(expected.shape == actual.shape and expected.dtype == actual.dtype, 'Changed ARM stem shape')
          diff = int(np.count_nonzero(expected.view(np.uint32) != actual.view(np.uint32)))
          if diff:
            raise ValueError(f'Stem mismatch case={count}, tap={i}, mismatched_elements={diff}, max_abs={np.abs(expected-actual).max()}')
        count += 1
    require(count == 24, 'Missing ARM stem controls')
    del ref, check, targets
    yield SimpleNamespace(run=run, times=times, checked=count, stack=stack, buffers=buffers, stream=stream,
                          front_checks=count*(len(stages)-1))


@contextmanager
def panel_gc_window():
  """Carrot daemon policy scoped to a single bounded bench session in a private process."""
  import gc
  enabled = gc.isenabled()
  if enabled:
    gc.disable()
  try:
    yield
  finally:
    if enabled:
      gc.enable()


def home_reply_fd(scope):
  """Open before warm-up, so file setup never delays the first measured request."""
  try:
    return scope.enter_context(open('/proc/thread-self/schedstat', 'rb', buffering=0)).fileno()
  except OSError:
    return None


def watch_home_replies(link, fd):
  for index, lane in enumerate((*link.links, link.reserve)):
    lane.reply_lane = index
    lane.reply_fd = fd
    lane.slow_writes = 0
    lane.slowest = None


def home_fault_line(prefix, event, *, fd=None):
  # Leave the SSH readiness pipe untouched during normal inference.
  line = prefix + json.dumps(event, separators=(',', ':')).encode() + b'\n'
  try:
    target = USB_READY if fd is None else fd
    if len(line) <= 512 and select.select([], [target], [], 0)[1]:
      os.write(target, line)
  except (OSError, ValueError):
    pass


def home_monitor_stop(exc, child):
  """Report a sanitized reason before stop_child can bypass the worker's socket hooks."""
  reason = {'Resident guard lost': 'guard', 'Resident disk lost': 'disk', 'Resident deadline lost': 'deadline',
            'Resident worker failed': 'worker'}.get(str(exc), 'monitor')
  if str(exc).startswith('Resident memory budget exceeded:'):
    reason = 'memory_floor'
  home_fault_line(b'NEXO_MON1 ', dict(reason=reason, exitcode=getattr(child, 'exitcode', None)), fd=1)


def home_stop_observer(link):
  """ExitStack hook. Emit progress before closing sockets, without swallowing the original exception."""
  def report(_, exc, tb):
    if exc is None or any((getattr(lane, 'last_send', None) or {}).get('failed') for lane in (*link.links, link.reserve)):
      return  # The failing writer has already attempted a more precise TX1 record.
    panel = getattr(link, 'panel_clock', None)
    io = home_reference_error(exc)
    code = int(io[6:]) if io.startswith('errno=') else 0
    if io in ('timeout', 'peer_closed'):
      reason = io
    elif isinstance(exc, OSError):
      reason = 'io'
    elif str(exc).startswith('Jetson original output drift at frame '):
      reason = 'output_drift'
    else:
      reason = {'Renderer process exited': 'renderer_exit', 'Renderer stalled': 'renderer_stall',
                'Invalid bench authentication': 'authentication', 'Invalid bench sequence or length': 'sequence',
                'Bad renderer receipt': 'renderer_receipt', 'Stale renderer receipt': 'renderer_receipt',
                'Invalid SIM panel write': 'renderer_receipt'}.get(str(exc), 'validation' if isinstance(exc, ValueError) else 'worker')
    # Count only authenticated requests and fully returned send calls, including the split opening.
    received, replied = getattr(link, 'received', 0), getattr(link, 'replied', 0)
    home_fault_line(b'NEXO_STOP1 ', dict(reason=reason, errno=code, received=received, replied=replied, pending=len(link.pending),
                                        rows=len(getattr(panel, 'rows', ())), skipped=getattr(panel, 'missing', 0),
                                        late=getattr(panel, 'late_total', 0)))
  return report


def home_reply_event(lane, parts, queued):
  """Carrot session.py logs slow sends after the reply. Keep only the peak per lane until teardown."""
  info = lane.last_send
  index, seq = lane.reply_lane, info['seq']
  # The reserve has its own sequence. Its body starts with the original
  # frame sequence, except for the final receipt. Never serialize the body.
  frame = seq-1
  if index == 2:
    body = parts[1]
    frame = SOAK_FRAMES+1 if body == b'end' else int.from_bytes(body[:4], 'little')-1
  end = home_runqueue_ns(lane.reply_fd) if queued is not None else None
  delta = end-queued if end and end >= queued else None
  event = dict(lane=index, seq=seq, frame=frame, bytes_written=info['bytes_written'],
               wall_ns=round(info['elapsed_s']*1e9), budget_ns=round(info['budget_s']*1e9),
               cpu_ns=info['cpu_ns'], runqueue_ns=delta, sendmsg_ns=info.get('sendmsg_ns', 0))
  if 'auth_ns' in info:
    event['auth_ns'] = info['auth_ns']
  if not info['failed']:
    if event['wall_ns'] <= 10_000_000:
      return
    lane.slow_writes += 1
    if lane.slowest is None or event['wall_ns'] > lane.slowest['wall_ns']:
      lane.slowest = event
    return
  # A TCP reset can reach the controller before the worker report. Use the
  # existing SSH readiness pipe only on failure, before unwinding the listener.
  event['stage'] = info.get('late_stage', 'io')
  home_fault_line(b'NEXO_TX1 ', event)


def bench_tcp(sock):
  """Carrot-style direct I/O confined to private, nonblocking bench sockets."""
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  from openpilot.tools.jetson.transport import base

  class Direct(JetlinkNcmTcpTransport):
    direct_writes = wait_writes = 0
    direct_reads = wait_reads = 0
    idle_probe = False

    def _read_limit(self, missing):
      # Only authenticated home duplicates. Read no further than one minimum
      # message (JLNK header, SHA-256 tag, one byte) even with a partial header.
      # A scheduling pause after recv_into cannot strand an already queued prefix.
      if HOME_HUD and self.idle_probe and self.rx.available < self.wire_protocol.HEADER_SIZE:
        return self.wire_protocol.HEADER_SIZE+33-self.rx.available
      return super()._read_limit(missing)

    def _wait_read(self, dest, timeout):
      try:
        return super()._read_into(dest, timeout)
      except self.error_type as exc:
        self.peer_eof = str(exc) == 'NCM peer disconnected' or str(exc.__cause__) == 'NCM peer disconnected'
        raise

    def _read_into(self, dest, timeout):
      # No second wait for an incomplete idle duplicate.
      if not HOME_HUD or self.sock.getblocking():
        return self._wait_read(dest, timeout)
      end = None if timeout is None else time.monotonic()+timeout
      if timeout is not None and timeout <= 0:
        return 0
      try:
        n = self.sock.recv_into(dest, dest.nbytes)
      except (BlockingIOError, InterruptedError):
        if self.idle_probe:
          # _fill keeps the committed prefix. A redundant read must not
          # enter another select or spin into the next scheduled release.
          raise base.LinkTimeout('Incomplete idle duplicate') from None
        self.wait_reads += 1
        left = None if end is None else end-time.monotonic()
        if left is not None and left <= 0:
          return 0
        return self._wait_read(dest, left)
      except (OSError, ValueError) as exc:
        raise self.error_type(f'NCM receive failed: {exc}') from exc
      if not n:
        self.peer_eof = True
        raise self.error_type('NCM peer disconnected')
      self.direct_reads += 1
      return n

    if HOME_HUD:
      def send_tagged(self, secret, kind, seq, payload, timeout):
        return self.send(kind, seq, (None, payload), timeout=timeout, tag_key=secret)

      def _send_small(self, kind, seq, tag, payload, budget):
        # Fixed, unpadded Jetlink v2 messages only. Reuse the same deadline,
        # sendmsg path and partial-write advancement as the general sender.
        self.last_send = dict(kind=int(kind), seq=seq, budget_s=budget, bytes_written=0, failed=False)
        self._send_deadline = self.write_end
        try:
          header = self.wire_protocol.pack_header(kind, seq, len(tag)+len(payload), 0)
          prefix = header+tag
          size = len(prefix)+len(payload)
          bufs = [memoryview(prefix), memoryview(payload)]
          while bufs:
            count = self._write(bufs)
            if count <= 0:
              raise self.error_type('peer went away during send')
            if self.last_send['bytes_written'] == size:
              return
            bufs = base.advance(bufs, count)
        except Exception:
          self.last_send['failed'] = True
          self.close()
          raise
        finally:
          self._send_deadline = None

    def send(self, msg_type, seq, parts=(), flags=0, timeout=None, *, tag_key=None):
      if not HOME_HUD and tag_key is None:
        return super().send(msg_type, seq, parts, flags, timeout)
      started = time.monotonic()
      cpu = time.thread_time_ns()
      budget = .5 if timeout is None else timeout
      self.write_end = started + budget
      self.write_stage = 'before_write'
      fd = getattr(self, 'reply_fd', None)
      queued = home_runqueue_ns(fd) if fd is not None else None
      auth_ns = None
      try:
        if tag_key is not None:
          # Do not restart the lane budget after authentication. A late intake
          # must fail before usb_serve can run the model or advance feedback.
          before = time.monotonic()
          try:
            if before >= self.write_end:
              raise self.error_type('NCM send expired before authentication')
            self.write_stage = 'auth'
            parts = (usb_tag(tag_key, msg_type, seq, parts[1]), parts[1])
            after = time.monotonic()
            auth_ns = round((after-before)*1e9)
            if after >= self.write_end:
              raise self.error_type('NCM authentication finished after deadline')
          except Exception:
            if self.write_stage == 'auth' and auth_ns is None:
              auth_ns = round((time.monotonic()-before)*1e9)
            # The base sender has not initialized the record for this sequence.
            self.last_send = dict(kind=int(msg_type), seq=seq, budget_s=budget, bytes_written=0, failed=True)
            self.close()
            raise
        self.write_stage = 'framing'
        wire = self.wire_protocol
        if (tag_key is not None and not flags and not self.write_chunk and not self.tx_align
            and type(parts[1]) is bytes and 0 < len(parts[1]) <= 8192 and len(parts[0])+len(parts[1]) <= base.MAX_MESSAGE
            and (wire.HEADER_SIZE+len(parts[0])+len(parts[1])) % wire.PACKET_MULTIPLE):
          self._send_small(msg_type, seq, *parts, budget)
        else:
          super().send(msg_type, seq, parts, flags, timeout)
      finally:
        # _write caps the inherited deadline. Account for final buffer
        # advancement as well, even if all bytes reached the socket.
        if auth_ns is not None:
          self.last_send['auth_ns'] = auth_ns
        self.last_send['cpu_ns'] = time.thread_time_ns()-cpu
        finished = time.monotonic()
        self.last_send['elapsed_s'] = finished-started
        if finished >= self.write_end:
          self.last_send.update(late_stage=self.write_stage, overrun_ns=round((finished-self.write_end)*1e9))
          if not self.last_send['failed']:
            self.last_send['failed'] = True
            self.close()
        if (self.last_send['failed'] or finished-started > .010) and hasattr(self, 'reply_lane'):
          home_reply_event(self, parts, queued)
      if finished >= self.write_end:
        raise self.error_type('NCM send finished after deadline')

    def _write(self, bufs):
      if not HOME_HUD:
        return self._write_once(bufs)
      self._send_deadline = min(self._send_deadline, self.write_end)
      self.write_stage = 'before_write'
      count = self._write_once(bufs)
      self.write_stage = 'finish'
      if time.monotonic() >= self.write_end:
        self.write_stage = 'partial' if count < sum(b.nbytes for b in bufs) else 'complete'
        raise self.error_type('NCM write returned after deadline')
      return count

    def _write_once(self, bufs):
      if hasattr(self.sock, 'sendmsg') and not self.sock.getblocking():
        waited = False
        while True:
          self._write_timeout()
          if HOME_HUD:
            start = time.perf_counter_ns()
          try:
            count = self.sock.sendmsg(bufs)
          except (BlockingIOError, InterruptedError):
            if not HOME_HUD:
              break
            count = None
          except (OSError, ValueError) as exc:
            raise self.error_type(f'NCM send failed: {exc}') from exc
          finally:
            if HOME_HUD:
              info = self.last_send
              info['sendmsg_ns'] = info.get('sendmsg_ns', 0) + time.perf_counter_ns()-start
          if count is not None:
            self.last_send['bytes_written'] += count
            self.direct_writes += int(not waited)
            return count
          # A writable notification may itself arrive late. Recheck before retrying.
          self.wait_writes += 1
          waited = True
          self.write_stage = 'writable_wait'
          if not select.select([], [self.sock], [], self._write_timeout())[1]:
            raise self.error_type('NCM send wait expired')
      self.wait_writes += 1
      return super()._write(bufs)

  return Direct(sock)


def panel_statistics(link, panel, warm_digest):
  stats = dict(warmup_sha256=warm_digest, reply_windows=link.reply_windows,
               panel20=panel if isinstance(panel, dict) else panel.summary())
  if HOME_HUD:
    stats['recv_into'] = home_read_counts(link)
    stats['single_retrans_windows'] = link.single_retrans_windows
    lanes = (*link.links, link.reserve)
    if hasattr(lanes[0], 'slow_writes'):
      stats['writes_over_10ms'] = sum(lane.slow_writes for lane in lanes)
      if stats['writes_over_10ms']:
        stats['peak_reply_write'] = max((lane.slowest for lane in lanes if lane.slowest), key=lambda row: row['wall_ns'])
  return stats


def home_read_counts(link):
  # Counts include warm-up. These are read calls, not packets or delivered frames.
  return [dict(direct=lane.direct_reads, fallback=lane.wait_reads) for lane in (*link.links, link.reserve)]


def tune_home_tail(encoder, native, dummy):
  """Compare both later blocks with the original row predictor before enabling either."""
  import numpy as np
  import zlib
  source = np.frombuffer(dummy, np.uint8, IMAGE_SIZE//2).reshape(6, 128, 256)
  original = np.empty(120*512+2*128*256, np.uint8)
  y = original[:120*512].reshape(120, 512)
  uv = original[y.size:].reshape(2, 128, 256)
  result = np.empty_like(original)
  mid, end = result[:48*512], result[48*512:]

  def numpy_rows():
    OpeningBlocks.luma(source[:, 68:92], y[:48])
    OpeningBlocks.last_rows(source, y[48:], uv)

  def native_rows():
    native.rest(source, mid, False)
    native.rest(source, end, True)

  def compare(a, b):
    costs = [[], []]
    for j in (0, 1, 1, 0, 0, 1):
      start = time.thread_time_ns()
      (a, b)[j]()
      costs[j].append(time.thread_time_ns()-start)
    return [sorted(values)[1] for values in costs]

  numpy_rows()
  np.bitwise_not(original, out=result)
  native_rows()
  require(np.array_equal(result, original), 'Opening tail mismatch')
  costs = compare(numpy_rows, native_rows)
  if costs[1]*100 < costs[0]*95:
    encoder.pack_rest = native.rest
  details = dict(tail_cpu_ns=costs)
  if native.crc is not None:
    # Test unequal views and an unaligned start, independent of the timed photograph.
    for image in (dummy, bytes(IMAGE_SIZE), memoryview(b'!'+dummy[:-1]+b'\xff')[1:]):
      require(native.crc(image) == zlib.crc32(image), 'Image CRC mismatch')
    crc_cost = compare(lambda: zlib.crc32(dummy), lambda: native.crc(dummy))
    details['crc_cpu_ns'] = crc_cost
    if crc_cost[1]*100 < crc_cost[0]*95:
      encoder.image_crc = native.crc
  return details


def prepare_home_codec(guard):
  """Overlap local preparation with the independent Jetson reference, before any reset or timed request."""
  import numpy as np
  import zstandard as zstd
  require(HOME_HUD and JETLINK_RENDERER, 'Detached codec preparation only')
  guard()
  native = home_native_overlap()
  guard()
  encoder = StreamEncoder(StripCompressor(zstd.ZstdCompressor(level=1), None))
  encoder.prepare_opening()
  workspace = encoder.opening
  start = time.monotonic()
  noise = np.random.default_rng(0).integers(0, 8, (6, 128, 256), dtype=np.uint8)
  overlap = encoder.tune_overlap(noise, native)
  # Use the existing fast raster match length on verified compact strips only.
  # One compression pass, no per-frame trial, no change to the fallback codec.
  params = zstd.ZstdCompressionParameters.from_level(1, strategy=zstd.STRATEGY_FAST, min_match=7, write_content_size=0)
  encoder.strip_codec = zstd.ZstdCompressor(compression_params=params)
  sample = memoryview(noise).cast('B')[:len(encoder.scratch)]
  test = encoder.strip_codec.compress(sample)
  require(zstd.ZstdDecompressor().decompress(test, max_output_size=len(sample)) == sample, 'Strip codec self-check failed')
  dummy = noise.tobytes()+noise[..., ::-1].tobytes()
  if native is not None:
    overlap.update(tune_home_tail(encoder, native, dummy))
    # Prove the alternate boundary on this compiler before either native
    # transform can be selected. The actual camera pair is never sampled here.
    expected = np.empty((184, 512), np.uint8)
    OpeningBlocks.luma(noise[:, :92], expected)
    scratch = np.bitwise_not(expected)
    require(native.pack(dummy, None, scratch[:104], short=True), 'Short opening rejected')
    native.rest(noise, scratch[104:], False, short=True)
    require(np.array_equal(scratch, expected), 'Short opening transform mismatch')
  if encoder.native_equal is not None:
    # Compare both new representations with the existing transform on warm-up noise.
    pack = encoder.native_equal.pack
    head = np.empty((136, 512), np.uint8)
    OpeningBlocks.luma(noise[:, :68], head)
    require(pack(dummy, None, workspace[0]) and head.tobytes() == workspace[0][:head.size], 'Opening transform mismatch')
    shifted = np.roll(noise, 1, axis=2).tobytes()+np.roll(noise, -1, axis=1).tobytes()
    prior = noise.tobytes()*2
    baseline = motion_strips(shifted, prior, bytes((13, 7)), compact=True, state=bytes(RAW_SIZE-IMAGE_SIZE))
    size = len(baseline)-(RAW_SIZE-IMAGE_SIZE)
    require(pack(shifted, prior, encoder.scratch) and encoder.scratch[:size] == baseline[:size], 'Edge transform mismatch')
    require(not pack(prior, None, workspace[0]) and not pack(dummy, prior, encoder.scratch), 'Changed input accepted')
    # Time only the transforms, on this CPU. The two decisions are independent.
    views = np.frombuffer(dummy, np.uint8).reshape(2, 6, 128, 256)
    def original_head():
      np.equal(views[0].view('<u8'), views[1].view('>u8')[..., ::-1], out=encoder.matches.reshape(6, 128, 32))
      if encoder.matches.all():
        OpeningBlocks.luma(views[0, :, :68], head)
    def original_edges():
      motion_strips(shifted, prior, bytes((13, 7)), compact=True, state=empty, workspace=encoder)
    empty = bytes(RAW_SIZE-IMAGE_SIZE)
    costs = [[], [], [], []]
    compare = (original_head, lambda: pack(dummy, None, workspace[0]), original_edges, lambda: pack(shifted, prior, encoder.scratch))
    for order in ((0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 0, 1)):
      for j in order:
        begin = time.thread_time_ns()
        compare[j]()
        costs[j].append(time.thread_time_ns()-begin)
    a, b, c, d = (sorted(samples)[1] for samples in costs)
    encoder.head_pack = pack if b*100 < a*95 else None
    encoder.pack = pack if d*100 < c*95 else None
    overlap.update(head_cpu_ns=[a, b], edges_cpu_ns=[c, d])
  block = encoder.initial(dummy, bridge_state(np.zeros(524, np.float32)), pipeline=True, three_way=True)
  block.middle_block()
  block.finish()
  encoder.opening = workspace
  elapsed = round((time.monotonic()-start)*1000, 6)
  require(0 < elapsed <= OUTAGE_MS, 'Expired local codec warm-up')
  guard()
  return encoder, dict(overlap=overlap, local_codec_warmup_ms=elapsed, prepared_before_resets=True,
                       strip_zstd_min_match=7, strip_self_check=True,
                       native_opening_tail=encoder.pack_rest is not None, native_image_crc=encoder.image_crc is not None,
                       native_opening=encoder.head_pack is not None, native_packing=encoder.pack is not None)


def window_prime(i, secret):
  """Authenticated zeros on the existing sockets only, never a photo or a state transition."""
  remaining = PANEL_WARMUPS - i
  if JETLINK_RENDERER and HOME_HUD and remaining in (2, 1):
    return HOME_PRIMES[-remaining], secret+b'home-prime'+bytes([i])
  if JETLINK_RENDERER and remaining == 1:
    return 12288, secret+b'prime'
  return 0, None


def warm_candidate(link, secret, guard, *, prepared=None):
  """Carrot's reset warm-up. Never supply the timed photograph or reference output."""
  import numpy as np
  import zstandard as zstd
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  if HOME_HUD:
    require(prepared is not None, 'Missing home codec preparation')
    encoder, report = prepared
    mss = request_mss(link)
    encoder.compressor.target = min(mss) if mss else None
  else:
    encoder = StreamEncoder(StripCompressor(zstd.ZstdCompressor(level=1), request_mss(link)))
    encoder.compressor.dense = None
    encoder.prepare_opening()
    report = {}
  workspace = encoder.opening
  image, state = bytes(IMAGE_SIZE), bridge_state(np.zeros(524, np.float32))
  durations, digest = [], None
  for i in range(PANEL_WARMUPS):
    guard()
    start = time.monotonic()
    deadline = start + OUTAGE_MS*.001
    size, domain = window_prime(i, secret)
    if size:
      if HOME_HUD:
        sample = dict(reset=i+1, bytes_per_lane=size, before=opening_windows(link))
        # Exercise both adaptive first-block boundaries with zeros. usb_stream
        # independently re-reads TCP_INFO before choosing the real boundary.
        encoder.short_head = i == PANEL_WARMUPS-1
        encoder.medium_head = i == PANEL_WARMUPS-2
      for lane, sock in enumerate((*link.links, link.reserve)):
        remaining = deadline-time.monotonic()
        require(remaining > 0, 'Expired window prime')
        usb_send(sock, domain+bytes([lane]), Msg.INFER_REQ, 1, bytes(size), timeout=remaining)
      require(time.monotonic() < deadline, 'Late window prime')
    key = secret+b'warm'+bytes([i])
    payload = encoder.initial(image, state, pipeline=True, three_way=True)
    split_send(link, key, Msg.INFER_REQ, payload, deadline)
    encoder.opening = workspace  # finish() flushed the Zstd frame. The next input overwrites every byte.
    remaining = deadline-time.monotonic()
    require(remaining > 0, 'Expired warm-up send')
    reply = usb_receive(link.links[0], key, Msg.INFER_RESP, 1, 5164, timeout=remaining)
    bridge_values(reply)
    current = hashlib.sha256(reply[12:]).hexdigest()
    require(digest is None or digest == current, 'Warm-up output drift')
    digest = current
    elapsed = (time.monotonic()-start)*1000
    require(0 < elapsed <= OUTAGE_MS, 'Expired warm-up reply')
    durations.append(round(elapsed, 6))
    if size and HOME_HUD:
      sample['after'] = opening_windows(link)
      report.setdefault('window_primes', []).append(sample)
      encoder.short_head = False
      encoder.medium_head = False
  report.update(reset_frames=len(durations), output_sha256=digest, roundtrip_ms=durations)
  guard()
  link.warm_encoder = encoder
  return report


def serve_warmup(link, secret, restore, spec, session, gpu, run, *, scope=None):
  """Reuse GPU buffers and reset all four Jetlink queues before each request and the first timed photo."""
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  zero = np.zeros(524, np.float32)
  expected = bytes(IMAGE_SIZE)+bridge_state(zero)
  lanes = (*link.links, link.reserve)
  if HOME_HUD and scope is not None:
    reply_fd = home_reply_fd(scope)
  for i in range(PANEL_WARMUPS):
    if hasattr(link, 'panel_clock'):
      link.panel_clock.check()
    key = secret+b'warm'+bytes([i])
    deadline = time.monotonic()+OUTAGE_MS*.001
    size, domain = window_prime(i, secret)
    if size:
      for lane, sock in enumerate(lanes):
        remaining = deadline-time.monotonic()
        require(remaining > 0, 'Expired window prime')
        require(usb_receive(sock, domain+bytes([lane]), Msg.INFER_REQ, 1, size, timeout=remaining) == bytes(size),
                'Invalid window prime')
      require(time.monotonic() < deadline, 'Late window prime')
    packet = split_receive(lanes, key, Msg.INFER_REQ, RAW_SIZE+5, deadline)
    raw = restore(packet, b'')
    require(raw == expected, 'Nonzero warm-up input')
    started = time.perf_counter_ns()
    run.reset()
    image = np.frombuffer(raw, np.uint8, IMAGE_SIZE).reshape(spec.warped_shape)
    result = run(image, zero)
    reply = bridge_reply(result, time.perf_counter_ns()-started, 0)
    remaining = deadline-time.monotonic()
    require(remaining > 0, 'Expired warm-up inference')
    usb_send(lanes[0], key, Msg.INFER_RESP, 1, reply, timeout=remaining)
  reset_warm_session(run, session, gpu)
  if HOME_HUD and scope is not None:
    watch_home_replies(link, reply_fd)
    scope.push(home_stop_observer(link))
  return hashlib.sha256(reply[12:]).hexdigest()


def reset_warm_session(run, session, gpu):
  run.reset()
  require(len(gpu.times) == gpu.middle.frames == len(gpu.policy.times) == len(gpu.bundle.times) == PANEL_WARMUPS,
          'Incomplete GPU warm-up')
  for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
    require(len(row) == PANEL_WARMUPS, 'Incomplete warm-up profile')
    row.clear()
  gpu.middle.frames = 0


def panel_generator():
  from openpilot.tools.nexo_usb.inference import photo_frame
  return photo_frame


def panel_seed(link, key, planes=None, *, check=None):
  """Transfer a single fixed-size six-plane fixture before any CPU requests."""
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  import numpy as np
  sending = planes is not None
  if sending:
    require(planes.dtype == np.uint8 and planes.shape == (6, 128, 256), 'Invalid panel planes')
    raw = planes.tobytes()
  else:
    raw = bytearray()
  for i in range(12):
    if check is not None:
      check()
    if sending:
      usb_send(link, key, Msg.INFER_REQ, i+1, raw[i*16384:(i+1)*16384], timeout=.25)
    else:
      chunk = usb_receive(link, key, Msg.INFER_REQ, i+1, 16384, timeout=.25)
      require(len(chunk) == 16384, 'Short panel seed')
      raw.extend(chunk)
  digest = hashlib.sha256(raw).digest()
  if sending:
    require(usb_receive(link, key, Msg.INFER_RESP, 1, 32, timeout=.25) == digest, 'Panel seed mismatch')
    return digest.hex()
  usb_send(link, key, Msg.INFER_RESP, 1, digest, timeout=.25)
  return np.frombuffer(bytes(raw), np.uint8).reshape(6, 128, 256)


def panel_reference(planes, spec, frames, run):
  """Same sequential CPU reference. Only the images are periodic. Never recycle outputs or feedback."""
  import numpy as np
  photo = panel_generator()
  count = usb_count(True, soak=True)
  results, service = [], []
  hidden = np.zeros(512, np.float32)
  images, outputs = hashlib.sha256(), hashlib.sha256()
  compact = HOME_HUD and isinstance(frames, HomeReplay)
  require((len(frames) == count+1 if compact else not frames) and count >= 2, 'Invalid panel reference history')
  for i in range(count+1):
    raw = photo(planes, i).tobytes() if compact or i < 256 else frames[i % 256]
    require(len(raw) == IMAGE_SIZE, 'Invalid panel image')
    if compact:
      require(frames[i] == raw, f'Home fixture drift at {i}')
    else:
      frames.append(raw)
    images.update(raw)
    started = time.perf_counter_ns()
    actual = run(np.frombuffer(raw, np.uint8).reshape(spec.warped_shape), usb_controls(i, hidden))
    hidden = actual[spec.output_slices['hidden_state']]
    results.append(actual)
    service.append((time.perf_counter_ns()-started)*1e-6)
    outputs.update(actual.tobytes())
    if i and i % 600 == 0:
      print(f'NEXO Jetson CPU reference {i}/{count} (local, accuracy only)', file=sys.stderr, flush=True)
  record = dict(mode='local_cpu', frames=len(results), service_ms=timing_summary(service[1:], count=count),
                image_sha256=images.hexdigest(), output_sha256=outputs.hexdigest(),
                seed_sha256=hashlib.sha256(planes.tobytes()).hexdigest())
  return results, record


def panel_cpu_trial(spec, reference, progress):
  if HOME_BULK:
    progress['phase'] = 'bulk_preflight'
    from openpilot.tools.jetson.transport.usbbulk import UsbBulkTransport  # noqa: F401
    bulk_target(Path('/sys/class/net') / usb_interface() / 'device', HOME_BULK)
    import usb1  # noqa: F401
  if JETLINK_RENDERER:
    progress['phase'] = 'renderer_preflight'
    renderer_preflight()
  with bulk_ready(progress) as stream, usb_listener('panel_seed') as (seed_link, key):
    progress['phase'] = 'panel_seed'
    if HOME_HUD and HOME_BULK:
      progress['phase'] = 'bulk_challenge'
      bulk_hello_host(seed_link, key, stream)
      progress['phase'] = 'panel_seed'
    planes = panel_seed(seed_link, key)
  progress['phase'] = 'local_reference'
  if HOME_BULK:
    print('NEXO Jetson Bulk released after seed, starting CPU reference', file=sys.stderr, flush=True)
  frames = HomeReplay(planes, usb_count(True, soak=True)+1) if HOME_HUD else []
  expected, control = panel_reference(planes, spec, frames, reference)
  # Rebuild the independent queue from frame zero. Never substitute a saved output for inference.
  progress['phase'] = 'isolated_recovery'
  replay = recovery_replay(spec, frames, expected, reference)
  control['recovery'] = panel_recovery(expected, replay)
  del replay
  progress['phase'] = 'panel_reference_transfer'
  # Prepare before opening the socket so CPU work cannot consume a transfer deadline.
  packet = home_reference_packet(expected, control) if HOME_HUD else None
  with usb_listener('panel_reference') as (output_link, key):
    if HOME_HUD:
      send_home_reference(output_link, key, packet, control)
    else:
      send_reference(output_link, key, expected, control)
  return expected, control, frames


def home_output_token(i, raw):
  require(len(raw) == 5152, 'Invalid home output size')
  return raw if i < 4 else hashlib.sha256(raw).digest()


def home_reference_packet(expected, record):
  """Keep all CPU bytes on Jetson. Transfer four recovery frames and ordered digests for the rest."""
  require(len(expected) == record['frames'] == usb_count(True, soak=True)+1 and len(expected) >= 4,
          'Invalid home reference count')
  packet = bytearray()
  full = hashlib.sha256()
  for i, output in enumerate(expected):
    raw = output.tobytes()
    packet.extend(home_output_token(i, raw))
    full.update(raw)
  require(full.hexdigest() == record['output_sha256'], 'Changed CPU reference history')
  record['reference_transfer'] = dict(format='fp16_4_sha256_v1', payload_bytes=len(packet),
                                      blocks=(len(packet)+16383)//16384, sha256=hashlib.sha256(packet).hexdigest())
  return bytes(packet)


def home_reference_error(exc):
  """Report only transport categories and OS error numbers, never raw socket text."""
  from openpilot.tools.jetson.transport.base import LinkTimeout
  reason = type(exc).__name__
  for _ in range(4):
    if isinstance(exc, (LinkTimeout, TimeoutError)) or str(exc) in ('NCM message send deadline expired', 'send timed out; link abandoned'):
      return 'timeout'
    if str(exc) == 'NCM peer disconnected':
      return 'peer_closed'
    if isinstance(exc, OSError) and type(exc.errno) is int:
      return f'errno={exc.errno}'
    exc = exc.__cause__
    if exc is None:
      break
  return reason


def send_home_reference(link, key, packet, record):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  header = json.dumps(record, allow_nan=False, separators=(',', ':')).encode()
  require(len(header) <= 2048, 'Oversized reference header')
  stage = 'header'
  try:
    usb_send(link, key, Msg.INFER_RESP, 1, header, timeout=.25)
    for i, offset in enumerate(range(0, len(packet), 16384)):
      stage = f'block {i+1}'
      usb_send(link, key, Msg.INFER_RESP, i+2, packet[offset:offset+16384], timeout=.25)
    stage = 'receipt'
    receipt = usb_receive(link, key, Msg.INFER_REQ, 1, 32, timeout=.25)
    require(receipt.hex() == record['reference_transfer']['sha256'], 'Home reference receipt mismatch')
  except OSError as exc:
    message = f'Jetson panel_reference {stage}: {home_reference_error(exc)}'
    print(message, file=sys.stderr, flush=True)
    raise RuntimeError(message) from exc


def receive_home_reference(link, key, seed, reference, check):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  count = usb_count(True, soak=True)+1
  size = 4*5152 + (count-4)*32
  blocks = (size+16383)//16384
  require(count >= 4 and not reference, 'Invalid home reference history')
  stage = 'header'
  packet = bytearray()
  try:
    record = json.loads(usb_receive(link, key, Msg.INFER_RESP, 1, 2048, timeout=.25))
    require(isinstance(record, dict) and record.get('mode') == 'local_cpu' and record.get('frames') == count
            and record.get('seed_sha256') == seed and record.get('output_sha256') == RENDERER_BASELINE,
            'Wrong home reference session or CPU baseline')
    meta = record.get('reference_transfer')
    require(isinstance(meta, dict) and meta.get('format') == 'fp16_4_sha256_v1'
            and meta.get('payload_bytes') == size and meta.get('blocks') == blocks, 'Invalid home reference layout')
    for i in range(blocks):
      check()
      stage = f'block {i+1}/{blocks}'
      limit = min(16384, size-len(packet))
      chunk = usb_receive(link, key, Msg.INFER_RESP, i+2, limit, timeout=.25)
      require(len(chunk) == limit, 'Short home reference block')
      packet.extend(chunk)
    check()
    digest = hashlib.sha256(packet)
    require(digest.hexdigest() == meta.get('sha256'), 'Changed home reference packet')
    rows = [bytes(packet[i:i+5152]) for i in range(0, 4*5152, 5152)]
    rows.extend(bytes(packet[i:i+32]) for i in range(4*5152, size, 32))
    require(len(rows) == count and verify_recovery(record.get('recovery'), rows), 'Invalid home recovery proof')
    record['recovery']['before_700ms'] = True
    check()
    stage = 'receipt'
    usb_send(link, key, Msg.INFER_REQ, 1, digest.digest(), timeout=.25)
  except OSError as exc:
    raise RuntimeError(f'Comma panel_reference {stage}: {home_reference_error(exc)}, received={len(packet)}/{size}') from exc
  reference.extend(rows)
  return record


def send_reference(link, key, expected, record):
  """Send the original FP16 bytes after CPU inference, with bounded 3-frame messages and one final receipt."""
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  usb_send(link, key, Msg.INFER_RESP, 1, json.dumps(record, allow_nan=False, separators=(',', ':')).encode(), timeout=.25)
  for pos in range(0, len(expected), 3):
    payload = b''.join(v.tobytes() for v in expected[pos:pos+3])
    usb_send(link, key, Msg.INFER_RESP, 2+pos//3, payload, timeout=.25)
  receipt = usb_receive(link, key, Msg.INFER_REQ, 1, 32, timeout=.25)
  require(receipt.hex() == record['output_sha256'], 'Reference receipt mismatch')


def receive_reference(link, key, seed, reference, check):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  count = usb_count(True, soak=True)+1
  record = json.loads(usb_receive(link, key, Msg.INFER_RESP, 1, 2048, timeout=.25))
  require(not reference and isinstance(record, dict) and record.get('mode') == 'local_cpu'
          and record.get('frames') == count and record.get('seed_sha256') == seed, 'Wrong reference session')
  digest = hashlib.sha256()
  next_check = 0.
  for pos in range(0, count, 3):
    if pos % 48 == 0 or time.monotonic() >= next_check:
      check()
      next_check = time.monotonic()+.05
    size = min(3, count-pos)*5152
    raw = usb_receive(link, key, Msg.INFER_RESP, 2+pos//3, size, timeout=.25)
    require(len(raw) == size, 'Short reference block')
    digest.update(raw)
    reference.extend(raw[j:j+5152] for j in range(0, size, 5152))
  check()
  require(len(reference) == count and digest.hexdigest() == record.get('output_sha256'), 'Reference output drift')
  recovery = record.get('recovery')
  require(verify_recovery(recovery, reference), 'Isolated recovery exceeded 700ms')
  recovery['before_700ms'] = True
  usb_send(link, key, Msg.INFER_REQ, 1, digest.digest(), timeout=.25)
  return record


def recovery_step(link, secret, seq, state, local):
  """Detached replay only. Quarantine a failed stream before resetting and running the same input."""
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkError, LinkTimeout
  if time.monotonic() < state['next_join']:
    return local(seq, False)
  require(link is not None, 'No fresh replay connection')
  try:
    # Fault injection only. Stop waiting after one missed slot in the home exercise.
    data = usb_receive(link, secret, Msg.INFER_RESP, seq, 5164, timeout=.05 if HOME_HUD else .15)
    bridge_values(data)
  except (LinkError, ValueError) as exc:
    link.close()
    if not state['active']:
      raise
    state.update(active=False, fault=True, next_join=time.monotonic()+5,
                 reason='timeout' if isinstance(exc, LinkTimeout) else 'disconnect' if isinstance(exc, LinkError) else str(exc))
    return local(seq, True)
  state['active'] = True
  return data[12:]


def recovery_replay(spec, frames, expected, reference, *, new_history=None):
  """Bounded restart from the beginning of this three-frame fixture, never feed reference outputs."""
  import numpy as np
  from jetlink.queues import PolicyQueues
  queue = hidden = None
  def replay(i, reset):
    nonlocal queue, hidden
    allowed = ((0, True), (1, False), (2, False)) if JETLINK_RENDERER else ((1, True), (2, False))
    require((i, reset) in allowed, 'Unexpected recovery frame')
    if reset:
      queue = PolicyQueues(spec) if new_history is None else new_history(spec)
      hidden = np.zeros(512, np.float32)
    for frame in range(0 if reset else i, i+1):
      image = np.frombuffer(frames[frame], np.uint8).reshape(spec.warped_shape)
      value = reference(image, usb_controls(frame, hidden), queue)
      require(value.tobytes() == expected[frame].tobytes(), 'Recovery feedback drift')
      hidden = value[spec.output_slices['hidden_state']]
    return value
  return replay


def panel_recovery(expected, replay):
  """Use isolated Jetson sockets and the already open original ORT session, never a vehicle publisher."""
  import socket
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport as Link
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  from openpilot.tools.jetson.transport.base import LinkError
  faults = {'late': 'timeout', 'closed': 'disconnect', 'stale': 'Invalid bench sequence or length',
            'short': 'Invalid bridge reply', 'nan': 'Invalid bridge values', 'auth': 'Invalid bench authentication'}
  timings = {}
  digest = hashlib.sha256()
  require(len(expected) >= 3, 'Missing recovery inputs')
  first, current, following = [v.tobytes() for v in expected[:3]]
  require(len({first, current, following}) == 3, 'Indistinguishable recovery inputs')
  attempts, quarantine = {}, {}
  if JETLINK_RENDERER:
    faults['late237'] = 'timeout'
  for case, reason in faults.items():
    if JETLINK_RENDERER:
      require(replay(0, True).tobytes() == first, 'Recovery warm state drift')
    state = dict(active=False, fault=False, next_join=0.)
    secret = os.urandom(32)
    left, right = socket.socketpair()
    with left, right:
      client, peer = Link(left), Link(right)
      usb_send(peer, secret, Msg.INFER_RESP, 1, bridge_reply(expected[0], 1, 0))
      require(recovery_step(client, secret, 1, state, None) == first and state['active'], 'Recovery activation failed')
      packet = bridge_reply(expected[1], 1, 0)
      if case == 'closed':
        peer.close()
      elif case not in ('late', 'late237'):
        payload = packet
        if case == 'short':
          payload = packet[:-1]
        if case == 'nan':
          payload = packet[:-2]+bytes((0, 126))
        usb_send(peer, b'wrong' if case == 'auth' else secret, Msg.INFER_RESP, 1 if case == 'stale' else 2, payload)
      delay = .237 if case == 'late237' else .7 if case == 'late' else None
      started = time.monotonic()
      calls = []
      def fallback(seq, reset, state=state, left=left, calls=calls, case=case, started=started):
        require(state['fault'] and not state['active'] and left.fileno() == -1, 'Unsafe recovery order')
        if HOME_HUD and seq == 2:
          quarantine[case] = round((time.monotonic()-started)*1000, 6)
        calls.append((seq, reset))
        return replay(seq-1, reset and not JETLINK_RENDERER).tobytes()
      if JETLINK_RENDERER and delay:
        from concurrent.futures import ThreadPoolExecutor
        def deliver(at=started+delay, peer=peer, secret=secret, packet=packet, origin=started):
          time.sleep(max(0., at-time.monotonic()))
          elapsed = (time.monotonic()-origin)*1000
          try:
            usb_send(peer, secret, Msg.INFER_RESP, 2, packet, timeout=.05)
          except LinkError:
            return round(elapsed, 6)
          raise ValueError('Delayed reply reached an open socket')
        with ThreadPoolExecutor(max_workers=1) as pool:
          delivery = pool.submit(deliver)
          result = recovery_step(client, secret, 2, state, fallback)
          finished = time.monotonic()
          attempts[case] = delivery.result()
      else:
        result = recovery_step(client, secret, 2, state, fallback)
        finished = time.monotonic()
      require(state.get('reason') == reason and result == current, 'Wrong recovery result')
      require(started+5 <= state['next_join'] <= finished+5 and finished < state['next_join'], 'Invalid recovery cooldown')
      require(recovery_step(None, secret, 3, state, fallback) == following and calls == [(2, True), (3, False)],
              'Recovery cooldown or feedback drift')
      digest.update(result)
      timings[case] = round((finished-started)*1e3, 6)
      if case == 'late' and not JETLINK_RENDERER:
        # Keep the original cold-start replay for comparison.
        time.sleep(max(0., started+delay-time.monotonic()))
        try:
          usb_send(peer, secret, Msg.INFER_RESP, 2, packet, timeout=.05)
        except LinkError:
          pass
        else:
          raise ValueError('Expired response accepted')
  extra = {}
  if JETLINK_RENDERER:
    # A fresh authenticated connection after the full cooldown, never the delayed socket.
    time.sleep(max(0., state['next_join']-time.monotonic()))
    secret = os.urandom(32)
    left, right = socket.socketpair()
    with left, right:
      client, peer = Link(left), Link(right)
      require(len(expected) >= 4 and time.monotonic() >= state['next_join'], 'Recovery cooldown unfinished')
      usb_send(peer, secret, Msg.INFER_RESP, 4, bridge_reply(expected[3], 1, 0))
      require(recovery_step(client, secret, 4, state, None) == expected[3].tobytes() and state['active'], 'Fresh recovery link failed')
      extra.update(attempt_ms=attempts, prepared_cpu=True, rejoin_frame=3, rejoin_sha256=hashlib.sha256(expected[3].tobytes()).hexdigest())
  if HOME_HUD:
    # Split the measured wall time at socket quarantine, never subtract it from acceptance.
    extra.update(quarantine_ms=quarantine, recompute_ms={k: round(v-quarantine[k], 6) for k, v in timings.items()})
  return dict(scope='jetson_cpu_socketpair', deadline_ms=50 if HOME_HUD else 150, cooldown_ms=5000, delayed_ms=700, **extra,
              elapsed_ms=timings, same_frame_sha256=digest.hexdigest(), vehicle_fallback_verified=False)


def verify_recovery(row, reference):
  deadline = 50 if HOME_HUD else 150
  require(isinstance(row, dict) and row.get('scope') == 'jetson_cpu_socketpair'
          and row.get('vehicle_fallback_verified') is False and row.get('deadline_ms') == deadline
          and row.get('cooldown_ms') == 5000 and row.get('delayed_ms') == 700, 'Invalid recovery scope')
  times = row.get('elapsed_ms')
  cases = {'late', 'closed', 'stale', 'short', 'nan', 'auth'}
  if JETLINK_RENDERER:
    cases.add('late237')
    delays = row.get('attempt_ms')
    require(isinstance(delays, dict) and set(delays) == {'late', 'late237'}
            and all(valid_peak(delays[k]) and ms <= delays[k] < ms+100 for k, ms in (('late', 700), ('late237', 237))),
            'Invalid recovery delays')
    require(len(reference) >= 4 and row.get('prepared_cpu') is True and row.get('rejoin_frame') == 3
            and row.get('rejoin_sha256') == hashlib.sha256(reference[3]).hexdigest(), 'Invalid recovery rejoin')
  require(isinstance(times, dict) and set(times) == cases and (not JETLINK_RENDERER or (valid_peak(times['late237']) and times['late237'] >= deadline))
          and all(valid_peak(v) and 0 < v < 5000 for v in times.values()) and times['late'] >= deadline,
          'Invalid recovery times')
  require(len(reference) >= 3 and len(reference[1]) == 5152
          and row.get('same_frame_sha256') == hashlib.sha256(reference[1]*len(times)).hexdigest(), 'Recovery reference drift')
  if HOME_HUD:
    wait, cpu = row.get('quarantine_ms'), row.get('recompute_ms')
    require(isinstance(wait, dict) and isinstance(cpu, dict) and set(wait) == set(cpu) == cases, 'Inconsistent recovery stages')
    # Match the producer's nanosecond precision. A 1 ns tolerance in the
    # sum could move a failed recovery below either strict limit.
    for case in cases:
      isolated, recomputed, elapsed = wait[case], cpu[case], times[case]
      require(valid_peak(isolated) and isolated < elapsed and valid_peak(recomputed) and recomputed > 0
              and isolated == round(isolated, 6) and elapsed == round(elapsed, 6)
              and (case not in ('late', 'late237') or isolated >= deadline), 'Invalid recovery stages')
      cost = elapsed - isolated
      require(recomputed in (cost, round(cost, 6)), 'Inconsistent recovery stages')
    row['before_237ms'] = max(times.values()) < 237
  return max(times.values()) < 700


def native_usb_trial(release, progress):
  from contextlib import ExitStack
  from jetlink.queues import PolicyQueues
  from jetlink.spec import spec_from_onnx
  import numpy as np
  from openpilot.tools.jetson import engine_candidates, model_accuracy, onnx_contract, prepare_engine
  progress['phase'] = 'native_contract'
  usb_interface()
  original = release / prepare_engine.MODEL
  contract = onnx_contract.inspect_model(original, MODEL)
  marker = engine_candidates.read_json(release / 'NEXO_RUNTIME.json')
  spec = spec_from_onnx(str(original), frame_skip=4)
  require(spec.to_dict() == marker['model'], 'Native contract mismatch')
  samples, options = line_samples(spec, original, None, contract, progress)
  frames, records = [], {}
  folded = NATIVE_PATHS == FOLDED_PATHS
  tuned = NATIVE_PATHS == TUNED_PATHS
  require(not JETLINK_STEM or tuned, 'GPU stem requires tuned trial')
  gpu = None
  def exchange(key, run, schedule=None, panel=None, session=None, cpu_samples=None):
    progress['phase'] = 'wire_' + key
    listener = usb_listener(key) if schedule is None else usb_listener(key, schedule=schedule)
    with ExitStack() as scope:
      if JETLINK_PANEL and HOME_BULK:
        # Dedicated bulk carries authenticated raw images, never NCM strips.
        stream = scope.enter_context(bulk_ready(progress, replay=True))
      else:
        checksum, crc_report = home_receiver_crc() if JETLINK_PANEL and HOME_HUD and key == 'native_tuned' else (None, None)
        restore = scope.enter_context(usb_decode(strips=tuned, reuse=tuned and key == 'native_tuned', checksum=checksum))
      progress['phase'] = 'wire_' + key
      link, secret = scope.enter_context(listener)
      if panel is not None and not isinstance(panel, dict):
        link.panel_clock = panel
      if JETLINK_PANEL:
        progress['phase'] = 'panel_warmup'
        if HOME_BULK:
          return bulk_serve(link, secret, spec, run, frames, expected, session, gpu, cpu_samples, panel, panel_scope, records, stream)
        warm_digest = serve_warmup(link, secret, restore, spec, session, gpu, run, scope=scope)
        progress['phase'] = 'wire_' + key
      if cpu_samples is not None:
        run = observe_cpu(run, cpu_samples)
      original_rows = expected if JETLINK_PANEL and HOME_HUD else None
      outputs, service = usb_serve(link, secret, spec, run, frames, restore, delta_replies=tuned and key == 'native_tuned',
                                   original=original_rows)
    require(len(outputs) == len(frames) == usb_count(True)+1, 'Missing native frames')
    out_hash = hashlib.sha256()
    for v in outputs:
      out_hash.update(v.tobytes())
    records[key] = dict(service_ms=service, request_pair=link.summary(), output_sha256=out_hash.hexdigest())
    if JETLINK_SOAK and key == 'native_tuned':
      records[key]['hud_window'] = link.hud_window
      if JETLINK_PANEL:
        panel_scope.close()
        records[key].update(panel_statistics(link, panel, warm_digest))
        if crc_report is not None:
          records[key]['receiver_crc'] = crc_report
    if tuned:
      digest = hashlib.sha256()
      for image in frames:
        digest.update(image)
      records[key]['image_sha256'] = digest.hexdigest()
    return outputs

  # Export before retaining any photo history. Never load a plan or keep two inference backends.
  with ExitStack() as files:
    progress['phase'] = 'native_parts'
    with ExitStack() as source:
      paths = arm_files(cpu_execution_graph(original, options, samples), source if folded else files)
      if folded:
        progress['phase'] = 'fold_constants'
        paths = [files.enter_context(sealed_file(fold_arm_constants(path.read_bytes(), i))) for i, path in enumerate(paths)]
    with ExitStack() as stack:
      ref, = cpu_references(stack, original, None, progress)
      queue = PolicyQueues(spec)
      def reference(image, packed, history=queue):
        feeds = history.step(image, packed)
        for name in IMAGES:
          feeds[name] = feeds[name].astype(np.uint8)
        return snapshot(ref.run(feeds))
      if JETLINK_PANEL:
        expected, records[NATIVE_PATHS[0]], frames = panel_cpu_trial(spec, reference, progress)
      else:
        expected = exchange(NATIVE_PATHS[0], reference)
    del reference
    if tuned:
      progress['phase'] = 'vision_constants'
      vision_paths = [files.enter_context(sealed_file(fold_arm_constants(path.read_bytes(), i))) for i, path in enumerate(paths[:3])]
      vision_paths.append(paths[3])
      candidates = vision_candidates(vision_paths, files, stem_only=JETLINK_STEM)
      if JETLINK_STEM:
        progress['phase'] = 'stem_prepare'
        first, *rest = candidates[ARM_SCHEDULES[0]]
        prefix, suffix = split_stem(first.read_bytes(), files)
        opts = {}
        if JETLINK_FRONT:
          weights, ref_data, cpu_data = front_parts(suffix.read_bytes())
          suffix = files.enter_context(sealed_file(cpu_data))
          opts['front'] = (weights, files.enter_context(sealed_file(ref_data)))
        gpu = files.enter_context(jetlink_stem(prefix, samples, progress, **opts))
        if JETLINK_BUNDLE:
          progress['phase'] = 'cuda_bundle'
          gpu.bundle = prepare_bundle(rest[1], files, gpu)
        if JETLINK_MIDDLE:
          progress['phase'] = 'cuda_middle'
          gpu.middle = prepare_middle(suffix, rest[0], files, gpu)
        if JETLINK_LATE:
          progress['phase'] = 'cuda_projections'
          gpu.late = prepare_late(rest[1], files, gpu)
        if JETLINK_POLICY:
          progress['phase'] = 'cuda_policy'
          gpu.policy = prepare_policy(rest[2], files, gpu)
        candidates[ARM_SCHEDULES[0]] = (suffix, *rest)
      session, screen = tune_chain(spec, candidates, original, samples, frames, progress, expected, gpu=gpu)
    else:
      session, screen = qualify_chain(spec, paths, original, samples, frames, progress, folded=folded)
    require(not folded or screen['selected'] == 'arm_chain', f'Folded candidate rejected: {screen}')
    # Finish panel setup before the 24 mandatory exact checks, so opening the
    # display cannot leave the GPU idle between validation and the first request.
    panel = None
    if JETLINK_PANEL:
      progress['phase'] = 'diagnostic_panel'
      panel_scope = files.enter_context(ExitStack())
      panel = start_panel(panel_scope)
    progress['phase'] = 'native_fixed'
    fixed = {}
    for batch in samples.values():
      for feeds, baseline, digest, _ in batch:
        if panel is not None and not isinstance(panel, dict):
          panel.check()
        actual = snapshot(session.run(feeds))
        require(model_accuracy.input_digest(feeds) == digest and actual.tobytes() == baseline.tobytes(), 'Native control drift')
        layer_row(fixed, 'static_original', actual, baseline)
    del samples
    for key in NATIVE_PATHS[1:] if folded else NATIVE_PATHS[1:2]:
      if screen['selected'] == 'arm_chain':
        for row in session.durations:
          row.clear()
      run = usb_runner(spec, session, None, 'native2')
      samples_cpu = []
      if tuned:
        session.front_cpu.clear()
      announcement = {k: screen[k] for k in ('scores', 'rematch')} if tuned else None
      if gpu is not None:
        gpu.times.clear()
        if JETLINK_BUNDLE:
          require(gpu.bundle.checked == 384, 'Missing bundle controls')
          gpu.bundle.times.clear()
        if JETLINK_MIDDLE:
          require(gpu.middle.checked == 192, 'Missing middle controls')
          gpu.middle.frames = 0
        if JETLINK_LATE:
          require(gpu.late.checked == 2*24*8, 'Missing GPU projection controls')
          gpu.late.times.clear()
        if JETLINK_POLICY:
          require(gpu.policy.checked == 2*24*26, 'Missing GPU policy controls')
          gpu.policy.times.clear()
      candidate = exchange(key, run, announcement, panel, session, samples_cpu if tuned else None)
      del run
      tested = records[key]
      if JETLINK_PANEL and HOME_HUD:
        tested['fixture_bytes'] = frames.retained
      if gpu is not None:
        require(len(gpu.times) == len(candidate), 'Missing GPU stem execution')
        tested['cuda_stem'] = dict(prefix=ARM_STEM[0], fixed_exact=gpu.checked, graph_replay_equal=True,
                                   frames=len(gpu.times), ms=timing_summary(gpu.times[1:], count=usb_count(True)))
        if JETLINK_FRONT:
          require(gpu.front_checks == 72, 'Missing front checks')
          tested['cuda_front'] = dict(pin=FRONT_PIN, checked=gpu.front_checks, frames=len(gpu.times),
                                      activations=3, transfer_bytes=524288)
        if JETLINK_MIDDLE:
          require(gpu.middle.frames == len(candidate), 'Missing middle frames')
          tested['cuda_middle'] = dict(pin=MIDDLE_PIN, checked=gpu.middle.checked, frames=gpu.middle.frames,
                                       convs=18, graph_replay_equal=True)
        if JETLINK_BUNDLE:
          times = gpu.bundle.times
          graphs = 1 if JETLINK_FUSED else 2
          require(len(times) == len(candidate)*graphs, 'Incomplete GPU bundles')
          elapsed = times[1:] if JETLINK_FUSED else [a+b for a, b in zip(times[2::2], times[3::2], strict=True)]
          tested['cuda_bundle'] = dict(pin=BUNDLE_PIN, checked=gpu.bundle.checked, graphs=graphs, blocks=8, frames=len(candidate),
                                       graph_replay_equal=True, ms=timing_summary(elapsed, count=usb_count(True)))
        if JETLINK_LATE:
          require(len(gpu.late.times) == len(candidate)*8, 'Incomplete GPU projections')
          elapsed = [sum(gpu.late.times[i:i+8]) for i in range(8, len(gpu.late.times), 8)]
          tested['cuda_late'] = dict(pin=LATE_PIN, blocks=8, checked=gpu.late.checked, frames=len(candidate),
                                     graph_replay_equal=True, ms=timing_summary(elapsed, count=usb_count(True)))
        if JETLINK_POLICY:
          require(len(gpu.policy.times) == len(candidate), 'Incomplete GPU policy')
          tested['cuda_policy'] = dict(pin=POLICY_PIN, blocks=26, graphs=2, checked=gpu.policy.checked, frames=len(candidate),
                                       graph_replay_equal=True, ms=timing_summary(gpu.policy.times[1:], count=usb_count(True)))
      tested.update(fixed, screen=dict(screen, first_byte_drift=0))
      if screen['selected'] == 'arm_chain':
        tested['screen']['stages_ms'] = [timing_summary(row[1:], count=usb_count(True)) for row in session.durations]
        if tuned:
          # Match actual frame IDs. A sum of marginal percentiles is not a frame duration.
          rows = list(zip(*session.durations, strict=True))
          slow = sorted(range(1, len(rows)), key=lambda i: -sum(rows[i]))[:3]
          tested['screen']['slow_stage_frames_ms'] = [[i, *[round(v, 6) for v in rows[i]]] for i in slow]
          require(len(samples_cpu) == len(rows), 'Missing CPU samples')
          require(len(session.front_cpu) == len(rows), 'Missing front CPU samples')
          front = sorted(range(1, len(rows)), key=lambda i: -rows[i][0])[:3]
          tested['screen']['front_slow'] = [[i, round(rows[i][0], 6), *session.front_cpu[i]] for i in front]
          if JETLINK_PANEL:
            tested['screen']['first_stages_ms'] = [round(v, 6) for v in rows[0]]
          tested['screen']['cpu_median'] = np.median(samples_cpu[1:], axis=0).tolist()
          tested['screen']['slow_cpu'] = [[i, *samples_cpu[i]] for i in slow]
      for i, (value, target) in enumerate(zip(candidate, expected, strict=True)):
        compare_photo(tested, 'native_screened', 'original', i, value, target)
      del candidate
    del session
  if not (folded or tuned):
    # Same images and feedback. Neither transport control executes inference.
    for key in NATIVE_PATHS[2:]:
      replies = iter(expected)
      exchange(key, lambda image, packed, it=replies: next(it))
      require(records[key]['output_sha256'] == records['native2']['output_sha256'], 'USB control changed')
  # The Jetlink cudart package imports TensorRT in its __init__. No plan is built or loaded.
  require(prepare_engine.digest(original) == MODEL and (gpu is not None or 'tensorrt' not in sys.modules), 'Native model or runtime changed')
  return dict(status='native_usb_measured', engine_built=False, gpu_inference_measured=gpu is not None,
              numerical_equivalence_verified=False, model_sha256=MODEL, cases=24, frames=len(frames), period_ms=50,
              paths=records, cpu_runtime=progress['cpu_runtime'])


def native_usb_source(*, folded=False, tuned=False, stem=False, late_gpu=False, policy_gpu=False,
                      front_gpu=False, bundle=False, middle=False, fused=False, soak=False, panel=False):
  """CUDA kernel only by explicit bench opt-in. Never ship plan discovery or build workers."""
  require(not late_gpu or stem, 'Late GPU requires stem')
  require(not policy_gpu or (stem and not late_gpu), 'Policy GPU requires stem alone')
  require(not panel or soak, 'Panel requires soak')
  require(not soak or fused, 'Soak requires fused')
  require(not fused or middle, 'Fused requires middle')
  require(not middle or bundle, 'Middle requires bundle')
  require(not bundle or front_gpu, 'Bundle requires front')
  require(not front_gpu or policy_gpu, 'Front GPU requires policy')
  require(not stem or tuned, 'GPU stem requires tuned trial')
  import inspect
  preamble, boundary, _ = Path(__file__).read_text().partition('\ndef artifacts(')
  require(boundary, 'Missing native source boundary')
  for name in ('PATTERN_SHA', 'ARM_EXPORT', 'ARM_CHAIN', 'IMAGES', 'NATIVE_PROFILES', 'IMAGE_SIZE', 'RAW_SIZE',
               'COPY_GAP_MS', 'FOLDED_PATHS', 'FOLDED_PARTS', 'NATIVE_PATHS', 'TUNED_PATHS', 'ARM_SCHEDULES', 'ARM_RESIDUAL', 'ARM_LATE',
               'BOUND_POLICY_SHA', 'TAIL_PINS', 'PROJECTION_PINS', 'ARM_STEM', 'VISION_PINS', 'NHWC_PINS', 'GROUPS', 'DEPTH_PINS'):
    if name == 'NATIVE_PATHS' and (folded or tuned):
      continue  # Assigned below. Avoid shipping an overwritten literal in the legacy SSH argument.
    if (late_gpu or policy_gpu) and name == 'NHWC_PINS':
      continue  # These workers omit arm_nhwc below. Keep its digest table with its consumer.
    if front_gpu and name in ('ARM_LATE', 'TAIL_PINS', 'PROJECTION_PINS', 'NATIVE_PROFILES'):
      continue
    value = ARM_SCHEDULES[:1] if front_gpu and name == 'ARM_SCHEDULES' else globals()[name]
    preamble += f'{name} = {value!r}\n'
  require(not (folded and tuned), 'Conflicting CPU trials')
  if stem:
    preamble += f'JETLINK_STEM = True\nSTEM_KERNEL = {STEM_KERNEL!r}\n'
  if middle:
    preamble += f'JETLINK_MIDDLE = True\nMIDDLE_PIN = {MIDDLE_PIN!r}\n'
  if bundle:
    preamble += f'JETLINK_BUNDLE = True\nLATE_KERNEL = {LATE_KERNEL!r}\nBUNDLE_KERNEL = {BUNDLE_KERNEL!r}\nBUNDLE_PIN = {BUNDLE_PIN!r}\n'
  if front_gpu:
    preamble += f'JETLINK_FRONT = True\nFRONT_KERNEL = {FRONT_KERNEL!r}\nFRONT_PIN = {FRONT_PIN!r}\n'
  if policy_gpu:
    preamble += f'JETLINK_POLICY = True\nPOLICY_KERNEL = {POLICY_KERNEL!r}\nPOLICY_PIN = {POLICY_PIN!r}\n'
  if late_gpu:
    preamble += f'JETLINK_LATE = True\nLATE_KERNEL = {LATE_KERNEL!r}\nLATE_PIN = {LATE_PIN!r}\n'
  if tuned:
    preamble += 'NATIVE_PATHS = TUNED_PATHS\n'
  if folded:
    preamble += 'NATIVE_PATHS = FOLDED_PATHS\n'
  preamble += 'USB_BALANCED = USB_BRIDGE = USB_PAIRED = USB_SPACED = True\nDUAL_PATHS = NATIVE_PATHS\n'
  functions = (snapshot, cpu_references, sealed_file, pulse_controls, pattern_pair, line_samples, cpu_execution_graph,
               partition_bytes, cut_stage, arm_files, native_session, ChainFinite, BoundCPU, arm_chain, qualify_chain, layer_row, compare_photo, timing_summary,
               failure, reverse_offroad, take_research_lock, resident_memory, resident_worker, monitor_resident, watch, host, host_main,
               motion_xor, strip_sizes, motion_strips, usb_count, usb_tag, PairedUSB, usb_send, usb_receive, usb_decode, usb_controls, usb_runner, usb_serve,
               tcp_retrans, tcp_outage, bridge_state, encode_reply_delta, bridge_reply, usb_interface, usb_listener, fold_arm_constants,
               split_stem, split_middle, split_late, arm_nhwc, arm_depthwise, pixel_table, pixel_normalizer, vision_variant, vision_cubes, policy_bindings,
               policy_tail, late_projections, vision_candidates,
               select_schedule, confirmed_schedule, paced_profile, tune_chain,
               observe_cpu, native_usb_trial)
  if stem:
    functions += (stem_parameters, compile_stem, capture_launch, jetlink_stem)
    functions = tuple(f for f in functions if f not in (vision_cubes, native_session, pixel_normalizer))
  if soak:
    preamble += 'JETLINK_SOAK = True\n'
    functions += (HudWindow, send_intake)
  if panel:
    from textwrap import indent
    preamble += f'SOAK_FRAMES = {SOAK_FRAMES}\nJETLINK_RENDERER = {JETLINK_RENDERER}\n'
    preamble += f'HOME_HUD = {HOME_HUD}\n'
    preamble += f'HOME_BULK = {HOME_BULK!r}\n'
    preamble += f'JETSON_AI_FD = {JETSON_AI_FD}\n'
    functions += (reset_warm_session, bulk_ready)
    if HOME_BULK:
      require(HOME_HUD and JETLINK_RENDERER and SOAK_FRAMES == 9000, 'Bulk requires disconnected home HUD trial')
      if JETSON_AI_FD:
        require(HOME_BULK == (0x04d8, 0x1234), 'Invalid AGNOS descriptor request')
        helper = 'from pathlib import Path\n' + '\n'.join(inspect.getsource(f) for f in (require, bulk_target, send_ai_fd))
        helper += '\ntry:\n  send_ai_fd()\nexcept ValueError:\n  raise SystemExit(71)\nexcept OSError:\n  raise SystemExit(72)\n'
        preamble += 'AI_FD_SOURCE = ' + repr(helper) + '\n'
        functions += (ai_usb_fd,)
      functions += (bulk_target, bulk_host, bulk_remaining, bulk_reply, bulk_hello_host, bulk_warm_output, bulk_serve)
    if JETLINK_RENDERER:
      entry = f'import os, sys, time\nfrom pathlib import Path\nHOME_HUD = {HOME_HUD}\n'
      if HOME_HUD:
        entry += f'SIM_BULK_RATE = {SIM_BULK_RATE if HOME_BULK else None!r}\n'
        entry += ''.join(inspect.getsource(f) for f in (home_renderer, home_nv12_capture, home_nv12_pipeline, home_panel))
      entry += '\n'.join(inspect.getsource(f) for f in (require, panel_session, RendererPacer, renderer_worker)) + '\nrenderer_worker()\n'
      preamble += f'RENDERER_CODE = {entry!r}\nRENDERER_AUTH = {RENDERER_AUTH!r}\n'
    for name in ('PANEL_RISK_MS', 'PANEL_SERVICE_MS', 'PANEL_WARMUPS', 'HOME_PRIMES', 'PANEL_REQUEST_MS', 'PANEL_RESPONSE_MS'):
      preamble += f'{name} = {globals()[name]}\n'
    # Ship the identical image generator without requiring the Comma tools package on Jetson.
    preamble += f'OUTAGE_MS = {OUTAGE_MS}\nJETLINK_PANEL = True\ndef panel_generator():\n  import numpy as np\n'
    preamble += indent(inspect.getsource(panel_generator()), '  ') + '  return photo_frame\n'
    functions += (panel_history, bench_tcp, panel_statistics, panel_copy_slot, panel_reply_window, window_prime, serve_warmup, panel_seed,
                  panel_reference, panel_cpu_trial, send_reference)
    if HOME_HUD:
      functions += (PanelFrames, HomeReplay, home_receiver_crc, home_output_token, home_reference_packet, home_reference_error,
                    send_home_reference, home_read_counts,
                    home_runqueue_ns, home_reply_fd, watch_home_replies, home_reply_event, home_fault_line, home_monitor_stop, home_stop_observer)
    functions += (panel_session, PanelClock, panel_picture, run_panel_clock, diagnostic_hud, panel_gc_window, start_panel,
                  recovery_step, recovery_replay, panel_recovery, bridge_values)
    if JETLINK_RENDERER:
      functions += (renderer_preflight, RendererClock, renderer_process)
  if fused:
    preamble += 'JETLINK_FUSED = True\n'
    functions += (late_transitions, split_receive)
  if middle:
    functions += (middle_parameters, prepare_middle, middle_runner, restore_reflected)
  if bundle:
    functions += (bundle_parts, bundle_graph, prepare_bundle)
  if front_gpu:
    functions = tuple(f for f in functions if f is not policy_tail) + (front_parts,)
  if late_gpu or policy_gpu:
    # Only profile zero is eligible. Keep the SSH argument within Linux MAX_ARG_STRLEN.
    functions = tuple(f for f in functions if f not in (split_late, arm_nhwc, late_projections))
    functions += (policy_parts, cuda_policy_graph, prepare_policy, policy_runner) if policy_gpu else (projection_parts, prepare_late, check_projection)
  body = '\n'.join(inspect.getsource(f) for f in functions)
  if bundle:
    return preamble + body
  # Preserve kernel literals. Exclude only standalone function documentation from the legacy SSH argument.
  lines = (line for line in body.splitlines() if line.strip() and not line.lstrip().startswith('# '))
  return preamble + '\n'.join(line for line in lines if not (line.startswith('  """') and line.endswith('"""'))) + '\n'



def verify_receiver_crc(proof, count):
  require(isinstance(proof, dict) and all(type(proof.get(k)) is int for k in ('checked', 'accelerated'))
          and proof['checked'] == PANEL_WARMUPS+count+1 and 0 <= proof['accelerated'] <= proof['checked'],
          'Invalid receiver CRC counts')
  costs = proof.get('four_calls_cpu_ns')
  if costs is None:
    require(proof.get('reason') in ('unavailable', 'probe_mismatch', 'clock_unavailable'), 'Missing receiver CRC probe')
    selected = False
  else:
    require(isinstance(costs, list) and len(costs) == 2 and all(type(n) is int and n > 0 for n in costs), 'Invalid receiver CRC costs')
    selected = costs[1]*100 < costs[0]*95
    require(proof.get('reason') == ('faster' if selected else 'no_gain'), 'Inconsistent receiver CRC probe')
  require(proof.get('backend') == ('libdeflate' if selected else 'zlib') and (selected or not proof['accelerated']),
          'Inconsistent receiver CRC selection')


def verify_native_usb(result, timings, *, folded=False, tuned=False, stem=False, late_gpu=False, policy_gpu=False,
                      front_gpu=False, bundle=False, middle=False, fused=False, soak=False, panel=False):
  require(not late_gpu or stem, 'Late GPU requires stem')
  require(not policy_gpu or (stem and not late_gpu), 'Policy GPU requires stem alone')
  require(not panel or soak, 'Panel requires soak')
  require(not soak or fused, 'Soak requires fused')
  require(not fused or middle, 'Fused requires middle')
  require(not middle or bundle, 'Middle requires bundle')
  require(not bundle or front_gpu, 'Bundle requires front')
  require(not front_gpu or policy_gpu, 'Front GPU requires policy')
  require(not stem or tuned, 'GPU stem requires tuned trial')
  require(not (folded and tuned), 'Conflicting CPU trials')
  keys = TUNED_PATHS if tuned else FOLDED_PATHS if folded else NATIVE_PATHS
  paths = result['paths']
  memory = result['resident_memory']
  initial, floor = memory['initial_available_bytes'], memory['runtime_floor_bytes']
  runtime = result['cpu_runtime']
  count = usb_count(True, soak=soak)
  require(result['status'] == 'native_usb_measured' and result['engine_built'] is False and result['gpu_inference_measured'] is stem
          and result['numerical_equivalence_verified'] is False and result['model_sha256'] == MODEL and result['cases'] == 24
          and result['frames'] == count+1 and result['period_ms'] == 50 and runtime['version'] == '1.23.2' and runtime['arch'] == 'aarch64'
          and set(paths) == set(timings) == set(keys), 'Incomplete native report')
  require(type(initial) is int and initial >= RESIDENT_MIN and type(floor) is int and floor >= initial - RESIDENT_BUDGET
          and floor <= memory['minimum_available_bytes'] == result['minimum_available_bytes'] <= initial
          and memory['before_worker']['available_bytes'] >= RESIDENT_MIN and memory['after_worker']['available_bytes'] >= floor,
          'Invalid no-build memory evidence')
  digest = paths[keys[0]]['output_sha256']
  for key, row in paths.items():
    data = timings[key]
    if panel and key == 'native_control':
      require(row == data and row['mode'] == 'local_cpu' and row['frames'] == count+1
              and row['recovery']['before_700ms'] is True and len(row['service_ms']) == 3
              and all(valid_peak(v) for v in row['service_ms']) and 0 < row['service_ms'][0] <= row['service_ms'][1] <= row['service_ms'][2],
              'Inconsistent offline CPU evidence')
      continue
    if HOME_BULK:
      require(panel and HOME_HUD and key == 'native_tuned', 'Unexpected bulk trial')
      verify_bulk(row, data, paths[keys[0]], count)
      continue
    verify_usb_timing(key, row, data, count, balanced=True, bridge=True, paired=True, spaced=True, immediate=panel)
    pin = row['output_sha256']
    require(len(pin) == 64 and all(c in '0123456789abcdef' for c in pin) and pin == data['received_sha256']
            and (key in ('native_screened', 'native_eager', 'native_tuned') or pin == digest), 'Changed output stream')
    if tuned:
      times = data['outside_service_total_ms']
      images = row['image_sha256']
      require(images == data['image_sha256'] == paths[keys[0]]['image_sha256'] and isinstance(images, str)
              and len(images) == 64 and all(ch in '0123456789abcdef' for ch in images), 'Changed USB images')
      rx, tx = row['request_pair'], data['response_pair']
      sent, wins, size = tx['rescue_count'], rx['rescue_first'], tx['rescue_bytes']
      require(all(type(n) is int for n in (sent, wins, size, rx['rescue_count'], tx['reserve_retrans']))
              and 0 <= wins <= sent == rx['rescue_count'] <= count and wins+rx['early_copies'] <= count
              and wins+rx['secondary_first'] <= count and tx['reserve_retrans'] >= 0
              and 69*sent <= size <= 8261*sent, 'Invalid reserve evidence')
      replies, first, reply_bytes = rx['reply_rescues'], tx['reply_rescue_first'], rx['reply_rescue_bytes']
      require(all(type(n) is int for n in (replies, first, reply_bytes, tx['reply_rescues'], rx['reserve_retrans']))
              and 0 <= first <= replies == tx['reply_rescues'] <= count and rx['reserve_retrans'] >= 0
              and first+tx['secondary_first'] <= count and first+tx['early_copies'] <= count
              and 69*replies <= reply_bytes <= 5233*replies, 'Invalid reply reserve evidence')
      for side, copies in ((tx, sent), (rx, replies)):
        require(type(side['silence_copies']) is int and 0 <= side['silence_copies'] <= copies,
                'Invalid silence recovery count')
        require(type(side['early_aux']) is int and 0 <= side['early_aux'] <= min(max(0, copies-1), copies-side['silence_copies']),
                'Invalid early reserve count')
      if key == 'native_tuned':
        for side, copies in ((rx, replies), (tx, sent)):
          require(type(side['recheck_copies']) is int and
                  0 <= side['recheck_copies'] <= copies-side['silence_copies']-side['early_aux'], 'Invalid ACK recheck count')
          require(type(side['outq_copies']) is int and 0 <= side['outq_copies'] <= side['recheck_copies'], 'Invalid queue recovery count')
          require(type(side['fast_outq']) is int and 0 <= side['fast_outq'] <= side['outq_copies'], 'Invalid early queue evidence')
          require(type(side['ack_hints']) is int and 0 <= side['ack_hints'] <= 2*count and
                  side['quick_ack_supported'] is (side['ack_hints'] == 2*count) and type(side['followups']) is int and
                  0 <= side['followups'] <= (side['silence_copies']//2 if side is tx else 0), 'Invalid recovery evidence')
      events = data['slow_reserve_replies']
      require(isinstance(events, list) and len(events) == min(3, replies)
              and all(type(e['frame']) is int and 1 <= e['frame'] <= count and type(e['first']) is bool
                      and valid_peak(e['service_ms']) and valid_peak(e['total_ms'])
                      and 0 < e['service_ms'] <= e['total_ms'] <= data['ms']['total'][2]
                      and e['missed'] is (e['total_ms'] > 50) for e in events)
              and len({e['frame'] for e in events}) == len(events)
              and sum(e['first'] for e in events) <= first <= sum(e['first'] for e in events)+replies-len(events),
              'Invalid reply history')
      require(type(data['compact_frames']) is int and 0 <= data['compact_frames'] <= count-data['steady_raw'],
              'Invalid compact frame count')
      delta, volume = data['delta_replies'], data['paired_reply_payload_bytes']
      require(type(delta) is int and 0 <= delta <= (count if key == 'native_tuned' else 0)
              and type(volume) is int and volume % 2 == 0 and 18*delta <= volume//2 - (count-delta)*5164 <= 5163*delta,
              'Invalid reply volume')
      require(len(times) == 3 and all(valid_peak(x) for x in times) and 0 < times[0] <= times[1] <= times[2] <= data['ms']['total'][2]
              and max(data['first_ms'], data['ms']['total'][2]) <= OUTAGE_MS
              and type(data['service_over_50ms']) is int and 0 <= data['service_over_50ms'] <= data['misses'], 'Invalid tuned timing')
      # Include all skipped 50 ms slots, never infer throughput from median latency.
      data['steady_slot_hz'] = round(20*count/(count+data['skipped']), 4)
    row.update(usb=data, inference_executed=tuned or folded or key in NATIVE_PATHS[:2], steady_deadlines_met=data['misses'] == data['skipped'] == 0,
               first_deadline_met=not data['first_missed'])
  for key in keys[1:] if folded else keys[1:2]:
    row = paths[key]
    check_layer_row(row['static_original'], cases=24)
    check_layer_row(row['original'], cases=count+1)
    first, window = row.get('original_first', 0), row['original_first_window']
    require(type(first) is int and 0 <= first <= count+1 and bool(first) == bool(row['original'][0])
            and type(window) is int and 0 <= window <= min(row['original'][0], (FRAMES+1)*2576)
            and bool(window) == (0 < first <= FRAMES+1), 'Invalid native drift')
    verify_screen(row, count)
    exact = row['screen']['first_byte_drift'] == 0
    require(exact == (row['output_sha256'] == digest) and (not exact or not any(row['original'])), 'Inconsistent native digest')
    row.update(sample_byte_identical=exact, original_within_limit=row['original'][0] == 0)
    if tuned:
      require(exact, 'Tuned run diverged from original')
    if folded or tuned:
      require(row['screen']['selected'] == 'arm_chain', 'ARM path fell back')
      row['sample_20hz_exact'] = exact and row['first_deadline_met'] and row['steady_deadlines_met']
  for name in keys:
    if HOME_BULK or name not in (*TUNED_PATHS, 'native_eager') or (panel and name == 'native_control'):
      continue
    eager = paths[name]
    for stats in (eager['request_pair'], eager['usb']['response_pair']):
      require(type(stats.get('early_copies')) is int and 0 <= stats['early_copies'] <= count, 'Missing eager receipt count')
  if tuned:
    proof = paths['native_tuned']['screen']
    require('cuda_stem' not in paths['native_control'] and ('cuda_stem' in paths['native_tuned']) == stem, 'Unexpected GPU evidence')
    if stem:
      evidence = paths['native_tuned']['cuda_stem']
      times = evidence.get('ms')
      require(evidence.get('prefix') == ARM_STEM[0] and evidence.get('graph_replay_equal') is True
              and type(evidence.get('fixed_exact')) is int and evidence['fixed_exact'] == 24
              and type(evidence.get('frames')) is int and evidence['frames'] == count+1
              and isinstance(times, list) and len(times) == 3 and all(valid_peak(t) and t > 0 for t in times)
              and times == sorted(times) and times[2] <= proof['stages_ms'][0][2], 'Invalid GPU stem evidence')
    index = confirmed_schedule(proof['scores'], proof['rematch'], stem=stem)
    require('cuda_late' not in paths['native_control'] and ('cuda_late' in paths['native_tuned']) == late_gpu,
            'Unexpected GPU projections')
    if late_gpu:
      evidence = paths['native_tuned']['cuda_late']
      times = evidence.get('ms')
      require(evidence.get('pin') == LATE_PIN and evidence.get('graph_replay_equal') is True
              and all(type(evidence.get(k)) is int and evidence[k] == value
                      for k, value in (('frames', count+1), ('checked', 384), ('blocks', 8)))
              and isinstance(times, list) and len(times) == 3 and all(valid_peak(t) and t > 0 for t in times)
              and times == sorted(times) and times[2] <= proof['stages_ms'][2][2], 'Invalid GPU projection evidence')
    require('cuda_policy' not in paths['native_control'] and ('cuda_policy' in paths['native_tuned']) == policy_gpu,
            'Unexpected GPU policy')
    if policy_gpu:
      evidence = paths['native_tuned']['cuda_policy']
      times = evidence.get('ms')
      require(evidence.get('pin') == POLICY_PIN and evidence.get('graph_replay_equal') is True
              and all(type(evidence.get(k)) is int and evidence[k] == value
                      for k, value in (('frames', count+1), ('checked', 1248), ('blocks', 26), ('graphs', 2)))
              and isinstance(times, list) and len(times) == 3 and all(valid_peak(t) and t > 0 for t in times)
              and times == sorted(times) and times[2] <= proof['stages_ms'][3][2], 'Invalid GPU policy evidence')
    require('cuda_front' not in paths['native_control'] and ('cuda_front' in paths['native_tuned']) == front_gpu,
            'Unexpected GPU front')
    if front_gpu:
      if not HOME_BULK:
        pair = paths['native_tuned']['request_pair']
        rescues = pair.get('front_rescues')
        require(type(rescues) is int and 0 <= rescues <= pair['reply_rescues']-pair['early_aux']-pair['silence_copies']-pair['recheck_copies'],
                'Invalid front reply count')
      evidence = paths['native_tuned']['cuda_front']
      require(evidence.get('pin') == FRONT_PIN and all(type(evidence.get(k)) is int and evidence[k] == value
              for k, value in (('frames', count+1), ('checked', 72), ('activations', 3), ('transfer_bytes', 524288))),
              'Invalid GPU front evidence')
    require('cuda_bundle' not in paths['native_control'] and ('cuda_bundle' in paths['native_tuned']) == bundle,
            'Unexpected GPU bundle')
    if bundle:
      if not HOME_BULK:
        deferred = pair.get('partial_acks')
        require(type(deferred) is int and 0 <= deferred <= count-rescues, 'Invalid partial ACK count')
      evidence = paths['native_tuned']['cuda_bundle']
      times = evidence.get('ms')
      require(evidence.get('pin') == BUNDLE_PIN and evidence.get('graph_replay_equal') is True
              and all(type(evidence.get(k)) is int and evidence[k] == value
                      for k, value in (('frames', count+1), ('checked', 384), ('blocks', 8), ('graphs', 1 if fused else 2)))
              and isinstance(times, list) and len(times) == 3 and all(valid_peak(t) and t > 0 for t in times)
              and times == sorted(times) and times[2] <= proof['stages_ms'][2][2], 'Invalid GPU bundle evidence')
    require('cuda_middle' not in paths['native_control'] and ('cuda_middle' in paths['native_tuned']) == middle, 'Unexpected GPU middle')
    if middle:
      evidence = paths['native_tuned']['cuda_middle']
      require(evidence.get('pin') == MIDDLE_PIN and evidence.get('graph_replay_equal') is True
              and all(type(evidence.get(k)) is int and evidence[k] == value
                      for k, value in (('frames', count+1), ('checked', 192), ('convs', 18))), 'Invalid GPU middle evidence')
      if not HOME_BULK:
        data = timings['native_tuned']
        require(('first_lanes' in data) == fused and 'first_lanes' not in timings['native_control'], 'Unexpected split evidence')
        if fused:
          lanes = data['first_lanes']
          require(isinstance(lanes, list) and len(lanes) == (3 if panel else 2) and all(type(n) is int and n >= 67 for n in lanes)
                  and (soak or abs(lanes[0]-lanes[1]) <= 2) and sum(lanes) == data['first_request_bytes']
                  and valid_peak(data.get('first_encode_ms')) and 0 < data['first_encode_ms'] < data['first_ms'], 'Invalid split evidence')
          if soak:
            require(valid_peak(data.get('tail_encode_ms')) and data['tail_encode_ms'] < data['first_encode_ms']
                    and max(lanes) <= (RAW_SIZE+6)//2+65, 'Invalid streaming tail')
        hits = data.get('verified_predictions')
        limit = count if panel and JETLINK_RENDERER else count-1
        require(type(data.get('reflected_first')) is bool and type(hits) is int and 0 <= hits <= min(limit, data['compact_frames']),
                'Invalid encoder evidence')
    if index and proof['rematch']:
      require(proof['reload_score'] == proof['rematch'][1], 'Changed finalist score')
    require(type(proof['schedule_index']) is int and proof['schedule_index'] == index, 'Wrong scheduling selection')
    stages = proof['paced_stage_median_ms']
    require(isinstance(stages, list) and len(stages) == (1 if stem else len(ARM_SCHEDULES))
            and all((isinstance(row, list) and len(row) == 4 and all(valid_peak(v) and v > 0 for v in row))
                    if score[:2] == [24, 48] else row is None
                    for row, score in zip(stages, proof['scores'], strict=True)), 'Invalid paced stage timings')
    for stage, field in ((0, 'paced_front_p95_max_ms'), (2, 'paced_late_p95_max_ms')):
      tails = proof[field]
      require(isinstance(tails, list) and len(tails) == len(stages)
              and all((isinstance(pair, list) and len(pair) == 2 and all(valid_peak(v) for v in pair)
                       and row[stage] <= pair[0] <= pair[1]) if row is not None else pair is None
                      for pair, row in zip(tails, stages, strict=True)), 'Invalid paced stage peaks')
    front = proof['front_slow']
    require(len(front) == 3 and all(len(row) == 5 and type(row[0]) is int and 1 <= row[0] <= count
            and all(valid_peak(v) for v in row[1:]) and row[1] > 0 and all(type(n) is int for n in row[3:]) for row in front)
            and len({row[0] for row in front}) == 3 and front[0][1] == proof['stages_ms'][0][2] >= front[1][1] >= front[2][1],
            'Invalid front CPU evidence')
    repeat = proof['reload_score']
    require(isinstance(repeat, list) and len(repeat) == 5 and repeat[:2] == [24, 48]
            and all(type(n) is int for n in repeat[:2]) and all(valid_peak(v) and v > 0 for v in repeat[2:])
            and repeat[4] >= max(repeat[2:4]), 'Invalid reload proof')
    slow = proof['slow_stage_frames_ms']
    require(len(slow) == 3 and all(len(row) == 5 and type(row[0]) is int and 1 <= row[0] <= count
            and all(valid_peak(v) and 0 < v <= stage[2] for v, stage in zip(row[1:], proof['stages_ms'], strict=True))
            for row in slow) and len({row[0] for row in slow}) == 3, 'Invalid stage samples')
    cpu = proof['slow_cpu']
    require(len(proof['cpu_median']) == 4 and all(valid_peak(v) for v in proof['cpu_median']) and len(cpu) == 3
            and all(len(row) == 5 and type(row[0]) is int and row[0] == stage[0] and all(valid_peak(v) for v in row[1:])
                    and all(type(n) is int for n in row[3:]) for row, stage in zip(cpu, slow, strict=True)), 'Invalid CPU timing')
    if soak:
      result['soak'] = soak_verdict(paths['native_tuned'], count)
      if panel:
        data = timings['native_tuned']
        verify_warmup(data.get('warmup'), paths['native_tuned'].get('warmup_sha256'))
        if not HOME_BULK:
          if HOME_HUD and ('native_packed_frames' in data or 'native_packing' in data['warmup']):
            hits = data.get('native_packed_frames')
            settings = data['warmup']
            require(type(hits) is int and 0 <= hits <= data['verified_predictions']
                    and all(type(settings.get(k)) is bool for k in ('native_opening', 'native_packing'))
                    and (not hits or settings['native_packing'])
                    and (not (settings['native_opening'] or settings['native_packing']) or settings['overlap']['mode'] == 'native'),
                    'Invalid native packing evidence')
            if 'native_steady_crc_frames' in data:
              crc_frames = data['native_steady_crc_frames']
              require(type(crc_frames) is int and type(settings.get('native_image_crc')) is bool
                      and crc_frames == (data['verified_predictions'] if settings['native_image_crc'] else 0),
                      'Invalid native CRC frame count')
          verify_panel_observations(data)
          if HOME_HUD and ('opening_luma_rows' in data or 'receiver_crc' in paths['native_tuned']):
            verify_receiver_crc(paths['native_tuned'].get('receiver_crc'), count)
          verify_reply_windows(paths['native_tuned'], count)
          for side in (paths['native_tuned']['request_pair'], data['response_pair']):
            require(type(side.get('partial_deferred')) is int and 0 <= side['partial_deferred'] <= count-side['early_copies'],
                    'Invalid deferred copy count')
        first_stages = paths['native_tuned']['screen'].get('first_stages_ms')
        first = data['trace']['first']
        first_service = first['service_ns']*1e-6 if HOME_BULK else first['service_ms']
        require(isinstance(first_stages, list) and len(first_stages) == 4 and all(valid_peak(v) for v in first_stages)
                and sum(first_stages) <= first_service+.000003, 'Invalid first stage timing')
        if not HOME_BULK:
          require(data['request_volume']['compact_retries'] == 0 and 0 <= data['intake_retries'] <= data['response_pair']['silence_copies'],
                  'Invalid panel transport evidence')
        display = paths['native_tuned']['panel20']
        score = panel_score(display, data['steady_elapsed_s'], result['soak']['ai_20hz_exact'])
        if JETLINK_RENDERER:
          source = 'cluster_sim_drive' if HOME_HUD else 'cluster_live_offroad'
          require(display.get('source') == source and display.get('target_fps') == 20
                  and display.get('clock') == 'capture_to_last_chunk' and score['state'] == 'measured', 'Missing live HUD receipts')
          render, total = display.get('peak_render_ns'), display.get('peak_render_and_output_ns')
          require(type(render) is int and type(total) is int and 0 < render <= total and display['peak_ns'] <= total <= render+display['peak_ns'],
                  'Invalid live HUD timing')
          if HOME_HUD:
            validate_home_scene(display)
          result['renderer_bench'] = dict(score, source=display['source'], service_verified=False, physical_hud_verified=False,
                                          render_and_output_within_50ms=total <= 50_000_000)
          result['renderer_bench']['simultaneous_pass'] = score['simultaneous_pass'] and total <= 50_000_000
        else:
          result['diagnostic_panel'] = score
    result.update(tuned_minus_control=None if panel else timing_delta(timings['native_control'], timings['native_tuned']),
                  folded_casts=46, vision_profiles=ARM_SCHEDULES[:1] if stem else ARM_SCHEDULES, screening_gap_ms=100)
  elif folded:
    result['folded_casts'] = sum(n for n, _ in FOLDED_PARTS)
    result['eager_minus_spaced'] = timing_delta(timings['native_screened'], timings['native_eager'])
  else:
    result['transport_only_spaced_minus_pair'] = timing_delta(timings['transport_pair'], timings['transport_spaced'])
  return result


def bundle_source(source):
  # Only the locally assembled, pinned bench code. Never unpack input from the peer.
  import base64
  import zlib
  packed = base64.b64encode(zlib.compress(source.encode(), 6))
  require(len(packed) < 120000, 'Oversized bundle worker')
  return f'import base64,zlib;exec(zlib.decompress(base64.b64decode({packed!r},validate=True)))'


def client(compare=False, *, read_pool=False, balanced=False, bridge=False, paired=False, spaced=False, folded=False,
           tuned=False, stem=False, late_gpu=False, policy_gpu=False, front_gpu=False, bundle=False, middle=False, fused=False, soak=False, panel=False):
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  from openpilot.tools.nexo_usb import probe
  probe.guard()
  probe.require_usb_route('usb0')
  require(sha256_file(NATIVE_MODEL)[0] == MODEL, 'Comma model mismatch')
  mode = compare if compare in (TRACE, HYBRID, L2, HEADS, LINES_NOW, RESIDENT, MAPPED, NATIVE_USB, *CPU_MODES, *LAYER_MODES) else bool(compare)
  if mode in (USB, NATIVE_USB):
    import zstandard  # noqa: F401
    from openpilot.tools.nexo_usb.inference import photo_planes
    planes = photo_planes(NATIVE_MODEL.parents[4] / 'tinygrad_repo/test/models/efficientnet/car.jpg')
    if mode == NATIVE_USB:
      source = native_usb_source(folded=folded, tuned=tuned, stem=stem, late_gpu=late_gpu, policy_gpu=policy_gpu,
                                 front_gpu=front_gpu, bundle=bundle, middle=middle, fused=fused, soak=soak, panel=panel)
    else:
      source = pool_source(usb=True, balanced=balanced, bridge=bridge, paired=paired, spaced=spaced)
  elif mode in (POOL, CADENCE):
    source = pool_source(cadence=mode == CADENCE)
  elif mode in (RESIDENT, MAPPED):
    source = resident_source(read_pool, mapped=mode == MAPPED)
  else:
    source = Path(__file__).read_text().split('\n# Comma-only report readers', 1)[0]
    # Preserve the executable script while staying within the remote single-argument limit.
    source = '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith('# '))
  source += f'\nhost_main({mode!r})\n'
  if bundle:
    source = bundle_source(source)
  command = probe.ssh_command(None) + [str(ROOT / 'venv/bin/python') + ' -I -B -c ' + shlex.quote(source)]
  if panel:
    import gc
    if gc.isenabled():
      gc.collect()  # No peer or timed socket exists yet.
  probe.guard()
  with probe.child(command) as peer:
    timeout = 530 + (HEADROOM_LIMIT_S if mode in (*RESERVE_MODES, *CPU_MODES) else 0)
    if mode == NATIVE_USB:
      result = usb_exchange(peer, planes, 1530 if soak else 330, balanced=True, bridge=True, paired=True, spaced=True, native=True,
                            folded=folded, tuned=tuned, stem=stem, late_gpu=late_gpu, policy_gpu=policy_gpu,
                            front_gpu=front_gpu, bundle=bundle, middle=middle, fused=fused, soak=soak, panel=panel)
    elif mode == USB:
      result = usb_exchange(peer, planes, timeout, balanced=balanced, bridge=bridge, paired=paired, spaced=spaced)
    else:
      result = probe.read_peer(peer, timeout=timeout)
  probe.guard()
  probe.require_usb_route('usb0')
  return result if mode in (USB, NATIVE_USB) else verify_result(result, compare)


def cadence_codec(planes, check):
  """Local size and codec costs only. Never send dependent blocks using an existing capability."""
  import numpy as np
  import zstandard as zstd
  from openpilot.selfdrive.modeld.jetlink import block_codec, protocol
  from openpilot.tools.nexo_usb.inference import photo_frame

  independent = block_codec.select('delta_zstd')
  require(independent is not None, 'Missing native codec')
  rng = np.random.default_rng(20191219)
  totals = {}
  prior = received = None
  for i in range(32):
    check()
    image = photo_frame(planes, i) if i < 24 else rng.integers(0, 256, (2, 6, 128, 256), dtype=np.uint8)
    raw = image.tobytes() + rng.uniform(-1, 1, 524).astype(np.float32).tobytes()
    header = protocol.pack_infer_req(i+1)
    overhead = protocol.HEADER_SIZE + len(header)
    require(overhead + len(raw) == 395352, 'Unexpected native request')
    start = time.perf_counter_ns()
    packet = independent.encode(header, (raw[:393216], raw[393216:]))
    encoded = time.perf_counter_ns()
    restored = bytes(independent.decode(b''.join(packet), len(raw))) if packet else header + raw
    require(restored == header + raw, 'Changed independent block')
    baseline = protocol.HEADER_SIZE + sum(map(len, packet)) if packet else overhead + len(raw)
    group = 'reset' if i in (0, 12, 24) else 'photo' if i < 24 else 'noise'
    # A reset forces an independently decodable frame. Never reference a failed or incomplete decode.
    chosen, spent = baseline, encoded - start
    if group != 'reset':
      start = time.perf_counter_ns()
      history = zstd.ZstdCompressionDict(prior, dict_type=zstd.DICT_TYPE_RAWCONTENT)
      block = zstd.ZstdCompressor(level=2, dict_data=history, write_checksum=True).compress(raw)
      spent += time.perf_counter_ns() - start
      # Budget eight extra bytes for the reference id and CRC. No on-wire format is enabled here.
      if overhead + 8 + len(block) + 1024 <= baseline:
        history = zstd.ZstdCompressionDict(received, dict_type=zstd.DICT_TYPE_RAWCONTENT)
        decoded = zstd.ZstdDecompressor(dict_data=history).decompress(block, max_output_size=len(raw), allow_extra_data=False)
        require(decoded == raw, 'Changed temporal block')
        chosen, received = overhead + 8 + len(block), decoded[:393216]
      else:
        received = restored[len(header):len(header)+393216]
    else:
      received = restored[len(header):len(header)+393216]
    prior = raw[:393216]
    totals.setdefault(group, []).append((baseline, chosen, spent * 1e-6))
  check()
  return {k: dict(frames=len(rows), median_p95_max=np.percentile(rows, (50, 95, 100), axis=0).round(4).tolist())
          for k, rows in totals.items()}


def comma_codec_report():
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL
  from openpilot.tools.nexo_usb import probe
  def check():
    probe.guard()
    probe.require_usb_route('usb0')
  check()
  try:
    import zstandard  # noqa: F401
    from openpilot.tools.nexo_usb.inference import photo_planes
    planes = photo_planes(NATIVE_MODEL.parents[4] / 'tinygrad_repo/test/models/efficientnet/car.jpg')
  except (ImportError, OSError):
    return {'status': 'codec_or_photo_unavailable'}
  return dict(status='offline_only', groups=cadence_codec(planes, check))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-no-research', required=True, action='store_true')
  parser.add_argument('--disconnected-bench', required=True, action='store_true')
  modes = parser.add_mutually_exclusive_group()
  parser.add_argument('--read-nvmap-with-sudo', action='store_true', help='Allow sudo -n cat of page_pool_available_pages only during resident replay')
  modes.add_argument('--test-jetlink-home-hud', action='store_true', help='Detached only. Marked simulated drive on the idle standby panel')
  modes.add_argument('--test-jetlink-live-hud', action='store_true', help='Detached only. Isolated live cluster renderer on idle standby panel')
  modes.add_argument('--test-jetlink-panel-endurance', action='store_true', help='Detached panel trial with 9000 steady slots and prefix verification')
  modes.add_argument('--test-jetlink-panel20', action='store_true', help='Detached only. Lend idle boot display to the 20 FPS diagnostic during soak')
  modes.add_argument('--test-jetlink-soak', action='store_true', help='Bench only. Continuous 6000 slots with passive HUD evidence')
  modes.add_argument('--test-jetlink-fused', action='store_true', help='Bench only. Join late transitions and split the first USB request')
  modes.add_argument('--test-jetlink-middle', action='store_true', help='Bench only. CUDA residuals, verified strips and USB recovery')
  modes.add_argument('--test-jetlink-bundle', action='store_true', help='Bench only. CUDA front, six plus two residual blocks and policy via USB')
  modes.add_argument('--test-jetlink-front', action='store_true', help='Bench only. Verify three CUDA stem activations and policy via USB')
  modes.add_argument('--test-jetlink-policy', action='store_true', help='Bench only. CUDA stem and 26 FP32 head and policy layers via USB')
  modes.add_argument('--test-jetlink-late', action='store_true', help='Bench only. GPU stem and eight late vision projections via USB')
  modes.add_argument('--test-jetlink-stem', action='store_true', help='Bench only. CUDA graph first convolution and exact ARM suffix via USB')
  modes.add_argument('--test-native-tuned', action='store_true', help='Select exact ARM scheduling under bounded paired USB on a disconnected bench')
  modes.add_argument('--test-native-folded', action='store_true', help='Fold fixed ARM casts and compare spaced versus eager USB on a disconnected bench')
  modes.add_argument('--test-native-usb', action='store_true', help='CPU-only USB inference with separate transport replays, no engine build')
  modes.add_argument('--test-usb-spaced', action='store_true', help='Compare staggered TCP copies and a screened ARM session chain')
  modes.add_argument('--test-usb-paired', action='store_true', help='Compare bounded redundant USB frames and exact native session profiles')
  modes.add_argument('--test-usb-bridge', action='store_true', help='Compare two ARM boundaries with lossless state reuse and TCP diagnostics')
  modes.add_argument('--test-usb-balanced', action='store_true', help='Test lossless motion blocks, two FP32 cuts and matched native USB replay')
  modes.add_argument('--test-usb-replay', action='store_true', help='Timed synthetic USB round trips with independent feedback on a private bench socket')
  modes.add_argument('--test-vision-cadence', action='store_true', help='Replay independent 20 Hz histories with three FP32 GPU boundaries')
  modes.add_argument('--test-pooled-vision', action='store_true', help='RAM-only FP32 vision prefix and full CPU heads on synthetic images')
  modes.add_argument('--test-resident-lines', action='store_true', help='Mapped synthetic replay and four independent vision output checks')
  modes.add_argument('--test-resident-nvmap', action='store_true', help='Reuse a rejected research plan for synthetic memory measurements only')
  modes.add_argument('--compare-precision', action='store_true', help='Compare three retained plans without approving any')
  modes.add_argument('--trace-policy', action='store_true', help='Measure desire pulse controls and replay the policy on CPU')
  modes.add_argument('--check-hybrid', action='store_true', help='Measure GPU vision with original CPU policy and history probes')
  modes.add_argument('--test-l2-fp32', action='store_true', help='CPU gate, then one temporary RAM-only TensorRT L2 trial')
  modes.add_argument('--trace-heads', action='store_true', help='Replay vision and policy from retained FP32 hidden values')
  modes.add_argument('--trace-layers', action='store_true', help='CPU controls and one RAM-only FP32 plan with 16 added outputs')
  modes.add_argument('--trace-fp32-layers', action='store_true', help='Repeat original unchanged and trace only FP32 layers')
  modes.add_argument('--test-split-heads', action='store_true', help='Test independent output heads on three FP32 activations')
  modes.add_argument('--test-vision-lines-if-ready', action='store_true', help='Observe Jetson memory and only run the line trial if ready now')
  modes.add_argument('--test-vision-lines', action='store_true', help='Isolate lane and road-edge precision on the disconnected bench')
  modes.add_argument('--test-policy-precision', action='store_true', help='Compare attention and current feature precision on the isolated bench')
  modes.add_argument('--test-vision-precision', action='store_true', help='Compare ARM Conv and L2 precision before a RAM-only all-head GPU trial')
  modes.add_argument('--test-group-bias', action='store_true', help='Check three ARM FP16 grouped convolutions using independent per-channel bias')
  modes.add_argument('--trace-cpu-precision', action='store_true', help='Trace the unchanged ORT execution graph on CPU without a GPU build')
  modes.add_argument('--test-all-heads', action='store_true', help='Wait up to 120s for RAM if needed, then test all twelve FP32 paths')
  parser.add_argument('--jetson-ai-fd', action='store_true', help='Allow sudo -n for a temporary Jetson USB fd limited to AI interface 3')
  bulk = parser.add_mutually_exclusive_group()
  bulk.add_argument('--prefer-home-bulk', action='store_true', help='Use existing AI FunctionFS if provisioned, otherwise NCM')
  bulk.add_argument('--require-home-bulk', action='store_true', help='Stop before SSH if a dedicated FunctionFS path is unavailable')
  args = parser.parse_args()
  global SOAK_FRAMES, JETLINK_RENDERER, HOME_HUD, HOME_BULK, JETSON_AI_FD
  if args.jetson_ai_fd and not args.require_home_bulk:
    parser.error('--jetson-ai-fd requires --require-home-bulk')
  if (args.prefer_home_bulk or args.require_home_bulk) and not args.test_jetlink_home_hud:
    parser.error('Bulk requires --test-jetlink-home-hud')
  if not (args.test_jetlink_panel_endurance or args.test_jetlink_live_hud or args.test_jetlink_home_hud):
    return run_cli(args, parser)
  previous = SOAK_FRAMES, JETLINK_RENDERER, HOME_HUD, HOME_BULK, JETSON_AI_FD
  try:
    JETSON_AI_FD = args.jetson_ai_fd
    HOME_HUD = args.test_jetlink_home_hud
    JETLINK_RENDERER = args.test_jetlink_live_hud or HOME_HUD
    args.test_jetlink_panel_endurance = True
    args.test_jetlink_panel20 = True
    SOAK_FRAMES = 9000
    HOME_BULK = None
    if args.prefer_home_bulk or args.require_home_bulk:
      args.agnos = agnos_profile()
      try:
        HOME_BULK = bulk_gadget()
        if JETSON_AI_FD and HOME_BULK != (0x04d8, 0x1234):
          parser.error('--jetson-ai-fd requires the dedicated AGNOS 18.4 composite')
        reason = 'dedicated function present' if HOME_BULK else 'ffs.nexo-ai absent'
        if HOME_BULK == (0x04d8, 0x1234):
          require(args.agnos['version'] == args.agnos['setup'] == '18.4' and args.agnos['bind_sequence'] == 'set_adb_after_adbd',
                  'Unexpected AGNOS boot profile')
          agnos_owner_proof(3)
      except (OSError, ValueError) as exc:
        reason = f'cannot verify composite: {exc}'
        if HOME_BULK is not None:
          print(json.dumps(dict(status='aborted', phase='agnos_owner', error=reason, agnos=args.agnos,
                                ai_path_measured=None, usb_inference_measured=False, driving_approved=False,
                                production_cache_published=False, home_bench=dict(passed=False))))
          return 1
      if args.require_home_bulk and not HOME_BULK:
        print(json.dumps(dict(status='aborted', phase='bulk_preflight', error=reason, agnos=args.agnos, ai_path_requested='ffs_bulk',
                              ai_path_measured=None, usb_inference_measured=False, driving_approved=False,
                              production_cache_published=False, home_bench=dict(passed=False))))
        return 1
      args.bulk_probe = reason
      print(f'NEXO {reason}, AI path = {"bulk (pending Jetson check)" if HOME_BULK else "NCM"}', file=sys.stderr, flush=True)
    return run_cli(args, parser)
  finally:
    SOAK_FRAMES, JETLINK_RENDERER, HOME_HUD, HOME_BULK, JETSON_AI_FD = previous


def run_cli(args, parser):
  if HOME_HUD and hasattr(args, 'bulk_probe'):
    before_ncm = home_ncm_snapshot()
  if args.test_jetlink_panel20:
    args.test_jetlink_soak = True
  if args.read_nvmap_with_sudo and not (args.test_resident_nvmap or args.test_resident_lines):
    parser.error('--read-nvmap-with-sudo requires a resident experiment')
  compare = args.compare_precision
  cuda_trial = (args.test_jetlink_stem or args.test_jetlink_late or args.test_jetlink_policy or args.test_jetlink_front
                or args.test_jetlink_bundle or args.test_jetlink_middle or args.test_jetlink_fused or args.test_jetlink_soak)
  if args.test_native_usb or args.test_native_folded or args.test_native_tuned or cuda_trial:
    compare = NATIVE_USB
  elif args.test_usb_replay or args.test_usb_balanced or args.test_usb_bridge or args.test_usb_paired or args.test_usb_spaced:
    compare = USB
  elif args.test_vision_cadence:
    compare = CADENCE
  elif args.test_pooled_vision:
    compare = POOL
  elif args.test_resident_lines:
    compare = MAPPED
  elif args.test_resident_nvmap:
    compare = RESIDENT
  elif args.test_vision_lines_if_ready:
    compare = LINES_NOW
  elif args.test_vision_lines:
    compare = LINES
  elif args.test_policy_precision:
    compare = POLICY_PRECISION
  elif args.test_vision_precision:
    compare = VISION
  elif args.test_group_bias:
    compare = GROUP_BIAS
  elif args.trace_cpu_precision:
    compare = CPU_TRACE
  elif args.test_all_heads:
    compare = ALL_HEADS
  elif args.test_split_heads:
    compare = SPLIT
  elif args.trace_fp32_layers:
    compare = FP32_LAYERS
  elif args.trace_layers:
    compare = LAYERS
  elif args.trace_heads:
    compare = HEADS
  elif args.test_l2_fp32:
    compare = L2
  elif args.check_hybrid:
    compare = HYBRID
  elif args.trace_policy:
    compare = TRACE
  try:
    if args.test_jetlink_soak:
      report = client(compare, tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True, soak=True,
                      **({'panel': True} if args.test_jetlink_panel20 else {}))
    elif args.test_jetlink_fused:
      report = client(compare, tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True)
    elif args.test_jetlink_middle:
      report = client(compare, tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True)
    elif args.test_jetlink_bundle:
      report = client(compare, tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True)
    elif args.test_jetlink_front:
      report = client(compare, tuned=True, stem=True, policy_gpu=True, front_gpu=True)
    elif args.test_jetlink_policy:
      report = client(compare, tuned=True, stem=True, policy_gpu=True)
    elif args.test_jetlink_late:
      report = client(compare, tuned=True, stem=True, late_gpu=True)
    elif args.test_jetlink_stem:
      report = client(compare, tuned=True, stem=True)
    elif args.test_native_tuned:
      report = client(compare, tuned=True)
    elif args.test_native_folded:
      report = client(compare, folded=True)
    elif args.test_usb_spaced:
      report = client(compare, balanced=True, bridge=True, paired=True, spaced=True)
    elif args.test_usb_paired:
      report = client(compare, balanced=True, bridge=True, paired=True)
    elif args.test_usb_bridge:
      report = client(compare, balanced=True, bridge=True)
    elif args.test_usb_balanced:
      report = client(compare, balanced=True)
    else:
      report = client(compare, read_pool=True) if args.read_nvmap_with_sudo else client(compare)
    if compare == CADENCE and report['status'] == 'cadence_measured':
      try:
        report['comma_codec'] = comma_codec_report()
      except Exception as exc:
        report['comma_codec'] = failure(exc, 'comma_codec')
        report['status'] = 'aborted'
  except (Exception, KeyboardInterrupt) as exc:
    report = failure(exc, 'comma')
  if compare == USB:
    report.update(synthetic_photo=True, steady_frames=FRAMES, hud_concurrency_verified=False,
                  threads={'view': 2, **{k: 4 for k in USB_PATHS if k != 'view'}})
  if compare in (RESIDENT, MAPPED, POOL, CADENCE, USB, NATIVE_USB):
    report['numerical_equivalence_verified'] = False
  named_trials = (HYBRID, TRACE, L2, HEADS, LINES_NOW, RESIDENT, MAPPED, NATIVE_USB, *CPU_MODES, *LAYER_MODES)
  trial = compare if compare in named_trials else ('precision_comparison' if compare else TRIAL)
  if args.test_usb_balanced:
    trial = 'usb_balanced'
    report.update(steady_frames=usb_count(True), threads=dict.fromkeys(BALANCED_PATHS, 2), codec='motion_xor_zstd1')
  if args.test_usb_bridge:
    trial = 'usb_bridge'
    report.update(steady_frames=usb_count(True), threads=dict.fromkeys(BRIDGE_PATHS, 2), codec='motion_zstd1_state_digest_fp16')
  if args.test_usb_paired:
    trial = 'usb_paired'
    threads = dict.fromkeys(PAIRED_PATHS, 2)
    threads['native_checked'] = report.get('paths', {}).get('native_checked', {}).get('selected_profile', [None])[0]
    report.update(steady_frames=usb_count(True), threads=threads, codec='motion_hint_state_digest_fp16', native_profiles=NATIVE_PROFILES)
  if args.test_usb_spaced or args.test_native_usb or args.test_native_folded:
    trial = NATIVE_USB if args.test_native_usb else 'usb_spaced'
    screen = report.get('paths', {}).get('native_screened', {}).get('screen', {})
    threads = [t for _, t, _ in ARM_CHAIN] if screen.get('selected') == 'arm_chain' else 2 if screen else None
    report.update(steady_frames=usb_count(True), threads=dict(view_pair=2, view_spaced=2, native_screened=threads),
                  codec='motion_hint_state_digest_fp16', copy_gap_ms=COPY_GAP_MS)
    if args.test_native_usb:
      report.update(threads=dict(native2=2, native_screened=threads), synthetic_photo=True, hud_concurrency_verified=False,
                    transport_only=list(NATIVE_PATHS[2:]), gpu_inference_measured=False)
    if args.test_native_folded:
      trial = 'native_folded'
      report.update(threads=dict(native2=2, native_screened=threads, native_eager=threads), synthetic_photo=True,
                    copy_gap_ms=dict(native2=COPY_GAP_MS, native_screened=COPY_GAP_MS, native_eager=0),
                    hud_concurrency_verified=False, transport_only=[], gpu_inference_measured=False)
  if args.test_native_tuned or cuda_trial:
    trial = 'jetlink_cuda_stem' if args.test_jetlink_stem else 'native_tuned'
    index = report.get('paths', {}).get('native_tuned', {}).get('screen', {}).get('schedule_index')
    if index is None:
      index = report.get('partial', {}).get('selection', {}).get('schedule_index')
    selected = schedule_details(index) if index is not None else {}
    report.update(steady_frames=usb_count(True), threads=dict(native_control=2, native_tuned=selected.get('threads')),
                  run_spin=selected.get('run_spin'), head_inter_op=selected.get('head_inter_op'),
                  input_path=selected.get('input_path'), binary_adds=selected.get('binary_adds'),
                  widened_cubes=selected.get('widened_cubes'), cpu_binding=selected.get('cpu_binding'),
                  front_block_base=selected.get('front_block_base'), late_block_base=selected.get('late_block_base'),
                  projection_blocks=selected.get('projection_blocks'),
                  projected_convs=selected.get('projected_convs'), policy_tail_rows=selected.get('policy_tail_rows'),
                  policy_bound_casts=selected.get('policy_bound_casts'), policy_bound_bytes=selected.get('policy_bound_bytes'),
                  outage_limit_ms=OUTAGE_MS,
                  codec=dict(native_control='verified_zero_residual_fp16', native_tuned='verified_zero_residual_xor_fp16'),
                  request_silence_ms=PairedUSB.REQUEST_SILENCE_MS, followup_ms=PairedUSB.FOLLOWUP_MS, next_request_ms=PairedUSB.NEXT_REQUEST_MS,
                  reply_silence_ms=PairedUSB.REPLY_SILENCE_MS, recheck_ms=PairedUSB.RECHECK_MS,
                  queue_check_ms=PairedUSB.QUEUE_CHECK_MS, rescued_queue_ms=PairedUSB.RESCUED_QUEUE_MS,
                  reserve_wait_ms=RESCUE_WAIT_MS, reply_check_ms=PairedUSB.REPLY_CHECK_MS,
                  rescued_check_ms=PairedUSB.RESCUED_CHECK_MS, late_check_ms=PairedUSB.LATE_CHECK_MS,
                  nhwc_convs=selected.get('nhwc_convs'), depthwise_groups=selected.get('depthwise_groups'),
                  request_gap_ms=COPY_GAP_MS, response_gap_ms=0, synthetic_photo=True,
                  hud_concurrency_verified=False, transport_only=[], gpu_inference_measured=report.get('gpu_inference_measured', False))
    if args.test_jetlink_soak or args.test_jetlink_fused:
      trial = 'jetlink_cuda_soak' if args.test_jetlink_soak else 'jetlink_cuda_fused'
      report['codec']['native_tuned'] = 'split_verified_pair_strips_xor_fp16'
      report.update(gpu_scope='front_middle_18_late_36_22_vision_4_temporal', full_gpu_inference=False,
                    front_reply_ms=MIDDLE_REPLY_MS, request_silence_ms=FUSED_SILENCE_MS,
                    next_request_ms=FUSED_RETRY_MS, reply_silence_ms=MIDDLE_GRACE_MS)
      if args.test_jetlink_soak:
        report['codec']['native_tuned'] = 'pipelined_pair_strips_xor_fp16'
        report.update(steady_frames=SOAK_FRAMES, intake_ms=INTAKE_MS, physical_hud_verified=False,
                      hud_concurrency_verified=report.get('soak', {}).get('simultaneous_pass') is True)
        if args.test_jetlink_panel20:
          trial = 'jetlink_panel_endurance' if args.test_jetlink_panel_endurance else 'jetlink_panel20'
          if args.test_jetlink_panel_endurance:
            usb = report.get('paths', {}).get('native_tuned', {}).get('usb', {})
            report['previous_6001_identical'] = usb.get('prefix_6001_sha256') == PANEL_BASELINE_SHA
            if JETLINK_RENDERER:
              trial = 'jetlink_home_hud' if HOME_HUD else 'jetlink_live_hud'
              if HOME_HUD:
                report.update(simulated_drive=True, vehicle_data_published=False, hud_ffmpeg_threads=2,
                              hud_encoder_input='nv12', opening_luma_rows=usb.get('opening_luma_rows'), normal_reply_probe_ms=4,
                              single_retrans_reply_probe_ms=3,
                              delayed_request_stagger_ms=1, delayed_request_after_ms=9, immediate_request_after_ms=14,
                              opening_crc_lane=3, final_wait_us=0)
              if HOME_HUD and HOME_BULK:
                report.update(sim_h264_target=SIM_BULK_RATE, sim_h264_preset='superfast')
              report['previous_9001_identical'] = usb.get('received_sha256') == RENDERER_BASELINE
              report.update(operating_service_changed=False, renderer_target_fps=20)
              if not HOME_BULK:
                report['prime_bytes_per_lane'] = (sum(row['bytes_per_lane'] for row in usb.get('warmup', {}).get('window_primes', []))
                                                  if HOME_HUD else 12288)
          report['vehicle_fallback_verified'] = False
          report['codec']['native_control'] = 'local_cpu_seed_fp16_reference'
          report.update(diagnostic_only=True, risk_front_reply_ms=PANEL_RISK_MS, risk_service_ms=PANEL_SERVICE_MS,
                        intake_after_send_ms=PANEL_ACK_MS, intake_latest_ms=PANEL_ACK_CAP_MS,
                        request_stagger_target_ms=PANEL_REQUEST_MS, normal_reply_stagger_target_ms=PANEL_RESPONSE_MS,
                        request_gap_ms=dict(native_control=None, native_tuned=0),
                        candidate_ack_check_ms=PANEL_ACK_MS, panel_before_fixed=True)
          report['codec']['native_tuned'] = 'triple_raster_fast_strips_xor_fp16'
    elif args.test_jetlink_middle:
      trial = 'jetlink_cuda_middle'
      report['codec']['native_tuned'] = 'verified_pair_strips_xor_fp16'
      report.update(gpu_scope='front_middle_18_convs_6_plus_2_residuals_22_vision_4_temporal', full_gpu_inference=False,
                    front_reply_ms=MIDDLE_REPLY_MS, request_silence_ms=MIDDLE_SILENCE_MS,
                    next_request_ms=MIDDLE_RETRY_MS, reply_silence_ms=MIDDLE_GRACE_MS)
    elif args.test_jetlink_bundle:
      trial = 'jetlink_cuda_bundle'
      report.update(gpu_scope='front_6_plus_2_residuals_22_vision_4_temporal', front_reply_ms=PairedUSB.FRONT_REPLY_MS, full_gpu_inference=False)
    elif args.test_jetlink_front:
      trial = 'jetlink_cuda_front'
      report.update(gpu_scope='three_conv_gelu_and_22_vision_4_temporal', front_reply_ms=PairedUSB.FRONT_REPLY_MS, full_gpu_inference=False)
    elif args.test_jetlink_policy:
      trial = 'jetlink_cuda_policy'
      report.update(gpu_scope='first_conv_and_22_vision_4_temporal', full_gpu_inference=False)
    elif args.test_jetlink_late:
      trial = 'jetlink_cuda_late'
      report.update(gpu_scope='first_conv_and_eight_projections', full_gpu_inference=False)
    elif args.test_jetlink_stem:
      report.update(gpu_scope='first_conv_only', full_gpu_inference=False)
  report.update(trial=trial, model_sha256=MODEL, absolute_limit=LIMIT,
                engine_built=report.get('engine_built') if compare in (L2, LINES_NOW, *LAYER_MODES) else False, driving_approved=False,
                production_cache_published=False, live_camera=False,
                usb_inference_measured=(compare == USB and report['status'] == 'usb_measured') or
                                       (compare == NATIVE_USB and report['status'] == 'native_usb_measured'))
  if HOME_HUD:
    report['ai_path_requested'] = 'ffs_bulk' if HOME_BULK else 'ncm_tcp'
    report['ai_path_measured'] = home_ai_path(report)
    if hasattr(args, 'bulk_probe'):
      report['bulk_probe'] = args.bulk_probe
      report['agnos'] = args.agnos
      report['agnos_owner_required'] = HOME_BULK == (0x04d8, 0x1234)
      report['jetson_ai_fd_requested'] = JETSON_AI_FD
      report['ncm_preservation'] = home_preservation(before_ncm, home_ncm_snapshot())
    if HOME_BULK:
      report['codec']['native_tuned'] = 'raw_uint8_state_digest_fp16'
      # These are TCP configuration fields, never measured bulk latencies.
      for name in ('request_silence', 'followup', 'next_request', 'reply_silence', 'recheck', 'queue_check', 'rescued_queue',
                   'reserve_wait', 'reply_check', 'rescued_check', 'late_check', 'request_gap', 'response_gap', 'front_reply',
                   'intake', 'normal_reply_probe', 'single_retrans_reply_probe', 'delayed_request_stagger', 'delayed_request_after',
                   'immediate_request_after', 'risk_front_reply', 'risk_service', 'intake_after_send', 'intake_latest',
                   'request_stagger_target', 'normal_reply_stagger_target', 'candidate_ack_check'):
        report.pop(name+'_ms', None)
      for name in ('opening_crc_lane', 'final_wait_us', 'prime_bytes_per_lane', 'opening_luma_rows'):
        report.pop(name, None)
    report['home_bench'] = home_verdict(report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report['home_bench']['passed'])
  print(json.dumps(report, indent=2, allow_nan=False))
  expected = {NATIVE_USB: 'native_usb_measured', USB: 'usb_measured', CADENCE: 'cadence_measured', POOL: 'pooled_vision_measured',
              MAPPED: 'resident_lines_measured', RESIDENT: 'resident_measured',
              LINES: 'lines_measured', LINES_NOW: 'lines_measured',
              POLICY_PRECISION: 'policy_precision_measured', VISION: 'vision_measured',
              GROUP_BIAS: 'group_bias_measured', CPU_TRACE: 'cpu_trace_measured',
              ALL_HEADS: 'all_layers_measured', SPLIT: 'split_layers_measured',
              FP32_LAYERS: 'fp32_layers_measured', LAYERS: 'layers_measured',
              HEADS: 'heads_measured', L2: 'l2_measured', HYBRID: 'hybrid_measured',
              TRACE: 'policy_measured', True: 'precision_measured', False: 'synthetic_passed'}[compare]
  if args.test_jetlink_panel20:
    score = 'renderer_bench' if JETLINK_RENDERER else 'diagnostic_panel'
    return int(report['status'] != expected or (args.test_jetlink_panel_endurance and not report['previous_6001_identical'])
               or (JETLINK_RENDERER and not report['previous_9001_identical'])
               or report.get(score, {}).get('simultaneous_pass') is not True
               or report.get('paths', {}).get('native_control', {}).get('recovery', {}).get('before_700ms') is not True)
  if args.test_jetlink_soak and not report['hud_concurrency_verified']:
    return 1
  return int(report['status'] != expected)


if __name__ == '__main__':
  raise SystemExit(main())
