"""Disconnected Offroad bench only. Inspect retained plans, never build or publish."""
import argparse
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
FRAMES = 140
LIMIT = .005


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


def cpu_references(stack, original, graph, progress):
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
    return reference(original, 'cpu_reference'), reference(graph, 'cpu_adapter')
  finally:
    sys.path[:] = before


def precision_samples(engine, original, adapted, contract):
  """Copy all outputs before a pinned buffer can be reused. Never time these checks."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy, onnx_contract
  samples = []
  def snapshot(outputs):
    onnx_contract.validate_outputs(outputs, {'outputs': (1, 2576)}, {'outputs': np.float16})
    return outputs['outputs'][0].copy()
  for i in range(8):
    feeds = accuracy.feeds_for_case(contract, i)
    digest = accuracy.input_digest(feeds)
    cpu = snapshot(original.run(feeds))
    candidate = snapshot(adapted.run(feeds))
    engine.load_inputs(feeds)
    require(set(feeds) == set(engine.inputs) and all(np.array_equal(engine.host_input(k), v) for k, v in feeds.items()),
            'Pinned input mismatch')
    plain = snapshot(engine.run_without_graph())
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


def validate(release, progress, name=TRIAL, expected=None):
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
  if name == FP32:
    from openpilot.tools.jetson.engine_experiments import fp32_compute
    expected_graph = fp32_compute(expected_graph)
  require(hashlib.sha256(expected_graph.SerializeToString()).hexdigest() == graph_sha, 'Unexpected experiment graph')
  del expected_graph
  pair = onnx_contract.verify_pair(original, graph, MODEL, graph_sha)
  progress['phase'] = 'abi'
  import tensorrt as trt
  from jetlink.server.backends.trt import engine, build
  prepare_engine.runtime_preflight(marker, sys.version_info[:2], platform.machine(), trt.__version__)
  require(build.device_tag() == 'Orin-sm87', 'Device mismatch')
  checked = trt_observation.engine_class(engine)
  with ExitStack() as stack:
    cpu, adapted = cpu_references(stack, original, graph, progress)
    progress['phase'] = 'gpu_load'
    require(prepare_engine.digest(plan) == plan_sha, 'Plan changed')
    gpu = checked(str(plan))
    stack.callback(trt_observation.verify_cleanup, gpu)
    stack.callback(gpu.close)
    engine_candidates.check_bindings(gpu, pair['candidate'])
    progress['phase'] = 'comparison'
    if expected is None:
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
  os.dup2(2, 1)  # Preserve the SSH JSON channel even if a native library writes stdout.
  os.nice(5)
  os.environ.update(CUDA_CACHE_DISABLE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
  progress = {'phase': 'imports'}
  try:
    report = compare_precision(release, progress) if compare else validate(release, progress)
  except Exception as exc:
    report = failure(exc, progress['phase'])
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


def watch(release, config, config_bytes, lock, compare=False):
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  from openpilot.tools.jetson.nexo_n16_upstream_audit import VENDOR, blob_id, read_bounded
  protected_data(ROOT)
  verify_whole_vendor(release)
  for name, blob in (('queues.py', '87095fc02fe557628f18493ac02100295a05e9c2'),
                     ('spec.py', '97e6f48449b34fb8527df20ca5cb4b72f4520221')):
    require(blob_id(read_bounded(release / VENDOR / name)) == blob, 'Unexpected Carrot queue or contract source')
  port = reverse_offroad()
  first_check = time.monotonic()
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
  child = context.Process(target=worker, args=(os.getpid(), release, tx, compare))
  def check():
    if (select.select([0], [], [], 0)[0] or (ROOT / 'current').resolve() != release or config.read_bytes() != config_bytes
        or not os.path.samestat(os.fstat(lock.fileno()), os.stat(lock.name, follow_symlinks=False))):
      return False
    if child.pid is None:
      return time.monotonic() - first_check < 2
    if lease.thread is None:
      lease.start()
    return lease.allowed()
  def disk_ok():
    return shutil.disk_usage(ROOT).free >= supervisor.DISK_FLOOR
  available = supervisor.available()
  require(available >= supervisor.START_MIN, f'Available bytes {available}, start reserve {supervisor.START_MIN}')
  with rx, tx:
    try:
      monitor = supervisor.supervise(child, check, supervisor.available, disk_ok, MODEL, TRIAL, timeout=480)
      require(check() and rx.poll(1), 'Offroad check or result unavailable')
      result = json.loads(rx.recv_bytes(4096))
    finally:
      require(lease.close(), 'Offroad monitor did not close')
      if refresh_error is not None:
        raise refresh_error
  reverse_offroad(port)
  require((ROOT / 'current').resolve() == release and config.read_bytes() == config_bytes,
          'Final Offroad or installation check failed')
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
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise RuntimeError('Other research active') from exc
    return watch(release, config, original, lock, compare)


def host_main(compare):
  try:
    result = host(compare)
  except Exception as exc:
    result = failure(exc, 'preflight_or_monitor')
  print(json.dumps(result, allow_nan=False))


def verify_result(result, compare=False):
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


def client(compare=False):
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  from openpilot.tools.nexo_usb import probe
  probe.guard()
  probe.require_usb_route('usb0')
  require(sha256_file(NATIVE_MODEL)[0] == MODEL, 'Comma model mismatch')
  source = Path(__file__).read_text().split('\ndef client(', 1)[0] + f'\nhost_main({bool(compare)})\n'
  command = probe.ssh_command(None) + [str(ROOT / 'venv/bin/python') + ' -I -B -c ' + shlex.quote(source)]
  probe.guard()
  with probe.child(command) as peer:
    result = probe.read_peer(peer, timeout=530)
  probe.guard()
  probe.require_usb_route('usb0')
  return verify_result(result, compare)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-no-research', required=True, action='store_true')
  parser.add_argument('--disconnected-bench', required=True, action='store_true')
  parser.add_argument('--compare-precision', action='store_true', help='Compare three retained plans without approving any')
  compare = parser.parse_args().compare_precision
  try:
    report = client(compare)
  except (Exception, KeyboardInterrupt) as exc:
    report = failure(exc, 'comma')
  report.update(trial='precision_comparison' if compare else TRIAL, model_sha256=MODEL, absolute_limit=LIMIT, engine_built=False, driving_approved=False,
                production_cache_published=False, live_camera=False, usb_inference_measured=False)
  print(json.dumps(report, indent=2, allow_nan=False))
  return int(report['status'] != ('precision_measured' if compare else 'synthetic_passed'))


if __name__ == '__main__':
  raise SystemExit(main())
