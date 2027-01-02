"""One supervised FE experiment on a detached Jetson. No installation, activation or production plan."""
import fcntl
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import select
import shutil
import stat
import sys
import tempfile
import threading
import time

from openpilot.tools.jetson import fe_gelu, fe_ort, prepare_engine, ssh_preflight
from openpilot.tools.jetson.hud_memory import boot_crossing, hud_members, hud_role, service_memory, start_bounds, start_ticks
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA

ROOT = prepare_engine.ROOT
BENCHMARK_SAMPLES = 20
WATCHDOG_S = 960


class Blocked(RuntimeError):
  pass


def require(ok, reason):
  if not ok:
    raise Blocked(reason)


def verify_vendor_files(vendor, *, builder_files=()):
  """Pin both FE history and the CUDA teardown wrapper used by the isolated experiment."""
  from openpilot.tools.jetson.nexo_n16_upstream_audit import blob_id
  for name, blob in (*builder_files,
                     ('queues.py', '87095fc02fe557628f18493ac02100295a05e9c2'),
                     ('client.py', '86a2a3d880907498fa3424eab8e078504e8329ac'),
                     ('server/session.py', '1f2c1ba148df708c1134ef9bef4d224be4393702'),
                     ('protocol.py', 'ee597c0efe6b9deadc4f3b90bc829ac38db12889'),
                     ('transport/base.py', '170c5715721cc40bd239ea8eb0b556091e23c03a'),
                     ('spec.py', '97e6f48449b34fb8527df20ca5cb4b72f4520221'),
                     ('onnx_meta.py', 'ffc306e43d26309242a2d2084de47eb2e36f67be'),
                     ('server/backends/trt/cudart.py', 'e415fd4167a4caa5e3b94d1154cc4b9509f91840')):
    require(blob_id(_runtime_bytes(vendor / name)) == blob, 'JETLINK_CONTRACT')


def check_runtime(root, release, settings):
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS, PINNED_CARROT_COMMIT, VENDOR
  protected_data(root)
  require(release.parent == root/'releases', 'RELEASE_PATH')
  # Use the same vendor pins as verify_whole_vendor without loading a second
  # model's trial in the supervisor. Check the ABI against that same manifest.
  marker = json.loads(_runtime_bytes(release/'NEXO_RUNTIME.json'))
  require(isinstance(marker, dict) and marker.get('carrot_commit') == PINNED_CARROT_COMMIT, 'JETLINK_CONTRACT')
  verify_vendor_files(release / VENDOR, builder_files=BLOBS.items())
  require(marker['runtime'].get('l4t') == '36.4.7' and marker['model'].get('sha256') == MODEL_SHA, 'RELEASE_MODEL')
  # This checks only the declared ABI. Import TensorRT and verify its actual
  # __version__ inside the disposable child, never in the parent before fork.
  prepare_engine.runtime_preflight(marker, sys.version_info[:2], platform.machine(), marker['runtime'].get('tensorrt'))
  require(settings.get('display_only') is True and settings.get('transport') == 'ncm-tcp'
          and settings.get('model_sha256') == MODEL_SHA, 'DISPLAY_ONLY_CONFIG')
  require(prepare_engine.digest(release/prepare_engine.MODEL) == MODEL_SHA, 'INSTALLED_FE_MODEL')


def _prefix(path, size, before=None):
  if before is None:
    before = path.lstat()
  if not stat.S_ISREG(before.st_mode):
    raise ValueError
  with open(path, 'rb', opener=lambda p, f: os.open(p, f | os.O_NONBLOCK | os.O_NOFOLLOW)) as source:
    data = source.read(size)
    after = os.fstat(source.fileno())
    if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
      raise ValueError
    return data


def _runtime_bytes(path, expected=None):
  """Read only the initial file length plus an EOF probe, retaining the audit cap."""
  from openpilot.tools.jetson.nexo_n16_upstream_audit import MAX_BYTES
  try:
    before = path.lstat()
    size = before.st_size
    if not 0 < size <= MAX_BYTES or (expected is not None and size != len(expected)):
      raise ValueError('Unexpected runtime file size')
    data = _prefix(path, size + 1, before)
    current = path.lstat()
    if len(data) != size or not os.path.samestat(before, current) or before.st_ctime_ns != current.st_ctime_ns:
      raise ValueError('Runtime file changed during read')
    return data
  except FileNotFoundError as exc:
    raise ValueError('Missing runtime file') from exc


def display_config(path, expected=None):
  try:
    return _runtime_bytes(path, expected)
  except (OSError, ValueError):
    return None


def still_current(root, release, config, lock=None):
  if select.select([0], [], [], 0)[0] or (root/'current').resolve(strict=True) != release:
    return False
  if (not config or display_config(root/'updates/nexo-ncm.json', config) != config
      or os.path.lexists(root/'updates/nexo-install-transaction.json')):
    return False
  if lock is not None and not os.path.samestat(os.fstat(lock.fileno()), os.stat(lock.name, follow_symlinks=False)):
    return False
  return True


def _reverse_probe(port=None, *, state_only=False):
  # Same existing identity as level5.reverse_offroad. Never enroll a host,
  # save a key or fall back to an unverified SSH session.
  identity = ROOT/'cache/nexo-ai-ssh/id_ed25519'
  require(identity.resolve() == identity and identity.is_file(), 'REVERSE_IDENTITY_MISSING')
  target = 'comma@' + ssh_preflight.COMMA
  if state_only:
    # Reuse the pinned state reader instead of requesting a public key inventory.
    try:
      port = ssh_preflight.inventory(target, str(identity))['port']
    except ssh_preflight.SSHFailure as exc:
      raise Blocked('REVERSE_CONFIG') from exc
    require(type(port) is int and 1 <= port <= 65535, 'REVERSE_PORT')
  result = ssh_preflight.probe(target, str(identity), live_port=port)
  code = result.get('code')
  require(result.get('ok') is True, code if code in ssh_preflight.GUIDANCE else 'REVERSE_SSH_FAILED')
  return result


def reverse(port=None):
  result = _reverse_probe(port)
  require(result.get('offroad_allowed') is True, 'OFFROAD_DENIED')
  value = result['client']['port'] if port is None else port
  require(type(value) is int and 1 <= value <= 65535, 'REVERSE_PORT')
  return value


def check_vendor_imports(vendor):
  # This child inherits the supervisor's imports across fork. A sys.path
  # change alone cannot replace an already imported package or submodule.
  for name, module in tuple(sys.modules.items()):
    if name == 'jetlink' or name.startswith('jetlink.'):
      source = getattr(module, '__file__', None)
      path = vendor.joinpath(*name.split('.')[1:])
      allowed = (path/'__init__.py',) if name == 'jetlink' else (path/'__init__.py', path.with_suffix('.py'))
      require(source and Path(source).resolve(strict=True) in allowed, 'JETLINK_IMPORT')


def worker(parent, release, stage, paced=False, sidecar=False, deadline_ns=None):
  from openpilot.tools.jetson import engine_experiments, nexo_n16_candidate_supervisor as supervisor
  supervisor.child_session(parent)
  os.nice(5)
  # Log output from TensorRT must not corrupt the one-line result or leak
  # paths to the terminal. Only the validated counters leave the temp stage.
  with open(os.devnull, 'wb') as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
  os.environ.update(CUDA_CACHE_DISABLE='1', TMPDIR=str(stage), CUDA_MODULE_LOADING='LAZY')
  tempfile.tempdir = str(stage)
  from openpilot.tools.jetson.nexo_n16_upstream_audit import VENDOR
  check_vendor_imports(release / VENDOR)
  engine_experiments.worker(ROOT, release, stage, BENCHMARK_SAMPLES, fe_gelu.TRIAL, paced=paced, fe_sidecar=sidecar,
                            fe_deadline_ns=deadline_ns)


def _phase_costs(row):
  """Only release durations of consecutive, observed phases on the supervisor clock."""
  names = ('build', 'load', 'warm', 'benchmark', 'replay', 'paced')
  marks, deadline = row.get('fe_stage_ns'), row.get('fe_deadline_ns')
  if type(deadline) is not int or not isinstance(marks, dict) or not 3 <= len(marks) <= len(names) + 2:
    return None
  keys = (*names[:len(marks) - 2], 'cleanup', 'closed')
  if set(marks) != set(keys):
    return None
  previous = deadline - WATCHDOG_S * 10**9
  elapsed = {}
  for phase, key in zip(('prepare', *keys[:-1]), keys, strict=True):
    current = marks[key]
    if type(current) is not int or not 0 <= previous <= current < deadline:
      return None
    elapsed[phase] = current - previous
    previous = current
  return elapsed


def _paced_window(phases, remaining_ns):
  # Both replay modes sample the first slot after Jetlink setup. Slot
  # 9,001 starts 450 s later and must finish before engine cleanup.
  if not isinstance(phases, dict) or 'paced' not in phases or type(remaining_ns) is not int:
    return False
  origin = WATCHDOG_S * 10**9 - remaining_ns
  start = sum(value for key, value in phases.items() if key not in ('paced', 'cleanup'))
  return start <= origin < start + phases['paced'] - (fe_gelu.PACED_FRAMES - 1) * fe_gelu.PERIOD_NS


def _continuous_ok(record, receipt, row, short, phases):
  """A continuous history has its own CPU data and must fit the same absolute watchdog."""
  if (not isinstance(receipt, dict) or not isinstance(record, dict)
      or not _paced_window(phases, record.get('paced_remaining_ns'))
      or not all(type(receipt.get(k)) is int and receipt[k] > 0 for k in ('worker_pid', 'cpu_pid'))
      or receipt['worker_pid'] == receipt['cpu_pid'] or receipt.get('source_sha256') != short
      or record['paced_remaining_ns'] != row.get('paced_remaining_ns')):
    return False
  return fe_gelu.continuous_module().continuous_passed(record, receipt, row['plan_sha256'])


def verdict(result, *, paced=False):
  """Validate the complete experiment again before reporting any parity."""
  from openpilot.tools.jetson.engine_experiments import fe_build_minimum, fe_cpu_reserved, fe_heap_reserved, fe_load_minimum
  from openpilot.tools.jetson import fe_gelu as fe
  trials = result.get('trials')
  row = trials[0] if isinstance(trials, list) and len(trials) == 1 and isinstance(trials[0], dict) else {}
  cpu = result.get('cpu_replay')
  gpu = row.get('gpu_replay')
  # Both candidate runs must bind to the same complete ordered sequence, not just equal totals.
  digests = [record.get(key) for record in (cpu, gpu) if isinstance(record, dict)
             for key in ('reference_outputs_sha256', 'candidate_outputs_sha256')]
  same = (len(digests) == 4 and isinstance(digests[0], str) and bool(re.fullmatch('[a-f0-9]{64}', digests[0]))
          and all(v == digests[0] for v in digests))
  memory = {}
  marks = result.get('heap')
  if isinstance(marks, dict):
    for name, mark in (('export', marks.get('export')), ('reference', marks.get('reference')),
                       ('cpu', marks.get('cpu')), ('handoff', marks.get('handoff')), ('parser', row.get('parser_heap')),
                       ('preload', row.get('preload_heap'))):
      keys = ('rss_before_kib', 'rss_after_kib', 'available_before_kib', 'available_after_kib')
      if isinstance(mark, dict) and all(type(mark.get(k)) is int and 0 < mark[k] <= 16 << 20 for k in keys):
        memory[name] = {k: mark[k] for k in keys}
  plan = row.get('plan_sha256')
  plan_seen = isinstance(plan, str) and bool(re.fullmatch('[a-f0-9]{64}', plan)) and plan == row.get('serialized_plan_sha256')
  low = fe_build_minimum(row)
  # These independent reads can catch a shortfall before the periodic worker sampler starts.
  reads = result.get('builder_available_bytes')
  builder_samples = [v for v in reads if type(v) is int and 0 < v <= 16 << 30] if isinstance(reads, list) else []
  startup = result.get('runtime_checkpoints')
  required = {'trt', 'jetlink', 'device', 'model', 'trial'}
  startup_samples = ([v for k, v in startup.items() if k in required and type(v) is int and 0 <= v <= 16 << 30]
                     if isinstance(startup, dict) else [])
  if ('runtime_remaining_ns' in result or not isinstance(reads, list) or len(reads) != 3 or len(builder_samples) != 3
      or not isinstance(startup, dict) or set(startup) != required or len(startup_samples) != len(required)):
    low = None
  elif low is not None:
    low = min(low, *builder_samples, *startup_samples)
  load_low = fe_load_minimum(row)
  final = row.get('memory_after')
  remaining = final.get('MemAvailable_bytes') if isinstance(final, dict) else None
  loaded = row.get('postload_available_bytes')
  # Require every requested boundary, including the post-replay sample
  # before CUDA teardown. The parent also observes the intervals between.
  inference = row.get('inference_checkpoints')
  expected = {'warm_entry', 'warm', 'benchmark', 'replay'} | ({'paced'} if paced else set())
  active_mib = {}
  if isinstance(inference, dict):
    active_mib = {k: v >> 20 for k, v in inference.items() if k in expected and type(v) is int and 0 <= v <= 16 << 30}
  complete = set(active_mib) == expected and set(inference) == expected
  cpu_reserved = fe_cpu_reserved(memory)
  # Revalidate the original model digest's pending read buffer. The
  # minimum alone cannot distinguish this boundary from a later idle one.
  model_free = startup.get('model') if isinstance(startup, dict) else None
  model_short = type(model_free) is int and model_free < (2 << 30) + prepare_engine.DIGEST_BLOCK_BYTES
  reserved = (not model_short and low is not None and low >= 2 << 30 and type(remaining) is int and 2 << 30 <= remaining <= 16 << 30
              and load_low is not None and load_low >= 2 << 30
              and complete and min(active_mib.values()) >= 2048
              and cpu_reserved and fe_heap_reserved(memory.get('parser')) and fe_heap_reserved(memory.get('preload')))
  bounded = (reserved and row.get('parser_link_released') is True
             and type(row.get('workspace_bytes')) is int and row['workspace_bytes'] == 256 << 20
             and row.get('strict_fp32') is True and row.get('fp16_flag') is False
             and type(row.get('optimization_level')) is int and row['optimization_level'] == 1)
  # Three benchmark warmups, every timed sample and one independent final readback.
  repeats = all(type(row.get(key)) is int and row[key] == count for key, count in (
    ('warmup_runs', 3), ('measured_runs', BENCHMARK_SAMPLES), ('fe_benchmark_repeats', 3 + BENCHMARK_SAMPLES + 1)))
  # The CPU child runs locally and never launches CUDA. A GPU replay
  # report duplicated into both slots cannot establish an independent reference.
  cpu_ok = fe.cpu_only(cpu, 'aarch64') and cpu['reference']['interface_sha256'] == fe.INTERFACE_SHA256
  runtime_ok = fe.runtime_matches(result)
  same_inputs = (cpu_ok and fe.valid_reference(gpu) and cpu['inputs_sha256'] == gpu.get('inputs_sha256')
                 and cpu['reference'] == gpu.get('reference') and gpu.get('machine') == 'aarch64')
  # Compare the actual benchmark tensor and the loaded plan with the replay,
  # even for a 148-frame trial that never requested the long run.
  tensors = row.get('validated_outputs')
  out = tensors.get('outputs') if isinstance(tensors, dict) and set(tensors) == {'outputs'} else None
  intact = (row.get('full_model') is True and row.get('arithmetic_rewrite') is False
            and row.get('reference_status') == 'original_cpu_replay_compared'
            and isinstance(out, dict) and out.get('finite') is True and out.get('dtype') == 'float16'
            and out.get('shape') == [1, 2576] and all(type(n) is int for n in out['shape']))
  # A failed timing check can retain bit parity. A successful worker or
  # trial with failure fields, or a failed build, cannot certify any replay.
  completed = (result.get('state') == 'passed' and row.get('state') == 'fe_replay_passed'
               and 'error' not in result and 'error' not in row and 'failed_phase' not in row)
  # Preserve the short replay evidence when the subsequent long test
  # fails, or the short replay itself exceeded the timing budget.
  timing_ok = fe.accepted(gpu, require_timing=True)
  failed_after_replay = (result.get('state') == row.get('state') == 'failed'
                         and ((row.get('failed_phase') == 'fe_replay' and not timing_ok)
                              or (paced and row.get('failed_phase') == 'fe_paced' and timing_ok)))
  consistent = row.get('failure_diagnosis') is None and (completed or failed_after_replay)
  exact = (same and same_inputs and bounded and plan_seen and intact and repeats and consistent
           and gpu.get('replay_sha256') == fe.paced_binding(cpu['reference'], digests[0], plan)
           and row.get('fe_bindings_verified') is True and row.get('fe_warm_verified') is True
           and row.get('fe_device_inputs_verified') is True and result.get('model_sha256') == MODEL_SHA
           and result.get('production_cache_published') is False and result.get('driving_activation_performed') is False
           and result.get('vehicle_inference_verified') is False and runtime_ok
           and result.get('current_trial') == fe.TRIAL and row.get('name') == fe.TRIAL
           and row.get('sha256') == fe.CANDIDATE and 'cleanup_error' not in row
           and row.get('production_cache_published') is False and row.get('vehicle_approved') is False
           and fe.complete_link(gpu)
           and fe.accepted(gpu, require_gpu=True)
           and row.get('cuda_graph_active') is gpu['cuda_graph_captured'])
  checked = exact and completed and timing_ok
  answer = dict(synthetic_passed=checked, cpu_passed=cpu_ok, trt_version_verified=result.get('trt_version') == '10.3.0',
                fe_runtime_verified=runtime_ok)
  answer.update(same_outputs=same, same_inputs=same_inputs, memory_profile_verified=bounded, heap=memory, gpu_bit_exact=exact)
  phases = _phase_costs(row)
  if phases is not None:
    answer['phase_elapsed_ns'] = phases
  if type(row.get('parser_cache_advised')) is bool:
    answer['parser_cache_advised'] = row['parser_cache_advised']
  peak = result.get('cpu_peak_kib')
  if type(peak) is int and 0 < peak <= 16 << 20:
    answer['cpu_peak_kib'] = peak
  if plan_seen:
    answer['plan_sha256'] = plan
  if cpu_ok:
    answer.update(cpu_jetlink_frames=cpu['jetlink_frames'], cpu_jetlink_resets=cpu['jetlink_resets'])
  if exact:
    answer.update(gpu_io_readbacks=gpu['io_readbacks'], gpu_jetlink_frames=gpu['jetlink_frames'], gpu_jetlink_resets=gpu['jetlink_resets'])
    answer.update(output_sha256=digests[0], reference_sha256=fe.reference_binding(cpu['reference']),
                  replay_sha256=gpu['replay_sha256'])
  if row.get('failed_phase') in ('building', 'loading', 'synthetic_inference', 'fe_replay', 'fe_paced', 'fe_paced_budget'):
    answer['failed_phase'] = row['failed_phase']
  detail = row.get('failure_diagnosis')
  if isinstance(detail, dict) and detail.get('category') in ('onnx_parse_failed', 'conv_gelu_tactic_unavailable',
                                                           'tactic_unavailable', 'memory_allocation_failed', 'unclassified'):
    answer['build_diagnosis'] = detail['category']
  stats = row.get('build_memory')
  if isinstance(stats, dict):
    steps = (('builder', 'builder_before_create_bytes'), ('parse_entry', 'parser_before_parse_bytes'),
             ('parser', 'parser_before_release_bytes'), ('plan', 'plan_before_write_bytes'))
    answer['build_checkpoints_mib'] = {stage: stats[k] >> 20 for stage, k in steps
                                       if type(stats.get(k)) is int and 0 <= stats[k] <= 16 << 30}
  if low is not None:
    answer['build_min_mib'] = low >> 20
  elif isinstance(stats, dict) or builder_samples or startup_samples:
    # A stopped build may only have sampler data and the checkpoint that stopped it.
    partial = [v >> 20 for v in (*builder_samples, *startup_samples)] + list(answer.get('build_checkpoints_mib', {}).values())
    stats = stats if isinstance(stats, dict) else {}
    # Keep the four public milestones unchanged. Preserve a brief low
    # during serialization even when the builder never returns a plan.
    for key in ('plan_before_hash_bytes', 'plan_after_write_bytes'):
      if type(stats.get(key)) is int and 0 <= stats[key] <= 16 << 30:
        partial.append(stats[key] >> 20)
    observed = stats.get('host_memavailable_min_bytes')
    if (type(stats.get('samples')) is int and stats['samples'] > 0 and type(observed) is int and 0 <= observed <= 16 << 30):
      partial.append(observed >> 20)
    if partial:
      answer['sampled_build_min_mib'] = min(partial)
  checkpoints = row.get('load_checkpoints')
  if isinstance(checkpoints, dict):
    answer['load_checkpoints_mib'] = {k: v >> 20 for k, v in checkpoints.items()
                                      if k in ('plan', 'deserialized', 'context') and type(v) is int and 0 <= v <= 16 << 30}
  if load_low is not None:
    answer['load_min_mib'] = load_low >> 20
  elif isinstance(row.get('load_memory'), dict):
    # A checkpoint may have stopped the constructor before it returned an engine.
    partial = list(answer.get('load_checkpoints_mib', {}).values())
    observed = row['load_memory'].get('host_memavailable_min_bytes')
    if type(observed) is int and 0 <= observed <= 16 << 30:
      partial.append(observed >> 20)
    if partial:
      answer['sampled_load_min_mib'] = min(partial)
  if active_mib:
    answer['inference_checkpoints_mib'] = active_mib
    answer['inference_min_mib' if complete else 'sampled_inference_min_mib'] = min(active_mib.values())
  if type(loaded) is int and 0 <= loaded <= 16 << 30:
    answer['postload_ram_mib'] = loaded >> 20
  if type(remaining) is int and 0 <= remaining <= 16 << 30:
    answer['final_ram_mib'] = remaining >> 20
  for target, report in (('cpu', cpu), ('gpu', gpu)):
    if not isinstance(report, dict):
      continue
    for key in ('static', 'recurrent', 'raw_vs_replay', 'repeat_vs_replay', 'candidate_call_ms',
                'jetlink_ms', 'backend_call_ms', 'output_check_ms', 'input_hash_ms', 'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'):
      values = report.get(key)
      if isinstance(values, dict):
        answer[target+'_'+key] = {k: v for k, v in values.items() if type(v) in (int, float) and k in (
          'frames', 'elements', 'different_values', 'first_difference', 'max_abs_error', 'first_index', 'signed_zeros', 'hidden_differences',
          'samples', 'maximum', 'p95', 'at_least_50_ms')}
  continuous = paced == 'continuous'
  rows = result.get('cpu_history_rows')
  if continuous and type(rows) is int and 0 <= rows <= fe.PACED_FRAMES and (
      'cpu_low_bytes' in result or result.get('continuous_budget_lost') is True):
    answer['cpu_history_rows'] = rows
    if fe.valid_history_cost(result.get('cpu_history_cost'), rows):
      answer['cpu_history_cost'] = result['cpu_history_cost']
  if 'cpu_low_bytes' in result and 'cleanup_error' not in row:
    available = result['cpu_low_bytes']
    if type(available) is int and 0 <= available < 2 << 30:
      answer['cpu_low_bytes'] = available
    return dict(answer, synthetic_passed=False, reason='RAM_FLOOR')
  if (('cpu_history_rows' in result or 'cpu_history_cost' in result or 'continuous_budget_lost' in result)
      and (not continuous or result.get('continuous_budget_lost') is not True)):
    return dict(answer, synthetic_passed=False, reason='GPU_9001')
  if (type(paced) is not bool and not continuous) or (not continuous and (
      'continuous_cpu' in result or 'continuous_budget_lost' in result or row.get('paced_mode') == 'continuous'
      or (isinstance(row.get('paced'), dict) and any(k.startswith('continuous_') for k in row['paced'])))):
    return dict(answer, synthetic_passed=False, reason='GPU_9001')
  if paced:
    record = row.get('paced')
    budget = row.get('paced_remaining_ns') if row else result.get('runtime_remaining_ns')
    if type(budget) is int and 0 <= budget <= WATCHDOG_S * 10**9:
      answer['paced_remaining_ns'] = budget
    if ('cleanup_error' not in row and ((continuous and result.get('continuous_budget_lost') is True)
                                       or 'runtime_remaining_ns' in result
                                       or row.get('failed_phase') == 'fe_paced_budget'
                                       or (checked and answer.get('paced_remaining_ns', 0) < fe.PACED_FRAMES * fe.PERIOD_NS))):
      return dict(answer, synthetic_passed=False, reason='GPU_9001_BUDGET')
    if continuous:
      receipt = result.get('continuous_cpu')
      paced_ok = (checked and row.get('paced_mode') == 'continuous' and cpu['reference'].get('version') == fe_ort.VERSION
                  and _continuous_ok(record, receipt, row, answer['reference_sha256'], phases))
      if paced_ok:
        answer.update(continuous_reference_sha256=receipt['reference_sha256'], continuous_output_sha256=receipt['output_sha256'])
    else:
      paced_ok = fe.paced_passed(record, require_jetlink=True)
      if checked:
        paced_ok = paced_ok and record['replay_sha256'] == answer['replay_sha256']
    if isinstance(record, dict):
      panel = record.get('panel')
      if isinstance(panel, dict):
        counts = ('writes', 'vehicle', 'over50', 'over100')
        if 'over150' in panel:
          counts += ('over150',)
        elapsed, hz = panel.get('observed_ms'), panel.get('write_hz')
        # The first and last in-window status samples can each miss up to two seconds.
        if (all(type(panel.get(k)) is int for k in counts)
            and 0 <= panel['vehicle'] <= panel['writes'] < 1 << 63
            and 0 <= panel.get('over150', 0) <= panel['over100'] <= panel['over50'] <= panel['writes']
            and type(elapsed) in (int, float) and 446_000 <= elapsed < 450_050
            and type(hz) in (int, float) and hz == round(panel['writes'] * 1e9 / round(elapsed * 1e6), 3) > 0):
          answer['panel'] = {k: panel[k] for k in (*counts, 'observed_ms', 'write_hz')}
      for key in ('physical_hud_verified', 'vehicle_fallback_verified'):
        if record.get(key) is False:
          answer[key] = False
      metrics = record.get('outputs')
      timing_keys = ('jetlink_frames', 'jetlink_resets', 'io_readbacks', 'late', 'max_slot_ns', 'max_work_ns', 'max_gap_ns',
                     *fe.TIMING_FAILURE_KEYS)
      answer['paced'] = {k: record[k] for k in timing_keys if type(record.get(k)) is int}
      if paced_ok:
        answer['paced']['replay_sha256'] = answer['replay_sha256'] if continuous else record['replay_sha256']
        if continuous:
          answer['paced'].update({k: record[k] for k in ('continuous_reference_sha256', 'continuous_output_sha256', 'continuous_sha256')})
      if isinstance(metrics, dict):
        answer['paced'].update({k: metrics[k] for k in ('frames', 'elements', 'different_values', 'first_difference',
                                 'first_index', 'signed_zeros', 'hidden_differences') if type(metrics.get(k)) is int})
        if metrics.get('first_difference', -1) is None:
          answer['paced']['first_difference'] = None
        error = metrics.get('max_abs_error')
        if type(error) in (int, float) and 0 <= error <= 2 * 65504:
          answer['paced']['max_abs_error'] = error
    if not paced_ok and (checked or isinstance(record, dict)):
      return dict(answer, synthetic_passed=False, reason='GPU_9001')
  if not checked:
    low_observed = any(answer.get(key, 2048) < 2048 for key in ('build_min_mib', 'sampled_build_min_mib', 'load_min_mib',
                                                               'sampled_load_min_mib', 'postload_ram_mib', 'final_ram_mib',
                                                               'inference_min_mib', 'sampled_inference_min_mib'))
    if (model_short or (isinstance(reads, list) and len(reads) != len(builder_samples))
        or (isinstance(startup, dict) and len(startup) != len(startup_samples))):
      low_observed = True
    cpu_dip = any(not fe_heap_reserved(memory[k]) for k in ('export', 'reference', 'cpu') if k in memory)
    answer['reason'] = ('ENGINE_CLEANUP' if 'cleanup_error' in row else 'RAM_FLOOR' if cpu_dip else
                        'TRT_OR_MODEL_PREPARE' if cpu is None
                        else 'CPU_PARITY' if not answer['cpu_passed'] else
                        'RAM_FLOOR' if low_observed or not cpu_reserved or (gpu is not None and not reserved)
                        or (isinstance(inference, dict) and len(inference) != len(active_mib)) else
                        'FE_RUNTIME' if not runtime_ok and ('trt_version' in result or gpu is not None) else
                        'GPU_TIMING' if exact and not timing_ok else 'GPU_REPLAY' if gpu is not None else 'TRT_BUILD_OR_LOAD')
  return answer


class _GpuHistory:
  """Read overlapping 48-row snapshots off the guard path. Never sample a sensor here."""

  def __init__(self):
    self.rows = {}
    self.failures = 0
    self.completed = False
    self.stop = threading.Event()
    self.thread = threading.Thread(target=self.run, daemon=True)

  def run(self):
    # Carrot server/telemetry.py keeps reads off the caller and expires stale data.
    # The local history spans ~235 s. Read every 90 s and once when the worker exits.
    while not self.stop.wait(90):
      self.collect()
    if self.completed:
      self.collect()

  def collect(self):
    try:
      from openpilot.tools.jetson.manage import read_performance_history
      history = read_performance_history()['history']
      rows = history['samples']
      if (not all(history.get(k) is True for k in ('available', 'fresh', 'read_only'))
          or not isinstance(rows, list) or not 1 <= len(rows) <= 48):
        raise ValueError
      now, previous = time.monotonic(), -1
      window = {}
      for row in rows:
        stamp = row['jetson_mono_s']
        if type(stamp) not in (float, int) or not (0 <= stamp <= now and previous < stamp):
          raise ValueError
        previous = stamp
        clock, load, mode = row.get('gpu_clock_mhz'), row.get('gpu_load_pct'), row.get('power_mode')
        if not (type(clock) in (float, int) and 0 < clock <= 10000 and type(load) in (float, int) and 0 <= load <= 100):
          clock = load = None
        window[stamp] = (clock, load, mode.strip() if isinstance(mode, str) and len(mode) <= 72 and mode.strip() else None)
      # At most eleven windows in the 960 s trial, even with a broken clock.
      if len(self.rows) + len(window) > 11 * 48:
        raise ValueError
      for stamp, point in window.items():
        self.rows[stamp] = point if self.rows.get(stamp, point) == point else (None, None, None)
    except Exception:
      self.failures += 1  # Absent or older local observer. No effect on acceptance.

  def summary(self, row, deadline_ns):
    # Never wait on an observer stuck in I/O or publish an incomplete snapshot.
    if (self.thread.is_alive() or row.get('fe_deadline_ns') != deadline_ns
        or not (_phase_costs(row) or {}).get('paced')):
      return None
    marks = row['fe_stage_ns']
    if marks['closed'] > time.monotonic_ns():
      return None
    start, end = marks['paced'] / 1e9, marks['cleanup'] / 1e9
    samples = modes = changes = 0
    last, previous = start, None
    clocks, loads = [], []
    last_pair, longest = start, 0.
    for stamp, (clock, load, mode) in sorted(self.rows.items()):
      if not start <= stamp <= end:
        continue
      samples += 1
      if mode is not None:
        modes += 1
        # Don't bridge a missing 5 s mode observation (allow half an interval of jitter).
        if previous is not None and stamp - last <= 7.5 and previous != mode:
          changes += 1
      previous, last = mode, stamp
      if clock is not None:
        clocks.append(clock)
        loads.append(load)
        longest = max(longest, stamp - last_pair)
        last_pair = stamp
    return dict(samples=samples, paired=len(clocks), missing=samples-len(clocks),
                mode_samples=modes, mode_changes=changes, read_failures=self.failures,
                longest_unobserved_s=round(max(longest, end-last_pair), 3), clock_min_mhz=min(clocks, default=None),
                clock_max_mhz=max(clocks, default=None), load_max_pct=max(loads, default=None))


def fe_headroom(supervisor, refresh, unchanged, disk, read):
  """A new window under the engine lock, followed by a separate pre-launch read by the caller."""
  interval_ns = round(supervisor.POLL_S * 1e9)
  previous_end = None

  def spaced_read():
    # Each gap starts after the preceding read. A late poll must not
    # compensate for a short interval elsewhere in the same window.
    nonlocal previous_end
    start = time.monotonic_ns()
    require(previous_end is None or start - previous_end >= interval_ns, 'RAM_RESERVE')
    sample = read()
    previous_end = time.monotonic_ns()
    require(previous_end >= start, 'RAM_RESERVE')
    return sample

  entry = supervisor.wait_for_headroom(refresh, unchanged, disk, read=spaced_read, clock=time.monotonic, sleep=time.sleep)
  require(entry['status'] == 'entry_headroom_observed', entry['status'])
  require(entry['samples'] == entry['longest_stable_samples'] == supervisor.WARM_STABLE_SAMPLES == 3, 'RAM_RESERVE')
  return entry


def supervise(root, release, config, cache, lock, supervisor, report=None, *, paced=False, sidecar=False):
  from openpilot.tools.jetson.engine_experiments import fe_host_memory
  # Same fork-before-refresh ordering as the existing level5 watchdog.
  require(len(os.listdir('/proc/self/task')) == 1 and 'tensorrt' not in sys.modules, 'SUPERVISOR_NOT_CLEAN')
  port = reverse()
  sampled = time.monotonic()
  def check_deadline():
    if time.monotonic_ns() >= deadline_ns:
      raise TimeoutError('FE watchdog deadline reached')
  def refresh():
    if lease.thread is None:
      check_deadline()
      return 0 <= time.monotonic() - sampled < 2.
    return reverse(port) == port
  lease = supervisor.GuardLease(refresh)
  observer = _GpuHistory() if paced else None
  def check():
    check_deadline()
    if not still_current(root, release, config, lock):
      return False
    if child.pid is None:
      return refresh()
    if lease.thread is None:
      lease.start()
      if observer is not None:
        try:
          observer.thread.start()  # Only after the fork and verified Offroad lease.
        except RuntimeError:
          observer.failures += 1
    return lease.allowed()
  def disk():
    return shutil.disk_usage(cache).free >= (supervisor.DISK_MIN if child.pid is None else supervisor.DISK_FLOOR)
  entry_samples = []
  total = None
  def read_ram(stage=None):
    nonlocal total
    # One strict /proc/meminfo parser for admission, pre-fork and runtime.
    # A duplicate or an unknown unit cannot be used as evidence of reserve.
    if stage is not None and report is not None:
      # Never show the older preflight value if this read fails.
      report['entry_ram_stage'] = stage
      report.pop('ram_mib', None)
      report.pop('entry_ram_kib', None)
    sample = fe_host_memory()
    # A different MemTotal invalidates the same-device admission window,
    # even if both samples in isolation show enough available memory.
    require(sample and (total is None or total == sample['MemTotal_bytes']), 'RAM_RESERVE')
    total = sample['MemTotal_bytes']
    if stage is not None and report is not None:
      value = sample['MemAvailable_bytes']
      report.update(ram_mib=value >> 20, entry_ram_kib=value >> 10)
    return sample
  def final_reserve():
    # The child watchdog no longer polls while the parent validates the
    # proof and removes the temporary engine. Keep the same 2 GiB floor.
    value = read_ram()['MemAvailable_bytes']
    require(value >= supervisor.RUNTIME_FLOOR, 'RAM_FLOOR')
    return value
  def read_entry():
    # Never retry in run mode. Admission is a fresh window under this
    # lock, not the high-water mark of an earlier parked inspection.
    sample = read_ram(f'sample_{len(entry_samples)+1}')
    require(sample['MemAvailable_bytes'] >= supervisor.START_MIN, 'RAM_RESERVE')
    entry_samples.append(sample['MemAvailable_bytes'])
    return sample
  def monitored_available():
    value = read_ram('pre_fork' if child.pid is None else None)['MemAvailable_bytes']
    if child.pid is None:
      # A slow final read must not allow a fork with an expired Offroad check.
      require(disk() and check(), 'WATCHDOG_LOST')
      require(value >= supervisor.START_MIN, 'RAM_RESERVE')
    return value
  with tempfile.TemporaryDirectory(prefix='nexo-fe-private-', dir=cache) as scratch:
    stage = Path(scratch)
    # Preparation, both replays and teardown share one deadline. Never restart the clock at the build.
    started_ns = time.monotonic_ns()
    deadline_ns = started_ns + WATCHDOG_S * 10**9
    child = multiprocessing.get_context('fork').Process(target=worker, args=(os.getpid(), release, stage, paced, sidecar, deadline_ns))
    try:
      # Keep the final independent supervisor read immediately before fork.
      # No lease thread, CUDA initialization or new watchdog budget here.
      entry = fe_headroom(supervisor, refresh, lambda: still_current(root, release, config, lock), disk, read_entry)
      require(entry['samples'] == len(entry_samples), 'RAM_RESERVE')
      stats = supervisor.supervise(child, check, monitored_available, disk, MODEL_SHA, fe_gelu.TRIAL, timeout=WATCHDOG_S)
      require(check() and stats.get('guard_passed') is True, 'WATCHDOG_LOST')
      if observer is not None:
        observer.completed = True
    finally:
      if observer is not None:
        observer.stop.set()
      require(lease.close() and not lease.failure, 'WATCHDOG_CLOSE')
    require(reverse(port) == port and still_current(root, release, config, lock), 'FINAL_GUARD')
    final_min = final_reserve()
    check_runtime(root, release, json.loads(config))
    record = json.loads((stage/'result.json').read_text())
    result = verdict(record, paced=paced)
    if paced and result['synthetic_passed']:
      long_row = record['trials'][0]
      require(_paced_window(result.get('phase_elapsed_ns'), result.get('paced_remaining_ns'))
              and long_row['fe_deadline_ns'] == deadline_ns and long_row['fe_stage_ns']['closed'] <= time.monotonic_ns()
              and (paced != 'continuous' or record['continuous_cpu']['worker_pid'] == child.pid),
              'CONTINUOUS_WATCHDOG' if paced == 'continuous' else 'PACED_WATCHDOG')
    if observer is not None and 'paced' in result.get('phase_elapsed_ns', {}):
      summary = observer.summary(record['trials'][0], deadline_ns)
      if summary is not None:
        result['paced_history'] = summary
    if sidecar:
      cpu = record.get('cpu_replay')
      result['ort_sidecar_loaded'] = (record.get('ort_sidecar_loaded') is True and fe_gelu.accepted(cpu)
                                      and cpu['reference'].get('version') == fe_ort.VERSION)
      if not result['ort_sidecar_loaded'] and 'cpu_replay' not in record and result.get('reason') not in ('GPU_9001_BUDGET', 'RAM_FLOOR'):
        result['reason'] = 'ORT_OR_CPU_PREPARATION'
      require(not result['synthetic_passed'] or result['ort_sidecar_loaded'], 'ORT_LOAD_UNVERIFIED')
    final_min = min(final_min, final_reserve())
    result.update(memory_samples=entry['samples'],
                  stable_samples=entry['longest_stable_samples'], entry_available_bytes=entry_samples,
                  entry_min_mib=min(entry_samples) >> 20)
    before_cleanup_ns = time.monotonic_ns()
  # The final link/runtime checks and removal of the temporary engine
  # happen after the last child health poll. Never report a late success.
  result['min_ram_mib'] = min(stats['minimum_available_bytes'], final_min, final_reserve()) >> 20
  closed_ns = time.monotonic_ns()
  if not started_ns <= before_cleanup_ns <= closed_ns < deadline_ns:
    raise TimeoutError('FE watchdog expired during final validation or cleanup')
  result['watchdog_elapsed_ns'] = closed_ns - started_ns
  return result


def host_boot(path=Path('/usr/lib/systemd/system-generators/nexo-fe-boot'), socket_path=Path('/run/nexo-fe-ai3.sock')):
  """Read the parked kit's host entry without connecting to the activation socket."""
  import hashlib
  # parked_roots.check_board at 765111b2. Never infer an approved account
  # from the management SSH UID. Test only the UID embedded by the kit.
  try:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_gid or stat.S_IMODE(info.st_mode) != 0o755
        or info.st_nlink != 1 or not 0 < info.st_size <= 131072):
      return 'unverified'
    with open(path, 'rb', opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
      if not os.path.samestat(info, os.fstat(stream.fileno())):
        return 'unverified'
      data = stream.read(131073)
      if os.fstat(stream.fileno()).st_ctime_ns != info.st_ctime_ns or path.lstat().st_ctime_ns != info.st_ctime_ns:
        return 'unverified'
    # The generator embeds Python bytes literals with escaped line breaks.
    match = re.search(rb'\\nSocketUser=([1-9][0-9]{3,4})\\n', data)
    if not match or int(match[1]) >= 65534:
      return 'unverified'
    for pattern in (br'\nhandoff(%s)\n', br'\nSocketUser=%s\n'):
      if data.count(pattern % match[1]) != 1:
        return 'unverified'
      data = data.replace(pattern % match[1], pattern % b'<uid>')
    if hashlib.sha256(data).hexdigest() != 'c341e40fdc98190865d7652a6e7a1c55e3179bf38536af338017d302fb721ee7':
      return 'unverified'
  except FileNotFoundError:
    return 'missing'
  except OSError:
    return 'unverified'
  try:
    sock = socket_path.lstat()
    if stat.S_ISSOCK(sock.st_mode) and sock.st_uid == int(match[1]):
      return 'file_and_socket_observed'
  except OSError:
    pass
  return 'file_only'


def inspect_memory(supervisor, current, cache, port, report):
  """Inspection only. A stable interval cannot schedule an engine build."""
  from openpilot.tools.jetson.engine_experiments import fe_host_memory
  from openpilot.tools.jetson.hud_memory import service_counters
  # Inspection only. Retain the low point even if a later stable run
  # obscures it. Never use cgroup charges for admission or infer a PID.
  window = {}
  def read():
    started = time.monotonic_ns()
    sample = fe_host_memory()
    available = sample.get('MemAvailable_bytes')
    if available is None or available < (2 << 30):
      return sample  # Do not delay a floor violation for diagnostics.
    row = dict(index=window.get('last', {}).get('index', 0) + 1, available_bytes=available)
    window.setdefault('first', row)
    if 'minimum' not in window or available < window['minimum']['available_bytes']:
      window['minimum'] = row
    window['last'] = row
    # Same cumulative 25 ms association limit as the boot sampler.
    ready = time.monotonic_ns()
    if 0 <= ready - started <= 25_000_000:
      try:
        counters = service_counters()
      except (OSError, ValueError):
        return sample
      end = time.monotonic_ns()
      if ready <= end <= started + 25_000_000:
        row.update(counters)
    return sample

  lease = supervisor.GuardLease(lambda: reverse(port) == port)
  try:
    lease.start()
    result = supervisor.wait_for_headroom(lease.allowed, current, lambda: shutil.disk_usage(cache).free >= supervisor.DISK_MIN,
                                          read=read)
    require(lease.allowed() and current(), 'INSPECTION_GUARD')
  finally:
    require(lease.close() and not lease.failure, 'WATCHDOG_CLOSE')
  require(reverse(port) == port and current(), 'INSPECTION_GUARD')
  final = fe_host_memory()
  require(final, 'RAM_RESERVE')
  if (window and window['last']['index'] == result['samples']
      and window['minimum']['available_bytes'] == result.get('minimum_available_bytes')):
    report['wait_ram'] = window
  report.update(memory_samples=result['samples'], stable_samples=result['longest_stable_samples'],
                ram_mib=final['MemAvailable_bytes'] >> 20, free_mib=shutil.disk_usage(cache).free >> 20)
  require(result['status'] == 'entry_headroom_observed', result['status'])
  require(final['MemAvailable_bytes'] >= supervisor.START_MIN, 'RAM_RESERVE')


def _environment(root, report):
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  require(root == ROOT and os.geteuid() != 0 and sys.flags.isolated, 'ISOLATION')
  require(supervisor.START_MIN >= 6656 << 20 and supervisor.RUNTIME_FLOOR >= 2 << 30
          and supervisor.DISK_MIN >= 4 << 30 and supervisor.DISK_FLOOR >= 1536 << 20, 'GUARD_LIMITS')
  require(Path('/etc/nv_tegra_release').read_text().startswith(fe_gelu.L4T_PREFIX), 'L4T')
  release = (root/'current').resolve(strict=True)
  config = display_config(root/'updates/nexo-ncm.json')
  cache = root/'cache'
  require(not cache.is_symlink() and cache.is_dir() and cache.stat().st_dev == root.stat().st_dev, 'CACHE')
  require(os.access(cache, os.W_OK | os.X_OK), 'CACHE_ACCESS')
  require(still_current(root, release, config), 'INSTALL_OR_LINK')
  check_runtime(root, release, json.loads(config))
  report.update(model_verified=True, display_only=True)
  report['phase'] = 'resource_check'
  missing = [name for name in ('numpy', 'onnx', 'onnxruntime', 'tensorrt') if importlib.util.find_spec(name) is None]
  return supervisor, release, config, cache, missing


def ort_files(directory):
  """Inspect two fixed DATA locations without importing or adding anything to sys.path."""
  package = directory/'onnxruntime'
  capi = package/'capi'
  row = {'state': 'unverified'}
  try:
    for parent in (directory, package, capi):
      if not stat.S_ISDIR(parent.lstat().st_mode):
        return row
    header = _prefix(package/'__init__.py', 4096)
    version = re.search(rb"""(?m)^__version__\s*=\s*["']([0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})["']""", header)
    if version:
      row['version'] = version[1].decode('ascii')
    row['state'] = 'no_cp310_arm64'
    elf = _prefix(capi/'onnxruntime_pybind11_state.cpython-310-aarch64-linux-gnu.so', 20)
    # ELF64 little endian shared object for AArch64. Not an import or trust check.
    row['state'] = 'candidate' if elf[:7] == b'\x7fELF\x02\x01\x01' and elf[16:20] == b'\x03\x00\xb7\x00' else 'invalid_elf'
  except FileNotFoundError:
    if row['state'] == 'unverified':
      row['state'] = 'missing'
  except (OSError, ValueError):
    row['state'] = 'unverified'
  return row


def hud_memory(current, base=Path('/sys/fs/cgroup'), proc=Path('/proc')):
  """One bounded rollup per known HUD process. Omit ambiguous or inaccessible observations."""
  from openpilot.tools.jetson.comma_research_audit import pss_snapshot
  result, seen, identities = {}, set(), []
  try:
    pids = hud_members(base)
    for pid in pids:
      require(current(), 'INSTALL_OR_LINK')
      path = proc/pid.decode('ascii')
      birth = start_ticks(path)
      role = hud_role(path)
      identities.append((path, role, birth))
      if role is None:
        continue
      # A second renderer with an unreadable rollup is still ambiguous.
      if role in seen:
        result.pop(role, None)
        continue
      seen.add(role)
      row = pss_snapshot(int(pid), proc)
      if hud_role(path) != role or start_ticks(path) != birth:
        return {}
      if row.get('available') is True:
        fields = ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem', 'Private_Dirty')
        item = {key: row[key+'_bytes'] >> 10 for key in fields
                if type(row.get(key+'_bytes')) is int and row[key+'_bytes'] >= 0}
        if birth is not None and (bounds := start_bounds(birth)):
          item['start_bounds_s'] = bounds
        result[role] = item
    # Even a previously unidentified child may now be a second renderer.
    if any(hud_role(path) != role or start_ticks(path) != birth for path, role, birth in identities):
      return {}
    if hud_members(base) == pids:
      return result
  except OSError:
    pass
  return {}


def verify_ort(cache, current, report):
  from openpilot.tools.jetson import nexo_n16_partition_cpu_parity as parity
  directory = parity.ORT_VALIDATION_CACHE
  require(directory == cache/'nexo-ort-validation-deps', 'ORT_LOCATIONS')
  def guard():
    require(current(), 'INSTALL_OR_LINK')
  state, matched = fe_ort.verify(directory, guard)
  report['ort_validation'] = dict(state=state, matched=matched)
  guard()
  return state == 'match' and matched == len(fe_ort.FILES)


def parked_resources(supervisor, current, cache, report):
  """Short diagnostic only. No build admission or substitute for wait_for_headroom."""
  from openpilot.tools.jetson import comma_research_audit, nexo_n16_partition_cpu_parity as parity
  report['phase'] = 'parked_resources'
  require(current(), 'INSTALL_OR_LINK')
  candidates = (parity.ORT_CACHE, parity.ORT_VALIDATION_CACHE)
  require(candidates == (cache/'nexo-n16-cpu-ort', cache/'nexo-ort-validation-deps'), 'ORT_LOCATIONS')
  report['ort_files'] = {p.name: ort_files(p) for p in candidates}
  report['services_kib'] = service_memory()
  roles = hud_memory(current)
  report['hud_start_s'] = {role: data.pop('start_bounds_s') for role, data in roles.items() if 'start_bounds_s' in data}
  report['hud_kib'] = roles
  pss = comma_research_audit.pss_snapshot(os.getpid()).get('Pss_bytes')
  if type(pss) is int and pss > 0:
    report['probe_pss_kib'] = pss >> 10
  samples = []
  series = []
  fields = ('MemTotal', 'MemAvailable', 'AnonPages', 'Shmem', 'SUnreclaim', 'Mlocked', 'Unevictable', 'Dirty', 'Writeback', 'CmaFree')
  for index in range(5):
    if index:
      require(not select.select([0], [], [], .5)[0], 'INSTALL_OR_LINK')
    require(current(), 'INSTALL_OR_LINK')
    row = supervisor.memory_attribution()
    available, total = row.get('MemAvailable_bytes'), row.get('MemTotal_bytes')
    require(type(available) is int and type(total) is int and 0 < available <= total, 'INVALID_RAM')
    samples.append(available >> 10)
    require(available >= supervisor.RUNTIME_FLOOR, 'RAM_FLOOR')
    series.append({key: row[key+'_bytes'] >> 10 for key in fields
                   if type(row.get(key+'_bytes')) is int and 0 <= row[key+'_bytes'] <= total})
  report.update(available_kib=samples, memory_series_kib=series, free_mib=shutil.disk_usage(cache).free >> 20,
                memory_kib={k: v >> 10 for k, v in row.items() if type(v) is int and v >= 0})
  require(current(), 'INSTALL_OR_LINK')
  try:
    from openpilot.tools.jetson.manage import read_performance_history
    history = read_performance_history()['history']
    if all(history.get(k) is True for k in ('available', 'read_only', 'fresh')):
      rows, now = history.get('samples'), time.monotonic()
      report['boot_crossing'] = boot_crossing(rows, now)
      if history.get('boot_pair') is not None:
        report['boot_pair_crossing'] = boot_crossing(rows, now, pair=history['boot_pair'])
  except (ImportError, AttributeError, KeyError, OSError, TypeError, ValueError):
    pass  # Older installed HUD helpers may not export the short history.
  require(current(), 'INSTALL_OR_LINK')
  # Collect RAM before the read-only hash pass to avoid counting its file cache as baseline.
  if report['reverse_code'] == 'SSH_VERIFIED':
    verify_ort(cache, current, report)
  report['phase'] = 'resource_snapshot'


def parked_observation(report, *, resources=False):
  # No Offroad lease, engine lock, memory trimming, model execution or install.
  supervisor, release, config, cache, missing = _environment(ROOT, report)
  def current():
    return still_current(ROOT, release, config)
  require(supervisor.WARM_STABLE_SAMPLES >= 3 and 0 < supervisor.MAX_WAIT_S <= 120, 'GUARD_LIMITS')
  report.update(host_boot=host_boot(), missing=missing, required_mib=supervisor.START_MIN >> 20,
                required_free_mib=supervisor.DISK_MIN >> 20, phase='reverse_ssh')
  require(current(), 'INSTALL_OR_LINK')
  try:
    evidence = _reverse_probe(state_only=True)
  except Blocked as exc:
    # This is not a build preflight. Keep the failure visible alongside RAM.
    report['reverse_code'] = str(exc)
  else:
    state = evidence.get('comma_state')
    require(evidence.get('offroad_allowed') is False and isinstance(state, dict)
            and (state.get('IsOffroad'), state.get('IsOnroad')) == ('0', '1')
            and state.get('JetlinkEnabled') is False, 'REVERSE_STATE_CHANGED')
    report['reverse_code'] = 'SSH_VERIFIED'
  if resources:
    return parked_resources(supervisor, current, cache, report)
  report['phase'] = 'parked_memory'
  require(current(), 'INSTALL_OR_LINK')
  # Select wakes on the first EOF. The Comma side separately watches live P,
  # parking brake and inactivity for the lifetime of the SSH pipe.
  result = supervisor.wait_for_headroom(lambda: not select.select([0], [], [], 0)[0], current,
                                         lambda: shutil.disk_usage(cache).free >= supervisor.DISK_MIN,
                                         sleep=lambda seconds: select.select([0], [], [], seconds))
  require(current(), 'INSTALL_OR_LINK')
  report.update(memory_samples=result['samples'], stable_samples=result['longest_stable_samples'],
                ram_mib=supervisor.available() >> 20, free_mib=shutil.disk_usage(cache).free >> 20)
  for name in ('minimum', 'maximum'):
    value = result[name + '_available_bytes']
    if type(value) is int:
      report[name + '_mib'] = value >> 20
  require(result['status'] == 'entry_headroom_observed', result['status'])
  require(report['ram_mib'] >= report['required_mib'], 'RAM_RESERVE')
  require(report['free_mib'] >= report['required_free_mib'], 'DATA_SPACE')
  require(report['reverse_code'] == 'SSH_VERIFIED', 'REVERSE_SSH_FAILED')
  if missing == ['onnxruntime']:
    require(verify_ort(cache, current, report), 'ORT_VALIDATION_FILES')
    report['ram_mib'] = supervisor.available() >> 20
    require(report['ram_mib'] >= report['required_mib'], 'RAM_RESERVE')
  else:
    require(not missing, 'MISSING_PACKAGES')
  require(current(), 'INSTALL_OR_LINK')
  report['phase'] = 'parked_observed'


def parked_main(*, resources=False):
  report = dict(phase='parked_preflight', synthetic_passed=False, driving_approved=False, production_cache_published=False,
                reverse_offroad=False, build_started=False)
  try:
    parked_observation(report, resources=resources)
  except Exception as exc:
    report['reason'] = str(exc) if isinstance(exc, Blocked) else type(exc).__name__
  print(json.dumps(report, allow_nan=False), flush=True)


def study(root, run, report, *, wait_memory=False, paced=False):
  require((type(paced) is bool or paced == 'continuous') and (not paced or run is True), 'BENCH_ONLY')
  require(not (run and wait_memory), 'INSPECTION_ONLY')
  supervisor, release, config, cache, missing = _environment(root, report)
  sidecar = missing == ['onnxruntime']
  if (run or wait_memory) and not sidecar:
    report['entry_heap'] = fe_gelu.release_unused()
  report.update(missing=missing, ram_mib=supervisor.available() >> 20, required_mib=supervisor.START_MIN >> 20,
                free_mib=shutil.disk_usage(cache).free >> 20, required_free_mib=supervisor.DISK_MIN >> 20)
  report['phase'] = 'reverse_ssh'
  port = reverse()
  report.update(phase='resource_check', reverse_offroad=True)
  if not run:
    report['host_boot'] = host_boot()
  if sidecar:
    require(verify_ort(cache, lambda: still_current(root, release, config), report), 'ORT_VALIDATION_FILES')
    # Return the verifier's unused heap before refreshing the Offroad guard.
    if run or wait_memory:
      report['entry_heap'] = fe_gelu.release_unused()
    require(reverse(port) == port, 'OFFROAD_DENIED')
    report.update(missing=[], default_ort_missing=True, ram_mib=supervisor.available() >> 20,
                  free_mib=shutil.disk_usage(cache).free >> 20)
  else:
    require(not missing, 'MISSING_PACKAGES')
  if wait_memory:
    inspect_memory(supervisor, lambda: still_current(root, release, config), cache, port, report)
  require(report['ram_mib'] >= report['required_mib'], 'RAM_RESERVE')
  require(report['free_mib'] >= report['required_free_mib'], 'DATA_SPACE')
  path = cache/'nexo-engine-preparation.lock'
  require(still_current(root, release, config), 'INSTALL_OR_LINK')
  if not run and not os.path.lexists(path):
    report.update(phase='preflight_only', lock_present=False)
    return
  def opener(name, flags):
    return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if run else 0), 0o600)
  with open(path, 'rb', opener=opener) as lock:
    info = os.fstat(lock.fileno())
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'LOCK_INVALID')
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise Blocked('ENGINE_BUSY') from exc
    require(still_current(root, release, config, lock), 'INSTALL_OR_LINK')
    if not run:
      report.update(phase='preflight_only', lock_present=True)
      return
    report['phase'] = 'synthetic'
    result = supervise(root, release, config, cache, lock, supervisor, report, paced=paced, sidecar=sidecar)
    require(still_current(root, release, config, lock), 'FINAL_GUARD')
    report.update(result, phase='complete')


def main(run, wait_memory=False, paced=False):
  report = dict(phase='preflight', synthetic_passed=False, driving_approved=False, production_cache_published=False)
  try:
    study(ROOT, run, report, wait_memory=wait_memory, paced=paced)
  except Exception as exc:
    report.update(synthetic_passed=False, reason=str(exc) if isinstance(exc, Blocked) else type(exc).__name__)
  print(json.dumps(report, allow_nan=False), flush=True)
