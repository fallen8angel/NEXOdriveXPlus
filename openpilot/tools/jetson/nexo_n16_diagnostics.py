"""Bounded read-only diagnostics and fail-closed N16 observer readiness.

No camera/HUD/control data is emitted. RAM and GPU memory are shared on Orin;
MemAvailable and per-process RSS are *observations*, not peak CUDA allocations.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path('/opt/carrot-jetlink')
RESULT = ROOT / 'cache/nexo-n16-trial-result.json'
TIMELINE = ROOT / 'cache/nexo-n16-trial-memory.json'
MAX_SAMPLES = 256
MEMORY_FIELDS = frozenset(('MemAvailable', 'MemFree', 'MemTotal', 'SwapFree', 'SwapTotal',
                           'CmaFree', 'CmaTotal'))


def meminfo_bytes(path: Path = Path('/proc/meminfo'), fields=MEMORY_FIELDS) -> dict[str, int]:
  # Both the passive boot sampler and reserve checks need unambiguous
  # KiB fields. A bad optional field must not hide later measurements.
  result, seen = {}, set()
  try:
    lines = path.read_text().split('\n')
  except (OSError, ValueError):
    return {}
  for line in lines:
    key, _, value = line.partition(':')
    if key not in fields:
      continue
    field = key + '_bytes'
    if field in seen:
      result.pop(field, None)
      continue
    seen.add(field)
    words = [word for word in value.replace('\t', ' ').split(' ') if word]
    if len(words) == 2 and words[1] == 'kB' and len(words[0]) <= 20 and words[0].isascii() and words[0].isdigit():
      result[field] = int(words[0]) * 1024
  return result


def guard_load_sample(data_dir: Path, pressure: Path = Path('/proc/pressure'), devices: Path = Path('/sys/dev/block'),
                      meminfo: Path = Path('/proc/meminfo')) -> dict:
  """PSI totals count microseconds with at least one stalled task on this host."""
  from openpilot.tools.jetson.manage import _gpu_evidence
  totals = {}
  for resource in ('cpu', 'io', 'memory'):
    try:
      for line in (pressure / resource).read_text().splitlines():
        if line.startswith('some '):
          total = dict(field.split('=', 1) for field in line.split()[1:])['total']
          totals[resource] = int(total)
          break
    except (OSError, ValueError, KeyError):
      pass
  loads = [g['load_pct'] for g in _gpu_evidence()['gpu'] if g['load_pct'] is not None]
  disk = {}
  try:
    dev = data_dir.stat().st_dev
    # Linux block statistics count sectors in 512-byte units even on 4K media.
    counters = (devices / f'{os.major(dev)}:{os.minor(dev)}' / 'stat').read_text().split()
    disk = {'read_bytes': int(counters[2]) * 512, 'written_bytes': int(counters[6]) * 512, 'busy_ms': int(counters[9])}
  except (OSError, ValueError, IndexError):
    pass
  pending = meminfo_bytes(meminfo, ('Dirty', 'Writeback'))
  return {'pressure_us': totals, 'gpu_pct': max(loads, default=None), 'data_disk': disk, 'system_writeback': pending}


def guard_load_window(before, after):
  return {'system_stall_ms': {key: round((value - before['pressure_us'][key]) / 1000, 3)
                              for key, value in after['pressure_us'].items()
                              if key in before['pressure_us'] and value >= before['pressure_us'][key]},
          'data_disk_delta': {key: value - before['data_disk'][key] for key, value in after['data_disk'].items()
                              if key in before['data_disk'] and value >= before['data_disk'][key]},
          'system_writeback_before': before['system_writeback'], 'system_writeback_after': after['system_writeback'],
          'gpu_pct_before': before['gpu_pct'], 'gpu_pct_after': after['gpu_pct']}


def _proc_tree(root_pid: int, proc: Path = Path('/proc'), maximum: int = 12) -> list[int]:
  """Bounded same-user worker tree; missing or vanished PIDs are harmless."""
  if type(root_pid) is not int or root_pid <= 0:
    return []
  seen = set()
  queue = [root_pid]
  while queue and len(seen) < maximum:
    pid = queue.pop(0)
    if pid in seen:
      continue
    seen.add(pid)
    try:
      raw = (proc / str(pid) / 'task' / str(pid) / 'children').read_text()
      for child in raw.split()[:maximum]:
        if child.isdigit() and int(child) > 0 and int(child) not in seen:
          queue.append(int(child))
    except (OSError, ValueError):
      continue
  return sorted(seen)


def _proc_identity(pid: int, proc: Path) -> tuple[int, int, int] | None:
  """Read PPID, process group and session; comm may contain spaces and ')'."""
  try:
    raw = (proc / str(pid) / 'stat').read_text()
    fields = raw[raw.rindex(')') + 1:].split()
    return int(fields[1]), int(fields[2]), int(fields[3])
  except (OSError, ValueError, IndexError):
    return None


def _isolated_group_members(root_pid: int, proc: Path, maximum=64):
  """Only the worker's own setsid() group, never the SSH or controller group.

  Linux task/children snapshots can omit a child during concurrent exits.
  Include same-session/group processes even when that snapshot misses them.
  """
  if type(root_pid) is not int or root_pid <= 0:
    return [], False
  root = _proc_identity(root_pid, proc)
  if root is None or root[1:] != (root_pid, root_pid):
    return [], False
  members = []
  scanned = 0
  try:
    for entry in proc.iterdir():
      if not entry.name.isdecimal():
        continue
      scanned += 1
      if scanned > 4096:
        return members, False
      pid = int(entry.name)
      identity = _proc_identity(pid, proc)
      if identity is not None and identity[1:] == (root_pid, root_pid):
        members.append(pid)
        if len(members) > maximum:
          return members[:maximum], False
  except OSError:
    return members, False
  return sorted(members), True


def proc_memory_bytes(root_pid: int, proc: Path = Path('/proc'), *, isolated_group=False,
                      expected_builder_pid=None) -> dict:
  rss, high, swap, active = 0, 0, 0, 0
  pids = _proc_tree(root_pid, proc)
  group_complete = False
  if isolated_group:
    members, group_complete = _isolated_group_members(root_pid, proc)
    pids = sorted(set(pids) | set(members))
  measured = {}
  for pid in pids:
    try:
      data = (proc / str(pid) / 'status').read_text()
    except OSError:
      continue
    fields = {}
    for line in data.splitlines():
      key, _, value = line.partition(':')
      if key in ('VmRSS', 'VmHWM', 'VmSwap') or (pid == expected_builder_pid and key in ('RssAnon', 'RssFile', 'RssShmem')):
        try:
          fields[key] = int(value.split()[0]) * 1024
        except (IndexError, ValueError):
          pass
    active += 1
    rss += fields.get('VmRSS', 0)
    high += fields.get('VmHWM', 0)
    swap += fields.get('VmSwap', 0)
    if 'VmRSS' in fields:
      measured[pid] = fields
  out = {'worker_processes_observed': active, 'worker_rss_bytes': rss,
         'worker_rss_highwater_sum_bytes': high, 'worker_swap_bytes': swap}
  if isolated_group:
    # A reported PID is not evidence unless it belongs to this trial's own
    # group and has a readable RSS sample. Missing measurements stay unknown.
    builder = measured.get(expected_builder_pid) if type(expected_builder_pid) is int else None
    identity = _proc_identity(expected_builder_pid, proc) if builder is not None else None
    if identity is None or identity[1:] != (root_pid, root_pid):
      builder = None
    if builder is not None:
      for field in ('RssAnon', 'RssFile', 'RssShmem'):
        if field in builder:
          out['builder_' + field + '_bytes'] = builder[field]
    out.update(worker_group_scan_complete=group_complete,
               worker_rss_processes_sampled=len(measured),
               builder_rss_bytes=builder.get('VmRSS') if builder is not None else None,
               builder_rss_highwater_bytes=builder.get('VmHWM') if builder is not None else None,
               builder_swap_bytes=builder.get('VmSwap') if builder is not None else None,
               builder_rss_observed=builder is not None)
  return out


def system_sample(pid: int | None = None, *, now: float | None = None,
                  isolated_group=False, expected_builder_pid=None) -> dict:
  value = {'elapsed_wall_unix': round(time.time() if now is None else now, 3)}  # noqa: TID251 - Unix timestamp, never an interval
  value.update(meminfo_bytes())
  if pid is not None:
    value.update(proc_memory_bytes(pid, isolated_group=isolated_group,
                                   expected_builder_pid=expected_builder_pid))
  return value


class Timeline:
  def __init__(self, limit: int = MAX_SAMPLES):
    if type(limit) is not int or not 1 <= limit <= MAX_SAMPLES:
      raise ValueError('Invalid N16 memory timeline limit')
    self.limit = limit
    self.samples = []
    self.total_samples = 0
    self.minimum_available_bytes = None
    self.maximum_worker_rss_bytes = 0
    self.maximum_builder_rss_bytes = None
    self.builder_samples = 0
    self.group_scan_incomplete_samples = 0
    self.phase_memory = {}

  def record(self, sample: dict, phase: str) -> None:
    entry = dict(sample)
    entry['phase'] = phase if isinstance(phase, str) and phase[:80] == phase else 'unknown'
    available = entry.get('MemAvailable_bytes')
    rss = entry.get('worker_rss_bytes')
    if type(available) is int:
      self.minimum_available_bytes = (available if self.minimum_available_bytes is None
                                     else min(self.minimum_available_bytes, available))
    if type(rss) is int:
      self.maximum_worker_rss_bytes = max(self.maximum_worker_rss_bytes, rss)
    if 'worker_group_scan_complete' in entry:
      if entry['worker_group_scan_complete'] is not True:
        self.group_scan_incomplete_samples += 1
      phase_key = entry['phase']
      if phase_key not in self.phase_memory and len(self.phase_memory) >= 32:
        phase_key = 'other'
      stage = self.phase_memory.setdefault(phase_key, {'samples': 0, 'builder_rss_samples': 0,
        'minimum_memavailable_bytes': None, 'maximum_builder_rss_bytes': None,
        'maximum_group_rss_bytes': None, 'minimum_cmafree_bytes': None})
      stage['samples'] += 1
      for field, key, choose in (('MemAvailable_bytes', 'minimum_memavailable_bytes', min),
                                 ('CmaFree_bytes', 'minimum_cmafree_bytes', min),
                                 ('worker_rss_bytes', 'maximum_group_rss_bytes', max),
                                 ('builder_rss_bytes', 'maximum_builder_rss_bytes', max)):
        amount = entry.get(field)
        if type(amount) is int and amount >= 0:
          previous = stage[key]
          stage[key] = amount if previous is None else choose(previous, amount)
      builder_rss = entry.get('builder_rss_bytes')
      if entry.get('builder_rss_observed') is True and type(builder_rss) is int:
        self.builder_samples += 1
        stage['builder_rss_samples'] += 1
        previous = self.maximum_builder_rss_bytes
        self.maximum_builder_rss_bytes = builder_rss if previous is None else max(previous, builder_rss)
    self.samples.append(entry)
    if len(self.samples) > self.limit:
      self.samples.pop(0)
    self.total_samples += 1

  def export(self) -> dict:
    return {'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
            'samples': list(self.samples), 'samples_taken': self.total_samples,
            'minimum_memavailable_bytes': self.minimum_available_bytes,
            'maximum_worker_rss_bytes': self.maximum_worker_rss_bytes,
            'whole_builder_rss_samples': self.builder_samples,
            'maximum_whole_builder_rss_bytes_sampled': self.maximum_builder_rss_bytes,
            'group_scan_incomplete_samples': self.group_scan_incomplete_samples,
            'whole_phase_memory': dict(self.phase_memory),
            'cuda_memory_peak_verified': False, 'gpu_memory_shared_with_cpu': True}


def classify_trial(result: dict | None) -> dict:
  """No GPU/HUD approval from a partial or missing trial report."""
  value = result if isinstance(result, dict) else {}
  state = value.get('state')
  reason = str(value.get('error') or '')[:320].lower()
  if state == 'passed' and value.get('gpu_inference_verified') is True:
    code = 'synthetic_only'
  elif (state == 'cpu_prepatch_complete' and value.get('phase') == state
        and value.get('prepatch_only') is True and value.get('engine_build_attempted') is False
        and value.get('gpu_inference_verified') is False
        and value.get('prepatch_receipt', {}).get('onnx_file_checked') is True):
    code = 'cpu_prepatch_only_checked_no_build'
  elif (state == 'parser_memory_probe_complete' and value.get('phase') == state
        and value.get('parser_memory_probe') is True and value.get('engine_build_attempted') is False
        and value.get('gpu_inference_verified') is False):
    code = 'parser_heap_trim_measured_no_build'
  elif value.get('phase') == 'offline_cpu_bias_ablation_complete' and state == 'cpu_bias_ablation_complete':
    code = 'cpu_bias_ablation_only'
  elif value.get('phase') == 'offline_cpu_precision_accumulation_complete' and state == 'cpu_precision_accumulation_complete':
    code = 'cpu_precision_accumulation_only'
  elif value.get('phase') == 'offline_cpu_precision_rounding_complete' and state == 'cpu_precision_rounding_complete':
    code = 'cpu_precision_rounding_only'
  elif value.get('phase') == 'offline_cpu_fp32_reference_complete' and state == 'cpu_fp32_reference_complete':
    code = 'cpu_fp32_reference_only'
  elif value.get('phase') == 'offline_cpu_precision_origin_complete' and state == 'cpu_precision_origin_complete':
    code = 'cpu_precision_origin_only'
  elif value.get('phase') == 'offline_gpu_three_way_reference_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_three_way_reference_only'
  elif value.get('phase') == 'offline_gpu_final_output_impact_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_final_output_impact_only'
  elif value.get('phase') == 'offline_gpu_integrated_precision_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_integrated_first_frame_only'
  elif value.get('phase') == 'offline_gpu_precision_pair_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_first_frame_precision_comparison'
  elif value.get('phase') == 'offline_gpu_precision_off_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_first_frame_fp16_off_only'
  elif value.get('phase') == 'offline_gpu_isolated_residual_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_isolated_residual_only'
  elif value.get('phase') == 'offline_gpu_isolated_matmul_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_isolated_matmul_only'
  elif value.get('phase') == 'offline_gpu_isolated_norm_complete' and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_isolated_norm_only'
  elif value.get('trace_targets') in (['conv-isolated'], ('conv-isolated',), ['conv-mixed'], ('conv-mixed',)) and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_isolated_conv_only'
  elif value.get('trace_targets') and state == 'gpu_left_trace_complete':
    code = 'offline_gpu_left_trace_only'
  elif value.get('partition_gpu_parity') is True and state in ('gpu_parity_passed', 'gpu_parity_failed', 'timed_out'):
    code = {'gpu_parity_passed': 'offline_gpu_parity_passed', 'gpu_parity_failed': 'offline_gpu_numerical_mismatch',
            'timed_out': 'offline_gpu_trial_time_limit'}[state]
  elif value.get('partition_stateful_cpu_only') is True and (
      state == 'timed_out' or (state == 'failed' and reason.startswith('timeouterror: n16 trial time limit reached'))):
    code = 'stateful_cpu_time_limit'
  elif state == 'cpu_parity_failed':
    code = 'cpu_numerical_parity_failed'
  elif state == 'boundary_diagnosis_complete':
    code = 'cpu_boundary_diagnosis_only'
  elif 'memory reserve' in reason:
    code = 'host_memory_guard'
  elif any(term in reason for term in ('out of memory', 'cudaerrormemoryallocation')):
    code = 'cuda_allocation_failed'
  elif state == 'failed' and value.get('trace_targets') in (['precision-fp32-reference'], ('precision-fp32-reference',)):
    code = 'cpu_fp32_reference_failed'
  elif value.get('partition_gpu_parity') is True and state == 'failed':
    if reason.startswith('sshfailure:'):
      code = 'offline_gpu_ssh_guard_failed'
    elif 'passing local cut-360' in reason:
      code = 'offline_gpu_cpu_receipt_required'
    elif 'timeouterror: offline build_' in reason:
      code = 'offline_gpu_build_time_limit'
    else:
      code = 'offline_gpu_stage_failed'
  elif state == 'failed':
    code = 'engine_build_or_validation_failed'
  else:
    code = 'no_verified_gpu_inference'
  return {'phase': value.get('phase', 'not_run'), 'diagnosis_code': code,
          'synthetic_gpu_verified': code == 'synthetic_only' or (code in ('offline_gpu_parity_passed', 'offline_gpu_numerical_mismatch')
                                                                and value.get('gpu_inference_verified') is True),
          'production_activation_allowed': False,
          'safe_next_step': ('separate accuracy, camera and HUD projection validation'
                             if code == 'synthetic_only' else
                             'inspect elapsed time and last CPU frame; numerical parity is incomplete'
                             if code == 'stateful_cpu_time_limit' else
                             'compare native and resolved declared types with measured boundary rounding; no GPU acceptance'
                             if code == 'cpu_precision_origin_only' else
                             'review local operand/output rounding attribution; upstream and GPU acceptance remain unverified'
                             if code == 'cpu_precision_rounding_only' else
                             'compare actual CPU fused and bias-omitted runs against the original trace; no GPU acceptance'
                             if code == 'cpu_bias_ablation_only' else
                             'review anchored residual storage sensitivity; earlier encoder and actual GPU precision remain unverified'
                             if code == 'cpu_precision_accumulation_only' else
                             'review original/widened CPU and direct GPU-left comparisons on identical inputs; no vehicle acceptance'
                             if code == 'offline_gpu_three_way_reference_only' else
                             'inspect FP32 constant type, consumer ports and completed CPU half receipts; no GPU acceptance'
                             if code in ('cpu_fp32_reference_only', 'cpu_fp32_reference_failed') else
                             'compare all nine boundary errors with FP16 tactics enabled and disabled; trace divergent operands before full replay'
                             if code == 'offline_gpu_first_frame_precision_comparison' else
                             'inspect offline stage, CUDA samples and per-output errors; keep Display Only'
                             if code.startswith('offline_gpu_') else
                             'inspect the selected CPU cut-boundary tensors before GPU engine work'
                             if code in ('cpu_numerical_parity_failed', 'cpu_boundary_diagnosis_only') else
                             'analyze bounded memory timeline before any new engine trial'),
          'repeat_same_build_recommended': False}


def assess_feasibility(trial: dict | None, timeline: dict | None = None) -> dict:
  """Stage-3 decision receipt. Never confuse offline testing with drive approval."""
  value = trial if isinstance(trial, dict) else {}
  trace = timeline if isinstance(timeline, dict) else {}
  initial = value.get('available_memory')
  low = trace.get('minimum_memavailable_bytes')
  if type(low) is not int:
    low = value.get('minimum_memory_available_bytes')
  observed_loss = initial - low if type(initial) is int and type(low) is int and low <= initial else None
  minimum = min(initial, low) if type(initial) is int and type(low) is int else low
  diagnosis = classify_trial(value)
  return {
    'model': 'Carrot N16 2019 NEXO',
    'engine_created_and_loaded': diagnosis['synthetic_gpu_verified'],
    'synthetic_gpu_inference_verified': diagnosis['synthetic_gpu_verified'],
    'model_cpu_gpu_numerical_parity_verified': (diagnosis['diagnosis_code'] == 'offline_gpu_parity_passed'
                                                and value.get('gpu_parity_verified') is True
                                                and value.get('frames_completed') == 140 and value.get('failed_output_count') == 0),
    'camera_mapping_verified': False, 'real_vehicle_validated': False,
    'hardware_fit_proven': diagnosis['synthetic_gpu_verified'],
    'production_vehicle_approved': False,
    'initial_memavailable_bytes': initial, 'minimum_memavailable_bytes': minimum,
    'observed_available_memory_drop_bytes': observed_loss,
    'peak_cuda_allocation_bytes_measured': None,
    'diagnosis': diagnosis['diagnosis_code'],
    'recommended_action': ('calibrate and compare CPU/GPU reference on offline inputs'
                           if diagnosis['synthetic_gpu_verified'] else
                           'review three-way boundary and raw output comparisons; independent oracle and full GPU still unverified'
                           if diagnosis['diagnosis_code'] == 'offline_gpu_three_way_reference_only' else
                           'inspect FP32 conversion and CPU output receipts; no GPU engine trial'
                           if diagnosis['diagnosis_code'] in ('cpu_fp32_reference_only', 'cpu_fp32_reference_failed') else
                           'evaluate split-process ONNX preprocessing and bounded RAM timeline; no repeat of identical build'),
  }


def hud_observer_contract(trial: dict | None, *, numerical_accuracy_verified: bool = False,
                          camera_geometry_verified: bool = False,
                          live_camera_verified: bool = False) -> dict:
  """Read-only integration boundary. Never produces a drawable HUD overlay.

  Passing synthetic inference is insufficient to claim valid NEXO geometry.
  The observation does not switch the runtime, enable modeld, or publish CAN.
  """
  state = classify_trial(trial)
  blockers = []
  if not state['synthetic_gpu_verified']:
    blockers.append('GPU synthetic inference unverified')
  if numerical_accuracy_verified is not True:
    blockers.append('reference numerical parity unverified')
  if live_camera_verified is not True:
    blockers.append('real NEXO camera preprocessing unverified')
  if camera_geometry_verified is not True:
    blockers.append('NEXO camera-to-HUD projection unverified')
  return {'schema_version': 1, 'vehicle': 'Hyundai NEXO (FE), 2019',
          'source_model': 'Carrot N16', 'mode': 'offline_read_only_observer',
          'available_output_names': ['lane_lines', 'road_edges', 'lead', 'lead_prob', 'plan'],
          'traffic_lights_available_from_n16_contract': False,
          'blockers': blockers, 'visual_overlay_enabled': False,
          'physical_hud_feed_enabled': False, 'camera_feed_enabled': False,
          'vehicle_control_enabled': False, 'renderable_objects': [],
          'note': 'N16 raw vector outputs are not calibrated HUD objects or traffic light detections.'}


def save_json(path: Path, value: dict) -> None:
  if path.is_symlink():
    raise ValueError('Refusing to overwrite a symlinked N16 diagnostic')
  staging = path.with_name(path.name + '.tmp')
  if staging.is_symlink():
    raise ValueError('Refusing to use a symlinked temporary diagnostic')
  try:
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(staging, path)
  finally:
    staging.unlink(missing_ok=True)


def read_report(path: Path, *, limit: int = 262144) -> dict:
  if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
    return {}
  try:
    value = json.loads(path.read_text(encoding='utf-8'))
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError):
    return {}


def summary(result_path: Path = RESULT, timeline_path: Path = TIMELINE) -> dict:
  trial = read_report(result_path)
  timeline = read_report(timeline_path, limit=1024*1024)
  return {'schema_version': 1, 'trial': trial, 'diagnosis': classify_trial(trial),
          'feasibility': assess_feasibility(trial, timeline),
          'memory_timeline': timeline, 'hud_observer': hud_observer_contract(trial),
          'physical_hud_modified': False, 'vehicle_control_modified': False}


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--status', action='store_true', help='Read previous N16 trial and observer readiness')
  args = parser.parse_args()
  if not args.status:
    parser.error('Only read-only --status is supported')
  print(json.dumps(summary(), ensure_ascii=False, indent=2))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
