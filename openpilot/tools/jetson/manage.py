"""Fixed, bounded Jetson management commands; also sent through keyed SSH stdin.

No install, update application, disk erase, shutdown or arbitrary shell command.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import time

MANIFEST_URL = 'https://upload.shind0.synology.me/models/jetlink-host-stable/manifest.json'

SERVICES = ('carrot-jetlink.service', 'carrot-jetlink-hud.service', 'nexo-jetson-host.service', 'nexo-jetson-hud.service',
            'nexo-jetlink-server.service', 'nexo-yolo.service', 'jetlink-server.service')
ACTIONS = ('status', 'logs', 'settings', 'model', 'check_update', 'restart', 'reconnect', 'video_test',
           'hud_trace', 'performance', 'performance_history', 'inference_readiness', 'engine_experiments', 'ssh_diagnostics', 'engine_candidates',
           'n16_trial_status', 'carrot_catalog_status', 'offroad_system_status', 'n16_partition_parity_status', 'n16_boundary_diagnosis_status')


# Only fixed one-frame commands are exposed to the management page.
N16_SHORT_TRIALS = {'n16_precision_pair': ('precision-pair',), 'n16_precision_off': ('precision-off',), 'n16_boundary_trace': (),
                    'n16_encoder_trace': ('encoder-upstream',), 'n16_conv_isolated': ('conv-isolated',),
                    'n16_conv_mixed': ('conv-mixed',), 'n16_layernorm': ('layernorm-isolated',)}


def candidate_logs(root):
  """Read bounded receipts only. No CUDA/ORT imports, validation, registration or activation."""
  root = Path(root)
  report = record(root / 'cache/nexo-engine-validation.json', 1024 * 1024)
  value = report
  stage = Path(str(report.get('stage_directory') or ''))
  if (report.get('state') == 'running' and stage.parent == root / 'cache' and stage.name.startswith('nexo-validation-')
      and stage.resolve() == stage.absolute() and not (stage / 'result.json').is_symlink()):
    value = record(stage / 'result.json', 1024 * 1024) or report
  elif isinstance(report.get('candidate'), dict):
    value = report['candidate']
  keys = ('state', 'phase', 'failed_phase', 'failure_code', 'error', 'source_model_sha256', 'source_commit', 'runtime', 'gpu_device',
          'artifact_sha256', 'numerical_validation_passed', 'synthetic_bitwise_identical', 'gpu_synthetic_verified', 'policy', 'case_count',
          'dataset_scope', 'worst_by_slice', 'reference', 'candidate_cpu_reference', 'timing', 'synthetic_fps',
          'memory_before', 'memory_after', 'numerical_equivalence_verified')
  receipts = []
  registry = root / 'cache/engine-candidates'
  if registry.is_dir() and not registry.is_symlink():
    # islice bounds traversal as well as output; avoid sorting an unbounded directory.
    import itertools
    for path in itertools.islice(registry.iterdir(), 8):
      if path.is_symlink() or not re.fullmatch('[a-f0-9]{64}\\.json', path.name):
        continue
      entry = record(path, 16384)
      if entry.get('active') is False and entry.get('vehicle_approved') is False:
        receipts.append({key: entry.get(key) for key in ('candidate_id', 'status', 'source_model_sha256',
                         'artifact_sha256', 'source_commit', 'active', 'vehicle_approved', 'recorded_driving_verified')})
  return {'ok': True, 'engine_candidate': {'available': bool(report), 'supervisor_state': report.get('state', 'not_run'),
          'validation': {key: value[key] for key in keys if key in value}, 'supervisor_error': report.get('error'),
          'disk_budget': report.get('disk_budget'),
          'registered_candidates': receipts, 'registry_listing_limit': 8,
          'artifact_integrity_rechecked': False, 'recorded_evidence_only': True,
          'production_cache_published': False, 'driving_activation_performed': False,
          'vehicle_approved': False, 'active': False,
          'note': '원본 ONNX CPU / 후보 ONNX CPU / 기존 후보 GPU의 동일 입력 비교 기록입니다. ' +
                  '합성 정확도 통과와 후보 등록은 실제 주행 검증·차량 제어 승인·AI 활성화가 아닙니다.'},
          'summary_text': '\n'.join([
            'NEXO GELU FP32 후보 검증 · 기록 조회만 수행',
            '감독 상태: ' + str(report.get('state') or '미수행'),
            '검증 단계: ' + str(value.get('failed_phase') or value.get('phase') or '미수행'),
            '합성 입력의 허용 오차 기준을 ' + ('통과했습니다.' if value.get('numerical_validation_passed') is True else '통과한 기록이 없습니다.'),
            '합성 입력의 FP16 비트 일치를 ' + ('확인했습니다.' if value.get('synthetic_bitwise_identical') is True else '확인하지 못했습니다.'),
            'GPU 합성 비교: ' + ('완료 기록 있음' if value.get('gpu_synthetic_verified') is True else '미검증'),
            'CPU 기준: ' + str(value.get('reference') or '미검증'),
            '평균/p50/p95/최대 ms: ' + str((value.get('timing') or {}).get('synchronized_inference_ms') or '미측정'),
            '측정 FPS: ' + str(value.get('synthetic_fps') or '미측정'),
            '비교 요약: ' + str(value.get('worst_by_slice') or '미수행'),
            '실패 원인: ' + str(report.get('error') or value.get('error') or '기록 없음'),
            '등록된 비활성 후보: ' + str(len(receipts)) + '개 (최대 8개 조회)',
            '운영 엔진·HUD·차량 제어는 변경하지 않았습니다. 실차 검증·주행 승인은 별도입니다.',
          ])}


def summarize_external_catalog(catalog):
  rows = []
  for key, item in catalog['models'].items():
    spec = catalog['contracts'][item['onnx_sha256']]
    rows.append({'id': key, **item, 'onnx_bytes': spec['nbytes'],
                 'navigation_inputs': 'nav_map' in spec['input_shapes'] and 'navigation' in spec['input_shapes'],
                 'inputs': len(spec['input_shapes']), 'outputs': len(spec['output_shapes']),
                 'packed_outputs': spec['output_shapes']['outputs'][-1]})
  return {'scope': 'reviewed_source_catalog', 'upstream_commit': catalog['commit'],
          'external_default': catalog['external_default'], 'candidates': rows}


def carrot_catalog_status(root):
  root = Path(root)
  path = root / 'current/openpilot/tools/jetson/carrot_external_catalog.json'
  try:
    if path.is_symlink() or not path.is_file():
      raise ValueError('missing catalog')
    status = summarize_external_catalog(record(path))
  except (TypeError, AttributeError, KeyError, IndexError, ValueError):
    return {'ok': False, 'error': '젯슨 설치 버전에서 검토된 당근 후보 목록을 읽을 수 없습니다.'}
  cache = root / 'cache'
  proof_path = cache / 'nexo-carrot-light-speed-2-model.json'
  model_receipt = record(proof_path, 1024) if not proof_path.is_symlink() and proof_path.is_file() else {}
  for row in status['candidates']:
    sha = row['onnx_sha256']
    row['file_status'] = 'not_observed'
    if not re.fullmatch('[a-f0-9]{64}', sha):
      continue
    paths = [cache / 'models' / (sha[:16] + '.onnx'), cache / 'nexo-carrot-research' / (sha + '.onnx')]
    if row['id'] == 'n16':
      paths.append(cache / 'nexo-n16-download/carrot-n16.onnx')
    for candidate in paths:
      try:
        if not cache.is_symlink() and not candidate.parent.is_symlink() and not candidate.is_symlink() and candidate.is_file():
          st = candidate.stat()
          row['file_status'] = 'size_matches_unhashed' if st.st_size == row['onnx_bytes'] else 'size_mismatch'
          if (row['id'] == 'light-speed-2' and st.st_size == row['onnx_bytes'] and model_receipt.get('sha256') == sha
              and model_receipt.get('file_identity') == [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]):
            row['file_status'] = 'verified_file'
          break
      except OSError:
        row['file_status'] = 'unavailable'
  rows = {}
  for frames in ('3', '3-tactic128', '3-seeded', '3-cache-pair', '140', 'parser-memory', 'reviewed-140', 'workspace-140', 'native-140', 'native-split-140', 'split-340-cpu-3', 'split-340-gpu-3', 'split-340-diagnose-3', 'split-340-partb-3', 'split-refine-3', 'split-window-3', 'split-three-3'):
    path = cache / f'nexo-carrot-light-speed-2-{frames}-result.json'
    result = (record(path, 524288) if frames in ('split-refine-3', 'split-window-3', 'split-three-3') else record(path)) if not path.is_symlink() and path.is_file() else {}
    if result:
      rows[str(frames)] = {k: result[k] for k in ('candidate', 'upstream_commit', 'model_sha256', 'requested_frames',
        'state', 'phase', 'elapsed_s', 'candidate_progress', 'cpu_reference', 'trt_build', 'gpu_replay', 'error', 'minimum_memory_available_bytes',
        'maximum_device_gpu_load_pct_sampled', 'phase_memory', 'gpu_inference_verified', 'gpu_parity_verified',
        'stop_reason', 'phase_handoffs', 'after_cleanup_available_bytes', 'builder_profile', 'builder_checkpoints', 'boot_id', 'observed_monotonic',
        'tactic_dram_mib', 'maximum_worker_rss_bytes_observed', 'builder_rss_samples', 'maximum_builder_rss_bytes_sampled',
        'cache_mode', 'trt_cold', 'replay_cold', 'cold_timing', 'cold_builder_checkpoints', 'cold_builder_profile',
        'research_candidate', 'timing_seed', 'verify_plan', 'existing_plan', 'short_gpu', 'maximum_sampled_temperature_c', 'parser_only', 'parser_memory', 'engine_build_attempted', 'after_cleanup_memory',
        'split_cpu', 'split_gpu', 'split_build_left', 'split_build_right', 'split_link', 'partition_cut', 'split_cpu_match', 'partition_build_verified', 'precision_attribution', 'partb_attribution', 'refine_attribution', 'window_attribution', 'three_attribution', 'split_link_preflight', 'split_checkpoint', 'historical_summary_saved', 'split_stop_ncm_diagnostics') if k in result}
  return {**status, 'ok': True, 'recorded_trials': rows, 'production_activation_allowed': False}


def offline_stage(receipt, frames, built, boot_id, now):
  state = receipt.get('state')
  if state == 'running':
    stamp = receipt.get('observed_monotonic')
    fresh = boot_id and receipt.get('boot_id') == boot_id and type(stamp) in (int, float) and 0 <= now - stamp < 30
    return 'offline_running' if fresh else 'progress_unconfirmed'
  if state in ('failed', 'timed_out'):
    if receipt.get('stop_reason') == 'host_memory_guard' or 'memory reserve below 2 GiB' in str(receipt.get('error')):
      return 'memory_guard'
    if (receipt.get('phase') in ('trt_build', 'trt_cold') and not built and state == 'failed'
        and receipt.get('stop_reason') == 'builder_worker_failed'):
      return 'engine_build_failed'
    return 'trial_stopped'
  if receipt.get('cache_mode') == 'split-three':
    proof = receipt.get('three_attribution') or {}
    if (state == 'external_split_three_complete' and receipt.get('partition_cut') == 340
        and receipt.get('engine_build_attempted') is False and receipt.get('gpu_inference_verified') is False
        and proof.get('gpu_build_authorized') is False):
      return 'split_three_measured'
    return 'unverified'
  if receipt.get('cache_mode') == 'split-window':
    proof = receipt.get('window_attribution') or {}
    if (state == 'external_split_window_complete' and receipt.get('partition_cut') == 340
        and receipt.get('engine_build_attempted') is False and receipt.get('gpu_inference_verified') is False
        and proof.get('gpu_build_authorized') is False):
      return 'split_window_measured'
    return 'unverified'
  if receipt.get('cache_mode') == 'split-refine':
    proof = receipt.get('refine_attribution') or {}
    if (state == 'external_split_refinement_complete' and receipt.get('partition_cut') == 340
        and receipt.get('engine_build_attempted') is False and receipt.get('gpu_inference_verified') is False
        and proof.get('gpu_build_authorized') is False):
      return 'split_refinement_measured'
    return 'unverified'
  if receipt.get('cache_mode') == 'split-partb':
    proof = receipt.get('partb_attribution') or {}
    if (state == 'external_partb_diagnosis_complete' and receipt.get('partition_cut') == 340
        and receipt.get('engine_build_attempted') is False and receipt.get('gpu_inference_verified') is False
        and proof.get('gpu_build_authorized') is False):
      return 'partb_diagnosis_measured'
    return 'unverified'
  if receipt.get('cache_mode') == 'split-diagnose':
    proof = receipt.get('precision_attribution') or {}
    if (state == 'external_split_diagnosis_complete' and receipt.get('partition_cut') == 340
        and receipt.get('engine_build_attempted') is False and receipt.get('gpu_inference_verified') is False
        and proof.get('gpu_build_authorized') is False):
      return 'split_precision_measured'
    return 'unverified'
  if receipt.get('cache_mode') in ('split-cpu', 'split-gpu'):
    cpu = receipt.get('split_cpu') or {}
    gpu = receipt.get('split_gpu') or {}
    if state == 'candidate_accuracy_failed':
      return 'parity_failed'
    if receipt.get('partition_cut') != 340 or cpu.get('three_frame_match') is not True:
      return 'unverified'
    if state == 'external_split_cpu_complete' and receipt.get('cache_mode') == 'split-cpu':
      return 'split_cpu_measured'
    if (state == 'candidate_short_match' and receipt.get('partition_build_verified') is True
        and receipt.get('gpu_inference_verified') is True and gpu.get('three_frame_match') is True):
      return 'split_gpu_short_match'
    return 'unverified'
  if frames == 0:
    if (state == 'external_parser_memory_complete' and receipt.get('parser_only') is True
        and receipt.get('engine_build_attempted') is False and not built and receipt.get('gpu_inference_verified') is False
        and (receipt.get('parser_memory') or {}).get('state') == 'parser_memory_probe_complete'):
      return 'parser_measured'
    return 'unverified'
  if receipt.get('existing_plan') or receipt.get('cache_mode') in ('workspace', 'native', 'native-split'):
    short = receipt.get('short_gpu') or {}
    if not built or short.get('frames') != 3 or type(short.get('outside_tolerance')) is not int:
      return 'unverified'
    if short['outside_tolerance'] > 0 and receipt.get('gpu_inference_verified') is True:
      return 'parity_failed'
  replay = receipt.get('gpu_replay') or {}
  if built and receipt.get('gpu_inference_verified') is True and replay.get('frames') == frames:
    failures = replay.get('outside_tolerance')
    if receipt.get('cache_mode') == 'pair':
      comparator = receipt.get('replay_cold') or {}
      if comparator.get('frames') != frames or type(comparator.get('outside_tolerance')) is not int:
        return 'unverified'
      if comparator['outside_tolerance'] > 0:
        return 'parity_failed'
    if type(failures) is int and failures > 0:
      return 'parity_failed'
    if (state == 'candidate_parity_passed' and frames == 140 and type(failures) is int and failures == 0
        and receipt.get('gpu_parity_verified') is True and replay.get('numerical_parity_verified') is True):
      return 'offline_parity_verified'
    return 'gpu_executed'
  return 'unverified'


def system_properties(command):
  try:
    result = run(command, timeout=2)
    if result['code'] == 0:
      return dict(line.split('=', 1) for line in result['output'].splitlines() if '=' in line)
  except (OSError, subprocess.SubprocessError):
    pass
  return {}


def automatic_update_state(service, timer, deferred):
  scheduled = (timer.get('ActiveState') == 'active' and timer.get('Unit') == 'carrot-jetlink-update-stage.service')
  result = service.get('Result')
  if service.get('ActiveState') in ('active', 'activating'):
    state = 'running'
  elif service.get('LoadState') != 'loaded':
    state = 'unknown'
  elif deferred.get('reason') == 'update_lock_busy' and (result == 'success' or service.get('ExecMainStatus') == '75'):
    state = 'waiting_timer' if scheduled else 'retry_unconfirmed'
  elif service.get('ExecMainStatus') == '75':
    state = 'temporary_exit_unconfirmed'
  elif service.get('ActiveState') == 'failed' or result not in ('success', None):
    state = 'failed'
  elif service.get('ExecMainCode') == '1' and service.get('ExecMainStatus') == '0':
    state = 'completed'
  else:
    state = 'idle'
  return {'state': state, 'service': service, 'timer': timer, 'timer_active_for_stage': scheduled}


def offroad_system_status(root, run_dir=Path('/run'), hud_dir=Path('/dev/shm/nexo-jetson')):
  """A bounded snapshot; no authentication material, GPU loads or service changes."""
  service = system_properties(['systemctl', 'show', 'carrot-jetlink-update-stage.service',
                               '-p', 'LoadState,ActiveState,Result,ExecMainCode,ExecMainStatus'])
  timer = system_properties(['systemctl', 'show', 'carrot-jetlink-update-stage.timer',
                             '-p', 'ActiveState,Unit,NextElapseUSecMonotonic'])
  clock = system_properties(['timedatectl', 'show', '-p', 'NTP', '-p', 'NTPSynchronized'])
  clock['system_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
  clock['rtc_date'] = _safe_text(Path('/sys/class/rtc/rtc0/date')).strip() or None
  cfg = record(root / 'updates/nexo-ncm.json')
  network = record(run_dir / 'nexo-ncm-status.json')
  apt_pressure = record(run_dir / 'nexo-apt-pressure.json')
  display = record(hud_dir / 'ncm-display.json')
  supervisor = record(hud_dir / 'hud-recovery.json')
  boot = record(hud_dir / 'boot-panel-write.json')
  now = time.monotonic()

  def age(row):
    stamp = row.get('updated')
    return round(now - stamp, 3) if type(stamp) in (float, int) and 0 <= stamp <= now else None

  boot_age, hud_age, network_age = age(boot), age(supervisor), age(network)
  expected_worker = None
  try:
    with (root / 'current/openpilot/tools/jetson/protected_ncm.py').open('rb') as source:
      data = source.read(256 * 1024 + 1)
    if len(data) <= 256 * 1024:
      expected_worker = hashlib.sha256(data).hexdigest()
  except OSError:
    pass
  live_worker = network.get('worker_sha256') if network_age is not None and network_age < 5 else None
  worker_match = (live_worker == expected_worker if expected_worker and live_worker else None)
  display_age = age(display)
  inference_off = (display_age is not None and display_age < 5 and display.get('transport') == 'ncm-tcp'
                   and display.get('inference_enabled') is False)
  live = hud_age is not None and hud_age < 2
  standby = (live and supervisor.get('state') == 'waiting_data' and supervisor.get('renderer_stage') == 'stopped'
             and supervisor.get('input_requested') is False and supervisor.get('blocked') is False)
  display_only = cfg.get('display_only') is True and cfg.get('transport') == 'ncm-tcp'
  n16 = n16_partition_parity_status(root)
  cpu = n16['stateful_cpu_validation']
  gpu_records = {}
  for key in ('offline_split_gpu_validation', 'offline_carrot_builder_validation'):
    gpu = n16[key]
    engines = gpu.get('engines') or {}
    gpu_records[key] = {k: gpu.get(k) for k in ('state', 'model_sha256', 'cut_node_index', 'frames_completed',
                                                 'gpu_inference_verified', 'gpu_parity_verified', 'failed_output_count')}
    gpu_records[key]['engine_builds_recorded'] = {side: bool(isinstance(engines.get(side), dict)
      and type(engines[side].get('bytes')) is int and engines[side]['bytes'] > 0
      and re.fullmatch('[a-f0-9]{64}', str(engines[side].get('sha256')))) for side in ('left', 'right')}
  catalog = carrot_catalog_status(root)
  light = {}
  expected_sha = next((row['onnx_sha256'] for row in catalog.get('candidates', []) if row['id'] == 'light-speed-2'), None)
  boot_id = _safe_text(Path('/proc/sys/kernel/random/boot_id')).strip()
  for n, receipt in catalog.get('recorded_trials', {}).items():
    frames = 0 if n == 'parser-memory' else 140 if n in ('140', 'reviewed-140', 'workspace-140', 'native-140', 'native-split-140') else 3
    if (not expected_sha or receipt.get('model_sha256') != expected_sha or receipt.get('candidate') != 'light-speed-2'
        or (n == 'reviewed-140' and receipt.get('existing_plan') is not True)
        or (n == 'native-140' and receipt.get('cache_mode') != 'native')
        or (n == 'native-split-140' and receipt.get('cache_mode') != 'native-split')
        or (n == 'workspace-140' and receipt.get('cache_mode') != 'workspace')
        or (n == '3-seeded' and receipt.get('cache_mode') != 'existing')
        or (n == '3-cache-pair' and receipt.get('cache_mode') != 'pair')
        or (n == 'split-340-cpu-3' and receipt.get('cache_mode') != 'split-cpu')
        or (n == 'split-340-gpu-3' and receipt.get('cache_mode') != 'split-gpu')
        or (n == 'split-340-diagnose-3' and receipt.get('cache_mode') != 'split-diagnose')
        or (n == 'split-340-partb-3' and receipt.get('cache_mode') != 'split-partb')
        or (n == 'split-refine-3' and receipt.get('cache_mode') != 'split-refine')
        or (n == 'split-window-3' and receipt.get('cache_mode') != 'split-window')
        or (n == 'split-three-3' and receipt.get('cache_mode') != 'split-three')
        or (n == 'parser-memory' and receipt.get('parser_only') is not True)
        or receipt.get('requested_frames') != frames or (n == '3-tactic128' and receipt.get('tactic_dram_mib') != 128)):
      light[n] = {'state': 'receipt_identity_unverified'}
      continue
    cache_builds = {}
    if receipt.get('cache_mode') == 'pair':
      for role in ('trt_cold', 'trt_build'):
        mem = (receipt.get('phase_memory') or {}).get(role, {})
        handoff = (receipt.get('phase_handoffs') or {}).get(role, {})
        cache_builds[role] = {**{k: mem.get(k) for k in ('maximum_builder_rss_bytes', 'minimum_memavailable_bytes',
                                                         'minimum_cmafree_bytes', 'builder_rss_samples')},
                              'worker_elapsed_s': handoff.get('elapsed_s'), 'exit_code': handoff.get('exit_code')}
    replay = receipt.get('split_gpu') or receipt.get('split_cpu') or receipt.get('gpu_replay') or {}
    build = receipt.get('trt_build') or {}
    imported = receipt.get('verify_plan') or {}
    verified_copy = bool(n == 'reviewed-140' and imported.get('origin') == 'reviewed_existing_plan'
                         and re.fullmatch('[a-f0-9]{64}', str(imported.get('sha256')))
                         and re.fullmatch('[a-f0-9]{64}', str(imported.get('provenance_sha256'))))
    light[n] = {**{k: receipt.get(k) for k in ('state', 'phase', 'gpu_inference_verified', 'gpu_parity_verified',
                  'minimum_memory_available_bytes', 'maximum_device_gpu_load_pct_sampled', 'elapsed_s', 'error')},
                'builder_rss_samples': receipt.get('builder_rss_samples'), 'builder_peak_bytes': receipt.get('maximum_builder_rss_bytes_sampled'),
                'verified_private_copy': verified_copy, 'short_gpu': receipt.get('short_gpu'),
                'maximum_sampled_temperature_c': receipt.get('maximum_sampled_temperature_c'),
                'timing_seed': receipt.get('timing_seed'), 'cache_builds': cache_builds,
                'parser_heap': (receipt.get('parser_memory') or {}).get('parser_memory_trim'),
                'engine_build_recorded': bool(type(build.get('bytes')) is int and build['bytes'] > 0
                                              and re.fullmatch('[a-f0-9]{64}', str(build.get('sha256')))),
                'frames_completed': replay.get('frames'), 'session_ms': replay.get('session_run_ms'),
                'synthetic_loop_ms': replay.get('synthetic_loop_ms'), 'phase_handoffs': receipt.get('phase_handoffs'),
                'builder_checkpoints': receipt.get('builder_checkpoints'), 'offline_frame_with_observer_ms': replay.get('offline_frame_with_observer_ms'),
                'after_cleanup_available_bytes': receipt.get('after_cleanup_available_bytes')}
    if n in ('split-340-cpu-3', 'split-340-gpu-3'):
      light[n].update(split_cpu_match=receipt.get('split_cpu_match'), split_link=receipt.get('split_link'),
                      split_builds={side: bool((receipt.get('split_build_' + side) or {}).get('sha256'))
                                    for side in ('left', 'right')},
                      partition_build_verified=receipt.get('partition_build_verified'))
    if n == 'split-340-diagnose-3':
      light[n].update(precision_attribution=receipt.get('precision_attribution'), split_link=receipt.get('split_link'))
    if n == 'split-340-partb-3':
      light[n].update(partb_attribution=receipt.get('partb_attribution'), split_link=receipt.get('split_link'))
    if n == 'split-refine-3':
      light[n].update(refine_attribution=receipt.get('refine_attribution'), split_link=receipt.get('split_link'))
    if n == 'split-window-3':
      light[n].update(window_attribution=receipt.get('window_attribution'), split_link=receipt.get('split_link'))
    if n == 'split-three-3':
      light[n].update(three_attribution=receipt.get('three_attribution'), split_link=receipt.get('split_link'),
                      split_checkpoint=receipt.get('split_checkpoint'), historical_summary_saved=receipt.get('historical_summary_saved'),
                      split_stop_ncm_diagnostics=receipt.get('split_stop_ncm_diagnostics'))
    if n.startswith('split-'):
      light[n]['split_link_preflight'] = receipt.get('split_link_preflight')
    light[n]['offline_stage'] = offline_stage(receipt, frames, light[n]['engine_build_recorded'] or verified_copy, boot_id, now)
  from openpilot.tools.jetson.comma_research_audit import platform_inventory, compare_saved_light2
  from openpilot.tools.jetson.comma_tinygrad_smoke import inventory, RECEIPT, CLANG_RECEIPT, TINYGRAD_COMMIT
  research = platform_inventory()
  research['tinygrad_lab'] = inventory(root)
  from openpilot.tools.jetson.comma_tinygrad_provision import RECEIPT as PROVISION_RECEIPT, PYTHON_SHA, PYTHON_VERSION
  provision_path = root / 'cache' / PROVISION_RECEIPT
  provision = record(provision_path, 16384) if not provision_path.is_symlink() and provision_path.is_file() else {}
  if (provision.get('scope') == 'research_acquisition_only' and provision.get('python_archive_sha256') == PYTHON_SHA
      and provision.get('tinygrad_commit') == TINYGRAD_COMMIT and provision.get('python_version') == PYTHON_VERSION
      and all(provision.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
                                                 'production_engine_published', 'gpu_inference_verified'))):
    research['tinygrad_provision_record'] = provision
  for receipt_name, key, profile in ((RECEIPT, 'tinygrad_smoke_record', 'upstream-default'),
                                     (CLANG_RECEIPT, 'tinygrad_clang_record', 'host-clang')):
    smoke_path = root / 'cache' / receipt_name
    smoke = record(smoke_path, 32768) if not smoke_path.is_symlink() and smoke_path.is_file() else {}
    if (smoke.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT and smoke.get('scope') == 'synthetic_arithmetic_only'
        and smoke.get('compiler_profile', 'upstream-default') == profile
        and all(smoke.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
                                               'production_engine_published', 'whole_model_verified'))):
      research[key] = {k: v for k, v in smoke.items() if k not in ('worker_stderr_tail', 'compiler_inventory')}
  from openpilot.tools.jetson.comma_tinygrad_neural import RECEIPT as NEURAL_RECEIPT, valid_report as valid_neural_report
  neural_path = root / 'cache' / NEURAL_RECEIPT
  neural = record(neural_path, 32768) if not neural_path.is_symlink() and neural_path.is_file() else {}
  if (neural.get('scope') == 'synthetic_neural_ops_only' and neural.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
      and neural.get('compiler_profile') == 'host-clang'
      and all(neural.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
                                               'production_engine_published', 'whole_model_verified',
                                               'gpu_inference_verified', 'gpu_parity_verified'))):
    research['tinygrad_neural_record'] = {k: v for k, v in neural.items() if k not in ('worker_stderr_tail', 'compiler_inventory')}
    evidence = neural.get('neural_operations')
    valid = valid_neural_report(evidence)
    if not valid:
      research['tinygrad_neural_record'].pop('neural_operations', None)
    research['tinygrad_neural_record']['neural_ops_verified'] = (
      neural.get('state') == 'synthetic_neural_ops_passed' and valid
      and all(row['outside_tolerance'] == 0 for row in evidence['cases']))
  from openpilot.tools.jetson.comma_onnx_audit import RECEIPT as ONNX_RECEIPT
  from openpilot.tools.jetson.comma_research_audit import COMMA_SHA, COMMA_COMMIT, COMMA_BYTES
  onnx_path = root / 'cache' / ONNX_RECEIPT
  audit = record(onnx_path, 524288) if not onnx_path.is_symlink() and onnx_path.is_file() else {}
  if (audit.get('scope') == 'pinned_onnx_structure_registry_only' and audit.get('sha256') == COMMA_SHA
      and audit.get('source_commit') == COMMA_COMMIT and audit.get('nbytes') == COMMA_BYTES
      and audit.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
      and all(audit.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
              'production_engine_published', 'gpu_inference_verified', 'gpu_parity_verified',
              'whole_model_verified', 'backend_compatibility_verified'))):
    contract = audit.get('contract')
    contract = contract if isinstance(contract, dict) else {}
    research['comma_onnx_audit_record'] = {k: audit.get(k) for k in (
      'state', 'model_identity_verified', 'onnx_contract_verified', 'registry_checked',
      'registered_operator_kinds', 'operator_kinds', 'all_operators_registered', 'error',
      'original_checker_passed', 'local_function_count', 'training_info_count', 'local_functions_inlined')}
    research['comma_onnx_audit_record'].update(
      node_count=contract.get('node_count'), inputs=contract.get('inputs'), outputs=contract.get('outputs'))
  from openpilot.tools.jetson import comma_onnx_partial
  partial_path = root / 'cache' / comma_onnx_partial.RECEIPT
  partial = record(partial_path, 524288) if not partial_path.is_symlink() and partial_path.is_file() else {}
  if (partial.get('scope') == 'pinned_onnx_single_node_synthetic_only' and partial.get('sha256') == COMMA_SHA
      and partial.get('source_commit') == COMMA_COMMIT and partial.get('nbytes') == COMMA_BYTES
      and partial.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
      and all(partial.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
              'production_engine_published', 'gpu_inference_verified', 'gpu_parity_verified',
              'whole_model_verified', 'backend_compatibility_verified'))):
    meta, gpu = partial.get('partial_reference'), partial.get('partial_gpu')
    valid = comma_onnx_partial.valid_gpu(meta, gpu)
    summary = {k: partial.get(k) for k in ('state', 'model_identity_verified', 'error',
                 'minimum_available_bytes', 'after_cleanup_available_bytes')}
    summary['partial_node_parity_verified'] = (valid and partial.get('state') == 'partial_node_parity_passed'
                                               and gpu['outside_tolerance'] == 0)
    if comma_onnx_partial.valid_reference(meta):
      summary['reference'] = {k: meta.get(k) for k in ('operation','node_index','input_shape','output_shape','estimated_macs','dtype')}
    if valid:
      summary['gpu'] = {k: gpu[k] for k in ('mean_ms','outside_tolerance','max_abs_error','max_tolerance_ratio')}
    inventory = partial.get('candidate_diagnostics')
    if isinstance(inventory, dict) and inventory.get('node_count') == 440:
      summary['candidate_diagnostics'] = {k: inventory.get(k) for k in (
        'candidate_count','eligible_candidates','rejection_counts','initializer_dtypes','activation_dtypes')}
    research['comma_onnx_partial_record'] = summary
  suite_path = root / 'cache' / comma_onnx_partial.SUITE_RECEIPT
  suite = record(suite_path, 524288) if not suite_path.is_symlink() and suite_path.is_file() else {}
  if (suite.get('scope') == 'pinned_onnx_bounded_suite_synthetic_only' and suite.get('sha256') == COMMA_SHA
      and suite.get('source_commit') == COMMA_COMMIT and suite.get('nbytes') == COMMA_BYTES
      and suite.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
      and all(suite.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
              'production_engine_published', 'gpu_inference_verified', 'gpu_parity_verified',
              'whole_model_verified', 'backend_compatibility_verified'))):
    rows = suite.get('cases')
    rows = rows if isinstance(rows,dict) else {}
    cases = {}
    for name in comma_onnx_partial.SUITE_CASES:
      row = rows.get(name)
      if not isinstance(row,dict): continue
      meta,gpu = row.get('partial_reference'),row.get('partial_gpu')
      case_summary = {k: row.get(k) for k in ('state','error','minimum_available_bytes')}
      case_summary['verified'] = comma_onnx_partial.case_passed(name,row)
      if comma_onnx_partial.valid_case(name,meta):
        case_summary['operations'] = meta['selected_operations']
        case_summary['indices'] = meta['selected_node_indices']
        case_summary['dtype'] = meta['dtype']
        if comma_onnx_partial.valid_gpu(meta,gpu):
          case_summary['mean_ms'] = gpu['mean_ms']
          case_summary['outside_tolerance'] = gpu['outside_tolerance']
          case_summary['max_abs_error'] = gpu['max_abs_error']
      cases[name] = case_summary
    passed = sum(row['verified'] for row in cases.values())
    research['comma_onnx_suite_record'] = dict(state=suite.get('state'),error=suite.get('error'),
      cases=cases,cases_passed=passed,cases_planned=len(comma_onnx_partial.SUITE_CASES),
      suite_parity_verified=(suite.get('state')=='partial_suite_passed'
                             and passed==len(comma_onnx_partial.SUITE_CASES)
                             and suite.get('model_identity_verified') is True
                             and suite.get('suite_parity_verified') is True))
  region_path = root / 'cache' / comma_onnx_partial.REGION_RECEIPT
  regions = record(region_path, 524288) if not region_path.is_symlink() and region_path.is_file() else {}
  if (regions.get('scope') == comma_onnx_partial.REGION_SCOPE and regions.get('sha256') == COMMA_SHA
      and regions.get('source_commit') == COMMA_COMMIT and regions.get('nbytes') == COMMA_BYTES
      and regions.get('pinned_tinygrad_commit') == TINYGRAD_COMMIT
      and all(regions.get(k) is False for k in ('production_activation_allowed', 'vehicle_control_enabled',
              'production_engine_published', 'gpu_inference_verified', 'gpu_parity_verified',
              'whole_model_verified', 'backend_compatibility_verified'))):
    rows = regions.get('cases')
    rows = rows if isinstance(rows,dict) else {}
    cases = {}
    for name in comma_onnx_partial.REGION_CASES:
      row = rows.get(name)
      if not isinstance(row,dict): continue
      meta,gpu = row.get('reference'),row.get('gpu')
      item = {k:row.get(k) for k in ('state','error','minimum_available_bytes','diagnostics')}
      item['verified'] = comma_onnx_partial.region_passed(name,row)
      if comma_onnx_partial.region_reference(name,meta):
        item.update(indices=meta['indices'],operations=meta['operations'],
                    inputs=len(meta['inputs']),intermediates=len(meta['outputs']))
        if comma_onnx_partial.region_gpu(name,meta,gpu):
          item.update(mean_ms=gpu['mean_ms'],
                      outside_tolerance=sum(v['outside_tolerance'] for v in gpu['outputs'].values()),
                      max_abs_error=max(v['max_abs_error'] for v in gpu['outputs'].values()))
      cases[name] = item
    passed = sum(row['verified'] for row in cases.values())
    research['comma_onnx_region_record'] = dict(state=regions.get('state'),error=regions.get('error'),
      cases=cases,cases_passed=passed,cases_planned=len(comma_onnx_partial.REGION_CASES),
      region_parity_verified=(regions.get('state')=='region_suite_passed'
                             and regions.get('model_identity_verified') is True
                             and regions.get('region_parity_verified') is True
                             and passed==len(comma_onnx_partial.REGION_CASES)))
  from openpilot.tools.jetson import comma_onnx_precision
  precision_path = root / 'cache' / comma_onnx_precision.RECEIPT
  precision = record(precision_path, 524288) if not precision_path.is_symlink() and precision_path.is_file() else {}
  if (precision.get('scope')==comma_onnx_precision.SCOPE and precision.get('source_commit')==COMMA_COMMIT
      and precision.get('sha256')==COMMA_SHA and precision.get('nbytes')==COMMA_BYTES
      and precision.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
      and all(precision.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
              'production_engine_published','gpu_inference_verified','gpu_parity_verified',
              'whole_model_verified','backend_compatibility_verified'))):
    complete = (precision.get('state')=='precision_diagnosed'
                and precision.get('exact_region_reproduced') is True
                and precision.get('diagnostic_complete') is True
                and precision.get('model_identity_verified') is True
                and comma_onnx_precision.valid_report(precision.get('precision')))
    research['comma_onnx_precision_record'] = dict(state=precision.get('state'),error=precision.get('error'),
      diagnostic_complete=complete,original_mismatch_reproduced=precision.get('original_mismatch_reproduced') if complete else None,
      cases=precision['precision']['cases'] if complete else {},
      minimum_available_bytes=precision.get('minimum_available_bytes'))
  from openpilot.tools.jetson import comma_onnx_rounding
  rounding_path = root / 'cache' / comma_onnx_rounding.RECEIPT
  rounding = record(rounding_path, 524288) if not rounding_path.is_symlink() and rounding_path.is_file() else {}
  if (rounding.get('scope')==comma_onnx_rounding.SCOPE and rounding.get('source_commit')==COMMA_COMMIT
      and rounding.get('sha256')==COMMA_SHA and rounding.get('nbytes')==COMMA_BYTES
      and rounding.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
      and all(rounding.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
              'production_engine_published','gpu_inference_verified','gpu_parity_verified',
              'whole_model_verified','backend_compatibility_verified'))):
    evidence=rounding.get('rounding')
    complete=(rounding.get('state')=='rounding_diagnosed' and rounding.get('diagnostic_complete') is True
              and rounding.get('model_identity_verified') is True and rounding.get('exact_region_reproduced') is True
              and comma_onnx_rounding.valid_report(evidence))
    patterns={}
    if complete:
      for name,row in evidence['patterns'].items():
        patterns[name]=dict(cpu_trace_exact=row['cpu_trace_exact'],
                            profiles={k:dict(outside_tolerance=sum(v['outside_tolerance'] for v in m['outputs'].values()),
                                             matmul=m['outputs']['matmul'],mean_ms=m['mean_ms'])
                                      for k,m in row['profiles'].items()},
                            trace_exact_mismatch={k:{stage:v['exact_mismatch'] for stage,v in stages.items()}
                                                  for k,stages in row['trace'].items()})
    research['comma_onnx_rounding_record']=dict(state=rounding.get('state'),error=rounding.get('error'),
      diagnostic_complete=complete,candidate_profiles=comma_onnx_rounding.candidates(evidence) if complete else [],
      patterns=patterns,minimum_available_bytes=rounding.get('minimum_available_bytes'))
  from openpilot.tools.jetson import comma_onnx_resident
  resident_path = root / 'cache' / comma_onnx_resident.RECEIPT
  legacy_path = root / 'cache' / comma_onnx_resident.LEGACY_RECEIPT
  if not resident_path.exists() and not resident_path.is_symlink(): resident_path=legacy_path
  resident = record(resident_path, 524288) if not resident_path.is_symlink() and resident_path.is_file() else {}
  if (resident.get('scope')==comma_onnx_resident.SCOPE and resident.get('source_commit')==COMMA_COMMIT
      and resident.get('sha256')==COMMA_SHA and resident.get('nbytes')==COMMA_BYTES
      and resident.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
      and all(resident.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
              'production_engine_published','gpu_inference_verified','gpu_parity_verified',
              'whole_model_verified','backend_compatibility_verified'))):
    rows=resident.get('cases')
    rows=rows if isinstance(rows,dict) else {}
    cases={}
    for name in comma_onnx_resident.CASES:
      row=rows.get(name)
      if not isinstance(row,dict): continue
      meta,data,gpu=(row.get(k) for k in ('reference','plan','gpu'))
      item={k:row.get(k) for k in ('state','error','minimum_available_bytes','diagnostics')}
      item['verified']=comma_onnx_resident.passed(name,row)
      if comma_onnx_resident.valid_plan(name,meta,data):
        item.update(indices=meta['indices'],segments=[s['kind'] for s in data['plan']],
                    mask_contracts=meta.get('mask_contracts',{}),mask_counts=meta.get('mask_counts',{}))
        if comma_onnx_resident.valid_report(meta,gpu):
          item['patterns']={k:dict(compute_mean_ms=r['compute_mean_ms'],readback_mean_ms=r['readback_mean_ms'],
                                   outside_tolerance=sum(m['outside_tolerance'] for m in r['outputs'].values()),
                                   exact_mismatch=sum(m['exact_mismatch'] for m in r['outputs'].values()),
                                   mask_expected=sum(m.get('mask_expected',0) for m in r['outputs'].values()),
                                   mask_matched=sum(m.get('mask_matched',0) for m in r['outputs'].values()),
                                   mask_mismatch=sum(m.get('mask_mismatch',0) for m in r['outputs'].values()),
                                   softmax_mask_nonzero=sum(m.get('softmax_mask_nonzero',0) for m in r['outputs'].values()))
                            for k,r in gpu['patterns'].items()}
      cases[name]=item
    count=sum(v['verified'] for v in cases.values())
    research['comma_onnx_resident_record']=dict(state=resident.get('state'),error=resident.get('error'),
      mask_policy=resident.get('mask_policy'),legacy_record=resident_path==legacy_path,
      cases=cases,cases_passed=count,cases_planned=len(comma_onnx_resident.CASES),
      resident_parity_verified=(resident.get('state')=='resident_suite_passed'
                                and resident.get('model_identity_verified') is True
                                and resident.get('resident_parity_verified') is True
                                and count==len(comma_onnx_resident.CASES)))
  expanded_path = root / 'cache' / comma_onnx_resident.EXPANDED_RECEIPT
  expanded = record(expanded_path, 1048576) if not expanded_path.is_symlink() and expanded_path.is_file() else {}
  if (expanded.get('scope')==comma_onnx_resident.EXPANDED_SCOPE and expanded.get('source_commit')==COMMA_COMMIT
      and expanded.get('sha256')==COMMA_SHA and expanded.get('nbytes')==COMMA_BYTES
      and expanded.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
      and all(expanded.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
              'production_engine_published','gpu_inference_verified','gpu_parity_verified',
              'whole_model_verified','backend_compatibility_verified','resident_parity_verified'))):
    rows=expanded.get('cases')
    rows=rows if isinstance(rows,dict) else {}
    cases={}
    required=comma_onnx_resident.REGION16_INDICES
    prior_ok=(expanded.get('expansion_policy')==comma_onnx_resident.EXPANSION_POLICY
              and expanded.get('prerequisite_region16_sha256')==comma_onnx_resident.REGION16_SHA
              and expanded.get('model_identity_verified') is True)
    for name in comma_onnx_resident.EXPANDED_CASES:
      row=rows.get(name)
      if not isinstance(row,dict): break
      meta,data,gpu=(row.get(k) for k in ('reference','plan','gpu'))
      item={k:row.get(k) for k in ('state','error','minimum_available_bytes','diagnostics')}
      item['verified']=False
      if comma_onnx_resident.valid_plan(name,meta,data):
        e=meta['expansion']
        item.update(indices=meta['indices'],operator_inventory=e['operator_inventory'],
                    whole_operator_inventory=e['whole_operator_inventory'],exit_names=e['exit_names'],
                    liveness_estimate=comma_onnx_resident.liveness_estimate(meta,data))
        item['verified']=(prior_ok and e['required_indices']==required
                          and comma_onnx_resident.passed(name,row))
        if comma_onnx_resident.valid_report(meta,gpu):
          item['patterns']={k:dict(compute_mean_ms=r['compute_mean_ms'],readback_mean_ms=r['readback_mean_ms'],
                                   outside_tolerance=sum(m['outside_tolerance'] for m in r['outputs'].values()),
                                   mask_mismatch=sum(m.get('mask_mismatch',0) for m in r['outputs'].values()),
                                   softmax_mask_nonzero=sum(m.get('softmax_mask_nonzero',0) for m in r['outputs'].values()))
                            for k,r in gpu['patterns'].items()}
        required=meta['indices']
      cases[name]=item
      if not item['verified']: break
    count=sum(v['verified'] for v in cases.values())
    research['comma_onnx_expanded_record']=dict(state=expanded.get('state'),error=expanded.get('error'),
      cases=cases,cases_passed=count,cases_planned=len(comma_onnx_resident.EXPANDED_CASES),
      expanded_parity_verified=(expanded.get('state')=='expanded_suite_passed'
                               and expanded.get('expanded_parity_verified') is True
                               and count==len(comma_onnx_resident.EXPANDED_CASES)))
  from openpilot.tools.jetson import comma_onnx_propagation
  prop_path=root / 'cache' / comma_onnx_propagation.RECEIPT
  prop=record(prop_path,1048576) if not prop_path.is_symlink() and prop_path.is_file() else {}
  if (prop.get('scope')==comma_onnx_propagation.SCOPE and prop.get('source_commit')==COMMA_COMMIT
      and prop.get('sha256')==COMMA_SHA and prop.get('nbytes')==COMMA_BYTES
      and prop.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
      and all(prop.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
             'production_engine_published','gpu_inference_verified','gpu_parity_verified',
             'whole_model_verified','backend_compatibility_verified'))):
    item=dict(state=prop.get('state'),error=prop.get('error'),diagnostic_complete=False,candidate_profiles=[])
    meta,plan,manifest=(prop.get(k) for k in ('reference','plan','manifest'))
    diag=prop.get('diagnostic')
    if (prop.get('model_identity_verified') is True and prop.get('region_sha256')==comma_onnx_propagation.REGION_SHA
        and comma_onnx_resident.valid_plan('region32',meta,plan)
        and meta['files']['region.onnx']['sha256']==comma_onnx_propagation.REGION_SHA
        and comma_onnx_propagation.valid_manifest(meta,manifest)
        and isinstance(diag,dict) and comma_onnx_propagation.valid_local(meta,manifest,diag.get('local'))
        and comma_onnx_resident.valid_report(meta,prop.get('baseline'))
        and all(row['outputs']['matmul']['outside_tolerance']>0 and row['outputs']['matmul_1']['outside_tolerance']>0
                for row in prop['baseline']['patterns'].values())):
      try:
        passing=comma_onnx_propagation.candidates(meta,plan,diag)
      except ValueError:
        passing=None
      if passing is not None:
        item.update(diagnostic_complete=(prop.get('state')=='propagation_diagnosed'
                    and prop.get('diagnostic_complete') is True and prop.get('baseline_mismatch_reproduced') is True
                    and prop.get('candidate_profiles')==passing and prop.get('candidate_region32_parity') is bool(passing)),
                    candidate_profiles=passing,profiles={})
        for name,g in diag['profiles'].items():
          item['profiles'][name]={pattern:dict(compute_mean_ms=row['compute_mean_ms'],
            outside_tolerance=sum(m['outside_tolerance'] for m in row['outputs'].values()),
            mask_mismatch=sum(m.get('mask_mismatch',0) for m in row['outputs'].values()),
            softmax_mask_nonzero=sum(m.get('softmax_mask_nonzero',0) for m in row['outputs'].values()),
            first_outside=next((spec['name'] for spec in meta['outputs']
                                if row['outputs'][spec['name']]['outside_tolerance']),None))
            for pattern,row in g['patterns'].items()}
        item['same_input']={pattern:{i:{profile:sum(m['outside_tolerance'] for m in outputs.values())
          for profile,outputs in variants.items()} for i,variants in rows.items()}
          for pattern,rows in diag['local'].items()}
    research['comma_onnx_propagation_record']=item
  from openpilot.tools.jetson import comma_onnx_refine
  for filename,scope,profiles,complete_state,key in (
      (comma_onnx_refine.RECEIPT,comma_onnx_refine.SCOPE,comma_onnx_refine.PROFILES,
       'prefix_refinement_diagnosed','comma_onnx_refine_record'),
      (comma_onnx_refine.V2_RECEIPT,comma_onnx_refine.V2_SCOPE,comma_onnx_refine.V2_PROFILES,
       'prefix_refinement_v2_diagnosed','comma_onnx_refine_v2_record')):
    refine_path=root / 'cache' / filename
    refine=record(refine_path,1048576) if not refine_path.is_symlink() and refine_path.is_file() else {}
    if (refine.get('scope')==scope and refine.get('source_commit')==COMMA_COMMIT
        and refine.get('sha256')==COMMA_SHA and refine.get('nbytes')==COMMA_BYTES
        and refine.get('pinned_tinygrad_commit')==TINYGRAD_COMMIT
        and all(refine.get(k) is False for k in ('production_activation_allowed','vehicle_control_enabled',
               'production_engine_published','gpu_inference_verified','gpu_parity_verified',
               'whole_model_verified','backend_compatibility_verified'))):
      item=dict(state=refine.get('state'),error=refine.get('error'),diagnostic_complete=False,candidate_profiles=[])
      meta,plan,manifest=(refine.get(k) for k in ('reference','plan','manifest'))
      diag=refine.get('diagnostic')
      extra=refine.get('refine_manifest')
      if (refine.get('model_identity_verified') is True
          and refine.get('region_sha256')==comma_onnx_propagation.REGION_SHA
          and refine.get('region_indices')==comma_onnx_propagation.INDICES
          and comma_onnx_resident.valid_plan('region32',meta,plan)
          and meta['files']['region.onnx']['sha256']==comma_onnx_propagation.REGION_SHA
          and comma_onnx_propagation.valid_manifest(meta,manifest)):
        try:
          passing=comma_onnx_refine.candidates(meta,plan,manifest,extra,diag,profiles)
        except ValueError:
          passing=None
        if passing is not None:
          item.update(diagnostic_complete=(refine.get('state')==complete_state
                      and refine.get('diagnostic_complete') is True and refine.get('candidate_profiles')==passing
                      and refine.get('candidate_region32_parity') is bool(passing)),
                      candidate_profiles=passing,profiles={},sigmoid_fixture_mismatch=extra['sigmoid_fixture_mismatch'])
          for name,g in diag['profiles'].items():
            item['profiles'][name]={pattern:dict(compute_mean_ms=row['compute_mean_ms'],
              outside_tolerance=sum(m['outside_tolerance'] for m in row['outputs'].values()),
              mask_mismatch=sum(m.get('mask_mismatch',0) for m in row['outputs'].values()),
              softmax_mask_nonzero=sum(m.get('softmax_mask_nonzero',0) for m in row['outputs'].values()),
              first_outside=next((spec['name'] for spec in meta['outputs']
                                  if row['outputs'][spec['name']]['outside_tolerance']),None))
              for pattern,row in g['patterns'].items()}
          item['same_input']={pattern:{i:{profile:sum(m['exact_mismatch'] for m in outputs.values())
            for profile,outputs in variants.items()} for i,variants in rows.items()}
            for pattern,rows in diag['local'].items()}
      research[key]=item
  research['light2_memory_comparison'] = compare_saved_light2(catalog.get('recorded_trials', {}))
  from openpilot.tools.jetson.ncm_rx_diagnostics import snapshot as ncm_rx_snapshot, quality_summary, session_health
  ncm_driver = ncm_rx_snapshot('jetson', network, driver=True) if network_age is not None and network_age < 5 else None
  return {'ok': True, 'jetson_version': installed_source_commit(root), 'read_only': True,
          'comma_research': research,
          'automatic_update': automatic_update_state(service, timer, record(run_dir / 'nexo-automatic-deferred.json')),
          'clock': clock,
          'apt_pressure': {**{k: apt_pressure.get(k) for k in ('state', 'available_before', 'available_after', 'removed_bytes', 'error',
                            'required_available_bytes', 'shortfall_bytes', 'candidate_bytes', 'available_change_bytes',
                            'ai_memory_admission_observed', 'package_processes', 'lock_files_created', 'last_reclaim')},
                           'age_s': age(apt_pressure)},
          'ncm': {**{k: network.get(k) for k in ('interface', 'configured_interface', 'first_ready_delay_s', 'ready_recoveries', 'error',
                    'interface_index', 'carrier', 'carrier_loss_observations', 'interface_changes',
                    'ready_duration_s', 'outage_duration_s', 'last_outage_s', 'boot_wait_observed_s')},
                  'state': network.get('state') if network_age is not None and network_age < 8 else 'unconfirmed',
                  'age_s': network_age,
                  'data_counters': network.get('data_counters') if network_age is not None and network_age < 8 else None,
                  'data_error_history': network.get('data_error_history') if network_age is not None and network_age < 8 else None,
                  'driver_diagnostics': ncm_driver,
                  'quality_summary': quality_summary(network),
                  'session_health': session_health(network, display),
                  'worker_sha256': network.get('worker_sha256') if network_age is not None and network_age < 8 else None,
                  'worker_pid': network.get('worker_pid') if network_age is not None and network_age < 8 else None,
                  'worker_revision_matches_installed': worker_match},
          'hud': {'boot_panel_write_age_s': boot_age, 'boot_panel_recent_write': boot_age is not None and boot_age < 12,
                  'renderer': ('waiting_for_input' if standby else supervisor.get('state')) if live else 'unconfirmed',
                  'renderer_stage': supervisor.get('renderer_stage') if live else None,
                  'input_requested': supervisor.get('input_requested') if live else None,
                  'display_only_configured': display_only, 'display_path_inference_off_observed': inference_off,
                  'physical_hud_verified': False},
          'n16': {'cpu': {k: cpu.get(k) for k in ('state', 'model_sha256', 'cut_node_index', 'frames_completed', 'verified')},
                  **gpu_records},
          'light_speed_2': {'catalog_available': catalog['ok'], 'offline_records': light}}


def recorded_operator_suite(root):
  """Read-only, scalar allowlist. Never export private evidence or approval hashes."""
  path = root / 'cache/nexo-n16-last-reviewed.json'
  if path.is_symlink() or not path.is_file():
    return {}
  row = record(path, 4096)
  if not (re.fullmatch('[a-f0-9]{40}', str(row.get('source_commit'))) and
          re.fullmatch('[a-f0-9]{24}', str(row.get('suite'))) and type(row.get('last_index')) is int):
    return {}
  for key in ('passed_indices', 'reused_indices'):
    values = row.get(key)
    if not isinstance(values, list) or len(values) > 12 or not all(type(i) is int for i in values):
      return {}
  if not set(row['reused_indices']).issubset(row['passed_indices']):
    return {}
  out = {k: row[k] for k in ('source_commit', 'suite', 'last_index', 'passed_indices', 'reused_indices')}
  for key in ('phase', 'failure_code'):
    if isinstance(row.get(key), str) and re.fullmatch('[a-z0-9_]{1,80}', row[key]):
      out[key] = row[key]
  import math
  errors = row.get('last_max_abs_errors')
  if (isinstance(errors, dict) and set(errors) == {'gpu_vs_cpu', 'gpu_vs_oracle', 'cpu_vs_oracle'}
      and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in errors.values())):
    out['last_max_abs_errors'] = errors
  commit = installed_source_commit(root)
  out['matches_installation'] = commit == row['source_commit'] if commit else None
  return dict(out, scope='last_recorded_isolated_operators', total=12, full_model_equivalence_verified=False)


def n16_trial_status(root):
  """Bounded N16 trial status for 7000 ZIP; no model, CUDA, camera or HUD imports."""
  root = Path(root)
  value = record(root / 'cache/nexo-n16-trial-result.json', 65536)
  timeline = record(root / 'cache/nexo-n16-trial-memory.json', 1024 * 1024)
  state = str(value.get('state') or 'not_run')
  verified = state == 'passed' and value.get('gpu_inference_verified') is True
  worker = value.get('worker_result') if isinstance(value.get('worker_result'), dict) else {}
  diagnosis = value.get('diagnosis') if isinstance(value.get('diagnosis'), dict) else {}
  observer = value.get('hud_observer') if isinstance(value.get('hud_observer'), dict) else {}
  return {'ok': True, 'schema_version': 1, 'read_only': True,
          'source': 'recorded_offroad_n16_trial', 'operator_suite': recorded_operator_suite(root), 'trial': {
            'state': state, 'phase': value.get('phase'), 'error': str(value.get('error') or '')[:300],
            'model_sha256': value.get('model_sha256'), 'workspace_mib': value.get('workspace_mib'),
            'optimization_level': value.get('optimization_level'), 'split_builder': value.get('split_builder'),
            'gpu_inference_verified': verified, 'worker_phase': worker.get('phase'),
            'artifacts_deleted': value.get('artifacts_deleted'),
          },
          'memory': {'samples_taken': timeline.get('samples_taken'),
                     'minimum_memavailable_bytes': timeline.get('minimum_memavailable_bytes'),
                     'maximum_worker_rss_bytes': timeline.get('maximum_worker_rss_bytes'),
                     'cuda_memory_peak_verified': False,
                     'recent_samples': (timeline.get('samples') or [])[-5:]},
          'diagnosis': {'code': diagnosis.get('diagnosis_code') or 'unclassified_or_legacy',
                        'production_activation_allowed': False},
          'hud_observer': {'mode': 'offline_read_only_observer',
                           'available_output_names': ['lane_lines', 'road_edges', 'lead', 'lead_prob', 'plan'],
                           'traffic_lights_available_from_n16_contract': False,
                           'blockers': observer.get('blockers') or
                                       ['reference numerical parity, NEXO camera and HUD geometry unverified'],
                           'physical_hud_feed_enabled': False, 'vehicle_control_enabled': False,
                           'renderable_objects': []}}



def n16_partition_parity_status(root):
  """Bounded read-only N16 CPU parity receipt; no GPU or model loading."""
  root = Path(root)
  report = record(root / 'cache/nexo-n16-partition-cpu-parity-result.json', 128 * 1024)
  memory = record(root / 'cache/nexo-n16-partition-cpu-parity-memory.json', 1024 * 1024)
  stateful = record(root / 'cache/nexo-n16-stateful-cpu-parity-result.json', 128 * 1024)
  gpu = record(root / 'cache/nexo-n16-split-gpu-parity-result.json', 192 * 1024)
  trace = record(root / 'cache/nexo-n16-left-gpu-trace-result.json', 128 * 1024)
  carrot_trace = record(root / 'cache/nexo-n16-carrot-left-trace-result.json', 128 * 1024)
  encoder = record(root / 'cache/nexo-n16-carrot-encoder-upstream-result.json', 128 * 1024)
  precision_trials = {}
  for mode in ('pair', 'off'):
    receipt = record(root / f'cache/nexo-n16-carrot-precision-{mode}-result.json', 128 * 1024)
    precision_trials['offline_carrot_precision_' + mode] = {key: receipt.get(key) for key in (
      'state', 'phase', 'elapsed_s', 'frame_progress', 'builder_profile', 'policy_scope', 'precision_boundary_errors',
      'failing_boundaries', 'engines', 'first_frame_left_ms', 'fp16_on_vs_off', 'gpu_memory_summary',
      'maximum_device_gpu_load_pct_sampled', 'gpu_parity_verified', 'ssh_guard', 'guard_window', 'diagnosis', 'error')}
  conv_trials = {}
  for key, stem in (('offline_isolated_conv', 'isolated-conv'), ('offline_managed_isolated_conv', 'managed-isolated-conv'),
                    ('offline_mixed_conv', 'mixed-conv'), ('offline_layernorm', 'isolated-layernorm')):
    receipt = record(root / f'cache/nexo-n16-{stem}-result.json', 128 * 1024)
    kind = 'norm' if key == 'offline_layernorm' else 'conv'
    conv_trials[key] = {k: receipt.get(k) for k in (
      'state', 'phase', 'model_sha256', 'policy_scope', f'isolated_{kind}_cpu', f'isolated_{kind}_gpu', 'ssh_guard',
      'elapsed_s', 'gpu_parity_verified', 'production_activation_allowed', 'diagnosis', 'error')}
  carrot = record(root / 'cache/nexo-n16-carrot-builder-result.json', 192 * 1024)
  partial = stateful.get('worker_result')
  partial = partial if isinstance(partial, dict) else {}
  stateful_verified = (stateful.get('state') == 'cpu_parity_passed'
                       and stateful.get('frames_completed') == 140
                       and stateful.get('stateful_140_frames_verified') is True
                       and stateful.get('cpu_numerical_parity_verified') is True
                       and stateful.get('failed_output_count') == 0)
  state = str(report.get('state') or 'not_run')
  verified = state == 'cpu_parity_passed' and report.get('cpu_numerical_parity_verified') is True
  scores = []
  for case in (report.get('cases') or [])[:2]:
    if not isinstance(case, dict):
      continue
    metrics = case.get('outputs') if isinstance(case.get('outputs'), dict) else {}
    scores.append({'case': case.get('case'), 'tensors': {
      name: {'passed': value.get('passed') is True,
             'outside_tolerance': value.get('outside_tolerance'),
             'max_abs_error': value.get('max_abs_error')}
      for name, value in list(metrics.items())[:20] if isinstance(value, dict)}})
  return {'ok': True, 'schema_version': 1, 'read_only': True,
          'state': state, 'phase': report.get('phase'),
          'cpu_synthetic_parity_verified': verified,
          'model_sha256': report.get('model_sha256'), 'case_count': report.get('case_count'),
          'dataset_scope': report.get('dataset_scope'), 'policy': report.get('policy'),
          'case_metrics': scores, 'failed_outputs': (report.get('failed_outputs') or [])[:48],
          'offline_left_gpu_trace': {k: trace.get(k) for k in (
            'state', 'phase', 'model_sha256', 'trace_targets', 'earliest_sampled_mismatch', 'sampled_order', 'producers',
            'cpu_image_patch_errors', 'patched_cpu_to_gpu_errors',
            'conv_precision_evidence', 'fp32_conv_reference', 'conv_precision_diagnosis',
            'patched_cpu_to_reference_boundary_errors', 'plain_gpu_to_cpu_boundary_errors', 'plain_to_instrumented_gpu_boundary_errors', 'diagnosis', 'error')},
          **conv_trials,
          **precision_trials,
          'offline_carrot_encoder_trace': {k: encoder.get(k) for k in (
            'state', 'phase', 'frame_progress', 'elapsed_s', 'model_sha256', 'builder_profile', 'trace_targets',
            'earliest_sampled_mismatch', 'sampled_order', 'producers', 'patched_cpu_to_gpu_errors', 'cpu_image_patch_errors',
            'plain_to_instrumented_gpu_boundary_errors', 'boundary_anchor_exact', 'cpu_patch_within_tolerance',
            'first_frame_left_ms', 'ssh_guard', 'guard_window', 'gpu_parity_verified', 'diagnosis', 'error')},
          'offline_carrot_left_trace': {k: carrot_trace.get(k) for k in (
            'state', 'phase', 'frame_progress', 'builder_profile', 'earliest_sampled_mismatch', 'producers',
            'plain_gpu_to_cpu_boundary_errors', 'plain_to_instrumented_gpu_boundary_errors', 'patched_cpu_to_gpu_errors',
            'cpu_image_patch_errors', 'patched_cpu_to_reference_boundary_errors', 'boundary_reference_samples', 'sampled_order', 'first_frame_left_ms', 'engines', 'gpu_memory_summary', 'diagnosis', 'error')},
          'offline_carrot_builder_validation': {k: carrot.get(k) for k in (
            'state', 'phase', 'builder_profile', 'upstream_commit', 'upstream_builder_blob', 'model_sha256',
            'frames_completed', 'distinct_image_frames', 'frame_progress', 'gpu_inference_verified', 'gpu_parity_verified', 'failed_output_count',
            'first_frame_output_max_abs_error', 'later_frames_output_max_abs_error',
            'policy', 'max_abs_error_by_output', 'first_frame_boundary_max_abs_error', 'failure_counts_by_output',
            'mean_ms', 'p95_ms', 'paired_engine_fps', 'split_frame_ms', 'split_stage_ms', 'cut_node_index',
            'gpu_memory_summary', 'maximum_device_gpu_load_pct_sampled', 'engines', 'elapsed_s',
            'production_activation_allowed', 'diagnosis', 'error')},
          'offline_split_gpu_validation': {k: gpu.get(k) for k in (
            'state', 'phase', 'elapsed_s', 'frame_progress', 'frames_completed', 'gpu_parity_verified', 'failed_output_count',
            'model_sha256', 'cut_node_index', 'gpu_inference_verified', 'distinct_image_frames', 'policy', 'first_frame_boundary_max_abs_error',
            'max_abs_error_by_output', 'failure_counts_by_output', 'mean_ms', 'p50_ms', 'p95_ms', 'max_ms', 'paired_engine_fps',
            'split_frame_ms', 'split_stage_ms', 'diagnosis', 'error',
            'gpu_memory_summary', 'ssh_guard', 'cpu_runtime', 'engines')},
          'stateful_cpu_validation': {
            'state': str(stateful.get('state') or 'not_run'), 'phase': stateful.get('phase'),
            'elapsed_s': stateful.get('elapsed_s'), 'time_limit_s': stateful.get('time_limit_s'),
            'frame_progress': stateful.get('frame_progress'),
            'diagnosis_code': (stateful.get('diagnosis') or {}).get('diagnosis_code'),
            'error': str(stateful.get('error') or '')[:350],
            'frames_completed': stateful.get('frames_completed'), 'verified': stateful_verified,
            'cut_node_index': stateful.get('cut_node_index'), 'policy': stateful.get('policy'),
            'model_sha256': stateful.get('model_sha256'),
            'max_abs_error_by_output': stateful.get('max_abs_error_by_output'),
            'boundary_transport': stateful.get('boundary_transport'),
            'first_frame_boundary_max_abs_error': stateful.get('first_frame_boundary_max_abs_error'),
            'first_failed_output': next(iter(stateful.get('failed_outputs') or []), None),
            'performance_cpu_only_ms': stateful.get('performance_cpu_only_ms'),
            'peak_process_rss_bytes': stateful.get('peak_process_rss_bytes'),
            'execution_layout': stateful.get('execution_layout'),
            'memory_by_stage': stateful.get('memory_by_stage') or partial.get('cpu_memory_stages'),
            'maximum_tensor_buffers_bytes': stateful.get('maximum_tensor_buffers_bytes'),
            'maximum_controller_and_cpu_worker_rss_bytes_sampled': stateful.get('maximum_controller_and_cpu_worker_rss_bytes_sampled'),
            'reference_journal_bytes': stateful.get('reference_journal_bytes'),
            'gpu_inference_verified': False, 'vehicle_control_enabled': False},
          'error': str(report.get('error') or '')[:350],
          'minimum_memavailable_bytes': memory.get('minimum_memavailable_bytes'),
          'memory_samples_taken': memory.get('samples_taken'),
          'gpu_inference_verified': False, 'vehicle_control_enabled': False,
          'physical_hud_verified': False, 'camera_mapping_verified': False,
          'note': '합성 CPU 정확도 근거만 조회하며 실차/젯슨 GPU/HUD 출력은 검증하지 않습니다.'}


def n16_boundary_diagnosis_status(root):
  """Only bounded read-only fault-location evidence; never run ONNX/ORT."""
  root = Path(root)
  report = record(root / 'cache/nexo-n16-partition-boundary-diagnosis-result.json', 256 * 1024)
  memory = record(root / 'cache/nexo-n16-partition-boundary-diagnosis-memory.json', 1024 * 1024)
  state = str(report.get('state') or 'not_run')
  rows = []
  for case in (report.get('cases') or [])[:2]:
    if not isinstance(case, dict):
      continue
    groups = {}
    for group in ('reference_probe', 'left_boundary', 'right_using_true_boundary',
                  'full_split_chain'):
      section = case.get(group) if isinstance(case.get(group), dict) else {}
      metrics = section.get('metrics') if isinstance(section.get('metrics'), dict) else {}
      groups[group] = {
        'failed_outputs': (section.get('failed_outputs') or section.get('failed_tensors') or [])[:24],
        'metrics': {key: {'passed': value.get('passed') is True,
                          'outside_tolerance': value.get('outside_tolerance'),
                          'max_abs_error': value.get('max_abs_error'),
                          'p95_abs_error': value.get('p95_abs_error')}
                    for key, value in list(metrics.items())[:24] if isinstance(value, dict)},
      }
    rows.append({'case': case.get('case'), 'comparisons': groups})
  count = report.get('boundary_tensor_count')
  completed = state == 'boundary_diagnosis_complete' and type(count) is int and 1 <= count <= 48
  return {'ok': True, 'schema_version': 1, 'read_only': True,
          'state': state, 'phase': report.get('phase'),
          'diagnosis_completed': completed,
          'candidate_location': report.get('candidate_location') if completed else 'not_verified',
          'reference_probe_unchanged': report.get('reference_probe_unchanged') is True,
          'left_boundary_agrees': report.get('left_boundary_agrees') is True,
          'right_using_true_boundary_agrees': report.get('right_using_true_boundary_agrees') is True,
          'full_split_chain_agrees': report.get('full_split_chain_agrees') is True,
          'model_sha256': report.get('model_sha256'),
          'cut_node_index': report.get('cut_node_index'), 'boundary_tensor_count': count,
          'case_count': report.get('case_count'), 'cases': rows,
          'error': str(report.get('error') or '')[:350],
          'minimum_memavailable_bytes': memory.get('minimum_memavailable_bytes'),
          'memory_samples_taken': memory.get('samples_taken'),
          'gpu_inference_verified': False, 'vehicle_control_enabled': False,
          'physical_hud_verified': False, 'production_activation_allowed': False,
          'note': '모델 분할 오차 원인만 추적하며 정확도 통과 또는 실차 사용 승인을 의미하지 않습니다.'}


def build_failure_diagnosis(details):
  # The current classifier is embedded in the SSH payload, so even a legacy
  # sidecar/older runtime can be explained without modifying installed files.
  classifier = globals().get('classify_failure')
  if classifier is None:
    try:
      from openpilot.tools.jetson.trt_diagnostics import classify_failure as classifier
    except ImportError:
      return details.get('failure_diagnosis')
  messages = []
  for key in ('warning_error_tail', 'log_tail'):
    rows = details.get(key)
    if isinstance(rows, list):
      messages.extend(rows[-2200:])
  return classifier(details.get('error'), messages)


def experiment_logs(root):
  """Bounded read-only build evidence. No CUDA imports or arbitrary file walks."""
  report = record(root / 'cache/nexo-engine-experiments.json', 1024 * 1024)
  if not report:
    return {'ok': True, 'experiments': {'available': False, 'reason': 'not_run'}}
  stage = Path(str(report.get('stage_directory') or '')).resolve()
  if stage.parent != (root / 'cache').resolve() or not stage.name.startswith('nexo-experiment-'):
    return {'ok': False, 'error': 'Invalid experimental stage path; files not read'}
  logs = []
  candidate = report.get('candidate') if isinstance(report.get('candidate'), dict) else report
  if report.get('state') == 'running':
    candidate = record(stage / 'result.json', 1024 * 1024) or candidate
    if type(report.get('supervisor_pid')) is int:
      try:
        pid = report['supervisor_pid']
        same = (Path('/proc/sys/kernel/random/boot_id').read_text().strip() == report.get('boot_id')
                and Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19] == report.get('supervisor_start'))
      except (FileNotFoundError, ProcessLookupError, IndexError):
        same = False
      if not same:
        report.update(state='interrupted', error='시험 감독 프로세스 종료 또는 젯슨 재부팅')
  rows = list(candidate.get('trials') or [])
  current = candidate.get('current_trial')
  if report.get('state') in ('running', 'failed') and current and not any(row.get('name') == current for row in rows if isinstance(row, dict)):
    rows.append({'name': current, 'state': report['state']})
  selected = [row for row in rows[:12] if isinstance(row, dict) and row.get('state') in ('failed', 'running')]
  selected = sorted(selected, key=lambda row: row.get('name') not in ('native_fp16', 'native_strongly_typed', 'fp32_compute'))[:4]
  for row in selected:
    name = row.get('name')
    if not isinstance(name, str) or not re.fullmatch('[a-z0-9_]{1,40}', name):
      continue
    path = stage / name / 'experiment.build.json'
    if path.is_symlink() or path.parent.resolve().parent != stage:
      continue
    if not path.is_file():
      logs.append({'trial': name, 'state': 'awaiting_build_record'})
      continue
    try:
      detail = json.loads(_safe_text(path, 6 * 1024**2))
      verbose_tail = ''
      try:
        with (path.parent / 'experiment.trt.log').open('rb') as stream:
          stream.seek(0, 2)
          stream.seek(max(0, stream.tell() - 2048))
          verbose_tail = stream.read(2048).decode('utf-8', errors='replace')
      except OSError:
        pass
      evidence = {**detail, 'log_tail': [*(detail.get('log_tail') or []), {'message': verbose_tail}]}
      logs.append({'trial': name, 'state': detail.get('state'), 'workspace_bytes': detail.get('workspace_bytes'),
                   'available_bytes': detail.get('available_bytes'), 'failure_diagnosis': build_failure_diagnosis(evidence),
                   'verbose_log_path': detail.get('verbose_log_path'), 'full_log_truncated': detail.get('full_log_truncated'),
                   'verbose_file_tail': verbose_tail, 'build_memory': record(stage / name / 'build-memory.json'),
                   'warning_error_tail': [str(v.get('message', ''))[:800] for v in detail.get('warning_error_tail', [])[-6:]
                                          if isinstance(v, dict)],
                   'verbose_tail': [str(v.get('message', ''))[:400] for v in detail.get('log_tail', [])[-12:]
                                    if isinstance(v, dict)], 'bounded_excerpt': True})
    except (OSError, ValueError, TypeError, AttributeError) as error:
      logs.append({'trial': name, 'error': type(error).__name__})
  # A later timeout can leave successful trials only in the child snapshot.
  # Report completed measurements even when the whole matrix did not finish.
  summary_keys = ('name', 'state', 'error', 'measured_runs', 'synchronized_inference_ms', 'synthetic_fps',
                  'reference_scope', 'reference_unavailable', 'lead_comparison', 'plan_comparison', 'cleanup_error',
                  'validated_outputs', 'failed_phase', 'memory_before', 'memory_after_build', 'memory_after',
                  'build_memory', 'workspace_bytes', 'optimization_level', 'tactic_sources', 'failure_diagnosis')
  trials = [{key: row[key] for key in summary_keys if key in row} for row in rows[:12] if isinstance(row, dict)]
  response = {'ok': True, 'experiments': {'available': True, 'state': report.get('state'), 'current_trial': current,
          'stage_directory': str(stage),
          'native_gpu_verified': candidate.get('native_gpu_verified') is True, 'production_cache_published': False,
          'trials': trials, 'error': report.get('error') or candidate.get('error'),
          'model_sha256': candidate.get('model_sha256'),
          'failed_build_excerpts': logs, 'build_artifacts_preserved_in_stage': True,
          'note': '최대 4개 실패의 제한된 로그입니다. 실험 폴더의 VERBOSE 로그는 각 32MiB까지 보존하고 초과 시 잘림을 표시합니다. plan은 활성화하지 않습니다.'}}
  if current == 'fe_gelu_replay':
    # This helper also runs via SSH stdin, without the Jetson Python package.
    # Expose only bounded aggregate measurements. No input, plan or camera data.
    def replay_summary(value):
      summary = {}
      if isinstance(value, dict):
        for key in ('bit_exact', 'cuda_graph_captured'):
          if type(value.get(key)) is bool:
            summary[key] = value[key]
        for group in ('static', 'recurrent', 'raw_vs_replay', 'repeat_vs_replay', 'candidate_call_ms'):
          metrics = value.get(group)
          if isinstance(metrics, dict):
            summary[group] = {k: metrics[k] for k in ('frames', 'elements', 'different_values', 'max_abs_error',
                               'first_difference', 'samples', 'p95', 'maximum', 'at_least_50_ms')
                              if type(metrics.get(k)) in (int, float)}
      return summary
    response['experiments']['cpu_replay'] = replay_summary(candidate.get('cpu_replay'))
    for item, raw in zip(trials, (row for row in rows[:12] if isinstance(row, dict)), strict=True):
      if item.get('name') == current:
        item['gpu_replay'] = replay_summary(raw.get('gpu_replay'))
  while len(json.dumps(response, ensure_ascii=False).encode('utf-8')) > 60000 and logs:
    logs.pop()
    response['experiments']['excerpt_budget_truncated'] = True
  return response


def hydrogen_source(value):
  """Allowlist scalar evidence from a fresh receiver snapshot. Never export the frame."""
  probe = value.get('hydrogen_probe')
  if probe is None:
    return {'state': 'fresh_snapshot_without_probe'}
  if not isinstance(probe, dict) or type(probe.get('schema_version')) is not int or probe['schema_version'] != 1:
    return {'state': 'invalid_probe'}
  fields = ('car_state_fresh', 'car_state_gauge_valid', 'clu13_observed', 'can_4e2_bus1_observed')
  if (any(type(probe.get(k)) is not bool for k in fields)
      or any(probe.get(k) is not False for k in ('clu13_mapping_confirmed_for_nexo', 'can_4e2_mapping_confirmed_for_nexo'))):
    return {'state': 'invalid_probe'}
  safe = {k: probe[k] for k in fields}
  for flag, key, upper in (('car_state_gauge_valid', 'car_state_percent', 100),
                           ('clu13_observed', 'clu13_fuel_display_step_unverified', 31),
                           ('can_4e2_bus1_observed', 'can_4e2_bus1_byte4_raw_unverified', 100)):
    number = probe.get(key)
    if safe[flag] and (type(number) not in ((float, int) if flag == 'car_state_gauge_valid' else (int,))
                       or not 0 <= number <= upper or (flag == 'car_state_gauge_valid' and not safe['car_state_fresh'])):
      return {'state': 'invalid_probe'}
    safe[key] = number if safe[flag] else None
  return {'state': 'observed', 'probe': {**safe, 'schema_version': 1, 'clu13_mapping_confirmed_for_nexo': False,
                                         'can_4e2_mapping_confirmed_for_nexo': False}}


def hud_receipt(now=None, *, include_hydrogen=False):
  """Read only receipt/size metadata; never expose JPEG or snapshot contents."""
  clock_now = now is None
  result = {'hydrogen_source': {'state': 'snapshot_unavailable'}} if include_hydrogen else {}
  for path in (Path('/dev/shm/nexo-jetson/hud.json'), Path('/dev/shm/carrot-jetlink-hud.packet')):
    try:
      with path.open('rb') as source:
        raw = source.read(512 * 1024 + 1033)
      if len(raw) >= 512 * 1024 + 1033:
        continue
      if path.suffix == '.packet':
        received, = struct.unpack_from('<d', raw)
        value = json.loads(raw[8:])
      else:
        value = json.loads(raw)
        received = value['updated']
      checked = time.monotonic() if clock_now else now
      if value.get('version') != 1:
        continue
      if not 0 <= checked - received < .5:
        if include_hydrogen and result['hydrogen_source']['state'] == 'snapshot_unavailable':
          result['hydrogen_source'] = {'state': 'snapshot_not_fresh'}
        continue
      if include_hydrogen and result['hydrogen_source']['state'] != 'observed':
        result['hydrogen_source'] = {**hydrogen_source(value), 'receiver_file': path.name, 'age_s': checked - received}
      result['hud_rx_age_s'] = checked - received
      for name in ('road', 'wide', 'driver'):
        frame = value.get('cameras', {}).get(name) or {}
        if not frame or not 0 <= value['sent'] - frame['time'] < .3:
          continue
        frame_age = checked - received + value['sent'] - frame['time']
        if frame_age >= .5 or frame.get('width') != 384 or not 2 <= frame['height'] <= 384 or len(frame['jpeg']) > 44 * 1024:
          continue
        # A JPEG envelope can be observed without Pillow, but is never
        # equivalent to a successful image decode or usable camera pixels.
        try:
          encoded = base64.b64decode(frame['jpeg'], validate=True)
        except (ValueError, TypeError, base64.binascii.Error):
          result['decode_error'] = '수신 JPEG Base64 형식 오류'
          continue
        if not encoded.startswith(b'\xff\xd8\xff') or not encoded.endswith(b'\xff\xd9'):
          result['decode_error'] = '수신 JPEG 시작/종료 표식 오류'
          continue
        receipt = dict(result, camera_rx_age_s=frame_age, camera_rx_stream=name, image_envelope_ok=True)
        try:
          from PIL import Image
        except ImportError:
          return dict(receipt, decoded=False, decode_error='Pillow 없음 · JPEG 수신만 확인, 디코딩 미검증')
        try:
          with Image.open(io.BytesIO(encoded)) as image:
            if image.format != 'JPEG' or image.size != (384, frame['height']):
              continue
            image.load()
        except (ValueError, OSError):
          result['decode_error'] = '수신 JPEG 디코딩 실패'
          continue
        return dict(receipt, decoded=True)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, struct.error):
      continue
  return result


def plan_key_matches(stem, model_sha, version, device):
  if not isinstance(model_sha, str) or not re.fullmatch('[0-9a-f]{64}', model_sha):
    return False
  prefix = model_sha[:16] + '.trt'
  if not stem.startswith(prefix):
    return False
  if version is None and device is None:
    # Older sidecars only identified the model. This is file presence evidence.
    return stem == prefix or re.fullmatch(r'[0-9][A-Za-z0-9._-]*\.[A-Za-z0-9_-]+', stem[len(prefix):]) is not None
  if not (isinstance(version, str) and version and isinstance(device, str) and device):
    return False
  tag = re.sub(r'[^A-Za-z0-9._-]', '_', version + '.' + device)
  return stem == prefix + tag


def installed_model(root, *, hash_other_plans=True):
  current = (root / 'current').resolve()
  manifest = record(current / 'NEXO_RUNTIME.json')
  model = current / 'openpilot/selfdrive/modeld/models/driving_supercombo.onnx'
  sha = None
  try:
    digest = hashlib.sha256()
    with model.open('rb') as source:
      while chunk := source.read(1024 * 1024):
        digest.update(chunk)
    sha = digest.hexdigest()
  except OSError:
    pass
  spec = manifest.get('model') or {}
  engines, inventory, build_errors = [], [], []
  # Read-only, bounded explicit diagnostics; no hash walks in the HUD frame path.
  directory = root / 'cache/engines'
  metadata_files = sorted(directory.glob('*.json'),
                          key=lambda p: (not p.name.startswith(sha[:16]) if sha else True, p.name))[:32]
  for meta in metadata_files:
    if meta.name.endswith('.build.json'):
      try:
        with meta.open('rb') as source:
          details = json.loads(source.read(8 * 1024**2 + 1))
      except (OSError, ValueError):
        details = {}
      if isinstance(details, dict) and details.get('state') == 'failed':
        build_errors.append({'file': meta.name, 'state': 'failed',
                             'failure_diagnosis': build_failure_diagnosis(details),
                             'error': str(details.get('error', ''))[:1000],
                             'trt_version': details.get('trt_version'), 'device': details.get('device'),
                             'workspace_bytes': details.get('workspace_bytes'),
                             'available_bytes': details.get('available_bytes'),
                             'fp16': details.get('fp16'),
                             'optimization_level': details.get('optimization_level'),
                             'failed_phase': details.get('failed_phase'),
                             'elapsed_seconds': details.get('elapsed_seconds'),
                             'warning_error_tail': [str(item)[:600] for item in details.get('warning_error_tail', [])[-8:]]})
      continue
    details = record(meta)
    contract = details.get('spec') if isinstance(details.get('spec'), dict) else {}
    model_sha = contract.get('sha256')
    plan = meta.with_suffix('.plan')
    if not plan.is_file():
      continue
    # Carrot keys a plan by the model digest prefix and the backend tag.
    # Legacy sidecars may only carry the model spec; keep that evidence separate.
    version, device = details.get('trt_version'), details.get('device')
    key_matches = plan_key_matches(meta.stem, model_sha, version, device)
    current_key = bool(sha and model_sha == sha and key_matches)
    if current_key:
      engines.append(meta.stem)
    if len(inventory) >= 4:
      continue
    item = {'file': plan.name, 'model_sha256': model_sha,
            'matches_installed_onnx': bool(sha and model_sha == sha),
            'cache_key_matches_metadata': key_matches, 'trt_version': version, 'device': device,
            'plan_sha256': None, 'loadability_verified': False}
    try:
      item['plan_bytes'] = plan.stat().st_size
      if not hash_other_plans and not current_key:
        item['hash_status'] = 'skipped_unrelated_plan'
      elif item['plan_bytes'] <= 2 * 1024**3:
        digest = hashlib.sha256()
        with plan.open('rb') as source:
          while chunk := source.read(1024 * 1024):
            digest.update(chunk)
        item['plan_sha256'] = digest.hexdigest()
      else:
        item['hash_status'] = 'file_exceeds_2_gib_diagnostic_budget'
    except OSError as error:
      item['hash_error'] = str(error)[:200]
    inventory.append(item)
  # A fingerprint is provenance evidence, not proof that TensorRT can build.
  builder = current / 'carrot-server/third_party/jetlink/jetlink/server/backends/trt/build.py'
  builder_fingerprint = {'available': False, 'sha256': None, 'source': 'installed_runtime'}
  try:
    if builder.is_file() and not builder.is_symlink() and builder.stat().st_size < 1024 * 1024:
      builder_fingerprint.update(available=True, sha256=hashlib.sha256(builder.read_bytes()).hexdigest())
  except OSError:
    pass
  try:
    model_bytes = model.stat().st_size if model.is_file() else None
  except OSError:
    model_bytes = None
  versions = run(['dpkg-query', '-W', '-f=${Package} ${Version}\n', 'nvidia-l4t-core', 'libnvinfer10'])
  matrix = record(root / 'cache/nexo-engine-experiments.json', 1024 * 1024)
  compact = {key: matrix[key] for key in ('state', 'error', 'model_sha256', 'native_gpu_verified', 'production_cache_published',
                                          'current_trial') if key in matrix}
  if matrix:
    compact['trials'] = [{k: row[k] for k in ('name', 'state', 'measured_runs', 'synthetic_fps', 'synchronized_inference_ms') if k in row}
                         for row in (matrix.get('trials') or [])[:12] if isinstance(row, dict)]
  return {'onnx_sha256': sha, 'onnx_bytes': model_bytes, 'package_contract': spec,
          'matching_engine_files': engines, 'builder_fingerprint': builder_fingerprint,
          'installed_packages': versions['output'], 'package_runtime': manifest.get('runtime'),
          'engine_inventory': inventory, 'engine_build_errors': build_errors[-4:],
          'engine_preparation': record(root / 'cache/nexo-engine-preparation.json'),
          'engine_experiments': compact,
          'identity_note': 'Compare ONNX SHA to metadata model_sha256; plan_sha256 fingerprints different compiled bytes, not the ONNX.'}


def usb_role_policy():
  # The installed FUSB301 driver owns role negotiation; diagnostics never write it.
  base = Path('/sys/bus/i2c/devices/1-0025/fusb301')
  value = {}
  for name in ('fmode', 'fsw_trysnk'):
    try:
      text = (base / name).read_text().strip()
      if re.fullmatch(r'(?:SRC|SRC\+ACC|SNK|SNK\+ACC|DRP|DRP\+ACC)\(\d+\)|[01]', text):
        value[name] = text
    except OSError:
      pass
  return value


def run(args, timeout=3):
  result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
  return {'code': result.returncode, 'output': (result.stdout + result.stderr)[-16000:]}


def record(path, limit=65536):
  try:
    with Path(path).open('rb') as source:
      raw = source.read(limit + 1)
      value = json.loads(raw) if len(raw) <= limit else {}
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError):
    return {}



def read_hud_trace(path=Path('/dev/shm/nexo-jetson/hud-pipeline-trace.json')):
  """Read bounded HUD pipeline metadata, never raw camera or JPEG images."""
  path = Path(path)
  try:
    if path.is_symlink() or path.stat().st_size > 65536:
      return {'ok': False, 'error': 'HUD 추적 파일 형식 또는 크기를 확인할 수 없습니다.'}
    with path.open('rb') as source:
      raw = source.read(65537)
    if len(raw) > 65536:
      return {'ok': False, 'error': 'HUD 추적 파일 크기 초과'}
    value = json.loads(raw)
    if not isinstance(value, dict):
      return {'ok': False, 'error': 'HUD 추적 데이터가 JSON 객체가 아닙니다.'}
    updated = value.get('updated')
    now = time.monotonic()
    age = round(now - updated, 3) if type(updated) in (float, int) and 0 <= now - updated < 86400 else None
    return {'ok': True, 'hud_pipeline_trace': value, 'trace_age_s': age,
            'note': '읽기 전용 젯슨 HUD 파이프라인 관측입니다. 화면의 물리적 점등은 검증하지 않습니다.'}
  except (OSError, ValueError, UnicodeError) as error:
    return {'ok': False, 'error': f'HUD 추적 파일 확인 불가: {type(error).__name__}'}


# Bounded Jetson AI/HUD performance investigation. This helper is streamed to
# Jetson via SSH stdin, so it works even when the protected HUD image is old.
# No process signals, nvpmodel writes, CUDA calls, GC forcing, or network changes.
def _safe_text(path, limit=8192):
  try:
    with Path(path).open('rb') as stream:
      return stream.read(limit + 1).decode('utf-8', errors='replace')[:limit]
  except (OSError, ValueError):
    return ''


def _safe_number(value):
  try:
    number = float(value)
    return number if 0 <= number < 1e15 else None
  except (TypeError, ValueError, OverflowError):
    return None


def _cpu_counters():
  counters = {}
  for line in _safe_text('/proc/stat', 12288).splitlines():
    items = line.split()
    if not items or not re.fullmatch(r'cpu(?:\d+)?', items[0]):
      continue
    try:
      ticks = [int(v) for v in items[1:9]]
      counters[items[0]] = (sum(ticks), ticks[3] + ticks[4])
    except (ValueError, IndexError):
      continue
  return counters


def _cpu_usage(before, after):
  result = {}
  for name, (total, idle) in after.items():
    old = before.get(name)
    if old and total > old[0] and idle >= old[1]:
      result[name] = round(max(0., min(100., 100 * (1 - (idle - old[1]) / (total - old[0])))), 1)
  return result


def _main_pids(units):
  result = {}
  for name in ('carrot-jetlink.service', 'carrot-jetlink-hud.service', 'nexo-jetlink-server.service',
               'nexo-jetson-hud.service', 'nexo-jetson-host.service'):
    if name not in units or units[name].get('ActiveState') != 'active':
      continue
    try:
      raw = run(['systemctl', 'show', name, '--value', '-p', 'MainPID'], timeout=1.5)
      number = raw['output'].strip()
      if raw['code'] == 0 and number.isdecimal() and 1 < int(number) <= 4194304:
        result[name] = int(number)
    except (OSError, subprocess.SubprocessError):
      continue  # An unresponsive unit must not discard all other diagnostics.
  return result


def _proc_memory(pid):
  fields = {'VmRSS': 'rss_kb', 'VmHWM': 'peak_rss_kb', 'VmSwap': 'swap_kb',
            'RssAnon': 'anonymous_kb', 'RssFile': 'file_kb', 'RssShmem': 'shared_kb',
            'Threads': 'threads', 'voluntary_ctxt_switches': 'voluntary_context_switches',
            'nonvoluntary_ctxt_switches': 'involuntary_context_switches'}
  result = {}
  for line in _safe_text(f'/proc/{pid}/status', 16384).splitlines():
    key, _, value = line.partition(':')
    if key in fields:
      digits = value.strip().split()
      if digits and digits[0].isdecimal():
        result[fields[key]] = int(digits[0])
  for line in _safe_text(f'/proc/{pid}/smaps_rollup', 8192).splitlines():
    key, _, value = line.partition(':')
    if key in ('Pss', 'Private_Dirty', 'SwapPss'):
      parts = value.strip().split()
      if parts and parts[0].isdecimal():
        result[{'Pss': 'pss_kb', 'Private_Dirty': 'private_dirty_kb',
                'SwapPss': 'swap_pss_kb'}[key]] = int(parts[0])
  return result


def _thread_counters(pids):
  rows = {}
  for role, pid in list(pids.items())[:5]:
    for path in sorted(Path(f'/proc/{pid}/task').glob('[0-9]*'))[:48]:
      tid = int(path.name)
      parts = _safe_text(path / 'schedstat', 128).split()
      if len(parts) >= 2 and all(value.isdecimal() for value in parts[:2]):
        rows[(role, tid)] = (int(parts[0]), int(parts[1]))
  return rows


def _thread_usage(before, after, elapsed):
  rows = []
  if not 0.05 <= elapsed <= 3:
    return rows
  for (role, tid), (cpu, wait) in after.items():
    old = before.get((role, tid))
    if old is None or cpu < old[0] or wait < old[1]:
      continue
    rows.append({'service': role, 'tid': tid, 'cpu_pct_one_core': round((cpu-old[0]) / 1e7 / elapsed, 2),
                 'runqueue_wait_ms': round((wait-old[1])/1e6, 3),
                 'cpu_time_ms': round((cpu-old[0])/1e6, 3), 'interval_s': round(elapsed, 3)})
  rows.sort(key=lambda x: (x['runqueue_wait_ms'], x['cpu_pct_one_core']), reverse=True)
  return rows[:12]


def _gpu_evidence():
  clocks = []
  for path in sorted(Path('/sys/class/devfreq').glob('*'))[:80]:
    name = path.name.lower()
    if not any(word in name for word in ('gpu', 'ga10b', 'gv11b', '17000000', '57000000')):
      continue
    metrics = {}
    for key, filename in (('clock_mhz','cur_freq'), ('min_clock_mhz','min_freq'), ('max_clock_mhz','max_freq')):
      value = _safe_number(_safe_text(path / filename, 128).strip())
      metrics[key] = round(value / 1e6, 2) if value is not None else None
    value = _safe_number(_safe_text(path / 'device/load', 128).strip())
    metrics['load_pct'] = round(value / 10, 1) if value is not None and value <= 1000 else None
    clocks.append({'device': name[:90], **metrics})
    if len(clocks) >= 4:
      break
  base = Path('/sys/kernel/debug/bpmp/debug/clk/emc')
  emc = _safe_number(_safe_text(base / 'rate', 128).strip())
  return {'gpu': clocks, 'emc_clock_mhz': round(emc / 1e6, 2) if emc is not None else None,
          'gpu_available': bool(clocks), 'note': 'GPU 부하·EMC는 드라이버/권한이 허용한 경우만 기록합니다.'}


def _power_mode():
  """Report current and declared modes, without changing Jetson power settings."""
  try:
    value = run(['/usr/sbin/nvpmodel', '-q'], timeout=1)
    match = re.search(r'NV Power Mode:\s*([^\r\n]+)\s*\n\s*(\d+)', value['output'])
    result = {'mode': match[1].strip()[:72], 'id': int(match[2]), 'available': True} if match else {'available': False}
  except (OSError, subprocess.SubprocessError):
    result = {'available': False}
  declared = []
  for path in (Path('/etc/nvpmodel.conf'), Path('/etc/nvpmodel/nvpmodel.conf')):
    if path.is_symlink():
      continue
    for ident, name in re.findall(r'<\s*POWER_MODEL\s+ID\s*=\s*(\d+)\s+NAME\s*=\s*([A-Za-z0-9_+.-]+)\s*>',
                                  _safe_text(path, 65536), flags=re.I):
      item = {'id': int(ident), 'name': name[:64]}
      if item not in declared:
        declared.append(item)
    if declared:
      break
  result.update(declared_modes=declared[:24],
                maxn_super_declared=any(v['name'].upper() == 'MAXN_SUPER' for v in declared) if declared else None,
                maxn_super_verified=False, automatic_power_change=False,
                note='펌웨어 및 보드 호환성 확인 전에는 MAXN_SUPER를 설정하지 않습니다.')
  return result


def _meminfo():
  # Keep optional Tegra charges from the same read as MemAvailable, even
  # when no sub-second boot pair survives. Never count them as free RAM.
  allowed = ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree', 'Cached', 'SReclaimable',
             'AnonPages', 'Shmem', 'SUnreclaim', 'CmaFree', 'NvMapMemUsed')
  result, seen = {}, set()
  for line in _safe_text('/proc/meminfo', 8192).splitlines():
    key, _, value = line.partition(':')
    if key not in allowed:
      continue
    field = key.lower() + '_kb'
    if field in seen:
      result.pop(field, None)
      continue
    seen.add(field)
    bits = value.split()
    if len(bits) == 2 and bits[1] == 'kB' and re.fullmatch('[0-9]{1,20}', bits[0]):
      result[field] = int(bits[0])
  return result


def _python_gc():
  # Produced in a separate observer thread in the Jetson HUD renderer only.
  path = Path('/dev/shm/nexo-jetson/hud-python-gc.json')
  if path.is_symlink():
    return {'available': False, 'reason': 'untrusted_gc_path'}
  value = record(path)
  stamp, pid = value.get('updated'), value.get('pid')
  now = time.monotonic()
  if (type(pid) is not int or not 1 < pid <= 4194304 or
      type(stamp) not in (int, float) or not 0 <= now-stamp < 15 or
      not Path(f'/proc/{pid}').is_dir()):
    return {'available': False, 'reason': 'hud_gc_observer_unavailable_or_stale'}
  return {'available': True, 'age_s': round(now-stamp, 2), 'pid': pid,
          'generations': (value.get('generations') or [])[:3],
          'recent_max_pause_ms': value.get('recent_max_pause_ms'),
          'gc_pause_total_ms': value.get('gc_pause_total_ms'),
          'gc_enabled': value.get('gc_enabled') if type(value.get('gc_enabled')) is bool else None,
          'sample_interval_s': value.get('sample_interval_s'),
          'monitoring_only': True}


def _startup_pair(pair, stamp):
  if not isinstance(pair, list) or len(pair) != 2:
    return False
  for item in pair:
    if (not isinstance(item, list) or len(item) != 4 or type(item[0]) not in (int, float)
        or not 0 <= item[0] <= stamp or not all(type(kb) is int and 0 < kb <= 16 << 20 for kb in item[1:])
        or item[2] < item[1]):
      return False
  return pair[0][0] <= pair[1][0] and pair[0][2] <= pair[1][2]


def performance_sample(units, root, interval=.35):
  """Read-only on-demand CPU/GPU/memory/scheduler/GC + HUD evidence.

  Process/thread deltas use the SAME Jetson monotonic clock. No Linux
  device is modified. Missing samples are UNKNOWN, never fake zero.
  """
  interval = max(.2, min(.8, float(interval)))
  pids = _main_pids(units)
  gc = _python_gc()
  if gc.get('available') is True and gc['pid'] not in pids.values():
    pids['nexo-hud-renderer'] = gc['pid']
  cpu_before, thread_before, started = _cpu_counters(), _thread_counters(pids), time.monotonic()
  time.sleep(interval)
  counters_at = time.monotonic()
  elapsed = counters_at - started
  cpu_after, thread_after = _cpu_counters(), _thread_counters(pids)
  processes = [{'service': service, 'pid': pid, **_proc_memory(pid)}
               for service, pid in pids.items()]
  hud_trace = read_hud_trace()
  trace = hud_trace.get('hud_pipeline_trace') or {} if hud_trace.get('ok') else {}
  hud = {key: trace.get(key) for key in (
      'input_mode', 'input_reason', 'input_age_s', 'encoded_age_s',
      'panel_write_age_s', 'panel_gap_count', 'panel_gap_max_s',
      'encoder_sent_count', 'encoder_expired_count', 'waiting_episodes',
      'waiting_max_s', 'panel_gap_threshold_s', 'gear_missing_count',
      'gear_missing_max_s', 'gear_scene_changes', 'clock_generation') if key in trace}
  panel = record(Path('/dev/shm/nexo-jetson/hud-status.json'))
  stamp = panel.get('updated')
  if type(stamp) in (int, float) and 0 <= time.monotonic() - stamp < 3:
    if type(panel.get('pid')) is int and panel['pid'] == pids.get('nexo-hud-renderer'):
      for key in ('start_assets', 'start_font'):
        if _startup_pair(panel.get(key), stamp):
          hud[key] = panel[key]
      converted, copy_ms = panel.get('start_font_r8'), panel.get('start_font_copy_ms')
      if type(converted) is int and converted in (0, 1) and type(copy_ms) in (int, float) and 0 <= copy_ms < 60000:
        hud.update(start_font_r8=converted, start_font_copy_ms=copy_ms)
        rows = panel.get('start_font_rows')
        if converted and type(rows) is int and rows in (2048, 4096):
          hud['start_font_rows'] = rows
      for key in ('start_trim_before_kb', 'start_trim_after_kb', 'start_trim_return', 'start_trim_ms'):
        value = panel.get(key)
        if type(value) in (int, float) and 0 <= value <= 16 << 20:
          hud[key] = value
    for key in ('render_ms', 'panel_send_ms', 'encoder_wait_ms'):
      value = panel.get(key)
      if type(value) in (int, float) and 0 <= value < 10000:
        hud[key] = value
  control = control_state(root)
  engine = control.get('engine', {})
  clocks, mode = _gpu_evidence(), _power_mode()
  # Timestamp the memory sample after any slow hardware or power queries.
  sampled = time.monotonic()
  memory = _meminfo()
  # Match performance_history._service_fields' 250 ms alignment limit.
  # Bound the renderer read from before the process scan, without rounding.
  if not 0 <= sampled - counters_at <= .25:
    processes = [row for row in processes if row['service'] != 'nexo-hud-renderer']
  # The trace was read before the queries. A future/invalid timestamp at
  # that read cannot become valid merely because sampling took a while.
  updated = trace.get('updated')
  trace_age = None
  if (hud_trace.get('trace_age_s') is not None and type(updated) in (int, float)
      and 0 <= sampled - updated < 86400):
    trace_age = round(sampled - updated, 3)
  return {'ok': True, 'performance': {
    'schema_version': 1, 'read_only': True,
    'sample_monotonic': round(sampled, 3), 'interval_s': round(elapsed, 3),
    'cpu_busy_pct': _cpu_usage(cpu_before, cpu_after),
    'clocks': clocks, 'power_mode': mode,
    'memory': memory, 'processes': processes,
    'server_scheduler_threads': _thread_usage(thread_before, thread_after, elapsed),
    'scheduler_observation_available': bool(thread_after),
    'hud_python_gc': gc, 'hud_pipeline': hud, 'hud_trace_age_s': trace_age,
    'engine': {key: engine[key] for key in ('state','detail') if key in engine},
    'limitations': [
      'A short CPU/scheduler sample cannot establish the cause of a specific historical frame stall.',
      'GPU load and clocks require readable Jetson driver interfaces.',
      'GC observations cover only the Jetson HUD Python renderer, not native TensorRT/CUDA pauses.',
      'Reported panel writes do not verify physical screen illumination.',
      'Jetson model readiness does not prove external driving inference without fresh comma modeld evidence.',
    ],
  }}



def read_performance_history(path=Path('/dev/shm/nexo-jetson/performance-history.json')):
  """Streamed read-only SSH helper; works even with an older Jetson image."""
  try:
    if path.is_symlink() or path.stat().st_size > 65536:
      raise ValueError('unsafe history')
    value = json.loads(_safe_text(path, 65536))
    if value.get('schema_version') != 1 or value.get('read_only') is not True:
      raise ValueError('unknown history')
    stamp = value.get('updated')
    delta = time.monotonic() - stamp if type(stamp) in (int, float) else None
    fields = ('jetson_mono_s', 'jetson_unix_s', 'cpu_busy_pct', 'gpu_clock_mhz',
              'gpu_load_pct', 'power_mode', 'memavailable_kb', 'max_runqueue_wait_ms',
              'panel_gap_count', 'panel_gap_delta', 'panel_gap_max_s',
              'encoder_expired_count', 'hud_trace_age_s', 'engine_state',
              'renderer_pid', 'renderer_pss_kb', 'renderer_private_dirty_kb', 'renderer_anonymous_kb',
              'hud_gap_observed_in_interval', 'anonpages_kb', 'sunreclaim_kb', 'shmem_kb',
              'hud_anon_kb', 'boot_anon_kb', 'xorg_anon_kb', 'link_anon_kb',
              'hud_total_rss_kb', 'boot_total_rss_kb', 'xorg_total_rss_kb', 'link_total_rss_kb')
    role_fields = tuple(f'hud_{role}_{key}' for role in ('renderer', 'encoder') for key in ('pid', 'ticks', 'anon_kb', 'file_kb'))
    counter_fields = ('cmafree_kb', 'nvmapmemused_kb', 'memfree_kb', 'active(file)_kb', 'inactive(file)_kb', 'sreclaimable_kb', *role_fields)
    def counter_values(row):
      return {k: row[k] for k in counter_fields if type(row.get(k)) is int and 0 <= row[k] <= 16 << 20}
    rows = value.get('samples', [])
    # Discarding an invalid middle row would turn separated readings into
    # an apparent consecutive pair for both memory and HUD counters.
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows[-48:]):
      raise ValueError('malformed performance history')
    samples = [{**{k: row[k] for k in fields if k in row}, **counter_values(row)} for row in rows[-48:]]
    # Optional boot samples are independent of the main timeline and cannot
    # contribute to the admission streak. Expose only bounded numeric fields.
    boot_fields = ('jetson_mono_s', *(k for k in fields if k.endswith('_kb')))
    def clean_pair(pair):
      if isinstance(pair, list) and len(pair) == 2 and all(isinstance(row, dict) for row in pair):
        return [{**{k: v for k, v in row.items() if k in boot_fields and type(v) in (int, float) and 0 <= v <= 16 << 20},
                 **counter_values(row)} for row in pair]
      return None
    peaks = value.get('boot_peaks')
    boot_peaks = {k: clean_pair(peaks.get(k)) for k in ('before', 'after')} if isinstance(peaks, dict) else {}
    corr = value.get('correlation') or {}
    return {'ok': True, 'history': {'available': True,
            'fresh': delta is not None and 0 <= delta < 20,
            'age_s': round(delta, 2) if delta is not None else None,
            'read_only': True, 'samples': samples, 'boot_pair': clean_pair(value.get('boot_pair')), 'boot_peaks': boot_peaks,
            'correlation': {k: corr[k] for k in ('gap_samples', 'gap_with_high_cpu',
              'gap_with_scheduler_wait', 'causation_proven', 'note') if k in corr},
            'note': '젯슨 로컬 시계의 기록이며 콤마4 시간과 직접 비교할 수 없습니다.'}}
  except (OSError, ValueError, TypeError):
    return {'ok': True, 'history': {'available': False, 'reason': 'observer_missing_or_invalid'}}


def services():
  found = {}
  for unit in SERVICES:
    result = run(['systemctl', 'show', unit, '-p', 'LoadState', '-p', 'ActiveState', '-p', 'SubState',
                  '-p', 'UnitFileState', '-p', 'WorkingDirectory', '-p', 'ExecStart'])
    values = dict(line.split('=', 1) for line in result['output'].splitlines() if '=' in line)
    if values.get('LoadState') == 'loaded':
      # ExecStart is used internally to find the runtime, not exposed as settings/secrets.
      found[unit] = values
  return found


def root_for(units):
  native = units.get('nexo-jetlink-server.service', {})
  if native.get('ActiveState') == 'active' and native.get('WorkingDirectory'):
    return Path(native['WorkingDirectory']).resolve()
  directory = units.get('carrot-jetlink.service', {}).get('WorkingDirectory', '')
  if directory:
    root = Path(directory).resolve()
    # Runtime layout from Windows image; versioned runtime sits below current.
    for parent in (root, *root.parents):
      if (parent / 'cache').is_dir() and (parent / 'updates').is_dir():
        return parent
  return Path('/opt/carrot-jetlink')


def control_state(root):
  result = {}
  path = root / 'control.sock'
  if not path.exists():
    return result
  try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
      sock.settimeout(.5)
      sock.connect(str(path))
      pending = b''
      deadline = time.monotonic() + 1
      while time.monotonic() < deadline and len(pending) < 65536:
        raw = sock.recv(8192)
        if not raw:
          break
        pending += raw
        while b'\n' in pending:
          line, pending = pending.split(b'\n', 1)
          event = json.loads(line)
          if event.get('event') in ('server', 'link', 'engine'):
            result[event['event']] = {k: v for k, v in event.items() if k not in ('event', 't')}
        if all(key in result for key in ('server', 'link', 'engine')):
          break
  except (OSError, ValueError):
    pass
  return result


def usb_devices():
  for device in Path('/sys/bus/usb/devices').glob('*'):
    try:
      if (device / 'idVendor').read_text().strip() != '1209' or (device / 'idProduct').read_text().strip() != '0001':
        continue
      speed = float((device / 'speed').read_text())
      return {'usb_connected': True, 'usb3': speed >= 5000, 'usb_speed': f'{speed:g} Mbps'}
    except (OSError, ValueError):
      pass
  return {'usb_connected': False, 'usb3': None, 'usb_speed': '미연결'}


def latest_carrot(root, units):
  import urllib.request
  # Only inspect metadata. Download/stage/activation functions are never called.
  with urllib.request.urlopen(MANIFEST_URL, timeout=3) as response:
    if response.url != MANIFEST_URL:
      raise ValueError('unexpected manifest redirect')
    raw = response.read(256 * 1024 + 1)
  if len(raw) > 256 * 1024:
    raise ValueError('manifest exceeded size limit')
  manifest = json.loads(raw)
  source = manifest.get('source_commit')
  if manifest.get('format') != 1 or not isinstance(source, str) or not re.fullmatch('[0-9a-f]{40}', source):
    raise ValueError('invalid update manifest identity')
  verified = False
  verification_error = ''
  try:
    import base64
    from Crypto.PublicKey import ECC
    from Crypto.Signature import eddsa
    cwd = Path(units.get('carrot-jetlink.service', {}).get('WorkingDirectory', str(root)))
    key_path = next(p for p in (cwd / 'tools/jetlink/release-signing-public.pem',
                                root / 'current/tools/jetlink/release-signing-public.pem') if p.is_file())
    key = ECC.import_key(key_path.read_text())
    payload = json.dumps({k: v for k, v in manifest.items() if k != 'signature'}, sort_keys=True, separators=(',', ':')).encode()
    eddsa.new(key, 'rfc8032').verify(payload, base64.b64decode(manifest['signature'], validate=True))
    verified = True
  except (ImportError, OSError, ValueError, KeyError, StopIteration) as error:
    verification_error = f'{type(error).__name__}: {error}'[:240]
  installed = (root / 'current').resolve().name
  return {'source_commit': source, 'signature_verified': verified, 'verification_error': verification_error,
          'available': source != installed if verified and re.fullmatch('[0-9a-f]{40}', installed) else None,
          'applied': False}


def installed_source_commit(root):
  """Normalize the protected nexo-<SHA> release and its SOURCE_COMMIT marker."""
  try:
    value = (root / 'current/SOURCE_COMMIT').read_text(encoding='utf-8').strip()
    if re.fullmatch('[0-9a-f]{40}', value):
      return value
  except OSError:
    pass
  name = (root / 'current').resolve().name
  if name.startswith('nexo-'):
    name = name[5:]
  return name if re.fullmatch('[0-9a-f]{40}', name) else ''


def collect(units, root):
  now = time.monotonic()
  files = {}
  for name, path in (
    ('health', '/dev/shm/carrot-jetlink-health.json'),
    ('network', '/dev/shm/carrot-jetlink-network-status.json'),
    ('display', '/dev/shm/nexo-jetson/status.json'),
    ('video', '/dev/shm/nexo-jetson/video-input.json'),
    ('yolo', '/dev/shm/nexo-jetson/yolo.json'),
    ('direct', '/tmp/nexo-yolo-direct-status.json'),
  ):
    value = record(path)
    stamp = value.get('updated')
    if name == 'direct':
      # Legacy worker stores wall time on Jetson. Compare only with that host's clock.
      stamp = value.get('updated_ts')
      current = time.time()  # noqa: TID251
    else:
      current = now
    if isinstance(stamp, (int, float)) and 0 <= current - stamp < 5:
      files[name] = value
  control = control_state(root)
  frame = files.get('direct', {})
  if frame:
    frame_stamp = frame.get('last_frame_ts')
    yolo_stamp = frame.get('last_yolo_ts')
    frame_recent = isinstance(frame_stamp, (int, float)) and 0 <= time.time() - frame_stamp < 3  # noqa: TID251
    yolo_recent = isinstance(yolo_stamp, (int, float)) and 0 <= time.time() - yolo_stamp < 3  # noqa: TID251
  else:
    frame_recent = None
    yolo_recent = True if 'yolo' in files else None
  engine = control.get('engine', {})
  link = control.get('link', {})
  summary = {'magic': 'NEXO_JETSON_STATUS', 'host': socket.gethostname(),
             'service_active': (units['carrot-jetlink.service'].get('ActiveState') == 'active'
                                if 'carrot-jetlink.service' in units else None),
             'comma_connected': link.get('state') == 'connected' if link else None,
             'camera_frame_seen': frame_recent, 'model_active': yolo_recent,
             'model_ready': engine.get('state') == 'ready' if engine else None,
             'last_error': engine.get('detail', '') if engine.get('state') == 'failed' else '',
             'pipeline': 'SSH 관리 · ' + ', '.join(units), **usb_devices(), **hud_receipt(include_hydrogen=True)}
  version = installed_source_commit(root)
  if version:
    summary['jetson_version'] = version
  health = files.get('health', {})
  if health:
    summary['host_telemetry'] = {'carrot_health': dict(health, age_s=now - health['updated'])}
  return {'summary': summary, 'services': {unit: {k: v for k, v in info.items() if k in ('ActiveState', 'SubState', 'UnitFileState')}
                       for unit, info in units.items()},
          'runtime': str(root), 'control': control, 'telemetry': files,
          'model_cache': record(root / 'cache/last-loaded.json'), 'usb_role_policy': usb_role_policy(),
          'update': record(root / 'updates/status.json'), 'sleep': '수동 확인 필요 · 전원 정책 변경 없음'}


def inference_readiness(root):
  """Passive preflight only. Never install, rebuild, switch USB, or enable driving AI."""
  install = record(root / 'updates/nexo-install-status.json')
  ncm_config = record(root / 'updates/nexo-ncm.json')
  ncm_live = record('/run/nexo-ncm-status.json')
  model = installed_model(root, hash_other_plans=False)
  remembered = record(root / 'cache/last-loaded.json')
  sha = model.get('onnx_sha256')
  package = model.get('package_contract') or {}
  old_sha = remembered.get('sha256')
  plan_files = model.get('matching_engine_files') or []
  display_only = install.get('display_only') is True and ncm_config.get('display_only') is True
  stamp = ncm_live.get('updated')
  delta = time.monotonic() - stamp if type(stamp) in (int, float) else None
  ncm_ready = ncm_live.get('state') == 'ready' and delta is not None and 0 <= delta < 30
  try:
    free_bytes = shutil.disk_usage(root).free
  except OSError:
    free_bytes = None
  blockers = []
  if display_only or install.get('state') != 'installed':
    blockers.append('HUD_ONLY_RUNTIME' if display_only else 'AI_INSTALL_NOT_VERIFIED')
  if not sha or sha != package.get('sha256') or sha != ncm_config.get('model_sha256'):
    blockers.append('MODEL_CONTRACT_UNVERIFIED')
  if not plan_files:
    blockers.append('CURRENT_TRT_ENGINE_NOT_BUILT')
  if not ncm_ready:
    blockers.append('USB_NCM_NOT_FRESH_READY')
  if free_bytes is None or free_bytes < 4 * 1024**3:
    blockers.append('FREE_SPACE_BELOW_OR_UNKNOWN')
  if (root / 'updates/nexo-install-transaction.json').exists():
    blockers.append('INTERRUPTED_INSTALL_RECOVERY_REQUIRED')
  preparation = model.get('engine_preparation') or {}
  experiments = model.get('engine_experiments') or {}
  native_verified = (bool(sha) and experiments.get('model_sha256') == sha
                     and experiments.get('state') == 'experiment_complete' and experiments.get('native_gpu_verified') is True)
  preparation_verified = (preparation.get('state') == 'engine_ready' and preparation.get('synthetic_inference') is True
                          and preparation.get('model_sha256') == sha and bool(sha)
                          and any(item.get('cache_key_matches_metadata') is True and item.get('matches_installed_onnx') is True
                                  and item.get('file') == preparation.get('engine_name')
                                  and item.get('plan_sha256') == preparation.get('engine_sha256')
                                  and bool(item.get('plan_sha256')) for item in model.get('engine_inventory', [])))
  configured = ncm_config.get('interface')
  observed = ncm_live.get('interface') if ncm_ready else None
  renamed = bool(configured and observed and configured != observed)
  return {'ok': True, 'inference_readiness': {
    'schema_version': 1, 'read_only': True, 'activation_performed': False,
    'engine_build_performed': False, 'vehicle_inference_verified': False,
    'engine_build_verified': preparation_verified, 'synthetic_inference_verified': preparation_verified,
    'install_state': str(install.get('state') or 'unknown')[:80],
    'display_only_installed': display_only,
    'installed_sha256': sha, 'package_model_matches': bool(sha and sha == package.get('sha256')),
    'model_file_ready': bool(sha and sha == package.get('sha256') and sha == ncm_config.get('model_sha256')),
    'ncm_model_matches': bool(sha and sha == ncm_config.get('model_sha256')),
    'last_loaded_sha256': old_sha if isinstance(old_sha, str) and re.fullmatch('[0-9a-f]{64}', old_sha) else None,
    'old_cache_expected_in_hud_only': bool(display_only and old_sha and old_sha != sha),
    'matching_engine_files': list(plan_files)[:8], 'engine_file_present': bool(plan_files),
    'engine_inventory': model.get('engine_inventory', []),
    'engine_build_errors': model.get('engine_build_errors', []),
    'onnx_bytes': model.get('onnx_bytes'),
    'package_runtime': model.get('package_runtime'),
    'installed_packages': model.get('installed_packages'),
    'builder_fingerprint': model.get('builder_fingerprint'),
    'engine_preparation': model.get('engine_preparation', {}),
    'engine_experiments': experiments,
    'native_gpu_experiment_verified': native_verified,
    'ncm_fresh_ready': ncm_ready, 'configured_ncm_interface': configured,
    'observed_ncm_interface': observed,
    'ncm_interface_auto_recovered': renamed and ncm_ready,
    'free_bytes': free_bytes, 'min_free_bytes': 4 * 1024**3,
    'blockers': blockers,
    'note': ('HUD 전용 설치는 기존 TensorRT 캐시를 의도적으로 보존합니다. '
             'AI 설치는 Offroad에서 별도로 검증해야 하며 이 진단은 HUD, 모델, 차량 제어를 변경하지 않습니다.')}}


def handle(action):
  if action not in ACTIONS and action not in ('start_engine_experiment', 'comma_ssh_preflight', 'comma_ssh_host_preview', 'comma_ssh_host_enroll'):
    raise ValueError('unsupported management action')
  if not Path('/etc/nv_tegra_release').is_file():
    raise ValueError('SSH target is not a Jetson; operation refused')
  if action in ('start_engine_experiment', 'comma_ssh_preflight', 'comma_ssh_host_preview', 'comma_ssh_host_enroll'):
    expected_confirmation = '--confirmed-readonly' if action in ('comma_ssh_preflight', 'comma_ssh_host_preview') else '--confirmed-offroad'
    if len(sys.argv) < 4 or sys.argv[2] != expected_confirmation or not re.fullmatch('[a-z_][a-z0-9_-]{0,31}', sys.argv[3]):
      raise ValueError('명시적인 Offroad 시험 시작과 기존 콤마 SSH 계정이 필요합니다.')
    root = Path('/opt/carrot-jetlink')
    preflight = action in ('comma_ssh_preflight', 'comma_ssh_host_preview', 'comma_ssh_host_enroll')
    script = root / 'current/openpilot/tools/jetson' / ('ssh_preflight.py' if preflight else 'prepare_engine.py')
    if not script.is_file():
      return {'ok': False, 'error': '젯슨 HUD 패키지 업데이트 후 SSH 사전검사를 실행하세요.', 'code': 'RUNTIME_UPDATE_REQUIRED'}
    command = [str(root / 'venv/bin/python'), str(script)]
    if preflight:
      command += ['--target', sys.argv[3] + '@192.168.100.127']
      if action == 'comma_ssh_host_preview':
        command.append('--host-key-preview')
      elif action == 'comma_ssh_host_enroll':
        if len(sys.argv) != 5 or not re.fullmatch(r'SHA256:[A-Za-z0-9+/]{43}', sys.argv[4]):
          raise ValueError('콤마4에서 별도로 확인한 호스트 공개키 SHA256 지문이 필요합니다.')
        command += ['--host-key-enroll', sys.argv[4]]
    else:
      command += ['--experiment', '--detach', '--samples', '20', '--comma-ssh', sys.argv[3] + '@192.168.100.127']
    extras = [] if action == 'comma_ssh_host_enroll' else list(sys.argv[4:])
    if action == 'comma_ssh_host_preview' and extras:
      raise ValueError('호스트키 미리보기에는 추가 인자가 허용되지 않습니다.')
    short_n16 = False
    if extras and extras[0] != '--identity-file':
      name = extras.pop(0)
      if preflight or not re.fullmatch('[a-z][a-z0-9_]{0,39}', name):
        raise ValueError('잘못된 시험 이름')
      if name in N16_SHORT_TRIALS:
        short_n16 = True
        command = [str(root / 'venv/bin/python'), '-m', 'openpilot.tools.jetson.nexo_n16_trt_trial',
                   '--comma-ssh', sys.argv[3] + '@192.168.100.127', '--partition-gpu-parity', '--partition-cut', '360',
                   *([] if name in ('n16_conv_isolated', 'n16_conv_mixed', 'n16_layernorm') else ['--carrot-builder-profile']), '--detach-short', '--gpu-trace-left', *N16_SHORT_TRIALS[name]]
      else:
        command += ['--trial', name]
    if extras:
      if len(extras) != 2 or extras[0] != '--identity-file' or not re.fullmatch('/[A-Za-z0-9_./@:+-]{1,239}', extras[1]) or '..' in Path(extras[1]).parts:
        raise ValueError('기존 개인키의 절대 경로만 지정하세요.')
      command += extras
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=90 if short_n16 else 25 if action == 'comma_ssh_host_enroll' else 15,
                            **({'cwd': root / 'current'} if short_n16 else {}))
    try:
      value = json.loads(result.stdout)
    except ValueError:
      if short_n16 and result.returncode:
        # Offline CLI checks can fail before a new receipt exists.
        lines = result.stderr.strip().splitlines()
        return {'ok': False, 'error': (lines[-1][:350] if lines else 'N16 preflight failed')}
      return {'ok': False, 'error': '젯슨 사전검사 응답 형식 오류', 'code': 'REMOTE_RESPONSE_INVALID'}
    if result.returncode:
      detail = value.get('ssh_preflight') or (value if preflight else {})
      return {'ok': False, 'error': value.get('error') or detail.get('recommendation') or '시험 시작 실패',
              'ssh_preflight': detail, 'code': detail.get('code')}
    return ({'ok': True, 'ssh_preflight': value} if action == 'comma_ssh_preflight' else
            {'ok': True, 'host_key': value} if preflight else {'ok': True, 'experiment': value})
  if action == 'offroad_system_status':
    return offroad_system_status(Path('/opt/carrot-jetlink'))
  if action == 'carrot_catalog_status':
    return carrot_catalog_status(Path('/opt/carrot-jetlink'))
  if action == 'n16_trial_status':
    return n16_trial_status(Path('/opt/carrot-jetlink'))
  if action == 'n16_partition_parity_status':
    return n16_partition_parity_status(Path('/opt/carrot-jetlink'))
  if action == 'n16_boundary_diagnosis_status':
    return n16_boundary_diagnosis_status(Path('/opt/carrot-jetlink'))
  if action == 'ssh_diagnostics':
    root = Path('/opt/carrot-jetlink')
    reverse = record(root / 'cache/nexo-comma-ssh-preflight.json')
    age = time.monotonic() - reverse.get('checked_monotonic', -1e9)
    try:
      fresh = reverse.get('boot_id') == Path('/proc/sys/kernel/random/boot_id').read_text().strip() and 0 <= age < 60
    except OSError:
      fresh = False
    return {'ok': True, 'jetson_to_comma': reverse, 'reverse_result_fresh': fresh,
            'reverse_age_s': round(age, 2) if age >= 0 and reverse else None,
            'note': '키 내용·비밀번호는 수집하지 않습니다. 역방향은 별도 인증이며 이전 결과와 현재 검증을 구분합니다.'}
  if action == 'performance_history':
    # The local observer already sampled the host. Do not spawn systemctl for
    # a management-screen poll of this bounded, read-only cached record.
    return read_performance_history()
  units = services()
  if not units and action not in ('model', 'video_test', 'hud_trace', 'performance', 'performance_history',
                                 'inference_readiness', 'engine_experiments', 'engine_candidates'):
    raise ValueError('supported Jetson service not installed')
  root = root_for(units)
  if action == 'engine_experiments':
    return experiment_logs(root)
  if action == 'engine_candidates':
    return candidate_logs(root)
  if action == 'hud_trace':
    return read_hud_trace()
  if action == 'performance':
    return performance_sample(units, root)
  if action == 'inference_readiness':
    return inference_readiness(root)
  if action in ('restart', 'reconnect'):
    if '--confirmed-offroad' not in sys.argv:
      raise ValueError('parked confirmation required')
    # Restart the running owners; preserve enablement, cache and host configuration.
    selected = [unit for unit, info in units.items() if info.get('ActiveState') == 'active']
    if not selected:
      selected = [next(iter(units))]
    result = run(['sudo', '-n', 'systemctl', 'restart', *selected], timeout=8)
    if result['code'] != 0:
      raise RuntimeError(result['output'] or 'service restart failed (sudo permission required)')
    return {'ok': True, 'restarted': selected, 'status': collect(services(), root)}
  if action == 'logs':
    command = ['journalctl', '--no-pager', '-n', '100', '-o', 'short-iso',
               *[arg for unit in units for arg in ('-u', unit)]]
    result = run(command)
    # Some protected images deny journal access to the jetlink user.
    # Retry READ ONLY through passwordless sudo without a prompt.
    if result['code'] != 0:
      elevated = run(['sudo', '-n', *command], timeout=4)
      if elevated['code'] == 0:
        result = elevated
    lines = result['output'].splitlines()
    sanitized = ['[민감 정보 포함 행 숨김]' if re.search(r'password|passwd|psk|secret|token|authorization', line, re.I) else line
                 for line in lines]
    return {'ok': result['code'] == 0, 'logs': '\n'.join(sanitized)}
  if action == 'check_update':
    # Read-only comparison: stock Carrot's signed updater is never run here.
    value = {'installed': str((root / 'current').resolve()), 'staged': record(root / 'updates/status.json'),
             'pending': bool((root / 'updates/pending.json').exists()), 'applied': False,
             'note': '현재 설치·대기 업데이트 상태입니다. 업데이트 적용은 이 메뉴에서 실행하지 않습니다.'}
    if 'jetlink-server.service' in units:
      value['latest'] = run(['jetlink', 'update', '--check'], timeout=4)
    elif 'carrot-jetlink.service' in units:
      try:
        value['latest'] = latest_carrot(root, units)
      except (OSError, ValueError) as error:
        value['latest'] = {'available': None, 'error': str(error)[:240], 'applied': False}
    return {'ok': True, 'update': value}
  if action == 'video_test':
    first = hud_receipt()
    latest = first
    deadline = time.monotonic() + 2
    while not latest.get('decoded') and time.monotonic() < deadline:
      time.sleep(.12)
      latest = hud_receipt()
    seen = latest.get('decoded') is True
    jpeg_observed = any(item.get('image_envelope_ok') is True for item in (first, latest))
    note = ('최근 JPEG 수신 및 디코딩 확인' if seen else
            'JPEG 데이터 수신 확인 · Pillow 없음 또는 디코딩 실패로 영상 검증은 미완료' if jpeg_observed else
            '2초 관찰에서 최근 JPEG 수신을 확인하지 못했습니다.')
    return {'ok': True, 'video_received': seen, 'image_envelope_ok': jpeg_observed,
            'decoded': seen, 'before': first, 'after': latest,
            'decode_error': latest.get('decode_error') or first.get('decode_error'), 'note': note}
  first = collect(units, root)
  if action == 'model':
    return {'ok': True, 'installed_model': installed_model(root), 'services': first['services'],
            'engine': first['control'].get('engine'), 'link': first['control'].get('link')}
  if action == 'settings':
    # Deliberately omit Wi-Fi profiles, environment files, passwords and SSH keys.
    first['settings'] = {'transport': 'USB host', 'runtime': str(root),
                         'protected_storage': Path('/etc/carrot-jetlink-protected.json').exists(),
                         'service_auto_start': {u: v.get('UnitFileState', 'unknown') for u, v in units.items()}}
  return {'ok': True, 'status': first}


def encode_diagnostic(action, result):
  def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
  raw = encode(result)
  if action not in ('carrot_catalog_status', 'offroad_system_status') or len(raw.encode()) < 256 * 1024:
    return raw
  # Long-running installations accumulate many unrelated trials. Preserve
  # identities and outcomes; the full per-trial records stay on DATA.
  value = dict(result, omitted_details=['large_research_details'])
  if action == 'carrot_catalog_status':
    value['recorded_trials'] = {key: {k: v for k, v in row.items()
        if k in ('state', 'phase', 'model_sha256', 'frames_completed', 'gpu_inference_verified',
                 'gpu_parity_verified', 'engine_build_attempted') and not isinstance(v, (list, dict))}
        for key, row in result.get('recorded_trials', {}).items() if isinstance(row, dict)}
  else:
    value.pop('comma_research', None)
    value['omitted_details'] = ['comma_research']
  raw = encode(value)
  if len(raw.encode()) >= 256 * 1024:
    return encode({'ok': False, 'error': 'Diagnostic summary exceeds 256 KiB', 'action': action})
  return raw


if __name__ == '__main__':
  try:
    result = handle(sys.argv[1] if len(sys.argv) > 1 else 'status')
  except Exception as error:
    result = {'ok': False, 'error': f'{type(error).__name__}: {error}'[:400]}
  print(encode_diagnostic(sys.argv[1] if len(sys.argv) > 1 else 'status', result))
