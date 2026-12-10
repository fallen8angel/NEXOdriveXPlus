"""Read existing Light2 research receipts; never build, load, or activate a model."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat

from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR

MODEL_SHA = '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'
PROFILES = {
  '3': None,
  '3-tactic128': None,
  '3-heap-trim': 'heap-trim',
  '3-cache-pair': 'pair',
  '3-seeded': 'existing',
  'parser-memory': None,
  'workspace-140': 'workspace',
  'native-140': 'native',
  'native-split-140': 'native-split',
  'native-cold512-140': 'native-cold512',
  'native-seeded-140': 'native-seeded',
  'native-donor-seeded-140': 'native-seeded',
  'split-three-3': 'split-three',
}
MAX_RECEIPT_BYTES = 1 << 20


def mapping(value):
  return value if isinstance(value, dict) else {}


def positive_int(value):
  return value if type(value) is int and value > 0 else None


def number(value):
  return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def text_value(value):
  return value[:200] if isinstance(value, str) else None


def read_receipt(directory_fd, name):
  fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
  with os.fdopen(fd, 'rb') as stream:
    before = os.fstat(stream.fileno())
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_RECEIPT_BYTES:
      raise ValueError('Not a bounded regular receipt')
    data = stream.read(MAX_RECEIPT_BYTES + 1)
    after = os.fstat(stream.fileno())
    if len(data) != before.st_size or (before.st_size, before.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
      raise ValueError('Receipt changed during read')
    value = json.loads(data)
    if not isinstance(value, dict):
      raise ValueError('Receipt must be a JSON object')
    return value, hashlib.sha256(data).hexdigest()


MEMORY_FIELDS = ('MemAvailable_bytes', 'VmRSS_bytes', 'RssAnon_bytes',
                 'RssFile_bytes', 'VmSwap_bytes', 'CmaFree_bytes')


def memory_value(row, key):
  value = row.get(key)
  return value if type(value) is int and 0 <= value < 1 << 64 else None


def snapshot_summary(row):
  row = mapping(row)
  result = {key: memory_value(row, key) for key in MEMORY_FIELDS}
  pss = mapping(row.get('pss_checkpoint'))
  result['Pss_bytes'] = memory_value(pss, 'Pss_bytes') if pss.get('available') is True else None
  return result


def memory_change(before, after):
  a, b = snapshot_summary(before), snapshot_summary(after)
  return {'before': a, 'after': b,
          'endpoint_delta_bytes': {k: None if a[k] is None or b[k] is None else b[k] - a[k] for k in a},
          'memory_components_additive': False, 'allocation_cause_confirmed': False}


def validate_parser_receipt(record):
  # Match the supervisor's external_parser_only report, not a 3-frame
  # build request. Never admit a parser receipt as an engine artifact.
  if (type(record.get('requested_frames')) is not int or record['requested_frames'] != 0
      or record.get('parser_only') is not True
      or any(k not in record or record[k] is not None for k in ('workspace_mib', 'tactic_dram_mib', 'optimization_level'))
      or any(record.get(k) is not False for k in ('engine_build_attempted', 'gpu_inference_verified',
                                                  'gpu_parity_verified', 'production_activation_allowed'))
      or any(record.get(k) for k in ('trt_build', 'trt_cold', 'gpu_replay', 'verify_plan', 'research_candidate'))):
    raise ValueError('Parser-only supervisor contract mismatch')
  probe = mapping(record.get('parser_memory'))
  if (record.get('state') != 'external_parser_memory_complete'
      or record.get('phase') != 'parser_memory_complete'
      or probe.get('state') != 'parser_memory_probe_complete'
      or probe.get('phase') != 'parser_memory_probe_complete'
      or any(probe.get(k) is not False for k in ('engine_build_attempted', 'gpu_inference_verified',
                                                'gpu_parity_verified', 'production_activation_allowed',
                                                'production_engine_published', 'vehicle_control_enabled'))):
    raise ValueError('Missing completed no-build parser evidence')


def trim_summary(trim):
  trim = mapping(trim)
  if not trim:
    return None
  result = memory_change(trim.get('before'), trim.get('after'))
  delta = result['endpoint_delta_bytes']
  rss = trim.get('rss_reduction_bytes')
  avail = trim.get('memavailable_change_bytes')
  result.update(malloc_trim_return=trim['malloc_trim_return'] if type(trim.get('malloc_trim_return')) is int
                and trim['malloc_trim_return'] in (0, 1) else None,
                reported_deltas_match=(type(rss) is int and type(avail) is int
                                       and delta['VmRSS_bytes'] is not None
                                       and rss == -delta['VmRSS_bytes']
                                       and avail == delta['MemAvailable_bytes']),
                live_weights_unchanged_reported=trim.get('live_weights_modified') is False,
                cuda_peak_measured=False, full_build_memory_savings_proven=False)
  return result


def parser_summary(record):
  probe = mapping(record.get('parser_memory'))
  checkpoints = record.get('builder_checkpoints')
  changes = None
  if isinstance(checkpoints, list) and len(checkpoints) <= 128:
    parse = [r for r in checkpoints if isinstance(r, dict) and r.get('phase') == 'tensorrt_parser_memory_parse']
    parsed = [r for r in checkpoints if isinstance(r, dict) and r.get('phase') == 'tensorrt_parser_memory_trim']
    if len(parse) == len(parsed) == 1 and checkpoints.index(parse[0]) < checkpoints.index(parsed[0]):
      changes = memory_change(parse[0], parsed[0])
  return {'parser_layers': positive_int(probe.get('parser_layers')),
          'parse_checkpoint_change': changes,
          'heap_trim': trim_summary(probe.get('parser_memory_trim')),
          'engine_build_attempted': False, 'actual_weight_allocation_verified': False,
          'gpu_allocation_peak_verified': False, 'full_build_memory_savings_proven': False,
          'production_activation_allowed': False}


def summarize(profile, record):
  expected = PROFILES[profile]
  if (record.get('candidate') != 'light-speed-2' or record.get('model_sha256') != MODEL_SHA
      or record.get('cache_mode') != expected):
    raise ValueError('Receipt model or profile identity mismatch')
  # The unseeded legacy profiles share a cache_mode; never infer identity
  # from the filename alone. These are reported request fields, not proof
  # of the effective native TensorRT configuration.
  if profile == 'parser-memory':
    validate_parser_receipt(record)
  elif profile in ('3', '3-tactic128'):
    expected_tactic = 128 if profile == '3-tactic128' else 256
    if record.get('parser_only') is True or mapping(record.get('parser_memory')):
      raise ValueError('Parser-only receipt cannot describe a build profile')
    if record.get('requested_frames') != 3 or record.get('tactic_dram_mib') != expected_tactic:
      raise ValueError('Legacy profile request mismatch')
  if record.get('production_activation_allowed') is not False:
    raise ValueError('Missing research-only scope')
  builder = mapping(record.get('builder_profile'))
  cold = mapping(record.get('cold_timing'))
  seed = mapping(record.get('timing_seed'))
  phase = mapping(mapping(record.get('phase_memory')).get('trt_build'))
  handoff = mapping(mapping(record.get('phase_handoffs')).get('trt_build'))
  build = mapping(record.get('trt_build'))
  attribution = mapping(record.get('three_attribution'))
  observed_workspace = positive_int(cold.get('effective_workspace_bytes')) or positive_int(seed.get('effective_workspace_bytes'))
  requested_workspace = positive_int(builder.get('workspace_bytes'))
  minimum = positive_int(record.get('minimum_memory_available_bytes'))
  start = positive_int(handoff.get('before_spawn_available_bytes'))
  dependencies = mapping(builder.get('dependencies'))
  runtime = mapping(builder.get('runtime'))
  initial = positive_int(mapping(dependencies.get('memory')).get('MemAvailable_bytes'))
  before_attach = mapping(cold.get('before_attach'))
  after_attach = mapping(cold.get('after_attach'))
  pre_serial = mapping(builder.get('before_serialization'))
  attach_before = positive_int(before_attach.get('MemAvailable_bytes'))
  attach_after = positive_int(after_attach.get('MemAvailable_bytes'))
  return {
    'receipt_scope': 'historical_only',
    'requested_frames': 0 if profile == 'parser-memory' else positive_int(record.get('requested_frames')),
    'reported_optimization_level': record.get('optimization_level') if type(record.get('optimization_level')) is int and 0 <= record['optimization_level'] <= 5 else None,
    'reported_tactic_dram_mib': positive_int(record.get('tactic_dram_mib')),
    'builder_checkpoint_optimization_level': builder.get('optimization_level') if type(builder.get('optimization_level')) is int and 0 <= builder['optimization_level'] <= 5 else None,
    'builder_checkpoint_tactic_dram_mib': positive_int(builder.get('tactic_dram_mib')),
    'effective_tactic_dram_verified': False,
    'profile_comparison_is_controlled_experiment': False,
    'parser_only_receipt_observed': profile == 'parser-memory',
    'parser_measurements': parser_summary(record) if profile == 'parser-memory' else None,
    'build_heap_trim_measurements': trim_summary(record.get('heap_trim')) if profile == '3-heap-trim' else None,
    'builder_environment_available_bytes': initial,
    'before_cache_attach_available_bytes': attach_before,
    'after_cache_attach_available_bytes': attach_after,
    'before_serialization_available_bytes': positive_int(pre_serial.get('MemAvailable_bytes')),
    'cache_attach_available_delta_bytes': None if attach_before is None or attach_after is None else attach_after - attach_before,
    'after_attach_to_sampled_minimum_delta_bytes': None if attach_after is None or minimum is None else minimum - attach_after,
    'builder_rss_before_cache_bytes': positive_int(before_attach.get('VmRSS_bytes')),
    'reported_runtime_cuda': positive_int(runtime.get('cuda_runtime')),
    'reported_driver_cuda': positive_int(runtime.get('cuda_driver')),
    'reported_python_cuda_bindings': text_value(mapping(dependencies.get('python_packages')).get('cuda-bindings')),
    'reported_cudart_system_package': text_value(mapping(dependencies.get('system_packages')).get('cuda-cudart-12-6')),
    'cuda_library_mismatch_confirmed': False,
    'peak_allocation_cause_confirmed': False,
    'state': text_value(record.get('state')),
    'phase': text_value(record.get('phase')),
    'stop_reason': text_value(record.get('stop_reason')),
    'elapsed_s': number(record.get('elapsed_s')),
    'upstream_commit': text_value(record.get('upstream_commit')),
    'builder_commit': text_value(builder.get('upstream') or build.get('builder_commit')),
    'workspace_mode': record.get('workspace_mib') if type(record.get('workspace_mib')) is int else text_value(record.get('workspace_mib')),
    'workspace_requested_bytes': requested_workspace,
    'workspace_observed_bytes': observed_workspace,
    'workspace_measurement_conflict': bool(observed_workspace and requested_workspace and observed_workspace != requested_workspace),
    'initial_cache': text_value(cold.get('initial_cache') or seed.get('initial_cache') or builder.get('cache')),
    'cache_attachment_reported': cold.get('accepted') if type(cold.get('accepted')) is bool else seed.get('accepted') if type(seed.get('accepted')) is bool else None,
    'tactic_hits_verified': False,
    'build_stage_start_available_bytes': start,
    'build_stage_start_reserve_met': None if start is None else start >= START_MIN,
    'minimum_available_bytes': minimum,
    'sampled_runtime_floor_met': None if minimum is None else minimum >= RUNTIME_FLOOR,
    'build_phase_minimum_available_bytes': positive_int(phase.get('minimum_memavailable_bytes')),
    'builder_rss_samples': record.get('builder_rss_samples') if type(record.get('builder_rss_samples')) is int else None,
    'engine_receipt_bytes': positive_int(build.get('bytes')),
    'gpu_inference_reported': record.get('gpu_inference_verified') is True,
    'gpu_parity_reported': record.get('gpu_parity_verified') is True,
    'two_stage_recurrent_match': mapping(attribution.get('two_stage')).get('recurrent_match'),
    'three_stage_recurrent_match': mapping(attribution.get('three_stage')).get('recurrent_match'),
    'production_activation_allowed': False,
  }


def audit(cache_dir):
  rows = {}
  fd = os.open(cache_dir, os.O_RDONLY | os.O_DIRECTORY)
  try:
    for profile in PROFILES:
      name = f'nexo-carrot-light-speed-2-{profile}-result.json'
      try:
        record, digest = read_receipt(fd, name)
        rows[profile] = {'status': 'observed', 'receipt_sha256': digest, **summarize(profile, record)}
      except FileNotFoundError:
        rows[profile] = {'status': 'missing'}
      except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        rows[profile] = {'status': 'unusable'}
  finally:
    os.close(fd)
  return {
    'scope': 'read_only_historical_receipts',
    'profiles': rows,
    'start_reserve_bytes': START_MIN,
    'runtime_floor_bytes': RUNTIME_FLOOR,
    'live_hardware_verified': False,
    'gpu_build_authorized': False,
    'seed_reuse_authorized': False,
    'production_activation_allowed': False,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--cache-dir', type=Path, default=Path('/opt/carrot-jetlink/cache'))
  args = parser.parse_args()
  print(json.dumps(audit(args.cache_dir), indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
