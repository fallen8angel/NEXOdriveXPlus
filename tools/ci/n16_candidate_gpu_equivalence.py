"""Offline comparison contract for reviewed N16 candidate 114.

This module does not build/load an engine or grant vehicle authorization.
Separate supervised workers must supply actual reference and GPU captures.
A passing comparison alone is not GPU execution provenance.
"""
from tools.ci.n16_candidate_cpu_equivalence import ATOL, CASES, absolute_error, rounded_reference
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
