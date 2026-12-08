"""Numeric research receipt only. Never publish modeld messages or HUD coordinates."""
import numpy as np

from openpilot.tools.jetson.carrot_external_catalog import candidate
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import POLICY

GROUPS = ('lane_lines', 'lane_lines_prob', 'road_edges', 'lead', 'lead_prob', 'plan')
MODEL = 'light-speed-2'


def paired_summary(cpu, gpu, spec):
  _, reviewed = candidate(MODEL)
  if spec != reviewed or spec['output_shapes']['outputs'] != [1, 18452]:
    raise ValueError('Unreviewed Light speed 2 output contract')
  arrays = [np.asarray(value) for value in (cpu, gpu)]
  if any(v.shape != (1, 18452) or v.dtype.kind != 'f' or not np.isfinite(v).all() for v in arrays):
    raise ValueError('Invalid Light speed 2 raw output')
  left, right = [v.astype(np.float64, copy=False).reshape(-1) for v in arrays]
  result = {}
  for name in GROUPS:
    start, end = spec['output_slices'][name]
    a, b = left[start:end], right[start:end]
    diff = np.abs(a - b)
    result[name] = {'raw_elements': end - start, 'cpu_max_abs_value': float(np.max(np.abs(a))),
                    'gpu_max_abs_value': float(np.max(np.abs(b))),
                    'max_abs_difference': float(np.max(diff)),
                    'outside_tolerance': int(np.count_nonzero(diff > POLICY['atol']))}
  return {'scope': 'last_synthetic_frame_raw_numeric_comparison', 'model_sha256': spec['sha256'],
          'sections': result, 'policy': POLICY, 'camera_geometry_verified': False,
          'traffic_lights_detected': None, 'navigation_input_supported': False,
          'projected_to_hud': False, 'renderable_objects': [], 'physical_hud_verified': False,
          'vehicle_control_allowed': False, 'production_activation_allowed': False}
