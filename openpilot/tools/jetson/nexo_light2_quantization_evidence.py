"""Disconnected lab, read-only Light2 quantization research evidence.

No model conversion, engine creation, GPU access, vehicle inputs or runtime integration.
The ONNX inspection needs substantial host RAM; run only on a separate lab computer.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from openpilot.tools.jetson.carrot_light2_native_evidence import MODEL_SHA
from openpilot.tools.jetson.onnx_contract import _graph_tensors

MODEL_BYTES = 768749892
METRICS = ('engine_bytes', 'build_peak_rss_bytes', 'minimum_available_bytes',
           'inference_p95_ms', 'inference_p99_ms', 'inference_max_ms')
IDENTITY = ('source_sha256', 'input_sequence_sha256', 'environment_sha256',
            'reference_sha256', 'protocol_sha256')
LIMIT = 1 << 20


def inventory(graph):
  import onnx
  from onnx.external_data_helper import uses_external_data

  if any(uses_external_data(t) for t in _graph_tensors(graph)):
    raise ValueError('External tensors are not covered by source hash')
  counts = Counter()
  for tensor in graph.initializer:
    if any(d <= 0 for d in tensor.dims):
      raise ValueError('Unsupported initializer dimensions')
    counts[onnx.TensorProto.DataType.Name(tensor.data_type)] += math.prod(tensor.dims)
  ops = Counter(n.op_type for n in graph.node if not n.domain or n.domain == 'ai.onnx')
  fp16 = counts['FLOAT16']
  return {
    'top_level_initializer_elements_by_dtype': dict(sorted(counts.items())),
    'top_level_standard_operator_counts': dict(sorted(ops.items())),
    'top_level_qdq_count': ops['QuantizeLinear'] + ops['DequantizeLinear'],
    'fp16_initializer_payload_bytes': 2 * fp16,
    'hypothetical_int8_payload_bytes_if_all_fp16_initializers_converted': fp16,
    'excludes_scales_metadata_activations_workspace_and_allocator': True,
    'sparse_initializers_present': bool(graph.sparse_initializer),
    'nested_graphs_or_nonstandard_ops_present': any(
      (n.domain not in ('', 'ai.onnx')) or any(
        a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute)
      for n in graph.node),
    'operator_quantization_support_verified': False,
    'engine_memory_savings_verified': False,
  }


def inspect_source(path):
  import onnx
  with Path(path).open('rb') as stream:
    raw = stream.read(MODEL_BYTES + 1)
  if len(raw) != MODEL_BYTES or hashlib.sha256(raw).hexdigest() != MODEL_SHA:
    raise ValueError('Pinned Light2 source size/hash mismatch')
  model = onnx.load_model_from_string(raw)
  del raw
  if model.functions or model.training_info:
    raise ValueError('Local functions/training graphs not covered by this inventory')
  return {'scope': 'static_top_level_inventory_only', 'source_sha256': MODEL_SHA,
          **inventory(model.graph), 'production_activation_allowed': False}


def digest(value):
  return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate_receipt(row, precision):
  if not isinstance(row, dict) or row.get('precision') != precision:
    raise ValueError('Unexpected research profile')
  if (row.get('scope') != 'disconnected_lab_aggregate' or
      row.get('production_activation_allowed') is not False or
      row.get('source_sha256') != MODEL_SHA or
      any(not digest(row.get(k)) for k in (*IDENTITY, 'candidate_sha256'))):
    raise ValueError('Incomplete research identity/scope')
  if row.get('dataset_kind') not in ('synthetic', 'held_out_recorded'):
    raise ValueError('Dataset provenance not declared')
  for k in ('frames', 'deadline_misses', 'compared_elements', 'outside_tolerance'):
    if type(row.get(k)) is not int or row[k] < 0:
      raise ValueError('Invalid count: ' + k)
  if (row['frames'] == 0 or row['compared_elements'] == 0 or
      row['deadline_misses'] > row['frames'] or
      row['outside_tolerance'] > row['compared_elements']):
    raise ValueError('Inconsistent comparison counts')
  for k in (*METRICS, 'max_abs_error'):
    v = row.get(k)
    if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
      raise ValueError('Invalid metric: ' + k)
  if any(type(row[k]) is not int for k in METRICS[:3]):
    raise ValueError('Byte metrics must be integer')
  if not (row['engine_bytes'] > 0 and row['build_peak_rss_bytes'] > 0 and
          0 < row['inference_p95_ms'] <= row['inference_p99_ms'] <= row['inference_max_ms']):
    raise ValueError('Inconsistent metric ordering')


def compare(baseline, candidate):
  validate_receipt(baseline, 'fp16')
  validate_receipt(candidate, 'mixed_fp16_int8')
  for k in (*IDENTITY, 'frames', 'dataset_kind', 'compared_elements'):
    if baseline[k] != candidate[k]:
      raise ValueError('Unmatched comparison: ' + k)
  if baseline['candidate_sha256'] == candidate['candidate_sha256']:
    raise ValueError('Identical candidate artifacts do not establish a precision comparison')
  return {
    'scope': 'unverified_lab_receipt_comparison_only',
    'dataset_kind': baseline['dataset_kind'],
    'frames_reported': baseline['frames'],
    'candidate_minus_baseline': {k: candidate[k] - baseline[k] for k in
                                 (*METRICS, 'deadline_misses', 'outside_tolerance', 'max_abs_error')},
    'baseline_outside_tolerance_reported': baseline['outside_tolerance'],
    'candidate_outside_tolerance_reported': candidate['outside_tolerance'],
    'receipt_authenticity_verified': False,
    'numerical_equivalence_verified': False,
    'held_out_independence_verified': False,
    'live_hardware_verified': False,
    'production_activation_allowed': False,
  }


def read_json(path):
  with Path(path).open('rb') as stream:
    raw = stream.read(LIMIT + 1)
  if len(raw) > LIMIT:
    raise ValueError('Oversized aggregate receipt')
  return json.loads(raw)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest='mode', required=True)
  inv = sub.add_parser('inventory')
  inv.add_argument('source', type=Path)
  cmp = sub.add_parser('compare')
  cmp.add_argument('baseline', type=Path)
  cmp.add_argument('candidate', type=Path)
  args = parser.parse_args()
  try:
    report = inspect_source(args.source) if args.mode == 'inventory' else compare(
      read_json(args.baseline), read_json(args.candidate))
    print(json.dumps(report, indent=2, allow_nan=False))
  except (ValueError, OSError, ImportError, OverflowError, TypeError) as error:
    print(json.dumps({'state': 'failed', 'error': str(error),
                      'production_activation_allowed': False}))
    return 1
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
