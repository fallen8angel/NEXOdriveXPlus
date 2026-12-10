"""Read-only ONNX storage evidence on an independent offline development host.

Use only quiescent copied models, not the live Jetson cache. Parsing a full
model protobuf needs substantial host RAM. No external data file is resolved,
no model is rewritten, no checker, CUDA, TensorRT or inference is invoked.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat

from openpilot.tools.jetson.carrot_cinque_baseline_evidence import CINQUE_SHA, CINQUE_BYTES
from openpilot.tools.jetson.carrot_external_catalog import candidate
from openpilot.tools.jetson.carrot_light2_donor_handoff import identity

MAX_MODEL = 1 << 30
MAX_MESSAGES = 500000
MAX_DEPTH = 40


def verified_bytes(path, expected_sha, expected_size):
  if type(expected_size) is not int or not 0 < expected_size <= MAX_MODEL:
    raise ValueError('Unsupported model size')
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
      raise ValueError('Model is not the expected regular file')
    raw = stream.read(expected_size + 1)
    if (len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha
        or identity(os.fstat(fd)) != identity(before)
        or identity(os.stat(path, follow_symlinks=False)) != identity(before)):
      raise ValueError('Model identity or file stability mismatch')
    return raw


def graph_inventory(model, onnx):
  """Inventory all serialized tensor protos, including nested attributes.

  The external_data records are counted, not resolved or returned as paths.
  Counts are serialized structure, not TensorRT memory or equivalent graphs.
  """
  counts, kinds = Counter(), Counter()
  visited = 0

  def walk(message, depth=0):
    nonlocal visited
    visited += 1
    if visited > MAX_MESSAGES or depth > MAX_DEPTH:
      raise ValueError('Model structure exceeds audit budget')
    if isinstance(message, onnx.TensorProto):
      counts['tensor_protos'] += 1
      kinds[str(message.data_type)] += 1
      external = message.data_location == onnx.TensorProto.EXTERNAL
      has_refs = bool(message.external_data)
      counts['external_marked'] += int(external)
      counts['external_metadata_present'] += int(has_refs)
      counts['external_marker_metadata_disagree'] += int(external != has_refs)
      # Do not materialize large raw_data or open the external references.
      return
    for field, value in message.ListFields():
      if field.type != field.TYPE_MESSAGE:
        continue
      repeated = field.is_repeated if hasattr(field, 'is_repeated') else field.label == field.LABEL_REPEATED
      if repeated:
        for child in value:
          walk(child, depth + 1)
      else:
        walk(value, depth + 1)

  walk(model)
  graph = model.graph
  operators = Counter((node.domain or 'ai.onnx', node.op_type) for node in graph.node)
  return {
    'top_level_nodes': len(graph.node),
    'top_level_initializers': len(graph.initializer),
    'top_level_sparse_initializers': len(graph.sparse_initializer),
    'local_functions': len(model.functions),
    'training_graphs': len(model.training_info),
    'input_names': sorted(v.name for v in graph.input),
    'output_names': sorted(v.name for v in graph.output),
    'top_level_operators': [{'domain': d, 'op': op, 'count': count} for (d, op), count in sorted(operators.items())],
    'tensor_protos': counts['tensor_protos'],
    'external_marked_tensor_protos': counts['external_marked'],
    'external_metadata_tensor_protos': counts['external_metadata_present'],
    'external_marker_metadata_disagreements': counts['external_marker_metadata_disagree'],
    'tensor_type_counts': dict(sorted(kinds.items())),
    'external_data_files_read': False,
    'graph_checker_run': False,
    'numerical_equivalence_verified': False,
  }


def inspect(path, expected_sha, expected_size):
  raw = verified_bytes(path, expected_sha, expected_size)
  import onnx
  # Parsing bytes rather than loading a path prevents external-data resolution.
  model = onnx.load_model_from_string(raw)
  del raw
  return {'sha256': expected_sha, 'bytes': expected_size,
          'identity_verified': True, **graph_inventory(model, onnx)}


def audit(cinque, light2):
  _, spec = candidate('light-speed-2')
  if spec['sha256'] == CINQUE_SHA:
    raise ValueError('Distinct pinned model identities required')
  # One model at a time; do not retain both large protobuf objects.
  a = inspect(cinque, CINQUE_SHA, CINQUE_BYTES)
  b = inspect(light2, spec['sha256'], spec['nbytes'])
  return {
    'scope': 'independent_offline_copied_original_onnx_structure',
    'cinque': a, 'light2': b,
    'same_top_level_operator_counts': a['top_level_operators'] == b['top_level_operators'],
    'same_input_names': a['input_names'] == b['input_names'],
    'same_output_names': a['output_names'] == b['output_names'],
    'external_weights_build_path_verified': False,
    'tensor_payload_equivalence_verified': False,
    'actual_builder_memory_savings_verified': False,
    'engine_compatibility_verified': False,
    'gpu_build_authorized': False,
    'automatic_retry_allowed': False,
    'production_activation_allowed': False,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--cinque', type=Path, required=True)
  parser.add_argument('--light2', type=Path, required=True)
  args = parser.parse_args()
  for path in (args.cinque, args.light2):
    if path.resolve().is_relative_to('/opt/carrot-jetlink') or path.resolve().is_relative_to('/data/openpilot'):
      parser.error('Use independent offline copies, not installed device files')
  print(json.dumps(audit(args.cinque, args.light2), indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
