"""CPU-only N16 timing-cache candidate preparation on a separate workstation.

No GPU builds, timing-cache generation, service changes or engine activation.
Reuse the Light2 bounded extractor; never use its model identity for N16.
"""
import argparse
import json
from pathlib import Path
import platform
import re
from collections import Counter

from openpilot.tools.jetson.carrot_light2_seed_candidates import (
  _export_pinned, source_digest, MAX_ARTIFACT, MAX_TOTAL, MAX_CANDIDATES, OPS,
)

SOURCE_SHA = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
PATCHED_SHA = 'b68573e1c10d72850c227266070d5f0c82b5a1d937ab5392b8180c988deb9b6a'
BUILDER = '94bdb94b1a5d01ba2d3076618d15049d5f6c44ef'
LIVE_ROOT = Path('/opt/carrot-jetlink')


def export(source: Path, output: Path):
  if platform.machine().lower() not in ('x86_64', 'amd64'):
    raise RuntimeError('Use a separate x86-64 workstation, never the Jetson')
  if any(p.resolve().is_relative_to(LIVE_ROOT.resolve()) for p in (source, output)):
    raise ValueError('Do not use the installed runtime or its cache')
  return _export_pinned(source, output, source_sha=SOURCE_SHA, patched_sha=PATCHED_SHA,
                        builder_reference=BUILDER, model_label='N16', independent_standard_ops=True)



def verify_inventory(directory: Path, report: dict):
  """Check the exact candidate byte inventory, not TensorRT compatibility."""
  if (directory.is_symlink() or not directory.is_dir() or not isinstance(report, dict)
      or report.get('scope') != 'offline_tactic_candidate_extraction'
      or report.get('source_model_sha256') != SOURCE_SHA
      or report.get('patched_model_sha256') != PATCHED_SHA
      or report.get('builder_reference') != BUILDER
      or report.get('shape_similarity_only') is not True
      or any(report.get(k) is not False for k in ('timing_cache_generated', 'tactic_hits_measured',
        'build_memory_fit_proven', 'gpu_build_authorized', 'production_activation_allowed'))):
    raise ValueError('Wrong N16 offline candidate inventory identity or scope')
  rows = report.get('candidates')
  if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CANDIDATES:
    raise ValueError('Invalid N16 candidate count')
  names, signatures = set(), set()
  total, covered = 0, 0
  ops = Counter()
  for row in rows:
    if not isinstance(row, dict):
      raise ValueError('Invalid N16 candidate row')
    index, name, size = row.get('index'), row.get('name'), row.get('bytes')
    digest, signature = row.get('sha256'), row.get('signature')
    op, matches = row.get('op'), row.get('matching_nodes')
    if (type(index) is not int or not 0 <= index <= 1_000_000
        or name != f'tactic-{index:04d}.onnx' or name in names
        or type(size) is not int or not 0 < size <= MAX_ARTIFACT
        or not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None
        or not isinstance(signature, str) or re.fullmatch('[0-9a-f]{64}', signature) is None
        or signature in signatures or not isinstance(op, str) or op not in OPS
        or type(matches) is not int or not 1 <= matches <= 1_000_000):
      raise ValueError('Invalid N16 candidate metadata')
    total += size
    if total > MAX_TOTAL:
      raise ValueError('N16 candidate inventory exceeds total bound')
    candidate = directory / name
    if (candidate.is_symlink() or not candidate.is_file()
        or candidate.stat().st_size != size or source_digest(candidate) != digest
        or candidate.stat().st_size != size):
      raise ValueError('N16 candidate bytes or SHA256 mismatch')
    names.add(name)
    signatures.add(signature)
    ops[op] += 1
    covered += matches
  if (type(report.get('total_artifact_bytes')) is not int
      or report['total_artifact_bytes'] != total
      or {p.name for p in directory.iterdir()} != names | {'candidate-inventory.json'}):
    raise ValueError('N16 candidate inventory total or file set mismatch')
  manifest = directory / 'candidate-inventory.json'
  if (manifest.is_symlink() or not manifest.is_file() or not 0 < manifest.stat().st_size <= 256 * 1024
      or json.loads(manifest.read_text(encoding='utf-8')) != report):
    raise ValueError('N16 candidate manifest mismatch')
  return {'candidate_bytes_verified': True, 'candidate_count': len(rows),
          'representatives_by_op': dict(ops), 'matching_shape_nodes': covered,
          'total_artifact_bytes': total, 'timing_cache_generated': False,
          'tactic_hits_measured': False, 'build_memory_fit_proven': False,
          'gpu_build_authorized': False, 'production_activation_allowed': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('patched_onnx', type=Path)
  parser.add_argument('new_output_directory', type=Path)
  args = parser.parse_args()
  print(json.dumps(export(args.patched_onnx, args.new_output_directory), indent=2))


if __name__ == '__main__':
  main()
