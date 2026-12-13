"""CPU-only N16 timing-cache candidate preparation on a separate workstation.

No GPU builds, timing-cache generation, service changes or engine activation.
Reuse the Light2 bounded extractor; never use its model identity for N16.
"""
import argparse
import json
from pathlib import Path
import platform

from openpilot.tools.jetson.carrot_light2_seed_candidates import _export_pinned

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
                        builder_reference=BUILDER, model_label='N16')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('patched_onnx', type=Path)
  parser.add_argument('new_output_directory', type=Path)
  args = parser.parse_args()
  print(json.dumps(export(args.patched_onnx, args.new_output_directory), indent=2))


if __name__ == '__main__':
  main()
