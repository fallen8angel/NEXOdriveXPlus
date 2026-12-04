"""Workstation-only bounded CPU replay of a reviewed Carrot ONNX. No live inputs or transport."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from stat import S_ISREG

from openpilot.tools.jetson.carrot_external_catalog import candidate
from openpilot.tools.jetson.nexo_n16_cpu_precision import FRAMES, cpu_session
from openpilot.tools.jetson.carrot_external_replay import replay


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--candidate', required=True)
  parser.add_argument('--model', required=True, type=Path)
  parser.add_argument('--frames', type=int, choices=range(1, FRAMES + 1), metavar='1..140', default=3)
  args = parser.parse_args()
  if (platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'amd64') or
      Path('/TICI').exists() or Path('/opt/carrot-jetlink').exists()):
    parser.error('Use an isolated x86 Linux workstation. Device trials require the protected Offroad runner.')
  catalog, spec = candidate(args.candidate)
  with os.fdopen(os.open(args.model, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as source:
    before = os.fstat(source.fileno())
    if not S_ISREG(before.st_mode) or before.st_size != spec['nbytes']:
      raise ValueError('Candidate size or file type mismatch')
    h = hashlib.sha256()
    for block in iter(lambda: source.read(4 << 20), b''):
      h.update(block)
    if h.hexdigest() != spec['sha256']:
      raise ValueError('Candidate SHA256 mismatch')
    session = cpu_session(Path('/proc/self/fd') / str(source.fileno()))
    result = replay(session, spec, args.frames)
    if os.fstat(source.fileno()).st_ctime_ns != before.st_ctime_ns:
      raise ValueError('Candidate changed during replay')
  import onnxruntime
  result.update(scope='synthetic_workstation_cpu', candidate=args.candidate, sha256=spec['sha256'], upstream_commit=catalog['commit'],
                ort_version=onnxruntime.__version__, process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
  print(json.dumps(result, indent=2))


if __name__ == '__main__':
  main()
