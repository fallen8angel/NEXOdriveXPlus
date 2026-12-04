"""Read-only inventory of the reviewed upstream external models. No device selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_registry import hash_matches, load_registry

SNAPSHOT = Path(__file__).with_name('carrot_external_catalog.json')


def read_catalog():
  catalog = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
  n16, _ = load_registry()
  if catalog['contracts'][catalog['models']['n16']['onnx_sha256']] != n16:
    raise ValueError('Upstream N16 differs from the reviewed NEXO research contract')
  return catalog


def inventory():
  from openpilot.tools.jetson.manage import summarize_external_catalog
  return summarize_external_catalog(read_catalog())


def candidate(key):
  catalog = read_catalog()
  item = catalog['models'].get(key)
  if not item or item['retired']:
    raise ValueError('Unknown or retired upstream candidate')
  return catalog, catalog['contracts'][item['onnx_sha256']]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--candidate')
  parser.add_argument('--verify-model', type=Path)
  args = parser.parse_args()
  if bool(args.candidate) != bool(args.verify_model):
    parser.error('--candidate and --verify-model must be supplied together')
  if not args.candidate:
    print(json.dumps(inventory(), indent=2))
    return 0
  catalog, spec = candidate(args.candidate)
  verified = hash_matches(args.verify_model, sha256=spec['sha256'], nbytes=spec['nbytes'])
  print(json.dumps({'candidate': args.candidate, 'upstream_commit': catalog['commit'], 'expected_sha256': spec['sha256'],
                    'file_verified': verified, 'scope': 'local_file_identity_only'}))
  return int(not verified)


if __name__ == '__main__':
  raise SystemExit(main())
