"""Cross-decode synthetic NEXO events with pinned donor schemas and the NEXO car import."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from compat import PINS, git

CASES = {
  'carrotMan': ('activeCarrot = 1, nRoadLimitSpeed = 43', ('activeCarrot = 1', 'nRoadLimitSpeed = 43')),
  'youtubeRoadEncodeIdx': ('frameId = 123, encodeId = 678', ('frameId = 123', 'encodeId = 678')),
  'modelV2': ('frameId = 42', ('frameId = 42',)),
}


def run(root, temp):
  pins = json.loads(PINS.read_text())
  pins.pop('jetson')
  for key, (name, _, sha) in pins.items():
    repo = root / name.replace('/', '_')
    directory = temp / key
    directory.mkdir()
    for file in ('log.capnp', 'deprecated.capnp', 'custom.capnp'):
      (directory / file).write_text(git(repo, 'show', f'{sha}:openpilot/cereal/{file}'))
    if key == 'nexo':
      (directory / 'include').mkdir()
      for file in ('car.capnp', 'include/c++.capnp'):
        (directory / file).write_text(git(repo, 'show', f'{sha}:opendbc_repo/opendbc/car/{file}'))

  def event(operation, key, data):
    cmd = ['capnp', operation, '-I'+str(temp / 'nexo'), str(temp / key / 'log.capnp'), 'Event']
    return subprocess.check_output(cmd, input=data, timeout=15)

  rows = {}
  for field, (values, expected) in CASES.items():
    data = event('encode', 'nexo', f'({field} = ({values}))'.encode())
    rows[field] = {}
    for key in pins:
      text = ' '.join(event('decode', key, data).decode().split())
      match = re.search(r'valid = true, (\w+) = \(', text)
      if not match:
        raise ValueError(f'Cannot identify decoded event for {key}')
      same = match[1] == field and all(re.search(r'\b'+re.escape(part)+r'\b', text) for part in expected)
      rows[field][key] = {'decoded_as': match[1], 'sample_matches': same}
    if not rows[field]['nexo']['sample_matches']:
      raise ValueError('NEXO self-decode failed')
  return {'scope': 'three_synthetic_events_with_nexo_car_import', 'pins': pins, 'results': rows}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  args = parser.parse_args()
  with tempfile.TemporaryDirectory() as folder:
    result = run(args.root, Path(folder))
  print(json.dumps(result, indent=2, sort_keys=True))
  if not all(v['sample_matches'] for rows in result['results'].values() for v in rows.values()):
    raise SystemExit(2)
