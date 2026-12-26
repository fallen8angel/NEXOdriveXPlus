"""Offline FE button and firmware review for the exact comma opendbc gitlink. Never import a donor."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import tempfile

import capnp

if __package__:
  from .compat import PINS, git
else:
  from compat import PINS, git

DBC_REPO = 'commaai/opendbc'
DBC_SHA = '66b4002800e30b0ca28f91f73e7dd872da147c76'


def firmware(source):
  tables = [n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'FW_VERSIONS' for t in n.targets)]
  table, = tables
  entries, = [value for key, value in zip(table.keys, table.values, strict=True) if ast.unparse(key) == 'CAR.HYUNDAI_NEXO_1ST_GEN']
  rows = set()
  for key, values in zip(entries.keys, entries.values, strict=True):
    ecu, address, subaddress = key.elts
    versions = ast.literal_eval(values)
    if not isinstance(versions, list) or not versions or not all(isinstance(v, bytes) and v for v in versions):
      raise ValueError('Missing FE firmware identifiers')
    for version in versions:
      record = (ast.unparse(ecu), ast.literal_eval(address), ast.literal_eval(subaddress), version)
      if record in rows:
        raise ValueError('Duplicate FE firmware entry')
      rows.add(record)
  if not rows:
    raise ValueError('Empty FE firmware set')
  return rows


def read_car(repo, revision, temp, prefix=''):
  def source(name):
    return git(repo, 'show', f'{revision}:{prefix}opendbc/car/{name}')
  (temp / 'include').mkdir(parents=True)
  for name in ('car.capnp', 'include/c++.capnp'):
    (temp / name).write_text(source(name))
  parser = capnp.SchemaParser()
  schema = parser.load(str(temp / 'car.capnp'), imports=[str(temp)])
  return parser, schema, firmware(source('hyundai/fingerprints.py'))


def buttons(sender, receiver):
  cases = 0
  errors = []
  target = {value: name for name, value in receiver.CarState.ButtonEvent.Type.schema.enumerants.items()}
  for name, number in sender.CarState.ButtonEvent.Type.schema.enumerants.items():
    for pressed in (False, True):
      message = sender.CarState.new_message(gearShifter='park', brakePressed=True, gasPressed=False,
                                            buttonEvents=[{'type': name, 'pressed': pressed}])
      with receiver.CarState.from_bytes(message.to_bytes()) as state:
        button, = state.buttonEvents
        observed = target.get(button.type.raw)
        if observed != name or button.type.raw != number or button.pressed != pressed:
          errors.append({'type': name, 'ordinal': number, 'pressed': pressed, 'decoded_as': observed})
        if state.gearShifter != 'park' or not state.brakePressed or state.gasPressed:
          raise ValueError('Unexpected pedal or gear mapping')
        cases += 1
  if not cases:
    raise ValueError('Missing button events')
  return {'cases': cases, 'matched': cases-len(errors), 'mismatches': errors}


def audit(root):
  pins = json.loads(PINS.read_text())
  for key in ('comma10', 'comma'):
    repo, _, sha = pins[key]
    entry = git(root / repo.replace('/', '_'), 'ls-tree', sha, 'opendbc_repo')
    if entry.strip().split() != ['160000', 'commit', DBC_SHA, 'opendbc_repo']:
      raise ValueError(f'Review the new {key} opendbc gitlink')
  name, _, sha = pins['nexo']
  with tempfile.TemporaryDirectory() as folder:
    fe_parser, fe, original = read_car(root / name.replace('/', '_'), sha, Path(folder) / 'fe', 'opendbc_repo/')
    dbc_parser, dbc, donor = read_car(root / DBC_REPO.replace('/', '_'), DBC_SHA, Path(folder) / 'comma')
    return {'scope': 'synthetic_car_state_and_FE_firmware_only', 'approved_for_driving': False, 'approved_for_merge': False,
            'nexo_sha': sha, 'repository': DBC_REPO, 'gitlink': DBC_SHA, 'fe_to_comma': buttons(fe, dbc), 'comma_to_fe': buttons(dbc, fe),
            'firmware': {'fe_entries': len(original), 'comma_entries': len(donor),
                         'only_in_fe': Counter(r[0] for r in original-donor), 'only_in_comma': Counter(r[0] for r in donor-original)}}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  result = audit(parser.parse_args().root)
  print(json.dumps(result, indent=2, sort_keys=True))
  if (result['firmware']['only_in_fe'] or result['firmware']['only_in_comma']
      or result['fe_to_comma']['mismatches'] or result['comma_to_fe']['mismatches']):
    raise SystemExit(2)
