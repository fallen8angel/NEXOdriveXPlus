"""Offline FE/1.0 wire fixtures. Separate schema parsers, no message bus or vehicle outputs."""
import argparse
import json
import tempfile
from pathlib import Path

import capnp

if __package__:
  from .compat import FE_ACTION, FE_EVENTS, PINS, action_fields, fields, git
else:
  from compat import FE_ACTION, FE_EVENTS, PINS, action_fields, fields, git

ACTION = {'desiredVelocity': 13.5, 'desiredAcceleration': 0.25, 'desiredCurvature': -0.125, 'shouldStop': True}
CASES = {
  'carrotMan': {'activeCarrot': 1, 'nRoadLimitSpeed': 43},
  'carrotNavi': {'schemaVersion': 2, 'generation': 124},
  'carrotNaviMedia': {'schemaVersion': 2, 'sequence': 234},
  'youtubeRoadEncodeData': {'width': 1280, 'height': 720},
  'youtubeRoadEncodeIdx': {'frameId': 123, 'encodeId': 678},
  'modelV2': {'frameId': 42, 'action': ACTION},
  'drivingModelData': {'frameId': 43, 'action': ACTION},
  'cameraOdometry': {'frameId': 123, 'timestampEof': 987654321},
}
MODEL_EVENTS = ('modelV2', 'drivingModelData')


def fe_profile(schema):
  """Apply just the two 1.0 indicators to a temporary copy of the FE schema."""
  events = fields(schema, 'Event')
  if any(events.get(i) != v for i, v in FE_EVENTS.items()) or action_fields(schema) != FE_ACTION:
    raise ValueError('The FE events and action contract must be preserved')
  for name, number, action_slot, kind in (('ModelDataV2', 27, 26, 'Action'), ('DrivingModelData', 8, 2, 'ModelDataV2.Action')):
    slots = fields(schema, name)
    marker = f'struct {name} {{\n'
    if schema.count(marker) != 1 or slots.get(action_slot) != 'action:'+kind or number in slots or any(s.startswith('big:') for s in slots.values()):
      raise ValueError(f'Unexpected layout for {name} @{number}')
    schema = schema.replace(marker, marker+f'  big @{number} :Bool;\n')
  return schema


def load_schema(repo, sha, directory, include, *, profile=False):
  directory.mkdir()
  for file in ('log.capnp', 'deprecated.capnp', 'custom.capnp'):
    source = git(repo, 'show', f'{sha}:openpilot/cereal/{file}')
    (directory / file).write_text(fe_profile(source) if profile and file == 'log.capnp' else source)
  if directory == include:
    (directory / 'include').mkdir()
    for file in ('car.capnp', 'include/c++.capnp'):
      (directory / file).write_text(git(repo, 'show', f'{sha}:opendbc_repo/opendbc/car/{file}'))
  # Inputs share Cap'n Proto file IDs. Never register a donor in the global parser.
  parser = capnp.SchemaParser()
  return parser, parser.load(str(directory / 'log.capnp'), imports=[str(include)])


def encode(schema, name, values):
  return schema.Event.new_message(logMonoTime=173, valid=True, **{name: values}).to_bytes()


def check(schema, name, data, expected):
  def missing(obj, values, prefix=''):
    result = []
    for key, value in values.items():
      if key not in obj:
        result.append(prefix+key)
      elif isinstance(value, dict):
        result.extend(missing(obj[key], value, prefix+key+'.'))
      elif obj[key] != value:
        result.append(prefix+key)
    return result

  with schema.Event.from_bytes(data) as event:
    actual = event.which()
    # Don't dereference an unrelated union arm as if its pointer layout were compatible.
    errors = ['Event'] if actual != name else missing(getattr(event, name).to_dict(), expected)
    if not event.valid or event.logMonoTime != 173:
      errors.append('envelope')
    return {'decoded_as': actual, 'sample_matches': not errors, 'mismatches': errors}


def profile_checks(native, profile):
  results = {}
  for name, values in CASES.items():
    extended = {**values, 'big': False} if name in MODEL_EVENTS else values
    results[name] = {
      'native_to_profile': check(profile, name, encode(native, name, values), extended),
      'profile_to_native': check(native, name, encode(profile, name, extended), values),
    }
    if name in MODEL_EVENTS:
      marked = {**values, 'big': True}
      results[name]['profile_marker'] = check(profile, name, encode(profile, name, marked), marked)
  return results


def run(root, temp):
  pins = json.loads(PINS.read_text())
  pins.pop('jetson')
  schemas = {}
  for key, (name, _, sha) in pins.items():
    repo = root / name.replace('/', '_')
    schemas[key] = load_schema(repo, sha, temp / key, temp / 'nexo')
    if key == 'nexo':
      profile_parser, profile = load_schema(repo, sha, temp / 'profile', temp / 'nexo', profile=True)
  native = schemas['nexo'][1]
  rows, reverse = {}, {}
  for name, values in CASES.items():
    data = encode(native, name, values)
    rows[name] = {key: check(schema, name, data, values) for key, (_, schema) in schemas.items()}
    if not rows[name]['nexo']['sample_matches']:
      raise ValueError('NEXO self-decode failed')
  # Generate fresh donor actions. Re-encoding a native message can retain its unknown fields.
  for key, (_, schema) in schemas.items():
    if 'desiredVelocity' in schema.ModelDataV2.Action.schema.fields:
      continue
    reverse[key] = {}
    for name in MODEL_EVENTS:
      values = {**CASES[name], 'action': {k: v for k, v in ACTION.items() if k != 'desiredVelocity'}}
      with native.Event.from_bytes(encode(schema, name, values)) as event:
        if event.which() != name:
          raise ValueError('Model event arm changed')
        reverse[key][name] = {'native_velocity_default': getattr(event, name).action.desiredVelocity, 'source_field_present': False}
  return {'scope': 'synthetic_events_with_nexo_car_import', 'pins': pins, 'results': rows, 'missing_velocity': reverse,
          'isolated_fe_profile': profile_checks(native, profile), 'approved_for_driving': False}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  args = parser.parse_args()
  with tempfile.TemporaryDirectory() as folder:
    result = run(args.root, Path(folder))
  print(json.dumps(result, indent=2, sort_keys=True))
  if result['missing_velocity'] or not all(v['sample_matches'] for group in ('results', 'isolated_fe_profile')
                                           for rows in result[group].values() for v in rows.values()):
    raise SystemExit(2)
