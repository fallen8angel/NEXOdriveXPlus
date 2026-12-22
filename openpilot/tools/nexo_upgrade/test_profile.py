"""Use local Cap'n Proto files from the tested commit, independent of upstream availability."""
from pathlib import Path

import pytest

from openpilot.tools.nexo_upgrade import wire

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def schemas(tmp_path_factory):
  temp = tmp_path_factory.mktemp('fe10')
  native = wire.load_schema(ROOT, 'HEAD', temp / 'native', temp / 'native')
  profile = wire.load_schema(ROOT, 'HEAD', temp / 'profile', temp / 'native', profile=True)
  yield native[1], profile[1]


def test_fe10_roundtrip(schemas):
  checks = wire.profile_checks(*schemas)
  assert set(checks) == {v.split(':')[0] for v in wire.FE_EVENTS.values()}
  assert sum(map(len, checks.values())) == 18
  for name, pairs in checks.items():
    for direction, result in pairs.items():
      assert result['sample_matches'], (name, direction, result)


@pytest.mark.parametrize('name', wire.MODEL_EVENTS)
def test_missing_velocity_is_not_an_equivalent_action(schemas, name):
  native, profile = schemas
  original = wire.CASES[name]
  action = {k: v for k, v in original['action'].items() if k != 'desiredVelocity'}
  data = wire.encode(profile, name, {**original, 'action': action})
  assert wire.check(native, name, data, original)['mismatches'] == ['action.desiredVelocity']


def test_no_union_reinterpretation(schemas):
  native, profile = schemas
  data = wire.encode(profile, 'youtubeRoadEncodeData', wire.CASES['youtubeRoadEncodeData'])
  assert wire.check(native, 'carrotMan', data, wire.CASES['carrotMan'])['mismatches'] == ['Event']


@pytest.mark.parametrize('old,new', [
  ('struct ModelDataV2 {', 'struct ModelDataV2 {\n  parallaxHead @27 :Text;'),
  ('struct DrivingModelData {', 'struct DrivingModelData {\n  occupied @8 :Bool;'),
  ('youtubeRoadEncodeData @152', 'chestnutState @152'),
  ('desiredVelocity @3 :Float32;', 'desiredVelocity @3 :Int32;'),
])
def test_reject_modified_source(old, new):
  original = wire.git(ROOT, 'show', 'HEAD:openpilot/cereal/log.capnp')
  with pytest.raises(ValueError):
    wire.fe_profile(original.replace(old, new))
