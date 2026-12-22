"""Use the original NEXO action functions and serialization path with synthetic trajectories."""
from pathlib import Path

import numpy as np
import pytest

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.fill_model_msg import fill_driving_model_data
from openpilot.selfdrive.modeld.tests import test_nexo_action_curvature as actions
from openpilot.tools.nexo_upgrade import fe_car, wire

ROOT = Path(__file__).resolve().parents[3]
fe_functions = actions.action_functions


def test_fe_car_self_check(tmp_path):
  parser, fe, versions = fe_car.read_car(ROOT, 'HEAD', tmp_path / 'fe', 'opendbc_repo/')
  assert fe_car.buttons(fe, fe) == {'cases': 30, 'matched': 30, 'mismatches': []}
  assert len(versions) == 6
  assert sum(r[0] == 'Ecu.eps' for r in versions) == sum(r[0] == 'Ecu.fwdCamera' for r in versions) == 2


def test_invalid_firmware_rejected():
  for value in ('[]', '[b"x", b"x"]', '["not bytes"]', 'unknown()'):
    text = 'FW_VERSIONS = {CAR.HYUNDAI_NEXO_1ST_GEN: {(Ecu.eps, 0x7d4, None): '+value+'}}'
    with pytest.raises(ValueError):
      fe_car.firmware(text)


def test_fe_actions_through_both_schemas(tmp_path, fe_functions):
  native_parser, native = wire.load_schema(ROOT, 'HEAD', tmp_path / 'native', tmp_path / 'native')
  profile_parser, profile = wire.load_schema(ROOT, 'HEAD', tmp_path / 'profile', tmp_path / 'native', profile=True)
  count = 0
  for speed in (0., .1, .3, .301, .5, 1., 1.5, 2., 2.499, 2.5, 3., 10., 30.):
    for lateral in (None, -.1, 0., .1):
      for smoothing in (0., .3):
        action = vars(actions.run_action(fe_functions, speed, lateral, smoothing))
        expected = {k: float(np.float32(v)) if k != 'shouldStop' else v for k, v in action.items()}
        assert set(expected) == set(wire.ACTION)
        for schema in (native, profile):
          model = schema.Event.new_message(valid=True)
          msg = model.init('modelV2')
          msg.frameId = count
          msg.action = action
          msg.position.x = [float(t*speed) for t in ModelConstants.T_IDXS]
          msg.position.y = msg.position.z = [0.]*ModelConstants.IDX_N
          msg.laneLineProbs = [0., .25, .5, 0.]
          msg.laneLines = [{'y': [y]} for y in (-3., -1., 1., 3.)]
          result = schema.Event.new_message()
          result.init('drivingModelData')
          fill_driving_model_data(result, model)
          with native.Event.from_bytes(result.to_bytes()) as frame:
            assert frame.valid and frame.which() == 'drivingModelData' and frame.drivingModelData.frameId == count
            assert frame.drivingModelData.action.to_dict() == expected
        count += 1
  assert count == 104


def test_unknown_and_renamed_buttons(tmp_path):
  original = tmp_path / 'original'
  fe_parser, fe, _ = fe_car.read_car(ROOT, 'HEAD', original, 'opendbc_repo/')
  changed = tmp_path / 'changed.capnp'
  source = (original / 'car.capnp').read_text().replace('gapAdjustCruise @11;', 'anotherButton @11;')
  changed.write_text(source.replace('paddleRight @14;', ''))
  parser = fe_car.capnp.SchemaParser()
  other = parser.load(str(changed), imports=[str(original)])
  result = fe_car.buttons(fe, other)
  assert result['matched'] == 26
  assert {(v['type'], v['decoded_as'], v['pressed']) for v in result['mismatches']} == {
    (key, actual, state) for key, actual in [('gapAdjustCruise', 'anotherButton'), ('paddleRight', None)] for state in (False, True)
  }
