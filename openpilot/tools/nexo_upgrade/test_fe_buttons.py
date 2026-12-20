"""Exercise existing FE scenarios with the real ButtonEvent schema, outside the protected opendbc tree."""
import pytest
from opendbc.car import ButtonType
from opendbc.car.hyundai.tests import test_nexo_ai_cruise as cases


@pytest.mark.parametrize('scenario', [
  cases.test_repeated_physical_plus_minus_updates_retained_target,
  cases.test_brake_returns_to_med_and_retains_speed_for_resume,
  cases.test_cancel_steps_from_speed_control_to_med_then_off,
  cases.test_brake_pedal_event_is_suppressed_only_while_nexo_med_is_available,
  cases.test_card_uses_unset_speed_in_med_and_manager_speed_when_enabled,
  cases.test_experimental_auto_switch_runs_only_in_speed_control_with_hysteresis,
  cases.test_experimental_icon_requires_nexo_speed_control_and_actual_mode,
], ids=lambda fn: fn.__name__)
def test_fe_schema(scenario, monkeypatch):
  # The original fixture omits gapAdjustCruise, which is read before cancel.
  # Only replace the fixture in this test, never the controller or the assertions.
  monkeypatch.setattr(cases, 'ButtonType', ButtonType)
  monkeypatch.setattr(cases, 'BUTTONS', {1: ButtonType.accelCruise, 2: ButtonType.decelCruise,
                                       3: ButtonType.gapAdjustCruise, 4: ButtonType.cancel})
  scenario()
