import sys
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

CLUSTER_DIR = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(CLUSTER_DIR))

from cluster_usb_display import (
  TURZX_BRIGHTNESS_COMMAND_MAX,
  TuringUsbDisplay,
  _transparent_h264_overlay_png,
)


def successful_response(command_id: int) -> bytes:
  return bytes((command_id, 0xC8)) + bytes(510)


def recording_display(*, brightness: int = 80, orientation: int = 0):
  display = TuringUsbDisplay(brightness=brightness)
  display.orientation = orientation
  display.dev = object()
  calls = []

  def send(command_id, name, fields=None, **kwargs):
    calls.append((command_id, name, fields, kwargs))
    return successful_response(command_id)

  display._send_command = send
  return display, calls


def test_runtime_brightness_uses_captured_sync_then_command_14(monkeypatch):
  display, calls = recording_display(brightness=65)
  monkeypatch.setattr("cluster_usb_display.time.sleep", lambda _seconds: None)

  assert display.set_brightness(64)
  assert [call[0] for call in calls] == [10, 14]
  assert all(call[3]["expect_response"] is False for call in calls)
  assert calls[1][2] == {8: int(64 / 100 * TURZX_BRIGHTNESS_COMMAND_MAX)}
  assert display.brightness == 64


def test_runtime_orientation_uses_captured_sync_then_command_13(monkeypatch):
  display, calls = recording_display(orientation=0)
  monkeypatch.setattr("cluster_usb_display.time.sleep", lambda _seconds: None)

  assert display.set_orientation(2)
  assert [call[0] for call in calls] == [10, 13]
  assert all(call[3]["expect_response"] is False for call in calls)
  assert calls[1][2] == {8: 2}
  assert display.orientation == 2


def test_runtime_orientation_ignores_unsupported_values():
  display, calls = recording_display(orientation=2)

  assert not display.set_orientation(1)
  assert not display.set_orientation(3, force=True)
  assert calls == []
  assert display.orientation == 2


def test_preopen_orientation_is_carried_by_h264_setup_without_setting_transaction(monkeypatch):
  display = TuringUsbDisplay()
  assert not display.set_orientation(2)
  assert display.orientation == 2

  display.dev = object()
  calls = []
  display._send_optional_command = (
    lambda command_id, name, fields=None, **kwargs:
      calls.append((command_id, name, fields, kwargs))
  )
  display._send_frame_no_ack = (
    lambda command_id, frame, **kwargs:
      calls.append((command_id, "clear-overlay", {8: len(frame)}, kwargs))
  )
  display._h264_chunk_size = lambda _requested: 202752
  monkeypatch.setattr("cluster_usb_display.time.sleep", lambda _seconds: None)

  assert display.start_h264_stream() == 202752
  assert [call[0] for call in calls] == [10, 111, 112, 13, 14, 52, 102, 15]
  orientation = next(call for call in calls if call[0] == 13)
  assert orientation[2] == {8: 2}
  assert calls[4][2] == {8: int(80 / 100 * TURZX_BRIGHTNESS_COMMAND_MAX)}
  assert all(call[3].get("no_ack_gap_s") == 0.0 for call in calls[:6])
  assert calls[6][3] == {"drain_input": True}
  assert calls[7][3]["no_ack_gap_s"] == 0.0


def test_h264_clear_overlay_matches_captured_shape_and_size():
  png = _transparent_h264_overlay_png()

  assert len(png) == 3585
  assert png[:8] == b"\x89PNG\r\n\x1a\n"
  assert int.from_bytes(png[16:20], "big") == 464
  assert int.from_bytes(png[20:24], "big") == 1920


def test_h264_stop_uses_bounded_nonblocking_status_drain():
  display, calls = recording_display()
  display._send_optional_command = (
    lambda command_id, name, fields=None, **kwargs:
      calls.append((command_id, name, fields, kwargs))
  )

  display.stop_h264_stream()

  assert [call[0] for call in calls] == [123, 122, 122]
  assert all(call[3]["no_ack_gap_s"] == 0.080 for call in calls)
  assert all(call[3]["no_ack_drain_attempts"] == 1 for call in calls)


def test_connected_marker_clears_before_even_failed_encoder_teardown(capsys):
  from cluster_profile import close_session_resources, restore_gc_after_run

  # Execute the actual cleanup with a stalled/failing encoder; no renderer or
  # USB hardware is loaded by this focused regression.
  path = CLUSTER_DIR / 'main.py'
  tree = ast.parse(path.read_text(encoding='utf-8'))
  run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_demo')
  cleanup = next(node.finalbody for node in ast.walk(run) if isinstance(node, ast.Try)
                 and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                         and child.func.id == 'close_session_resources'
                         for statement in node.finalbody for child in ast.walk(statement)))
  events = []

  def close():
    # The session helper catches callback failures. Check order outside it.
    events.append('encoder')
    raise RuntimeError('encoder teardown failed')

  namespace = dict(_set_cluster_hud_connected=lambda state: events.append(('connected', state)),
                   close_session_resources=close_session_resources, restore_gc_after_run=restore_gc_after_run,
                   previous_gc_thresholds=None, signal_installed=False, gc_hook=None,
                   network_address_provider=SimpleNamespace(close=lambda: None), cluster_core_usage_sampler=None,
                   controller=None, route_tools_window=None, route_source=None, live_source=None, navi_source=None,
                   h264_pipeline=SimpleNamespace(close=close), usb_pipeline=None,
                   usb_display=SimpleNamespace(close=lambda: events.append('usb')),
                   renderer=SimpleNamespace(release_nv12_dmabuf_output=lambda: events.append('dmabuf'),
                                            close=lambda: events.append('renderer')))
  with pytest.raises(RuntimeError, match='original render failure'):
    try:
      raise RuntimeError('original render failure')
    finally:
      exec(compile(ast.Module(body=cleanup, type_ignores=[]), str(path), 'exec'), namespace)
  assert events == [('connected', False), 'dmabuf', 'encoder', 'usb', 'renderer']
  assert 'encoder teardown failed' in capsys.readouterr().out
