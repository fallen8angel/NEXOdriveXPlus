"""DATA-only boot-screen adapter; APP's recovery screen remains untouched."""
import base64
from contextlib import contextmanager
from pathlib import Path
import signal
import sys
import time

from openpilot.tools.jetson.display_owner import bound_panel_heap, hud_requested, panel_owner
from openpilot.tools.jetson.snapshot import read_snapshot
from openpilot.tools.jetson.state import RUNTIME, atomic_json, read_fresh

MIRROR = RUNTIME / 'panel-settings.json'


def mirror_setting(value):
  """Only the orientation and the original snapshot time may leave the renderer."""
  try:
    mode = int(base64.b64decode(value['params'].get('ClusterHudMirror', ''), validate=True) or b'0') & 1
    return {'updated': value['updated'], 'mirror': mode}
  except (ValueError, KeyError, TypeError, AttributeError):
    return None


def persist_mirror(setting, now):
  # The boot fallback consumes a setting, never a heartbeat. A delayed
  # supervisor pass must not replace a more recent boot-display decision.
  try:
    saved = read_fresh(MIRROR, float('inf'), now, 128)
    if saved is not None and type(saved.get('mirror')) is int and saved['mirror'] in (0, 1):
      if saved['updated'] > setting['updated'] or saved['mirror'] == setting['mirror']:
        return saved['mirror']
    atomic_json(MIRROR, setting)
    return setting['mirror']
  except OSError:
    return None


def remember_mirror(value):
  setting = mirror_setting(value)
  return persist_mirror(setting, setting['updated']) if setting is not None else None


def mirror_mode():
  mode = remember_mirror(read_snapshot())
  if mode is not None:
    return mode
  return int((read_fresh(MIRROR, float('inf')) or {}).get('mirror', 0)) & 1


def panel_frame(frame, mode=None):
  from PIL import Image
  mode = mirror_mode() if mode is None else mode
  # Mirror in landscape coordinates BEFORE portrait upload, like FFmpeg HUD.
  return frame.transpose(Image.Transpose.ROTATE_270 if mode & 1 else Image.Transpose.TRANSVERSE)


def _consume_boot_frame(frame):
  # Vendor main keeps the last landscape frame in a local while the HUD owns
  # the panel. Only this single-use callback owns it, never panel_frame callers.
  try:
    return panel_frame(frame)
  finally:
    frame.close()


@contextmanager
def _boot_panel_owner():
  with panel_owner() as acquired:
    yield acquired
  # Never delay the HUD's USB lock or trim on the polling / frame paths.
  if acquired and hud_requested():
    try:
      from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
      trim_glibc_heap()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
      pass  # The diagnostic display must work without allocator support.


def diagnostic_panel(original):
  from openpilot.tools.jetson.panel_events import observed_panel
  class Panel(observed_panel(original, 'boot')):
    last_receipt = None

    def send_jpeg(self, frame):
      super().send_jpeg(frame)
      now = time.monotonic()
      if self.last_receipt is None or now - self.last_receipt >= 5:
        self.last_receipt = now
        try:
          atomic_json(RUNTIME / 'boot-panel-write.json', {'updated': now})
        except OSError:
          pass  # Telemetry is optional; it must never interrupt the boot screen.

    # NEXO's USB class predates the vendor _usbgpu_reset_protected hook.
    # Enforce the boot screen's no-reset policy at the actual methods too.
    def _reset_and_reconnect(self):
      raise RuntimeError('Boot display retries without resetting USB')

    def _handle_frame_error(self, error):
      raise RuntimeError('Boot display write failed; release panel and retry') from error
  return Panel


def prepare():
  """Compose the exact boot path without opening USB (also used by preflight)."""
  root = Path(__file__).resolve().parents[3]
  sys.path.insert(0, str(root / 'openpilot/selfdrive/carrot/cluster'))
  sys.path.insert(0, str(root / 'carrot-server/tools/jetlink'))
  import boot_display as vendor
  import cluster_usb_display as usb
  # Vendor main imports this lazily. Include it in the import preflight too.
  import openpilot.common.usbgpu_bus_lock as bus
  bus.USBGPU_BUS_LOCK_PATH = '/run/carrot-jetlink-display/usb.lock'
  usb.TuringUsbDisplay = diagnostic_panel(usb.TuringUsbDisplay)
  vendor.hud_requested, vendor.panel_owner = hud_requested, _boot_panel_owner
  vendor.panel_frame = _consume_boot_frame
  render = vendor.render
  vendor.render = lambda status, **kw: render(status, root=root, **kw)
  return vendor


def main():
  vendor = prepare()
  def stop(*_):
    raise SystemExit(0)  # Run vendor finally: close USB before unlocking.
  signal.signal(signal.SIGTERM, stop)
  # Keep the large landscape and portrait surfaces off the retained
  # heap during Offroad display. Never tune the preflight interpreter.
  bound_panel_heap(1 << 20)
  vendor.main()


if __name__ == '__main__':
  main()
