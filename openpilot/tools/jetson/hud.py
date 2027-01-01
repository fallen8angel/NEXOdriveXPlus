"""Launch the unchanged NEXO renderer with process-local read-only adapters.

Based on the snapshot adapter approach in Carrot tools/jetlink/hud.py. NEXO
additions retain SPAS12, local timestamp translation, side/reverse cameras and
the original crop/size settings. No adapters are installed in vehicle processes.
"""
import base64
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
import types

from openpilot.tools.jetson.snapshot import (SERVICES, PARAMS, MEMORY_PARAMS, HUD_INPUT_LEASE_S, read_snapshot,
                                             MIN_TRUSTED_WALL_EPOCH, MAX_TRUSTED_WALL_EPOCH)
from openpilot.tools.jetson.state import RUNTIME, atomic_json, finite, read_fresh
from openpilot.tools.jetson import hud_events
from openpilot.tools.jetson.hud_encoder import PictureExpired, record_encoder_expiry, waiting_frame
from openpilot.tools.jetson.hud_pipeline_trace import HUD_TRACE


class SnapshotUnavailable(ConnectionError):
  """Input expiry is a wait condition, not a failed USB panel."""


class RenderExpired(SnapshotUnavailable):
  """Fresh receiver data cannot make an old rendered frame fresh again."""


EncoderStalled = hud_events.EncoderStalled


RENDER_TIMING = {}
_STARTUP = {}
_vehicle_source = None
_scene_snapshot = None
KST = timezone(timedelta(hours=9))


def hud_clock_text(value=None, *, monotonic_now=None):
  """Show the Comma's trusted Korean wall time, never Jetson's boot-time RTC.

  The sender captures a Unix epoch with its monotonic HUD snapshot. The Jetson
  attaches its own receive/expiry monotonic timestamp, so the small elapsed
  time here is entirely within the Jetson clock domain. No cross-device
  monotonic subtraction and no setting of any device system clock.
  """
  if value is None:
    value = read_snapshot()
  if not isinstance(value, dict):
    return '--:--:--'
  epoch, received = value.get('wall_time_unix'), value.get('updated')
  if (not finite(epoch) or not MIN_TRUSTED_WALL_EPOCH <= epoch < MAX_TRUSTED_WALL_EPOCH
      or not finite(received)):
    return '--:--:--'
  age = (time.monotonic() if monotonic_now is None else monotonic_now) - received
  if not 0 <= age < .5:
    return '--:--:--'
  return datetime.fromtimestamp(epoch + age, tz=KST).strftime('%H:%M:%S')


_FIRST_STAGES = {
  'render_to_image.get_capture_target': 'target',
  'render_to_image.draw_to_target': 'draw',
  'stroked_text_texture_cache.flush': 'text',
  'render_to_image.get_portrait_upload_target': 'portrait',
  'render_to_image.gpu_upload_transform': 'rotate',
  'render_to_image.readback_upload_texture': 'readback',
}


@contextmanager
def _first_capture(renderer, context, index):
  """Sample Carrot's own render stages before yielding to the encoder, including expired renders."""
  renderer.set_profile_enabled(True)
  start = time.monotonic()
  try:
    with context as frame:
      end = time.monotonic()
      stages = {_FIRST_STAGES[k]: round(ms, 3) for k, ms in renderer.profile_samples()
                if k in _FIRST_STAGES and finite(ms) and ms >= 0}
      if 'draw' in stages:
        record = dict(index=index, at=end, elapsed_ms=round((end - start) * 1000, 3), stages=stages)
        _STARTUP['captures'] = [*_STARTUP.get('captures', []), record][-2:]
      yield frame
  finally:
    renderer.set_profile_enabled(False)
    renderer.clear_profile_samples()


def _snapshot_retry_budget(now):
  # Scene acquisition and the post-render session check can both miss.
  # On the 10 Hz FE panel, share one cutoff from the last complete
  # picture. Leave the final 50 ms for encoding and panel dispatch. This
  # only bounds retries, never the age of an accepted vehicle snapshot.
  until = RENDER_TIMING.get('snapshot_retry_until')
  return .12 if until is None else max(0., min(.12, until - now))


class _ExpiredPortrait(Exception):
  """Skip a private upload that can only be replaced by a waiting picture."""


@contextmanager
def _guard_portrait(renderer, context, deadline):
  with ExitStack() as stack:
    renderer._fe_portrait_deadline = deadline
    try:
      frame = stack.enter_context(context)
    except _ExpiredPortrait as expired:
      frame = (None, *expired.args)
    finally:
      del renderer._fe_portrait_deadline
    yield frame


def _record_input_change(event):
  try:
    atomic_json(RUNTIME / 'hud-input.json', event)
  except OSError:
    pass
  try:
    print('HUD input ' + json.dumps(event, separators=(',', ':')), flush=True)
  except (OSError, ValueError):
    pass  # A closed diagnostic stream cannot terminate the panel or mask a USB error.


def guarded_capture(capture, source_for_frame=None, startup=None):
  last_mode, last_source, last_gap = None, {}, None
  remaining_profiles = 2
  @contextmanager
  def render(*args, **kwargs):
    nonlocal last_mode, last_source, last_gap, remaining_profiles
    started = time.monotonic()
    source = read_snapshot() if source_for_frame is None else source_for_frame()
    context = capture(*args, **kwargs)
    if (source_for_frame is not None and args and kwargs.get('portrait_upload') is True
        and getattr(getattr(args[0], '_get_portrait_upload_target', None), '_fe_guard', False) is True):
      deadline = started if source is None else min(started, source['updated']) + HUD_INPUT_LEASE_S
      context = _guard_portrait(args[0], context, deadline)
    if remaining_profiles and args and _STARTUP.get('ready'):
      remaining_profiles -= 1
      renderer = args[0]
      if (getattr(renderer, 'profile_enabled', None) is False
          and all(callable(getattr(renderer, name, None)) for name in ('set_profile_enabled', 'profile_samples', 'clear_profile_samples'))
          and not renderer.profile_samples()):
        context = _first_capture(renderer, context, 2 - remaining_profiles)
    with ExitStack() as after_capture, context as frame:
      now = time.monotonic()
      rendered = now
      RENDER_TIMING['render_ms'] = (now - started) * 1000
      # Check the input used to start this capture, not a newer snapshot that
      # may have arrived while a slow render was in progress.
      remaining = source['updated'] + .5 - now if source is not None else None
      source_fresh = frame[0] is not None and remaining is not None and 0 < remaining <= .5
      current = None
      if source_fresh:
        # The Comma producer can survive a receiver reconnect. Its session
        # alone cannot validate the old picture against a new NCM HELLO.
        current = read_snapshot(refresh_after=now) if 'hud_ncm_session' in source else read_snapshot()
      rechecked = False
      if source_fresh and current is None:
        checked = time.monotonic()
        budget = min(_snapshot_retry_budget(checked), min(source['updated'], started) + .5 - checked)
        if budget > 0:
          current = wait_for_snapshot(budget, interval=.015, disconnected=receiver_disconnected, until=checked + budget)
          rechecked = True
      now = time.monotonic()
      remaining = source['updated'] + .5 - now if source is not None else None
      elapsed = now - started
      RENDER_TIMING['render_expired'] = elapsed >= .5
      changed = current is not None and source.get('hud_ncm_session') != current.get('hud_ncm_session')
      fresh = current is not None and not changed and 0 < remaining <= .5 and source.get('session') == current.get('session')
      mode = 'vehicle' if fresh and elapsed < .5 else 'waiting_data'
      RENDER_TIMING.update(encode_lease_remaining_s=remaining,
                           portrait_upload=kwargs.get('portrait_upload', False), flip_x=kwargs.get('flip_x', False))
      if source is not None:
        last_source = {k: source[k] for k in ('session', 'sent', 'updated', 'hud_link') if k in source}
      reason = None
      if mode == 'waiting_data':
        link = read_fresh(RUNTIME / 'ncm-display.json', float('inf')) or {}
        state = link.get('source_state') or {}
        rx = link.get('last_hud_rx')
        reason = ('tcp_interrupted' if link.get('state') in ('retrying', 'waiting_comma_ncm', 'disabled')
                  else 'render_expired' if elapsed >= .5
                  else 'receiver_session_changed' if changed
                  else 'receiver_unavailable' if link.get('state') != 'connected' or now - link.get('updated', 0) >= 2
                  else 'snapshot_producer_stalled' if state.get('reason') == 'snapshot_producer_stalled'
                  else 'received_snapshot_expired' if finite(rx) and 0 <= now - rx < .5
                  else 'hud_receive_delayed')
      same_vehicle = mode == last_mode == 'vehicle'
      if rechecked:
        # A recovered read can still stall on the same trace lock as input().
        # Keep the original timestamp and lease. Preserve transition order.
        if same_vehicle:
          after_capture.callback(HUD_TRACE.event, 'render_snapshot_recheck', now=now, remaining_s=remaining)
        else:
          HUD_TRACE.event('render_snapshot_recheck', now=now, remaining_s=remaining)
      if mode != last_mode or (reason and last_gap and reason != last_gap['reason']):
        if reason:
          from openpilot.tools.jetson.health import boot_identity
          last_gap = {'event': 'snapshot_expired', 'reason': reason, 'jetson_mono': now,
                      'jetson_boot_id': boot_identity(), 'source': last_source,
                      'tcp_state': link.get('state'), 'last_transport_error': link.get('last_transport_error'),
                      'last_hud_rx': rx, 'source_state': state, 'received_frame': link.get('hud_link'),
                      'rx_gap_s': link.get('hud_rx_gap_s'), 'store_ms': link.get('hud_store_ms')}
        # Carrot submits to FFmpeg inside the capture context. Record the
        # input time now, but defer file and log I/O until RGBA is released.
        event = {'updated': now, 'pid': os.getpid(), 'mode': mode, 'last_gap': last_gap}
        after_capture.callback(_record_input_change, event)
        last_mode = mode
      age = now - source['updated'] if source is not None else None
      if same_vehicle:
        # Only the input timestamp changes. Allow FFmpeg to encode while
        # waiting for the trace lock. Keep transitions ahead of submission.
        after_capture.callback(HUD_TRACE.input, mode, age_s=age, now=now)
      else:
        HUD_TRACE.input(mode, reason=reason, age_s=age, now=now)
      RENDER_TIMING.update(capture_mono=now, display_mode=mode, input_gap=last_gap,
                           render_bounds=(started, rendered, now) if mode == 'vehicle' else None,
                           frame_expires_mono=source['updated'] + .5 if mode == 'vehicle' else None)
      if elapsed >= .5 or not fresh:
        if startup is not None:
          startup.cancel()
        # A slow capture or expired input must never emit stale vehicle pixels.
        # Use the visible neutral waiting frame rather than an all-black frame:
        # a black replacement is indistinguishable from a lost USB/panel output.
        # Preserve the current renderer/encoder ownership during this gap.
        _, width, height = frame
        yield waiting_frame(width, height, kwargs.get('portrait_upload', False), kwargs.get('flip_x', False),
                            offline=reason == 'tcp_interrupted'), width, height
      else:
        if startup is not None:
          if startup_input_fresh(_scene_snapshot, now) and startup_input_fresh(current, now):
            frame = startup.compose(frame, _scene_snapshot, current,
                                    portrait=kwargs.get('portrait_upload', False), flip_x=kwargs.get('flip_x', False))
          else:
            startup.cancel()
        yield frame
  return render


def startup_input_fresh(value, now):
  # Packet freshness alone cannot renew the older vehicle/alert messages in it.
  from openpilot.tools.jetson.gear_view import fresh_service
  try:
    return bool(value and all(fresh_service(value, name, now) for name in ('carState', 'selfdriveState')))
  except (KeyError, TypeError, ValueError):
    return False


def failure_reason(error):
  """The encoder thread wraps callback exceptions; retain the root cause."""
  seen = set()
  while error is not None and id(error) not in seen:
    seen.add(id(error))
    if isinstance(error, hud_events.PanelFailure):
      return error.hud_reason
    if isinstance(error, ImportError):
      return 'renderer_import_failed'
    if isinstance(error, EncoderStalled):
      return 'encoder_output_stalled'
    if isinstance(error, RenderExpired):
      return 'render_expired'
    if isinstance(error, SnapshotUnavailable):
      return 'snapshot_expired'
    if isinstance(error, SystemExit) and error.code == 0:
      return 'hud_disabled'
    if 'display is busy' in str(error) or 'panel ownership unavailable' in str(error):
      return 'panel_busy'
    error = error.__cause__ or error.__context__
  return 'renderer_error'


def wait_for_snapshot(timeout=2., clock=time.monotonic, sleep=time.sleep, *, interval=.05, disconnected=None, until=None):
  started = clock()
  deadline = started + timeout
  if until is not None:
    # The previous read already missed. Do not reacquire the snapshot
    # lock after preemption has consumed the shared picture budget.
    deadline = min(deadline, until)
    if started >= deadline:
      return None
  value = read_snapshot()
  while value is None and clock() < deadline:
    if disconnected is not None and disconnected():
      break
    remaining = deadline - clock()
    if remaining <= 0:
      break
    sleep(min(interval, remaining))
    # A receiver check or a late wake-up can exhaust the retry budget.
    # This guard applies only to optional retries, never USB enable checks.
    woke = clock()
    if until is not None and woke >= deadline:
      break
    # A scheduled 15 ms retry must not reuse the 20 ms cached miss.
    value = read_snapshot(refresh_after=woke)
  return value


def receiver_disconnected():
  link = read_fresh(RUNTIME / 'ncm-display.json', 2.) or {}
  return (link.get('state') in ('retrying', 'waiting_comma_ncm', 'disabled') or
          (link.get('source_state') or {}).get('reason') == 'snapshot_producer_stalled')


@contextmanager
def _heartbeat_session():
  """One supervised child, one status writer, at most one pending heartbeat."""
  import threading
  from copy import deepcopy
  condition = threading.Condition()
  path = RUNTIME / 'hud-status.json'
  pending = None
  stopping = False
  connected = True
  cutoff = -1.

  def publish(status):
    nonlocal pending, connected, cutoff
    if type(status) is bool:
      with condition:
        connected = status
        if not connected:
          cutoff, pending = time.monotonic(), None
          path.unlink(missing_ok=True)
      return
    try:
      snapshot = deepcopy(status)
    except (MemoryError, RuntimeError, TypeError, ValueError):
      return  # A missing diagnostic is preferable to delaying the next picture.
    with condition:
      if connected and not stopping and snapshot['updated'] > cutoff:
        pending = snapshot
        condition.notify()

  def write():
    nonlocal pending
    # Disconnect can revoke a write even while the filesystem is stalled.
    # Only the final rename and disconnect's unlink need to be serialized.
    staged = path.with_name(f'hud-status.{os.getpid()}.{threading.get_native_id()}.pending')
    while True:
      with condition:
        while not stopping and pending is None:
          condition.wait()
        if stopping:
          return
        current, pending = pending, None
      try:
        atomic_json(staged, current)
        with condition:
          if connected and not stopping and current['updated'] > cutoff:
            os.replace(staged, path)
            continue
      except (OSError, TypeError, ValueError, MemoryError):
        pass  # Retry at the next completion with its original timestamp.
      finally:
        del current
      try:
        staged.unlink(missing_ok=True)
      except OSError:
        pass

  try:
    worker = threading.Thread(target=write, name='hud-heartbeat', daemon=True)
    worker.start()
  except (RuntimeError, OSError, MemoryError):
    yield  # Retain the original synchronous publisher.
    return
  DisplayParams.heartbeat = staticmethod(publish)
  try:
    yield
  finally:
    with condition:
      stopping = True
      condition.notify()
    worker.join(timeout=.5)
    DisplayParams.heartbeat = None


class DisplayParams:
  heartbeat = None

  def __init__(self, *args, **kwargs):
    self.values = {}
    self.clock_shift = 0.

  def get(self, key, *args, **kwargs):
    value = read_snapshot()
    if key == 'TrafficLight':
      lamp = value.get('nav_lamp') if value else None
      if isinstance(lamp, dict) and finite(lamp.get('ts')):
        return json.dumps({**lamp, 'ts': lamp['ts'] + value['updated'] - value['sent']}).encode()
      return None
    if value is not None:
      self.values = value.get('params', {})
      self.clock_shift = value['updated'] - value['sent']
    if key not in PARAMS + MEMORY_PARAMS:
      return None
    raw = self.values.get(key)
    decoded = base64.b64decode(raw, validate=True) if raw is not None else None
    if key == 'CarrotNaviDebug' and decoded:
      data = json.loads(decoded)
      if isinstance(data, dict) and finite(data.get('receivedMono')):
        data['receivedMono'] += self.clock_shift
        decoded = json.dumps(data, allow_nan=False).encode()
    return decoded

  def get_bool(self, key, *args, **kwargs):
    return self.get(key) in (b'1', b'True')

  def get_int(self, key, *args, **kwargs):
    try:
      return int(self.get(key) or 0)
    except ValueError:
      return 0

  def get_float(self, key, *args, **kwargs):
    try:
      return float(self.get(key) or 0)
    except ValueError:
      return 0.

  def put_bool_nonblocking(self, key, value):
    if key != 'ClusterHudConnected':
      raise ValueError('HUD parameters are read-only')
    # Only a local display marker. Never write a vehicle Params value.
    if (publish := self.heartbeat) is not None:
      return publish(bool(value))
    if not value:
      (RUNTIME / 'hud-status.json').unlink(missing_ok=True)


def shifted_event(log, raw, shift, expected):
  with log.Event.from_bytes(raw) as reader:
    if reader.which() != expected:
      raise ValueError('HUD service identity mismatch')
    event = reader.as_builder()
  event.logMonoTime = max(0, int(event.logMonoTime + shift * 1e9))
  return event


class RemoteSubMaster:
  def __init__(self, services):
    from openpilot.cereal import log
    self.log = log
    self.services = services
    self.data = {}
    self.updated = dict.fromkeys(services, False)
    self.valid = dict.fromkeys(services, False)
    self.alive = dict.fromkeys(services, False)
    self.recv_time = dict.fromkeys(services, 0.)
    self.logMonoTime = dict.fromkeys(services, 0)
    self.generations = {}
    self.last_received = None
    self.gap_after = None
    self.vehicle_lamps = ()
    for name in services:
      event = log.Event.new_message()
      if name in ('can', 'sendcan'):
        event.init(name, 0)
      else:
        event.init(name)
      self.data[name] = event

  def __getitem__(self, key):
    return getattr(self.data[key], key)

  def update(self, timeout=0):
    self.updated = dict.fromkeys(self.services, False)
    started = time.monotonic()
    value = read_snapshot()
    # The live scene's SubMaster consumes this snapshot before rendering.
    # A fresher snapshot arriving during scene preparation cannot renew it.
    if 'carState' in self.services and 'radarState' in self.services:
      global _vehicle_source, _scene_snapshot
      # In the final 10 Hz interval, a params/panel cache hit may hide a
      # replacement already written by the receiver. Recheck once, before
      # decoding any service. No polling or renewal of an existing picture.
      if value is not None and started - value['updated'] >= HUD_INPUT_LEASE_S - .1:
        value = read_snapshot(refresh_after=started)
      elif (value is None and self.last_received is not None and self.gap_after != self.last_received
            and 0 <= time.monotonic() - self.last_received[1] <= .65):
        # Give a replacement one receive interval before rendering the waiting screen.
        # Only the normal fresh snapshot reader can supply the next scene.
        self.gap_after = self.last_received
        started = time.monotonic()
        budget = _snapshot_retry_budget(started)
        # A miss after the last completed picture's cutoff already used
        # this tick. Never queue a second snapshot read before the warning.
        if budget > 0:
          value = wait_for_snapshot(budget, interval=.015, disconnected=receiver_disconnected, until=started + budget)
        HUD_TRACE.event('snapshot_read_recovered' if value else 'snapshot_read_unavailable',
                        wait_s=time.monotonic() - started)
      _scene_snapshot = value
      _vehicle_source = {k: value[k] for k in ('session', 'sent', 'updated', 'hud_link', 'hud_ncm_session') if k in value} if value else None
    if value is None:
      self.vehicle_lamps = ()
      self.valid = dict.fromkeys(self.services, False)
      self.alive = dict.fromkeys(self.services, False)
      return
    if 'radarState' in self.services and value.get('vehicle_lamps'):
      from openpilot.tools.jetson.lamp_worker import visible
      self.vehicle_lamps = visible(value, time.monotonic())
    else:
      self.vehicle_lamps = ()
    received = (value['session'], value['updated'])
    if received == self.last_received:
      return
    self.last_received = received
    shift = value['updated'] - value['sent']
    for name in self.services:
      if name not in SERVICES + ('can',):
        continue
      self.valid[name] = value['valid'].get(name) is True
      self.alive[name] = value['alive'].get(name) is True
      self.recv_time[name] = value['received'].get(name, 0.) + shift
      mono = value['mono'].get(name, 0)
      self.logMonoTime[name] = max(0, int(mono + shift * 1e9))
      generation = (value['session'], mono)
      if generation == self.generations.get(name) or name not in value['events']:
        continue
      raw = base64.b64decode(value['events'][name], validate=True)
      self.data[name] = shifted_event(self.log, raw, shift, name)
      if name == 'carrotNavi':
        # Carrot tools/jetlink/hud.py (d3102568). Preserve the speed item's
        # age on the FE receiver clock, even if only another item changed.
        meta = self.data[name].carrotNavi.speed.meta
        if meta.present:
          received_ns = round(value['updated'] * 1e9)
          age_ns = round(value['sent'] * 1e9) - meta.receivedMonoTimeNanos
          if meta.receivedMonoTimeNanos and 0 <= age_ns < received_ns:
            meta.receivedMonoTimeNanos = received_ns - age_ns
          else:
            meta.present = False
      self.generations[name] = generation
      self.updated[name] = True


class ParkingSocket:
  def __init__(self):
    self.generation = None

  def receive_event(self):
    from openpilot.cereal import log
    value = read_snapshot()
    if value is None or 'can' not in value['events']:
      return None
    generation = (value['session'], value['mono'].get('can'))
    if generation == self.generation:
      return None
    self.generation = generation
    return shifted_event(log, base64.b64decode(value['events']['can'], validate=True),
                         value['updated'] - value['sent'], 'can')


class VehicleStats:
  """Keep the main HUD CPU/memory/disk figures about Comma, as before."""
  def __init__(self, *args, **kwargs):
    self.sm = RemoteSubMaster(['deviceState'])

  def sample(self, now=None):
    from cluster_system_monitor import SystemStats
    self.sm.update()
    if not self.sm.alive['deviceState'] or not self.sm.valid['deviceState']:
      return SystemStats()
    ds = self.sm['deviceState']
    def percent(value):
      return float(value) if finite(value) and 0 <= value <= 100 else None
    cores = tuple(percent(v) for v in ds.cpuUsagePercent)
    valid = [v for v in cores if v is not None]
    free = percent(ds.freeSpacePercent)
    return SystemStats(cpu_core_percents=cores, cpu_used_percent=sum(valid) / len(valid) if valid else None,
                       memory_used_percent=percent(ds.memoryUsagePercent),
                       disk_used_percent=100 - free if free is not None else None)

  def close(self):
    pass


def shifted_media(log, events, value, now=None):
  if value is None:
    return []
  now = time.monotonic() if now is None else now
  shift = value['updated'] - value['sent']
  return [shifted_event(log, event.to_bytes(), shift, 'carrotNaviMedia') for event in events[:32]
          if 0 <= now - (event.logMonoTime / 1e9 + shift) < 2]


def event_from_bytes(raw, schema=None):
  from openpilot.cereal import log
  schema = log.Event if schema is None else schema
  with schema.from_bytes(raw) as reader:
    return reader.as_builder()


def install_adapters(native=False):
  import openpilot.cereal as cereal
  # Native USB receives events from Carrot's ordered media socket. The
  # protected Jetson image deliberately has no vehicle msgq/Params binaries.
  # Only the legacy TCP bridge needs the compiled local messaging runtime.
  original = None
  if not native:
    from openpilot.cereal import messaging as original
  params = types.ModuleType('openpilot.common.params')
  params.Params = DisplayParams
  sys.modules[params.__name__] = params
  import openpilot.common as common
  common.params = params
  messaging = types.ModuleType('openpilot.cereal.messaging')
  messaging.SubMaster = RemoteSubMaster

  def sub_sock(service, **kwargs):
    if service == 'can':
      return ParkingSocket()
    if service == 'carrotNaviMedia':
      if native:
        from hud_navi import RemoteMediaSocket
        return RemoteMediaSocket()
      return original.sub_sock(service, addr='127.0.0.1', **kwargs)
    raise ValueError(f'unsupported HUD subscription: {service}')

  def drain(sock, **kwargs):
    if native:
      # Navigation was produced on Comma's clock, like vehicle snapshots.
      return shifted_media(cereal.log, sock.drain(), read_snapshot())
    out = []
    # Bound renderer work even during a media burst or missing display.
    for _ in range(32):
      event = original.recv_one_or_none(sock)
      if event is None:
        break
      out.append(event)
    return out

  messaging.sub_sock = sub_sock
  messaging.recv_one_or_none = lambda sock: sock.receive_event()
  messaging.drain_sock = drain
  messaging.log_from_bytes = event_from_bytes if native else original.log_from_bytes
  sys.modules[messaging.__name__] = messaging
  cereal.messaging = messaging

  import cluster_live_camera
  from openpilot.tools.jetson.camera import RemoteCamera
  cluster_live_camera.LiveRoadCamera = RemoteCamera
  # This factory override stays in this Jetson renderer process. It does not
  # import VisionIPC or create a local driver camera / DM process on Jetson.
  import cluster_renderer
  from openpilot.tools.jetson.startup_animation import StartupAnimation
  startup = None
  try:
    startup = StartupAnimation(defer_decode=True, trim_after_playback=native and os.environ.get('NEXO_PANEL_OWNER') == '1')
    import atexit
    atexit.register(startup.close)
  except (OSError, RuntimeError) as error:
    print('HUD startup initialization failed:', type(error).__name__, flush=True)
  cluster_renderer.ClusterUiRenderer.render_to_rgba_buffer = guarded_capture(
    cluster_renderer.ClusterUiRenderer.render_to_rgba_buffer, lambda: _vehicle_source, startup)
  cluster_renderer.SystemStatsSampler = VehicleStats
  cluster_renderer.ClusterUiRenderer._create_reverse_camera = lambda self: RemoteCamera(driver=True)
  from openpilot.tools.jetson.nexo_experimental_indicator import install as install_exp_indicator
  install_exp_indicator(cluster_renderer)
  from openpilot.tools.jetson.gear_view import install as install_gear_view
  install_gear_view(cluster_renderer, lambda: _scene_snapshot, hud_clock_text)
  # Jetson-side 2D observations are HUD-only: never publish to modelV2, CAN,
  # planning or vehicle actuators. With no fresh detector output draw nothing.
  from openpilot.tools.jetson.hud_observations import install as install_hud_observations
  install_hud_observations(cluster_renderer)
  from openpilot.tools.jetson.jetlink_ai_indicator import install as install_jetlink_ai_indicator
  install_jetlink_ai_indicator(cluster_renderer)


def hud_requested(value):
  """Use one fresh snapshot for both admission and each panel transmission."""
  if value is None:
    return False
  try:
    params = value['params']
    onroad = base64.b64decode(params.get('IsOnroad', ''), validate=True)
    debug = base64.b64decode(params.get('ClusterHudDebug', ''), validate=True)
    return onroad in (b'1', b'True') or int(debug or b'0') > 0
  except (ValueError, TypeError, KeyError):
    return False


def hud_brightness(resolve):
  # ClusterHudBrightness=0 selects automatic brightness. Comma can report
  # screenBrightnessPercent=0 while the independently powered HUD is active.
  last_lit, held = None, False
  def brightness(setting, source, *, auto_enabled):
    nonlocal last_lit, held
    level = resolve(setting, source, auto_enabled=auto_enabled)
    if auto_enabled and setting == 0 and source is not None and level == 0:
      if not held:
        from openpilot.tools.jetson.panel_events import record
        record('vehicle', 'auto_brightness_zero_held', reason='comma_auto_brightness')
      held = True
      return last_lit if last_lit is not None else resolve(0, None, auto_enabled=True)
    held = False
    if level > 0:
      last_lit = level
    return level
  return brightness


def display_class(original, *, native=False, supervised_trace=False):
  from openpilot.tools.jetson.panel_events import observed_panel
  class Display(observed_panel(original, 'vehicle')):
    next_status = 0.
    _supervised_trace = native and supervised_trace
    _stream_brightness = None
    _bound_retries = False
    _completed_picture = None
    _sending_picture = False
    _preparing_picture = False
    _first_chunk_deadline = None

    def start_h264_stream(self, requested_chunk_size=0):
      self._stream_brightness = None
      self._sending_picture = False
      self._completed_picture = None
      RENDER_TIMING.pop('snapshot_retry_until', None)
      trial = os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL')
      self._bound_retries = os.environ.get('NEXO_PANEL_OWNER') == '1' and (trial == '1' or (native and trial is None))
      result = super().start_h264_stream(requested_chunk_size)
      self._stream_brightness = (self.brightness, None, None)
      return result

    def stop_h264_stream(self):
      self._bound_retries = False
      RENDER_TIMING.pop('snapshot_retry_until', None)
      self._stream_brightness = None
      return super().stop_h264_stream()

    @staticmethod
    def _next_picture_due(since, completed, now):
      return completed is not None and since < completed < since + .1 and now < completed + .1

    def _picture_has_priority(self, since, now):
      if self._preparing_picture or self._sending_picture:
        return True
      # When the writer left a request pending after a complete picture,
      # the next access unit may still be in FFmpeg. Give that picture the
      # rest of its own tick. Never renew this allowance on later writes.
      return self._next_picture_due(since, self._completed_picture, now)

    def set_brightness(self, brightness, *, force=False):
      # The cluster asks before rendering, after selecting the scene. Two
      # empty USB drains plus sync can consume 60 ms of its original lease.
      # Only the render thread publishes a target. The USB writer applies it
      # between pictures, keeping the original atomic sync/brightness pair.
      target = self._stream_brightness
      if target is None:
        return super().set_brightness(brightness, force=force)
      level, since, _ = target
      if not force and level == self.brightness == brightness:
        return False
      now = time.monotonic()
      if level == self.brightness:
        since = None
      ordinary = not force and self.brightness > 0 and 0 < brightness <= 100
      if ordinary and (since is None or now < since + .1 or self._picture_has_priority(since, now)):
        self._stream_brightness = (brightness, now if since is None else since, now)
        return brightness != level
      # Never defer off, wake or forced settings. When progress stalls,
      # apply the latest poll between pictures.
      with self._usb_lock:
        # A picture may have started while the render thread waited for USB.
        if ordinary and self._picture_has_priority(since, time.monotonic()):
          self._stream_brightness = (brightness, since, now)
          return brightness != level
        changed = super().set_brightness(brightness, force=force)
        self._stream_brightness = (self.brightness, None, None)
        return changed

    def flush_hud_brightness(self, idle=None):
      target = self._stream_brightness
      if target is not None and target[0] != self.brightness:
        with self._usb_lock:
          target = self._stream_brightness
          # The producer can queue the next picture while this writer
          # waits for USB. Recheck before starting the atomic setting pair.
          if target is not None and (idle is None or idle()):
            # The next render polls before its capture enters the FIFO.
            # A late status update on the previous picture must not put a
            # 60 ms setting ahead of that capture. Keep the original cutoff.
            # The first request sets the cutoff. A later poll can belong
            # to the next capture even if the requested level is unchanged.
            _, since, polled = target
            completed = self._completed_picture
            if idle is not None and since is not None and completed is not None and completed < polled:
              now = time.monotonic()
              if polled <= now and (now < since + .1 or self._next_picture_due(since, completed, now)):
                return
            super().set_brightness(target[0])

    def open(self):
      hud_events.record('usb_open')
      try:
        result = super().open()
      except Exception as error:
        HUD_TRACE.event('panel_open_failed', error_type=type(error).__name__)
        raise hud_events.PanelFailure(error, 'usb_open') from error
      HUD_TRACE.event('panel_open')
      hud_events.record('renderer_start')
      return result

    def _write_h264_payload(self, payload):
      # Both vendor ACK modes arrive here under the USB lock, after any
      # input drain and packet assembly. Only an entirely unsent IDR may
      # be replaced. Once OUT starts, even a short write is a panel error.
      if self._first_chunk_deadline is not None:
        now = time.monotonic()
        if now >= self._first_chunk_deadline:
          raise PictureExpired(now)
        self._first_chunk_deadline = None
      return super()._write_h264_payload(payload)

    def _send_hud_chunk(self, *args, **kwargs):
      value = read_snapshot()
      # Input loss is handled BEFORE encoding by guarded_capture. Arbitrarily
      # dropping an H264 chunk would corrupt the decoder's reference stream.
      # A fresh explicit disable still releases ownership to the boot display.
      if value is not None and not hud_requested(value):
        self._stream_brightness = None
        raise SystemExit(0)
      # The enable check itself may take the last few ms. Only before
      # the first chunk can the writer still replace a whole picture.
      deadline = RENDER_TIMING.pop('first_chunk_deadline', None)
      started = time.monotonic()
      if deadline is not None and started >= deadline:
        raise PictureExpired(started)
      self._first_chunk_deadline = deadline
      try:
        return super().send_h264_chunk(*args, **kwargs), value, started
      except Exception as error:
        # TuringUsbDisplay wraps dispatch failures in RuntimeError.
        if self._first_chunk_deadline is not None and isinstance(error.__cause__, PictureExpired):
          raise error.__cause__ from None
        self._stream_brightness = None
        record_encoder_expiry(RENDER_TIMING)
        HUD_TRACE.event('panel_write_failed', error_type=type(error).__name__)
        raise hud_events.PanelFailure(error, 'panel_write') from error
      finally:
        self._first_chunk_deadline = None

    def send_h264_chunk(self, *args, **kwargs):
      # An ordinary brightness poll can spend 60 ms on USB while the writer
      # reads the enable flag. Reserve the picture before that read, not
      # just inside the per-chunk vendor lock. Never defer off/wake/force.
      self._sending_picture = True
      more = False
      try:
        result, value, started = self._send_hud_chunk(*args, **kwargs)
        now = time.monotonic()  # Sample completion before allowing the next setting.
        more = not RENDER_TIMING.get('output_final_chunk', True)
        if not more and self._preparing_picture:
          self._completed_picture = now
      finally:
        self._sending_picture = more
      if more:
        return result
      if self._bound_retries:
        RENDER_TIMING['snapshot_retry_until'] = now + .1
      # Timestamp the completed warning before diagnostics, and keep the
      # original expiry ahead of the corresponding panel transition.
      record_encoder_expiry(RENDER_TIMING)
      HUD_TRACE.panel(now=now, mode=RENDER_TIMING.get('output_mode'), reason=RENDER_TIMING.get('output_reason'),
                      marks=RENDER_TIMING.pop('output_marks', None),
                      render_bounds=RENDER_TIMING.pop('output_render_bounds', None))
      mode = RENDER_TIMING.get('output_mode', RENDER_TIMING.get('display_mode'))
      hud_events.record('waiting_data' if mode == 'waiting_data' else 'streaming')
      if now >= self.next_status:
        try:
          from openpilot.tools.jetson import boot_display
          # The final chunk already checked the enable flag. Do not block
          # the next IDR on a second snapshot lock.
          received = value.get('updated') if value else None
          remember = getattr(boot_display, 'remember_mirror', None)
          mirror = None
          if remember is None:
            boot_display.mirror_mode()  # Legacy boot adapter.
          elif finite(received) and 0 <= time.monotonic() - received < HUD_INPUT_LEASE_S:
            if self._supervised_trace:
              mirror = boot_display.mirror_setting(value)
            else:
              remember(value)
          trace = HUD_TRACE.snapshot(now=now)
          if _STARTUP.get('ready'):
            # Retain these bounded points even after the short history rolls
            # over. Older management helpers already return the full trace.
            trace['startup_memory'] = _STARTUP
          status = {'updated': now, 'pid': os.getpid(), 'last_panel_send_mono': now, 'physical_hud_verified': False,
                    'snapshot_age_s': started - received if finite(received) else None,
                    'panel_send_ms': (now - started) * 1000, **RENDER_TIMING,
                    'display_mode': mode, 'hud_pipeline_trace': trace, 'boot_mirror': mirror}
          if self._supervised_trace and (publish := DisplayParams.heartbeat) is not None:
            publish(status)
          else:
            atomic_json(RUNTIME / 'hud-status.json', status)
          # The supervisor copies the trace from the heartbeat. Do not
          # repeat the diagnostic write on the USB path.
          if not self._supervised_trace:
            atomic_json(RUNTIME / 'hud-pipeline-trace.json', trace)
        except OSError:
          pass  # Optional diagnostics must not tear down a successful panel write.
        self.next_status = now + .5
      return result

  return Display


def run_owned_session(run, owner):
  # Keep the shared panel lock while rendering the safe in-session waiting
  # screen. Explicit disable, actual output failure or service stop releases it.
  hud_events.record('ownership_wait')
  with owner(hud=True) as acquired:
    if not acquired:
      raise RuntimeError('Carrot panel ownership unavailable')
    return run()


def _startup_memory():
  """Jetson monotonic time, process RSS/high-water and global availability, all in KiB."""
  try:
    from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
    rss = meminfo_bytes(Path('/proc/self/status'), ('VmRSS', 'VmHWM'))
    available = meminfo_bytes(fields=('MemAvailable',))['MemAvailable_bytes']
    return (round(time.monotonic(), 4), rss['VmRSS_bytes'] >> 10, rss['VmHWM_bytes'] >> 10, available >> 10)
  except Exception:
    return None


def _startup_point(stage):
  """Before imports and after asset trim only. No procfs work while drawing."""
  try:
    from openpilot.tools.jetson.hud_memory import service_counters
    memory = _startup_memory()
    if memory:
      groups = service_counters()
      if -.001 <= time.monotonic() - memory[0] <= .25:
        _STARTUP[stage] = dict(memory=memory, **groups)
  except Exception:
    pass  # Never let an optional observation interfere with renderer startup.


def observe_font(load, rl=None):
  """Measure and optionally compact only the first native Korean atlas, before any draws."""
  measured = False

  def wrapped(*args, **kwargs):
    nonlocal measured
    if measured:
      return load(*args, **kwargs)
    if (rl is not None and len(args) == 1 and getattr(args[0], '_owns_font', False) is True
        and getattr(sys.modules.get('raylib'), '__version__', None) == '5.5.0.4'):
      # Decode the large FE TPMS icon before the Korean atlas is resident.
      # The renderer skips loaded textures and retries missing ones at open.
      preload = getattr(args[0], '_load_drive_status_textures', None)
      if callable(preload):
        try:
          preload()
        except Exception:
          pass  # Fall through to the ordinary renderer initialization.
      # Before the larger Korean atlas is allocated. Never touch a shared
      # fallback font. CPU masks are only deferred behind both verified cache hooks.
      try:
        from openpilot.tools.jetson.hud_font import compact, defer_latin
        if compact(args[0]._font, rl, latin=True):
          defer_latin(args[0], rl)
      except Exception:
        pass  # Keep the original texture on an unsupported binding or driver.
    before = _startup_memory()
    candidate = None
    if rl is not None and len(args) == 1 and not kwargs:
      try:
        from openpilot.tools.jetson.hud_font import direct
        candidate = direct(args[0], rl, load.__globals__.get('KOREAN_FONT_BASE_SIZE'))
      except Exception:
        pass  # Use the original loader on any unsupported binding, font or driver.
    result = candidate[0] if candidate is not None else load(*args, **kwargs)
    measured = True
    if result is not None and rl is not None:
      if candidate is not None:
        converted, elapsed = True, candidate[1]
      else:
        started = time.monotonic()
        try:
          from openpilot.tools.jetson.hud_font import compact
          converted = compact(result, rl)
        except Exception:
          converted = False
        elapsed = (time.monotonic() - started)*1000
      if converted and getattr(result.texture, 'height', None) in (2048, 4096):
        RENDER_TIMING['start_font_rows'] = result.texture.height
      RENDER_TIMING.update(start_font_r8=int(converted), start_font_copy_ms=round(elapsed, 3))
    after = _startup_memory()
    if result is not None and before and after:
      RENDER_TIMING['start_font'] = (before, after)
    return result
  return wrapped


def _defer_follow_icon(renderer):
  """Only the optional gap widget uses this texture in the pinned FE renderer."""
  import hashlib
  import weakref
  from openpilot.tools.jetson.hud_font import FE_RENDERER_SHA

  load = getattr(type(renderer), '_load_follow_vehicle_texture', None)
  draw = getattr(type(renderer), '_draw_follow_vehicle_icon', None)
  if (not load or not draw or renderer._follow_vehicle_texture is not None
      or (renderer.width, renderer.height) != (1920, 480)
      or '_draw_follow_vehicle_icon' in vars(renderer) or '_load_follow_vehicle_texture' in vars(renderer)
      or load.__code__.co_filename != draw.__code__.co_filename
      or hashlib.sha256(Path(load.__code__.co_filename).read_bytes()).hexdigest() != FE_RENDERER_SHA):
    return
  owner = weakref.ref(renderer)

  def first_draw(x, y):
    obj = owner()
    del obj._draw_follow_vehicle_icon
    load(obj)  # Keep the original missing-file fallback and normal close ownership.
    return draw(obj, x, y)

  def defer_once():
    obj = owner()
    del obj._load_follow_vehicle_texture
    obj._draw_follow_vehicle_icon = first_draw

  renderer._load_follow_vehicle_texture = defer_once


def _install_quad_buffer(renderer, rl):
  """Use Carrot's strip vertex layout for the FE renderer's two-triangle faces."""
  import hashlib
  from openpilot.tools.jetson.hud_font import FE_RENDERER_SHA

  trial = os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL')
  native = (trial is None and os.environ.get('NEXO_PANEL_OWNER') == '1'
            and RENDER_TIMING.get('native_panel_heap') is True and RENDER_TIMING.get('native_frame_heap') is True)
  if (not native and trial != '1') or (renderer.width, renderer.height) != (1920, 480) or '_draw_quad' in vars(renderer):
    return
  draw = type(renderer)._draw_quad
  triangle, allocate = rl.rl.DrawTriangle3D, rl.ffi.new
  if (not callable(triangle) or not callable(allocate) or draw.__globals__.get('rl') is not rl
      or hashlib.sha256(Path(draw.__code__.co_filename).read_bytes()).hexdigest() != FE_RENDERER_SHA):
    return
  rl_color = draw.__globals__['rl_color']

  # _draw_nexo_ego submits each two-sided face twice, reversing
  # the same frozen Vec3 objects. Share just that pair's CFFI array.
  vec = draw.__globals__.get('Vec3')
  frozen = getattr(getattr(vec, '__dataclass_params__', None), 'frozen', False)
  previous = scratch = None

  def quad(p0, p1, p2, p3, color):
    nonlocal previous, scratch
    last, previous = previous, None
    tint = rl_color(color)
    if last is not None and p0 is last[3] and p1 is last[2] and p2 is last[1] and p3 is last[0]:
      points = last[4]
      triangle(points[3], points[2], points[1], tint)
      triangle(points[3], points[1], points[0], tint)
      return
    # The private panel draws on one thread. DrawTriangle3D takes Vector3
    # by value, so a moving pose can overwrite all four slots after return.
    # Retain the owning CFFI array alongside its four borrowed elements.
    if scratch is None:
      points = allocate('struct Vector3[4]', [(p.x, p.y, p.z) for p in (p0, p1, p2, p3)])
      if native and frozen:
        scratch = points, tuple(points)
        points = scratch[1]
    else:
      points = scratch[1]
      a, b, c, d = points
      a.x, a.y, a.z = p0.x, p0.y, p0.z
      b.x, b.y, b.z = p1.x, p1.y, p1.z
      c.x, c.y, c.z = p2.x, p2.y, p2.z
      d.x, d.y, d.z = p3.x, p3.y, p3.z
    triangle(points[0], points[1], points[2], tint)
    triangle(points[0], points[2], points[3], tint)
    if frozen and type(p0) is vec and type(p1) is vec and type(p2) is vec and type(p3) is vec:
      previous = p0, p1, p2, p3, points

  # Keep Carrot's identity checks, interleaved points and LRU order. The
  # longest reuse distance in the FE replay is 64. A miss always rebuilds
  # the current geometry. Do not change the shared renderer's 256 limit.
  from collections import OrderedDict
  pack = getattr(type(renderer), '_triangle_strip_points_for', None)
  cache = getattr(renderer, '_triangle_strip_point_cache', None)
  if (native and type(cache) is OrderedDict and not cache and '_triangle_strip_points_for' not in vars(renderer)
      and getattr(pack, '__globals__', None) is draw.__globals__ and pack.__code__.co_filename == draw.__code__.co_filename):
    class PanelStrips(OrderedDict):
      def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if len(self) > 64:
          self.popitem(last=False)

    renderer._triangle_strip_point_cache = PanelStrips()
    _install_panel_strips(renderer, rl, draw)

  renderer._draw_quad = quad
  _install_label_buffer(renderer, rl, draw)
  if native and frozen:
    _install_ego_mesh(renderer, rl, draw)
    _install_panel_rect(renderer, rl, draw)


def _install_ego_mesh(renderer, rl, draw):
  """Retain one exact two-sided FE body mesh, never a rendered frame."""
  import weakref
  cls = type(renderer)
  body = getattr(cls, '_draw_nexo_ego', None)
  shadow = getattr(cls, '_draw_vehicle_shadow', None)
  box = draw.__globals__.get('VehicleBox')
  if (not getattr(getattr(box, '__dataclass_params__', None), 'frozen', False)
      or any(name in vars(renderer) for name in ('_draw_nexo_ego', '_draw_vehicle_shadow'))
      or any(getattr(fn, '__globals__', None) is not draw.__globals__ or fn.__code__.co_filename != draw.__code__.co_filename
             for fn in (body, shadow))):
    return
  owner = weakref.ref(renderer)
  tint, triangle = draw.__globals__['rl_color'], rl.rl.DrawTriangle3D
  previous = mesh = None

  class Faces(list):
    _draw_vehicle_shadow = shadow
    previous = None

    def _draw_quad(self, a, b, c, d, color):
      # The pinned FE body reverses the same frozen vertices for the
      # back face. Share storage, never the winding order or tint.
      last, self.previous = self.previous, None
      if last is not None and a is last[3] and b is last[2] and c is last[1] and d is last[0]:
        points, v0, v1, v2, v3, _ = self[-1]
        self.append((points, v3, v2, v1, v0, tint(color)))
        return
      points = rl.ffi.new('struct Vector3[4]', [(p.x, p.y, p.z) for p in (a, b, c, d)])
      # Keep the array alive with its four borrowed CFFI views. Indexing
      # the array in every triangle would create six views per frame.
      self.append((points, *points, tint(color)))
      self.previous = a, b, c, d

  def render(vehicle):
    nonlocal previous, mesh
    # A changing pose keeps the original draw path. Require two identical
    # frozen boxes (including brake lamps and confidence) to build a mesh.
    if type(vehicle) is not box or vehicle.source or vehicle != previous:
      mesh = None
      previous = vehicle if type(vehicle) is box and not vehicle.source else None
      return body(owner(), vehicle)
    if mesh is None:
      try:
        faces = Faces()
        body(faces, vehicle)
        faces.previous = None
        mesh = faces
      except MemoryError:
        # No triangles submitted yet. Release partial geometry and the
        # exception traceback before drawing once via the original path.
        faces = None
      if mesh is None:
        current = owner()
        if vars(current).get('_draw_nexo_ego') is installed():
          del current._draw_nexo_ego
        return body(current, vehicle)
    for _, a, b, c, d, color in mesh:
      triangle(a, b, c, color)
      triangle(a, c, d, color)

  installed = weakref.ref(render)
  renderer._draw_nexo_ego = render


def _install_panel_strips(renderer, rl, draw):
  # Carrot already packs the points in a CFFI Vector3 array. Use it
  # directly for unshifted FE strips, without recasting the same pointer.
  import weakref
  method = getattr(type(renderer), '_draw_strip', None)
  submit = getattr(rl.rl, 'DrawTriangleStrip3D', None)
  if (not callable(submit) or '_draw_strip' in vars(renderer)
      or getattr(method, '__globals__', None) is not draw.__globals__ or method.__code__.co_filename != draw.__code__.co_filename):
    return
  owner, tint = weakref.ref(renderer), draw.__globals__['rl_color']

  def strip(mesh):
    obj = owner()
    if mesh.x_offset_m != 0.:
      return method(obj, mesh)
    n = min(len(mesh.left), len(mesh.right))
    if n >= 2:
      points, count = obj._triangle_strip_points_for(mesh, n)
      submit(points, count, tint(mesh.color))

  renderer._draw_strip = strip


def _install_panel_rect(renderer, rl, draw):
  # As with the raw text path, the private GL thread can overwrite this
  # rectangle after both by-value submissions. Keep Carrot's 12 segments.
  method = getattr(type(renderer), '_rounded_rect', None)
  solid = getattr(rl.rl, 'DrawRectangleRounded', None)
  border = getattr(rl.rl, 'DrawRectangleRoundedLinesEx', None)
  if (not callable(solid) or not callable(border) or '_rounded_rect' in vars(renderer)
      or getattr(method, '__globals__', None) is not draw.__globals__ or method.__code__.co_filename != draw.__code__.co_filename):
    return
  tint = draw.__globals__['rl_color']
  try:
    rect = rl.ffi.new('struct Rectangle *')
  except MemoryError:
    return

  def rounded(x, y, width, height, radius, fill, outline=None, outline_width=1.):
    rect.x, rect.y, rect.width, rect.height = x, y, width, height
    roundness = max(0., min(1., radius / max(1., min(width, height))))
    solid(rect[0], roundness, 12, tint(fill))
    if outline is not None and outline_width > 0:
      border(rect[0], roundness, 12, outline_width, tint(outline))

  renderer._rounded_rect = rounded


def _install_label_buffer(renderer, rl, draw):
  # Carrot draws stroked labels with the raw DrawTextEx entry point. Use
  # the same by-value call for plain labels on this one renderer only.
  plain = getattr(type(renderer), '_draw_text', None)
  raw = getattr(renderer, '_raw_draw_text_ex', None)
  if (not getattr(renderer, '_raw_stroked_text_enabled', False) or not callable(raw)
      or raw is not getattr(rl.rl, 'DrawTextEx', None) or '_draw_text' in vars(renderer)
      or getattr(plain, '__globals__', None) is not draw.__globals__
      or plain.__code__.co_filename != draw.__code__.co_filename):
    return
  import weakref
  owner = weakref.ref(renderer)
  position = rl.ffi.new('struct Vector2 *')
  rl_color = draw.__globals__['rl_color']

  def label(text, x, y, size, color, anchor='left'):
    if not text:
      return
    obj = owner()
    if not obj._raw_stroked_text_enabled or obj._raw_draw_text_ex is not raw:
      return plain(obj, text, x, y, size, color, anchor)
    font = obj._font_for_text(text)
    spacing = max(1., size * .02)
    width, height = obj._measure_text(text, size, spacing, font)
    if anchor in ('center', 'right'):
      x = x - (width * .5 if anchor == 'center' else width)
    if anchor in ('left', 'center', 'right'):
      y = y - height * .5
    position.x, position.y = x, y
    raw(font, text.encode('utf-8'), position[0], size, spacing, rl_color(color))

  renderer._draw_text = label


def _prepare_draws(renderer, rl):
  """Exercise the FE shader paths on the verified private FBO, before taking a snapshot."""
  target = renderer._capture_target
  wheel = renderer._lfa_active_texture
  font = renderer._font
  if not (target.depth.id and wheel and wheel.id and font and font.texture.id):
    return
  # Only draw to the existing scratch target. Do not render a synthetic scene,
  # advance HUD state, enqueue a frame or touch the USB writer.
  rl.begin_texture_mode(target)
  try:
    rl.clear_background(rl.BLANK)
    camera = rl.Camera3D(rl.Vector3(0, 0, 2), rl.Vector3(0, 0, 0), rl.Vector3(0, 1, 0), 45., 0)
    rl.begin_mode_3d(camera)
    try:
      rl.draw_triangle_3d(rl.Vector3(-.1, 0, 0), rl.Vector3(.1, 0, 0), rl.Vector3(0, .1, 0), rl.WHITE)
    finally:
      rl.end_mode_3d()
    rl.draw_rectangle_rounded(rl.Rectangle(1, 1, 46, 9), 1., 12, rl.WHITE)
    rl.draw_texture_rec(font.texture, rl.Rectangle(0, 0, 8, 8), rl.Vector2(1, 1), rl.WHITE)
    rl.draw_texture_pro(wheel, rl.Rectangle(0, 0, wheel.width, wheel.height), rl.Rectangle(0, 0, 40, 40),
                        rl.Vector2(0, 0), 5., rl.WHITE)
  finally:
    try:
      rl.rl_draw_render_batch_active()
      rl.clear_background(rl.BLANK)
    finally:
      rl.end_texture_mode()


def _empty_panel_background(renderer):
  # Only this FE asset is fully transparent. The pinned draw function
  # returns on None, before drawing speed, gear or any other overlay.
  if RENDER_TIMING.get('native_panel_heap') is not True:
    return None
  import hashlib
  from openpilot.tools.jetson.hud_font import FE_RENDERER_SHA
  try:
    loader = type(renderer)._load_icon_texture
    draw = type(renderer)._draw_speed_panel_bg
    if ((renderer.width, renderer.height) != (1920, 480)
        or '_load_icon_texture' in vars(renderer) or '_draw_speed_panel_bg' in vars(renderer)
        or renderer._speed_bg_texture is not None or draw.__code__.co_filename != loader.__code__.co_filename
        or hashlib.sha256(Path(draw.__code__.co_filename).read_bytes()).hexdigest() != FE_RENDERER_SHA):
      return None
    path = draw.__globals__['SPEED_BG_PATH']
    if (path.stat().st_size == 3329 and
        hashlib.sha256(path.read_bytes()).hexdigest() == '95f069c3afa810e6f4fb0f78cfe9509837c9e333bd7f7a16b90d094535b7eef1'):
      return path
  except (AttributeError, KeyError, OSError, TypeError):
    pass
  return None


def _open_hidden(open_renderer, renderer, rl, kwargs):
  # Only in the dedicated Jetson USB child. The full-size scene and upload
  # targets are separate FBOs. Avoid an unused 1920x480 X11 back buffer.
  init = rl.init_window

  def init_hidden(width, height, title):
    rl.init_window = init  # Restore before loading fonts, GL assets or another window.
    if (width, height) == (1920, 480):
      return init(32, 32, title)
    return init(width, height, title)

  empty = _empty_panel_background(renderer)
  if empty is not None:
    load = renderer._load_icon_texture
    def load_visible(path, label):
      return None if path == empty else load(path, label)
    renderer._load_icon_texture = load_visible
  rl.init_window = init_hidden
  try:
    return open_renderer(renderer, **kwargs)
  finally:
    if empty is not None and renderer._load_icon_texture is load_visible:
      del renderer._load_icon_texture
    if rl.init_window is init_hidden:
      rl.init_window = init


def portrait_target(get_target, rl):
  """The private USB rotation pass only draws a 2D quad. Keep depth on the 3D scene."""
  def load(renderer, width=None, height=None):
    supported = (renderer.width, renderer.height) == (1920, 480) and width in (462, 464) and height == 1920
    # The scene, texture flush and web mirror have already run. Skip only
    # the private rotation and readback if this capture cannot be shown.
    deadline = getattr(renderer, '_fe_portrait_deadline', None)
    if supported and deadline is not None and time.monotonic() >= deadline and rl.rl.rlGetActiveFramebuffer() == 0:
      # Still synchronise the scene FBO. Skipping readback entirely can
      # defer the accumulated draw work to the next live vehicle frame.
      rl.begin_texture_mode(renderer._capture_target)
      try:
        pixel = rl.rl.rlReadScreenPixels(1, 1)
        if pixel:
          rl.rl.MemFree(pixel)
          raise _ExpiredPortrait(width, height)
      finally:
        rl.end_texture_mode()
    if renderer._portrait_upload_target is not None or not supported:
      return get_target(renderer, width, height)
    lib = rl.rl
    frame = texture = 0
    try:
      if lib.rlGetActiveFramebuffer() == 0:
        fmt = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
        frame = lib.rlLoadFramebuffer()
        if frame:
          texture = lib.rlLoadTexture(rl.ffi.NULL, width, height, fmt, 1)
        if texture:
          lib.rlFramebufferAttach(frame, texture, rl.RL_ATTACHMENT_COLOR_CHANNEL0, rl.RL_ATTACHMENT_TEXTURE2D, 0)
          if lib.rlFramebufferComplete(frame):
            target = rl.RenderTexture(frame, rl.Texture(texture, width, height, 1, fmt), rl.Texture())
            rl.set_texture_filter(target.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
            renderer._portrait_upload_target = target
            renderer._portrait_upload_target_size = (width, height)
            frame = texture = 0  # Ownership passed to the normal renderer close/resize path.
            return target
    except Exception:
      pass
    finally:
      if texture:
        lib.rlUnloadTexture(texture)
      if frame:
        lib.rlUnloadFramebuffer(frame)
    return get_target(renderer, width, height)
  try:
    import hashlib
    from openpilot.tools.jetson.hud_font import FE_RENDERER_SHA
    load._fe_guard = (os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL') == '1'
                      and all(callable(getattr(rl.rl, name, None)) for name in ('rlReadScreenPixels', 'MemFree', 'rlGetActiveFramebuffer'))
                      and hashlib.sha256(Path(get_target.__code__.co_filename).read_bytes()).hexdigest() == FE_RENDERER_SHA)
  except (OSError, AttributeError, TypeError, ImportError):
    load._fe_guard = False
  return load


def trim_after_assets(open_renderer, rl=None):
  """Return free glibc pages once after loading fonts/textures, never in the frame loop."""
  measured = False

  def start(renderer, *args, **kwargs):
    nonlocal measured
    initial = _startup_memory() if not measured else None
    if not measured and rl is not None and not args and kwargs.get('hidden') is True:
      # Release import/compilation garbage before GL allocations pin the heap.
      try:
        import gc
        from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
        gc.collect()
        trim_glibc_heap()
      except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
        pass
      if getattr(sys.modules.get('raylib'), '__version__', None) == '5.5.0.4':
        try:
          _defer_follow_icon(renderer)
        except (AttributeError, ImportError, OSError, TypeError):
          pass  # A different renderer keeps the original eager loader.
      from openpilot.tools.jetson.hud_encoder import prepare_muxer
      with prepare_muxer(RENDER_TIMING):
        result = _open_hidden(open_renderer, renderer, rl, kwargs)
    else:
      result = open_renderer(renderer, *args, **kwargs)
    if not measured:
      measured = True
      try:
        started = time.monotonic()
        from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
        from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
        def rss():
          return meminfo_bytes(Path('/proc/self/status'), ('VmRSS',))['VmRSS_bytes'] >> 10
        before = rss()
        released = trim_glibc_heap()
        after = rss()
        RENDER_TIMING.update(start_trim_before_kb=before, start_trim_after_kb=after, start_trim_return=released,
                             start_trim_ms=round((time.monotonic() - started)*1000, 3))
      except Exception:
        # A missing allocator/measurement must never take the display down.
        pass
      if rl is not None and kwargs.get('hidden') is True and getattr(sys.modules.get('raylib'), '__version__', None) == '5.5.0.4':
        # Reuse the first capture target only after the font scratch heap is returned.
        try:
          from openpilot.tools.jetson import hud_tpms
          if hud_tpms.compact(renderer, rl):
            if RENDER_TIMING.get('native_panel_heap') is True:
              try:
                from openpilot.tools.jetson.hud_font import compact_lane
                compact_lane(renderer, rl)
              except (AttributeError, ImportError, MemoryError, OSError, TypeError, ValueError):
                pass  # Still warm up the scene on the original texture.
            _prepare_draws(renderer, rl)
            from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
            trim_glibc_heap()
        except Exception:
          pass  # Unsupported texture, driver or asset. Retain the ordinary renderer.
      if RENDER_TIMING.get('native_panel_heap') is True:
        # Fonts are loaded. Let glibc reuse a full 464 x 1920 RGBA buffer
        # without mapping fresh pages on every capture. No live frame is held.
        from openpilot.tools.jetson.display_owner import bound_panel_heap
        RENDER_TIMING['native_frame_heap'] = bound_panel_heap(4 << 20)
      loaded = _startup_memory()
      if initial and loaded:
        RENDER_TIMING['start_assets'] = (initial, loaded)
      if 'imports' in _STARTUP:
        _startup_point('ready')
        _STARTUP.update(pid=os.getpid(), **{k: v for k, v in RENDER_TIMING.items()
                         if k in ('start_font', 'start_assets', 'start_font_rows', 'start_font_r8', 'start_font_copy_ms',
                                  'native_panel_heap', 'native_frame_heap')})
      if RENDER_TIMING.get('renderer_heap_trial'):
        from openpilot.tools.jetson.hud_encoder import renderer_heap_trial
        RENDER_TIMING['renderer_frame_heap_trial'] = renderer_heap_trial(rendering=True)
      if ((RENDER_TIMING.get('renderer_frame_heap_trial') or RENDER_TIMING.get('native_frame_heap'))
          and kwargs.get('hidden') is True and getattr(sys.modules.get('raylib'), '__version__', None) == '5.5.0.4'):
        try:
          _install_quad_buffer(renderer, rl)
        except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError):
          pass  # Keep the original draw path for an unsupported renderer.
    return result

  return start


def _main():
  import fcntl
  native = '--native-jetlink' in sys.argv
  if native:
    sys.argv.remove('--native-jetlink')
    server_root = Path(os.environ.get('CARROT_JETSON', str(Path.home() / 'carrot-jetson')))
    sys.path.insert(0, str(server_root / 'tools/jetlink'))
  if not native:
    os.environ['ZMQ'] = '1'
    from openpilot.cereal import messaging
    messaging.reset_context()
  root = Path(__file__).resolve().parents[3]
  sys.path.insert(0, str(root / 'openpilot/selfdrive/carrot/cluster'))
  RUNTIME.mkdir(parents=True, exist_ok=True)
  child = '--renderer-child' in sys.argv
  supervised_trace = child and native and '--supervised-trace' in sys.argv
  if supervised_trace:
    sys.argv.remove('--supervised-trace')
  if child:
    sys.argv.remove('--renderer-child')
    import ctypes
    import signal
    parent = os.getppid()
    ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)
    if os.getppid() != parent:
      return
    def stop_child(*_):
      raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop_child)
  if not child:
    import signal
    def stop(*_):
      raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    from openpilot.tools.jetson.supervisor import RendererSupervisor
    from cluster_usb_display import find_supported_usb_product
    command = [sys.executable, '-m', 'openpilot.tools.jetson.hud', '--renderer-child']
    if native:
      command.extend(('--native-jetlink', '--supervised-trace'))
    command.extend(sys.argv[1:])
    from openpilot.tools.jetson.performance_history import PerformanceHistoryMonitor
    with PerformanceHistoryMonitor(), (RUNTIME / 'hud.lock').open('w') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      from openpilot.tools.jetson.lamp_worker import Worker
      lamps = Worker()
      def requested():
        snapshot = read_snapshot()
        wanted = hud_requested(snapshot)
        lamps.tick(snapshot if wanted or snapshot is None else {})
        return wanted
      supervisor = RendererSupervisor(command, requested,
                                      device_ready=lambda: find_supported_usb_product(None) is not None)
      try:
        while True:
          supervisor.tick()
          time.sleep(.25)
      finally:
        supervisor.close()
        lamps.close()
    return
  if child:
    if native and os.environ.get('NEXO_PANEL_OWNER') == '1':
      _startup_point('imports')
    hud_events.record('adapter_import')
    install_adapters(native=native)
    import cluster_renderer
    from openpilot.tools.jetson.hud_observations import install as install_observations
    install_observations(cluster_renderer)
    if native and os.environ.get('NEXO_PANEL_OWNER') == '1':
      cls = cluster_renderer.ClusterUiRenderer
      rl = getattr(cluster_renderer, 'rl', None)
      pinned = getattr(sys.modules.get('raylib'), '__version__', None) == '5.5.0.4'
      if child and pinned and os.environ.get('NEXO_FE_HUD_RENDERER_TRIAL') == '1':
        from openpilot.tools.jetson.hud_encoder import renderer_heap_trial
        RENDER_TIMING['renderer_heap_trial'] = renderer_heap_trial()
      elif child and pinned and callable(getattr(rl, 'init_window', None)):
        from openpilot.tools.jetson.hud_encoder import native_panel_heap
        RENDER_TIMING['native_panel_heap'] = native_panel_heap()
      if pinned and hasattr(rl, 'rl') and callable(getattr(cls, '_get_portrait_upload_target', None)):
        cls._get_portrait_upload_target = portrait_target(cls._get_portrait_upload_target, rl)
      cls.open = trim_after_assets(cls.open, rl if pinned and callable(getattr(rl, 'init_window', None)) else None)
      if callable(getattr(cls, '_load_korean_font', None)):
        if pinned and rl is not None:
          try:
            from openpilot.tools.jetson.hud_font import defer_hangul
            defer_hangul(cluster_renderer, rl)
          except (ImportError, AttributeError, TypeError, OSError):
            pass  # Keep eager CPU glyphs on a different renderer or binding.
        cls._load_korean_font = observe_font(cls._load_korean_font, getattr(cluster_renderer, 'rl', None))
    import main as cluster
    scan = cluster.find_supported_usb_product
    def require_display(expected):
      product = scan(None)  # Actual supported VID/PIDs, no guessed panel model.
      if product is None:
        raise hud_events.PanelFailure(RuntimeError('HUD USB disconnected'), 'usb_open')
      return product

    cluster.find_supported_usb_product = require_display
    cluster.resolved_usb_brightness = hud_brightness(cluster.resolved_usb_brightness)
    cluster.TuringUsbDisplay = display_class(cluster.TuringUsbDisplay, native=native, supervised_trace=supervised_trace)
    # This injection affects only the optional Jetson renderer process.
    # On Comma the original standalone cluster clock stays unchanged.
    cluster.current_wall_clock_text = hud_clock_text
    from openpilot.tools.jetson.hud_encoder import pipeline_class
    cluster.H264UsbPipeline = pipeline_class(cluster.H264UsbPipeline, RENDER_TIMING)
    # Orin Nano uses the existing software encoder; no AGNOS/TICI encoder port.
    sys.argv = [__file__, '--input', 'live', '--output', 'usb', '--fps', '10',
                '--usb-codec', 'h264', '--usb-h264-backend', 'ffmpeg',
                '--usb-h264-ffmpeg-encoder', 'libx264',
                # Carrot's bounded software-encoding worker policy reduces
                # automatic FFmpeg filter/encoder oversubscription on Jetson.
                '--usb-h264-ffmpeg-threads', '1', *sys.argv[1:]]
    if native:
      if os.environ.get('NEXO_PANEL_OWNER') == '1':
        from openpilot.tools.jetson.display_owner import panel_owner
      else:
        # Legacy/non-protected installs have not provisioned the RAM override.
        from display_owner import panel_owner
      def render():
        if supervised_trace:
          with _heartbeat_session():
            return cluster.main(exit_on_error=False)
        return cluster.main(exit_on_error=False)
      def run():
        return run_owned_session(render, panel_owner)
    else:
      def run():
        return cluster.main(exit_on_error=False)
    # GC counters are written by a separate daemon thread and never by HUD draw.
    # This does not modify the cluster's existing GC freeze/restore policy.
    try:
      from openpilot.tools.jetson.hud_gc_observer import start as start_gc_observer
      start_gc_observer()
    except (ImportError, OSError, RuntimeError, ValueError):
      pass  # Optional diagnostics must never block the HUD renderer.
    run()


def main():
  child = '--renderer-child' in sys.argv
  if child:
    hud_events.record('process_start')
  try:
    return _main()
  except (Exception, SystemExit) as error:
    if isinstance(error, SystemExit) and error.code in (None, 0):
      raise
    reason = failure_reason(error)
    stage = hud_events._stage or 'service_start'
    if reason in ('snapshot_expired', 'render_expired'):
      stage = 'snapshot' if reason == 'snapshot_expired' else 'render'
    elif reason == 'usb_write_failed':
      stage = 'panel_write'
    hud_events.record(stage, error, reason, service=not child)
    try:
      atomic_json(RUNTIME / 'hud-exit.json', {'updated': time.monotonic(), 'pid': os.getpid(),
                  'reason': reason, 'stage': stage, 'error_time_unix': time.time(),  # noqa: TID251 - Unix event timestamp, not an interval
                  'error_type': type(error).__name__})
    except OSError:
      pass
    if reason in ('snapshot_expired', 'render_expired', 'panel_busy'):
      raise SystemExit(76 if reason == 'panel_busy' else 75) from error
    if reason == 'hud_disabled':
      raise SystemExit(0) from error
    raise
  finally:
    if child:
      try:
        (RUNTIME / 'hud-status.json').unlink(missing_ok=True)
      except OSError:
        pass


if __name__ == '__main__':
  main()
