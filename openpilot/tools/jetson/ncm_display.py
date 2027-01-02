"""Explicit NCM HUD-only sessions. No engine, model upload, or inference requests."""
import logging
import json
from collections import deque
import math
import os
from pathlib import Path
import sys
import time
import uuid
from types import SimpleNamespace

from openpilot.selfdrive.modeld.jetlink import enabled
from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
from openpilot.selfdrive.modeld.jetlink.display import CAPABILITY, HUD_LIMIT, DisplayPublisher
from openpilot.selfdrive.modeld.jetlink.protocol import Msg, VERSION
from openpilot.tools.jetson.snapshot import HUD_INPUT_LEASE_S, received_snapshot
from openpilot.tools.jetson.state import RUNTIME, SNAPSHOT, atomic_json, decode_json, public_telemetry, read_fresh
from openpilot.tools.jetson.transport.base import LinkTimeout

OPT_IN = Path('/data/nexo_jetson_hud_ncm')
STATUS = RUNTIME / 'ncm-display.json'
DISPLAY_CAPABILITY = 'nexo_display_only_v1'
ACK_CAPABILITY = 'nexo_display_ack_v1'
HELLO_TIMEOUT = 3.
IDLE_TIMEOUT = 5.
# Display-only transport must reconnect promptly after a transient USB-NCM
# dropout. Never shorten the separate model/inference owner's retry policy.
MAX_HUD_RECONNECT_DELAY = 2.
STATE_FRESHNESS_S = .5
STATE_RESPONSE_HARD_S = 2.5
STATE_NO_PROGRESS_S = 3.
# Admission only: give an outstanding STATE a quiet interval before expiry.
STATE_OPTIONAL_ADMISSION_S = .25
HUD_PUMP_S = .02
STATE_MIN_REFRESH_S = 8 * HUD_PUMP_S


def hud_reconnect_delay(failures):
  return min(MAX_HUD_RECONNECT_DELAY, .5 * 2 ** min(max(0, failures), 2))

log = logging.getLogger(__name__)
_diagnostic_events = deque(maxlen=32)
_diagnostic_state = None
_last_observations = {}
_connection_anomalies = _transport_recoveries = 0
_last_transport_error = None
_recovery_pending = False
_process_source_revision = None


def requested(params):
  # Separate explicit display opt-in. Never touch the inference enable file or
  # compete with the old display-only USB gadget owner.
  return OPT_IN.is_file() and not enabled() and not params.get_bool('NexoJetsonUsb')


def publish(state, **values):
  from openpilot.tools.jetson.health import boot_identity
  global _diagnostic_state, _connection_anomalies, _transport_recoveries, _last_transport_error, _recovery_pending
  now = time.monotonic()
  if values.get('error'):
    from openpilot.tools.jetson.state import public_text
    _last_transport_error = {'time_unix': time.time(), 'detail': public_text(values['error']),  # noqa: TID251 - Unix log time only
                             'domain': values.get('error_domain', 'tcp'),
                             'error_type': values.get('error_type'), 'errno': values.get('errno'),
                             'wire_send': values.get('wire_send'), 'usb_link': values.get('usb_link'),
                             'close_evidence': values.get('close_evidence')}
  if state != _diagnostic_state:
    _last_observations.clear()
    if _diagnostic_state == 'connected' and state == 'retrying':
      _connection_anomalies += 1
      _recovery_pending = True
    if state == 'disabled':
      _recovery_pending = False
    _diagnostic_events.append({'at': now, 'pid': os.getpid(), 'state': state, 'previous': _diagnostic_state,
                               'domain': values.get('error_domain'), 'usb_link': values.get('usb_link'),
                               'error': str(values.get('error', ''))[:400], 'waiting_reason': values.get('waiting_reason')})
    _diagnostic_state = state
  if state == 'connected' and values.get('hello_complete') is True and _recovery_pending:
    _transport_recoveries += 1
    _recovery_pending = False
  for key in ('last_hud_tx_mono', 'last_peer_rx_mono', 'peer'):
    if key in values:
      _last_observations[key] = values[key]
  try:
    atomic_json(STATUS, {'updated': now, 'state': state, 'transport': 'ncm-tcp',
                        'pid': os.getpid(), 'boot_id': boot_identity(), 'runtime_source_revision': _process_source_revision,
                        'diagnostic_events': list(_diagnostic_events),
                        'last_transport_error': _last_transport_error,
                        'inference_enabled': False, **_last_observations, **values,
                        'hello_complete': state == 'connected' and values.get('hello_complete') is True,
                        'connection_anomalies': _connection_anomalies, 'transport_recoveries': _transport_recoveries})
  except OSError:
    pass  # ENOSPC/read-only diagnostics cannot terminate a healthy transport.


class DisplaySession:
  def __init__(self, transport, navi, clock=time.monotonic):
    from openpilot.tools.jetson.health import source_revision
    self.source_revision = source_revision()
    self.t, self.navi = transport, navi
    self.clock = clock
    self.last_activity = clock()
    self.startup_session = uuid.uuid4().hex
    self.last_seq, self.hello = -1, False
    self.last_hud = self.last_hud_seq = None
    self.rx_gap = self.store_ms = None
    self.store_recoveries = 0
    self.camera_received = self.camera_capture = None
    self.link = {}
    self.source_state = {}
    self.clock_reject_seq = None
    self.clock_reject_count = 0
    self.clock_recovery_pending = False
    SNAPSHOT.unlink(missing_ok=True)

  def check_alive(self):
    limit = IDLE_TIMEOUT if self.hello else HELLO_TIMEOUT
    if self.clock() - self.last_activity >= limit:
      raise TimeoutError('NCM display idle timeout' if self.hello else 'NCM display HELLO timeout')

  def handle(self, msg):
    self.check_alive()
    if msg.seq <= self.last_seq:
      raise ValueError('Non-increasing display sequence')
    self.last_seq = msg.seq
    if msg.msg_type == Msg.HELLO_REQ:
      if self.hello:
        raise ValueError('Display HELLO already completed')
      request = decode_json(bytes(msg.payload), 1024)
      if request.get('client', {}).get('name') != 'nexo-ncm-display':
        raise ValueError('This host is display-only; inference clients are refused')
      self.t.send_json(Msg.HELLO_RESP, msg.seq, {'protocol': VERSION, CAPABILITY: True,
                       DISPLAY_CAPABILITY: True, ACK_CAPABILITY: True,
                       'jetson_hello_mono': self.clock(),
                       'carrot_hud_v1': True, 'carrot_navi_v1': True})
      self.hello = True
      self.last_activity = self.clock()
      return
    if not self.hello:
      raise ValueError('Display HELLO required')
    if msg.msg_type == Msg.HUD:
      value = received_snapshot(decode_json(bytes(msg.payload), HUD_LIMIT), self.startup_session)
      if not isinstance(value.get('session'), str) or len(value['session']) != 32:
        raise ValueError('Invalid HUD generation')
      value['updated'] = self.clock()
      self.rx_gap = None if self.last_hud is None else value['updated'] - self.last_hud
      link = value.get('hud_link', {})
      if link:
        produced, sent = link.get('comma_produced_mono'), link.get('comma_tx_mono')
        if (type(produced) not in (int, float) or type(sent) not in (int, float)
            or not math.isfinite(produced) or not math.isfinite(sent) or not 0 <= sent - produced < .3
            or not isinstance(link.get('connection_id'), str) or len(link['connection_id']) != 32
            or link.get('seq') != msg.seq):
          raise ValueError('Invalid HUD send timing')
        self.link = {k: link[k] for k in ('connection_id', 'seq', 'comma_produced_mono', 'comma_tx_mono')}
        self.link['jetson_rx_mono'] = self.clock()
        # Do not renew the source's full lease after time already spent on comma.
        # No cross-device monotonic subtraction; transit time remains unknown.
        value['updated'] -= sent - produced
        floor = link.get('jetson_clock_floor')
        if floor is not None or self.clock_recovery_pending:
          if type(floor) not in (int, float) or not math.isfinite(floor) or produced + floor > self.clock():
            # Reject the entire snapshot, not just its age evidence. Keep the
            # framed control stream alive so STATE can supply a new clock sample.
            SNAPSHOT.unlink(missing_ok=True)
            self.clock_reject_seq = msg.seq
            self.clock_reject_count += 1
            self.clock_recovery_pending = True
            self.last_hud = self.last_hud_seq = None
            self.camera_received = self.camera_capture = None
            self.link = {}
            self.store_ms = None
            self.last_activity = self.clock()
            return
          self.clock_recovery_pending = False
          # HELLO host-send minus comma-receive bounds the offset from below.
          # This includes transit/backpressure in age without assuming synced
          # boots. Conservative early expiry is safer than a renewed stale lease.
          value['updated'] = min(value['updated'], produced + floor)
          self.link['source_age_upper_s'] = self.clock() - value['updated']
        value['hud_link'] = dict(self.link)
      else:
        if self.clock_recovery_pending:
          self.clock_reject_seq = msg.seq
          self.clock_reject_count += 1
          self.last_activity = self.clock()
          return
        self.link = {}
      try:
        atomic_json(SNAPSHOT, value)
      except FileNotFoundError as error:
        # A /dev/shm staging file can disappear between write and rename.
        # Retry this rename failure once, never renew the original frame lease.
        if (error.filename2 != os.fspath(SNAPSHOT) or not SNAPSHOT.parent.is_dir()
            or not 0 <= self.clock() - value['updated'] < HUD_INPUT_LEASE_S):
          raise
        atomic_json(SNAPSHOT, value)
        if not 0 <= self.clock() - value['updated'] < HUD_INPUT_LEASE_S:
          SNAPSHOT.unlink(missing_ok=True)
          raise
        self.store_recoveries += 1
      from openpilot.tools.jetson.camera import preview_stamp
      camera = preview_stamp(value)
      if camera is not None:
        self.camera_received = self.clock()
        self.camera_capture = value['updated'] - (value['sent'] - camera)
      self.store_ms = (self.clock() - self.link.get('jetson_rx_mono', value['updated'])) * 1000
      self.last_hud, self.last_hud_seq = self.clock(), msg.seq
    elif msg.msg_type == Msg.NAVI_MEDIA:
      self.navi.send(msg.payload)
    elif msg.msg_type == Msg.STATE_REQ:
      source = decode_json(bytes(msg.payload), 4096)
      generated, observed = source.get('comma_produced_mono'), source.get('comma_state_mono')
      sampled = source.get('comma_file_observed_mono')
      valid = all(type(v) in (int, float) and math.isfinite(v) for v in (generated, observed)) and 0 <= generated <= observed
      if 'comma_file_observed_mono' in source:
        valid = (valid and type(sampled) in (int, float) and math.isfinite(sampled)
                 and generated <= sampled <= observed and observed - sampled < .5)
      if valid:
        self.source_state = {'comma_produced_mono': generated, 'comma_state_mono': observed,
                             'source_age_s': observed - generated, 'jetson_observed_mono': self.clock(),
                             'reason': 'snapshot_producer_stalled' if observed - generated >= .5 else 'source_running'}
      else:
        self.source_state = {'reason': 'source_observation_unconfirmed', 'jetson_observed_mono': self.clock()}
      # The NCM receipt confirms file storage only. A *separate* fresh renderer
      # report confirms the Jetson software finished a panel write, not pixels.
      # Read the panel once so its status and telemetry cannot disagree.
      panel = read_fresh(RUNTIME / 'hud-status.json', float('inf')) or {}
      from openpilot.tools.jetson.hud_diagnostics import renderer_evidence
      from openpilot.tools.jetson.health import boot_identity
      # As in Carrot jetlink_status._fresh, sample time after reading the
      # atomically replaced file. Both reports must describe the same read.
      recovery = read_fresh(RUNTIME / 'hud-recovery.json', float('inf')) or {}
      recovery_now = self.clock()
      if recovery and recovery['updated'] > recovery_now:
        recovery = {}
      evidence = renderer_evidence(recovery_now, RUNTIME, recovery=recovery)
      sent = panel.get('last_panel_send_mono')
      panel_age = self.clock() - sent if type(sent) in (int, float) else None
      if panel_age is not None and (not math.isfinite(panel_age) or panel_age < 0):
        panel_age = None
      panel_recent = panel_age is not None and panel_age < 2
      trace = panel.get('hud_pipeline_trace') or {}
      trace_summary = {k: trace[k] for k in ('encoder_expired_count', 'encoder_last_expiry_age_s',
                       'completed_writes', 'vehicle_writes', 'last_write_mono',
                       'panel_interval_over_50ms', 'panel_interval_over_100ms',
                       'panel_gap_count', 'panel_gap_max_s', 'last_vehicle_write_mono', 'last_gap') if k in trace}
      trace_summary['events'] = trace.get('events', [])[-10:]
      if evidence['renderer_running'] is not True or evidence['renderer_pid'] != panel.get('pid') or panel_age is None:
        trace_summary = {}
      if type(trace_summary.get('encoder_last_expiry_age_s')) in (int, float):
        trace_summary['encoder_last_expiry_age_s'] += panel_age
      if evidence['recovery']['available']:
        panel_recent = panel_recent and evidence['renderer_running'] and panel.get('pid') == evidence['renderer_pid']
      from openpilot.tools.jetson.panel_events import history
      commands = sorted((entry for role in ('boot', 'vehicle', 'probe') for entry in history(role)),
                        key=lambda entry: entry['at_mono'])[-12:]
      telemetry = {'carrot_hud_connected': panel_recent,
                   'hud_data_received': self.last_hud is not None
                   and self.clock() - self.last_hud < .5}
      if recovery and 0 <= self.clock() - recovery['updated'] < 3600:
        # Never relay credentials, arbitrary stack traces or host file paths.
        telemetry.update(public_telemetry({'nexo_hud_recovery': recovery}))
      self.t.send_json(Msg.STATE_RESP, msg.seq, {'display_only': True, 'engine': None,
                       'jetson_boot_id': boot_identity(),
                       'jetson_state_mono': self.clock(),
                       'hud_link': self.link,
                       'source_revision': self.source_revision, 'host_pid': os.getpid(),
                       'hud_rx_seq': self.last_hud_seq,
                       'hud_store_recoveries': self.store_recoveries,
                       'hud_clock_reject_seq': self.clock_reject_seq,
                       'hud_clock_reject_count': self.clock_reject_count,
                       'hud_clock_recovery_pending': self.clock_recovery_pending,
                       'hud_rx_age': None if self.last_hud is None else self.clock() - self.last_hud,
                       'hud_rx_gap_s': self.rx_gap, 'hud_store_ms': self.store_ms,
                       'camera_rx_age_s': self.clock() - self.camera_received if self.camera_received is not None else None,
                       'camera_capture_age_s': self.clock() - self.camera_capture if self.camera_capture is not None else None,
                       'hud_diagnostics': evidence,
                       'hud_pipeline': {'renderer_pid': evidence['renderer_pid'] or (panel.get('pid') if panel_recent
                                                                                  and type(panel.get('pid')) is int else None),
                                        'renderer_running': evidence['renderer_running'],
                                        'renderer_stage': evidence['renderer_stage'],
                                        'snapshot_age_s': panel.get('snapshot_age_s'),
                                        'panel_send_ms': panel.get('panel_send_ms'),
                                        'render_ms': panel.get('render_ms'),
                                        'render_expired': panel.get('render_expired'),
                                        'trace': trace_summary, 'panel_events': commands,
                                        'encoder_wait_ms': panel.get('encoder_wait_ms'),
                                        'encoder_queue_skips': panel.get('encoder_queue_skips', 0),
                                        'jetson_load_1m': os.getloadavg()[0] if hasattr(os, 'getloadavg') else None,
                                        'encoded_expired_frames': panel.get('encoded_expired_frames', 0),
                                        'jetson_last_panel_send_mono': sent,
                                        'display_mode': panel.get('display_mode'),
                                        'input_gap': panel.get('input_gap'), 'output_reason': panel.get('output_reason'),
                                        'last_panel_send_age_s': panel_age if panel_recent else None,
                                        'last_successful_panel_age_s': panel_age if panel_age is not None else evidence['last_successful_panel_age_s'],
                                        'panel_write_recent': panel_recent,
                                        'physical_hud_verified': False},
                       'telemetry': telemetry})
    else:
      # Includes ENGINE, INFER, upload, Wi-Fi configuration and shutdown.
      raise ValueError(f'Operation forbidden on display-only host: {msg.msg_type}')
    self.last_activity = self.clock()

  def close(self):
    try:
      try:
        self.t.close()
      finally:
        self.navi.close()
    finally:
      SNAPSHOT.unlink(missing_ok=True)


def receive_session(session, timeout_error):
  while True:
    session.check_alive()
    try:
      session.handle(session.t.recv(.1))
    except timeout_error:
      continue
    publish('connected', hello_complete=session.hello, last_hud_rx=session.last_hud, hud_link=session.link, source_state=session.source_state,
            hud_rx_gap_s=session.rx_gap, hud_store_ms=session.store_ms,
            hud_clock_reject_seq=session.clock_reject_seq, hud_clock_reject_count=session.clock_reject_count,
            hud_clock_recovery_pending=session.clock_recovery_pending)


def host_main():
  from openpilot.tools.jetson.hud_diagnostics import ServiceMonitor
  with ServiceMonitor():
    _host_main()


def _host_main():
  global _process_source_revision
  from openpilot.tools.jetson.health import source_revision
  _process_source_revision = source_revision()
  vendor = Path(os.environ['CARROT_JETSON'])
  sys.path[:0] = [str(vendor / 'tools/jetlink'), str(vendor / 'third_party/jetlink')]
  from hud_navi import HostForwarder
  from jetlink.transport.base import LinkTimeout
  from openpilot.tools.jetson.ncm_server import tcp_opener
  accept = tcp_opener(os.environ['NEXO_JETLINK_USB_IFACE'])(SimpleNamespace(host=ncm.JETSON_ADDR, port=ncm.PORT))
  try:
    while True:
      publish('waiting_comma_ncm')
      transport = accept()
      if transport is None:
        time.sleep(1)
        continue
      session = None
      try:
        session = DisplaySession(transport, HostForwarder())
        receive_session(session, LinkTimeout)
      except Exception as error:
        log.warning('NCM display session: %s', error)
        interface = getattr(transport, 'interface', '')
        publish('retrying', error=str(error)[:400], error_type=type(error).__name__,
                error_domain='hud_snapshot_store' if isinstance(error, FileNotFoundError) and error.filename2 == os.fspath(SNAPSHOT) else 'tcp',
                errno=getattr(error, 'errno', None),
                usb_link=observe_interface(interface, host=True),
                close_evidence=close_evidence(transport, error, 'jetson_receiver'))
      finally:
        if session is not None:
          session.close()
        else:
          transport.close()
  finally:
    accept.close()


class HudReceipt:
  """Observe only this display client's writes; never change inference traffic.

  STATE follows completed HUD writes on the same ordered TCP stream. A capable
  peer must acknowledge exactly the last HUD sequence, after snapshot storage.
  Receipt confirms the host file, not physical TURZX output. Legacy peers remain
  usable but cannot claim this acknowledgement.
  """
  def __init__(self, transport, supported):
    self.transport, self.supported = transport, supported
    self.deferred = hasattr(transport, 'pump')
    self.last_seq = None
    self.fresh_for = 0.

  def send(self, kind, seq, payload, **kwargs):
    self.transport.send(kind, seq, payload, **kwargs)
    if kind == Msg.HUD:
      self.last_seq = seq

  def check(self, state, expected_seq=-1):
    self.fresh_for = 0.
    if not self.supported:
      return False
    if not isinstance(state, dict):
      raise ValueError('Invalid NCM display state')
    seq, age = state.get('hud_rx_seq'), state.get('hud_rx_age')
    expected = self.last_seq if expected_seq == -1 else expected_seq
    if expected is None:
      if seq is not None or age is not None:
        raise ValueError('NCM display acknowledgement belongs to a different session')
      return False
    if (type(state.get('hud_clock_reject_seq')) is int and state['hud_clock_reject_seq'] == expected
        and seq is None and age is None and state.get('hud_clock_recovery_pending') is True):
      return False  # Explicit negative receipt: never claim the rejected frame was stored.
    if type(seq) is not int or seq != expected:
      raise ValueError(f'NCM display acknowledgement mismatch: sent={expected}, received={seq}')
    if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
      raise ValueError('Invalid NCM display receipt age')
    self.fresh_for = max(0., .5 - age)
    return self.fresh_for > 0


class StatePoll:
  """Separate STATE evidence freshness from bounded TCP liveness."""
  def __init__(self, client, clock):
    self.client, self.clock = client, clock
    self.pending = None
    self.next_request = 0.
    self.consecutive_unsent = 0
    self.last_reply_at = None
    self.wait_started = None
    self.soft_expired = False
    # StatePoll also supports standalone/legacy clients without a publisher.
    if not isinstance(getattr(client, 'hud_source_status', None), dict):
      client.hud_source_status = {}

  def optional_admission_paused(self):
    now = self.clock()
    return (self.soft_expired or
            (self.wait_started is not None and now - self.wait_started >= STATE_OPTIONAL_ADMISSION_S))

  def mark_delayed(self, receipt):
    # Do not renew a receipt or present cached peer/panel status as current.
    receipt.fresh_for = 0.
    self.client.last_state = None
    status = self.client.hud_source_status
    if not self.soft_expired:
      status['state_soft_expiries'] = status.get('state_soft_expiries', 0) + 1
    self.soft_expired = True
    status['state_health'] = 'delayed_unconfirmed'

  def poll(self, receipt):
    now = self.clock()
    if self.wait_started is None:
      self.wait_started = now
    if now - self.wait_started >= STATE_NO_PROGRESS_S:
      self.mark_delayed(receipt)
      raise TimeoutError('NCM display STATE no progress hard deadline')
    if now - self.wait_started >= STATE_FRESHNESS_S:
      self.mark_delayed(receipt)
    if self.pending is None and now >= self.next_request:
      if receipt.deferred and hasattr(self.client.t, 'prepare_state'):
        if not self.client.t.prepare_state():
          return None  # Never interrupt a partially transmitted frame.
      elif not getattr(self.client.t, 'idle', True):
        return None
      seq = self.client._next_seq()
      source = getattr(self.client, 'hud_source_status', {})
      request_state = {'comma_state_mono': now, 'comma_produced_mono': source.get('hud_produced_mono')}
      if 'snapshot_file_mono' in source:
        request_state.update(comma_produced_mono=source.get('snapshot_file_mono'),
                             comma_file_observed_mono=source.get('snapshot_file_observed_mono'))
      request = json.dumps(request_state).encode()
      self.client.t.send(Msg.STATE_REQ, seq, [request], timeout=.012)
      # Subsequent HUD messages must not change the receipt expected for this
      # ordered request. Only one outstanding STATE is allowed.
      self.pending = (seq, getattr(self.client.t, 'last_hud_seq', receipt.last_seq), now)
      self.next_request = now + .25
    if self.pending is None:
      return None
    seq, expected, started = self.pending
    if receipt.deferred:
      wire = self.client.t.state_wire
      if not isinstance(wire, dict) or wire.get('seq') != seq:
        raise ValueError('NCM display STATE wire tracking mismatch')
      if wire['state'] == 'dropped':
        # No bytes reached the peer. Retry with a new sequence without
        # tearing down a healthy connection or claiming an acknowledgement.
        self.pending = None
        self.next_request = now + .1
        self.client.hud_source_status['state_unsent_drops'] = self.client.hud_source_status.get('state_unsent_drops', 0) + 1
        self.consecutive_unsent += 1
        if self.consecutive_unsent >= 3:
          self.mark_delayed(receipt)
        return None
      if wire['state'] == 'queued':
        if now - started >= STATE_FRESHNESS_S:
          self.mark_delayed(receipt)
        return None
      if wire['state'] != 'sent':
        raise ValueError('Invalid NCM display STATE wire state')
      self.client.hud_source_status['state_queue_ms'] = (wire['at'] - started) * 1000
      expected, started = wire['hud_seq'], wire['at']
    if now - started >= STATE_FRESHNESS_S:
      self.mark_delayed(receipt)
    if now - started >= STATE_RESPONSE_HARD_S:
      raise TimeoutError('NCM display STATE response hard deadline expired')
    try:
      msg = self.client.t.recv(timeout=.001)
    except LinkTimeout:
      return None  # Stream framing retains partial replies across polls.
    if msg.msg_type != Msg.STATE_RESP or msg.seq != seq:
      raise ValueError('Unexpected NCM display STATE response')
    state = decode_json(bytes(msg.payload), 65536)
    received = receipt.check(state, expected)
    self.pending = None
    self.consecutive_unsent = 0
    finished = self.clock()
    late = finished - started >= STATE_FRESHNESS_S
    self.last_reply_at = finished
    self.wait_started = finished
    if late:
      self.mark_delayed(receipt)
      received = False
      self.client.hud_source_status['state_late_replies'] = self.client.hud_source_status.get('state_late_replies', 0) + 1
    else:
      self.soft_expired = False
      self.client.last_state = state
      self.client.hud_source_status['state_health'] = 'fresh' if received else 'reply_unconfirmed'
      if receipt.deferred and received and finished - started < min(STATE_MIN_REFRESH_S, receipt.fresh_for):
        # At 20 ms per pump a 250 ms request period rounds up to 260 ms.
        # Ask early only after a timely, still valid ACK. Reserve one tick
        # for rounding and two for a reply, without extending either lease.
        refresh = min(STATE_OPTIONAL_ADMISSION_S, receipt.fresh_for) - 3 * HUD_PUMP_S
        self.next_request = min(self.next_request, started + max(STATE_MIN_REFRESH_S, refresh))
    stamp = state.get('jetson_state_mono')
    if receipt.deferred and type(stamp) in (int, float) and math.isfinite(stamp):
      if (state.get('hud_clock_recovery_pending') is True
          and type(state.get('hud_clock_reject_seq')) is int
          and state['hud_clock_reject_seq'] == expected
          and hasattr(self.client.t, 'clock_samples')):
        self.client.t.clock_samples.clear()
      self.client.t.observe_reply_clock(stamp, self.clock())
    return received, started, finished


def send_session(client, publisher, running, clock=time.monotonic, sleep=time.sleep):
  peer = client.hello(timeout=3)
  if peer.get(DISPLAY_CAPABILITY) is not True or peer.get(CAPABILITY) is not True:
    raise ValueError('Install the explicitly selected NEXO NCM display-only host first')
  from openpilot.tools.jetson.hud_tx import HudTx
  if isinstance(client.t, ncm.JetlinkNcmTcpTransport):
    stamp = peer.get('jetson_hello_mono')
    floor = stamp - clock() if type(stamp) in (int, float) and math.isfinite(stamp) else None
    client.t = HudTx(client.t, clock, floor)
  receipt = HudReceipt(client.t, peer.get(ACK_CAPABILITY) is True)
  sender = SimpleNamespace(t=receipt, _next_seq=client._next_seq, last_state=None)
  received, checked_at = False, float('-inf')
  poller = StatePoll(client, clock)
  client.hud_source_status = publisher.status
  last_peer_rx = None
  bounded_writer = isinstance(client.t, HudTx)
  optional_paused = False
  last_flush, last_status = float('-inf'), None
  while running():
    cycle = clock() if bounded_writer else None
    if bounded_writer and poller.optional_admission_paused():
      client.t.suspend_optional()
    if receipt.deferred:
      client.t.pump()
    result = poller.poll(receipt)
    if result is not None:
      received, checked_at, last_peer_rx = result
      publisher.status['state_rtt_ms'] = (last_peer_rx - checked_at) * 1000
    sender.last_state = getattr(client, 'last_state', None)
    paused = bounded_writer and poller.optional_admission_paused()
    if paused:
      # TCP ordering cannot preempt bytes already written. Stop adding
      # optional payload while awaiting STATE; keep every original lease,
      # hard deadline and partial-frame failure rule. No inference changes.
      client.t.suspend_optional()
      if not optional_paused:
        publisher.status['state_optional_pause_count'] = publisher.status.get('state_optional_pause_count', 0) + 1
      # The producer is not sampled here. Never report a paused sender as a
      # stalled producer or restart an alive worker based on old evidence.
      publisher.status['snapshot_file_mono'] = None
      publisher.status['snapshot_file_observed_mono'] = None
    else:
      publisher.send(sender)
    optional_paused = paused
    publisher.status['state_optional_paused'] = paused
    if receipt.deferred:
      client.t.pump()
      publisher.status.update(client.t.status)
    now = clock()
    confirmed = received and now - checked_at < receipt.fresh_for
    # Do not serialize the same peer trace on every idle 20 ms pump. Preserve
    # actual send/receive stamps and the 20 ms poll and recovery cadence.
    status = (last_peer_rx, publisher.status.get('last_hud_tx_mono'), confirmed, paused,
              publisher.status.get('tx_dropped'), publisher.status.get('display_error'), publisher.status.get('state_health'))
    if not bounded_writer or status != last_status or now - last_flush >= .06:
      publish('connected', last_peer_rx_mono=last_peer_rx, hello_complete=True, interface=getattr(client.t, 'interface', ''),
              peer=getattr(client, 'last_state', None), hud_ack_supported=receipt.supported,
              hud_rx_confirmed=confirmed, **publisher.status)
      last_flush, last_status = now, status
    if hasattr(publisher, 'recover_snapshot'):
      publisher.recover_snapshot(clock())
    # Charge active pump work against its own period. Never perform catch-up
    # bursts after scheduler delays, or change the STATE/receipt deadlines.
    work = max(0., clock() - cycle) if bounded_writer else 0.
    sleep(max(.005, HUD_PUMP_S - work))


class DisplayLinkPending(ncm.LinkError):
  """Only a missing initial local address or carrier, before opening the socket."""


def connect_display_ncm(timeout=5.0):
  """HUD-only unprivileged TCP connection over the already provisioned NCM link.

  AGNOS manager children do not have CAP_NET_RAW; SO_BINDTODEVICE fails with
  EPERM there. Never relax the inference transport: this display-only client
  instead pins its source IP and checks the unique USB gadget, carrier, exact
  /24 address and direct route both before and after TCP connect.
  """
  import socket

  iface = ncm.comma_interface()
  try:
    ncm.require_usb_route(iface)
  except ncm.LinkError as error:
    if str(error) in (f'{iface} must be UP with explicitly provisioned {ncm.COMMA_ADDR}/24',
                      f"{iface} USB carrier is not connected (carrier='0')"):
      raise DisplayLinkPending(str(error)) from error
    raise
  index = socket.if_nametoindex(iface)
  sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  try:
    sock.bind((ncm.COMMA_ADDR, 0))
    sock.settimeout(timeout)
    sock.connect((ncm.JETSON_ADDR, ncm.PORT))
    if socket.if_nametoindex(iface) != index or ncm.comma_interface() != iface:
      raise ncm.LinkError('Display NCM gadget changed during connection')
    ncm.require_usb_route(iface)
    if sock.getsockname()[0] != ncm.COMMA_ADDR or sock.getpeername()[0] != ncm.JETSON_ADDR:
      raise ncm.LinkError('Display NCM socket endpoints do not match the provisioned USB pair')
    transport = ncm.JetlinkNcmTcpTransport(sock)
    transport.interface = iface
    return transport
  except Exception:
    sock.close()
    raise


def parked_display_restart(params):
  """Fail closed on missing/transitioning ignition state; display-only owner."""
  try:
    root = Path('/data/params/d')
    return (requested(params) and (root / 'IsOffroad').read_bytes() == b'1'
            and (root / 'IsOnroad').read_bytes() == b'0')
  except OSError:
    return False


def main():
  global _process_source_revision
  from openpilot.tools.jetson.health import source_revision
  _process_source_revision = source_revision()
  from openpilot.common.params import Params
  from openpilot.selfdrive.modeld.jetlink.client import JetlinkClient
  params = Params()
  def running():
    return requested(params)
  failures = 0
  publisher = None
  initial_wait_until = time.monotonic() + 5.
  try:
    while running():
      from openpilot.tools.jetson.process import children_reaping
      if children_reaping():
        publish('waiting_child_reap', error='Optional display child has not exited; no replacement started')
        time.sleep(1)
        continue
      started = time.monotonic()
      client = None
      try:
        client = JetlinkClient(connect_display_ncm(), name='nexo-ncm-display')
        if publisher is None:
          publisher = DisplayPublisher(standalone=True)
          publisher.live_restart_allowed = lambda: parked_display_restart(params)
        publisher.last_sent, publisher.next_hud = 0., 0.
        for key in ('last_hud_tx_mono', 'hud_send_ms', 'state_rtt_ms', 'hud_source_age_s', 'connection_id', 'state_wire', 'state_queue_ms',
                    'state_unsent_drops', 'state_backpressure_skips', 'state_soft_expiries', 'state_late_replies', 'state_health',
                    'state_optional_pause_count', 'state_optional_paused', 'state_optional_drops'):
          publisher.status.pop(key, None)
        send_session(client, publisher, running)
      except Exception as error:
        if (isinstance(error, DisplayLinkPending) and publisher is None and client is None
            and not failures and time.monotonic() < initial_wait_until):
          publish('waiting_usb_ncm', waiting_reason=str(error), reconnect_delay_s=.25, error_domain='usb_ncm_startup')
          time.sleep(.25)
          continue
        log.warning('NCM display retry: %s', error)
        failures = min(5, failures + 1) if time.monotonic() - started < 30 else 1
        detail = str(error)
        domain = ('usb_ncm_preflight' if client is None and any(word in detail for word in
                  ('carrier', 'gadget', 'interface', 'direct route', 'USB-NCM', 'explicitly provisioned')) else
                  'protocol' if isinstance(error, ValueError) else 'tcp')
        interface = getattr(client.t, 'interface', '') if client is not None else ''
        usb_link = observe_interface(interface)
        if usb_link.get('present') is False or usb_link.get('carrier') == '0':
          domain = 'usb_ncm_link_down'
        publish('retrying', error=detail[:400], error_domain=domain, reconnect_failures=failures,
                usb_link=usb_link,
                error_type=type(error).__name__, errno=getattr(error, 'errno', None),
                reconnect_delay_s=hud_reconnect_delay(failures),
                close_evidence=close_evidence(client.t if client is not None else None, error, 'comma_sender'),
                **{**(publisher.status if publisher is not None else {}), 'last_hud_tx_mono': None,
                   'wire_send': getattr(client.t, 'last_send', None) if client is not None else None})
      finally:
        if client is not None:
          client.close()
      time.sleep(hud_reconnect_delay(failures))
  finally:
    if publisher is not None:
      publisher.close()
    publish('disabled', hud_enabled=False)


def close_evidence(transport, error, role):
  """Local exception and socket tuple before close; never infer the RST origin."""
  evidence = {'role': role, 'local_close_pending': transport is not None,
              'time_unix': time.time(), 'monotonic': time.monotonic()}  # noqa: TID251 - correlate both machines' logs
  sock = getattr(transport, 'sock', None)
  for label, method in (('local_port', 'getsockname'), ('peer_port', 'getpeername')):
    try:
      endpoint = getattr(sock, method)()
      if isinstance(endpoint, tuple) and len(endpoint) >= 2 and type(endpoint[1]) is int:
        evidence[label] = endpoint[1]
    except (OSError, AttributeError):
      pass
  chain = []
  current = error
  for _ in range(3):
    if current is None:
      break
    chain.append({'type': type(current).__name__, 'errno': getattr(current, 'errno', None)})
    current = current.__cause__ or current.__context__
  evidence['exceptions'] = chain
  return evidence


def observe_interface(interface, host=False):
  """Read evidence, never reset/reconfigure a gadget to repair TCP."""
  if not interface:
    try:
      interface = ncm.host_interface(os.environ.get('NEXO_JETLINK_USB_IFACE', '')) if host else ncm.comma_interface()
    except (OSError, ncm.LinkError):
      return {'present': None, 'carrier': None}
  path = ncm.NET_CLASS / interface
  try:
    result = {'interface': interface, 'present': path.exists(),
              'carrier': (path / 'carrier').read_text().strip()}
    counters = {}
    for name in ('rx_packets', 'rx_errors', 'rx_dropped', 'tx_packets', 'tx_errors', 'tx_dropped'):
      try:
        counters[name] = int((path / 'statistics' / name).read_text())
      except (OSError, ValueError):
        continue
    if counters:
      result['counters'] = counters
    return result
  except OSError:
    return {'interface': interface, 'present': path.exists(), 'carrier': None}


if __name__ == '__main__':
  main()
