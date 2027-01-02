"""Cooperative TCP writer used ONLY by the separate Display Only process.

12 ms is a scheduling slice, not a TCP message lifetime. Keep a partial frame
until its freshness deadline, poll RX between writes, and coalesce only frames
whose header has not reached the wire. Never reuse a partially expired stream.
"""
from collections import deque
import json
import select
import time
import uuid

from openpilot.selfdrive.modeld.jetlink import protocol as P
from openpilot.tools.jetson.transport.base import LinkError
from openpilot.tools.jetson.camera import preview_stamp


class HudTx:
  def __init__(self, transport, clock=time.monotonic, host_clock_floor=None):
    self.transport, self.clock = transport, clock
    self.clock_samples = deque(maxlen=5)
    if host_clock_floor is not None:
      self.clock_samples.append((clock(), host_clock_floor))
    self.queue, self.active = [], None
    self.connection_id = uuid.uuid4().hex
    self.last_hud_seq = None
    self.state_wire = None
    self.state_wait_since = None
    self.status = {'tx_coalesced': 0, 'tx_dropped': 0}
    self.last_send = {}

  def observe_reply_clock(self, host_sent, comma_received):
    # host_sent precedes comma_received. A late poll gives a weaker lower
    # bound and must not age every subsequent HUD frame by its entire RTT.
    self.clock_samples.append((comma_received, host_sent - comma_received))

  def clock_floor(self, produced, now):
    if not self.clock_samples:
      return None
    recent = [(t, offset) for t, offset in self.clock_samples if 0 <= now - t <= 1.]
    # Two independent monotonic clocks can slew. Discount older samples by
    # 2 ms/s (more than two Linux 500 ppm corrections) and keep the last
    # sample conservative if no handshake has refreshed the window.
    return max(offset - .002 * abs(produced - t) for t, offset in (recent or [self.clock_samples[-1]]))

  def __getattr__(self, key):
    return getattr(self.transport, key)

  @property
  def idle(self):
    return self.active is None and not self.queue

  def send(self, kind, seq, parts=(), flags=0, timeout=None):
    if kind not in (P.Msg.HUD, P.Msg.NAVI_MEDIA, P.Msg.STATE_REQ):
      raise ValueError('HUD writer cannot carry inference traffic')
    now = self.clock()
    raw = b''.join(parts)
    produced = now
    if kind == P.Msg.HUD:
      produced = json.loads(raw)['sent']
      # An active item with zero bytes written is still replaceable. Do
      # not hold an older HUD in front of the newest snapshot or a STATE.
      if self.active is not None and self.active['kind'] == kind and self.active['offset'] == 0:
        self.active = None
        self.status['tx_coalesced'] += 1
      old = len(self.queue)
      self.queue = [item for item in self.queue if item['kind'] != kind]
      self.status['tx_coalesced'] += old - len(self.queue)
    if len(self.queue) >= 3:
      # Navigation fragments are optional; its reassembler detects missing parts.
      self.queue = [item for item in self.queue if item['kind'] != P.Msg.NAVI_MEDIA]
      if len(self.queue) >= 3:
        raise LinkError('HUD transmit queue overflow')
    self.queue.append(dict(kind=kind, seq=seq, raw=raw, flags=flags, produced=produced,
                           queued=now, deadline=now + 1. if kind == P.Msg.STATE_REQ else min(now + .3, produced + .3)))
    if kind == P.Msg.STATE_REQ:
      self.state_wire = {'seq': seq, 'state': 'queued', 'at': now}
      self.status['state_wire'] = dict(self.state_wire)

  def prepare_state(self):
    """Reserve a control poll under sustained backpressure, without reordering bytes."""
    if self.idle:
      self.state_wait_since = None
      return True
    now = self.clock()
    if self.state_wait_since is None:
      self.state_wait_since = now
    items = ([self.active] if self.active is not None else []) + self.queue
    if (self.active is not None and self.active['offset'] != 0
        or any(item['kind'] == P.Msg.STATE_REQ for item in items)):
      return False
    # A short normal burst should finish without losing HUD or media.
    if now - min(items[0]['queued'], self.state_wait_since) < .05:
      return False
    # Every discarded frame is wholly unsent. Later sequence numbers may
    # skip these frames; a partially written message must finish or close.
    for item in items:
      self._drop_unsent(item)
    self.active, self.queue = None, []
    self.state_wait_since = None
    self.status['state_backpressure_skips'] = self.status.get('state_backpressure_skips', 0) + len(items)
    return True

  def suspend_optional(self):
    """Preserve ordered STATE/partial frames, discard only wholly unsent display data."""
    discarded = 0
    if (self.active is not None and self.active['offset'] == 0
        and self.active['kind'] != P.Msg.STATE_REQ):
      self._drop_unsent(self.active)
      self.active = None
      discarded += 1
    keep = []
    for item in self.queue:
      if item['kind'] == P.Msg.STATE_REQ:
        keep.append(item)
      else:
        self._drop_unsent(item)
        discarded += 1
    self.queue = keep
    self.status['state_optional_drops'] = self.status.get('state_optional_drops', 0) + discarded

  def _drop_unsent(self, item):
    self.status['tx_dropped'] += 1
    if item['kind'] == P.Msg.STATE_REQ:
      self.state_wire = {'seq': item['seq'], 'state': 'dropped', 'at': self.clock()}
      self.status['state_wire'] = dict(self.state_wire)

  def pump(self, budget=.012):
    end = self.clock() + budget
    # No select wait: RX/STATE and production keep running under backpressure.
    for _ in range(16):
      now = self.clock()
      if now >= end:
        break
      if self.active is None:
        if not self.queue:
          break
        item = self.queue.pop(0)
        if now >= item['deadline']:
          self._drop_unsent(item)
          continue
        raw = item['raw']
        if item['kind'] == P.Msg.HUD:
          value = json.loads(raw)
          value['hud_link'] = {'connection_id': self.connection_id, 'seq': item['seq'],
                               'comma_produced_mono': item['produced'], 'comma_tx_mono': now}
          floor = self.clock_floor(item['produced'], now)
          if floor is not None:
            value['hud_link']['jetson_clock_floor'] = floor
          raw = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
          # Preserve the established HUD size limit, including optional evidence.
          if len(raw) > 96 * 1024:
            from openpilot.selfdrive.modeld.jetlink.display import snapshot_packet
            raw = snapshot_packet(raw, value['session'])
            value = json.loads(raw)
          self.status['preview_source'] = value.get('preview_source')
          item['preview_stamp'] = preview_stamp(value)
        flags = item['flags']
        pad = (P.HEADER_SIZE + len(raw)) % P.PACKET_MULTIPLE == 0
        if pad:
          flags |= P.Flag.PADDED
        item.update(wire=P.pack_header(item['kind'], item['seq'], len(raw), flags) + raw + (b'\0' if pad else b''),
                    offset=0, started=now)
        self.active = item
        self.last_send = dict(kind=int(item['kind']), seq=item['seq'], bytes_written=0, failed=False,
                              comma_tx_start_mono=now, queue_ms=(now - item['queued']) * 1000)
      item = self.active
      self.last_send.update(elapsed_s=now - item['started'], pending_bytes=len(item['wire']) - item['offset'],
                            tx_waiting=True, rx_buffered_bytes=self.transport.rx.available)
      writable = probe = False
      if now < item['deadline']:
        try:
          readable, ready, _ = select.select([self.sock], [self.sock], [], 0)
          self.last_send['rx_readable'] = bool(readable)
          writable = bool(ready)
          # Linux can still accept a partial HUD tail below POLLOUT.
          probe = not writable and item['kind'] == P.Msg.HUD and item['offset'] > 0 and not self.sock.getblocking()
        except (BlockingIOError, InterruptedError):
          break
        except OSError as error:
          self._fail(error, type(error).__name__)
        # Encoding and even a zero-timeout poll can cross the deadline.
        now = self.clock()
      if now >= item['deadline']:
        self.last_send['elapsed_s'] = now - item['started']
        if item['offset'] == 0:
          self.last_send['tx_waiting'] = False
          self.active = None
          self._drop_unsent(item)
          continue
        reason = 'STATE partial control deadline expired' if item['kind'] == P.Msg.STATE_REQ else 'HUD partial message freshness deadline expired'
        self._fail(LinkError(reason), 'partial_send_expired')
      if now >= end or not (writable or probe):
        break
      if probe:
        self.last_send['tail_probes'] = self.last_send.get('tail_probes', 0) + 1
      try:
        count = self.sock.send(memoryview(item['wire'])[item['offset']:])
        if count <= 0:
          raise BrokenPipeError('peer closed during HUD send')
      except (BlockingIOError, InterruptedError):
        break
      except OSError as error:
        self._fail(error, type(error).__name__)
      item['offset'] += count
      self.last_send.update(bytes_written=item['offset'], pending_bytes=len(item['wire']) - item['offset'])
      if not writable:
        self.last_send['tail_probe_bytes'] = self.last_send.get('tail_probe_bytes', 0) + count
      if item['offset'] == len(item['wire']):
        finished = self.clock()
        self.last_send.update(tx_waiting=False, pending_bytes=0, elapsed_s=finished - item['started'])
        if item['kind'] == P.Msg.HUD:
          self.last_hud_seq = item['seq']
          if item.get('preview_stamp') is not None:
            self.status.update(camera_frame_mono=item['preview_stamp'], last_camera_tx_mono=finished)
          self.status.update(last_hud_tx_mono=finished, hud_send_ms=(finished - item['started']) * 1000,
                             hud_source_age_s=finished - item['produced'], hud_wire_seq=item['seq'])
        elif item['kind'] == P.Msg.STATE_REQ:
          self.state_wire = {'seq': item['seq'], 'state': 'sent', 'at': finished,
                             'hud_seq': self.last_hud_seq}
          self.status['state_wire'] = dict(self.state_wire)
        self.active = None
      if not writable:
        break
    self.status.update(wire_send=dict(self.last_send), tx_queue_depth=len(self.queue) + int(self.active is not None),
                       connection_id=self.connection_id)

  def _fail(self, error, reason):
    self.last_send.update(failed=True, error_type=type(error).__name__, error_reason=reason,
                          errno=getattr(error, 'errno', None))
    self.close()
    raise error

  def close(self):
    self.queue.clear()
    self.active = None
    self.transport.close()
