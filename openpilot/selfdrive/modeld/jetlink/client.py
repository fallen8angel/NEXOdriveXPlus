"""Minimal Jetlink v2 client for NEXO Jetson inference.

Derived from zoompilot/Jetlink as carried by Carrot. This intentionally omits
model upload, shutdown, mobile and Mac support. The Jetson must already have
the exact NEXO native engine/model available.
"""
from __future__ import annotations

import json
import secrets
import time

import numpy as np

from openpilot.tools.jetson.transport.base import LinkError, LinkTimeout
from openpilot.selfdrive.modeld.jetlink import protocol as P
from openpilot.selfdrive.modeld.jetlink.spec import ModelSpec

FRAME_TIMEOUT = 0.15


class EngineMissing(LinkError):
  pass


def _as_bytes(buf, expect: int, name: str) -> memoryview:
  mv = memoryview(buf)
  if not mv.contiguous:
    raise LinkError(f'{name} must be contiguous')
  mv = mv.cast('B')
  if mv.nbytes != expect:
    raise LinkError(f'{name} is {mv.nbytes} bytes, expected {expect}')
  return mv


class JetlinkClient:
  def __init__(self, transport, deadline: float = FRAME_TIMEOUT, name: str = 'nexo-jetlink', *, input_codec: str | None = None):
    self.t = transport
    self.deadline = deadline
    self.name = name
    self._codec = None
    self._compressed = False
    if input_codec is not None:
      from openpilot.selfdrive.modeld.jetlink import block_codec
      self._codec = block_codec.select(input_codec)
    self.nonce = secrets.token_hex(4)
    self.seq = 0
    self.spec: ModelSpec | None = None
    self.dead = False
    self.last_timings = (0, 0, 0)
    self.last_state: dict | None = None
    self._engine_state: dict | None = None
    self._infer_started = 0.0
    self._pending: tuple[int, int, bool, ModelSpec, float] | None = None

  def _next_seq(self):
    if self._pending is not None:
      self.dead = True
      raise LinkError('inference reply still outstanding')
    self.seq = (self.seq + 1) & 0xFFFFFFFF
    return self.seq

  def _dispatch(self, msg):
    if msg.msg_type == P.Msg.ENGINE_RESP:
      self._engine_state = json.loads(bytes(msg.payload))
    elif msg.msg_type == P.Msg.ERROR:
      data = json.loads(bytes(msg.payload))
      raise LinkError(f"server error: {data.get('error')}: {data.get('detail')}")
    # PROGRESS is deliberately ignored in the NEXO no-upload port.

  def _expect(self, msg_type: int, seq: int, timeout: float | None, progress=None, progress_interval=1.):
    end = None if timeout is None else time.monotonic() + timeout
    while True:
      remaining = None if end is None else end - time.monotonic()
      if remaining is not None and remaining <= 0:
        raise LinkTimeout(f'timed out waiting for type={msg_type} seq={seq}')
      if progress is not None:
        progress()
      try:
        msg = self.t.recv(timeout=min(progress_interval, remaining) if progress is not None and remaining is not None else remaining)
      except LinkTimeout:
        if progress is None:
          raise
        continue
      if msg.msg_type == msg_type and msg.seq == seq:
        return msg
      if msg.msg_type in (P.Msg.ENGINE_RESP, P.Msg.PROGRESS, P.Msg.ERROR):
        self._dispatch(msg)
      # Other stale replies are discarded rather than poisoning the next frame.

  def hello(self, timeout: float = 5.0, progress=None):
    seq = self._next_seq()
    self._compressed = False
    request = {'client': {'nonce': self.nonce, 'name': self.name}}
    if self._codec is not None:
      request[self._codec.capability] = True
    self.t.send_json(P.Msg.HELLO_REQ, seq, request)
    peer = json.loads(bytes(self._expect(P.Msg.HELLO_RESP, seq, timeout, progress).payload))
    if type(peer.get('protocol')) is not int or peer['protocol'] != P.VERSION:
      raise LinkError(f"Jetson protocol mismatch: {peer.get('protocol')}")
    self._compressed = self._codec is not None and peer.get(self._codec.capability) is True
    return peer

  def ensure_engine(self, wanted: ModelSpec, timeout: float = 30.0, progress=None, resident_only=False):
    self.spec = None
    self._engine_state = None
    seq = self._next_seq()
    self.t.send_json(P.Msg.ENGINE_REQ, seq, {
      'sha256': wanted.sha256,
      'nbytes': wanted.nbytes,
      'frame_skip': wanted.frame_skip,
      **({'resident_only': True} if resident_only else {}),
    })
    self._engine_state = json.loads(bytes(self._expect(P.Msg.ENGINE_RESP, seq, min(timeout, 10.0), progress).payload))
    if self._engine_state.get('state') in ('need_upload', 'not_resident'):
      raise EngineMissing('Jetson does not have the requested NEXO native engine/model')

    end = time.monotonic() + timeout
    while self._engine_state.get('state') not in ('ready', 'failed', 'need_upload'):
      if progress is not None:
        progress()
      remaining = end - time.monotonic()
      if remaining <= 0:
        raise LinkTimeout(f"Jetson engine not ready after {timeout:.0f}s")
      try:
        self._dispatch(self.t.recv(timeout=min(1.0, remaining)))
      except LinkTimeout:
        continue

    state = self._engine_state.get('state')
    if state == 'need_upload':
      raise EngineMissing('Jetson requested model upload; this NEXO port does not upload while driving')
    if state != 'ready':
      raise LinkError(f"Jetson engine failed: {self._engine_state.get('detail', '')}")
    if 'spec' not in self._engine_state:
      raise LinkError('Jetson reported ready without model spec')
    spec = ModelSpec.from_dict(self._engine_state['spec'])
    if spec.to_dict() != wanted.to_dict():
      raise LinkError('Jetson model contract does not match the NEXO native model')
    self.spec = spec
    return spec

  def state(self, timeout: float = 1.0, progress=None):
    seq = self._next_seq()
    self.t.send_json(P.Msg.STATE_REQ, seq, {})
    return json.loads(bytes(self._expect(P.Msg.STATE_RESP, seq, timeout, progress, progress_interval=.05).payload))

  def infer_begin(self, warped: np.ndarray, packed: np.ndarray, frame_id: int = 0,
                  reset: bool = False, want_state: bool = False) -> int:
    """Carrot split inference with a single outstanding FE frame and one shared deadline."""
    if self.spec is None:
      raise LinkError('ensure_engine() first')
    if self.dead:
      raise LinkError('link previously failed')
    warped_b = _as_bytes(warped, self.spec.warped_nbytes, 'warped')
    packed_b = _as_bytes(packed, self.spec.packed_nbytes, 'packed')
    seq = self._next_seq()
    flags = (P.Flag.RESET_QUEUES if reset else 0) | (P.Flag.WANT_STATE if want_state else 0)
    self._infer_started = time.monotonic()
    self._pending = seq, frame_id, want_state, self.spec, self.deadline
    try:
      prefix = P.pack_infer_req(frame_id, flags)
      parts = (prefix, warped_b, packed_b)
      budget = self.deadline
      if self._compressed:
        parts = self._codec.encode(prefix, (warped_b, packed_b)) or parts
        budget -= time.monotonic() - self._infer_started
        if budget <= 0:
          raise LinkTimeout('frame deadline elapsed during encoding')
      self.t.send(P.Msg.INFER_REQ, seq, parts, timeout=budget)
      return seq
    except Exception:
      self.dead = True
      self._pending = None
      raise

  def infer_end(self, seq: int) -> np.ndarray:
    try:
      if self.dead or self._pending is None or self._pending[0] != seq or self._pending[3] is not self.spec:
        raise LinkError('unexpected Jetlink inference sequence or model')
      _, frame_id, want_state, spec, deadline = self._pending
      remain = deadline - (time.monotonic() - self._infer_started)
      if remain <= 0:
        raise LinkTimeout('frame deadline elapsed during send')
      msg = self._expect(P.Msg.INFER_RESP, seq, remain)
      # FE requires the full unprojected reply. No optional projection or output codec was negotiated.
      if msg.flags & ~int(P.Flag.PADDED):
        raise LinkError('unexpected Jetlink inference response flags')
      if msg.payload.nbytes < P.INFER_RESP_SIZE:
        raise LinkError('short inference response')
      fid, status, gpu_us, queue_us, total_us = P.unpack_infer_resp(msg.payload)
      if status != P.Status.OK or fid != frame_id:
        raise LinkError(f'invalid inference response frame={fid} status={status}')
      end = P.INFER_RESP_SIZE + spec.output_nbytes
      if msg.payload.nbytes < end:
        raise LinkError('inference response missing model outputs')
      output = np.frombuffer(msg.payload, np.float32, spec.output_nelem, P.INFER_RESP_SIZE).copy()
      if not np.all(np.isfinite(output)):
        raise LinkError('non-finite Jetson model output')
      state = None
      if want_state and msg.payload.nbytes == end:
        raise LinkError('missing inference telemetry')
      if msg.payload.nbytes > end:
        if not want_state:
          raise LinkError('unsolicited inference response data')
        try:
          state = json.loads(bytes(msg.payload[end:]))
        except ValueError as exc:
          raise LinkError('invalid inference telemetry') from exc
        # Carrot selection.check_loaded: sensor-only telemetry may omit loaded.
        if not isinstance(state, dict) or ('loaded' in state and state['loaded'] != spec.sha256):
          raise LinkError('invalid telemetry or changed Jetlink model')
      if not 0 <= time.monotonic() - self._infer_started < deadline:
        raise LinkTimeout('frame deadline elapsed during reply or validation')
      if state is not None:
        self.last_state = state
      self.last_timings = (gpu_us, queue_us, total_us)
      return output
    except Exception:
      self.dead = True
      raise
    finally:
      self._pending = None

  def infer(self, warped: np.ndarray, packed: np.ndarray, frame_id: int = 0,
            reset: bool = False, want_state: bool = False):
    return self.infer_end(self.infer_begin(warped, packed, frame_id, reset, want_state))

  def close(self):
    self.t.close()
