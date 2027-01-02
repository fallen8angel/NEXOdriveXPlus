"""Exercise the installed Carrot Jetlink inference protocol inside one FE bench worker.

Only the byte stream is local. No endpoints, engine uploads, controller, HUD or vehicle messages.
The guarded temporary engine is already loaded and verified by the caller.
"""
from copy import deepcopy
import threading
from types import SimpleNamespace
import weakref

import numpy as np

from jetlink import protocol as P
from jetlink.client import JetlinkClient
from jetlink.server.session import FrameStats, Loaded, NoTelemetry, Request, Session
from jetlink.transport.base import LinkError, StreamTransport
from openpilot.tools.jetson.fe_gelu import recurrent_buffers
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA


class _Loop(StreamTransport):
  """A synchronous, one-message stream. Use the vendor's framing and parser in both directions."""
  request_checkpoint = None
  reply_checkpoint = None

  def send(self, msg_type, seq, parts=(), flags=0, timeout=None):
    # FrameStats has no queue interval. Keep the server's five header
    # words before transport, independent of the reused request/reply view.
    if msg_type == P.Msg.INFER_RESP:
      if not parts or len(parts[0]) != P.INFER_RESP_SIZE:
        raise LinkError('Unexpected FE Jetlink response header')
      self.reply_header = P.unpack_infer_resp(parts[0])
    return super().send(msg_type, seq, parts, flags, timeout)

  def _write(self, bufs):
    # FE has one synchronous writer and no partial sends. Copy directly
    # into the vendor's receive view and publish once, after the last part.
    rx = self.rx
    if rx.start or rx.end:
      raise LinkError('Unexpected FE Jetlink message overlap')
    checkpoint = self.request_checkpoint
    if checkpoint is not None:
      checkpoint('send_copy_offset_ns', 0)
    reply = self.reply_checkpoint
    dest = rx.view
    offset = 0
    for buf in bufs:
      end = offset + buf.nbytes
      if end > dest.nbytes:
        raise LinkError('Unexpected FE Jetlink message size')
      # Jetlink v2 supplies two headers, warped camera bytes, then
      # packed FP32 state. Check after obtaining each body view: even
      # fetching the next view can be delayed beyond the slot.
      if checkpoint is not None and offset >= P.HEADER_SIZE + P.INFER_REQ_SIZE:
        checkpoint('send_copy_offset_ns', offset)
      if reply is not None and offset == P.HEADER_SIZE + P.INFER_RESP_SIZE:
        reply('reply_copy_offset_ns')
      if checkpoint is not None and offset == P.HEADER_SIZE + P.INFER_REQ_SIZE:
        # The two cameras share one wire part. If the first plane used
        # the slot, do not copy the second plane or publish either one.
        half = buf.nbytes // 2
        dest[offset:offset + half] = buf[:half]
        checkpoint('send_copy_offset_ns', offset + half)
        dest[offset + half:end] = buf[half:]
      else:
        dest[offset:end] = buf
      offset = end
    if checkpoint is not None:
      # A preempted copy may have expired. Keep the entire request
      # invisible to the receiver until its final byte is in time.
      checkpoint('send_copy_offset_ns', offset)
    if reply is not None:
      reply('reply_copied_offset_ns')
    rx.committed(offset)
    return offset

  def recv(self, timeout=None):
    message = super().recv(timeout)
    if message.flags or self.rx.available:
      # The FE v2 request and response are both short of a packet boundary.
      raise LinkError('Unexpected FE Jetlink flags or trailing frame')
    # The generic parser skips the reserved word and padding. FE v2 sets
    # both to zero on every request and reply, including resets.
    if not self.rx.buf.startswith(P.pack_header(message.msg_type, message.seq, message.payload.nbytes)):
      raise LinkError('Unexpected FE Jetlink header bytes')
    if message.msg_type == P.Msg.INFER_RESP and message.payload.nbytes != P.INFER_RESP_SIZE + 2576 * 4:
      # WANT_STATE is off. Jetlink normally tolerates malformed trailing telemetry.
      raise LinkError('Unexpected FE Jetlink response length')
    if self.reply_checkpoint is not None:
      # The FE client still has to check the response ID, status, and FP32
      # payload after the vendor's stream parser has consumed the frame.
      self.reply_checkpoint('reply_received_offset_ns')
    return message

  def _read_into(self, dest, timeout):
    raise LinkError('Missing FE Jetlink bytes')

  def close(self):
    self._desynced = True


def _check_input_bytes(buf, payload, image, state, checkpoint=None):
  # One frame starts at byte zero in the synchronous loop. Bind the parsed
  # view to that exact byte range before comparing in-place on the bytearray.
  # startswith uses a bounded byte comparison without a per-word bool array.
  # Two one-byte views overlap only at the same address. Avoid materializing
  # two arrays and their array interface dictionaries for each request.
  if (payload.obj is not buf or not payload.c_contiguous or payload.format != 'B' or payload.ndim != 1
      or not np.shares_memory(payload[:1], memoryview(buf)[P.HEADER_SIZE:P.HEADER_SIZE + 1])):
    raise LinkError('Unexpected FE Jetlink input bytes view')
  offset = P.HEADER_SIZE + P.INFER_REQ_SIZE
  if checkpoint is not None:
    # Don't read the second camera if comparing the first exhausted the slot.
    raw = memoryview(image).cast('B')
    half = raw.nbytes // 2
    if not buf.startswith(raw[:half], offset, offset + half):
      raise LinkError('FE Jetlink input bytes changed')
    checkpoint('input_first_plane_offset_ns')
    offset += half
    image = raw[half:]
  for source in (image, state):
    end = offset + source.nbytes
    if not buf.startswith(source, offset, end):
      raise LinkError('FE Jetlink input bytes changed')
    offset = end
    # A slow image comparison must not start another read of state bytes
    # after expiry, even before advancing the feedback queues.
    if source is image and checkpoint is not None:
      checkpoint('input_image_checked_offset_ns')
  if offset != P.HEADER_SIZE + payload.nbytes:
    raise LinkError('Unexpected FE Jetlink input size')


def _model_contract(spec):
  # Comma and the server use distinct dataclasses for the same wire spec.
  if spec is None:
    return None
  return (spec.sha256, spec.nbytes, spec.frame_skip, spec.checkpoint,
          spec.input_shapes, spec.output_shapes, spec.output_slices)


def _watch_reset(ring, name, pending):
  # Observe only this disposable server's four rings. Holding a bound
  # method on its own ring would retain the camera storage until cyclic GC.
  owner, reset = weakref.ref(ring), type(ring).reset

  def checked_reset():
    if name not in pending:
      raise LinkError('Unexpected FE Jetlink queue reset')
    reset(owner())
    pending.remove(name)

  ring.reset = checked_reset


class Replay:
  """Only dispatch INFER_REQ. Leave input hashes, launch deadline and device readbacks in the FE runner."""

  def __init__(self, spec, *, image_cast=None):
    if spec.sha256 != MODEL_SHA or spec.frame_skip != 4 or spec.output_nelem != 2576:
      raise ValueError('Unexpected FE Jetlink spec')
    queues, self.inputs = recurrent_buffers(spec, original=False, image_cast=image_cast, borrow_images=True)
    # PolicyQueues caches its own model and unpacking layout. A new
    # container can retain all four ring objects and their head positions.
    self._queues = queues
    self._packed_layout = deepcopy(queues._packed_layout)
    self._cameras = queues.img_q, queues.big_img_q
    self._windows = tuple((q, q.name, q.storage, q.views) for q in self._cameras)
    self._pending_resets = set()
    self._steps = 0
    self._feedback = None
    desire, _, _, features = self._packed_layout
    # Reuse only the conversion scratch, never the immutable comparison bytes.
    self._desire = np.empty(desire[1] - desire[0], np.float16)
    self._features = np.empty(features[1] - features[0], np.float16)
    # An empty replacement buffer can have identical sampled bytes and
    # preserve the head. Pin the storage and modulus without copying rows.
    self._rings = {}
    for name in ('img_q', 'big_img_q', 'desire_q', 'feat_q'):
      ring = getattr(queues, name)
      self._rings[name] = (ring, ring.buf, ring.n)
      _watch_reset(ring, name, self._pending_resets)
    self.engine = SimpleNamespace(last_gpu_us=0, run=None)  # Slot timing comes from the FE runner.
    loaded = Loaded(spec.sha256, spec, self.engine, queues, self.inputs)
    host = SimpleNamespace(lock=threading.Lock(), loaded=loaded, telemetry=NoTelemetry(), frame_stats=FrameStats(maxlen=1))
    stream = _Loop(max(spec.infer_req_nbytes, P.INFER_RESP_SIZE + spec.output_nbytes) + P.HEADER_SIZE + 1)
    # RxBuffer reuses one fixed allocation here. Pin a no-copy array view
    # for alias checks so the received bytes can never attest themselves.
    self._rx_buf = stream.rx.buf
    self._rx_view = stream.rx.view
    self._rx_bytes = np.frombuffer(self._rx_buf, np.uint8)
    self.session = Session(stream, host)
    self.session.request = Request(spec.sha256, spec.nbytes, spec.frame_skip)
    self.client = JetlinkClient(stream, name='nexo-fe-bench')
    self.client.spec = spec
    self._contract = deepcopy(_model_contract(spec))  # Frozen specs still contain mutable dictionaries.
    self._request = self.session.request
    self.request_size = spec.infer_req_nbytes
    self.image_shape, self.state_size = spec.warped_shape, spec.packed_nelem
    self.completed = self.resets = 0
    self.request_checkpoint = None
    self._call = self._expected_wire = None

  def _verify_sequence(self, expected):
    # This disposable loop issues exactly one INFER per frame, no HELLO
    # or state requests. Both clients start at zero. An echoed sequence
    # alone cannot detect a repeated or skipped request from that client.
    if (type(self.client.seq) is not int or self.client.seq != expected
        or self.client.dead is not False or self.client.t._desynced):
      raise LinkError('Broken FE Jetlink request sequence')

  def _verify_model(self):
    # A session compares the loaded engine with its current request.
    # Even if both agree, this bench may only replay the original FE model.
    loaded = self.session.host.loaded
    if (self.session.request != self._request or loaded is None or loaded.sha256 != MODEL_SHA
        or _model_contract(loaded.spec) != self._contract
        or (self.client.spec is not loaded.spec and _model_contract(self.client.spec) != self._contract)
        or loaded.queues is not self._queues or loaded.queues.spec is not loaded.spec
        or loaded.queues.frame_skip != self._request.frame_skip or loaded.queues._packed_layout != self._packed_layout
        or loaded.engine is not self.engine or loaded.host_inputs is not self.inputs):
      raise LinkError('Changed FE Jetlink model contract')

  def _verify_history(self, expected):
    self._verify_sequence(expected)
    self._verify_model()
    # A reset flag alone cannot distinguish a missing reset from a
    # successful one on a zero-filled history. Also verify the last push,
    # where a changed ring or head would have no next frame to expose it.
    if self._pending_resets:
      raise LinkError('Missing FE Jetlink queue reset')
    queues = self.session.host.loaded.queues
    for name, (ring, buf, capacity) in self._rings.items():
      if (getattr(queues, name, None) is not ring or ring.buf is not buf
          or type(ring.n) is not int or ring.n != capacity or type(ring.head) is not int or ring.head != self._steps % capacity):
        raise LinkError('Changed FE Jetlink queue history')
    # The mirrored sixth row is outside ring.buf. A replacement can
    # otherwise survive a reset and only surface at the next wrap.
    for ring, name, storage, views in self._windows:
      if (ring.storage is not storage or ring.views is not views or ring.name != name
          or ring.feeds is not self.inputs or self.inputs.get(name) is not views[ring.head]):
        raise LinkError('Changed FE Jetlink queue history')
    # The most recent feature row will only enter a later stride-4
    # gather. A desire maximum may never expose the individual row.
    if self._feedback is not None:
      for ring, expected_row in zip((queues.desire_q, queues.feat_q), self._feedback, strict=True):
        if ring.buf[ring.head - 1].tobytes() != expected_row:
          raise LinkError('Changed FE Jetlink queue history')

  def run(self):
    # Session._infer has decoded the frame and advanced its own PolicyQueues.
    call, self._call = self._call, None
    if call is None:
      raise LinkError('Unexpected FE Jetlink engine call')
    if self.request_checkpoint is not None:
      # PolicyQueues still gathers features, desire and controls after
      # the second camera. Stop before auditing a stale request.
      self.request_checkpoint('queue_end_offset_ns')
    self._verify_history(self.completed + 1)
    values = call(self.inputs)
    if set(values) != {'outputs'} or values['outputs'].shape != (1, 2576) or values['outputs'].dtype != np.float16:
      raise ValueError('Unexpected FE Jetlink engine outputs')
    # Snapshot the exact FP32 reply before the session can touch the
    # borrowed output. An overwritten FP16 view must not attest itself.
    self._expected_wire = values['outputs'].ravel().astype(np.float32)
    return values

  def exchange(self, image, state, reset, call):
    stream = self.client.t
    fid = self.completed + 1
    try:
      if (image.shape != self.image_shape or image.dtype != np.uint8 or not image.flags.c_contiguous
          or state.shape != (self.state_size,) or state.dtype != np.float32 or not state.flags.c_contiguous
          or stream.rx.buf is not self._rx_buf or stream.rx.view is not self._rx_view
          or np.shares_memory(image, self._rx_bytes) or np.shares_memory(state, self._rx_bytes)):
        raise LinkError('Unexpected FE Jetlink input layout')
      self._verify_history(self.completed)
      checkpoint = self.request_checkpoint
      if checkpoint is not None:
        # Checking the model and four queues may exhaust the slot.
        # Stop before infer_begin allocates the next client sequence.
        checkpoint('client_start_offset_ns')
      stream.request_checkpoint = checkpoint
      try:
        seq = self.client.infer_begin(image, state, frame_id=fid, reset=reset)
      finally:
        stream.request_checkpoint = None  # The reply uses the same loop.
      if checkpoint is not None:
        checkpoint('send_offset_ns')
      self._verify_sequence(fid)
      request = stream.recv()
      if (type(seq) is not int or seq != fid or request.msg_type != P.Msg.INFER_REQ or request.seq != seq
          or request.payload.nbytes != self.request_size
          or P.unpack_infer_req(request.payload) != (fid, P.Flag.RESET_QUEUES if reset else 0)):
        raise LinkError('Unexpected FE Jetlink request')
      # Parsing or validating the bytes can use up the slot. In that case
      # do not start the next comparison or take a new feedback snapshot.
      if checkpoint is not None:
        checkpoint('request_header_offset_ns')
      # Queuing samples only some history rows and rounds FP32 to FP16.
      # Check both camera planes and every FP32 word, including signed zero.
      _check_input_bytes(stream.rx.buf, request.payload, image, state, checkpoint)
      if checkpoint is not None:
        checkpoint('input_checked_offset_ns')
      # Session builds both camera and packed FP32 views directly on this
      # borrowed message. Prevent queue code from changing verified bytes
      # before the FP16 conversion, without copying the camera planes.
      request.payload = request.payload.toreadonly()
      # Snapshot only the two queued FP16 rows (1,040 bytes on FE)
      # from the checked request, independently of the server buffers.
      desire, _, _, features = self._packed_layout
      self._desire[:] = state[desire[0]:desire[1]]
      self._features[:] = state[features[0]:features[1]]
      self._feedback = self._desire.tobytes(), self._features.tobytes()
      self._call = call
      self.engine.run = self.run
      # Match the response against the local server's own record. A frame
      # that never recorded timings cannot borrow the preceding sample.
      samples = self.session.host.frame_stats.samples
      samples.clear()
      if checkpoint is not None:
        # A late request must not advance the policy history or reset it.
        checkpoint('queue_start_offset_ns')
        for camera in self._cameras:
          camera.checkpoint = checkpoint
      stream.reply_header = None
      if reset:
        self._pending_resets.update(self._rings)
      self._steps = 1 if reset else self._steps + 1
      stream.reply_checkpoint = checkpoint
      try:
        self.session.handle(request)
        if checkpoint is not None:
          checkpoint('reply_ready_offset_ns')
        wire = self.client.infer_end(seq)
      finally:
        stream.reply_checkpoint = None
      if checkpoint is not None:
        checkpoint('reply_decode_offset_ns')
      self._verify_history(fid)
      timings = self.client.last_timings
      if (stream.rx.available or type(timings) is not tuple or len(timings) != 3 or any(type(t) is not int for t in timings)
          or stream.reply_header != (fid, P.Status.OK, *timings)):
        raise LinkError('Unexpected FE Jetlink response timing')
      gpu_us, queue_us, total_us = timings
      if (len(samples) != 1 or samples[0][1:] != (total_us, gpu_us)
          or gpu_us != 0 or not 0 <= queue_us <= total_us):
        raise LinkError('Unexpected FE Jetlink response timing')
      # infer_end copies native FP32 out of the reusable receive buffer.
      # The synchronous stream still holds the response at byte zero.
      # Compare both copies to those bytes before FP16 rounding. Checking
      # only the decoded array would miss a bit lost inside the decoder.
      offset = P.HEADER_SIZE + P.INFER_RESP_SIZE
      if (self._expected_wire is None or self.session.frames != fid
          or type(wire) is not np.ndarray or wire.dtype != np.float32 or wire.shape != (2576,)
          or not wire.flags.owndata or not wire.flags.c_contiguous
          or not stream.rx.buf.startswith(self._expected_wire, offset) or not stream.rx.buf.startswith(wire, offset)):
        raise LinkError('FE Jetlink response changed')
      self.completed = fid
      self.resets += int(reset)
      return {'outputs': wire.astype(np.float16).reshape(1, 2576)}
    except BaseException:
      self.client.dead = True  # Never resume a partly advanced history.
      raise
    finally:
      for camera in self._cameras:
        camera.checkpoint = None
      self.engine.run = self._call = self._expected_wire = None
