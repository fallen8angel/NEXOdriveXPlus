"""Real Jetlink framing + session + queues. No hardware, socket, service or engine installation."""
from dataclasses import replace
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe, prepare_engine


@pytest.fixture(scope='module')
def vendor():
  with pytest.MonkeyPatch.context() as patch:
    if root := os.getenv('CARROT_JETSON'):
      patch.syspath_prepend(str(Path(root) / 'third_party/jetlink'))
    else:
      pytest.importorskip('jetlink')
    from jetlink.spec import spec_from_onnx
    from openpilot.tools.jetson import fe_jetlink
    from openpilot.tools.jetson.fe_study import verify_vendor_files
    import jetlink
    verify_vendor_files(Path(jetlink.__file__).parent)
    yield fe_jetlink, spec_from_onnx(str(Path(__file__).resolve().parents[4] / prepare_engine.MODEL), frame_skip=4)


@pytest.fixture(scope='module')
def converter():
  from openpilot.tools.nexo_usb.fe_input_cast import native_u8_to_f16
  if sys.platform != 'linux' or not Path('/usr/bin/cc').is_file():
    pytest.skip('Linux compiler needed for optional camera experiment')
  return native_u8_to_f16()


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('cast', [False, True])
def test_same_six_inputs_and_returned_bits_across_resets(vendor, native, cast, request):
  module, spec = vendor
  link = module.Replay(spec, image_cast=request.getfixturevalue('converter') if cast else None)
  if native:
    from openpilot.selfdrive.modeld.jetlink.client import JetlinkClient
    from openpilot.selfdrive.modeld.jetlink.spec import ModelSpec
    link.client = JetlinkClient(link.client.t)
    link.client.spec = ModelSpec.from_dict(spec.to_dict())
  for _ in range(2):
    # Independent original queue, including native uint8 image history.
    queue, source = fe.recurrent_buffers(spec, original=True)
    state = np.zeros(spec.packed_nelem, np.float32)
    for i, (image, controls) in enumerate(fe.recurrent_stimuli(spec, 6)):
      state[:12] = controls
      queue.step_into(image, state, source)
      output = np.full((1, 2576), i + 1, np.float16)
      output[0, [0, 1065, -1]] = [-0., -0., np.float16(65504)]
      def evaluate(feeds, source=source, output=output):
        assert len(feeds) == 6 and fe._input_hash(feeds) == fe._input_hash(source, original=True)
        return {'outputs': output}
      result = link.exchange(image, state, i == 0, evaluate)['outputs']
      assert result.tobytes() == output.tobytes() and not np.shares_memory(result, output)
      state[12:] = result[0, spec.output_slices['hidden_state']]
  assert (link.completed, link.resets) == (12, 2)
  assert link.engine.run is None


@pytest.mark.parametrize('fault', ['sha', 'skip', 'seq', 'fid', 'nan', 'reset', 'tail', 'short', 'trailing', 'signed', 'extra_output', 'flags'])
def test_rejects_wrong_engine_or_wire_response_and_abandons_history(vendor, monkeypatch, fault):
  module, spec = vendor
  link = module.Replay(spec)
  loaded = link.session.host.loaded
  protocol = module.P
  if fault == 'sha':
    loaded.sha256 = '0'*64
  if fault == 'skip':
    loaded.spec = replace(spec, frame_skip=1)
  if fault == 'reset':
    pack = protocol.pack_infer_req
    monkeypatch.setattr(protocol, 'pack_infer_req', lambda fid, flags: pack(fid, 0))
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  send = link.session._send
  calls = []
  def corrupt(kind, seq, parts, flags=0):
    if fault in ('tail', 'signed'):
      parts[1] = parts[1].copy()
      # This single-bit error would vanish if checked after FP16 conversion.
      parts[1].view(np.uint32)[-1] ^= 1 if fault == 'tail' else 0x80000000
    if fault == 'short':
      parts[1] = parts[1][:-1]
    if fault == 'fid':
      parts[0] = protocol.pack_infer_resp(2, 0, 0, 0, 0)
    if fault == 'trailing':
      parts.append(b'{}')
    send(kind, seq + int(fault == 'seq'), parts, 4 if fault == 'flags' else flags)
  monkeypatch.setattr(link.session, '_send', corrupt)
  def evaluate(_):
    calls.append(True)
    out = np.zeros((1, 2576), np.float16)
    if fault == 'nan':
      out[0, 1] = np.nan
    return dict(outputs=out, extra=out) if fault == 'extra_output' else dict(outputs=out)
  with pytest.raises((module.LinkError, ValueError)):
    link.exchange(image, state, True, evaluate)
  assert link.completed == 0 and link.client.dead and link.engine.run is None
  with pytest.raises(module.LinkError):
    link.exchange(image, state, True, evaluate)
  assert len(calls) == int(fault not in ('sha', 'skip', 'reset'))


@pytest.mark.parametrize('fault', ['none', 'delay', 'changed_input', 'wrong_feedback', 'request_ulp', 'reply_ulp'])
def test_paced_uses_received_inputs_and_charges_reply_to_same_slot(vendor, monkeypatch, fault):
  from openpilot.tools.jetson import model_accuracy
  module, spec = vendor
  now = [0]
  monkeypatch.setattr(fe, 'PACED_FRAMES', 10)
  dummy = {'test': np.zeros(1, np.float16)}
  monkeypatch.setattr(model_accuracy, 'feeds_for_case', lambda *a, **kw: {**dummy, 'img': np.zeros(1, np.uint8), 'big_img': np.zeros(1, np.uint8)})
  out = np.zeros((1, 2576), np.float16)
  out[0, 1064] = 1.
  expected = [('static' if i < 8 else 'recurrent', out.tobytes()) for i in range(148)]
  hashes = []
  def record(_, feeds):
    hashes.append(fe._input_hash(feeds))
    return out
  fe._sequence({}, spec, record, original=False)
  evidence = dict(machine=fe.platform.machine(), frame_hashes=hashes, inputs_sha256=fe._history_hash(hashes))
  original = module.Replay.exchange

  def exchange(self, image, state, reset, call):
    if fault == 'changed_input':
      image[0, 0, 0, 0] ^= 1
    if not reset and fault == 'request_ulp':
      state.view(np.uint32)[12] ^= 1
    values = original(self, image, state, reset, call)
    if not reset and fault == 'reply_ulp':
      state.view(np.uint32)[12] ^= 1
    if fault == 'delay':
      now[0] += fe.PERIOD_NS
    return values
  monkeypatch.setattr(module.Replay, 'exchange', exchange)
  calls = []
  def run(feeds):
    calls.append(True)
    now[0] += 1
    actual = out.copy()
    if fault == 'wrong_feedback' and len(calls) == 9:
      actual[0, 1064] += 1
    return dict(outputs=actual)

  def play():
    return fe.paced_replay((dict(sha256=spec.sha256), spec, evidence, expected), run, jetlink=True, plan_sha256='a'*64,
                           clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + round(s*1e9)))
  if fault.endswith('_ulp'):
    with pytest.raises(ValueError, match='packed state'):
      play()
    assert len(calls) == (9 if fault == 'request_ulp' else 10)
    return
  if fault == 'changed_input':
    with pytest.raises(ValueError, match='input history'):
      play()
    assert len(calls) == 8
    return
  result = play()
  assert result['jetlink_resets'] == 1 and result['jetlink_frames'] == len(calls) - 8
  assert result['outputs']['different_values'] == int(fault == 'wrong_feedback')
  assert len(calls) == (10 if fault == 'none' else 9)
  assert result.get('timing_failure_frame') == (9 if fault == 'delay' else None)
  assert not fe.paced_passed(result, require_jetlink=True)


@pytest.mark.parametrize('part', ['img', 'big_img', 'controls', 'feedback'])
@pytest.mark.parametrize('detached', [True, False])
def test_wire_bytes_verified_before_advancing_queues(vendor, monkeypatch, part, detached):
  module, spec = vendor
  link = module.Replay(spec)
  stream = link.client.t
  recv = stream.recv
  start = module.P.INFER_REQ_SIZE
  offset = dict(img=start, big_img=start + spec.warped_nbytes - 1, controls=start + spec.warped_nbytes, feedback=-4)[part]
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  # The smallest FP32 subnormal becomes zero at the FP16 model boundary.
  def damaged(*args, **kwargs):
    request = recv(*args, **kwargs)
    if request.msg_type == module.P.Msg.INFER_REQ:
      payload = bytearray(request.payload) if detached else request.payload
      payload[offset] ^= 1
      return replace(request, payload=memoryview(payload))
    return request
  monkeypatch.setattr(stream, 'recv', damaged)
  calls = []
  def execute(_):
    calls.append(True)
    return {'outputs': np.zeros((1, 2576), np.float16)}
  with pytest.raises(module.LinkError, match='input bytes'):
    link.exchange(image, state, True, execute)
  assert not calls and not link.completed and not link.resets and link.client.dead
  assert link.session.host.loaded.queues.img_q.head == 0


@pytest.mark.parametrize('fault', ['none', 'absent', 'reset'])
def test_cpu_only_build_preparation_uses_the_link_before_tensorrt(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  baseline = object()
  trial = {'source': 'original'}
  report = proof()['cpu_replay']
  if fault == 'absent':
    del report['jetlink_frames']
  elif fault == 'reset':
    report['jetlink_resets'] = 0
  monkeypatch.setattr(fe, 'export', lambda *_: trial)
  monkeypatch.setattr(fe, 'reference', lambda _, **kw: baseline)
  monkeypatch.setattr(fe, 'release_unused', lambda: proof()['heap']['export'])
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  calls = []
  def prepare(current, **options):
    assert current is trial and options == {'baseline': baseline, 'jetlink': True}
    calls.append(True)
    return report
  monkeypatch.setattr(fe, 'cpu_check', prepare)
  result = {}
  if fault == 'none':
    assert fe.prepare_comparison(tmp_path, tmp_path, result) == (trial, baseline)
  else:
    with pytest.raises(ValueError, match='CPU parity'):
      fe.prepare_comparison(tmp_path, tmp_path, result)
  assert result['cpu_replay'] is report and calls == [True]


@pytest.mark.parametrize('fault', ['queue', 'total', 'gpu', 'missing'])
def test_reply_timings_must_match_this_session_sample(vendor, monkeypatch, fault):
  module, spec = vendor
  link = module.Replay(spec)
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  send = link.session._send
  calls = []

  def execute(feeds):
    calls.append(True)
    return dict(outputs=np.zeros((1, 2576), np.float16))

  link.exchange(image, state, True, execute)

  def damage(kind, seq, parts, flags=0):
    fid, status, gpu, queue, total = module.P.unpack_infer_resp(parts[0])
    if fault == 'queue':
      queue = total + 1
    elif fault == 'total':
      total += 1
    elif fault == 'gpu':
      gpu += 1
    parts[0] = module.P.pack_infer_resp(fid, status, gpu, queue, total)
    send(kind, seq, parts, flags)

  monkeypatch.setattr(link.session, '_send', damage)
  if fault == 'missing':
    monkeypatch.setattr(module.FrameStats, 'record', lambda *_: None)
  with pytest.raises(module.LinkError, match='timing'):
    link.exchange(image, state, False, execute)
  assert len(calls) == 2 and link.completed == 1 and link.client.dead


@pytest.mark.parametrize('fault', ['wire', 'decoded', 'float', 'unread'])
def test_response_queue_time_is_bound_to_the_sent_frame(vendor, monkeypatch, fault):
  module, spec = vendor
  link = module.Replay(spec)
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  stream = link.client.t
  protocol = module.P
  write, receive = stream._write, link.client.infer_end
  zeros = np.zeros((1, 2576), np.float16)

  def changed(queue, total):
    # Still a plausible interval according to the old range check.
    assert 0 < queue <= total
    return queue & (queue - 1)  # Flip one set bit.

  def alter(parts):
    size = write(parts)
    if fault == 'wire' and size == protocol.HEADER_SIZE + protocol.INFER_RESP_SIZE + spec.output_nbytes:
      offset = protocol.HEADER_SIZE
      fid, status, gpu, queue, total = protocol.unpack_infer_resp(stream.rx.buf, offset)
      stream.rx.buf[offset:offset+protocol.INFER_RESP_SIZE] = protocol.pack_infer_resp(fid, status, gpu, changed(queue, total), total)
    return size

  def finish(seq):
    if fault == 'unread':
      link.client.last_timings = protocol.unpack_infer_resp(stream.rx.buf, protocol.HEADER_SIZE)[2:]
      return zeros.ravel().astype(np.float32)
    outputs = receive(seq)
    gpu, queue, total = link.client.last_timings
    if fault in ('decoded', 'float'):
      link.client.last_timings = (gpu, float(queue) if fault == 'float' else changed(queue, total), total)
    return outputs

  monkeypatch.setattr(stream, '_write', alter)
  monkeypatch.setattr(link.client, 'infer_end', finish)
  with pytest.raises(module.LinkError, match='timing'):
    link.exchange(image, state, True, lambda _: dict(outputs=zeros))
  assert not link.completed and not link.resets and link.client.dead


@pytest.mark.parametrize('shift', [-1, 1])
def test_request_must_use_the_checked_range_even_with_identical_pixels(vendor, shift):
  module, spec = vendor
  image = np.zeros(spec.warped_shape, np.uint8)
  state = np.zeros(spec.packed_nelem, np.float32)
  size = spec.infer_req_nbytes
  start = module.P.HEADER_SIZE
  data = bytearray(start + size + 1)
  module._check_input_bytes(data, memoryview(data)[start:start + size], image, state)
  with pytest.raises(module.LinkError, match='input bytes view'):
    module._check_input_bytes(data, memoryview(data)[start + shift:start + shift + size], image, state)


@pytest.mark.parametrize('fault', ['short', 'shape', 'dtype', 'corrupt', 'none'])
def test_camera_conversion_complete_lookup_domain(vendor, monkeypatch, fault):
  from jetlink import queues
  table = queues._U8_TO_F16_BITS
  # Every neighbouring pixel pair, a full 16,384-byte block boundary and an odd tail.
  pixels = np.arange(65536, dtype=np.uint16).view(np.uint8)
  pixels = np.append(pixels, np.uint8(255))
  out = np.full(pixels.shape, np.nan, dtype=np.float16)
  if fault == 'none':
    fe._convert_image(pixels, out)
    assert out.tobytes() == pixels.astype(np.float16).tobytes()
    return
  invalid = {'short': table[:-1], 'shape': table.reshape(16, 16), 'dtype': table.view(np.float16)}
  invalid['corrupt'] = table.copy()
  invalid['corrupt'][255] ^= 1
  monkeypatch.setattr(queues, '_U8_TO_F16_BITS', invalid[fault])
  with pytest.raises(ValueError, match='camera conversion table'):
    fe._convert_image(pixels, out)
  assert np.isnan(out).all()


@pytest.mark.parametrize('offset', [20, 27, 28, 31])
@pytest.mark.parametrize('reply', [False, True])
def test_v2_reserved_word_and_header_padding_cannot_change(vendor, monkeypatch, reply, offset):
  module, spec = vendor
  link = module.Replay(spec)
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  stream = link.client.t
  write = stream._write
  calls = []

  def damage(parts):
    size = write(parts)
    if bool(calls) == reply:
      stream.rx.buf[offset] ^= 1
    return size

  def execute(_):
    calls.append(True)
    return dict(outputs=np.zeros((1, 2576), np.float16))

  monkeypatch.setattr(stream, '_write', damage)
  with pytest.raises(module.LinkError, match='header'):
    link.exchange(image, state, True, execute)
  assert link.client.dead and link.completed == link.resets == 0
  assert len(calls) == int(reply)
  assert link.session.host.loaded.queues.img_q.head == int(reply)


def test_loop_publishes_only_one_complete_request(vendor, monkeypatch):
  module, spec = vendor
  link = module.Replay(spec)
  image, _ = next(fe.recurrent_stimuli(spec, 1))
  state = np.zeros(spec.packed_nelem, np.float32)
  stream = link.client.t
  rx = stream.rx
  commit = rx.committed
  sizes = []
  def record(size):
    sizes.append(size)
    commit(size)
  monkeypatch.setattr(rx, 'committed', record)
  link.client.infer_begin(image, state, frame_id=138)
  assert sizes == [module.P.HEADER_SIZE + spec.infer_req_nbytes]
  stream.recv()
  # A malformed final part must not make any preceding bytes readable.
  with pytest.raises((ValueError, module.LinkError)):
    stream._write([memoryview(b'head'), memoryview(np.zeros(2, np.uint16))])
  assert not rx.available
  with pytest.raises(module.LinkError):
    stream._write([memoryview(b'head'), memoryview(bytes(len(rx.buf)))])
  assert not rx.available


def test_trial_cast_validates_layout_before_writing(converter):
  src = np.arange(256, dtype=np.uint8)
  dest = np.full(256, np.nan, dtype=np.float16)
  unaligned = np.empty(513, np.uint8)[1:].view(np.float16)
  readonly = dest.view()
  readonly.flags.writeable = False
  for a, b in ((src, dest.reshape(16, 16)), (src.view(np.int8), dest), (src, dest.view(np.int16)),
               (src[::-1], dest), (src, dest[::-1]), (src, unaligned), (src, readonly),
               (dest.view(np.uint8)[:256], dest), (src.tolist(), dest)):
    with pytest.raises(ValueError, match='input buffers'):
      converter(a, b)
  assert np.isnan(dest).all()
  assert converter(src, dest) is dest
  assert dest.tobytes() == src.astype(np.float16).tobytes()


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux only')
def test_trial_cast_rejects_unpinned_source(monkeypatch):
  from openpilot.tools.nexo_usb import fe_input_cast
  monkeypatch.setattr(fe_input_cast, 'SOURCE_SHA256', '0' * 64)
  monkeypatch.setattr(fe_input_cast.subprocess, 'run', lambda *a, **kw: pytest.fail('Unexpected compilation'))
  with pytest.raises(ValueError, match='cast source'):
    fe_input_cast.native_u8_to_f16()


def test_borrowed_camera_history_is_contiguous_read_only_and_reset(vendor):
  module, spec = vendor
  link = module.Replay(spec)
  queues = link.session.host.loaded.queues
  state = np.zeros(spec.packed_nelem, np.float32)
  rows = [np.full(spec.warped_shape, i, np.uint8) for i in range(1, 14)]
  for row in rows:
    row[1] += 128
  for n, image in enumerate(rows):
    reset = n in (0, 7)
    if reset:
      seen = 0
    def evaluate(feeds, seen=seen, n=n, image=image):
      for i, (name, ring) in enumerate((('img', queues.img_q), ('big_img', queues.big_img_q))):
        window = feeds[name]
        assert window.flags.c_contiguous and not window.flags.writeable
        assert np.shares_memory(window, ring.buf)
        with pytest.raises(ValueError):
          window.setflags(write=True)
        assert np.array_equal(window[0, 6:], image[i])
        if seen < 4:
          assert not window[0, :6].any()
        else:
          assert np.array_equal(window[0, :6], rows[n-4][i])
      return {'outputs': np.zeros((1, 2576), np.float16)}
    link.exchange(image, state, reset, evaluate)
    seen += 1
  assert link.completed == 13 and link.resets == 2


@pytest.mark.parametrize('name', ['img', 'big_img'])
def test_camera_window_verification_without_temporary_masks(vendor, name, monkeypatch):
  from openpilot.tools.jetson import engine_candidates as checks
  module, spec = vendor
  link = module.Replay(spec)
  ring = next(q for q in link._cameras if q.name == name)
  if checks._camera_compare() is None:
    pytest.skip('host memcmp unavailable')
  monkeypatch.setattr(np, 'array_equal', lambda *_: pytest.fail('unexpected camera verification mask'))
  for window in ring.views:
    guarded = fe._readonly_feeds({name: window})[name]
    host = guarded.copy()
    for source in (window, guarded):
      with pytest.raises(ValueError):
        source.flags.writeable = True
      assert checks.same_input_bits(name, host, source)
      host.view(np.uint16).flat[-1] ^= 1
      assert not checks.same_input_bits(name, host, source)
      host.view(np.uint16).flat[-1] ^= 1


@pytest.mark.parametrize('original,borrow', [(True, False), (False, False), (False, True)])
def test_default_image_history_released_before_fe_allocations(vendor, monkeypatch, original, borrow):
  import weakref
  from jetlink.queues import RingQueue

  _, spec = vendor
  initial = []
  later = []
  init = RingQueue.__init__

  def measure(ring, shape, dtype):
    if tuple(shape[1:]) == tuple(spec.img_buf_shape[1:]):
      if len(initial) == 2:
        later.append(sum(ref().nbytes for ref in initial if ref() is not None))
      init(ring, shape, dtype)
      if len(initial) < 2:
        initial.append(weakref.ref(ring.buf))
    else:
      init(ring, shape, dtype)

  monkeypatch.setattr(RingQueue, '__init__', measure)
  queue, _ = fe.recurrent_buffers(spec, original=original, borrow_images=borrow)
  assert later == [0, 0]
  assert not np.shares_memory(queue.img_q.buf, queue.big_img_q.buf)


@pytest.mark.parametrize('part', ['img', 'big_img', 'controls', 'feedback', 'replaced'])
def test_request_source_cannot_alias_receive_buffer(vendor, monkeypatch, part):
  module, spec = vendor
  link = module.Replay(spec)
  stream = link.client.t
  start = module.P.HEADER_SIZE + module.P.INFER_REQ_SIZE
  packed = start + spec.warped_nbytes
  if part == 'replaced':
    stream.rx.buf = bytearray(len(stream.rx.buf))
    stream.rx.view = memoryview(stream.rx.buf)
    part = 'img'
  offset = dict(img=start, big_img=packed - 1, controls=packed, feedback=packed + (spec.packed_nelem - 1) * 4)[part]
  image = np.zeros(spec.warped_shape, np.uint8)
  state = np.zeros(spec.packed_nelem, np.float32)
  if offset < packed:
    image = np.frombuffer(stream.rx.buf, np.uint8, count=image.size, offset=start).reshape(spec.warped_shape)
  else:
    state = np.frombuffer(stream.rx.buf, np.float32, count=state.size, offset=packed)
  # Even a read-only sender could otherwise attest the receiver's own corrupted bytes.
  image.flags.writeable = state.flags.writeable = False
  recv = stream.recv

  def damage(*args, **kwargs):
    message = recv(*args, **kwargs)
    if message.msg_type == module.P.Msg.INFER_REQ:
      stream.rx.buf[offset] ^= 1
    return message

  monkeypatch.setattr(stream, 'recv', damage)
  with pytest.raises(module.LinkError, match='input layout'):
    link.exchange(image, state, True, lambda _: {'outputs': np.zeros((1, 2576), np.float16)})
  assert link.client.dead and not link.client.seq and not link.completed and not stream.rx.available


@pytest.mark.parametrize('camera', [None, 'img'])
def test_camera_conversion_rejects_overlap_before_first_block(vendor, camera):
  # A block can overwrite the next block's source even if np.take protects a single call.
  dest = np.full(196608, 3.34, np.float16)
  src = dest.view(np.uint8)[:dest.size]
  src.flags.writeable = False
  before = dest.tobytes()
  with pytest.raises(ValueError, match='plane layout'):
    fe._convert_image(src, dest, camera=camera)
  assert dest.tobytes() == before


@pytest.mark.parametrize('tail', [0, 1, 7, 15, 31])
def test_native_cast_full_camera_and_unaligned_tail(converter, tail):
  size = 196608 + tail
  # All byte values, an odd source address and guards on both sides of
  # the output. An unrolled loop must never round the final write up.
  source = np.arange(size + 1, dtype=np.uint8)[1:]
  source.flags.writeable = False
  storage = np.full(size + 2, 0x7e01, dtype=np.uint16)
  out = storage[1:-1].view(np.float16)
  assert converter(source, out) is out
  assert storage[0] == storage[-1] == 0x7e01
  assert out.tobytes() == source.astype(np.float16).tobytes()


def test_replaced_transport_view_cannot_overwrite_source(vendor):
  module, spec = vendor
  link = module.Replay(spec)
  rx = link.client.t.rx
  # The bytearray can stay pinned while the transport replaces only the
  # destination view. A header write would corrupt the read-only camera.
  rx.view = memoryview(bytearray(len(rx.buf)))
  image = np.frombuffer(rx.view, np.uint8, count=spec.warped_nbytes).reshape(spec.warped_shape)
  image.flags.writeable = False
  with pytest.raises(module.LinkError, match='input layout'):
    link.exchange(image, np.zeros(spec.packed_nelem, np.float32), True, lambda _: pytest.fail('engine called'))
  assert not image.any() and not link.client.seq and link.client.dead


@pytest.mark.parametrize('camera', ['img', 'big_img'])
@pytest.mark.parametrize('fault', ['storage', 'windows', 'current', 'feeds'])
def test_reset_must_not_hide_replaced_camera_window(vendor, camera, fault):
  module, spec = vendor
  link = module.Replay(spec)
  ring = next(q for q in link._cameras if q.name == camera)
  # The initial windows are all zero. Reset would quietly reselect the
  # expected destination or retain a detached mirror with identical values.
  if fault == 'storage':
    ring.storage = ring.storage.copy()
  elif fault == 'windows':
    ring.views = tuple(v.view() for v in ring.views)
  elif fault == 'current':
    link.inputs[camera] = link.inputs[camera].view()
  else:
    ring.feeds = link.inputs.copy()
  with pytest.raises(module.LinkError, match='queue history'):
    link.exchange(np.zeros(spec.warped_shape, np.uint8), np.zeros(spec.packed_nelem, np.float32), True,
                  lambda _: dict(outputs=np.zeros((1, 2576), np.float16)))
  assert link.client.dead and not link.client.seq and not link.completed


def test_reset_clears_both_camera_histories_and_wrap_mirrors(vendor):
  module, spec = vendor
  link = module.Replay(spec)
  for ring in link._cameras:
    ring.storage.view(np.uint16).fill(0x8000)
    ring.storage[5].view(np.uint16).fill(0x7e01)
    type(ring).reset(ring)
    assert not ring.storage.view(np.uint16).any()
    assert ring.head == 0 and link.inputs[ring.name] is ring.views[0]
