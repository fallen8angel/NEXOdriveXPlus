"""No vehicle, management service, SSH, camera or USB device is opened."""
from contextlib import contextmanager
import hashlib
import io
import resource
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.tools.nexo_usb import parked_cpu as c


def hud():
  return dict(samples=1802, updates=901, faults=0, reason='', span_s=450.1, measured_s=450.03,
              observed_s=450.1, first_age_s=0., last_age_s=0., end_covered=True,
              writes=9002, max_deficit_frames=0., worst_interval_mean_ms=50.)


def test_no_bench_proof_or_ten_fps_promotion(monkeypatch):
  report = dict(request_bulk=True, cpu_bit_exact=True, isolated_recovery_verified=True, local_model_overlap_observed=True,
                verified_recovery_cases=7, compared_values=61824,
                cpu_hud=c.hud_writes(dict(hud(), writes=4501, worst_interval_mean_ms=100.)))
  monkeypatch.setattr(c.v, 'bulk_gadget', lambda: None)
  monkeypatch.setattr(c.v, 'agnos_owner_proof', lambda *a: pytest.fail('no active function'))
  assert c.parked_mapping(report) is None
  c.live_sample(report, None, None, None, None, None, None)
  assert report['live']['frames'] == 0 and report['live']['status'] == 'blocked'
  assert report['live']['blockers'] == ['bulk_no_dedicated_function', 'vehicle_hud_below_target_or_incomplete',
                                        'no_joint_bulk_hud_window']
  report['bulk'].update(status='replayed', cpu_replay_20hz=True, bit_exact=True, simultaneous_sample=True)
  assert c.live_blockers(report) == ['vehicle_hud_below_target_or_incomplete']
  report['cpu_hud'] = c.hud_writes(hud())
  assert not c.live_blockers(report)
  for field in ('isolated_recovery_verified', 'local_model_overlap_observed', 'cpu_bit_exact', 'verified_recovery_cases', 'compared_values'):
    assert c.live_blockers(dict(report, **{field: False})) == ['reference_or_recovery']


@pytest.mark.parametrize('change', ['late', 'lost', 'alignment', 'model', 'threads', 'short', 'span', 'panel', 'end', 'digest', 'ten'])
def test_strict_live_receipt(change):
  row = dict(frames=9001, aligned=9001, camera_span_ns=450_000_000_000, max_eof_to_reply_ns=50_000_000)
  receipt = dict(model=c.MODEL, transcript='a'*64, threads=2, frames=9001, panel=hud())
  corrections = dict(late=(row, 'max_eof_to_reply_ns', 50_000_001), lost=(row, 'frames', 9000),
                     alignment=(row, 'aligned', 9000), model=(receipt, 'model', 'changed'), threads=(receipt, 'threads', 4),
                     short=(receipt, 'frames', 9000), span=(row, 'camera_span_ns', 450_050_000_000),
                     panel=(receipt['panel'], 'measured_s', 449.), end=(receipt['panel'], 'end_covered', False),
                     digest=(receipt, 'transcript', 'b'*64), ten=(receipt['panel'], 'writes', 4501))
  obj, key, value = corrections[change]
  obj[key] = value
  with pytest.raises(ValueError):
    c.live_verdict(row, receipt, 'a'*64, 2)


@pytest.mark.parametrize('change', [dict(first_age_s=.9, last_age_s=.9), dict(worst_interval_mean_ms=49.),
                                    dict(samples=9005, updates=9004)])
def test_live_rejects_inconsistent_vehicle_writes(change):
  # A 20fps average and end_covered flag alone cannot prove the last USB slot.
  row = dict(frames=9001, aligned=9001, camera_span_ns=450_000_000_000, max_eof_to_reply_ns=50_000_000)
  receipt = dict(model=c.MODEL, transcript='a'*64, threads=2, frames=9001, panel=hud() | change)
  with pytest.raises(ValueError, match='Incomplete vehicle HUD coverage'):
    c.live_verdict(row, receipt, 'a'*64, 2)
  assert not row['hud']['writes_20fps']


@pytest.mark.parametrize('fault', [None, 'late_first', 'late_last', 'nan', 'missing', 'early', 'repeat', 'expired', 'stop', 'dispatch'])
def test_comma_live_sequence(monkeypatch, fault):
  # Advance a virtual clock through all 9,001 slots without sleeping.
  monkeypatch.setattr(c, 'PIXELS', 8)
  model = NS(frameId=0, frameIdExtra=0, timestampEof=0)
  sm = {'modelV2': model}
  transcript = hashlib.sha256()
  row, grants = {}, []
  now = [1_000_000_000]
  def transport_clock():
    if fault == 'dispatch' and len(grants) == 3:
      now[0] += 81_000_000
    return now[0]
  monkeypatch.setattr(c, 'time', NS(monotonic_ns=lambda: now[0], perf_counter_ns=transport_clock, monotonic=lambda: now[0]/1e9))
  monkeypatch.setattr(c, 'os', NS(urandom=lambda n: b'k'*n, write=lambda _, token: grants.append(bytes(token)) or 4))
  def read(fd, n, guard, until):
    guard()
    seq = len(grants)
    if n == 32:
      return b'h'*32
    if not seq and n == 1 and not row:
      row.update(frames=0)
      return b'K'
    if n == 1:
      return b'R' if seq >= (3 if fault == 'early' else 9004) else b'P'
    return (0 if fault == 'repeat' else seq).to_bytes(4, 'little')+bytes([int(seq > 0 and seq != 3)])
  monkeypatch.setattr(c, 'read_exact', read)
  def pair(*args, **kwargs):
    i = len(grants)-2-(len(grants) > 3)
    now[0] = stamp = 1_000_000_000+i*50_000_000
    model.frameId = model.frameIdExtra = i
    model.timestampEof = stamp + int(fault == 'missing' and i == 19)
    return [(None, i, stamp-10, stamp)]*2
  def exchange(i, raw, deadline):
    assert not i or fault != 'dispatch', 'A late camera pair reached the USB writer'
    assert i == (len(grants)-2-(len(grants) > 3))
    if fault == 'stop' and i == 7:
      raise ValueError('USB stopped')
    reply = hashlib.sha256(raw).digest() if not i else np.full(c.OUTPUTS, np.nan if fault == 'nan' else i, '<f2').tobytes()
    transcript.update(raw)
    transcript.update(reply)
    now[0] += 50_000_001 if (fault == 'late_first' and i == 1 or fault == 'late_last' and i == 9001) else 34_000_000
    return reply
  exchange.stage = 'verify'
  @contextmanager
  def channel(ids, key):
    assert ids == c.FE_IDS and key == b'h'*32
    yield exchange
  monkeypatch.setattr(c.v, 'bulk_io', channel)
  monkeypatch.setattr(c.p, 'pair', pair)
  monkeypatch.setattr(c.p, 'copy_pair', lambda *a: a[4].fill(a[-1] % 256))
  def finish(*args):
    return dict(model=c.MODEL, transcript=transcript.hexdigest(), threads=2, frames=9001, panel=hud())
  monkeypatch.setattr(c, 'finish_peer', finish)
  pipe = NS(fileno=lambda: 1)
  args = (NS(stdout=pipe, stdin=pipe), lambda wait=0: None, sm, NS(confirm_mapping=lambda: None),
          None, None, None, np.zeros((2, 4), np.uint8), row, 2, 450 if fault == 'expired' else 540)
  if fault:
    with pytest.raises(ValueError):
      c.live_frames(*args)
    assert not row.get('joint_verified')
    if fault == 'dispatch':
      assert row['frames'] == 0 and row['last_before_send_ns'] == 81_000_000
    if fault in ('late_first', 'late_last', 'stop'):
      assert row['frames'] == {'late_first': 0, 'late_last': 9000, 'stop': 6}[fault]
  else:
    c.live_frames(*args)
    assert row['aligned'] == row['frames'] == 9001 and len(grants) == 9004
    assert row['hud']['writes_20fps'] and row['max_eof_to_reply_ns'] == 34_000_000


def test_live_host_runs_shipped_worker(monkeypatch):
  ns = {}
  exec(c.worker_program(True), ns)
  assert ns['LIVE_FRAMES'] == c.LIVE_FRAMES == 9001
  assert [ns['binding_threads'](n) for n in (1, 2, 5, 6, 8)] == [1, 2, 2, 2, 2]
  with pytest.raises(ValueError, match='Live receipt mismatch'):
    c.live_verdict(dict(frames=9001, aligned=9001), dict(model=c.MODEL, frames=9001, threads=4, transcript='a'*64), 'a'*64, 4)
  calls = []
  class Run:
    def reset(self):
      calls.append('reset')
    def __call__(self, image, controls):
      i = len(calls)
      assert np.all(controls[12:] == i-1)
      calls.append(i)
      return np.full(c.OUTPUTS, i, np.float16)
  def receive(link, key, kind, i, size, timeout):
    assert timeout == .15 and size == (8 if i else 32)
    return bytes(size)
  def send(link, key, kind, i, raw, timeout):
    assert timeout == .05 and len(raw) == (2*c.OUTPUTS if i else 32)
  ns.update(LIVE_FRAMES=8, PIXELS=8, usb_receive=receive, usb_send=send,
            os=NS(write=lambda _, data: len(data), read=lambda fd, n: b'L'), HudWindow=lambda: NS(observe=lambda: None, faults=0),
            panel_window=lambda *a, **k: hud())
  spec = NS(warped_shape=(2, 4), output_slices={'hidden_state': slice(1064, 1576)})
  replay = ns['ParkedReplay']('a'*64)
  replay.bulk_key = b'k'*32
  row = ns['live_rows'](replay, spec, Run(), NS(interface=3), 1, 2)
  assert row['frames'] == 8 and calls == ['reset', *range(1, 9)]
  ns['os'].read = lambda fd, n: b''
  with pytest.raises(ValueError, match='Missing live park grant'):
    ns['live_rows'](replay, spec, Run(), NS(interface=3), 1, 2)


@pytest.mark.parametrize('fault', [None, 'truncated', 'malformed', 'lost_park'])
def test_live_keepalive_does_not_grant_camera_pair(monkeypatch, fault):
  monkeypatch.setattr(c, 'LIVE_FRAMES', 2)
  renewals = []
  chunks = iter([b'B', b'BB' if fault == 'malformed' else b'B', b'' if fault == 'truncated' else b'B', b'{}', b''])
  ready = iter([1, 0, 1, 1, 1, 1])
  monkeypatch.setattr(c, 'select', NS(select=lambda *a: (next(ready), [], [])))
  grants = []
  monkeypatch.setattr(c, 'os', NS(read=lambda *a: next(chunks), write=lambda fd, data: grants.append(data) or 1))
  def renew(seq, grant):
    renewals.append(grant)
    if fault == 'lost_park' and seq == 2:
      raise ValueError('Park grant lost')
  monkeypatch.setattr(c, 'renew', renew)
  if fault:
    with pytest.raises(ValueError):
      c.live_progress(1, lambda: None, 2)
    if fault == 'lost_park':
      assert grants == [b'L']
  else:
    assert c.live_progress(1, lambda: None, 2) == b'{}'
    assert renewals == [1, 0, 1, 1, 0]
    assert grants == [b'L']*3


def test_upload_telemetry_splits_overslept_poll_guard_and_short_writes(monkeypatch):
  clock = [0]
  def poll(_, fds, errors, timeout):
    assert timeout <= .006
    if not clock[0]:
      clock[0] += 57_567_000
      return [], [], []
    clock[0] += 500
    return [], fds, []
  def guard():
    clock[0] += 5_982_000
  def send(fd, data):
    clock[0] += 7000
    return min(3, len(data))
  monkeypatch.setattr(c.p, 'time', NS(monotonic=lambda: clock[0]/1e9, monotonic_ns=lambda: clock[0]))
  monkeypatch.setattr(c.p, 'select', NS(select=poll))
  monkeypatch.setattr(c.p, 'os', NS(set_blocking=lambda *args: None, write=send))
  stats = {}
  c.p.upload(1, b'abcdefgh', guard, stats=stats)
  assert stats == dict(polls=4, not_writable=1, writes=3, bytes=8, max_poll_ns=57_567_000, max_guard_ns=5_982_000,
                       max_write_ns=7000, slow_poll_budget_ns=6_000_000, slow_poll_excess_ns=51_567_000, slow_poll_writable=False)


@pytest.mark.parametrize('module,access,marker', [(False, False, b'N'), (True, False, b'D'), (True, True, b'K')])
def test_host_can_distinguish_device_permissions_from_dependency(monkeypatch, module, access, marker):
  import importlib.util
  ns = {}
  exec(c.worker_program(True), ns)
  checks, writes = [], []
  def allowed(path, mode):
    checks.append((path, mode))
    return access
  ns.update(bulk_target=lambda *a: (1, 101, 1, 3, 129, 2), os=NS(R_OK=4, W_OK=2, access=allowed, urandom=bytes,
            write=lambda fd, data: writes.append(data) or len(data)))
  monkeypatch.setattr(importlib.util, 'find_spec', lambda name: object() if module else None)
  key = ns['bulk_session']('mock')
  assert checks == ([('/dev/bus/usb/001/101', 6)] if module else [])
  assert key == (bytes(32) if access else None)
  assert writes == [marker+(key or b'')]


def test_failed_mapping_keeps_bulk_closed(monkeypatch):
  report = dict(request_bulk=True)
  monkeypatch.setattr(c.v, 'bulk_gadget', lambda: c.FE_IDS)
  def revoked(_):
    raise FileNotFoundError
  monkeypatch.setattr(c.v, 'agnos_owner_proof', revoked)
  assert c.parked_mapping(report) is None
  assert report['bulk']['failed_at'] == 'agnos_owner_proof' and not report['bulk']['host_access_checked']


@pytest.mark.parametrize('fault', ['outputs', 'feedback', 'threads', 'session'])
def test_comparison_veto_preserves_evidence_without_authorizing_bulk(fault):
  out = np.zeros((2, 24, c.OUTPUTS), '<f2')
  if fault == 'outputs':
    # Synthetic positions with the same aggregate counts as the parked failure.
    for row in out[1, 7:13]:
      row[:1000] = .001
      row[1064:1300] = .001
    out[1, 7, 1300:1305] = .001
    out[1, 7, 1600:1626] = .001
    out[1, 7, :1000] = .5625
    out[1, 8, :676] = .5625
  data = out.tobytes()
  binding = dict(cpus=6, threads=4 if fault == 'threads' else 2, checked_inputs=24, same_session=fault != 'session',
                 first_changed_input_index=dict(features_buffer=8) if fault in ('feedback', 'outputs') else {})
  info = dict(input_sha256='ab'*32, model=c.MODEL, recovery=None, provider=['CPUExecutionProvider'],
              output_sha256=hashlib.sha256(data).hexdigest(), cpu_binding=binding,
              bound_ns=[50_000_000]*23+[50_000_001], panel_window=hud())
  report = dict(cpu_frames=24, parallel_model_frame=1214)
  message = dict(outputs='CPU output drift', feedback='CPU input drift').get(fault, 'Unverified CPU comparison policy')
  with pytest.raises(ValueError, match=message):
    c.verify(report, data, info, 'ab'*32)
  assert not report.get('cpu_bit_exact') and not report.get('verified_recovery_cases') and not report.get('local_model_overlap_observed')
  if fault in ('outputs', 'feedback'):
    assert report['cpu_binding'] == binding and report['bound_cpu_ms']['over_50ms'] == 1
    assert report['cpu_hud']['writes_20fps']
  if fault == 'outputs':
    assert report['different_output_indices'] == list(range(7, 13))
    assert report['cpu_comparison'] == dict(different_frames=6, first_difference=7, different_values=7447, hidden_differences=1421,
                                            over_limit=1676, max_abs=.5625, tiny_to_zero=0, sign_only=0)


@pytest.mark.parametrize('fault', [None, 'order', 'corrupt', 'oversize', 'truncated', 'digest', 'padding', 'raw'])
def test_checked_block_upload_with_shipped_receiver(monkeypatch, fault):
  pytest.importorskip('zstandard')
  worker = {}
  exec(c.worker_program(), worker)
  batch = np.zeros((c.COUNT, c.PIXELS), np.uint8)
  batch[1] = np.random.default_rng(1).integers(0, 256, c.PIXELS, np.uint8)
  stats = dict(packed_pairs=0)
  packet = c.camera_blocks(batch, c.upload_codec(), lambda: None, stats)
  assert stats['packed_pairs'] == 23 and len(packet) < c.BATCH
  first = 4+int.from_bytes(packet[:4], 'little')
  assert int.from_bytes(packet[first:first+4], 'little') == c.PIXELS
  if fault == 'order':
    packet = packet[first+4+c.PIXELS:]
  elif fault == 'corrupt':
    packet[first-1] ^= 1
  elif fault == 'oversize':
    packet[:4] = (c.PIXELS+1).to_bytes(4, 'little')
  elif fault == 'truncated':
    del packet[-1]
  elif fault == 'raw':
    packet[first+4] ^= 1
  reader = io.BytesIO(packet)
  hello = []
  worker.update(os=NS(write=lambda _, msg: hello.append(msg), read=lambda _, n: reader.read(min(n, 8192))),
                select=NS(select=lambda *args: ([0], [], [])))
  monkeypatch.setattr(resource, 'setrlimit', lambda *args: None)
  codec = worker['upload_codec']()
  if fault == 'padding':
    decode = codec.decode
    codec = NS(decode=lambda *a: bytes(decode(*a)[:-1])+b'x')
  digest = hashlib.sha256(batch).hexdigest()
  replay = worker['ParkedReplay']('0'*64 if fault == 'digest' else digest)
  if fault:
    with pytest.raises(ValueError):
      replay.receive(codec)
  else:
    replay.receive(codec)
    assert replay.data == batch.tobytes() and not reader.read(1)
  assert hello == [b'block\n']


def test_dense_upload_stops_early_and_park_loss_stops_pack():
  calls = []
  codec = NS(encode=lambda header, payload: calls.append(header))
  batch = bytes(c.BATCH)
  assert c.camera_blocks(batch, codec, lambda: None, dict(packed_pairs=0)) is None
  assert len(calls) == 2
  def check():
    if len(calls) > 2:
      raise ValueError('park lost')
  with pytest.raises(ValueError, match='park lost'):
    c.camera_blocks(batch, codec, check, dict(packed_pairs=0))
  assert len(calls) == 3


@pytest.mark.parametrize('fault', [None, 'listener', 'interface', 'owner'])
def test_bulk_monitor_requires_original_listener_and_owner(monkeypatch, fault):
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[45])
  after = dict(before)
  if fault == 'listener':
    after.update(port7000_listeners=[46])
  if fault == 'interface':
    after.update(usb0_ifindex=12)
  snapshots = iter([before, before, after])
  owner = dict(pid=5)
  proofs = iter([owner, dict(pid=6) if fault == 'owner' else owner])
  monkeypatch.setattr(c.v, 'home_ncm_snapshot', lambda: next(snapshots))
  monkeypatch.setattr(c.v, 'agnos_owner_proof', lambda _: next(proofs))
  evidence = {}
  def monitor():
    with c.protected_bulk(NS(owner=owner), lambda wait=0: None, evidence) as guard:
      guard(10)
  if fault:
    with pytest.raises(ValueError, match='NCM or 7000|AGNOS holder'):
      monitor()
    assert not evidence['passed']
  else:
    monitor()
    assert evidence['passed'] and evidence['samples'] == 2


def test_abort_keeps_original_error_and_boundary_sample(monkeypatch):
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[45])
  report = {}
  def abort(report, *_):
    report['ncm_start'] = before
    raise ValueError('CPU output drift')
  monkeypatch.setattr(c, 'run_session', abort)
  monkeypatch.setattr(c.v, 'home_ncm_snapshot', lambda: dict(before, port7000_listeners=[]))
  with pytest.raises(ValueError, match='CPU output drift'):
    c.run(report, None, None)
  assert 'ncm_start' not in report and report['ncm_on_abort']['same_usb0'] and not report['ncm_on_abort']['same_listener']


def test_missing_ffs_observation_is_passive(tmp_path):
  config = tmp_path/'configs/c.1'
  config.mkdir(parents=True)
  (tmp_path/'UDC').write_text('controller')
  (config/'ncm.0').symlink_to('../../functions/ncm.0')
  row = c.prebind_snapshot(tmp_path, tmp_path/'missing')
  assert row == dict(bound=True, ncm_link=True, adb_link=False, ai_function=False, ai_link=False, ep0_present=False, needs_prebind=True)
  assert (tmp_path/'UDC').read_text() == 'controller' and list(config.iterdir()) == [config/'ncm.0']


def test_retired_four_thread_flag_cannot_start(monkeypatch):
  monkeypatch.setattr(c.sys, 'argv', ['parked_cpu.py', '--parked-fe-no-research',
                                     '--allow-parked-camera-cpu-to-jetson', '--compare-four-threads'])
  with pytest.raises(SystemExit) as exc:
    c.main()
  assert exc.value.code == 2


@pytest.mark.parametrize('allowed', [True, False])
def test_independent_park_proof_does_not_block_camera_reader(monkeypatch, allowed):
  import threading
  sm, trace, polls = object(), {}, []
  release = threading.Event()
  main = threading.get_ident()
  def proof():
    assert threading.get_ident() != main and release.wait(2)
    return allowed, 'independent rejection'
  def poll(params, reader):
    assert reader is sm and threading.get_ident() == main
    polls.append(reader)
    if len(polls) == 2:
      release.set()
  monkeypatch.setattr(c.p.park, 'live_park_proof', proof)
  monkeypatch.setattr(c.p, 'parked', poll)
  if allowed:
    c.p.concurrent_proof(None, sm, trace)
    assert len(polls) >= 3
  else:
    with pytest.raises(ValueError, match='independent rejection'):
      c.p.concurrent_proof(None, sm, trace)
  assert trace['park_proof']['polls'] >= 2


def test_no_gain_after_negotiation_uses_raw_frames_and_two_attempts():
  calls = []
  codec = NS(encode=lambda header, payload: calls.append(header))
  batch = np.arange(c.BATCH, dtype=np.uint8).tobytes()
  packet = c.camera_blocks(batch, codec, lambda: None, dict(packed_pairs=0), framed=True)
  expected = b''.join(c.PIXELS.to_bytes(4, 'little')+batch[i:i+c.PIXELS] for i in range(0, c.BATCH, c.PIXELS))
  assert packet == expected and len(calls) == 2


def test_host_usb_observation_separates_interface_and_permissions(tmp_path):
  device = tmp_path/'1-3'
  net = device/'1-3:1.0'
  net.mkdir(parents=True)
  (tmp_path/'cdc_ncm').mkdir()
  (net/'driver').symlink_to(tmp_path/'cdc_ncm')
  for name, value in dict(idVendor='04d8', idProduct='1234', busnum='1', devnum='7', speed='5000').items():
    (device/name).write_text(value)
  worker = {}
  exec(c.worker_program(), worker)
  def sample():
    return worker['host_usb_status'](net, c.FE_IDS, tmp_path)
  assert sample()['ai_interfaces'] == 0 and sample()['usbfs_rw'] is False
  ai = device/'1-3:1.3'
  ai.mkdir()
  (ai/'interface').write_text('NEXO FE AI bench\n')
  assert sample()['ai_interfaces'] == 1 and not sample()['usbfs_rw']
  (tmp_path/'001').mkdir()
  (tmp_path/'001'/'007').touch()
  assert sample()['usbfs_rw'] and sample()['superspeed']
  (device/'idVendor').write_text('1234')
  assert sample()['status'] == 'unverified'


@pytest.mark.parametrize('loss', ['listener', 'carrier', 'interface', None])
def test_ncm_ssh_only_boundary_veto(monkeypatch, loss):
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[123])
  after = dict(before)
  evidence = {}
  monkeypatch.setattr(c.v, 'home_ncm_snapshot', lambda: after)
  def run():
    with c.local_reads() as pool, c.protected_ncm(before, lambda delay=0: None, evidence, pool) as check:
      check()
      if loss:
        after.update(dict(listener=dict(port7000_listeners=[456]), carrier=dict(carrier=False), interface=dict(usb0_ifindex=12))[loss])
  if loss:
    with pytest.raises(ValueError, match='listener changed'):
      run()
    assert not evidence['passed']
  else:
    run()
    assert evidence['passed'] and evidence['samples'] >= 2


@pytest.mark.parametrize('fault', ['hash', 'input', 'time', 'stage', 'missing', 'drift', 'queue', None])
def test_split_never_substitutes_reference_or_weakens_live_gate(fault):
  expected = np.zeros((c.COUNT, c.OUTPUTS), np.float16)
  report = dict(cpu_comparison={'different_values': 0})
  row = dict(ns=[51_000_000]*c.COUNT, main_queue_ns=[None]*c.COUNT, stage_max_ms=[9., 10., 15., 17.], status='measured',
             sha256=hashlib.sha256(expected).hexdigest(), first_changed_input_index={}, comparison=report['cpu_comparison'].copy())
  if fault == 'hash':
    row['sha256'] = '0'*64
  elif fault == 'input':
    row['first_changed_input_index']['action_t'] = 3
  elif fault == 'time':
    row['ns'][15] = True
  elif fault == 'queue':
    row['main_queue_ns'][3] = False
  elif fault == 'stage':
    row['stage_max_ms'][2] = float('nan')
  elif fault == 'missing':
    row = None
  elif fault == 'drift':
    row['comparison']['different_values'] = 1
  if fault:
    with pytest.raises(ValueError):
      c.verify_split(report, row, expected)
    assert not report.get('arm_split', {}).get('bit_exact')
  else:
    c.verify_split(report, row, expected)
    assert report['arm_split']['bit_exact'] and report['arm_split']['over_50ms'] == 24
    assert report['arm_split']['main_queue'] == dict(samples=0, slowest_pair=1, at_slowest_ms=None, max_ms=None)
    assert not report.get('cpu_bit_exact')
  c.verify_split(report, dict(status='unrecognized_export'), expected)
  assert not report['arm_split']['bit_exact']


@pytest.mark.parametrize('failure', [PermissionError, ValueError, FileNotFoundError])
def test_only_missing_proof_can_be_rechecked_before_ssh(monkeypatch, failure):
  report, probes = dict(request_bulk=True), []
  def owner(index):
    probes.append(index)
    if len(probes) == 1:
      raise failure
    return {'mapped': True}
  def capture(params, sm, ctx, trace, **kw):
    trace['matched_camera_frames'] = 24
    record = dict(wide=True, hud_connected_before=True, hud_connected_after=True, frames=24)
    return record, bytearray(c.BATCH), None, None
  def stop(*args):
    raise ValueError('stop before SSH')
  samples = iter([dict(usb0_ifindex=11, carrier=True, port7000_listeners=[1]),
                  dict(usb0_ifindex=11, carrier=True, port7000_listeners=[2])])
  monkeypatch.setattr(c.v, 'bulk_gadget', lambda: c.FE_IDS)
  monkeypatch.setattr(c.v, 'agnos_owner_proof', owner)
  monkeypatch.setattr(c.p, 'ncm_baseline', lambda: next(samples))
  monkeypatch.setattr(c.p, 'sha256_file', lambda f: (c.MODEL,))
  monkeypatch.setattr(c.p, 'capture', capture)
  monkeypatch.setattr(c.p, 'shutdown_link', lambda *args: None)
  monkeypatch.setattr(c.p, 'parked', lambda *args: None)
  monkeypatch.setattr(c.p, 'memory_floor', lambda *args: None)
  monkeypatch.setattr(c, 'display_peer', lambda link: {})
  monkeypatch.setattr(c, 'management_selector', lambda: 'dummy')
  monkeypatch.setattr(c.probe, 'ssh_command', lambda path: [])
  monkeypatch.setattr(c, 'preflight_cpu', stop)
  missing = failure is FileNotFoundError
  with c.local_reads() as pool, pytest.raises(ValueError, match='changed during mapping' if missing else 'stop before SSH'):
    c.run_session(report, None, NS(admit=lambda params: None), pool)
  assert probes == ([3, 3] if missing else [3]) and not report['ssh_started']


@pytest.mark.parametrize('mode', ['mixed', 'dense', 'interrupted'])
def test_independent_camera_buffers_are_canonical_and_scrubbed(monkeypatch, mode):
  pytest.importorskip('zstandard')
  codec = c.upload_codec()
  assert codec is not None
  pixels = np.zeros((c.COUNT, c.PIXELS), np.uint8)
  # All row starts must be absolute. Mix incompressible and compressed frames.
  pixels[:, ::256] = np.arange(c.PIXELS//256, dtype=np.uint8)
  pixels[:, 1::256] = 255
  rng = np.random.default_rng(1926)
  for index in ((0, 1) if mode == 'dense' else (1, 12)):
    pixels[index] = rng.integers(0, 256, c.PIXELS, np.uint8)
  fast, legacy = (dict(packed_pairs=0) for _ in range(2))
  original = c.reusable_block
  scratch = []

  def trace(*args):
    encode, buffer = original(*args)
    if buffer is not None:
      scratch.append(buffer)
    return encode, buffer

  def check():
    if mode == 'interrupted' and fast['packed_pairs'] == 1:
      assert scratch[0].any()
      raise TimeoutError

  monkeypatch.setattr(c, 'reusable_block', trace)
  if mode == 'interrupted':
    with pytest.raises(TimeoutError):
      c.camera_blocks(pixels, codec, check, fast, framed=True)
  else:
    expected = c.camera_blocks(pixels, NS(encode=codec.encode), check, legacy, framed=True)
    result = c.camera_blocks(pixels, codec, check, fast, framed=True)
    assert result and result == expected
    assert legacy['packed_pairs'] == fast['packed_pairs'] == (0 if mode == 'dense' else 22)
    assert not legacy['buffer_reuse'] and 1 <= fast['slowest_encode']['pair'] <= c.COUNT
  assert fast['buffer_reuse'] and len(scratch) == 1 and not scratch[0].any()


@pytest.mark.parametrize('stall', ['poll', 'read', 'grant'])
def test_first_live_marker_cannot_replace_expired_startup_budget(stall):
  # Execute the actual serialized Jetson supervisor with a virtual pipe.
  worker = {}
  exec(c.worker_program(True, restricted=True), worker)
  clock, permits, renewals = [12.], [], []

  def pause(stage, value):
    if stall == stage:
      clock[0] = 72.
    return value

  def renew(seq, grant):
    renewals.append(grant)
    if stall == 'grant':
      clock[0] += 455.

  worker.update(os=NS(read=lambda *_: pause('read', b'B'), write=lambda _, data: permits.append(data) or len(data)),
                select=NS(select=lambda *_: pause('poll', ([1], [], []))), time=NS(monotonic=lambda: clock[0]), renew=renew)
  with pytest.raises(ValueError, match='Live worker deadline'):
    worker['live_progress'](1, lambda: None, 2)
  assert permits == [] and renewals == ([1] if stall == 'grant' else [])


@pytest.mark.parametrize('expire', ['before', 'during', 'last'])
def test_slow_packing_uses_original_ssh_budget_and_wipes_scratch(monkeypatch, expire):
  clock, calls = [0.], []
  scratch = np.ones(5, np.uint8)

  def encode(*_):
    calls.append(1)
    if expire == 'during' or len(calls) == c.COUNT:
      clock[0] = 25.
    return (b'compressed',)

  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0]*1e9), thread_time_ns=lambda: 0))
  monkeypatch.setattr(c, 'reusable_block', lambda *_: (encode, scratch))
  if expire == 'before':
    clock[0] = 25.
  stats = dict(packed_pairs=0)
  with pytest.raises(ValueError, match='startup expired'):
    c.camera_blocks(bytearray(c.BATCH), None, lambda: None, stats, deadline=25.)
  assert not scratch.any() and len(calls) == dict(before=0, during=1, last=c.COUNT)[expire]
  if calls:
    assert stats['slowest_encode']['wall_ms'] == 25_000


@pytest.mark.parametrize('fault', [None, 'lost', 'peak', 'overlap', 'mean', 'bool', 'caller'])
def test_split_stage_receipt_covers_each_measured_frame(fault):
  expected = np.zeros((c.COUNT, c.OUTPUTS), '<f2')
  report = dict(boot_first=True, bind_policy=True, bind_late=True, cpu_comparison={'different_values': 0})
  row = dict(status='measured', ns=[51_000_000]*24, stage_ns=[[n*1_000_000]*24 for n in (10, 10, 20, 10)],
             stage_mean_ms=[10, 10, 20, 10], worst_stages_ms=[10, 10, 20, 10], stage_max_ms=[10, 10, 20, 10],
             process_ns=[90_000_000]*24, caller_ns=[30_000_000]*24, main_queue_ns=[3_000_000]*24,
             setup_ns=10, prime_ns=50, policy_weights=43, late_weights=8,
             first_changed_input_index={}, comparison=report['cpu_comparison'], sha256=hashlib.sha256(expected).hexdigest())
  if fault == 'lost':
    row['stage_ns'][0].pop()
  if fault == 'peak':
    row['worst_stages_ms'][1] -= 1
  if fault == 'overlap':
    row['ns'][5] = 49_999_999
  if fault == 'mean':
    row['stage_mean_ms'][2] -= .000001
  if fault == 'bool':
    row['stage_ns'][1][0] = True
  if fault == 'caller':
    del row['caller_ns']
  if fault:
    with pytest.raises(ValueError):
      c.verify_split(report, row, expected)
    assert not report['arm_split']['bit_exact']
    return
  c.verify_split(report, row, expected)
  split = report['arm_split']
  assert split['bit_exact'] and split['over_budget_pairs'] == list(range(1, 25))
  assert split['outside_stages_at_slowest_ms'] == 1 and split['main_cpu_at_slowest_ms'] == 30
  assert split['main_queue']['at_slowest_ms'] == 3 and split['p95_ms'] == 51
  report.update(live_requested=True, screen_split=True, bulk=dict(status='replayed'))
  assert {'cpu_timing_missing', 'split_over_50ms'} <= set(c.live_blockers(report))
  split['bit_exact'] = False
  assert 'split_unverified' in c.live_blockers(report)


@pytest.mark.parametrize('field', ['frames', 'aligned', 'camera_span_ns', 'max_eof_to_reply_ns'])
def test_no_float_or_boolean_cadence_evidence(field):
  row = dict(frames=9001, aligned=9001, camera_span_ns=450_000_000_000, max_eof_to_reply_ns=50_000_000)
  row[field] = True if field == 'max_eof_to_reply_ns' else float(row[field])
  receipt = dict(model=c.MODEL, transcript='a'*64, threads=2, frames=9001, panel=hud())
  with pytest.raises(ValueError, match='Live receipt mismatch'):
    c.live_verdict(row, receipt, 'a'*64, 2)
