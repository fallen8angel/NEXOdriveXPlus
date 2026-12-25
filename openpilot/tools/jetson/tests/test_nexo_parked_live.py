"""No vehicle, management service, SSH, camera or USB device is opened."""
from contextlib import contextmanager
import hashlib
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
  receipt = dict(model=c.MODEL, transcript='a'*64, threads=4, frames=9001, panel=hud())
  corrections = dict(late=(row, 'max_eof_to_reply_ns', 50_000_001), lost=(row, 'frames', 9000),
                     alignment=(row, 'aligned', 9000), model=(receipt, 'model', 'changed'), threads=(receipt, 'threads', 2),
                     short=(receipt, 'frames', 9000), span=(row, 'camera_span_ns', 450_050_000_000),
                     panel=(receipt['panel'], 'measured_s', 449.), end=(receipt['panel'], 'end_covered', False),
                     digest=(receipt, 'transcript', 'b'*64), ten=(receipt['panel'], 'writes', 4501))
  obj, key, value = corrections[change]
  obj[key] = value
  with pytest.raises(ValueError):
    c.live_verdict(row, receipt, 'a'*64, 4)


@pytest.mark.parametrize('fault', [None, 'late_first', 'late_last', 'nan', 'missing', 'early', 'repeat', 'expired', 'stop'])
def test_comma_live_sequence(monkeypatch, fault):
  # Advance a virtual clock through all 9,001 slots without sleeping.
  monkeypatch.setattr(c, 'PIXELS', 8)
  model = NS(frameId=0, frameIdExtra=0, timestampEof=0)
  sm = {'modelV2': model}
  transcript = hashlib.sha256()
  row, grants = {}, []
  now = [1_000_000_000]
  monkeypatch.setattr(c, 'time', NS(monotonic_ns=lambda: now[0], perf_counter_ns=lambda: now[0], monotonic=lambda: now[0]/1e9))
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
    return dict(model=c.MODEL, transcript=transcript.hexdigest(), threads=4, frames=9001, panel=hud())
  monkeypatch.setattr(c, 'finish_peer', finish)
  pipe = NS(fileno=lambda: 1)
  args = (NS(stdout=pipe, stdin=pipe), lambda wait=0: None, sm, NS(confirm_mapping=lambda: None),
          None, None, None, np.zeros((2, 4), np.uint8), row, 4, 450 if fault == 'expired' else 540)
  if fault:
    with pytest.raises(ValueError):
      c.live_frames(*args)
    assert not row.get('joint_verified')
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
  assert [ns['binding_threads'](n, True) for n in (1, 2, 5, 6, 8)] == [1, 2, 2, 4, 4]
  assert ns['binding_threads'](8, False) == 2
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
    assert timeout <= .012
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
  assert stats == dict(polls=4, not_writable=1, writes=3, bytes=8, max_poll_ns=57_567_000, max_guard_ns=5_982_000, max_write_ns=7000)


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
