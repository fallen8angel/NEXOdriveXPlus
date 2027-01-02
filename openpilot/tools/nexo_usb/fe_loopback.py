"""Workstation-only FE parity and 9001 paced TCP HUD messages. No hardware or vehicle claims."""
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import socket
import tempfile
import multiprocessing
import time

from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
from openpilot.selfdrive.modeld.jetlink.protocol import Msg
from openpilot.tools.jetson import fe_gelu
from openpilot.tools.jetson.fe_gelu import PACED_FRAMES, PERIOD_NS
from openpilot.tools.jetson.hud_tx import HudTx
from openpilot.tools.jetson.prepare_engine import MODEL


def timings_ns(values):
  """Compute timing summaries outside the measured loop, following Jetlink FrameStats."""
  if not values:
    return None
  ordered = sorted(values)
  return dict(samples=len(values), mean_ms=sum(values)/len(values)/1e6,
              p99_ms=ordered[int(.99*(len(values)-1))]/1e6, max_ms=ordered[-1]/1e6)


def loopback(stop, count=PACED_FRAMES):
  with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    with socket.create_connection(listener.getsockname(), timeout=2) as client:
      other, _ = listener.accept()
      with other:
        tx = HudTx(JetlinkNcmTcpTransport(client))
        rx = JetlinkNcmTcpTransport(other)
        filler = 'x' * 47600
        # Use the same integer schedule as level5.run_panel_clock. Float
        # subtraction can turn a full missed 50 ms slot into 49.999999 ms.
        target = time.monotonic_ns()
        received, transfers, checks = [], [], []
        dispatch_lags, completions = [], []
        missed = total = 0
        for seq in range(1, count + 1):
          if stop.poll(max(0, target - time.monotonic_ns()) / 1e9):
            raise RuntimeError('Parity check interrupted')
          sent = time.monotonic_ns()
          late = max(0, sent - target) // PERIOD_NS
          missed += late
          slot = target + late * PERIOD_NS
          target = slot + PERIOD_NS
          data = dict(session='a' * 32, version=1, sent=sent/1e9, cameras={}, events={}, params={}, fill=filler)
          tx.send(Msg.HUD, seq, [json.dumps(data).encode()])
          while not tx.idle:
            tx.pump()
            if not tx.idle:
              time.sleep(.001)
          msg = rx.recv(.5)
          delivered = time.monotonic_ns()
          obj = json.loads(msg.payload.tobytes())
          if msg.seq != seq or obj.pop('hud_link')['seq'] != seq or obj != data or msg.msg_type != Msg.HUD:
            raise ValueError('HUD loopback payload or sequence mismatch')
          received.append(time.monotonic_ns())
          transfers.append(delivered - sent)  # Includes encoding, queueing and local TCP.
          checks.append(received[-1] - delivered)
          # Two equally delayed validations can be exactly 50 ms apart but
          # both outside their own slots. Include scheduling and validation.
          dispatch_lags.append(sent - slot)
          completions.append(received[-1] - slot)
          total += tx.last_send['bytes_written']
        elapsed = received[-1] - received[0]
        gaps = [b - a for a, b in zip(received, received[1:], strict=False)]
        return dict(messages=len(received), start=received[0]/1e9, end=received[-1]/1e9, elapsed_s=elapsed/1e9, bytes=total,
                    start_ns=received[0], end_ns=received[-1], send_to_receive=timings_ns(transfers),
                    decode_and_validate=timings_ns(checks), dispatch_lag=timings_ns(dispatch_lags),
                    max_completion_ns=max(completions), late_completions=sum(t >= PERIOD_NS for t in completions),
                    missed_slots=missed, dropped=tx.status['tx_dropped'],
                    rate_hz=(count - 1) * 1e9 / elapsed, max_gap_ms=max(gaps) / 1e6, over_50ms=sum(g > PERIOD_NS for g in gaps),
                    over_100ms=sum(g > 2*PERIOD_NS for g in gaps), worst_gap_to_message=gaps.index(max(gaps)) + 2)


def recovery():
  """Exercise the existing seven socket failures with real FE CPU feedback on a workstation."""
  import platform
  import numpy as np
  from jetlink.queues import PolicyQueues
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson.model_accuracy import CPUReference
  from openpilot.tools.nexo_usb.fe_continuous import queued_inputs
  from openpilot.tools.nexo_usb import level5 as bench
  path = Path(__file__).resolve().parents[3] / MODEL
  spec = spec_from_onnx(str(path), frame_skip=4)
  if spec.sha256 != bench.MODEL:
    raise ValueError('Unexpected FE model')
  rng = np.random.default_rng(2019)
  frames = [rng.integers(0, 256, spec.warped_shape, dtype=np.uint8) for _ in range(4)]
  expected = []
  flags = bench.HOME_HUD, bench.JETLINK_RENDERER
  try:
    bench.HOME_HUD = bench.JETLINK_RENDERER = True
    with closing(CPUReference(path, threads=1)) as original:
      # Use the allocating FP16 history as the independent, untimed oracle.
      oracle = PolicyQueues(spec)
      hidden = np.zeros(spec.feat_dim, np.float32)
      for i, frame in enumerate(frames):
        feeds = queued_inputs(oracle, frame, bench.usb_controls(i, hidden), original=True)
        output = bench.snapshot(original.run(feeds))
        expected.append(output.copy())
        hidden = output[spec.output_slices['hidden_state']]
        del feeds
      del oracle

      def new_history(model):
        return fe_gelu.recurrent_buffers(model, original=True)

      def reference(image, packed, history):
        queue, values = history
        queue.step_into(image, packed, values)
        return bench.snapshot(original.run(values))

      replay = bench.recovery_replay(spec, frames, expected, reference, new_history=new_history)
      row = bench.panel_recovery(expected, replay)
      bounded = bench.verify_recovery(row, [v.tobytes() for v in expected])
      return dict(machine=platform.machine(), scope='CPU socketpair', under_700_ms=bounded, under_237_ms=row['before_237ms'],
                  elapsed_ms=row['elapsed_ms'], quarantine_ms=row['quarantine_ms'], recompute_ms=row['recompute_ms'],
                  rejoin_frame=row['rejoin_frame'], vehicle_fallback_verified=False)
  finally:
    bench.HOME_HUD, bench.JETLINK_RENDERER = flags


def joint_result(hud, stamps, rounds, *, call_starts_ns=None):
  """Native runs give both call edges in ns. Retain old completion-only series in seconds."""
  if call_starts_ns is None:
    def to_ns(seconds):
      ns = round(seconds * 1e9)
      if ns / 1e9 != seconds:
        raise ValueError('Ambiguous sub-nanosecond stamp')
      return ns
    start, end = to_ns(hud['start']), to_ns(hud['end'])
    stamps = [to_ns(t) for t in stamps]
  else:
    start, end = hud['start_ns'], hud['end_ns']
  overlap = [stamp for stamp in stamps if start <= stamp <= end]
  worst = max((b - a for a, b in zip(overlap, overlap[1:], strict=False)), default=None)
  duration = end - start
  # Distinct occupied intervals: several fast calls cannot fill an earlier empty interval.
  if duration <= 0 or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
    raise ValueError('Invalid monotonic timing series')
  edges = [bisect_right(overlap, start + i*PERIOD_NS) for i in range(PACED_FRAMES)]
  empty = [i for i in range(1, PACED_FRAMES) if edges[i] == edges[i-1]]
  transport = hud['messages'] == PACED_FRAMES and hud['missed_slots'] == 0 and hud['dropped'] == 0
  on_time = (type(hud.get('max_completion_ns')) is int and 0 < hud['max_completion_ns'] < PERIOD_NS
             and type(hud.get('late_completions')) is int and hud['late_completions'] == 0)
  timing = {}
  if call_starts_ns is not None:
    # Only decompose complete completion-to-completion intervals. The first
    # call can start before the TCP window. Never subtract costs from a gate.
    calls, between = [], []
    prev = None
    for begin, done in zip(call_starts_ns, stamps, strict=True):
      if type(begin) is not int or type(done) is not int or begin >= done or (prev is not None and begin < prev):
        raise ValueError('Invalid CPU call timestamps')
      if prev is not None and start <= prev and done <= end:
        calls.append(done - begin)
        between.append(begin - prev)  # Preparation, checks, scheduling and round boundaries.
      prev = done
    timing = dict(candidate_run=timings_ns(calls), between_calls=timings_ns(between))
  return dict(scope='CPU synthetic replay and localhost TCP', cpu_rounds=rounds, **timing,
              cpu_completed_in_window=len(overlap), cpu_hz=len(overlap) * 1e9 / duration,
              empty_cpu_intervals=len(empty), first_empty_interval=empty[0] if empty else None,
              cpu_max_gap_ms=None if worst is None else worst / 1e6, hud=hud, tcp_slots_complete=transport,
              tcp_completions_on_time=on_time,
              joint_deadlines_met=bool(transport and on_time and not empty and rounds and len(overlap) >= PACED_FRAMES and worst is not None
                                       and 0 < worst <= PERIOD_NS and hud['max_gap_ms'] <= 50 and len(overlap) * PERIOD_NS >= duration
                                       and overlap[0] - start <= PERIOD_NS and end - overlap[-1] <= PERIOD_NS),
              physical_hud_verified=False, gpu_verified=False, usb_verified=False, driving_approved=False)


def verified_result(hud, starts, returned, checked, rounds, late_calls):
  """Keep the CPU return gate and also require verified outputs within the same TCP window."""
  if (type(rounds) is not int or rounds <= 0 or len(starts) != rounds * (8 + fe_gelu.FRAMES)
      or type(late_calls) is not int or not 0 <= late_calls <= len(starts)):
    raise ValueError('Incomplete FE round evidence')
  for done, verified in zip(returned, checked, strict=True):
    if type(verified) is not int or type(done) is not int or verified <= done:
      raise ValueError('Invalid FE output check timestamps')
  raw = joint_result(hud, returned, rounds, call_starts_ns=starts)
  validated = joint_result(hud, checked, rounds, call_starts_ns=starts)
  raw['checked_outputs'] = {key: validated[key] for key in ('cpu_completed_in_window', 'cpu_hz', 'empty_cpu_intervals',
                                                            'first_empty_interval', 'cpu_max_gap_ms')}
  raw['return_to_check'] = timings_ns([v - t for t, v in zip(returned, checked, strict=True)
                                       if hud['start_ns'] <= t < v <= hud['end_ns']])
  raw['cpu_calls_at_least_50_ms_all_rounds'] = late_calls
  # The first return and last check can fall on opposite sides of the
  # window. Require enough matching pairs, not just two separate counts.
  pairs = raw['return_to_check']
  raw['joint_deadlines_met'] = (raw['joint_deadlines_met'] and validated['joint_deadlines_met'] and late_calls == 0
                                and pairs is not None and pairs['samples'] >= PACED_FRAMES)
  return raw


def main():
  import argparse
  from openpilot.tools.jetson.model_accuracy import CPUReference
  from openpilot.tools.jetson.prepare_engine import digest
  parser = argparse.ArgumentParser(description=__doc__)
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument('--recovery', action='store_true', help='Run only the seven isolated socket failures')
  modes.add_argument('--suite', action='store_true', help='Include recovery and require both 50 ms deadlines')
  args = parser.parse_args()
  if args.recovery:
    report = recovery()
    print(json.dumps(report, allow_nan=False))
    return 0 if report['under_700_ms'] and report['under_237_ms'] else 1
  context = multiprocessing.get_context('spawn')
  rx, cancel = context.Pipe(duplex=False)
  with rx, cancel, tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
    source = Path(__file__).resolve().parents[3] / MODEL
    trial = fe_gelu.export(source, Path(tmp) / 'models')
    baseline = fe_gelu.reference(source)
    if digest(trial['onnx']) != fe_gelu.CANDIDATE:
      raise ValueError('Changed FE candidate')
    passes = late_calls = 0
    stamps, starts, checked = [], [], []
    with closing(CPUReference(trial['onnx'], threads=1)) as candidate:
      def run(feeds):
        begin = time.monotonic_ns()
        values = candidate.run(feeds)
        stamps.append(time.monotonic_ns())
        starts.append(begin)
        return values

      def after_check(_report, _feeds, _actual):
        # compare invokes this only after output comparison and both digest updates.
        checked.append(time.monotonic_ns())

      runner = executor.submit(loopback, rx)
      try:
        while not runner.done():
          report = fe_gelu.compare(baseline, run, jetlink=True, audit=after_check)
          if not fe_gelu.accepted(report) or not fe_gelu.complete_link(report):
            raise ValueError('FE CPU parity rejected')
          late_calls += report['candidate_call_ms']['at_least_50_ms']
          passes += 1
          print(json.dumps(dict(round=passes, cpu=report)), flush=True)
      except BaseException:
        cancel.send(True)
        raise
    summary = verified_result(runner.result(), starts, stamps, checked, passes, late_calls)
  if args.suite:
    summary['recovery'] = recovery()
  print(json.dumps(summary, allow_nan=False), flush=True)
  if args.suite:
    return int(not (summary['joint_deadlines_met'] and summary['recovery']['under_237_ms'] and summary['recovery']['under_700_ms']))
  return int(not (summary['tcp_slots_complete'] and passes))


if __name__ == '__main__':
  raise SystemExit(main())
