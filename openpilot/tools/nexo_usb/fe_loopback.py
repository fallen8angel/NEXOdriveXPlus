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
from openpilot.tools.jetson.hud_tx import HudTx
from openpilot.tools.jetson.prepare_engine import MODEL


def loopback(stop, count=9001):
  with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    with socket.create_connection(listener.getsockname(), timeout=2) as client:
      other, _ = listener.accept()
      with other:
        tx = HudTx(JetlinkNcmTcpTransport(client))
        rx = JetlinkNcmTcpTransport(other)
        filler = 'x' * 47600
        target = time.monotonic()
        received = []
        missed = total = 0
        for seq in range(1, count + 1):
          if stop.poll(max(0., target - time.monotonic())):
            raise RuntimeError('Parity check interrupted')
          sent = time.monotonic()
          late = int(max(0., sent - target) / .05)
          missed += late
          target += .05 * (late + 1)
          data = dict(session='a' * 32, version=1, sent=sent, cameras={}, events={}, params={}, fill=filler)
          tx.send(Msg.HUD, seq, [json.dumps(data).encode()])
          while not tx.idle:
            tx.pump()
            if not tx.idle:
              time.sleep(.001)
          msg = rx.recv(.5)
          obj = json.loads(msg.payload.tobytes())
          if msg.seq != seq or obj.pop('hud_link')['seq'] != seq or obj != data or msg.msg_type != Msg.HUD:
            raise ValueError('HUD loopback payload or sequence mismatch')
          received.append(time.monotonic())
          total += tx.last_send['bytes_written']
        elapsed = received[-1] - received[0]
        gaps = [b - a for a, b in zip(received, received[1:], strict=False)]
        return dict(messages=len(received), start=received[0], end=received[-1], elapsed_s=elapsed, bytes=total,
                    missed_slots=missed, dropped=tx.status['tx_dropped'],
                    rate_hz=(count - 1) / elapsed, max_gap_ms=max(gaps) * 1000, over_50ms=sum(g > .05 for g in gaps),
                    over_100ms=sum(g > .1 for g in gaps), worst_gap_to_message=gaps.index(max(gaps)) + 2)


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
                  elapsed_ms=row['elapsed_ms'], quarantine_ms=row['quarantine_ms'], rejoin_frame=row['rejoin_frame'],
                  vehicle_fallback_verified=False)
  finally:
    bench.HOME_HUD, bench.JETLINK_RENDERER = flags


def joint_result(hud, stamps, rounds):
  """Use only completed calls inside the TCP window, never count a partial round as 148 on time."""
  overlap = [stamp for stamp in stamps if hud['start'] <= stamp <= hud['end']]
  worst = max((b - a for a, b in zip(overlap, overlap[1:], strict=False)), default=None)
  seconds = hud['end'] - hud['start']
  # Distinct occupied intervals: several fast calls cannot fill an earlier empty interval.
  if seconds <= 0 or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
    raise ValueError('Invalid monotonic timing series')
  edges = [bisect_right(overlap, hud['start'] + i / 20) for i in range(9001)]
  empty = [i for i in range(1, 9001) if edges[i] == edges[i-1]]
  transport = hud['messages'] == 9001 and hud['missed_slots'] == 0 and hud['dropped'] == 0
  return dict(scope='CPU synthetic replay and localhost TCP', cpu_rounds=rounds,
              cpu_completed_in_window=len(overlap), cpu_hz=len(overlap) / seconds,
              empty_cpu_intervals=len(empty), first_empty_interval=empty[0] if empty else None,
              cpu_max_gap_ms=None if worst is None else 1000 * worst, hud=hud, tcp_slots_complete=transport,
              joint_deadlines_met=bool(transport and not empty and rounds and len(overlap) >= 9001 and worst is not None
                                       and 0 < worst <= .05 and hud['max_gap_ms'] <= 50 and len(overlap) >= 20 * seconds
                                       and overlap[0] - hud['start'] <= .05 and hud['end'] - overlap[-1] <= .05),
              physical_hud_verified=False, gpu_verified=False, usb_verified=False, driving_approved=False)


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
    passes = 0
    stamps = []
    with closing(CPUReference(trial['onnx'], threads=1)) as candidate:
      def run(feeds):
        values = candidate.run(feeds)
        stamps.append(time.monotonic())
        return values

      runner = executor.submit(loopback, rx)
      try:
        while not runner.done():
          report = fe_gelu.compare(baseline, run)
          if not fe_gelu.accepted(report):
            raise ValueError('FE CPU parity rejected')
          passes += 1
          print(json.dumps(dict(round=passes, cpu=report)), flush=True)
      except BaseException:
        cancel.send(True)
        raise
    summary = joint_result(runner.result(), stamps, passes)
  if args.suite:
    summary['recovery'] = recovery()
  print(json.dumps(summary, allow_nan=False), flush=True)
  if args.suite:
    return int(not (summary['joint_deadlines_met'] and summary['recovery']['under_237_ms'] and summary['recovery']['under_700_ms']))
  return int(not (summary['tcp_slots_complete'] and passes))


if __name__ == '__main__':
  raise SystemExit(main())
