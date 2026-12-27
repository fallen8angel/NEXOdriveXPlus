"""Workstation-only FE parity and 9001 paced TCP HUD messages. No hardware or vehicle claims."""
from concurrent.futures import ProcessPoolExecutor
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
        return dict(messages=len(received), elapsed_s=elapsed, bytes=total, missed_slots=missed, dropped=tx.status['tx_dropped'],
                    rate_hz=(count - 1) / elapsed, max_gap_ms=max(b - a for a, b in zip(received, received[1:], strict=False)) * 1000)


def recovery():
  """Exercise the existing seven socket failures with real FE CPU feedback on a workstation."""
  from contextlib import closing
  import platform
  import numpy as np
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson.model_accuracy import CPUReference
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
      run = bench.usb_runner(spec, original, None, 'native_checked')
      hidden = np.zeros(spec.feat_dim, np.float32)
      for i, frame in enumerate(frames):
        output = run(frame, bench.usb_controls(i, hidden))
        expected.append(output.copy())
        hidden = output[spec.output_slices['hidden_state']]

      def reference(image, packed, queue):
        values = queue.step(image, packed)
        for name in ('img', 'big_img'):
          values[name] = values[name].astype(np.uint8)
        return bench.snapshot(original.run(values))

      row = bench.panel_recovery(expected, bench.recovery_replay(spec, frames, expected, reference))
      bounded = bench.verify_recovery(row, [v.tobytes() for v in expected])
      return dict(machine=platform.machine(), scope='CPU socketpair', under_700_ms=bounded, under_237_ms=row['before_237ms'],
                  elapsed_ms=row['elapsed_ms'], quarantine_ms=row['quarantine_ms'], rejoin_frame=row['rejoin_frame'],
                  vehicle_fallback_verified=False)
  finally:
    bench.HOME_HUD, bench.JETLINK_RENDERER = flags


def main():
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--recovery', action='store_true', help='Run only the seven isolated socket failures')
  if parser.parse_args().recovery:
    report = recovery()
    print(json.dumps(report, allow_nan=False))
    return 0 if report['under_700_ms'] else 1
  # A CPU model reload can hold the GIL for longer than a HUD period.
  # Keep socket pacing independent, as on the two real display processes.
  context = multiprocessing.get_context('spawn')
  rx, cancel = context.Pipe(duplex=False)
  with rx, cancel, tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
    trial = fe_gelu.export(Path(__file__).resolve().parents[3] / MODEL, Path(tmp) / 'models')
    runner = executor.submit(loopback, rx)
    passes = 0
    try:
      while not runner.done():
        report = fe_gelu.cpu_check(trial)
        if not fe_gelu.accepted(report):
          raise ValueError('FE CPU parity rejected')
        passes += 1
        print(json.dumps(dict(round=passes, cpu=report)), flush=True)
    except BaseException:
      cancel.send(True)
      raise
    hud = runner.result()
    print(json.dumps(dict(scope='x86 CPU repeats and localhost TCP', cpu_rounds=passes, hud=hud,
                          physical_hud_verified=False, gpu_verified=False, usb_verified=False, driving_approved=False)))
    return int(bool(hud['missed_slots'] or hud['dropped'] or not passes))


if __name__ == '__main__':
  raise SystemExit(main())
