"""Isolated 326-frame FE software replay. Use xvfb-run and LIBGL_ALWAYS_SOFTWARE=1 on x86-64.
Run from the checkout being measured, with that checkout at the front of PYTHONPATH.
No USB device, service, NCM connection or real vehicle inputs are used.
For a separate diagnostic run only, CLUSTER_PROFILE_RENDER=1 records
the first-pixel timeline, Carrot's nested render stages and producer CPU and runnable wait.
Never add these counters to elapsed times or attribute them to FFmpeg.
"""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
from types import SimpleNamespace


def anon_kib(pid):
  lines = Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
  return next(int(line.split()[1]) for line in lines if line.startswith('Pss_Anon:'))


def picture_sink(timing, sent, packets):
  """Count the last chunk of each picture, as the FE panel writer does."""
  digest = None

  def send(chunk, **kwargs):
    nonlocal digest
    # Keep the simulated completion timestamp ahead of the diagnostic hash.
    final = timing['output_final_chunk']
    if final:
      sent.append(time.monotonic())
    if digest is None:
      digest = hashlib.sha256(chunk)
    else:
      digest.update(chunk)
    if final:
      packets.append(digest.hexdigest())
      digest = None

  return send


def cadence_passed(result):
  return (0 <= result['first'] < 500 and not result['over_150_ms']
          and not result['expired'] and not result['skip'])


def thread_costs(points):
  """Intervals on the producer thread only. Missing scheduler data is not zero wait."""
  result = {}
  for name, (cpu, wait), (end_cpu, end_wait) in zip(('draw', 'digest', 'submit'), points[:-1], points[1:], strict=True):
    result[name] = dict(cpu_ms=(end_cpu - cpu) / 1e6,
                        runqueue_ms=(end_wait - wait) / 1e6 if wait is not None and end_wait is not None and 0 <= wait <= end_wait else None)
  return result


def replay(directory, *, asynchronous):
  from openpilot.tools.jetson import state
  state.RUNTIME = Path(directory)
  from openpilot.tools.jetson import hud, hud_encoder, hud_font
  sys.path.insert(0, str(Path(hud.__file__).resolve().parents[2] / 'selfdrive/carrot/cluster'))
  import pyray as rl
  rl.set_trace_log_level(rl.TraceLogLevel.LOG_ERROR)
  hud.install_adapters(native=True)
  import cluster_renderer as cluster
  from cluster_h264_pipeline import H264UsbPipeline
  from cluster_simulator import ClusterSimulator, SimulatorInput

  cls = cluster.ClusterUiRenderer
  cls._get_portrait_upload_target = hud.portrait_target(cls._get_portrait_upload_target, cluster.rl)
  open_renderer = cls.open
  if os.environ.get('CLUSTER_PROFILE_RENDER') == '1':
    def measured_open(renderer, *args, **kwargs):
      nonlocal inner_start, inner_end
      # Rendering calls open again on an already initialized window.
      if inner_start is not None:
        return open_renderer(renderer, *args, **kwargs)
      inner_start = time.monotonic()
      result = open_renderer(renderer, *args, **kwargs)
      inner_end = time.monotonic()
      return result
    cls.open = hud.trim_after_assets(measured_open, cluster.rl)
  else:
    cls.open = hud.trim_after_assets(open_renderer, cluster.rl)
  hud_font.defer_hangul(cluster, cluster.rl)
  cls._load_korean_font = hud.observe_font(cls._load_korean_font, cluster.rl)
  renderer, sim = cls(theme_mode='dark'), ClusterSimulator()
  now = time.monotonic
  sent, packets, pixels, marks = [], [], [], []
  render_cpu_ms = []

  # Use the input timeline for the turn indicator. The render, lease and
  # H.264 clocks must stay real even when the host misses its wakeup.
  blink = cluster.blink_visible
  cluster.blink_visible = lambda *_: blink(index * .1, 0., float('inf'))

  timing = hud.RENDER_TIMING
  panel = SimpleNamespace(start_h264_stream=lambda _: 202752, stop_h264_stream=lambda: None,
                          send_h264_chunk=picture_sink(timing, sent, packets))
  timing.update(portrait_upload=True)
  hud_encoder.HUD_TRACE = SimpleNamespace(encoded=lambda **kw: None, event=lambda *a, **kw: None)
  pipe = hud_encoder.pipeline_class(H264UsbPipeline, timing)(
    panel, 462, 1920, 1, 10, '2333k', 1, 'ffmpeg', '', '/usr/bin/ffmpeg', 'libx264', '', 'nv12', 0, 'vbr-cfr',
    False, 202752, False, False, '', False, ffmpeg_threads=1)
  timing['native_panel_heap'] = hud_encoder.native_panel_heap()
  profile = renderer.profile_enabled
  stages = {}
  if profile:
    from openpilot.tools.nexo_usb.level5 import home_runqueue_ns
    def thread_point():
      return time.thread_time_ns(), home_runqueue_ns()
    stages['thread'] = []
  inner_start = inner_end = None
  started = now()
  try:
    renderer.open(hidden=True)
    if profile:
      wrapper_end = now()
      stages['open'] = list(renderer.profile_samples())
      stages['frames'] = []
      renderer.clear_profile_samples()
    init_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if profile:
      pipe_start = now()
    pipe.start()
    anchor = now()
    for index in range(326):
      if asynchronous:
        # Match the cluster loop, including overruns. No catch-up bursts.
        due = marks[-1][1] + .1 if marks else anchor
        remaining = due - now()
        if remaining > 0:
          time.sleep(remaining)
      else:
        due = anchor + .1 * index
        time.sleep(max(0., due - now()))
      times = [due, now()]
      if profile:
        points = [thread_point()]
      draw_cpu = time.thread_time_ns()
      warning = index in (11, 12, 21, 22)
      if warning:
        offline = index in (12, 22)
        frame = hud_encoder.waiting_frame(462, 1920, True, False, offline=offline)
        timing.update(display_mode='waiting_data', capture_mono=now(), frame_expires_mono=None,
                      input_gap={'reason': 'tcp_interrupted' if offline else 'age'})
        capture = nullcontext((frame, 462, 1920))
        del frame
      else:
        step, ns = index % 6, 100_000_000_000 + index * 100_000_000
        hud._scene_snapshot = dict(events={}, received={}, params={}, session='local-scene', hud_ncm_session='a' * 32,
                                   updated=now(), sent=ns / 1e9, mono=dict(carState=ns), alive=dict(carState=True),
                                   valid=dict(carState=True), gear_view=dict(sample_ns=ns, gear='drive', can_ok=True))
        sim.speed_kph = step * 20.
        scene = sim.update(SimulatorInput(throttle=.4, left_signal_requested=step == 2), .05)
        hud._scene_snapshot['updated'] = now()
        hud._vehicle_source = hud._scene_snapshot
        hud.read_snapshot = lambda **kw: hud._scene_snapshot
        capture = renderer.render_to_rgba_buffer(scene, portrait_upload=True, flip_x=False, output_width=462, output_height=1920)
      with capture as (raw, width, height):
        times.append(now())
        render_cpu_ms.append((time.thread_time_ns() - draw_cpu) / 1e6)
        if not warning and timing['display_mode'] != 'vehicle':
          raise RuntimeError(f'Unexpected fallback at frame {index}')
        if profile:
          points.append(thread_point())
        pixels.append(hashlib.sha256(raw).hexdigest())
        times.append(now())
        if profile:
          points.append(thread_point())
        pipe.submit_rgba(raw, width, height)
        times.append(now())
        if profile:
          points.append(thread_point())
      del capture, raw
      times.append(now())
      marks.append(times)
      if profile:
        # Do not assign the last vehicle's measurements to a waiting screen.
        stages['thread'].append(thread_costs(points))
        stages['frames'].append(list(renderer.profile_samples()))
        renderer.clear_profile_samples()
      # One digest per complete picture. The asynchronous producer drains only at the end.
      if asynchronous and index != 325:
        continue
      until = now() + 3
      while len(packets) <= index and now() < until:
        pipe.check_error()
        time.sleep(.0005)
      if len(packets) != index + 1:
        raise RuntimeError(f'Missing or extra H.264 packet at frame {index}')
    if profile:
      # Disjoint intervals on the same clock as 'first'. The nested renderer
      # samples in 'open' need not cover the outer FE asset preparation.
      stamps = (started, inner_start, inner_end, wrapper_end, pipe_start, anchor, marks[0][1], marks[0][2])
      names = ('before_open', 'renderer_open', 'after_open', 'sample_setup', 'encoder_start', 'first_wake', 'first_draw')
      if None in stamps or any(b < a for a, b in zip(stamps[:-1], stamps[1:], strict=True)):
        raise RuntimeError('Missing or reversed first-pixel timestamp')
      stages['first_pixel'] = {name: (b - a) * 1000 for name, a, b in zip(names, stamps[:-1], stamps[1:], strict=True)}
    gaps = [b - a for a, b in zip(sent, sent[1:], strict=False)]
    return dict(render_stages_ms=stages, asynchronous=asynchronous, render_cpu_ms=render_cpu_ms, stamps=sent, data=marks, packets=packets, hashes=pixels,
                input_format='yuv420p' if pipe._yuv is not None else 'rgba',
                first=(marks[0][2] - started) * 1000,
                pss=[anon_kib('self'), anon_kib(pipe._proc.pid)], peak=init_peak, expired=pipe.hud_expired_frames,
                skip=timing.get('encoder_queue_skips', 0), over_150_ms=sum(g > .15 for g in gaps), max_ms=max(gaps) * 1000)
  finally:
    try:
      pipe.close()
    finally:
      renderer.close()


if __name__ == '__main__':
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--async-submit', action='store_true', help='Use cluster frame pacing instead of waiting after each packet')
  args = parser.parse_args()
  if platform.machine() != 'x86_64' or os.environ.get('LIBGL_ALWAYS_SOFTWARE') != '1' or not os.environ.get('DISPLAY'):
    raise SystemExit('Use an isolated x86-64 Xvfb display and software GL')
  os.environ['NEXO_PANEL_OWNER'] = '1'
  for option in ('RENDERER', 'ENCODER', 'YUV', 'PIPE'):
    os.environ.pop(f'NEXO_FE_HUD_{option}_TRIAL', None)
  with tempfile.TemporaryDirectory() as tmp:
    result = replay(tmp, asynchronous=args.async_submit)
  print(json.dumps(result))
  if not cadence_passed(result):
    raise SystemExit(1)
