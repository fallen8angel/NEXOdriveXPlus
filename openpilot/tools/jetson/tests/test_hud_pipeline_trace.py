"""Hardware-free tests for read-only HUD pipeline diagnostics."""
import json

from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace


def test_short_raw_gear_gaps_do_not_prove_panel_gap_or_scene_switch():
  trace = HudPipelineTrace()
  trace.event('gear_scene', scene='park', now=100.)
  for i in range(7):
    stamp = 100.1 + i * .3
    trace.panel(mode='vehicle', now=stamp)
    trace.event('gear_input', reason='gear_unavailable', now=stamp)
    trace.panel(mode='vehicle', now=stamp + .1)
    trace.event('gear_input', reason='restored', now=stamp + .1)
    trace.panel(mode='vehicle', now=stamp + .2)
  value = trace.snapshot(now=103.)
  assert value['gear_missing_count'] == 7 and value['gear_missing_max_s'] <= .101
  assert value['gear_scene_changes'] == 1 and value['panel_gap_count'] == 0


def test_clock_step_preserves_old_event_time_and_monotonic_panel_intervals(monkeypatch):
  from openpilot.tools.jetson import hud_pipeline_trace as module
  wall = [1756221826.]
  monkeypatch.setattr(module.time, 'time', lambda: wall[0])
  trace = HudPipelineTrace()
  trace.event('boot', now=100.)
  trace.panel(now=100.)
  wall[0] += 38_000_000.
  trace.event('gear_scene', scene='park', now=100.1)
  trace.panel(now=100.1)
  value = trace.snapshot(now=100.2)
  assert value['clock_generation'] == 1 and value['panel_gap_count'] == 0
  assert value['events'][0]['jetson_unix'] == 1756221826.
  assert any(e['kind'] == 'wall_clock_step' for e in value['events'])


def test_blackout_trace_distinguishes_snapshot_loss_encoder_drop_and_panel_gap():
  trace = HudPipelineTrace(max_events=8, panel_gap_threshold_s=.4)
  trace.input('vehicle', age_s=.1, now=100.)
  trace.panel(now=100.01)
  trace.encoded(expired=False, mode='vehicle', now=100.02)
  trace.input('waiting_data', reason='encoder_lease_short', age_s=.43, now=100.1)
  trace.encoded(expired=True, mode='vehicle', lease_remaining_s=-.03, now=100.2)
  trace.input('vehicle', age_s=.05, now=100.3)
  trace.panel(now=100.65)
  value = trace.snapshot(now=100.7)
  assert value['input_mode'] == 'vehicle'
  assert value['input_reason'] is None
  assert value['encoder_sent_count'] == 1
  assert value['encoder_expired_count'] == 1
  assert value['panel_gap_count'] == 1
  assert abs(value['panel_write_age_s'] - .05) < .001
  assert [x['kind'] for x in value['events']].count('input_mode') == 3
  assert {'encoder_expired', 'panel_write_gap'} <= {x['kind'] for x in value['events']}
  assert any(x.get('reason') == 'encoder_lease_short' for x in value['events'])
  json.dumps(value, allow_nan=False)


def test_no_duplicate_events_for_stable_mode_or_normal_panel_chunks():
  trace = HudPipelineTrace(max_events=4)
  trace.input('vehicle', now=1.)
  trace.input('vehicle', now=1.1)
  trace.panel(now=1.)
  trace.panel(now=1.1)
  trace.panel(now=1.2)
  assert [e['kind'] for e in trace.snapshot(now=1.3)['events']] == ['input_mode']


def test_events_bounded_and_no_raw_vehicle_data_or_nan():
  trace = HudPipelineTrace(max_events=3)
  for i in range(9):
    trace.event('encoder_read_failed', now=float(i), error_type='RuntimeError', value=float('nan'))
  output = trace.snapshot(now=9.)
  assert len(output['events']) == 3
  assert all('value' not in event for event in output['events'])
  assert all(event['kind'] == 'encoder_read_failed' for event in output['events'])
  json.dumps(output, allow_nan=False)


def test_waiting_episode_durations_do_not_count_reason_changes_twice():
  trace = HudPipelineTrace(max_events=16)
  trace.input('vehicle', now=10.)
  trace.input('waiting_data', reason='encoder_lease_short', age_s=.42, now=11.)
  trace.input('waiting_data', reason='tcp_interrupted', now=11.05)
  trace.input('vehicle', age_s=.12, now=11.2)
  trace.input('waiting_data', reason='encoder_lease_short', now=12.)
  trace.input('vehicle', now=12.15)
  output = trace.snapshot(now=12.2)
  assert output['waiting_episodes'] == 2
  assert abs(output['waiting_completed_total_s'] - .35) < 1e-4
  assert abs(output['waiting_max_s'] - .2) < 1e-4
  assert [event['kind'] for event in output['events']].count('waiting_end') == 2
  assert output['input_mode'] == 'vehicle'


def test_default_panel_trace_catches_sub_400ms_blackouts_without_raising_faults():
  trace = HudPipelineTrace()
  assert trace.snapshot(now=1.)['panel_gap_threshold_s'] == .15
  trace.panel(now=10.)
  trace.panel(now=10.10)
  trace.panel(now=10.31)  # 210ms gap was invisible to the old 400ms observer
  value = trace.snapshot(now=10.32)
  assert value['panel_gap_count'] == 1
  assert abs(value['panel_gap_max_s'] - .21) < .0001
  assert any(e['kind'] == 'panel_write_gap' and abs(e['duration_s'] - .21) < .0001 for e in value['events'])


def test_gap_has_window_and_last_normal_write_excludes_waiting_frames():
  trace = HudPipelineTrace()
  trace.panel(mode='vehicle', now=10.)
  trace.panel(mode='waiting_data', now=10.31)
  state = trace.snapshot(now=10.5)
  assert state['last_vehicle_write_mono'] == 10.
  assert state['last_gap'] == dict(start_mono=10., end_mono=10.31, duration_s=.31,
                                   evidence='completed_frame_gap', physical_hud_verified=False)
  assert state['events'][-1]['jetson_unix'] > 0


def test_continuous_panel_writes_still_identify_waiting_pixels_and_return():
  trace = HudPipelineTrace()
  trace.panel(mode='vehicle', now=20.)
  trace.panel(mode='waiting_data', reason='hud_receive_delayed', now=20.1)
  trace.panel(mode='waiting_data', reason='tcp_interrupted', now=20.2)
  trace.panel(mode='vehicle', now=20.3)
  summary = trace.snapshot(now=20.31)
  assert summary['panel_gap_count'] == 0
  assert [(e['mode'], e['reason']) for e in summary['events'] if e['kind'] == 'panel_content_changed'] == [
    ('vehicle', ''), ('waiting_data', 'hud_receive_delayed'), ('waiting_data', 'tcp_interrupted'), ('vehicle', '')]


def test_short_wait_is_counted_separately_from_physical_panel_gap():
  from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace
  trace = HudPipelineTrace()
  trace.input('vehicle', now=10.)
  trace.panel(mode='vehicle', now=10.)
  trace.input('waiting_data', reason='hud_receive_delayed', now=10.1)
  trace.panel(mode='waiting_data', now=10.12)
  trace.input('vehicle', now=10.205)
  report = trace.snapshot(now=10.21)
  assert report['waiting_short_count'] == 1
  assert report['waiting_short_max_s'] == .105
  assert report['panel_gap_count'] == 0
  assert report['waiting_episodes'] == 1


def test_same_panel_gap_can_come_from_three_different_stages(capsys):
  from openpilot.tools.nexo_usb.fe_check import print_timeline
  # Synthetic timings, not an attribution of the observed 162.3ms gap.
  for capture_gap, ready_gap in ((.1623, .1623), (.1, .1623), (.1, .1)):
    trace = HudPipelineTrace()
    trace.panel(now=93.8542, marks=(93.8200, 93.8520))
    first = trace.snapshot(now=93.8600)
    trace.panel(now=94.0165, marks=(93.82 + capture_gap, 93.852 + ready_gap))
    last = trace.snapshot(now=94.1)
    assert last['panel_gap_count'] == 1
    info = dict(gaps=(1, 5.), expired=(0, 5.), window=(91.244, 96.244))
    print_timeline(info, first, last, 2.)
    output = capsys.readouterr().out
    assert f'캡처 {capture_gap*1000:.2f}ms · 인코더 출력 {ready_gap*1000:.2f}ms · 패널 쓰기 완료 162.30ms' in output
    last['events'][-1]['encoded_gap_ms'] = 'hidden'
    print_timeline(info, first, last, 2.)
    output = capsys.readouterr().out
    assert '캡처' not in output and 'hidden' not in output and '162.3ms' in output


def test_panel_gap_does_not_bridge_missing_or_invalid_picture_timestamps():
  for invalid in (None, (1.,), (False, .9), (1., 1.2), (.99, .95), (.93, float('nan'))):
    hud = HudPipelineTrace()
    hud.panel(now=.95, marks=(.85, .91))
    hud.panel(now=1., marks=invalid)
    hud.panel(now=1.1623, marks=(1.05, 1.1))
    gap = hud.snapshot(now=1.2)['events'][-1]
    assert gap['kind'] == 'panel_write_gap'
    assert 'capture_gap_ms' not in gap and 'encoded_gap_ms' not in gap


def test_only_final_chunk_consumes_queued_picture_timing(monkeypatch):
  from openpilot.tools.jetson import hud
  trace, timing = HudPipelineTrace(), {'output_mode': 'vehicle'}
  monkeypatch.setattr(hud, 'HUD_TRACE', trace)
  monkeypatch.setattr(hud, 'RENDER_TIMING', timing)
  monkeypatch.setattr(hud, 'read_snapshot', lambda: None)
  monkeypatch.setattr(hud.hud_events, 'record', lambda *_: None)
  complete = [0.]
  monkeypatch.setattr(hud.time, 'monotonic', lambda: complete[0])

  class Panel:
    def send_h264_chunk(self, packet):
      return len(packet)

  panel = hud.display_class(Panel)()
  panel.next_status = float('inf')
  for i, finish in enumerate((93.8542, 94.0165)):
    complete[0] = 93.853 + i*.1
    timing.update(output_marks=(93.82 + i*.1, 93.852 + i*.1), capture_mono=94.1, output_final_chunk=False)
    assert panel.send_h264_chunk(b'first') == 5 and 'output_marks' in timing
    complete[0] = finish
    timing['output_final_chunk'] = True
    assert panel.send_h264_chunk(b'last') == 4 and 'output_marks' not in timing
  snap = trace.snapshot()
  assert snap['completed_writes'] == 2 and snap['panel_gap_count'] == 1
  gap = snap['events'][-1]
  assert gap['duration_s'] == .1623 and gap['capture_gap_ms'] == gap['encoded_gap_ms'] == 100.


def test_ffmpeg_submit_intervals_require_both_completed_calls(capsys):
  from openpilot.tools.nexo_usb.fe_check import print_timeline
  for previous, current in [
    ((10.01, 10.02), (10.11, 10.18)), ((), (10.11, 10.18)), ((10.01, 10.02), ()),
    ((10.01, 10.02), (10.17, 10.11)), ((10.01, 10.02), (10.14, 10.21)),
  ]:
    trace = HudPipelineTrace()
    trace.panel(now=10.04, marks=(10., 10.03, *previous))
    first = trace.snapshot(now=10.05)
    trace.panel(now=10.2004, marks=(10.1, 10.19, *current))
    last = trace.snapshot(now=10.23)
    info = dict(gaps=(1, 5.), expired=(0, 5.), window=(9., 11.))
    print_timeline(info, first, last, 2.)
    output = capsys.readouterr().out
    assert '캡처 100.00ms · 인코더 출력 160.00ms · 패널 쓰기 완료 160.40ms' in output
    if previous and current == (10.11, 10.18):
      assert 'FFmpeg 입력 호출 소요 10.00 → 70.00ms · 두 호출의 반환 간격 160.00ms' in output
      last['events'][-1]['submit_ms'] = False
      print_timeline(info, first, last, 2.)
      output = capsys.readouterr().out
    assert 'FFmpeg 입력' not in output


def test_panel_gap_uses_monotonic_nanosecond_boundary():
  # 0.20 - 0.05 is slightly greater than 0.15 in binary floating point.
  for end_ns, count in ((199_999_999, 0), (200_000_000, 0), (200_000_001, 1)):
    trace = HudPipelineTrace()
    trace.panel(now=.05)
    trace.panel(now=end_ns / 1e9)
    assert trace.snapshot(now=.3)['panel_gap_count'] == count


def test_yuv_split_requires_two_ordered_conversion_marks(capsys):
  from openpilot.tools.nexo_usb.fe_check import print_timeline
  info = dict(gaps=(1, 5.), expired=(0, 5.), window=(9., 11.))
  for old, new in [((10.013,), (10.115,)), ((), (10.115,)), ((10.021,), (10.115,)), ((10.013,), (10.109,))]:
    trace = HudPipelineTrace()
    trace.panel(now=10.04, marks=(10., 10.03, 10.01, 10.02, *old))
    first = trace.snapshot(now=10.05)
    trace.panel(now=10.2004, marks=(10.1, 10.19, 10.11, 10.18, *new))
    last = trace.snapshot(now=10.23)
    print_timeline(info, first, last, 2.)
    output = capsys.readouterr().out
    assert '두 호출의 반환 간격 160.00ms' in output
    if old == (10.013,) and new == (10.115,):
      assert 'YUV 준비까지 3.00 → 5.00ms · 준비부터 반환까지 7.00 → 65.00ms' in output
      last['events'][-1]['yuv_ms'] = 70.01
      print_timeline(info, first, last, 2.)
      output = capsys.readouterr().out
    assert 'YUV 준비' not in output


def test_render_bounds_only_for_two_verified_vehicle_pictures(capsys):
  from openpilot.tools.nexo_usb.fe_check import print_timeline
  for mode, bounds in [
    ('waiting_data', (10.01, 10.16, 10.17)), ('vehicle', (10.01, 10.16, 10.16)), ('vehicle', None),
    ('vehicle', (9.99, 10.16, 10.17)), ('vehicle', (10.15, 10.12, 10.17)), ('vehicle', (True, 10.16, 10.17)),
    ('vehicle', (10.01, 10.16, 10.17)),
  ]:
    trace = HudPipelineTrace()
    trace.panel(now=10.04, mode='vehicle', marks=(10., 10.03), render_bounds=(9.91, 9.99, 10.))
    first = trace.snapshot(now=10.05)
    trace.panel(now=10.2004, mode=mode, marks=(10.17, 10.19), render_bounds=bounds)
    last = trace.snapshot(now=10.23)
    info = dict(gaps=(1, 5.), expired=(0, 5.), window=(9., 11.))
    print_timeline(info, first, last, 2.)
    output = capsys.readouterr().out
    assert '캡처 170.00ms · 인코더 출력 160.00ms · 패널 쓰기 완료 160.40ms' in output
    if mode == 'vehicle' and bounds == (10.01, 10.16, 10.17):
      assert '렌더 시작 간격 100.00ms · 입력 조회 포함 렌더 80.00 → 150.00ms · 재확인 10.00 → 10.00ms' in output
      event = next(e for e in last['events'] if e['kind'] == 'panel_write_gap')
      event['render_start_gap_ms'] = 91.
      print_timeline(info, first, last, 2.)
      assert '렌더 시작 간격' not in capsys.readouterr().out
      # Even a consistent pair cannot establish freshness at the rounded 500 ms boundary.
      event.update(render_start_gap_ms=510., previous_render_ms=490.)
      print_timeline(info, first, last, 2.)
      output = capsys.readouterr().out
    assert '렌더 시작 간격' not in output
