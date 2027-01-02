"""Bounded, read-only timing evidence for Jetson HUD blackouts.

Jetson monotonic times identify frames within a boot. Wall timestamps support
comparison to an observed blink. No frame pixels or camera content are stored.
"""
from collections import deque
import math
import threading
import time


def _safe_number(value):
  return round(float(value), 4) if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) else None


class HudPipelineTrace:
  def __init__(self, max_events=48, panel_gap_threshold_s=.15):
    # A 10 FPS panel should receive an AU about every 100ms. The old 400ms
    # alarm missed the 100-300ms blackouts reported on 2026-11-06. This is
    # instrumentation only: no timeout/restart, encoder or USB writes change.
    self._lock = threading.Lock()
    self._events = deque(maxlen=max_events)
    self._panel_gap_threshold_s = panel_gap_threshold_s
    self._mode = None
    self._reason = None
    self._last_panel = None
    self._panel_marks = None
    self._panel_render = None
    self._panel_mode = None
    self._last_encoded = None
    self._last_input = None
    self._completed_writes = 0
    self._vehicle_writes = 0
    self._over_50ms = self._over_100ms = 0
    self._panel_gap_count = 0
    self._panel_gap_max_s = 0.
    self._encoder_expired_count = 0
    self._last_encoder_expired = None
    self._last_vehicle_write = None
    self._last_gap = None
    self._encoder_sent_count = 0
    self._waiting_started = None
    self._waiting_episodes = 0
    self._waiting_total_s = 0.
    self._waiting_max_s = 0.
    self._waiting_short_count = 0
    self._waiting_short_max_s = 0.
    self._gear_missing_count = 0
    self._gear_missing_started = None
    self._gear_missing_max_s = 0.
    self._gear_scene_changes = 0
    self._wall_offset = None
    self._clock_generation = 0

  def _event(self, now, kind, **details):
    wall = time.time()  # noqa: TID251 - record wall clock steps against the monotonic interval
    offset = wall - now
    if self._wall_offset is not None and abs(offset - self._wall_offset) > 30:
      self._clock_generation += 1
      self._events.append({'at_mono': round(now, 4), 'jetson_unix': wall, 'kind': 'wall_clock_step',
                           'delta_s': round(offset - self._wall_offset, 3), 'clock_generation': self._clock_generation})
    self._wall_offset = offset
    event = {'at_mono': round(now, 4), 'jetson_unix': wall, 'kind': kind, 'clock_generation': self._clock_generation}
    for key, value in details.items():
      if isinstance(value, str):
        event[key] = value[:64]
      else:
        number = _safe_number(value)
        if number is not None:
          event[key] = number
    self._events.append(event)

  def event(self, kind, *, now=None, **details):
    now = time.monotonic() if now is None else now
    with self._lock:
      if kind == 'gear_input':
        if details.get('reason') == 'gear_unavailable' and self._gear_missing_started is None:
          self._gear_missing_started = now
          self._gear_missing_count += 1
        elif details.get('reason') != 'gear_unavailable' and self._gear_missing_started is not None:
          self._gear_missing_max_s = max(self._gear_missing_max_s, max(0., now - self._gear_missing_started))
          self._gear_missing_started = None
      elif kind == 'gear_scene':
        self._gear_scene_changes += 1
      self._event(now, kind, **details)

  def input(self, mode, *, reason=None, age_s=None, now=None):
    now = time.monotonic() if now is None else now
    reason = reason if mode == 'waiting_data' else None
    with self._lock:
      self._last_input = now
      if self._mode != 'waiting_data' and mode == 'waiting_data':
        self._waiting_started = now
        self._waiting_episodes += 1
      elif self._mode == 'waiting_data' and mode != 'waiting_data':
        if self._waiting_started is not None and now >= self._waiting_started:
          duration = now - self._waiting_started
          self._waiting_total_s += duration
          self._waiting_max_s = max(self._waiting_max_s, duration)
          if duration < .2:
            self._waiting_short_count += 1
            self._waiting_short_max_s = max(self._waiting_short_max_s, duration)
          self._event(now, 'waiting_end', duration_s=duration)
        self._waiting_started = None
      if (mode, reason) != (self._mode, self._reason):
        self._mode, self._reason = mode, reason
        self._event(now, 'input_mode', mode=mode, reason=reason or '', source_age_s=age_s)

  def encoded(self, *, expired, mode, lease_remaining_s=None, wait_ms=None, source_age_ms=None, render_ms=None, now=None):
    now = time.monotonic() if now is None else now
    with self._lock:
      if expired:
        self._encoder_expired_count += 1
        self._last_encoder_expired = now
        self._event(now, 'encoder_expired', mode=mode, lease_remaining_s=lease_remaining_s, wait_ms=wait_ms,
                    source_age_ms=source_age_ms, render_ms=render_ms)
      else:
        self._encoder_sent_count += 1
        self._last_encoded = now

  def panel(self, *, now=None, mode=None, reason=None, marks=None, render_bounds=None):
    now = time.monotonic() if now is None else now
    if not (isinstance(marks, tuple) and len(marks) in (2, 4, 5) and all(type(t) in (int, float) for t in marks)
            and 0 <= marks[0] <= marks[1] <= now):
      marks = None
    if not (marks and mode == 'vehicle' and isinstance(render_bounds, tuple) and len(render_bounds) == 3
            and all(type(t) in (int, float) for t in render_bounds)
            and 0 <= render_bounds[0] <= render_bounds[1] <= render_bounds[2] == marks[0] < render_bounds[0] + .5):
      render_bounds = None
    with self._lock:
      if self._last_panel is not None:
        gap = now - self._last_panel
        # Count only final chunks. Keep the existing 150 ms alert independent.
        ns = round(gap * 1e9)
        self._over_50ms += int(ns > 50_000_000)
        self._over_100ms += int(ns > 100_000_000)
        if ns > round(self._panel_gap_threshold_s * 1e9):
          self._panel_gap_count += 1
          self._panel_gap_max_s = max(self._panel_gap_max_s, gap)
          self._last_gap = {'start_mono': self._last_panel, 'end_mono': now, 'duration_s': round(gap, 4),
                            'evidence': 'completed_frame_gap', 'physical_hud_verified': False}
          # Compare the same pair of completed frames at three boundaries.
          # A longer interval at one boundary does not identify a CPU/USB cause.
          stages = {}
          if self._panel_marks and marks:
            capture, ready = (a - b for a, b in zip(marks[:2], self._panel_marks[:2], strict=True))
            if min(capture, ready) > 0:
              stages = {'capture_gap_ms': capture * 1000, 'encoded_gap_ms': ready * 1000}
              # The producer may already be drawing another picture when this one finishes.
              # Only compare capture-matched FIFO timestamps, never the latest renderer status.
              prev = self._panel_render
              if prev and render_bounds and prev[2] <= render_bounds[0]:
                start, end, checked = render_bounds
                stages.update(render_start_gap_ms=(start - prev[0]) * 1000,
                              previous_render_ms=(prev[1] - prev[0]) * 1000, render_ms=(end - start) * 1000,
                              previous_check_ms=(prev[2] - prev[1]) * 1000, check_ms=(checked - end) * 1000)
              # Submission covers the caller's time inside submit_rgba.
              # Do not attribute scheduler delays to the codec or to USB.
              previous = self._panel_marks
              if (min(len(previous), len(marks)) >= 4 and previous[0] <= previous[2] <= previous[3] <= previous[1]
                  and marks[0] <= marks[2] <= marks[3] <= marks[1] and previous[3] <= marks[2] and previous[3] < marks[3]):
                stages.update(previous_submit_ms=(previous[3] - previous[2]) * 1000,
                              submit_ms=(marks[3] - marks[2]) * 1000, submit_gap_ms=(marks[3] - previous[3]) * 1000)
                if (len(previous) == len(marks) == 5 and previous[2] <= previous[4] <= previous[3]
                    and marks[2] <= marks[4] <= marks[3]):
                  stages.update(previous_yuv_ms=(previous[4] - previous[2]) * 1000, yuv_ms=(marks[4] - marks[2]) * 1000)
          self._event(now, 'panel_write_gap', duration_s=gap, mode=mode, **stages)
      if mode is not None and (mode, reason) != self._panel_mode:
        self._panel_mode = (mode, reason)
        self._event(now, 'panel_content_changed', mode=mode, reason=reason or '')
      self._completed_writes += 1
      if mode == 'vehicle':
        self._vehicle_writes += 1
        self._last_vehicle_write = now
      self._last_panel = now
      self._panel_marks = marks
      self._panel_render = render_bounds

  def snapshot(self, *, now=None):
    now = time.monotonic() if now is None else now
    with self._lock:
      def age(timestamp):
        return max(0., now - timestamp) if timestamp is not None else None
      return {
        'version': 2,
        'updated': now,
        'input_mode': self._mode,
        'input_reason': self._reason,
        'input_age_s': _safe_number(age(self._last_input)),
        'encoded_age_s': _safe_number(age(self._last_encoded)),
        'panel_write_age_s': _safe_number(age(self._last_panel)),
        'completed_writes': self._completed_writes,
        'vehicle_writes': self._vehicle_writes,
        'last_write_mono': self._last_panel,
        'panel_interval_over_50ms': self._over_50ms,
        'panel_interval_over_100ms': self._over_100ms,
        'panel_gap_count': self._panel_gap_count,
        'panel_gap_threshold_s': self._panel_gap_threshold_s,
        'panel_gap_max_s': _safe_number(self._panel_gap_max_s),
        'encoder_sent_count': self._encoder_sent_count,
        'encoder_expired_count': self._encoder_expired_count,
        'encoder_last_expiry_age_s': _safe_number(age(self._last_encoder_expired)),
        'last_vehicle_write_mono': self._last_vehicle_write,
        'last_gap': self._last_gap,
        'waiting_episodes': self._waiting_episodes,
        'waiting_completed_total_s': _safe_number(self._waiting_total_s),
        'waiting_max_s': _safe_number(self._waiting_max_s),
        'waiting_short_count': self._waiting_short_count,
        'waiting_short_max_s': _safe_number(self._waiting_short_max_s),
        'gear_missing_count': self._gear_missing_count,
        'gear_missing_max_s': _safe_number(self._gear_missing_max_s),
        'gear_scene_changes': self._gear_scene_changes,
        'clock_generation': self._clock_generation,
        'events': list(self._events),
      }


HUD_TRACE = HudPipelineTrace()
