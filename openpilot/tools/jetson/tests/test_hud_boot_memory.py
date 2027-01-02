"""Synthetic FE startup evidence only. Never treat cgroup charges as free RAM."""
import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson import hud, hud_memory, manage, performance_history as history
from openpilot.tools.nexo_usb import fe_check as check


@pytest.mark.parametrize('hidden,width,height,expected', [
  (True, 1920, 480, (32, 32)), (False, 1920, 480, (1920, 480)),
  (True, 1920, 462, (1920, 462)), (True, 800, 480, (800, 480)),
])
def test_hidden_window_never_resizes_capture_targets(hidden, width, height, expected):
  calls = []
  def init(w, h, title):
    assert rl.init_window is init
    calls.append((w, h))
  rl = NS(init_window=init)
  renderer = NS(width=width, height=height)
  def start(obj, hidden):
    rl.init_window(obj.width, obj.height, 'HUD')
    return obj.width, obj.height
  wrapped = hud.trim_after_assets(start, rl)
  assert wrapped(renderer, hidden=hidden) == (width, height)
  assert calls == [expected] and rl.init_window is init


def test_hidden_window_failure_restores_api():
  def init(*args):
    pytest.fail('must not initialize')
  rl = NS(init_window=init)
  def fail(renderer, hidden):
    raise ValueError('open')
  with pytest.raises(ValueError, match='open'):
    hud.trim_after_assets(fail, rl)(None, hidden=True)
  assert rl.init_window is init


@pytest.mark.parametrize('font', [{}, dict(start_font_r8=1, start_font_rows=2048, start_font_copy_ms=84.281),
                                  dict(start_font_r8=0, start_font_copy_ms=.1)])
def test_font_milliseconds_never_replace_scheduler_interval(monkeypatch, font):
  ticks = iter([1., 1.25, 1.25, 1.25])
  counters = iter([{('nexo-hud-renderer', 88): (0, 0)}, {('nexo-hud-renderer', 88): (25000000, 5000000)}])
  monkeypatch.setattr(manage, 'time', NS(monotonic=lambda: next(ticks), sleep=lambda _: None))
  for name in ('_main_pids', '_cpu_counters', '_proc_memory', 'read_hud_trace', 'control_state',
               '_gpu_evidence', '_power_mode', '_meminfo'):
    monkeypatch.setattr(manage, name, lambda *_: {})
  monkeypatch.setattr(manage, '_python_gc', lambda: dict(available=True, pid=88))
  monkeypatch.setattr(manage, '_thread_counters', lambda _: next(counters))
  monkeypatch.setattr(manage, 'record', lambda _: dict(updated=1., pid=88, **font))
  perf = manage.performance_sample({}, None, interval=.25)['performance']
  thread, = perf['server_scheduler_threads']
  assert perf['interval_s'] == thread['interval_s'] == .25
  assert thread['cpu_pct_one_core'] == 10. and thread['runqueue_wait_ms'] == 5.
  assert perf['hud_pipeline'] == font


@pytest.mark.parametrize('unified', [True, False])
def test_service_charges_span_missing_pid_at_startup(monkeypatch, tmp_path, capsys, unified):
  if unified:
    (tmp_path/'cgroup.controllers').touch()
  parent = tmp_path/('' if unified else 'memory')/'system.slice'
  metric = 'anon' if unified else 'total_rss'
  monkeypatch.setattr(history, 'service_counters', lambda: hud_memory.service_counters(tmp_path))
  samples = []
  for i, (t, ram) in enumerate(((31.242, 6872.9), (36.243, 6576.6))):
    for suffix in ('-hud', '-boot-display', '-xorg', ''):
      path = parent/f'carrot-jetlink{suffix}.service'
      path.mkdir(parents=True, exist_ok=True)
      amount = (20 + (100*i if suffix == '-hud' else 0)) << 20
      (path/'memory.stat').write_text(f'{metric} {amount}\nother 123\n')
    perf = dict(sample_monotonic=t, memory=dict(memavailable_kb=round(ram*1024), anonpages_kb=(350+i*99)<<10))
    monkeypatch.setattr(history, 'time', NS(monotonic=lambda t=t: t+.03))
    row = history.compact(dict(performance=perf), unix_now=1000+i*5)
    row.update(history._service_fields(perf))
    samples.append(row)
    monkeypatch.setattr(history, 'time', NS(monotonic=lambda t=t: t+.3))
    assert not history._service_fields(perf)
  path = tmp_path/'history.json'
  path.write_text(json.dumps(dict(updated=manage.time.monotonic(), schema_version=1, read_only=True, samples=samples)))
  info = check.history_summary(manage.read_performance_history(path), .1)
  check.print_history(info)
  text = capsys.readouterr().out
  assert f'HUD 전체 {metric} 20.0 → 120.0 (+100.0)' in text and '감소 296.3 MiB' in text
  assert '시스템 AnonPages' in text and '렌더러 PSS' not in text and '원인 미확인' in text
  assert info['tail'] == 0
  assert path.stat().st_size * 24 < 65536


@pytest.mark.parametrize('unified', [True, False])
@pytest.mark.parametrize('readings', [
  (), ('invalid',), ('1048576', '315621376'), ('315621376', '1048576'),
  ('1048576', 'invalid'), ('invalid', '1048576'), ('1048576',) * 3,
])
def test_ambiguous_service_charge_omitted_without_losing_other_fields(tmp_path, unified, readings):
  if unified:
    (tmp_path/'cgroup.controllers').touch()
  parent = tmp_path/('' if unified else 'memory')/'system.slice'
  metric, file_key = ('anon', 'file') if unified else ('total_rss', 'total_cache')
  for unit in ('carrot-jetlink-hud', 'carrot-jetlink'):
    folder = parent/f'{unit}.service'
    folder.mkdir(parents=True)
    values = readings if unit.endswith('-hud') else ('1048576',)
    (folder/'memory.stat').write_text(f'{file_key} 4096\n' + ''.join(f'{metric} {v}\n' for v in values))
  assert hud_memory.service_memory(tmp_path)['carrot-jetlink-hud'] == {file_key: 4}
  assert hud_memory.service_counters(tmp_path) == {f'link_{metric}_kb': 1024}


@pytest.mark.parametrize('bad', [None, True, 'SECRET', -1, 16*1024**2+1])
def test_never_infer_unknown_service_charges(bad):
  assert not check.service_pairs([dict(hud_anon_kb=10, xorg_anon_kb=100, anonpages_kb=bad),
                                 dict(hud_anon_kb=bad, xorg_total_rss_kb=100, anonpages_kb=20)])


def test_renderer_start_summary_survives_short_history(monkeypatch, capsys):
  monkeypatch.setattr(hud, '_STARTUP', {})
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(start_font_rows=2048, start_font_r8=1, start_font_copy_ms=83.6))
  points = iter([(31., 50, 60, 7000000), (32., 80, 95, 6999900), (34., 122, 123, 6900000), (35., 120, 123, 6900002)])
  monkeypatch.setattr(hud, '_startup_memory', lambda: next(points))
  monkeypatch.setattr(hud, 'time', NS(monotonic=lambda: 31. if not hud._STARTUP else 35.))
  monkeypatch.setattr(hud_memory, 'service_counters', lambda: dict(hud_anon_kb=2048))
  hud._startup_point('imports')
  start = hud.trim_after_assets(lambda renderer: True)
  assert start(None) and start(None)
  trace = json.loads(json.dumps(dict(updated=310., startup_memory=hud._STARTUP)))
  pid = hud._STARTUP['pid']
  check.print_renderer_start(trace, ('boot', 1, pid+1))
  assert not capsys.readouterr().out
  check.print_renderer_start(trace, ('boot', 1, pid))
  text = capsys.readouterr().out
  assert '31.000~35.000' in text and 'HUD 전체 anon' in text and '64 → 16MiB' in text
  assert '32.000~34.000' in text and '확정하지 않습니다' in text


@pytest.mark.parametrize('profile', [False, True])
def test_capture_stages_bounded_before_encoder_and_do_not_renew_input(monkeypatch, tmp_path, profile, capsys):
  clock, samples = [35.], []
  renderer = NS(profile_enabled=profile, profile_samples=lambda: samples, clear_profile_samples=samples.clear,
                set_profile_enabled=lambda flag: setattr(renderer, 'profile_enabled', flag))
  info = dict(pid=99, imports=dict(memory=[31., 1, 2, 6500000]), ready=dict(memory=[34., 3, 4, 6100000]))
  monkeypatch.setattr(hud, '_STARTUP', info)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'time', NS(monotonic=lambda: clock[0]))
  monkeypatch.setattr(hud, 'read_snapshot', lambda: dict(session='a', updated=clock[0]))

  @contextmanager
  def capture(ui):
    if ui.profile_enabled:
      samples.extend([('render_to_image.draw_to_target', 12.25), ('render_to_image.gpu_upload_transform', 3.),
                      ('unrelated', 2.)])
    clock[0] += delay
    yield b'vehicle', 80, 32

  render = hud.guarded_capture(capture)
  for delay in (.51, .04, .06):
    with render(renderer) as (pixels, _, _):
      assert (pixels == b'vehicle') is (delay < .5)
      bounds = hud.RENDER_TIMING['render_bounds']
      if delay < .5:
        assert bounds[1:] == (clock[0], clock[0]) and bounds[1] - bounds[0] == pytest.approx(delay)
      else:
        assert bounds is None
      clock[0] += .3
    assert renderer.profile_enabled is profile
  if profile:
    assert len(samples) == 9 and 'captures' not in info
    return
  assert not samples
  assert [r['elapsed_ms'] for r in info['captures']] == [510., 40.]
  assert all(r['stages'] == {'draw': 12.25, 'rotate': 3.} for r in info['captures'])
  capsys.readouterr()
  trace = dict(updated=37., startup_memory=info)
  check.print_renderer_start(trace, ('boot', 1, 99))
  text = capsys.readouterr().out
  assert '#1 510.00ms' in text and '#2 40.00ms' in text and '회전 3.00' in text
  info['captures'][0]['at'] = 38.
  check.print_renderer_start(trace, ('boot', 1, 99))
  assert '초기 캡처' not in capsys.readouterr().out


def test_capture_exception_restores_profile_state():
  samples = []
  renderer = NS(profile_enabled=False, profile_samples=lambda: samples, clear_profile_samples=samples.clear,
                set_profile_enabled=lambda flag: setattr(renderer, 'profile_enabled', flag))

  @contextmanager
  def fail():
    samples.append(('aborted', 1.))
    raise RuntimeError('capture failed')
    yield

  with pytest.raises(RuntimeError, match='capture failed'), hud._first_capture(renderer, fail(), 1):
    pass
  assert renderer.profile_enabled is False and not samples


def test_parked_observation_existing_image_no_helper_upgrade(tmp_path, monkeypatch, capsys):
  from openpilot.tools.jetson import fe_study
  from openpilot.tools.nexo_usb import fe_bench
  base = tmp_path/'groups'
  group = base/'system.slice/carrot-jetlink-hud.service'
  group.mkdir(parents=True)
  (base/'cgroup.controllers').touch()
  (group/'cgroup.procs').write_text('17 18 19')
  cmds = (b'python\0-m\0openpilot.tools.jetson.hud', b'python\0-m\0openpilot.tools.jetson.hud\0--renderer-child', b'ffmpeg')
  for pid, (cmd, birth) in enumerate(zip(cmds, (1530, 3240, 3720), strict=True), 17):
    directory = tmp_path/str(pid)
    directory.mkdir()
    (directory/'stat').write_bytes(str(pid).encode() + b' (x) y) S ' + b'0 '*18 + str(birth).encode() + b' 2')
    (directory/'cmdline').write_bytes(cmd + b'\0SECRET')
    (directory/'smaps_rollup').write_text('Pss: 9 kB\n')
  monkeypatch.setattr(hud_memory, 'os', NS(sysconf=lambda _: 100))
  monkeypatch.setattr(hud_memory, 'time', NS(monotonic=lambda: 116., CLOCK_BOOTTIME=7, clock_gettime=lambda _: 116.001))
  roles = fe_study.hud_memory(lambda: True, base, tmp_path)
  starts = {role: row['start_bounds_s'] for role, row in roles.items()}
  data = [dict(jetson_mono_s=t, memavailable_kb=round(m*1024)) for t, m in
          ((31.242, 6872.9), (36.243, 6576.6), (116.248, 6557))]
  crossing = hud_memory.boot_crossing(data, 117.)
  fe_bench.show_boot_interval(dict(boot_crossing=crossing, hud_start_s=starts))
  text = capsys.readouterr().out
  assert '296.3MiB 감소' in text and '관리 현재 프로세스 시작 15.299~15.310초 · 구간 이전' in text
  assert '렌더러 현재 프로세스 시작 32.399~32.410초 · 구간 안' in text
  assert '인코더 현재 프로세스 시작 37.199~37.210초 · 구간 이후' in text
  assert 'SECRET' not in text
  ticks = iter([1540, 1541])
  monkeypatch.setattr(fe_study, 'start_ticks', lambda _: next(ticks))
  assert not fe_study.hud_memory(lambda: True, base, tmp_path)


@pytest.mark.parametrize('fault', ['gap', 'stale', 'future', 'bool', 'missing', 'order', 'later'])
def test_no_unsupported_crossing(fault):
  a = dict(jetson_mono_s=30, memavailable_kb=6800*1024)
  b = dict(jetson_mono_s=35, memavailable_kb=6550*1024)
  now = 36
  if fault == 'gap':
    a['jetson_mono_s'] = 24
  elif fault == 'stale':
    now = 55
  elif fault == 'future':
    now = 34
  elif fault == 'bool':
    b['memavailable_kb'] = True
  elif fault == 'missing':
    del a['memavailable_kb']
  elif fault == 'order':
    b['jetson_mono_s'] = 30
  else:
    a['jetson_mono_s'], b['jetson_mono_s'], now = 89, 91, 92
  assert hud_memory.boot_crossing([a, b], now) is None


def test_suspended_system_and_ambiguous_boundary(monkeypatch, capsys):
  from openpilot.tools.nexo_usb import fe_bench
  monkeypatch.setattr(hud_memory, 'time', NS(monotonic=lambda: 45., CLOCK_BOOTTIME=7, clock_gettime=lambda _: 46.))
  assert hud_memory.start_bounds(3010) is None
  fe_bench.show_boot_interval(dict(boot_crossing=[30, 35, 6800*1024, 6550*1024],
                                   hud_start_s={'renderer': [29.995, 30.005], 'encoder': [False, .1]}))
  text = capsys.readouterr().out
  assert '경계 미확인' in text and '인코더 시작 시각 미확인' in text


@pytest.mark.parametrize('failure', [False, True])
def test_import_garbage_released_before_first_hidden_gl_window_only(monkeypatch, failure):
  import gc
  from openpilot.tools.jetson import nexo_n16_parser_memory as allocator
  calls = []

  def trim():
    calls.append('trim')
    if failure:
      raise OSError

  monkeypatch.setattr(gc, 'collect', lambda: calls.append('collect'))
  monkeypatch.setattr(allocator, 'trim_glibc_heap', trim)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  rl = NS(init_window=lambda *args: calls.append('open'))
  start = hud.trim_after_assets(lambda obj, hidden: rl.init_window(1920, 480, 'HUD'), rl)
  for _ in range(2):
    start(NS(width=1920, height=480), hidden=True)
  assert calls == ['collect', 'trim', 'open', 'trim', 'open']


@pytest.mark.parametrize('case', ['normal', 'absent', 'foreign', 'instance', 'wrong_size', 'loaded'])
def test_first_follow_icon_load_keeps_original_fallback(monkeypatch, case):
  import hashlib
  from pathlib import Path
  from openpilot.tools.jetson import hud_font
  calls = []

  class Renderer:
    width = 1920
    height = 480
    _follow_vehicle_texture = None

    def _load_follow_vehicle_texture(self):
      calls.append('load')
      if case != 'absent':
        self._follow_vehicle_texture = 'asset'

    def _draw_follow_vehicle_icon(self, x, y):
      calls.append((x, y))
      return self._follow_vehicle_texture or 'fallback'

  r = Renderer()
  if case != 'foreign':
    monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  if case == 'instance':
    r._draw_follow_vehicle_icon = lambda x, y: 'other'
  if case == 'wrong_size':
    r.width = 1440
  if case == 'loaded':
    r._follow_vehicle_texture = 'asset'
  previous = vars(r).copy()
  hud._defer_follow_icon(r)
  if case not in ('normal', 'absent'):
    assert vars(r) == previous
    return
  r._load_follow_vehicle_texture()
  assert not calls and r._follow_vehicle_texture is None
  assert r._draw_follow_vehicle_icon(x=1, y=2) == ('fallback' if case == 'absent' else 'asset')
  assert r._draw_follow_vehicle_icon(3, 4) == ('fallback' if case == 'absent' else 'asset')
  assert calls == ['load', (1, 2), (3, 4)]
  assert '_load_follow_vehicle_texture' not in vars(r) and '_draw_follow_vehicle_icon' not in vars(r)


@pytest.mark.parametrize('failure', ['none', 'missing', 'depth', 'triangle', 'icon', 'flush'])
def test_private_draw_preparation_balances_modes_without_a_frame(failure):
  events = []
  def record(name):
    def action(*args):
      events.append(name)
      if failure == name:
        raise RuntimeError(name)
    return action

  target = NS(depth=NS(id=0 if failure == 'depth' else 4))
  wheel = None if failure == 'missing' else NS(id=3, width=128, height=128)
  r = NS(_capture_target=target, _lfa_active_texture=wheel, _font=NS(texture=NS(id=8)))
  def tuple_args(*args):
    return args

  rl = NS(Camera3D=tuple_args, Vector3=tuple_args, Vector2=tuple_args, Rectangle=tuple_args, WHITE=1, BLANK=0,
          begin_texture_mode=record('target'), end_texture_mode=record('end'), clear_background=record('clear'),
          begin_mode_3d=record('3d'), end_mode_3d=record('2d'), draw_triangle_3d=record('triangle'),
          draw_rectangle_rounded=record('rect'), draw_texture_rec=record('text'), draw_texture_pro=record('icon'),
          rl_draw_render_batch_active=record('flush'))
  base = ['target', 'clear', '3d', 'triangle', '2d', 'rect', 'text', 'icon', 'flush', 'clear', 'end']
  if failure in ('none', 'missing', 'depth'):
    hud._prepare_draws(r, rl)
    assert events == (base if failure == 'none' else [])
  else:
    with pytest.raises(RuntimeError, match=failure):
      hud._prepare_draws(r, rl)
    if failure == 'triangle':
      del base[5:8]
    if failure == 'flush':
      del base[-2]
    assert events == base


@pytest.mark.parametrize('unified', [True, False])
@pytest.mark.parametrize('latency_ms', [4, 7])
def test_short_boot_observation_reads_only_reported_groups(tmp_path, monkeypatch, unified, latency_ms):
  from openpilot.tools.jetson import nexo_n16_diagnostics
  if unified:
    (tmp_path/'cgroup.controllers').touch()
  parent = tmp_path/('' if unified else 'memory')/'system.slice'
  metric = 'anon' if unified else 'total_rss'
  for unit in ('carrot-jetlink-hud', 'nexo-jetson-hud'):
    (parent/f'{unit}.service').mkdir(parents=True)
    (parent/f'{unit}.service/memory.stat').write_text(f'{metric} 1048576\n')

  clock, calls, processes = [36.], [], []
  path_type = type(tmp_path)
  opened = path_type.open

  def read(path, *args, **kwargs):
    if path.name == 'memory.stat':
      calls.append(path.parent.name)
      clock[0] += latency_ms/1000
    return opened(path, *args, **kwargs)

  monkeypatch.setattr(path_type, 'open', read)
  monkeypatch.setattr(history, 'time', NS(monotonic=lambda: clock[0]))
  monkeypatch.setattr(nexo_n16_diagnostics, 'meminfo_bytes', lambda fields: {
    'MemAvailable_bytes': 6552 << 20, 'AnonPages_bytes': 441 << 20})
  monkeypatch.setattr(history, 'service_counters', lambda: hud_memory.service_counters(tmp_path))
  monkeypatch.setattr(history, 'boot_processes', lambda: processes.append(1) or {})
  previous = dict(jetson_mono_s=35.5, memavailable_kb=6853*1024)
  pair, current = history._observe_boot(None, previous, [])
  assert len(calls) == 4 and all(unit.startswith('carrot-jetlink') for unit in calls)
  if latency_ms == 4:
    assert pair == [previous, current] and current['hud_' + metric + '_kb'] == 1024 and processes == [1]
  else:
    assert pair is current is None and not processes
  # The explicit resource snapshot still includes the older service names.
  assert hud_memory.service_memory(tmp_path)['nexo-jetson-hud'] == {metric: 1024}


@pytest.mark.parametrize('pause,age,aligned', [
  (.149, 1.999, True), (.15, 2., True), (.25, 2.1, True),
  (.25001, 2.1, False), (.4, 2.25, False), (.4, None, False),
])
def test_boot_trace_and_renderer_at_ram_sample(monkeypatch, tmp_path, pause, age, aligned):
  # Read a real trace file on a synthetic Jetson clock before a slow power query.
  clock = [35.75]
  def delay(seconds):
    clock[0] += seconds

  def power():
    delay(pause)
    return {}

  path = tmp_path/'trace.json'
  path.write_text(json.dumps(dict(updated=34.15 if age is not None else 36.1, panel_gap_count=1)))
  read = manage.read_hud_trace
  monkeypatch.setattr(manage, 'time', NS(monotonic=lambda: clock[0], sleep=delay))
  monkeypatch.setattr(manage, 'read_hud_trace', lambda: read(path))
  for name in ('_cpu_counters', '_thread_counters', 'control_state', '_gpu_evidence', 'record'):
    monkeypatch.setattr(manage, name, lambda *_: {})
  monkeypatch.setattr(manage, '_main_pids', lambda _: {'carrot-jetlink.service': 77})
  monkeypatch.setattr(manage, '_python_gc', lambda: dict(available=True, pid=88, age_s=.5))
  monkeypatch.setattr(manage, '_proc_memory', lambda pid: {'pss_kb': 4200})
  monkeypatch.setattr(manage, '_power_mode', power)
  monkeypatch.setattr(manage, '_meminfo', lambda: dict(memavailable_kb=6552*1024, memtotal_kb=7619*1024))
  result = manage.performance_sample({}, None, interval=.25)
  row = history.compact(result, unix_now=1000.)
  assert row['jetson_mono_s'] == round(36 + pause, 3)
  assert row['memavailable_kb'] == 6552*1024
  assert ('renderer_pss_kb' in row) is aligned
  assert bool(check.memory_point(result, ('boot', 1, 88))) is aligned
  assert result['performance']['processes'][0]['pid'] == 77
  assert row['hud_trace_age_s'] == age
  assert row['panel_gap_count'] == 1
  previous = dict(jetson_mono_s=31., memavailable_kb=6800*1024, hud_trace_age_s=.1, panel_gap_count=0)
  reply = dict(ok=True, history=dict(samples=[previous, row], read_only=True, fresh=True, available=True, age_s=1.))
  info = check.history_summary(reply, .1)
  assert info['crossing'] == (31., row['jetson_mono_s'], 6800*1024, 6552*1024)
  # A fresh counter alone cannot identify the renderer of the preceding sample.
  assert info['gaps'] is None
  if aligned:
    assert row['renderer_pid'] == 88
    previous['renderer_pid'] = 88
  assert bool(check.history_summary(reply, .1)['gaps']) is (age is not None and age < 2)


@pytest.mark.parametrize('width', [462, 464])
@pytest.mark.parametrize('flip', [True, False])
@pytest.mark.parametrize('age,case', [(None, 'missing'), (.5, 'expired'), (.499, 'draw'), (.497, 'live'),
                                      (.499, 'foreign'), (.499, 'busy'), (.499, 'no_pixel'), (.499, 'resize'),
                                      (.497, 'readback'), (.497, 'session'), (.499, 'error'), (.499, 'disabled')])
def test_expired_scene_avoids_only_private_rotation(monkeypatch, tmp_path, width, flip, age, case):
  import hashlib
  from pathlib import Path
  from openpilot.tools.jetson import hud_font

  clock = [10.]
  source = [None if age is None else dict(updated=10. - age, session='a', hud_ncm_session='b')]
  calls = []
  monkeypatch.setattr(hud, 'RUNTIME', tmp_path)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  monkeypatch.setattr(hud, '_STARTUP', {})
  monkeypatch.setattr(hud, 'time', NS(monotonic=lambda: clock[0]))
  def current(**kw):
    calls.append('check')
    return dict(source[0], hud_ncm_session='c') if case == 'session' else source[0]
  monkeypatch.setattr(hud, 'read_snapshot', current)
  monkeypatch.setattr(hud, '_scene_snapshot', None)
  monkeypatch.setattr(hud, 'HUD_TRACE', NS(input=lambda *args, **kw: None))
  monkeypatch.setattr(hud, 'waiting_frame', lambda w, h, portrait, mirror, offline: (w, h, portrait, mirror, offline))
  monkeypatch.setattr(hud, 'read_fresh', lambda *_: dict(state='retrying'))

  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0' if case == 'disabled' else '1')
  if case != 'foreign':
    monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  def pixel(w, h):
    if case == 'error':
      raise RuntimeError('sync failed')
    return None if case == 'no_pixel' else (w, h)
  rl = NS(begin_texture_mode=calls.append, end_texture_mode=lambda: calls.append('end'),
          rl=NS(rlReadScreenPixels=pixel, MemFree=calls.append, rlGetActiveFramebuffer=lambda: int(case == 'busy')))

  class Renderer:
    width, height = 1920, 480
    _capture_target = 'capture'
    _portrait_upload_target = object()
    _get_portrait_upload_target = hud.portrait_target(lambda *_: calls.append('rotate'), rl)

  @contextmanager
  def capture(renderer, **kw):
    calls.append('scene')
    clock[0] += .002
    renderer._get_portrait_upload_target(kw['output_width'], kw['output_height'])
    calls.append('readback')
    if case == 'readback':
      clock[0] += .002
    yield b'vehicle', width, 1920

  renderer = Renderer()
  render = hud.guarded_capture(capture, lambda: source[0], NS(cancel=lambda: calls.append('cancel')))
  if case == 'resize':
    renderer.width = 1280
  options = dict(portrait_upload=True, flip_x=flip, output_width=width, output_height=1920)
  if case == 'error':
    with pytest.raises(RuntimeError, match='sync failed'), render(renderer, **options):
      pass
    assert not hasattr(renderer, '_fe_portrait_deadline')
    assert calls == ['scene', 'capture', 'end']
    return
  for valid in (case == 'live', True):
    with render(renderer, **options) as frame:
      assert frame == (b'vehicle' if valid else (width, 1920, True, flip, True), width, 1920)
      if not valid and case in ('missing', 'expired', 'draw'):
        assert calls == ['scene', 'capture', (1, 1), 'end', 'cancel']
      else:
        sync = ['capture', 'end'] if not valid and case == 'no_pixel' else []
        checks = ['check'] if valid or case == 'session' else []
        assert calls == ['scene', *sync, 'rotate', 'readback', *checks, 'cancel']
      assert hud.RENDER_TIMING['display_mode'] == ('vehicle' if valid else 'waiting_data')
    assert not hasattr(renderer, '_fe_portrait_deadline')
    calls.clear()
    source[0] = dict(updated=clock[0], session='a', hud_ncm_session='c')


@pytest.mark.parametrize('hidden,version,ready', [
  (True, '5.5.0.4', True), (False, '5.5.0.4', True), (True, 'other', True), (True, '5.5.0.4', False),
])
def test_native_draw_setup_only_once_after_verified_hidden_open(monkeypatch, hidden, version, ready):
  from openpilot.tools.jetson import display_owner
  events = []
  monkeypatch.setitem(hud.sys.modules, 'raylib', NS(__version__=version))
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=True))
  monkeypatch.setattr(hud, '_STARTUP', {})
  monkeypatch.setattr(display_owner, 'bound_panel_heap', lambda size: events.append(size) or ready)
  monkeypatch.setattr(hud, '_install_quad_buffer', lambda *_: events.append('draw'))
  start = hud.trim_after_assets(lambda renderer, hidden: events.append('open'))
  start(None, hidden=hidden)
  start(None, hidden=hidden)
  draw = ['draw'] if ready and hidden and version == '5.5.0.4' else []
  assert events == ['open', 4 << 20, *draw, 'open']


@pytest.mark.parametrize('case', [
  'ready', 'disabled', 'wrong_size', 'custom', 'foreign', 'unsupported', 'failed', 'native', 'no_owner', 'no_heap', 'reverse', 'equal',
])
def test_fe_vehicle_quad_preserves_triangle_order_and_color(monkeypatch, case):
  import hashlib
  from pathlib import Path
  from openpilot.tools.jetson import hud_font
  calls, arrays = [], []

  class Renderer:
    width, height = 1920, 480
    def _draw_quad(self, *args):
      calls.append('native')

  def allocate(name, values):
    assert name == 'struct Vector3[4]'
    arrays.append(values)
    return values

  def triangle(*args):
    calls.append(args)
    if case == 'failed':
      raise RuntimeError('draw failed')

  rl = NS(ffi=NS(new=allocate), rl=NS(DrawTriangle3D=None if case == 'unsupported' else triangle))
  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '0' if case == 'disabled' else '1')
  if case in ('native', 'no_owner', 'no_heap', 'disabled'):
    if case != 'disabled':
      monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
    monkeypatch.setenv('NEXO_PANEL_OWNER', '0' if case == 'no_owner' else '1')
    monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=True, native_frame_heap=case != 'no_heap'))
  from dataclasses import make_dataclass
  vec = make_dataclass('Vec3', ['x', 'y', 'z'], frozen=case in ('reverse', 'equal'), slots=True)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'Vec3', vec)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl', rl)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl_color', lambda color: ('original', color))
  if case != 'foreign':
    monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  r = Renderer()
  if case == 'wrong_size':
    r.width = 1280
  if case == 'custom':
    r._draw_quad = lambda *args: calls.append('custom')
  before = vars(r).copy()
  hud._install_quad_buffer(r, rl)
  if case not in ('ready', 'native', 'failed', 'reverse', 'equal'):
    assert vars(r) == before
    return
  coords = [(-.1, .2, -.3), (.4, .5, .6), (.7, .8, .9), (1., -1., -0.)]
  points = [vec(*c) for c in coords]
  color = (255, 38, 35, 255)
  if case == 'failed':
    with pytest.raises(RuntimeError, match='draw failed'):
      r._draw_quad(*points, color)
    assert len(calls) == 1  # No partial rerender.
    return
  r._draw_quad(*points, color)
  if case == 'equal':
    points = [vec(*c) for c in coords]
  r._draw_quad(*reversed(points), (133, 28, 34, 255))
  assert arrays == ([coords] if case == 'reverse' else [coords, coords[::-1]])
  assert calls == [(pts[0], pts[a], pts[b], ('original', shade))
                   for pts, shade in zip([coords, coords[::-1]], [color, (133, 28, 34, 255)], strict=True)
                   for a, b in [(1, 2), (2, 3)]]
  Renderer()._draw_quad(*points, color)
  assert calls[-1] == 'native'


@pytest.mark.parametrize('case', ['ready', 'missing', 'custom', 'foreign', 'no_memory', 'failed'])
def test_fe_rounded_rect_reuses_geometry_without_changing_outline_or_replaying(monkeypatch, case):
  calls, allocations = [], []

  class Rectangle:
    def __getitem__(self, index):
      assert index == 0
      return self.x, self.y, self.width, self.height

  def allocate(name):
    assert name == 'struct Rectangle *'
    if case == 'no_memory':
      raise MemoryError
    allocations.append(Rectangle())
    return allocations[-1]

  def solid(*args):
    calls.append(args)
    if case == 'failed':
      raise RuntimeError('draw failed')

  class Renderer:
    def _draw_quad(self, *args): pass
    def _rounded_rect(self, *args): calls.append('native')

  obj = Renderer()
  rl = NS(ffi=NS(new=allocate), rl=NS(DrawRectangleRounded=solid, DrawRectangleRoundedLinesEx=solid))
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl_color', lambda color: ('tinted', color))
  if case == 'custom':
    obj._rounded_rect = lambda *args: calls.append('custom')
  if case == 'missing':
    rl.rl.DrawRectangleRoundedLinesEx = None
  if case == 'foreign':
    monkeypatch.setattr(Renderer, '_rounded_rect', None)
  before = obj._rounded_rect
  hud._install_panel_rect(obj, rl, Renderer._draw_quad)
  if case in ('missing', 'custom', 'foreign', 'no_memory'):
    assert not allocations and obj._rounded_rect == before
    return
  fill, edge = (0, 1, 2, 3), (255, 15, 0)
  if case == 'failed':
    with pytest.raises(RuntimeError, match='draw failed'):
      obj._rounded_rect(1., 2., 3., 4., 5., fill, edge)
    assert len(calls) == 1
    return
  obj._rounded_rect(-.5, 3., 10., 25., 2., fill, edge, 1.5)
  obj._rounded_rect(14., 32., 2., .5, 3., fill)
  obj._rounded_rect(1., 2., 3., 4., -1., fill, edge, 0.)
  assert len(allocations) == 1
  assert calls == [
    ((-.5, 3., 10., 25.), .2, 12, ('tinted', fill)),
    ((-.5, 3., 10., 25.), .2, 12, 1.5, ('tinted', edge)),
    ((14., 32., 2., .5), 1., 12, ('tinted', fill)),
    ((1., 2., 3., 4.), 0., 12, ('tinted', fill)),
  ]


@pytest.mark.parametrize('case', ['ready', 'disabled', 'custom', 'foreign', 'switch', 'failed'])
def test_fe_plain_text_uses_one_by_value_position_and_original_layout(monkeypatch, case):
  import hashlib
  from pathlib import Path
  from openpilot.tools.jetson import hud_font

  calls, positions = [], []

  class Position:
    def __getitem__(self, index):
      assert index == 0
      return self.x, self.y

  def allocate(name):
    assert name == 'struct Vector2 *'
    positions.append(Position())
    return positions[-1]

  def raw(*args):
    calls.append(args)
    if case == 'failed':
      raise RuntimeError('draw failed')

  class Renderer:
    width, height = 1920, 480
    _raw_stroked_text_enabled = case != 'disabled'
    _raw_draw_text_ex = staticmethod(raw)

    def _draw_quad(self, *args): pass
    def _draw_text(self, *args): calls.append('native')
    def _font_for_text(self, text): return 'ko' if not text.isascii() else 'latin'
    def _measure_text(self, text, size, spacing, font): return 37., 15.

  rl = NS(ffi=NS(new=allocate), rl=NS(DrawTriangle3D=lambda *args: None, DrawTextEx=raw))
  monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '1')
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl', rl)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl_color', lambda color: ('original', color))
  if case != 'foreign':
    monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  obj = Renderer()
  if case == 'custom':
    obj._draw_text = lambda *args: calls.append('custom')
  hud._install_quad_buffer(obj, rl)
  args = ('경고', 50., 25., 75., (255, 12, 34))
  if case == 'failed':
    with pytest.raises(RuntimeError, match='draw failed'):
      obj._draw_text(*args)
    assert len(calls) == 1
    return
  if case != 'ready':
    obj._raw_stroked_text_enabled = False
    obj._draw_text(*args)
    assert calls == ['custom' if case == 'custom' else 'native']
    assert len(positions) == int(case == 'switch')
    return
  obj._draw_text('', *args[1:])
  for anchor in ('left', 'right', 'center', 'other'):
    obj._draw_text(*args, anchor=anchor)
  obj._draw_text('P', -10., 20., 30., args[-1])
  tint = ('original', args[-1])
  assert len(positions) == 1
  assert calls == [('ko', '경고'.encode(), xy, 75., 1.5, tint) for xy in
                   ((50., 17.5), (13., 17.5), (31.5, 17.5), (50., 25.))] + [('latin', b'P', (-10., 12.5), 30., 1., tint)]


@pytest.mark.parametrize('case', ['clear', 'visible', 'foreign', 'legacy', 'instance', 'failure'])
def test_private_renderer_skips_only_verified_empty_background(monkeypatch, tmp_path, case):
  import hashlib
  from pathlib import Path
  from PIL import Image
  from openpilot.tools.jetson import hud_font
  asset = Path(__file__).resolve().parents[3] / 'selfdrive/assets/images/speed_bg.png'
  with Image.open(asset) as src:
    assert src.size == (307, 115) and src.convert('RGBA').getextrema() == ((0, 0),) * 4
  if case == 'visible':
    data = bytearray(asset.read_bytes())
    data[-1] ^= 1
    asset = tmp_path / 'speed_bg.png'
    asset.write_bytes(data)
  calls = []
  class Renderer:
    width, height = 1920, 480
    _speed_bg_texture = None

    def _draw_speed_panel_bg(self):
      pass

    def _load_icon_texture(self, path, label):
      calls.append(label)
      return label

  def start(obj, hidden):
    obj._speed_bg_texture = obj._load_icon_texture(asset, 'background')
    obj._load_icon_texture(asset.with_name('other.png'), 'other')
    if case == 'failure':
      raise RuntimeError('open failed')

  obj = Renderer()
  if case == 'instance':
    obj._load_icon_texture = lambda _p, label: calls.append(label)
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=case != 'legacy'))
  if case != 'foreign':
    monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  monkeypatch.setitem(Renderer._draw_speed_panel_bg.__globals__, 'SPEED_BG_PATH', asset)
  rl = NS(init_window=lambda *_: None)
  if case == 'failure':
    with pytest.raises(RuntimeError, match='open failed'):
      hud._open_hidden(start, obj, rl, dict(hidden=True))
  else:
    hud._open_hidden(start, obj, rl, dict(hidden=True))
  assert calls == (['other'] if case in ('clear', 'failure') else ['background', 'other'])
  assert ('_load_icon_texture' in vars(obj)) == (case == 'instance')
  obj._load_icon_texture(asset, 'restored')
  assert calls[-1] == 'restored'


@pytest.mark.parametrize('case', ['native', 'trial', 'in_use', 'custom', 'overridden', 'foreign'])
def test_strip_cache_bounds_only_idle_native_renderer(monkeypatch, case):
  from collections import OrderedDict
  import hashlib
  from pathlib import Path
  from openpilot.tools.jetson import hud_font

  class Renderer:
    width, height = 1920, 480
    def _draw_quad(self, *args): pass
    def _triangle_strip_points_for(self, *args): pass

  renderer = Renderer()
  original = {} if case == 'custom' else OrderedDict()
  renderer._triangle_strip_point_cache = original
  if case == 'in_use':
    original[99] = 'active'
  if case == 'overridden':
    renderer._triangle_strip_points_for = lambda *a: None
  rl = NS(rl=NS(DrawTriangle3D=lambda *_: None), ffi=NS(new=lambda *_: None))
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl', rl)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl_color', lambda c: c)
  monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', '' if case == 'foreign' else hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=True, native_frame_heap=True))
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  if case == 'trial':
    monkeypatch.setenv('NEXO_FE_HUD_RENDERER_TRIAL', '1')
  hud._install_quad_buffer(renderer, rl)
  cache = renderer._triangle_strip_point_cache
  if case != 'native':
    assert cache is original
    return
  for i in range(64):
    cache[i] = object()
  active = cache.get(0)
  cache.move_to_end(0)
  cache[64] = object()
  assert len(cache) == 64 and cache.get(0) is active and 1 not in cache
  assert not original and list(cache)[-2:] == [0, 64]


@pytest.mark.parametrize('case', ['native', 'no_raw', 'override', 'moved', 'short'])
def test_fe_panel_strip_points_survive_until_native_draw(monkeypatch, case):
  events = []
  points = object()
  class Renderer:
    def _draw_quad(self):
      pass

    def _draw_strip(self, mesh):
      events.append('original')

    def _triangle_strip_points_for(self, mesh, n):
      events.append(('pack', n))
      return points, n * 2

  renderer = Renderer()
  if case == 'override':
    renderer._draw_strip = lambda mesh: events.append('override')
  mesh = NS(left=[1, 2, 3], right=[4] if case == 'short' else [4, 5], color=9, x_offset_m=.25 if case == 'moved' else 0.)
  monkeypatch.setitem(Renderer._draw_quad.__globals__, 'rl_color', lambda value: value + 1)
  def raw(*args):
    events.append(args)
  hud._install_panel_strips(renderer, NS(rl=NS(DrawTriangleStrip3D=None if case == 'no_raw' else raw)), Renderer._draw_quad)
  renderer._draw_strip(mesh)
  if case == 'native':
    assert events == [('pack', 2), (points, 4, 10)]
  elif case == 'short':
    assert not events
  else:
    assert events == ['override' if case == 'override' else 'original']


def test_native_vehicle_updates_all_four_vertices_in_one_buffer(monkeypatch):
  import hashlib
  from dataclasses import dataclass
  from pathlib import Path
  from openpilot.tools.jetson import hud_font

  @dataclass(frozen=True)
  class Vector:
    x: float
    y: float
    z: float

  class Renderer:
    width, height = 1920, 480
    def _draw_quad(self, *args): raise AssertionError

  arrays, submitted, expected = [], [], []

  def new(kind, values):
    assert kind == 'struct Vector3[4]'
    points = [NS(x=x, y=y, z=z) for x, y, z in values]
    arrays.append(points)
    return points

  def triangle(a, b, c, color):
    # Raylib consumes all three vectors by value on each call.
    submitted.append((tuple((p.x, p.y, p.z) for p in (a, b, c)), color))

  rl = NS(ffi=NS(new=new), rl=NS(DrawTriangle3D=triangle))
  monkeypatch.delenv('NEXO_FE_HUD_RENDERER_TRIAL', raising=False)
  monkeypatch.setenv('NEXO_PANEL_OWNER', '1')
  monkeypatch.setattr(hud, 'RENDER_TIMING', dict(native_panel_heap=True, native_frame_heap=True))
  monkeypatch.setattr(hud_font, 'FE_RENDERER_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  for key, value in (('Vec3', Vector), ('rl', rl), ('rl_color', lambda color: color)):
    monkeypatch.setitem(Renderer._draw_quad.__globals__, key, value)
  r = Renderer()
  hud._install_quad_buffer(r, rl)
  for i in range(36):
    coords = [(i + j, i - j, -i - j) for j in range(4)]
    points = [Vector(*p) for p in coords]
    for shade in (133, 255):
      r._draw_quad(*points, shade)
      expected.extend(((coords[0], coords[a], coords[b]), shade) for a, b in ((1, 2), (2, 3)))
      points.reverse()
      coords.reverse()
  assert submitted == expected
  assert len(arrays) == 1


@pytest.mark.parametrize('change', ['brake', 'pose', 'shadow', 'source', 'custom', 'error', 'first', 'submitted'])
def test_ego_mesh_reuses_only_complete_equal_poses(monkeypatch, change):
  from dataclasses import dataclass, replace

  @dataclass(frozen=True)
  class Box:
    x: float = 0.
    brake_lights: bool = False
    confidence: float = .8
    source: str = ''

  calls, draws = [], []
  def submit(a, b, c, color):
    draws.append((a, b, c, color))
    if change == 'submitted' and len(calls) == 2 and len(draws) == 1:
      raise MemoryError

  class Panel:
    def _draw_quad(self, a, b, c, d, color):
      values = [(v.x, v.y, v.z) for v in (a, b, c, d)]
      submit(*values[:3], color)
      submit(values[0], *values[2:], color)

    def _draw_vehicle_shadow(self, vehicle):
      self._draw_quad(*[NS(x=vehicle.x, y=y, z=0.) for y in range(4)], vehicle.confidence)

    def _draw_nexo_ego(self, vehicle):
      calls.append(vehicle)
      self._draw_vehicle_shadow(vehicle)
      if change == 'error' and len(calls) == 2:
        raise MemoryError
      points = [NS(x=vehicle.x, y=y, z=1.) for y in range(4)]
      self._draw_quad(*points, vehicle.brake_lights)
      self._draw_quad(*reversed(points), not vehicle.brake_lights)

  panel = Panel()
  if change == 'custom':
    panel._draw_vehicle_shadow = lambda v: draws.append('override')
  monkeypatch.setitem(Panel._draw_quad.__globals__, 'VehicleBox', Box)
  monkeypatch.setitem(Panel._draw_quad.__globals__, 'rl_color', lambda x: x)
  allocations = []
  def allocate(fmt, points):
    allocations.append(fmt)
    if change == 'first':
      raise MemoryError
    return points

  stub = NS(ffi=NS(new=allocate), rl=NS(DrawTriangle3D=submit))
  hud._install_ego_mesh(panel, stub, Panel._draw_quad)
  box = Box(source='radar' if change == 'source' else '')
  panel._draw_nexo_ego(box)
  original = draws[:]
  draws.clear()
  if change == 'submitted':
    with pytest.raises(MemoryError):
      panel._draw_nexo_ego(box)
    assert draws == original[:1] and len(calls) == 2
    return
  if change in ('error', 'first'):
    panel._draw_nexo_ego(box)
    assert draws == original and '_draw_nexo_ego' not in vars(panel)
    draws.clear()
  for _ in range(2):
    panel._draw_nexo_ego(replace(box))
    assert draws == original
    draws.clear()
  assert len(calls) == {'source': 3, 'custom': 3, 'error': 5, 'first': 5}.get(change, 2)
  if change in ('brake', 'pose', 'shadow'):
    # One shadow and a two-sided face with distinct colors.
    assert allocations == ['struct Vector3[4]'] * 2
  changed = replace(box, **{'brake': {'brake_lights': True}, 'pose': {'x': .01}, 'shadow': {'confidence': .3}}.get(change, {}))
  panel._draw_nexo_ego(changed)
  current = draws[:]
  draws.clear()
  Panel._draw_nexo_ego(panel, changed)
  assert current == draws
  if change in ('brake', 'pose', 'shadow'):
    assert current != original
