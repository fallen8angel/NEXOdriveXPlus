"""Explicit, protected, scratch-only Light speed 2 trial. Never selects an operational model."""
import argparse
import json
import multiprocessing
import os
import resource
import sys
import time

from openpilot.tools.jetson.carrot_external_catalog import candidate
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_registry import hash_matches

MODEL_ID = 'light-speed-2'
GPU_TRIAL_SHA = '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'
PHASES = ('cpu_reference', 'onnx_prepatch', 'trt_build', 'gpu_replay')


def trial_spec():
  catalog, spec = candidate(MODEL_ID)
  if spec['sha256'] != GPU_TRIAL_SHA:
    raise ValueError('Updated candidate requires an independent compatibility review')
  return catalog, spec


def file_identity(st):
  return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def source_path(root, spec, *, allow_missing=False, verified_identity=None):
  cache = root / 'cache'
  paths = (cache / 'models' / (spec['sha256'][:16] + '.onnx'),
           cache / 'nexo-carrot-research' / (spec['sha256'] + '.onnx'))
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Candidate cache is outside DATA')
  for path in paths:
    if path.parent.is_symlink() or path.is_symlink():
      raise ValueError('Unsafe candidate cache symlink')
    if path.exists():
      before = file_identity(path.stat())
      if (before[0] != root.stat().st_dev or not hash_matches(path, sha256=spec['sha256'], nbytes=spec['nbytes'])
          or before != file_identity(path.stat())):
        raise ValueError('Candidate ONNX differs from the reviewed DATA artifact')
      if verified_identity is not None:
        verified_identity.extend(before)
      return path
  if allow_missing:
    return None
  raise ValueError(f'Missing reviewed ONNX in DATA research cache: {paths[-1]}')


class ReplayEngine:
  """Expose the original CPU interface, adapting only exact image bytes at TRT bindings."""
  def __init__(self, engine, ports):
    from types import SimpleNamespace
    from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
    self.engine = engine
    self.inputs, self.outputs = [[SimpleNamespace(**row) for row in ports[key]] for key in ('inputs', 'outputs')]
    for original, bindings in ((self.inputs, engine.inputs), (self.outputs, engine.outputs)):
      if {p.name for p in original} != set(bindings):
        raise ValueError('Unexpected TensorRT binding names')
      for p in original:
        b = bindings[p.name]
        image_bridge = (p.name in ('new_img', 'state_img_q', 'next_state_img_q')
                        and str(ort_dtype(p.type)) == 'uint8' and str(b.dtype) == 'float16')
        if list(b.shape) != p.shape or (b.dtype != ort_dtype(p.type) and not image_bridge):
          raise ValueError('TensorRT binding type or shape mismatch: ' + p.name)

  def get_inputs(self):
    return self.inputs

  def get_outputs(self):
    return self.outputs

  def run(self, names, feeds):
    from openpilot.tools.jetson.nexo_n16_cpu_precision import image_adapter
    from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import ort_dtype
    for name, value in feeds.items():
      dest = self.engine.host_input(name)
      dest[...] = image_adapter(value, dest.dtype) if value.dtype != dest.dtype else value
    observed = self.engine.run()
    # Validate byte conversion before narrowing. Outputs are pinned until the next call.
    return [image_adapter(observed[p.name], ort_dtype(p.type)) if observed[p.name].dtype != ort_dtype(p.type)
            else observed[p.name] for p in self.outputs]


def check_cuda_graph(engine):
  """Upstream fixed-buffer warm/capture, with an independent replay anchor."""
  import numpy as np
  for name in engine.inputs:
    engine.host_input(name).fill(0)
  expected = {k: v.copy() for k, v in engine.run().items()}
  if not all(np.isfinite(v).all() for v in expected.values()):
    raise ValueError('Nonfinite plain GPU warmup')
  if not engine.capture_graph():
    return 'plain_enqueue'
  actual = engine.run()
  if (expected.keys() != actual.keys() or any(v.dtype != actual[k].dtype
      or not np.array_equal(v, actual[k]) for k, v in expected.items())):
    raise ValueError('CUDA graph warmup differs from plain enqueue')
  return 'cuda_graph_anchor_matched'


def builder_memory_snapshot():
  """Three overlapping views of Orin RAM, collected inside the TRT process."""
  from openpilot.tools.jetson.engine_experiments import memory_snapshot
  from openpilot.tools.jetson.nexo_n16_parser_memory import process_snapshot
  return {**memory_snapshot(), **process_snapshot()}


def parser_study(vendor, patched, stage):
  from openpilot.tools.jetson.nexo_n16_parser_memory import measure_heap_trim, run_parser_probe
  events = []
  def checkpoint(phase):
    events.append({'phase': phase, **builder_memory_snapshot()})
    save_json(stage / 'builder-checkpoints.json', {'events': events})
  return run_parser_probe(vendor, patched, checkpoint,
                          measure=lambda: measure_heap_trim(snapshot=builder_memory_snapshot))


def enable_phase_observation(vendor, stage):
  """Bound subphase observation in this one disposable builder, with no CUDA calls in TRT callbacks."""
  import threading
  base = getattr(vendor, '_Monitor', None)
  if not isinstance(base, type):
    save_json(stage / 'trt-subphase.json', {'state': 'monitor_unavailable'})
    return
  lock = threading.Lock()
  events = []
  class Monitor(base):
    last = -float('inf')

    def phase_start(self, phase_name, parent_phase, num_steps):
      super().phase_start(phase_name, parent_phase, num_steps)
      if lock.acquire(blocking=False):
        try:
          stamp = time.monotonic()
          if stamp - self.last >= 1:
            self.last = stamp
            event = {'name': str(phase_name)[:160], 'parent': str(parent_phase)[:160],
                     'observed_monotonic': stamp, 'num_steps': int(num_steps)}
            events.append(event)
            del events[:-128]
            save_json(stage / 'trt-subphase.json', event)
            save_json(stage / 'trt-subphase-history.json', {'events': events})
        except (OSError, ValueError, TypeError):
          # Optional progress evidence must not alter native compilation.
          pass
        finally:
          lock.release()
  vendor._Monitor = Monitor


def _phase(role, release, source, spec, stage, frames, tactic_mib=256, cache_mode=None, reviewed_plan=None):
  from openpilot.tools.jetson.nexo_n16_trt_trial import _vendor, prepare_onnx_separately, digest
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import save_arrays, load_arrays, compare_array, POLICY
  from openpilot.tools.jetson.carrot_external_replay import replay
  sys.path.insert(0, str(release / 'carrot-server/third_party/jetlink'))
  cold = role in ('trt_cold', 'replay_cold')
  plan = stage / ('cold.plan' if cold else 'research.plan')
  ref_prefix = 'short-ref' if role in ('short_cpu', 'short_gpu') else 'ref'
  try:
    def progress(frame):
      if frame == 0 or (frame + 1) % 10 == 0 or frame + 1 == frames:
        save_json(stage / 'candidate-progress.json', {'stage': role, 'frames_completed': frame + 1, 'total': frames})

    if role.startswith('split_focus_'):
      from openpilot.tools.jetson import carrot_external_focus as focus
      if role == 'split_focus_add437':
        result = focus.add437(stage)
      elif role.startswith('split_focus_middle_'):
        result = focus.middle_probe(stage, int(role.rsplit('_', 1)[1]))
      else:
        raise ValueError('Unknown focused diagnostic')
    elif role.startswith('split_three_'):
      from openpilot.tools.jetson import carrot_external_three_stage as three
      if role == 'split_three_contract':
        result = three.prepare(stage)
      elif role.startswith('split_three_extract_'):
        result = three.extract(stage, int(role.rsplit('_', 1)[1]))
      elif role == 'split_three_anchor':
        result = three.anchors(stage, frames, progress)
      elif role == 'split_three_replay':
        result = three.replay_three(stage, spec, frames, progress)
      elif role == 'split_three_cast_compare':
        result = three.cast_compare(stage)
      else:
        raise ValueError('Unknown three-stage phase')
    elif role.startswith('split_window_'):
      from openpilot.tools.jetson import carrot_external_window as window
      if role == 'split_window_structure':
        result = window.structure_survey(stage)
      elif role.startswith('split_window_region_replay_'):
        result = window.compare_region(stage, spec, frames, progress, int(role.rsplit('_', 1)[1]))
      elif role.startswith('split_window_region_'):
        result = window.prepare_region(stage, int(role.rsplit('_', 1)[1]))
      else:
        raise ValueError('Unknown window phase')
    elif role.startswith('split_refine_'):
      from openpilot.tools.jetson import carrot_external_partb_refine as refine
      fields = role.split('_')
      kind = fields[2]
      if kind == 'cut':
        result = refine.extract_cut(stage, int(fields[3]), fields[4])
      elif kind == 'replay':
        result = refine.replay_cut(stage, spec, frames, progress, int(fields[3]))
      elif kind == 'anchor':
        result = refine.cut_anchor(stage, int(fields[3]))
      elif kind == 'baseline':
        result = refine.baseline(stage, fields[4], int(fields[3]))
      elif kind == 'probe':
        result = refine.single_probe(stage, int(fields[3]), int(fields[4]))
      elif kind == 'promote' and fields[3] == 'replay':
        result = refine.promotion_compare(stage, spec, frames, progress, int(fields[4]))
      elif kind == 'promote':
        result = refine.promotion_prepare(stage, int(fields[3]))
      else:
        raise ValueError('Unknown refinement phase')
    elif role.startswith('split_partb_'):
      from openpilot.tools.jetson import carrot_external_partb as partb
      if role in ('split_partb_model_whole', 'split_partb_model_right'):
        result = partb.trace_model(stage, role.rsplit('_', 1)[1])
      elif role in ('split_partb_trace_whole', 'split_partb_trace_right'):
        result = partb.trace_replay(stage, role.rsplit('_', 1)[1])
      elif role == 'split_partb_compare':
        result = partb.compare_trace(stage)
      elif role == 'split_partb_promote_model':
        result = partb.promotion_model(stage)
      elif role == 'split_partb_promote_replay':
        result = partb.promotion_replay(stage, spec, frames, progress)
      elif role in ('split_partb_alt_left', 'split_partb_alt_right'):
        result = partb.alternative_extract(stage, role.rsplit('_', 1)[1])
      elif role == 'split_partb_alt_replay':
        result = partb.alternative_replay(stage, spec, frames, progress)
      else:
        raise ValueError('Unknown Part B research phase')
    elif role.startswith('split_diag_'):
      from openpilot.tools.jetson import carrot_external_split_diagnose as diag
      if role == 'split_diag_patched':
        result = diag.patched_full(stage, spec, frames, progress)
      elif role == 'split_diag_anchor_model':
        result = diag.anchor_model(stage)
      elif role == 'split_diag_anchor':
        result = diag.anchor_replay(stage, frames, progress)
      elif role in ('split_diag_widen_left', 'split_diag_widen_right'):
        result = diag.widen_half(stage, role.rsplit('_', 1)[1])
      elif role in ('split_diag_native', 'split_diag_fp32'):
        result = diag.split_compare(stage, spec, frames, progress, widened=role == 'split_diag_fp32')
      else:
        raise ValueError('Unknown precision diagnostic phase')
    elif role.startswith('split_'):
      from openpilot.tools.jetson import carrot_external_split as split
      if role == 'split_contract':
        result = split.prepare_contract(stage, spec)
      elif role in ('split_extract_left', 'split_extract_right'):
        result = split.extract_side(stage, role.rsplit('_', 1)[1])
      elif role == 'split_cpu':
        result = split.cpu_replay(stage, spec, frames, progress)
      elif role in ('split_build_left', 'split_build_right'):
        result = split.build_half(release, stage, role.rsplit('_', 1)[1])
      elif role == 'split_gpu':
        result = split.gpu_replay(stage, spec, frames, progress)
      else:
        raise ValueError('Unknown split research phase')
    elif role == 'verify_plan':
      from openpilot.tools.jetson.carrot_external_plan import import_reviewed
      result = import_reviewed(stage.parent.parent, stage, source, spec, *reviewed_plan)
    elif role in ('cpu_reference', 'short_cpu'):
      from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
      session = cpu_session(source)
      ports = {k: [{'name': p.name, 'type': p.type, 'shape': p.shape} for p in items]
               for k, items in (('inputs', session.get_inputs()), ('outputs', session.get_outputs()))}
      save_json(stage / 'ports.json', ports)
      def record(frame, values):
        save_arrays(stage / f'{ref_prefix}-{frame}.npz', values)
        progress(frame)
      if cache_mode in ('split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
        def record_inputs(frame, values):
          save_arrays(stage / f'diag-input-{frame}.npz', values)
        result = replay(session, spec, frames, record, observe_inputs=record_inputs)
        if cache_mode == 'split-three':
          import numpy
          import onnx
          import onnxruntime
          from onnxruntime.capi import onnxruntime_pybind11_state
          from pathlib import Path
          result['cpu_runtime_identity'] = {'ort': onnxruntime.__version__, 'numpy': numpy.__version__,
                                            'onnx': onnx.__version__, 'python': sys.version,
                                            'machine': os.uname().machine,
                                            'ort_binary_sha256': digest(Path(onnxruntime_pybind11_state.__file__))}
      else:
        result = replay(session, spec, frames, record)
    elif role == 'onnx_prepatch' and cache_mode in ('native-split', 'native-seeded', 'native-cold512'):
      from openpilot.tools.jetson.carrot_external_native import prepatch
      result = prepatch(source, stage)
    elif role == 'onnx_prepatch':
      from jetlink.onnx_patch import strip_tinygrad_ops
      patched = stage / 'patched.onnx'
      prepare_onnx_separately(source, patched, strip_tinygrad_ops)
      result = {'sha256': digest(patched)}
      if frames is None:
        from openpilot.tools.jetson.carrot_external_partition_survey import survey_file
        result['partition_survey'] = survey_file(patched)
    elif role == 'trt_build' and cache_mode in ('native', 'native-split', 'native-seeded', 'native-cold512'):
      from openpilot.tools.jetson.carrot_external_native import build
      if cache_mode == 'native-cold512':
        result = build(release, source, spec, stage, split=True, cold512=True)
      elif cache_mode == 'native-seeded':
        result = build(release, source, spec, stage, split=True, seeded=True)
      else:
        result = build(release, source, spec, stage, split=True) if cache_mode == 'native-split' else build(release, source, spec, stage)
    elif role in ('trt_cold', 'trt_build', 'parser_memory'):
      from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder
      patched = stage / 'patched.onnx'
      if digest(patched) != read_report(stage / 'onnx_prepatch.json')['sha256']:
        raise ValueError('Checked parser input changed')
      vendor = _vendor(release, prepatched=patched, source_model=source)
      if role == 'parser_memory':
        result = parser_study(vendor, patched, stage)
        save_json(stage / 'parser_memory.json', result)
        return
      from openpilot.tools.jetson.nexo_n16_trt_trial import mem_available, MEMORY_FLOOR
      events = []
      def mark(phase, fraction, _detail):
        if phase not in ('patch', 'parse', 'build') or fraction not in (0, 1):
          return
        point = 'progress_100pct' if fraction == 1 else 'start'
        if not any(e['phase'] == phase and e['point'] == point for e in events):
          events.append({'phase': phase, 'point': point, 'available_bytes': mem_available(),
                         'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
          # Parse notifications run in the build process's caller thread. TRT's
          # internal progress threads must not create their own CUDA context.
          if phase == 'parse':
            events[-1].update(builder_memory_snapshot())
          save_json(stage / ('cold-checkpoints.json' if cold else 'builder-checkpoints.json'), {'events': events})
      timing_mode = cache_mode in ('existing', 'pair', 'workspace')
      opt_level = 3 if timing_mode else 0
      workspace = 256 << 20
      if cache_mode == 'workspace':
        from openpilot.tools.jetson.carrot_external_plan import PATCHED_SHA
        if read_report(stage / 'onnx_prepatch.json')['sha256'] != PATCHED_SHA or vendor.available_bytes() <= 0:
          raise ValueError('Reviewed prepatch and observed workspace headroom required')
        workspace = vendor.workspace_bytes()
        if not 256 << 20 <= workspace <= 4 << 30:
          raise ValueError('Unexpected upstream workspace calculation')
      enable_phase_observation(vendor, stage)

      def verified():
        if timing_mode and read_report(stage / ('timing-cold.json' if cold or cache_mode == 'workspace' else 'timing-seed.json')).get('accepted') is not True:
          raise RuntimeError('No accepted timing seed before serialization')
        if cache_mode == 'heap-trim':
          from openpilot.tools.jetson.nexo_n16_parser_memory import measure_heap_trim
          # The native parser and all live weights remain owned by vendor.build_engine.
          # Only unused glibc heap pages may be returned, once before serialization.
          trim = measure_heap_trim(snapshot=builder_memory_snapshot)
          save_json(stage / 'heap-trim.json', trim)
          if mem_available() < MEMORY_FLOOR:
            raise RuntimeError('Heap-trim build below 2 GiB reserve')
        save_json(stage / ('cold-profile.json' if cold else 'builder-profile.json'),
                  {'optimization_level': opt_level, 'workspace_bytes': workspace, 'tactic_dram_mib': tactic_mib, 'serialized_build_entered': True,
                   'before_serialization': builder_memory_snapshot()})
      with bounded_vendor_builder(vendor, tactic_mib, allow_low_memory=True, no_compilation_cache=True,
                                  allow_tighter_tactic=tactic_mib == 128, on_verified=verified):
        options = dict(report=mark, fp16=True, optimization_level=opt_level, workspace=workspace)
        if timing_mode:
          from openpilot.tools.jetson.carrot_external_timing import build_cached
          seed = None if cold or cache_mode == 'workspace' else read_report(stage / 'timing-seed.json')
          build_cached(vendor, source, plan, seed, builder_memory_snapshot, verify_workspace=cache_mode == 'workspace', **options)
        else:
          vendor.build_engine(source, plan, **options)
      result = {'sha256': digest(plan), 'bytes': plan.stat().st_size}
    elif role in ('gpu_replay', 'replay_cold', 'short_gpu'):
      from jetlink.server.backends.trt.engine import TrtEngine
      proof_file = 'verify_plan.json' if reviewed_plan else 'trt_cold.json' if cold else 'trt_build.json'
      build = read_report(stage / proof_file)
      if plan.stat().st_size != build['bytes'] or digest(plan) != build['sha256']:
        raise ValueError('Private plan changed before GPU execution')
      failed, maxima = 0, {}
      preview = None
      def compare(frame, values):
        nonlocal failed, preview
        expected = load_arrays(stage / f'{ref_prefix}-{frame}.npz')
        if expected.keys() != values.keys():
          raise ValueError('CPU and GPU output sets differ')
        for name, observed in values.items():
          metric = compare_array(expected[name], observed, name)
          maxima[name] = max(maxima.get(name, 0.), metric['max_abs_error'])
          failed += metric['outside_tolerance']
        if role == 'gpu_replay' and frames == 140 and frame == frames - 1 and failed == 0 and spec.get('sha256') == GPU_TRIAL_SHA:
          from openpilot.tools.jetson.carrot_external_observer import paired_summary
          preview = paired_summary(expected['outputs'], values['outputs'], spec)
        progress(frame)
      engine = TrtEngine(str(plan))
      try:
        from openpilot.tools.jetson.engine_experiments import memory_snapshot
        adapter = ReplayEngine(engine, read_report(stage / 'ports.json'))
        mode = check_cuda_graph(engine)
        before = memory_snapshot()
        result = replay(adapter, spec, frames, compare)
        result.update(execution_mode=mode, before_replay_memory=before, after_replay_memory=memory_snapshot())
      finally:
        engine.close()
      reference = read_report(stage / ('short_cpu.json' if role == 'short_gpu' else 'cpu_reference.json'))
      if result['input_sequence_sha256'] != reference['input_sequence_sha256']:
        raise ValueError('CPU and GPU external inputs differ')
      result.update(outside_tolerance=failed, maximum_error=maxima, policy=POLICY,
                    numerical_parity_verified=frames == 140 and failed == 0,
                    gpu_device_state_reuse_verified=False)
      if result['numerical_parity_verified'] and preview is not None:
        result['offline_hud_numeric_preview'] = preview
    else:
      raise ValueError('Unknown candidate trial phase')
    result['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    save_json(stage / (role + '.json'), result)
  except Exception as error:
    save_json(stage / 'phase-error.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise


def worker(root, release, stage, frames, tactic_mib=256, cache_mode=None, reviewed_plan=None, donor_seed=None):
  os.setsid()
  os.nice(5)
  os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
  from openpilot.tools.jetson.nexo_n16_trt_trial import MEMORY_FLOOR, mem_available, verify_whole_vendor
  status = {'state': 'running', 'phase': 'candidate_identity', 'production_engine_published': False,
            'gpu_inference_verified': False, 'gpu_parity_verified': False}
  try:
    catalog, spec = trial_spec()
    source = source_path(root, spec)
    status.update(upstream_commit=catalog['commit'], model_sha256=spec['sha256'], candidate=MODEL_ID,
                  vendor_commit=verify_whole_vendor(release))
    if cache_mode in ('native', 'native-split', 'native-seeded', 'native-cold512'):
      from openpilot.tools.jetson.carrot_external_native import UPSTREAM
      status['builder_commit'] = UPSTREAM
    if cache_mode in ('existing', 'native-seeded'):
      from openpilot.tools.jetson.carrot_external_timing import snapshot_seed
      status['phase'] = 'timing_seed_preflight'
      save_json(stage / 'result.json', status)
      if donor_seed is not None:
        if cache_mode != 'native-seeded' or reviewed_plan is not None:
          raise ValueError('Donor seed requires the native-seeded research profile')
        from openpilot.tools.jetson.carrot_external_donor_seed import snapshot_donor_seed
        snapshot_donor_seed(root, stage, *donor_seed, spec)
      else:
        snapshot_seed(root, stage)
    elif donor_seed is not None:
      raise ValueError('Donor seed requires the native-seeded research profile')
    handoffs = {}
    roles = ('onnx_prepatch', 'parser_memory') if frames is None else PHASES
    if cache_mode in ('split-cpu', 'split-gpu'):
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right', 'split_cpu')
      if cache_mode == 'split-gpu':
        roles += ('split_build_left', 'split_build_right', 'split_gpu')
    if cache_mode == 'split-diagnose':
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right',
               'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
               'split_diag_widen_left', 'split_diag_widen_right', 'split_diag_fp32')
    if cache_mode == 'split-partb':
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right',
               'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
               'split_partb_model_whole', 'split_partb_trace_whole', 'split_partb_model_right',
               'split_partb_trace_right', 'split_partb_compare', 'split_partb_promote_model', 'split_partb_promote_replay',
               'split_partb_alt_left', 'split_partb_alt_right', 'split_partb_alt_replay')
    if cache_mode == 'split-refine':
      from openpilot.tools.jetson.carrot_external_partb_refine import CUTS, PROBE_INDICES
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right',
               'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
               'split_refine_baseline_340_whole', 'split_refine_baseline_340_right')
      roles += tuple(f'split_refine_probe_340_{index}' for index in PROBE_INDICES[340])
      roles += ('split_refine_promote_340', 'split_refine_promote_replay_340')
      for cut in CUTS:
        roles += (f'split_refine_cut_{cut}_left', f'split_refine_cut_{cut}_right', f'split_refine_replay_{cut}')
      roles += ('split_refine_anchor_426', 'split_refine_baseline_426_right')
      roles += tuple(f'split_refine_probe_426_{index}' for index in PROBE_INDICES[426])
      roles += ('split_refine_promote_426', 'split_refine_promote_replay_426')
    if cache_mode == 'split-window':
      from openpilot.tools.jetson.carrot_external_partb_refine import WINDOW_CUTS
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract', 'split_window_structure',
               'split_refine_baseline_340_whole')
      for cut in WINDOW_CUTS:
        roles += (f'split_refine_cut_{cut}_left', f'split_refine_cut_{cut}_right', f'split_refine_replay_{cut}')
        if cut in (426, 427):
          roles += (f'split_refine_anchor_{cut}', f'split_refine_baseline_{cut}_right')
          roles += tuple(f'split_refine_probe_{cut}_{index}' for index in range(cut, cut + 3))
          roles += (f'split_window_region_{cut}', f'split_window_region_replay_{cut}')
    checkpoint = None
    if cache_mode == 'split-three':
      from openpilot.tools.jetson.carrot_external_three_stage import TRACE_INDICES
      from openpilot.tools.jetson.carrot_external_focus import MIDDLE_INDICES
      from openpilot.tools.jetson.carrot_external_checkpoint import Checkpoint
      checkpoint = Checkpoint(root / 'cache', release, stage, {'candidate': MODEL_ID, 'model_sha256': spec['sha256'],
                              'vendor_commit': status['vendor_commit'], 'upstream_commit': catalog['commit'],
                              'frames': frames, 'mode': cache_mode})
      roles = ('cpu_reference', 'onnx_prepatch', 'split_contract',
               'split_refine_cut_427_left', 'split_refine_cut_427_right', 'split_refine_replay_427',
               'split_refine_baseline_340_whole', 'split_refine_anchor_427', 'split_refine_baseline_427_right',
               'split_refine_probe_427_437', 'split_focus_add437',
               'split_refine_promote_427', 'split_refine_promote_replay_427',
               'split_three_contract', 'split_three_extract_0', 'split_three_extract_1',
               'split_three_extract_2', 'split_three_anchor', 'split_three_replay',
               'split_three_cast_compare')
      roles += tuple(f'split_focus_middle_{index}' for index in MIDDLE_INDICES)
      roles += tuple(f'split_refine_probe_427_{index}' for index in TRACE_INDICES if index != 437)
    if cache_mode == 'pair':
      roles = ('cpu_reference', 'onnx_prepatch', 'trt_cold', 'replay_cold', 'trt_build', 'gpu_replay')
    staged_replay = reviewed_plan is not None or cache_mode in ('workspace', 'native', 'native-split', 'native-seeded', 'native-cold512')
    if staged_replay:
      preparation = ('verify_plan',) if reviewed_plan else ('onnx_prepatch', 'trt_build')
      if cache_mode == 'native':
        preparation = ('trt_build',)
      roles = preparation + ('short_cpu', 'short_gpu', 'cpu_reference', 'gpu_replay')
    for role in roles:
      status['phase'] = role
      save_json(stage / 'result.json', status)
      started = time.monotonic()
      if role in ('split_build_left', 'split_build_right') or (role == 'trt_build' and cache_mode in ('native-seeded', 'native-cold512')):
        from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN
        # Let the previous disposable worker's allocations settle naturally.
        # Never drop caches, stop protected services or weaken admission.
        deadline = started + 30
        while mem_available() < START_MIN and time.monotonic() < deadline:
          time.sleep(0.5)
        if mem_available() < START_MIN:
          status['stop_reason'] = 'split_stage_start_reserve'
          raise RuntimeError('Build stage requires 6.5 GiB initial MemAvailable')
      handoffs[role] = {'before_spawn_available_bytes': mem_available()}
      save_json(stage / 'phase-handoffs.json', handoffs)
      if handoffs[role]['before_spawn_available_bytes'] < MEMORY_FLOOR:
        status['stop_reason'] = 'host_memory_guard'
        raise RuntimeError('Stage entry below the 2 GiB memory reserve')
      cached = checkpoint.get(role) if checkpoint is not None else None
      if cached is not None:
        save_json(stage / (role + '.json'), cached)
        status[role] = cached
        handoffs[role].update(reused_cpu_receipt=True, exit_code=None)
        save_json(stage / 'phase-handoffs.json', handoffs)
        save_json(stage / 'split-checkpoint-status.json', checkpoint.summary())
        continue
      phase_frames = 3 if role in ('short_cpu', 'short_gpu') else frames
      phase_args = (role, release, source, spec, stage, phase_frames, tactic_mib)
      if reviewed_plan and role in ('verify_plan', 'short_gpu', 'gpu_replay'):
        phase_args += (None, reviewed_plan)
      elif cache_mode in ('split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three') and role == 'cpu_reference':
        phase_args += (cache_mode,)
      elif cache_mode and (role in ('trt_build', 'trt_cold') or (role == 'onnx_prepatch' and cache_mode in ('native-split', 'native-seeded', 'native-cold512'))):
        phase_args += (cache_mode,)
      job = multiprocessing.get_context('spawn').Process(target=_phase, args=phase_args)
      job.start()
      if role in ('trt_cold', 'trt_build', 'parser_memory', 'split_build_left', 'split_build_right'):
        status['builder_pid'] = job.pid
        save_json(stage / 'result.json', status)
      job.join()
      status.pop('builder_pid', None)
      handoffs[role].update(after_exit_available_bytes=mem_available(), elapsed_s=round(time.monotonic() - started, 3),
                            exit_code=job.exitcode)
      save_json(stage / 'phase-handoffs.json', handoffs)
      if job.exitcode != 0:
        raise RuntimeError(read_report(stage / 'phase-error.json').get('error') or f'{role} exited {job.exitcode}')
      status[role] = read_report(stage / (role + '.json'))
      if checkpoint is not None:
        checkpoint.put(role, status[role])
        save_json(stage / 'split-checkpoint-status.json', checkpoint.summary())
      if role == 'split_cpu':
        if status[role].get('three_frame_match') is not True:
          status.update(state='candidate_accuracy_failed', phase=role, split_cpu_match=False)
          save_json(stage / 'result.json', status)
          return
        status['split_cpu_match'] = True
      if role == 'short_gpu':
        short = status[role]
        if short.get('frames') != 3 or type(short.get('outside_tolerance')) is not int:
          raise RuntimeError('Missing three-frame GPU evidence')
        if short['outside_tolerance']:
          if source_path(root, spec) != source:
            raise ValueError('Source changed during short candidate trial')
          status.update(state='candidate_accuracy_failed', gpu_inference_verified=True, phase='short_gpu')
          save_json(stage / 'result.json', status)
          return
      if role == 'replay_cold':
        (stage / 'cold.plan').unlink()  # Keep CPU reference and seed only for the matched warm run.
        if not read_report(stage / 'timing-seed.json').get('sha256'):
          status['phase'] = 'timing_seed_preflight'
          raise RuntimeError('Cold engine completed without a usable timing cache; warm build stopped')
    if source_path(root, spec) != source:
      raise ValueError('Source changed during candidate trial')
    if cache_mode == 'split-three':
      from openpilot.tools.jetson.carrot_external_three_stage import report
      status.update(state='external_split_three_complete', phase='split_three_complete',
                    three_attribution=report(status), partition_cut=340,
                    production_activation_allowed=False, engine_build_attempted=False)
    elif cache_mode == 'split-window':
      from openpilot.tools.jetson.carrot_external_window import report
      status.update(state='external_split_window_complete', phase='split_window_complete',
                    window_attribution=report(status), partition_cut=340,
                    production_activation_allowed=False, engine_build_attempted=False)
    elif cache_mode == 'split-refine':
      from openpilot.tools.jetson.carrot_external_partb_refine import report
      status.update(state='external_split_refinement_complete', phase='split_refine_complete',
                    refine_attribution=report(status), partition_cut=340,
                    production_activation_allowed=False, engine_build_attempted=False)
    elif cache_mode == 'split-partb':
      from openpilot.tools.jetson.carrot_external_partb import report
      status.update(state='external_partb_diagnosis_complete', phase='split_partb_complete',
                    partb_attribution=report(status['split_partb_compare'], status['split_partb_promote_replay'],
                                             status['split_diag_native'], status['split_partb_alt_replay']),
                    partition_cut=340, production_activation_allowed=False, engine_build_attempted=False)
    elif cache_mode == 'split-diagnose':
      from openpilot.tools.jetson.carrot_external_split_diagnose import attribution
      status.update(state='external_split_diagnosis_complete', phase='split_diagnosis_complete',
                    precision_attribution=attribution(status['split_diag_patched'], status['split_diag_anchor'],
                                                      status['split_diag_native'], status['split_diag_fp32']),
                    partition_cut=340, production_activation_allowed=False, engine_build_attempted=False)
    elif cache_mode in ('split-cpu', 'split-gpu'):
      status.update(split_cpu_match=True, partition_cut=340, production_activation_allowed=False)
      if cache_mode == 'split-cpu':
        status.update(state='external_split_cpu_complete', phase='split_cpu_complete')
      else:
        gpu = status['split_gpu']
        status.update(state='candidate_short_match' if gpu.get('three_frame_match') is True else 'candidate_accuracy_failed',
                      phase='split_gpu_complete', gpu_inference_verified=True,
                      gpu_parity_verified=False, partition_build_verified=True)
    elif frames is None:
      if status['parser_memory'].get('state') != 'parser_memory_probe_complete':
        raise RuntimeError('Missing completed Light speed 2 parser evidence')
      status.update(state='external_parser_memory_complete', phase='parser_memory_complete')
    else:
      gpu = status['gpu_replay']
      if cache_mode == 'pair' and status['replay_cold']['input_sequence_sha256'] != gpu['input_sequence_sha256']:
        raise ValueError('Cold/warm replay inputs differ')
      outside = gpu['outside_tolerance'] or status.get('replay_cold', {}).get('outside_tolerance', 0)
      status.update(state='candidate_accuracy_failed' if outside else
                    'candidate_parity_passed' if gpu['numerical_parity_verified'] else 'candidate_short_match',
                    phase='offline_replay_complete', gpu_inference_verified=True,
                    gpu_parity_verified=gpu['numerical_parity_verified'])
  except Exception as error:
    if status['phase'] in ('trt_build', 'trt_cold', 'split_build_left', 'split_build_right') and 'stop_reason' not in status:
      status['stop_reason'] = 'builder_worker_failed'
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:700])
  save_json(stage / 'result.json', status)


def main():
  from openpilot.tools.jetson.nexo_n16_trt_trial import ROOT, trial
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-ssh', required=True)
  parser.add_argument('--identity-file')
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--frames', type=int, choices=(3, 140), default=3)
  mode.add_argument('--parser-memory-only', action='store_true', help='Measure the isolated parser without building an engine or replaying frames')
  mode.add_argument('--timing-cache-pair', action='store_true', help='Compare OPT3 cold and warm builds in separate scratch workers')
  mode.add_argument('--seeded-timing-cache', action='store_true', help='Three synthetic frames using a required, read-only local timing seed')
  mode.add_argument('--heap-trim-build', action='store_true', help='Three synthetic frames with one measured libc heap trim before serialization; no live weight release')
  mode.add_argument('--split-three', action='store_true', help='CPU-only 340/427 three-stage replay and exact-control cut-427 trace')
  mode.add_argument('--split-window', action='store_true', help='CPU-only cut 426–435 comparison and controlled region research')
  mode.add_argument('--split-refine', action='store_true', help='CPU-only single-probe refinement, Cast profile and neighboring cuts')
  mode.add_argument('--split-partb', action='store_true', help='CPU-only bounded Part B node probes and isolated FP32 arithmetic comparison')
  mode.add_argument('--split-diagnose', action='store_true', help='Three-frame raw/patched/FP16/FP32 CPU-only precision attribution; never builds engines')
  mode.add_argument('--split-cpu-only', action='store_true', help='Cut-340 private extraction and three-frame CPU parity only')
  mode.add_argument('--split-gpu-trial', action='store_true', help='Cut-340 private CPU parity, independent builds and three-frame GPU replay')
  mode.add_argument('--upstream-audit', action='store_true', help='Compare upstream release and native runtime before custom split research; read-only')
  mode.add_argument('--build-environment-audit', action='store_true', help='Compare Light2 boot services, shared RAM and local timing seed without GPU execution')
  mode.add_argument('--audit-runtime-bundle', action='store_true', help='Verify pinned Carrot signature, download and inspect archive without extraction or activation')
  mode.add_argument('--inventory-plans', action='store_true', help='Read-only local DATA cache inventory; no TensorRT load')
  mode.add_argument('--reviewed-plan-audit', metavar='RELATIVE_PLAN', help='Check independent producer metadata and size only; no engine load')
  mode.add_argument('--reviewed-plan', metavar='RELATIVE_PLAN', help='Isolated replay of an independently attested plan')
  mode.add_argument('--upstream-workspace', action='store_true', help='OPT3 cold build with vendor adaptive workspace, then 3 and 140 frames')
  mode.add_argument('--native-builder', action='store_true', help='Build from upstream 7c6be06a in private DATA, validate then retain the research candidate')
  mode.add_argument('--native-seeded-builder', action='store_true', help='Explicit isolated upstream build using a required accepted local timing seed, then 3/140 parity')
  mode.add_argument('--native-cold512-builder', action='store_true', help='Explicit private cold 512 MiB upstream build experiment, then 3/140 parity; no automatic retry')
  mode.add_argument('--native-split-builder', action='store_true', help='Run the reviewed upstream ONNX patch in a separate child before the private native build')
  parser.add_argument('--provenance-sha256', help='Independent SHA256 of the authenticated producer attestation')
  parser.add_argument('--donor-seed-dir', help='Explicit private donor directory for native-seeded research only')
  parser.add_argument('--donor-provenance-sha256', help='Independent trusted SHA256 of donor timing-provenance.json')
  mode.add_argument('--stage-model', action='store_true', help='Fetch the signed-manifest ONNX to protected DATA only')

  parser.add_argument('--tactic128', action='store_true', help='Isolated 3-frame comparison with a 128 MiB tactic DRAM limit')
  args = parser.parse_args()
  if args.tactic128 and (args.stage_model or args.parser_memory_only or args.seeded_timing_cache or args.timing_cache_pair or args.frames != 3):
    parser.error('--tactic128 requires a three-frame offline trial')
  if bool(args.reviewed_plan or args.reviewed_plan_audit) != bool(args.provenance_sha256):
    parser.error('--reviewed-plan or --reviewed-plan-audit requires --provenance-sha256')
  if args.tactic128 and (args.upstream_audit or args.build_environment_audit or args.audit_runtime_bundle or args.inventory_plans or args.reviewed_plan_audit or args.reviewed_plan or args.upstream_workspace or args.native_builder or args.native_split_builder or args.native_seeded_builder or args.native_cold512_builder or args.heap_trim_build or args.split_cpu_only or args.split_gpu_trial or args.split_diagnose or args.split_partb or args.split_refine or args.split_window or args.split_three):
    parser.error('Conflict with --tactic128')
  donor_seed = None
  if args.donor_seed_dir is not None or args.donor_provenance_sha256 is not None:
    if not args.donor_seed_dir or not args.donor_provenance_sha256 or not args.native_seeded_builder:
      parser.error('Both donor seed arguments require --native-seeded-builder')
    donor_seed = (args.donor_seed_dir, args.donor_provenance_sha256)
  guard = CommaGuard(args.comma_ssh, args.identity_file, ROOT)
  if args.reviewed_plan_audit:
    from openpilot.tools.jetson.carrot_external_plan import audit_reviewed
    from openpilot.tools.jetson.carrot_external_stage import protected_data
    if guard() is not True:
      raise RuntimeError('Verified Offroad and external AI OFF required')
    protected_data(ROOT)
    _, spec = trial_spec()
    print(json.dumps(audit_reviewed(ROOT, spec, args.reviewed_plan_audit, args.provenance_sha256), indent=2))
    return 0
  if args.build_environment_audit:
    from openpilot.tools.jetson.carrot_external_environment import compare
    print(json.dumps(compare(ROOT, guard), ensure_ascii=False, indent=2))
    return 0
  if args.audit_runtime_bundle:
    from openpilot.tools.jetson.carrot_external_bundle import audit_bundle
    _, spec = trial_spec()
    print(json.dumps(audit_bundle(ROOT, guard, spec), ensure_ascii=False, indent=2))
    return 0
  if args.upstream_audit:
    from openpilot.tools.jetson.carrot_external_catalog import upstream_comparison
    from openpilot.tools.jetson.carrot_external_stage import protected_data
    if guard() is not True:
      raise RuntimeError('Verified Offroad and external AI OFF required')
    protected_data(ROOT)
    print(json.dumps(upstream_comparison(ROOT), ensure_ascii=False, indent=2))
    return 0
  if args.inventory_plans:
    from openpilot.tools.jetson.carrot_external_plan import inventory
    from openpilot.tools.jetson.carrot_external_stage import protected_data
    if guard() is not True:
      raise RuntimeError('Verified Offroad and external AI OFF required')
    protected_data(ROOT)
    print(json.dumps(inventory(ROOT), ensure_ascii=False, indent=2))
    return 0
  if args.stage_model:
    from openpilot.tools.jetson.carrot_external_stage import stage_model
    print(json.dumps(stage_model(ROOT, guard), indent=2))
    return 0
  cache_mode = 'existing' if args.seeded_timing_cache else 'pair' if args.timing_cache_pair else None
  if args.heap_trim_build:
    cache_mode = 'heap-trim'
  if args.split_three:
    cache_mode = 'split-three'
  if args.split_window:
    cache_mode = 'split-window'
  if args.split_refine:
    cache_mode = 'split-refine'
  if args.split_partb:
    cache_mode = 'split-partb'
  if args.split_diagnose:
    cache_mode = 'split-diagnose'
  if args.split_cpu_only:
    cache_mode = 'split-cpu'
  if args.split_gpu_trial:
    cache_mode = 'split-gpu'
  if args.upstream_workspace:
    cache_mode = 'workspace'
  if args.native_builder:
    cache_mode = 'native'
  if args.native_split_builder:
    cache_mode = 'native-split'
  if args.native_seeded_builder:
    cache_mode = 'native-seeded'
  if args.native_cold512_builder:
    cache_mode = 'native-cold512'
  frames = 140 if args.upstream_workspace or args.reviewed_plan or args.native_builder or args.native_split_builder or args.native_seeded_builder or args.native_cold512_builder else args.frames
  plan = (args.reviewed_plan, args.provenance_sha256) if args.reviewed_plan else None
  result = trial(guard, external_frames=None if args.parser_memory_only else frames, external_plan=plan,
                 external_parser_only=args.parser_memory_only, external_tactic128=args.tactic128, external_cache_mode=cache_mode,
                 on_progress=lambda message: print(message, flush=True),
                 **({'external_donor_seed': donor_seed} if donor_seed is not None else {}))
  print(json.dumps(result, ensure_ascii=False, indent=2))
  return 0 if result['state'] in ('candidate_short_match', 'candidate_parity_passed', 'external_parser_memory_complete', 'external_split_cpu_complete', 'external_split_diagnosis_complete', 'external_partb_diagnosis_complete', 'external_split_refinement_complete', 'external_split_window_complete', 'external_split_three_complete') else 1


if __name__ == '__main__':
  raise SystemExit(main())
