"""Opt-in, guarded OFFROAD-only Carrot N16 TensorRT experiment (2019 NEXO).

Uses the pinned Carrot builder without modifying its installed files. Supplies
the stateful-image UINT8->FP16 ONNX patch from the newer Carrot implementation
IN THIS WORKER PROCESS ONLY. The N16 source, live modeld, CAN, HUD, engine
cache, last-loaded.json and release selection are never changed. Only the
separate display bench can provide a supervised temporary service window.

A successful synthetic inference is *not* vehicle accuracy or driving approval.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import inspect
import json
import multiprocessing
import os
import re
from pathlib import Path
from contextlib import ExitStack, contextmanager, nullcontext
import shutil
import signal
import sys
import tempfile
import time

from openpilot.tools.jetson.nexo_n16_diagnostics import (
  TIMELINE, Timeline, assess_feasibility, classify_trial, hud_observer_contract, read_report,
  guard_load_sample, guard_load_window, save_json, system_sample,
)

ROOT = Path('/opt/carrot-jetlink')
N16_SOURCE = ROOT / 'cache/nexo-n16-download/carrot-n16.onnx'
MODEL_SHA = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
MODEL_BYTES = 814591107
DISK_MIN = 4 * 1024 ** 3
# Original ~815 MB ONNX is staged once for CPU-only parity, then discarded.
# Retain the existing 1.5 GiB runtime disk floor throughout the trial.
CPU_PARITY_DISK_MIN = 3 * 1024 ** 3
DISK_FLOOR = 1536 * 1024 ** 2
MEMORY_MIN = 5 * 1024 ** 3
MEMORY_FLOOR = 2 * 1024 ** 3
SAMPLES_MAX = 10
# Wall-clock budgets for the entire worker, including model/session preparation.
TRIAL_TIMEOUT_S, MAX_TRIAL_TIMEOUT_S = 900, 1200
STATEFUL_CPU_TIMEOUT_S, MAX_STATEFUL_CPU_TIMEOUT_S = 3600, 7200


class TrialTimeLimit(TimeoutError):
  """The bounded trial expired, independently of SSH and worker errors."""


def trial_time_limit(requested: int | None, stateful_cpu: bool) -> int:
  default, maximum = ((STATEFUL_CPU_TIMEOUT_S, MAX_STATEFUL_CPU_TIMEOUT_S) if stateful_cpu
                      else (TRIAL_TIMEOUT_S, MAX_TRIAL_TIMEOUT_S))
  if requested is None:
    return default
  if type(requested) is not int or not 60 <= requested <= maximum:
    raise ValueError(f'Time budget must be an integer between 60 and {maximum} seconds')
  return requested


def cpu_frame_progress(phase: str, *, first_frame_only=False) -> dict:
  from openpilot.tools.jetson.nexo_n16_cpu_precision import FRAMES
  frames = 1 if first_frame_only else FRAMES
  for prefix, stage in (('stateful_cpu_reference_frame_', 'reference'), ('stateful_cpu_frame_', 'split'),
                        ('gpu_frame_', 'split_gpu')):
    index = phase.removeprefix(prefix)
    if index != phase and index.isdecimal() and int(index) < frames:
      # The worker emits its zero-based marker BEFORE computing the frame.
      return {'stage': stage, 'current_frame': int(index) + 1, 'frames_per_stage': frames}
  return {'stage': None, 'current_frame': None, 'frames_per_stage': frames}


def validate_build_profile(workspace_mib: int | None, optimization_level: int) -> int | None:
  """Only bounded experiment settings; never modify the installed builder defaults."""
  if workspace_mib is not None and (type(workspace_mib) is not int or not 256 <= workspace_mib <= 1024):
    raise ValueError('workspace_mib must be between 256 and 1024 MiB')
  if type(optimization_level) is not int or not 0 <= optimization_level <= 3:
    raise ValueError('optimization_level must be 0..3')
  return workspace_mib * (1024 ** 2) if workspace_mib is not None else None


def digest(path: Path) -> str:
  value = hashlib.sha256()
  # One reusable buffer, rather than allocating a fresh multi-MiB bytes
  # object on every read of the 815 MB model.
  buffer = bytearray(1024 * 1024)
  view = memoryview(buffer)
  with path.open('rb', buffering=0) as source:
    while (count := source.readinto(buffer)):
      value.update(view[:count])
  return value.hexdigest()


def mem_available() -> int:
  for row in Path('/proc/meminfo').read_text().splitlines():
    if row.startswith('MemAvailable:'):
      return int(row.split()[1]) * 1024
  return 0


def patch_stateful_images(model):
  """Port of Carrot's stateful-image patch; no new model/weights or arithmetic.

  Source: ajouatom/openpilot carrot-wip
  third_party/jetlink/jetlink/onnx_patch.py:patch_stateful_images.
  Byte-preserving queue operations are exactly representable in FP16 (0..255).
  """
  from onnx import TensorProto, helper

  graph = model.graph
  inputs = {value.name: value for value in graph.input}
  promoted = {'new_img', 'state_img_q'}
  if any(name not in inputs or inputs[name].type.tensor_type.elem_type != TensorProto.UINT8
         for name in promoted):
    raise ValueError('Expected UINT8 new_img and state_img_q')
  for node in graph.node:
    affected = [name for name in node.input if name in promoted]
    if not affected:
      continue
    if node.domain:
      raise ValueError('Unknown image queue domain: ' + node.domain)
    if node.op_type == 'Cast':
      to = next((helper.get_attribute_value(attr) for attr in node.attribute if attr.name == 'to'), None)
      if to not in (TensorProto.FLOAT16, TensorProto.FLOAT):
        raise ValueError('Image queue Cast must target floating point')
      continue
    if node.op_type == 'Concat':
      valid = all(name in promoted for name in node.input)
    else:
      valid = (node.op_type in ('Slice', 'Unsqueeze', 'Squeeze', 'Gather', 'Reshape',
                                'Transpose', 'Identity') and node.input[0] in promoted
               and len(affected) == 1)
    if not valid:
      raise ValueError('Unsupported image queue operation: ' + node.op_type)
    promoted.update(node.output)
  if 'next_state_img_q' not in promoted:
    raise ValueError('Image queue output is not derived from image inputs')
  for value in [*graph.input, *graph.value_info, *graph.output]:
    if value.name in promoted:
      if value.type.tensor_type.elem_type != TensorProto.UINT8:
        raise ValueError('Image queue tensor is not UINT8: ' + value.name)
  for value in [*graph.input, *graph.value_info, *graph.output]:
    if value.name in promoted:
      value.type.tensor_type.elem_type = TensorProto.FLOAT16
  return model


def _vendor_builder(release: Path):
  sys.path[:0] = [str(release), str(release / 'carrot-server/third_party/jetlink')]
  from jetlink.server.backends.trt import build
  return build


def _validate_staged_patch(path):
  if path is None or path.is_symlink() or not path.is_file() or path.stat().st_size < 100_000_000:
    raise RuntimeError('N16 staged ONNX patch missing or invalid')


@contextmanager
def _checked_builder_input(source, patched, stage, status):
  """Supply only the pinned builder's lazy patch_file import in a fresh child."""
  from types import ModuleType
  from openpilot.tools.jetson.nexo_n16_prepatch_cache import verify_model, PATCHED_SHA

  key = 'jetlink.onnx_patch'
  if key in sys.modules or 'onnx' in sys.modules:
    raise RuntimeError('Expected an isolated builder without Python ONNX')
  if patched != stage / 'n16-prepatched.onnx' or patched.is_symlink() or patched.stat().st_mode & 0o222:
    raise ValueError('Expected the read-only staged N16 prepatch')
  original = patched.stat()
  consumed = False

  def link_checked(src, dst):
    nonlocal consumed
    destination = Path(dst)
    if (consumed or Path(src) != source or source.is_symlink()
        or destination.name != 'patched.onnx' or destination.parent.parent != stage
        or destination.parent.is_symlink()):
      raise ValueError('Unexpected native N16 patch request')
    os.link(patched, destination, follow_symlinks=False)
    if destination.is_symlink() or not os.path.samestat(original, destination.stat()):
      raise ValueError('N16 prepatch file changed during handoff')
    verify_model(destination, digest)
    consumed = True
    status['builder_input_sha256'] = PATCHED_SHA
    return str(destination)

  # build_engine imports this function locally. Keep its native parser,
  # weights lifetime, timing cache and serializer intact, even on errors.
  adapter = ModuleType(key)
  adapter.patch_file = link_checked
  sys.modules[key] = adapter
  try:
    yield
    if not consumed or 'onnx' in sys.modules:
      raise RuntimeError('Unverified native builder handoff')
  finally:
    del sys.modules[key]


def _vendor(release: Path, prepatched: Path | None = None, *, source_model: Path | None = None):
  build = _vendor_builder(release)
  from jetlink import onnx_patch

  if not (hasattr(onnx_patch, 'patch_file') and hasattr(onnx_patch, 'patch_uint8_inputs')
          and hasattr(onnx_patch, 'needs_patch') and hasattr(build, 'build_engine')):
    raise RuntimeError('Pinned Carrot TensorRT patch/builder contract changed')
  source = inspect.getsource(onnx_patch.patch_file)
  if 'patch_uint8_inputs(model)' not in source:
    raise RuntimeError('Carrot patch_file dispatch contract changed; refusing monkeypatch')
  # Change the function in this isolated subprocess ONLY, not the live install.
  onnx_patch.IMG_INPUTS = tuple(dict.fromkeys((*onnx_patch.IMG_INPUTS, 'new_img', 'state_img_q')))
  onnx_patch.patch_uint8_inputs = patch_stateful_images
  if prepatched is not None:
    # The ONNX parser's 800+ MB Python object was released by a short-lived
    # CPU-only subprocess. The builder gets the checked file by hardlink rather
    # than loading/rewriting the graph in this already memory-heavy process.
    _validate_staged_patch(prepatched)
    def link_prepatched(src, dst, check=True):
      if Path(src).resolve() != (source_model or N16_SOURCE).resolve():
        raise RuntimeError('N16 patch source changed during split builder')
      if Path(dst).exists() or Path(dst).is_symlink():
        raise RuntimeError('N16 patch destination already exists')
      os.link(prepatched, dst)
      return str(dst)
    onnx_patch.patch_file = link_prepatched
  return build


def prepare_onnx_separately(source: Path, output: Path, strip_tinygrad_ops, on_phase=None) -> None:
  """Trusted ONNX graph rewrite in a separate memory-reclaimable process."""
  import onnx
  if source.is_symlink() or not source.is_file():
    raise ValueError('N16 source file must be a regular non-symlink')
  mark = on_phase if on_phase is not None else (lambda *_: None)
  mark('onnx_load')
  model = onnx.load(str(source))
  mark('onnx_retype')
  strip_tinygrad_ops(model)
  patch_stateful_images(model)
  # The object-form ONNX checker serializes the entire protobuf to bytes.
  # Save once, release Python's large graph, then validate the actual file.
  # The subprocess still exits before the TensorRT builder starts.
  import gc
  mark('onnx_save')
  onnx.save(model, str(output))
  del model
  gc.collect()
  mark('onnx_check_file')
  onnx.checker.check_model(str(output), full_check=False)
  mark('onnx_prepatch_complete')


def _prepatch_worker(release: Path, stage: Path, measure_memory=False):
  """CPU-only ONNX rewrite. Exits before TensorRT is imported in build worker."""
  output = stage / 'n16-prepatched.onnx'
  try:
    sys.path.insert(0, str(release / 'carrot-server/third_party/jetlink'))
    from jetlink.onnx_patch import strip_tinygrad_ops
    observations = []
    def phase_sample(phase):
      save_json(stage / 'prepatch-phase.json', {'phase': phase})
      if measure_memory:
        import resource
        from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
        observations.append({'phase': phase, 'monotonic_s': time.monotonic(),
                             'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                             **meminfo_bytes(fields=('MemAvailable',))})
    prepare_onnx_separately(N16_SOURCE, output, strip_tinygrad_ops, on_phase=phase_sample)
    if output.is_symlink() or not 100_000_000 <= output.stat().st_size <= 2_000_000_000:
      raise ValueError('Prepatched ONNX file size outside bounded trial profile')
    receipt = {'ok': True, 'bytes': output.stat().st_size, 'source_model_sha256': MODEL_SHA}
    if measure_memory:
      receipt.update(phase_memory=observations, patched_sha256=digest(output),
                     onnx_file_checked=True, engine_build_attempted=False)
    save_json(stage / 'prepatch-status.json', receipt)
  except BaseException as error:
    save_json(stage / 'prepatch-status.json', {'ok': False,
                                               'error': f'{type(error).__name__}: {error}'[:500]})
    raise



def validate_prepatch_only(enabled, *, incompatible):
  if type(enabled) is not bool or (enabled and incompatible):
    raise ValueError('CPU prepatch-only cannot combine with engine or partition options')


def _prepatch_only_worker(release, stage):
  """No TensorRT import or builder path; output is deleted by guarded parent."""
  os.setsid()
  status = {'state': 'running', 'phase': 'onnx_patch_separate_process',
            'prepatch_only': True, 'engine_build_attempted': False,
            'gpu_inference_verified': False, 'gpu_parity_verified': False,
            'production_engine_published': False, 'production_activation_allowed': False,
            'vehicle_control_enabled': False, 'hud_prediction_enabled': False}
  _store(stage / 'result.json', status)
  try:
    verify_whole_vendor(release)
    if digest(N16_SOURCE) != MODEL_SHA:
      raise ValueError('N16 source SHA mismatch before CPU prepatch')
    _prepatch_worker(release, stage, measure_memory=True)
    receipt = read_report(stage / 'prepatch-status.json')
    if (receipt.get('ok') is not True or receipt.get('onnx_file_checked') is not True
        or receipt.get('engine_build_attempted') is not False
        or (stage / 'n16-trial.plan').exists()):
      raise RuntimeError('CPU-only prepatch did not produce a checked no-build receipt')
    status.update(state='cpu_prepatch_complete', phase='cpu_prepatch_complete',
                  prepatch_receipt=receipt)
  except BaseException as error:
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:800])
  _store(stage / 'result.json', status)


def _store(path: Path, value: dict):
  temporary = path.with_suffix('.tmp')
  temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
  os.replace(temporary, path)


def validate_whole_carrot_mode(enabled, *, split_builder, workspace_mib, optimization_level,
                               tactic_dram_mib, other_mode, allow_tighter_tactic=False, lean_opt3=False):
  """Explicit native whole-model profiles, without raising memory limits."""
  if type(enabled) is not bool:
    raise ValueError('Whole Carrot probe flag must be boolean')
  if lean_opt3:
    if (not enabled or not split_builder or workspace_mib != 256 or other_mode or allow_tighter_tactic
        or (optimization_level, tactic_dram_mib) != (3, 256)):
      raise ValueError('Lean Opt3 requires an isolated opt3/tactic256 whole build')
    return
  if enabled and (not split_builder or workspace_mib != 256 or other_mode
                  or (optimization_level, tactic_dram_mib) not in (((3, 512), (0, 256), (0, 128))
                      if allow_tighter_tactic is True else ((3, 512), (0, 256)))):
    raise ValueError('Whole Carrot probe requires split builder, workspace 256, opt3/tactic 512 or opt0/tactic 256, and no partition/detach mode')


def whole_low_memory_profile(enabled, optimization_level, tactic_dram_mib):
  return enabled is True and (optimization_level, tactic_dram_mib) == (0, 256)


def validate_tighter_tactic_mode(tactic_dram_mib, *, whole_carrot_probe, split_builder,
                                workspace_mib, optimization_level, no_compilation_cache,
                                reuse_checked_prepatch, host_arena_bound, parser_memory_probe, prepatch_only):
  if tactic_dram_mib != 128:
    return False
  if not (type(tactic_dram_mib) is int and whole_carrot_probe is True and split_builder is True
          and type(workspace_mib) is int and workspace_mib == 256
          and type(optimization_level) is int and optimization_level == 0
          and no_compilation_cache is True and reuse_checked_prepatch is True
          and host_arena_bound is False and parser_memory_probe is False and prepatch_only is False):
    raise ValueError('Tactic128 requires isolated whole opt0, checked ONNX reuse and no compilation cache')
  return True


def verify_whole_vendor(release):
  from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS, VENDOR, blob_id, read_bounded, PINNED_CARROT_COMMIT
  manifest = json.loads(read_bounded(release / 'NEXO_RUNTIME.json'))
  if not isinstance(manifest, dict) or manifest.get('carrot_commit') != PINNED_CARROT_COMMIT:
    raise ValueError('Whole Carrot probe vendor manifest mismatch')
  if not all(blob_id(read_bounded(release / VENDOR / name)) == expected for name, expected in BLOBS.items()):
    raise ValueError('Whole Carrot probe vendor source mismatch')
  return PINNED_CARROT_COMMIT


def verify_whole_plan_receipt(plan, receipt):
  if (not isinstance(receipt, dict) or receipt.get('state') != 'whole_plan_built'
      or receipt.get('model_sha256') != MODEL_SHA
      or receipt.get('production_engine_published') is not False
      or plan.is_symlink() or not plan.is_file() or not 0 < plan.stat().st_size <= 2 * 1024**3
      or receipt.get('engine_bytes') != plan.stat().st_size
      or receipt.get('engine_sha256') != digest(plan)):
    raise ValueError('Whole Carrot plan identity or build completion mismatch')


def _build_whole_plan(release, stage, plan, prepatched, workspace, optimization_level,
                      split_builder, tactic_dram_mib, status, *, isolated=False, no_compilation_cache=False, trace=None):
  # Import GPU/TensorRT only after the large ONNX model object is released.
  import tensorrt as trt
  if trt.__version__ != '10.3.0':
    raise ValueError('Unverified TensorRT version')
  lean = status.get('lean_builder') is True
  late_trim = status.get('late_trim_requested') is True
  strip_refit = status.get('strip_refit_requested') is True
  if (trace is not None) != (status.get('tactic_trace_requested') is True) or (trace is not None and not strip_refit):
    raise ValueError('Invalid private allocation trace')
  if strip_refit and not late_trim:
    raise ValueError('Stripped plan requires Late Trim')
  if late_trim and (not lean or optimization_level != 3):
    raise ValueError('Late trim requires the isolated Opt3 builder')
  if lean:
    if not (isolated and no_compilation_cache and status.get('checked_prepatch_reused') is True
            and optimization_level in (0, 3) and tactic_dram_mib == 256 and workspace == 256 * 1024**2):
      raise ValueError('Lean builder requires an isolated checked tactic256 profile')
    from openpilot.tools.jetson.carrot_external_trial import enable_phase_observation
    from openpilot.tools.jetson.nexo_n16_parser_memory import builder_memory_snapshot
    from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS, blob_id, read_bounded
    build = _vendor_builder(release)
    if blob_id(read_bounded(Path(build.__file__))) != BLOBS['server/backends/trt/build.py']:
      raise RuntimeError('Loaded TensorRT builder differs from reviewed source')
    from openpilot.tools.jetson.nexo_n16_host_allocator import glibc_sampler
    sample_heap = glibc_sampler()
    enable_phase_observation(build, stage, host_sample=sample_heap)
    if trace is not None:
      from openpilot.tools.jetson.nexo_n16_tactic_trace import instrument, read_counts, validate_trace
      allocator = instrument(build, trace)
    if late_trim:
      from openpilot.tools.jetson.nexo_n16_host_allocator import install_late_trim
      on_returned = install_late_trim(build, stage, MEMORY_FLOOR, sample_heap, sample_finish=strip_refit,
                                      pressure_trim=trace is not None and status.get('pressure_trim_requested') is True)
  else:
    build = _vendor(release, prepatched=prepatched)
  status.update(phase='tensorrt_build', optimization_level=optimization_level,
                split_builder=split_builder,
                tactic_dram_mib=tactic_dram_mib,
                cuda_module_loading=os.environ.get('CUDA_MODULE_LOADING', 'unset'),
                workspace_mib=(workspace // (1024 ** 2) if workspace is not None else 'vendor_default'))
  _store(stage / 'result.json', status)
  previous_progress = {'phase': None, 'fraction': -1.0}

  def build_progress(phase, fraction, detail):
    if phase not in ('patch', 'parse', 'build'):
      return
    if lean and phase == 'parse':
      # Both events are emitted by build.py outside TensorRT callbacks.
      status['before_parse' if fraction == 0 else 'after_parse'] = builder_memory_snapshot()
    mapped = {'patch': 'tensorrt_patch', 'parse': 'tensorrt_parse',
              'build': 'tensorrt_engine_build'}[phase]
    # Avoid frequent disk writes from the TensorRT progress callback.
    fraction = max(0.0, min(float(fraction), 1.0))
    if mapped != previous_progress['phase'] or fraction - previous_progress['fraction'] >= 0.1:
      previous_progress.update(phase=mapped, fraction=fraction)
      status.update(phase=mapped, progress=round(fraction, 3))
      if isolated:
        status['builder_progress_detail'] = str(detail)[:200]
      _store(stage / 'result.json', status)

  # Preserve pinned Carrot builder and only constrain this isolated trial.
  from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder
  tighter = tactic_dram_mib == 128
  if tighter and not (isolated and no_compilation_cache and status.get('checked_prepatch_reused') is True
                      and optimization_level == 0 and workspace == 256 * 1024**2):
    raise ValueError('Tactic128 requires verified isolated prepatch and unchanged workspace')
  low_memory = tighter or lean or whole_low_memory_profile(isolated, optimization_level, tactic_dram_mib)
  if no_compilation_cache and not low_memory:
    raise ValueError('Compilation-cache experiment requires isolated whole opt0/tactic256')
  def cache_verified():
    if lean:
      if not status.get('builder_input_sha256') or 'onnx' in sys.modules:
        raise RuntimeError('Lean ONNX handoff missing before serialization')
      status['before_serialization'] = builder_memory_snapshot()
      if status['before_serialization'].get('MemAvailable_bytes', 0) < MEMORY_FLOOR:
        _store(stage / 'result.json', status)
        raise RuntimeError('N16 trial memory reserve below 2 GiB; stopping')
      if strip_refit:
        status['strip_refit_verified'] = True
      status.update(serialization_entry_verified=True, engine_build_attempted=True,
                    effective_optimization_level=optimization_level)
    status['compilation_cache_disabled_verified'] = True
    if tighter:
      status['tactic128_effective_verified'] = True
    _store(stage / 'result.json', status)
  cache_options = ({'no_compilation_cache': True, 'on_verified': cache_verified}
                   if no_compilation_cache else {})
  if lean:
    cache_options['verify_lean_level'] = optimization_level
    if late_trim:
      cache_options['on_returned'] = on_returned
      if strip_refit:
        cache_options['strip_refit'] = True
        if trace is not None:
          cache_options['allocator'] = allocator
  if tighter:
    cache_options['allow_tighter_tactic'] = True
  bounds = (bounded_vendor_builder(build, tactic_dram_mib, allow_low_memory=True, **cache_options) if low_memory else
            bounded_vendor_builder(build, tactic_dram_mib)
            if tactic_dram_mib is not None else nullcontext())
  options = {'timing_cache': str(stage / 'whole-carrot-timing.cache')} if isolated else {}
  if isolated:
    status.update(engine_build_attempted=not lean, whole_carrot_builder_process_isolated=True)
    _store(stage / 'result.json', status)
  handoff = _checked_builder_input(N16_SOURCE, prepatched, stage, status) if lean else nullcontext()
  with handoff, bounds:
    build.build_engine(N16_SOURCE, plan, report=build_progress,
                       fp16=True, optimization_level=optimization_level,
                       workspace=workspace,
                       meta_extra={'experimental': True, 'vehicle_control_enabled': False,
                                   'bounded_memory_trial': workspace is not None,
                                   'tactic_dram_mib': tactic_dram_mib,
                                   'single_builder_thread': tactic_dram_mib is not None,
                                   'single_aux_stream': tactic_dram_mib is not None}, **options)
  if trace is not None:
    status['trt_requests'] = read_counts(trace)
    validate_trace(status['trt_requests'])
  if lean:
    if not status.get('serialization_entry_verified'):
      raise RuntimeError('Native serialization entry was not verified')
    if late_trim:
      marker = read_report(stage / 'late-trim.json')
      if marker.get('state') != 'trim_measured' or marker.get('plan_returned') is not True:
        raise RuntimeError('No verified native return for late trim')
    status['after_build'] = builder_memory_snapshot()
  if isolated:
    receipt = {'state': 'whole_plan_built', 'model_sha256': MODEL_SHA,
               'engine_bytes': plan.stat().st_size, 'engine_sha256': digest(plan),
               'production_engine_published': False,
               'timing_cache_written': (stage / 'whole-carrot-timing.cache').is_file()}
    if strip_refit:
      receipt.update(strip_refit_verified=status['strip_refit_verified'],
                     builder_input_sha256=status['builder_input_sha256'])
    save_json(stage / 'whole-plan-result.json', receipt)
    status.update(phase='whole_carrot_builder_exit', whole_plan_built=True)
    _store(stage / 'result.json', status)


def _whole_builder_child(release, stage, plan, prepatched, status, optimization_level=3, tactic_dram_mib=512,
                         parser_memory_probe=False, no_compilation_cache=False, host_arena_bound=False, trace=None):
  # Inherit the enclosing trial's process group and watchdog; never create a
  # separate session. Exit before the engine loader imports TensorRT.
  try:
    status.update(builder_pid=os.getpid(), phase='whole_carrot_builder_verify')
    _store(stage / 'result.json', status)
    verify_whole_vendor(release)
    if host_arena_bound:
      from openpilot.tools.jetson.nexo_n16_host_allocator import apply_arena_bound
      if not (no_compilation_cache and not parser_memory_probe
              and status.get('checked_prepatch_reused') is True
              and whole_low_memory_profile(True, optimization_level, tactic_dram_mib)):
        raise ValueError('Host arena bound requires verified reused ONNX and isolated opt0/tactic256')
      status['host_allocator'] = apply_arena_bound()
      _store(stage / 'result.json', status)
    validate_whole_carrot_mode(True, split_builder=True, workspace_mib=256,
                              optimization_level=optimization_level, tactic_dram_mib=tactic_dram_mib, other_mode=False,
                              lean_opt3=status.get('lean_builder') is True and optimization_level == 3,
                              allow_tighter_tactic=tactic_dram_mib == 128 and no_compilation_cache
                              and status.get('checked_prepatch_reused') is True)
    if parser_memory_probe:
      from openpilot.tools.jetson.nexo_n16_parser_memory import builder_memory_snapshot, measure_heap_trim, run_parser_probe
      if not whole_low_memory_profile(True, optimization_level, tactic_dram_mib):
        raise ValueError('Parser memory probe requires whole opt0/tactic256')
      def parser_phase(phase):
        status.update(phase=phase, engine_build_attempted=False)
        _store(stage / 'result.json', status)
      # The model was checked before entering this child. The probe parses a
      # file directly and never calls the builder's Python ONNX patcher.
      _validate_staged_patch(prepatched)
      status.update(run_parser_probe(_vendor_builder(release), prepatched, parser_phase,
                                     snapshot=builder_memory_snapshot,
                                     measure=lambda: measure_heap_trim(snapshot=builder_memory_snapshot)))
      _store(stage / 'result.json', status)
      return
    _build_whole_plan(release, stage, plan, prepatched, 256 * 1024**2, optimization_level, True,
                      tactic_dram_mib, status, isolated=True, **({'trace': trace} if trace is not None else {}),
                      **({'no_compilation_cache': True} if no_compilation_cache else {}))
  except BaseException as error:
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:1000])
    _store(stage / 'result.json', status)
    raise


def _worker(release: Path, stage: Path, samples: int, workspace: int | None,
            optimization_level: int, split_builder: bool, tactic_dram_mib: int | None,
            partition_plan_only: bool = False, partition_extract_only: bool = False,
            partition_parity_only: bool = False, partition_boundary_diagnose_only: bool = False,
            partition_cut: int = 364, partition_stateful_cpu_only: bool = False, partition_gpu_parity: bool = False, trace_targets=(),
             carrot_builder_profile: bool = False, whole_carrot_probe: bool = False,
             parser_memory_probe: bool = False, no_compilation_cache: bool = False,
             reuse_checked_prepatch: bool = False, host_arena_bound: bool = False, lean_builder: bool = False,
             late_trim: bool = False, strip_refit: bool = False, trace=None, pressure_trim=False, headroom=False, whole_replay=False):
  os.setsid()
  if tactic_dram_mib is not None:
    os.environ.setdefault('CUDA_MODULE_LOADING', 'LAZY')
  status = {'state': 'running', 'phase': 'imports', 'gpu_inference_verified': False,
            'vehicle_control_enabled': False, 'hud_prediction_enabled': False,
            'partition_cut': partition_cut, 'production_engine_published': False}
  engine = None
  prepatched = None
  try:
    from openpilot.tools.jetson.nexo_n16_registry import load_registry
  except BaseException as error:
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:600])
    _store(stage / 'result.json', status)
    return
  try:
    spec, _ = load_registry()
    if strip_refit and not (late_trim and whole_carrot_probe and lean_builder and samples == 3 and optimization_level == 3):
      raise ValueError('Invalid stripped N16 worker profile')
    if spec['sha256'] != MODEL_SHA or spec['nbytes'] != MODEL_BYTES:
      raise ValueError('Pinned N16 contract mismatch')
    if digest(N16_SOURCE) != MODEL_SHA:
      raise ValueError('N16 source SHA mismatch before build')
    if partition_gpu_parity:
      from openpilot.tools.jetson.nexo_n16_split_gpu import run_offline
      def gpu_phase(name):
        status['phase'] = name
        _store(stage / 'result.json', status)
      options = {'carrot_profile': True} if carrot_builder_profile else {}
      status.update(run_offline(stage, release, N16_SOURCE,
                                read_report(ROOT / 'cache/nexo-n16-stateful-cpu-parity-result.json'), gpu_phase, trace_targets, **options))
      return
    if partition_stateful_cpu_only:
      from openpilot.tools.jetson.nexo_n16_cpu_precision import run_stateful_cpu
      status.update(engine_build_attempted=False, gpu_inference_verified=False)
      def stateful_phase(phase):
        status['phase'] = phase
        status['cpu_memory_stages'] = read_report(stage / 'stateful-cpu-memory.json')
        _store(stage / 'result.json', status)
      status.update(run_stateful_cpu(N16_SOURCE, release, partition_cut, stateful_phase, stage=stage))
      return
    if partition_plan_only:
      # CPU-only graph boundary analysis. Never launch TensorRT or GPU.
      status.update(phase='onnx_partition_plan', engine_build_attempted=False)
      _store(stage / 'result.json', status)
      from openpilot.tools.jetson.nexo_n16_partition_plan import inspect_pinned_model
      status.update(inspect_pinned_model(N16_SOURCE, release))
      status['phase'] = 'onnx_partition_plan'
      status['gpu_inference_verified'] = False
      status['production_engine_published'] = False
      return
    if partition_extract_only:
      # Keep graph extraction CPU-only, with one ONNX load per child process.
      # The protected parent may publish only after its final Offroad check.
      from openpilot.tools.jetson.nexo_n16_partition_extract import (
        ALLOWED_N16_CUTS, half_worker, verify_exported_halves,
      )
      if type(partition_cut) is not int or partition_cut not in ALLOWED_N16_CUTS:
        raise ValueError('Unsupported N16 partition cut')
      output_dir = stage / 'partition-export'
      output_dir.mkdir(mode=0o700)
      for side in ('left', 'right'):
        status.update(phase='onnx_extract_' + side, engine_build_attempted=False,
                      partition_extract_only=True)
        _store(stage / 'result.json', status)
        job = multiprocessing.get_context('spawn').Process(
          target=half_worker,
          args=(N16_SOURCE, release, output_dir, side, MODEL_SHA, partition_cut))
        job.start()
        job.join()
        if job.exitcode != 0:
          raise RuntimeError('N16 ' + side + ' ONNX extraction failed; '
                             'temporary artifacts will be deleted')
      status.update(phase='onnx_partition_verify')
      _store(stage / 'result.json', status)
      status.update(verify_exported_halves(output_dir, partition_cut))
      status['phase'] = 'onnx_partition_extract'
      return
    if partition_parity_only:
      # Three separate ONNX Runtime CPU sessions (original, left, right).
      # The guardian parent watches this worker and all of its children.
      from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import run_cpu_parity
      status.update(phase='n16_cpu_parity_preflight', partition_parity_only=True,
                    engine_build_attempted=False, gpu_inference_verified=False)
      _store(stage / 'result.json', status)
      def on_cpu_phase(phase):
        status['phase'] = phase
        _store(stage / 'result.json', status)
      status.update(run_cpu_parity(release, stage, on_cpu_phase, cut=partition_cut))
      return
    if partition_boundary_diagnose_only:
      # CPU-only diagnostic; external AI / driving / production engine off.
      from openpilot.tools.jetson.nexo_n16_partition_boundary_diagnose import run_boundary_diagnosis
      status.update(phase='n16_boundary_diagnosis_preflight',
                    partition_boundary_diagnose_only=True,
                    engine_build_attempted=False, gpu_inference_verified=False)
      _store(stage / 'result.json', status)
      def boundary_phase(phase):
        status['phase'] = phase
        _store(stage / 'result.json', status)
      status.update(run_boundary_diagnosis(
        release, stage, boundary_phase, cut=partition_cut))
      return
    if reuse_checked_prepatch:
      from openpilot.tools.jetson.nexo_n16_prepatch_cache import stage_checked
      verify_whole_vendor(release)
      status.update(phase='verify_reused_prepatch', split_builder=True, checked_prepatch_reused=False)
      _store(stage / 'result.json', status)
      prepatched = stage_checked(ROOT / 'cache', stage, digest)
      status.update(checked_prepatch_reused=True, cpu_prepatch_skipped=True)
      _store(stage / 'result.json', status)
    elif split_builder:
      status.update(phase='onnx_patch_separate_process', split_builder=True)
      _store(stage / 'result.json', status)
      subprocess_worker = multiprocessing.get_context('spawn').Process(
        target=_prepatch_worker, args=(release, stage))
      subprocess_worker.start()
      subprocess_worker.join()
      if subprocess_worker.exitcode != 0:
        checked = read_report(stage / 'prepatch-status.json')
        raise RuntimeError('N16 isolated ONNX patch failed: ' +
                           str(checked.get('error', 'missing result'))[:300])
      prepatched = stage / 'n16-prepatched.onnx'
      if not read_report(stage / 'prepatch-status.json').get('ok'):
        raise RuntimeError('N16 isolated ONNX patch did not confirm completion')
    plan = stage / 'n16-trial.plan'
    if whole_carrot_probe:
      if lean_builder:
        status['lean_builder'] = True
        if late_trim:
          status['late_trim_requested'] = True
          if strip_refit:
            status['strip_refit_requested'] = True
            if trace is not None:
              from openpilot.tools.jetson.nexo_n16_tactic_trace import driver_enabled
              status.update(tactic_trace_requested=True, pressure_trim_requested=pressure_trim,
                            driver_trace_requested=driver_enabled(trace), headroom_requested=headroom)
              if headroom:
                # Match the Carrot service's CPU thread limits only inside this disposable process tree.
                os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                status['cpu_thread_limits'] = {'OPENBLAS_NUM_THREADS': 1, 'OMP_NUM_THREADS': 1}
      status.update(phase='whole_carrot_builder_start', engine_build_attempted=False,
                    whole_carrot_builder_process_isolated=True,
                    production_activation_allowed=False, gpu_parity_verified=False)
      _store(stage / 'result.json', status)
      build_child = multiprocessing.get_context('spawn').Process(
        target=_whole_builder_child, kwargs={'trace': trace} if trace is not None else {},
        args=(release, stage, plan, prepatched, status, optimization_level, tactic_dram_mib, parser_memory_probe)
             + ((True, True) if host_arena_bound else (True,) if no_compilation_cache else ()))
      build_child.start()
      build_child.join()
      status.update(read_report(stage / 'result.json'))
      exitcode = build_child.exitcode
      build_child.close()
      if exitcode != 0:
        raise RuntimeError('Isolated whole Carrot builder failed: ' + str(status.get('error', exitcode))[:500])
      if parser_memory_probe:
        if (status.get('state') != 'parser_memory_probe_complete'
            or status.get('engine_build_attempted') is not False or plan.exists()
            or status.get('gpu_inference_verified') is not False):
          raise RuntimeError('Parser-only experiment did not prove no-build completion')
        _store(stage / 'result.json', status)
        return
      if no_compilation_cache and status.get('compilation_cache_disabled_verified') is not True:
        raise RuntimeError('Compilation-cache experiment missing effective flag receipt')
      if lean_builder and (status.get('effective_optimization_level') != optimization_level
                           or status.get('serialization_entry_verified') is not True):
        raise RuntimeError('Missing effective lean profile before load')
      if trace is not None:
        from openpilot.tools.jetson.nexo_n16_tactic_trace import validate_trace
        validate_trace(status.get('trt_requests', {}))
      if late_trim:
        marker = read_report(stage / 'late-trim.json')
        if strip_refit and 'at_refit_finish' not in marker:
          raise RuntimeError('Missing refit finish snapshot before load')
        if marker.get('state') != 'trim_measured' or marker.get('plan_returned') is not True:
          raise RuntimeError('Missing late trim receipt before load')
      if tactic_dram_mib == 128 and status.get('tactic128_effective_verified') is not True:
        raise RuntimeError('Tactic128 effective profile missing')
      if host_arena_bound and status.get('host_allocator', {}).get('mallopt_accepted') is not True:
        raise RuntimeError('Host allocator experiment missing accepted configuration receipt')
      receipt = read_report(stage / 'whole-plan-result.json')
      verify_whole_plan_receipt(plan, receipt)
      if strip_refit:
        from openpilot.tools.jetson.nexo_n16_prepatch_cache import PATCHED_SHA
        if (status.get('strip_refit_verified') is not True or receipt.get('strip_refit_verified') is not True
            or receipt.get('builder_input_sha256') != PATCHED_SHA or status.get('builder_input_sha256') != PATCHED_SHA):
          raise RuntimeError('Missing strip/refit identity before load')
      status.update(phase='whole_carrot_engine_load', whole_plan_built=True,
                    whole_builder_exited_before_load=True, whole_plan_receipt=receipt)
      _store(stage / 'result.json', status)
      # The build process has exited: its parser/network/tactic memory is gone.
      sys.path[:0] = [str(release), str(release / 'carrot-server/third_party/jetlink')]
    else:
      _build_whole_plan(release, stage, plan, prepatched, workspace, optimization_level,
                        split_builder, tactic_dram_mib, status)
    import numpy as np
    from jetlink.server.backends.trt.engine import TrtEngine
    engine = TrtEngine(str(plan))
    if strip_refit:
      import tensorrt as trt
      from openpilot.tools.jetson.nexo_n16_strip_refit import restore_weights
      status.update(phase='whole_carrot_identical_refit', gpu_inference_verified=False)
      _store(stage / 'result.json', status)
      status['identical_refit'] = restore_weights(trt, engine, prepatched, receipt, digest, mem_available, MEMORY_FLOOR)
      _store(stage / 'result.json', status)
    input_shapes = engine.input_shapes
    output_shapes = engine.output_shapes
    if set(input_shapes) != set(spec['input_shapes']) or set(output_shapes) != set(spec['output_shapes']):
      raise ValueError('N16 IO names mismatch')
    for name, shape in spec['input_shapes'].items():
      if list(input_shapes[name]) != shape:
        raise ValueError('N16 input shape mismatch: ' + name)
    for name, shape in spec['output_shapes'].items():
      if list(output_shapes[name]) != shape:
        raise ValueError('N16 output shape mismatch: ' + name)
    for name in input_shapes:
      inp = engine.host_input(name)
      inp.fill(0)
      if name == 'new_img':
        inp.fill(127)
    status['phase'] = 'synthetic_inference'
    _store(stage / 'result.json', status)
    durations = []
    for _ in range(samples):
      started = time.perf_counter()
      output = engine.run()
      durations.append(round((time.perf_counter() - started) * 1000, 2))
      if whole_carrot_probe and (set(output) != set(spec['output_shapes']) or any(
          list(output[name].shape) != shape for name, shape in spec['output_shapes'].items())):
        raise ValueError('Whole Carrot actual output contract mismatch')
      if any(not np.isfinite(item).all() for item in output.values()):
        raise ValueError('N16 synthetic inference produced nonfinite outputs')
    from openpilot.tools.jetson.nexo_n16_hud_observer import summarize_raw_model_output
    hud_offline_preview = summarize_raw_model_output(
      output['outputs'].reshape(-1), source='synthetic')
    status.update(state='passed', phase='synthetic_inference',
                  hud_offline_preview=hud_offline_preview,
                  gpu_inference_verified=True, samples=samples,
                  inference_ms=durations, engine_sha256=digest(plan),
                  input_count=len(input_shapes), output_count=len(output_shapes),
                  input_dtypes={k: str(engine.inputs[k].dtype) for k in input_shapes},
                  model_sha256=MODEL_SHA, note='Synthetic zeros only. No real NEXO camera or numerical accuracy comparison.')
    if whole_replay:
      from openpilot.tools.jetson.nexo_n16_whole_replay import capture
      capture(engine, stage, spec, status)
  except BaseException as error:
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:1000])
  finally:
    if engine is not None:
      try:
        engine.close()
      except Exception as error:
        status.update(state='failed', cleanup_error=type(error).__name__)
    _store(stage / 'result.json', status)


def precision_receipts(stage):
  """Atomic child receipts distinguish a finished build from a measured first frame."""
  engines, errors, times, failed = {}, {}, {}, {}
  evidence = {'engines': engines, 'precision_boundary_errors': errors, 'first_frame_left_ms': times,
              'failing_boundaries': failed}
  for build, replay in (('build_left', 'gpu_plain'), ('build_left_no_fp16', 'gpu_no_fp16')):
    receipt = read_report(stage / (build + '-result.json'))
    if receipt:
      engines[build] = receipt
    measured = read_report(stage / (replay + '-result.json'))
    if measured.get('boundary_errors'):
      errors[build] = measured['boundary_errors']
      failed[build] = [name for name, metric in errors[build].items() if metric.get('passed') is not True]
    if measured.get('first_frame_left_ms'):
      times[build] = measured['first_frame_left_ms']
    if 'fp16_on_vs_off' in measured:
      evidence['fp16_on_vs_off'] = measured['fp16_on_vs_off']
  return evidence


def readiness(guard, root: Path = ROOT, *, disk_min: int = DISK_MIN, external_spec=None):
  if not Path('/etc/nv_tegra_release').is_file():
    raise RuntimeError('Requires a real Jetson')
  if guard() is not True:
    raise RuntimeError('Comma4 verified Offroad=1, Onroad=0 and external AI OFF are required')
  release = (root / 'current').resolve(strict=True)
  configuration = (root / 'updates/nexo-ncm.json').read_bytes()
  installed = json.loads(configuration)
  if installed.get('display_only') is not True or installed.get('transport') != 'ncm-tcp':
    raise RuntimeError('Display-only USB-NCM installation required')
  if external_spec is not None:
    from openpilot.tools.jetson.carrot_external_trial import source_path
    from openpilot.tools.jetson.carrot_external_stage import protected_data
    protected_data(root)
    source_path(root, external_spec)
  else:
    source = root / 'cache/nexo-n16-download/carrot-n16.onnx'
    if source.is_symlink() or not source.is_file() or source.stat().st_size != MODEL_BYTES:
      raise RuntimeError('Verified N16 original is missing')
    if digest(source) != MODEL_SHA:
      raise RuntimeError('N16 source SHA does not match official Carrot model')
  cache = root / 'cache'
  free = shutil.disk_usage(cache).free
  memory = mem_available()
  if free < disk_min or memory < MEMORY_MIN:
    raise RuntimeError(f'Insufficient build reserves: free_disk={free}, MemAvailable={memory}. '
                       'Do not delete protected caches or rollback files.')
  return release, configuration, free, memory


def trial(guard, samples: int = 3, timeout_s: int | None = None,
          workspace_mib: int | None = None, optimization_level: int = 3,
          split_builder: bool = False, tactic_dram_mib: int | None = None,
          partition_plan_only: bool = False, partition_extract_only: bool = False,
          partition_parity_only: bool = False, partition_boundary_diagnose_only: bool = False,
          partition_cut: int = 364, partition_stateful_cpu_only: bool = False, partition_gpu_parity: bool = False,
          on_progress=None, trace_targets=None, carrot_builder_profile: bool = False, detach_short=False,
          whole_carrot_probe: bool = False, parser_memory_probe: bool = False,
          no_compilation_cache: bool = False, memory_wait_s: int = 0,
          prepatch_only: bool = False, retain_checked_prepatch: bool = False,
          reuse_checked_prepatch: bool = False, host_arena_bound: bool = False, external_frames=None, external_tactic128=False,
          external_parser_only=False, external_cache_mode=None, external_plan=None, external_donor_seed=None,
          lean_builder: bool = False, lean_opt3: bool = False, late_trim: bool = False, strip_refit: bool = False,
          tactic_trace: bool = False, pressure_trim: bool = False, driver_trace: bool = False, headroom: bool = False, display_window=None):
  if headroom and (type(memory_wait_s) is not int or memory_wait_s < 5):
    raise ValueError('Headroom comparison requires --whole-memory-wait-s between 5 and 120')
  if (type(tactic_trace) is not bool or type(pressure_trim) is not bool
      or type(headroom) is not bool or (headroom and not driver_trace)
      or type(driver_trace) is not bool or (driver_trace and pressure_trim)
      or ((pressure_trim or driver_trace) and not tactic_trace) or (tactic_trace and strip_refit is not True)):
    raise ValueError('Tactic trace requires explicit strip/refit. Pressure trim requires trace')
  trace = None
  if type(strip_refit) is not bool or (strip_refit and late_trim is not True):
    raise ValueError('Strip/refit requires explicit Late Trim')
  if type(late_trim) is not bool or (late_trim and lean_opt3 is not True):
    raise ValueError('Late trim requires explicit whole lean Opt3')
  if type(lean_opt3) is not bool or (lean_opt3 and (lean_builder is not True or samples != 3)):
    raise ValueError('Lean Opt3 requires an explicit lean builder and three synthetic probes')
  if type(lean_builder) is not bool or (lean_builder and not (
      whole_carrot_probe is True and reuse_checked_prepatch is True and no_compilation_cache is True
      and optimization_level == (3 if lean_opt3 else 0)
      and tactic_dram_mib == 256 and not host_arena_bound and not parser_memory_probe)):
    raise ValueError('Lean builder requires the isolated checked tactic256 profile and explicit optimization mode')
  if external_donor_seed is not None:
    from openpilot.tools.jetson.carrot_external_donor_seed import donor_directory
    if (not isinstance(external_donor_seed, tuple) or len(external_donor_seed) != 2
        or not all(isinstance(x, str) for x in external_donor_seed)
        or not re.fullmatch('[0-9a-f]{64}', external_donor_seed[1])
        or external_cache_mode != 'native-seeded' or external_frames != 140 or external_plan is not None):
      raise ValueError('Donor seed requires explicit native-seeded research and independent provenance digest')
    donor_directory(external_donor_seed[0])
  if external_plan is not None:
    from openpilot.tools.jetson.carrot_external_plan import plan_path
    if (not isinstance(external_plan, tuple) or len(external_plan) != 2 or not all(isinstance(x, str) for x in external_plan)
        or not re.fullmatch('[0-9a-f]{64}', external_plan[1]) or external_frames != 140 or external_cache_mode or external_parser_only):
      raise ValueError('A reviewed plan and independent provenance digest require isolated 3-to-140 replay')
    plan_path(external_plan[0])
  if external_cache_mode not in (None, 'existing', 'pair', 'workspace', 'native', 'native-split', 'native-seeded', 'native-cold512', 'heap-trim', 'split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three') or (external_cache_mode and
      (external_frames != (140 if external_cache_mode in ('workspace', 'native', 'native-split', 'native-seeded', 'native-cold512') else 3) or external_tactic128 or external_parser_only)):
    if external_cache_mode in ('heap-trim', 'split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
      raise ValueError('External build mode requires its isolated reviewed frame count and tactic256 profile')
    raise ValueError('Timing cache reuse requires the isolated three-frame tactic256 profile')
  if type(external_tactic128) is not bool or (external_tactic128 and external_frames != 3):
    raise ValueError("External tactic128 requires the isolated replay of three frames")
  if type(external_parser_only) is not bool or (external_parser_only and external_frames is not None):
    raise ValueError('Choose a parser-only study or an external replay')
  external = external_frames is not None or external_parser_only
  if external:
    from openpilot.tools.jetson.carrot_external_trial import MODEL_ID, trial_spec, worker as external_worker
    if (not external_parser_only and (type(external_frames) is not int or external_frames not in (3, 140))) or any((
        samples != 3, workspace_mib is not None, optimization_level != 3, split_builder, tactic_dram_mib is not None,
        partition_plan_only, partition_extract_only, partition_parity_only, partition_boundary_diagnose_only,
        partition_cut != 364, partition_stateful_cpu_only, partition_gpu_parity, trace_targets is not None,
        carrot_builder_profile, detach_short, whole_carrot_probe, parser_memory_probe, no_compilation_cache,
        memory_wait_s, prepatch_only, retain_checked_prepatch, reuse_checked_prepatch, host_arena_bound)):
      raise ValueError('External candidate requires its isolated replay profile')
    catalog, external_spec = trial_spec()
  from openpilot.tools.jetson.nexo_n16_prepatch_cache import validate_options
  validate_options(retain_checked_prepatch, reuse_checked_prepatch, prepatch_only=prepatch_only,
                   no_compilation_cache=no_compilation_cache)
  from openpilot.tools.jetson.nexo_n16_host_allocator import validate_host_arena_mode, reconcile_worker_receipt
  validate_host_arena_mode(host_arena_bound, reuse_checked_prepatch=reuse_checked_prepatch,
                           no_compilation_cache=no_compilation_cache, whole_carrot_probe=whole_carrot_probe,
                           parser_memory_probe=parser_memory_probe, prepatch_only=prepatch_only)
  validate_prepatch_only(prepatch_only, incompatible=any((whole_carrot_probe, parser_memory_probe,
    no_compilation_cache, memory_wait_s, split_builder, workspace_mib is not None, optimization_level != 3,
    tactic_dram_mib is not None, partition_plan_only, partition_extract_only, partition_parity_only,
    partition_boundary_diagnose_only, partition_stateful_cpu_only, partition_gpu_parity,
    carrot_builder_profile, detach_short, trace_targets is not None)))
  guarded_whole = whole_carrot_probe or prepatch_only or external
  from openpilot.tools.jetson.nexo_n16_memory_admission import (
    START_MIN, RUNTIME_FLOOR, validate_wait, wait_for_reserve, blocked_report,
  )
  validate_wait(memory_wait_s, no_compilation_cache)
  tighter = validate_tighter_tactic_mode(tactic_dram_mib, whole_carrot_probe=whole_carrot_probe,
    split_builder=split_builder, workspace_mib=workspace_mib, optimization_level=optimization_level,
    no_compilation_cache=no_compilation_cache, reuse_checked_prepatch=reuse_checked_prepatch,
    host_arena_bound=host_arena_bound, parser_memory_probe=parser_memory_probe, prepatch_only=prepatch_only)
  if type(no_compilation_cache) is not bool or (no_compilation_cache and (
      parser_memory_probe or not (lean_opt3 or tighter or whole_low_memory_profile(whole_carrot_probe, optimization_level, tactic_dram_mib)))):
    raise ValueError('Compilation-cache experiment requires whole opt0/tactic256 without parser-only mode')
  if type(parser_memory_probe) is not bool or (parser_memory_probe and not whole_low_memory_profile(
      whole_carrot_probe, optimization_level, tactic_dram_mib)):
    raise ValueError('Parser memory probe requires whole opt0/tactic256')
  validate_whole_carrot_mode(whole_carrot_probe, split_builder=split_builder, workspace_mib=workspace_mib,
                            optimization_level=optimization_level, tactic_dram_mib=tactic_dram_mib,
                            allow_tighter_tactic=tighter, lean_opt3=lean_opt3,
                            other_mode=any((partition_plan_only, partition_extract_only, partition_parity_only,
                              partition_boundary_diagnose_only, partition_stateful_cpu_only, partition_gpu_parity,
                              carrot_builder_profile, detach_short, trace_targets is not None)))
  if type(carrot_builder_profile) is not bool or (carrot_builder_profile and not partition_gpu_parity):
    raise ValueError('Carrot builder profile requires split GPU parity')
  # Do not import per-layer diagnostic graphs in the whole builder, its
  # spawned children, or the service-only memory measurement supervisor.
  cpu_bias = origin = three_way = final_output = integrated = False
  conv_replays = None
  if trace_targets is not None:
    from openpilot.tools.jetson.nexo_n16_conv_isolated import CPU_BIAS_PRESET, MIXED_PRESET, NORM_PRESET, REPLAYS
    from openpilot.tools.jetson.nexo_n16_matmul import PRESET as MATMUL_PRESET
    from openpilot.tools.jetson.nexo_n16_residual import PRESET as RESIDUAL_PRESET
    from openpilot.tools.jetson.nexo_n16_integrated_precision import PRESETS as INTEGRATED_PRESETS, TAIL_PRESET, INSPECT_PRESET
    from openpilot.tools.jetson.nexo_n16_final_output_impact import PRESET as FINAL_OUTPUT_PRESET
    from openpilot.tools.jetson.nexo_n16_fp32_reference import PRESET as FP32_PRESET, THREE_WAY_PRESET
    from openpilot.tools.jetson.nexo_n16_precision_origin import PRESET as ORIGIN_PRESET
    from openpilot.tools.jetson.nexo_n16_precision_rounding import PRESET as ROUNDING_PRESET
    from openpilot.tools.jetson.nexo_n16_precision_accumulation import PRESET as ACCUMULATION_PRESET
    from openpilot.tools.jetson.nexo_n16_gpu_trace import DEFAULT_TARGETS
    if (not partition_gpu_parity or not isinstance(trace_targets, (list, tuple)) or len(trace_targets) > 2
        or any(not isinstance(t, str) or not 0 < len(t) <= 256 for t in trace_targets)
        or len(set(trace_targets)) != len(trace_targets) or (any(t in ('encoder-stages', 'encoder-upstream', 'conv-isolated', 'conv-mixed', 'conv-cpu-bias', 'layernorm-isolated', 'matmul-isolated', 'residual-isolated', 'precision-integrated', 'precision-tail', 'precision-inspect', 'precision-origin', 'precision-rounding', 'precision-accumulation', 'precision-pair', 'precision-off', 'final-output-impact', 'precision-fp32-reference', 'precision-three-way') for t in trace_targets) and len(trace_targets) != 1)):
      raise ValueError('Left GPU trace requires split GPU mode and at most two distinct tensor names')
    trace_targets = tuple(trace_targets or DEFAULT_TARGETS)
    if trace_targets in (('precision-pair',), ('precision-off',), ('encoder-upstream',), ORIGIN_PRESET, ROUNDING_PRESET, ACCUMULATION_PRESET, FINAL_OUTPUT_PRESET, FP32_PRESET, THREE_WAY_PRESET, *INTEGRATED_PRESETS) and not carrot_builder_profile:
      raise ValueError('Selected first-frame trial requires Carrot builder profile')
    cpu_bias = trace_targets == CPU_BIAS_PRESET
    if carrot_builder_profile and (trace_targets in REPLAYS or cpu_bias):
      raise ValueError('Carrot builder profile requires original graph operations')
    conv_replays = REPLAYS.get(trace_targets)
    origin = trace_targets in (ORIGIN_PRESET, ROUNDING_PRESET, ACCUMULATION_PRESET, FP32_PRESET)
    three_way = trace_targets == THREE_WAY_PRESET
    final_output = trace_targets == FINAL_OUTPUT_PRESET or three_way
    integrated = trace_targets in INTEGRATED_PRESETS
  isolated_conv = bool(conv_replays)
  if detach_short and not (isolated_conv or (carrot_builder_profile and trace_targets and
      trace_targets in (DEFAULT_TARGETS, ('precision-pair',), ('precision-off',), ('encoder-upstream',)))):
    raise ValueError('Only the first-frame Carrot diagnostics can detach')
  sequence_trial = partition_stateful_cpu_only or partition_gpu_parity
  timeout_s = trial_time_limit(timeout_s, sequence_trial or (external and external_frames == 140))
  if partition_gpu_parity and partition_cut != 360:
    raise ValueError('Offline split GPU parity requires verified cut 360')
  if not 2 <= samples <= SAMPLES_MAX:
    raise ValueError('Invalid sample count')
  workspace = validate_build_profile(workspace_mib, optimization_level)
  from openpilot.tools.jetson.nexo_n16_partition_extract import (
    ALLOWED_N16_CUTS, N16_CUT, partition_export_path,
  )
  if type(partition_cut) is not int or partition_cut not in ALLOWED_N16_CUTS:
    raise ValueError('Unsupported N16 partition cut')
  if partition_cut != N16_CUT and not (
      partition_extract_only or partition_parity_only or partition_boundary_diagnose_only or sequence_trial):
    raise ValueError('Alternate N16 cuts are restricted to CPU extraction/parity/diagnosis modes')
  from openpilot.tools.jetson.nexo_n16_trt_memory import validate_tactic_dram_mib
  low_memory = lean_opt3 or tighter or whole_low_memory_profile(whole_carrot_probe, optimization_level, tactic_dram_mib)
  validate_tactic_dram_mib(tactic_dram_mib, allow_low_memory=low_memory, allow_tighter_tactic=tighter)
  if any(type(x) is not bool for x in (split_builder, partition_plan_only,
                                      partition_extract_only, partition_parity_only,
                                      partition_boundary_diagnose_only, partition_stateful_cpu_only, partition_gpu_parity)):
    raise ValueError('N16 experiment mode flags must be booleans')
  if sum((partition_plan_only, partition_extract_only, partition_parity_only,
          partition_boundary_diagnose_only, partition_stateful_cpu_only, partition_gpu_parity)) > 1:
    raise ValueError('Choose only one partition mode')
  if (partition_plan_only or partition_extract_only or partition_parity_only
      or partition_boundary_diagnose_only or sequence_trial) and (split_builder or workspace_mib is not None
                              or optimization_level != 3 or tactic_dram_mib is not None):
    raise ValueError('Partition modes must not override TensorRT build options')
  if on_progress:
    on_progress('N16 preflight: checking Offroad, SSH, model and resource reserves')
  disk_required = 12 * 1024 ** 3 if external_cache_mode in ('split-window', 'split-three') else (
    CPU_PARITY_DISK_MIN if (partition_parity_only or partition_boundary_diagnose_only or partition_stateful_cpu_only) else DISK_MIN)
  release, config, free, memory = readiness(
    guard, disk_min=disk_required,
    **({'external_spec': external_spec} if external else {}))
  if (external or (low_memory and not no_compilation_cache)) and memory < START_MIN:
    raise RuntimeError('Low-memory whole probe requires 6.5 GiB initial MemAvailable; do not stop protected services')
  cache = ROOT / 'cache'
  lockpath = cache / 'nexo-engine-preparation.lock'
  if lockpath.is_symlink():
    raise RuntimeError('Unsafe engine lock')
  with lockpath.open('a+b') as lock, ExitStack() as windows:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission = None
    if display_window is not None and not headroom:
      raise ValueError('Display bench requires guarded headroom mode')
    if tactic_trace:
      from openpilot.tools.jetson.nexo_n16_upstream_audit import check_tactic_trace
      from openpilot.tools.jetson.nexo_n16_tactic_trace import counters, eligible_trim, largest_drop, observe, paired_sample, read_counts
      baseline = check_tactic_trace(cache, pressure_trim, driver_trace, headroom)
      if headroom:
        from openpilot.tools.jetson.nexo_n16_build_environment import bench_snapshot, compare_services
        if display_window is not None:
          windows.enter_context(display_window(baseline['target_bytes'], release, config))
        before_services = bench_snapshot()
      if driver_trace:
        from openpilot.tools.jetson.nexo_n16_driver_trace import reclaim_supervisor
        reclaim = reclaim_supervisor(MEMORY_FLOOR, baseline['minimum_available_bytes'])
      trace = counters(driver_trace)
    elif strip_refit:
      from openpilot.tools.jetson.nexo_n16_upstream_audit import check_strip_refit
      check_strip_refit(cache)
    elif late_trim:
      from openpilot.tools.jetson.nexo_n16_upstream_audit import check_late_trim
      check_late_trim(cache)
    elif lean_opt3:
      from openpilot.tools.jetson.nexo_n16_upstream_audit import check_lean_comparison
      check_lean_comparison(cache)
    if retain_checked_prepatch:
      from openpilot.tools.jetson.nexo_n16_prepatch_cache import SLOT
      if (cache / SLOT).exists() or (cache / SLOT).is_symlink():
        raise ValueError('Checked N16 ONNX slot already exists; refusing overwrite')
    if no_compilation_cache:
      if MEMORY_FLOOR != RUNTIME_FLOOR:
        raise RuntimeError('N16 memory reserve contract changed')
      if on_progress:
        on_progress('N16 memory admission: checking available RAM')
      start_target = baseline['target_bytes'] if headroom else START_MIN
      admission = wait_for_reserve(getattr(guard, 'live_state', guard), memory_wait_s,
                                   on_progress=on_progress, **({'target': start_target} if headroom else {}))
      if display_window is not None:
        admission.update(services_changed=True, display_bench=True)
      if admission['status'] != 'start_reserve_observed':
        return blocked_report(admission)
      if ((ROOT / 'current').resolve() != release
          or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config):
        admission['status'] = 'blocked_installation_changed'
        return blocked_report(admission)
      if getattr(guard, 'live_state', guard)() is not True:
        admission['status'] = 'blocked_offroad_guard'
        return blocked_report(admission)
      memory = mem_available()
      free = shutil.disk_usage(cache).free
      if memory < start_target or free < DISK_MIN:
        admission.update(status='blocked_reserve_changed_before_launch',
                         final_available_bytes=memory, final_free_disk_bytes=free,
                         shortfall_bytes=max(0, start_target - memory))
        return blocked_report(admission)
      admission.update(final_available_bytes=memory, final_free_disk_bytes=free)
    stage = Path(tempfile.mkdtemp(prefix='nexo-n16-trial-', dir=cache))
    timeline = Timeline()
    driver_peak = {}
    report = {'state': 'running', 'phase': 'preflight', 'model_sha256': MODEL_SHA,
              'available_disk': free, 'available_memory': memory,
              'workspace_mib': workspace_mib if workspace_mib is not None else 'vendor_default',
              'optimization_level': optimization_level, 'split_builder': split_builder,
              'tactic_dram_mib': tactic_dram_mib, 'partition_plan_only': partition_plan_only,
              'partition_extract_only': partition_extract_only,
              'partition_parity_only': partition_parity_only,
              'partition_boundary_diagnose_only': partition_boundary_diagnose_only,
              'partition_stateful_cpu_only': partition_stateful_cpu_only, 'partition_gpu_parity': partition_gpu_parity,
              'partition_cut': partition_cut,
              'minimum_memory_available_bytes': memory,
              'vehicle_control_enabled': False, 'production_engine_published': False}
    if admission is not None:
      report['memory_admission'] = admission
    if partition_gpu_parity:
      report.update(workspace_mib=256, tactic_dram_mib=512, optimization_level=0, gpu_inference_verified=False,
                    gpu_parity_verified=False, engine_build_attempted=False, engine_build_timeout_s=TRIAL_TIMEOUT_S)
    if carrot_builder_profile:
      from openpilot.tools.jetson.nexo_n16_split_gpu import CARROT_BUILDER_SOURCE, CARROT_BUILDER_BLOB
      report.update(builder_profile='carrot_trt10_bounded', optimization_level=3,
                    upstream_commit=CARROT_BUILDER_SOURCE, upstream_builder_blob=CARROT_BUILDER_BLOB,
                    strongly_typed=False, fp16_builder_flag=trace_targets != ('precision-off',), tf32=False)
    if trace_targets:
      report['trace_targets'] = trace_targets
    conv_stem = 'nexo-n16-managed-isolated-conv' if detach_short else 'nexo-n16-isolated-conv'
    if isolated_conv:
      if trace_targets == MIXED_PRESET:
        conv_stem = 'nexo-n16-mixed-conv'
      if trace_targets == NORM_PRESET:
        conv_stem = 'nexo-n16-isolated-layernorm'
      if trace_targets == MATMUL_PRESET:
        conv_stem = 'nexo-n16-isolated-matmul'
      if trace_targets == RESIDUAL_PRESET:
        conv_stem = 'nexo-n16-isolated-residual'
    precision_pair = trace_targets == ('precision-pair',)
    precision_off = trace_targets == ('precision-off',)
    carrot_stem = ('nexo-n16-carrot-precision-off' if precision_off else 'nexo-n16-carrot-precision-pair' if precision_pair else
                   'nexo-n16-carrot-left-trace' if trace_targets else 'nexo-n16-carrot-builder')
    encoder_trace = trace_targets == ('encoder-upstream',)
    if encoder_trace:
      carrot_stem = 'nexo-n16-carrot-encoder-upstream'
    if origin:
      carrot_stem = 'nexo-n16-carrot-' + trace_targets[0]
      report['fp16_builder_flag'] = None  # No TensorRT builder in this diagnostic.
    if final_output:
      carrot_stem = 'nexo-n16-carrot-' + trace_targets[0]
    if integrated:
      tail_only = trace_targets in (TAIL_PRESET, INSPECT_PRESET)
      carrot_stem = ('nexo-n16-carrot-tail-inspector' if trace_targets == INSPECT_PRESET else
                     'nexo-n16-carrot-tail-precision' if tail_only else 'nexo-n16-carrot-integrated-precision')
      report['precision_subset'] = 'four_tail_layers' if tail_only else 'six_layers'
    target = cache / ('nexo-n16-cpu-bias-ablation-result.json' if cpu_bias else
                      carrot_stem + '-result.json' if carrot_builder_profile else
                      conv_stem + '-result.json' if isolated_conv else
                      'nexo-n16-left-gpu-trace-result.json' if trace_targets else
                      'nexo-n16-split-gpu-parity-result.json' if partition_gpu_parity else
                      'nexo-n16-stateful-cpu-parity-result.json' if partition_stateful_cpu_only else
                      'nexo-n16-partition-plan.json' if partition_plan_only else
                      'nexo-n16-partition-extract-result.json' if partition_extract_only else
                      'nexo-n16-partition-cpu-parity-result.json' if partition_parity_only else
                      'nexo-n16-partition-boundary-diagnosis-result.json' if partition_boundary_diagnose_only else
                      'nexo-n16-trial-result.json')
    timeline_target = (cache / 'nexo-n16-cpu-bias-ablation-memory.json' if cpu_bias else
                       cache / (carrot_stem + '-memory.json') if carrot_builder_profile else
                       cache / (conv_stem + '-memory.json') if isolated_conv else
                       cache / 'nexo-n16-left-gpu-trace-memory.json' if trace_targets else
                       cache / 'nexo-n16-split-gpu-parity-memory.json' if partition_gpu_parity else
                       cache / 'nexo-n16-stateful-cpu-parity-memory.json' if partition_stateful_cpu_only else
                       cache / 'nexo-n16-partition-memory.json' if partition_plan_only else
                       cache / 'nexo-n16-partition-extract-memory.json' if partition_extract_only else
                       cache / 'nexo-n16-partition-cpu-parity-memory.json' if partition_parity_only else
                       cache / 'nexo-n16-partition-boundary-diagnosis-memory.json' if partition_boundary_diagnose_only else TIMELINE)
    if whole_carrot_probe:
      from openpilot.tools.jetson.nexo_n16_upstream_audit import EXTRA_PROFILES
      lean_profile = 'lean_opt3' if lean_opt3 else 'lean_builder'
      if late_trim:
        lean_profile = 'strip_refit' if strip_refit else 'late_trim'
      if tactic_trace:
        lean_profile = 'driver_trace' if driver_trace else 'pressure_trim' if pressure_trim else 'tactic_trace'
        if headroom:
          lean_profile = 'headroom'
          report.update(headroom_requested=True, before_services=before_services)
        if driver_trace:
          report.update(driver_trace_requested=True, supervisor_reclaim=reclaim)
        report.update(tactic_trace_requested=True, pressure_trim_requested=pressure_trim,
                      baseline_pressure=baseline)
      stem = (EXTRA_PROFILES[lean_profile][0] if lean_builder else
              'nexo-n16-whole-parser-memory-probe' if parser_memory_probe else
              'nexo-n16-whole-tactic128' if tighter else
               'nexo-n16-whole-host-arena-bound' if host_arena_bound else
              'nexo-n16-whole-reused-prepatch' if reuse_checked_prepatch else
              'nexo-n16-whole-no-compilation-cache' if no_compilation_cache else
              'nexo-n16-whole-low-memory-probe' if low_memory else 'nexo-n16-whole-carrot-probe')
      target = cache / (stem + '-result.json')
      timeline_target = cache / (stem + '-memory.json')
      report.update(builder_profile='whole_carrot_opt0_tactic256' if low_memory else 'whole_carrot_opt3_bounded',
                    whole_carrot_probe=True, parser_memory_probe=parser_memory_probe,
                    engine_build_attempted=False, gpu_inference_verified=False, gpu_parity_verified=False,
                    production_activation_allowed=False, timing_cache_scope='private_scratch_no_reuse')
      if no_compilation_cache:
        report.update(builder_profile='whole_carrot_opt0_tactic256_no_compilation_cache',
                      no_compilation_cache=True, compilation_cache_disabled_verified=False)
      if lean_builder:
        report.update(lean_builder=True, builder_profile=EXTRA_PROFILES[lean_profile][1])
        if late_trim:
          report['late_trim_requested'] = True
          if strip_refit:
            report['strip_refit_requested'] = True
    if tighter:
      report.update(builder_profile='whole_carrot_opt0_tactic128_reused_prepatch',
                    tactic128_effective_verified=False)
    if reuse_checked_prepatch:
      report.update(checked_prepatch_reuse_requested=True, checked_prepatch_reused=False,
                    cpu_prepatch_skipped=False)
    if host_arena_bound:
      report.update(builder_profile='whole_carrot_opt0_tactic256_host_arena_bound',
                    host_arena_bound_requested=True)
    if prepatch_only:
      stem = 'nexo-n16-cpu-retain-prepatch' if retain_checked_prepatch else 'nexo-n16-cpu-prepatch'
      target = cache / (stem + '-result.json')
      timeline_target = cache / (stem + '-memory.json')
      report.update(prepatch_only=True, engine_build_attempted=False,
                    gpu_inference_verified=False, gpu_parity_verified=False,
                    production_activation_allowed=False, cpu_entry_reserve_bytes=MEMORY_MIN,
                    runtime_floor_bytes=MEMORY_FLOOR)
    if external:
      external_tactic = 128 if external_tactic128 else 256
      profile = 'parser-memory' if external_parser_only else f'{external_frames}-tactic128' if external_tactic128 else str(external_frames)
      if external_cache_mode:
        profile = {'existing': '3-seeded', 'pair': '3-cache-pair', 'workspace': 'workspace-140', 'native': 'native-140', 'native-split': 'native-split-140', 'native-seeded': 'native-seeded-140', 'native-cold512': 'native-cold512-140', 'heap-trim': '3-heap-trim', 'split-cpu': 'split-340-cpu-3', 'split-gpu': 'split-340-gpu-3', 'split-diagnose': 'split-340-diagnose-3', 'split-partb': 'split-340-partb-3', 'split-refine': 'split-refine-3', 'split-window': 'split-window-3', 'split-three': 'split-three-3'}[external_cache_mode]
      if external_plan:
        profile = 'reviewed-140'
      if external_donor_seed is not None:
        profile = 'native-donor-seeded-140'
      stem = f'nexo-carrot-{MODEL_ID}-{profile}'
      report['boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
      target, timeline_target = cache / (stem + '-result.json'), cache / (stem + '-memory.json')
      report.update(candidate=MODEL_ID, upstream_commit=catalog['commit'], model_sha256=external_spec['sha256'],
                    requested_frames=external_frames, cache_mode=external_cache_mode, partition_cut=None, workspace_mib=256, tactic_dram_mib=external_tactic,
                    optimization_level=3 if external_cache_mode and external_cache_mode not in ('heap-trim', 'split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three') else 0, split_builder=True, gpu_inference_verified=False, gpu_parity_verified=False,
                    production_activation_allowed=False)
      if external_plan:
        report.update(existing_plan=True, workspace_mib=None, tactic_dram_mib=None, optimization_level=None, engine_build_attempted=False)
      if external_cache_mode in ('native', 'native-split', 'native-seeded', 'native-cold512'):
        report.update(tactic_dram_mib=None, workspace_mib='upstream_default', split_builder=external_cache_mode in ('native-split', 'native-seeded', 'native-cold512'))
        if external_cache_mode == 'native-cold512':
          report.update(workspace_mib=512)
      if external_donor_seed is not None:
        report.update(donor_timing_seed=True, donor_provenance_sha256=external_donor_seed[1])
      if external_cache_mode == 'workspace':
        report.update(workspace_mib='vendor_adaptive')
      if external_cache_mode in ('split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
        report.update(partition_cut=340, partition_build_verified=False, split_cpu_match=False,
                      split_research_only=True, engine_build_attempted=False)
        if external_cache_mode in ('split-cpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
          report.update(workspace_mib=None, tactic_dram_mib=None, optimization_level=None)
      if external_parser_only:
        report.update(requested_frames=0, parser_only=True, engine_build_attempted=False,
                      workspace_mib=None, tactic_dram_mib=None, optimization_level=None)
    if external_cache_mode == 'split-three':
      # Archive only the previous bounded historical summary before replacing the live receipt.
      # Old releases lack the new checkpoint identity and cannot authorize reuse.
      from openpilot.tools.jetson.carrot_external_three_stage import report as three_report
      previous = read_report(target, limit=524288)
      if (previous.get('candidate') == MODEL_ID and previous.get('model_sha256') == external_spec['sha256']
          and previous.get('cache_mode') == 'split-three' and previous.get('state') in ('failed', 'timed_out', 'external_split_three_complete')):
        try:
          historical = {'state': previous['state'], 'phase': previous.get('phase'), 'elapsed_s': previous.get('elapsed_s'),
                        'model_sha256': previous['model_sha256'], 'upstream_commit': previous.get('upstream_commit'),
                        'attribution': three_report(previous), 'historical_only': True,
                        'gpu_build_authorized': False, 'production_activation_allowed': False}
          save_json(cache / 'nexo-carrot-light-speed-2-split-three-previous-summary.json', historical)
        except (OSError, ValueError, KeyError, TypeError):
          report['historical_summary_saved'] = False
        else:
          report['historical_summary_saved'] = True
    # Preflight inventories existing credentials. Periodic and final GPU checks
    # still require a fresh authenticated response over the verified NCM route.
    state_check = getattr(guard, 'live_state', guard) if (partition_gpu_parity or guarded_whole) else guard
    def guard_evidence():
      fields = ('check_kind', 'stage', 'remote_step', 'elapsed_ms', 'stage_started_ms', 'ssh_command_ms',
                'last_ssh_milestone', 'code', 'offroad_allowed', 'ncm_reason', 'timeout_s')
      last = getattr(guard, 'last', {})
      return {key: last[key] for key in fields if key in last}

    split_link = None
    split_observation = {}
    guard_history = {'samples': 0, 'max_elapsed_ms': 0, 'events': []}
    status_limit = 524288 if external_cache_mode in ('split-window', 'split-three') else 262144
    def checked_state():
      nonlocal split_link
      if not (partition_gpu_parity or guarded_whole):
        return state_check()
      phase = read_report(stage / 'result.json', limit=status_limit).get('phase', report['phase'])
      before = guard_load_sample(cache)
      guard_started = time.monotonic()
      allowed = None
      try:
        allowed = state_check()
        if allowed is True and external_cache_mode in ('split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
          from openpilot.tools.jetson.carrot_external_split import check_link
          try:
            split_link = check_link(split_link, observation=split_observation)
            report['split_link'] = {'state': 'unchanged', **split_link}
            if 'split_boot_evidence' not in report:
              from openpilot.tools.jetson.carrot_external_split import boot_evidence
              report['split_boot_evidence'] = boot_evidence()
          except RuntimeError as error:
            report['split_link'] = {'state': 'interrupted', 'error': str(error),
                                    'detail': getattr(error, 'detail', {})}
            report['stop_reason'] = 'display_link_guard'
            raise
        return allowed
      finally:
        after = guard_load_sample(cache)
        report['guard_window'] = {**guard_load_window(before, after), 'phase_before': phase,
                                  'phase_after': read_report(stage / 'result.json', limit=status_limit).get('phase', phase)}
        report['ssh_guard'] = guard_evidence()
        if external_cache_mode in ('split-window', 'split-three'):
          duration = round((time.monotonic() - guard_started) * 1000, 2)
          guard_history['samples'] += 1
          guard_history['max_elapsed_ms'] = max(guard_history['max_elapsed_ms'], duration)
          link = report.get('split_link', {})
          if guard_history['samples'] == 1 or duration >= 1000 or allowed is not True or link.get('state') == 'interrupted':
            guard_history['events'].append({'monotonic_s': time.monotonic(), 'phase': phase,
              'elapsed_ms': duration, 'offroad_allowed': allowed, 'ssh': report['ssh_guard'],
              'link': link.copy()})
            del guard_history['events'][:-80]
          report['guard_latency_observation'] = guard_history
    started = time.monotonic()
    report['time_limit_s'] = timeout_s
    if detach_short:
      # The SSH caller exits only after the guard, resource checks and shared
      # lock succeeded. The child inherits that lock until its finally block.
      try:
        save_json(target, {**report, 'elapsed_s': 0, 'frame_progress': cpu_frame_progress('preflight', first_frame_only=True)})
        if os.fork() != 0:
          return {'state': 'accepted', 'trace_targets': trace_targets, 'production_activation_allowed': False}
      except OSError as error:
        shutil.rmtree(stage)
        save_json(target, {**report, 'state': 'failed', 'error': str(error)})
        raise
    if external:
      args = (ROOT, release, stage, external_frames, external_tactic)
      if external_plan:
        args += (None, external_plan)
      elif external_donor_seed is not None:
        args += (external_cache_mode, None, external_donor_seed)
      elif external_cache_mode:
        args += (external_cache_mode,)
      child = multiprocessing.get_context('spawn').Process(target=external_worker, args=args)
    else:
      child = multiprocessing.get_context('spawn').Process(
        target=_prepatch_only_worker, args=(release, stage)) if prepatch_only else multiprocessing.get_context('spawn').Process(
        target=_worker, args=(release, stage, samples, workspace, optimization_level, split_builder,
                              tactic_dram_mib, partition_plan_only, partition_extract_only,
                              partition_parity_only, partition_boundary_diagnose_only,
                              partition_cut, partition_stateful_cpu_only, partition_gpu_parity, trace_targets)
                              + ((carrot_builder_profile, whole_carrot_probe, parser_memory_probe)
                                 + ((True, True, True) if host_arena_bound else (True, True) if reuse_checked_prepatch else (True,) if no_compilation_cache else ()) if whole_carrot_probe
                                 else (True,) if carrot_builder_profile else ()),
        **({'kwargs': {'lean_builder': True, 'late_trim': late_trim, 'strip_refit': strip_refit,
                        **({'whole_replay': True} if display_window is not None else {}),
                        **({'trace': trace, 'pressure_trim': pressure_trim, 'headroom': headroom} if tactic_trace else {})}} if lean_builder else {}))
    try:
      if detach_short:
        os.setsid()
        with open(os.devnull, 'r+b', buffering=0) as sink:
          for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
        if checked_state() is not True:
          raise RuntimeError('Offroad state lost before first-frame trial')
        if (ROOT / 'current').resolve() != release or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config:
          raise RuntimeError('Selected Jetson installation changed before first-frame trial')
      elif sequence_trial or guarded_whole:
        save_json(target, {**report, 'elapsed_s': 0, 'frame_progress': cpu_frame_progress('preflight', first_frame_only=bool(trace_targets))})
      if prepatch_only and (checked_state() is not True or (ROOT / 'current').resolve() != release
          or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config or mem_available() < MEMORY_MIN
          or shutil.disk_usage(cache).free < DISK_MIN):
        raise RuntimeError('CPU prepatch entry conditions changed before launch')
      if external_cache_mode in ('split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
        from openpilot.tools.jetson.carrot_external_split import stable_link_preflight
        if on_progress:
          on_progress('Light speed 2: checking 30 seconds of unchanged USB-NCM error counters before CPU/GPU work')
        stable_link_preflight(checked_state, split_observation, report)
      if external and (checked_state() is not True or (ROOT / 'current').resolve() != release
          or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config or mem_available() < START_MIN
          or shutil.disk_usage(cache).free < disk_required):
        raise RuntimeError('External candidate entry safety or resource reserves changed')
      if display_window is not None and (checked_state() is not True or mem_available() < start_target
                                         or shutil.disk_usage(cache).free < DISK_MIN):
        raise RuntimeError('Display bench launch conditions changed')
      child.start()
      until = started + timeout_s
      last_guard = 0.0
      previous_phase = None
      fast_until = None
      refit_until = 0.0
      replay_pending = display_window is not None
      while True:
        if not child.is_alive():
          if not replay_pending or child.exitcode != 0:
            break
          replay_pending = False
          recorded = read_report(stage / 'result.json')
          if recorded.get('phase') != 'whole_gpu_recorded' or recorded.get('state') != 'running':
            break
          # Return the screen before CPU work. No CUDA process survives into ORT.
          windows.close()
          if (time.monotonic() > until or checked_state() is not True or mem_available() < MEMORY_MIN
              or shutil.disk_usage(cache).free < DISK_FLOOR):
            raise RuntimeError('Whole CPU replay preflight failed')
          from openpilot.tools.jetson.nexo_n16_whole_replay import cpu_worker
          child = multiprocessing.get_context('spawn').Process(target=cpu_worker, args=(stage,))
          child.start()
          until = time.monotonic() + STATEFUL_CPU_TIMEOUT_S
          report['cpu_replay_time_limit_s'] = STATEFUL_CPU_TIMEOUT_S
        # Preserve the regular guard cadence outside the short refit window.
        fast = fast_until is not None and time.monotonic() < fast_until
        # The previous 725 MiB change occurred within 69 ms of refit finish.
        child.join(timeout=0.02 if time.monotonic() < refit_until else 0.05 if fast else 0.5)
        worker_status = read_report(stage / 'result.json', limit=status_limit)
        if sequence_trial:
          sampled = read_report(stage / 'stateful-cpu-rss.json').get(
            'maximum_controller_and_cpu_worker_rss_bytes_sampled', 0)
          report['maximum_controller_and_cpu_worker_rss_bytes_sampled'] = max(
            report.get('maximum_controller_and_cpu_worker_rss_bytes_sampled', 0), sampled)
        phase = worker_status.get('phase', 'preflight')
        if external:
          progress_record = read_report(stage / 'candidate-progress.json')
          report['candidate_progress'] = progress_record if progress_record.get('stage') == phase else None
        if phase == 'onnx_patch_separate_process':
          phase = read_report(stage / 'prepatch-phase.json').get('phase', phase)
        if driver_trace and phase == 'tensorrt_engine_build':
          sample = paired_sample(trace, system_sample, child.pid, isolated_group=True,
                                 expected_builder_pid=worker_status.get('builder_pid'))
          sample_start = sample['observed_monotonic']
        else:
          if late_trim:
            sample_start = time.monotonic()
          sample = (system_sample(child.pid, isolated_group=True,
                                  expected_builder_pid=worker_status.get('builder_pid'))
                    if guarded_whole else system_sample(child.pid))
        if (partition_gpu_parity or external) and timeline.total_samples % 10 == 0:
          from openpilot.tools.jetson.manage import _gpu_evidence
          loads = [gpu['load_pct'] for gpu in _gpu_evidence()['gpu'] if gpu['load_pct'] is not None]
          if loads:
            sample['device_gpu_load_pct'] = max(loads)
            report['maximum_device_gpu_load_pct_sampled'] = max(max(loads), report.get('maximum_device_gpu_load_pct_sampled', 0))
        if partition_gpu_parity and phase.startswith('build_'):
          try:
            sample['system_loadavg_1m'] = os.getloadavg()[0]
          except OSError:
            pass
        if whole_carrot_probe:
          sample['builder_progress'] = worker_status.get('progress')
          sample['builder_progress_detail'] = worker_status.get('builder_progress_detail')
        progress_interval = 100 if fast else 10
        if lean_builder and sample.get('builder_rss_observed') and timeline.total_samples % progress_interval == 0:
          from openpilot.tools.jetson.comma_research_audit import pss_snapshot
          sample['builder_pss'] = pss_snapshot(worker_status['builder_pid'])
        if ((lean_builder and phase == 'tensorrt_engine_build')
            or (external_cache_mode in ('workspace', 'native-cold512') and phase == 'trt_build')
            or phase in ('split_build_left', 'split_build_right')):
          sample['last_sampled_trt_subphase'] = read_report(stage / 'trt-subphase.json')
        if (external_plan or external_cache_mode in ('workspace', 'native', 'native-split', 'native-seeded', 'native-cold512')) and timeline.total_samples % 10 == 0:
          from openpilot.tools.jetson.host import temperature
          temp = temperature()
          if temp is not None:
            report['maximum_sampled_temperature_c'] = max(report.get('maximum_sampled_temperature_c', temp), temp)
        if late_trim and phase == 'tensorrt_engine_build':
          marker = read_report(stage / 'late-trim.json')
          sample['observed_monotonic'] = sample_start
          if tactic_trace:
            observe(sample, trace)
          for event in ('native_return', 'refit_finish'):
            sample[event + '_observed'] = marker.get(event + '_s', float('inf')) <= sample_start
          if strip_refit and not refit_until and 'refit_finish_s' in marker:
            refit_until = marker['refit_finish_s'] + 1.0
          if fast_until is None and 'refit_start_s' in marker:
            fast_until = time.monotonic() + 15

        timeline.record(sample, phase)
        if driver_trace and phase == 'tensorrt_engine_build':
          # Keep the worst pair even after the 256-row timeline rolls over.
          current_drop = largest_drop(timeline.samples, latest_only=True)
          if current_drop.get('available_drop_bytes', 0) > driver_peak.get('available_drop_bytes', 0):
            from openpilot.tools.jetson.nexo_n16_driver_trace import interval_evidence
            driver_peak = current_drop
            report['driver_intervals'] = interval_evidence(timeline.samples, driver_peak)
        if guarded_whole and type(sample.get('MemAvailable_bytes')) is not int:
          raise RuntimeError('Whole Carrot memory sample unavailable; stopping')
        available_now = timeline.minimum_available_bytes
        if available_now is not None:
          report['minimum_memory_available_bytes'] = min(
            report['minimum_memory_available_bytes'], available_now)
        report['phase'] = phase
        report['elapsed_s'] = round(time.monotonic() - started, 1)
        if sequence_trial:
          report['frame_progress'] = cpu_frame_progress(phase, first_frame_only=bool(trace_targets))
        refresh_progress = previous_phase != phase or timeline.total_samples % progress_interval == 0
        if refresh_progress and on_progress:
          progress = report.get('frame_progress', {})
          frame = f" {progress['current_frame']}/{progress['frames_per_stage']}" if progress.get('current_frame') else ''
          available = f" min_free={available_now / (1 << 30):.2f} GiB" if available_now is not None else ''
          if external:
            progress = report.get('candidate_progress') or {}
            frame = f" {progress['frames_completed']}/{external_frames}" if 'frames_completed' in progress else ''
          on_progress(f"{MODEL_ID if external else 'N16'} {report['elapsed_s']:.1f}s {phase}{frame}{available}")
        if late_trim and phase == 'tensorrt_engine_build':
          if marker.get('state') == 'memory_guard':
            raise RuntimeError('N16 trial memory reserve below 2 GiB; stopping')
          if marker.get('state') == 'trim_aborted':
            raise RuntimeError('Late trim stopped: ' + str(marker.get('error', marker['state']))[:200])
        # Stop on a sampled low-water mark before a potentially blocking SSH check.
        if guarded_whole and available_now is not None and available_now < MEMORY_FLOOR:
          if external:
            report['stop_reason'] = 'host_memory_guard'
          raise RuntimeError('N16 trial memory reserve below 2 GiB; stopping')
        if (time.monotonic() - last_guard >= 3.0):
          if (checked_state() is not True or (ROOT / 'current').resolve() != release
              or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config):
            raise RuntimeError('Offroad or installed release changed; stopping N16 trial')
          last_guard = time.monotonic()
        if time.monotonic() > until:
          raise TrialTimeLimit(f'N16 trial time limit reached ({timeout_s}s)')
        if shutil.disk_usage(cache).free < DISK_FLOOR:
          raise RuntimeError('N16 trial storage reserve below 1.5 GiB; stopping')
        if available_now is not None and available_now < MEMORY_FLOOR:
          raise RuntimeError('N16 trial memory reserve below 2 GiB; stopping')
        if refresh_progress:
          if external:
            report['observed_monotonic'] = time.monotonic()
          if sequence_trial or guarded_whole:
            if precision_pair or precision_off:
              report.update(precision_receipts(stage))
            save_json(target, report)
          # The live receipt already carries progress and memory minima. Avoid
          # rewriting the whole timeline during a long, unchanged off-only build.
          if previous_phase != phase or not (precision_off or encoder_trace or isolated_conv or external or late_trim):
            save_json(timeline_target, timeline.export())
        previous_phase = phase
      if child.exitcode != 0:
        raise RuntimeError('N16 worker terminated; see transient logs and kernel journal')
      if checked_state() is not True:
        raise RuntimeError('Offroad state lost at completion')
      if guarded_whole and ((ROOT / 'current').resolve() != release
          or (ROOT / 'updates/nexo-ncm.json').read_bytes() != config):
        raise RuntimeError('Selected Jetson installation changed at completion')
      if external:
        if time.monotonic() > until:
          raise TrialTimeLimit('External candidate trial time limit reached')
        if mem_available() < MEMORY_FLOOR:
          report['stop_reason'] = 'host_memory_guard'
          raise RuntimeError('External candidate completion memory reserve lost')
        if shutil.disk_usage(cache).free < DISK_FLOOR:
          raise RuntimeError('External candidate completion disk reserve lost')
      report.update(json.loads((stage / 'result.json').read_text()))
      if display_window is not None and report['state'] not in ('passed', 'failed'):
        raise RuntimeError('Incomplete whole-model trial')
      if display_window is not None and report['state'] == 'passed' and (
          report.get('phase') != 'whole_comparison_complete'
          or report.get('whole_comparison', {}).get('frames_completed') != 140
          or report.get('whole_comparison', {}).get('failed_output_count') != 0
          or report.get('whole_comparison', {}).get('stateful_140_frames_verified') is not True):
        raise RuntimeError('Missing full stateful parity receipt')
      if external_cache_mode in ('native', 'native-split', 'native-seeded', 'native-cold512'):
        from openpilot.tools.jetson.carrot_external_native import retain
        retain(cache, stage, report)
      if retain_checked_prepatch:
        if report.get('state') != 'cpu_prepatch_complete':
          raise RuntimeError('No successful CPU prepatch to retain')
        from openpilot.tools.jetson.nexo_n16_prepatch_cache import retain_checked
        def retention_guard():
          return (checked_state() is True and (ROOT / 'current').resolve() == release
                  and (ROOT / 'updates/nexo-ncm.json').read_bytes() == config
                  and mem_available() >= MEMORY_FLOOR and shutil.disk_usage(cache).free >= DISK_FLOOR
                  and time.monotonic() <= until)
        report['checked_prepatch'] = retain_checked(cache, stage, report['prepatch_receipt'], digest, retention_guard)
      if sequence_trial:
        report['frame_progress'] = cpu_frame_progress(report['phase'], first_frame_only=bool(trace_targets))
      if partition_extract_only:
        if report.get('state') != 'models_extracted' or report.get('structural_verification_passed') is not True:
          raise RuntimeError('N16 extraction did not complete structural verification')
        if guard() is not True:
          raise RuntimeError('Offroad state lost before extracted-model publication')
        destination = partition_export_path(cache, MODEL_SHA, partition_cut)
        if destination.exists() or destination.is_symlink():
          raise RuntimeError('An N16 export already exists; refusing to overwrite or remove it')
        staged = stage / 'partition-export'
        if staged.is_symlink() or not staged.is_dir():
          raise RuntimeError('Partition staging directory disappeared')
        if shutil.disk_usage(cache).free < DISK_FLOOR:
          raise RuntimeError('Insufficient disk reserve for partition export')
        os.rename(staged, destination)
        report['export_dir'] = str(destination)
        report['left_model_path'] = str(destination / 'left.onnx')
        report['right_model_path'] = str(destination / 'right.onnx')
        report['production_engine_published'] = False
    except BaseException as error:
      report.update(state='timed_out' if (sequence_trial or external) and isinstance(error, TrialTimeLimit) else 'failed',
                    error=f'{type(error).__name__}: {error}'[:800])
      if report.get('ssh_guard', {}).get('code') not in (None, 'SSH_VERIFIED'):
        report['phase'] = report['guard_window']['phase_after']
      if (stage / 'result.json').is_file():
        worker_result = json.loads((stage / 'result.json').read_text())
        # CPU leaf receipts are collected once below; avoid duplicating a large partial log.
        report['worker_result'] = ({k: worker_result.get(k) for k in ('state', 'phase', 'error', 'vendor_commit', 'model_sha256')}
                                   if external_cache_mode == 'split-three' else worker_result)
    finally:
      if child.is_alive():
        group = None
        try:
          if os.getpgid(child.pid) == child.pid:
            group = child.pid
            os.killpg(group, signal.SIGTERM)
          else:
            child.terminate()
        except ProcessLookupError:
          pass
        child.join(timeout=8)
        if guarded_whole and group is not None:
          # The session leader can exit before its builder child. Kill the
          # remaining isolated group before deleting the scratch directory.
          try:
            os.killpg(group, signal.SIGKILL)
          except ProcessLookupError:
            pass
        if child.is_alive():
          child.kill()
          child.join()
      # Research trial never publishes an engine and never touches production cache.
      timeline.record(system_sample(), report.get('phase', 'trial_finished'))
      save_json(timeline_target, timeline.export())
      report['elapsed_s'] = round(time.monotonic() - started, 1)
      report['memory_timeline_samples'] = timeline.total_samples
      report['minimum_memory_available_bytes'] = min(
        report['minimum_memory_available_bytes'],
        timeline.minimum_available_bytes or report['minimum_memory_available_bytes'])
      report['maximum_worker_rss_bytes_observed'] = max(timeline.maximum_worker_rss_bytes,
        report.get('maximum_controller_and_cpu_worker_rss_bytes_sampled', 0))
      if partition_gpu_parity:
        from openpilot.tools.jetson.nexo_n16_split_gpu import memory_summary
        report['ssh_guard'] = guard_evidence()
        report['cpu_runtime'] = read_report(stage / 'cpu-runtime.json')
        roles = (() if origin or cpu_bias else
                 ('build_left', 'gpu_plain') if final_output else
                 ('build_left', 'gpu_plain', 'build_left_precision', 'gpu_precision') if integrated else
                 ('build_left', 'gpu_plain', 'build_left_no_fp16', 'gpu_no_fp16') if precision_pair else
                 ('build_left_no_fp16', 'gpu_no_fp16') if precision_off else
                 tuple(role for side, replay in conv_replays for role in ('build_' + side, replay)) if isolated_conv else
                 ('build_left', 'gpu_plain', 'build_left_trace', 'gpu_trace') if trace_targets else
                 ('build_left', 'build_right', 'gpu_replay'))
        if trace_targets and trace_targets in (FP32_PRESET, THREE_WAY_PRESET):
          # Keep completed left evidence and bounded special-constant receipts even if right fails.
          for side in ('left', 'right'):
            role = 'fp32_' + side
            measured = read_report(stage / (role + '-result.json'))
            constants = read_report(stage / (role + '-constants.json'))
            if measured:
              report.setdefault('fp32_reference', {}).setdefault(side, measured)
            if constants:
              report.setdefault('fp32_constant_diagnostics', {})[side] = constants
        if three_way:
          impact = read_report(stage / 'final_output_impact-result.json')
          if impact:
            report.setdefault('final_output_impact', impact)
        if precision_pair or precision_off:
          report.update(precision_receipts(stage))
        if integrated:
          # Preserve completed A/B workers even if the candidate builder fails.
          for build, replay in (('build_left', 'gpu_plain'), ('build_left_precision', 'gpu_precision')):
            built = read_report(stage / (build + '-result.json'))
            measured = read_report(stage / (replay + '-result.json'))
            if built:
              report.setdefault('engines', {})[build] = built
            if measured.get('boundary_errors') and measured.get('first_frame_left_ms'):
              report.setdefault('integrated_boundary_errors', {})[build] = measured['boundary_errors']
              report.setdefault('first_frame_left_ms', {})[build] = measured['first_frame_left_ms']
            if measured.get('engine_inspector'):
              report.setdefault('engine_inspector', {})[build] = measured['engine_inspector']
        if isolated_conv:
          # The other precision may have timed out. Only keep completed worker measurements.
          kind = ('residual' if trace_targets == RESIDUAL_PRESET else 'matmul' if trace_targets == MATMUL_PRESET
                  else 'norm' if trace_targets == NORM_PRESET else 'conv')
          cpu = read_report(stage / 'trace_original-result.json').get(f'isolated_{kind}_cpu')
          if cpu:
            report[f'isolated_{kind}_cpu'] = cpu
          for side, replay in conv_replays:
            measured = read_report(stage / (replay + '-result.json'))
            if measured:
              report.setdefault(f'isolated_{kind}_gpu', {})[side] = measured
        report['gpu_telemetry'] = {role: read_report(stage / (role + '-telemetry.json')) for role in roles}
        report['gpu_memory_summary'] = memory_summary(report['gpu_telemetry'])
        report['engine_build_attempted'] |= any(role in data.get('samples', {}) for role, data in report['gpu_telemetry'].items()
                                                if role.startswith('build_'))
        if report['state'] not in ('gpu_parity_passed', 'gpu_parity_failed'):
          report.update(gpu_inference_verified=False, gpu_parity_verified=False)
      if prepatch_only:
        report['ssh_guard'] = guard_evidence()
        report.update(engine_build_attempted=False, gpu_inference_verified=False,
                      gpu_parity_verified=False, production_activation_allowed=False)
      if whole_carrot_probe:
        report['ssh_guard'] = guard_evidence()
        report['whole_memory_observations'] = {
          'builder_rss_samples': timeline.builder_samples,
          'maximum_builder_rss_bytes_sampled': timeline.maximum_builder_rss_bytes,
          'group_scan_incomplete_samples': timeline.group_scan_incomplete_samples,
          'phase_memory': dict(timeline.phase_memory),
          'cuda_peak_measured': False,
        }
        if lean_builder:
          report['trt_subphase_history'] = read_report(stage / 'trt-subphase-history.json').get('events', [])
          report['after_worker_memory'] = system_sample()
          from openpilot.tools.jetson.nexo_n16_upstream_audit import tactic_pressure
          report['tactic_pressure'] = tactic_pressure(timeline.samples)
          if late_trim:
            report['late_trim'] = read_report(stage / 'late-trim.json')
            from openpilot.tools.jetson.nexo_n16_upstream_audit import refit_window
            report['refit_window'] = refit_window(timeline.samples, report['late_trim'])
            if tactic_trace:
              report['largest_ram_drop'] = driver_peak if driver_trace else largest_drop(timeline.samples)
              report['trt_requests'] = read_counts(trace)
              report['eligible_trim_observed'] = any(eligible_trim(r) for r in timeline.samples)
              report['trt_request_scope'] = 'builder_allocator_only_not_total_gpu_or_host_memory'
              report['allocation_cause_confirmed'] = False
              report['full_build_memory_savings_proven'] = False
        worker_result = report.get('worker_result', {})
        reconcile_worker_receipt(report, worker_result, reuse_requested=reuse_checked_prepatch,
                                 arena_requested=host_arena_bound)
        if no_compilation_cache:
          report['compilation_cache_disabled_verified'] = bool(
            report.get('compilation_cache_disabled_verified') or worker_result.get('compilation_cache_disabled_verified'))
        if tighter:
          report['tactic128_effective_verified'] = worker_result.get('tactic128_effective_verified') is True
        report['engine_build_attempted'] = bool(report.get('engine_build_attempted') or worker_result.get('engine_build_attempted'))
        if report['state'] != 'passed':
          report['gpu_inference_verified'] = False
        report.update(gpu_parity_verified=False, production_activation_allowed=False)
      if external:
        if external_cache_mode in ('existing', 'pair', 'workspace', 'native-seeded', 'native-cold512'):
          if external_cache_mode == 'pair':
            report['cold_timing'] = read_report(stage / 'timing-cold.json')
            report['cold_builder_checkpoints'] = read_report(stage / 'cold-checkpoints.json').get('events', [])
            report['cold_builder_profile'] = read_report(stage / 'cold-profile.json')
          if external_cache_mode in ('workspace', 'native-cold512'):
            report['cold_timing'] = read_report(stage / 'timing-cold.json')
            report['last_sampled_trt_subphase'] = read_report(stage / 'trt-subphase.json')
          report['timing_seed'] = read_report(stage / 'timing-seed.json')
        report['builder_rss_samples'] = timeline.builder_samples
        report['maximum_builder_rss_bytes_sampled'] = timeline.maximum_builder_rss_bytes
        report['phase_handoffs'] = read_report(stage / 'phase-handoffs.json')
        report['builder_profile'] = read_report(stage / 'builder-profile.json')
        report['builder_checkpoints'] = read_report(stage / 'builder-checkpoints.json').get('events', [])
        report['last_sampled_trt_subphase'] = read_report(stage / 'trt-subphase.json')
        report['trt_subphase_history'] = read_report(stage / 'trt-subphase-history.json').get('events', [])
        if external_cache_mode == 'heap-trim':
          report['heap_trim'] = read_report(stage / 'heap-trim.json')
        if external_cache_mode in ('split-cpu', 'split-gpu', 'split-diagnose', 'split-partb', 'split-refine', 'split-window', 'split-three'):
          for name in ('split_contract', 'split_extract_left', 'split_extract_right', 'split_cpu',
                       'split_build_left', 'split_build_right', 'split_gpu', 'split-profile-left', 'split-profile-right',
                       'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
                       'split_diag_widen_left', 'split_diag_widen_right', 'split_diag_fp32',
                       'split_partb_model_whole', 'split_partb_model_right', 'split_partb_trace_whole',
                       'split_partb_trace_right', 'split_partb_compare', 'split_partb_promote_model', 'split_partb_promote_replay',
                       'split_partb_alt_left', 'split_partb_alt_right', 'split_partb_alt_replay') + (
                       tuple(p.stem for p in sorted(stage.glob('split_refine_*.json'))) if external_cache_mode in ('split-refine', 'split-window', 'split-three') else ()) + (
                       tuple(p.stem for p in sorted(stage.glob('split_window_*.json'))) if external_cache_mode == 'split-window' else ()) + (
                       tuple(p.stem for p in sorted(stage.glob('split_three_*.json'))) + tuple(p.stem for p in sorted(stage.glob('split_focus_*.json')))
                       if external_cache_mode == 'split-three' else ()):
            proof = read_report(stage / (name + '.json'))
            if proof:
              report[name] = proof
          report['engine_build_attempted'] = any((stage / ('split-profile-' + side + '.json')).is_file()
                                                 for side in ('left', 'right'))
        report['phase_memory'] = dict(timeline.phase_memory)
        for completed in ('cpu_reference', 'onnx_prepatch', 'trt_cold', 'replay_cold', 'trt_build', 'parser_memory', 'verify_plan', 'short_gpu', 'short_cpu', 'gpu_replay'):
          proof = read_report(stage / (completed + '.json'))
          if proof:
            report[completed] = proof
        report['candidate_progress'] = read_report(stage / 'candidate-progress.json') or None
        if external_cache_mode == 'split-three':
          from openpilot.tools.jetson.carrot_external_three_stage import report as three_report
          report['split_checkpoint'] = read_report(stage / 'split-checkpoint-status.json')
          report['three_attribution'] = three_report(report)
          report['three_attribution']['partial'] = report['state'] != 'external_split_three_complete'
          report['three_attribution']['completed_trial'] = report['state'] == 'external_split_three_complete'
          if report.get('stop_reason') == 'display_link_guard':
            # Capture after the isolated worker has stopped, without modifying
            # the interface or interpreting aggregate errors as packet loss.
            try:
              from openpilot.tools.jetson.ncm_rx_diagnostics import snapshot
              ncm_receipt = read_report(Path('/run/nexo-ncm-status.json'))
              report['split_stop_ncm_diagnostics'] = {
                'sample': snapshot('jetson', ncm_receipt, driver=True, kernel=True),
                'error_history': (ncm_receipt.get('data_error_history') or [])[-8:],
                'scope': 'post_stop_observation_not_root_cause'}
            except (OSError, ValueError, RuntimeError):
              report['split_stop_ncm_diagnostics'] = {'state': 'unavailable'}
      shutil.rmtree(stage)
      report.update(artifacts_deleted=True, production_engine_published=False)
      if headroom:
        report['after_services'] = bench_snapshot()
        report['service_continuity'] = compare_services(before_services, report['after_services'])
        report['after_cleanup_available_bytes'] = report['after_services']['available_bytes']
      if report.get('research_candidate'):
        report.update(artifacts_deleted=False, scratch_artifacts_deleted=True)
      if retain_checked_prepatch:
        report['artifacts_deleted'] = not bool(report.get('checked_prepatch', {}).get('retained'))
        report['scratch_artifacts_deleted'] = True
      if external:
        report['ssh_guard'] = guard_evidence()
        from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
        report['after_cleanup_memory'] = meminfo_bytes()
        report['after_cleanup_available_bytes'] = report['after_cleanup_memory'].get('MemAvailable_bytes')
        # A final guard failure must never inherit a child-only success receipt.
        if report['state'] in ('failed', 'timed_out'):
          report.update(gpu_inference_verified=False, gpu_parity_verified=False)
        save_json(target, report)
      else:
        report['diagnosis'] = classify_trial(report)
        report['feasibility'] = assess_feasibility(report, timeline.export())
        report['hud_observer'] = hud_observer_contract(report)
        _store(target, report)
    return report


def late_trim_summary(report):
  # Full evidence stays in the private result and timeline files, even on a guard stop.
  summary = {k: report[k] for k in ('state', 'phase', 'error', 'diagnosis', 'elapsed_s', 'minimum_memory_available_bytes',
             'engine_build_attempted', 'whole_plan_built', 'gpu_inference_verified', 'gpu_parity_verified',
             'vehicle_control_enabled', 'production_activation_allowed', 'late_trim', 'refit_window',
             'strip_refit_requested', 'strip_refit_verified', 'identical_refit', 'inference_ms',
             'headroom_requested', 'service_continuity', 'after_cleanup_available_bytes', 'driver_trace_requested', 'supervisor_reclaim',
             'trt_requests', 'eligible_trim_observed', 'trt_request_scope', 'largest_ram_drop', 'baseline_pressure', 'full_build_memory_savings_proven') if k in report}
  if report.get('headroom_requested') or report.get('state') == 'blocked_preflight':
    summary['memory_admission'] = report.get('memory_admission')
  if report.get('strip_refit_requested'):
    worker = report.get('worker_result', report)
    summary['plan_bytes'] = worker.get('whole_plan_receipt', {}).get('engine_bytes')
    summary['strip_refit_verified'] = worker.get('strip_refit_verified', False)
    summary['identical_refit'] = worker.get('identical_refit')
    if worker.get('error'):
      summary['worker_error'] = worker['error']
  summary['largest_builder_jump'] = report.get('tactic_pressure', {}).get('largest_builder_jump')
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-ssh', required=True, help='Verified comma@192.168.100.127')
  parser.add_argument('--identity-file', help='Existing approved SSH private key, if needed')
  parser.add_argument('--samples', type=int, default=3)
  parser.add_argument('--timeout-s', type=int,
                      help=f'Whole-trial deadline in seconds (minimum 60). 140-frame CPU or split GPU: default {STATEFUL_CPU_TIMEOUT_S}, '
                           f'max {MAX_STATEFUL_CPU_TIMEOUT_S}. Other trials: default {TRIAL_TIMEOUT_S}, max {MAX_TRIAL_TIMEOUT_S}.')
  parser.add_argument('--workspace-mib', type=int, default=None,
                      help='Explicit TensorRT tactic workspace cap (256..1024 MiB); not a total GPU memory cap')
  parser.add_argument('--optimization-level', type=int, default=3, choices=(0, 1, 2, 3),
                      help='TensorRT builder tactic exploration level; 0 is minimum')
  parser.add_argument('--split-builder', action='store_true',
                      help='Patch ONNX in a separate CPU-only process before importing TensorRT')
  parser.add_argument('--tactic-dram-mib', type=int, choices=(128, 256, 512, 1024), default=None,
                      help='Opt-in TensorRT tactic DRAM budget; 128 requires checked prepatch reuse and isolated no-compilation-cache; not total CUDA memory')
  parser.add_argument('--partition-plan-only', action='store_true',
                      help='CPU-only graph cut candidates; never build a TensorRT engine')
  parser.add_argument('--partition-extract-only', action='store_true',
                      help='Guarded CPU-only extraction of two pinned ONNX halves; no TRT, CAN or HUD')
  parser.add_argument('--partition-parity-only', action='store_true',
                      help='Guarded CPU-only N16 numerical comparison; requires existing verified halves')
  parser.add_argument('--detach-short', action='store_true', help='Acknowledge a guarded first-frame management request under the shared lock')
  parser.add_argument('--gpu-trace-left', metavar='TENSOR', nargs='*', default=None,
                      help='Trace frame zero: up to two producer outputs, precision-pair for the Carrot FP16 flag A/B, precision-off for the disabled flag alone, encoder-upstream for image features before Add_26, encoder-stages for four upstream checkpoints, conv-isolated for FP16/FP32 stem engines, conv-mixed for paired FP32 and FP32-to-FP16 engines, conv-cpu-bias for CPU-only first Conv bias ablation, layernorm-isolated for the first stem LayerNorm, matmul-isolated for the pinned MatMul_407, residual-isolated for the original Add_26/Mul_27/Add_27 block, precision-integrated for the previous six-layer Carrot A/B, or precision-tail for the guarded four-layer A/B without stem constraints or precision-inspect for the four-layer A/B with detailed engine metadata, precision-origin for native vs resolved ONNX metadata and final FP16 rounding without a GPU build, precision-rounding for CPU-only local operand and output rounding attribution, precision-accumulation for CPU-only three-node residual storage sensitivity ; final-output-impact for one-frame GPU-left/CPU-right output sensitivity; precision-fp32-reference for CPU-only widened resolved graph comparison; precision-three-way for same-input CPU original/widened and GPU-left CPU-tail comparison (precision and final-output-impact modes require --carrot-builder-profile).')
  parser.add_argument('--carrot-builder-profile', action='store_true',
                      help='Use upstream TRT10 weak FP16/opt3 with NEXO memory guards; existing N16 only, no publication')
  parser.add_argument('--whole-carrot-probe', action='store_true',
                      help='Scratch whole model and separate loader; requires --split-builder --workspace-mib 256 and opt3/tactic512 or opt0/tactic256')
  parser.add_argument('--whole-prepatch-only', action='store_true',
                      help='Isolated CPU-only ONNX preprocessing measurement; no engine or GPU options')
  parser.add_argument('--retain-checked-prepatch', action='store_true',
                      help='Retain the exact checked CPU-only ONNX in a single private offline slot')
  parser.add_argument('--reuse-checked-prepatch', action='store_true',
                      help='Use verified offline ONNX instead of patch subprocess in isolated no-compilation-cache trial')
  parser.add_argument('--whole-lean-builder', action='store_true',
                      help='Isolated tactic256 builder without Python ONNX, requires verified prepatch reuse')
  parser.add_argument('--whole-tactic-trace', action='store_true', help='One private TRT allocator trace after a strip guard stop')
  parser.add_argument('--whole-headroom-probe', action='store_true',
                      help='One isolated comparison after a driver guard stop, requiring greater measured starting RAM')
  parser.add_argument('--whole-driver-trace', action='store_true', help='Compare CUDA, NvMap and tactic windows after a traced drop')
  parser.add_argument('--whole-pressure-trim', action='store_true', help='Compare earlier trim only after eligible trace evidence')
  parser.add_argument('--whole-strip-refit', action='store_true',
                      help='Strip refittable weights from a private plan and restore the identical checked ONNX before replay')
  parser.add_argument('--whole-late-trim', action='store_true',
                      help='One isolated refit-phase heap release after a verified Opt3 guard stop')
  parser.add_argument('--whole-lean-opt3', action='store_true',
                      help='One guarded comparison of Carrot level 3 against a saved lean level 0 memory stop')
  parser.add_argument('--whole-host-arena-bound', action='store_true',
                      help='Experimental glibc arena cap in isolated builder only; requires checked ONNX reuse and no-compilation-cache')
  parser.add_argument('--whole-parser-memory-probe', action='store_true',
                      help='Parse and trim free libc heap pages, then stop without engine build; whole opt0/tactic256 only')
  parser.add_argument('--whole-memory-wait-s', type=int, default=0,
                      help='Observe naturally available RAM for up to 120 seconds before isolated compilation-cache build; no guard changes')
  parser.add_argument('--whole-no-compilation-cache', action='store_true',
                      help='Disable JIT compilation caching for explicit bounded whole profiles; existing guards remain')
  parser.add_argument('--partition-gpu-parity', action='store_true',
                      help='Offroad synthetic GPU trial using the accepted CPU cut 360; scratch engines only')
  parser.add_argument('--partition-stateful-cpu-only', action='store_true',
                      help='Offroad-only 140-frame raw N16 CPU comparison with explicit FP32 boundary transport; no GPU export')
  parser.add_argument('--partition-boundary-diagnose-only', action='store_true',
                      help='Guarded offline CPU-only error localization at eight cut tensors')
  parser.add_argument('--partition-cut', type=int, choices=(360, 361, 364), default=364,
                      help='N16 CPU partition cut; alternate cuts are limited to extraction/parity')
  args = parser.parse_args()
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  guard = CommaGuard(args.comma_ssh, args.identity_file, ROOT)
  from openpilot.tools.jetson.terminal_progress import terminal_progress
  with terminal_progress() if (args.partition_gpu_parity or args.whole_carrot_probe or args.whole_prepatch_only) and not args.detach_short else nullcontext() as progress:
    result = trial(guard, samples=args.samples, timeout_s=args.timeout_s, workspace_mib=args.workspace_mib,
                   optimization_level=args.optimization_level, split_builder=args.split_builder,
                   tactic_dram_mib=args.tactic_dram_mib, partition_plan_only=args.partition_plan_only,
                   partition_extract_only=args.partition_extract_only, partition_parity_only=args.partition_parity_only,
                   partition_boundary_diagnose_only=args.partition_boundary_diagnose_only, partition_cut=args.partition_cut,
                   partition_stateful_cpu_only=args.partition_stateful_cpu_only,
                   partition_gpu_parity=args.partition_gpu_parity, on_progress=progress, trace_targets=args.gpu_trace_left,
                   carrot_builder_profile=args.carrot_builder_profile, detach_short=args.detach_short,
                   whole_carrot_probe=args.whole_carrot_probe, parser_memory_probe=args.whole_parser_memory_probe,
                   no_compilation_cache=args.whole_no_compilation_cache, memory_wait_s=args.whole_memory_wait_s,
                   prepatch_only=args.whole_prepatch_only, retain_checked_prepatch=args.retain_checked_prepatch,
                   reuse_checked_prepatch=args.reuse_checked_prepatch,
                   host_arena_bound=args.whole_host_arena_bound, lean_builder=args.whole_lean_builder, lean_opt3=args.whole_lean_opt3,
                   late_trim=args.whole_late_trim, strip_refit=args.whole_strip_refit,
                   tactic_trace=args.whole_tactic_trace, pressure_trim=args.whole_pressure_trim,
                   driver_trace=args.whole_driver_trace, headroom=args.whole_headroom_probe)
  if args.whole_late_trim:
    result = late_trim_summary(result)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
