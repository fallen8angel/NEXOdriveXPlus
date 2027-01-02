"""FE pre-enqueue validation with simulated TensorRT metadata and CUDA statuses."""
from contextlib import nullcontext
import hashlib
import mmap
from pathlib import Path
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu, model_accuracy, nexo_n16_trt_memory, trt_diagnostics, trt_observation
from openpilot.tools.jetson.tests.test_fe_gpu_outputs import InputTransfers, history
from openpilot.tools.jetson.tests.test_trt_observation import runtime  # noqa: F401


@pytest.mark.parametrize('count', [16383, 16384, 16385, 65537])
def test_fe_warm_image_preserves_bits_and_next_draw(count):
  before = np.random.default_rng(20261115)
  after = np.random.default_rng(20261115)
  for dtype in (np.float16, np.uint8):
    expected = before.integers(0, 256, (1, count)).astype(dtype)
    actual = model_accuracy.random_image(after, (1, count), dtype)
    assert actual.shape == expected.shape and actual.dtype == dtype
    assert actual.tobytes() == expected.tobytes()
  assert before.bytes(128) == after.bytes(128)


def fe_engine():
  shapes = dict(img=(1, 12, 128, 256), big_img=(1, 12, 128, 256), desire_pulse=(1, 25, 8),
                traffic_convention=(1, 2), action_t=(1, 2), features_buffer=(1, 24, 512), outputs=(1, 2576))
  items = {}
  for i, (name, shape) in enumerate(shapes.items()):
    host = np.zeros(shape, np.float16)
    items[name] = NS(name=name, shape=shape, dtype=host.dtype, host=host, nbytes=host.nbytes,
                     device_ptr=(i+1) << 20, host_ptr=host.ctypes.data, is_input=name != 'outputs')
  trt = NS(float16='half', float32='single', TensorFormat=NS(LINEAR='linear'),
           TensorLocation=NS(DEVICE='device'), TensorIOMode=NS(INPUT='in', OUTPUT='out'))
  native = NS(num_io_tensors=7, get_tensor_name=tuple(shapes).__getitem__, get_tensor_shape=shapes.__getitem__,
              get_tensor_mode=lambda n: 'out' if n == 'outputs' else 'in', get_tensor_dtype=lambda n: 'half',
              get_tensor_format=lambda n: 'linear', get_tensor_location=lambda n: 'device',
              get_tensor_vectorized_dim=lambda n: -1, get_tensor_components_per_element=lambda n: -1,
              get_tensor_bytes_per_component=lambda n: -1)
  context = NS(get_tensor_shape=shapes.__getitem__, get_tensor_address=lambda n: items[n].device_ptr,
               get_tensor_strides=lambda n: tuple(s//2 for s in items[n].host.strides))
  return NS(engine=native, context=context, bindings=items, inputs={n: b for n, b in items.items() if b.is_input},
            outputs={'outputs': items['outputs']}, host_input=lambda n: items[n].host, cleanup_errors=[]), trt


@pytest.mark.parametrize('fault', [
  'valid', 'vectorized', 'padded', 'nonlinear', 'host_location', 'wrong_address', 'aliased_device',
  'aliased_host', 'wrong_buffer', 'short', 'missing_api', 'extra', 'bad_direction', 'warm_release', 'capture_release',
  'partial_free', 'partial_host_free', 'partial_stream_destroy', 'partial_clean',
  'low_before', 'low_during', 'low_after', 'missed_read', 'missing_after', 'exit_dip', 'exit_lost', 'export_dtype', 'binding_dtype', 'second_image_oom',
  'digest_skipped', 'finish_skipped', 'finish_repeated',
  *(f'source_{edge}_{issue}' for edge in ('before', 'after') for issue in ('low', 'missing', 'replaced', 'drift')),
  'timeout_source_before', 'timeout_source_after',
  *(f'hash_{stage}_{edge}_{fault}' for stage in ('build', 'postload') for edge in ('before', 'after') for fault in ('low', 'missing')),
  *(f'plan_{stage}_{op}' for stage in ('saved', 'map', 'loaded', 'final') for op in ('linked', 'replaced')),
  *(f'{mode}_plan_{issue}' for mode in ('repeat', 'continuous')
    for issue in ('unchanged', 'budget_low', 'budget_missing', 'short_buffer', 'close_buffer', 'close_in_time', 'close_deadline',
                  'short_retained', 'paced_retained', 'paced_cancel_retained',
                  'close_summary_drift', *(f'{stage}_drift_{edge}' for stage in ('short', 'close') for edge in ('before', 'after')),
                  *(f'close_summary_{op}' for op in ('total', 'dirty', 'deadline', 'low', 'missing', 'exact', 'after', 'lost_proof', 'snapshot', 'unknown')),
                  *(f'{stage}_{op}' for stage in ('short', 'paced', 'close') for op in ('linked', 'replaced', 'lost', 'truncated', 'dirty')))),
  'repeat_warmup', 'repeat_sample', 'repeat_final', 'repeat_signed_zero', 'repeat_detached', 'repeat_mode',
  'repeat_byte_warmup', 'repeat_byte_sample', 'repeat_byte_final',
  'repeat_ptr', 'repeat_stream', 'repeat_registration', 'repeat_context',
  'stale_warmup', 'stale_sample', 'stale_final', 'failed_reset', 'input_reset_failure', 'readback_sync_failure',
  'startup_raw_stale', 'startup_raw_nan', 'startup_raw_detached', 'startup_graph_stale', 'startup_graph_nan',
  'startup_graph_skipped_byte', 'startup_graph_detached', 'startup_graph_signed_zero', 'startup_graph_tail', 'startup_graph_missing', 'startup_none',
  'startup_graph_swap', 'startup_graph_after', 'startup_raw_overwrite', 'startup_graph_overwrite',
  'transient_graph', 'transient_after_first', 'transient_before_final', 'timeout_after_first', 'timeout_before_final', 'timeout_load', 'timeout_feed',
  'transient_reset_raw', 'transient_reset_graph', 'transient_reset_sample', 'transient_reset_final',
  'timeout_reset_raw', 'timeout_reset_graph', 'timeout_reset_sample', 'timeout_reset_final',
  *(f'{kind}_readback_{step}' for kind in ('transient', 'timeout') for step in ('raw', 'graph', 'first', 'sample', 'final', 'replay', 'control', 'repeat')),
  'transient_reset_replay', 'transient_reset_control', 'transient_reset_repeat',
  'timeout_reset_replay', 'timeout_reset_control', 'timeout_reset_repeat',
  *(f'{kind}_staged_{op}_{step}' for kind in ('transient', 'timeout') for op in ('reset', 'readback')
    for step in ('replay', 'control', 'repeat')),
  *(f'{kind}_staged_readback_{step}' for kind in ('transient', 'timeout') for step in ('raw', 'graph', 'first', 'sample', 'final')),
  *(f'{kind}_synced_readback_{step}' for kind in ('transient', 'timeout')
    for step in ('raw', 'graph', 'first', 'sample', 'final', 'replay', 'control', 'repeat')),
  *(f'{kind}_partial{sent}_readback_{step}' for kind in ('transient', 'timeout') for sent in (1, 6, 7)
    for step in ('raw', 'graph', 'first', 'sample', 'final', 'replay', 'control', 'repeat')),
  *(f'{kind}_partial{sent}_reset_{step}' for kind in ('transient', 'timeout') for sent in (1, 6)
    for step in ('raw', 'graph', 'first', 'sample', 'final', 'replay', 'control', 'repeat')),
  'feed_entry', 'feed_second', 'feed_unknown', 'feed_drift', 'feed_precision', 'feed_partial_model',
  'postload_changed', 'drift_after_build', 'drift_warm_entry', 'drift_benchmark',
  'preload_low', 'preload_low_after', 'postload_low', 'postload_units', 'postload_duplicate', 'dip_warm_entry', 'dip_warm', 'dip_benchmark',
  'load_start', 'load_plan', 'load_deserialized', 'load_context', 'load_dip', 'load_lost', 'load_skipped', 'load_reordered', 'load_total',
  'startup_raw_device_input_bit', 'startup_graph_missing_h2d', 'repeat_missing_d2h', 'repeat_final_missing_h2d',
  'startup_raw_input_bit', 'startup_graph_input_bit', 'repeat_input_bit', 'repeat_final_input_bit',
  'startup_raw_registration', 'startup_graph_registration', 'startup_raw_context', 'startup_graph_stream',
])
def test_fe_blocks_unsafe_bindings_before_first_enqueue(tmp_path, monkeypatch, request, fault):
  engine, trt = fe_engine()
  native, context, items = engine.engine, engine.context, engine.bindings
  interface = {side: {k: dict(shape=list(b.shape), dtype='FLOAT16') for k, b in getattr(engine, side).items()}
               for side in ('inputs', 'outputs')}
  if fault == 'export_dtype':
    interface['inputs']['img']['dtype'] = 'UINT8'
  elif fault == 'binding_dtype':
    items['outputs'].dtype = np.dtype('float32')
  elif fault == 'vectorized':
    native.get_tensor_vectorized_dim = lambda n: 1 if n == 'img' else -1
  elif fault == 'padded':
    context.get_tensor_strides = lambda n: (0, 2) if n == 'outputs' else tuple(s//2 for s in items[n].host.strides)
  elif fault == 'nonlinear':
    native.get_tensor_format = lambda n: 'chw4' if n == 'big_img' else 'linear'
  elif fault == 'host_location':
    native.get_tensor_location = lambda n: 'host' if n == 'features_buffer' else 'device'
  elif fault == 'wrong_address':
    context.get_tensor_address = lambda n: items[n].device_ptr + int(n == 'outputs')
  elif fault == 'aliased_device':
    items['outputs'].device_ptr = items['img'].device_ptr + 256
  elif fault == 'aliased_host':
    items['action_t'].host = items['traffic_convention'].host
    items['action_t'].host_ptr = items['action_t'].host.ctypes.data
  elif fault == 'wrong_buffer':
    engine.host_input = lambda n: items[n].host.copy()
  elif fault == 'short':
    items['outputs'].nbytes -= 2
  elif fault == 'missing_api':
    del native.get_tensor_location
  elif fault == 'extra':
    native.num_io_tensors += 1
  elif fault == 'bad_direction':
    native.get_tensor_mode = lambda n: 'in'

  calls = []
  # Run a plain warmup, optionally a captured graph, then 3+2 benchmarks and a final replay.
  staged = '_staged_' in fault
  partial = {'partial1': 1, 'partial6': 6, 'partial7': 7}.get(fault.partition('_')[2].partition('_')[0], 0)
  synced = '_synced_' in fault
  action = fault.replace('_staged_', '_').replace('_synced_', '_').replace(f'_partial{partial}_', '_')
  reset_fault = action.partition('_reset_')[2] if action.startswith(('timeout_reset_', 'transient_reset_')) else ''
  readback_fault = action.partition('_readback_')[2] if action.startswith(('timeout_readback_', 'transient_readback_')) else ''
  stop_at = {'raw': 1, 'graph': 2, 'first': 2, 'sample': 6, 'final': 7, 'replay': 8, 'control': 9, 'repeat': 10}.get(reset_fault or readback_fault)
  replay_fault = (reset_fault or readback_fault) in ('replay', 'control', 'repeat')
  mode, late_plan, issue = fault.partition('_plan_')
  if late_plan:
    fault = 'plan_' + issue
  source_fault = fault.startswith(('source_', 'timeout_source_')) or late_plan
  source_hash, summary_reads = [], []
  submitted = []
  resets = launches = 0
  device = np.zeros_like(items['outputs'].host)

  def upload(dst, src, size, stream):
    nonlocal resets
    if partial and reset_fault and launches == stop_at - 1:
      submitted.append(dst)
    resets += 1
    assert (dst, src, size, stream) == (items['outputs'].device_ptr, items['outputs'].host_ptr, 5152, 7)
    if fault == 'failed_reset':
      raise RuntimeError('simulated sentinel transfer failure')
    np.copyto(device, items['outputs'].host)

  engine.stream, engine.graph_exec = 7, None
  transfers = InputTransfers(engine, upload, monkeypatch)
  transfers.device_output = device
  staged_at = []
  if staged:
    # Lose the reserve after the CPU has copied or compared all six pinned
    # inputs, before the first device reset or independent D2H submission.
    from openpilot.tools.jetson import engine_candidates
    target, attr = (engine_candidates, 'load_verified_inputs') if reset_fault else (fe_gelu, 'verify_pinned_inputs')
    original = getattr(target, attr)
    def stage(*args, **kwargs):
      result = original(*args, **kwargs)
      if launches == (stop_at - 1 if reset_fault else stop_at):
        staged_at.append(launches)
      return result
    monkeypatch.setattr(target, attr, stage)
  if partial and reset_fault:
    # Lose the reserve for one input-to-input or input-to-output transition.
    # The original output upload marks the end of the six input resets.
    def clear(ptr, *args):
      if launches == stop_at - 1:
        submitted.append(ptr)
      return transfers.clear(ptr, *args)
    transfers._rt.cudaMemsetAsync = clear
  if readback_fault:
    # The engine's own transfer completed. A second, independent D2H audit
    # must not start after losing the protected RAM or the paced time budget.
    copy = transfers.memcpy_d2h_async
    def readback(*args):
      if launches == stop_at:
        submitted.append(args[1])
      copy(*args)
    transfers.memcpy_d2h_async = readback
    if synced:
      # The wait itself can consume the time budget. A RAM dip after
      # completion may recover during the full pinned-input comparison.
      synchronize = transfers.stream_sync
      def finish(stream):
        synchronize(stream)
        if launches == stop_at:
          calls.append('synced')
      transfers.stream_sync = finish
      check_pinned = fe_gelu.verify_pinned_inputs
      def compare_pinned(*args):
        check_pinned(*args)
        if calls[-1] == 'synced':
          calls.append('compared')
      monkeypatch.setattr(fe_gelu, 'verify_pinned_inputs', compare_pinned)
    if partial:
      # A failed guard must drain every pending copy, including a full
      # set of seven if the output enqueue crossed the RAM floor.
      synchronize = transfers.stream_sync
      def drain_partial(stream):
        if launches == stop_at and len(transfers.pending) == partial:
          assert stream == engine.stream
          for host, data in transfers.pending:
            np.copyto(host, data)
          transfers.pending.clear()
          calls.append('drain')
        else:
          synchronize(stream)
      transfers.stream_sync = drain_partial
  if reset_fault in ('raw', 'graph') or replay_fault:
    sync = transfers.stream_sync
    def sync_warm(stream):
      if resets == (stop_at - 1 if partial and reset_fault else stop_at) and not transfers.pending:
        calls.append('drain')
      else:
        sync(stream)
    transfers.stream_sync = sync_warm
  if fault in ('input_reset_failure', 'failed_reset'):
    # A failed reset drains outstanding writes before the first D2H audit.
    def drain(stream):
      assert stream == engine.stream and not transfers.pending
      calls.append('drain')
    transfers.stream_sync = drain
  if fault == 'input_reset_failure':
    transfers._rt.cudaMemsetAsync = lambda *_: (1,)
  elif fault == 'readback_sync_failure':
    def fail_sync(stream):
      raise RuntimeError('readback synchronization failed')
    transfers.stream_sync = fail_sync

  warming = True
  failed_repeat = {'repeat_byte_warmup': 1, 'repeat_byte_final': 6,
                   'repeat_warmup': 1, 'repeat_final': 6, 'repeat_final_input_bit': 6, 'repeat_final_missing_h2d': 6}.get(fault, 5)

  def warm():
    nonlocal warming
    calls.append('warm')
    # New chunking must not change a single input element, even across both images.
    rng = np.random.default_rng(20261115)
    for key in ('big_img', 'img'):
      host = items[key].host
      np.testing.assert_array_equal(host, rng.integers(0, 256, host.shape).astype(host.dtype))
    for key in ('action_t', 'desire_pulse', 'features_buffer', 'traffic_convention'):
      assert items[key].host.tobytes() == bytes(items[key].nbytes)
    if fault != 'startup_none':
      engine.run()
    if fault.startswith('startup_graph_') or fault in ('valid', 'transient_graph', 'capture_release') or (reset_fault or readback_fault) == 'graph':
      engine.graph_exec = object()
      if fault == 'capture_release':
        engine.cleanup_errors.append('graph_destroy')
      if fault != 'startup_graph_missing':
        engine.run()
    if fault == 'startup_graph_after':
      engine.graph_exec = object()
    if fault.endswith('_overwrite'):
      items['outputs'].host[0, -1] = -0.
    warming = False
    if fault == 'warm_release':
      engine.cleanup_errors.append('graph_destroy')
    return 'simulated'

  def run():
    nonlocal launches
    launches += 1
    if warming:
      phase = 'graph' if engine.graph_exec is not None else 'raw'
      if phase == 'graph' and fault == 'transient_graph':
        calls.append('graph')
      broken = fault.removeprefix('startup_' + phase + '_')
      transfers.enqueue(broken)
      if broken == 'input_bit':
        items['features_buffer'].host[0, -1, -1] = -0.
      elif broken == 'registration':
        context.get_tensor_address = lambda n: items[n].device_ptr + 256 * (n == 'features_buffer')
      elif broken == 'context':
        engine.context = NS(**vars(context))
      elif broken == 'swap':
        engine.graph_exec = object()
      elif broken == 'stream':
        engine.stream += 1
      device[:, :-1] = 0
      if broken == 'skipped_byte':
        device.view(np.uint8)[0, -1] = 0  # Leave the previous low byte on the device.
      elif broken != 'stale':
        device[0, -1] = {'nan': np.nan, 'signed_zero': -0., 'tail': 1.}.get(broken, 0.)
      host = items['outputs'].host
      np.copyto(host, device)
      return {'outputs': host.copy() if broken == 'detached' else host}
    calls.append('run')
    transfers.enqueue(fault.removeprefix('repeat_').removeprefix('final_') if calls.count('run') == failed_repeat else None)
    if fault.startswith('repeat_byte_') and calls.count('run') == failed_repeat:
      # Last FP16 output is +0, as in the verified warm run. Skip the low
      # byte on the device and let both D2H copies complete normally.
      device.view(np.uint8)[0, :-2] = 0
      device.view(np.uint8)[0, -1] = 0
      host = items['outputs'].host
      np.copyto(host, device)
      return {'outputs': host}
    device.fill(0)
    if source_fault or fault in ('dip_benchmark', 'drift_benchmark') or fault.startswith(('transient_', 'timeout_')):
      items['outputs'].host.fill(0)
      return {'outputs': items['outputs'].host}
    if fault.startswith('repeat_'):
      host = items['outputs'].host
      host.fill(0)
      if calls.count('run') == failed_repeat:
        if fault == 'repeat_detached':
          return {'outputs': host.copy()}
        if fault in ('repeat_missing_d2h', 'repeat_final_missing_h2d'):
          return {'outputs': host}
        elif fault.endswith('_input_bit'):
          items['action_t'].host[0, -1] = -0.
        elif fault == 'repeat_mode':
          engine.graph_exec = object()
        elif fault == 'repeat_ptr':
          items['outputs'].device_ptr += 256
        elif fault == 'repeat_stream':
          engine.stream += 1
        elif fault == 'repeat_registration':
          context.get_tensor_address = lambda n: items[n].device_ptr + 256 * (n == 'outputs')
        elif fault == 'repeat_context':
          engine.context = NS(**vars(context))
        else:
          host[0, -1] = -0. if fault == 'repeat_signed_zero' else 1.
          np.copyto(device, host)
      return {'outputs': host}
    if fault.startswith('stale_'):
      pending = {'stale_warmup': 1, 'stale_sample': 5, 'stale_final': 6}[fault]
      if calls.count('run') != pending:
        items['outputs'].host.fill(0)
      return {'outputs': items['outputs'].host}
    raise RuntimeError('simulated stop after binding admission')

  # The guard closes over the execution context. A replay callback retaining
  # that guard at close could leave the child alive after its TensorRT parent.
  guard_refs, guards_at_close = [], []
  guard = fe_gelu.binding_guard

  def tracked_guard(engine):
    verify = guard(engine)
    guard_refs.append(weakref.ref(verify))
    return verify

  def close():
    calls.append('close')
    if late_plan:
      held_at_close.append(sum(ref().nbytes for ref in leaked if ref() is not None))
      disturb_plan('close', tmp_path/'stage'/'experiment.plan')
      if fault in ('plan_close_in_time', 'plan_close_deadline'):
        # Do not require a second 450 s replay on close. Still reject the
        # exact watchdog deadline, even if the content hash would match.
        now = trial['fe_deadline_ns'] - int(fault == 'plan_close_in_time')
        monkeypatch.setattr(experiments, 'time', NS(monotonic_ns=lambda: now))
    guards_at_close.extend(ref() is not None for ref in guard_refs)

  monkeypatch.setattr(fe_gelu, 'binding_guard', tracked_guard)
  engine.warm, engine.run, engine.close = warm, run, close
  monkeypatch.setattr(trt_diagnostics, 'instrument_builder', lambda *a, **k: None)
  monkeypatch.setattr(experiments, 'checked_parser_input', lambda _, **kw: nullcontext(lambda: True))
  floor = 2 << 30
  after = None if fault == 'missing_after' else floor - 1024 * (fault == 'low_after')
  final = None if fault == 'plan_close_summary_unknown' else floor - 1024 * (fault == 'plan_close_summary_snapshot')
  snapshots = iter((floor - 1024 * (fault == 'low_before'), after, final))
  monitor = dict(samples=1, host_memavailable_min_bytes=floor)
  images, held = [], []
  random_image = model_accuracy.random_image

  def track_image(*args, **kwargs):
    if images and fault == 'second_image_oom':
      raise MemoryError('second image allocation failed')
    image = random_image(*args, **kwargs)
    images.append(weakref.ref(image))
    return image

  def snapshot():
    held.append(sum(ref().nbytes for ref in images if ref() is not None))
    changed = (fault == 'drift_after_build' and len(held) == 2) or (fault == 'plan_close_summary_total' and len(held) == 3)
    return dict(MemAvailable_bytes=next(snapshots), MemTotal_bytes=(7 if changed else 8) << 30)

  monkeypatch.setattr(model_accuracy, 'random_image', track_image)
  monkeypatch.setattr(experiments, 'memory_snapshot', snapshot)
  load_monitor = experiments._BuildSamples()
  load_monitor.update(samples=2, host_memavailable_min_bytes=floor - 1024 * (fault == 'load_start'))

  def monitored(path, *, expected_total):
    assert expected_total == 8 << 30
    load_monitor.total = expected_total
    return nullcontext(load_monitor if path.name == 'load-memory.json' else monitor)

  monkeypatch.setattr(experiments, 'build_memory', monitored)
  phase = ['build']
  hashed = []
  hash_probes = []
  feature_sizes = []
  if fault == 'feed_precision':
    zeros = np.zeros
    def check_features(shape, *args, **kwargs):
      values = zeros(shape, *args, **kwargs)
      if shape == items['features_buffer'].shape:
        feature_sizes.append(values.nbytes)
      return values
    monkeypatch.setattr(np, 'zeros', check_features)
  raw = Path.read_text
  def probe(path, *args, **kwargs):
    if str(path) != '/proc/meminfo':
      return raw(path, *args, **kwargs)
    sample = 'MemTotal: 8388608 kB\nMemAvailable: 2097152 kB'
    stage = 'source' if source_hash and hash_probes.count('source') < 2 else phase[-1]
    if stage == 'source' or (stage == 'build' and 'plan_after_write_bytes' in monitor) or (stage == 'postload' and hash_probes.count(stage) < 2):
      # The sampler has exited. A full digest needs its 128 KiB read buffer
      # until the call returns. The live floor applies again immediately after it.
      edge = source_hash[-1] if stage == 'source' else 'after' if stage in hash_probes else 'before'
      hash_probes.append(stage)
      needed = (floor >> 10) + (128 if edge == 'before' else 0)
      label = f'source_{edge}' if stage == 'source' else f'hash_{stage}_{edge}'
      if fault == f'{label}_drift':
        sample = sample.replace('8388608', '7340032')
      if fault == f'{label}_missing':
        return ''
      return sample.replace('2097152', str(needed - int(fault == f'{label}_low')))
    if calls[-1:] == ['accepted'] and fault.startswith('plan_budget_'):
      return '' if fault.endswith('missing') else sample.replace('2097152', '2097151')
    if late_plan and calls[-1:] in (['accepted'], ['close']):
      # First read is either the paced entry or the cleanup summary.
      # The next two bracket the plan digest. Change only one sample.
      stage = 'short' if calls[-1] == 'accepted' else 'close'
      if '_drift' in fault:
        index = hash_probes.count(stage)
        hash_probes.append(stage)
        labels = (f'plan_{stage}_summary_drift', f'plan_{stage}_drift_before', f'plan_{stage}_drift_after')
        if fault == labels[index]:
          sample = sample.replace('8388608', '7340032')
      if calls[-1] == 'close' and fault.startswith('plan_close_summary_'):
        if not summary_reads and fault.endswith(('_low', '_missing', '_exact')):
          # The final build summary reader needs 64 KiB. Releasing its
          # buffer may restore enough room for the larger plan digest.
          if fault.endswith('_missing'):
            return ''
          return sample.replace('2097152', str((floor >> 10) + 64 - int(fault.endswith('_low'))))
        if summary_reads and fault.endswith('_after'):
          return sample.replace('2097152', '2097151')
      # Reserve the 128 KiB hash buffer on top of the runtime floor.
      return sample.replace('2097152', str((floor >> 10) + 128 - int(fault == f'plan_{stage}_buffer')))
    if phase[-1] == 'postload' and not calls and not items['img'].host.any():
      # Before the first upload. The output staging buffers already exist.
      if fault == 'feed_drift':
        sample = sample.replace('8388608', '7340032')
      if fault == 'feed_unknown':
        return sample.removesuffix('kB') + 'bytes'
      # Include the int64 draw block and FP16 lookup table. The first
      # passing KiB sample admits the full set, one KiB less must not.
      needed = sum(b.nbytes for b in engine.inputs.values()) + 16384 * 8 + 256 * 2
      if fault == 'feed_second' and images:
        needed = items['img'].nbytes + 16384 * 8 + 256 * 2
        return sample.replace('2097152', str((floor + needed - 1) // 1024))
      kib = (floor + needed + 1023) // 1024 - int(fault == 'feed_entry')
      return sample.replace('2097152', str(kib))
    if phase[-1] == 'deserialized' and fault == 'load_total':
      return 'MemAvailable: 2097152 kB'
    if phase[-1] == 'loaded':
      phase.append('postload')
      if fault == 'postload_changed':
        # Only the final direct allocation read observes the changed total.
        return sample.replace('8388608', '9437184')
      if fault == 'postload_units':
        return sample.removesuffix('kB') + 'bytes'
      if fault == 'postload_duplicate':
        return 'MemAvailable: 1024 kB\n' + sample
      dip = fault == 'postload_low'
    else:
      if phase[-1] == 'postload':
        # RAM recovers before the last benchmark readback.
        # A dip at the final enqueue recovers as soon as stream_sync drains it.
        if ((fault.startswith('transient_partial') and len(submitted) == partial and (partial != 7 or transfers.pending))
            or (fault.startswith('transient_staged_') and staged_at)
            or (fault.startswith('transient_synced_') and calls[-1:] == ['synced'])
            or (fault.startswith('transient_reset_') and resets == stop_at and launches < resets)
            or (fault.startswith('transient_readback_') and launches == stop_at and not submitted)
            or (fault == 'transient_graph' and engine.graph_exec is not None and 'graph' not in calls)
            or (fault == 'transient_after_first' and calls.count('run') == 1)
            or (fault == 'transient_before_final' and calls.count('run') == 5)):
          return sample.replace('2097152', '2097151')
      stage = 'benchmark' if calls.count('run') == 6 else 'warm' if 'warm' in calls else 'warm_entry'
      if phase[-1] == 'postload' and fault == 'drift_' + stage:
        return sample.replace('8388608', '7340032')
      dip = fault == 'load_' + phase[-1] or (phase[-1] == 'postload' and fault == 'dip_' + stage)
    return sample.replace('2097152', '2097151') if dip else sample
  monkeypatch.setattr(Path, 'read_text', probe)
  monkeypatch.setattr(fe_gelu, 'require_reserve', lambda: None)
  heap = dict(rss_before_kib=9012, rss_after_kib=3900, available_before_kib=(floor >> 10) - (fault == 'preload_low'),
              available_after_kib=(floor >> 10) - (fault == 'preload_low_after'))
  parser_heap = dict(heap, available_before_kib=floor >> 10, available_after_kib=floor >> 10)
  monkeypatch.setattr(fe_gelu, 'release_unused', lambda: heap if 'plan_after_write_bytes' in monitor else parser_heap)
  monkeypatch.setattr(nexo_n16_trt_memory, 'bounded_vendor_builder', lambda *a, **k: nullcontext())
  writers = []
  def disturb_plan(stage, path):
    if fault == f'plan_{stage}_linked':
      path.with_suffix('.alias').hardlink_to(path)
    elif fault.removeprefix('plan_') == f'{stage}_replaced':
      other = path.with_suffix('.new')
      other.write_bytes(path.read_bytes())
      other.replace(path)
    elif fault == f'plan_{stage}_lost':
      path.unlink()
    elif fault == f'plan_{stage}_truncated':
      path.write_bytes(b's')
    elif fault == f'plan_{stage}_dirty':
      writers[0][0] ^= 1

  def build(source, path, **kwargs):
    for stage, fraction in (('patch', 1.), ('parse', 0.), ('parse', 1.), ('build', 1.), ('fe_plan', 1.)):
      kwargs['report'](stage, fraction, 'simulated')
    monitor.update(samples=3, host_memavailable_min_bytes=floor - 1024 * (fault == 'low_during'),
                   incomplete=fault == 'missed_read')
    if fault != 'digest_skipped':
      kwargs['report']('fe_plan_digest', 1., hashlib.sha256(b'simulated').hexdigest())
    path.write_bytes(b'simulated')
    if fault.endswith('_dirty'):
      # Rewriting a previously dirtied page can leave inode, size and ctime unchanged.
      with path.open('r+b') as output:
        writer = mmap.mmap(output.fileno(), 0)
      request.addfinalizer(writer.close)
      writer[0] = writer[0]
      writers.append(writer)
    if fault != 'finish_skipped':
      kwargs['report']('build', 1., 'done')
    disturb_plan('saved', path)
    if fault == 'finish_repeated':
      kwargs['report']('build', 1., 'done')
    if fault == 'exit_dip':
      monitor['host_memavailable_min_bytes'] = floor - 1024
    if fault == 'exit_lost':
      monitor['incomplete'] = True
  if fault in ('low_after', 'missing_after', 'exit_dip', 'exit_lost'):
    from openpilot.tools.jetson import prepare_engine
    monkeypatch.setattr(prepare_engine, 'digest', lambda _: pytest.fail('read the plan after a failed build reserve check'))
  if fault.startswith(('plan_final_', 'hash_')):
    from openpilot.tools.jetson import prepare_engine
    digest_plan = prepare_engine.digest
    def replace_after_digest(path):
      hashed.append(phase[-1])
      value = digest_plan(path)
      if phase[-1] == 'postload':
        disturb_plan('final', path)
      return value
    monkeypatch.setattr(prepare_engine, 'digest', replace_after_digest)
  builder = NS(build_engine=build)
  trial = dict(name=fe_gelu.TRIAL, interface=interface, strict_fp32=True, fp16_flag=False, sha256=fe_gelu.CANDIDATE,
               onnx='unused', full_model=fault != 'feed_partial_model')
  if fault.startswith('timeout_'):
    deadline = 960 * 10**9
    slots = fe_gelu.PACED_FRAMES * fe_gelu.PERIOD_NS
    trigger = 1 if fault == 'timeout_after_first' else 5
    def clock():
      if source_fault:
        return deadline - slots + int(len(source_hash) >= (1 if fault.endswith('before') else 2))
      if staged:
        return deadline - slots + int(bool(staged_at))
      if partial:
        if partial == 7 and len(submitted) >= partial and len(transfers.pending) == partial:
          calls.append('deadline')
        return deadline - slots + int(len(submitted) >= partial)
      if synced:
        return deadline - slots + int('synced' in calls)
      if readback_fault:
        return deadline - slots + int(launches >= stop_at)
      if reset_fault:
        return deadline - slots + int(resets >= stop_at)
      if fault == 'timeout_load':
        return deadline - slots + int('loaded' in phase)
      if fault == 'timeout_feed':
        return deadline - slots + int(bool(images))
      return deadline - slots + int(calls.count('run') >= trigger)
    monkeypatch.setattr(experiments, 'time', NS(monotonic_ns=clock, monotonic=lambda: clock() / 1e9))
    trial.update(paced=True, fe_deadline_ns=deadline)
  def load(path, *, expected_plan_sha256, on_fe_load=None):
    assert expected_plan_sha256 == hashlib.sha256(b'simulated').hexdigest()
    assert callable(on_fe_load.check_budget)
    if fault.startswith('partial_'):
      r = request.getfixturevalue('runtime')
      r.state['address_ok'] = False
      r.state['failure'] = (fault.removeprefix('partial_'), 1)
      return r.checked(path, expected_plan_sha256=expected_plan_sha256, on_fe_load=on_fe_load)
    if fault == 'load_start':
      pytest.fail('low load-entry RAM reached the deserializer')
    disturb_plan('map', Path(path))
    for step in ('plan', 'deserialized', 'context'):
      if fault == 'load_skipped' and step == 'context':
        continue
      phase.append(step)
      if on_fe_load is not None:
        on_fe_load('context' if step == 'plan' and fault == 'load_reordered' else step)
    if fault == 'load_dip':
      load_monitor['host_memavailable_min_bytes'] = floor - 1024
    if fault == 'load_lost':
      load_monitor['incomplete'] = True
    disturb_plan('loaded', Path(path))
    phase.append('loaded')
    return engine
  reference = [object()]
  if replay_fault or source_fault:
    from openpilot.tools.jetson import onnx_contract, prepare_engine
    # The last validated copy ends the benchmark. TensorRT is still live
    # when the original ONNX is hashed just before independent replay.
    def boundary(edge):
      source_hash.append(edge)
      disturb_plan(f'source_{edge}', tmp_path / 'stage' / 'experiment.plan')

    validate = onnx_contract.validate_outputs
    def checked(values, *args, **kwargs):
      validate(values, *args, **kwargs)
      if calls.count('run') == 6 and values['outputs'] is not items['outputs'].host:
        boundary('before')

    monkeypatch.setattr(onnx_contract, 'validate_outputs', checked)
    # Exercise the three actual guarded calls for one frame. Isolate the
    # worker from the model files and the remaining 147 frames.
    trial['source'] = 'original'
    digest = prepare_engine.digest
    def compute(path):
      if path != 'original':
        return digest(path)
      boundary('after')
      return trt_diagnostics.MODEL_SHA
    monkeypatch.setattr(prepare_engine, 'digest', compute)
    engine.run_without_graph = run
    inputs = {n: np.zeros_like(b.host) for n, b in engine.inputs.items()}
    reference = [None, None, history(inputs), [('static', bytes(device.nbytes))]]

    def compare(baseline, measured, *, audit, timings, jetlink):
      assert jetlink and baseline is reference
      audit({}, inputs, measured(inputs))
      raise RuntimeError('continued past unsafe FE replay')

    monkeypatch.setattr(fe_gelu, 'compare', compare)
  fe_history = None
  if late_plan:
    # Exercise the worker boundaries without pretending to time 9,001 synthetic calls.
    trial.update(paced=True, fe_deadline_ns=experiments.time.monotonic_ns() + 960 * 10**9)
    retained, leaked, held_at_close = [], [], []

    def interrupt(callback):
      # A retained exception chain can keep an entire FE input pair and
      # the replay closure (including the native context) alive past close.
      def fail(replay):
        pair = [np.zeros(items[key].shape, np.float16) for key in ('big_img', 'img')]
        leaked.extend(map(weakref.ref, pair))
        raise MemoryError('interrupted FE replay')
      try:
        fail(callback)
      except MemoryError as error:
        retained.append(error)
        if fault == 'plan_paced_cancel_retained':
          raise KeyboardInterrupt('cancel FE replay') from error
        raise RuntimeError('preserve FE diagnostic') from error

    def short(*args, **kwargs):
      if fault == 'plan_short_retained':
        interrupt(kwargs['replay'])
      disturb_plan('short', tmp_path/'stage'/'experiment.plan')
      return {'reference': {}, 'reference_outputs_sha256': 'a'*64}
    def accepted(report, *, require_timing):
      assert require_timing
      calls.append('accepted')
      return True
    def paced(*args, **kwargs):
      calls.append('paced')
      if fault in ('plan_paced_retained', 'plan_paced_cancel_retained'):
        interrupt(args[1])
      if fault == 'plan_close_summary_lost_proof':
        raise ValueError('simulated timing loss')
      disturb_plan('paced', tmp_path/'stage'/'experiment.plan')
      return {'replay_sha256': fe_gelu.paced_binding({}, 'a'*64, kwargs['plan_sha256'])}
    monkeypatch.setattr(fe_gelu, 'gpu_check', short)
    monkeypatch.setattr(fe_gelu, 'accepted', accepted)
    if mode == 'continuous':
      trial['paced'] = 'continuous'
      fe_history = NS(receipt={}, deadline_ns=trial['fe_deadline_ns'], check_budget=lambda: None,
                      replay=lambda ref, run, row: paced(ref, run, plan_sha256=row['plan_sha256']))
      monkeypatch.setattr(fe_gelu, 'continuous_module', lambda: NS(continuous_passed=lambda *args: True))
    else:
      monkeypatch.setattr(fe_gelu, 'paced_replay', paced)
      monkeypatch.setattr(fe_gelu, 'paced_passed', lambda *args, **kwargs: True)

    def verify_summary(self, path):
      summary_reads.append(path)
      disturb_plan('close_summary', path.with_name('experiment.plan'))
      if fault == 'plan_close_summary_deadline':
        monkeypatch.setattr(experiments, 'time', NS(monotonic_ns=lambda: trial['fe_deadline_ns']))
      if fault == 'plan_close_summary_lost_proof':
        return None
      return {}

    monkeypatch.setattr(trt_diagnostics.BuildSummary, 'verified', verify_summary)
  cancelled = fault == 'plan_paced_cancel_retained'
  with pytest.raises(KeyboardInterrupt, match='cancel FE replay') if cancelled else nullcontext():
    row, output = experiments.run_trial(trial, tmp_path/'stage', 2, builder=builder, engine_type=load,
                                        trt=trt, workspace=256 << 20, fe_reference=reference, fe_history=fe_history)
  if late_plan:
    if fault.endswith('_retained'):
      assert str(retained[0]) == 'interrupted FE replay'
      assert retained[0].__traceback__ is not None and len(leaked) == 2
      assert (held_at_close, guards_at_close) == ([0], [False])
    assert calls.count('close') == 1 and calls[-1] == 'close' and guards_at_close == [False]
    assert launches == resets == 7 and not transfers.pending and held[-1] == 0
    if cancelled:
      return
    assert row['vehicle_approved'] is False and row['production_cache_published'] is False
    if fault.startswith('plan_close_summary_'):
      assert len(summary_reads) == int(not fault.endswith(('_low', '_missing', '_snapshot', '_unknown', '_total', '_drift')))
    if fault in ('plan_unchanged', 'plan_close_in_time', 'plan_close_summary_exact'):
      assert row['state'] == 'fe_replay_passed' and output is not None and 'paced' in calls
    else:
      assert output is None and row['state'] == 'failed'
      assert ('paced' in calls) == fault.startswith(('plan_paced_', 'plan_close_'))
      if fault.startswith('plan_budget_'):
        expected = None if fault.endswith('missing') else floor - 1024
        assert 'MemoryError' in row['error'] and row['inference_checkpoints']['paced'] == expected
      elif fault.endswith('_retained'):
        assert 'preserve FE diagnostic' in row['error']
      elif '_drift' in fault or fault.endswith('_buffer'):
        key = 'cleanup_error' if fault.startswith('plan_close_') else 'error'
        assert '2 GiB reserve' in row[key]
      elif fault in ('plan_close_deadline', 'plan_close_summary_deadline'):
        assert 'watchdog expired' in row['cleanup_error']
      elif fault == 'plan_close_summary_lost_proof':
        assert row['failed_phase'] == 'fe_paced' and 'simulated timing loss' in row['error']
        assert 'build diagnostics' in row['cleanup_error']
      elif fault in ('plan_close_summary_total', 'plan_close_summary_low', 'plan_close_summary_missing', 'plan_close_summary_after',
                     'plan_close_summary_snapshot', 'plan_close_summary_unknown'):
        assert '2 GiB reserve' in row['cleanup_error']
      else:
        assert 'cleanup_error' in row or 'FE plan' in row.get('error', '')
    return
  assert output is None and row['state'] == 'failed' and row['vehicle_approved'] is False
  stamps = row['fe_stage_ns']
  assert list(stamps)[0] == 'build' and list(stamps)[-2:] == ['cleanup', 'closed']
  assert sorted(stamps.values()) == list(stamps.values())
  assert ('load' in stamps) == (row['failed_phase'] != 'building')
  assert ('warm' in stamps) == ('warm' in calls)
  if reset_fault == 'first':
    assert 'benchmark' in stamps and calls == ['warm', 'close']  # Interrupted before engine.run().
  else:
    assert ('benchmark' in stamps) == ('run' in calls)
  assert ('replay' in stamps) == replay_fault and 'paced' not in stamps
  assert guards_at_close == ([False] if row.get('fe_bindings_verified') else [])
  if 'warm' in calls:
    assert len(images) == 2
  assert held[-1] == 0  # No failed FE frame can be retained in the final memory sample.
  if fault in ('drift_after_build', 'low_before', 'low_during', 'low_after', 'missed_read', 'missing_after', 'exit_dip', 'exit_lost'):
    assert row['failed_phase'] == 'building' and 'plan_sha256' not in row
    assert calls == [] and 'MemoryError' in row['error']
    assert monitor['samples'] == (1 if fault == 'low_before' else 3)
  elif fault in ('digest_skipped', 'finish_skipped', 'finish_repeated'):
    assert row['failed_phase'] == 'building' and 'MemoryError' in row['error']
    assert phase == ['build'] and not calls and 'plan_sha256' not in row
  elif fault.startswith('hash_'):
    _, stage, edge, _ = fault.split('_')
    assert hashed == (['build'] if stage == 'postload' else []) + ([stage] if edge == 'after' else [])
    assert calls == (['close'] if stage == 'postload' else [])
    assert row['failed_phase'] == ('loading' if stage == 'postload' else 'building')
    assert 'MemoryError' in row['error'] and not images and 'fe_bindings_verified' not in row
  elif fault.startswith('plan_'):
    stage = fault.split('_')[1]
    assert calls == (['close'] if stage in ('loaded', 'final') else [])
    assert row['failed_phase'] == ('building' if stage == 'saved' else 'loading')
    assert 'FE plan' in row['error'] and not images
    if stage == 'map':
      assert phase[-1] == 'plan'
  elif fault == 'feed_partial_model':
    assert row['failed_phase'] == 'building' and 'incompatible memory profile' in row['error']
    assert not calls and not images
  elif fault in ('feed_entry', 'feed_second', 'feed_unknown', 'feed_drift'):
    assert row['fe_bindings_verified'] is True
    assert len(images) == int(fault == 'feed_second') and calls == ['close']
    assert 'MemoryError' in row['error'] and '2 GiB' in row['error']
    assert all(not b.host.any() for b in items.values())
  elif fault == 'second_image_oom':
    assert len(images) == 1 and calls == ['close'] and 'second image allocation' in row['error']
  elif fault in ('preload_low', 'preload_low_after'):
    assert row['failed_phase'] == 'loading' and calls == []
    assert row['preload_heap'] == heap and 'MemoryError' in row['error']
  elif fault.startswith('partial_'):
    r = request.getfixturevalue('runtime')
    assert row['failed_phase'] == 'loading' and 'failed to bind' in row['error']
    assert not calls and not images
    assert r.events[-3:] == ['host_free', 'free', 'stream_destroy']
    if fault == 'partial_clean':
      assert 'cleanup_error' not in row and not r.live
    else:
      assert len(r.live) == 1  # The failing CUDA release must not be retried.
      assert fault.removeprefix('partial_') + ': RuntimeError' in row['cleanup_error']
  elif fault.startswith('load_'):
    assert row['failed_phase'] == 'loading' and 'MemoryError' in row['error']
    assert calls == (['close'] if fault in ('load_dip', 'load_lost', 'load_skipped') else [])
    assert row['load_memory'] == load_monitor
    if fault == 'load_total':
      assert phase[-1] == 'deserialized' and row['load_checkpoints']['deserialized'] is None
    if fault in ('load_plan', 'load_deserialized', 'load_context'):
      assert phase[-1] == fault[5:] and row['load_checkpoints'][phase[-1]] == floor - 1024
  elif source_fault:
    assert source_hash == (['before', 'after'] if 'after' in fault else ['before'])
    assert calls.count('close') == 1 and calls[-1] == 'close' and launches == resets == 7
    if fault.startswith('timeout_'):
      assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
    else:
      assert row['failed_phase'] == 'gpu_synthetic_passed'
      assert ('FE plan changed' if fault.endswith('replaced') else 'MemoryError') in row['error']
  elif readback_fault:
    assert len(submitted) == (7 if synced else partial) and not transfers.pending
    if synced:
      assert calls[-2:] == ['synced', 'close'] and 'compared' not in calls
    if partial:
      assert calls[-2:] == ['drain', 'close']
      if partial == 7 and fault.startswith('timeout_'):
        assert calls[-3:] == ['deadline', 'drain', 'close']
    if staged:
      assert staged_at == [stop_at]
    assert launches == resets == stop_at and calls[-1] == 'close'
    if fault.startswith('timeout_'):
      assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
    else:
      assert row['failed_phase'] == ('fe_replay' if replay_fault else 'synthetic_inference') and 'MemoryError' in row['error']
      step = 'replay' if replay_fault else 'warm' if readback_fault in ('raw', 'graph') else 'benchmark'
      assert row['inference_checkpoints'][step] == floor - 1024
  elif reset_fault:
    if partial:
      assert submitted == [b.device_ptr for b in engine.inputs.values()][:partial]
    assert launches == stop_at - 1 and resets == (stop_at - 1 if staged or partial else stop_at)
    assert calls[-1] == 'close' and ('fe_benchmark_repeats' in row) == replay_fault
    if staged:
      assert staged_at == [stop_at - 1] and 'drain' not in calls
    elif replay_fault:
      assert calls[-2] == 'drain' and row['fe_benchmark_repeats'] == 6
    warm_reset = reset_fault in ('raw', 'graph')
    if warm_reset:
      assert calls == ['warm', 'drain', 'close']
    if fault.startswith('timeout_'):
      assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
    else:
      assert row['failed_phase'] == ('fe_replay' if replay_fault else 'synthetic_inference') and 'MemoryError' in row['error']
      step = 'replay' if replay_fault else 'warm' if warm_reset else 'benchmark'
      assert row['inference_checkpoints'][step] == floor - 1024
  elif fault.startswith('transient_'):
    assert calls == ['warm'] + ['run'] * {'transient_graph': 0, 'transient_after_first': 1, 'transient_before_final': 5}[fault] + ['close']
    assert row['failed_phase'] == 'synthetic_inference' and 'MemoryError' in row['error']
    assert row['inference_checkpoints']['warm' if fault == 'transient_graph' else 'benchmark'] == floor - 1024
    assert row['memory_after']['MemAvailable_bytes'] == floor
  elif fault.startswith('timeout_'):
    if fault in ('timeout_load', 'timeout_feed'):
      assert len(images) == int(fault == 'timeout_feed') and calls == ['close']
      assert all(not b.host.any() for b in items.values())
    else:
      assert calls == ['warm'] + ['run'] * trigger + ['close']
    assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
  elif fault.startswith('drift_'):
    assert row['failed_phase'] == 'synthetic_inference' and 'MemoryError' in row['error']
    assert row['inference_checkpoints'][fault[6:]] is None
    assert calls == ([] if fault == 'drift_warm_entry' else ['warm'] + ['run'] * 6) + ['close']
  elif fault.startswith('dip_'):
    assert row['failed_phase'] == 'synthetic_inference' and 'MemoryError' in row['error']
    assert row['inference_checkpoints'][fault[4:]] == floor - 1024
    assert calls == ([] if fault == 'dip_warm_entry' else ['warm']) + ['run'] * (6 if fault == 'dip_benchmark' else 0) + ['close']
    assert row['memory_after']['MemAvailable_bytes'] == floor
  elif fault.startswith('postload_'):
    assert row['failed_phase'] == 'loading' and calls == ['close']
    if fault == 'postload_changed':
      assert row['load_memory']['incomplete'] and not images
    else:
      assert row['postload_available_bytes'] == (floor - 1024 if fault == 'postload_low' else None)
    assert 'MemoryError' in row['error']
  elif fault in ('input_reset_failure', 'failed_reset'):
    assert row['failed_phase'] == 'synthetic_inference' and calls == ['warm', 'drain', 'close']
    assert ('device reset failed' if fault == 'input_reset_failure' else 'sentinel transfer failure') in row['error']
  elif fault == 'readback_sync_failure':
    assert row['failed_phase'] == 'synthetic_inference' and calls == ['warm', 'close']
    assert 'readback synchronization failed' in row['error']
  elif fault.startswith('startup_'):
    assert row['failed_phase'] == 'synthetic_inference' and calls == ['warm', 'close']
    assert engine.run is run and 'ValueError' in row['error'] and 'fe_warm_verified' not in row
  elif fault.startswith('repeat_'):
    assert row['failed_phase'] == 'synthetic_inference' and 'FE benchmark' in row['error']
    assert calls.count('run') == failed_repeat
    assert calls[-1] == 'close' and 'fe_benchmark_repeats' not in row
  elif fault.startswith('stale_'):
    assert row['failed_phase'] == 'synthetic_inference' and 'finite' in row['error']
    assert calls.count('run') == {'stale_warmup': 1, 'stale_sample': 5, 'stale_final': 6}[fault]
    assert calls[-1] == 'close'
  elif fault == 'capture_release':
    assert row['failed_phase'] == 'synthetic_inference' and calls == ['warm', 'close']
    assert 'graph_destroy' in row['error'] and 'graph_destroy' in row['cleanup_error']
    assert launches == resets == 1 and 'fe_warm_verified' not in row
  elif fault in ('valid', 'warm_release', 'feed_precision'):
    if fault == 'feed_precision':
      assert feature_sizes == [24576]
    assert row['fe_bindings_verified'] is True
    assert row['failed_phase'] == 'synthetic_inference'
    assert calls == (['warm', 'run', 'close'] if fault != 'warm_release' else ['warm', 'close'])
    assert ('cleanup_error' in row) == (fault == 'warm_release')
  else:
    assert 'fe_bindings_verified' not in row and row['failed_phase'] == 'loading'
    assert calls == ['close'] and all(not b.host.any() for b in items.values())


@pytest.mark.parametrize('invalid_total', [False, True])
def test_fe_checkpoint_retains_transient_minimum_and_requires_valid_total(monkeypatch, invalid_total):
  # Use the same valid device size and exact floor as the allocator.
  readings = iter(((8, 3), (17 if invalid_total else 8, 2), (8, 4)))
  def sample():
    total, free = next(readings)
    return dict(MemTotal_bytes=total << 30, MemAvailable_bytes=free << 30)
  monkeypatch.setattr(experiments, '_host_memory', sample)
  row = {'memory_before': {'MemTotal_bytes': 8 << 30}}
  experiments._inference_boundary(row, 'benchmark')
  if invalid_total:
    with pytest.raises(MemoryError, match='2 GiB'):
      experiments._inference_boundary(row, 'benchmark')
    assert row['inference_checkpoints']['benchmark'] is None
  else:
    experiments._inference_boundary(row, 'benchmark')
    experiments._inference_boundary(row, 'benchmark')
    assert row['inference_checkpoints']['benchmark'] == 2 << 30


def test_fe_benchmark_checks_before_buffer_reuse_outside_timing(monkeypatch):
  from openpilot.tools.jetson import onnx_contract
  clock, host, checked = [0.], np.empty((1, 2576), np.float16), []
  monkeypatch.setattr(onnx_contract, 'time', NS(perf_counter=lambda: clock[0]))

  def run():
    clock[0] += .004
    return {'outputs': host}

  def verify(values):
    assert values['outputs'] is host
    checked.append(int(host[0, -1]))
    clock[0] += .100

  timing = onnx_contract.benchmark_engine(NS(run=run), host.fill, {'outputs': host.shape},
                                          {'outputs': host.dtype}, samples=20, verify=verify)
  assert checked == list(range(23))
  assert timing['synchronized_inference_ms']['max'] == pytest.approx(4)


@pytest.mark.parametrize('failure', ['none', 'graph', 'exec', 'both'])
def test_checked_cuda_release_errors_reach_observer(runtime, failure):  # noqa: F811
  cuda = runtime.vendor.cudart

  def destroy(kind, handle):
    assert runtime.live.pop(kind) == handle
    runtime.events.append('checked_' + kind)
    return (4 if failure in (kind, 'both') else 0,)

  def check(status):
    if status != (0,):
      raise RuntimeError('simulated CUDA graph failure')

  cuda._rt = NS(cudaGraphDestroy=lambda handle: destroy('graph', handle), cudaGraphExecDestroy=lambda handle: destroy('exec', handle))
  cuda.check = check
  engine = trt_observation.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  assert engine.capture_graph()
  engine.close()
  assert not runtime.live and runtime.events.index('checked_graph') < runtime.events.index('checked_exec') < runtime.events.index('free')
  if failure == 'none':
    trt_observation.verify_cleanup(engine)
  else:
    assert len(engine.cleanup_errors) == (2 if failure == 'both' else 1)
    with pytest.raises(RuntimeError, match='CUDA resource cleanup failed'):
      trt_observation.verify_cleanup(engine)


def test_checked_graph_cleanup_requires_runtime_api(runtime):  # noqa: F811
  with pytest.raises(RuntimeError, match='Checked CUDA graph cleanup unavailable'):
    trt_observation.engine_class(runtime.vendor, checked_graph_release=True)
  assert not runtime.events


@pytest.mark.parametrize('changed', ['server/backends/trt/cudart.py', 'onnx_meta.py', 'client.py', 'server/session.py', 'protocol.py', 'transport/base.py'])
def test_fe_checks_cuda_wrapper_before_any_gpu_access(tmp_path, monkeypatch, changed):
  from openpilot.tools.jetson import fe_study, nexo_n16_upstream_audit as audit
  files = {'queues.py': '87095fc02fe557628f18493ac02100295a05e9c2', 'spec.py': '97e6f48449b34fb8527df20ca5cb4b72f4520221',
           'client.py': '86a2a3d880907498fa3424eab8e078504e8329ac', 'server/session.py': '1f2c1ba148df708c1134ef9bef4d224be4393702',
           'protocol.py': 'ee597c0efe6b9deadc4f3b90bc829ac38db12889', 'transport/base.py': '170c5715721cc40bd239ea8eb0b556091e23c03a',
           'onnx_meta.py': 'ffc306e43d26309242a2d2084de47eb2e36f67be',
           'server/backends/trt/cudart.py': 'e415fd4167a4caa5e3b94d1154cc4b9509f91840'}
  for key, value in files.items():
    path = tmp_path/key
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(value.encode())
  monkeypatch.setattr(audit, 'blob_id', bytes.decode)
  fe_study.verify_vendor_files(tmp_path)
  (tmp_path/changed).write_bytes(b'unverified')
  with pytest.raises(fe_study.Blocked, match='JETLINK_CONTRACT'):
    fe_study.verify_vendor_files(tmp_path)


@pytest.mark.parametrize('path', ['graph', 'fallback', 'missing_graph_copy', 'missing_graph_input', 'lost_output_byte',
                                  'graph_low', 'exec_low', 'graph_late', 'exec_late', 'graph_moved', 'exec_moved'])
def test_pinned_warm_validates_each_transfer_and_restores_vendor_run(runtime, path, monkeypatch):  # noqa: F811
  import ctypes
  runtime.state['shape'] = (1, 2576)
  engine = runtime.checked(runtime.plan)
  cuda = runtime.vendor.cudart
  output = engine.outputs['outputs']
  engine.host_input('img').fill(0)
  feeds = {'img': engine.host_input('img').copy()}
  cuda._rt = NS(cudaMemsetAsync=lambda ptr, value, count, stream: ctypes.memset(ptr, value, count))
  cuda.check = lambda status: None
  engine.context.get_tensor_address = lambda name: engine.bindings[name].device_ptr
  if path == 'fallback':
    runtime.state['failure'] = ('begin', 1)

  def execute(stream):
    if not runtime.state['capturing']:
      ctypes.memset(output.device_ptr, 0, output.nbytes)
    return True

  def launch(graph, stream):
    runtime.events.append('launch')
    assert graph == engine.graph_exec and stream == engine.stream
    image = engine.inputs['img']
    if path != 'missing_graph_input':
      cuda.memcpy_h2d_async(image.device_ptr, image.host_ptr, image.nbytes, stream)
    execute(stream)
    if path == 'lost_output_byte':
      ctypes.memset(output.device_ptr + output.nbytes - 2, 1, 1)
      cuda.memcpy_d2h_async(output.host_ptr, output.device_ptr, output.nbytes - 2, stream)
      cuda.memcpy_d2h_async(output.host_ptr + output.nbytes - 1, output.device_ptr + output.nbytes - 1, 1, stream)
    elif path != 'missing_graph_copy':
      cuda.memcpy_d2h_async(output.host_ptr, output.device_ptr, output.nbytes, stream)

  engine.context.execute_async_v3 = execute
  cuda.graph_launch = launch
  try:
    if path.startswith(('graph_', 'exec_')):
      step, fault = path.split('_')
      verify = fe_gelu.binding_guard(engine)
      duration = fe_gelu.PACED_FRAMES * fe_gelu.PERIOD_NS
      row = {'fe_deadline_ns': duration, 'memory_before': {'MemTotal_bytes': 8 << 30}}
      trigger = 'end' if step == 'graph' else 'instantiate'

      def exposed():
        return 'graph' in runtime.live and ('exec' in runtime.live) == (step == 'exec')

      def address(name):
        return engine.bindings[name].device_ptr + (256 if exposed() and fault == 'moved' else 0)

      engine.context.get_tensor_address = address

      def guard():
        verify()
        experiments._inference_boundary(row, 'warm')
        if fault == 'late' and trigger in runtime.events:
          runtime.events.append('late')
        experiments._reserve_paced_slots(row, int('late' in runtime.events), 0)

      floor = 2 << 30
      monkeypatch.setattr(experiments, 'fe_host_memory',
                          lambda: dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=floor - int(exposed() and fault == 'low')))
      with pytest.raises({'low': MemoryError, 'late': TimeoutError, 'moved': ValueError}[fault]):
        fe_gelu.checked_warm(engine, feeds, verify=guard)
      assert 'launch' not in runtime.events
      assert runtime.events.count('instantiate') == int(step == 'exec')
      assert runtime.events.count('graph_destroy') == 1
      if fault == 'low':
        assert row['inference_checkpoints']['warm'] == floor - 1
      if fault == 'late':
        assert row['paced_remaining_ns'] == duration - 1
        assert runtime.events.index('late') < runtime.events.index('graph_destroy')
    elif path in ('missing_graph_copy', 'missing_graph_input', 'lost_output_byte'):
      with pytest.raises(ValueError, match='pinned input' if path == 'missing_graph_input' else 'pinned output'):
        fe_gelu.checked_warm(engine, feeds, verify=fe_gelu.binding_guard(engine))
    else:
      mode = fe_gelu.checked_warm(engine, feeds, verify=fe_gelu.binding_guard(engine))
      assert ('captured' in mode) == (path == 'graph')
      assert runtime.events.count('launch') == int(path == 'graph')
    assert 'run' not in vars(engine) and engine.run.__func__ is runtime.vendor.TrtEngine.run
    assert '_fe_capture_guard' not in vars(engine)
    assert runtime.events.count('sync') == (2 if path == 'fallback' or path.startswith(('graph_', 'exec_')) else 4)
  finally:
    engine.close()
  assert not runtime.live
