"""Explicit Offroad-only TensorRT comparisons. No production cache publication.

Invoked only by prepare_engine --experiment. Original files and external model
contract survive. Experimental success never enables AI or approves arithmetic.
"""
import copy
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time

TRIALS = ('native_fp16', 'native_strongly_typed', 'gelu_tanh_primitives', 'gelu_fp16_tanh_primitives',
          'fp32_compute', 'native_no_fp16_flag', 'gelu_fp32_island',
          'region_conv_gelu', 'region_conv', 'region_gelu', 'native_tactic_level5', 'native_half_workspace')


def fp32_compute(model):
  """Independent FP32 arithmetic copy, retaining exact external tensor contracts.

  Disable TF32/FP16 in the builder too. This changes rounding and must never
  enter the production model/cache. Do not equate it to turning FP16 off.
  """
  import onnx
  from onnx import TensorProto as T, helper, numpy_helper
  import numpy as np
  result = copy.deepcopy(model)
  if result.graph.sparse_initializer or result.functions:
    raise ValueError('FP32 comparison requires the checked flat NEXO graph')
  original_io = interfaces(result)
  names = {v for node in result.graph.node for v in (*node.input, *node.output)}
  def unique(name):
    value = name + '__nexo_fp32_compute'
    if value in names:
      raise ValueError('FP32 diagnostic tensor name collision')
    names.add(value)
    return value
  before, after, replacements = [], [], {}
  for value in result.graph.input:
    if value.type.tensor_type.elem_type == T.FLOAT16:
      internal = unique(value.name)
      replacements[value.name] = internal
      before.append(helper.make_node('Cast', [value.name], [internal], to=T.FLOAT))
  for value in result.graph.output:
    if value.type.tensor_type.elem_type == T.FLOAT16:
      internal = unique(value.name)
      replacements[value.name] = internal
      after.append(helper.make_node('Cast', [internal], [value.name], to=T.FLOAT16))
  def convert_tensor(tensor):
    if tensor.data_type == T.FLOAT16:
      tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
  for tensor in result.graph.initializer:
    convert_tensor(tensor)
  for node in result.graph.node:
    for attr in node.attribute:
      if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
        raise ValueError('Nested graph not supported by the FP32 experiment')
      if attr.type == onnx.AttributeProto.TENSOR:
        convert_tensor(attr.t)
      elif attr.type == onnx.AttributeProto.TENSORS:
        for tensor in attr.tensors:
          convert_tensor(tensor)
      if node.op_type == 'Cast' and attr.name == 'to' and attr.i == T.FLOAT16:
        attr.i = T.FLOAT
    for field in (node.input, node.output):
      for i, name in enumerate(field):
        field[i] = replacements.get(name, name)
  for value in result.graph.value_info:
    value.name = replacements.get(value.name, value.name)
    if value.type.tensor_type.elem_type == T.FLOAT16:
      value.type.tensor_type.elem_type = T.FLOAT
  nodes = list(result.graph.node)
  del result.graph.node[:]
  result.graph.node.extend([*before, *nodes, *after])
  onnx.checker.check_model(result, full_check=True)
  onnx.shape_inference.infer_shapes(result, check_type=True, strict_mode=True)
  if interfaces(result) != original_io:
    raise ValueError('FP32 diagnostic changed external I/O')
  return result


@contextmanager
def _parser_hook(fe, patch_file):
  """Bind only the pinned builder's local patch_file import in this disposable process."""
  import importlib.util
  import sys
  from openpilot.tools.jetson import onnx_inputs

  name = 'jetlink.onnx_patch'
  if not fe or name in sys.modules:
    from jetlink import onnx_patch
    onnx_inputs.verify_patch_source(onnx_patch.__file__)
    original = onnx_patch.patch_file
    onnx_patch.patch_file = patch_file
    try:
      yield
    finally:
      onnx_patch.patch_file = original
    return

  # The FE model was already adapted and checked in the CPU child. Verify the
  # vendor source, but avoid importing its ONNX converter again alongside TRT.
  import jetlink
  spec = importlib.util.find_spec(name)
  if spec is None or not spec.origin or 'onnx_patch' in vars(jetlink):
    raise ValueError('Expected a clean, pinned Jetlink import')
  onnx_inputs.verify_patch_source(spec.origin)
  adapter = importlib.util.module_from_spec(spec)
  adapter.patch_file = patch_file
  if sys.modules.setdefault(name, adapter) is not adapter:
    raise RuntimeError('Unexpected concurrent Jetlink import')
  try:
    yield
  finally:
    if sys.modules.get(name) is not adapter:
      raise RuntimeError('FE parser adapter replaced during build')
    del sys.modules[name]


@contextmanager
def checked_parser_input(trial, *, before_digest=None):
  """Stage a verified, already-adapted export for one isolated build.

  The normal adapter accepts raw UINT8 NEXO only. These exports already
  passed it, or are exact extracted regions; never adapt them twice.
  """
  import os
  import stat
  from openpilot.tools.jetson import fe_gelu
  from openpilot.tools.jetson.prepare_engine import DIGEST_BLOCK_BYTES, digest
  linked = None
  staged = None

  def check_link(*, release=True):
    nonlocal linked
    if linked is None:
      raise ValueError('Expected one private FE parser link')
    # As in Carrot's Parallax builder, hint only after parser success. Hold
    # the verified private export by descriptor, never reopen the live model.
    with open(linked, 'rb', buffering=0, opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
      fd = stream.fileno()
      info = os.fstat(fd)
      if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 2 or staged is None
          or not os.path.samestat(info, staged) or not os.path.samestat(info, os.lstat(trial['onnx']))):
        raise ValueError('Expected one private FE parser link')
      # Both names can still alias each other after an in-place edit.
      # Use the same bounded descriptor check before and after parsing.
      if info.st_ctime_ns != staged.st_ctime_ns or info.st_size != staged.st_size:
        raise ValueError('FE parser input metadata changed during parse')
      if before_digest is not None:
        before_digest()
      check = hashlib.sha256()
      block = bytearray(DIGEST_BLOCK_BYTES)
      view = memoryview(block)
      while count := stream.readinto(block):
        check.update(view[:count])
      if (check.hexdigest() != fe_gelu.CANDIDATE or os.fstat(fd).st_ctime_ns != staged.st_ctime_ns
          or not os.path.samestat(info, linked.lstat())):
        raise ValueError('FE parser input changed at handoff')
      if not release:
        return
      linked.unlink()
      linked = None
      if os.fstat(fd).st_nlink != 1:
        raise ValueError('Unexpected FE parser link count')
      try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True  # Advice accepted, not evidence of released RAM.
      except (AttributeError, OSError):
        return False

  def copy_checked(source, destination):
    nonlocal linked, staged
    path = Path(source)
    if path.resolve() != Path(trial['onnx']).resolve():
      raise ValueError('Refusing an unverified experimental parser input')
    if trial['name'] == fe_gelu.TRIAL:
      # Hash the private link instead of the source pathname. An edit or
      # replacement inside link creation must stop before parse_from_file.
      original = path.lstat()
      if (staged is not None or not stat.S_ISREG(original.st_mode) or original.st_nlink != 1
          or trial['sha256'] != fe_gelu.CANDIDATE):
        raise ValueError('Expected an exclusive staged FE candidate')
      os.link(path, destination, follow_symlinks=False)
      linked = Path(destination)
      staged = linked.lstat()
      if not os.path.samestat(original, staged):
        raise ValueError('FE parser input replaced during link creation')
      try:
        check_link(release=False)
      except Exception:
        # Only remove our own rejected link. Jetlink owns the scratch directory.
        if os.path.samestat(original, linked.lstat()):
          linked.unlink()
        raise
    else:
      if before_digest is not None:
        before_digest()
      if digest(source) != trial['sha256']:
        raise ValueError('Refusing an unverified experimental parser input')
      shutil.copyfile(source, destination)
  with _parser_hook(trial['name'] == fe_gelu.TRIAL, copy_checked):
    yield check_link


def interfaces(model):
  import onnx
  def side(values):
    return {v.name: {'shape': [d.dim_value for d in v.type.tensor_type.shape.dim],
                     'dtype': onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type)} for v in values}
  return {'inputs': side(model.graph.input), 'outputs': side(model.graph.output)}


def expand_gelu_island(island, *, native_fp16=False):
  """Isolated tanh-GELU decomposition using the checked FP32 or original FP16 dtype.

  The native-FP16 option retains the source GELU tensor dtype but changes
  operator boundaries and their rounding. It is experimental, not equivalent.
  """
  import math
  import onnx
  from onnx import TensorProto, helper
  from openpilot.tools.jetson.trt_conv_gelu_experiment import GELU
  model = copy.deepcopy(island)
  idx, node = next((i, n) for i, n in enumerate(model.graph.node) if n.name == GELU)
  if node.op_type != 'Gelu' or {a.name: helper.get_attribute_value(a) for a in node.attribute} != {'approximate': b'tanh'}:
    raise ValueError('Expected the checked tanh Gelu')
  x, = node.input
  y, = node.output
  dtype = TensorProto.FLOAT16 if native_fp16 else TensorProto.FLOAT
  inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
  typed = {v.name: v.type.tensor_type.elem_type for v in
           (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)}
  if typed.get(x) != dtype or typed.get(y) != dtype:
    raise ValueError('Unexpected GELU input/output dtype for diagnostic decomposition')
  prefix = 'nexo_diag_tanh_gelu_fp16/' if native_fp16 else 'nexo_diag_tanh_gelu/'
  if any(s.startswith(prefix) for n in model.graph.node for s in (*n.input, *n.output)):
    raise ValueError('Diagnostic GELU name collision')
  for name, value in [('half', .5), ('one', 1.), ('coef', .044715), ('scale', math.sqrt(2 / math.pi))]:
    model.graph.initializer.append(helper.make_tensor(prefix + name, dtype, [], [value]))
  ops = [('Mul', [x, x], 'square'), ('Mul', [prefix + 'square', x], 'cube'),
         ('Mul', [prefix + 'coef', prefix + 'cube'], 'cubic'), ('Add', [x, prefix + 'cubic'], 'sum'),
         ('Mul', [prefix + 'scale', prefix + 'sum'], 'arg'), ('Tanh', [prefix + 'arg'], 'tanh'),
         ('Add', [prefix + 'one', prefix + 'tanh'], 'factor'), ('Mul', [x, prefix + 'half'], 'half_x'),
         ('Mul', [prefix + 'half_x', prefix + 'factor'], 'out')]
  del model.graph.node[idx]
  for offset, (op, inputs, name) in enumerate(ops):
    model.graph.node.insert(idx + offset, helper.make_node(op, inputs, [y if name == 'out' else prefix + name], name=prefix + name))
  return model


def export_trials(source, destination):
  """Extract exact regions; arithmetic changes are isolated, explicitly named copies."""
  import onnx
  from onnx.utils import Extractor
  from openpilot.tools.jetson import onnx_inputs, trt_diagnostics as diag
  from openpilot.tools.jetson.trt_conv_gelu_experiment import make_candidate

  source, destination = Path(source), Path(destination)
  facts = diag.analyze_model(source)  # Exact original SHA, full checker and inferred shapes.
  destination.mkdir(exist_ok=False)
  native = onnx.load(source)
  inferred = onnx.shape_inference.infer_shapes(native, check_type=True, strict_mode=True)
  baseline = onnx_inputs.adapt(native)
  island_path = destination / 'island-source.onnx'
  make_candidate(source, island_path)
  island_source = onnx.load(island_path)
  if interfaces(island_source) != interfaces(native):
    raise ValueError('Experimental island changed the external NEXO interface')
  island = onnx_inputs.adapt(island_source)
  region = Extractor(inferred)
  a, b, c = facts['input']['name'], facts['boundary']['name'], facts['output']['name']
  models = [baseline, baseline, expand_gelu_island(island), expand_gelu_island(baseline, native_fp16=True),
            fp32_compute(baseline), baseline, island,
            region.extract_model([a], [c]), region.extract_model([a], [b]), region.extract_model([b], [c])]
  result = []
  for name, model in zip(TRIALS[:-2], models, strict=True):
    if name == 'native_strongly_typed':
      # Use the very same parser bytes and synthetic inputs as the native build.
      result.append({**result[0], 'name': name, 'fp16_flag': False})
      continue
    if name.startswith('region_'):
      # A subgraph is never a driving model, even if accidentally copied.
      del model.metadata_props[:]
    onnx.checker.check_model(model, full_check=True)
    path = destination / (name + '.onnx')
    onnx.save(model, path)
    result.append({'name': name, 'onnx': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                   'fp16_flag': name not in ('native_no_fp16_flag', 'fp32_compute'),
                   'strict_fp32': name == 'fp32_compute', 'interface': interfaces(model),
                   'full_model': not name.startswith('region_'),
                   'arithmetic_rewrite': name in ('gelu_fp32_island', 'gelu_tanh_primitives', 'gelu_fp16_tanh_primitives', 'fp32_compute')})
  result.extend([{**result[0], 'name': 'native_tactic_level5', 'optimization_level': 5},
                 {**result[0], 'name': 'native_half_workspace', 'halve_workspace': True}])
  return result


@contextmanager
def trial_network_typing(builder, trt, name):
  if name != 'native_strongly_typed':
    yield
    return
  if getattr(trt.NetworkDefinitionCreationFlag, 'STRONGLY_TYPED', None) is None:
    raise ValueError('This TensorRT runtime does not expose STRONGLY_TYPED')
  # Select the pinned Carrot builder's existing typed network, precision and
  # metadata branches for this single build in the isolated experiment worker.
  original = builder.strongly_typed_only
  builder.strongly_typed_only = lambda: True
  try:
    yield
  finally:
    builder.strongly_typed_only = original


def _host_memory():
  """Read the same units and unique fields at the boundaries and in the sampler."""
  result = {}
  try:
    for line in Path('/proc/meminfo').read_text().split('\n'):
      key, _, value = line.partition(':')
      if key in ('MemAvailable', 'MemTotal', 'SwapFree'):
        # Keep kernel spaces and tabs, never Unicode digits or arbitrary separators.
        words = [word for word in value.replace('\t', ' ').split(' ') if word]
        if (key + '_bytes' in result or len(words) != 2 or words[1] != 'kB'
            or len(words[0]) > 20 or not words[0].isascii() or not words[0].isdigit()):
          return {}
        result[key + '_bytes'] = int(words[0]) * 1024
  except (OSError, ValueError):
    return {}
  # A partial sample cannot prove headroom, even if MemAvailable alone
  # would pass. CPU-only replay can also run on hosts larger than Orin.
  total = result.get('MemTotal_bytes', 0)
  if total <= 0 or not 0 <= result.get('MemAvailable_bytes', -1) <= total:
    return {}
  return result


def fe_host_memory():
  """Keep FE admission and individual TensorRT allocations on the same validated RAM sample format."""
  sample = _host_memory()
  available, total = sample.get('MemAvailable_bytes'), sample.get('MemTotal_bytes')
  if type(available) is int and type(total) is int and 0 < available <= total <= 16 << 30:
    return sample
  return {}


def memory_snapshot():
  """CUDA free/total is a sample, never a claim of peak free GPU memory."""
  result = _host_memory()
  try:
    from jetlink.server.backends.trt import cudart
    free, total = cudart.check(cudart._rt.cudaMemGetInfo())
    result.update(cuda_free_bytes=int(free), cuda_total_bytes=int(total), cuda_memory_available=True)
  except Exception as error:
    result.update(cuda_memory_available=False, cuda_memory_error=f'{type(error).__name__}: {error}'[:240])
  return result


class _BuildSamples(dict):
  def __init__(self):
    super().__init__(samples=0, host_memavailable_min_bytes=None, scope='host/unified MemAvailable, not CUDA peak')
    self.read_lock = threading.Lock()
    self.total = None

  def available(self, sample):
    # Both readers hold read_lock. Keep a changed MemTotal visible even
    # if the next read recovers before the parent watchdog runs again.
    total = sample.get('MemTotal_bytes')
    if self.total is None:
      self.total = total
    elif type(total) is not int or type(self.total) is not int or total != self.total:
      self['incomplete'] = True
    return sample.get('MemAvailable_bytes')


@contextmanager
def build_memory(path=None, *, expected_total=None):
  """Bounded host/unified-memory low water mark; no extra CUDA thread/context."""
  stop = threading.Event()
  result = _BuildSamples()
  result.total = expected_total  # Anchor both FE windows to the pre-build snapshot.
  saved = None

  def sample():
    nonlocal saved
    record = None
    try:
      with result.read_lock:
        try:
          value = result.available(_host_memory())
          if value is None:
            result['incomplete'] = True
          else:
            result['samples'] += 1
            previous = result['host_memavailable_min_bytes']
            result['host_memavailable_min_bytes'] = value if previous is None else min(previous, value)
            result['host_memavailable_max_bytes'] = max(value, result.get('host_memavailable_max_bytes', 0))
        except Exception:
          result['incomplete'] = True  # Publish before a waiting parser can acquire the lock.
          raise
        finally:
          # A synchronous check can lower the minimum between samples.
          # Preserve that low even if the next read fails or recovers.
          stamp = result['host_memavailable_min_bytes'], result.get('incomplete', False)
          if path is not None and stamp != saved:
            record = dict(result)
    finally:
      # Never hold the sampler lock while writing diagnostics.
      if record is not None:
        try:
          temporary = path.with_suffix('.tmp')
          temporary.write_text(json.dumps(record))
          temporary.replace(path)
          saved = stamp
        except OSError:
          pass

  def observe():
    try:
      while not stop.wait(.25):
        sample()
    except Exception:
      result['incomplete'] = True  # A dead sampler must never leave two healthy boundary reads as proof.
  sample()
  thread = threading.Thread(target=observe, name='nexo-build-memory', daemon=True)
  thread.start()
  try:
    yield result
  finally:
    stop.set()
    thread.join(timeout=1)
    if thread.is_alive():
      result['incomplete'] = True
    else:
      sample()


def _sampled_minimum(stats, required):
  return _sampled_ram(stats, required)[1]


def _sampled_ram(stats, required, *, read=None):
  # Finish any periodic read before measuring the RAM available for a
  # pending allocation. The minimum alone only guards the runtime floor.
  periodic = isinstance(stats, _BuildSamples)
  if periodic and not stats.read_lock.acquire(timeout=1):
    stats['incomplete'] = True
    return None, None
  try:
    if not periodic:
      current = read().get('MemAvailable_bytes') if read is not None else None
      return current, current if stats is None else _validated_minimum(stats, required)
    current = stats.available(read()) if read is not None else None
    # A missing allocation check must survive a healthy final read.
    if read is not None and (type(current) is not int or not 0 <= current <= 16 << 30):
      stats['incomplete'] = True
    minimum = _validated_minimum(stats, required)
    # Preserve synchronous dips without increasing the sampler count
    # or repairing missing/invalid evidence with a healthy live value.
    if minimum is not None and type(current) is int and 0 <= current < minimum:
      stats['host_memavailable_min_bytes'] = minimum = current
    return current, minimum
  finally:
    if periodic:
      stats.read_lock.release()


def _validated_minimum(stats, required):
  if (not isinstance(stats, dict) or type(stats.get('samples')) is not int or stats['samples'] < required
      or stats.get('incomplete', False) is not False):
    return None
  value = stats.get('host_memavailable_min_bytes')
  high = stats.get('host_memavailable_max_bytes', value)
  return value if type(value) is int and type(high) is int and 0 <= value <= high <= 16 << 30 else None


# The pinned Jetlink builder's patch completion precedes Builder creation.
# Parse start follows network/parser construction and precedes parse_from_file.
_BUILD_MARKS = {('patch', 1.): 'builder_before_create_bytes', ('parse', 0.): 'parser_before_parse_bytes',
                ('parse', 1.): 'parser_before_release_bytes', ('fe_plan', 1.): 'plan_before_hash_bytes',
                ('fe_plan_digest', 1.): 'plan_before_write_bytes', ('build', 1.): 'plan_after_write_bytes'}


def fe_build_minimum(row):
  """Combine worker snapshots and the separate builder sampler, including both boundary reads."""
  stats = row.get('build_memory')
  if not isinstance(stats, dict):
    return None
  values = [_sampled_minimum(stats, 2), *(stats.get(key) for key in _BUILD_MARKS.values())]
  for name in ('memory_before', 'memory_after_build'):
    snapshot = row.get(name)
    if not isinstance(snapshot, dict):
      return None
    values.append(snapshot.get('MemAvailable_bytes'))
  if all(type(value) is int and 0 <= value <= 16 << 30 for value in values):
    return min(values)
  return None


_LOAD_STEPS = ('plan', 'deserialized', 'context')


def fe_load_minimum(row):
  """Account for mapped plan, native engine, context and the completed I/O allocations."""
  marks = row.get('load_checkpoints')
  if not isinstance(marks, dict) or set(marks) != set(_LOAD_STEPS):
    return None
  values = [_sampled_minimum(row.get('load_memory'), 2), *marks.values(), row.get('postload_available_bytes')]
  if all(type(value) is int and 0 <= value <= 16 << 30 for value in values):
    return min(values)
  return None


def _trial_available(row, sample):
  # Keep the same host RAM total across snapshots outside the periodic
  # samplers, including the read after CUDA teardown.
  total = row.get('memory_before', {}).get('MemTotal_bytes')
  available = sample.get('MemAvailable_bytes')
  if (type(total) is int and type(sample.get('MemTotal_bytes')) is int and sample['MemTotal_bytes'] == total
      and type(available) is int and 0 <= available <= total <= 16 << 30):
    return available
  return None


def _inference_boundary(row, step):
  # Synchronous checks outside timed calls. A short-lived allocation can
  # escape the parent watchdog and disappear when the engine closes.
  current = _trial_available(row, fe_host_memory())
  checkpoints = row.setdefault('inference_checkpoints', {})
  if type(current) is not int or not 2 << 30 <= current <= 16 << 30:
    checkpoints[step] = current
    raise MemoryError('FE inference reserve below 2 GiB or unknown at ' + step)
  # Keep the low-water mark across plain/graph warmup and benchmark repeats.
  checkpoints[step] = min(checkpoints.get(step, current), current)


def fe_heap_reserved(mark):
  return isinstance(mark, dict) and all(type(mark.get(k)) is int and 2 << 20 <= mark[k] <= 16 << 20
                                        for k in ('available_before_kib', 'available_after_kib'))


def fe_cpu_reserved(marks):
  return isinstance(marks, dict) and all(fe_heap_reserved(marks.get(stage)) for stage in ('export', 'reference', 'cpu', 'handoff'))


def _watchdog_remaining(deadline, now, earliest):
  from openpilot.tools.jetson.fe_study import WATCHDOG_S
  if (type(deadline) is int and type(now) is int and type(earliest) is int
      and 0 <= earliest <= now and deadline - now <= WATCHDOG_S * 10**9):
    return max(0, deadline - now)
  return None


def _check_short_deadline(deadline, now, earliest):
  if deadline is not None and not _watchdog_remaining(deadline, now, earliest):
    raise TimeoutError('FE runtime watchdog expired')


def _reserve_paced_slots(row, now, earliest):
  """Keep the full replay in the original watchdog; never restart its timer."""
  from openpilot.tools.jetson import fe_gelu
  remaining = _watchdog_remaining(row.get('fe_deadline_ns'), now, earliest)
  if remaining is not None:
    if remaining >= fe_gelu.PACED_FRAMES * fe_gelu.PERIOD_NS:
      return remaining
    row['paced_remaining_ns'] = remaining
  row['state'] = 'fe_paced_budget'
  raise TimeoutError('Insufficient FE watchdog time for all paced slots')


def _fe_paced_clock(row):
  """Check the parent's absolute deadline before setup and again at the first slot."""
  entered = time.monotonic_ns()
  row['paced_remaining_ns'] = _reserve_paced_slots(row, entered, entered)
  first = True

  def clock():
    nonlocal first
    now = time.monotonic_ns()
    if first:
      # paced_replay sets its origin only after creating the Jetlink session.
      row['paced_remaining_ns'] = _reserve_paced_slots(row, now, entered)
      first = False
    return now

  clock.source = time.monotonic_ns  # Only real Linux monotonic slots may use an absolute kernel wait.
  return clock


def compare_outputs(observed, expected):
  import numpy as np
  result = {}
  for name, value in observed.items():
    reference = expected[name]
    delta = value.astype(np.float64) - reference.astype(np.float64)
    result[name] = {'max_abs_error': float(np.max(np.abs(delta))),
                    'rmse': float(np.sqrt(np.mean(delta**2))),
                    'equal_elements': int(np.count_nonzero(value == reference)), 'elements': int(value.size)}
  return result


def run_trial(trial, directory, samples, *, builder, engine_type, trt, native_reference=None, workspace=None, fe_reference=None, fe_history=None):
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import benchmark_engine, validate_outputs
  from openpilot.tools.jetson.trt_diagnostics import BuildSummary, instrument_builder, MODEL_SHA
  from openpilot.tools.jetson.trt_observation import _clear_load_frames, _reserve_fe_load, fe_plan_identity, verify_cleanup

  from openpilot.tools.jetson import fe_gelu
  from openpilot.tools.jetson.prepare_engine import DIGEST_BLOCK_BYTES, digest

  directory.mkdir(exist_ok=False)
  plan = directory / 'experiment.plan'
  row = {**trial, 'state': 'building', 'production_cache_published': False,
         'numerical_equivalence_verified': False, 'vehicle_approved': False,
         'memory_before': memory_snapshot(), 'build_log': str(plan.with_suffix('.build.json'))}
  before_digest = None
  def analysis(path):
    if before_digest is not None:
      before_digest()
    if digest(path) != trial['sha256']:
      raise ValueError('Experimental ONNX changed before build')
    return {'source_model_sha256': MODEL_SHA, 'candidate_sha256': trial['sha256'],
            'arithmetic_rewrite': trial['arithmetic_rewrite'], 'full_model': trial['full_model'],
            'gpu_verified': False, 'vehicle_approved': False}
  summary = BuildSummary() if trial['name'] == fe_gelu.TRIAL else None
  instrument_builder(builder, trt, analysis=analysis, profile='nexo-experiment-' + trial['name'],
                     verbose_log=True, strict_fp32=trial.get('strict_fp32', False), summary=summary)
  engine, outputs, feeds = None, None, {}
  started = time.monotonic()
  # Diagnostic boundaries only. The supervisor owns the absolute deadline.
  if summary is not None:
    stamps = row['fe_stage_ns'] = {'build': time.monotonic_ns()}
    last_admission = stamps['build']

    def check_trial_room(*, replay_done=False):
      nonlocal last_admission
      # Keep the parent's absolute watchdog between polls, including short
      # trials that do not need to reserve the extra 9,001 replay slots.
      now = time.monotonic_ns()
      if trial.get('paced') and not replay_done:
        _reserve_paced_slots(row, now, last_admission)
      else:
        _check_short_deadline(row.get('fe_deadline_ns'), now, last_admission)
      last_admission = now

    def check_synthetic_room(step):
      # The supervisor may not see a brief low between two synchronized
      # calls. Check outside engine.run timing, before any new reset.
      _inference_boundary(row, step)
      check_trial_room()

  try:
    resources = nullcontext()
    trial_workspace = workspace // 2 if trial.get('halve_workspace') else workspace
    if trial['name'] == fe_gelu.TRIAL:
      from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder
      if (not fe_reference or trial.get('full_model') is not True or not trial.get('strict_fp32')
          or trial['fp16_flag'] or trial['sha256'] != fe_gelu.CANDIDATE or type(workspace) is not int or workspace < 256 << 20):
        raise ValueError('Missing FE reference or incompatible memory profile')

      if 'runtime_total_bytes' in trial and trial['runtime_total_bytes'] != row['memory_before'].get('MemTotal_bytes'):
        raise MemoryError('FE RAM total changed before build')
      if trial.get('paced') == 'continuous':
        row['paced_mode'] = 'continuous'
        if fe_history is None or fe_history.receipt is None or fe_history.deadline_ns != trial.get('fe_deadline_ns'):
          raise ValueError('Missing FE continuous reference')
        fe_history.check_budget()
      elif fe_history is not None or type(trial.get('paced', False)) is not bool:
        raise ValueError('Unexpected FE replay mode')
      expected_marks = iter(_BUILD_MARKS.values())
      row.pop('serialized_plan_sha256', None)
      saved_plan = None

      def check_saved_plan():
        if fe_plan_identity(plan.lstat()) != saved_plan:
          raise ValueError('FE plan changed after builder handoff')

      def before_digest():
        # Analysis, Jetlink's patch callback and the post-parse link check
        # each allocate a read block while native objects may still be live.
        _reserve_fe_load(DIGEST_BLOCK_BYTES, low_water)
        check_trial_room()

      def checked_digest(path, samples=None, *, replay_done=False):
        # The periodic sampler has stopped. Both the saved engine and the
        # original ONNX need a read buffer, even after CUDA teardown.
        # Revalidate the same private plan across each file read.
        check_trial_room(replay_done=replay_done)
        _reserve_fe_load(DIGEST_BLOCK_BYTES, samples, trial=row)
        check_saved_plan()
        check_trial_room(replay_done=replay_done)
        value = digest(path)
        _reserve_fe_load(0, samples, trial=row)
        check_saved_plan()
        check_trial_room(replay_done=replay_done)
        return value

      def guard_build(stage, fraction, message):
        nonlocal saved_plan
        if stage in ('fe_before_plugins', 'fe_before_network', 'fe_before_parser', 'fe_before_settings', 'fe_before_serialize'):
          # Native setup between Jetlink reports can consume unified RAM
          # or exhaust the replay margin. Join the sampler before proceeding.
          _reserve_fe_load(0, low_water)
          check_trial_room()
          return
        # Jetlink's native progress monitor can emit build=1 before a plan
        # exists. Only its final callback follows both digest and file write,
        # while the native network, parser and serialized plan are still live.
        if stage == 'build' and 'serialized_plan_sha256' not in row:
          return
        # The 250 ms sampler can miss these short peaks, particularly when
        # native calls hold the GIL. Keep them separate from periodic samples.
        key = _BUILD_MARKS.get((stage, fraction))
        if key is None:
          return
        if type(fraction) not in (float, int) or key in low_water or key != next(expected_marks, None):
          raise MemoryError('Unexpected FE build checkpoint')
        current, minimum = _sampled_ram(low_water, 1, read=_host_memory)
        low_water[key] = current
        if type(current) is not int or not 2 << 30 <= current <= 16 << 30 or minimum is None or minimum < 2 << 30:
          raise MemoryError('FE build reserve below 2 GiB or unknown at ' + key)
        check_trial_room()
        if stage == 'fe_plan_digest':
          row['serialized_plan_sha256'] = message
        if stage == 'build':
          # Jetlink's last callback follows the staged move. Bind both
          # digest passes and the mapped loader to that same private file.
          saved_plan = fe_plan_identity(plan.lstat())
        if key == _BUILD_MARKS['parse', 1.]:
          # As in Carrot's Parallax path, return unused parser pages before
          # configuration allocates more memory. Keep the original candidate.
          row['parser_cache_advised'] = release_link()
          row['parser_link_released'] = True
          row['parser_heap'] = fe_gelu.release_unused()
          if not fe_heap_reserved(row['parser_heap']):
            raise MemoryError('FE parser reserve below 2 GiB or unknown')
          # Recheck after the full link digest and heap trim. Jetlink creates
          # a native builder config before the next pre-serialization guard.
          _reserve_fe_load(0, low_water)
          check_trial_room()

      def parsed():
        if _BUILD_MARKS['parse', 1.] not in low_water or row.get('parser_link_released') is not True:
          raise MemoryError('Missing FE parse checkpoint')
        fe_gelu.require_reserve()
        # Parser memory may already have recovered. A recorded dip or a
        # failed read must still block the expensive native build itself.
        current, minimum = _sampled_ram(low_water, 1, read=_host_memory)
        if type(current) is not int or not 2 << 30 <= current <= 16 << 30 or minimum is None or minimum < 2 << 30:
          raise MemoryError('FE sampled parser reserve below 2 GiB or unknown')
        check_trial_room()

      resources = bounded_vendor_builder(builder, 256, allow_low_memory=True, no_compilation_cache=True, on_verified=parsed)
      trial_workspace = 256 << 20
    total = row['memory_before'].get('MemTotal_bytes') if summary is not None else None
    with (build_memory(directory / 'build-memory.json', expected_total=total) as low_water,
          checked_parser_input(trial, before_digest=before_digest) as release_link,
          trial_network_typing(builder, trt, trial['name']), resources):
      if trial['name'] == fe_gelu.TRIAL:
        initial = (_trial_available(row, row['memory_before']), _sampled_minimum(low_water, 1))
        if not all(type(v) is int and 2 << 30 <= v <= 16 << 30 for v in initial):
          raise MemoryError('FE initial build reserve below 2 GiB or unknown')
        check_trial_room()
      builder.build_engine(trial['onnx'], plan, fp16=trial['fp16_flag'], timing_cache=None, workspace=trial_workspace,
                           report=guard_build if trial['name'] == fe_gelu.TRIAL else None,
                           optimization_level=trial.get('optimization_level', 3),
                           meta_extra={'experiment_only': True, 'source_model_sha256': MODEL_SHA})
    if trial['name'] == fe_gelu.TRIAL and next(expected_marks, None) is not None:
      raise MemoryError('Missing FE build checkpoint')
    row.update(build_elapsed_s=round(time.monotonic() - started, 3), build_memory=low_water,
               memory_after_build=memory_snapshot())
    if trial['name'] == fe_gelu.TRIAL:
      # The sampler takes a final reading after the builder returns. Reject
      # a failed build here, before faulting the saved plan back into RAM.
      minimum = fe_build_minimum(row)
      if minimum is None or minimum < 2 << 30 or _trial_available(row, row['memory_after_build']) is None:
        raise MemoryError('FE build reserve below 2 GiB or unknown')
      plan_sha256 = checked_digest(plan, low_water)
      if row.get('serialized_plan_sha256') != plan_sha256:
        raise ValueError('Stored bytes differ from serialized FE plan')
    else:
      plan_sha256 = digest(plan)
    row.update(plan_sha256=plan_sha256, state='loading')
    if trial['name'] == fe_gelu.TRIAL:
      stamps['load'] = time.monotonic_ns()
      # The builder and parser have returned. Trim only this worker's free
      # heap before deserialization, preserving the pre-trim low-water checks.
      row['preload_heap'] = fe_gelu.release_unused()
      if not fe_heap_reserved(row['preload_heap']):
        raise MemoryError('FE pre-load reserve below 2 GiB or unknown')
      fe_gelu.require_reserve()
      checkpoints = row['load_checkpoints'] = {}

      def guard_load(step):
        # Native calls can hold the GIL or finish between watchdog ticks.
        # Check before each subsequent allocation, even for a sub-250ms load.
        if len(checkpoints) >= len(_LOAD_STEPS) or step != _LOAD_STEPS[len(checkpoints)]:
          raise MemoryError('Unexpected FE load checkpoint')
        check_saved_plan()
        current, minimum = _sampled_ram(load_stats, 1, read=fe_host_memory)
        checkpoints[step] = current
        if type(current) is not int or not 2 << 30 <= current <= 16 << 30 or minimum is None or minimum < 2 << 30:
          raise MemoryError('FE load reserve below 2 GiB or unknown')
        check_trial_room()

      with build_memory(directory / 'load-memory.json', expected_total=total) as load_stats:
        row['load_memory'] = load_stats
        minimum = _sampled_minimum(load_stats, 1)
        if minimum is None or minimum < 2 << 30:
          raise MemoryError('FE load-entry reserve below 2 GiB or unknown')
        # Keep the same sampler visible between named checkpoints. A recovered
        # synchronous read must not restart allocation after a recorded breach.
        guard_load.fe_load_samples = load_stats

        def check_load_room():
          # Plugins and Runtime precede the mapped-plan callback. A fresh
          # digest cannot distinguish a byte-identical file replacement.
          check_saved_plan()
          check_trial_room()

        def report_cleanup(errors):
          row['cleanup_error'] = ('CUDA resource cleanup failed: ' + ', '.join(errors))[:600]

        guard_load.report_cleanup = report_cleanup
        guard_load.check_budget = check_load_room
        check_load_room()
        engine = engine_type(str(plan), expected_plan_sha256=row['plan_sha256'], on_fe_load=guard_load)
        # Join any in-flight periodic read and retain a transient total
        # change even if the sampler's last read is healthy again.
        row['postload_available_bytes'], _ = _sampled_ram(load_stats, 1, read=fe_host_memory)
      minimum = fe_load_minimum(row)
      if minimum is None or minimum < 2 << 30:
        raise MemoryError('FE load reserve below 2 GiB or unknown')
      if checked_digest(plan, load_stats) != row['plan_sha256']:
        raise ValueError('FE plan changed during load')
    else:
      engine = engine_type(str(plan))
    expected_io = trial['interface']
    for side, bindings in (('inputs', engine.inputs), ('outputs', engine.outputs)):
      if set(bindings) != set(expected_io[side]):
        raise ValueError('Experimental TensorRT tensor names differ from ONNX')
      for name, binding in bindings.items():
        item = expected_io[side][name]
        if trial['name'] == fe_gelu.TRIAL:
          if item['dtype'] != 'FLOAT16':
            raise ValueError('FE export requires FP16 input and output tensors')
          dtype = np.float16
        else:
          import onnx
          dtype = onnx.helper.tensor_dtype_to_np_dtype(getattr(onnx.TensorProto, item['dtype']))
        if list(binding.shape) != item['shape'] or np.dtype(binding.dtype) != np.dtype(dtype):
          raise ValueError('Experimental TensorRT shape/dtype differs from ONNX')
    if trial['name'] == fe_gelu.TRIAL:
      from openpilot.tools.jetson.model_accuracy import FP16_IMAGE_SCRATCH_BYTES, random_image
      from openpilot.tools.jetson.nexo_n16_candidate_strong_precision import inspect_bindings
      # The pinned Jetlink engine copies exactly prod(shape) * itemsize bytes.
      # Check the actual CUDA registrations and storage layout before warm().
      inspect_bindings(engine, trt, input_count=6)
      if any(engine.host_input(name) is not b.host for name, b in engine.inputs.items()):
        raise ValueError('FE input staging differs from the verified pinned buffers')
      verify_buffers = fe_gelu.binding_guard(engine)
      row['fe_bindings_verified'] = True
      # Warmup requires independent CPU sources in addition to Jetlink's
      # pinned targets. A postload reading at the floor cannot fund these.
      pending = sum(b.nbytes for b in engine.inputs.values())
    rng = np.random.default_rng(20261115)
    for name in sorted(engine.inputs):
      binding = engine.inputs[name]
      if trial['name'] == fe_gelu.TRIAL:
        image = name in ('img', 'big_img')
        images_ready = 'big_img' in feeds and 'img' in feeds
        _reserve_fe_load(pending + (0 if images_ready else FP16_IMAGE_SCRATCH_BYTES), trial=row)
        check_trial_room()
        # A float64 zero temporary for features_buffer otherwise remains
        # live through the second image draw. Preserve positive FP16 zeros.
        feeds[name] = random_image(rng, binding.shape, binding.dtype) if image else np.zeros(binding.shape, dtype=binding.dtype)
        pending -= binding.nbytes
        continue
      values = (rng.integers(0, 256, binding.shape) if name in ('img', 'big_img') else
                rng.uniform(-2, 2, binding.shape) if not trial['full_model'] else np.zeros(binding.shape))
      feeds[name] = np.asarray(values, dtype=binding.dtype)

    def guard_reset(step):
      # A prior asynchronous memset or a pinned mask upload can consume
      # the reserve. Use the paced runner's hook before each CUDA command.
      def check(name, offset=None):
        check_synthetic_room(step)
      return check

    def reset_benchmark():
      # Queuing the stream-ordered sentinel can block. Check again before
      # launching inference, still outside benchmark_engine's timed call.
      check_synthetic_room('benchmark')
      fe_gelu.reset_gpu_buffers(engine, expected=expected, checkpoint=benchmark_reset)
      check_synthetic_room('benchmark')

    def prepare(index):
      if trial['name'] == fe_gelu.TRIAL:
        from openpilot.tools.jetson.engine_candidates import load_verified_inputs
        if index is not None:
          verify_pinned()
        load_verified_inputs(engine, feeds)
        if index is not None:
          reset_benchmark()
      else:
        for name, value in feeds.items():
          np.copyto(engine.host_input(name), value)
    prepare(None)  # FE warm runs each reset their own host and device output.
    row['state'] = 'synthetic_inference'
    check_repeat = None
    repeats = 0
    if trial['name'] == fe_gelu.TRIAL:
      def guard_readback(step):
        # All short paths audit six inputs and one output. CPU validation,
        # buffer inversion or a previous enqueue may have exhausted the reserve.
        # verify_device_inputs drains earlier submissions on an interrupted audit.
        def check(key, submitted=None):
          # Each input enqueue is followed by the next ready check. Sample
          # the output enqueue and the return from stream_sync separately.
          # The wait can exhaust the budget before the pinned-input audit.
          if (key in ('engine_done_offset_ns', 'readback_start_offset_ns', 'readback_ready_offset_ns', 'readback_sync_offset_ns')
              or (key == 'readback_submit_offset_ns' and submitted == 7)):
            check_synthetic_room(step)
        return check

      def verify_warm():
        # Graph destruction happens inside warm(), before the first replay.
        verify_cleanup(engine)
        verify_buffers()
        check_synthetic_room('warm')

      verify_warm.reset_checkpoint = guard_reset('warm')
      verify_warm.readback_checkpoint = guard_readback('warm')
      check_synthetic_room('warm_entry')
      stamps['warm'] = time.monotonic_ns()
      row['warm_mode'] = fe_gelu.checked_warm(engine, feeds, verify=verify_warm)
      _inference_boundary(row, 'warm')
      verify_cleanup(engine)  # A failed captured-graph release must stop before the long replay.
      row['fe_warm_verified'] = True
      check_trial_room()
      stamps['benchmark'] = time.monotonic_ns()
      # All benchmark calls use exactly the same stimulus as the checked warm run.
      # Retain 5,152 bytes, never a view reused by the next asynchronous transfer.
      host, graph = engine.outputs['outputs'].host, engine.graph_exec
      # Use these bytes both for comparison and to initialize each repeated
      # output. A constant NaN can have the same low byte as a correct result.
      expected = host.tobytes()
      replay, verify_pinned = fe_gelu.pinned_replay(engine, verify_buffers=verify_buffers)

      benchmark_reset = guard_reset('benchmark')
      benchmark_readback = guard_readback('benchmark')

      def check_repeat(values):
        nonlocal repeats
        # Jetlink's synchronized run can consume the remaining reserve.
        # Stop before submitting the separate 6-input + 1-output D2H audit.
        check_synthetic_room('benchmark')
        try:
          fe_gelu.verify_device_inputs(engine, feeds, verify_pinned, checkpoint=benchmark_readback)
        except ValueError as exc:
          raise ValueError(f'FE benchmark inputs, outputs or bindings changed at repeat {repeats + 1}') from exc
        if values['outputs'] is not host or engine.graph_exec is not graph or host.tobytes() != expected:
          raise ValueError(f'FE benchmark output, binding or CUDA graph changed at repeat {repeats + 1}')
        repeats += 1
    else:
      row['warm_mode'] = engine.warm()
    timing = benchmark_engine(engine, prepare, {n: tuple(v['shape']) for n, v in expected_io['outputs'].items()},
                              {n: b.dtype for n, b in engine.outputs.items()}, samples=samples, verify=check_repeat)
    if trial['name'] == fe_gelu.TRIAL:
      verify_pinned()
      reset_benchmark()
      values = engine.run()
      validate_outputs(values, {'outputs': (1, 2576)}, {'outputs': np.float16})
      check_repeat(values)
      check_synthetic_room('benchmark')
      feeds.clear()  # The independent replay generates its own inputs.
      if repeats != timing['warmup_runs'] + samples + 1:
        raise ValueError('Incomplete FE benchmark readbacks')
      row['fe_benchmark_repeats'] = repeats
      outputs = {'outputs': host.copy()}
    else:
      outputs = {n: v.copy() for n, v in engine.run().items()}
    validate_outputs(outputs, {n: tuple(v['shape']) for n, v in expected_io['outputs'].items()},
                     {n: b.dtype for n, b in engine.outputs.items()})
    row['validated_outputs'] = {n: {'shape': list(v.shape), 'dtype': str(v.dtype), 'finite': True} for n, v in outputs.items()}
    # Synthetic GPU execution and its finite output contract were verified
    # above. CPU reference evaluation and numerical comparison are separate
    # diagnostics: their failure must not turn a real GPU pass into a build
    # failure, or accidentally claim arithmetic equivalence.
    row.update(state='gpu_synthetic_passed', **timing, cuda_graph_active=engine.graph_exec is not None,
               synthetic_fps=(1000 / timing['synchronized_inference_ms']['mean']
                              if timing['synchronized_inference_ms']['mean'] > 0 else None),
               reference_scope='native GPU same synthetic input' if trial['full_model'] else 'ONNX CPU extracted region')
    if trial['name'] == fe_gelu.TRIAL:
      if 'parser_heap' not in row:
        raise ValueError('Missing guarded FE build evidence')
      if fe_reference is None or checked_digest(trial['source']) != MODEL_SHA:
        raise ValueError('Original FE reference missing or changed before GPU replay')
      row.update(state='fe_replay', reference_scope='original FE ONNX CPU, independent synthetic histories')
      stamps['replay'] = time.monotonic_ns()
      def check_replay():
        check_synthetic_room('replay')

      # Loading the pinned camera inputs can consume the remaining reserve.
      # Reuse pinned_replay's pre-reset hook before the first CUDA operation.
      check_replay.before_reset = lambda: check_synthetic_room('replay')
      check_replay.reset_checkpoint = guard_reset('replay')
      check_replay.readback_checkpoint = guard_readback('replay')
      check_replay()
      gpu = row['gpu_replay'] = fe_gelu.gpu_check(trial, engine, baseline=fe_reference, replay=replay,
                                                 jetlink=True, check_room=check_replay)
      check_replay()
      gpu['replay_sha256'] = fe_gelu.paced_binding(gpu['reference'], gpu['reference_outputs_sha256'], row['plan_sha256'])
      row['fe_device_inputs_verified'] = True
      row['reference_status'] = 'original_cpu_replay_compared'
      if not fe_gelu.accepted(gpu, require_timing=True):
        raise ValueError('FE GPU replay differs from original CPU or missed the 50 ms call budget')
      # The plan was last checked before the short replay. Its validation
      # can consume reserve too. Recheck both before either long replay.
      check_saved_plan()
      if trial.get('paced'):
        row['state'] = 'fe_paced'
        stamps['paced'] = time.monotonic_ns()
        check_synthetic_room('paced')
        # A write through an already dirty mapping can preserve ctime.
        # Recheck the bytes outside the timed slots, while still reserving
        # every slot and the read buffer under the original watchdog.
        if checked_digest(plan) != row['plan_sha256']:
          raise ValueError('FE plan changed before paced replay')
      if trial.get('paced') == 'continuous':
        _fe_paced_clock(row)
        try:
          row['paced'] = fe_history.replay(fe_reference, replay, row)
        except TimeoutError:
          row['state'] = 'fe_paced_budget'
          raise
        _inference_boundary(row, 'paced')
        if not fe_gelu.continuous_module().continuous_passed(row['paced'], fe_history.receipt, row['plan_sha256']):
          raise ValueError('FE continuous Jetlink replay failed')
      elif trial.get('paced') is True:
        row['paced'] = fe_gelu.paced_replay(fe_reference, replay, plan_sha256=row['plan_sha256'], observe=fe_gelu.panel_sample,
                                           jetlink=True, clock=_fe_paced_clock(row))
        _inference_boundary(row, 'paced')
        if not fe_gelu.paced_passed(row['paced'], require_jetlink=True) or row['paced']['replay_sha256'] != gpu['replay_sha256']:
          raise ValueError('FE 9001-slot replay failed')
      row.update(state='fe_replay_passed')
    reference = native_reference
    if not trial['full_model']:
      try:
        from onnx.reference import ReferenceEvaluator
        graph = onnx.load(trial['onnx'])
        names = [value.name for value in graph.graph.output]
        if len(names) != len(set(names)) or set(names) != set(outputs):
          raise ValueError('ONNX and TensorRT reference output names differ')
        # ReferenceEvaluator returns outputs in the requested ONNX order,
        # which must not be inferred from a TensorRT binding dictionary.
        reference = dict(zip(names, ReferenceEvaluator(graph).run(names, feeds), strict=True))
      except Exception as error:
        row['reference_error'] = f'{type(error).__name__}: {error}'[:600]
        reference = None
    if trial['name'] != fe_gelu.TRIAL and reference is None:
      row['reference_status'] = 'unavailable'
      row['reference_unavailable'] = ('Native GPU baseline did not succeed; full-model numeric comparison unverified'
                                     if trial['full_model'] else 'ONNX CPU reference unavailable; numeric comparison unverified')
    elif trial['name'] != fe_gelu.TRIAL:
      try:
        if set(reference) != set(outputs):
          raise ValueError('Reference/GPU output tensor names differ')
        row['output_comparison'] = compare_outputs(outputs, reference)
        if trial['full_model']:
          # Exact original SHA's lead/plan slices; diagnostic comparison only.
          for label, start, end in (('lead', 917, 1061), ('plan', 1576, 2566)):
            row[label + '_comparison'] = compare_outputs({'outputs': outputs['outputs'][:, start:end]},
                                                         {'outputs': reference['outputs'][:, start:end]})
        row['reference_status'] = 'compared_unapproved'
      except Exception as error:
        row['reference_status'] = 'unavailable'
        row['reference_error'] = f'{type(error).__name__}: {error}'[:600]
  except BaseException as error:
    if summary is not None and engine is not None:
      # Retained replay exceptions can own the input pair and the binding
      # guard through completed child frames. Drop those references before
      # close releases the TensorRT parents, just as on a failed load.
      _clear_load_frames(error)
    if not isinstance(error, Exception):
      raise
    if isinstance(error, fe_gelu.ContinuousBudgetError):
      row['state'] = 'fe_paced_budget'
    row.update(failed_phase=row['state'], state='failed', error=f'{type(error).__name__}: {error}'[:1600])
  finally:
    # Defer updating the report until CUDA allocations have been released.
    cleanup_start = time.monotonic_ns() if summary is not None else None
    if engine is not None:
      try:
        # FE validation closures retain the execution context and registered
        # buffers. Drop all three before releasing their TensorRT owners.
        verify_buffers = verify_pinned = replay = None
        engine.close()
        verify_cleanup(engine)
        # Do not certify a replay against a replaced or non-private plan,
        # even if it changed while draining CUDA. Keep stat off the frame path.
        if summary is not None and 'gpu_replay' in row:
          check_saved_plan()
      except Exception as error:
        row.update(state='failed', cleanup_error=str(error)[:600])
    if summary is not None:
      # Warmup or benchmark failures bypass the normal pre-replay release.
      # Drop both source images after draining CUDA, before sampling the worker.
      feeds.clear()
    row['memory_after'] = memory_snapshot()
    row.setdefault('build_memory', locals().get('low_water', {}))
    diagnostic = plan.with_suffix('.build.json')
    if summary is not None:
      # A cancelled trial cannot certify outputs. Do not start another read
      # on its exit path. Failed timing trials can still report bit parity.
      if row['state'] in ('fe_replay_passed', 'failed'):
        last_admission = max(last_admission, cleanup_start)
        try:
          # BuildSummary hashes a complete file after CUDA teardown. Fund
          # its buffer separately from the later plan read, under the same
          # absolute deadline. The periodic load sampler has stopped.
          remaining = _trial_available(row, row['memory_after'])
          if type(remaining) is not int or not 2 << 30 <= remaining <= 16 << 30:
            raise MemoryError('FE cleanup 2 GiB reserve lost or unknown')
          check_trial_room(replay_done=True)
          _reserve_fe_load(BuildSummary.READ_BYTES, trial=row)
          check_trial_room(replay_done=True)
          detail = summary.verified(diagnostic)
          if detail is not None:
            row.update(detail)
          elif 'gpu_replay' in row:
            raise ValueError('Missing or changed FE build diagnostics')
          # Check the plan last: even a write through an existing mapping
          # while verifying diagnostics must invalidate the replay.
          if 'gpu_replay' in row and 'cleanup_error' not in row and checked_digest(plan, replay_done=True) != row['plan_sha256']:
            raise ValueError('FE plan changed during replay or cleanup')
        except Exception as error:
          if 'gpu_replay' in row:
            row['state'] = 'failed'
            row.setdefault('cleanup_error', str(error)[:600])
          else:
            row['diagnostic_error'] = str(error)[:600]
      stamps.update(cleanup=cleanup_start, closed=time.monotonic_ns())
      if row['state'] != 'fe_replay_passed':
        outputs = None
    elif diagnostic.is_file():
      detail = json.loads(diagnostic.read_text())
      row['failure_diagnosis'] = detail.get('failure_diagnosis')
      row['workspace_bytes'] = detail.get('workspace_bytes')
      row.update({k: detail.get(k) for k in ('optimization_level', 'tactic_sources', 'verbose_log_path', 'full_log_truncated', 'full_log_error')})
    (directory / 'result.json').write_text(json.dumps(row, indent=2, allow_nan=False))
  return row, outputs


@contextmanager
def _fe_builder_reads(build, result, *, read_host=None):
  """Guard the pinned workspace, diagnostic and Jetlink log reads in this isolated worker."""
  read = build.available_bytes
  if read_host is None:
    read_host = fe_host_memory
  samples = result['builder_available_bytes'] = []

  def checked():
    if len(samples) >= 3:
      raise MemoryError('Unexpected FE builder RAM read')
    samples.append(None)
    value = read()
    if type(value) is not int or not 0 < value <= 16 << 30:
      raise MemoryError('FE builder available RAM unknown')
    # Keep Jetlink's three reads, including the one inside its log call.
    # Cross-check each against a fresh strict FE read before returning.
    # A later recovery cannot erase a low value from either observation.
    if value >= 2 << 30:
      current = read_host().get('MemAvailable_bytes')
      if current is None:
        raise MemoryError('FE builder available RAM unknown')
      value = min(value, current)
    samples[-1] = value
    if value < 2 << 30:
      raise MemoryError('FE builder reserve below 2 GiB')
    return value

  build.available_bytes = checked
  try:
    yield
    if len(samples) != 3:
      raise MemoryError('Missing FE builder RAM read')
  finally:
    build.available_bytes = read


def worker(root, release, stage, samples=100, selected_trial=None, *, paced=False, fe_sidecar=False, fe_deadline_ns=None):
  """The parent's existing Offroad/timeout/configuration guards cover every trial."""
  import os
  import sys
  from openpilot.tools.jetson import fe_gelu
  from openpilot.tools.jetson.prepare_engine import DIGEST_BLOCK_BYTES, MODEL, store, runtime_preflight, digest
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  result = {'state': 'running', 'phase': 'experiment_matrix', 'model_sha256': MODEL_SHA,
            'production_cache_published': False, 'driving_activation_performed': False,
            'vehicle_inference_verified': False, 'native_gpu_verified': False, 'trials': []}
  # A guarded standalone FE worker already owns a parent-death-protected session.
  if os.getsid(0) != os.getpid():
    os.setsid()
  report = stage / 'result.json'
  store(report, result)
  history = None
  last_admission = 0
  runtime_total = None

  def runtime_memory():
    # Use the same RAM total from the first pre-import sample through
    # Jetlink's three builder reads and the subsequent build/load windows.
    nonlocal runtime_total
    sample = fe_host_memory()
    total = sample.get('MemTotal_bytes')
    if type(total) is not int or (runtime_total is not None and total != runtime_total):
      return {}
    runtime_total = total
    return sample

  def guard_time():
    nonlocal last_admission
    now = time.monotonic_ns()
    if paced:
      admission = {'fe_deadline_ns': fe_deadline_ns}
      try:
        _reserve_paced_slots(admission, now, last_admission)
      except TimeoutError:
        result['runtime_remaining_ns'] = admission.get('paced_remaining_ns')
        raise
    else:
      _check_short_deadline(fe_deadline_ns, now, last_admission)
    last_admission = now

  def guard_runtime(step):
    # The builder's sampler starts after these imports and CUDA discovery.
    # A brief low can recover before Jetlink computes its workspace.
    if selected_trial != fe_gelu.TRIAL:
      return
    available = runtime_memory().get('MemAvailable_bytes')
    result.setdefault('runtime_checkpoints', {})[step] = available
    pending = DIGEST_BLOCK_BYTES if step == 'model' else 0
    if type(available) is not int or not (2 << 30) + pending <= available <= 16 << 30:
      raise MemoryError('FE runtime reserve below 2 GiB or unknown at ' + step)
    guard_time()

  try:
    search = [str(release), str(release / 'carrot-server/third_party/jetlink')]
    sys.path[:0] = search[::-1] if selected_trial == fe_gelu.TRIAL else search
    fe_reference = None
    if selected_trial == fe_gelu.TRIAL:
      result['current_trial'] = selected_trial
      if paced == 'continuous':
        history = fe_gelu.continuous_module().ContinuousHistory(stage, fe_deadline_ns)
      elif type(paced) is not bool:
        raise ValueError('Unexpected FE replay mode')
      elif paced or fe_deadline_ns is not None:
        # ContinuousHistory checks its own budget at creation. Short and
        # repeated trials must also validate the inherited clock before ORT.
        guard_time()
      trial, fe_reference = fe_gelu.isolated_comparison(release / MODEL, stage / 'models', result, sidecar=fe_sidecar, history=history)
      if history is not None:
        history.check_budget()
      if not fe_cpu_reserved(result.get('heap')):
        raise MemoryError('FE CPU reserve below 2 GiB or unknown')
      trials = [dict(trial, paced=paced, optimization_level=1, fe_deadline_ns=fe_deadline_ns)]
      store(report, result)
    guard_runtime('trt')
    import tensorrt as trt
    guard_runtime('jetlink')
    import platform
    from jetlink.server.backends.trt import build, engine
    from openpilot.tools.jetson.trt_observation import engine_class
    runtime_preflight(json.loads((release / 'NEXO_RUNTIME.json').read_text()), sys.version_info[:2], platform.machine(), trt.__version__)
    guard_runtime('device')
    result.update(trt_version=trt.__version__, device=build.device_tag(),
                  l4t_release=Path('/etc/nv_tegra_release').read_text()[:240])
    if selected_trial == fe_gelu.TRIAL and not fe_gelu.runtime_matches(result):
      raise ValueError('Unexpected FE CUDA device or L4T release')
    guard_runtime('model')
    if digest(release / MODEL) != MODEL_SHA:
      raise ValueError('Experimental worker requires the original NEXO model')
    if selected_trial != fe_gelu.TRIAL:
      from openpilot.tools.jetson.onnx_inputs import install_carrot_patch
      install_carrot_patch()
      trials = export_trials(release / MODEL, stage / 'models')
    checked = engine_class(engine, checked_graph_release=selected_trial == fe_gelu.TRIAL,
                           fe_spec=fe_reference[1] if selected_trial == fe_gelu.TRIAL else None)
    baseline = None
    with _fe_builder_reads(build, result, read_host=runtime_memory) if selected_trial == fe_gelu.TRIAL else nullcontext():
      workspace = build.workspace_bytes()  # Same upstream policy, one fixed budget for the comparison.
      result['matrix_workspace_bytes'] = workspace
      for trial in trials:
        if selected_trial and trial['name'] != selected_trial:
          continue
        result['current_trial'] = trial['name']
        store(report, result)
        guard_runtime('trial')
        if selected_trial == fe_gelu.TRIAL:
          trial['runtime_total_bytes'] = runtime_total
        row, values = run_trial(trial, stage / trial['name'], samples, builder=build, engine_type=checked, trt=trt,
                                native_reference=baseline, workspace=workspace, fe_reference=fe_reference, fe_history=history)
        result['trials'].append(row)
        if selected_trial == fe_gelu.TRIAL and row['state'] != 'fe_replay_passed':
          raise ValueError(row.get('error') or row.get('cleanup_error') or 'Incomplete FE replay')
        if trial['name'] == 'native_fp16' and row['state'] == 'gpu_synthetic_passed':
          baseline = values
          result['native_gpu_verified'] = True
        store(report, result)
    result['state'] = 'passed'  # Matrix collection only; parent never publishes experimental plans.
  except BaseException as error:
    if paced == 'continuous' and isinstance(error, fe_gelu.ContinuousBudgetError):
      result['continuous_budget_lost'] = True
    result.update(state='failed', error=f'{type(error).__name__}: {error}'[:1600])
  finally:
    if history is not None:
      history.close()
    store(report, result)
