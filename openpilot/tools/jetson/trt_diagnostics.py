"""Bounded diagnostics around the unmodified, pinned Carrot TensorRT builder.

The reported fused depthwise Conv/GELU failure has no proven root cause yet.
Do not change arithmetic, precision, workspace policy, tactics or cache keys.
No retry/fallback: propagate failure to the existing protected rollback.
"""
from collections import deque
from contextvars import ContextVar
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
import zlib

PROFILE = 'nexo-trt-diagnostics-v1'
MODEL_SHA = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
BUILD_SHA = '35e9a5f57b1a875ce5d8acac2a3e774051351a38fcd3738f99663628a3c6bba8'
_capture = ContextVar('nexo_trt_capture', default=None)
_CLOSED_TAIL = deque(maxlen=0)
RUNTIME = Path('/opt/carrot-jetlink')


def classify_failure(error, messages):
  """Classify log evidence, never infer a root cause from numeric code 10 alone."""
  # All markers are single-line ASCII strings. A newline between messages
  # prevents cross-message matches, so keep only one folded line at a time.
  markers = ('could not find any implementation', 'node_conv2d_1', 'node_gelu_1', 'out of memory',
             'cudaerrormemoryallocation', 'onnx parse failed', 'failed to parse', 'error code 10', 'insufficient workspace')
  found = set()
  def scan(line):
    folded = line.lower()
    found.update(marker for marker in markers if marker in folded)

  scan(str(error)[:4000])
  for row in messages[-2200:]:
    if isinstance(row, _TailEntry):
      scan(str(row.message))
    elif isinstance(row, dict):
      scan(str(row.get('message', ''))[:2000])
  no_tactic = 'could not find any implementation' in found
  conv_gelu = no_tactic and 'node_conv2d_1' in found and 'node_gelu_1' in found
  oom = 'out of memory' in found or 'cudaerrormemoryallocation' in found
  parser = 'onnx parse failed' in found or 'failed to parse' in found
  category = ('onnx_parse_failed' if parser else 'conv_gelu_tactic_unavailable' if conv_gelu else
              'tactic_unavailable' if no_tactic else 'memory_allocation_failed' if oom else 'unclassified')
  return {'category': category, 'root_cause_proven': False,
          'reported_code_10': 'error code 10' in found,
          'memory_failure_observed': oom,
          'workspace_warning_observed': 'insufficient workspace' in found,
          'arithmetic_retry_performed': False,
          'next_checks': ['모델·엔진 메타데이터 SHA와 TensorRT/L4T/GPU ABI 확인',
                          'VERBOSE 로그에서 거절된 tactic과 실제 가용 메모리·workspace 확인',
                          'Offroad 독립 빌드 후 출력 계약·유한값·동기화 GPU 추론 검증'],
          'note': '코드 10만으로 FP16/GELU 오류나 메모리 부족을 확정할 수 없습니다. 정밀도·모델·주행 설정은 자동 변경하지 않습니다.'}


def analyze_model(path):
  """CPU-only description of the exact failing model; never rewrite its graph."""
  import onnx
  from onnx import TensorProto as T, helper

  if hashlib.sha256(Path(path).read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError('TensorRT diagnostic profile requires the exact NEXO model SHA')
  model = onnx.load(str(path))
  onnx.checker.check_model(model, full_check=True)
  inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
  nodes = {n.name: n for n in model.graph.node}
  conv, gelu = nodes['vision/node_conv2d_1'], nodes['vision/node_gelu_1']
  def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}
  weights = {w.name: w for w in model.graph.initializer}
  values = {v.name: v for v in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)}
  def tensor(name):
    t = values[name].type.tensor_type
    return {'name': name, 'dtype': T.DataType.Name(t.elem_type), 'shape': [d.dim_value for d in t.shape.dim]}
  return {'profile': PROFILE, 'model_sha256': MODEL_SHA, 'conv': conv.name, 'gelu': gelu.name,
          'group': attrs(conv)['group'], 'kernel': list(weights[conv.input[1]].dims),
          'strides': attrs(conv)['strides'], 'pads': attrs(conv)['pads'],
          'dilations': attrs(conv)['dilations'], 'approximate': attrs(gelu)['approximate'].decode(),
          'weight_dtype': T.DataType.Name(weights[conv.input[1]].data_type),
          'bias_shape': list(weights[conv.input[2]].dims),
          'input': tensor(conv.input[0]), 'boundary': tensor(conv.output[0]), 'output': tensor(gelu.output[0]),
          'graph_inputs': [tensor(v.name) for v in model.graph.input],
          'graph_outputs': [tensor(v.name) for v in model.graph.output],
          'arithmetic_rewrite': False, 'gpu_verified': False, 'root_cause': 'not established'}


def _write_verbose(capture, stream, severity, message):
  """Respect the byte limit before writing any part of a line, even for Unicode."""
  room = (32 << 20) - capture['log_bytes']
  prefix = str(severity) + ' '
  if len(prefix) + len(message) + 1 > room:
    capture['log_truncated'] = True
    return

  def blocks():
    yield prefix.encode(errors='replace')
    for start in range(0, len(message), 16384):
      yield message[start:start+16384].encode(errors='replace')
    yield b'\n'

  if len(message) <= 16384:
    line = (prefix + message + '\n').encode(errors='replace')
    size, chunks = len(line), (line,)
  else:
    # Do not duplicate an entire native diagnostic while TensorRT holds the builder.
    size, chunks = sum(map(len, blocks())), blocks()
  if size > room:
    capture['log_truncated'] = True
    return
  try:
    for data in chunks:
      written = stream.write(data)
      capture['log_bytes'] += written or 0
      if written != len(data):
        capture['log_error'] = 'partial_write'
        return
  except OSError as error:
    capture['log_error'] = type(error).__name__


class _PackedMessage(bytes):
  """Retain the FE diagnostic tail during tactic search. Expand only one row at a time."""
  def __str__(self):
    return zlib.decompress(self).decode('utf-8', errors='surrogatepass')


def _pack_message(message):
  if len(message) < 512:
    return message
  try:
    # Small per-line dictionary. Skip incompressible data and keep the full
    # verbose stream independent of the in-memory, 2,000-character tail.
    codec = zlib.compressobj(level=1, wbits=11, memLevel=3)
    data = codec.compress(message.encode('utf-8', errors='surrogatepass')) + codec.flush()
    return _PackedMessage(data) if len(data) + 64 < len(message) else message
  except (MemoryError, zlib.error):
    return message


class _TailEntry:
  # The FE worker retains up to 2,200 entries beside the native builder.
  # Materialize their original dictionaries one by one during serialization.
  __slots__ = ('severity', 'message')

  def __init__(self, severity, message):
    self.severity = severity
    self.message = _pack_message(message[:2000])


class _SummaryEncoder(json.JSONEncoder):
  def default(self, value):
    if isinstance(value, _TailEntry):
      return {'severity': value.severity, 'message': str(value.message)}
    return super().default(value)


class BuildSummary:
  """Bind the small FE result to this build's complete, atomically saved sidecar."""

  READ_BYTES = 64 << 10

  def __init__(self):
    self.reset()

  def reset(self):
    self.started = self.proof = None

  def save(self, destination, details):
    temporary = destination.with_suffix('.json.tmp')
    started = self.started
    self.reset()
    if details['state'] != 'building' and started != destination:
      return
    digest = hashlib.sha256()
    stream = temporary.open('xb')
    try:
      with stream:
        for part in _SummaryEncoder(indent=2).iterencode(details):
          data = part.encode('utf-8')
          digest.update(data)
          if stream.write(data) != len(data):
            raise OSError('Incomplete FE build diagnostics')
      temporary.replace(destination)
    except BaseException:
      temporary.unlink(missing_ok=True)
      raise
    if details['state'] == 'building':
      self.started = destination
    elif details['state'] in ('built', 'failed'):
      keys = ('failure_diagnosis', 'workspace_bytes', 'optimization_level', 'tactic_sources',
              'verbose_log_path', 'full_log_truncated', 'full_log_error')
      self.proof = (destination, destination.stat(), digest.digest(), {k: details.get(k) for k in keys})

  def verified(self, path):
    if self.proof is None:
      return None
    destination, original, expected, summary = self.proof
    if path != destination:
      return None

    def unchanged():
      current = path.lstat()
      return (current.st_ino == original.st_ino and current.st_dev == original.st_dev
              and current.st_size == original.st_size and current.st_ctime_ns == original.st_ctime_ns)

    try:
      if not unchanged() or not path.is_file() or path.is_symlink():
        return None
      digest = hashlib.sha256()
      block = memoryview(bytearray(self.READ_BYTES))
      # Use only the read buffer reserved by the FE post-teardown check.
      with path.open('rb', buffering=0) as stream:
        while size := stream.readinto(block):
          digest.update(block[:size])
      if unchanged() and digest.digest() == expected:
        return summary
    except OSError:
      return None


def _serialized_plan_sha256(plan):
  # TensorRT's IHostMemory already exports the buffer used by Jetlink's write.
  with memoryview(plan) as view:
    if not view.c_contiguous or not view.nbytes:
      raise ValueError('Invalid serialized FE plan buffer')
    return hashlib.sha256(view).hexdigest()


def instrument_builder(vendor, trt, *, analysis=analyze_model, profile=PROFILE, verbose_log=False, strict_fp32=False, summary=None):
  """Instrument this module's logger only; all CUDA/build calls remain upstream."""
  if trt.__version__ != '10.3.0':
    raise ValueError('NEXO TensorRT diagnostics require TensorRT 10.3.0')
  if hashlib.sha256(Path(vendor.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != BUILD_SHA:
    raise ValueError('NEXO TensorRT diagnostics require the pinned Carrot builder')
  installed = vendor.build_engine
  if getattr(installed, 'nexo_diagnostics', None) == profile and getattr(installed, 'nexo_summary', None) is summary:
    return
  original = getattr(installed, 'nexo_original', installed)
  fe_replay = profile == 'nexo-experiment-fe_gelu_replay'
  if fe_replay:
    from openpilot.tools.jetson.trt_observation import _clear_load_frames, _init_fe_plugins

  class Logger(trt.ILogger):
    WARNING = trt.Logger.WARNING

    def __init__(self, severity):
      super().__init__()
      # Capture here: TensorRT can invoke log() on a different native thread.
      self.capture = _capture.get()
      self.fallback = trt.Logger(severity)

    def log(self, severity, message):
      if self.capture is not None and self.capture['tail'] is not _CLOSED_TAIL:
        self.capture['count'] += 1
        if summary is not None and fe_replay:
          entry = _TailEntry(str(severity), str(message))
        else:
          entry = {'severity': str(severity), 'message': str(message)[:2000]}
        self.capture['tail'].append(entry)
        if severity <= trt.Logger.WARNING:
          self.capture['warnings'].append(entry)
        stream = self.capture.get('stream')
        if stream is not None:
          with self.capture['stream_lock']:
            stream = self.capture.get('stream')
            if stream is not None:
              _write_verbose(self.capture, stream, severity, str(message))
      # Preserve upstream WARNING console output while collecting VERBOSE.
      self.fallback.log(severity, message)

  class RuntimeView:
    def __getattr__(self, name):
      return getattr(trt, name)
  runtime = RuntimeView()
  runtime.Logger = Logger
  if fe_replay and getattr(trt, 'init_libnvinfer_plugins', None) is not None:
    def checked_plugins(logger, namespace):
      _capture.get()['report']('fe_before_plugins', 0.0, 'initializing plugins')
      return _init_fe_plugins(trt.init_libnvinfer_plugins, logger, namespace)
    runtime.init_libnvinfer_plugins = checked_plugins
  if strict_fp32:
    class FP32Builder:
      def __init__(self, *args):
        self.builder = trt.Builder(*args)
      def __getattr__(self, name):
        return getattr(self.builder, name)
      if fe_replay:
        def create_network(self, flags):
          # Jetlink reports parse start only after all three constructors.
          # Check while the builder and then its network are resident.
          report = _capture.get()['report']
          report('fe_before_network', 0.0, 'creating network')
          network = self.builder.create_network(flags)
          report('fe_before_parser', 0.0, 'creating parser')
          return network
      # The FE memory limiter must set the native thread count, never a
      # diagnostic wrapper attribute that only appears to take effect.
      @property
      def max_threads(self):
        return self.builder.max_threads
      @max_threads.setter
      def max_threads(self, value):
        self.builder.max_threads = value
      def create_builder_config(self):
        config = self.builder.create_builder_config()
        if fe_replay:
          # Jetlink configures the precision flags and pools before the next
          # build callback. Sample while the fresh native config is resident.
          _capture.get()['report']('fe_before_settings', 0.0, 'configuring builder')
        config.clear_flag(trt.BuilderFlag.TF32)
        config.clear_flag(trt.BuilderFlag.FP16)
        return config
      def build_serialized_network(self, network, config):
        if fe_replay:
          # Check actual TensorRT 10.3 readbacks at the last native boundary.
          # None is not a confirmed disabled flag, nor is True a thread count.
          limits = ((self.max_threads, 1), (config.max_aux_streams, 0), (config.builder_optimization_level, 1),
                    (config.get_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM), 256 << 20),
                    (config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE), 256 << 20))
          flags = trt.BuilderFlag
          if (any(type(value) is not int or value != expected for value, expected in limits)
              or config.get_flag(flags.TF32) is not False or config.get_flag(flags.FP16) is not False
              or config.get_flag(flags.DISABLE_COMPILATION_CACHE) is not True or config.get_flag(flags.DISABLE_TIMING_CACHE) is not False):
            raise RuntimeError('FE effective memory or precision settings changed before build')
          report = _capture.get()['report']
          report('fe_before_serialize', 0.0, 'verified')
        plan = self.builder.build_serialized_network(network, config)
        if fe_replay and plan is not None:
          # Still holding the native network and serialized plan. Jetlink's
          # final progress callback runs only after it has written the plan.
          report('fe_plan', 1.0, 'serialized')
          report('fe_plan_digest', 1.0, _serialized_plan_sha256(plan))
        return plan
    runtime.Builder = FP32Builder

  def save(destination, details):
    try:
      # A distinct diagnostic sidecar, never the plan/model or cache metadata.
      if summary is not None:
        summary.save(destination, details)
      else:
        temporary = destination.with_suffix('.json.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
          json.dump(details, stream, indent=2)
        temporary.replace(destination)
      print('NEXO_TRT_DIAGNOSTICS_SAVED', destination, flush=True)
    except OSError as exc:
      print(f'NEXO_TRT diagnostics could not be saved: {exc}', flush=True)
      # FE admission requires both snapshots. Never mask an existing native failure.
      if summary is not None and details['state'] != 'failed':
        raise

  @functools.wraps(original)
  def build(onnx_path, out_path, report=None, fp16=True, optimization_level=3,
            workspace=None, meta_extra=None, timing_cache=None):
    if summary is not None:
      summary.reset()
    # Exactly the existing sizing policy, sampled once and passed to upstream.
    workspace = vendor.workspace_bytes() if workspace is None else workspace
    events = {'count': 0, 'tail': deque(maxlen=2000), 'warnings': deque(maxlen=200)}
    if fe_replay:
      if not callable(report):
        raise ValueError('Missing FE build checkpoint observer')
      events['report'] = report
    started = time.monotonic()
    destination = Path(out_path).with_suffix('.build.json')
    details = {'profile': profile, 'state': 'building', 'trt_version': trt.__version__,
               'device': vendor.device_tag(), 'workspace_bytes': workspace,
               'available_bytes': vendor.available_bytes(), 'fp16': fp16,
               'optimization_level': optimization_level, 'tactic_sources': 'unchanged TensorRT defaults',
               'timing_cache': str(timing_cache) if timing_cache is not None else None,
               'attempts': 1, 'arithmetic_rewrite': False, 'gpu_validation_claimed': False,
               'strict_fp32_compute': strict_fp32, 'tf32_disabled': strict_fp32}
    token = _capture.set(events)
    try:
      if strict_fp32 and fp16:
        raise ValueError('FP32 experiment cannot enable the FP16 builder flag')
      if verbose_log:
        log_path = Path(out_path).with_suffix('.trt.log')
        events.update(stream=log_path.open('xb', buffering=0), stream_lock=threading.Lock(), log_bytes=0, log_truncated=False)
        details['verbose_log_path'] = str(log_path)
      details['model'] = analysis(onnx_path)
      details['arithmetic_rewrite'] = details['model'].get('arithmetic_rewrite') is True
      print('NEXO_TRT_DIAGNOSTICS', json.dumps(details), flush=True)
      save(destination, details)  # Preserve sizing even if a native crash/OOM bypasses finally.
      result = original(onnx_path, out_path, report=report, fp16=fp16, optimization_level=optimization_level,
                        workspace=workspace, meta_extra=meta_extra, timing_cache=timing_cache)
      details['state'] = 'built'  # Serialization only; protected runtime probe still must pass.
      return result
    except BaseException as exc:
      if fe_replay:
        # A failed serialization or staged write can pin the native network
        # and plan in the traceback through the final diagnostics and beyond.
        # Release completed builder frames as in the FE loader, even on cancel.
        _clear_load_frames(exc)
      if isinstance(exc, Exception):
        details.update(state='failed', error=f'{type(exc).__name__}: {exc}'[:4000])
      raise
    finally:
      _capture.reset(token)
      if verbose_log and events.get('stream') is not None:
        with events['stream_lock']:
          stream, events['stream'] = events['stream'], None
          try:
            stream.close()
          except OSError as error:
            events['log_error'] = type(error).__name__
        details.update(full_log_bytes=events['log_bytes'], full_log_truncated=events['log_truncated'],
                       full_log_error=events.get('log_error'))
      try:
        details.update(elapsed_seconds=round(time.monotonic() - started, 1),
                       message_count=events['count'], log_tail=list(events['tail']),
                       warning_error_tail=list(events['warnings']),
                       truncated=events['count'] > len(events['tail']))
        if details['state'] == 'failed':
          details['failure_diagnosis'] = classify_failure(details.get('error'), details['warning_error_tail'] + details['log_tail'])
        save(destination, details)
      except (MemoryError, OSError) as exc:
        # Never mask a native failure or cancellation with a second error.
        # A completed engine still requires the entire final diagnostic.
        if not fe_replay:
          raise
        _clear_load_frames(exc)
        if details['state'] == 'built':
          raise
      finally:
        if fe_replay:
          # A plugin may retain the logger after the build. Late messages
          # still reach the native console but must not refill either tail.
          events['tail'] = events['warnings'] = _CLOSED_TAIL
          events.pop('report', None)
          details = report = None  # This frame can outlive a failed build.
  build.nexo_summary = summary
  build.nexo_diagnostics = profile
  build.nexo_original = original
  vendor.trt = runtime
  vendor.build_engine = build


def install():
  """NEXO process only; original backend, engine/cache naming and files survive."""
  import tensorrt as trt
  from jetlink.server.backends.trt import TrtBackend, build

  instrument_builder(build, trt)
  return TrtBackend


def collect(output):
  """Standalone stdlib-only snapshot. No installs, service changes or GPU calls."""
  output = Path(output)
  output.mkdir(parents=True, exist_ok=False)
  commands = [
    ['uname', '-a'],
    ['dpkg-query', '-W', '-f=${Package} ${Version}\n', 'nvidia-l4t-core', 'libnvinfer10', 'libnvonnxparsers10'],
    ['systemctl', 'show', 'carrot-jetlink.service', 'carrot-jetlink-hud.service', 'nexo-jetson-ncm.service',
     'carrot-jetlink-boot-display.service',
     '-p', 'Id', '-p', 'ActiveState', '-p', 'SubState', '-p', 'Result', '-p', 'ExecStart', '-p', 'User',
     '-p', 'FragmentPath', '-p', 'DropInPaths', '-p', 'MainPID'],
    ['ip', '-j', 'link', 'show'], ['ip', '-j', '-4', 'addr', 'show'], ['ip', '-j', '-4', 'route', 'show'],
    ['lsusb'], ['ss', '-H', '-ltnp', 'sport', '=', ':5599'],
    # Capabilities and current interface topology only: no scans, AP creation,
    # profile credentials, radio changes, or NetworkManager writes.
    ['iw', 'phy'], ['iw', 'dev'],
    ['journalctl', '-b', '-u', 'carrot-jetlink', '-u', 'carrot-jetlink-hud', '-n', '300', '--no-pager'],
    ['journalctl', '-k', '-b', '-n', '300', '--no-pager'],
  ]
  report = {'profile': PROFILE, 'read_only_collection': True, 'engine_build_attempts': 0,
            'collected_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'commands': [], 'files': {}}
  for command in commands:
    try:
      result = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=15, check=False)
      report['commands'].append({'command': command, 'returncode': result.returncode,
                                 'stdout': result.stdout[-262144:], 'stderr': result.stderr[-8192:]})
    except (OSError, subprocess.SubprocessError) as exc:
      report['commands'].append({'command': command, 'error': str(exc)})
  paths = [Path('/proc/meminfo'), Path('/etc/nv_tegra_release'), Path('/run/carrot-storage.json'),
           RUNTIME / 'updates/nexo-install-status.json', RUNTIME / 'updates/nexo-install-transaction.json',
           RUNTIME / 'cache/last-loaded.json', RUNTIME / 'cache/nexo-probe.json',
           RUNTIME / 'current/SOURCE_COMMIT', RUNTIME / 'current/NEXO_RUNTIME.json',
           RUNTIME / 'updates/nexo-ncm.json', Path('/run/nexo-ncm-status.json'),
           Path('/dev/shm/carrot-jetlink-network-status.json'),
           Path('/dev/shm/nexo-jetson/ncm-display.json'), Path('/dev/shm/nexo-jetson/hud-status.json')]
  report['selected_release'] = str((RUNTIME / 'current').resolve())
  report['entrypoint_sha256'] = {}
  for relative in ('tools/jetlink/server.py', 'tools/jetlink/hud.py', 'openpilot/tools/jetson/protected_probe.py'):
    try:
      report['entrypoint_sha256'][relative] = hashlib.sha256((RUNTIME / 'current' / relative).read_bytes()).hexdigest()
    except OSError as exc:
      report['entrypoint_sha256'][relative] = {'error': str(exc)}
  paths += sorted((RUNTIME / 'cache/engines').glob(MODEL_SHA[:16] + '.*.build.json'))[:8]
  paths += sorted(RUNTIME.glob(MODEL_SHA[:16] + '.*.build.json'))[:8]
  paths += sorted((RUNTIME / 'cache').glob(MODEL_SHA[:16] + '.*.build.json'))[:8]
  # Bounded known diagnostic locations, including disposable engine builds and
  # the user's earlier experiment; never scan the entire filesystem.
  paths += sorted((RUNTIME / 'cache').glob('nexo-engine-*/cache/engines/*.build.json'))[-8:]
  experiment = RUNTIME / 'nexo-ai-validation'
  paths += [experiment / 'nexo-ai-build.log']
  paths += sorted(experiment.glob('*.build.json'))[:8]
  report['experimental_files'] = {}
  for name in ('nexo-ai-fp32-patched.onnx', 'nexo-ai-fp16-test.plan'):
    path = experiment / name
    try:
      digest = hashlib.sha256()
      with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
          digest.update(chunk)
      report['experimental_files'][str(path)] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size,
                                               'compatibility_verified': False, 'vehicle_verified': False}
    except OSError as exc:
      report['experimental_files'][str(path)] = {'error': str(exc)}
  report['build_failure_analysis'] = {}
  for path in dict.fromkeys(paths):
    try:
      with path.open('rb') as source:
        limit = 6 * 1024 * 1024
        if path.suffix == '.log':
          # Verbose TensorRT logs can be large. The final failure, not the
          # beginning of tactic enumeration, must survive bounded collection.
          source.seek(0, 2)
          source.seek(max(0, source.tell() - limit))
        report['files'][str(path)] = source.read(limit).decode('utf-8', errors='replace')
      content = report['files'][str(path)]
      if path.name.endswith('.build.json'):
        try:
          details = json.loads(content)
          if isinstance(details, dict) and details.get('state') == 'failed':
            messages = [*(details.get('warning_error_tail') or []), *(details.get('log_tail') or [])]
            report['build_failure_analysis'][str(path)] = classify_failure(details.get('error'), messages)
        except (ValueError, TypeError):
          pass  # Truncated/corrupt logs remain evidence, not a diagnosis.
      elif path.name == 'nexo-ai-build.log':
        report['build_failure_analysis'][str(path)] = classify_failure('',
          [{'message': line} for line in content.splitlines()[-2200:]])
    except OSError as exc:
      report['files'][str(path)] = {'error': str(exc)}
  target = output / 'JETSON_DIAGNOSTICS.json'
  target.write_text(json.dumps(report, indent=2), encoding='utf-8')
  return target


if __name__ == '__main__':
  import argparse
  parser = argparse.ArgumentParser(description='Read-only Jetson logs; no engine build, installation or service changes')
  parser.add_argument('--collect', type=Path, required=True, help='New output directory (must not exist)')
  print(collect(parser.parse_args().collect))
