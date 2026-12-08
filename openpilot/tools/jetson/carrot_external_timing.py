"""Read-only reuse of the local Orin timing cache in a disposable Light speed 2 worker."""
import hashlib
import os
import stat
from contextlib import ExitStack
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_diagnostics import save_json

NAME = 'timing.trt10.3.0.Orin-sm87.cache'
MAX_BYTES = 32 << 20  # Bound the extra pageable host allocation, independent of TRT pool limits.


def snapshot_seed(root, stage):
  """Open relative to pinned directories. Never follow links or write into engines/."""
  with ExitStack() as stack:
    directory = None
    device = root.stat().st_dev
    for part in (root, 'cache', 'engines'):
      directory = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=directory)
      stack.callback(os.close, directory)
      if os.fstat(directory).st_dev != device:
        raise ValueError('Timing cache is outside the runtime DATA filesystem')
    fd = os.open(NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    source = stack.enter_context(os.fdopen(fd, 'rb'))
    before = os.fstat(fd)
    if (not stat.S_ISREG(before.st_mode) or before.st_dev != device or not 0 < before.st_size <= MAX_BYTES):
      raise ValueError('Expected a nonempty regular on-device timing cache of at most 32 MiB')
    sha = hashlib.sha256()
    with (stage / NAME).open('xb') as target:
      remaining = before.st_size
      while remaining:
        chunk = source.read(min(1 << 20, remaining))
        if not chunk:
          raise ValueError('Timing cache truncated during snapshot')
        target.write(chunk)
        sha.update(chunk)
        remaining -= len(chunk)
    after = os.fstat(fd)
    if source.read(1) or (before.st_size, before.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
      raise ValueError('Timing cache changed during snapshot')
  receipt = {'name': NAME, 'bytes': before.st_size, 'sha256': sha.hexdigest()}
  save_json(stage / 'timing-seed.json', receipt)
  return receipt


def build_cached(vendor, source, plan, receipt, sample, *, verify_workspace=False, receipt_dir=None, **options):
  """Use the pinned vendor cache API, but require an accepted seed before serialization."""
  stage = plan.parent
  path = stage / NAME
  cold = receipt is None
  if options.get('optimization_level') != 3:
    raise ValueError('Timing study requires the upstream optimization level 3')
  if vendor.timing_cache_path(stage) != path:
    raise ValueError('Timing cache key differs from the actual device/TRT version')
  original = vendor._load_timing_cache
  record = (stage if receipt_dir is None else receipt_dir) / ('timing-cold.json' if cold else 'timing-seed.json')
  evidence = {**(receipt or {}), 'initial_cache': 'empty' if cold else 'seeded',
              'accepted': False, 'tactic_hits_measured': False}
  if cold and (path.exists() or path.is_symlink()):
    raise ValueError('Expected a fresh isolated cache directory')

  def load(config, requested):
    if config.builder_optimization_level != 3:
      raise RuntimeError('Effective TensorRT optimization level differs from the cache study')
    if Path(requested) != path:
      raise ValueError('Private timing cache path changed')
    if verify_workspace:
      effective = config.get_memory_pool_limit(vendor.trt.MemoryPoolType.WORKSPACE)
      if effective != options['workspace']:
        raise ValueError('TensorRT did not apply the requested vendor workspace')
      evidence['effective_workspace_bytes'] = effective
    evidence['before_attach'] = sample()
    save_json(record, evidence)
    cache = config.create_timing_cache(b'')
    if cache is None:
      raise RuntimeError('Failed to create TensorRT timing cache')
    empty_bytes = memoryview(cache.serialize()).nbytes
    evidence['empty_cache_bytes'] = empty_bytes
    if not cold:
      if path.is_symlink() or path.stat().st_size != receipt['bytes'] or not 0 < receipt['bytes'] <= MAX_BYTES:
        raise ValueError('Private timing cache size changed')
      blob = path.read_bytes()
      if hashlib.sha256(blob).hexdigest() != receipt['sha256']:
        raise ValueError('Private timing cache SHA256 mismatch')
      if len(blob) <= empty_bytes:
        raise RuntimeError('Timing seed contains no reusable payload; cold build stopped')
      cache = config.create_timing_cache(blob)
      del blob
      if cache is None or memoryview(cache.serialize()).nbytes <= empty_bytes:
        raise RuntimeError('TensorRT decoded an empty timing cache; warm trial stopped')
    if cache is None or not config.set_timing_cache(cache, ignore_mismatch=False):
      raise RuntimeError('TensorRT rejected the existing timing cache; cold build stopped')
    evidence.update(accepted=True, after_attach=sample())
    save_json(record, evidence)
    return cache  # Vendor holds this reference across build_serialized_network.

  # This pinned module is private to the short-lived TRT worker. Vendor save
  # (if the build succeeds) can replace only the scratch copy.
  vendor._load_timing_cache = load
  try:
    vendor.build_engine(source, plan, timing_cache=path, **options)
    if not evidence['accepted']:
      raise RuntimeError('Builder did not attach the requested timing cache')
    if cold:
      # An engine can be built even when the vendor's advisory cache save failed.
      # Keep its build and replay receipts; the controller gates the warm worker.
      usable = (not path.is_symlink() and path.is_file()
                and evidence['empty_cache_bytes'] < path.stat().st_size <= MAX_BYTES)
      if usable:
        save_json(stage / 'timing-seed.json', {'name': NAME, 'bytes': path.stat().st_size,
                                               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
  finally:
    vendor._load_timing_cache = original
