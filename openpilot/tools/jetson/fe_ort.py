"""Pinned CPU-only ORT files for the FE comparison, never the vehicle runtime."""
from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import stat
import sys
import tempfile

# PyPI onnxruntime 1.23.2 cp310 manylinux_2_27_aarch64.manylinux_2_28_aarch64.
WHEEL_SHA256 = '8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2'
# Only these files may enter the private CPU worker. No pip, .pyc, .pth or cache imports.
VERSION = '1.23.2'
EXTENSION = 'onnxruntime_pybind11_state.cpython-310-aarch64-linux-gnu.so'
FILES = {
  '__init__.py': (14874, '1ca44e862e236031dde5dfb8a4d217e3770fa43201dadcf0b947fd43ed16d20e'),
  'capi/__init__.py': (247, '592371b77978964580ff4be1c35103e08eca38ed269c0b87c1280562a6ead0b8'),
  'capi/_ld_preload.py': (406, 'fcbae721c4dae4e8d3be93414636d282176c786965be9ef116d3c1053e2ad13a'),
  'capi/_pybind_state.py': (1500, '9f0392aee0402506fd8da1b58398aea6a77896743cce8abab0739b9aac9e3c00'),
  'capi/build_and_package_info.py': (52, '73a19f414c7a5362f02c876284e3b601423b632adec75dc9faa24f73ae864d01'),
  'capi/onnxruntime_inference_collection.py': (59838, 'e63ae30f05880589a999b5e79537042bad6baed6f749ef9d779edd74730ae587'),
  'capi/onnxruntime_validation.py': (6711, 'ad0ff6ac362cb1b19b04bebf1f4fb468b44074776cb0fc53484cd335d48b7a5f'),
  'capi/libonnxruntime_providers_shared.so': (198792, '3b6be288fbfb7dff8770d08a23defdde18e8f7e0f5a2b344a0e5e238c999ea88'),
  'capi/' + EXTENSION: (19349000, '33b2c075bf04356fa31633c972f474457666fb0b0301dcd576e093aa91613029'),
}


# Keep the original guard cadence even with multiple unbuffered reads per window.
_GUARD_BYTES = 128 << 10
_BLOCK_BYTES = 32 << 10


def verify(directory, guard, *, destination=None):
  """Check bounded chunks in place. Optionally copy the same bytes into a new private tree."""
  matched = 0
  try:
    with ExitStack() as stack:
      def folder(name, parent=None):
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, fd)
        return fd
      base = folder(directory)
      package = folder('onnxruntime', base)
      capi = folder('capi', package)
      if destination is not None:
        destination.mkdir(mode=0o700)
        (destination/'capi').mkdir(mode=0o700)
      # Reuse one block across the entire subset. Hash and copy the same
      # slice before refilling it, including short final reads.
      block = memoryview(bytearray(_BLOCK_BYTES))
      for key, (size, expected) in FILES.items():
        parent = capi if key.startswith('capi/') else package
        name = Path(key).name
        guard()
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size or info.st_nlink != 1:
          return 'metadata', matched
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, 'rb', buffering=0) as source, (
            nullcontext() if destination is None else (destination/key).open('xb', buffering=0)) as target:
          digest = hashlib.sha256()
          remaining = size
          budget = 0
          while remaining:
            if not budget:
              guard()
              budget = _GUARD_BYTES
            requested = min(remaining, budget, len(block))
            count = source.readinto(block[:requested])
            if not count:
              return 'changed', matched
            data = block[:count]
            digest.update(data)
            if target is not None and target.write(data) != count:
              return 'changed', matched
            remaining -= count
            budget = budget - count if count == requested else 0
          after = os.fstat(fd)
          if (source.read(1) or not os.path.samestat(info, after) or info.st_ctime_ns != after.st_ctime_ns
              or not os.path.samestat(info, os.stat(name, dir_fd=parent, follow_symlinks=False))):
            return 'changed', matched
          if digest.hexdigest() != expected:
            return 'digest', matched
        matched += 1
      guard()
      return 'match', matched
  except FileNotFoundError:
    return 'missing', matched
  except OSError:
    return 'unreadable', matched


@contextmanager
def cpu_package(stage):
  """Only in the disposable CPU child after admission. Do not expose the DATA tree on sys.path."""
  from openpilot.tools.jetson import fe_gelu, nexo_n16_partition_cpu_parity as parity, prepare_engine
  cache = prepare_engine.ROOT/'cache'
  if (not sys.flags.isolated or not sys.dont_write_bytecode or sys.pycache_prefix is not None
      or sys.version_info[:2] != (3, 10) or platform.machine() != 'aarch64'
      or stage.parent != cache or stage.resolve(strict=True) != stage or stage.stat().st_mode & 0o077
      or parity.ORT_VALIDATION_CACHE != cache/'nexo-ort-validation-deps'
      or any(k == 'onnxruntime' or k.startswith('onnxruntime.') for k in sys.modules)
      or importlib.util.find_spec('onnxruntime') is not None):
    raise RuntimeError('Unexpected FE CPU worker environment')
  with tempfile.TemporaryDirectory(prefix='cpu-', dir=stage) as scratch:
    package = Path(scratch)/'onnxruntime'
    if verify(parity.ORT_VALIDATION_CACHE, fe_gelu.require_reserve, destination=package) != ('match', len(FILES)):
      raise RuntimeError('FE CPU package changed')
    spec = importlib.util.spec_from_file_location('onnxruntime', package/'__init__.py')
    ort = importlib.util.module_from_spec(spec)
    sys.modules['onnxruntime'] = ort
    spec.loader.exec_module(ort)
    native = sys.modules['onnxruntime.capi.onnxruntime_pybind11_state']
    if (Path(native.__file__) != package/'capi'/EXTENSION or ort.__version__ != VERSION
        or 'CPUExecutionProvider' not in ort.get_available_providers()):
      raise RuntimeError('Unexpected FE CPU runtime')
    yield
