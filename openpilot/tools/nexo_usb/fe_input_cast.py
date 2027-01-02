"""Linux lab only. Adapted from carrot-wip third_party/jetlink/jetlink/input_cast.py (MIT, see ../jetson/LICENSE.jetlink)."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from openpilot.tools.jetson import fe_gelu as fe

SOURCE_SHA256 = 'd14dc4b88fa5af1e30e8fbc74d2830a1537d6d1e75dbeded1dd08b6b9ca4188f'


def native_u8_to_f16():
  """Build once per requested trial, never load a cached or unverified binary."""
  import numpy as np
  if sys.platform != 'linux':
    raise RuntimeError('FE native input trial requires Linux')
  code = Path(fe.__file__).with_name('fe_input_cast.c').read_bytes()
  if hashlib.sha256(code).hexdigest() != SOURCE_SHA256:
    raise ValueError('Unexpected FE input cast source')
  with tempfile.TemporaryDirectory(prefix='fe-input-cast-') as directory:
    library = Path(directory).resolve() / 'input_cast.so'
    # Expose independent lookups to the compiler without changing the
    # pinned Carrot source, the integer table or the opt-in boundary.
    subprocess.run(['/usr/bin/cc', '-O3', '-funroll-loops', '-fPIC', '-shared', '-fno-fast-math', '-x', 'c', '-', '-o', str(library)],
                   cwd=directory, input=code, env={'PATH': '/usr/bin:/bin', 'TMPDIR': str(library.parent)},
                   check=True, capture_output=True, timeout=10)
    dll = ctypes.CDLL(str(library))
  function = dll.jetlink_u8_f16
  function.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
  function.restype = None
  table = np.frombuffer(fe._image_lut_bytes(), np.uint16)

  def convert(source, dest):
    if (type(source) is not np.ndarray or type(dest) is not np.ndarray
        or source.dtype != np.uint8 or dest.dtype != np.float16 or source.shape != dest.shape
        or not source.flags.c_contiguous or not dest.flags.c_contiguous or not dest.flags.aligned
        or not dest.flags.writeable or np.shares_memory(source, dest)):
      raise ValueError('Invalid native uint8/float16 input buffers')
    function(source.ctypes.data, dest.ctypes.data, table.ctypes.data, source.size)
    return dest

  for length in (0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257):
    source = np.arange(length, dtype=np.uint8)
    dest = np.empty(length, np.float16)
    convert(source, dest)
    if dest.tobytes() != source.astype(np.float16).tobytes():
      raise ValueError('Native input conversion self-test failed')
  return convert
