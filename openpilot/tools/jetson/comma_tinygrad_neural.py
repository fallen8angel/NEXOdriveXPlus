"""Bounded synthetic neural operations and independent CPU references; no driving model."""
from __future__ import annotations

import math
import struct

RECEIPT = 'nexo-comma-tinygrad-neural.json'
PROFILES = ('fp32', 'fp16')
OPERATIONS = ('matmul', 'conv2d_relu')
WARMUPS = 2
SAMPLES = 5


def quantize(value, precision):
  fmt = 'e' if precision == 'fp16' else 'f'
  return struct.unpack(fmt, struct.pack(fmt, value))[0]


def workload(operation, precision):
  if operation not in OPERATIONS or precision not in PROFILES:
    raise ValueError('Unsupported synthetic workload')
  # Small, fixed, nontrivial rational inputs exactly representable in FP16.
  if operation == 'matmul':
    m, k, n = 64, 96, 64
    a = [((i * 7 % 31) - 15) / 32 for i in range(m*k)]
    b = [((i * 11 % 29) - 14) / 32 for i in range(k*n)]
    expected = [quantize(sum(a[i*k+t]*b[t*n+j] for t in range(k)), precision)
                for i in range(m) for j in range(n)]
    return a, (m, k), b, (k, n), expected, (m, n)
  c, h, w, o, f = 4, 16, 16, 8, 3
  oh, ow = h-f+1, w-f+1
  a = [((i * 7 % 31) - 15) / 32 for i in range(c*h*w)]
  b = [((i * 11 % 29) - 14) / 32 for i in range(o*c*f*f)]
  expected = []
  for oc in range(o):
    for y in range(oh):
      for x in range(ow):
        value = sum(a[(ic*h+y+dy)*w+x+dx] * b[((oc*c+ic)*f+dy)*f+dx]
                    for ic in range(c) for dy in range(f) for dx in range(f))
        expected.append(quantize(max(0., value), precision))
  return a, (1,c,h,w), b, (o,c,f,f), expected, (1,o,oh,ow)


def compare(actual, expected, precision):
  if precision not in PROFILES or len(actual) != len(expected) or not expected:
    raise ValueError('Unexpected result length or precision')
  atol, rtol = (0.004, 0.004) if precision == 'fp16' else (1e-5, 1e-5)
  maximum, outside = 0., 0
  for got, want in zip(actual, expected, strict=True):
    if not math.isfinite(got):
      raise ValueError('Nonfinite GPU output')
    delta = abs(got-want)
    maximum = max(maximum, delta)
    outside += int(delta > atol + rtol*abs(want))
  return {'elements': len(expected), 'max_abs_error': maximum, 'outside_tolerance': outside,
          'atol': atol, 'rtol': rtol}


def valid_report(value):
  """Require every operation/precision pair and bounded numerical evidence."""
  if not isinstance(value, dict) or value.get('device') != 'CUDA' or value.get('host_renderer') != 'ClangRenderer':
    return False
  if value.get('gpu_arch') != 'sm_87' or value.get('gpu_renderer') != 'CUDARenderer':
    return False
  rows = value.get('cases')
  if not isinstance(rows, list) or len(rows) != 4:
    return False
  seen = set()
  for row in rows:
    if not isinstance(row, dict):
      return False
    op, precision = row.get('operation'), row.get('precision')
    if op not in OPERATIONS or precision not in PROFILES or (op, precision) in seen:
      return False
    seen.add((op, precision))
    if (row.get('samples') != SAMPLES or row.get('warmups') != WARMUPS
        or row.get('elements') != (4096 if op == 'matmul' else 1568)
        or row.get('output_dtype') != precision or type(row.get('outside_tolerance')) is not int
        or row['outside_tolerance'] < 0):
      return False
    for key in ('mean_ms', 'min_ms', 'max_ms', 'max_abs_error'):
      val = row.get(key)
      if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
        return False
    if not row['min_ms'] <= row['mean_ms'] <= row['max_ms']:
      return False
  return len(seen) == 4


# The source file is copied to the isolated child stage as a trusted
# repository-owned helper. No production openpilot packages are imported.
WORKER = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tinygrad import Tensor, Device, dtypes
import tinygrad
from tinygrad.helpers import HCQ_RUNTIME_DEV
from neural_reference import workload, compare, PROFILES, OPERATIONS, WARMUPS, SAMPLES
if not Path(tinygrad.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()):
  raise RuntimeError('Unexpected Tinygrad source')
host = type(Device.renderer_for('CPU', HCQ_RUNTIME_DEV)).__name__
gpu = Device['CUDA']
renderer = type(gpu.renderer).__name__
if host != 'ClangRenderer' or renderer != 'CUDARenderer' or gpu.arch != 'sm_87':
  raise RuntimeError('Verified Orin CUDA/Clang profile required')
rows = []
for operation in OPERATIONS:
  for precision in PROFILES:
    print('phase='+operation+'/'+precision, file=sys.stderr, flush=True)
    a, ashape, b, bshape, expected, shape = workload(operation, precision)
    dtype = dtypes.float16 if precision == 'fp16' else dtypes.float32
    # Every measured sample has a fresh graph and inputs. The measured
    # interval includes input creation, dispatch, cast/readback, synchronize.
    times, outside, maximum = [], 0, 0.
    for index in range(WARMUPS+SAMPLES):
      start = time.perf_counter()
      x = Tensor(a, device='CUDA', dtype=dtype).reshape(ashape)
      y = Tensor(b, device='CUDA', dtype=dtype).reshape(bshape)
      z = (x.matmul(y) if operation == 'matmul' else x.conv2d(y).relu()).realize()
      if z.device != 'CUDA' or z.dtype != dtype or z.shape != shape:
        raise RuntimeError('Unexpected CUDA output contract')
      # Python 3.11 memoryview does not support direct half readback.
      actual = z.cast(dtypes.float32).reshape(-1).data().tolist()
      gpu.synchronize()
      elapsed = (time.perf_counter()-start)*1000
      evidence = compare(actual, expected, precision)
      outside += evidence['outside_tolerance']
      maximum = max(maximum, evidence['max_abs_error'])
      if index >= WARMUPS: times.append(elapsed)
    rows.append(dict(evidence, operation=operation, precision=precision,
                     output_dtype=precision, warmups=WARMUPS, samples=SAMPLES,
                     outside_tolerance=outside, max_abs_error=maximum,
                     mean_ms=sum(times)/len(times), min_ms=min(times), max_ms=max(times)))
print(json.dumps({'device':'CUDA', 'host_renderer':host, 'gpu_renderer':renderer,
                  'gpu_arch':gpu.arch, 'cases':rows}))
"""
