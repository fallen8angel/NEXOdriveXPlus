"""Workstation-only CPU replay of a private, short-lived ORT plan. Never used for TensorRT."""
from contextlib import contextmanager
import math
from pathlib import Path
import platform
import tempfile

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.fe_ort import VERSION
from openpilot.tools.jetson.prepare_engine import digest


_LAYOUT = (71, 117819392)


def _expand(model, source, dest):
  """Fold only ORT's private FP16 initializer Casts. Leave the inline constants and all compute nodes alone."""
  import numpy as np
  from onnx import TensorProto, external_data_helper

  graph = model.graph
  external = {t.name: t for t in graph.initializer if t.data_location == TensorProto.EXTERNAL}
  names = set(external)
  if (not names or len(names) > _LAYOUT[0] or len(names) != sum(t.name in names for t in graph.initializer)
      or names.intersection(t.name for t in (*graph.input, *graph.output))):
    raise ValueError('Unexpected FE CPU initializer set')
  retained = []
  for node in graph.node:
    if names.isdisjoint(node.input):
      retained.append(node)
      continue
    name = node.input[0]
    target = 'InsertedPrecisionFreeCast_' + name
    if (node.op_type != 'Cast' or node.domain or len(node.input) != 1 or name not in external
        or list(node.output) != [target] or node.name != target
        or {a.name: a.i for a in node.attribute} != {'saturate': 1, 'to': TensorProto.FLOAT} or len(node.attribute) != 2):
      raise ValueError('Unexpected FE CPU initializer consumer')
    tensor = external.pop(name)
    fields = {a.key: a.value for a in tensor.external_data}
    size = math.prod(tensor.dims) * 2
    if (tensor.data_type != TensorProto.FLOAT16 or len(tensor.external_data) != 3
        or fields.get('location') != 'weights.bin' or fields.get('length') != str(size)
        or not fields.get('offset', '').isdecimal() or not 0 < size <= 4 << 20
        or not tensor.dims or min(tensor.dims) <= 0 or dest.tell() + size * 2 > _LAYOUT[1]):
      raise ValueError('Unexpected FE CPU external tensor')
    source.seek(int(fields['offset']))
    offset = dest.tell()
    # Convert at most 64 KiB of source weights at a time. ORT uses a
    # separate file, so a failed conversion never mutates the source.
    remaining = size
    while remaining:
      chunk = min(remaining, 65536)
      raw = source.read(chunk)
      if len(raw) != chunk:
        raise ValueError('Truncated FE CPU weights')
      values = np.frombuffer(raw, dtype='<f2')
      if not np.isfinite(values).all():
        raise ValueError('Non-finite FE CPU weights')
      if dest.write(memoryview(values.astype('<f4')).cast('B')) != chunk * 2:
        raise OSError('Incomplete FE CPU weight write')
      remaining -= chunk
    tensor.name = target
    tensor.data_type = TensorProto.FLOAT
    tensor.raw_data = b''  # set_external_data requires field presence.
    external_data_helper.set_external_data(tensor, 'expanded.bin', offset=offset, length=size * 2)
    tensor.ClearField('raw_data')
  if external:
    raise ValueError('Unused FE CPU weights')
  del graph.node[:]
  graph.node.extend(retained)
  return len(names), dest.tell()


@contextmanager
def weight_trial(candidate):
  """Only load the plan exported here from the pinned CPU candidate in this run."""
  if platform.machine() != 'x86_64' or digest(candidate) != fe.CANDIDATE:
    raise ValueError('FE CPU weight trial requires the workstation candidate')
  import onnx
  import onnxruntime as ort
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  if ort.__version__ != VERSION:
    raise ValueError('Unexpected FE CPU trial runtime')
  fe.require_reserve()
  with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    plan, weights = root/'cpu.onnx', root/'expanded.bin'
    session = cpu_session(Path(candidate), save_plan=plan)
    del session
    fe.release_unused()
    model = onnx.load(plan, load_external_data=False)
    with (root/'weights.bin').open('rb') as src, weights.open('xb') as dst:
      count, size = _expand(model, src, dst)
    if (count, size) != _LAYOUT:
      raise ValueError('Unexpected FE CPU cast layout')
    plan.write_bytes(model.SerializeToString())
    del model
    fe.require_reserve()
    identity = (digest(plan), digest(weights))
    yield plan, dict(weight_casts=count, weight_bytes=size, cpu_plan_sha256=identity[0], cpu_weights_sha256=identity[1])
    if identity != (digest(plan), digest(weights)):
      raise ValueError('FE CPU weight trial changed')
