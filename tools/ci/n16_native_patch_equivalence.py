"""Hosted CPU comparison against the exact successful Carrot N16 patch.

No GPU, device connection, engine creation, live model or release selection.
Run each implementation in a separate worker and compare serialized ONNX
bytes, not just the names of operations. The pinned donor is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import platform
import resource
from pathlib import Path
import tempfile

from openpilot.tools.jetson.nexo_n16_prepatch_cache import PATCHED_BYTES, PATCHED_SHA
from openpilot.tools.jetson.nexo_n16_trt_trial import MODEL_BYTES, MODEL_SHA

DONOR_BLOB = '9fdd469b27b4dc4595d3cccb79aa817c8c07a156'
VENDOR_BLOB = 'd6afc28fa9cef377e2c5349082a48fa5622f2be3'


def sha256(path):
  with path.open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_patch(path, expected):
  if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
    raise ValueError('Invalid pinned patch file')
  data = path.read_bytes()
  if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != expected:
    raise ValueError('Pinned Carrot patch blob mismatch')
  # Execute the exact reviewed bytes, not a second read of a mutable path.
  namespace = {'__name__': 'pinned_carrot_patch', '__file__': str(path)}
  exec(compile(data, str(path), 'exec'), namespace)
  return namespace


def patch_worker(role, source, output, donor, vendor):
  if role == 'donor':
    verified_patch(donor, DONOR_BLOB)['patch_file'](str(source), str(output))
  elif role == 'nexo':
    from openpilot.tools.jetson.nexo_n16_trt_trial import prepare_onnx_separately
    strip = verified_patch(vendor, VENDOR_BLOB)['strip_tinygrad_ops']
    prepare_onnx_separately(source, output, strip)
  else:
    raise ValueError('Unknown patch role')
  output.with_suffix('.rss').write_text(str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


def compare(source, directory, donor, vendor, *, official=False):
  if official and source.stat().st_size != MODEL_BYTES:
    raise ValueError('Official N16 source required')
  original = sha256(source)
  if official and original != MODEL_SHA:
    raise ValueError('Official N16 source required')
  outputs = {}
  for role in ('donor', 'nexo'):
    output = directory / (role + '.onnx')
    worker = multiprocessing.get_context('spawn').Process(
      target=patch_worker, args=(role, source, output, donor, vendor))
    worker.start()
    worker.join()
    exitcode = worker.exitcode
    worker.close()
    if exitcode != 0 or not output.is_file():
      raise RuntimeError('Native patch worker failed: ' + role)
    outputs[role] = output
  digests = {role: sha256(output) for role, output in outputs.items()}
  if sha256(source) != original or digests['donor'] != digests['nexo']:
    raise ValueError('Original changed or native patch output bytes differ')
  if official and any(output.stat().st_size != PATCHED_BYTES or digests[role] != PATCHED_SHA
                      for role, output in outputs.items()):
    raise ValueError('Full graph differs from the pinned Jetson CPU prepatch')
  return outputs, {'architecture': platform.machine(), 'donor_blob': DONOR_BLOB, 'vendor_blob': VENDOR_BLOB,
                   'cpu_patch_worker_peak_rss_bytes': {k: int(v.with_suffix('.rss').read_text()) for k, v in outputs.items()},
                   'jetson_prepatch_identity_match': True if official else None, 'source_sha256': original, 'patched_sha256': digests,
                   'exact_serialized_graph_match': True,
                   'source_unchanged': True, 'gpu_equivalence_verified': False,
                   'production_activation_allowed': False}


def small_queue(path):
  import onnx
  from onnx import TensorProto, helper
  inputs = [helper.make_tensor_value_info(name, TensorProto.UINT8, [1, 256])
            for name in ('new_img', 'state_img_q')]
  outputs = [helper.make_tensor_value_info('next_state_img_q', TensorProto.UINT8, [2, 256]),
             helper.make_tensor_value_info('vision', TensorProto.FLOAT16, [2, 256])]
  nodes = [helper.make_node('Concat', ['state_img_q', 'new_img'], ['next_state_img_q'], axis=0),
           helper.make_node('Cast', ['next_state_img_q'], ['vision'], to=TensorProto.FLOAT16)]
  graph = helper.make_graph(nodes, 'n16-native-queue-fixture', inputs, outputs)
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 20)], ir_version=10)
  onnx.checker.check_model(model)
  onnx.save(model, str(path))


def verify_pixels(source, outputs):
  import numpy as np
  import onnxruntime as ort
  pixels = np.arange(256, dtype=np.uint8).reshape(1, 256)
  sessions = {name: ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
              for name, path in {'original': source, **outputs}.items()}
  for shift in (0, 1, 127, 255):
    feeds = {'new_img': np.roll(pixels, shift), 'state_img_q': pixels}
    expected = sessions['original'].run(None, feeds)
    for role in ('donor', 'nexo'):
      actual = sessions[role].run(None, {k: v.astype(np.float16) for k, v in feeds.items()})
      if len(actual) != len(expected) or any(
          not np.array_equal(a.astype(np.float32), b.astype(np.float32))
          for a, b in zip(actual, expected, strict=True)):
        raise ValueError('Pixel fixture differs from original: ' + role)
  return 4


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--donor', required=True, type=Path)
  parser.add_argument('--vendor', required=True, type=Path)
  parser.add_argument('--model', type=Path)
  parser.add_argument('--report', type=Path)
  parser.add_argument('--candidate-output', type=Path, help='Extract checked N16 tactic candidates on hosted x86-64 CPU')
  args = parser.parse_args()
  if args.candidate_output is not None and (args.model is None or platform.machine().lower() not in ('x86_64', 'amd64')):
    parser.error('--candidate-output requires the official model and a separate x86-64 workstation')
  with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    source = directory / 'fixture.onnx'
    if args.model is not None:
      source = args.model
      if source.is_symlink() or not source.is_file():
        raise ValueError('Official N16 source required')
    else:
      small_queue(source)
    outputs, result = compare(source, directory, args.donor, args.vendor, official=args.model is not None)
    result['scope'] = 'official_full_graph' if args.model is not None else 'synthetic_image_queue'
    result['synthetic_pixel_cases_exact'] = verify_pixels(source, outputs) if args.model is None else None
    if args.candidate_output is not None:
      from openpilot.tools.jetson.nexo_n16_seed_candidates import export, verify_inventory
      candidates = export(outputs['nexo'], args.candidate_output)
      result['candidate_inventory'] = verify_inventory(args.candidate_output, candidates)
      result['candidate_inventory_sha256'] = sha256(args.candidate_output / 'candidate-inventory.json')
      result['candidate_indices'] = [row['index'] for row in candidates['candidates']]
    encoded = json.dumps(result, sort_keys=True)
    if args.report:
      with args.report.open('x') as report:
        report.write(encoded + '\n')
    print(encoded, flush=True)


if __name__ == '__main__':
  main()
