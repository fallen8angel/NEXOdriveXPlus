"""Carrot state-feedback compatibility for guarded N16 offline comparison.

Adaptation only: reuse the upstream pinned-host contract, classify split-engine
state ownership, and keep every existing CPU/GPU parity comparison intact.
No engine configuration, CUDA operation, or model/vehicle activation here.

Upstream: ajouatom/openpilot@befd9965645cd86682f801e350a85a1c74e2d3e9
third_party/jetlink/jetlink/server/backends/trt/state_buffers.py
blob 5a8069930dc9dd661dee83bc41f16cb19edad391
"""
from __future__ import annotations

import json
from math import prod
from pathlib import Path

# The feedback_sources function below is copied verbatim from Carrot/Jetlink.
# MIT License
#
# Copyright (c) 2026 Zeph Leggett
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def feedback_sources(inputs, outputs, pairs):
  sources = {}
  for name, output in pairs.items():
    target, source = inputs[name], outputs[output]
    if target.shape != source.shape or target.dtype != source.dtype:
      raise ValueError(f'State feedback contract mismatch: {name}')
    sources[name] = source
  return sources


def state_names(spec):
  return {name: 'next_' + name for name in sorted(spec['input_shapes'])
          if name.startswith('state_')}


def ownership(spec, ports):
  """Classify declared partition IO without loading ONNX or trusting dtypes."""
  states = state_names(spec)
  if not states or set(ports) != {'left', 'right'}:
    raise ValueError('Missing N16 state or split partition metadata')
  for side, pair in ports.items():
    for kind in ('inputs', 'outputs'):
      names = pair[kind]
      if (not isinstance(names, (list, tuple, set, frozenset, dict)) or len(names) > 128
          or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)):
        raise ValueError('Invalid partition IO: ' + side + ':' + kind)
  result = {}
  for name, output in states.items():
    shape = spec['input_shapes'][name]
    if (spec['output_shapes'].get(output) != shape or not shape
        or any(type(n) is not int or n <= 0 for n in shape)
        or prod(shape) > 6_000_000):
      raise ValueError('State shape contract mismatch: ' + name)
    consumers = [side for side in ('left', 'right') if name in ports[side]['inputs']]
    producers = [side for side in ('left', 'right') if output in ports[side]['outputs']]
    if not consumers or len(producers) != 1:
      raise ValueError('Missing or ambiguous state ownership: ' + name)
    source = producers[0]
    mode = ('same_engine' if consumers == [source] else
            'fanout' if len(consumers) > 1 else 'cross_engine')
    result[name] = {'output': output, 'shape': shape, 'elements': prod(shape),
                    'producer': source, 'consumers': consumers, 'mode': mode}
  return result


def binding_contract(spec, engines):
  """Read actual offline replay bindings; do not change input/output buffers."""
  base = {'scope': 'offline_binding_contract_only', 'upstream_host_helper_reused': True,
          'device_feedback_enabled': False, 'gpu_speedup_measured': False,
          'production_activation_allowed': False}
  try:
    ports = {side: {'inputs': engine.inputs, 'outputs': engine.outputs}
             for side, engine in engines.items()}
    rows = ownership(spec, ports)
    local = {'left': {}, 'right': {}}
    observed_bytes = 0
    for name, row in rows.items():
      source = ports[row['producer']]['outputs'][row['output']]
      row['dtype'] = str(source.dtype)
      compatible = (list(source.shape) == row['shape'] and str(source.dtype) in ('float16', 'float32'))
      for side in row['consumers']:
        target = ports[side]['inputs'][name]
        compatible &= (target.shape == source.shape and target.dtype == source.dtype)
      # A single owner and matching static float buffers are necessary, not
      # sufficient, for the upstream same-engine GPU feedback implementation.
      row['binding_contract_matches'] = bool(compatible)
      if compatible:
        row['bytes_per_state'] = row['elements'] * source.dtype.itemsize
        observed_bytes += row['bytes_per_state'] * (1 + len(row['consumers']))
        if row['mode'] == 'same_engine':
          local[row['producer']][name] = row['output']
    for side, pairs in local.items():
      # Use the exact upstream validation and verify it returns the original
      # output binding, not an allocated replacement. Never attach it here.
      sources = feedback_sources(ports[side]['inputs'], ports[side]['outputs'], pairs)
      for name, output in pairs.items():
        if sources[name] is not ports[side]['outputs'][output]:
          raise ValueError('Upstream feedback source identity mismatch')
        rows[name]['upstream_host_binding_validated'] = True
    return {**base, 'state': 'bindings_inspected', 'states': rows,
            'same_engine_compatible_pairs': sum(len(p) for p in local.values()),
            'all_state_bindings_match': all(row['binding_contract_matches'] for row in rows.values()),
            'compatible_state_host_transfer_bytes_per_frame': observed_bytes,
            'all_states_same_engine_compatible': all(row.get('upstream_host_binding_validated', False)
                                                     for row in rows.values())}
  except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
    return {**base, 'state': 'binding_contract_blocked', 'error': str(error)[:300]}


def metadata_report(root=Path('/opt/carrot-jetlink')):
  """Read existing cut-360 export receipts only. No GPU, model load or writes."""
  from openpilot.tools.jetson.nexo_n16_registry import load_registry
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_partition_extract import partition_export_path
  spec, _ = load_registry()
  directory = partition_export_path(root / 'cache', spec['sha256'], 360)
  vendor = root / 'current/carrot-server/third_party/jetlink/jetlink/server/backends/trt'
  result = {'scope': 'saved_partition_metadata_only', 'model_sha256': spec['sha256'],
            'cut_node_index': 360, 'state_count': len(state_names(spec)),
            'device_state_module_present': (vendor / 'device_state.py').is_file(),
            'state_buffers_module_present': (vendor / 'state_buffers.py').is_file(),
            'state_tensor_elements': sum(prod(spec['input_shapes'][name]) for name in state_names(spec)),
            'actual_gpu_bindings_verified': False, 'device_feedback_enabled': False,
            'gpu_speedup_measured': False, 'production_activation_allowed': False}
  try:
    verified = read_report(directory / 'verification.json', limit=2 << 20)
    if (directory.is_symlink() or verified.get('source_sha256') != spec['sha256']
        or verified.get('cut_node_index') != 360 or verified.get('structural_verification_passed') is not True
        or verified.get('initializer_integrity_verified') is not True):
      raise ValueError('No structurally verified saved cut-360 metadata')
    ports = {}
    for side in ('left', 'right'):
      receipt = read_report(directory / (side + '.json'), limit=4 << 20)
      if (receipt.get('side') != side or receipt.get('source_sha256') != spec['sha256']
          or receipt.get('cut_node_index') != 360
          or receipt.get('partition_sha256') != verified.get(side + '_sha256')
          or receipt.get('structural_check_passed') is not True):
        raise ValueError('Saved partition receipt identity mismatch: ' + side)
      ports[side] = {'inputs': receipt['input_names'], 'outputs': receipt['output_names']}
    result.update(state='saved_topology_inspected', states=ownership(spec, ports))
  except (KeyError, TypeError, ValueError, OSError) as error:
    result.update(state='saved_topology_unavailable', reason=str(error)[:300])
  return result


if __name__ == '__main__':
  print(json.dumps(metadata_report(), ensure_ascii=False, indent=2))
