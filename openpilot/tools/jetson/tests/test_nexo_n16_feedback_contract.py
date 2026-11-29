"""Synthetic CPU tests of the upstream state-feedback contract; no CUDA."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson.nexo_n16_feedback_contract import (
  binding_contract, feedback_sources, metadata_report, ownership,
)
from openpilot.tools.jetson.nexo_n16_registry import load_registry
from openpilot.tools.jetson.nexo_n16_partition_extract import partition_export_path


def binding(shape, dtype='float16'):
  return SimpleNamespace(shape=tuple(shape), dtype=np.dtype(dtype))


def fixture():
  spec = {'input_shapes': {'state_a': [2, 3], 'state_b': [4], 'state_c': [1, 2]},
          'output_shapes': {'next_state_a': [2, 3], 'next_state_b': [4],
                            'next_state_c': [1, 2]}}
  left = SimpleNamespace(inputs={'state_a': binding([2, 3]), 'state_b': binding([4]),
                                 'state_c': binding([1, 2])},
                         outputs={'next_state_a': binding([2, 3])})
  right = SimpleNamespace(inputs={'state_c': binding([1, 2])},
                          outputs={'next_state_b': binding([4]), 'next_state_c': binding([1, 2])})
  return spec, {'left': left, 'right': right}


def test_binding_identity_and_partition_modes():
  spec, engines = fixture()
  left = engines['left']
  assert feedback_sources(left.inputs, left.outputs, {'state_a': 'next_state_a'})['state_a'] is left.outputs['next_state_a']
  result = binding_contract(spec, engines)
  assert result['state'] == 'bindings_inspected'
  assert result['all_state_bindings_match']
  assert result['same_engine_compatible_pairs'] == 1
  assert result['states']['state_a']['upstream_host_binding_validated']
  assert result['states']['state_b']['mode'] == 'cross_engine'
  assert result['states']['state_c']['mode'] == 'fanout'
  assert result['compatible_state_host_transfer_bytes_per_frame'] == 52
  assert not result['all_states_same_engine_compatible']
  assert not result['device_feedback_enabled']
  assert not result['gpu_speedup_measured']
  assert not result['production_activation_allowed']


def test_dtype_and_shape_mismatches_never_qualify():
  spec, engines = fixture()
  left = engines['left']
  left.inputs['state_a'] = binding([2, 3], 'float32')
  with pytest.raises(ValueError):
    feedback_sources(left.inputs, left.outputs, {'state_a': 'next_state_a'})
  report = binding_contract(spec, engines)
  assert not report['all_state_bindings_match']
  assert not report['same_engine_compatible_pairs']
  left.inputs['state_a'] = binding([6])
  assert not binding_contract(spec, engines)['states']['state_a']['binding_contract_matches']
  left.inputs['state_a'] = binding([2, 3], 'uint8')
  left.outputs['next_state_a'] = binding([2, 3], 'uint8')
  assert not binding_contract(spec, engines)['states']['state_a']['binding_contract_matches']


def test_ambiguous_or_missing_state_is_blocked():
  spec, engines = fixture()
  engines['right'].outputs['next_state_a'] = binding([2, 3])
  assert binding_contract(spec, engines)['state'] == 'binding_contract_blocked'
  del engines['right'].outputs['next_state_a']
  del engines['left'].inputs['state_a']
  assert binding_contract(spec, engines)['state'] == 'binding_contract_blocked'


def test_saved_topology_and_missing_evidence(tmp_path):
  spec, _ = load_registry()
  directory = partition_export_path(tmp_path / 'cache', spec['sha256'], 360)
  missing = metadata_report(tmp_path)
  assert missing['state'] == 'saved_topology_unavailable'
  assert missing['state_count'] == 5
  assert not missing['actual_gpu_bindings_verified']
  directory.mkdir(parents=True)
  verified = {'source_sha256': spec['sha256'], 'cut_node_index': 360,
              'structural_verification_passed': True, 'initializer_integrity_verified': True,
              'left_sha256': 'a' * 64, 'right_sha256': 'b' * 64}
  (directory / 'verification.json').write_text(json.dumps(verified))
  states = sorted(name for name in spec['input_shapes'] if name.startswith('state_'))
  for side, names in (('left', states[:1]), ('right', states[1:])):
    receipt = {'side': side, 'source_sha256': spec['sha256'], 'cut_node_index': 360,
               'partition_sha256': verified[side + '_sha256'], 'structural_check_passed': True,
               'input_names': names, 'output_names': ['next_' + n for n in names]}
    (directory / (side + '.json')).write_text(json.dumps(receipt))
  report = metadata_report(tmp_path)
  assert report['state'] == 'saved_topology_inspected'
  assert len(report['states']) == 5
  assert all(row['mode'] == 'same_engine' for row in report['states'].values())
  assert not report['actual_gpu_bindings_verified']
  assert not report['production_activation_allowed']
  verified['cut_node_index'] = 364
  (directory / 'verification.json').write_text(json.dumps(verified))
  assert metadata_report(tmp_path)['state'] == 'saved_topology_unavailable'


def test_rejects_duplicate_ports():
  spec, engines = fixture()
  ports = {side: {'inputs': list(e.inputs), 'outputs': list(e.outputs)} for side, e in engines.items()}
  ports['left']['inputs'].append('state_a')
  with pytest.raises(ValueError):
    ownership(spec, ports)
