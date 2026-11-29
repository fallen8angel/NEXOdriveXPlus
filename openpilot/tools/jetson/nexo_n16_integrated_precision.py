"""Offline Carrot left-engine precision A/B. Never publish an engine or alter ONNX."""
PRESET = ('precision-integrated',)
TAIL_PRESET = ('precision-tail',)
from openpilot.tools.jetson.nexo_n16_engine_inspector import PRESET as INSPECT_PRESET

PRESETS = (PRESET, TAIL_PRESET, INSPECT_PRESET)
# Original graph node names, not generated model weights.
SELECTED = (('node_conv2d', 'Conv'), ('node_layer_norm', 'LayerNormalization'),
            ('node_add_26', 'Add'), ('node_mul_27', 'Mul'), ('node_add_27', 'Add'),
            ('node_MatMul_407', 'MatMul'))
# Confirm the real graph ports before setting any TensorRT layer constraint.
PINNED_OUTPUTS = {
  'node_add_26': 'InsertedPrecisionFreeCast_add_26',
  'node_mul_27': 'InsertedPrecisionFreeCast_mul_27',
  'node_add_27': 'InsertedPrecisionFreeCast_add_27',
  'node_MatMul_407': 'InsertedPrecisionFreeCast_val_471',
}


def selected_layers(tail_only=False):
  if type(tail_only) is not bool:
    raise ValueError('Invalid precision subset flag')
  # Real TRT10.3 build rejected the forced first Conv format. Leave both
  # stem operations at Carrot defaults in this separate diagnostic.
  return SELECTED[2:] if tail_only else SELECTED


def graph_contract(graph, *, tail_only=False):
  from onnx import TensorProto as T
  info = {v.name: v.type.tensor_type.elem_type for v in [*graph.input, *graph.value_info, *graph.output]}
  info.update({v.name: v.data_type for v in graph.initializer})
  result = []
  for name, op in selected_layers(tail_only):
    matches = [n for n in graph.node if n.name == name]
    if len(matches) != 1 or matches[0].op_type != op or matches[0].domain:
      raise ValueError('Pinned precision node missing: ' + name)
    node = matches[0]
    if len(node.output) != 1 or not node.output[0] or (name in PINNED_OUTPUTS and node.output[0] != PINNED_OUTPUTS[name]):
      raise ValueError('Pinned precision output changed: ' + name)
    output = node.output[0]
    dtype = info.get(output)
    if dtype not in (T.FLOAT, T.FLOAT16) or (name in PINNED_OUTPUTS and dtype != T.FLOAT):
      raise ValueError('Pinned precision dtype changed: ' + name)
    if any(info.get(i) not in (T.FLOAT, T.FLOAT16) for i in node.input if i):
      raise ValueError('Unsupported precision input: ' + name)
    result.append({'name': name, 'op': op, 'output': output,
                   'output_dtype': 'float32' if dtype == T.FLOAT else 'float16',
                   'inputs': [{'name': i, 'dtype': 'float32' if info[i] == T.FLOAT else 'float16'}
                              for i in node.input if i]})
  by_name = {row['name']: row for row in result}
  if {r['name'] for r in by_name['node_add_27']['inputs']} != {PINNED_OUTPUTS['node_add_26'], PINNED_OUTPUTS['node_mul_27']}:
    raise ValueError('Pinned residual connection changed')
  if [r['name'] for r in by_name['node_MatMul_407']['inputs']] != [
      'InsertedPrecisionFreeCast_gelu_28', 'InsertedPrecisionFreeCast_val_470']:
    raise ValueError('Pinned MatMul operands changed')
  return result


def elementwise_operation(layer, trt):
  """Inspect the typed Python wrapper, not the generic network.get_layer ILayer.

  TensorRT 10.3 returns a base wrapper after ONNX parsing. NVIDIA Polygraphy
  uses layer.__class__ = IElementWiseLayer for this exact layer-type mapping.
  Do not relax the SUM/PROD validation if the typed accessor is unavailable.
  """
  if layer.type != trt.LayerType.ELEMENTWISE:
    raise ValueError('Expected TensorRT elementwise layer')
  try:
    return layer.op
  except AttributeError:
    try:
      layer.__class__ = trt.IElementWiseLayer
      return layer.op
    except (AttributeError, TypeError, RuntimeError) as error:
      raise ValueError('Cannot inspect TensorRT elementwise operation: ' + layer.name) from error


def constrain_network(network, config, trt, contract, *, tail_only=False):
  """Fail closed if parser does not expose the precise arithmetic layer.

  The FP32 compute request retains each original output dtype. In particular
  the native half LayerNorm handoff stays half. This does not promise that
  unselected upstream producers preserve FP32 activation values.
  """
  expected = selected_layers(tail_only)
  if tuple((r['name'], r['op']) for r in contract) != expected:
    raise ValueError('Unexpected integrated precision layer subset')
  expected_types = {'Conv': trt.LayerType.CONVOLUTION, 'LayerNormalization': trt.LayerType.NORMALIZATION,
                    'Add': trt.LayerType.ELEMENTWISE, 'Mul': trt.LayerType.ELEMENTWISE,
                    'MatMul': trt.LayerType.MATRIX_MULTIPLY}
  layers = [network.get_layer(i) for i in range(network.num_layers)]
  chosen = []
  for row in contract:
    matches = [(layer, i) for layer in layers for i in range(layer.num_outputs)
               if layer.get_output(i) is not None and layer.get_output(i).name == row['output']]
    if len(matches) != 1:
      raise ValueError('Cannot resolve unique TensorRT precision output: ' + row['output'])
    layer, port = matches[0]
    if layer.type != expected_types[row['op']] or layer.num_outputs != 1 or port != 0:
      raise ValueError('TensorRT parser did not expose original arithmetic layer: ' + row['name'])
    if row['op'] in ('Add', 'Mul') and elementwise_operation(layer, trt) != (trt.ElementWiseOperation.SUM if row['op'] == 'Add' else trt.ElementWiseOperation.PROD):
      raise ValueError('TensorRT elementwise operation changed: ' + row['name'])
    dtype = trt.float32 if row['output_dtype'] == 'float32' else trt.float16
    if layer.get_output(port).dtype != dtype:
      raise ValueError('TensorRT parsed output dtype differs: ' + row['name'])
    chosen.append((row, layer, port, dtype))
  if len(chosen) != len(expected) or len({layer.name for _, layer, _, _ in chosen}) != len(expected):
    raise ValueError('Incomplete or ambiguous integrated precision layer set')
  config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
  if not config.get_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS):
    raise RuntimeError('TensorRT rejected mandatory precision constraints')
  result = []
  for row, layer, port, dtype in chosen:
    layer.precision = trt.float32
    layer.set_output_type(port, dtype)
    if (not layer.precision_is_set or layer.precision != trt.float32
        or not layer.output_type_is_set(port) or layer.get_output_type(port) != dtype):
      raise RuntimeError('TensorRT rejected pinned layer precision: ' + row['name'])
    result.append({**row, 'parsed_layer': layer.name, 'requested_compute': 'float32',
                   'requested_output': row['output_dtype']})
  return {'scope': 'four_original_tail_layers_only' if tail_only else 'six_original_layers_only',
          'stem_constraints_requested': not tail_only, 'mandatory_constraints': True,
          'constraints': result, 'upstream_input_precision_verified': False,
          'actual_kernel_precision_measured': False, 'production_activation_allowed': False}


def apply_constraints(path, network, config, trt, *, tail_only=False):
  import onnx
  model = onnx.load(path, load_external_data=False)
  return constrain_network(network, config, trt, graph_contract(model.graph, tail_only=tail_only), tail_only=tail_only)


def summarize_comparison(control, candidate):
  if not control or set(control) != set(candidate):
    raise ValueError('Integrated comparison requires identical full boundary sets')
  rows = {}
  for name, base in control.items():
    other = candidate[name]
    if base['shape'] != other['shape'] or base['dtype'] != other['dtype'] or base['elements'] != other['elements']:
      raise ValueError('Integrated comparison boundary contract differs: ' + name)
    rows[name] = {'baseline_max_abs_error': base['max_abs_error'], 'candidate_max_abs_error': other['max_abs_error'],
                  'baseline_outside_tolerance': base['outside_tolerance'], 'candidate_outside_tolerance': other['outside_tolerance'],
                  'baseline_passed': base['passed'], 'candidate_passed': other['passed']}
  return {'boundaries': rows, 'all_candidate_boundaries_passed': all(r['passed'] for r in candidate.values()),
          'regressed_boundaries': [n for n, r in rows.items() if
                                  r['candidate_max_abs_error'] > r['baseline_max_abs_error']
                                  or r['candidate_outside_tolerance'] > r['baseline_outside_tolerance']],
          'full_model_verified': False, 'production_activation_allowed': False}
