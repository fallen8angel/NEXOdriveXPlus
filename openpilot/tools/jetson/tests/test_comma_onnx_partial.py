import hashlib
import json
import math
import subprocess
import sys

import pytest

from openpilot.tools.jetson import comma_onnx_partial as partial


def test_audit_gate():
  assert not partial.audit_ready({})
  receipt = dict(partial.safety(),state='onnx_registry_audited',scope='pinned_onnx_structure_registry_only',
                 source_commit=partial.COMMA_COMMIT,sha256=partial.COMMA_SHA,nbytes=partial.COMMA_BYTES,
                 pinned_tinygrad_commit=partial.TINYGRAD_COMMIT,model_identity_verified=True,
                 onnx_contract_verified=True,registry_checked=True,all_operators_registered=True,
                 whole_model_verified=False,backend_compatibility_verified=False,unregistered_operators=[],
                 operator_kinds=26,registered_operator_kinds=26,
                 contract=dict(node_count=440,original_node_count=440,initializer_count=351,
                               training_info_count=0,original_local_calls=[],original_checker_passed=True,
                               expanded_checker_passed=True,registry_graph_ready=True))
  assert partial.audit_ready(receipt)
  receipt['contract']['original_local_calls'] = [{'name':'Contiguous'}]
  assert not partial.audit_ready(receipt)


def test_actual_weight_extraction_and_cpu_reference(tmp_path):
  onnx = pytest.importorskip('onnx')
  np = pytest.importorskip('numpy')
  h = onnx.helper
  w = onnx.numpy_helper.from_array(np.array([[1.,2.],[3.,4.]],dtype=np.float32),name='weight')
  node = h.make_node('Gemm',['x','weight'],['y'],name='actual_gemm')
  graph = h.make_graph([node],'fixture',[h.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[1,2])],
                       [h.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[1,2])],initializer=[w])
  model = h.make_model(graph,opset_imports=[h.make_opsetid('',20)])
  raw = model.SerializeToString()
  source = tmp_path/'source.onnx'
  source.write_bytes(raw)
  limits = dict(elements=partial.MAX_ELEMENTS,weights=partial.MAX_WEIGHT_ELEMENTS,
                macs=partial.MAX_MACS,model_bytes=partial.MAX_MODEL_BYTES)
  proc = subprocess.run([sys.executable,'-I','-B','-c',partial.CPU_WORKER,str(source),str(tmp_path),
                         str(len(raw)),hashlib.sha256(raw).hexdigest(),json.dumps(limits)],
                        capture_output=True,text=True,timeout=60,check=True)
  meta = json.loads(proc.stdout)
  assert partial.valid_reference(meta)
  assert meta['node_name']=='actual_gemm'
  assert meta['weight_proto_sha256']==[hashlib.sha256(w.SerializeToString()).hexdigest()]
  assert source.read_bytes()==raw
  sub = onnx.load(tmp_path/'partial.onnx',load_external_data=False)
  assert sub.graph.initializer[0].SerializeToString()==w.SerializeToString()
  x = np.fromfile(tmp_path/'input.f32',dtype='<f4').reshape(1,2)
  y = np.fromfile(tmp_path/'reference.f32',dtype='<f4').reshape(1,2)
  assert np.array_equal(y,x@onnx.numpy_helper.to_array(w))
  gpu = dict(device='CUDA',host_renderer='ClangRenderer',gpu_renderer='CUDARenderer',gpu_arch='sm_87',
             partial_sha256=meta['files']['partial.onnx']['sha256'],elements=math.prod(meta['output_shape']),
             warmups=partial.WARMUPS,samples=partial.SAMPLES,atol=partial.ATOL,rtol=partial.RTOL,
             outside_tolerance=0,max_abs_error=0.,max_tolerance_ratio=0.,load_ms=1.,
             mean_ms=2.,min_ms=1.,max_ms=3.)
  assert partial.valid_gpu(meta,gpu)
  gpu['max_tolerance_ratio']=2.
  assert not partial.valid_gpu(meta,gpu)
  gpu['outside_tolerance']=1
  assert partial.valid_gpu(meta,gpu)
  gpu['device']='CPU'
  assert not partial.valid_gpu(meta,gpu)


def test_worker_syntax():
  compile(partial.CPU_WORKER,'<cpu-worker>','exec')
  compile(partial.GPU_WORKER,'<gpu-worker>','exec')


@pytest.mark.parametrize('eligible',[True,False])
def test_fp16_cast_matmul_and_rejection_inventory(tmp_path, eligible):
  onnx = pytest.importorskip('onnx')
  np = pytest.importorskip('numpy')
  h = onnx.helper
  w = onnx.numpy_helper.from_array(np.array([[1.,2.],[3.,4.]],dtype=np.float32),name='weight')
  cast = h.make_node('Cast',['weight'],['half_weight'],to=onnx.TensorProto.FLOAT16)
  mm = h.make_node('MatMul',['x','half_weight'],['y'])
  graph = h.make_graph([cast,mm],'fixture',
    [h.make_tensor_value_info('x',onnx.TensorProto.FLOAT16,[1,2])],
    [h.make_tensor_value_info('y',onnx.TensorProto.FLOAT16,[1,2])],initializer=[w])
  model = h.make_model(graph,opset_imports=[h.make_opsetid('',20)])
  raw = model.SerializeToString()
  source = tmp_path/'source.onnx'
  source.write_bytes(raw)
  limits = dict(elements=partial.MAX_ELEMENTS,weights=partial.MAX_WEIGHT_ELEMENTS,
                macs=partial.MAX_MACS if eligible else 1,model_bytes=partial.MAX_MODEL_BYTES)
  proc = subprocess.run([sys.executable,'-I','-B','-c',partial.CPU_WORKER,str(source),str(tmp_path),
                         str(len(raw)),hashlib.sha256(raw).hexdigest(),json.dumps(limits)],
                        capture_output=True,text=True,timeout=60)
  diagnostic = json.loads((tmp_path/'candidate-diagnostics.json').read_text())
  assert diagnostic['candidate_count']==1
  assert diagnostic['eligible_candidates']==int(eligible)
  row = diagnostic['candidates'][0]
  assert row['inputs'][1]['source_initializer']=='weight'
  assert row['inputs'][1]['producer']=='Cast'
  assert row['inputs'][1]['dtype']=='FLOAT16'
  if not eligible:
    assert proc.returncode!=0
    assert diagnostic['rejection_counts']['macs_limit']==1
    assert not (tmp_path/'partial.onnx').exists()
    return
  assert proc.returncode==0,proc.stderr
  meta = json.loads(proc.stdout)
  assert partial.valid_reference(meta)
  assert meta['dtype']=='FLOAT16' and meta['weight_producer_indices']==[0]
  sub = onnx.load(tmp_path/'partial.onnx',load_external_data=False)
  assert [n.op_type for n in sub.graph.node]==['Cast','MatMul']
  assert sub.graph.initializer[0].SerializeToString()==w.SerializeToString()
  assert sub.graph.node[0].SerializeToString()==cast.SerializeToString()
  assert source.read_bytes()==raw


@pytest.mark.parametrize('case,expected_ops',[
  ('Gemm',['Gemm']),('Gelu',['Gelu']),('Softmax',['Softmax']),
  ('LayerNormalization',['LayerNormalization']),('connected',['Gemm','Gelu'])])
def test_suite_actual_nodes_and_connected_edge(tmp_path,case,expected_ops):
  onnx = pytest.importorskip('onnx')
  np = pytest.importorskip('numpy')
  h = onnx.helper
  w = onnx.numpy_helper.from_array(np.array([[1.,2.],[3.,4.]],dtype=np.float32),name='w')
  scale = onnx.numpy_helper.from_array(np.ones(2,dtype=np.float32),name='scale')
  nodes = [h.make_node('Gemm',['x','w'],['a']),
           h.make_node('Gelu',['a'],['b']),
           h.make_node('Softmax',['b'],['c'],axis=-1),
           h.make_node('LayerNormalization',['c','scale'],['y'],axis=-1)]
  graph = h.make_graph(nodes,'fixture',
                       [h.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[1,2])],
                       [h.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[1,2])],
                       initializer=[w,scale])
  model = h.make_model(graph,opset_imports=[h.make_opsetid('',20)])
  raw = model.SerializeToString()
  source = tmp_path/'source.onnx'
  source.write_bytes(raw)
  limits = dict(elements=partial.MAX_ELEMENTS,weights=partial.MAX_WEIGHT_ELEMENTS,
                macs=partial.MAX_MACS,model_bytes=partial.MAX_MODEL_BYTES,case=case)
  proc = subprocess.run([sys.executable,'-I','-B','-c',partial.CPU_WORKER,str(source),str(tmp_path),
                         str(len(raw)),hashlib.sha256(raw).hexdigest(),json.dumps(limits)],
                        capture_output=True,text=True,timeout=60,check=True)
  meta = json.loads(proc.stdout)
  assert partial.valid_case(case,meta)
  assert meta['selected_operations']==expected_ops
  sub = onnx.load(tmp_path/'partial.onnx',load_external_data=False)
  assert [n.op_type for n in sub.graph.node]==expected_ops
  for index,n in zip(meta['selected_node_indices'],sub.graph.node,strict=True):
    assert n.SerializeToString()==nodes[index].SerializeToString()
  for tensor in sub.graph.initializer:
    assert tensor.SerializeToString()=={'w':w,'scale':scale}[tensor.name].SerializeToString()
  assert source.read_bytes()==raw
  if case=='connected':
    assert sub.graph.node[0].output[0]==sub.graph.node[1].input[0]
    meta['selected_node_indices']=[0,0]
    assert not partial.valid_case(case,meta)
  assert not partial.case_passed(case,{'partial_reference':meta})


def test_suite_gate_missing_receipt():
  assert not partial.single_ready({})
  assert not partial.single_ready({'state':'partial_node_parity_passed'})
