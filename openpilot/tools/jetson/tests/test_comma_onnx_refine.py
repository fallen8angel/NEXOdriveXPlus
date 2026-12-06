import copy

import pytest

from openpilot.tools.jetson import comma_onnx_resident as r
from openpilot.tools.jetson import comma_onnx_propagation as q
from openpilot.tools.jetson import comma_onnx_refine as f


def test_worker_construction():
  compile(f.CPU_WORKER,'<refine-cpu>','exec')
  compile(f.GPU_WORKER,'<refine-gpu>','exec')
  assert "full_binary16_sigmoid" in f.CPU_WORKER
  assert "split_gemm_rounding" in f.CPU_WORKER
  assert "idx=x.bitcast" in f.GPU_WORKER
  assert "state=execute_diagnostic(feeds,profile)" in f.GPU_WORKER
  assert f.RECEIPT not in (r.RECEIPT,r.EXPANDED_RECEIPT,q.RECEIPT)
  assert not f.prior_ready({})
  assert not f.prior_ready(dict(state='propagation_diagnosed',diagnostic_complete=True))


def manifest():
  gemms={str(i):f'split-gemm-{i}.onnx' for i in f.GEMMS}
  return dict(gemms=gemms,sigmoid_finite_encodings=63488,
              sigmoid_fixture_mismatch={pattern:{'193':0,'198':0} for pattern in r.PATTERNS},
              files={name:dict(nbytes=131072 if name.endswith('.f16') else 2048,sha256='a'*64)
                     for name in ('sigmoid-binary16.f16',*gemms.values())})


def test_manifest_budget_and_domain():
  m=manifest()
  assert f.valid_refine_manifest(m)
  for key,value in [('sigmoid_finite_encodings',512),('gemms',{})]:
    bad=copy.deepcopy(m)
    bad[key]=value
    assert not f.valid_refine_manifest(bad)
  bad=copy.deepcopy(m)
  bad['files']['sigmoid-binary16.f16']['nbytes']=65536
  assert not f.valid_refine_manifest(bad)
  bad=copy.deepcopy(m)
  bad['files']['split-gemm-195.onnx']['nbytes']=f.FILE_LIMIT
  assert not f.valid_refine_manifest(bad)
  bad=copy.deepcopy(m)
  bad['sigmoid_fixture_mismatch']['original']['193']=-1
  assert not f.valid_refine_manifest(bad)


def test_no_candidate_without_complete_report():
  with pytest.raises(ValueError):
    f.candidates({}, {}, {}, manifest(), {})
  with pytest.raises(ValueError):
    f.candidates({}, {}, {}, {}, {})


def test_lut_mismatch_cannot_admit_candidate(monkeypatch):
  reports={name:{} for name in f.PROFILES}
  monkeypatch.setattr(f,'validate',lambda *args:reports)
  monkeypatch.setattr(r,'passed',lambda *args:True)
  m=manifest()
  assert f.candidates({}, {}, {}, m, {})==list(f.PROFILES)
  m['sigmoid_fixture_mismatch']['varied']['198']=1
  assert f.candidates({}, {}, {}, m, {})==['wide_prefix']


def test_v2_worker_construction_and_profile_scope():
  compile(f.GPU_WORKER_V2,'<refine-v2-gpu>','exec')
  assert "for profile in "+repr(f.V2_PROFILES)+":" in f.GPU_WORKER_V2
  assert "variants="+repr(f.V2_PROFILES) in f.GPU_WORKER_V2
  assert "elif i in split_gemms:" in f.GPU_WORKER_V2
  assert "elif profile!='sigmoid_lut_split_gemm' and i==206:" in f.GPU_WORKER_V2
  assert "state=execute_diagnostic(feeds,profile)" in f.GPU_WORKER_V2
  assert "values={out:norm512_fp32(args[0],*w512" in f.GPU_WORKER_V2
  assert f.V2_RECEIPT not in (r.RECEIPT,r.EXPANDED_RECEIPT,q.RECEIPT,f.RECEIPT)
  assert not f.v2_ready({})
  assert not f.v2_ready(dict(state='prefix_refinement_diagnosed',diagnostic_complete=True))


def test_v2_all_candidates_require_exact_sigmoid_reference(monkeypatch):
  reports={name:{} for name in f.V2_PROFILES}
  monkeypatch.setattr(f,'validate',lambda *args:reports)
  monkeypatch.setattr(r,'passed',lambda *args:True)
  m=manifest()
  assert f.candidates({}, {}, {}, m, {}, f.V2_PROFILES)==list(f.V2_PROFILES)
  m['sigmoid_fixture_mismatch']['varied']['198']=1
  assert f.candidates({}, {}, {}, m, {}, f.V2_PROFILES)==[]
