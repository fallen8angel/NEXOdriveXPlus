"""Single-graph export must retain the FE file, interface and numerical checks."""
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest

from openpilot.tools.jetson import fe_gelu, onnx_inputs, prepare_engine
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA

MODEL = Path(__file__).resolve().parents[4] / prepare_engine.MODEL


def test_export_checks_files_and_compares_only_image_prefixes(tmp_path, monkeypatch):
  checks, heads = [], []
  check = onnx.checker.check_model
  verify = onnx_inputs._verify_prefixes

  def observe_check(path, *, full_check):
    assert isinstance(path, str) and full_check is True
    checks.append(Path(path))
    check(path, full_check=full_check)

  def observe_heads(before, after):
    for prefix in (before, after):
      assert not prefix.graph.initializer
      assert {vi.name for vi in prefix.graph.input} == set(onnx_inputs.IMAGES)
    assert all(v.type.tensor_type.elem_type == onnx.TensorProto.UINT8 for v in before.graph.input)
    assert all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for v in after.graph.input)
    verify(before, after)
    heads.append(True)

  monkeypatch.setattr(onnx_inputs, 'copy', SimpleNamespace(deepcopy=lambda _: pytest.fail('full graph copy')))
  monkeypatch.setattr(onnx.checker, 'check_model', observe_check)
  monkeypatch.setattr(onnx_inputs, '_verify_prefixes', observe_heads)
  trial = fe_gelu.export(MODEL, tmp_path/'models')
  assert checks == [MODEL, Path(trial['onnx'])] and heads == [True]
  assert prepare_engine.digest(MODEL) == MODEL_SHA
  assert prepare_engine.digest(trial['onnx']) == fe_gelu.CANDIDATE


def test_reordered_images_stop_before_export(tmp_path, monkeypatch):
  apply = onnx_inputs._apply_plan
  def swap(model, raw, casts):
    apply(model, raw, casts)
    first, second = (model.graph.node[i] for i in casts)
    first.input[0], second.input[0] = second.input[0], first.input[0]

  monkeypatch.setattr(onnx_inputs, '_apply_plan', swap)
  with pytest.raises(ValueError, match='image head numerical parity'):
    fe_gelu.export(MODEL, tmp_path/'models')
  assert not list((tmp_path/'models').iterdir())
  assert prepare_engine.digest(MODEL) == MODEL_SHA
