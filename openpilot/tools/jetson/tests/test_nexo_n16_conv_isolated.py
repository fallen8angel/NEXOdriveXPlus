import numpy as np
import pytest

from openpilot.tools.jetson.nexo_n16_conv_isolated import (
  conv_accumulation_attribution,
  independent_conv,
)


def test_sampled_conv_attribution_distinguishes_fp16_and_fp32_accumulation():
  # A deterministic cancellation case: FP16 accumulation rounds 2048 + 1
  # back to 2048, while FP32 accumulation retains the unit contribution.
  x = np.array([[[[2048.0, 1.0, -2048.0, 1.0]]]], dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  observed_cpu_fp16 = np.array([[[[1.0]]]], dtype=np.float16)

  result = conv_accumulation_attribution(
    x, weight, bias, observed_cpu_fp16, oracle, sample_limit=8)

  candidates = result["candidate_outputs"]
  assert candidates["fp32_fma_to_fp16"].tolist() == [2.0]
  assert candidates["fp16_fma"].tolist() == [1.0]
  assert candidates["fp16_separate"].tolist() == [1.0]

  report = result["report"]
  assert report["sample_count"] == 1
  assert report["closest_candidate_to_cpu_fp16"] in ("fp16_fma", "fp16_separate")
  assert report["candidate_metrics"]["fp16_fma"]["vs_cpu_fp16"]["max_abs_error"] == 0.0
  assert report["candidate_metrics"]["fp32_fma_to_fp16"]["vs_cpu_fp16"]["max_abs_error"] == 1.0
  assert report["fp64_fsum_vs_independent_oracle"]["max_abs_error"] == 0.0
  assert report["kernel_precision_identified"] is False
  assert report["actual_kernel_precision_measured"] is False
  assert report["production_activation_allowed"] is False


@pytest.mark.parametrize("sample_limit", [True, 1, 257, 1.5])
def test_sampled_conv_attribution_rejects_unbounded_sample_limits(sample_limit):
  x = np.ones((1, 1, 1, 4), dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  observed = oracle.astype(np.float16)

  with pytest.raises(ValueError, match="bounded sample profile"):
    conv_accumulation_attribution(
      x, weight, bias, observed, oracle, sample_limit=sample_limit)


def test_sampled_conv_attribution_rejects_non_fp16_observed_output():
  x = np.ones((1, 1, 1, 4), dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)

  with pytest.raises(ValueError, match="output geometry or dtype"):
    conv_accumulation_attribution(
      x, weight, bias, oracle.astype(np.float32), oracle, sample_limit=8)


def test_sampled_conv_attribution_reports_half_accumulator_overflow_without_aborting():
  x = np.array([[[[65504.0, 65504.0, -65504.0, -65504.0]]]], dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  observed = np.zeros((1, 1, 1, 1), dtype=np.float16)

  result = conv_accumulation_attribution(
    x, weight, bias, observed, oracle, sample_limit=8)

  report = result["report"]
  assert report["candidate_metrics"]["fp16_fma"]["state"] == "nonfinite_candidate"
  assert report["candidate_metrics"]["fp16_separate"]["state"] == "nonfinite_candidate"
  assert "fp16_fma" in report["candidate_overflow_names"]
  assert report["candidate_metrics"]["fp32_fma_to_fp16"]["state"] == "measured"
  assert report["kernel_precision_identified"] is False
