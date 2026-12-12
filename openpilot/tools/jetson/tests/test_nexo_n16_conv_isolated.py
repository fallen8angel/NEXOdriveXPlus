import numpy as np
import pytest

from openpilot.tools.jetson.nexo_n16_conv_isolated import (
  bias_rounding_reference,
  channel_error_profile,
  conv_accumulation_attribution,
  gpu_error_cohort_attribution,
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


def test_channel_profile_counts_full_tensor_and_tracks_channel_170():
  ref = np.zeros((1, 256, 2, 2), dtype=np.float64)
  actual = ref.astype(np.float16)
  actual[0, 170] = 1
  actual[0, 12, 0, 0] = -2
  report = channel_error_profile(ref, actual)
  assert report['total_outside_tolerance'] == 5
  assert report['channels_with_failures'] == 2
  assert report['worst_by_max_error'][0] == 12
  assert report['worst_by_failure_count'][0] == 170
  assert report['selected_channels']['170']['outside_tolerance'] == 4
  assert report['selected_channels']['12']['mean_signed_error'] == -0.5
  assert report['production_activation_allowed'] is False


def test_error_sampling_covers_distinct_channels_even_if_one_map_dominates():
  x = np.ones((1, 1, 1, 16), dtype=np.float16)
  weight = np.ones((8, 1, 1, 1), dtype=np.float16)
  bias = np.zeros(8, dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  observed = oracle.astype(np.float16)
  observed[0, 3] += 10
  result = conv_accumulation_attribution(x, weight, bias, observed, oracle, sample_limit=16)
  report = result['report']
  assert report['sample_count'] <= 16
  assert report['error_cohort_distinct_channels'] == 8
  assert report['sample_distinct_channels'] == 8
  assert report['kernel_precision_identified'] is False


@pytest.mark.parametrize('x_values,bias_value,candidate,expected', [
  ([2048., -2048.], 1., 'fp16_bias_first', 0.),
  ([2048., 1., -2048., 1.], 0., 'fp16_reverse_order', 2.),
  ([2048., 1.], -2048., 'fp32_sum_half_then_bias', 0.),
])
def test_distinct_bias_and_reduction_hypotheses(x_values, bias_value, candidate, expected):
  x = np.array(x_values, dtype=np.float16).reshape(1, 1, 1, -1)
  weight = np.ones_like(x)
  bias = np.array([bias_value], dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  report = conv_accumulation_attribution(x, weight, bias, oracle.astype(np.float16), oracle, sample_limit=8)
  assert report['candidate_outputs'][candidate].tolist() == [expected]
  assert report['candidate_outputs'][candidate].tolist() != report['candidate_outputs']['fp16_fma'].tolist() or candidate == 'fp32_sum_half_then_bias'
  assert report['report']['production_activation_allowed'] is False


def test_full_tensor_bias_rounding_reference_distinguishes_placement():
  oracle = np.array([[[[1.0, 2.0]], [[1.0, 2.0]]]], dtype=np.float64)
  bias = np.array([-2048., 0.], dtype=np.float16)
  split = bias_rounding_reference(oracle, bias)
  np.testing.assert_array_equal(split, np.array([[[[0., 2.]], [[1., 2.]]]], dtype=np.float16))
  np.testing.assert_array_equal(oracle, np.array([[[[1., 2.]], [[1., 2.]]]], dtype=np.float64))


def test_bias_rounding_reference_nonfinite_is_not_a_valid_candidate():
  oracle = np.full((1, 1, 1, 1), 65504., dtype=np.float64)
  bias = np.array([-65504.], dtype=np.float16)
  assert bias_rounding_reference(oracle, bias) is None
  with pytest.raises(ValueError, match='bounded Conv bias'):
    bias_rounding_reference(oracle.astype(np.float32), bias)

def test_actual_cpu_bias_ablation_distinguishes_output_rounding(tmp_path):
  pytest.importorskip('onnx')
  pytest.importorskip('onnxruntime')
  from openpilot.tools.jetson.nexo_n16_conv_isolated import measure_cpu_bias
  x = np.array([2048., 1.], dtype=np.float16).reshape(1, 1, 1, 2)
  weight = np.ones_like(x)
  bias = np.array([-2048.], dtype=np.float16)
  observed = independent_conv(x, weight, bias).astype(np.float32)
  report = measure_cpu_bias(tmp_path, x, weight, bias, observed)
  assert report['trace_anchor_exact']
  assert report['candidates']['wide_fused_rounded']['vs_observed_cpu_half']['max_abs_error'] == 0
  assert report['candidates']['wide_omitted_then_bias']['vs_observed_cpu_half']['max_abs_error'] == 0
  assert report['candidates']['wide_omitted_rounded_then_bias']['vs_observed_cpu_half']['max_abs_error'] == 1
  assert report['native_omitted_vs_zero_bias']['max_abs_error'] == 0
  assert not report['actual_kernel_precision_measured']
  assert not report['production_activation_allowed']
  assert not list(tmp_path.rglob('*.plan'))


def test_cpu_bias_ablation_rejects_nonrepresentable_operand(tmp_path):
  from openpilot.tools.jetson.nexo_n16_conv_isolated import measure_cpu_bias
  x = np.array([1.0001], dtype=np.float32).reshape(1, 1, 1, 1)
  weight = np.ones_like(x, dtype=np.float16)
  bias = np.zeros(1, dtype=np.float16)
  with pytest.raises(ValueError, match='exact FP16'):
    measure_cpu_bias(tmp_path, x, weight, bias, x)



def test_gpu_error_cohort_selects_from_gpu_mismatch_and_compares_cpu_on_same_indices():
  x = np.array([[[[2048.0, 1.0, -2048.0, 1.0]]]], dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  cpu = oracle.astype(np.float16)
  gpu = np.array([[[[1.0]]]], dtype=np.float16)

  report = gpu_error_cohort_attribution(x, weight, bias, cpu, gpu, oracle, sample_limit=8)

  assert report['selection_basis'] == 'gpu_fp16_vs_fp64_oracle'
  assert report['sample_count'] == 1
  assert report['sample_indices'] == [0]
  assert report['gpu_vs_cpu_fp16_same_cohort']['max_abs_error'] == 1.0
  assert report['candidate_metrics']['fp16_fma']['vs_gpu_fp16']['max_abs_error'] == 0.0
  assert report['candidate_metrics']['fp16_fma']['vs_cpu_fp16']['max_abs_error'] == 1.0
  assert report['candidate_metrics']['fp32_fma_to_fp16']['vs_gpu_fp16']['max_abs_error'] == 1.0
  assert report['candidate_metrics']['fp32_fma_to_fp16']['vs_cpu_fp16']['max_abs_error'] == 0.0
  assert report['closest_candidate_to_gpu_fp16'] == 'fp16_fma'
  assert report['closest_candidate_to_cpu_fp16_on_gpu_error_cohort'] == 'fp32_fma_to_fp16'
  assert report['kernel_precision_identified'] is False
  assert report['actual_kernel_precision_measured'] is False
  assert report['production_activation_allowed'] is False


def test_gpu_error_cohort_rejects_mismatched_or_non_fp16_baselines():
  x = np.ones((1, 1, 1, 4), dtype=np.float16)
  weight = np.ones((1, 1, 1, 4), dtype=np.float16)
  bias = np.zeros((1,), dtype=np.float16)
  oracle = independent_conv(x, weight, bias)
  gpu = oracle.astype(np.float16)

  with pytest.raises(ValueError, match='matching finite FP16'):
    gpu_error_cohort_attribution(x, weight, bias, gpu.astype(np.float32), gpu, oracle)
