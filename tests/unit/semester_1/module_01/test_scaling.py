"""Tests for scaling law implementations."""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_3_inference.scaling import (
    ChinchillaCoefficients,
    ComputeOptimalAllocation,
    KaplanCoefficients,
    chinchilla_scaling_law,
    compare_scaling_predictions,
    compute_optimal_allocation,
    emergent_ability_curve,
    fit_scaling_law,
    kaplan_scaling_law,
    power_law,
)


class TestPowerLaw:
    """Tests for the general power-law function."""

    def test_basic_value(self) -> None:
        result = power_law(10.0, a=100.0, alpha=1.0)
        np.testing.assert_allclose(float(result), 10.0, rtol=1e-10)

    def test_alpha_zero_is_constant(self) -> None:
        vals = power_law(np.array([1.0, 10.0, 100.0]), a=5.0, alpha=0.0)
        np.testing.assert_allclose(vals, 5.0, rtol=1e-10)

    def test_monotonically_decreasing(self) -> None:
        x = np.logspace(6, 12, 20)
        y = power_law(x, a=1e6, alpha=0.076)
        assert np.all(np.diff(y) < 0)

    def test_log_linearity(self) -> None:
        """Power law should be linear in log-log space."""
        x = np.logspace(1, 5, 50)
        y = power_law(x, a=42.0, alpha=0.5)
        log_x = np.log(x)
        log_y = np.log(y)
        coeffs = np.polyfit(log_x, log_y, 1)
        np.testing.assert_allclose(coeffs[0], -0.5, atol=1e-10)


class TestKaplanScaling:
    """Tests for the Kaplan bivariate scaling law."""

    def test_returns_finite(self) -> None:
        loss = kaplan_scaling_law(1e9, 1e11)
        assert np.isfinite(loss)
        assert float(loss) > 0

    def test_loss_decreases_with_params(self) -> None:
        params = np.logspace(8, 12, 10)
        tokens = 1e11
        losses = np.array([float(kaplan_scaling_law(n, tokens)) for n in params])
        assert np.all(np.diff(losses) < 0)

    def test_loss_decreases_with_data(self) -> None:
        params = 1e9
        tokens = np.logspace(9, 13, 10)
        losses = np.array([float(kaplan_scaling_law(params, d)) for d in tokens])
        assert np.all(np.diff(losses) < 0)

    def test_custom_coefficients(self) -> None:
        coeffs = KaplanCoefficients(alpha_n=0.1, alpha_d=0.1, n_c=1e12, d_c=1e12)
        loss = kaplan_scaling_law(1e10, 1e10, coeffs)
        assert float(loss) > 0


class TestChinchillaScaling:
    """Tests for the Chinchilla parametric scaling law."""

    def test_returns_finite(self) -> None:
        loss = chinchilla_scaling_law(1e9, 1e11)
        assert np.isfinite(loss)
        assert float(loss) > 0

    def test_bounded_below_by_irreducible(self) -> None:
        """Loss should approach E (irreducible entropy) for large N, D."""
        coeffs = ChinchillaCoefficients()
        loss = chinchilla_scaling_law(1e15, 1e15, coeffs)
        assert float(loss) > coeffs.e
        assert float(loss) < coeffs.e + 0.1  # Close to irreducible

    def test_loss_decreases_with_scale(self) -> None:
        params = np.logspace(8, 12, 10)
        tokens = np.logspace(10, 14, 10)
        losses = np.array(
            [float(chinchilla_scaling_law(n, d)) for n, d in zip(params, tokens, strict=True)]
        )
        assert np.all(np.diff(losses) < 0)


class TestComputeOptimalAllocation:
    """Tests for compute-optimal N*, D* estimation."""

    def test_returns_correct_type(self) -> None:
        result = compute_optimal_allocation(1e22)
        assert isinstance(result, ComputeOptimalAllocation)
        assert result.compute_budget == 1e22

    def test_budget_consistency(self) -> None:
        """6 * N * D should approximately equal C."""
        result = compute_optimal_allocation(1e22)
        reconstructed_c = 6.0 * result.optimal_params * result.optimal_tokens
        np.testing.assert_allclose(reconstructed_c, 1e22, rtol=0.01)

    def test_larger_budget_larger_model(self) -> None:
        r1 = compute_optimal_allocation(1e20)
        r2 = compute_optimal_allocation(1e23)
        assert r2.optimal_params > r1.optimal_params
        assert r2.optimal_tokens > r1.optimal_tokens
        assert r2.predicted_loss < r1.predicted_loss

    def test_tokens_per_param_reasonable(self) -> None:
        result = compute_optimal_allocation(1e22)
        assert 1 < result.tokens_per_param < 10_000


class TestEmergentAbilities:
    """Tests for the sigmoid emergence model."""

    def test_below_threshold_near_zero(self) -> None:
        score = emergent_ability_curve(18.0, threshold=23.0)
        assert float(score) < 0.01

    def test_above_threshold_near_one(self) -> None:
        score = emergent_ability_curve(28.0, threshold=23.0)
        assert float(score) > 0.99

    def test_at_threshold_is_half(self) -> None:
        score = emergent_ability_curve(23.0, threshold=23.0)
        np.testing.assert_allclose(float(score), 0.5, atol=1e-10)

    def test_monotonically_increasing(self) -> None:
        lc = np.linspace(18, 28, 50)
        scores = emergent_ability_curve(lc)
        assert np.all(np.diff(scores) > 0)

    def test_steepness_controls_transition(self) -> None:
        """Higher steepness = sharper transition."""
        lc = np.linspace(20, 26, 100)
        gentle = emergent_ability_curve(lc, steepness=1.0)
        sharp = emergent_ability_curve(lc, steepness=5.0)
        # Sharp curve should have larger max derivative
        assert np.max(np.diff(sharp)) > np.max(np.diff(gentle))


class TestFitScalingLaw:
    """Tests for power-law fitting."""

    def test_recovers_known_parameters(self) -> None:
        x = np.logspace(6, 12, 50)
        a_true, alpha_true = 1e6, 0.076
        y = a_true * np.power(x, -alpha_true)
        a_fit, alpha_fit = fit_scaling_law(x, y)
        np.testing.assert_allclose(a_fit, a_true, rtol=1e-6)
        np.testing.assert_allclose(alpha_fit, alpha_true, rtol=1e-6)

    def test_raises_on_non_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            fit_scaling_law(np.array([1.0, -2.0]), np.array([1.0, 2.0]))


class TestCompareScalingPredictions:
    """Tests for the comparison utility."""

    def test_returns_correct_length(self) -> None:
        params = np.logspace(8, 12, 5)
        tokens = np.logspace(10, 14, 5)
        results = compare_scaling_predictions(params, tokens)
        assert len(results) == 5

    def test_all_losses_positive(self) -> None:
        params = np.logspace(8, 12, 5)
        tokens = np.logspace(10, 14, 5)
        for r in compare_scaling_predictions(params, tokens):
            assert r.kaplan_loss > 0
            assert r.chinchilla_loss > 0
