"""Tests for Mixture of Experts implementation."""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_3_inference.moe import (
    MoEConfig,
    MoEOutput,
    auxiliary_load_balancing_loss,
    init_moe_params,
    moe_forward,
    top_k_gating,
)


class TestTopKGating:
    """Tests for the top-k gating mechanism."""

    def test_returns_correct_shapes(self) -> None:
        rng = np.random.default_rng(42)
        d_model, num_experts, num_tokens, k = 16, 4, 8, 2
        x = rng.normal(0, 1, (num_tokens, d_model))
        gate_w = rng.normal(0, 0.1, (d_model, num_experts))
        experts, weights, probs = top_k_gating(x, gate_w, k)
        assert experts.shape == (num_tokens, k)
        assert weights.shape == (num_tokens, k)
        assert probs.shape == (num_tokens, num_experts)

    def test_weights_sum_to_one(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, (10, 16))
        gate_w = rng.normal(0, 0.1, (16, 4))
        _, weights, _ = top_k_gating(x, gate_w, 2)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-10)

    def test_probabilities_sum_to_one(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, (5, 8))
        gate_w = rng.normal(0, 0.1, (8, 4))
        _, _, probs = top_k_gating(x, gate_w, 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    def test_expert_indices_in_range(self) -> None:
        rng = np.random.default_rng(42)
        num_experts = 6
        x = rng.normal(0, 1, (10, 16))
        gate_w = rng.normal(0, 0.1, (16, num_experts))
        experts, _, _ = top_k_gating(x, gate_w, 2)
        assert np.all(experts >= 0)
        assert np.all(experts < num_experts)

    def test_k_equals_n_experts(self) -> None:
        """k = num_experts should select all experts."""
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, (5, 8))
        gate_w = rng.normal(0, 0.1, (8, 3))
        experts, weights, _ = top_k_gating(x, gate_w, 3)
        # All 3 experts selected for each token
        for i in range(5):
            assert len(set(experts[i])) == 3
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-10)


class TestAuxiliaryLoss:
    """Tests for the load-balancing auxiliary loss."""

    def test_perfect_balance_is_one(self) -> None:
        """When routing is perfectly uniform, L_aux = N * (1/N)*(1/N) * N = 1."""
        num_experts = 4
        num_tokens = 100
        # Route tokens perfectly evenly
        experts = np.tile(np.arange(num_experts), num_tokens // num_experts).reshape(-1, 1)
        # Uniform probabilities
        probs = np.full((num_tokens, num_experts), 1.0 / num_experts)
        loss = auxiliary_load_balancing_loss(experts, probs, num_experts)
        np.testing.assert_allclose(loss, 1.0, atol=0.1)

    def test_imbalanced_routing_higher_loss(self) -> None:
        """Routing all tokens to one expert should give higher loss."""
        num_experts = 4
        num_tokens = 100
        # All to expert 0
        experts_imbalanced = np.zeros((num_tokens, 1), dtype=np.intp)
        probs_imbalanced = np.zeros((num_tokens, num_experts))
        probs_imbalanced[:, 0] = 1.0

        # Balanced
        tile = np.tile(np.arange(num_experts), num_tokens // num_experts)
        experts_balanced = tile.reshape(-1, 1)
        probs_balanced = np.full((num_tokens, num_experts), 1.0 / num_experts)

        loss_imb = auxiliary_load_balancing_loss(experts_imbalanced, probs_imbalanced, num_experts)
        loss_bal = auxiliary_load_balancing_loss(experts_balanced, probs_balanced, num_experts)
        assert loss_imb > loss_bal


class TestMoEForward:
    """Tests for the full MoE forward pass."""

    @pytest.fixture()
    def config(self) -> MoEConfig:
        return MoEConfig(num_experts=4, top_k=2, d_model=16, d_ff=32)

    @pytest.fixture()
    def params(self, config: MoEConfig) -> object:
        return init_moe_params(config, rng=np.random.default_rng(42))

    def test_output_shape(self, config: MoEConfig, params: object) -> None:
        x = np.random.default_rng(0).normal(0, 1, (8, config.d_model))
        result = moe_forward(x, params, config)  # type: ignore[arg-type]
        assert result.output.shape == x.shape

    def test_returns_moe_output(self, config: MoEConfig, params: object) -> None:
        x = np.random.default_rng(0).normal(0, 1, (8, config.d_model))
        result = moe_forward(x, params, config)  # type: ignore[arg-type]
        assert isinstance(result, MoEOutput)

    def test_expert_utilization_sums_to_one(self, config: MoEConfig, params: object) -> None:
        x = np.random.default_rng(0).normal(0, 1, (20, config.d_model))
        result = moe_forward(x, params, config)  # type: ignore[arg-type]
        np.testing.assert_allclose(result.expert_utilization.sum(), 1.0, atol=1e-10)

    def test_aux_loss_non_negative(self, config: MoEConfig, params: object) -> None:
        x = np.random.default_rng(0).normal(0, 1, (10, config.d_model))
        result = moe_forward(x, params, config)  # type: ignore[arg-type]
        assert result.aux_loss >= 0

    def test_different_inputs_different_outputs(self, config: MoEConfig, params: object) -> None:
        rng = np.random.default_rng(42)
        x1 = rng.normal(0, 1, (5, config.d_model))
        x2 = rng.normal(0, 1, (5, config.d_model))
        r1 = moe_forward(x1, params, config)  # type: ignore[arg-type]
        r2 = moe_forward(x2, params, config)  # type: ignore[arg-type]
        assert not np.allclose(r1.output, r2.output)


class TestInitMoEParams:
    """Tests for parameter initialization."""

    def test_correct_number_of_experts(self) -> None:
        config = MoEConfig(num_experts=8, top_k=2, d_model=32, d_ff=64)
        params = init_moe_params(config)
        assert len(params.experts) == 8

    def test_gate_shape(self) -> None:
        config = MoEConfig(num_experts=4, top_k=1, d_model=16, d_ff=32)
        params = init_moe_params(config)
        assert params.gate_weights.shape == (16, 4)

    def test_expert_weight_shapes(self) -> None:
        config = MoEConfig(num_experts=2, top_k=1, d_model=8, d_ff=16)
        params = init_moe_params(config)
        for expert in params.experts:
            assert expert.w1.shape == (8, 16)
            assert expert.b1.shape == (16,)
            assert expert.w2.shape == (16, 8)
            assert expert.b2.shape == (8,)
