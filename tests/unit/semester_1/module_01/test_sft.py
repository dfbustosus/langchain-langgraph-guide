"""Tests for supervised fine-tuning utilities."""

from __future__ import annotations

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_2_pretraining.sft import (
    InstructionExample,
    SFTBatch,
    build_sft_sequence,
    prepare_sft_batch,
    sft_loss,
    sft_token_accuracy,
    simulate_sft_training,
)


class TestBuildSFTSequence:
    """Sequence construction for masked instruction tuning."""

    def test_masks_only_response_targets(self) -> None:
        input_ids, target_ids, mask = build_sft_sequence(
            np.array([10, 11, 12]),
            np.array([20, 21]),
        )
        np.testing.assert_array_equal(input_ids, np.array([10, 11, 12, 20]))
        np.testing.assert_array_equal(target_ids, np.array([11, 12, 20, 21]))
        np.testing.assert_array_equal(mask, np.array([False, False, True, True]))

    def test_eos_is_supervised(self) -> None:
        _, target_ids, mask = build_sft_sequence(
            np.array([1, 2]),
            np.array([3]),
            eos_token_id=99,
        )
        np.testing.assert_array_equal(target_ids, np.array([2, 3, 99]))
        np.testing.assert_array_equal(mask, np.array([False, True, True]))

    def test_empty_prompt_rejected(self) -> None:
        with pytest.raises(ValueError, match="prompt_tokens"):
            build_sft_sequence(np.array([]), np.array([1]))

    def test_empty_response_rejected(self) -> None:
        with pytest.raises(ValueError, match="response_tokens"):
            build_sft_sequence(np.array([1]), np.array([]))


class TestPrepareSFTBatch:
    """Batch preparation and padding."""

    def test_returns_batch_object(self) -> None:
        batch = prepare_sft_batch(
            [
                InstructionExample(np.array([1, 2]), np.array([3])),
                InstructionExample(np.array([4, 5, 6]), np.array([7, 8])),
            ],
            pad_token_id=-1,
        )
        assert isinstance(batch, SFTBatch)
        assert batch.input_ids.shape == (2, 4)

    def test_padding_positions_not_active(self) -> None:
        batch = prepare_sft_batch(
            [
                InstructionExample(np.array([1, 2]), np.array([3])),
                InstructionExample(np.array([4, 5, 6]), np.array([7, 8])),
            ],
            pad_token_id=-1,
        )
        assert not batch.attention_mask[0, -1]
        assert not batch.response_mask[0, -1]


class TestSFTLoss:
    """Masked cross-entropy over response tokens."""

    def test_perfect_predictions_give_near_zero_loss(self) -> None:
        targets = np.array([1, 2, 3])
        mask = np.array([False, True, True])
        logits = np.full((3, 5), -100.0)
        logits[1, 2] = 100.0
        logits[2, 3] = 100.0
        loss = sft_loss(logits, targets, mask)
        assert loss < 1e-10

    def test_prompt_positions_do_not_affect_loss(self) -> None:
        targets = np.array([1, 2, 3])
        mask = np.array([False, True, True])
        logits_a = np.zeros((3, 4))
        logits_b = logits_a.copy()
        logits_b[0] = np.array([100.0, -100.0, -100.0, -100.0])
        loss_a = sft_loss(logits_a, targets, mask)
        loss_b = sft_loss(logits_b, targets, mask)
        assert loss_a == pytest.approx(loss_b)

    def test_requires_active_response_tokens(self) -> None:
        with pytest.raises(ValueError, match="response token"):
            sft_loss(np.zeros((2, 4)), np.array([0, 1]), np.array([False, False]))


class TestSFTTokenAccuracy:
    """Accuracy computed on supervised positions only."""

    def test_response_only_accuracy(self) -> None:
        logits = np.array(
            [
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0],
            ]
        )
        targets = np.array([2, 1, 2])
        mask = np.array([False, True, True])
        acc = sft_token_accuracy(logits, targets, mask)
        assert acc == pytest.approx(1.0)


class TestSimulateSFTTraining:
    """Synthetic instruction-following training should improve."""

    def test_loss_decreases_and_accuracy_improves(self) -> None:
        history = simulate_sft_training(num_steps=40, rng=np.random.default_rng(0))
        assert history["loss"][-1] < history["loss"][0]
        assert history["accuracy"][-1] > history["accuracy"][0]
