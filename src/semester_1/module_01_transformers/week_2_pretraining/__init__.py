"""Week 2: Pre-training, Alignment & the LLM Training Pipeline.

This module implements the mathematical foundations of the three-stage
LLM training pipeline and modern alignment methods — all from scratch
in NumPy.

Modules:
    pretraining: Cross-entropy loss, perplexity, LR schedules, compute estimation
    sft: Supervised fine-tuning with masked response-only loss
    reward_model: Bradley-Terry preference model, reward training, reward hacking
    rlhf: KL divergence, PPO clipped objective, RLHF reward with KL penalty
    dpo: Direct Preference Optimization loss, implicit reward, gradient analysis
    constitutional: Constitutional AI critique-revision loop, RLAIF preferences
    visualization: Plotting utilities for lecture and lab use
"""

from src.semester_1.module_01_transformers.week_2_pretraining.constitutional import (
    compare_alignment_methods,
    constitutional_ai_loop,
    generate_rlaif_preferences,
    init_principles,
)
from src.semester_1.module_01_transformers.week_2_pretraining.dpo import (
    compare_dpo_rlhf_equivalence,
    dpo_implicit_reward,
    dpo_loss,
    evaluate_dpo,
    simulate_dpo_training,
)
from src.semester_1.module_01_transformers.week_2_pretraining.pretraining import (
    chinchilla_optimal,
    compare_known_models,
    cross_entropy_loss,
    estimate_gpu_hours,
    estimate_training_flops,
    log_probs_from_logits,
    perplexity,
    warmup_cosine_schedule,
)
from src.semester_1.module_01_transformers.week_2_pretraining.reward_model import (
    bradley_terry_probability,
    compute_reward,
    demonstrate_reward_hacking,
    reward_model_loss,
    train_reward_model,
)
from src.semester_1.module_01_transformers.week_2_pretraining.rlhf import (
    demonstrate_kl_penalty_effect,
    kl_divergence_categorical,
    kl_divergence_from_logprobs,
    ppo_clipped_objective,
    rlhf_reward,
    simulate_rlhf_step,
)
from src.semester_1.module_01_transformers.week_2_pretraining.sft import (
    InstructionExample,
    SFTBatch,
    build_sft_sequence,
    prepare_sft_batch,
    sft_loss,
    sft_token_accuracy,
    simulate_sft_training,
)
from src.semester_1.module_01_transformers.week_2_pretraining.visualization import (
    plot_alignment_comparison,
    plot_dpo_loss_landscape,
    plot_kl_penalty_tradeoff,
    plot_lr_schedule,
    plot_reward_distribution,
    plot_reward_hacking,
    plot_training_curves,
)

__all__ = [
    "InstructionExample",
    "SFTBatch",
    "bradley_terry_probability",
    "build_sft_sequence",
    "chinchilla_optimal",
    "compare_alignment_methods",
    "compare_dpo_rlhf_equivalence",
    "compare_known_models",
    "compute_reward",
    "constitutional_ai_loop",
    "cross_entropy_loss",
    "demonstrate_kl_penalty_effect",
    "demonstrate_reward_hacking",
    "dpo_implicit_reward",
    "dpo_loss",
    "estimate_gpu_hours",
    "estimate_training_flops",
    "evaluate_dpo",
    "generate_rlaif_preferences",
    "init_principles",
    "kl_divergence_categorical",
    "kl_divergence_from_logprobs",
    "log_probs_from_logits",
    "perplexity",
    "plot_alignment_comparison",
    "plot_dpo_loss_landscape",
    "plot_kl_penalty_tradeoff",
    "plot_lr_schedule",
    "plot_reward_distribution",
    "plot_reward_hacking",
    "plot_training_curves",
    "ppo_clipped_objective",
    "prepare_sft_batch",
    "reward_model_loss",
    "rlhf_reward",
    "sft_loss",
    "sft_token_accuracy",
    "simulate_dpo_training",
    "simulate_rlhf_step",
    "simulate_sft_training",
    "train_reward_model",
    "warmup_cosine_schedule",
]
