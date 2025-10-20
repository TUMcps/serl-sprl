import ast

import numpy as np
import torch.nn as nn

from serl_sprl.sb3_contrib.algorithm_configs import (
    A2CDiffProjHyperparameters,
    A2CHyperparameters,
    SACDiffProjHyperparameters,
    SACHyperparameters,
    TD3DiffProjHyperparameters,
    TD3Hyperparameters,
)
from serl_sprl.sb3_contrib.noise import LinearNormalActionNoise


def parse_seeds(seeds_str):
    """Parse seeds argument from string to list of integers."""
    try:
        # Try to evaluate as a literal (e.g., "[1,2,3]" or "7")
        result = ast.literal_eval(seeds_str)

        # If it's a single integer, wrap it in a list
        if isinstance(result, int):
            return [result]
        elif isinstance(result, list):
            return result
        else:
            raise ValueError(f"Invalid seeds format: {seeds_str}")

    except (ValueError, SyntaxError):
        # If that fails, try splitting by comma (e.g., "1,2,3")
        try:
            return [int(s.strip()) for s in seeds_str.split(",")]
        except ValueError:
            raise ValueError(f"Invalid seeds format: {seeds_str}. Use '[1,2,3]', '1,2,3', or '7'")


def get_num_total_timesteps():
    return 100000


def get_seeds_td3():
    return [1, 2, 3, 4, 5, 6, 7]


def get_seeds_sac():
    return [1, 2, 3, 4, 5, 6, 7]


def get_seeds_a2c():
    return [1, 2, 3, 4, 5, 6, 7]


def get_policy_kwargs_td3():
    return {"net_arch": [128, 128], "activation_fn": nn.ReLU}


def get_policy_kwargs_sac():
    return {"net_arch": [128, 128], "activation_fn": nn.ReLU}


def get_policy_kwargs_a2c():
    return {
        "net_arch": [128, 128],
        "activation_fn": nn.ReLU,
        "log_std_init": -1.3246809976537608,
        "squash_output": True,
    }


def get_hyperparams_td3():
    total_training_timesteps = get_num_total_timesteps()
    noise_steps = total_training_timesteps - 0.1 * total_training_timesteps
    return TD3Hyperparameters(
        learning_rate=6.977432576017618e-06,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        action_noise=LinearNormalActionNoise(
            mean=np.zeros((2,)), sigma=0.5663922751191994 * np.ones((2,)), max_steps=noise_steps
        ),
    )


def get_hyperparams_sac():
    return SACHyperparameters(
        learning_rate=6.977432576017618e-06,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
    )


def get_hyperparams_sac_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    return SACDiffProjHyperparameters(
        learning_rate=6.977432576017618e-06,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )


def get_hyperparams_td3_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    total_training_timesteps = get_num_total_timesteps()
    noise_steps = total_training_timesteps - 0.1 * total_training_timesteps
    return TD3DiffProjHyperparameters(
        learning_rate=6.977432576017618e-06,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        action_noise=LinearNormalActionNoise(
            mean=np.zeros((2,)), sigma=0.5663922751191994 * np.ones((2,)), max_steps=noise_steps
        ),
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )


def get_hyperparams_a2c():
    return A2CHyperparameters(
        learning_rate=5.627932047415171e-05,
        ent_coef=0.0,
        max_grad_norm=0.5,
        n_steps=15,
        gae_lambda=0.9,
        vf_coef=0.4,
        gamma=0.9,
    )


def get_hyperparams_a2c_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    return A2CDiffProjHyperparameters(
        learning_rate=5.627932047415171e-05,
        ent_coef=0.0,
        max_grad_norm=0.5,
        n_steps=15,
        gae_lambda=0.9,
        vf_coef=0.4,
        gamma=0.9,
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )
