import numpy as np
import torch.nn as nn
from stable_baselines3.common.noise import NormalActionNoise

from serl_sprl.sb3_contrib.algorithm_configs import (
    A2CDiffProjHyperparameters,
    A2CHyperparameters,
    SACDiffProjHyperparameters,
    SACHyperparameters,
    TD3DiffProjHyperparameters,
    TD3Hyperparameters,
)


def get_hyperparams_td3():
    return TD3Hyperparameters(
        learning_rate=0.004903576673457052,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        action_noise=NormalActionNoise(mean=np.zeros(1), sigma=0.9589708077963088 * np.ones(1)),
    )


def get_hyperparams_sac():
    return SACHyperparameters(
        learning_rate=0.004903576673457052,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
    )


def get_seeds_td3():
    # the seeds are legacy code from previous experiments
    return [1, 3, 4, 5, 6, 8, 10]


def get_seeds_sac():
    # the seeds are legacy code from previous experiments
    return [1, 3, 4, 5, 6, 8, 10]


def get_seeds_a2c():
    # the seeds are legacy code from previous experiments
    return [1, 2, 3, 4, 6, 8, 10]


def get_num_total_timesteps():
    return 10000


def get_policy_kwargs_td3():
    return {"net_arch": [32, 32], "activation_fn": nn.ReLU}


def get_policy_kwargs_sac():
    return {"net_arch": [32, 32], "activation_fn": nn.ReLU}


def get_policy_kwargs_a2c():
    return {"net_arch": [32, 32], "activation_fn": nn.ReLU, "log_std_init": -2.4045965676917342, "squash_output": True}


def get_hyperparams_a2c():
    return A2CHyperparameters(
        learning_rate=0.0027687411546956824,
        ent_coef=0.0,
        max_grad_norm=0.5,
        n_steps=8,
        gae_lambda=0.9,
        vf_coef=0.5,
        gamma=0.99,
    )


def get_hyperparams_td3_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    return TD3DiffProjHyperparameters(
        learning_rate=0.004903576673457052,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        action_noise=NormalActionNoise(mean=np.zeros(1), sigma=0.9589708077963088 * np.ones(1)),
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )


def get_hyperparams_sac_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    return SACDiffProjHyperparameters(
        learning_rate=0.004903576673457052,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )


def get_hyperparams_a2c_diff_proj(use_penalty_critic: bool, use_per_sample_loss: bool, penalty_factor: float):
    return A2CDiffProjHyperparameters(
        learning_rate=0.0027687411546956824,
        ent_coef=0.0,
        max_grad_norm=0.5,
        n_steps=8,
        gae_lambda=0.9,
        vf_coef=0.5,
        gamma=0.99,
        use_penalty_critic=use_penalty_critic,
        use_per_sample_loss=use_per_sample_loss,
        penalty_factor=penalty_factor,
    )
