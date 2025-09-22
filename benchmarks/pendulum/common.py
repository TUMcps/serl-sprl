import numpy as np
import torch.nn as nn
from stable_baselines3.common.noise import NormalActionNoise

from serl_sprl.sb3_contrib.algorithm_configs import TD3Hyperparameters


def get_hyperparams_td3():
    return TD3Hyperparameters(
        learning_rate=0.004903576673457052,
        buffer_size=10000,
        batch_size=16,
        gamma=0.97,
        action_noise=NormalActionNoise(mean=np.zeros(1), sigma=0.9589708077963088 * np.ones(1)),
    )


def get_policy_kwargs():
    return {"net_arch": [32, 32], "activation_fn": nn.ReLU}
