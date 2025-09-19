import gymnasium as gym
import numpy as np
import torch.nn as nn
from stable_baselines3.common.noise import NormalActionNoise

from serl_sprl.benchmarking.base import Experiment
from serl_sprl.benchmarking.environments import EnvCreatorFactory
from serl_sprl.envs.pendulum.pendulum import PendulumEnvConfig, PendulumProjConfig
from serl_sprl.sb3_contrib.algorithm_configs import TD3Config, TD3Hyperparameters


def main(penalty_factor: float):
    env_config = PendulumEnvConfig(randomize_env=True)
    proj_config = PendulumProjConfig()
    proj_config.penalty_factor = penalty_factor
    if not (env_config.id in gym.envs.registry.keys()):
        from gymnasium.envs.registration import register

        register(id=env_config.id, entry_point="serl_sprl.envs.pendulum:SimplePendulumEnv")

    algorithm_config = TD3Config(
        hyperparams=TD3Hyperparameters(
            learning_rate=0.004903576673457052,
            buffer_size=10000,
            batch_size=16,
            gamma=0.97,
            action_noise=NormalActionNoise(mean=np.zeros(1), sigma=0.9589708077963088 * np.ones(1)),
        ),
        total_timesteps=100,
        policy_kwargs={"net_arch": [32, 32], "activation_fn": nn.ReLU},
    )
    path = f"SERL/Pendulum/TD3/Penalty/{penalty_factor}"
    env_factory = EnvCreatorFactory(approach="serl", improvement_strategy="penalty", env_id=env_config.id)
    experiment = Experiment(
        env_factory=env_factory,
        env_config=env_config,
        algorithm_config=algorithm_config,
        proj_config=proj_config,
        seeds=[1, 3, 4, 5, 6, 8, 10],
        tag=path,
    )  # the seeds are legacy code from previous experiments
    experiment.run_training(tags=["SERL", "Pendulum", "TD3", "Penalty"])
    experiment.run_evaluation()


if __name__ == "__main__":
    penalty_factors = [0.1, 0.5, 1.0, 2.0]
    for penalty_factor in penalty_factors:
        main(penalty_factor)
