import gymnasium as gym
import numpy as np
import torch.nn as nn

from serl_sprl.benchmarking.base import Experiment
from serl_sprl.benchmarking.environments import EnvCreatorFactory
from serl_sprl.envs.configs import BaseProjectionConfig
from serl_sprl.envs.seeker.seeker_point_mass import SeekerEnvConfig
from serl_sprl.sb3_contrib.algorithm_configs import TD3Config, TD3Hyperparameters
from serl_sprl.sb3_contrib.noise import LinearNormalActionNoise


def main(penalty_factor: float):
    total_training_timesteps = 100
    noise_steps = total_training_timesteps - 0.1 * total_training_timesteps
    env_config = SeekerEnvConfig(randomize_env=True)
    proj_config = BaseProjectionConfig()
    proj_config.penalty_factor = penalty_factor
    if not (env_config.id in gym.envs.registry.keys()):
        from gymnasium.envs.registration import register

        register(id=env_config.id, entry_point="serl_sprl.envs.seeker:SeekerEnvPointMass")

    algorithm_config = TD3Config(
        hyperparams=TD3Hyperparameters(
            learning_rate=6.977432576017618e-06,
            buffer_size=10000,
            batch_size=16,
            gamma=0.97,
            action_noise=LinearNormalActionNoise(
                mean=np.zeros((2,)), sigma=0.5663922751191994 * np.ones((2,)), max_steps=noise_steps
            ),
        ),
        total_timesteps=total_training_timesteps,
        policy_kwargs={"net_arch": [128, 128], "activation_fn": nn.ReLU},
    )
    path = f"SERL/Seeker/TD3/Penalty/{penalty_factor}"
    env_factory = EnvCreatorFactory(approach="serl", improvement_strategy="penalty", env_id=env_config.id)
    experiment = Experiment(
        env_factory=env_factory,
        env_config=env_config,
        algorithm_config=algorithm_config,
        proj_config=proj_config,
        seeds=[1, 2, 3, 4, 5, 6, 7],
        tag=path,
    )
    experiment.run_training(tags=["SERL", "Seeker", "TD3", "Penalty"])
    experiment.run_evaluation()


if __name__ == "__main__":
    penalty_factors = [0.1, 0.5, 1.0, 2.0]
    for penalty_factor in penalty_factors:
        main(penalty_factor)
