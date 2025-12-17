import sys
from pathlib import Path

# Add project root to Python path (must be before other imports)
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from benchmarks.pendulum import common
import gymnasium as gym

from serl_sprl.benchmarking.base import Experiment
from serl_sprl.benchmarking.environments import EnvCreatorFactory
from serl_sprl.envs.pendulum.pendulum import PendulumEnvConfig, PendulumProjConfig
from serl_sprl.sb3_contrib.algorithm_configs import PPODiffProjConfig


def main(penalty_factor: float):
    env_config = PendulumEnvConfig(randomize_env=True)
    proj_config = PendulumProjConfig()

    if not (env_config.id in gym.envs.registry.keys()):
        from gymnasium.envs.registration import register

        register(id=env_config.id, entry_point="serl_sprl.envs.pendulum:SimplePendulumEnv")

    algorithm_config = PPODiffProjConfig(
        hyperparams=common.get_hyperparams_ppo_diff_proj(
            use_penalty_critic=True, use_per_sample_loss=False, penalty_factor=penalty_factor
        ),
        total_timesteps=common.get_num_total_timesteps(),
        policy_kwargs=common.get_policy_kwargs_ppo(),
    )
    path = f"SPRL/Pendulum/PPO/PenaltyCritic/{penalty_factor}"
    env_factory = EnvCreatorFactory(approach="sprl", improvement_strategy="penalty_critic", env_id=env_config.id)
    experiment = Experiment(
        env_factory=env_factory,
        env_config=env_config,
        algorithm_config=algorithm_config,
        proj_config=proj_config,
        seeds=common.get_seeds_ppo(),
        tag=path,
    )  # the seeds are legacy code from previous experiments
    experiment.run_training(tags=["SPRL", "Pendulum", "PPO", "PenaltyCritic"])
    experiment.run_evaluation()


if __name__ == "__main__":
    penalty_factors = [0.1, 0.5, 1.0, 2.0]
    for penalty_factor in penalty_factors:
        main(penalty_factor)
