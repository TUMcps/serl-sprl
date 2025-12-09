import common
import gymnasium as gym

from serl_sprl.benchmarking.base import Experiment
from serl_sprl.benchmarking.environments import EnvCreatorFactory
from serl_sprl.envs.energy_management_system.ems import EMSEnvConfig, EMSProjConfig
from serl_sprl.sb3_contrib.algorithm_configs import A2CDiffProjConfig


def main():
    env_config = EMSEnvConfig(randomize_env=True)
    proj_config = EMSProjConfig()

    if not (env_config.id in gym.envs.registry.keys()):
        from gymnasium.envs.registration import register

        register(id=env_config.id, entry_point="serl_sprl.envs.energy_management_system.ems:EnergyManagementSystemEnv")

    hyperparams_a2c_diff_proj = common.get_hyperparams_a2c_diff_proj(
        use_penalty_critic=False, use_per_sample_loss=False, penalty_factor=0.0
    )
    hyperparams_a2c_diff_proj.use_sde = False
    algorithm_config = A2CDiffProjConfig(
        hyperparams=common.get_hyperparams_a2c_diff_proj(
            use_penalty_critic=False, use_per_sample_loss=False, penalty_factor=0.0
        ),
        total_timesteps=common.get_num_total_timesteps(),
        policy_kwargs=common.get_policy_kwargs_a2c(),
    )
    path = "SPRL/EMS/A2C/Vanilla"
    env_factory = EnvCreatorFactory(approach="sprl", improvement_strategy="none", env_id=env_config.id)
    experiment = Experiment(
        env_factory=env_factory,
        env_config=env_config,
        algorithm_config=algorithm_config,
        proj_config=proj_config,
        seeds=common.get_seeds_a2c(),
        tag=path,
    )
    experiment.run_training(tags=["SPRL", "EMS", "A2C", "Vanilla"])
    experiment.run_evaluation()


if __name__ == "__main__":
    main()
