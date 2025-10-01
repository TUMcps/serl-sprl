import os
import pickle

import pandas as pd
from stable_baselines3.common.utils import configure_logger

import wandb
from serl_sprl.benchmarking.environments import EnvCreatorFactory
from serl_sprl.envs.configs import BaseEnvConfig, BaseModel, BaseProjectionConfig
from serl_sprl.sb3_contrib.callbacks import DeploySafetyCallback, TrainSafetyCallback


class Experiment:
    def __init__(
        self,
        env_factory: EnvCreatorFactory,
        env_config: BaseEnvConfig,
        algorithm_config: BaseModel,
        seeds: list,
        tag: str,
        proj_config: BaseProjectionConfig = None,
        device: str = "cpu",
        n_eval_episodes: int = 10,
    ):
        self.custom_config = {
            **proj_config.model_dump(exclude=["safe_control_fn"]),
            **algorithm_config.model_dump(),
            **env_config.model_dump(exclude="safe_region"),
        }
        proj_config = proj_config.model_dump() if proj_config is not None else {}
        algorithm_config = algorithm_config.model_dump()
        proj_config["dtype"] = env_config.dtype  # Ensure dtype consistency
        self.algorithm_config = algorithm_config
        self.env_config = env_config
        self.proj_config = proj_config
        self.n_eval_episodes = n_eval_episodes

        self.env_factory = env_factory
        self.env_creator = self.env_factory.get_env_creator(wrapper_kwargs=proj_config)

        # Use OUTPUT_ROOT instead of os.getcwd()
        output_root = os.environ.get("OUTPUT_ROOT", os.getcwd())
        # Construct paths relative to OUTPUT_ROOT
        self.model_dir = os.path.join(output_root, "models", tag + "/")
        self.tb_log_dir = os.path.join(output_root, "tensorboard", tag)
        self.results_dir = os.path.join(output_root, "results", tag)
        self.seeds = seeds

        self.seeds = seeds
        self.n_runs = len(self.seeds)
        self.device = device
        os.makedirs(self.model_dir, exist_ok=True)

        # Save config as pickle file
        with open(self.model_dir + "config.pkl", "wb") as f:
            pickle.dump(self.custom_config, f)

    def run_training(self, tags: list = None):
        for run, seed in enumerate(self.seeds):
            # initialize environment
            env = self.env_creator.create_env(env_config=self.env_config, num_envs=1, device=self.device)
            # set random seed for safe region if available (for backwards compatibility with old code)
            try:
                env.envs[0].get_wrapper_attr("safe_region").rng = int("1707" + str(seed))
            except AttributeError:
                # we are in the seeker environment
                pass
            # Initialize wandb
            wandb.init(project="serl_sprl", sync_tensorboard=True, tags=tags, name="_".join(tags))
            wandb.run.name = f"{wandb.run.name}_seed_{seed}"
            # If SPRL, we need to pass the safeguard to the policy
            if getattr(self.env_factory, "approach") == "sprl":
                self.algorithm_config["policy_kwargs"]["safeguard"] = env.envs[0].get_wrapper_attr("safeguard")
            # Set up model
            model = self.algorithm_config.get("algorithm")(
                seed=seed,
                env=env,
                tensorboard_log=self.tb_log_dir,
                policy=self.algorithm_config.get("policy"),
                policy_kwargs=self.algorithm_config.get("policy_kwargs", {}),
                device=self.device,
                **self.algorithm_config.get("hyperparams", {}),
            )

            custom_config = wandb.Artifact("custom_config", type="config")
            custom_config.add_file(self.model_dir + "config.pkl")
            wandb.run.log_artifact(custom_config)

            # Train model
            model.learn(
                total_timesteps=self.algorithm_config.get("total_timesteps", 100000),
                callback=TrainSafetyCallback(model_save_path=self.model_dir + str(run + 1)),
                log_interval=1,
                progress_bar=True,
            )
            wandb.finish()

    def run_evaluation(self, deployment_approaches: list = ["safe", "unsafe"]):
        callback = DeploySafetyCallback()
        original_approach = self.env_factory.approach
        n_existing_models = len(
            [name for name in os.listdir(self.model_dir) if os.path.isdir(os.path.join(self.model_dir, name))]
        )
        for deployment_approach in deployment_approaches:
            if deployment_approach == "unsafe":
                self.env_factory.set_approach("baseline")
            env = self.env_factory.get_env_creator(wrapper_kwargs=self.proj_config).create_env(
                self.env_config, num_envs=1
            )
            for i in range(1, self.n_runs + 1):
                # set random seed for safe region if available (for backwards compatibility with old code)
                try:
                    env.envs[0].get_wrapper_attr("safe_region").rng = int("2022" + str(i))
                except AttributeError:
                    # we are in the seeker environment
                    pass
                # Check if deployment results for this config exist
                if os.path.exists(self.results_dir + f"/{deployment_approach}/_{i}"):
                    if len(os.listdir(self.results_dir + f"/{deployment_approach}/_{i}")) != 0:
                        raise ValueError(
                            f"Results for {deployment_approach} deployment and run {i} already exist. \
                            Please remove them before running evaluation again."
                        )

                model_path = self.model_dir + str(n_existing_models - (i - 1)) + "/model"
                model = self.algorithm_config.get("algorithm").load(path=model_path, env=env)
                if original_approach == "sprl":
                    if deployment_approach == "unsafe":
                        # No longer needed, but doesn't hurt either
                        model.policy.deactivate_projection()
                    else:
                        model.policy.activate_projection()

                # set up logger
                logger = configure_logger(
                    tb_log_name="", tensorboard_log=self.results_dir + f"/{deployment_approach}/", verbose=1
                )
                model.set_logger(logger)

                callback.init_callback(model=model)
                callback.on_rollout_start()

                # evaluate policy over n_eval_ep rollouts
                for j in range(self.n_eval_episodes):
                    dones = False
                    env.seed(seed=self.n_runs + j)
                    obs = env.reset()
                    callback.update_locals(locals())
                    while not dones:
                        action, _ = model.predict(observation=obs, deterministic=True)
                        obs, reward, dones, infos = env.step(action)
                        if hasattr(model.policy, "last_projected") and deployment_approach == "safe":
                            policy_projected = getattr(model.policy, "last_projected")
                            infos[0]["projection"]["policy_projected"] = policy_projected

                        # Give access to local variables
                        callback.update_locals(locals())
                        if callback.on_step() is False:
                            return
                    callback.on_rollout_end()

                env.close()
            self.compute_statistics(deployment_approach)

    def compute_statistics(self, deployment_approach):
        # compute mean, std over results
        results_df = pd.DataFrame(
            columns=[
                "mean_interventions",
                "std_interventions",
                "mean_failsafe_interventions",
                "std_failsafe_interventions",
                "mean_safety_violations",
                "std_safety_violations",
                "mean_return",
                "std_return",
                "mean_return_without_pun",
                "std_return_without_pun",
            ]
        )
        for i in range(1, self.n_runs + 1):
            results_path = self.results_dir + "/" + deployment_approach + f"/_{i}/deploy_logs.csv"
            if i == 1:
                results = pd.read_csv(results_path, delimiter=";")
            else:
                results = pd.concat([results, pd.read_csv(results_path, delimiter=";")], ignore_index=True, axis=0)
        for col in results.columns:
            results_df["mean_" + col] = [results[col].mean()]
            results_df["std_" + col] = [results[col].std()]

        results_df.to_csv(self.results_dir + "/total_results_" + deployment_approach + ".csv")
