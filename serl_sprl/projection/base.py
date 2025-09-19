import cvxpy as cp
import gymnasium as gym
import numpy as np
from continuoussets.convexsets import Zonotope

from serl_sprl.envs.configs import BaseEnvConfig, BaseProjectionConfig
from serl_sprl.projection.projection_helpers import create_problem, create_problem_safe_action_set
from serl_sprl.sets import zonotope_contains


class BaseProjectionSafeguard:
    def __init__(self, projection_config: BaseProjectionConfig, env: gym.Env):
        self.projection_config = projection_config
        self.env = env

    def is_action_safe(self, state: np.ndarray, action: np.ndarray) -> bool:
        raise NotImplementedError

    def project_action(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def get_projection_config(self) -> dict:
        raise NotImplementedError


class SafeStateSetProjectionSafeguard(BaseProjectionSafeguard):
    def __init__(self, projection_config: BaseProjectionConfig, env: gym.Env):
        super().__init__(projection_config, env)
        self._safe_control_fn = env.get_wrapper_attr("_safe_control_fn")
        # As the solver is parametrized, we create the problem structures and get the path of the changeable variables
        # so we can update them in the future and them resolve the problem faster
        self.prob, self.u_rl_p, self.x_k_p, self.u = create_problem(
            c_u=env.get_wrapper_attr("_input_set").c.flatten(),
            G_u=env.get_wrapper_attr("_input_set").G,
            c_w=env.get_wrapper_attr("_noise_set").c.flatten(),
            G_w_hat=env.get_wrapper_attr("_noise_set").G,
            G_omega=env.get_wrapper_attr("_safe_region").RCI_zonotope.G,
            c_omega=env.get_wrapper_attr("_safe_region").RCI_zonotope.c.flatten(),
            A_hat=env.get_wrapper_attr("A_d"),
            B_hat=env.get_wrapper_attr("B_d"),
            u_eq=env.get_wrapper_attr("u_eq"),
            x_eq=env.get_wrapper_attr("x_eq"),
        )

    def is_action_safe(self, state: np.ndarray, action: np.ndarray) -> bool:
        potential_next_state = self.env.unwrapped.dynamics_fn(action)
        return self.env.get_wrapper_attr("_safe_region").contains(potential_next_state)

    def project_action(self, current_state: np.ndarray, unsafe_action: np.ndarray) -> np.ndarray:
        self.u_rl_p.value = unsafe_action
        self.x_k_p.value = current_state
        # Run the solver with the new values
        self.prob.solve(verbose=False, solver=cp.GUROBI, TimeLimit=1.0)
        safe_action = self.u.value
        return safe_action

    def get_projection_config(self) -> dict:
        config = dict()
        config["G_u"] = self.env.get_wrapper_attr("_input_set").G
        config["c_u"] = self.env.get_wrapper_attr("_input_set").c.flatten()
        config["c_w"] = self.env.get_wrapper_attr("_noise_set").c.flatten()
        config["G_w_hat"] = self.env.get_wrapper_attr("_noise_set").G
        config["G_omega"] = self.env.get_wrapper_attr("_safe_region").RCI_zonotope.G
        config["c_omega"] = self.env.get_wrapper_attr("_safe_region").RCI_zonotope.c.flatten()
        config["A_hat"] = getattr(self.env.unwrapped, "A_d")
        config["B_hat"] = getattr(self.env.unwrapped, "B_d")
        config["u_eq"] = getattr(self.env.unwrapped, "u_eq")
        config["x_eq"] = getattr(self.env.unwrapped, "x_eq")
        config["u_low"] = getattr(
            getattr(self.env.unwrapped, "action_space"), "low"
        )  # ToDo: check if this is scaled/unscaled
        config["u_high"] = getattr(getattr(self.env.unwrapped, "action_space"), "high")
        return config


class SafeActionSetProjectionSafeguard(BaseProjectionSafeguard):
    def __init__(self, projection_config: BaseProjectionConfig, env: gym.Env):
        super().__init__(projection_config, env)
        # As the solver is parametrized, we create the problem structures and get the path of the changeable variables
        # so we can update them in the future and them resolve the problem faster
        self.safe_set_calculator = projection_config["safe_set_calculator"]
        generator_matrix = np.eye(env.action_space.shape[0], dtype=env.get_wrapper_attr("dtype"))
        center = np.zeros(env.action_space.shape[0], dtype=env.get_wrapper_attr("dtype"))
        self.dummy_safe_action_set = Zonotope(G=generator_matrix, c=center)
        self.prob, self.u_rl_p, self.c_safe, self.G_safe, self.u = create_problem_safe_action_set(
            self.dummy_safe_action_set.c, self.dummy_safe_action_set.G
        )
        self.current_safe_action_set = None

    def is_action_safe(self, state: np.ndarray, action: np.ndarray) -> bool:
        info = self.env.unwrapped.get_info()
        safe_action_set = self.safe_set_calculator.compute_input_set(state, info)
        self.current_safe_action_set = safe_action_set
        return zonotope_contains(safe_action_set, action)

    def project_action(self, current_state: np.ndarray, unsafe_action: np.ndarray) -> np.ndarray:
        # Change the values of the parametrized variables inside the solver
        self.u_rl_p.value = unsafe_action
        self.c_safe.value = self.current_safe_action_set.c.flatten()
        self.G_safe.value = self.current_safe_action_set.G
        # Run the solver with the new values
        self.prob.solve(verbose=False, solver=cp.GUROBI)
        safe_action = self.u.value
        return safe_action

    def get_projection_config(self) -> dict:
        config = dict()
        config["G_omega"] = self.dummy_safe_action_set.G
        config["c_omega"] = self.dummy_safe_action_set.c.flatten()
        config["u_low"] = getattr(
            getattr(self.env.unwrapped, "action_space"), "low"
        )  # ToDo: check if this is scaled/unscaled
        config["u_high"] = getattr(getattr(self.env.unwrapped, "action_space"), "high")
        return config


class ProjectionFactory:
    def __init__(self, projection_config: BaseProjectionConfig, env_config: BaseEnvConfig):
        if env_config.safe_region is None and projection_config["safe_set_calculator"] is None:
            raise ValueError("Either `safe_region` or `safe_set_calculator` must be provided.")
        self.projection_config = projection_config
        self.env_config = env_config

    def get_safeguard(self, env: gym.Env) -> BaseProjectionSafeguard:
        if self.projection_config["safe_set_calculator"] is not None:
            return SafeActionSetProjectionSafeguard(self.projection_config, env=env)
        else:
            return SafeStateSetProjectionSafeguard(self.projection_config, env=env)
