from typing import Callable

import numpy as np
from pydantic import BaseModel as PydanticBaseModel

from serl_sprl.envs.safe_region import ControlInvariantSetZonotope


class BaseModel(PydanticBaseModel):
    class Config:
        arbitrary_types_allowed = True


class BaseEnvConfig(BaseModel):
    id: str
    max_rollout_steps: int
    dtype: type = np.float32
    render_mode: str | None = None
    safe_region: ControlInvariantSetZonotope = None


class BaseProjectionConfig(BaseModel):
    scale_actions: bool = True
    safe_control_fn: Callable = None
    penalty_factor: float = 0.0
