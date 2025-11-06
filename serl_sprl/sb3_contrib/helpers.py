import torch as th
import numpy as np
from stable_baselines3.common.preprocessing import is_image_space
from gymnasium import spaces
from torch.nn import functional as F
from typing import Union

def patch_after_imports():
    """
    Patch preprocess_obs after all modules have been imported.
    Call this right before creating your model.
    """
    import sys
    
    # Get all loaded modules
    for module_name, module in sys.modules.items():
        if (module_name.startswith('stable_baselines3') and 
            hasattr(module, 'preprocess_obs')):
            setattr(module, 'preprocess_obs', preprocess_obs_float64)
            print(f"Patched preprocess_obs in {module_name}")

def preprocess_obs_float64(
    obs: Union[th.Tensor, dict[str, th.Tensor]],
    observation_space: spaces.Space,
    normalize_images: bool = True,
) -> Union[th.Tensor, dict[str, th.Tensor]]:
    """
    Custom preprocess_obs that respects the current default dtype instead of forcing float32.
    """
    if isinstance(observation_space, spaces.Dict):
        assert isinstance(obs, dict), f"Expected dict, got {type(obs)}"
        preprocessed_obs = {}
        for key, _obs in obs.items():
            preprocessed_obs[key] = preprocess_obs_float64(_obs, observation_space[key], normalize_images=normalize_images)
        return preprocessed_obs

    assert isinstance(obs, th.Tensor), f"Expecting a torch Tensor, but got {type(obs)}"

    if isinstance(observation_space, spaces.Box):
        if normalize_images and is_image_space(observation_space):
            return obs.to(dtype=th.get_default_dtype()) / 255.0
        return obs.to(dtype=th.get_default_dtype())  # Use current default dtype instead of .float()

    elif isinstance(observation_space, spaces.Discrete):
        return F.one_hot(obs.long(), num_classes=int(observation_space.n)).to(dtype=th.get_default_dtype())

    elif isinstance(observation_space, spaces.MultiDiscrete):
        return th.cat(
            [
                F.one_hot(obs_.long(), num_classes=int(observation_space.nvec[idx])).to(dtype=th.get_default_dtype())
                for idx, obs_ in enumerate(th.split(obs.long(), 1, dim=1))
            ],
            dim=-1,
        ).view(obs.shape[0], sum(observation_space.nvec))

    elif isinstance(observation_space, spaces.MultiBinary):
        return obs.to(dtype=th.get_default_dtype())
    else:
        raise NotImplementedError(f"Preprocessing not implemented for {observation_space}")


# ==============================================================================
# DTYPE MANAGEMENT FUNCTIONS
# ==============================================================================

def get_numpy_dtype_from_torch(torch_dtype: th.dtype) -> np.dtype:
    """Convert PyTorch dtype to corresponding NumPy dtype."""
    dtype_mapping = {
        th.float32: np.float32,
        th.float64: np.float64,
        th.float16: np.float16,
        th.int32: np.int32,
        th.int64: np.int64,
        th.int16: np.int16,
        th.int8: np.int8,
        th.uint8: np.uint8,
        th.bool: np.bool_,
    }
    
    return dtype_mapping.get(torch_dtype, np.float32)


def get_torch_dtype_from_numpy(numpy_dtype: np.dtype) -> th.dtype:
    """Convert NumPy dtype to corresponding PyTorch dtype."""
    dtype_mapping = {
        np.float32: th.float32,
        np.float64: th.float64,
        np.float16: th.float16,
        np.int32: th.int32,
        np.int64: th.int64,
        np.int16: th.int16,
        np.int8: th.int8,
        np.uint8: th.uint8,
        np.bool_: th.bool,
    }
    
    return dtype_mapping.get(numpy_dtype, th.float32)


def get_buffer_dtype() -> np.dtype:
    """Get the appropriate NumPy dtype based on current PyTorch default dtype."""
    return get_numpy_dtype_from_torch(th.get_default_dtype())


def setup_dtype(dtype: Union[str, th.dtype, np.dtype, None] = None) -> tuple[th.dtype, np.dtype]:
    """
    Setup and synchronize dtypes between PyTorch and NumPy.
    
    Parameters
    ----------
    dtype : Union[str, th.dtype, np.dtype, None]
        Desired dtype. Can be:
        - String: "float32", "float64", etc.
        - PyTorch dtype: th.float32, th.float64, etc.
        - NumPy dtype: np.float32, np.float64, etc.
        - None: Use current PyTorch default
    
    Returns
    -------
    tuple[th.dtype, np.dtype]
        Tuple of (torch_dtype, numpy_dtype)
    """
    if dtype is None:
        torch_dtype = th.get_default_dtype()
        numpy_dtype = get_numpy_dtype_from_torch(torch_dtype)
    elif isinstance(dtype, str):
        # Handle string dtype specifications
        if dtype == "float32":
            torch_dtype = th.float32
            numpy_dtype = np.float32
        elif dtype == "float64":
            torch_dtype = th.float64
            numpy_dtype = np.float64
        elif dtype == "float16":
            torch_dtype = th.float16
            numpy_dtype = np.float16
        else:
            raise ValueError(f"Unsupported dtype string: {dtype}")
        
        # Set PyTorch default
        th.set_default_dtype(torch_dtype)
        
    elif isinstance(dtype, th.dtype):
        torch_dtype = dtype
        numpy_dtype = get_numpy_dtype_from_torch(dtype)
        th.set_default_dtype(torch_dtype)
        
    elif isinstance(dtype, np.dtype) or isinstance(dtype, type):
        numpy_dtype = np.dtype(dtype)
        torch_dtype = get_torch_dtype_from_numpy(numpy_dtype)
        th.set_default_dtype(torch_dtype)
        
    else:
        raise ValueError(f"Unsupported dtype type: {type(dtype)}")
    
    return torch_dtype, numpy_dtype


def print_dtype_info():
    """Print current dtype configuration."""
    torch_dtype = th.get_default_dtype()
    numpy_dtype = get_numpy_dtype_from_torch(torch_dtype)
    
    print(f"Current PyTorch default dtype: {torch_dtype}")
    print(f"Corresponding NumPy dtype: {numpy_dtype}")