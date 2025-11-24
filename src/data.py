import numpy as np
import math
from . import config
from typing import Optional

def set_random_seed(seed: Optional[int] = None):
    """Set the random seed for reproducibility."""
    if seed is None:
        seed = config.RANDOM_SEED
    np.random.seed(seed)

def simulate_linear_system(
    T: Optional[int] = None,
    x0: Optional[float] = None,
    a: Optional[float] = None,
    b: Optional[float] = None,
    noise_std: Optional[float] = None,
):
    """Simulate a 1D linear system: x_{k+1} = a * x_k + b * u_k + w_k"""
    if T is None:
        T = config.T_STEPS
    if x0 is None:
        x0 = config.X0
    if a is None:
        a = config.A_TRUE
    if b is None:
        b = config.B_TRUE
    if noise_std is None:
        noise_std = config.NOISE_STD

    x = np.zeros(T+1)
    u= np.zeros(T)  
    x[0] = x0

    for k in range(T):
        u[k] = np.random.uniform(-1, 1) 
        w_k = np.random.normal(0, noise_std)
        x[k+1] = a * x[k] + b * u[k] + w_k
    
    x_k = x[:-1]
    x_k_plus = x[1:]
    return x_k, u, x_k_plus


def simulate_nonlinear_system(
    T: Optional[int] = None,
    x0: Optional[float] = None,
    noise_std: Optional[float] = None,
):
    from . import config
    """Simulate a 1D nonlinear system: x_{k+1} = sin(x_k) + 0.5 * u_k^2 + w_k"""
    if T is None:
        T = config.T_STEPS
    if x0 is None:
        x0 = config.X0
    if noise_std is None:
        noise_std = config.NOISE_STD

    a = 0.7
    b = 0.5
    c = 0.2 

    x = np.zeros(T + 1)
    u = np.zeros(T)
    x[0] = x0

    for k in range(T):
        u[k] = np.random.uniform(-1.0, 1.0)
        w_k = np.random.normal(0.0, noise_std)
        x[k + 1] = a * x[k] + b * u[k] + c * math.sin(x[k]) + w_k

    x_k = x[:-1]
    x_k_plus = x[1:]
    return x_k, u, x_k_plus

