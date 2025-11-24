import numpy as np
import matplotlib.pyplot as plt

from . import config
from .data import set_random_seed, simulate_linear_system
from .models import LinearSystemIdentifier


def main():
    # Set random seed for reproducibility
    set_random_seed()

    # Simulate data from the linear system
    x_k, u_k, x_k_plus = simulate_linear_system()
    print(f"Simulated data: x_k shape = {x_k.shape}, u_k shape = {u_k.shape}, x_k_plus shape = {x_k_plus.shape}")

    # Initialize the Linear System Identifier
    model = LinearSystemIdentifier()

    # Fit the model to the simulated data
    mse = model.fit(x_k, u_k, x_k_plus)
    print(f"Fitted model parameters: a_hat = {model.a_hat}, b_hat = {model.b_hat}")
    print(f"Mean Squared Error of the fit: {mse}")
    print(f"True parameters: a = {config.A_TRUE}, b = {config.B_TRUE}")

    # Predict the next state for a sample input
    idx = 0
    x_sample = x_k[idx]
    u_sample = u_k[idx]
    x_true_next = x_k_plus[idx]
    x_pred_next = model.predict_next(x_sample, u_sample)

    print("\nPredicting a sequence of states...")
    print(f"x_k        = {x_sample:.4f}")
    print(f"u_k        = {u_sample:.4f}")
    print(f"x_{idx+1} (true)    = {x_true_next:.4f}")
    print(f"x_{idx+1} (predicted) = {x_pred_next:.4f}")

    # Plot true vs predicted x_{k+1}
    y_true = x_k_plus
    y_pred = model.a_hat * x_k + model.b_hat * u_k

    plt.figure()
    plt.plot(y_true, label="x_{k+1} (true)")
    plt.plot(y_pred, linestyle="--", label="x_{k+1} (predicted)")
    plt.title("Lineer Sistem Identification - x_{k+1} predicted")
    plt.xlabel("k")
    plt.ylabel("x")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()