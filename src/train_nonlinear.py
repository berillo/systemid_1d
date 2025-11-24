import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import Adam

from .data import set_random_seed, simulate_nonlinear_system

class SimpleMLP(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)


def main():
    set_random_seed()

    x_k, u_k, x_k_plus = simulate_nonlinear_system()
    print(f"Simulated data: x_k shape = {x_k.shape}, u_k shape = {u_k.shape}, x_k_plus shape = {x_k_plus.shape}")

    # X = [x_k, u_k]
    X = np.column_stack([x_k, u_k])      # shape (T, 2)
    y = x_k_plus.reshape(-1, 1)          # shape (T, 1)

    T = X.shape[0]
    split = int(0.8 * T)

    X_train = X[:split]
    y_train = y[:split]
    X_test = X[split:]
    y_test = y[split:]

    device = torch.device("cpu")
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32, device=device)

    model = SimpleMLP(hidden_dim=32).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    epochs = 200
    batch_size = 64
    train_losses = []

    print("\nTraining started...\n")

    for epoch in range(epochs):
        permutation = torch.randperm(X_train_t.size(0))
        epoch_loss = 0.0

        model.train()

        for i in range(0, X_train_t.size(0), batch_size):
            idx = permutation[i:i + batch_size]
            batch_x = X_train_t[idx]
            batch_y = y_train_t[idx]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_x.size(0)

        epoch_loss /= X_train_t.size(0)
        train_losses.append(epoch_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} — Train MSE: {epoch_loss:.6f}")

    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test_t)
        test_mse = criterion(y_pred_test, y_test_t).item()

    print(f"\nTest MSE: {test_mse:.6f}")

    plt.figure()
    plt.plot(train_losses)
    plt.title("Training MSE (Nonlinear System - MLP)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.grid(True)
    plt.show()

    y_test_true = y_test.flatten()
    y_test_pred = y_pred_test.cpu().numpy().flatten()

    plt.figure()
    plt.plot(y_test_true, label="x_{k+1} (true)")
    plt.plot(y_test_pred, "--", label="x_{k+1} (pred)")
    plt.title("Nonlinear System — True vs MLP Predicted")
    plt.xlabel("k (test index)")
    plt.ylabel("x")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()