import numpy as np
from dataclasses import dataclass

@dataclass
class LinearSystemIdentifier:
    """Class for identifying parameters of a 1D linear system."""
    
    a_hat: float = 0.0
    b_hat: float = 0.0
    fitted: bool = False

    def fit(self, x_k: np.ndarray, u_k: np.ndarray, x_k_plus: np.ndarray):
        """Estimate parameters a and b using least squares."""
        X=np.column_stack((x_k, u_k))
        y=x_k_plus

        theta_hat, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        self.a_hat = float(theta_hat[0])
        self.b_hat = float(theta_hat[1])
        self.fitted = True

        y_pred = X @ theta_hat
        mse = float(np.mean((y - y_pred)**2))
        return mse
    
    def _check_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Model eğitilmeden predict çağrıldı. Önce fit() çalıştırmalısın.")


    def predict_next(self, x_k: float, u_k: float) -> float:
        """Predict the next state x_{k+1} given current state x_k and input u_k."""
        self._check_fitted()
        return self.a_hat * x_k + self.b_hat * u_k
    
    def predict_sequence(self, x0: float, u_seq: np.ndarray) -> np.ndarray:
        """Predict a sequence of states given an initial state and a sequence of inputs."""
        self._check_fitted()

        T = len(u_seq)
        x_hat = np.zeros(T + 1)
        x_hat[0] = x0
        for k in range(T):
            x_hat[k + 1] = self.predict_next(x_hat[k], u_seq[k])
        return x_hat
    
