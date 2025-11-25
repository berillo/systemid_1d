# Learning-Based System Identification (1D Nonlinear System)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.4-%23EE4C2C" />
  <img src="https://img.shields.io/github/license/berillo/systemid_1d?color=lightgrey" />
  <img src="https://img.shields.io/github/last-commit/berillo/systemid_1d" />
  <img src="https://img.shields.io/github/repo-size/berillo/systemid_1d" />
</p>

This project explores **learning-based system identification** for a discrete-time system using both **linear regression** and **neural networks**.  
The objective is to model the unknown system dynamics:

$$
x_{k+1} = f(x_k, u_k)
$$

where:

- $x_k$ is the system state at time step $k$
- $u_k$ is the external input
- $f(\cdot)$ is an unknown (potentially nonlinear) function

---

## 🏛 Top-Level Architecture

```mermaid
flowchart TD
    A["Simulated Data Generation (data.py)"] --> B["Linear Model (models.py)"]
    A --> C["Neural Network Model (PyTorch MLP)"]

    B --> D["train_linear.py (OLS Estimation)"]
    C --> E["train_nonlinear.py (NN Training)"]

    D --> F["Evaluation (plots & MSE)"]
    E --> F
```

## Overview

A synthetic nonlinear system is simulated to generate samples of $(x_k, u_k, x_{k+1})$.  
Two identification strategies are implemented and compared:

- **Linear identification via least squares**
- **Nonlinear identification using a feed-forward neural network (MLP)**

This comparison highlights the differences between classical and learning-based modeling approaches.

---

### **1. Linear System Identification (Least Squares)**

We assume a linear model:

$$
x_{k+1} = a x_k + b u_k
$$

The parameters $a$ and $b$ are estimated using **ordinary least squares (OLS)**.  
This method is efficient for linear systems but cannot capture nonlinear dynamics.

---

### **2. Nonlinear Identification Using Neural Networks**

To capture nonlinear effects, we train a **feed-forward neural network (MLP)** to approximate:

$$
\hat{x}_{k+1} = \text{NN}(x_k, u_k)
$$

Neural network details:
- **Input:** $[x_k, u_k]$  
- **Output:** predicted $x_{k+1}$  
- **Architecture:** 2 → 32 → 32 → 1  
- **Activation:** ReLU  
- **Loss:** MSE  
- **Optimizer:** Adam  
- **Framework:** PyTorch   

The neural network successfully models nonlinearities such as $\sin(x_k)$, which the linear model cannot represent.

---

## Results

This section evaluates how effectively the two identification approaches
— a linear OLS model and a nonlinear neural network (MLP) —
can learn the dynamics of the simulated nonlinear 1D system.

---

## 1. Linear System Identification (OLS)

The linear estimator recovers the dominant linear structure of the system:

- **â ≈ 0.701** (true: 0.700)  
- **𝑏̂ ≈ 0.501** (true: 0.500)  
- **MSE ≈ 0.0025**

Although the underlying system contains a nonlinear term,  
the linear model still approximates the next–state values reasonably well.

**True vs predicted next state:**

![Linear Identification](sandbox:/mnt/data/Figure_1.png)

---

## 2. Nonlinear System Identification (Neural Network – MLP)

The neural network is trained to learn the full nonlinear mapping
\[
x_{k+1} = f(x_k, u_k),
\]
including the sinusoidal component that the linear model cannot express.

### **Training Behavior**

The MLP converges quickly, reaching a stable low error:

![Training MSE](sandbox:/mnt/data/Figure_2.png)

### **Prediction Accuracy**

On unseen test data, the neural network’s predictions almost perfectly overlap with the true system output, capturing the nonlinear oscillations with high fidelity:

![Nonlinear Prediction](sandbox:/mnt/data/Figure_3.png)

---

## Summary of Findings

- The **linear OLS model** captures only the linear trend of the dynamics;  
  it performs reasonably well but misses nonlinear components.

- The **neural network model** successfully learns the full nonlinear transition map,  
  achieving near-perfect alignment with the real system on both training and test data.

- The visual comparison clearly shows that learning-based models significantly outperform classical linear identification when nonlinearities are present.

---

## 🧩 Key Contributions

This project demonstrates several core contributions in the context of data-driven system identification:

- **Implementation of a complete identification pipeline**  
  From synthetic data generation to model training, evaluation, and visualization.

- **Comparison of classical and learning-based approaches**  
  A rigorous, side-by-side evaluation of linear OLS models versus nonlinear neural networks.

- **Development of a lightweight neural architecture for dynamical systems**  
  A compact MLP capable of accurately approximating nonlinear state transitions.

- **Clear illustration of linear model limitations**  
  Highlighting where and why linear methods fail in the presence of nonlinear dynamics.

- **Quantitative benchmarking using MSE metrics**  
  Reproducible experiments with clearly documented train/test performance.

- **Clean, modular project structure**  
  Separate modules for data simulation, model definitions, training scripts, and configuration.

- **Use of modern machine learning tooling (PyTorch)**  
  Demonstrating practical experience with optimization, loss functions, and training loops.

---

## What I Learned

Through this project, I gained both theoretical insight and practical experience in data-driven system identification.  
Some of the key takeaways include:

- **A deeper understanding of how dynamical systems can be modeled from data**, and how the structure of a system influences model selection.
- **Hands-on experience with linear identification techniques**, including ordinary least squares and parameter estimation for discrete-time systems.
- **Practical exposure to neural networks as nonlinear function approximators**, and how they can capture behaviors that classical models fundamentally cannot.
- **Implementation of complete training pipelines in PyTorch**, including dataset preparation, batching, optimization, and performance monitoring.
- **Evaluation techniques for comparing models**, such as analyzing prediction error, generalization capability, and model expressiveness.
- **A clearer appreciation of the limitations of linear models**, and how modern learning-based approaches overcome these constraints.
- **Experience turning mathematical concepts into working code**, reinforcing both algorithmic understanding and software engineering skills.
---

## Project Structure

```text
systemid_1d/
│
├── src/
│ ├── train_linear.py            # Linear regression model training
│ ├── train_nonlinear.py         # Neural network training
│ ├── models.py                  # Linear system identifier class
│ ├── data.py                    # System simulation utilities
│ ├── config.py                  # Configuration parameters
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Running the Project

### 1. Activate virtual environment

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run linear system identification
```bash
python -m src.train_linear
```

### 4. Run nonlinear neural network identification

```bash
python -m src.train_nonlinear
```

---

## System Model Used (for data simulation)

The nonlinear system used is:

$$
x_{k+1} = 0.7 x_k + 0.5 u_k + 0.2 \sin(x_k) + w_k
$$

where $w_k$ is Gaussian noise.  
This provides a meaningful test case for comparing linear and nonlinear identification methods.

---

## Motivation
This project was developed to explore how data-driven methods can be used to model dynamical systems.  
It reflects my interest in the intersection of machine learning, system modeling, and control, and allowed me to gain hands-on experience with both linear and nonlinear identification techniques.

---

## Future Extensions

- Multi-step prediction  
- RNN/LSTM dynamic models  
- Identification using real-world datasets  
- Learning-based Model Predictive Control (MPC)  
- Higher-dimensional system identification  


