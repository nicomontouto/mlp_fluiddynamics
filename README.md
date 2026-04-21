# Physics-Informed Neural Networks for Fluid Dynamics

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)

## Description

Implementation of Physics-Informed Neural Networks (PINNs) applied to two fluid dynamics problems: (1) trajectory integration of a 2D vortex flow, and (2) parameter estimation of a Burgers vortex from experimental particle tracking data. The project demonstrates how physical constraints encoded via automatic differentiation (autograd) can be embedded directly into the training loss of a neural network, enabling both forward simulation and the solution of inverse problems.

## Motivation

Standard data-driven models treat the underlying physics as a black box and require large labelled datasets to generalise well. PINNs constrain the network to satisfy known governing equations at a set of collocation points, dramatically reducing the amount of training data required and producing physically consistent solutions. This makes them particularly attractive for scientific computing and engineering applications where data is scarce but the governing equations are well-known — a setting common in computational fluid dynamics, quantitative finance, and beyond.

## Methodology

### Part 1: Forward Problem — Trajectory Integration

The network learns to map time $t \mapsto \mathbf{X}(t) = (x(t), y(t))$ for a particle advected by a 2D source-vortex flow. The total loss is:

$$
\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda\,\mathcal{L}_{\text{physics}}
$$

where $\mathcal{L}_{\text{data}}$ penalises deviations from $N_d$ reference trajectory points (computed via RK4) and $\mathcal{L}_{\text{physics}}$ enforces the ODE $\dot{\mathbf{X}} = \mathbf{u}(\mathbf{X}, t)$ at $N_f$ collocation points via autograd.

A key implementation detail is computing the time derivatives **per component**:

```python
dX_dt = torch.autograd.grad(
    Xhf[:, 0:1], t_ph,
    grad_outputs=torch.ones_like(Xhf[:, 0:1]),
    create_graph=True, retain_graph=True
)[0]
dY_dt = torch.autograd.grad(
    Xhf[:, 1:2], t_ph,
    grad_outputs=torch.ones_like(Xhf[:, 1:2]),
    create_graph=True
)[0]
dXdt = torch.cat([dX_dt, dY_dt], dim=1)
```

This correctly computes $\partial x / \partial t$ and $\partial y / \partial t$ independently, avoiding the mathematically incorrect mixed gradient that arises from differentiating the full output vector at once.

A systematic ablation study is performed over:
- Number of data points $N_d \in [2, 20]$
- Number of physics collocation points $N_f \in [5, 50]$
- Physics weight $\lambda \in [10^{-6}, 10^{-1}]$ (log-spaced)
- Nine network architectures (1–3 hidden layers, 16–64 neurons per layer)

### Part 2: Inverse Problem — Burgers Vortex Parameter Estimation

A PINN with **trainable physical parameters** $(\alpha, \Gamma, r_0)$ is trained on sparse experimental particle tracking data from a Burgers vortex:

$$
u_x = -\alpha x - \frac{\Gamma}{2\pi}\frac{y}{r^2}\!\left[1 - e^{-r^2/r_0^2}\right], \qquad
u_y = -\alpha y + \frac{\Gamma}{2\pi}\frac{x}{r^2}\!\left[1 - e^{-r^2/r_0^2}\right]
$$

The physical parameters are declared as `torch.nn.Parameter` objects and optimised jointly with the network weights via Adam. Time is normalised to $[0, 1]$ for better network conditioning, and a step learning-rate scheduler is applied. The result is a simultaneous reconstruction of the particle trajectory and identification of the three vortex parameters from trajectory data alone.

## Project Structure

```
mlp_fluiddynamics/
├── notebooks/
│   └── mlp_fluiddynamics.ipynb   # Main notebook (Parts 1 & 2)
├── data/                          # Placeholder for local data files
├── requirements.txt
└── README.md
```

The experimental bead-tracking data (`posiciones.txt`) is downloaded automatically from Google Drive when running Part 2 of the notebook.

## Results

**Part 1 — Trajectory Integration**
- The PINN accurately reconstructs the vortex trajectory within the training window $[0, T]$ using as few as 10 data points and 20 collocation points.
- Physics constraint enforced over $[0, 2T]$ extends the region of validity but does not eliminate extrapolation error beyond the data window.
- Optimal architecture: 2 hidden layers × 32 neurons (best accuracy/cost trade-off). Wider layers contribute more than additional depth.
- Small $\lambda$ values ($10^{-4}$–$10^{-5}$) yield the best balance between data fidelity and physical consistency.

**Part 2 — Parameter Estimation**
- The PINN converges to physically consistent estimates of $\alpha$, $\Gamma$, and $r_0$ from sparse tracking data (~20 frames).
- Reconstructed trajectory exhibits the characteristic spiral structure of Burgers vortex flow.
- Physics regularisation ($\lambda = 5 \times 10^{-3}$) is essential: without it, the network overfits to noise and produces non-physical solutions.

## Requirements

```
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
tqdm>=4.65.0
gdown>=4.7.0
```

Install with:
```bash
pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook notebooks/mlp_fluiddynamics.ipynb
```

Run cells sequentially. Part 1 uses only local computation (RK4 reference solution generated on-the-fly). Part 2 requires an internet connection to download `posiciones.txt` on the first run.

**Hardware:** All experiments run on CPU. GPU acceleration (CUDA) is used automatically if available.

## Future Work

- Adaptive collocation point sampling (e.g., residual-based refinement) to concentrate physics points where the ODE residual is largest.
- Extension to 3D Burgers vortex including the axial component.
- Uncertainty quantification via Bayesian PINNs or ensemble methods.
- Comparison against finite-difference and spectral solvers for the same flow configurations.
- Transfer learning: pre-train on synthetic data and fine-tune on experimental measurements.
