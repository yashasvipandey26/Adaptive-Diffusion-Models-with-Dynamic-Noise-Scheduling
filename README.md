# Adaptive Noise Scheduling in Diffusion Models
### A Comparative Study of Noise Distributions and Dynamic Beta Scheduling

---

## Overview

This project implements and extends **Denoising Diffusion Probabilistic Models (DDPMs)** with two main contributions:

1. **Comparative study** of three noise distributions (Gaussian, GMM, Gamma) across two noise schedules (Cosine, Sigmoid)
2. **Novel Dynamic Noise Scheduler** — an adaptive algorithm that updates the β (beta) schedule during training based on per-timestep loss signals

Experiments are conducted on a 2D synthetic Gaussian Mixture dataset and evaluated using KL Divergence.

---

## Key Results

| Scheduling Method | Noise Type | KL Divergence |
|---|---|---|
| Cosine | Gaussian | Baseline |
| Cosine | GMM | Slightly higher |
| Cosine | Gamma | Highest |
| Sigmoid | Gaussian | Improved |
| **Dynamic Cosine** | **Gaussian** | **Best (majority of runs)** |

The proposed Dynamic Cosine scheduler consistently outperforms the static Cosine baseline.

---

## Project Structure

```
.
├── main.ipynb          # Full experimental notebook
├── README.md           # This file
└── .gitignore
```

---

## Implemented Components

- **Toy Distribution**: 32-component 2D GMM with grid-arranged means and distance-weighted mixing coefficients
- **Noiser class**: Supports Gaussian, GMM, and Gamma noise with Cosine and Sigmoid schedules
- **DiffusionModel**: Fully-connected network (4 residual blocks, 64 units) conditioned on timestep t
- **DDPM Sampler**: Implements Algorithm 2 from Ho et al. (2020)
- **Dynamic Scheduler**: Adaptive β update based on per-timestep MSE loss (novel contribution)
- **Evaluation**: KDE-based KL Divergence between generated and original distributions

---

## Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd <repo-folder>

# Install dependencies
pip install torch numpy pandas matplotlib seaborn scipy

# Run the notebook
jupyter notebook main.ipynb
```

> GPU recommended (CUDA). Falls back to CPU automatically.

---

## References

- Ho et al. (2020) — [DDPM](https://arxiv.org/abs/2006.11239)
- Nichol & Dhariwal (2021) — [Improved DDPM](https://arxiv.org/abs/2102.09672)
- Nachmani & Roman (2021) — [Non-Gaussian Diffusion](https://arxiv.org/abs/2106.07582)
