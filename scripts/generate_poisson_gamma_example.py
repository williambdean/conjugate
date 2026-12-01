# ruff: noqa
"""Generate images for docs/examples/poisson-gamma.md.

The data matches the book exactly (Ville Hyvönen & Topias Tolonen, 2019,
Bayesian Inference 2019, Chapter 2), generated in R with set.seed(111111).
"""

import matplotlib

matplotlib.use("Agg")

from conjugate.distributions import Gamma, NegativeBinomial, Poisson
from conjugate.models import poisson_gamma, poisson_gamma_predictive

import matplotlib.pyplot as plt
import numpy as np

IMAGES_DIR = "docs/images"

n = 5
lambda_true = 3.0

# y <- rpois(n, lambda_true) with set.seed(111111) in R
y = np.array([4, 3, 11, 3, 6])

prior = Gamma(alpha=1, beta=1)

posterior: Gamma = poisson_gamma(x_total=y.sum(), n=n, prior=prior)

# Figure 1: prior and posterior
fig, ax = plt.subplots()

prior = prior.set_bounds(0, 7)
posterior = posterior.set_bounds(0, 7)

prior.plot_pdf(ax=ax, color="orange", label="prior")
posterior.plot_pdf(ax=ax, color="violet", label="posterior")

ax.axvline(x=lambda_true, color="black", linestyle="--")
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel(r"$p(\lambda|y)$")
fig.savefig(f"{IMAGES_DIR}/poisson-gamma-prior-posterior.png", dpi=150)
plt.close(fig)

posterior_predictive: NegativeBinomial = poisson_gamma_predictive(
    distribution=posterior,
)

# Figure 2: posterior predictive vs true distribution
fig, ax = plt.subplots()

true_dist = Poisson(lam=lambda_true).set_bounds(0, 15)

true_dist.plot_pmf(
    ax=ax,
    color="mediumseagreen",
    label="true distribution",
)
posterior_predictive.set_bounds(0, 15).plot_pmf(
    ax=ax,
    color="violet",
    label="posterior predictive",
)

ax.set_ylim(0, 0.25)
ax.set_xlabel(r"$\tilde{y}$")
ax.set_ylabel("probability")
fig.savefig(f"{IMAGES_DIR}/poisson-gamma-predictive.png", dpi=150)
plt.close(fig)

# Sequential updates
n_total = 200

# y_vec <- rpois(n_total, lambda_true) with set.seed(111111) in R
y_vec = np.array(
    [
        4,
        3,
        11,
        3,
        6,
        3,
        3,
        2,
        3,
        5,
        2,
        3,
        3,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        2,
        1,
        2,
        2,
        4,
        1,
        4,
        2,
        4,
        3,
        2,
        2,
        5,
        3,
        3,
        3,
        3,
        2,
        1,
        2,
        3,
        1,
        3,
        4,
        1,
        2,
        2,
        4,
        1,
        3,
        3,
        3,
        4,
        5,
        0,
        0,
        1,
        3,
        2,
        3,
        5,
        4,
        5,
        3,
        0,
        4,
        3,
        3,
        5,
        0,
        3,
        1,
        3,
        6,
        4,
        3,
        5,
        3,
        3,
        0,
        4,
        7,
        5,
        4,
        1,
        3,
        1,
        5,
        3,
        3,
        7,
        4,
        5,
        3,
        3,
        4,
        4,
        5,
        3,
        3,
        3,
        2,
        4,
        4,
        4,
        5,
        4,
        5,
        4,
        3,
        2,
        4,
        1,
        4,
        5,
        1,
        5,
        3,
        2,
        3,
        4,
        1,
        2,
        6,
        4,
        3,
        3,
        1,
        2,
        3,
        0,
        4,
        1,
        2,
        3,
        1,
        2,
        2,
        3,
        2,
        3,
        4,
        4,
        1,
        3,
        0,
        0,
        1,
        3,
        2,
        2,
        1,
        3,
        11,
        0,
        2,
        2,
        3,
        2,
        8,
        3,
        4,
        3,
        5,
        4,
        5,
        4,
        1,
        3,
        2,
        1,
        2,
        4,
        5,
        4,
        2,
        3,
        4,
        3,
        2,
        4,
        3,
        2,
        3,
        7,
        6,
        4,
        3,
        4,
        4,
        3,
        5,
        1,
        1,
        5,
        2,
        2,
        1,
        2,
        1,
    ]
)

n_vec = np.array([1, 2, 5, 10, 50, 100, 200])

x_totals = y_vec.cumsum()[n_vec - 1]

posteriors: Gamma = poisson_gamma(x_total=x_totals, n=n_vec, prior=prior)

# Figure 3: sequential posterior updates
fig, axes = plt.subplots(ncols=2, nrows=4, figsize=(8, 12))

ax: plt.Axes = axes[0, 0]
ax.set_title("Prior")
prior.plot_pdf(ax=ax, color="orange")
ax.axvline(x=lambda_true, color="black", linestyle="--")

for i, n_crnt in enumerate(n_vec):
    ax: plt.Axes = axes.flat[i + 1]

    ax.set_title(f"n={n_crnt}")
    posteriors[i].set_bounds(0, 7).plot_pdf(ax=ax, color="violet")
    ax.axvline(x=lambda_true, color="black", linestyle="--")

fig.tight_layout()
fig.savefig(f"{IMAGES_DIR}/poisson-gamma-updates.png", dpi=150)
plt.close(fig)

# Figure 4: sequential predictive updates
posterior_predictives: NegativeBinomial = poisson_gamma_predictive(
    distribution=posteriors,
)

fig, axes = plt.subplots(ncols=2, nrows=4, figsize=(8, 12))

ax = axes[0, 0]
ax.set_title("Marginal likelihood")
prior_predictive: NegativeBinomial = poisson_gamma_predictive(
    distribution=prior,
)
prior_predictive.set_bounds(0, 15).plot_pmf(
    ax=ax,
    color="violet",
    label="prior predictive",
)
true_dist.plot_pmf(
    ax=ax,
    color="mediumseagreen",
    label="true distribution",
)
ax.set_ylim(0, 0.5)
ax.legend()

for i, n_crnt in enumerate(n_vec):
    ax: plt.Axes = axes.flat[i + 1]

    ax.set_title(f"n={n_crnt}")
    posterior_predictives[i].set_bounds(0, 15).plot_pmf(
        ax=ax,
        color="violet",
        label="posterior predictive",
    )
    true_dist.plot_pmf(
        ax=ax,
        color="mediumseagreen",
        label="true distribution",
    )
    ax.set_ylim(0, 0.5)
    ax.legend()

fig.tight_layout()
fig.savefig(f"{IMAGES_DIR}/poisson-gamma-predictive-updates.png", dpi=150)
plt.close(fig)

# Figure 5: all updates on one plot
fig, ax = plt.subplots()

vectorized_posterior = posteriors.set_bounds(0, 7)

prior.plot_pdf(ax=ax, color="orange", label="prior")
vectorized_posterior.plot_pdf(
    ax=ax,
    color=["violet"] * len(n_vec),
    label=lambda i: f"posterior, n={n_vec[i - 1]}",
)

# the book plots these on the scale ylim = c(0, 3.2)
ax.set_ylim(0, 3.2)
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel(r"$p(\lambda|y)$")
ax.legend()
fig.savefig(f"{IMAGES_DIR}/poisson-gamma-vectorized.png", dpi=150)
plt.close(fig)

print("poisson-gamma example images generated")
