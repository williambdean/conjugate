---
comments: true
---

# Poisson-Gamma Model

This example is a port of the Poisson-gamma model from

> Ville Hyvönen & Topias Tolonen (2019).
> [_Bayesian Inference 2019_, Chapter 2: Conjugate distributions](https://vioshyvo.github.io/Bayesian_inference/conjugate-distributions.html),
> sections 2.1.1 (Example: Poisson-gamma model) and 2.1.2 (Example: prediction
> in Poisson-gamma model).

The original example is written in R; here we work through the same data, the
same prior and the same figures in Python with `conjugate-models`. To stay
faithful to the book, the data below is the exact sample generated in the book
with `set.seed(111111)` in R, which cannot be reproduced with a Python random
number generator, so it is hardcoded.

## Import modules

Import the required distributions:

- `Gamma`: prior for the Poisson rate $\lambda$
- `Poisson`: the true generating distribution of the data
- `NegativeBinomial`: the posterior predictive distribution of the model

and the model functions:

- `poisson_gamma`: posterior distribution from prior and data
- `poisson_gamma_predictive`: predictive distribution of the model

```python
from conjugate.distributions import Gamma, NegativeBinomial, Poisson
from conjugate.models import poisson_gamma, poisson_gamma_predictive

import matplotlib.pyplot as plt
import numpy as np
```

## Observed Data

The observations are counts, which can in principle take any non-negative
integer value, so it is natural to model them as independent Poisson
distributed random variables

$$ Y_1, \dots, Y_n \sim \text{Poisson}(\lambda) \perp\!\!\!\perp | \lambda $$

The data in the book comes from $\text{Poisson}(3)$ with $n = 5$, generated in
R with `set.seed(111111)`:

```python
n = 5
lambda_true = 3.0

# y <- rpois(n, lambda_true) with set.seed(111111) in R
y = np.array([4, 3, 11, 3, 6])
```

Now we actually know that the true generating distribution of our observations
$y = (4, 3, 11, 3, 6)$ is $\text{Poisson}(3)$; but let's forget this for a
moment, and proceed with the inference.

## Prior

The parameter of the Poisson distribution can in principle be any positive real
number, so we want a prior whose support is $(0, \infty)$, assigning a non-zero
density for all the possible parameter values. A gamma distribution is a
convenient choice, and it turns out to be a conjugate prior for the Poisson
distribution, so the posterior can be solved in closed form.

Following the book, the hyperparameters are set to $\alpha = 1$ and $\beta = 1$:

$$ \lambda \sim \text{Gamma}(\alpha, \beta) $$

```python
prior = Gamma(alpha=1, beta=1)
```

## Bayesian Inference

### Posterior Distribution

The likelihood of the independent observations is

$$ p(\mathbf{y} | \lambda) \propto \lambda^{n \bar{y}} e^{-n \lambda} $$

which, multiplied with the gamma prior, is recognized as the kernel of a gamma
distribution. The posterior is

$$ \lambda | \mathbf{Y} \sim \text{Gamma}(\alpha + n \bar{y}, \beta + n) $$

Instead of remembering the formula, we get the posterior with `poisson_gamma`
using the sufficient statistics `x_total` and `n`:

```python
posterior: Gamma = poisson_gamma(x_total=y.sum(), n=n, prior=prior)
```

### Prior and Posterior

The book plots the prior and posterior on the grid
`lambda <- seq(0, 7, by = 0.01)`. With `conjugate-models` there is no need to
create the grid by hand: we set the plotting bounds and the distributions plot
themselves.

```python
# Figure
fig, ax = plt.subplots()

prior = prior.set_bounds(0, 7)
posterior = posterior.set_bounds(0, 7)

prior.plot_pdf(ax=ax, color="orange", label="prior")
posterior.plot_pdf(ax=ax, color="violet", label="posterior")

ax.axvline(x=lambda_true, color="black", linestyle="--")
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel(r"$p(\lambda|y)$")
```

![Poisson-Gamma Prior and Posterior](../images/poisson-gamma-prior-posterior.png)

### Prediction

With the posterior in hand, the posterior predictive distribution for one new
observation $\tilde{Y}_1$ can also be solved in closed form:

$$ \tilde{Y}_1 | \mathbf{Y} \sim \text{Neg-Bin}\left(\alpha_1, \frac{\beta_1}{\beta_1 + 1}\right) $$

where $\alpha_1 = \alpha + n \bar{y}$ and $\beta_1 = \beta + n$. We get it with
`poisson_gamma_predictive`, which returns the negative binomial distribution
with the matching parameterization:

```python
posterior_predictive: NegativeBinomial = poisson_gamma_predictive(
    distribution=posterior,
)
```

Comparing the posterior predictive with the true generating distribution, on
the book's grid `y_grid <- 0:15`:

```python
# Figure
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
```

![Poisson-Gamma Predictive](../images/poisson-gamma-predictive.png)

The same derivation with the prior instead of the posterior parameters gives
the marginal likelihood for one observation $Y_1$, which is
$\text{Neg-Bin}(\alpha, \beta / (\beta + 1))$. Every time we can solve the
posterior distribution in closed form, we can also solve the posterior
predictive distribution.

## Sequential Updates

As the sample size grows, the data starts to influence the posterior more and
more, until at the limit the posterior is determined purely by the data.

We draw a larger data set of $n_\text{total} = 200$ observations from the same
generating distribution, using the same seed as the book, so that the first 5
observations stay the same:

```python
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
```

The sufficient statistics of the first $n$ observations are the running sums of
the data:

```python
x_totals = y_vec.cumsum()[n_vec - 1]
```

Thanks to the vectorized inputs of `conjugate-models`, we do not need to loop
over the sample sizes in order to compute the posteriors: one call to
`poisson_gamma` updates the prior with all of the sample sizes at once. The
result is a single `Gamma` distribution holding all seven posteriors, which we
can index into with `posterior[i]` for each panel of the book's figure.

```python
posteriors: Gamma = poisson_gamma(x_total=x_totals, n=n_vec, prior=prior)

# Figure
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
```

![Poisson-Gamma Sequential Updates](../images/poisson-gamma-updates.png)

The same sequential update for the posterior predictive distribution, also
computed in a single vectorized call and indexed per panel:

```python
posterior_predictives: NegativeBinomial = poisson_gamma_predictive(
    distribution=posteriors,
)

# Figure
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

fig.tight_layout()
```

![Poisson-Gamma Predictive Updates](../images/poisson-gamma-predictive-updates.png)

## All Updates on One Plot

The vectorized posteriors can also be plotted directly on a single axis, since
the plotting methods support array valued parameters. This gives a compact
version of the sequential update story from the previous section, on the same
vertical scale as the book's figure.

```python
# Figure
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
```

![Poisson-Gamma Vectorized Updates](../images/poisson-gamma-vectorized.png)

## References

- Hyvönen, V. & Tolonen, T. (2019). _Bayesian Inference 2019_. Section 2.1
  "One-parameter conjugate models".
  <https://vioshyvo.github.io/Bayesian_inference/conjugate-distributions.html>
