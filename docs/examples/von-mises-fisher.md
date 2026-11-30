---
comments: true
---
# Von Mises-Fisher Conjugacy Status

The circular von Mises models are supported (see `von_mises_known_concentration`
and `von_mises_known_direction`). The multivariate generalization, the von
Mises-Fisher distribution on the unit sphere, is not. This page documents why
and what a conjugate treatment would require.

## What a von Mises-Fisher conjugate update looks like

For observations $x_1, \dots, x_n$ on the unit sphere with unknown mean
direction $\mu$ and known concentration $\kappa$, the likelihood is

$$
p(x \mid \mu) \propto \exp \left( \kappa \, \mu^\top \sum_{i=1}^n x_i \right)
$$

A power prior of the form

$$
\pi(\mu) \propto \exp \left( \kappa_0 \, \mu_0^\top \mu \right)
$$

combines with the likelihood to give a posterior of the same exponential
form, proportional to
$\exp \left( (\kappa \bar{x}_s + \kappa_0 \mu_0)^\top \mu \right)$
where $\bar{x}_s$ is the sum of the observations. In this limited sense the
model is partially conjugate: the unnormalized posterior keeps the power prior
form with an updated direction and concentration.

## Why it is not in the library

The normalizing constant is a ratio of modified Bessel functions of the first
kind, written $C_p(\kappa)$ for dimension $p$. Unlike the circular von Mises
case, this constant is not tractable in closed form, so the posterior is
available only up to proportionality. Closed-form posterior updates of the kind
the library provides (returning a `conjugate.distributions` object with a
SciPy-backed `dist`) are therefore not possible, and no von Mises-Fisher model
is implemented.

A practical treatment would pair the power prior form with sampling-based
inference, for example rejection sampling or MCMC on the sphere, which is
outside the scope of this library's no-MCMC design.

## References

- Mardia and El-Atoum (1976), Biometrika,
  [doi:10.1093/biomet/63.1.203](https://doi.org/10.1093/biomet/63.1.203)
- Hornik and Grun (2013), Journal of Statistical Planning and Inference,
  [doi:10.1016/j.jspi.2012.11.003](https://doi.org/10.1016/j.jspi.2012.11.003)
