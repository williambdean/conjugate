"""For more on these models, check out the <a href=https://en.wikipedia.org/wiki/Conjugate_prior#Table_of_conjugate_distributions>Conjugate Prior Wikipedia Table</a>

# Supported Likelihoods

## Discrete

- Bernoulli / Binomial
- Categorical / Multinomial
- Geometric
- Hypergeometric
- Negative Binomial
- Poisson

## Continuous

- Beta
- Exponential
- Frechet
- Gamma
- Inverse Gamma
- Inverse Gaussian
- Levy
- Linear Regression (Normal)
- Lindley
- Unit Lindley
- Weighted Gamma
- Log Normal
- Maxwell-Boltzmann
- Nakagami
- Multivariate Normal
- Normal
- Pareto
- Rayleigh
- Uniform
- Von Mises
- Weibull

# Model Functions

Below are the supported models:

"""

import warnings
from collections.abc import Callable
from functools import wraps
from types import UnionType

import numpy as np

from conjugate._typing import NUMERIC
from conjugate.distributions import (
    Bernoulli,
    Beta,
    BetaBinomial,
    BetaGeometric,
    BetaNegativeBinomial,
    BetaPrime,
    BetaProportional,
    Binomial,
    CompoundGamma,
    Dirichlet,
    DirichletMultinomial,
    Exponential,
    Frechet,
    Gamma,
    GammaKnownRateProportional,
    GammaProportional,
    Geometric,
    Hypergeometric,
    InverseGamma,
    InverseGaussian,
    InverseWishart,
    Levy,
    Lindley,
    LogNormal,
    Lomax,
    MaxwellBoltzmann,
    Multinomial,
    MultivariateNormal,
    MultivariateStudentT,
    Nakagami,
    NegativeBinomial,
    Normal,
    NormalGamma,
    NormalInverseGamma,
    NormalInverseWishart,
    Pareto,
    Poisson,
    Rayleigh,
    ScaledInverseChiSquared,
    StudentT,
    Uniform,
    UnitLindley,
    VonMises,
    VonMisesKnownConcentration,
    VonMisesKnownDirectionProportional,
    Weibull,
    WeightedGamma,
)


def add_associated_likelihood(name):
    def decorator(func: Callable) -> Callable:
        """Decorator to add an associated distribution to the function."""
        func.associated_likelihood = name
        return func

    return decorator


def validate_type(func, parameter: str):
    expected_type = func.__annotations__.get(parameter, None)

    @wraps(func)
    def wrapper(*args, **kwargs):
        if expected_type is not None:
            parameter_value = kwargs.get(parameter, None)
            recieved_type = type(parameter_value)
            if not isinstance(parameter_value, expected_type):
                if isinstance(expected_type, UnionType):
                    type_name = str(expected_type)
                else:
                    type_name = expected_type.__name__
                msg = (
                    f"Expected {parameter} to be of type {type_name!r}, "
                    f"got {recieved_type.__name__!r} instead."
                )
                raise ValueError(msg)

        return func(*args, **kwargs)

    return wrapper


def validate_prior_type(func):
    return validate_type(func, "prior")


def validate_distribution_type(func):
    return validate_type(func, "distribution")


def get_binomial_beta_posterior_params(
    alpha_prior: NUMERIC,
    beta_prior: NUMERIC,
    n: NUMERIC,
    x: NUMERIC,
) -> tuple[NUMERIC, NUMERIC]:
    alpha_post = alpha_prior + x
    beta_post = beta_prior + (n - x)

    return alpha_post, beta_post


@add_associated_likelihood(Binomial)
@validate_prior_type
def binomial_beta(*, n: NUMERIC, x: NUMERIC, prior: Beta) -> Beta:
    """Posterior distribution for a binomial likelihood with a beta prior.

    Args:
        n: total number of trials
        x: successes from that trials
        prior: Beta distribution prior

    Returns:
        Beta distribution posterior

    Examples:
        A / B test example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Beta
        from conjugate.models import binomial_beta

        impressions = np.array([100, 250])
        clicks = np.array([10, 35])

        prior = Beta(1, 1)

        posterior = binomial_beta(n=impressions, x=clicks, prior=prior)

        ax = plt.subplot(111)
        posterior.set_bounds(0, 0.5).plot_pdf(ax=ax, label=["A", "B"])
        prior.set_bounds(0, 0.5).plot_pdf(ax=ax, label="prior")
        ax.legend()
        ```

        <!--
        plt.savefig("./docs/images/docstrings/binomial_beta.png")
        plt.close()
        -->

        ![binomial_beta](./images/docstrings/binomial_beta.png)

    """
    alpha_post, beta_post = get_binomial_beta_posterior_params(
        prior.alpha, prior.beta, n, x
    )

    return Beta(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Binomial)
@validate_distribution_type
def binomial_beta_predictive(*, n: NUMERIC, distribution: Beta) -> BetaBinomial:
    """Posterior predictive distribution for a binomial likelihood with a beta prior.

    Args:
        n: number of trials
        distribution: Beta distribution

    Returns:
        BetaBinomial predictive distribution

    Examples:
        A / B test example with 100 new impressions

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Beta
        from conjugate.models import binomial_beta, binomial_beta_predictive

        impressions = np.array([100, 250])
        clicks = np.array([10, 35])

        prior = Beta(1, 1)
        posterior = binomial_beta(n=impressions, x=clicks, prior=prior)
        posterior_predictive = binomial_beta_predictive(n=100, distribution=posterior)


        ax = plt.subplot(111)
        ax.set_title("Posterior Predictive Distribution with 100 new impressions")
        posterior_predictive.set_bounds(0, 50).plot_pmf(
            ax=ax,
            label=["A", "B"],
        )
        ```

        <!--
        plt.savefig("./docs/images/docstrings/binomial_beta_predictive.png")
        plt.close()
        -->

        ![binomial_beta_predictive](./images/docstrings/binomial_beta_predictive.png)
    """
    return BetaBinomial(n=n, alpha=distribution.alpha, beta=distribution.beta)


@add_associated_likelihood(Bernoulli)
@validate_prior_type
def bernoulli_beta(*, x: NUMERIC, prior: Beta) -> Beta:
    """Posterior distribution for a bernoulli likelihood with a beta prior.

    Args:
        x: successes from a single trial
        prior: Beta distribution prior

    Returns:
        Beta distribution posterior

    Examples:
       Information gain from a single coin flip

        ```python
        from conjugate.distributions import Beta
        from conjugate.models import bernoulli_beta

        prior = Beta(1, 1)

        # Positive outcome
        x = 1
        posterior = bernoulli_beta(x=x, prior=prior)

        posterior.dist.ppf([0.025, 0.975])
        # array([0.15811388, 0.98742088])
        ```

    """
    return binomial_beta(n=1, x=x, prior=prior)


@add_associated_likelihood(Bernoulli)
@validate_distribution_type
def bernoulli_beta_predictive(*, distribution: Beta) -> BetaBinomial:
    """Predictive distribution for a bernoulli likelihood with a beta prior.

    Use for either prior or posterior predictive distribution.

    Args:
        distribution: Beta distribution

    Returns:
        BetaBinomial predictive distribution

    """
    return binomial_beta_predictive(n=1, distribution=distribution)


@add_associated_likelihood(Bernoulli)
@validate_prior_type
def bernoulli_beta_prime(*, x: NUMERIC, prior: BetaPrime) -> BetaPrime:
    """Posterior for a bernoulli likelihood with a beta prime prior.

    The bernoulli likelihood parameterized in odds lam = p / (1 - p) is
    conjugate to a beta prime prior. This is the same conjugate update
    as `bernoulli_beta`, just expressed in odds coordinates: a
    BetaPrime(alpha, beta) prior with n1 successes and n0 failures
    gives a BetaPrime(alpha + n1, beta + n0) posterior.

    No predictive function is provided here. The posterior predictive
    in odds space is not a standard named distribution, so the
    predictive path runs through transforming the posterior to
    probability space: if lam ~ BetaPrime(alpha, beta) then
    p = lam / (1 + lam) ~ Beta(alpha, beta), and `bernoulli_beta_predictive`
    applies from there.

    Args:
        x: successes from a single trial
        prior: BetaPrime distribution prior on the odds

    Returns:
        BetaPrime distribution posterior on the odds

    Examples:
       Information gain from a single coin flip in odds space

        ```python
        from conjugate.distributions import BetaPrime
        from conjugate.models import bernoulli_beta_prime

        prior = BetaPrime(1, 1)

        # Positive outcome
        x = 1
        posterior = bernoulli_beta_prime(x=x, prior=prior)

        posterior.dist.ppf([0.025, 0.975])
        # array([ 0.18780911, 78.49683532])
        ```

    """
    alpha_post = prior.alpha + x
    beta_post = prior.beta + (1 - x)

    return BetaPrime(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(NegativeBinomial)
@validate_prior_type
def negative_binomial_beta(*, r: NUMERIC, n: NUMERIC, x: NUMERIC, prior: Beta) -> Beta:
    """Posterior distribution for a negative binomial likelihood with a beta prior.

    Assumed known number of failures r

    Args:
        r: number of failures
        n: number of trials
        x: number of successes
        prior: Beta distribution prior

    Returns:
        Beta distribution posterior

    """
    alpha_post = prior.alpha + (r * n)
    beta_post = prior.beta + x

    return Beta(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(NegativeBinomial)
@validate_distribution_type
def negative_binomial_beta_predictive(
    *,
    r: NUMERIC,
    distribution: Beta,
) -> BetaNegativeBinomial:
    """Predictive distribution for a negative binomial likelihood with a beta prior

    Assumed known number of failures r

    Args:
        r: number of failures
        distribution: Beta distribution

    Returns:
        BetaNegativeBinomial predictive distribution

    """
    return BetaNegativeBinomial(n=r, alpha=distribution.alpha, beta=distribution.beta)


@add_associated_likelihood(Hypergeometric)
@validate_prior_type
def hypergeometric_beta_binomial(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    prior: BetaBinomial,
) -> BetaBinomial:
    """Hypergeometric likelihood with a BetaBinomial prior.

    The total population size is N and is known. Encode it in the BetaBinomial
        prior as n=N

    Args:
        x_total: sum of all trials outcomes
        n: total number of trials
        prior: BetaBinomial prior
            n is the known N / total population size

    Returns:
        BetaBinomial posterior distribution

    """
    n = prior.n
    alpha_post = prior.alpha + x_total
    beta_post = prior.beta + (n - x_total)

    return BetaBinomial(n=n, alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Geometric)
@validate_prior_type
def geometric_beta(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    prior: Beta,
    one_start: bool = True,
) -> Beta:
    """Posterior distribution for a geometric likelihood with a beta prior.

    Args:
        x_total: sum of all trials outcomes
        n: total number of trials
        prior: Beta distribution prior
        one_start: whether to outcomes start at 1, defaults to True. False is 0 start.
            one_start is equivalent to number of Bernoulli trails before
            the first success.

    Returns:
        Beta distribution posterior

    Examples:
        Number of usages until user has good experience

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Beta
        from conjugate.models import geometric_beta

        data = np.array([3, 1, 1, 3, 2, 1])

        prior = Beta(1, 1)
        posterior = geometric_beta(x_total=data.sum(), n=data.size, prior=prior)

        ax = plt.subplot(111)
        posterior.set_bounds(0, 1).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, 1).plot_pdf(ax=ax, label="prior")
        ax.legend()
        ax.set(xlabel="chance of good experience")
        ```
        <!--
        plt.savefig("./docs/images/docstrings/geometric_beta.png")
        plt.close()
        -->

        ![geometric_beta](./images/docstrings/geometric_beta.png)

    """
    alpha_post = prior.alpha + n
    beta_post = prior.beta + x_total

    if one_start:
        beta_post = beta_post - n

    return Beta(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Geometric)
@validate_distribution_type
def geometric_beta_predictive(
    *,
    distribution: Beta,
    one_start: bool = True,
) -> BetaGeometric:
    """Predictive distribution for a geometric likelihood with a beta prior.

    Args:
        distribution: Beta distribution
        one_start: whether to outcomes start at 1, defaults to True. False is 0 start.
            one_start is equivalent to number of Bernoulli trails before
            the first success.

    Returns:
        BetaGeometric predictive distribution

    """

    return BetaGeometric(
        alpha=distribution.alpha,
        beta=distribution.beta,
        one_start=one_start,
    )


def get_dirichlet_posterior_params(alpha_prior: NUMERIC, x: NUMERIC) -> NUMERIC:
    try:
        return alpha_prior + x
    except TypeError:
        return [alpha_prior_i + x_i for alpha_prior_i, x_i in zip(alpha_prior, x)]


def get_categorical_dirichlet_posterior_params(
    *,
    alpha_prior: NUMERIC,
    x: NUMERIC,
) -> NUMERIC:
    return get_dirichlet_posterior_params(alpha_prior, x)


@validate_prior_type
def categorical_dirichlet(*, x: NUMERIC, prior: Dirichlet) -> Dirichlet:
    """Posterior distribution of Categorical model with Dirichlet prior.

    Args:
        x: counts
        prior: Dirichlet prior on the counts

    Returns:
        Dirichlet posterior distribution

    """
    alpha_post = get_dirichlet_posterior_params(prior.alpha, x)

    return Dirichlet(alpha=alpha_post)


@validate_distribution_type
def categorical_dirichlet_predictive(
    *,
    distribution: Dirichlet,
    n: NUMERIC = 1,
) -> DirichletMultinomial:
    """Predictive distribution of Categorical model with Dirichlet distribution.

    Args:
        distribution: Dirichlet distribution
        n: Number of trials for each sample, defaults to 1.

    Returns:
        DirichletMultinomial distribution related to predictive

    """

    return DirichletMultinomial(n=n, alpha=distribution.alpha)


def get_multi_categorical_dirichlet_posterior_params(
    *,
    alpha_prior: NUMERIC,
    x: NUMERIC,
) -> NUMERIC:
    return get_dirichlet_posterior_params(alpha_prior, x)


@add_associated_likelihood(Multinomial)
@validate_prior_type
def multinomial_dirichlet(*, x: NUMERIC, prior: Dirichlet) -> Dirichlet:
    """Posterior distribution of Multinomial model with Dirichlet prior.

    Args:
        x: counts
        prior: Dirichlet prior on the counts

    Returns:
        Dirichlet posterior distribution

    Examples:
        Personal preference for ice cream flavors

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Dirichlet
        from conjugate.models import multinomial_dirichlet

        kinds = ["chocolate", "vanilla", "strawberry"]
        data = np.array(
            [
                [5, 2, 1],
                [3, 1, 0],
                [3, 2, 0],
            ]
        )

        prior = Dirichlet([1, 1, 1])
        posterior = multinomial_dirichlet(x=data.sum(axis=0), prior=prior)

        ax = plt.subplot(111)
        posterior.plot_pdf(ax=ax, label=kinds)
        ax.legend()
        ax.set(xlabel="Flavor Preference")
        ```

        <!--
        plt.savefig("./docs/images/docstrings/multinomial_dirichlet.png")
        plt.close()
        -->

        ![multinomial_dirichlet](./images/docstrings/multinomial_dirichlet.png)

    """
    alpha_post = get_dirichlet_posterior_params(prior.alpha, x)

    return Dirichlet(alpha=alpha_post)


@add_associated_likelihood(Multinomial)
@validate_distribution_type
def multinomial_dirichlet_predictive(
    *,
    distribution: Dirichlet,
    n: NUMERIC = 1,
) -> DirichletMultinomial:
    """Predictive distribution of Multinomial model with Dirichlet distribution.

    Args:
        distribution: Dirichlet distribution
        n: Number of trials for each sample, defaults to 1.

    Returns:
        DirichletMultinomial distribution related to predictive

    """

    return DirichletMultinomial(n=n, alpha=distribution.alpha)


def get_poisson_gamma_posterior_params(
    *,
    alpha: NUMERIC,
    beta: NUMERIC,
    x_total: NUMERIC,
    n: NUMERIC,
) -> tuple[NUMERIC, NUMERIC]:
    alpha_post = alpha + x_total
    beta_post = beta + n

    return alpha_post, beta_post


@add_associated_likelihood(Poisson)
@validate_prior_type
def poisson_gamma(*, x_total: NUMERIC, n: NUMERIC, prior: Gamma) -> Gamma:
    """Posterior distribution for a poisson likelihood with a gamma prior.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        prior: Gamma prior

    Returns:
        Gamma posterior distribution

    """
    alpha_post, beta_post = get_poisson_gamma_posterior_params(
        alpha=prior.alpha, beta=prior.beta, x_total=x_total, n=n
    )

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Poisson)
@validate_distribution_type
def poisson_gamma_predictive(
    *,
    distribution: Gamma,
    n: NUMERIC = 1,
) -> NegativeBinomial:
    """Predictive distribution for a poisson likelihood with a gamma distribution.

    Args:
        distribution: Gamma distribution
        n: Number of trials for each sample, defaults to 1.
            Can be used to scale the distributions to a different unit of time.

    Returns:
        NegativeBinomial distribution related to predictive

    """
    n = n * distribution.alpha
    p = distribution.beta / (1 + distribution.beta)

    return NegativeBinomial(n=n, p=p)


def get_exponential_gamma_posterior_params(
    *,
    alpha: NUMERIC,
    beta: NUMERIC,
    x_total: NUMERIC,
    n: NUMERIC,
) -> tuple[NUMERIC, NUMERIC]:
    alpha_post = alpha + n
    beta_post = beta + x_total

    return alpha_post, beta_post


@add_associated_likelihood(Exponential)
@validate_prior_type
def exponential_gamma(*, x_total: NUMERIC, n: NUMERIC, prior: Gamma) -> Gamma:
    """Posterior distribution for an exponential likelihood with a gamma prior.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        prior: Gamma prior

    Returns:
        Gamma posterior distribution

    """
    alpha_post, beta_post = get_exponential_gamma_posterior_params(
        alpha=prior.alpha, beta=prior.beta, x_total=x_total, n=n
    )

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Exponential)
@validate_distribution_type
def exponential_gamma_predictive(*, distribution: Gamma) -> Lomax:
    """Predictive distribution for an exponential likelihood with a gamma distribution

    Args:
        distribution: Gamma distribution

    Returns:
        Lomax distribution related to predictive

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Exponential, Gamma
        from conjugate.models import exponential_gamma, exponential_gamma_predictive

        true = Exponential(1)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(1, 1)

        posterior = exponential_gamma(n=n_samples, x_total=data.sum(), prior=prior)

        prior_predictive = exponential_gamma_predictive(distribution=prior)
        posterior_predictive = exponential_gamma_predictive(distribution=posterior)

        ax = plt.subplot(111)
        prior_predictive.set_bounds(0, 2.5).plot_pdf(ax=ax, label="prior predictive")
        true.set_bounds(0, 2.5).plot_pdf(ax=ax, label="true distribution")
        posterior_predictive.set_bounds(0, 2.5).plot_pdf(
            ax=ax, label="posterior predictive"
        )
        ax.legend()
        ```

        <!--
        plt.savefig("./docs/images/docstrings/exponential_gamma_predictive.png")
        plt.close()
        -->

        ![exponential_gamma_predictive](./images/docstrings/exponential_gamma_predictive.png)
    """
    return Lomax(alpha=distribution.alpha, lam=distribution.beta)


@add_associated_likelihood(Gamma)
@validate_prior_type
def gamma_known_shape(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    alpha: NUMERIC,
    prior: Gamma,
) -> Gamma:
    """Gamma likelihood with a gamma prior.

    The shape parameter of the likelihood is assumed to be known.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        alpha: known shape parameter
        prior: Gamma prior

    Returns:
        Gamma posterior distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Gamma
        from conjugate.models import gamma_known_shape

        known_shape = 2
        unknown_rate = 5
        true = Gamma(known_shape, unknown_rate)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(1, 1)

        posterior = gamma_known_shape(
            n=n_samples,
            x_total=data.sum(),
            alpha=known_shape,
            prior=prior,
        )

        bound = 10
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(unknown_rate, color="black", linestyle="--", label="true rate")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/gamma_known_shape.png")
        plt.close()
        -->

        ![gamma_known_shape](./images/docstrings/gamma_known_shape.png)

    """
    alpha_post = prior.alpha + n * alpha
    beta_post = prior.beta + x_total

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Gamma)
@validate_distribution_type
def gamma_known_shape_predictive(
    *,
    distribution: Gamma,
    alpha: NUMERIC,
) -> CompoundGamma:
    """Predictive distribution for a gamma likelihood with a gamma distribution

    Integrating out the rate of a Gamma likelihood against a Gamma prior
    leaves a beta prime kernel. The result is returned as CompoundGamma,
    the library's name for the scaled BetaPrime distribution; the two
    classes produce the same density.

    Args:
        distribution: Gamma distribution
        alpha: known shape parameter

    Returns:
        CompoundGamma distribution related to predictive

    """
    return CompoundGamma(alpha=alpha, beta=distribution.alpha, lam=distribution.beta)


@add_associated_likelihood(InverseGamma)
@validate_prior_type
def inverse_gamma_known_rate(
    *,
    reciprocal_x_total: NUMERIC,
    n: NUMERIC,
    alpha: NUMERIC,
    prior: Gamma,
) -> Gamma:
    """Inverse Gamma likelihood with a known rate and unknown inverse scale.

    Args:
        reciprocal_x_total: sum of all outcomes reciprocals
        n: total number of samples in x_total
        alpha: known rate parameter
        prior: Gamma prior

    Returns:
        Gamma posterior distribution

    """
    alpha_post = prior.alpha + n * alpha
    beta_post = prior.beta + reciprocal_x_total

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Normal)
@validate_prior_type
def normal_known_variance(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    var: NUMERIC,
    prior: Normal,
) -> Normal:
    """Posterior distribution for a normal likelihood with known variance and a normal prior on mean.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        var: known variance
        prior: Normal prior for mean

    Returns:
        Normal posterior distribution for the mean

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Normal
        from conjugate.models import normal_known_variance

        unknown_mu = 0
        known_var = 2.5
        true = Normal(unknown_mu, known_var**0.5)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Normal(0, 10)

        posterior = normal_known_variance(
            n=n_samples,
            x_total=data.sum(),
            var=known_var,
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(-bound, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(-bound, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(unknown_mu, color="black", linestyle="--", label="true mu")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/normal_known_variance.png")
        plt.close()
        -->

        ![normal_known_variance](./images/docstrings/normal_known_variance.png)

    """
    mu_post = ((prior.mu / prior.sigma**2) + (x_total / var)) / (
        (1 / prior.sigma**2) + (n / var)
    )

    var_post = 1 / ((1 / prior.sigma**2) + (n / var))

    return Normal(mu=mu_post, sigma=var_post**0.5)


@add_associated_likelihood(Normal)
@validate_distribution_type
def normal_known_variance_predictive(*, var: NUMERIC, distribution: Normal) -> Normal:
    """Predictive distribution for a normal likelihood with known variance and a normal distribution on mean.

    Args:
        var: known variance
        distribution: Normal distribution for the mean

    Returns:
        Normal predictive distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Normal
        from conjugate.models import (
            normal_known_variance,
            normal_known_variance_predictive,
        )

        unknown_mu = 0
        known_var = 2.5
        true = Normal(unknown_mu, known_var**0.5)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Normal(0, 10)

        posterior = normal_known_variance(
            n=n_samples, x_total=data.sum(), var=known_var, prior=prior
        )

        prior_predictive = normal_known_variance_predictive(
            var=known_var,
            distribution=prior,
        )
        posterior_predictive = normal_known_variance_predictive(
            var=known_var,
            distribution=posterior,
        )

        bound = 5
        ax = plt.subplot(111)
        true.set_bounds(-bound, bound).plot_pdf(ax=ax, label="true distribution")
        posterior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="posterior predictive"
        )
        prior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="prior predictive"
        )
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/normal_known_variance_predictive.png")
        plt.close()
        -->

        ![normal_known_variance_predictive](./images/docstrings/normal_known_variance_predictive.png)

    """
    var_posterior_predictive = var + distribution.sigma**2
    return Normal(mu=distribution.mu, sigma=var_posterior_predictive**0.5)


@add_associated_likelihood(Normal)
@validate_prior_type
def normal_known_precision(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    precision: NUMERIC,
    prior: Normal,
) -> Normal:
    """Posterior distribution for a normal likelihood with known precision and a normal prior on mean.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        precision: known precision
        prior: Normal prior for mean

    Returns:
        Normal posterior distribution for the mean

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Normal
        from conjugate.models import normal_known_precision

        unknown_mu = 0
        known_precision = 0.5
        true = Normal.from_mean_and_precision(unknown_mu, known_precision**0.5)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Normal(0, 10)

        posterior = normal_known_precision(
            n=n_samples, x_total=data.sum(), precision=known_precision, prior=prior
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(-bound, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(-bound, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(unknown_mu, color="black", linestyle="--", label="true mu")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/normal_known_precision.png")
        plt.close()
        -->

        ![normal_known_precision](./images/docstrings/normal_known_precision.png)

    """
    return normal_known_variance(
        x_total=x_total,
        n=n,
        var=1 / precision,
        prior=prior,
    )


@add_associated_likelihood(Normal)
@validate_distribution_type
def normal_known_precision_predictive(
    *,
    precision: NUMERIC,
    distribution: Normal,
) -> Normal:
    """Predictive distribution for a normal likelihood with known precision and a normal prior on mean.

    Args:
        precision: known precision
        distribution: Normal posterior distribution for the mean

    Returns:
        Normal predictive distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Normal
        from conjugate.models import (
            normal_known_precision,
            normal_known_precision_predictive,
        )

        unknown_mu = 0
        known_precision = 0.5
        true = Normal.from_mean_and_precision(unknown_mu, known_precision)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Normal(0, 10)

        posterior = normal_known_precision(
            n=n_samples, x_total=data.sum(), precision=known_precision, prior=prior
        )

        prior_predictive = normal_known_precision_predictive(
            precision=known_precision,
            distribution=prior,
        )
        posterior_predictive = normal_known_precision_predictive(
            precision=known_precision,
            distribution=posterior,
        )

        bound = 5
        ax = plt.subplot(111)
        true.set_bounds(-bound, bound).plot_pdf(ax=ax, label="true distribution")
        posterior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="posterior predictive"
        )
        prior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="prior predictive"
        )
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/normal_known_precision_predictive.png")
        plt.close()
        -->

        ![normal_known_precision_predictive](./images/docstrings/normal_known_precision_predictive.png)

    """
    return normal_known_variance_predictive(
        var=1 / precision,
        distribution=distribution,
    )


def _normal_known_mean_inverse_gamma_prior(
    *,
    x_total: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
    mu: NUMERIC,
    prior: InverseGamma,
) -> InverseGamma:
    alpha_post = prior.alpha + (n / 2)
    beta_post = prior.beta + (0.5 * (x2_total - (2 * mu * x_total) + (n * (mu**2))))

    return InverseGamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Normal)
@validate_prior_type
def normal_known_mean(
    *,
    x_total: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
    mu: NUMERIC,
    prior: InverseGamma | ScaledInverseChiSquared,
) -> InverseGamma | ScaledInverseChiSquared:
    """Posterior distribution for a normal likelihood with a known mean and a variance prior.

    Args:
        x_total: sum of all outcomes
        x2_total: sum of all outcomes squared
        n: total number of samples in x_total
        mu: known mean
        prior: InverseGamma or ScaledInverseChiSquared prior for variance

    Returns:
        InverseGamma or ScaledInverseChiSquared posterior for variance

    """
    inverse_gamma_input = isinstance(prior, InverseGamma)
    prior = prior if inverse_gamma_input else prior.to_inverse_gamma()

    posterior = _normal_known_mean_inverse_gamma_prior(
        x_total=x_total,
        x2_total=x2_total,
        n=n,
        mu=mu,
        prior=prior,
    )

    if not inverse_gamma_input:
        return ScaledInverseChiSquared.from_inverse_gamma(posterior)

    return posterior


@add_associated_likelihood(Normal)
@validate_distribution_type
def normal_known_mean_predictive(
    *,
    mu: NUMERIC,
    distribution: InverseGamma | ScaledInverseChiSquared,
) -> StudentT:
    """Predictive distribution for a normal likelihood with a known mean and a variance prior.

    Args:
        mu: known mean
        distribution: InverseGamma or ScaledInverseChiSquared prior

    Returns:
        StudentT predictive distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Normal, InverseGamma
        from conjugate.models import normal_known_mean, normal_known_mean_predictive

        unknown_var = 2.5
        known_mu = 0
        true = Normal(known_mu, unknown_var**0.5)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = InverseGamma(1, 1)

        posterior = normal_known_mean(
            n=n_samples,
            x_total=data.sum(),
            x2_total=(data**2).sum(),
            mu=known_mu,
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        prior_predictive = normal_known_mean_predictive(
            mu=known_mu,
            distribution=prior,
        )
        prior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="prior predictive"
        )
        true.set_bounds(-bound, bound).plot_pdf(ax=ax, label="true distribution")
        posterior_predictive = normal_known_mean_predictive(
            mu=known_mu,
            distribution=posterior,
        )
        posterior_predictive.set_bounds(-bound, bound).plot_pdf(
            ax=ax, label="posterior predictive"
        )
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/normal_known_mean_predictive.png")
        plt.close()
        -->

        ![normal_known_mean_predictive](./images/docstrings/normal_known_mean_predictive.png)

    """
    if isinstance(distribution, ScaledInverseChiSquared):
        distribution = distribution.to_inverse_gamma()

    return StudentT(
        mu=mu,
        sigma=(distribution.beta / distribution.alpha) ** 0.5,
        nu=2 * distribution.alpha,
    )


def _normal(
    x_total: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
    mu_0: NUMERIC,
    nu: NUMERIC,
    alpha: NUMERIC,
    beta: NUMERIC,
) -> tuple[NUMERIC, NUMERIC, NUMERIC, NUMERIC]:
    x_mean = x_total / n

    nu_post = nu + n
    mu_post = ((nu * mu_0) + (n * x_mean)) / nu_post

    alpha_post = alpha + (n / 2)
    beta_post = beta + 0.5 * ((mu_0**2) * nu + x2_total - (mu_post**2) * nu_post)

    return mu_post, nu_post, alpha_post, beta_post


@add_associated_likelihood(Normal)
@validate_prior_type
def normal(
    *,
    x_total: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
    prior: NormalInverseGamma | NormalGamma,
) -> NormalInverseGamma | NormalGamma:
    """Posterior distribution for a normal likelihood.

    Args:
        x_total: sum of all outcomes
        x2_total: sum of all outcomes squared
        n: total number of samples in x_total and x2_total
        prior: NormalInverseGamma or NormalGamma prior

    Returns:
        NormalInverseGamma or NormalGamma posterior distribution

    """
    if isinstance(prior, NormalInverseGamma) and prior.nu is None:
        raise ValueError("nu must be provided for the prior")

    mu_post, nu_post, alpha_post, beta_post = _normal(
        x_total=x_total,
        x2_total=x2_total,
        n=n,
        mu_0=prior.mu,
        nu=prior.lam if isinstance(prior, NormalGamma) else prior.nu,  # type: ignore
        alpha=prior.alpha,
        beta=prior.beta,
    )

    kwargs = (
        {
            "mu": mu_post,
            "lam": nu_post,
            "alpha": alpha_post,
            "beta": beta_post,
        }
        if isinstance(prior, NormalGamma)
        else {
            "mu": mu_post,
            "nu": nu_post,
            "alpha": alpha_post,
            "beta": beta_post,
        }
    )

    return prior.__class__(**kwargs)


@add_associated_likelihood(Normal)
@validate_prior_type
def normal_normal_inverse_gamma(
    *,
    x_total: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
    prior: NormalInverseGamma,
) -> NormalInverseGamma:
    """Posterior distribution for a normal likelihood with a normal inverse gamma prior.

    Derivation from paper [here](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf).

    Args:
        x_total: sum of all outcomes
        x2_total: sum of all outcomes squared
        n: total number of samples in x_total and x2_total
        prior: NormalInverseGamma prior

    Returns:
        NormalInverseGamma posterior distribution

    """
    warnings.warn(
        "This function is deprecated. Use 'normal' instead.",
        DeprecationWarning,
        stacklevel=1,
    )

    return normal(x_total=x_total, x2_total=x2_total, n=n, prior=prior)  # type: ignore


@add_associated_likelihood(Normal)
@validate_distribution_type
def normal_predictive(
    *,
    distribution: NormalInverseGamma | NormalGamma,
) -> StudentT:
    """Predictive distribution for Normal likelihood.

    Args:
        distribution: NormalInverseGamma or NormalGamma distribution

    Returns:
        StudentT predictive distribution

    """
    nu = (
        distribution.nu
        if isinstance(distribution, NormalInverseGamma)
        else distribution.lam
    )
    var = distribution.beta * (nu + 1) / (nu * distribution.alpha)
    return StudentT(
        mu=distribution.mu,
        sigma=var**0.5,
        nu=2 * distribution.alpha,
    )


@add_associated_likelihood(Normal)
@validate_distribution_type
def normal_normal_inverse_gamma_predictive(
    *,
    distribution: NormalInverseGamma,
) -> StudentT:
    """Predictive distribution for Normal likelihood.

    Args:
        distribution: NormalInverseGamma distribution

    Returns:
        StudentT predictive distribution

    """
    warnings.warn(
        "This function is deprecated. Use 'normal_predictive' instead.",
        DeprecationWarning,
        stacklevel=1,
    )
    return normal_predictive(distribution=distribution)


@validate_prior_type
def linear_regression(
    *,
    X: NUMERIC,
    y: NUMERIC,
    prior: NormalInverseGamma,
    inv: Callable = np.linalg.inv,
) -> NormalInverseGamma:
    """Posterior distribution for a linear regression model with a normal inverse gamma prior.

    Derivation taken from this blog [here](https://gregorygundersen.com/blog/2020/02/04/bayesian-linear-regression/).

    Args:
        X: design matrix
        y: response vector
        prior: NormalInverseGamma prior
        inv: function to invert matrix, defaults to np.linalg.inv

    Returns:
        NormalInverseGamma posterior distribution

    """
    N = X.shape[0]

    delta = inv(prior.delta_inverse)

    delta_post = (X.T @ X) + delta
    delta_post_inverse = inv(delta_post)

    mu_post = (
        # (B, B)
        delta_post_inverse
        # (B, 1)
        # (B, B) * (B, 1) +  (B, N) * (N, 1)
        @ (delta @ prior.mu + X.T @ y)
    )

    alpha_post = prior.alpha + (0.5 * N)
    beta_post = prior.beta + (
        0.5
        * (
            (y.T @ y)
            # (1, B) * (B, B) * (B, 1)
            + (prior.mu.T @ delta @ prior.mu)
            # (1, B) * (B, B) * (B, 1)
            - (mu_post.T @ delta_post @ mu_post)
        )
    )

    return NormalInverseGamma(
        mu=mu_post, delta_inverse=delta_post_inverse, alpha=alpha_post, beta=beta_post
    )


@validate_distribution_type
def linear_regression_predictive(
    *,
    distribution: NormalInverseGamma,
    X: NUMERIC,
    eye: Callable = np.eye,
) -> MultivariateStudentT:
    """Predictive distribution for a linear regression model with a normal inverse gamma prior.

    Args:
        distribution: NormalInverseGamma posterior
        X: design matrix
        eye: function to get identity matrix, defaults to np.eye

    Returns:
        MultivariateStudentT predictive distribution

    """
    mu = X @ distribution.mu
    sigma = (distribution.beta / distribution.alpha) * (
        eye(X.shape[0]) + (X @ distribution.delta_inverse @ X.T)
    )
    nu = 2 * distribution.alpha

    return MultivariateStudentT(
        mu=mu,
        sigma=sigma,
        nu=nu,
    )


@add_associated_likelihood(Uniform)
@validate_prior_type
def uniform_pareto(
    *,
    x_max: NUMERIC,
    n: NUMERIC,
    prior: Pareto,
    max_fn: Callable = np.maximum,
) -> Pareto:
    """Posterior distribution for a uniform likelihood with a pareto prior.

    Args:
        x_max: maximum value
        n: number of samples
        prior: Pareto prior
        max_fn: elementwise max function, defaults to np.maximum

    Returns:
        Pareto posterior distribution

    Examples:
        Get the posterior for this model with simulated data:

        ```python
        from conjugate.distributions import Uniform, Pareto
        from conjugate.models import uniform_pareto

        true_max = 5
        true = Uniform(0, true_max)

        n_samples = 10
        data = true.dist.rvs(size=n_samples)

        prior = Pareto(1, 1)

        posterior = uniform_pareto(x_max=data.max(), n=n_samples, prior=prior)
        ```

    """
    alpha_post = prior.alpha + n
    x_m_post = max_fn(prior.x_m, x_max)

    return Pareto(x_m=x_m_post, alpha=alpha_post)


@add_associated_likelihood(Pareto)
@validate_prior_type
def pareto_gamma(
    *,
    n: NUMERIC,
    ln_x_total: NUMERIC,
    x_m: NUMERIC,
    prior: Gamma,
    ln: Callable = np.log,
) -> Gamma:
    """Posterior distribution for a pareto likelihood with a gamma prior.

    The parameter x_m is assumed to be known.

    Args:
        n: number of samples
        ln_x_total: sum of the log of all outcomes
        x_m: The known minimum value
        prior: Gamma prior
        ln: function to take the natural log, defaults to np.log

    Returns:
        Gamma posterior distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Pareto, Gamma
        from conjugate.models import pareto_gamma

        x_m_known = 1
        true = Pareto(x_m_known, 1)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(1, 1)

        posterior = pareto_gamma(
            n=n_samples,
            ln_x_total=np.log(data).sum(),
            x_m=x_m_known,
            prior=prior,
        )

        ax = plt.subplot(111)
        posterior.set_bounds(0, 2.5).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, 2.5).plot_pdf(ax=ax, label="prior")
        ax.axvline(x_m_known, color="black", linestyle="--", label="true x_m")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/pareto_gamma.png")
        plt.close()
        -->

        ![pareto_gamma](./images/docstrings/pareto_gamma.png)

    """
    alpha_post = prior.alpha + n
    beta_post = prior.beta + ln_x_total - n * ln(x_m)

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Pareto)
@validate_prior_type
def pareto_pareto_known_shape(
    *,
    n: NUMERIC,
    x_min: NUMERIC,
    alpha: NUMERIC,
    prior: Pareto,
) -> Pareto:
    """Posterior distribution for a pareto likelihood with a known shape
    and a pareto prior on the minimum value x_m.

    The parameter x_m is unknown and the shape alpha is assumed known.

    With a `Pareto(x_m, alpha)` likelihood, the likelihood contribution of
    the unknown minimum x_m is proportional to

        x_m ** (alpha * n) * 1{x_m <= x_min}

    where x_min = min(x_i) is the minimum of the observed data. Combined
    with a `Pareto(a, b)` prior on x_m, the posterior is proportional to

        x_m ** (alpha * n - a - 1) * 1{b <= x_m <= x_min}

    which is a pareto density with shape `a - alpha * n` truncated to the
    support [b, x_min]. Properness of the pareto-form posterior requires
    `a > alpha * n` (Fink's constraint).

    Note:
        The upper bound of the posterior support depends on the data
        through x_min, which the returned Pareto distribution cannot
        carry. The returned distribution has the correct shape and lower
        bound, but its support extends above x_min. Densities evaluated
        above x_min are extraneous and should be restricted to the
        interval [prior.x_m, x_min], renormalizing by the returned
        distribution's cdf at x_min when needed.

    Args:
        n: number of samples
        x_min: minimum value of the observed data, min(x_i)
        alpha: known shape parameter of the pareto likelihood
        prior: Pareto prior on the minimum value x_m

    Returns:
        Pareto posterior distribution, proportional to the posterior
        truncated to the support [prior.x_m, x_min]

    Raises:
        ValueError: if prior.alpha <= alpha * n since the pareto-form
            posterior is not proper, or if x_min < prior.x_m since the
            data would be impossible under the prior support

    Examples:
        Get the posterior for this model with simulated data:

        ```python
        import numpy as np

        from conjugate.distributions import Pareto
        from conjugate.models import pareto_pareto_known_shape

        true_x_m = 1
        known_alpha = 2
        true = Pareto(x_m=true_x_m, alpha=known_alpha)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Pareto(x_m=1, alpha=100)

        posterior = pareto_pareto_known_shape(
            n=n_samples,
            x_min=data.min(),
            alpha=known_alpha,
            prior=prior,
        )
        ```

    """
    alpha_post = prior.alpha - alpha * n

    if np.any(alpha_post <= 0):
        msg = (
            "The prior alpha must be greater than alpha * n for a proper "
            f"posterior, got prior alpha {prior.alpha} and alpha * n "
            f"{alpha * n}."
        )
        raise ValueError(msg)

    if np.any(x_min < prior.x_m):
        msg = (
            "The minimum of the data must be at least the prior minimum "
            f"x_m, got x_min {x_min} and prior x_m {prior.x_m}."
        )
        raise ValueError(msg)

    return Pareto(x_m=prior.x_m, alpha=alpha_post)


@add_associated_likelihood(Gamma)
@validate_prior_type
def gamma(
    *,
    x_total: NUMERIC,
    x_prod: NUMERIC,
    n: NUMERIC,
    prior: GammaProportional,
) -> GammaProportional:
    """Posterior distribution for a gamma likelihood.

    Inference on alpha and beta

    Args:
        x_total: sum of all outcomes
        x_prod: product of all outcomes
        n: total number of samples in x_total and x_prod
        prior: GammaProportional prior

    Returns:
        GammaProportional posterior distribution

    """
    p_post = prior.p * x_prod
    q_post = prior.q + x_total
    r_post = prior.r + n
    s_post = prior.s + n

    return GammaProportional(p=p_post, q=q_post, r=r_post, s=s_post)


@add_associated_likelihood(Gamma)
@validate_prior_type
def gamma_known_rate(
    *,
    x_prod: NUMERIC,
    n: NUMERIC,
    beta: NUMERIC,
    prior: GammaKnownRateProportional,
) -> GammaKnownRateProportional:
    """Posterior distribution for a gamma likelihood.

    The rate beta is assumed to be known.

    Args:
        x_prod: product of all outcomes
        n: total number of samples in x_prod
        beta: known rate parameter

    Returns:
        GammaKnownRateProportional posterior distribution

    """
    a_post = prior.a * x_prod
    b_post = prior.b + n
    c_post = prior.c + n

    return GammaKnownRateProportional(a=a_post, b=b_post, c=c_post)


@add_associated_likelihood(Beta)
@validate_prior_type
def beta(
    *,
    x_prod: NUMERIC,
    one_minus_x_prod: NUMERIC,
    n: NUMERIC,
    prior: BetaProportional,
) -> BetaProportional:
    """Posterior distribution for a Beta likelihood.

    Inference on alpha and beta

    Args:
        x_prod: product of all outcomes
        one_minus_x_prod: product of all (1 - outcomes)
        n: total number of samples in x_prod and one_minus_x_prod
        prior: BetaProportional prior

    Returns:
        BetaProportional posterior distribution

    """
    p_post = prior.p * x_prod
    q_post = prior.q * one_minus_x_prod
    k_post = prior.k + n

    return BetaProportional(p=p_post, q=q_post, k=k_post)


@add_associated_likelihood(VonMises)
@validate_prior_type
def von_mises_known_concentration(
    *,
    cos_total: NUMERIC,
    sin_total: NUMERIC,
    n: NUMERIC,
    kappa: NUMERIC,
    prior: VonMisesKnownConcentration,
    sin=np.sin,
    cos=np.cos,
    arctan2=np.arctan2,
) -> VonMisesKnownConcentration:
    """VonMises likelihood with known concentration parameter.

    Taken from <a href=https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf>Section 2.13.1</a>.

    Args:
        cos_total: sum of all cosines
        sin_total: sum of all sines
        n: total number of samples in cos_total and sin_total
        kappa: known concentration parameter
        prior: VonMisesKnownConcentration prior

    Returns:
        VonMisesKnownConcentration posterior distribution

    """
    sin_total_post = prior.a * sin(prior.b) + sin_total
    a_post = kappa * sin_total_post

    b_post = arctan2(sin_total_post, prior.a * cos(prior.b) + cos_total)

    return VonMisesKnownConcentration(a=a_post, b=b_post)


@add_associated_likelihood(VonMises)
@validate_prior_type
def von_mises_known_direction(
    *,
    centered_cos_total: NUMERIC,
    n: NUMERIC,
    prior: VonMisesKnownDirectionProportional,
) -> VonMisesKnownDirectionProportional:
    """VonMises likelihood with known direction parameter.

    Taken from <a href=https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf>Section 2.13.2</a>

    Args:
        centered_cos_total: sum of all centered cosines. sum cos(x - known direction))
        n: total number of samples in centered_cos_total
        prior: VonMisesKnownDirectionProportional prior

    """

    return VonMisesKnownDirectionProportional(
        c=prior.c + n,
        r=prior.r + centered_cos_total,
    )


def _multivariate_normal_known_precision(
    n: NUMERIC,
    x_bar_0: NUMERIC,
    precision_0: NUMERIC,
    x_bar: NUMERIC,
    precision: NUMERIC,
    inv: Callable = np.linalg.inv,
) -> tuple[NUMERIC, NUMERIC]:
    mu_post = inv(precision_0 + n * precision) @ (
        (precision_0 @ x_bar_0) + (n * (precision @ x_bar))
    )
    precision_post = precision_0 + (n * precision)

    return mu_post, precision_post


@add_associated_likelihood(MultivariateNormal)
@validate_prior_type
def multivariate_normal_known_covariance(
    *,
    n: NUMERIC,
    x_bar: NUMERIC,
    cov: NUMERIC,
    prior: MultivariateNormal,
    inv: Callable = np.linalg.inv,
) -> MultivariateNormal:
    """Multivariate normal likelihood with known covariance and multivariate normal prior.

    Args:
        n: number of samples
        x_bar: mean of samples
        cov: known covariance
        prior: MultivariateNormal prior for the mean
        inv: function to invert matrix, defaults to np.linalg.inv

    Returns:
        MultivariateNormal posterior distribution

    """
    mu_bar_0 = prior.mu
    precision_0 = inv(prior.cov)

    precision = inv(cov)

    mu_post, precision_post = _multivariate_normal_known_precision(
        n=n,
        x_bar_0=mu_bar_0,
        precision_0=precision_0,
        x_bar=x_bar,
        precision=precision,
    )

    return MultivariateNormal(mu=mu_post, cov=inv(precision_post))


@add_associated_likelihood(MultivariateNormal)
@validate_distribution_type
def multivariate_normal_known_covariance_predictive(
    *,
    distribution: MultivariateNormal,
    cov: NUMERIC,
) -> MultivariateNormal:
    """Predictive distribution for a multivariate normal likelihood with known covariance and a multivariate normal prior.

    Args:
        distribution: MultivariateNormal distribution
        cov: known covariance

    Returns:
        MultivariateNormal predictive distribution

    """
    mu_pred = distribution.mu
    cov_pred = distribution.cov + cov
    return MultivariateNormal(mu=mu_pred, cov=cov_pred)


@add_associated_likelihood(MultivariateNormal)
@validate_prior_type
def multivariate_normal_known_precision(
    *,
    n: NUMERIC,
    x_bar: NUMERIC,
    precision: NUMERIC,
    prior: MultivariateNormal,
    inv: Callable = np.linalg.inv,
) -> MultivariateNormal:
    """Multivariate normal likelihood with known precision and multivariate normal prior.

    Args:
        n: number of samples
        x_bar: mean of samples
        precision: known precision
        prior: MultivariateNormal prior for the mean
        inv: function to invert matrix, defaults to np.linalg.inv

    Returns:
        MultivariateNormal posterior distribution

    """
    mu_0 = prior.mu
    precision_0 = inv(prior.cov)

    mu_post, precision_post = _multivariate_normal_known_precision(
        n=n,
        x_bar_0=mu_0,
        precision_0=precision_0,
        x_bar=x_bar,
        precision=precision,
    )

    return MultivariateNormal(mu=mu_post, cov=inv(precision_post))


@add_associated_likelihood(MultivariateNormal)
@validate_distribution_type
def multivariate_normal_known_precision_predictive(
    *,
    distribution: MultivariateNormal,
    precision: NUMERIC,
    inv: Callable = np.linalg.inv,
) -> MultivariateNormal:
    """Predictive distribution for a multivariate normal likelihood with known precision and a multivariate normal prior.

    Args:
        distribution: MultivariateNormal distribution
        precision: known precision
        inv: function to invert matrix, defaults to np.linalg.inv

    Returns:
        MultivariateNormal predictive distribution

    """
    mu_pred = distribution.mu
    cov_pred = distribution.cov + inv(precision)
    return MultivariateNormal(mu=mu_pred, cov=cov_pred)


@add_associated_likelihood(MultivariateNormal)
@validate_prior_type
def multivariate_normal_known_mean(
    *,
    X: NUMERIC,
    mu: NUMERIC,
    prior: InverseWishart,
) -> InverseWishart:
    """Multivariate normal likelihood with known mean and inverse wishart prior.

    Args:
        X: design matrix
        mu: known mean
        prior: InverseWishart prior

    Returns:
        InverseWishart posterior distribution

    """
    nu_post = prior.nu + X.shape[0]
    psi_post = prior.psi + (X - mu).T @ (X - mu)

    return InverseWishart(
        nu=nu_post,
        psi=psi_post,
    )


@add_associated_likelihood(MultivariateNormal)
@validate_prior_type
def multivariate_normal(
    *,
    X: NUMERIC,
    prior: NormalInverseWishart,
    outer: Callable = np.outer,
) -> NormalInverseWishart:
    """Multivariate normal likelihood with normal inverse wishart prior.

    Args:
        X: design matrix
        prior: NormalInverseWishart prior
        outer: function to take outer product, defaults to np.outer

    Returns:
        NormalInverseWishart posterior distribution


    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import NormalInverseWishart
        from conjugate.models import multivariate_normal

        true_mean = np.array([1, 5])
        true_cov = np.array(
            [
                [1, 0.5],
                [0.5, 1],
            ]
        )

        n_samples = 100
        rng = np.random.default_rng(42)
        data = rng.multivariate_normal(
            mean=true_mean,
            cov=true_cov,
            size=n_samples,
        )

        prior = NormalInverseWishart(
            mu=np.array([0, 0]),
            kappa=1,
            nu=3,
            psi=np.array(
                [
                    [1, 0],
                    [0, 1],
                ]
            ),
        )

        posterior = multivariate_normal(
            X=data,
            prior=prior,
        )
        ```
    """
    n = X.shape[0]
    X_mean = X.mean(axis=0)
    C = (X - X_mean).T @ (X - X_mean)

    mu_post = (prior.mu * prior.kappa + n * X_mean) / (prior.kappa + n)

    kappa_post = prior.kappa + n
    nu_post = prior.nu + n

    mean_difference = X_mean - prior.mu
    psi_post = (
        prior.psi
        + C
        + outer(mean_difference, mean_difference) * n * prior.kappa / kappa_post
    )

    return NormalInverseWishart(
        mu=mu_post,
        kappa=kappa_post,
        nu=nu_post,
        psi=psi_post,
    )


@add_associated_likelihood(MultivariateNormal)
@validate_distribution_type
def multivariate_normal_predictive(
    *,
    distribution: NormalInverseWishart,
) -> MultivariateStudentT:
    """Multivariate normal likelihood with normal inverse wishart distribution.

    Args:
        distribution: NormalInverseWishart distribution

    Returns:
        MultivariateStudentT predictive distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import NormalInverseWishart, MultivariateNormal
        from conjugate.models import multivariate_normal, multivariate_normal_predictive

        mu_1 = 10
        mu_2 = 5
        sigma_1 = 2.5
        sigma_2 = 1.5
        rho = -0.65
        true_mean = np.array([mu_1, mu_2])
        true_cov = np.array(
            [
                [sigma_1**2, rho * sigma_1 * sigma_2],
                [rho * sigma_1 * sigma_2, sigma_2**2],
            ]
        )
        true = MultivariateNormal(true_mean, true_cov)

        n_samples = 100
        rng = np.random.default_rng(42)
        data = true.dist.rvs(size=n_samples, random_state=rng)

        prior = NormalInverseWishart(
            mu=np.array([0, 0]),
            kappa=1,
            nu=2,
            psi=np.array(
                [
                    [5**2, 0],
                    [0, 5**2],
                ]
            ),
        )

        posterior = multivariate_normal(
            X=data,
            prior=prior,
        )
        prior_predictive = multivariate_normal_predictive(distribution=prior)
        posterior_predictive = multivariate_normal_predictive(distribution=posterior)

        ax = plt.subplot(111)

        xmax = mu_1 + 3 * sigma_1
        ymax = mu_2 + 3 * sigma_2
        x, y = np.mgrid[-xmax:xmax:0.1, -ymax:ymax:0.1]
        pos = np.dstack((x, y))
        z = true.dist.pdf(pos)
        # z = np.where(z < 0.005, np.nan, z)
        contours = ax.contour(x, y, z, alpha=0.55, color="black")

        for label, dist in zip(
            ["prior", "posterior"], [prior_predictive, posterior_predictive]
        ):
            X = dist.dist.rvs(size=1000)
            ax.scatter(X[:, 0], X[:, 1], alpha=0.15, label=f"{label} predictive")

        ax.axvline(0, color="black", linestyle="--")
        ax.axhline(0, color="black", linestyle="--")
        ax.scatter(data[:, 0], data[:, 1], label="data", alpha=0.5)
        ax.scatter(mu_1, mu_2, color="black", marker="x", label="true mean")

        ax.set(
            xlabel="x1",
            ylabel="x2",
            title=f"Posterior predictive after {n_samples} samples",
            xlim=(-xmax, xmax),
            ylim=(-ymax, ymax),
        )
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/multivariate_normal_predictive.png")
        plt.close()
        -->

        ![multivariate_normal_predictive](./images/docstrings/multivariate_normal_predictive.png)
    """

    p = distribution.psi.shape[0]
    mu = distribution.mu
    nu = distribution.nu - p + 1
    sigma = (
        (distribution.kappa + 1)
        * distribution.psi
        / (distribution.kappa * (distribution.nu - p + 1))
    )

    return MultivariateStudentT(mu=mu, sigma=sigma, nu=nu)


@add_associated_likelihood(LogNormal)
@validate_prior_type
def log_normal(
    *,
    ln_x_total: NUMERIC,
    ln_x2_total: NUMERIC,
    n: NUMERIC,
    prior: NormalInverseGamma | NormalGamma,
) -> NormalInverseGamma | NormalGamma:
    """Log normal likelihood.

    By taking the log of the data, we can use the normal inverse gamma posterior.

    Reference: <a href=https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf>Section 1.2.1</a>

    Args:
        ln_x_total: sum of the log of all outcomes
        ln_x2_total: sum of the log of all outcomes squared
        n: total number of samples in ln_x_total and ln_x2_total
        prior: NormalInverseGamma or NormalGamma prior

    Returns:
        NormalInverseGamma or NormalGamma posterior distribution

    Example:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import NormalInverseGamma, LogNormal
        from conjugate.models import log_normal_normal_inverse_gamma

        true_mu = 0
        true_sigma = 2.5
        true = LogNormal(true_mu, true_sigma)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        ln_data = np.log(data)

        prior = NormalInverseGamma(mu=1, nu=1, alpha=1, beta=1)
        posterior = log_normal_normal_inverse_gamma(
            ln_x_total=ln_data.sum(),
            ln_x2_total=(ln_data**2).sum(),
            n=n_samples,
            prior=prior,
        )

        fig, axes = plt.subplots(ncols=2)
        mean, variance = posterior.sample_mean(
            4000,
            return_variance=True,
            random_state=42,
        )

        ax = axes[0]
        ax.hist(mean, bins=20)
        ax.axvline(true_mu, color="black", linestyle="--", label="true mu")

        ax = axes[1]
        ax.hist(variance, bins=20)
        ax.axvline(true_sigma**2, color="black", linestyle="--", label="true sigma^2")
        ```
        <!--
        plt.savefig("./docs/images/docstrings/log_normal_normal_inverse_gamma.png")
        plt.close()
        -->

        ![log_normal_normal_inverse_gamma](./images/docstrings/log_normal_normal_inverse_gamma.png)
    """

    return normal(
        x_total=ln_x_total,
        x2_total=ln_x2_total,
        n=n,
        prior=prior,
    )


@add_associated_likelihood(Weibull)
@validate_prior_type
def weibull_inverse_gamma_known_shape(
    *,
    n: NUMERIC,
    x_beta_total: NUMERIC,
    prior: InverseGamma,
) -> InverseGamma:
    """Posterior distribution for a Weibull likelihood with an inverse gamma prior on shape.

    Args:
        n: total number of samples
        x_beta_total: sum of all x^beta
        prior: InverseGamma prior

    Returns:
        InverseGamma posterior distribution

    """
    alpha_post = prior.alpha + n
    beta_post = prior.beta + x_beta_total

    return InverseGamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Frechet)
@validate_prior_type
def frechet_known_shape(
    *,
    n: NUMERIC,
    x_inverse_alpha_total: NUMERIC,
    alpha: NUMERIC,
    prior: Gamma,
) -> Gamma:
    """Posterior distribution for a Frechet likelihood with a known shape and a gamma prior on the scale.

    The Frechet (inverse Weibull) likelihood with known shape alpha and
    unknown scale lam is

    ```python
    L(lam) proportional to lam ** n * exp(-lam * sum(x ** (-alpha)))
    ```

    so a Gamma prior on lam is conjugate.

    The predictive distribution has no closed form here, but the
    two-stage workflow applies directly: with `E ~ Exponential(1)` and
    `lam` drawn from the posterior, the outcome is
    `X = (lam / E) ** (1 / alpha)`.

    Args:
        n: total number of samples
        x_inverse_alpha_total: sum of all x^(-alpha)
        alpha: known shape parameter
        prior: Gamma prior on the scale lam

    Returns:
        Gamma posterior distribution on the scale lam

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Frechet, Gamma
        from conjugate.models import frechet_known_shape

        unknown_lam = 1.5
        known_alpha = 2.0
        true = Frechet(alpha=known_alpha, lam=unknown_lam)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(2, 1)

        posterior = frechet_known_shape(
            n=n_samples,
            x_inverse_alpha_total=(data**-known_alpha).sum(),
            alpha=known_alpha,
            prior=prior,
        )

        bound = 4
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(unknown_lam, color="black", linestyle="--", label="true lam")
        ax.legend()
        ```

    """
    alpha_post = prior.alpha + n
    beta_post = prior.beta + x_inverse_alpha_total

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(InverseGaussian)
@validate_prior_type
def inverse_gaussian_known_shape(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    lam: NUMERIC,
    prior: Normal,
) -> Normal:
    """Posterior distribution for an inverse gaussian likelihood with a known shape and a normal prior on the reciprocal mean.

    The likelihood is parameterized with `phi = 1 / m` where `m` is the mean
    of the inverse gaussian

        f(x | phi, lam) = sqrt(lam / (2 pi x^3)) exp(-lam / (2 x) (x phi - 1)^2)

    which leads to a likelihood proportional to

        exp(-lam / 2 (phi^2 x_total - 2 phi n))

    A normal prior on `phi` is then conjugate.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        lam: known shape parameter
        prior: Normal prior for the reciprocal mean `phi = 1 / m`

    Returns:
        Normal posterior distribution for the reciprocal mean

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import InverseGaussian, Normal
        from conjugate.models import inverse_gaussian_known_shape

        true_phi = 0.5
        known_lam = 2.5
        true = InverseGaussian(mu=1 / true_phi, lam=known_lam)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Normal(0.5, 1)

        posterior = inverse_gaussian_known_shape(
            n=n_samples,
            x_total=data.sum(),
            lam=known_lam,
            prior=prior,
        )

        bound = 1.5
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(true_phi, color="black", linestyle="--", label="true phi")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/inverse_gaussian_known_shape.png")
        plt.close()
        -->

        ![inverse_gaussian_known_shape](./images/docstrings/inverse_gaussian_known_shape.png)

    """
    prior_precision = 1 / prior.sigma**2

    precision_post = prior_precision + lam * x_total
    mu_post = (lam * n + prior_precision * prior.mu) / precision_post

    return Normal(mu=mu_post, sigma=precision_post**-0.5)


@add_associated_likelihood(InverseGaussian)
@validate_prior_type
def inverse_gaussian_known_mean(
    *,
    x_total: NUMERIC,
    reciprocal_x_total: NUMERIC,
    n: NUMERIC,
    m: NUMERIC,
    prior: Gamma,
) -> Gamma:
    """Posterior distribution for an inverse gaussian likelihood with a known mean and a gamma prior on the shape.

    The likelihood is parameterized with the known mean `m` and the shape
    `lam`

        f(x | m, lam) = sqrt(lam / (2 pi x^3))
            exp(-lam (x - m)^2 / (2 m^2 x))

    which leads to a likelihood proportional to

        lam^(n / 2) exp(-lam S_B)

    where

        S_B = sum((x_i - m)^2 / (2 m^2 x_i))
            = (x_total / m^2 - 2 n / m + reciprocal_x_total) / 2

    A gamma prior on `lam` is then conjugate, following Fink (1997)
    section 2.10.2.

    Args:
        x_total: sum of all outcomes
        reciprocal_x_total: sum of the reciprocals of all outcomes
        n: total number of samples in x_total
        m: known mean parameter
        prior: Gamma prior for the shape parameter `lam`

    Returns:
        Gamma posterior distribution for the shape parameter

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Gamma, InverseGaussian
        from conjugate.models import inverse_gaussian_known_mean

        true_m = 2.0
        known_lam = 2.5
        true = InverseGaussian(mu=true_m, lam=known_lam)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(2, 1)

        posterior = inverse_gaussian_known_mean(
            x_total=data.sum(),
            reciprocal_x_total=np.reciprocal(data).sum(),
            n=n_samples,
            m=true_m,
            prior=prior,
        )

        bound = 10
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(known_lam, color="black", linestyle="--", label="true lam")
        ax.legend()
        ```
        <!--
        plt.savefig("./docs/images/docstrings/inverse_gaussian_known_mean.png")
        plt.close()
        -->

        ![inverse_gaussian_known_mean](./images/docstrings/inverse_gaussian_known_mean.png)

    """
    s_b = (x_total / m**2 - 2 * n / m + reciprocal_x_total) / 2

    alpha_post = prior.alpha + n / 2
    beta_post = prior.beta + s_b

    return Gamma(alpha=alpha_post, beta=beta_post)


def get_rayleigh_gamma_posterior_params(
    *,
    alpha: NUMERIC,
    beta: NUMERIC,
    x2_total: NUMERIC,
    n: NUMERIC,
) -> tuple[NUMERIC, NUMERIC]:
    alpha_post = alpha + n
    beta_post = beta + (x2_total / 2)

    return alpha_post, beta_post


@add_associated_likelihood(Rayleigh)
@validate_prior_type
def rayleigh_gamma(*, n: NUMERIC, x2_total: NUMERIC, prior: Gamma) -> Gamma:
    """Posterior distribution for a Rayleigh likelihood with a gamma prior.

    The scale parameter sigma of the Rayleigh likelihood is unknown and a
    Gamma prior is placed on theta = 1 / sigma^2.

    Args:
        n: total number of samples
        x2_total: sum of all outcomes squared
        prior: Gamma prior

    Returns:
        Gamma posterior distribution

    Examples:
        Constructed example

        ```python
        from conjugate.distributions import Rayleigh, Gamma
        from conjugate.models import rayleigh_gamma, rayleigh_gamma_predictive

        true = Rayleigh(sigma=1)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(1, 1)

        posterior = rayleigh_gamma(n=n_samples, x2_total=(data**2).sum(), prior=prior)

        posterior_predictive = rayleigh_gamma_predictive(distribution=posterior)
        ```
    """

    alpha_post, beta_post = get_rayleigh_gamma_posterior_params(
        alpha=prior.alpha, beta=prior.beta, x2_total=x2_total, n=n
    )

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Rayleigh)
@validate_distribution_type
def rayleigh_gamma_predictive(*, distribution: Gamma) -> Lomax:
    """Predictive distribution for a Rayleigh likelihood with a gamma distribution

    The returned Lomax distribution is for the transformed outcome
    Y = X^2 / 2, which follows a Lomax distribution. The predictive
    distribution of X itself is the square root of 2 times this distribution.

    Args:
        distribution: Gamma distribution

    Returns:
        Lomax distribution related to predictive for Y = X^2 / 2

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Rayleigh, Gamma
        from conjugate.models import rayleigh_gamma, rayleigh_gamma_predictive

        true = Rayleigh(sigma=1)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(1, 1)

        posterior = rayleigh_gamma(n=n_samples, x2_total=(data**2).sum(), prior=prior)

        prior_predictive = rayleigh_gamma_predictive(distribution=prior)
        posterior_predictive = rayleigh_gamma_predictive(distribution=posterior)

        ax = plt.subplot(111)
        prior_predictive.set_bounds(0, 2.5).plot_pdf(ax=ax, label="prior predictive")
        posterior_predictive.set_bounds(0, 2.5).plot_pdf(
            ax=ax, label="posterior predictive"
        )
        ax.set_xlabel("x^2 / 2")
        ax.legend()
        ```
    """
    return Lomax(alpha=distribution.alpha, lam=distribution.beta)


@add_associated_likelihood(Levy)
@validate_prior_type
def levy_gamma(
    *,
    reciprocal_x_total: NUMERIC,
    n: NUMERIC,
    prior: Gamma,
) -> Gamma:
    """Levy likelihood with a known location and unknown scale.

    The scale c has a Gamma prior and the location mu is assumed to be
    known, so the outcomes must all be greater than mu.

    Args:
        reciprocal_x_total: sum of the reciprocals of the deviations
            of all outcomes from the known location
        n: total number of samples in reciprocal_x_total
        prior: Gamma prior on the scale

    Returns:
        Gamma posterior distribution

    Example:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.models import levy_gamma

        mu_known = 1
        data = np.array([2.0, 2.5, 4.0, 7.0])

        prior = Gamma(2, 1)

        posterior = levy_gamma(
            n=len(data),
            reciprocal_x_total=(1 / (data - mu_known)).sum(),
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.legend()
        ```

    """
    alpha_post = prior.alpha + n / 2
    beta_post = prior.beta + reciprocal_x_total / 2

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(Nakagami)
@validate_prior_type
def nakagami_known_shape(
    *,
    x2_total: NUMERIC,
    n: NUMERIC,
    m: NUMERIC,
    prior: InverseGamma,
) -> InverseGamma:
    """Posterior distribution for a Nakagami likelihood with known shape.

    The shape parameter m is known and there is an inverse gamma prior on the
    spread parameter omega. The Nakagami likelihood for omega is

    ```python
    L(omega) proportional to omega ** (-m * n) * exp(-m * x2_total / omega)
    ```

    so an InverseGamma prior is conjugate.

    Args:
        x2_total: sum of all squared outcomes
        n: total number of samples in x2_total
        m: known shape parameter, at least 0.5
        prior: InverseGamma prior for omega

    Returns:
        InverseGamma posterior distribution for omega

    Example:
        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import InverseGamma, Nakagami
        from conjugate.models import nakagami_known_shape

        unknown_omega = 2.0
        known_m = 1.5
        true = Nakagami(m=known_m, omega=unknown_omega)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = InverseGamma(2, 2)

        posterior = nakagami_known_shape(
            x2_total=(data**2).sum(),
            n=n_samples,
            m=known_m,
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(unknown_omega, color="black", linestyle="--", label="true omega")
        ax.legend()
        ```

    """
    alpha_post = prior.alpha + m * n
    beta_post = prior.beta + m * x2_total

    return InverseGamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(MaxwellBoltzmann)
@validate_prior_type
def maxwell_gamma(*, x2_total: NUMERIC, n: NUMERIC, prior: Gamma) -> Gamma:
    """Posterior distribution for a Maxwell-Boltzmann likelihood, gamma prior.

    With theta = 1 / alpha^2, the Maxwell-Boltzmann likelihood is

        L(theta) proportional to theta^(3n / 2) exp(-theta * x2_total / 2)

    so a Gamma prior on theta is conjugate and the posterior is
    Gamma(alpha + 3n / 2, beta + x2_total / 2).

    Reference: Dey, S., Dey, T., Maiti, S. S. (2013), "Bayesian inference
    for Maxwell distribution under conjugate prior", Model Assisted
    Statistics and Applications, doi:10.3233/mas-130249

    Args:
        x2_total: sum of all outcomes squared
        n: total number of samples in x2_total
        prior: Gamma prior on theta = 1 / alpha^2

    Returns:
        Gamma posterior distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import Gamma, MaxwellBoltzmann
        from conjugate.helpers import maxwell_gamma_inputs
        from conjugate.models import maxwell_gamma

        true = MaxwellBoltzmann(alpha=2)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = Gamma(2, 1)

        posterior = maxwell_gamma(**maxwell_gamma_inputs(data), prior=prior)

        ax = plt.subplot(111)
        posterior.set_bounds(0, 2.5).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, 2.5).plot_pdf(ax=ax, label="prior")
        true_theta = 1 / true.alpha**2
        ax.axvline(true_theta, color="black", linestyle="--", label="theta")
        ax.legend()
        ```

    """
    alpha_post = prior.alpha + 1.5 * n
    beta_post = prior.beta + x2_total / 2

    return Gamma(alpha=alpha_post, beta=beta_post)


@add_associated_likelihood(MaxwellBoltzmann)
@validate_distribution_type
def maxwell_gamma_predictive(*, distribution: Gamma) -> BetaPrime:
    """Predictive distribution for a Maxwell-Boltzmann likelihood, gamma prior.

    Returns the predictive distribution of Y = X^2 / 2 for a new
    observation X. Integrating theta out of

        f(x | theta) proportional to x^2 theta^(3/2) exp(-theta x^2 / 2)

    against the Gamma(alpha, beta) distribution gives

        f(y) proportional to y^(1/2) (beta + y)^(-(alpha + 3/2))

    which is a BetaPrime(3/2, alpha, scale=beta). Matching the BetaPrime
    kernel y^(a - 1) (lam + y)^(-(a + b)) to the density above gives
    b = alpha, not alpha + 1.

    Args:
        distribution: Gamma distribution

    Returns:
        BetaPrime distribution related to predictive

    """
    return BetaPrime(alpha=1.5, beta=distribution.alpha, lam=distribution.beta)


def get_lindley_weighted_gamma_posterior_params(
    *,
    alpha: NUMERIC,
    beta: NUMERIC,
    p: NUMERIC,
    x_total: NUMERIC,
    n: NUMERIC,
) -> tuple[NUMERIC, NUMERIC, NUMERIC]:
    """Posterior parameters for a weighted gamma conjugate update.

    The Lindley kernel over n observations is
    `theta^(2n) (1 + theta)^(-n) exp(-theta * x_total)`, which pairs
    with the weighted gamma kernel
    `theta^(p - 1) exp(-theta / alpha) (1 + theta)^(-beta)`.

    Args:
        alpha: scale-like parameter of the weighted gamma prior
        beta: tail damping exponent of the weighted gamma prior
        p: shape-like parameter of the weighted gamma prior
        x_total: sum of all outcomes
        n: total number of samples in x_total

    Returns:
        Tuple of posterior alpha, beta, and p parameters

    """
    alpha_post = alpha / (1 + alpha * x_total)
    beta_post = beta + n
    p_post = p + 2 * n

    return alpha_post, beta_post, p_post


@add_associated_likelihood(Lindley)
@validate_prior_type
def lindley_weighted_gamma(
    *,
    x_total: NUMERIC,
    n: NUMERIC,
    prior: WeightedGamma,
) -> WeightedGamma:
    """Lindley likelihood with a weighted gamma prior.

    The Lindley distribution has density

    `theta^2 / (1 + theta) * (1 + x) * exp(-theta * x)`

    so the kernel over n observations is
    `theta^(2n) (1 + theta)^(-n) exp(-theta * x_total)`.

    A plain gamma prior is only semi-conjugate here: with beta = 0 the
    posterior still leaves the gamma family, so the weighted gamma is
    the right foundation.

    Args:
        x_total: sum of all outcomes
        n: total number of samples in x_total
        prior: WeightedGamma prior

    Returns:
        WeightedGamma posterior distribution

    Examples:
        Constructed example

        ```python
        import matplotlib.pyplot as plt

        from conjugate.distributions import Lindley, WeightedGamma
        from conjugate.models import lindley_weighted_gamma

        true = Lindley(theta=2)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)

        prior = WeightedGamma(alpha=1, beta=2, p=3)

        posterior = lindley_weighted_gamma(
            n=n_samples,
            x_total=data.sum(),
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(2, color="black", linestyle="--", label="true theta")
        ax.legend()
        ```

        <!--
        plt.savefig("./docs/images/docstrings/lindley_weighted_gamma.png")
        plt.close()
        -->

        ![lindley_weighted_gamma](./images/docstrings/lindley_weighted_gamma.png)

    """
    alpha_post, beta_post, p_post = get_lindley_weighted_gamma_posterior_params(
        alpha=prior.alpha,
        beta=prior.beta,
        p=prior.p,
        x_total=x_total,
        n=n,
    )

    return WeightedGamma(alpha=alpha_post, beta=beta_post, p=p_post)


@add_associated_likelihood(UnitLindley)
@validate_prior_type
def unit_lindley_weighted_gamma(
    *,
    t_total: NUMERIC,
    n: NUMERIC,
    prior: WeightedGamma,
) -> WeightedGamma:
    """Unit Lindley likelihood with a weighted gamma prior.

    The unit Lindley distribution has density on (0, 1)

    `theta^2 / (1 + theta) * (1 - x)^(-3) exp(-theta x / (1 - x))`

    so with t = x / (1 - x) the kernel over n observations is
    `theta^(2n) (1 + theta)^(-n) exp(-theta * t_total)`, the same
    weighted gamma conjugacy as the Lindley likelihood.

    Args:
        t_total: sum of the transformed outcomes t = x / (1 - x)
        n: total number of samples in t_total
        prior: WeightedGamma prior

    Returns:
        WeightedGamma posterior distribution

    Examples:
        Constructed example

        ```python
        import numpy as np

        import matplotlib.pyplot as plt

        from conjugate.distributions import UnitLindley, WeightedGamma
        from conjugate.models import unit_lindley_weighted_gamma

        true = UnitLindley(theta=2)

        n_samples = 15
        data = true.dist.rvs(size=n_samples, random_state=42)
        data = data[data < 1]

        t_total = np.sum(data / (1 - data))

        prior = WeightedGamma(alpha=1, beta=2, p=3)

        posterior = unit_lindley_weighted_gamma(
            n=n_samples,
            t_total=t_total,
            prior=prior,
        )

        bound = 5
        ax = plt.subplot(111)
        posterior.set_bounds(0, bound).plot_pdf(ax=ax, label="posterior")
        prior.set_bounds(0, bound).plot_pdf(ax=ax, label="prior")
        ax.axvline(2, color="black", linestyle="--", label="true theta")
        ax.legend()
        ```

        <!--
        plt.savefig("./docs/images/docstrings/unit_lindley_weighted_gamma.png")
        plt.close()
        -->

        ![unit_lindley_weighted_gamma](./images/docstrings/unit_lindley_weighted_gamma.png)

    """
    alpha_post = prior.alpha / (1 + prior.alpha * t_total)
    beta_post = prior.beta + n
    p_post = prior.p + 2 * n

    return WeightedGamma(alpha=alpha_post, beta=beta_post, p=p_post)
