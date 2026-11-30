"""These are the supported distributions based on the conjugate models.

Many have the `dist` attribute which is a <a href=https://docs.scipy.org/doc/scipy/reference/stats.html>scipy.stats distribution</a> object. From there,
you can use the methods from scipy.stats to get the pdf, cdf, etc.

Distributions can be plotted using the `plot_pmf` or `plot_pdf` methods of the distribution.

```python
from conjugate.distribution import Beta

beta = Beta(1, 1)
scipy_dist = beta.dist

print(scipy_dist.mean())
# 0.5
print(scipy_dist.ppf([0.025, 0.975]))
# [0.025 0.975]

samples = scipy_dist.rvs(100)

beta.plot_pmf(label="beta distribution")
```

Distributions like Poisson can be added with other Poissons or multiplied by numerical values in order to scale rate. For instance,

```python
daily_rate = 0.25
daily_pois = Poisson(lam=daily_rate)

two_day_pois = daily_pois + daily_pois
weekly_pois = 7 * daily_pois
```

Below are the currently supported distributions

"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import gamma, gammaln, hyperu, i0

from conjugate._typing import NUMERIC, Natural, PositiveReal, Probability, Real
from conjugate.plot import (
    ContinuousPlotDistMixin,
    DirichletPlotDistMixin,
    DiscretePlotMixin,
)
from conjugate.slice import SliceMixin


def get_beta_param_from_mean_and_alpha(mean: NUMERIC, alpha: NUMERIC) -> NUMERIC:
    beta = alpha * ((1 / mean) - 1)

    return beta


@dataclass
class Bernoulli(DiscretePlotMixin, SliceMixin):
    """Bernoulli distribution.

    Args:
        p: probability of success

    """

    p: Probability

    def __post_init__(self):
        self.min_value = 0
        self.max_value = 1

    @property
    def dist(self):
        return stats.bernoulli(self.p)


@dataclass
class Beta(ContinuousPlotDistMixin, SliceMixin):
    """Beta distribution.

    Args:
        alpha: shape parameter
        beta: shape parameter

    """

    alpha: PositiveReal
    beta: PositiveReal

    def __post_init__(self) -> None:
        self.max_value = 1.0

    @classmethod
    def from_mean(cls, mean: Probability, alpha: PositiveReal) -> "Beta":
        """Alternative constructor from mean and alpha."""
        beta = get_beta_param_from_mean_and_alpha(mean=mean, alpha=alpha)
        return cls(alpha=alpha, beta=beta)

    @classmethod
    def uninformative(cls) -> "Beta":
        return cls(alpha=1, beta=1)

    @classmethod
    def from_successes_and_failures(
        cls,
        successes: PositiveReal,
        failures: PositiveReal,
    ) -> "Beta":
        """Alternative constructor based on hyperparameter interpretation."""
        alpha = successes + 1
        beta = failures + 1
        return cls(alpha=alpha, beta=beta)

    @property
    def dist(self):
        return stats.beta(self.alpha, self.beta)


@dataclass
class Binomial(DiscretePlotMixin, SliceMixin):
    """Binomial distribution.

    Args:
        n: number of trials
        p: probability of success

    """

    n: Natural
    p: Probability

    def __post_init__(self):
        if isinstance(self.n, np.ndarray):
            self.max_value = self.n.max()
        else:
            self.max_value = self.n

    @property
    def dist(self):
        return stats.binom(n=self.n, p=self.p)


class VectorizedDist:
    """Vectorized distribution to handle scipy distributions that don't support vectorization."""

    def __init__(self, params: np.ndarray, dist: Any):
        self.params = params
        self.dist = dist

    def rvs(self, size: int = 1) -> np.ndarray:
        return np.stack([self.dist(param).rvs(size=size) for param in self.params])

    def mean(self) -> np.ndarray:
        return np.stack([self.dist(param).mean() for param in self.params])


@dataclass
class Dirichlet(DirichletPlotDistMixin):
    """Dirichlet distribution.

    Args:
        alpha: shape parameter

    """

    alpha: NUMERIC

    def __post_init__(self) -> None:
        self.max_value = 1.0

    @classmethod
    def uninformative(cls, n: int) -> "Dirichlet":
        return cls(alpha=np.ones(n))

    @property
    def dist(self):
        if self.alpha.ndim == 1:
            return stats.dirichlet(self.alpha)

        return VectorizedDist(self.alpha, dist=stats.dirichlet)


@dataclass
class Multinomial(SliceMixin):
    """Multinomial distribution.

    Args:
        n: number of trials
        p: probability of success

    """

    n: Natural
    p: Probability

    @property
    def dist(self):
        return stats.multinomial(n=self.n, p=self.p)


@dataclass
class DirichletMultinomial(SliceMixin):
    """Dirichlet multinomial distribution.

    Args:
        alpha: shape parameter
        n: number of trials

    """

    alpha: NUMERIC
    n: NUMERIC

    @property
    def dist(self):
        return stats.dirichlet_multinomial(self.alpha, self.n)


@dataclass
class Exponential(ContinuousPlotDistMixin, SliceMixin):
    """Exponential distribution.

    Args:
        lam: rate parameter

    """

    lam: PositiveReal

    @property
    def dist(self):
        return stats.expon(scale=self.lam)

    def __mul__(self, other):
        return Gamma(alpha=other, beta=1 / self.lam)

    __rmul__ = __mul__


@dataclass
class Gamma(ContinuousPlotDistMixin, SliceMixin):
    """Gamma distribution.

    <a href=https://en.wikipedia.org/wiki/Gamma_distribution>Gamma Distribution</a>
    <a href=https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html>Scipy Docmentation</a>

    Args:
        alpha: shape parameter
        beta: rate parameter
    """

    alpha: PositiveReal
    beta: PositiveReal

    @classmethod
    def from_occurrences_in_intervals(
        cls,
        occurrences: PositiveReal,
        intervals: PositiveReal,
    ) -> "Gamma":
        return cls(alpha=occurrences, beta=intervals)

    @property
    def dist(self):
        return stats.gamma(a=self.alpha, scale=1 / self.beta)

    def __mul__(self, other):
        return Gamma(alpha=self.alpha * other, beta=self.beta)

    __rmul__ = __mul__


@dataclass
class NegativeBinomial(DiscretePlotMixin, SliceMixin):
    """Negative binomial distribution.

    Args:
        n: number of successes
        p: probability of success

    """

    n: Natural
    p: Probability

    @property
    def dist(self):
        return stats.nbinom(n=self.n, p=self.p)

    def __mul__(self, other):
        return NegativeBinomial(n=self.n * other, p=self.p)

    __rmul__ = __mul__


@dataclass
class Hypergeometric(DiscretePlotMixin, SliceMixin):
    """Hypergeometric distribution.

    Args:
        N: population size
        k: number of successes in the population
        n: number of draws

    """

    N: Natural
    k: Natural
    n: Natural

    def __post_init__(self) -> None:
        if isinstance(self.N, np.ndarray):
            self.max_value = self.N.max()
        else:
            self.max_value = self.N

    @property
    def dist(self):
        return stats.hypergeom(self.N, self.k, self.n)


@dataclass
class Poisson(DiscretePlotMixin, SliceMixin):
    """Poisson distribution.

    Args:
        lam: rate parameter

    """

    lam: PositiveReal

    @property
    def dist(self):
        return stats.poisson(self.lam)

    def __mul__(self, other) -> "Poisson":
        return Poisson(lam=self.lam * other)

    __rmul__ = __mul__

    def __add__(self, other) -> "Poisson":
        return Poisson(self.lam + other.lam)

    __radd__ = __add__


@dataclass
class BetaBinomial(DiscretePlotMixin, SliceMixin):
    """Beta binomial distribution.

    Args:
        n: number of trials
        alpha: shape parameter
        beta: shape parameter

    """

    n: Natural
    alpha: PositiveReal
    beta: PositiveReal

    def __post_init__(self):
        if isinstance(self.n, np.ndarray):
            self.max_value = self.n.max()
        else:
            self.max_value = self.n

    @property
    def dist(self):
        return stats.betabinom(self.n, self.alpha, self.beta)


@dataclass
class BetaNegativeBinomial(DiscretePlotMixin, SliceMixin):
    """Beta negative binomial distribution.

    Args:
        n: number of successes
        alpha: shape parameter
        beta: shape parameter

    """

    n: Natural
    alpha: PositiveReal
    beta: PositiveReal

    def __post_init__(self):
        if isinstance(self.n, np.ndarray):
            self.max_value = self.n.max()
        else:
            self.max_value = self.n

    @property
    def dist(self):
        return stats.betanbinom(self.n, self.alpha, self.beta)


@dataclass
class Geometric(DiscretePlotMixin, SliceMixin):
    """Geometric distribution.

    Args:
        p: probability of success
        one_start: whether to start at 1 or 0. Default is 1.

    """

    p: Probability
    one_start: bool = True

    def __post_init__(self):
        self.min_value = 1 if self.one_start else 0

    @property
    def dist(self):
        loc = 0 if self.one_start else -1
        return stats.geom(self.p, loc=loc)


@dataclass
class BetaGeometric(DiscretePlotMixin, SliceMixin):
    """Beta geometric distribution.

    Args:
        alpha: shape parameter
        beta: shape parameter
        one_start: whether to start at 1 or 0. Default is 1.

    """

    alpha: PositiveReal
    beta: PositiveReal
    one_start: bool = True

    def __post_init__(self):
        self.min_value = 1 if self.one_start else 0

    @property
    def dist(self):
        loc = 1 if self.one_start else 0
        return stats.betanbinom(n=1, a=self.alpha, b=self.beta, loc=loc)


@dataclass
class Normal(ContinuousPlotDistMixin, SliceMixin):
    """Normal distribution.

    Args:
        mu: mean
        sigma: standard deviation

    """

    mu: Real
    sigma: PositiveReal

    @property
    def dist(self):
        return stats.norm(self.mu, self.sigma)

    @classmethod
    def uninformative(cls, sigma: PositiveReal = 1.0) -> "Normal":
        """Uninformative normal distribution."""
        return cls(mu=0, sigma=sigma)

    @classmethod
    def from_mean_and_variance(
        cls,
        mean: Real,
        variance: PositiveReal,
    ) -> "Normal":
        """Alternative constructor from mean and variance."""
        return cls(mu=mean, sigma=variance**0.5)

    @classmethod
    def from_mean_and_precision(
        cls,
        mean: Real,
        precision: PositiveReal,
    ) -> "Normal":
        """Alternative constructor from mean and precision."""
        return cls(mu=mean, sigma=precision**-0.5)

    def __mul__(self, other):
        sigma = ((self.sigma**2) * other) ** 0.5
        return Normal(mu=self.mu * other, sigma=sigma)

    __rmul__ = __mul__


@dataclass
class MultivariateNormal:
    """Multivariate normal distribution.

    Args:
        mu: mean
        cov: covariance matrix

    """

    mu: NUMERIC
    cov: NUMERIC

    @property
    def dist(self):
        return stats.multivariate_normal(mean=self.mu, cov=self.cov)

    def __getitem__(self, key):
        if isinstance(key, int):
            return Normal(mu=self.mu[key], sigma=self.cov[key, key] ** 0.5)

        return MultivariateNormal(mu=self.mu[key], cov=self.cov[key][:, key])


@dataclass
class Uniform(ContinuousPlotDistMixin, SliceMixin):
    """Uniform distribution.

    Args:
        low: lower bound
        high: upper bound

    """

    low: Real
    high: Real

    def __post_init__(self):
        self.min_value = self.low
        self.max_value = self.high

    @property
    def dist(self):
        return stats.uniform(self.low, self.high)


@dataclass
class Pareto(ContinuousPlotDistMixin, SliceMixin):
    """Pareto distribution.

    Args:
        x_m: minimum value
        alpha: scale parameter

    """

    x_m: PositiveReal
    alpha: PositiveReal

    @property
    def dist(self):
        return stats.pareto(self.alpha, scale=self.x_m)


@dataclass
class InverseGamma(ContinuousPlotDistMixin, SliceMixin):
    """InverseGamma distribution.

    Args:
        alpha: shape
        beta: scale

    """

    alpha: PositiveReal
    beta: PositiveReal

    @property
    def dist(self):
        return stats.invgamma(a=self.alpha, scale=self.beta)


@dataclass
class NormalInverseGamma:
    """Normal inverse gamma distribution.

    Supports both 1 dimensional and multivariate cases.

    Args:
        mu: mean
        alpha: shape
        beta: scale
        delta_inverse: covariance matrix, 2d array for multivariate case
        nu: alternative precision parameter for 1 dimensional case

    """

    mu: Real
    alpha: PositiveReal
    beta: PositiveReal
    delta_inverse: NUMERIC | None = None
    nu: PositiveReal | None = None

    def __post_init__(self) -> None:
        if self.delta_inverse is None and self.nu is None:
            raise ValueError("Either delta_inverse or nu must be provided.")

        if self.delta_inverse is not None and self.nu is not None:
            raise ValueError("Only one of delta_inverse or nu must be provided.")

    @classmethod
    def from_inverse_gamma(
        cls,
        mu: NUMERIC,
        inverse_gamma: InverseGamma,
        delta_inverse: NUMERIC | None = None,
        nu: NUMERIC | None = None,
    ) -> "NormalInverseGamma":
        return cls(
            mu=mu,
            alpha=inverse_gamma.alpha,
            beta=inverse_gamma.beta,
            delta_inverse=delta_inverse,
            nu=nu,
        )

    @property
    def inverse_gamma(self) -> InverseGamma:
        return InverseGamma(alpha=self.alpha, beta=self.beta)

    def sample_variance(
        self, size: int, random_state: np.random.RandomState | None = None
    ) -> NUMERIC:
        """Sample variance from the inverse gamma distribution.

        Args:
            size: number of samples
            random_state: random state

        Returns:
            samples from the inverse gamma distribution

        """
        return self.inverse_gamma.dist.rvs(size=size, random_state=random_state)

    def _sample_beta_1d(
        self, variance, size: int, random_state: np.random.RandomState | None = None
    ) -> NUMERIC:
        sigma = (variance / self.nu) ** 0.5
        return stats.norm(self.mu, sigma).rvs(size=size, random_state=random_state)

    def _sample_beta_nd(
        self, variance, size: int, random_state: np.random.RandomState | None = None
    ) -> NUMERIC:
        variance = (self.delta_inverse[None, ...].T * variance).T
        return np.stack(
            [
                stats.multivariate_normal(self.mu, v).rvs(
                    size=1, random_state=random_state
                )
                for v in variance
            ]
        )

    def sample_mean(
        self,
        size: int,
        return_variance: bool = False,
        random_state: np.random.RandomState | None = None,
    ) -> NUMERIC | tuple[NUMERIC, NUMERIC]:
        """Sample the mean from the normal distribution.

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution and optionally variance

        """
        return self.sample_beta(
            size=size, return_variance=return_variance, random_state=random_state
        )

    def sample_beta(
        self,
        size: int,
        return_variance: bool = False,
        random_state: np.random.RandomState | None = None,
    ) -> NUMERIC | tuple[NUMERIC, NUMERIC]:
        """Sample beta from the normal distribution.

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution and optionally variance

        """
        variance = self.sample_variance(size=size, random_state=random_state)

        sample_beta = (
            self._sample_beta_1d if self.delta_inverse is None else self._sample_beta_nd
        )
        beta = sample_beta(variance=variance, size=size, random_state=random_state)

        if return_variance:
            return beta, variance

        return beta


@dataclass
class StudentT(ContinuousPlotDistMixin, SliceMixin):
    """StudentT distribution.

    Args:
        mu: mean
        sigma: standard deviation
        nu: degrees of freedom

    """

    mu: Real
    sigma: PositiveReal
    nu: PositiveReal

    @property
    def dist(self):
        return stats.t(self.nu, self.mu, self.sigma)


@dataclass
class MultivariateStudentT:
    """MultivariateStudentT distribution.

    Args:
        mu: mean
        sigma: covariance matrix
        nu: degrees of freedom

    """

    mu: NUMERIC
    sigma: NUMERIC
    nu: NUMERIC

    @property
    def dist(self):
        return stats.multivariate_t(loc=self.mu, shape=self.sigma, df=self.nu)

    def __getitem__(self, key):
        if isinstance(key, int):
            return StudentT(mu=self.mu[key], sigma=self.sigma[key, key], nu=self.nu)

        return MultivariateStudentT(
            mu=self.mu[key], sigma=self.sigma[key][:, key], nu=self.nu
        )


@dataclass
class Lomax(ContinuousPlotDistMixin, SliceMixin):
    """Lomax distribution.

    Args:
        alpha: shape
        lam: scale

    """

    alpha: PositiveReal
    lam: PositiveReal

    @property
    def dist(self):
        return stats.lomax(c=self.alpha, scale=self.lam)


@dataclass
class CompoundGamma(ContinuousPlotDistMixin, SliceMixin):
    """Compound gamma distribution.

    Predictive distribution for a Gamma likelihood with a Gamma prior
    on the rate. Same density as BetaPrime under a different naming
    convention: this name reflects the compounding derivation, the
    BetaPrime name reflects the distribution-theory derivation.

    See also:
        BetaPrime: same density, standard parameterization and naming

    Args:
        alpha: shape
        beta: scale
        lam: rate

    """

    alpha: PositiveReal
    beta: PositiveReal
    lam: PositiveReal

    @property
    def dist(self):
        return stats.betaprime(a=self.alpha, b=self.beta, scale=self.lam)


@dataclass
class BetaPrime(ContinuousPlotDistMixin, SliceMixin):
    """Beta prime distribution.

    Also known as the inverted beta or beta distribution of the second
    kind. Density on positive reals

        f(x) = (x / lam)^(alpha - 1) (1 + x / lam)^(-(alpha + beta))
               / (lam B(alpha, beta))

    Arises as the odds p / (1 - p) of a Beta(alpha, beta) random
    variable, making it the conjugate prior for a Bernoulli likelihood
    parameterized in odds. With a Gamma prior on a rate, the predictive
    distribution for Gamma and Exponential likelihoods is a scaled beta
    prime; the library returns that case under the name CompoundGamma.

    Special cases:
        Lomax: alpha = 1 (Pareto Type II)
        F: F(2 * alpha, 2 * beta) up to a beta / alpha scale factor

    See also:
        CompoundGamma: same density, named for the compounding
            derivation
        Lomax: the alpha = 1 slice

    Args:
        alpha: shape
        beta: shape
        lam: scale, defaults to the standard beta prime

    """

    alpha: PositiveReal
    beta: PositiveReal
    lam: PositiveReal = 1.0

    @property
    def dist(self):
        return stats.betaprime(a=self.alpha, b=self.beta, scale=self.lam)


@dataclass
class GammaKnownRateProportional:
    """Gamma known rate proportional distribution.

    Args:
        a: prod of observations
        b: number of observations
        c: number of observations

    """

    a: NUMERIC
    b: NUMERIC
    c: NUMERIC

    def approx_log_likelihood(
        self,
        alpha: NUMERIC,
        beta: NUMERIC,
        ln: Callable = np.log,
        gammaln: Callable = gammaln,
    ) -> NUMERIC:
        """Approximate log likelihood.

        Args:
            alpha: shape parameter
            beta: known rate parameter
            ln: log function
            gammaln: log gamma function

        Returns:
            log likelihood up to a constant

        """
        return (
            (alpha - 1) * ln(self.a)
            + alpha * self.c * ln(beta)
            - self.b * gammaln(alpha)
        )


@dataclass
class GammaProportional:
    """Gamma proportional distribution.

    Args:
        p: product of r observations
        q: sum of s observations
        r: number of observations for p
        s: number of observations for q

    """

    p: NUMERIC
    q: NUMERIC
    r: NUMERIC
    s: NUMERIC

    def approx_log_likelihood(
        self,
        alpha: NUMERIC,
        beta: NUMERIC,
        ln: Callable = np.log,
        gammaln: Callable = gammaln,
    ) -> NUMERIC:
        """Approximate log likelihood.

        Args:
            alpha: shape parameter
            beta: rate parameter
            ln: log function
            gammaln: log gamma function

        Returns:
            log likelihood up to a constant

        """
        return (
            (alpha - 1) * ln(self.p)
            - self.q * beta
            - self.r * gammaln(alpha)
            + self.s * alpha * ln(beta)
        )


@dataclass
class BetaProportional:
    """Beta proportional distribution.

    Args:
        p: product of observations
        q: product of complements
        k: number of observations

    """

    p: NUMERIC
    q: NUMERIC
    k: NUMERIC

    def approx_log_likelihood(
        self,
        alpha: NUMERIC,
        beta: NUMERIC,
        ln: Callable = np.log,
        gammaln: Callable = gammaln,
    ) -> NUMERIC:
        """Approximate log likelihood.

        Args:
            alpha: shape parameter
            beta: shape parameter
            ln: log function
            gammaln: log gamma function

        Returns:
            log likelihood up to a constant

        """
        return (
            self.k * gammaln(alpha + beta)
            + alpha * ln(self.p)
            + beta * ln(self.q)
            - self.k * gammaln(alpha)
            - self.k * gammaln(beta)
        )


@dataclass
class VonMises(ContinuousPlotDistMixin, SliceMixin):
    """Von Mises distribution.

    Args:
        mu: mean
        kappa: concentration

    """

    mu: Real
    kappa: PositiveReal

    def __post_init__(self) -> None:
        self.min_value = -np.pi
        self.max_value = np.pi

    @property
    def dist(self):
        return stats.vonmises(loc=self.mu, kappa=self.kappa)


@dataclass
class VonMisesKnownConcentration:
    """Von Mises known concentration distribution.

    Taken from <a href=https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf>Section 2.13.1</a>.

    Args:
        a: positive value
        b: value between 0 and 2 pi

    """

    a: NUMERIC
    b: NUMERIC

    def log_likelihood(
        self,
        mu: NUMERIC,
        cos: Callable = np.cos,
        ln: Callable = np.log,
        i0: Callable = i0,
    ) -> NUMERIC:
        """Approximate log likelihood.

        Args:
            mu: mean
            cos: cosine function
            ln: log function
            i0: modified bessel function of order 0

        Returns:
            log likelihood

        """
        return self.a + cos(mu - self.b) - ln(i0(self.a))


@dataclass
class VonMisesKnownDirectionProportional:
    """Von Mises known direction proportional distribution.

    Taken from <a href=https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf>Section 2.13.2</a>.

    Args:
    c: NUMERIC
    r: NUMERIC
    """

    c: NUMERIC
    r: NUMERIC

    def approx_log_likelihood(
        self, kappa: NUMERIC, ln: Callable = np.log, i0: Callable = i0
    ) -> NUMERIC:
        """Approximate log likelihood.

        Args:
            kappa: concentration
            ln: log function
            i0: modified bessel function of order 0

        Returns:
            log likelihood up to a constant

        """
        return kappa * self.r - self.c * ln(i0(kappa))


@dataclass
class ScaledInverseChiSquared(ContinuousPlotDistMixin, SliceMixin):
    """Scaled inverse chi squared distribution.

    Args:
        nu: degrees of freedom
        sigma2: scale parameter

    """

    nu: PositiveReal
    sigma2: PositiveReal

    @classmethod
    def from_inverse_gamma(
        cls,
        inverse_gamma: InverseGamma,
    ) -> "ScaledInverseChiSquared":
        """Alternative constructor from inverse gamma distribution.

        Args:
            inverse_gamma: inverse gamma distribution

        Returns:
            scaled inverse chi squared distribution

        """
        nu = inverse_gamma.alpha * 2
        sigma2 = inverse_gamma.beta * 2 / nu

        return cls(nu=nu, sigma2=sigma2)

    def to_inverse_gamma(self) -> InverseGamma:
        """Convert to inverse gamma distribution.

        Returns:
            inverse gamma distribution

        """
        return InverseGamma(alpha=self.nu / 2, beta=self.nu * self.sigma2 / 2)

    @property
    def dist(self):
        return stats.invgamma(a=self.nu / 2, scale=self.nu * self.sigma2 / 2)


@dataclass
class NormalGamma:
    """Normal gamma distribution.

    Args:
        mu: mean
        lam: precision
        alpha: shape
        beta: scale

    """

    mu: NUMERIC
    lam: NUMERIC
    alpha: NUMERIC
    beta: NUMERIC

    @property
    def gamma(self) -> Gamma:
        return Gamma(alpha=self.alpha, beta=self.beta)

    def sample_variance(
        self, size: int, random_state: np.random.RandomState | None = None
    ) -> NUMERIC:
        """Sample precision from gamma distribution and invert.

        Args:
            size: number of samples
            random_state: random state

        Returns:
            samples from the inverse gamma distribution

        """
        precision = self.lam * self.gamma.dist.rvs(size=size, random_state=random_state)

        return 1 / precision

    def sample_mean(
        self,
        size: int,
        return_variance: bool = False,
        random_state: np.random.RandomState | None = None,
    ) -> NUMERIC | tuple[NUMERIC, NUMERIC]:
        """Sample mean from the normal distribution.

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution

        """
        return self.sample_beta(
            size=size, return_variance=return_variance, random_state=random_state
        )

    def sample_beta(
        self,
        size: int,
        return_variance: bool = False,
        random_state: np.random.RandomState | None = None,
    ) -> NUMERIC | tuple[NUMERIC, NUMERIC]:
        """Sample beta from the normal distribution.

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution

        """
        variance = self.sample_variance(size=size, random_state=random_state)
        sigma = variance**0.5
        beta = stats.norm(loc=self.mu, scale=sigma).rvs(
            size=size, random_state=random_state
        )

        if return_variance:
            return beta, variance

        return beta


@dataclass
class InverseWishart:
    """Inverse Wishart distribution.

    Args:
        nu: degrees of freedom
        psi: scale matrix

    """

    nu: NUMERIC
    psi: NUMERIC

    @property
    def dist(self):
        return stats.invwishart(df=self.nu, scale=self.psi)


@dataclass
class Wishart:
    """Wishart distribution.

    Args:
        nu: degrees of freedom
        V: scale matrix

    """

    nu: NUMERIC
    V: NUMERIC

    @property
    def dist(self):
        return stats.wishart(df=self.nu, scale=self.V)


@dataclass
class NormalWishart:
    """Normal Wishart distribution.

    Parameterization from <a href=https://en.wikipedia.org/wiki/Normal-Wishart_distribution>Wikipedia</a>.

    Args:
        mu: mean
        lam: precision
        W: scale matrix
        nu: degrees of freedom

    """

    mu: NUMERIC
    lam: NUMERIC
    W: NUMERIC
    nu: NUMERIC

    @property
    def wishart(self):
        return Wishart(nu=self.nu, V=self.W)

    def sample_variance(
        self,
        size: int = 1,
        random_state: np.random.Generator | None = None,
        inv: Callable = np.linalg.inv,
    ) -> np.ndarray:
        """Sample variance

        Args:
            size: number of samples
            random_state: random state
            inv: matrix inversion function

        Returns:
            samples from the inverse wishart distribution

        """

        variance = inv(
            self.lam * self.wishart.dist.rvs(size=size, random_state=random_state)
        )

        if size == 1:
            variance = variance[None, ...]

        return variance

    def sample_mean(
        self,
        size: int = 1,
        return_variance: bool = False,
        random_state: np.random.Generator | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Sample mean

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution and optionally variance

        """

        variance = self.sample_variance(size=size, random_state=random_state)

        mean = np.stack(
            [
                stats.multivariate_normal(self.mu, cov=cov).rvs(
                    size=1,
                    random_state=random_state,
                )
                for cov in variance
            ]
        )

        if return_variance:
            return mean, variance

        return mean


@dataclass
class NormalInverseWishart:
    """Normal inverse Wishart distribution.

    Args:
        mu: mean
        kappa: precision
        nu: degrees of freedom
        psi: scale matrix

    """

    mu: NUMERIC
    kappa: NUMERIC
    nu: NUMERIC
    psi: NUMERIC

    @property
    def inverse_wishart(self):
        """Inverse wishart distribution."""
        return InverseWishart(nu=self.nu, psi=self.psi)

    @classmethod
    def from_inverse_wishart(
        cls,
        mu: NUMERIC,
        kappa: NUMERIC,
        inverse_wishart: InverseWishart,
    ):
        return cls(mu=mu, kappa=kappa, nu=inverse_wishart.nu, psi=inverse_wishart.psi)

    def sample_variance(
        self, size: int, random_state: np.random.Generator | None = None
    ) -> NUMERIC:
        """Sample precision from gamma distribution and invert.

        Args:
            size: number of samples
            random_state: random state

        Returns:
            samples from the inverse wishart distribution

        """
        variance = (
            self.inverse_wishart.dist.rvs(size=size, random_state=random_state)
            / self.kappa
        )
        if size == 1:
            variance = variance[None, ...]

        return variance

    def sample_mean(
        self,
        size: int,
        return_variance: bool = False,
        random_state: np.random.Generator | None = None,
    ) -> NUMERIC:
        """Sample the mean from the normal distribution.

        Args:
            size: number of samples
            return_variance: whether to return variance as well
            random_state: random state

        Returns:
            samples from the normal distribution and optionally variance

        """
        variance = self.sample_variance(size=size, random_state=random_state)

        mean = np.stack(
            [
                stats.multivariate_normal(self.mu, cov=cov).rvs(
                    size=1, random_state=random_state
                )
                for cov in variance
            ]
        )

        if return_variance:
            return mean, variance

        return mean


@dataclass
class LogNormal(ContinuousPlotDistMixin, SliceMixin):
    """Log normal distribution.

    Args:
        mu: mean
        sigma: standard deviation

    """

    mu: Real
    sigma: PositiveReal

    @property
    def dist(self):
        return stats.lognorm(s=self.sigma, loc=self.mu)


@dataclass
class Weibull(ContinuousPlotDistMixin, SliceMixin):
    """Weibull distribution.

    Parameterization from Section 2.11 of <a href="https://web.archive.org/web/20090529203101/http://www.people.cornell.edu/pages/df36/CONJINTRnew%20TEX.pdf">paper</a>.

    Args:
        beta: shape parameter
        theta: scale parameter

    Example:
        Recreation of the plot on <a href=https://en.wikipedia.org/wiki/Weibull_distribution>Wikipedia</a>.

        ```python
        import matplotlib.pyplot as plt
        import numpy as np

        from conjugate.distributions import Weibull

        lam = 1
        k = np.array([0.5, 1.0, 1.5, 5.0])

        beta = k
        theta = lam**beta

        distribution = Weibull(beta=beta, theta=theta)
        ax = distribution.set_bounds(0, 2.5).plot_pdf(
            label=["k=0.5", "k=1.0", "k=1.5", "k=5.0"],
            color=["blue", "red", "pink", "green"],
        )
        ax.legend()
        ```
        <!--
        plt.savefig("plot-check.png")
        plt.close()
        -->

    """

    beta: PositiveReal
    theta: PositiveReal

    @property
    def dist(self):
        k = self.beta
        lam = self.theta ** (1 / self.beta)
        return stats.weibull_min(c=k, scale=lam)


@dataclass
class InverseGaussian(ContinuousPlotDistMixin, SliceMixin):
    """Inverse Gaussian distribution.

    Parameterized by the mean and the shape, the probability density function
    is

        f(x | mu, lam) = sqrt(lam / (2 pi x^3)) exp(-lam (x - mu)^2 / (2 mu^2 x))

    Note:
        `scipy.stats.invgauss` uses a standard form where the mean is
        `mu * scale`, so the mean is passed as `mu / lam` with `scale=lam`.

    Args:
        mu: mean of the distribution
        lam: shape parameter

    Example:
        ```python
        import matplotlib.pyplot as plt
        import numpy as np

        from conjugate.distributions import InverseGaussian

        mu = np.array([1.0, 2.0, 4.0])
        lam = 2.0

        distribution = InverseGaussian(mu=mu, lam=lam)
        ax = distribution.set_bounds(0, 10).plot_pdf(label=["mu=1", "mu=2", "mu=4"])
        ax.legend()
        ```
        <!--
        plt.savefig("plot-check.png")
        plt.close()
        -->

    """

    mu: PositiveReal
    lam: PositiveReal

    @property
    def dist(self):
        return stats.invgauss(mu=self.mu / self.lam, scale=self.lam)


@dataclass
class Levy(ContinuousPlotDistMixin, SliceMixin):
    """Levy distribution.

    A stable distribution with support above the location parameter mu.
    It can be seen as a scaled inverse-chi-square distribution.

    <a href=https://en.wikipedia.org/wiki/L%C3%A9vy_distribution>Levy Distribution</a>
    <a href=https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levy.html>Scipy Docmentation</a>

    Args:
        mu: location parameter
        c: scale parameter

    """

    mu: Real
    c: PositiveReal

    @property
    def dist(self):
        return stats.levy(loc=self.mu, scale=self.c)


@dataclass
class Rayleigh(ContinuousPlotDistMixin, SliceMixin):
    """Rayleigh distribution.

    <a href=https://en.wikipedia.org/wiki/Rayleigh_distribution>Rayleigh Distribution</a>
    <a href=https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rayleigh.html>Scipy Docmentation</a>

    Args:
        sigma: scale parameter

    """

    sigma: PositiveReal

    @property
    def dist(self):
        return stats.rayleigh(scale=self.sigma)


@dataclass
class Nakagami(ContinuousPlotDistMixin, SliceMixin):
    """Nakagami distribution.

    <a href=https://en.wikipedia.org/wiki/Nakagami_distribution>Nakagami Distribution</a>
    <a href=https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nakagami.html>Scipy Docmentation</a>

    Args:
        m: shape parameter, at least 0.5
        omega: spread parameter

    Example:
        ```python
        import matplotlib.pyplot as plt
        import numpy as np

        from conjugate.distributions import Nakagami

        m = np.array([0.5, 1.0, 2.0])
        omega = 1

        distribution = Nakagami(m=m, omega=omega)
        ax = distribution.set_bounds(0, 2.5).plot_pdf(
            label=["m=0.5", "m=1.0", "m=2.0"],
        )
        ax.legend()
        ```

    """

    m: PositiveReal
    omega: PositiveReal

    @property
    def dist(self):
        # scipy uses a scale on x, so the spread parameter omega with
        # E[x^2] = omega corresponds to scale = sqrt(omega)
        return stats.nakagami(self.m, scale=self.omega**0.5)


@dataclass
class MaxwellBoltzmann(ContinuousPlotDistMixin, SliceMixin):
    """Maxwell-Boltzmann distribution.

    Distribution of the speed of molecules in an idealized gas, also
    known as the Maxwell distribution. scipy wraps it as `maxwell`.

    With theta = 1 / alpha^2, the likelihood is

        L(theta) proportional to theta^(3n / 2) exp(-theta * sum(x_i^2) / 2)

    which makes a Gamma prior on theta conjugate; see
    `maxwell_gamma` in `conjugate.models`.

    Args:
        alpha: scale parameter

    """

    alpha: PositiveReal

    @property
    def dist(self):
        return stats.maxwell(scale=self.alpha)


@dataclass
class Frechet(ContinuousPlotDistMixin, SliceMixin):
    """Frechet distribution.

    <a href=https://en.wikipedia.org/wiki/Fr%C3%A9chet_distribution>Frechet Distribution</a>

    Also known as the inverse Weibull distribution. scipy wraps it as
    `invweibull`; the `frechet_r` and `frechet_l` aliases only exist in
    older scipy versions.

    The closed-form density with shape alpha and scale lam is

        f(x) = alpha * lam^alpha * x^(-(alpha + 1)) * exp(-(lam / x)^alpha)

    which matches `stats.invweibull(c=alpha, scale=lam)` exactly: the
    scipy scale is the Frechet scale lam itself, unlike the Nakagami
    class where the scipy scale is a transformed parameter.

    Args:
        alpha: shape parameter
        lam: scale parameter

    Example:
        ```python
        import matplotlib.pyplot as plt
        import numpy as np

        from conjugate.distributions import Frechet

        alpha = np.array([1.0, 2.0, 5.0])
        lam = 1

        distribution = Frechet(alpha=alpha, lam=lam)
        ax = distribution.set_bounds(0, 2.5).plot_pdf(
            label=["alpha=1", "alpha=2", "alpha=5"],
        )
        ax.legend()
        ```

    """

    alpha: PositiveReal
    lam: PositiveReal

    @property
    def dist(self):
        # scipy's invweibull with shape c = alpha and scale = lam gives
        # exactly the Frechet density above; no reparameterization needed
        return stats.invweibull(c=self.alpha, scale=self.lam)


class _weighted_gamma_gen(stats.rv_continuous):
    """Kummer U based generator behind the WeightedGamma class."""

    def _argcheck(self, p, alpha, beta):
        return (p > 0) & (alpha > 0) & (beta >= 0)

    def _pdf(self, x, p, alpha, beta):
        z = 1 / alpha
        normalizing_constant = gamma(p) * hyperu(p, p + 1 - beta, z)
        return (
            x ** (p - 1)
            * np.exp(-x / alpha)
            * (1 + x) ** (-beta)
            / normalizing_constant
        )


class _lindley_gen(stats.rv_continuous):
    """Custom generator behind the Lindley class."""

    def _argcheck(self, theta):
        return theta > 0

    def _pdf(self, x, theta):
        return theta**2 / (1 + theta) * (1 + x) * np.exp(-theta * x)

    def _cdf(self, x, theta):
        return 1 - (1 + theta + theta * x) / (1 + theta) * np.exp(-theta * x)


class _unit_lindley_gen(stats.rv_continuous):
    """Custom generator behind the UnitLindley class."""

    def _argcheck(self, theta):
        return theta > 0

    def _pdf(self, x, theta):
        exponential_term = np.exp(-theta * x / (1 - x))
        return theta**2 / (1 + theta) * (1 - x) ** (-3) * exponential_term

    def _cdf(self, x, theta):
        return 1 - (1 + theta - x) / ((1 - x) * (1 + theta)) * np.exp(
            -theta * x / (1 - x)
        )


_weighted_gamma_dist = _weighted_gamma_gen(name="weighted_gamma", a=0.0)
_lindley_dist = _lindley_gen(name="lindley", a=0.0)
_unit_lindley_dist = _unit_lindley_gen(name="unit_lindley", a=0.0, b=1.0)


@dataclass
class WeightedGamma(ContinuousPlotDistMixin, SliceMixin):
    """Weighted gamma distribution.

    A three parameter extension of the gamma distribution with
    density proportional to

    `theta^(p - 1) exp(-theta / alpha) (1 + theta)^(-beta)`

    where `U` is the Kummer confluent hypergeometric function
    (`scipy.special.hyperu`). The beta = 0 case reduces to the plain
    Gamma distribution with shape `p` and scale `alpha`.

    Serves as the conjugate prior for the Lindley and unit Lindley
    likelihoods.

    Args:
        alpha: scale-like parameter, behaves like the gamma scale
        beta: tail damping exponent on (1 + theta)
        p: shape-like parameter, behaves like the gamma shape

    """

    alpha: PositiveReal
    beta: NUMERIC
    p: PositiveReal

    @property
    def dist(self):
        return _weighted_gamma_dist(self.p, self.alpha, self.beta)


@dataclass
class Lindley(ContinuousPlotDistMixin, SliceMixin):
    """Lindley distribution.

    A one parameter lifetime distribution on [0, inf) with
    density `theta^2 / (1 + theta) * (1 + x) * exp(-theta * x)`.

    It is a mixture of an Exponential(theta) and an Erlang(2, theta)
    with weights theta / (1 + theta) and 1 / (1 + theta), giving a
    one parameter alternative to exponential and gamma likelihoods with
    decreasing hazard.

    Args:
        theta: rate-like parameter

    """

    theta: PositiveReal

    @property
    def dist(self):
        return _lindley_dist(self.theta)


@dataclass
class UnitLindley(ContinuousPlotDistMixin, SliceMixin):
    """Unit Lindley distribution.

    A one parameter distribution on (0, 1) obtained by transforming a
    Lindley(theta) variate y with x = y / (1 + y). Density
    `theta^2 / (1 + theta) * (1 - x)^(-3) exp(-theta x / (1 - x))`.

    Useful for (0, 1) support data beyond the beta family.

    Args:
        theta: rate-like parameter

    """

    theta: PositiveReal

    @property
    def dist(self):
        return _unit_lindley_dist(self.theta)
