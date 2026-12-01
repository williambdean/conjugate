from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pypika import Field

from conjugate.distributions import (
    Beta,
    BetaBinomial,
    BetaGeometric,
    BetaNegativeBinomial,
    BetaPrime,
    BetaProportional,
    CompoundGamma,
    Dirichlet,
    Gamma,
    GammaKnownRateProportional,
    GammaProportional,
    InverseGamma,
    InverseGaussian,
    LogNormal,
    Lomax,
    MultivariateNormal,
    MultivariateStudentT,
    NegativeBinomial,
    Normal,
    NormalGamma,
    NormalInverseGamma,
    NormalInverseWishart,
    Pareto,
    ScaledInverseChiSquared,
    StudentT,
    WeightedGamma,
)
from conjugate.models import (
    bernoulli_beta,
    bernoulli_beta_predictive,
    bernoulli_beta_prime,
    beta,
    binomial_beta,
    exponential_gamma,
    exponential_gamma_predictive,
    frechet_known_shape,
    gamma,
    gamma_known_rate,
    gamma_known_shape,
    gamma_known_shape_predictive,
    geometric_beta,
    geometric_beta_predictive,
    get_binomial_beta_posterior_params,
    get_lindley_weighted_gamma_posterior_params,
    hypergeometric_beta_binomial,
    inverse_gamma_known_rate,
    inverse_gaussian_known_mean,
    inverse_gaussian_known_shape,
    levy_gamma,
    lindley_weighted_gamma,
    linear_regression,
    linear_regression_predictive,
    log_normal,
    maxwell_gamma,
    maxwell_gamma_predictive,
    multinomial_dirichlet,
    multivariate_normal,
    multivariate_normal_known_covariance,
    multivariate_normal_known_covariance_predictive,
    multivariate_normal_known_precision,
    multivariate_normal_known_precision_predictive,
    multivariate_normal_predictive,
    nakagami_known_shape,
    negative_binomial_beta,
    negative_binomial_beta_predictive,
    normal,
    normal_known_mean,
    normal_known_mean_predictive,
    normal_known_variance,
    normal_known_variance_predictive,
    normal_normal_inverse_gamma,
    normal_normal_inverse_gamma_predictive,
    normal_predictive,
    pareto_gamma,
    pareto_pareto_known_shape,
    poisson_gamma,
    poisson_gamma_predictive,
    rayleigh_gamma,
    rayleigh_gamma_predictive,
    uniform_pareto,
    unit_lindley_weighted_gamma,
    weibull_inverse_gamma_known_shape,
)

rng = np.random.default_rng(42)


class MockOperation:
    def __init__(self, left, right, operation: str):
        self.left = left
        self.right = right
        self.operation = operation

    def __str__(self) -> str:
        return f"{self.left} {self.operation} {self.right}"

    def __eq__(self, other) -> bool:
        if isinstance(self, MockOperation) and isinstance(other, MockOperation):
            return self.left == other.left and self.right == other.right

        return False


@dataclass
class Value:
    value: str

    def __str__(self) -> str:
        return str(self.value)

    def __add__(self, other: "Value") -> MockOperation:
        return MockOperation(self, other, "+")

    __radd__ = __add__

    def __sub__(self, other) -> MockOperation:
        return MockOperation(self, other, "-")

    def __rsub__(self, other) -> MockOperation:
        return MockOperation(other, self, "-")

    def __eq__(self, other) -> bool:
        if isinstance(self, Value) and isinstance(other, Value):
            return self.value == other.value

        return False


@pytest.mark.parametrize(
    "alpha_prior, beta_prior, n, x, alpha_post, beta_post",
    [
        (1, 1, 10, 5, 6, 6),
        # Things that work like numbers
        (
            Value("alpha_prior"),
            Value("beta_prior"),
            Value("N"),
            Value("X"),
            "alpha_prior + X",
            "beta_prior + N - X",
        ),
        (
            Field("alpha_prior"),
            Field("beta_prior"),
            Field("N"),
            Field("X"),
            Field("alpha_prior + X"),
            Field("beta_prior + N - X"),
        ),
    ],
)
def test_get_binomial_beta_posterior_params(
    alpha_prior, beta_prior, n, x, alpha_post, beta_post
) -> None:
    values = get_binomial_beta_posterior_params(
        alpha_prior=alpha_prior, beta_prior=beta_prior, n=n, x=x
    )

    def handle_value(value):
        if isinstance(value, int):
            return value
        return str(value)

    alpha_post_result, beta_post_result = [handle_value(value) for value in values]

    assert (alpha_post_result, beta_post_result) == (alpha_post, beta_post)


@pytest.mark.parametrize(
    "alpha, beta, N, x",
    [
        # All scalars
        (1, 1, 100, 50),
        # Vectorized Parameters
        (np.array([1, 10, 100]), 1, 100, 50),
        (1, np.array([1, 10, 100]), 100, 50),
        (np.array([1, 10, 100]), np.array([1, 10, 100]), 100, 50),
        # Vectorized Data
        (1, 1, np.array([10, 50, 100]), 1),
        (1, 1, 100, np.array([25, 50, 75])),
        (1, 1, np.array([100, 200, 300]), np.array([50, 40, 30])),
        # Both
        (np.array([1, 5]), np.array([1, 5]), np.array([10, 5]), np.array([5, 2])),
    ],
)
def test_handle_vectorize_values(alpha, beta, N, x) -> None:
    prior = Beta(alpha=alpha, beta=beta)
    posterior = binomial_beta(n=N, x=x, prior=prior)

    assert isinstance(posterior, Beta)

    ax = posterior.plot_pdf()
    assert isinstance(ax, plt.Axes)


def test_geometric_beta_model() -> None:
    prior = Beta(alpha=1, beta=1)

    N = 10
    X_TOTAL = 12

    posterior_one_start = geometric_beta(x_total=X_TOTAL, n=N, prior=prior)
    poisterior_zero_start = geometric_beta(
        x_total=X_TOTAL, n=N, prior=prior, one_start=False
    )

    assert isinstance(posterior_one_start, Beta)
    assert isinstance(poisterior_zero_start, Beta)
    assert posterior_one_start.dist.mean() > poisterior_zero_start.dist.mean()


def test_poisson_gamma_analysis() -> None:
    prior = Gamma(alpha=1, beta=1)
    posterior = poisson_gamma(n=10, x_total=5, prior=prior)

    assert isinstance(posterior, Gamma)

    pp = poisson_gamma_predictive(distribution=posterior)
    assert isinstance(pp, NegativeBinomial)

    pp_7days = poisson_gamma_predictive(distribution=posterior, n=7)
    assert isinstance(pp_7days, NegativeBinomial)


@pytest.mark.parametrize(
    "alpha",
    [
        np.array([1, 2, 3]),
        np.array([1, 2, 3, 4]),
        np.array(
            [
                [1, 2, 3],
                [4, 5, 6],
            ]
        ),
    ],
)
def test_multinomial_dirichlet_analysis(alpha) -> None:
    prior = Dirichlet(alpha=alpha)
    posterior = multinomial_dirichlet(x=1, prior=prior)

    assert isinstance(posterior, Dirichlet)
    assert isinstance(posterior.alpha, np.ndarray)

    assert posterior.dist.mean().shape == alpha.shape


@pytest.mark.parametrize(
    "intercept, slope, sigma",
    [
        (5, 2, 1),
        (5, 2, 1.1),
    ],
)
def test_linear_regression(intercept, slope, sigma) -> None:
    n_points = 100

    x = np.linspace(-5, 5, n_points)

    y = intercept + slope * x + rng.normal(loc=0, scale=sigma, size=n_points)

    X = np.stack(
        [
            np.ones_like(x),
            x,
        ]
    ).T

    prior = NormalInverseGamma(
        mu=np.array([0, 0]),
        delta_inverse=np.array(
            [
                [5, 0],
                [0, 5],
            ]
        ),
        alpha=1,
        beta=10,
    )

    posterior = linear_regression(X=X, y=y, prior=prior)

    beta_samples, variance_samples = posterior.sample_beta(
        size=500, return_variance=True, random_state=rng
    )
    sigma_samples = variance_samples**0.5

    def between(x, lower, upper):
        return lower <= x <= upper

    q = [0.025, 0.975]
    assert between(intercept, *np.quantile(beta_samples[:, 0], q=q))
    assert between(slope, *np.quantile(beta_samples[:, 1], q=q))
    assert between(sigma, *np.quantile(sigma_samples, q=q))

    posterior_predictive = linear_regression_predictive(distribution=posterior, X=X)
    assert isinstance(posterior_predictive, MultivariateStudentT)


def test_uniform_pareto_python_objects() -> None:
    samples = [1, 2, 3, 4, 5]
    n_samples = len(samples)

    prior = Pareto(x_m=1, alpha=1)
    posterior = uniform_pareto(x_max=max(samples), n=n_samples, prior=prior)

    assert isinstance(posterior, Pareto)
    assert posterior.x_m == 5
    assert posterior.alpha == 6


def test_uniform_pareto_numpy_objects() -> None:
    samples = np.array([1, 2, 3, 4, 5])
    n_samples = len(samples)

    prior = Pareto(x_m=1, alpha=1)
    posterior = uniform_pareto(x_max=samples.max(), n=n_samples, prior=prior)

    assert isinstance(posterior, Pareto)
    assert posterior.x_m == 5
    assert posterior.alpha == 6


def test_pareto_gamma() -> None:
    samples = np.array([1, 2, 3, 4, 5])
    n_samples = len(samples)

    prior = Gamma(alpha=1, beta=1)

    posterior = pareto_gamma(
        n=n_samples,
        ln_x_total=np.log(samples).sum(),
        x_m=samples.min(),
        prior=prior,
    )

    assert isinstance(posterior, Gamma)
    assert posterior.alpha == 6
    assert posterior.beta == 5.787491742782046


def test_pareto_pareto_known_shape() -> None:
    samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    n_samples = len(samples)

    known_alpha = 2
    prior = Pareto(x_m=1, alpha=12)

    posterior = pareto_pareto_known_shape(
        n=n_samples,
        x_min=samples.min(),
        alpha=known_alpha,
        prior=prior,
    )

    assert isinstance(posterior, Pareto)
    assert posterior.x_m == 1
    assert posterior.alpha == 2


def test_pareto_pareto_known_shape_truncated_posterior() -> None:
    """The truncated analytic posterior matches a direct grid-Bayes check."""
    from scipy.integrate import quad

    known_alpha = 1.0
    n = 20
    # numpy draws from a lomax, shifting by 1 gives a pareto with x_m = 1
    data = rng.pareto(known_alpha, size=n) + 1.0
    x_min = data.min()

    prior_x_m = 0.5
    prior_alpha = 40.0
    prior = Pareto(x_m=prior_x_m, alpha=prior_alpha)

    posterior = pareto_pareto_known_shape(
        n=n,
        x_min=x_min,
        alpha=known_alpha,
        prior=prior,
    )

    assert isinstance(posterior, Pareto)
    assert posterior.x_m == prior_x_m
    assert posterior.alpha == prior_alpha - known_alpha * n

    # the returned pareto form, truncated to [prior_x_m, x_min] and
    # renormalized, must match the direct likelihood x prior posterior
    def kernel(x):
        return x ** (known_alpha * n) * prior.dist.pdf(x)

    normalizer = quad(kernel, prior_x_m, x_min)[0]

    posterior_cdf_at_x_min = posterior.dist.cdf(x_min)

    for x in [0.6, 0.75, 0.9, 1.05, x_min - 1e-4]:
        direct = kernel(x) / normalizer
        truncated = posterior.dist.pdf(x) / posterior_cdf_at_x_min
        assert truncated == pytest.approx(direct, rel=1e-8)

    def posterior_mean(q):
        return q * kernel(q)

    direct_mean = quad(posterior_mean, prior_x_m, x_min)[0] / normalizer
    edges = np.linspace(prior_x_m, x_min, 100_001)
    grid = (edges[:-1] + edges[1:]) / 2
    grid_mean = np.average(grid, weights=kernel(grid))

    assert grid_mean == pytest.approx(direct_mean, rel=1e-6)


def test_pareto_pareto_known_shape_improper_prior() -> None:
    samples = np.array([1.0, 2.0, 3.0])
    n_samples = len(samples)

    known_alpha = 2

    with pytest.raises(ValueError, match="proper"):
        pareto_pareto_known_shape(
            n=n_samples,
            x_min=samples.min(),
            alpha=known_alpha,
            prior=Pareto(x_m=1, alpha=known_alpha * n_samples),
        )


def test_pareto_pareto_known_shape_invalid_data() -> None:
    samples = np.array([0.5, 2.0, 3.0])

    with pytest.raises(ValueError, match="at least the prior minimum"):
        pareto_pareto_known_shape(
            n=3,
            x_min=samples.min(),
            alpha=1,
            prior=Pareto(x_m=1, alpha=10),
        )


def test_exponential_gamma() -> None:
    data = [1, 2, 3, 4, 5]

    n = len(data)
    x_total = sum(data)

    prior = Gamma(alpha=1, beta=1)
    posterior = exponential_gamma(x_total=x_total, n=n, prior=prior)

    assert isinstance(posterior, Gamma)
    assert posterior == Gamma(alpha=6, beta=16)
    assert posterior == gamma_known_shape(x_total=x_total, n=n, alpha=1, prior=prior)

    posterior_predictive = exponential_gamma_predictive(distribution=posterior)

    assert isinstance(posterior_predictive, Lomax)
    assert posterior_predictive == Lomax(alpha=posterior.alpha, lam=posterior.beta)


def test_exponential_gamma_predictive_matches_marginal_integral() -> None:
    from scipy.integrate import quad

    alpha, beta = 4.0, 10.0
    dist = Gamma(alpha=alpha, beta=beta)
    predictive = exponential_gamma_predictive(distribution=dist)

    assert predictive == Lomax(alpha=alpha, lam=beta)
    assert np.isclose(predictive.dist.mean(), beta / (alpha - 1))

    for x in (0.1, 1.0, 5.0):
        marginal_pdf, _ = quad(
            lambda lam, x_val=x: lam * np.exp(-lam * x_val) * dist.dist.pdf(lam),
            0.0,
            np.inf,
        )
        assert np.isclose(predictive.dist.pdf(x), marginal_pdf, rtol=1e-7)


def test_inverse_gaussian_known_shape() -> None:
    lam = 2.0
    true_phi = 0.5

    data = InverseGaussian(mu=1 / true_phi, lam=lam).dist.rvs(size=25, random_state=rng)

    prior = Normal(0.4, 0.25)
    posterior = inverse_gaussian_known_shape(
        x_total=data.sum(),
        n=len(data),
        lam=lam,
        prior=prior,
    )

    assert isinstance(posterior, Normal)

    # pinned against the closed form conjugate update
    prior_precision = 1 / prior.sigma**2
    precision_post = prior_precision + lam * data.sum()
    expected_mu = (lam * len(data) + prior_precision * prior.mu) / precision_post

    assert np.isclose(posterior.mu, expected_mu)
    assert np.isclose(posterior.sigma, precision_post**-0.5)

    # numerical check against direct integration of likelihood times prior
    from scipy.integrate import quad

    def unnorm_pdf(phi: np.ndarray | float) -> np.ndarray | float:
        likelihood = np.exp(-lam / 2 * (phi**2 * data.sum() - 2 * phi * len(data)))
        return likelihood * prior.dist.pdf(phi)

    evidence = quad(unnorm_pdf, -np.inf, np.inf)[0]

    x_values = np.linspace(1e-6, posterior.mu + 5 * posterior.sigma, 100)
    expected_pdf = unnorm_pdf(x_values) / evidence

    assert np.allclose(posterior.dist.pdf(x_values), expected_pdf, rtol=1e-7)


def test_inverse_gaussian_known_mean() -> None:
    m = 2.0

    data = InverseGaussian(mu=m, lam=3.0).dist.rvs(size=25, random_state=rng)

    prior = Gamma(2, 1)
    posterior = inverse_gaussian_known_mean(
        x_total=data.sum(),
        reciprocal_x_total=np.reciprocal(data).sum(),
        n=len(data),
        m=m,
        prior=prior,
    )

    assert isinstance(posterior, Gamma)

    # pinned against the closed form conjugate update
    s_b = (data.sum() / m**2 - 2 * len(data) / m + np.reciprocal(data).sum()) / 2
    expected_alpha = prior.alpha + len(data) / 2
    expected_beta = prior.beta + s_b

    assert np.isclose(posterior.alpha, expected_alpha)
    assert np.isclose(posterior.beta, expected_beta)

    # numerical check against direct integration of likelihood times prior
    from scipy.integrate import quad

    def unnorm_pdf(lam: np.ndarray | float) -> np.ndarray | float:
        likelihood = lam ** (len(data) / 2) * np.exp(-lam * s_b)
        return likelihood * prior.dist.pdf(lam)

    evidence = quad(unnorm_pdf, 0.0, np.inf)[0]

    lam_values = np.linspace(1e-6, posterior.alpha + 10 * np.sqrt(posterior.beta), 100)
    expected_pdf = unnorm_pdf(lam_values) / evidence

    assert np.allclose(posterior.dist.pdf(lam_values), expected_pdf, rtol=1e-7)


def test_inverse_gaussian_known_mean_wrong_prior_type_raises() -> None:
    prior = Normal(1, 1)
    match = "Expected prior to be of type 'Gamma', got 'Normal' instead."
    with pytest.raises(ValueError, match=match):
        inverse_gaussian_known_mean(
            x_total=1, reciprocal_x_total=1, n=1, m=1, prior=prior
        )


def test_levy_gamma() -> None:
    prior = Gamma(alpha=2, beta=1)

    mu_known = 1
    data = np.array([2.0, 2.5, 4.0, 7.0])
    n = len(data)
    reciprocal_x_total = (1 / (data - mu_known)).sum()

    posterior = levy_gamma(
        n=n,
        reciprocal_x_total=reciprocal_x_total,
        prior=prior,
    )

    assert isinstance(posterior, Gamma)
    assert posterior == Gamma(
        alpha=prior.alpha + n / 2,
        beta=prior.beta + reciprocal_x_total / 2,
    )


def test_levy_gamma_wrong_prior_type_raises() -> None:
    prior = InverseGamma(1, 1)
    match = "Expected prior to be of type 'Gamma', got 'InverseGamma' instead."
    with pytest.raises(ValueError, match=match):
        levy_gamma(n=1, reciprocal_x_total=1, prior=prior)


def test_levy_gamma_posterior_matches_direct_integration() -> None:
    from scipy.integrate import quad

    prior = Gamma(alpha=2, beta=1)
    mu_known = 1
    data = np.array([2.0, 2.5, 4.0, 7.0])

    n = len(data)
    reciprocal_x_total = (1 / (data - mu_known)).sum()

    posterior = levy_gamma(
        n=n,
        reciprocal_x_total=reciprocal_x_total,
        prior=prior,
    )

    def likelihood(c):
        return c ** (n / 2) * np.exp(-c / 2 * reciprocal_x_total)

    normalization, _ = quad(
        lambda c: likelihood(c) * prior.dist.pdf(c),
        0.0,
        np.inf,
    )

    for c in (0.25, 0.5, 1.0, 2.0, 4.0):
        np.testing.assert_allclose(
            posterior.dist.pdf(c),
            likelihood(c) * prior.dist.pdf(c) / normalization,
            rtol=1e-7,
        )


def test_rayleigh_gamma() -> None:
    data = [1.0, 2.0, 3.0]

    n = len(data)
    x2_total = sum(x**2 for x in data)

    prior = Gamma(alpha=2, beta=3)
    posterior = rayleigh_gamma(n=n, x2_total=x2_total, prior=prior)

    assert isinstance(posterior, Gamma)
    assert posterior == Gamma(alpha=5, beta=3 + x2_total / 2)

    posterior_predictive = rayleigh_gamma_predictive(distribution=posterior)

    assert isinstance(posterior_predictive, Lomax)
    assert posterior_predictive == Lomax(alpha=posterior.alpha, lam=posterior.beta)


def test_rayleigh_gamma_posterior_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.5, 1.2, 2.1, 0.7])

    n = len(data)
    x2_total = (data**2).sum()

    prior = Gamma(alpha=2.5, beta=1.5)
    posterior = rayleigh_gamma(n=n, x2_total=x2_total, prior=prior)

    def unnorm_posterior(theta: np.ndarray | float) -> np.ndarray | float:
        likelihood = theta**n * np.exp(-theta * x2_total / 2)
        return likelihood * prior.dist.pdf(theta)

    denominator, _ = quad(unnorm_posterior, 0.0, np.inf)
    expected_mean_num, _ = quad(
        lambda theta: theta * unnorm_posterior(theta), 0.0, np.inf
    )
    expected_mean = expected_mean_num / denominator

    np.testing.assert_allclose(posterior.dist.mean(), expected_mean)


def test_rayleigh_gamma_predictive_matches_marginal_integral() -> None:
    from scipy.integrate import quad

    alpha, beta = 4.0, 10.0
    dist = Gamma(alpha=alpha, beta=beta)
    predictive = rayleigh_gamma_predictive(distribution=dist)

    assert predictive == Lomax(alpha=alpha, lam=beta)

    for x in (0.1, 1.0, 5.0):
        marginal_pdf, _ = quad(
            lambda theta, x_val=x: (
                theta * x_val * np.exp(-theta * x_val**2 / 2) * dist.dist.pdf(theta)
            ),
            0.0,
            np.inf,
        )
        # The predictive is a Lomax distribution for Y = X^2 / 2
        # so the pdf of X is f_Y(x^2 / 2) * x
        predictive_pdf = predictive.dist.pdf(x**2 / 2) * x
        assert np.isclose(predictive_pdf, marginal_pdf, rtol=1e-7)


def test_nakagami_known_shape() -> None:
    data = np.array([0.5, 1.2, 2.0, 0.7, 1.9])

    n = len(data)
    x2_total = (data**2).sum()
    m = 1.5

    prior = InverseGamma(2, 3)
    posterior = nakagami_known_shape(x2_total=x2_total, n=n, m=m, prior=prior)

    assert isinstance(posterior, InverseGamma)
    assert posterior == InverseGamma(alpha=2 + m * n, beta=3 + m * x2_total)


def test_nakagami_known_shape_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.5, 1.2, 2.0, 0.7, 1.9])

    n = len(data)
    x2_total = (data**2).sum()
    m = 1.5

    prior = InverseGamma(2, 3)
    posterior = nakagami_known_shape(x2_total=x2_total, n=n, m=m, prior=prior)

    def likelihood(omega: np.ndarray) -> np.ndarray:
        # Nakagami likelihood with known shape up to a constant
        return omega ** (-m * n) * np.exp(-m * x2_total / omega)

    def unnormalized_pdf(omega: float) -> float:
        return prior.dist.pdf(omega) * likelihood(omega)

    normalizing_constant, _ = quad(unnormalized_pdf, 0, np.inf)

    for omega in (0.5, 1.0, 2.0, 5.0):
        direct_pdf = unnormalized_pdf(omega) / normalizing_constant
        assert np.isclose(
            posterior.dist.pdf(omega),
            direct_pdf,
            rtol=1e-7,
        )


def test_frechet_known_shape() -> None:
    data = np.array([0.5, 1.2, 2.0, 0.7, 1.9])

    n = len(data)
    alpha = 2.0
    x_inverse_alpha_total = (data**-alpha).sum()

    prior = Gamma(2, 3)
    posterior = frechet_known_shape(
        n=n,
        x_inverse_alpha_total=x_inverse_alpha_total,
        alpha=alpha,
        prior=prior,
    )

    assert isinstance(posterior, Gamma)
    assert posterior == Gamma(alpha=2 + n, beta=3 + x_inverse_alpha_total)


def test_frechet_known_shape_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.5, 1.2, 2.0, 0.7, 1.9])

    n = len(data)
    alpha = 2.0
    x_inverse_alpha_total = (data**-alpha).sum()

    prior = Gamma(2, 3)
    posterior = frechet_known_shape(
        n=n,
        x_inverse_alpha_total=x_inverse_alpha_total,
        alpha=alpha,
        prior=prior,
    )

    def likelihood(lam: np.ndarray) -> np.ndarray:
        # Frechet likelihood with known shape up to a constant
        return lam**n * np.exp(-lam * x_inverse_alpha_total)

    def unnormalized_pdf(lam: float) -> float:
        return prior.dist.pdf(lam) * likelihood(lam)

    normalizing_constant, _ = quad(unnormalized_pdf, 0, np.inf)

    for lam in (0.5, 1.0, 2.0, 5.0):
        direct_pdf = unnormalized_pdf(lam) / normalizing_constant
        assert np.isclose(
            posterior.dist.pdf(lam),
            direct_pdf,
            rtol=1e-7,
        )


def test_frechet_known_shape_wrong_prior_type_raises() -> None:
    prior = InverseGamma(1, 1)
    match = "Expected prior to be of type 'Gamma', got 'InverseGamma' instead."
    with pytest.raises(ValueError, match=match):
        frechet_known_shape(
            n=1,
            x_inverse_alpha_total=1,
            alpha=2.0,
            prior=prior,
        )


def test_maxwell_gamma() -> None:
    data = np.array([1.0, 2.0, 3.0, 4.0])
    n = len(data)
    x2_total = (data**2).sum()

    prior = Gamma(alpha=2, beta=1)
    posterior = maxwell_gamma(x2_total=x2_total, n=n, prior=prior)

    assert isinstance(posterior, Gamma)
    assert posterior == Gamma(alpha=2 + 1.5 * n, beta=1 + x2_total / 2)
    assert posterior == Gamma(alpha=8.0, beta=16.0)


def test_maxwell_gamma_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.8, 1.2, 2.1])
    n = len(data)
    x2_total = (data**2).sum()

    prior = Gamma(alpha=2, beta=1)
    posterior = maxwell_gamma(x2_total=x2_total, n=n, prior=prior)

    assert posterior == Gamma(alpha=2 + 1.5 * n, beta=1 + x2_total / 2)

    def unnormalized(theta: np.ndarray) -> np.ndarray:
        likelihood = theta ** (1.5 * n) * np.exp(-theta * x2_total / 2)
        return prior.dist.pdf(theta) * likelihood

    normalization, _ = quad(unnormalized, 0.0, np.inf)

    for theta in (0.5, 1.0, 2.0):
        direct = unnormalized(theta) / normalization
        assert np.isclose(posterior.dist.pdf(theta), direct, rtol=1e-7)


def test_maxwell_gamma_predictive_matches_direct_integration() -> None:
    from scipy.integrate import quad

    alpha, beta = 5.0, 7.5
    posterior = Gamma(alpha=alpha, beta=beta)
    predictive = maxwell_gamma_predictive(distribution=posterior)

    assert isinstance(predictive, BetaPrime)
    assert predictive == BetaPrime(alpha=1.5, beta=alpha, lam=beta)

    # Predictive of Y = X^2 / 2: integrating theta out of
    # f_Y(y) proportional to y^(1/2) theta^(3/2) exp(-theta y)
    for y in (0.1, 0.5, 1.5):
        marginal_pdf, _ = quad(
            lambda theta, y_val=y: (
                np.sqrt(2 / np.pi)
                * np.sqrt(2 * y_val)
                * theta**1.5
                * np.exp(-theta * y_val)
                * posterior.dist.pdf(theta)
            ),
            0.0,
            np.inf,
        )
        assert np.isclose(predictive.dist.pdf(y), marginal_pdf, rtol=1e-7)


def test_normal_known_variance() -> None:
    known_var = 2.5

    data = np.array([1, 2, 3, 4, 5])

    prior = Normal(0, 1)
    posterior = normal_known_variance(
        x_total=data.sum(), n=len(data), var=known_var, prior=prior
    )

    assert isinstance(posterior, Normal)

    posterior_predictive = normal_known_variance_predictive(
        var=known_var, distribution=posterior
    )
    assert isinstance(posterior_predictive, Normal)


def test_normal_known_mean() -> None:
    known_mu = 0

    data = np.array([1, 2, 3, 4, 5])

    prior = InverseGamma(1, 1)
    posterior = normal_known_mean(
        x_total=data.sum(),
        x2_total=(data**2).sum(),
        n=len(data),
        mu=known_mu,
        prior=prior,
    )

    assert isinstance(posterior, InverseGamma)

    posterior_predictive = normal_known_mean_predictive(
        mu=known_mu,
        distribution=posterior,
    )
    assert isinstance(posterior_predictive, StudentT)


def test_normal_normal_inverse_gamma() -> None:
    true_mu, true_sigma = 25, 7.5

    true = Normal(true_mu, true_sigma)

    n = 25
    data = true.dist.rvs(size=n, random_state=rng)

    prior = NormalInverseGamma(0.0, alpha=1 / 5, beta=10, nu=1 / 25)
    posterior = normal(
        x_total=data.sum(),
        x2_total=(data**2).sum(),
        n=n,
        prior=prior,
    )

    assert isinstance(posterior, NormalInverseGamma)

    posterior_predictive = normal_predictive(
        distribution=posterior,
    )
    assert isinstance(posterior_predictive, StudentT)

    prior_predictive = normal_predictive(
        distribution=prior,
    )

    assert (
        prior_predictive.dist.logpdf(data).sum()
        < posterior_predictive.dist.logpdf(data).sum()
    )


@pytest.mark.parametrize(
    "shape",
    [
        1,
        np.array([1, 2, 3]),
        np.array([[1, 2, 3], [1, 1, 1]]),
    ],
)
def test_gamma_known_shape(shape) -> None:
    data = np.array([1, 2, 3, 4, 5])

    prior = Gamma(alpha=1, beta=1)
    posterior = gamma_known_shape(
        x_total=data.sum(),
        n=len(data),
        alpha=shape,
        prior=prior,
    )

    assert isinstance(posterior, Gamma)

    posterior_predictive = gamma_known_shape_predictive(
        alpha=shape,
        distribution=posterior,
    )
    assert isinstance(posterior_predictive, CompoundGamma)


def test_gamma_proportional_model() -> None:
    true_alpha, true_beta = 2, 6
    true = Gamma(alpha=true_alpha, beta=true_beta)

    n_samples = 15
    samples = true.dist.rvs(size=n_samples, random_state=0)

    prior = GammaProportional(1, 1, 1, 1)
    posterior = gamma(
        x_total=samples.sum(),
        x_prod=np.prod(samples),
        n=n_samples,
        prior=prior,
    )

    assert isinstance(posterior, GammaProportional)

    # TODO: add a comparison to the true for prior and posterior


def test_gamma_known_rate() -> None:
    true_alpha, true_beta = 2, 6
    true = Gamma(alpha=true_alpha, beta=true_beta)

    n_samples = 15
    samples = true.dist.rvs(size=n_samples, random_state=0)

    prior = GammaKnownRateProportional(1, 1, 1)
    posterior = gamma_known_rate(
        x_prod=np.prod(samples),
        n=n_samples,
        beta=true_beta,
        prior=prior,
    )

    assert isinstance(posterior, GammaKnownRateProportional)


def test_beta_proportional_model() -> None:
    true_alpha, true_beta = 2, 6
    true = Beta(alpha=true_alpha, beta=true_beta)

    n_samples = 15
    samples = true.dist.rvs(size=n_samples, random_state=0)

    prior = BetaProportional(0.25, 0.25, 1)
    posterior = beta(
        x_prod=np.prod(samples),
        one_minus_x_prod=np.prod(1 - samples),
        n=n_samples,
        prior=prior,
    )

    assert isinstance(posterior, BetaProportional)


def test_multivariate_normal() -> None:
    mu = np.array([1, 2, 3])
    sigma = np.array(
        [
            [1, 0, 0],
            [0, 2, 0],
            [0, 0, 3],
        ]
    )

    true = MultivariateNormal(mu, sigma)

    n_samples = 15
    X = true.dist.rvs(size=n_samples, random_state=0)

    prior = NormalInverseWishart(
        mu=np.zeros_like(mu),
        kappa=1,
        nu=len(mu),
        psi=np.eye(len(mu)),
    )
    posterior = multivariate_normal(
        X=X,
        prior=prior,
    )
    assert isinstance(posterior, NormalInverseWishart)

    prior_predictive = multivariate_normal_predictive(distribution=prior)
    posterior_predictive = multivariate_normal_predictive(distribution=posterior)
    assert isinstance(posterior_predictive, MultivariateStudentT)
    assert prior_predictive.dist.logpdf(mu) < posterior_predictive.dist.logpdf(mu)
    assert (
        prior_predictive.dist.logpdf(X).sum()
        < posterior_predictive.dist.logpdf(X).sum()
    )


def test_log_normal() -> None:
    true_mu, true_sigma = 0.25, 2.5

    true = LogNormal(true_mu, true_sigma)

    n = 25
    # pinned random state: the shared module-level rng makes this test
    # sensitive to test order, and some draws are unrepresentative
    data = true.dist.rvs(size=n, random_state=42)
    ln_data = np.log(data)

    prior = NormalInverseGamma(0.0, alpha=1 / 5, beta=10, nu=1 / 25)
    posterior = log_normal(
        ln_x_total=ln_data.sum(),
        ln_x2_total=(ln_data**2).sum(),
        n=n,
        prior=prior,
    )

    assert isinstance(posterior, NormalInverseGamma)
    assert posterior.inverse_gamma.dist.logpdf(
        true_sigma**2
    ) > prior.inverse_gamma.dist.logpdf(true_sigma**2)


def test_bernoulli_beta() -> None:
    prior = Beta(alpha=1, beta=1)
    posterior = bernoulli_beta(
        x=0,
        prior=prior,
    )
    assert posterior == Beta(alpha=1, beta=2)


def test_bernoulli_beta_predictive() -> None:
    prior = Beta(alpha=1, beta=1)
    pp = bernoulli_beta_predictive(distribution=prior)

    assert pp == BetaBinomial(n=1, alpha=1, beta=1)


def test_bernoulli_beta_prime() -> None:
    prior = BetaPrime(alpha=1, beta=1)

    posterior = bernoulli_beta_prime(x=1, prior=prior)
    assert posterior == BetaPrime(alpha=2, beta=1)

    posterior = bernoulli_beta_prime(x=0, prior=prior)
    assert posterior == BetaPrime(alpha=1, beta=2)


def test_bernoulli_beta_prime_matches_bernoulli_beta() -> None:
    # Transforming the odds-space posterior to probability space gives
    # the same density as the beta posterior for the same data
    alpha_prior, beta_prior = 2, 5
    x = 1

    odds_posterior = bernoulli_beta_prime(
        x=x,
        prior=BetaPrime(alpha=alpha_prior, beta=beta_prior),
    )
    prob_posterior = bernoulli_beta(
        x=x,
        prior=Beta(alpha=alpha_prior, beta=beta_prior),
    )

    p = np.linspace(0.05, 0.95, 100)
    lam = p / (1 - p)

    # p = lam / (1 + lam) has jacobian dlam / dp = 1 / (1 - p) ** 2
    density_from_odds = odds_posterior.dist.pdf(lam) / (1 - p) ** 2

    np.testing.assert_allclose(
        density_from_odds,
        prob_posterior.dist.pdf(p),
    )


def test_negative_binomial_beta() -> None:
    prior = Beta(alpha=1, beta=1)
    posterior = negative_binomial_beta(
        r=10,
        n=15,
        x=5,
        prior=prior,
    )

    assert posterior == Beta(
        alpha=151,
        beta=6,
    )


def test_negative_binomial_beta_predictive() -> None:
    prior = Beta(alpha=1, beta=1)
    pp = negative_binomial_beta_predictive(r=10, distribution=prior)

    assert pp == BetaNegativeBinomial(n=10, alpha=1, beta=1)


def test_hypergeometric_beta_binomial() -> None:
    prior = BetaBinomial(n=10, alpha=1, beta=1)
    posterior = hypergeometric_beta_binomial(
        x_total=5,
        n=20,
        prior=prior,
    )

    assert posterior == BetaBinomial(
        n=10,
        alpha=6,
        beta=6,
    )


def test_wrong_prior_type_raises() -> None:
    prior = Gamma(1, 1)
    match = "Expected prior to be of type 'Beta', got 'Gamma' instead."
    with pytest.raises(ValueError, match=match):
        bernoulli_beta(x=0, prior=prior)


def test_wrong_distribution_type_raises() -> None:
    distribution = Gamma(1, 1)
    match = "Expected distribution to be of type 'Beta', got 'Gamma' instead."
    with pytest.raises(ValueError, match=match):
        bernoulli_beta_predictive(distribution=distribution)


def test_inverse_gamma_known_rate() -> None:
    prior = Gamma(1, 1)
    posterior = inverse_gamma_known_rate(
        reciprocal_x_total=1,
        n=1,
        alpha=1,
        prior=prior,
    )
    assert isinstance(posterior, Gamma)


def test_normal_known_mean_alternative_prior() -> None:
    prior = ScaledInverseChiSquared(1, 1)
    posterior = normal_known_mean(
        x_total=0,
        x2_total=1,
        n=1,
        mu=0,
        prior=prior,
    )

    assert isinstance(posterior, ScaledInverseChiSquared)


def test_normal_known_mean_alternative_prior_predictive() -> None:
    distribution = ScaledInverseChiSquared(1, 1)
    predictive = normal_known_mean_predictive(
        mu=0,
        distribution=distribution,
    )

    assert isinstance(predictive, StudentT)


def test_weibull_known_shape() -> None:
    prior = InverseGamma(1, 1)
    posterior = weibull_inverse_gamma_known_shape(n=1, x_beta_total=1, prior=prior)

    assert isinstance(posterior, InverseGamma)


def test_geometric_beta_predictive() -> None:
    distribution = Beta(1, 1)
    predictive = geometric_beta_predictive(distribution=distribution)
    assert isinstance(predictive, BetaGeometric)


def test_multivarate_normal_known_covariance() -> None:
    cov = np.eye(3)
    prior = MultivariateNormal(mu=np.zeros(3), cov=np.eye(3))
    posterior = multivariate_normal_known_covariance(
        n=1,
        x_bar=np.zeros(3),
        cov=cov,
        prior=prior,
    )

    assert isinstance(posterior, MultivariateNormal)


def test_multivariate_normal_known_covariance_predictive() -> None:
    cov = np.eye(3)
    distribution = MultivariateNormal(mu=np.zeros(3), cov=np.eye(3))
    predictive = multivariate_normal_known_covariance_predictive(
        distribution=distribution,
        cov=cov,
    )

    assert isinstance(predictive, MultivariateNormal)


def test_multivariate_normal_known_precision() -> None:
    precision = np.eye(3)
    prior = MultivariateNormal(mu=np.zeros(3), cov=np.eye(3))
    posterior = multivariate_normal_known_precision(
        n=1,
        x_bar=np.zeros(3),
        precision=precision,
        prior=prior,
    )

    assert isinstance(posterior, MultivariateNormal)


def test_multivariate_normal_known_precision_predictive() -> None:
    precision = np.eye(3)
    distribution = MultivariateNormal(mu=np.zeros(3), cov=np.eye(3))
    predictive = multivariate_normal_known_precision_predictive(
        distribution=distribution,
        precision=precision,
    )

    assert isinstance(predictive, MultivariateNormal)


@pytest.mark.parametrize(
    "prior",
    [
        NormalGamma(mu=0, lam=1, alpha=1, beta=1),
        NormalInverseGamma(mu=0, nu=1, alpha=1, beta=1),
    ],
)
def test_normal(prior) -> None:
    mu = 1
    sigma = 0.25
    n = 100

    data = rng.normal(loc=mu, scale=sigma, size=n)

    posterior = normal(
        x_total=data.sum(),
        n=len(data),
        x2_total=(data**2).sum(),
        prior=prior,
    )

    assert isinstance(posterior, prior.__class__)


def test_normal_wrong_prior_type() -> None:
    prior = Gamma(1, 1)
    with pytest.raises(ValueError, match="NormalInverseGamma | NormalGamma"):
        normal(x_total=0, x2_total=1, n=1, prior=prior)


def test_normal_normal_inverse_gamma_deprecation() -> None:
    prior = NormalInverseGamma(mu=0, nu=1, alpha=1, beta=1)
    match = "This function is deprecated"
    with pytest.warns(DeprecationWarning, match=match):
        posterior = normal_normal_inverse_gamma(
            x_total=0,
            x2_total=1,
            n=1,
            prior=prior,
        )

    assert isinstance(posterior, NormalInverseGamma)


def test_normal_normal_inverse_gamma_predictive_deprecation() -> None:
    distribution = NormalInverseGamma(mu=0, nu=1, alpha=1, beta=1)
    match = "This function is deprecated"
    with pytest.warns(DeprecationWarning, match=match):
        predictive = normal_normal_inverse_gamma_predictive(
            distribution=distribution,
        )

    assert isinstance(predictive, StudentT)


def test_lindley_weighted_gamma() -> None:
    data = [1, 2, 3, 4, 5]

    n = len(data)
    x_total = sum(data)

    prior = WeightedGamma(alpha=1, beta=2, p=3)
    posterior = lindley_weighted_gamma(x_total=x_total, n=n, prior=prior)

    assert isinstance(posterior, WeightedGamma)
    assert posterior == WeightedGamma(alpha=1 / 16, beta=7, p=13)


def test_lindley_weighted_gamma_posterior_params() -> None:
    alpha, beta, p = 1.0, 2.0, 3.0
    x_total, n = 15, 5

    alpha_post, beta_post, p_post = get_lindley_weighted_gamma_posterior_params(
        alpha=alpha,
        beta=beta,
        p=p,
        x_total=x_total,
        n=n,
    )

    assert alpha_post == alpha / (1 + alpha * x_total)
    assert beta_post == beta + n
    assert p_post == p + 2 * n


def test_lindley_weighted_gamma_posterior_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.5, 1.0, 2.5])
    n = len(data)
    x_total = data.sum()

    prior = WeightedGamma(alpha=1.0, beta=2.0, p=3.0)
    posterior = lindley_weighted_gamma(x_total=x_total, n=n, prior=prior)

    def likelihood(theta: float) -> float:
        return np.prod(
            theta**2 / (1 + theta) * (1 + data) * np.exp(-theta * data),
        )

    def unnormalized_posterior(theta: float) -> float:
        return prior.dist.pdf(theta) * likelihood(theta)

    normalizing_constant, _ = quad(unnormalized_posterior, 0, 100, limit=200)

    for theta in (0.5, 1.0, 2.0):
        expected = unnormalized_posterior(theta) / normalizing_constant
        assert np.isclose(posterior.dist.pdf(theta), expected, rtol=1e-6)


def test_lindley_weighted_gamma_rejects_non_weighted_gamma_prior() -> None:
    with pytest.raises(ValueError):
        lindley_weighted_gamma(x_total=1, n=1, prior=Gamma(1, 1))


def test_unit_lindley_weighted_gamma() -> None:
    data = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    n = len(data)
    t_total = (data / (1 - data)).sum()

    prior = WeightedGamma(alpha=1, beta=2, p=3)
    posterior = unit_lindley_weighted_gamma(t_total=t_total, n=n, prior=prior)

    expected_alpha = 1 / (1 + t_total)
    assert isinstance(posterior, WeightedGamma)
    assert posterior == WeightedGamma(alpha=expected_alpha, beta=7, p=13)


def test_unit_lindley_wg_posterior_matches_direct_integration() -> None:
    from scipy.integrate import quad

    data = np.array([0.1, 0.3, 0.6])
    n = len(data)
    t_total = (data / (1 - data)).sum()

    prior = WeightedGamma(alpha=1.0, beta=2.0, p=3.0)
    posterior = unit_lindley_weighted_gamma(t_total=t_total, n=n, prior=prior)

    def likelihood(theta: float) -> float:
        return np.prod(
            theta**2
            / (1 + theta)
            * (1 - data) ** (-3)
            * np.exp(-theta * data / (1 - data))
        )

    def unnormalized_posterior(theta: float) -> float:
        return prior.dist.pdf(theta) * likelihood(theta)

    normalizing_constant, _ = quad(unnormalized_posterior, 0, 100, limit=200)

    for theta in (0.5, 1.0, 2.0):
        expected = unnormalized_posterior(theta) / normalizing_constant
        assert np.isclose(posterior.dist.pdf(theta), expected, rtol=1e-6)


def test_unit_lindley_kernel_identity() -> None:
    data = np.array([0.1, 0.4, 0.7])
    n = len(data)
    t_total = (data / (1 - data)).sum()

    def likelihood(theta: float) -> float:
        return np.prod(
            theta**2
            / (1 + theta)
            * (1 - data) ** (-3)
            * np.exp(-theta * data / (1 - data))
        )

    def kernel(theta: float) -> float:
        return theta ** (2 * n) * (1 + theta) ** (-n) * np.exp(-theta * t_total)

    theta_values = [0.5, 2.0, 5.0]
    ratios = [likelihood(theta) / kernel(theta) for theta in theta_values]

    np.testing.assert_allclose(ratios, ratios[0])


def test_unit_lindley_weighted_gamma_rejects_non_weighted_gamma_prior() -> None:
    with pytest.raises(ValueError):
        unit_lindley_weighted_gamma(t_total=1, n=1, prior=Gamma(1, 1))
