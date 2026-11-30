import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import betaln

from conjugate.distributions import (
    Beta,
    BetaBinomial,
    BetaGeometric,
    BetaNegativeBinomial,
    BetaPrime,
    Binomial,
    CompoundGamma,
    Dirichlet,
    Exponential,
    Gamma,
    Geometric,
    Hypergeometric,
    InverseGamma,
    InverseWishart,
    Lindley,
    LogNormal,
    Lomax,
    MultivariateNormal,
    MultivariateStudentT,
    NegativeBinomial,
    Normal,
    NormalGamma,
    NormalInverseGamma,
    NormalInverseWishart,
    NormalWishart,
    Pareto,
    Poisson,
    ScaledInverseChiSquared,
    StudentT,
    Uniform,
    UnitLindley,
    VectorizedDist,
    VonMises,
    Weibull,
    WeightedGamma,
    Wishart,
    get_beta_param_from_mean_and_alpha,
)


@pytest.mark.parametrize(
    "alpha, beta",
    [
        (1, 1),
        (np.array([1, 10, 100]), 1),
        (1, np.array([1, 10, 100])),
        (np.array([1, 10, 100]), np.array([1, 10, 100])),
    ],
)
def test_beta(alpha, beta) -> None:
    beta = Beta(alpha=alpha, beta=beta)

    assert beta.max_value == 1.0

    ax = beta.plot_pdf()
    assert isinstance(ax, plt.Axes)


def test_beta_uninformative() -> None:
    beta = Beta.uninformative()
    assert beta.alpha == 1.0
    assert beta.beta == 1.0


def test_beta_from_success_and_failures() -> None:
    beta = Beta.from_successes_and_failures(successes=0, failures=0)
    assert beta.alpha == 1.0
    assert beta.beta == 1.0


@pytest.mark.parametrize("mean", [0.025, 0.5, 0.75])
@pytest.mark.parametrize("alpha", [1, 10, 100])
def test_beta_mean_constructor(mean: float, alpha: float) -> None:
    beta = get_beta_param_from_mean_and_alpha(mean, alpha)
    dist = Beta.from_mean(mean=mean, alpha=alpha)

    assert beta > 0
    assert dist.beta == beta
    assert round(dist.dist.mean(), 3) == mean


@pytest.mark.parametrize(
    "alpha, beta, result_alpha, result_beta",
    [
        (1, 1, 1, 1),
        (1.0, 2.0, 1, 2),
        # Array slicing
        (np.array([1, 10, 100]), 1, 1, 1),
        (1, np.array([1, 10, 100]), 1, 1),
        (np.array([1, 10, 100]), np.array([1, 10, 100]), 1, 1),
    ],
)
def test_slicing_single(alpha, beta, result_alpha, result_beta):
    beta = Beta(alpha=alpha, beta=beta)
    beta_slice = beta[0]
    assert isinstance(beta_slice, Beta)
    assert beta_slice.alpha == result_alpha
    assert beta_slice.beta == result_beta


@pytest.mark.parametrize(
    "alpha, beta, result_alpha, result_beta",
    [
        (1, 1, 1, 1),
        (1.0, 2.0, 1, 2),
        # Array slicing
        (np.array([1, 10, 100]), 1, np.array([1, 10]), 1),
        (1, np.array([1, 10, 100]), 1, np.array([1, 10])),
        (
            np.array([1, 10, 100]),
            np.array([1, 10, 100]),
            np.array([1, 10]),
            np.array([1, 10]),
        ),
    ],
)
def test_slicing_array(alpha, beta, result_alpha, result_beta):
    beta = Beta(alpha=alpha, beta=beta)
    beta_slice = beta[:2]
    assert isinstance(beta_slice, Beta)

    np.testing.assert_almost_equal(beta_slice.alpha, result_alpha)
    np.testing.assert_almost_equal(beta_slice.beta, result_beta)


@pytest.mark.parametrize(
    "dist, result_dist",
    [
        (Poisson(1), Poisson(2)),
        (Gamma(1, 1), Gamma(2, 1)),
        (NegativeBinomial(1, 1), NegativeBinomial(2, 1)),
        (Exponential(1), Gamma(2, 1)),
    ],
)
def test_distribution(dist, result_dist) -> None:
    if hasattr(dist, "plot_pdf"):
        with pytest.raises(ValueError):
            dist.plot_pdf()
    else:
        with pytest.raises(ValueError):
            dist.plot_pmf()

    dist.max_value = 10.0
    assert dist.max_value == 10.0

    if hasattr(dist, "plot_pdf"):
        ax = dist.plot_pdf()
    else:
        ax = dist.plot_pmf()
    assert isinstance(ax, plt.Axes)

    if result_dist is not None:
        other = 2 * dist
        assert other == result_dist

    lower, upper = -20, 20

    assert dist.min_value != lower
    assert dist.max_value != upper

    dist.set_bounds(lower, upper)

    assert dist.min_value == lower
    assert dist.max_value == upper


@pytest.mark.parametrize(
    "label",
    [
        "test",
        ["test 1", "test 2"],
        np.array(["test 1", "test 2"]),
        lambda i: f"test {i}",
    ],
)
def test_label(label):
    beta = Beta(alpha=1, beta=np.array([1, 2]))

    ax = beta.plot_pdf(label=label)
    assert isinstance(ax, plt.Axes)


@pytest.mark.parametrize(
    "alpha",
    [
        np.array([1, 2, 3]),
        np.array([[1, 2, 3], [1, 1, 1]]),
        np.array([[1, 1, 1, 1], [2, 3, 1, 2], [1, 1, 1, 1]]),
    ],
)
def test_vectorized(alpha: np.ndarray) -> None:
    d = Dirichlet(alpha=alpha)
    assert d.dist.mean().shape == alpha.shape


def test_slice_multivariate_normal() -> None:
    mu = np.array([0, 1])
    cov = np.array([[1, 0], [0, 3]])

    mvn = MultivariateNormal(mu, cov)

    mvn_slice = mvn[0]
    assert isinstance(mvn_slice, Normal)
    assert mvn_slice.dist.mean() == mu[0]
    assert mvn_slice.dist.var() == cov[0, 0]

    mvn_slice = mvn[[1, 0]]
    assert isinstance(mvn_slice, MultivariateNormal)
    np.testing.assert_allclose(mvn_slice.dist.mean, mu[[1, 0]])
    np.testing.assert_allclose(mvn_slice.dist.cov, cov[[1, 0], :][:, [1, 0]])


def test_slice_multivariate_t() -> None:
    mu = np.array([0, 1])
    cov = np.array([[1, 0], [0, 3]])
    df = 2

    mvn = MultivariateStudentT(mu, cov, df)

    mvn_slice = mvn[0]
    assert isinstance(mvn_slice, StudentT)
    assert mvn_slice.dist.mean() == mu[0]
    assert mvn_slice.sigma == cov[0, 0]

    mvn_slice = mvn[[1, 0]]
    assert isinstance(mvn_slice, MultivariateStudentT)
    np.testing.assert_allclose(mvn_slice.dist.loc, mu[[1, 0]])
    np.testing.assert_allclose(mvn_slice.dist.shape, cov[[1, 0], :][:, [1, 0]])
    assert mvn_slice.dist.df == df


def test_normal_inverse_wishart() -> None:
    distribution = NormalInverseWishart(
        mu=np.array([0, 1]),
        kappa=1,
        nu=2,
        psi=np.array([[1, 0], [0, 1]]),
    )

    assert isinstance(distribution.inverse_wishart, InverseWishart)

    variance = distribution.sample_variance(size=1)
    assert variance.shape == (1, 2, 2)

    mean = distribution.sample_mean(size=1)
    assert mean.shape == (1, 2)

    _, variance = distribution.sample_mean(size=1, return_variance=True)
    assert variance.shape == (1, 2, 2)


def test_normal_wishart() -> None:
    distribution = NormalWishart(
        mu=np.array([0, 1]),
        lam=1,
        nu=2,
        W=np.array([[1, 0], [0, 1]]),
    )

    assert isinstance(distribution.wishart, Wishart)

    variance = distribution.sample_variance(size=1)
    assert variance.shape == (1, 2, 2)

    mean = distribution.sample_mean(size=1)
    assert mean.shape == (1, 2)

    _, variance = distribution.sample_mean(size=1, return_variance=True)
    assert variance.shape == (1, 2, 2)


@pytest.mark.parametrize("n_features", [1, 2, 3])
@pytest.mark.parametrize("n_samples", [1, 2, 10])
def test_normal_inverse_gamma(n_features, n_samples) -> None:
    mu = np.zeros(n_features)
    delta_inverse = np.eye(n_features)
    distribution = NormalInverseGamma(
        mu=mu,
        alpha=1,
        beta=1,
        delta_inverse=delta_inverse,
    )

    assert isinstance(distribution.inverse_gamma, InverseGamma)

    variance = distribution.sample_variance(size=n_samples)
    assert variance.shape == (n_samples,)

    mean = distribution.sample_mean(size=n_samples)

    if n_features == 1:
        assert mean.shape == (n_samples,)
    else:
        assert mean.shape == (n_samples, n_features)


@pytest.mark.parametrize(
    "a, b, q, size",
    [
        (1, 1, 1, (10,)),
        (np.array([1, 2, 3]), 1, 1, (10, 3)),
        (1, np.array([1, 2, 3]), 1, (10, 3)),
        (np.array([1, 2, 3]), np.array([1, 2, 3]), 1, (10, 3)),
        # Check for broadcasting
        (
            np.array([1, 2, 3]),
            np.array([1, 2])[:, None],
            np.array([1, 2, 3]),
            (10, 2, 3),
        ),
    ],
)
def test_compound_gamma(a, b, q, size) -> None:
    dist = CompoundGamma(alpha=1, beta=1, lam=1)
    assert dist.dist.rvs(size=size).shape == size


@pytest.mark.parametrize(
    "alpha, beta, lam, size",
    [
        (1, 1, 1, (10,)),
        (np.array([1, 2, 3]), 1, 1, (10, 3)),
        (1, np.array([1, 2, 3]), 1, (10, 3)),
        # Check for broadcasting
        (
            np.array([1, 2, 3]),
            np.array([1, 2])[:, None],
            np.array([1, 2, 3]),
            (10, 2, 3),
        ),
    ],
)
def test_beta_prime_rvs(alpha, beta, lam, size) -> None:
    dist = BetaPrime(alpha=alpha, beta=beta, lam=lam)
    assert dist.dist.rvs(size=size).shape == size


def test_beta_prime_log_pdf_matches_closed_form() -> None:
    alpha, beta, lam = 2.5, 3.7, 4.2
    beta_prime = BetaPrime(alpha=alpha, beta=beta, lam=lam)

    x = np.linspace(0.01, 50, 100)
    expected = (
        (alpha - 1) * np.log(x / lam)
        - (alpha + beta) * np.log(1 + x / lam)
        - betaln(alpha, beta)
        - np.log(lam)
    )

    np.testing.assert_allclose(beta_prime.dist.logpdf(x), expected)


def test_beta_prime_matches_compound_gamma() -> None:
    beta_prime = BetaPrime(alpha=2.5, beta=3.5, lam=1.5)
    compound_gamma = CompoundGamma(alpha=2.5, beta=3.5, lam=1.5)

    x = np.linspace(0.01, 20, 100)
    np.testing.assert_allclose(beta_prime.dist.logpdf(x), compound_gamma.dist.logpdf(x))


def test_beta_prime_with_alpha_one_is_lomax() -> None:
    beta_prime = BetaPrime(alpha=1, beta=3.5, lam=1.5)
    lomax = Lomax(alpha=3.5, lam=1.5)

    x = np.linspace(0.01, 20, 100)
    np.testing.assert_allclose(beta_prime.dist.logpdf(x), lomax.dist.logpdf(x))


def test_beta_prime_default_scale_is_standard() -> None:
    beta_prime = BetaPrime(alpha=2.5, beta=3.5)

    assert beta_prime.lam == 1.0

    x = np.linspace(0.01, 20, 100)
    expected = (2.5 - 1) * np.log(x) - (2.5 + 3.5) * np.log(1 + x) - betaln(2.5, 3.5)
    np.testing.assert_allclose(beta_prime.dist.logpdf(x), expected)


def test_binomial_max_value() -> None:
    n = np.array([10, 20, 15])
    p = 0.5
    binomial = Binomial(n=n, p=p)

    assert binomial.max_value == 20


def test_dirichlet_rvs() -> None:
    dirichlet = Dirichlet(alpha=np.array([[1, 2, 3], [1, 1, 1]]))

    dist = dirichlet.dist
    assert isinstance(dist, VectorizedDist)
    samples = dist.rvs(size=10)
    assert isinstance(samples, np.ndarray)


@pytest.mark.parametrize(
    "dist",
    [
        Binomial(n=10, p=0.5),
        Geometric(p=0.5),
        BetaBinomial(n=10, alpha=1, beta=1),
        Poisson(lam=1),
        BetaNegativeBinomial(n=10, alpha=1, beta=1),
        NegativeBinomial(n=10, p=0.5),
        Hypergeometric(N=100, k=5, n=10),
    ],
)
def test_plot_pmf(dist) -> None:
    dist.max_value = 10
    ax = dist.plot_pmf()
    assert isinstance(ax, plt.Axes)


@pytest.mark.parametrize(
    "dist",
    [
        Beta(alpha=1, beta=1),
        Gamma(alpha=1, beta=1),
        CompoundGamma(alpha=1, beta=1, lam=1),
        BetaPrime(alpha=1, beta=1, lam=1),
        LogNormal(mu=1, sigma=1),
        ScaledInverseChiSquared(nu=1, sigma2=1),
        VonMises(mu=0, kappa=1),
        Lomax(alpha=1, lam=1),
        StudentT(mu=0, sigma=1, nu=10),
        InverseGamma(alpha=1, beta=1),
        Pareto(x_m=10, alpha=1),
        Uniform(low=10, high=20),
        Normal(mu=0, sigma=1),
        Exponential(lam=1),
        Weibull(beta=1, theta=1),
    ],
)
def test_plot_pdf(dist) -> None:
    ax = dist.set_bounds(0, 10).plot_pdf()
    assert isinstance(ax, plt.Axes)


def test_normal_gamma() -> None:
    normal_gamma = NormalGamma(
        mu=0,
        lam=1,
        alpha=1,
        beta=1,
    )

    assert normal_gamma.gamma == Gamma(alpha=1, beta=1)

    mean = normal_gamma.sample_mean(size=10)
    assert mean.shape == (10,)

    _, variance = normal_gamma.sample_mean(size=1, return_variance=True)
    assert variance.shape == (1,)


def test_scaled_inverse_chi_squared_round_trip() -> None:
    inverse_gamma = InverseGamma(alpha=1, beta=1)
    scaled_inverse_gamma = ScaledInverseChiSquared.from_inverse_gamma(inverse_gamma)
    back_again = scaled_inverse_gamma.to_inverse_gamma()

    assert inverse_gamma == back_again


def test_combining_poisson() -> None:
    poisson_1 = Poisson(lam=1)
    poisson_2 = Poisson(lam=2)
    poisson_3 = poisson_1 + poisson_2
    assert poisson_3 == Poisson(lam=3)


def test_scaling_of_normal() -> None:
    normal = Normal(mu=0, sigma=1)

    scaled_normal = 4 * normal
    assert scaled_normal == Normal(mu=0, sigma=2)


def test_normal_alternative_constructors() -> None:
    assert Normal.uninformative() == Normal(mu=0, sigma=1)
    assert Normal.from_mean_and_variance(mean=0, variance=4) == Normal(mu=0, sigma=2)
    assert Normal.from_mean_and_precision(mean=0, precision=1 / 4) == Normal(
        mu=0, sigma=2
    )


@pytest.mark.parametrize(
    "one_start, zero_start",
    [
        (Geometric(p=0.3, one_start=True), Geometric(p=0.3, one_start=False)),
        (Geometric(p=0.5, one_start=True), Geometric(p=0.5, one_start=False)),
        (Geometric(p=0.8, one_start=True), Geometric(p=0.8, one_start=False)),
        (
            BetaGeometric(alpha=1, beta=1, one_start=True),
            BetaGeometric(alpha=1, beta=1, one_start=False),
        ),
        (
            BetaGeometric(alpha=10, beta=1, one_start=True),
            BetaGeometric(alpha=10, beta=1, one_start=False),
        ),
        (
            BetaGeometric(alpha=1, beta=10, one_start=True),
            BetaGeometric(alpha=1, beta=10, one_start=False),
        ),
    ],
)
def test_one_start_is_same_as_shifted(one_start, zero_start) -> None:
    x = np.arange(1, 35)
    np.testing.assert_allclose(
        one_start.dist.pmf(x),
        zero_start.dist.pmf(x - 1),
    )


@pytest.mark.parametrize("size", [None, 1, 3])
@pytest.mark.parametrize("one_start", [True, False])
def test_beta_geometric_random_samples(size: int | None, one_start: bool) -> None:
    dist = BetaGeometric(alpha=1, beta=1, one_start=one_start)

    samples = dist.dist.rvs(size=size)

    if size is None:
        assert isinstance(samples, int)
    else:
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (size,)


@pytest.mark.parametrize("one_start", [True, False])
def test_geometric_slice(one_start: bool) -> None:
    dist = Geometric(p=np.array([0.25, 0.5, 0.75]), one_start=one_start)

    assert dist[0] == Geometric(p=0.25, one_start=one_start)

    result = dist[:2]
    expected_distribution = Geometric(p=np.array([0.25, 0.5]), one_start=one_start)
    np.testing.assert_allclose(result.p, expected_distribution.p)
    assert result.one_start == expected_distribution.one_start


def test_weighted_gamma_pdf_and_cdf() -> None:
    from scipy.integrate import quad
    from scipy.special import gamma as gamma_fn
    from scipy.special import hyperu

    alpha, beta, p = 1.0, 0.5, 2.0
    wg = WeightedGamma(alpha=alpha, beta=beta, p=p)

    theta = np.array([0.1, 1.0, 5.0])
    expected = (
        theta ** (p - 1)
        * np.exp(-theta / alpha)
        * (1 + theta) ** (-beta)
        / (gamma_fn(p) * hyperu(p, p + 1 - beta, 1 / alpha))
    )
    np.testing.assert_allclose(wg.dist.pdf(theta), expected, rtol=1e-12)

    integral, _ = quad(wg.dist.pdf, 0, np.inf, limit=200)
    assert np.isclose(integral, 1.0)


def test_weighted_gamma_reduces_to_gamma_when_beta_is_zero() -> None:
    alpha, p = 2.0, 3.0
    wg = WeightedGamma(alpha=alpha, beta=0.0, p=p)
    gamma_dist = Gamma(alpha=p, beta=1 / alpha)

    theta = np.array([0.1, 1.0, 5.0])
    np.testing.assert_allclose(wg.dist.pdf(theta), gamma_dist.dist.pdf(theta))
    np.testing.assert_allclose(
        wg.dist.cdf(theta),
        gamma_dist.dist.cdf(theta),
        rtol=1e-8,
    )


def test_weighted_gamma_mean_matches_closed_form() -> None:
    from scipy.special import hyperu

    alpha, beta, p = 1.5, 1.0, 2.0
    wg = WeightedGamma(alpha=alpha, beta=beta, p=p)

    numerator = hyperu(p + 1, p + 2 - beta, 1 / alpha)
    denominator = hyperu(p, p + 1 - beta, 1 / alpha)
    expected = p * numerator / denominator
    assert np.isclose(wg.dist.mean(), expected, rtol=1e-6)


def test_weighted_gamma_plot_pdf() -> None:
    wg = WeightedGamma(alpha=1, beta=2, p=3)

    with pytest.raises(ValueError):
        wg.plot_pdf()

    ax = wg.set_bounds(0, 10).plot_pdf()
    assert isinstance(ax, plt.Axes)


def test_lindley_pdf_matches_definition() -> None:
    from scipy.integrate import quad

    theta = 1.5
    lindley = Lindley(theta=theta)

    x = np.array([0.1, 1.0, 5.0])
    expected = theta**2 / (1 + theta) * (1 + x) * np.exp(-theta * x)
    np.testing.assert_allclose(lindley.dist.pdf(x), expected)

    integral, _ = quad(lindley.dist.pdf, 0, np.inf, limit=200)
    assert np.isclose(integral, 1.0)

    cdf_value, _ = quad(lindley.dist.pdf, 0, 2.0)
    assert np.isclose(lindley.dist.cdf(2.0), cdf_value)

    expected_mean = (theta + 2) / (theta * (1 + theta))
    assert np.isclose(lindley.dist.mean(), expected_mean, rtol=1e-6)


def test_lindley_is_exponential_erlang_mixture() -> None:
    # The library's Exponential(lam) is scale parameterized, so the
    # rate theta exponential component is Gamma(alpha=1, beta=theta)
    theta = 1.5
    lindley = Lindley(theta=theta)

    exponential = Gamma(alpha=1, beta=theta)
    erlang = Gamma(alpha=2, beta=theta)

    x = np.array([0.1, 1.0, 5.0])
    mixture = theta / (1 + theta) * exponential.dist.pdf(x) + 1 / (
        1 + theta
    ) * erlang.dist.pdf(x)
    np.testing.assert_allclose(lindley.dist.pdf(x), mixture)


def test_unit_lindley_pdf_matches_lindley_transform() -> None:
    from scipy.integrate import quad

    from conjugate.distributions import Lindley

    theta = 2.0
    unit_lindley = UnitLindley(theta=theta)
    lindley = Lindley(theta=theta)

    x = np.array([0.1, 0.5, 0.9])
    transformed = lindley.dist.pdf(x / (1 - x)) / (1 - x) ** 2
    np.testing.assert_allclose(unit_lindley.dist.pdf(x), transformed)

    integral, _ = quad(unit_lindley.dist.pdf, 0, 1, limit=200)
    assert np.isclose(integral, 1.0)

    cdf_value, _ = quad(unit_lindley.dist.pdf, 0, 0.5)
    assert np.isclose(unit_lindley.dist.cdf(0.5), cdf_value, rtol=1e-7)


def test_unit_lindley_plot_pdf() -> None:
    unit_lindley = UnitLindley(theta=2)

    with pytest.raises(ValueError):
        unit_lindley.plot_pdf()

    ax = unit_lindley.set_bounds(0, 1).plot_pdf()
    assert isinstance(ax, plt.Axes)
