import numpy as np
import pytest
from scipy.special import gammaln

from conjugate.approximations import negbin_gamma_ratio_approximation


def exact_ratio(z: float, k: int) -> float:
    """Exact gamma(z) / gamma(z + k) via log gamma functions."""
    return float(np.exp(gammaln(z) - gammaln(z + k)))


class TestNegbinGammaRatioApproximation:
    def test_matches_exact_within_stated_tolerance_on_representative_cases(
        self,
    ):
        # representative negative binomial settings: counts x_i with
        # beta prime prior parameters alpha_1 and alpha_2 on the rate give
        # z = n * r + alpha_1 and k = x_total + alpha_2
        #
        # case 1: n = 6, x_total = 12, alpha_1 = alpha_2 = 2, r = 2
        # case 2: n = 6, x_total = 12, alpha_1 = alpha_2 = 2, r = 5
        # case 3: n = 100, x_total = 100, alpha_1 = 2, alpha_2 = 2, r = 5
        # case 4: small z relative to k, needs a larger expansion order
        cases = [
            # (z, k, m, relative tolerance)
            (14.0, 14, 50, 1e-10),
            (32.0, 14, 50, 1e-12),
            (502.0, 102, 50, 1e-10),
            (8.0, 32, 100, 1e-4),
        ]

        for z, k, m, tolerance in cases:
            approximate = negbin_gamma_ratio_approximation(z=z, k=k, m=m)
            exact = exact_ratio(z, k)

            relative_error = abs(approximate - exact) / exact
            assert relative_error < tolerance

    def test_single_denominator_factor_case(self):
        # k = 1: gamma(z) / gamma(z + 1) = 1 / z exactly, and the
        # truncated geometric series converges to it
        z, m = 10.0, 50
        approximate = negbin_gamma_ratio_approximation(z=z, k=1, m=m)
        exact = exact_ratio(z, 1)

        assert abs(approximate - exact) / exact < 1e-12

    def test_error_decreases_with_expansion_order(self):
        z, k = 14.0, 14

        def relative_error(m: int) -> float:
            approximate = negbin_gamma_ratio_approximation(z=z, k=k, m=m)
            exact = exact_ratio(z, k)
            return abs(approximate - exact) / exact

        errors = [relative_error(m) for m in (10, 50, 100)]

        assert errors[0] > errors[1] > errors[2]

    def test_scalar_input_returns_float_and_array_input_returns_array(self):
        scalar = negbin_gamma_ratio_approximation(z=14.0, k=14, m=50)
        assert isinstance(scalar, float)

        array = negbin_gamma_ratio_approximation(
            z=np.array([14.0, 32.0]),
            k=14,
            m=50,
        )
        assert isinstance(array, np.ndarray)
        assert array.shape == (2,)

    def test_vectorized_input_matches_scalar_loop(self):
        z_values = np.array([14.0, 32.0])
        vectorized = negbin_gamma_ratio_approximation(z=z_values, k=14, m=50)
        scalars = [
            negbin_gamma_ratio_approximation(z=z_value, k=14, m=50)
            for z_value in z_values
        ]

        np.testing.assert_allclose(vectorized, scalars)

    @pytest.mark.parametrize(
        "kwargs",
        [
            ({"z": 0.0, "k": 14, "m": 50}, ValueError),
            ({"z": -1.0, "k": 14, "m": 50}, ValueError),
            ({"z": np.inf, "k": 14, "m": 50}, ValueError),
            ({"z": 14.0, "k": 0, "m": 50}, ValueError),
            ({"z": 14.0, "k": 1.5, "m": 50}, ValueError),
            ({"z": 14.0, "k": 14, "m": 0}, ValueError),
            ({"z": 14.0, "k": 14, "m": 2.5}, ValueError),
            ({"z": 14.0, "k": True, "m": 50}, TypeError),
            ({"z": 14.0, "k": "14", "m": 50}, TypeError),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs):
        arguments, exception = kwargs
        with pytest.raises(exception):
            negbin_gamma_ratio_approximation(**arguments)

    def test_integer_valued_floats_are_accepted(self):
        approximate = negbin_gamma_ratio_approximation(
            z=14.0,
            k=14.0,
            m=50.0,
        )
        exact = exact_ratio(14.0, 14)

        assert abs(approximate - exact) / exact < 1e-10
