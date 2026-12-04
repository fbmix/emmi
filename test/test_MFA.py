import pytest
import math

import torch as to

from emmi import Gaussian


class Setup:
    def __init__(self, device=to.device("cpu")):
        N, D, C, H = 100, 6, 10, 3
        self.device = device
        self.N, self.D, self.C, self.H = N, D, C, H
        self.precision = precision = to.float64
        self.seed = 42
        to.manual_seed(self.seed)
        reg_covar = 1e-6

        init_prior = to.full((C,), 1 / C, dtype=precision)
        init_means = to.normal(mean=0.0, std=1.0, size=(C, D), dtype=precision)
        init_A = to.normal(mean=0.0, std=1.0, size=(C, D, H), dtype=precision)
        init_variance = to.normal(mean=0.0, std=1.0, size=(C, D), dtype=precision)
        to.maximum(
            init_variance, to.tensor(reg_covar, dtype=precision), out=init_variance
        )
        self.m = Gaussian(
            C=C,
            D=D,
            covariance_type="mfa",
            H=H,
            flat_prior=False,
            init_prior=init_prior,
            init_means=init_means,
            init_A=init_A,
            init_variance=init_variance,
            reg_covar=reg_covar,
            dtype=to.float64,
            device=device,
        )
        self.X = self.m.generate_data(N)
        init_prior, init_means, init_A, init_variance = (
            init_prior.to(device=device),
            init_means.to(device=device),
            init_A.to(device=device),
            init_variance.to(device=device),
        )

        sigma = init_A @ init_A.transpose(1, 2)
        diag_view = to.diagonal(sigma, dim1=1, dim2=2)
        diag_view += init_variance

        logdet = to.logdet(sigma)

        inv_sigma = to.linalg.inv(sigma)
        X_minus_means = self.X[:, None, :] - init_means[None, :, :]

        true_ljs = to.zeros((N, C), dtype=precision, device=device)
        true_ljs += to.log(init_prior)[None, :]
        true_ljs -= (
            0.5 * D * to.log(to.tensor(2 * math.pi, dtype=precision, device=device))
        )
        true_ljs -= 0.5 * logdet[None, :]

        for c in range(C):
            true_ljs[:, c] -= (
                0.5
                * (
                    X_minus_means[:, c].view(N, 1, D)
                    @ inv_sigma[c].view(1, D, D)
                    @ X_minus_means[:, c].view(N, D, 1)
                ).flatten()
            )

        self.true_ljs = true_ljs


device_params = [to.device("cpu")]
device_ids = ["cpu"]


@pytest.fixture(params=device_params, ids=device_ids)
def setup(request):
    return Setup(request.param)


def test_E_step_ljs(setup):
    X = setup.X
    pjc = to.zeros((setup.N, setup.C), dtype=setup.precision, device=setup.device)

    setup.m._allocate(X)
    setup.m._auxiliary()
    setup.m._E_step_ljs(X, pjc)

    assert to.allclose(pjc, setup.true_ljs)


@pytest.mark.parametrize("H", [None, 0, -1, 1.5])
def test_mfa_requires_valid_factor_dimension(H):
    if H is None:
        with pytest.raises(AssertionError):
            Gaussian(C=2, D=2, covariance_type="mfa", H=H)
    else:
        with pytest.raises((AssertionError, RuntimeError)):
            Gaussian(C=2, D=2, covariance_type="mfa", H=H)
