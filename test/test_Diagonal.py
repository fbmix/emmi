import pytest
import math

import torch as to

from emmi import Gaussian


class Setup:
    def __init__(self, covariance_type="diagonal", device=to.device("cpu")):
        N, D, C = 100, 6, 10
        self.device = device
        self.N, self.D, self.C = N, D, C
        self.precision = precision = to.float64
        self.seed = 42
        to.manual_seed(self.seed)
        reg_covar = 1e-6

        init_prior = to.full((C,), 1 / C, dtype=precision)
        init_means = to.normal(mean=0.0, std=1.0, size=(C, D), dtype=precision)
        if covariance_type == "isotropic":
            init_variance = to.normal(mean=0.0, std=1.0, size=(1,), dtype=precision)
        if covariance_type == "diagonaltied":
            init_variance = to.normal(mean=0.0, std=1.0, size=(D,), dtype=precision)
        if covariance_type == "diagonal":
            init_variance = to.normal(mean=0.0, std=1.0, size=(C, D), dtype=precision)
        to.maximum(
            init_variance, to.tensor(reg_covar, dtype=precision), out=init_variance
        )
        self.m = Gaussian(
            C=C,
            D=D,
            covariance_type=covariance_type,
            flat_prior=False,
            init_prior=init_prior,
            init_means=init_means,
            init_variance=init_variance,
            reg_covar=reg_covar,
            dtype=to.float64,
            device=device,
        )
        self.X = self.m.generate_data(N)
        init_prior, init_means, init_variance = (
            init_prior.to(device=device),
            init_means.to(device=device),
            init_variance.to(device=device),
        )

        if covariance_type == "isotropic":
            sigma = to.full(
                (C, D), init_variance.item(), dtype=precision, device=device
            )
        if covariance_type == "diagonaltied":
            sigma = to.tile(init_variance, (C, 1))
        if covariance_type == "diagonal":
            sigma = init_variance

        logdet = to.log(sigma).sum(dim=1)
        X_minus_means = self.X[:, None, :] - init_means[None, :, :]

        true_ljs = to.zeros((N, C), dtype=precision, device=device)
        true_ljs += to.log(init_prior)[None, :]
        true_ljs -= (
            0.5 * D * to.log(to.tensor(2 * math.pi, dtype=precision, device=device))
        )
        true_ljs -= 0.5 * logdet[None, :]
        true_ljs -= 0.5 * (X_minus_means * X_minus_means / sigma[None]).sum(dim=2)

        self.true_ljs = true_ljs


@pytest.fixture(
    params=[
        ("isotropic", False),
        ("isotropic", True),
        ("diagonal", False),
        ("diagonal", True),
    ],
    ids=[
        "isotropic_component",
        "isotropic_shared",
        "diagonal_component",
        "diagonal_shared",
    ],
)
def setup(request):
    covariance_type, shared = request.param
    device = to.device("cpu")
    N, D, C = 100, 6, 10
    precision = to.float64

    init_prior = to.full((C,), 1 / C, dtype=precision)
    init_means = to.normal(mean=0.0, std=1.0, size=(C, D), dtype=precision)
    if covariance_type == "isotropic":
        init_variance = to.ones((1,) if shared else (C,), dtype=precision)
    else:
        init_variance = to.ones((D,) if shared else (C, D), dtype=precision)

    model = Gaussian(
        C=C,
        D=D,
        covariance_type=covariance_type,
        shared=shared,
        init_prior=init_prior,
        init_means=init_means,
        init_variance=init_variance,
        reg_covar=1e-6,
        dtype=precision,
        device=device,
    )
    X = model.generate_data(N, seed=42)

    if covariance_type == "isotropic":
        variance = (
            to.full((C, D), init_variance[0].item(), dtype=precision)
            if shared
            else init_variance[:, None].repeat(1, D)
        )
    else:
        variance = init_variance.repeat(C, 1) if shared else init_variance

    logdet = to.log(variance).sum(dim=1)
    difference = X[:, None, :] - init_means[None, :, :]
    true_ljs = to.zeros((N, C), dtype=precision)
    true_ljs += to.log(init_prior)[None, :]
    true_ljs -= 0.5 * D * to.log(to.tensor(2 * math.pi, dtype=precision))
    true_ljs -= 0.5 * logdet[None, :]
    true_ljs -= 0.5 * (difference * difference / variance[None]).sum(dim=2)

    setup = type("Setup", (), {})()
    setup.m = model
    setup.X = X
    setup.N = N
    setup.C = C
    setup.precision = precision
    setup.device = device
    setup.true_ljs = true_ljs
    return setup


def test_E_step_ljs(setup):
    X = setup.X
    pjc = to.zeros((setup.N, setup.C), dtype=setup.precision, device=setup.device)

    setup.m._allocate(X)
    setup.m._auxiliary()
    setup.m._E_step_ljs(X, pjc)

    assert to.allclose(pjc, setup.true_ljs)


@pytest.mark.parametrize(
    ("covariance_type", "shared", "shape"),
    [
        ("isotropic", False, (3,)),
        ("isotropic", True, (1,)),
        ("diagonal", False, (3, 2)),
        ("diagonal", True, (2,)),
        ("full", False, (3, 2, 2)),
        ("full", True, (2, 2)),
    ],
)
def test_covariance_initialization_shapes(covariance_type, shared, shape):
    model = Gaussian(
        C=3,
        D=2,
        covariance_type=covariance_type,
        shared=shared,
        init_means=to.zeros((3, 2), dtype=to.float64),
        init_variance=to.ones(shape, dtype=to.float64),
    )
    if covariance_type in ("isotropic", "diagonal"):
        expected_shape = (3, 2)
    elif shared:
        expected_shape = (2, 2)
    else:
        expected_shape = (3, 2, 2)
    assert model.variance.shape == expected_shape


@pytest.mark.parametrize("bad_type", ["unknown", "diagonaltied", "", None])
def test_rejects_unknown_covariance_type(bad_type):
    with pytest.raises(AssertionError):
        Gaussian(C=2, D=2, covariance_type=bad_type)
