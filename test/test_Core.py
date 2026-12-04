import numpy as np
import pandas as pd
import pytest
import torch as to

from emmi import Gaussian
from emmi.utils.sanity import check_array


def small_model(
    covariance_type="diagonal",
    shared=False,
    C=3,
    D=2,
    H=1,
    device=to.device("cpu"),
):
    kwargs = dict(
        C=C,
        D=D,
        covariance_type=covariance_type,
        shared=shared,
        device=device,
        init_means=to.zeros((C, D), dtype=to.float64),
        init_prior=to.full((C,), 1.0 / C, dtype=to.float64),
        dtype=to.float64,
    )
    if covariance_type == "diagonal":
        kwargs["init_variance"] = (
            to.ones(D, dtype=to.float64)
            if shared
            else to.ones((C, D), dtype=to.float64)
        )
    elif covariance_type == "isotropic":
        kwargs["init_variance"] = (
            to.ones(1, dtype=to.float64) if shared else to.ones(C, dtype=to.float64)
        )
    elif covariance_type == "full":
        kwargs["init_variance"] = (
            to.eye(D, dtype=to.float64)
            if shared
            else to.eye(D, dtype=to.float64).repeat(C, 1, 1)
        )
    else:
        kwargs["H"] = H
        kwargs["init_A"] = to.ones((C, D, H), dtype=to.float64)
        kwargs["init_variance"] = (
            to.ones(D, dtype=to.float64)
            if shared
            else to.ones((C, D), dtype=to.float64)
        )
    return Gaussian(**kwargs)


model_devices = [None, to.device("cpu")]
if to.cuda.is_available():
    model_devices.append(to.device("cuda"))


@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
@pytest.mark.parametrize("device", model_devices, ids=lambda device: str(device))
def test_model_parameters_and_generated_data_use_configured_device(
    covariance_type, device
):
    model = small_model(covariance_type, device=device)
    expected_device = (
        device.type
        if device is not None
        else ("cuda" if to.cuda.is_available() else "cpu")
    )

    assert model.device.type == expected_device
    for value in model.__dict__.values():
        if isinstance(value, to.Tensor):
            assert value.device.type == expected_device
    assert model.generate_data(4, seed=7).device.type == expected_device


@pytest.mark.skipif(not to.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
def test_cuda_fit_initializes_all_parameters_on_cuda(covariance_type):
    kwargs = dict(
        C=2,
        D=2,
        covariance_type=covariance_type,
        device=to.device("cuda"),
    )
    if covariance_type == "mfa":
        kwargs["H"] = 1
    model = Gaussian(**kwargs)
    X = to.tensor(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]],
        dtype=to.float64,
    )

    objective, _ = model.fit(X, limit=1, batch_size=2, rng=17)

    assert np.isfinite(objective)
    assert model.means.device.type == "cuda"
    assert model.variance.device.type == "cuda"
    if covariance_type == "mfa":
        assert model.A.device.type == "cuda"


@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
def test_generate_data_shape_and_determinism(covariance_type):
    model = small_model(covariance_type)
    first = model.generate_data(20, seed=123)
    second = model.generate_data(20, seed=123)
    assert first.shape == (20, 2)
    assert to.isfinite(first).all()
    assert to.allclose(first, second)


def test_generate_only_one_component():
    model = small_model()
    X = model.generate_data(20, C=1, add_noise=False, seed=7)
    assert to.allclose(X, model.means[1].expand(20, -1))


@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
def test_nll_ll_and_marginal_probabilities(covariance_type):
    model = small_model(covariance_type)
    X = to.tensor([[0.0, 0.0], [1.0, -1.0], [-1.0, 1.0]], dtype=to.float64)

    nll = model.nll(X)
    ll = model.ll(X)
    probabilities = model.marginal_probabilities(X)

    assert np.isfinite(nll)
    assert np.isfinite(ll)
    assert to.isfinite(probabilities).all()
    assert probabilities.shape == (3,)


@pytest.mark.parametrize("batch_size", [None, 1, 2, 100])
def test_fit_batch_sizes_and_log(batch_size):
    model = small_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=to.float64)
    objective, log = model.fit(X, limit=3, batch_size=batch_size, rng=42)

    assert np.isfinite(objective)
    assert isinstance(log, pd.DataFrame)
    assert set(("i", "active", "objective", "eval", "time")).issubset(log.columns)


@pytest.mark.parametrize("covariance_type", ["diagonal", "mfa", "full"])
def test_default_initializers_are_resolved_during_fit(covariance_type):
    kwargs = {"H": 1} if covariance_type == "mfa" else {}
    model = Gaussian(
        C=2,
        D=2,
        covariance_type=covariance_type,
        device=to.device("cpu"),
        **kwargs,
    )
    X = to.tensor(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]],
        dtype=to.float64,
    )

    objective, _ = model.fit(X, limit=1, eps=0.0, rng=17)

    assert np.isfinite(objective)
    assert to.isfinite(model.means).all()
    assert to.isfinite(model.variance).all()
    assert to.allclose(model.prior.sum(), to.tensor(1.0, dtype=to.float64))


@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
def test_covariances_match_parameterization(covariance_type):
    model = small_model(covariance_type)

    if covariance_type == "full":
        expected = model.variance
    elif covariance_type == "mfa":
        expected = to.diag_embed(model.variance) + (model.A @ model.A.transpose(1, 2))
    else:
        expected = to.diag_embed(model.variance)

    assert to.allclose(model.covariances, expected)


@pytest.mark.parametrize("covariance_type", ["diagonal", "mfa", "full"])
def test_pretrainer_initializes_covariance_model(covariance_type):
    model = small_model(covariance_type, C=2, D=2)
    X = to.tensor(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]],
        dtype=to.float64,
    )

    model._pretrainer(X, limit=1, rng=17)

    assert model.em is not None
    assert to.isfinite(model.means).all()
    assert to.isfinite(model.variance).all()


def test_topk_posterior_shapes_and_indices():
    model = small_model(C=3)
    X = to.tensor([[0.0, 0.0], [1.0, 1.0], [-1.0, 0.0]], dtype=to.float64)
    values, indices = model.topk_posterior(X, k=2)

    assert values.shape == (3, 2)
    assert indices.shape == (3, 2)
    assert to.isfinite(values).all()
    assert ((indices >= 0) & (indices < 3)).all()


@pytest.mark.parametrize("bad_k", [0, -1, 4])
def test_topk_rejects_invalid_k(bad_k):
    model = small_model(C=3)
    X = to.zeros((4, 2), dtype=to.float64)
    with pytest.raises((AssertionError, RuntimeError)):
        model.topk_posterior(X, k=bad_k)


@pytest.mark.parametrize(
    ("covariance_type", "shared"),
    [
        ("diagonal", False),
        ("diagonal", True),
        ("mfa", False),
        ("mfa", True),
        ("full", False),
        ("full", True),
    ],
)
def test_discard_component_updates_active_count_and_covariance(covariance_type, shared):
    model = small_model(covariance_type, shared=shared, C=3)
    X = to.zeros((4, 2), dtype=to.float64)
    model._allocate(X)
    original_active = model.active
    model.discard([0])

    assert model.active == original_active - 1
    assert model.means.shape[0] == original_active - 1
    if not shared or covariance_type == "diagonal":
        assert model.variance.shape[0] == original_active - 1
    if covariance_type == "mfa":
        assert model.A.shape[0] == original_active - 1


@pytest.mark.parametrize(
    "X",
    [
        [1.0, 2.0],
        np.zeros((2, 2, 2)),
        np.array([[1.0, np.nan], [2.0, 3.0]]),
        np.array([[1.0, np.inf], [2.0, 3.0]]),
        "invalid",
    ],
)
def test_check_array_rejects_invalid_input(X):
    with pytest.raises((TypeError, ValueError)):
        check_array(X, shape=(None, None), check_C=1)


def test_check_array_accepts_numpy_and_tensor():
    numpy_X = np.ascontiguousarray([[1, 2], [3, 4]], dtype=np.float64)
    tensor_X = check_array(numpy_X, shape=(None, None), check_C=1)
    tensor_roundtrip = check_array(
        to.tensor([[1.0, 2.0]], dtype=to.float32),
        shape=(None, None),
        check_C=1,
    )

    assert isinstance(tensor_X, to.Tensor)
    assert tensor_X.shape == (2, 2)
    assert tensor_roundtrip.dtype == to.float32
