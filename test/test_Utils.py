import numpy as np
import h5py
import pytest
import torch as to

from emmi import Gaussian
from emmi.utils import init_params
from emmi.utils.commons import format_time, format_with_prefix, timer
from emmi.utils.init_params import (
    afkmc2,
    data_variance,
    flat,
    kmeanspp,
    random_data,
    random_variance,
    uniform,
)
from emmi.utils.save_and_load import load_params, save_params


def test_prior_and_mean_initializers():
    X = to.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]],
        dtype=to.float64,
    )

    prior = flat(C=4, dtype=to.float64)
    random_means = random_data(X, C=3, rng=12)
    kmeans_means = kmeanspp(X, C=3, rng=12)

    assert to.equal(prior, to.full((4,), 0.25, dtype=to.float64))
    assert random_means.shape == (3, 2)
    assert to.unique(random_means, dim=0).shape[0] == 3
    assert to.equal(kmeans_means, kmeanspp(X, C=3, rng=12))


def test_afkmc2_falls_back_to_random_points_when_optional_dependency_missing(
    monkeypatch,
):
    X = to.arange(12, dtype=to.float64).reshape(6, 2)
    monkeypatch.setattr(init_params, "IMPORT_AFKMC2", False)

    with pytest.warns(UserWarning, match="Falling back"):
        means = afkmc2(X, C=3, rng=123)

    assert means.shape == (3, 2)
    assert to.unique(means, dim=0).shape[0] == 3


def test_afkmc2_uses_optional_implementation_when_available(monkeypatch):
    X = to.arange(12, dtype=to.float64).reshape(6, 2)
    expected = X[:2].numpy()
    calls = {}

    def fake_afkmc2(data, C, rng, verbose):
        calls.update(data=data, C=C, rng=rng, verbose=verbose)
        return expected, None

    monkeypatch.setattr(init_params, "IMPORT_AFKMC2", True)
    monkeypatch.setattr(init_params, "_afkmc2", fake_afkmc2, raising=False)

    means = afkmc2(X, C=2, rng=5)

    assert to.equal(means, X[:2])
    assert calls["C"] == 2
    assert isinstance(calls["rng"], np.integer)
    assert calls["verbose"] is False


def test_uniform_initializer_is_seeded_and_respects_bounds():
    first = uniform(C=3, D=2, H=1, low=-2.0, high=4.0, rng=9)
    second = uniform(C=3, D=2, H=1, low=-2.0, high=4.0, rng=9)

    assert first.shape == (3, 2, 1)
    assert to.equal(first, second)
    assert (first >= -2.0).all() and (first <= 4.0).all()


@pytest.mark.parametrize(
    ("covariance_type", "shared", "shape"),
    [
        ("isotropic", True, (1,)),
        ("isotropic", False, (3,)),
        ("diagonal", True, (2,)),
        ("diagonal", False, (3, 2)),
        ("mfa", True, (2,)),
        ("mfa", False, (3, 2)),
        ("full", True, (2, 2)),
        ("full", False, (3, 2, 2)),
    ],
)
def test_variance_initializers_return_expected_shapes(covariance_type, shared, shape):
    X = to.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]],
        dtype=to.float64,
    )

    actual_data_variance = data_variance(
        X, C=3, covariance_type=covariance_type, shared=shared
    )
    actual_random_variance = random_variance(
        X,
        C=3,
        covariance_type=covariance_type,
        shared=shared,
        reg_covar=1.0e-5,
        rng=123,
    )

    assert actual_data_variance.shape == shape
    assert actual_random_variance.shape == shape
    assert to.isfinite(actual_data_variance).all()
    assert to.isfinite(actual_random_variance).all()
    if covariance_type != "full":
        assert (actual_random_variance >= 1.0e-5).all()
    else:
        eigenvalues = to.linalg.eigvalsh(actual_random_variance)
        assert (eigenvalues >= -1.0e-10).all()


def test_save_and_load_round_trip(tmp_path):
    model = Gaussian(
        C=3,
        D=2,
        covariance_type="diagonal",
        device=to.device("cpu"),
        init_prior=to.tensor([0.2, 0.3, 0.5], dtype=to.float64),
        init_means=to.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=to.float64),
        init_variance=to.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=to.float64),
    )
    path = tmp_path / "nested" / "mixture"

    save_params(model, path)
    saved_file = path.with_suffix(".h5")
    assert saved_file.is_file()
    restored = load_params(saved_file)
    assert restored.covariance_type == model.covariance_type
    assert to.equal(restored.prior, model.prior)
    assert to.equal(restored.means, model.means)
    assert to.equal(restored.variance, model.variance)


@pytest.mark.parametrize(
    ("covariance_type", "shared"),
    [
        ("isotropic", False),
        ("isotropic", True),
        ("diagonal", False),
        ("diagonal", True),
        ("mfa", False),
        ("mfa", True),
        ("full", False),
        ("full", True),
    ],
)
def test_save_and_load_preserves_shared_covariance_models(
    tmp_path, covariance_type, shared
):
    C, D, H = 3, 2, 1
    kwargs = dict(
        C=C,
        D=D,
        covariance_type=covariance_type,
        shared=shared,
        device=to.device("cpu"),
        init_prior=to.tensor([0.2, 0.3, 0.5], dtype=to.float64),
        init_means=to.arange(C * D, dtype=to.float64).reshape(C, D),
    )
    if covariance_type == "isotropic":
        kwargs["init_variance"] = to.tensor(
            [1.5] if shared else [1.0, 1.5, 2.0], dtype=to.float64
        )
    elif covariance_type in ("diagonal", "mfa"):
        kwargs["init_variance"] = (
            to.tensor([1.0, 2.0], dtype=to.float64)
            if shared
            else to.arange(1, C * D + 1, dtype=to.float64).reshape(C, D)
        )
    else:
        variance = to.tensor([[2.0, 0.2], [0.2, 1.0]], dtype=to.float64)
        kwargs["init_variance"] = variance if shared else variance.repeat(C, 1, 1)
    if covariance_type == "mfa":
        kwargs["H"] = H
        kwargs["init_A"] = to.arange(C * D * H, dtype=to.float64).reshape(C, D, H)

    model = Gaussian(**kwargs)
    path = tmp_path / f"{covariance_type}-{shared}.h5"
    save_params(model, path)

    restored = load_params(path)

    assert restored.covariance_type == covariance_type
    assert restored.shared is shared
    assert to.equal(restored.prior, model.prior)
    assert to.equal(restored.means, model.means)
    assert to.equal(restored.variance, model.variance)
    if covariance_type == "mfa":
        assert to.equal(restored.A, model.A)


@pytest.mark.parametrize("shared", [False, True])
def test_load_selected_components_drops_zero_priors_and_renormalizes(tmp_path, shared):
    model = Gaussian(
        C=3,
        D=2,
        covariance_type="diagonal",
        shared=shared,
        device=to.device("cpu"),
        init_prior=to.tensor([0.25, 0.0, 0.75], dtype=to.float64),
        init_means=to.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=to.float64),
        init_variance=(
            to.ones(2, dtype=to.float64)
            if shared
            else to.ones((3, 2), dtype=to.float64)
        ),
    )
    path = tmp_path / "zero-prior.h5"
    save_params(model, path)

    restored = load_params(path, C=[0, 1, 2])

    assert restored.active == 2
    assert to.allclose(restored.prior, to.tensor([0.25, 0.75], dtype=to.float64))
    assert to.equal(restored.means, model.means[[0, 2]])


def test_load_single_component_by_integer_index(tmp_path):
    model = Gaussian(
        C=3,
        D=2,
        covariance_type="diagonal",
        device=to.device("cpu"),
        init_prior=to.tensor([0.2, 0.3, 0.5], dtype=to.float64),
        init_means=to.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=to.float64),
        init_variance=to.ones((3, 2), dtype=to.float64),
    )
    path = tmp_path / "single-component.h5"
    save_params(model, path)

    restored = load_params(path, C=2)

    assert restored.active == 1
    assert restored.means.shape == (1, 2)
    assert to.equal(restored.means, model.means[2:3])
    assert to.equal(restored.prior, to.ones(1, dtype=to.float64))


def test_timer_and_formatters(capsys):
    with timer("elapsed:"):
        pass

    output = capsys.readouterr().out
    assert output.startswith("elapsed: ")
    assert format_with_prefix(1001, unit="b") == "1.0Kb"
    assert format_time(65) == " 1m  5s"
