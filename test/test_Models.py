import numpy as np
import pandas as pd
import pytest
import torch as to

from emmi import Gaussian
import emmi.models.Models as models_module


def make_model(C=3, D=2):
    return Gaussian(
        C=C,
        D=D,
        covariance_type="diagonal",
        init_means=to.zeros((C, D), dtype=to.float64),
        init_prior=to.full((C,), 1.0 / C, dtype=to.float64),
        init_variance=to.ones((C, D), dtype=to.float64),
        dtype=to.float64,
        device=to.device("cpu"),
    )


class DummyEM:
    def __init__(self, C=3):

        self.fit_called = False
        self.nll_called = False
        self.marginal_called = False
        self.topk_called = False
        self.pjc = to.zeros((4, C))
        self.C = C
        self._C_act = C

    def fit(self, model, eps, limit, rng, verbose):
        self.fit_called = True
        return 1.25, pd.DataFrame({"objective": [1.25]})

    def nll(self, model):
        self.nll_called = True
        return 2.5

    def marginal_probabilities(self, model, verbose=False):
        self.marginal_called = True
        return to.ones(model.active)

    def topk_posterior(self, model, k, beta, verbose=False):
        self.topk_called = True
        return to.ones((4, k)), to.zeros((4, k), dtype=to.long)


def test_fit_delegates_to_supplied_em():
    model = make_model()
    em = DummyEM()
    X = to.zeros((4, 2), dtype=to.float64)

    objective, log = model.fit(X=X, em=em)

    assert objective == 1.25
    assert isinstance(log, pd.DataFrame)
    assert em.fit_called


def test_fit_creates_em_for_active_components():
    model = make_model(C=3)
    model.discard([0])
    X = to.zeros((4, 2), dtype=to.float64)

    model.fit(X=X, limit=0)

    assert model.em is not None
    assert model.em.pjc.shape[1] == model.active
    assert model.em.N == 4


def test_fit_can_use_pretrainer():
    model = make_model(C=2)
    X = to.tensor(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]],
        dtype=to.float64,
    )

    objective, _ = model.fit(X=X, use_pretrainer=True, limit=1, eps=0.0, rng=4)

    assert np.isfinite(objective)
    assert model.em is not None
    assert to.isfinite(model.means).all()


@pytest.mark.parametrize("limit", [1.5, "10", -1])
def test_fit_rejects_invalid_limit(limit):
    model = make_model()
    with pytest.raises(AssertionError):
        model.fit(X=to.zeros((4, 2), dtype=to.float64), limit=limit)


def test_fit_rejects_invalid_eps_type():
    model = make_model()
    with pytest.raises(AssertionError):
        model.fit(
            X=to.zeros((4, 2), dtype=to.float64),
            eps=1,
            limit=1,
        )


def test_fit_rejects_negative_eps():
    model = make_model()
    with pytest.raises(AssertionError):
        model.fit(
            X=to.zeros((4, 2), dtype=to.float64),
            eps=-1.0e-4,
            limit=1,
        )


def test_ll_negates_nll(monkeypatch):
    model = make_model()
    em = DummyEM()

    monkeypatch.setattr(models_module, "EM", lambda *args, **kwargs: em)
    nll = model.nll(to.zeros((4, 2), dtype=to.float64))
    ll = model.ll(to.zeros((4, 2), dtype=to.float64))

    assert nll == 2.5
    assert ll == -2.5
    assert em.nll_called


def test_marginal_probabilities_delegate_to_em(monkeypatch):
    model = make_model()
    em = DummyEM()
    monkeypatch.setattr(models_module, "EM", lambda *args, **kwargs: em)

    probabilities = model.marginal_probabilities(to.zeros((4, 2), dtype=to.float64))

    assert probabilities.shape == (model.active,)
    assert em.marginal_called


def test_topk_posterior_delegates_to_em(monkeypatch):
    model = make_model()
    em = DummyEM()
    monkeypatch.setattr(models_module, "EM", lambda *args, **kwargs: em)

    values, indices = model.topk_posterior(
        to.zeros((4, 2), dtype=to.float64),
        k=2,
    )

    assert values.shape == (4, 2)
    assert indices.shape == (4, 2)
    assert em.topk_called


@pytest.mark.parametrize("indices", [[0], to.tensor([0])])
def test_discard_updates_active_and_parameter_shapes(indices):
    model = make_model(C=3)

    model.discard(indices)

    assert model.active == 2
    assert model.means.shape == (2, 2)
    assert model.prior.shape == (2,)
    assert model.variance.shape == (2, 2)


def test_discard_last_component_is_refused():
    model = make_model(C=2)
    with pytest.raises(RuntimeError):
        model.discard([0, 1])
