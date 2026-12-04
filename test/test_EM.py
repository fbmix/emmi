import numpy as np
import pandas as pd
import pytest
import torch as to

from emmi import Gaussian
from emmi.em.EM import EM

from emmi.utils.commons import _get_memory


def make_model(C=3, D=2, covariance_type="diagonal", shared=False):
    kwargs = dict(
        C=C,
        D=D,
        covariance_type=covariance_type,
        shared=shared,
        init_means=to.zeros((C, D), dtype=to.float64),
        init_prior=to.full((C,), 1.0 / C, dtype=to.float64),
        dtype=to.float64,
        device=to.device("cpu"),
    )
    if covariance_type == "isotropic":
        kwargs["init_variance"] = to.ones((1,) if shared else (C,), dtype=to.float64)
    elif covariance_type in ("diagonal", "mfa"):
        kwargs["init_variance"] = to.ones((D,) if shared else (C, D), dtype=to.float64)
    elif covariance_type == "full":
        kwargs["init_variance"] = (
            to.eye(D, dtype=to.float64)
            if shared
            else to.eye(D, dtype=to.float64).repeat(C, 1, 1)
        )
    if covariance_type == "mfa":
        kwargs["H"] = 1
        kwargs["init_A"] = to.ones((C, D, 1), dtype=to.float64)
    return Gaussian(**kwargs)


def make_cpu_em(*args, **kwargs):
    kwargs.setdefault("device", to.device("cpu"))
    return EM(*args, **kwargs)


@pytest.mark.parametrize("batch_size", [None, 1, 2, 7, 20])
@pytest.mark.parametrize("save_pjc", [True, False])
def test_em_constructor_and_posterior_shape(batch_size, save_pjc):
    X = to.zeros((7, 2), dtype=to.float64)
    em = make_cpu_em(X=X, C=3, batch_size=batch_size, save_pjc=save_pjc)

    effective_batch = batch_size if batch_size is not None and batch_size < 7 else None
    expected_n = 7 if effective_batch is None or save_pjc else effective_batch

    assert em.N == 7
    assert em.batch_size == effective_batch
    assert em.save_pjc is (save_pjc or effective_batch is None)
    assert em.pjc.shape == (expected_n, 3)
    assert em._lim.shape == (expected_n, 1)
    assert em._idx.shape == (expected_n, 1)


@pytest.mark.parametrize(
    "device",
    [to.device("cpu")] + ([to.device("cuda")] if to.cuda.is_available() else []),
    ids=lambda device: device.type,
)
def test_em_uses_configured_default_device(device):
    X = to.zeros((4, 2), dtype=to.float64)

    em = EM(X=X, C=2, device=device)

    assert em.device.type == device.type
    assert em.X.device.type == device.type


def test_em_defaults_to_cuda_when_available():
    X = to.zeros((4, 2), dtype=to.float64)

    em = EM(X=X, C=2)

    expected_device = "cuda" if to.cuda.is_available() else "cpu"
    assert em.device.type == expected_device
    assert em.X.device.type == expected_device


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_em_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        make_cpu_em(X=to.zeros((4, 2), dtype=to.float64), C=2, batch_size=batch_size)


def test_iter_batches_handles_partial_final_batch():
    X = to.arange(14, dtype=to.float64).reshape(7, 2)
    em = make_cpu_em(X=X, C=2, batch_size=3, save_pjc=False)

    batches = list(em._iter_batches())

    assert [batch.shape[0] for batch, _ in batches] == [3, 3, 1]
    assert to.equal(to.cat([batch for batch, _ in batches]), X)
    assert [em._get_batch_range(i) for i in range(3)] == [(0, 3), (3, 6), (6, 7)]


@pytest.mark.parametrize("batch_size", [None, 1, 4, 20])
def test_em_fit_and_log(batch_size):
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    X = X.to(dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C, batch_size=batch_size, save_pjc=True)

    objective, log = em.fit(model=model, limit=3, eps=1.0e-4, rng=42)

    assert np.isfinite(objective)
    assert isinstance(log, pd.DataFrame)
    assert set(("i", "active", "objective", "eval", "time")).issubset(log.columns)


@pytest.mark.parametrize("covariance_type", ["isotropic", "diagonal", "mfa", "full"])
@pytest.mark.parametrize("shared", [False, True])
def test_em_fit_updates_each_covariance_parameterization(covariance_type, shared):
    model = make_model(covariance_type=covariance_type, shared=shared)
    X = to.tensor(
        [
            [-2.0, -1.0],
            [-1.0, -2.0],
            [1.0, 2.0],
            [2.0, 1.0],
            [3.0, 3.0],
            [-3.0, -3.0],
        ],
        dtype=to.float64,
    )
    em = make_cpu_em(X=X, C=model.C, batch_size=4, save_pjc=False)

    objective, _ = em.fit(model=model, limit=1, eps=0.0, rng=42)

    assert np.isfinite(objective)
    assert to.isfinite(model.means).all()
    assert to.isfinite(model.variance).all()
    assert to.allclose(model.prior.sum(), to.tensor(1.0, dtype=to.float64))


def test_fit_iter_yields_one_state_per_iteration():
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    X = X.to(dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C)

    states = list(em.fit_iter(model=model, limit=2, eps=0.0, rng=42))

    assert len(states) == 2
    assert all(state is em for state in states)


def test_em_stop_on_relative_objective_change():
    em = make_cpu_em(X=to.zeros((4, 2), dtype=to.float64), C=3)
    em._objective_last = 100.0
    em.objective = 100.0 * (1.0 - 1.0e-6)
    assert em._stop(1.0e-4)
    assert not em._stop(1.0e-8)


def test_em_normalizes_log_joint_to_posteriors():
    em = make_cpu_em(X=to.zeros((3, 2), dtype=to.float64), C=3)
    pjc = to.tensor(
        [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]],
        dtype=to.float64,
    )

    expected_objective = to.logsumexp(pjc, dim=1).sum()
    objective = em._E_step_normalize(pjc)

    assert to.isfinite(objective)
    assert to.allclose(objective, expected_objective)
    assert to.allclose(pjc.sum(dim=1), to.ones(3, dtype=to.float64))


def test_em_normalize_returns_marginal_probabilities_with_beta():
    em = make_cpu_em(X=to.zeros((3, 2), dtype=to.float64), C=3)
    logits = to.tensor([[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0]], dtype=to.float64)
    expected = to.exp(to.logsumexp(logits * 0.5, dim=1))
    expected_posteriors = to.softmax(logits * 0.5, dim=1)

    probabilities = to.exp(em._E_step_normalize(logits.clone(), beta=0.5, return_log_probs=True))

    assert to.allclose(probabilities, expected)
    posteriors = logits.clone()
    em._E_step_normalize(posteriors, beta=0.5)
    assert to.allclose(posteriors, expected_posteriors)


@pytest.mark.parametrize("batch_size", [None, 1, 3, 20])
def test_em_nll_before_and_after_fit(batch_size):
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    X = X.to(dtype=to.float64)

    em = make_cpu_em(X=X, C=model.C, batch_size=batch_size, save_pjc=True)
    before = em.nll(model=model)
    objective, _ = em.fit(model=model, limit=2, eps=0.0, rng=42)
    after = em.nll(model=model)

    assert np.isfinite(before)
    assert np.isfinite(objective)
    assert np.isfinite(after)

def test_em_log_prob_equal_log_joint_probability_sums():
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C, batch_size=2)
    model._allocate(X, batch_size=2)
    model._auxiliary()
    expected = []
    for batch_start in (0, 2):
        batch = X[batch_start : batch_start + 2]
        log_joints = to.empty((len(batch), model.active), dtype=to.float64)
        model._E_step_ljs(batch, log_joints)
        expected.append(to.logsumexp(log_joints, dim=1))

    log_probabilities = em.log_prob(model=model)

    assert to.allclose(log_probabilities, to.cat(expected))

def test_em_marginal_probabilities_equal_joint_probability_sums():
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C, batch_size=2)
    model._allocate(X, batch_size=2)
    model._auxiliary()
    expected = []
    for batch_start in (0, 2):
        batch = X[batch_start : batch_start + 2]
        log_joints = to.empty((len(batch), model.active), dtype=to.float64)
        model._E_step_ljs(batch, log_joints)
        expected.append(to.exp(to.logsumexp(log_joints, dim=1)))

    probabilities = em.marginal_probabilities(model=model)

    assert to.allclose(probabilities, to.cat(expected))


@pytest.mark.parametrize("k", [1, 3])
def test_em_topk_shapes(k):
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    em = make_cpu_em(X=X, C=model.C)

    values, indices = em.topk_posterior(model=model, k=k)

    assert values.shape == (3, k)
    assert indices.shape == (3, k)
    assert ((indices >= 0) & (indices < model.active)).all()


def test_em_topk_contains_largest_joint_scores_and_normalizes_them():
    model = make_model(C=3)
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C)
    model._allocate(X)
    model._auxiliary()
    log_joints = to.empty((3, model.active), dtype=to.float64)
    model._E_step_ljs(X, log_joints)
    expected_values, expected_indices = to.topk(log_joints, k=2, dim=1)
    expected_values = to.softmax(expected_values, dim=1)

    values, indices = em.topk_posterior(model=model, k=2)

    assert to.equal(indices.sort(dim=1).values, expected_indices.sort(dim=1).values)
    # Top-k is returned in unspecified order, so compare probabilities by index.
    for row in range(X.shape[0]):
        assert to.allclose(values[row].sum(), to.tensor(1.0, dtype=to.float64))
        for component, probability in zip(indices[row], values[row]):
            expected_position = (expected_indices[row] == component).nonzero()[0, 0]
            assert to.allclose(probability, expected_values[row, expected_position])


@pytest.mark.parametrize("k", [0, -1, 4, 1.5])
def test_em_topk_rejects_invalid_k(k):
    model = make_model(C=3)
    em = make_cpu_em(X=to.zeros((3, 2), dtype=to.float64), C=model.C)

    with pytest.raises(AssertionError):
        em.topk_posterior(model=model, k=k)


@pytest.mark.parametrize(
    ("indices", "expected_active"),
    [
        ([to.tensor([0])], 2),
        ([to.tensor([0]), to.tensor([1])], 1),
    ],
)
def test_em_discard_with_list_of_tensor_indices(indices, expected_active):
    model = make_model(C=3)
    X = to.zeros((4, 2), dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C)
    em.pjc[:] = to.arange(3, dtype=to.float64)

    em._discard(model, indices)

    assert model.active == expected_active
    assert em.pjc.shape[1] == expected_active
    if expected_active == 2:
        assert to.equal(em.pjc[0], to.tensor([2.0, 1.0], dtype=to.float64))
    else:
        assert to.equal(em.pjc[0], to.tensor([2.0], dtype=to.float64))


def test_em_rejects_removing_last_component():
    model = make_model(C=1)
    em = make_cpu_em(X=to.zeros((4, 2), dtype=to.float64), C=1)

    with pytest.raises(RuntimeError):
        em._discard(model, [to.tensor([0])])


def test_em_ll_is_negative_nll():
    model = make_model()
    X = to.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=to.float64)
    em = make_cpu_em(X=X, C=model.C)

    assert em.ll(model=model) == -em.nll(model=model)


def test_em_verbose_helpers_report_progress_and_memory(capsys):
    model = make_model()
    em = make_cpu_em(X=to.zeros((3, 2), dtype=to.float64), C=model.C)

    _get_memory(em, model)
    em.objective = 1.25
    em._message(model=model, i=0, dt=0.1, active=model.active)

    output = capsys.readouterr().out
    assert "Memory required:" in output
    assert "Iteration 1" in output
    assert "Objective: 1.2500" in output


@pytest.mark.skipif(not to.cuda.is_available(), reason="CUDA is not available")
def test_cuda_batched_saved_posteriors_are_copied_back():
    X = to.zeros((5, 2), dtype=to.float64)
    em = EM(
        X=X,
        C=2,
        batch_size=3,
        save_pjc=True,
        device=to.device("cuda"),
    )

    for index, (_, pjc) in enumerate(em._iter_batches(), start=1):
        assert pjc.device.type == "cuda"
        pjc.fill_(index)

    assert to.equal(
        em.pjc,
        to.tensor([[1.0, 1.0]] * 3 + [[2.0, 2.0]] * 2, dtype=to.float64),
    )
