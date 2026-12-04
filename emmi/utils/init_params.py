# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import warnings
import numpy as np
import torch as to
from sklearn.cluster import kmeans_plusplus

from torch import Tensor

try:
    from vamm.utils.init_params import afkmc2 as _afkmc2

    IMPORT_AFKMC2 = True
except:
    IMPORT_AFKMC2 = False
    pass


def flat(C: int, dtype: to.dtype = to.float64, verbose: bool = False):
    """Return a length-``C`` tensor with equal component probabilities."""
    if verbose:
        print("Initialize Prior with 1/C...", flush=True)
    return to.ones(C, dtype=dtype) / C


def afkmc2(
    X: Tensor,
    C: int,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
    """Initialize means with AFK-MC², falling back to sampled data points if unavailable.

    Parameters
    ----------
    X : Tensor
        Input data of shape ``(N, D)``.
    C : int
        Number of means to initialize; must not exceed the number of rows in ``X``.
    rng : np.random.Generator, int or None, optional
        Generator or seed for reproducibility. Defaults to None.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        Initialized means with shape ``(C, D)``.

    Notes
    -----
    If the optional ``vamm`` implementation is unavailable, this function emits
    a warning and uses :func:`random_data`.
    """
    if IMPORT_AFKMC2:
        if verbose:
            print("Initialize Means with AFKMC²...", flush=True)
        rng = np.random.default_rng(rng)
        seed = rng.integers(low=0, high=np.iinfo(np.uint32).max)
        means = _afkmc2(X.cpu().numpy(), C, rng=seed, verbose=False)[0]
        return to.from_numpy(means)
    else:
        warnings.warn(
            "AFKMC² is not imported. To fix this warning, install vamm. Falling back to random data points."
        )
        return random_data(X=X, C=C, rng=rng, verbose=verbose)


def kmeanspp(
    X: Tensor,
    C: int,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
    """Initialize ``C`` means using scikit-learn's k-means++ algorithm.

    Parameters
    ----------
    X : Tensor
        Input data of shape ``(N, D)``.
    C : int
        Number of means to initialize.
    rng : np.random.Generator, int or None, optional
        Generator or seed for reproducibility. Defaults to None.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        Initialized means with shape ``(C, D)``.
    """
    rng = np.random.default_rng(rng)
    seed = rng.integers(low=0, high=np.iinfo(np.uint32).max)
    trails = 2 + int(np.log(C))

    if verbose:
        print("Initialize Means with KMeans++...", flush=True)

    means = kmeans_plusplus(
        X.cpu().numpy(), n_clusters=C, random_state=seed, n_local_trials=trails
    )[0]
    return to.from_numpy(means)


def random_data(
    X: Tensor,
    C: int,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
    """Initialize means by sampling ``C`` distinct rows from ``X``.

    Parameters
    ----------
    X : Tensor
        Input data of shape ``(N, D)``.
    C : int
        Number of data rows to sample; must not exceed ``N``.
    rng : np.random.Generator, int or None, optional
        Generator or seed for reproducibility. Defaults to None.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        Selected data with shape ``(C, D)``.
    """
    if verbose:
        print("Initialize Means with random data points...", flush=True)
    rng = np.random.default_rng(rng)
    indices = rng.choice(a=X.shape[0], size=C, replace=False)
    # indices = to.multinomial(to.arange(X.shape[0], dtype=X.dtype), C)
    return X[to.from_numpy(indices)]


def uniform(
    C: int,
    D: int,
    H: int,
    low: float = 0.0,
    high: float = 1.0,
    dtype: to.dtype = to.float64,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
    """
    Initialize factor-loading parameters with uniform random values.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Number of features.
    H : int
        Number of latent factors.
    low, high : float, optional
        Inclusive lower and exclusive upper bounds for the sampled values.
        Defaults to 0.0 and 1.0.
    dtype : torch.dtype, optional
        Output tensor dtype. Defaults to ``torch.float64``.
    rng : np.random.Generator, int or None, optional
        Generator or seed for reproducibility. Defaults to None.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        Initialized tensor with shape ``(C, D, H)``.
    """
    rng = np.random.default_rng(rng)
    if verbose:
        print(f"Initialize A uniformly between {low} and {high}...", flush=True)
    return to.from_numpy(rng.uniform(low=low, high=high, size=(C, D, H))).to(
        dtype=dtype
    )


def data_variance(
    X: Tensor,
    C: int,
    covariance_type: str,
    shared: bool,
    means: Tensor = None,
    indices: Tensor = None,
    verbose: bool = False,
):
    """
    Initialize covariance parameters from the empirical variance of ``X``.

    Parameters
    ----------
    X : Tensor
        Input observations of shape ``(N, D)``.
    C : int
        Number of components, used to replicate component-wise variances.
    covariance_type : {"isotropic", "diagonal", "mfa", "full"}
        Covariance parameterization.
    shared : bool
        Whether to return one shared covariance parameter set or one per
        component.
    means, indices : Tensor, optional
        Reserved arguments; currently not used.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        Empirical variance parameters. Shared isotropic, diagonal/MFA, and full
        covariance outputs have shapes ``(1,)``, ``(D,)``, and ``(D, D)``,
        respectively; unshared outputs have a leading component dimension.
    """

    N, D = X.shape

    assert covariance_type in ("isotropic", "diagonal", "mfa", "full")

    if verbose:
        print(f"Initialize variance with the data variance...", flush=True)

    if covariance_type in ("isotropic",):
        var = to.tensor([to.var(X)])
        return var if shared else var.repeat(C)

    if covariance_type in ("diagonal", "mfa"):
        var = to.var(X, axis=0, correction=0)
        return var if shared else var.repeat(C).reshape(C, -1)

    if covariance_type in ("full",):
        var = to.cov(X.T)
        return var if shared else var.view(-1).repeat(C).view(C, D, D)

    # if means is not None:
    #     assert len(shp) == 2
    #     assert len(indices) == N
    #     param = to.tensor([to.var(X[indices == c], dim=0) for c in range(C)])


def random_variance(
    X: Tensor,
    C: int,
    covariance_type: str,
    shared: bool,
    reg_covar: float = 1e-3,
    dtype: to.dtype = to.float64,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
    """
    Initialize covariance parameters from random values derived from a normal
    distribution.

    Parameters
    ----------
    X : Tensor
        Input data of shape ``(N, D)``; determines the output device and
        feature dimension.
    C : int
        Number of components.
    covariance_type : {"isotropic", "diagonal", "mfa", "full"}
        Covariance parameterization.
    shared : bool
        Whether to create one shared parameter set or one per component.
    reg_covar : float, optional
        Minimum value applied to non-full diagonal variances. Defaults to
        ``1e-3``.
    dtype : torch.dtype, optional
        Output tensor dtype. Defaults to ``torch.float64``.
    rng : np.random.Generator, int, or None, optional
        Generator or seed for reproducibility. Defaults to None.
    verbose : bool, optional
        Whether to print initialization progress. Defaults to False.

    Returns
    -------
    Tensor
        The initialized variance parameters. The shape of the output array depends on the `covariance_type`:
        - `"isotropic"`: `(1,)`
        - `"diagonaltied"` `(D,)`
        - `"mfatied"`: `(D,)`
        - `"diagonal"`: `(C, D)`
        - `"mfa"`: `(C, D)`
        - `"full"`: `(C, D, D)`
    """
    rng = np.random.default_rng(rng)
    N, D = X.shape
    variance_shape = {
        "isotropic": {"shared": (1,), "not_shared": (C,)},
        "diagonal": {"shared": (D,), "not_shared": (C, D)},
        "mfa": {"shared": (D,), "not_shared": (C, D)},
        "full": {"shared": (D, D), "not_shared": (C, D, D)},
    }
    assert covariance_type in variance_shape.keys()
    _shared = "shared" if shared else "not_shared"
    shp = variance_shape[covariance_type][_shared]

    if verbose:
        print(f"Initialize variance with random values...", flush=True)

    var = to.from_numpy(rng.normal(size=(shp))).to(
        dtype=dtype,
        device=X.device,
    )

    if covariance_type in ("full",):
        var = (
            var @ var.T if shared else to.stack([var[c] @ var[c].T for c in range(C)])
        )  # TODO: improve this
    else:
        to.square(var, out=var)
        minimum = to.as_tensor(reg_covar, dtype=var.dtype, device=var.device)
        to.maximum(var, minimum, out=var)
    return var
