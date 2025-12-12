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
    if verbose:
        print("Initialize Prior with 1/C...", flush=True)
    return to.ones(C, dtype=dtype) / C


def afkmc2(
    X: Tensor,
    C: int,
    rng: np.random.Generator | int | None = None,
    verbose: bool = False,
):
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
    Initialization of the parameters with shape=shp using uniformly distributed values between low and high.
    Parameters, the number of distance evaluations
    needed and the runtime are stored for bookkeeping or later usage.

    Parameters
    ----------
        X: np.ndarray of shape (N, D)
            the dataset
        runtime: float
            Runtime needed to find the means.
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
    Initialization of the mean values using sciKit-learns k-means++. Means, indices, the number of distance evaluations
    needed and the runtime are stored for bookkeeping or later usage.

    Parameters
    ----------
        X: np.ndarray of shape (N, D)
            the dataset
        seed: int, default = None
            the seed for the random number generator. If None, a random seed is used.
        trails: int, default = None
            Number of local trails seeding trials for each center (except the first). If None, the
            recommended setting of 2+log(C) is used.

    See also
    ----------
    https://scikit-learn.org/stable/modules/generated/sklearn.cluster.kmeans_plusplus.html#sklearn.cluster.kmeans_plusplus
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
    Initializes variance parameters randomly.

    Parameters
    ----------
    X : npt.NDArray
        The dataset from which the variances are to be initialized.
    C : int
        The number of components.
    covariance_type : str
        The type of covariance structure. Must be one of `"isotropic"`, `"diagonaltied"`, `"mfatied"`, `"diagonal"`, `"mfa"` or `"full"`.
    rng : np.random.Generator, int, or None, optional
        The random number generator or seed used to generate the uniform distribution. If `None`, the default random number generator is used.
    verbose : bool, optional
        If `True`, prints a message indicating that the variances are being initialized. Default is `False`.

    Returns
    -------
    param : npt.NDArray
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
        to.maximum(var, reg_covar, out=var)
    return var
