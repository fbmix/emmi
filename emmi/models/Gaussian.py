# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch as to
from torch import Tensor
from pathlib import Path

from .submodels.Diagonal import Diagonal
from .submodels.MFA import MFA
from .submodels.Full import Full

from emmi.utils.sanity import check_array


class Gaussian(Diagonal, MFA, Full):
    """
    Gaussian mixture model supporting isotropic, diagonal, MFA, and full covariances.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    covariance_type : {"isotropic", "diagonal", "mfa", "full"}
        Covariance parameterization.
    shared : bool, optional
        Whether covariance parameters are shared across components where
        supported. Defaults to False.
    H : int or None, optional
        Number of latent factors. Required for ``"mfa"``; ignored otherwise.
        Defaults to None.
    flat_prior : bool, optional
        Whether to use a flat prior for the mixture components. Defaults to False.
    init_prior : Tensor, np.ndarray or str, optional
        Initial component probabilities or initializer name. Defaults to
        ``"flat"``.
    init_means : Tensor, np.ndarray or str, optional
        Initial component means or initializer name (``"kmeanspp"``,
        ``"afkmc2"``, or ``"random"``). Defaults to ``"kmeanspp"``.
    init_A : Tensor, np.ndarray or str, optional
        Initial MFA factor-loading matrices or initializer name. Used only for
        MFA; defaults to ``"uniform"``.
    init_variance : Tensor, np.ndarray or str, optional
        Initial covariance parameters or initializer name (``"data_variance"``
        or ``"random"``). Defaults to ``"data_variance"``.
    reg_covar : float, optional
        Regularization strength for the covariance matrix. Defaults to 1e-3.
    dtype : torch.dtype, optional
        Data type of the model parameters. Defaults to torch.float64.
    device : torch.device, optional
        Device on which the model parameters should be allocated. Defaults to CUDA
        when available, otherwise CPU.

    Attributes
    ----------
    C : int
        Initial number of mixture components.
    D : int
        Dimensionality of the data.
    active : int
        Number of components that have not been discarded.
    covariance_type : {"isotropic", "diagonal", "mfa", "full"}
        Covariance parameterization used by the model.
    shared : bool
        Whether covariance parameters are shared across components.
    flat_prior : bool
        Whether the component priors are kept uniform.
    dtype : torch.dtype
        Data type of the model parameters.
    device : torch.device
        Device on which the model parameters are stored.
    prior : Tensor or str
        Mixture-component probabilities. May be an initializer name before
        model initialization.
    means : Tensor or str
        Mixture-component means. May be an initializer name before model
        initialization.
    variance : Tensor or str
        Variance parameters. May be an initializer name before
        model initialization.
    reg_covar : Tensor
        Covariance regularization strength.
    H : int
        Number of latent factors. Available only for MFA models.
    A : Tensor or str
        Component-specific MFA factor-loading matrices, available only for MFA
        models. May be an initializer name before model initialization.
    covariances : Tensor
        Covariance matrices derived from ``variance`` and, for MFA models,
        ``A``. A shared full covariance has shape ``(D, D)``; otherwise the
        shape is ``(active, D, D)`` after component discards, and
        ``(C, D, D)`` otherwise.
    em : EM or None
        EM instance used to fit the model, or ``None`` before fitting.
    """

    def __init__(
        self,
        C: int,
        D: int,
        covariance_type: str,
        shared: bool = False,
        H: int | None = None,
        flat_prior: bool = False,
        init_prior: Tensor | npt.NDArray | str = "flat",
        init_means: Tensor | npt.NDArray | str = "kmeanspp",
        init_A: Tensor | npt.NDArray | str = "uniform",
        init_variance: Tensor | npt.NDArray | str = "data_variance",
        reg_covar: float = 1e-3,
        dtype: to.dtype = to.float64,
        device: to.device = None,
    ) -> None:

        assert covariance_type in (
            "isotropic",
            "diagonal",
            "mfa",
            "full",
        ), f"'covariance_type' should be one of 'isotropic', 'diagonal', 'mfa' or 'full', but got '{covariance_type}'"
        self.covariance_type = covariance_type
        self.shared = shared
        self.reg_covar = reg_covar

        if covariance_type in ("full",):
            Full.__init__(
                self,
                C=C,
                D=D,
                covariance_type=covariance_type,
                flat_prior=flat_prior,
                init_prior=init_prior,
                init_means=init_means,
                init_variance=init_variance,
                shared=shared,
                reg_covar=reg_covar,
                dtype=dtype,
                device=device,
            )
            self._model = Full

        elif covariance_type in ("mfa",):
            assert type(H) == int, f"Type of 'H' should be integer, but got '{type(H)}'"
            assert H > 0, f"'H' should be positive, but got '{H}'"
            MFA.__init__(
                self,
                C=C,
                D=D,
                H=H,
                flat_prior=flat_prior,
                init_prior=init_prior,
                init_means=init_means,
                init_A=init_A,
                init_variance=init_variance,
                shared=shared,
                reg_covar=reg_covar,
                dtype=dtype,
                device=device,
            )
            self._model = MFA
        else:
            Diagonal.__init__(
                self,
                C=C,
                D=D,
                covariance_type=covariance_type,
                flat_prior=flat_prior,
                init_prior=init_prior,
                init_means=init_means,
                init_variance=init_variance,
                shared=shared,
                reg_covar=reg_covar,
                dtype=dtype,
                device=device,
            )
            self._model = Diagonal

    def _check_variance(
        self, init_variance, covariance_type, shared, C, D, reg_covar, dtype, device
    ):
        if covariance_type == "isotropic" and shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(1,), dtype=self.dtype
            )
            init_variance = to.full((C, D), init_variance.item()).to(
                dtype=dtype, device=device
            )

        if covariance_type == "isotropic" and not shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(C,), dtype=self.dtype
            )
            init_variance = to.tile(init_variance, (D, 1)).T.to(
                dtype=dtype, device=device
            )

        if covariance_type in ("diagonal", "mfa") and shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(D,), dtype=self.dtype
            )
            init_variance = to.tile(init_variance, (C, 1)).to(
                dtype=dtype, device=device
            )

        if covariance_type in ("diagonal", "mfa") and not shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(C, D), dtype=self.dtype
            )
            init_variance = init_variance.to(dtype=dtype, device=device)

        if covariance_type == "full" and shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(D, D), dtype=self.dtype
            )
            init_variance = init_variance.to(dtype=dtype, device=device)
            diag_view = to.diagonal(init_variance)
            if (diag_view < reg_covar).any():
                print(f"add {reg_covar} to diagonal of covariance")
                diag_view += reg_covar
            # init_variance = to.tile(init_variance.view(-1), (C, 1)).view(C,D,D)

        if covariance_type == "full" and not shared:
            init_variance = check_array(
                init_variance, name="init_variance", shape=(C, D, D), dtype=self.dtype
            )
            init_variance = init_variance.to(dtype=dtype, device=device)
            diag_view = to.diagonal(init_variance, offset=0, dim1=1, dim2=2)
            if (diag_view < reg_covar).any():
                print(f"add {reg_covar} to diagonal of covariance")
                diag_view += reg_covar

        if covariance_type != "full":
            if (init_variance < reg_covar).any():
                print(f"minimum value of diagonal variance is increased to {reg_covar}")
                to.maximum(init_variance, reg_covar, out=init_variance)

        self.variance = init_variance

    def _initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ) -> None:
        """Delegate initialization to the selected covariance implementation."""
        return self._model._initialize(self, X, rng, verbose)

    def _allocate(self, X: Tensor, batch_size: int = None) -> None:
        """
        Allocate resources that depend of N.

        Parameters
        ----------
        N : int
            The number of data points.
        verbose : bool, optional
            Whether to print verbose output. Defaults to False.

        Returns
        -------
        None
        """
        return self._model._allocate(self, X, batch_size)

    def _precompute_batch(self, X: Tensor) -> float:
        """
        Precomputes auxillary variables and objective correction based on the data
        depending on the chosen covariance type.

        Parameters
        ----------
        X : Tensor
            The input data.

        Returns
        -------
        float
            the value of the objective correction
        """
        return self._model._precompute_batch(self, X)

    def _auxiliary(self) -> None:
        """
        Perform auxiliary computations.

        Returns
        -------
        None
        """
        return self._model._auxiliary(self)

    def _E_step_ljs(self, *args) -> None:
        """
        Calculates the log-joint probabilities for the E-step.

        Parameters
        ----------
        *args
            Arguments depending on the chosen covariance type.

        Returns
        -------
        None
        """
        return self._model._E_step_ljs(self, *args)

    def _M_step_update(self, X: Tensor, pjc: Tensor) -> None:
        """
        Perform the M-step parameter updates.

        This method updates the model parameters based on the input data and posteriors.

        Parameters
        ----------
        X : Tensor
            Input data.
        pjc : Tensor
            posteriors probabilities.

        Returns
        -------
        None
        """
        return self._model._M_step_update(self, X, pjc)

    def _M_step_finalize(self, N: int) -> None:
        """
        Finalize the M-step of the EM algorithm.

        This method is responsible for finalizing the M-step of the EM algorithm,
        performing all the operations after all data points are processed, e.g.,
        normalize the priors.

        Parameters
        ----------
        N : int
            The number of data points.

        Returns
        -------
        None
        """
        return self._model._M_step_finalize(self, N)

    def generate_data(
        self, N: int, C: int = None, add_noise: bool = True, seed: int = None
    ) -> Tensor:
        """
        Generate synthetic data based on the model parameters.

        Parameters
        ----------
        N : int
            Number of data points to generate.
        C : int, optional
            If given, generate data only from the component at this index.
            Defaults to sampling components according to their priors.
        add_noise : bool, optional
            Whether to add noise to the generated data. Defaults to True.
        seed : int, optional
            Seed for random number generation. If None, the global generator is used.

        Returns
        -------
        Tensor
            Synthetic data with shape ``(N, D)``.
        """
        return self._model.generate_data(self, N, C, add_noise, seed)

    @property
    def covariances(self) -> Tensor:
        """
        Compute the covariance matrices of the model.

        This method returns the covariance matrices based on the covariance type specified in the model.

        - For `"full"` the covariance matrices are directly returned.

        - For `"mfa"` the covariance matrix for each component is computed as:

            .. math::
                \\Sigma_c = A_c A_c^T + D_c

        - For other covariance types, the covariance matrices are diagonal matrices derived directly from the variance.

        Returns
        -------
        Tensor
            Covariance tensor. Its shape is ``(C, D, D)`` for component-wise
            parameters; a shared full covariance is returned with shape
            ``(D, D)``.

        Notes
        -----
        Constructing full covariance matrices may use substantial memory for
        large component counts or feature dimensions. In that case, use
        ``variance`` and, for MFA, ``A`` directly.
        """
        if self.covariance_type in ("full",):
            return self.variance
        covar = to.diag_embed(self.variance)
        if self.covariance_type in ("mfa",):
            to.baddbmm(covar, self.A, self.A.transpose(1, 2), out=covar)
        return covar

    def discard(self, indices: list | Tensor) -> tuple[list[int], list[int]]:
        """
        Discard mixture components based on the provided indices.

        Parameters
        ----------
        indices : list or Tensor
            List or tensor of indices of mixture components to discard.

        Returns
        -------
        overwrite: list[int]
            List of indices of overwrite data points.
        overwrite_with: list[int]
            List of indices of the data points that was used to overwrite.
        """
        return self._model.discard(self, indices)

    def _pretrainer(
        self,
        X: Tensor | npt.NDArray,
        eps: float = 1.0e-4,
        limit: int | None = 1000,
        batch_size: int = None,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Pretrain the model with an isotropic GMM using the input data.

        Parameters
        ----------
        X : Tensor or np.ndarray
            Input data.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        batch_size : int, optional
            Size of mini-batches for training. Defaults to None.
        rng : np.random.Generator, int or None, optional
            Generator or seed for initialization. Defaults to None.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Returns
        -------
        None
        """
        if verbose:
            print("Pretrain means ... ", flush=True)
        pretrainer = Gaussian(
            C=self.C,
            D=self.D,
            covariance_type="isotropic",
            shared=True,
            flat_prior=True,
            init_means=self.means,
            init_variance=to.ones(1),
            device=self.device,
        )
        pretrainer.fit(
            X=X, limit=limit, eps=eps, batch_size=batch_size, rng=rng, verbose=verbose
        )
        self.em = pretrainer.em
        self.means = pretrainer.means

        if self.covariance_type == "full":
            self.variance = to.diag_embed(
                pretrainer.variance[0] if self.shared else pretrainer.variance
            )
            # noise = self.reg_covar * (1 - to.eye(self.D, device=self.variance.device))
            # self.variance = self.variance + noise
        else:
            self.variance = pretrainer.variance

        # if hasattr(self, "A"):
        #     self.A *= pretrainer.variance[0, 0]
