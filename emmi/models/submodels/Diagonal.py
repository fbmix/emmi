# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg 
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import math
import torch as to
import numpy as np
import numpy.typing as npt

from torch import Tensor

from ..Models import Models

from emmi.utils.init_params import data_variance, random_variance


class Diagonal(Models):
    """
    Diagonal Gaussian Mixture Model.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    covariance_type : {"isotropic", "diagonaltied", "diagonal"}
        Type of covariance matrix.
    flat_prior : bool, optional
        Whether to use a flat prior for the mixture components. Defaults to False.
    init_prior : Tensor or np.ndarray, optional
        Initial values for the priors of the mixture components. Defaults to None.
    init_means : Tensor, np.ndarray or None, optional
        Initial values for the means of the mixture components. Defaults to None.
    init_variance : Tensor, np.ndarray or None, optional
        Initial values for the variance of the mixture components. Defaults to None.
    reg_covar : float, optional
        Regularization strength for the covariance matrix. Defaults to 1e-3.
    dtype : torch.dtype, optional
        Data type of the model parameters. Defaults to torch.float64.
    device : torch.device, optional
        Device on which the model parameters should be allocated. Defaults to CPU.
        Currently, only CPU is supported.

    Attributes
    ----------
    prior : Tensor
        priors of the mixture components
    means : Tensor
        mean values of the mixture components
    variance : Tensor
        variances of the mixture components
    pjc : Tensor
        matrix containing log-joints or posteriors
    """

    def __init__(
        self,
        C: int,
        D: int,
        covariance_type: str,
        shared: bool = False,
        flat_prior: bool = False,
        init_prior: Tensor | npt.NDArray | str = "flat",
        init_means: Tensor | npt.NDArray | str = "kmeanspp",
        init_variance: Tensor | npt.NDArray | str = "data_variance",
        reg_covar: float = 1e-3,
        dtype: to.dtype = to.float64,
        device: to.device = None,
    ):
        Models.__init__(
            self,
            C=C,
            D=D,
            flat_prior=flat_prior,
            init_prior=init_prior,
            init_means=init_means,
            dtype=dtype,
            device=device,
        )
        # Class Gaussian has self.covariance_type, self._var_type is for internal use
        self._var_type = covariance_type
        self._shared = shared
        self._pi_factor = D * to.log(to.tensor([2 * math.pi], device=device))
        self.reg_covar = to.tensor(reg_covar, dtype=dtype, device=device)

        self._init |= {"variance": init_variance} if type(init_variance) is str else {}

        if type(init_variance) in (Tensor, np.ndarray):
            self._check_variance(
                init_variance, covariance_type, shared, C, D, self.reg_covar, dtype, device
            )
        else:
            self.variance = to.full((C, D), 1.0, dtype=dtype, device=device)

        if shared:
            self._S_shared = to.zeros(D, dtype=self.dtype, device=device)
            self._X_2_sum = to.zeros(self.D, dtype=self.dtype, device=self.device)
        else:
            self._variance_new = to.zeros(C, D, dtype=dtype, device=device)

        self._means_prec = to.zeros(C, D, dtype=dtype, device=device)
        self._prec = to.zeros(C, D, dtype=dtype, device=device)
        self._means_2_prec = to.zeros(C, dtype=dtype, device=device)
        self._log_det = to.zeros(C, dtype=self.dtype, device=device)

        self._X_2 = None

    def _allocate(
        self,
        X: Tensor,
        batch_size: int = None,
        save_pjc: bool = True,
        verbose: bool = False,
    ) -> None:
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
        _N = X.shape[0] if batch_size is None else batch_size
        self._X_2 = to.zeros(_N, self.D, dtype=self.dtype, device=self.device)
        Models._allocate(self, X, batch_size, save_pjc, verbose)

    def initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        C, D = self.C, self.D
        Models.initialize(self, X, rng=rng, verbose=verbose)

        if "variance" in self._init:
            assert self._init["variance"] in (
                "data_variance",
                "random",
            ), f"Initialization method '{self._init['variance']}' for variance unknown."
            if self._init["variance"] in ("data_variance",):
                init_variance = data_variance(
                    X, C, self.covariance_type, self.shared, verbose=verbose
                )
            elif self._init["variance"] in ("random",):
                init_variance = random_variance(
                    X, C, self.covariance_type, self.shared, self.reg_covar, rng=rng, verbose=verbose
                )
            self._check_variance(
                init_variance,
                self.covariance_type,
                self.shared,
                C,
                D,
                self.reg_covar,
                self.dtype,
                self.device,
            )
            self._init.pop("variance")

    def _precompute_batch(self, X: Tensor) -> float:
        """
        Precomputes auxillary variables and objective correction based on a batch

        Parameters
        ----------
        X : Tensor
            The input data.

        Returns
        -------
        0.0
        """
        if self._shared:
            X_2 = self._X_2[: X.shape[0]]
            to.pow(X, 2, out=X_2)
            self._X_2_sum += X_2.sum(dim=0)
        return 0.0

    def _auxiliary(self) -> None:
        """
        Perform auxiliary computations.

        Returns
        -------
        None
        """
        to.log(self.prior, out=self.log_prior)
        to.div(1, self.variance, out=self._prec)
        if not to.isfinite(self._prec).all():
            indices = to.where(to.isfinite(self._prec) == False)[0].unique()
            self.discard(indices)

        aux_CD = (
            self._means_prec
        )  # reuse self._means_prec as auxiliary variable to reduce memory allocation

        to.log(self.variance, out=aux_CD)
        self._log_det[:] = aux_CD.sum(dim=1)

        to.pow(self.means, 2, out=aux_CD)
        to.div(aux_CD, self.variance, out=aux_CD)
        self._means_2_prec[:] = aux_CD.sum(dim=1)

        to.div(self.means, self.variance, out=self._means_prec)
        self._means_prec *= -2

    def _E_step_ljs(self, X: Tensor, pjc: Tensor) -> None:
        """
        Calculates the log-joint probabilities for the E-step.

        Parameters
        ----------
        X : Tensor
            Input data.
        pjc : Tensor
            Log-joint probabilities.

        Returns
        -------
        None
        """
        N = X.shape[0]

        X_2 = self._X_2[:N]

        to.matmul(
            X,
            self._means_prec.transpose(0, 1),
            out=pjc,
        )
        pjc += self._means_2_prec[None, :]

        to.pow(X, 2, out=X_2)
        to.addmm(pjc, X_2, self._prec.transpose(0, 1), out=pjc)

        pjc += self._log_det[None, :]
        pjc += self._pi_factor
        pjc *= -0.5
        pjc += self.log_prior[None, :]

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
        N = X.shape[0]
        X_2 = self._X_2[:N]

        self._prior_new += pjc.sum(dim=0)
        to.addmm(self._means_new, pjc.T, X, out=self._means_new)
        if not self.shared:
            to.addmm(self._variance_new, pjc.T, X_2, out=self._variance_new)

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

        self.prior, self._prior_new = self._prior_new, self.prior
        self.means, self._means_new = self._means_new, self.means

        self.means /= self.prior[:, None]

        if self._var_type == "isotropic" and self._shared:
            self._compute_isotropic_shared_variance(N)

        elif self._var_type == "isotropic" and not self._shared:
            self.variance, self._variance_new = self._variance_new, self.variance
            self._variance_new[:] = 0.0
            self._compute_isotropic_variance(N)

        elif self._var_type == "diagonal" and self._shared:
            self._compute_diagonaltied_variance(N)

        elif self._var_type == "diagonal" and not self._shared:
            self.variance, self._variance_new = self._variance_new, self.variance
            self._variance_new[:] = 0.0
            self._compute_diagonal_variance()

        self.prior /= N

        self._prior_new[:] = 0.0
        self._means_new[:] = 0.0

        to.maximum(self.variance, self.reg_covar, out=self.variance)

        Models._M_step_finalize(self, N)

    def _compute_isotropic_shared_variance(self, N: int) -> Tensor:
        """
        Compute isotropic shared variance.

        Parameters
        ----------
        N : int
            Number of data points.

        Returns
        -------
        Tensor
            variance.
        """
        D = self.D
        to.pow(self.means, 2, out=self._means_prec)
        self._means_prec *= -1
        to.matmul(self.prior, self._means_prec, out=self._S_shared.view(1, -1))
        self._S_shared += self._X_2_sum
        self.variance[:] = self._S_shared.sum()
        self.variance /= N * D

    def _compute_isotropic_variance(self, N: int) -> Tensor:
        """
        Compute isotropic variance.

        Parameters
        ----------
        N : int
            Number of data points.

        Returns
        -------
        Tensor
            variance.
        """
        D = self.D
        _means_squared = self._means_prec
        variance = self._means_2_prec

        to.pow(self.means, 2, out=_means_squared)
        variance[:] = _means_squared.sum(dim=1)
        variance *= -1
        variance += self.variance.sum(dim=1) / self.prior
        variance /= D
        self.variance[:] = variance[:,None]

    def _compute_diagonaltied_variance(self, N: int) -> None:
        """
        Compute diagonal and tied variance.

        Parameters
        ----------
        N : int
            Number of data points.

        Returns
        -------
        Tensor
            variance.
        """
        to.pow(self.means, 2, out=self._means_prec)
        self._means_prec *= -1
        to.matmul(self.prior, self._means_prec, out=self._S_shared.view(1, -1))
        self._S_shared += self._X_2_sum
        self.variance[:] = self._S_shared[None, :]
        self.variance /= N

    def _compute_diagonal_variance(self) -> None:
        """
        Compute diagonal variance.

        Parameters
        ----------
            None

        Returns
        -------
        Tensor
            variance.
        """
        self.variance /= self.prior[:, None]
        to.pow(self.means, 2, out=self._means_prec)
        self.variance -= self._means_prec

    def generate_data(
        self, N: int, C: int | None = None, add_noise: bool = True, seed: int = None
    ) -> Tensor:
        """
        Generate synthetic data based on the model parameters.

        Parameters
        ----------
        N : int
            Number of data points to generate.
        C : int, optional
            If given, only data from this component are generated
        add_noise : bool, optional
            Whether to add noise to the generated data. Defaults to True.
        seed : int, optional
            Seed for random number generation. If None, the global generator is used.

        Returns
        -------
        Tensor
            Synthetic data generated by the model.
        """
        rng_kwargs = {}
        if seed is not None:
            gen = to.Generator(device=self.device)
            gen.manual_seed(seed)
            rng_kwargs["generator"] = gen
        if C is None:
            hidden_states = to.multinomial(
                self.prior, N, replacement=True, **rng_kwargs
            )
        else:
            hidden_states = C * to.ones(N, device=self.device, dtype=int)
        X = self.means[hidden_states]
        return (
            to.normal(X, self.variance[hidden_states].sqrt(), **rng_kwargs)
            if add_noise
            else X
        )

    @property
    def covariances(self) -> Tensor:
        """
        Compute the covariance matrices of the model.

        This method returns the covariance matrices as diagonal matrices derived directly from the variance.

        Returns
        -------
        Tensor
            Tensor of shape `(C, D, D)` representing the covariance matrices of the model.

        Notes
        -----
        - This method is intended for convenience and should only be used when the number of components `C` and the data dimensionality `D` are small to medium-sized.
        - Storing full covariance matrices can be expensive for large `C` and `D`. In this case it is recommended to directly work with `variance`.
        """
        return to.diag_embed(self.variance)

    def discard(self, indices: list | Tensor) -> None:
        """
        Discard mixture components based on the provided indices.

        Parameters
        ----------
        indices : list or Tensor
            List or tensor of indices of mixture components to discard.

        Returns
        -------
        None
        """
        overwrite, overwrite_with = Models.discard(self, indices)
        new_end = self._C_act
        C_in_pos_0 = [
            "variance",
            "_prec",
            "_variance_new",
            "_means_prec",
            "_means_2_prec",
            "_log_det",
        ]
        self.overwrite_C_in_pos_0(C_in_pos_0, overwrite, overwrite_with, new_end)
