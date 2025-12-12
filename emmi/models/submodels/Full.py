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


class Full(Models):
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
        Regularization strength for the covariance matrix. Defaults to 0.0.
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
        reg_covar: float = 0.0,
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
        self.shared = shared
        self._pi_factor = D * to.log(to.tensor([2 * math.pi], device=device))
        self.reg_covar = to.tensor(reg_covar, dtype=dtype, device=device)

        self._init |= {"variance": init_variance} if type(init_variance) is str else {}

        if type(init_variance) in (Tensor, np.ndarray):
            self._check_variance(
                init_variance,
                covariance_type,
                shared,
                C,
                D,
                self.reg_covar,
                dtype,
                device,
            )
        else:
            self.variance = (
                to.full((D, D), 1.0, dtype=dtype, device=device)
                if shared
                else to.full((C, D, D), 1.0, dtype=dtype, device=device)
            )

        self._variance_new = (
            to.zeros((D, D), dtype=dtype, device=device)
            if shared
            else to.zeros((C, D, D), dtype=dtype, device=device)
        )

        self.precision = (
            to.zeros((D, D), dtype=dtype, device=device)
            if shared
            else to.zeros((C, D, D), dtype=dtype, device=device)
        )

        self._means_prec = to.zeros(C, D, dtype=dtype, device=device)
        self._means_2_prec = to.zeros(C, dtype=dtype, device=device)

        self._log_det = to.zeros(C, dtype=self.dtype, device=device)

        self._info = (
            to.tensor(data=0, dtype=to.int32, device=device)
            if shared
            else to.zeros(C, dtype=to.int32, device=device)
        )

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
        self.X_prec = to.zeros(_N, self.D, dtype=self.dtype, device=self.device)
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
                    X,
                    C,
                    self.covariance_type,
                    self.shared,
                    self.reg_covar,
                    rng=rng,
                    verbose=verbose,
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
        return 0.0

    def _auxiliary(self) -> None:
        """
        Perform auxiliary computations.

        Returns
        -------
        None
        """
        C, D = self._C_act, self.D
        to.log(self.prior, out=self.log_prior)
        aux_L = (
            self.precision
        )  # reuse self.precision as auxiliary variable to reduce memory allocation
        aux_CD = (
            self._means_prec
        )  # reuse self._means_prec as auxiliary variable to reduce memory allocation

        to.linalg.cholesky_ex(
            self.variance, check_errors=False, out=(aux_L, self._info)
        )

        if self.shared:
            if self._info > 0:
                raise RuntimeError(
                    "Cholesky decomposition of covariance failed! Try increasing 'reg_covar'."
                )

            to.log(to.diagonal(aux_L, dim1=0, dim2=1), out=aux_CD[0])
            self._log_det[:] = aux_CD[0].sum()
            self._log_det *= 2.0
        else:
            if self._info.sum() > 0:
                indices = to.nonzero(self._info, as_tuple=True)[0]
                self.discard(indices)
            to.log(to.diagonal(aux_L, dim1=1, dim2=2), out=aux_CD)
            self._log_det[:] = aux_CD.sum(dim=1)
            self._log_det *= 2.0

        to.cholesky_inverse(aux_L, upper=False, out=self.precision)

        to.matmul(
            self.precision.view(1, D, D) if self.shared else self.precision,
            self.means.view(C, D, 1),
            out=self._means_prec.view(C, D, 1),
        )
        to.matmul(
            self.means.view(C, 1, D),
            self._means_prec.view(C, D, 1),
            out=self._means_2_prec.view(C, 1, 1),
        )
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
        N, D = X.shape
        X_prec = self.X_prec[:N]

        if self.shared:
            # TODO: improve this?
            to.matmul(X.view(N, 1, D), self.precision, out=X_prec.view(N, 1, D))
            to.matmul(
                X_prec.view(N, 1, D),
                X.view(N, D, 1),
                out=pjc[:, 0].view(N, 1, 1),
            )
            pjc[:] = pjc[:, [0]]
        else:
            for c in range(self._C_act):
                to.matmul(X.view(N, 1, D), self.precision[c], out=X_prec.view(N, 1, D))
                to.matmul(
                    X_prec.view(N, 1, D),
                    X.view(N, D, 1),
                    out=pjc[:, c].view(N, 1, 1),
                )
        to.addmm(pjc, X, self._means_prec.transpose(0, 1), out=pjc)
        pjc += self._means_2_prec[None, :]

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
        X_pjc = self.X_prec[:N]

        self._prior_new += pjc.sum(dim=0)
        to.addmm(self._means_new, pjc.T, X, out=self._means_new)
        if self.shared:
            to.addmm(self._variance_new, X.T, X, out=self._variance_new)
        else:
            for c in range(self._C_act):
                to.mul(X, pjc[:, c, None], out=X_pjc)
                to.addmm(self._variance_new[c], X_pjc.T, X, out=self._variance_new[c])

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
        self.variance, self._variance_new = self._variance_new, self.variance

        self.means /= self.prior[:, None]

        if self.shared:
            self._compute_shared_variance(N)
        else:
            self._compute_full_variance()

        self.prior /= N

        self._prior_new[:] = 0.0
        self._means_new[:] = 0.0
        self._variance_new[:] = 0.0

        Models._M_step_finalize(self, N)

    def _compute_full_variance(self) -> None:
        """
        Compute full covariances.

        Parameters
        ----------
            None

        Returns
        -------
        Tensor
            covariances.
        """
        C, D = self.means.shape
        outer_means = self._variance_new

        self.variance /= self.prior[:, None, None]
        to.matmul(self.means.view(C, D, 1), self.means.view(C, 1, D), out=outer_means)
        self.variance -= outer_means

        diag_view = to.diagonal(self.variance, offset=0, dim1=1, dim2=2)
        diag_view += self.reg_covar

    def _compute_shared_variance(self, N: int) -> None:
        """
        Compute shared full covariances.

        Parameters
        ----------
        N : int
            The number of data points.

        Returns
        -------
        Tensor
            covariances.
        """
        outer_means = self._variance_new
        means_prior = self._means_new

        to.mul(self.prior[:, None], self.means, out=means_prior)
        to.matmul(means_prior.transpose(1, 0), self.means, out=outer_means)

        self.variance -= outer_means
        self.variance /= N

        diag_view = to.diagonal(self.variance)
        diag_view += self.reg_covar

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
        if add_noise:
            C, D = self._C_act, self.D
            L = (
                to.zeros((D, D), dtype=self.dtype, device=self.device)
                if self.shared
                else to.zeros((C, D, D), dtype=self.dtype, device=self.device)
            )
            to.linalg.cholesky_ex(
                self.variance, check_errors=False, out=(L, self._info)
            )
            if self._info.sum() > 0:
                print(
                    "WARNING: Cholesky decomposition of covariance failed! Generate data without not add noise"
                )
                return X

            noise = to.zeros((N, D), device=self.device, dtype=self.dtype)
            to.normal(noise, 1.0, **rng_kwargs, out=noise)
            if self.shared:
                to.addmm(X, L, noise, out=X)
            else:
                to.baddbmm(
                    X.view(N, D, 1),
                    L[hidden_states],
                    noise.view(N, D, 1),
                    out=X.view(N, D, 1),
                )
        return X

    @property
    def covariances(self) -> Tensor:
        """
        The covariance matrices.

        This method returns the covariance matrices of the model.

        Returns
        -------
        Tensor
            Tensor of shape `(C, D, D)` representing the covariance matrices of the model.

        """
        return self.variance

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

        if not self.shared:
            self.variance[overwrite] = self.variance[overwrite_with]
            self.variance = self.variance[:new_end]

            self.precision[overwrite] = self.precision[overwrite_with]
            self.precision = self.precision[:new_end]

            self._variance_new[overwrite] = self._variance_new[overwrite_with]
            self._variance_new = self._variance_new[:new_end]

            self._info[overwrite] = self._info[overwrite_with]
            self._info = self._info[:new_end]

        self._means_prec[overwrite] = self._means_prec[overwrite_with]
        self._means_prec = self._means_prec[:new_end]

        self._means_2_prec[overwrite] = self._means_2_prec[overwrite_with]
        self._means_2_prec = self._means_2_prec[:new_end]
        self._log_det[overwrite] = self._log_det[overwrite_with]
        self._log_det = self._log_det[:new_end]
