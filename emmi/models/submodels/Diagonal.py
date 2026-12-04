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
from emmi.utils.utils import overwrite_C_in_pos_0, overwrite_C_in_pos_1


class Diagonal(Models):
    """
    Gaussian mixture model with isotropic or diagonal covariance parameters.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    covariance_type : {"isotropic", "diagonal"}
        Covariance parameterization. ``"diagonal"`` with ``shared=True`` uses
        one diagonal covariance for all components.
    shared : bool, optional
        Whether to share covariance parameters across components. Defaults to
        False.
    flat_prior : bool, optional
        Whether to use a flat prior for the mixture components. Defaults to False.
    init_prior : Tensor, np.ndarray or str, optional
        Initial values for the component probabilities or an initializer name.
        Defaults to ``"flat"``.
    init_means : Tensor, np.ndarray or str, optional
        Initial values for the component means or an initializer name. Defaults
        to ``"kmeanspp"``.
    init_variance : Tensor, np.ndarray or str, optional
        Initial covariance parameters or an initializer name. Defaults to
        ``"data_variance"``.
    reg_covar : float, optional
        Regularization strength for the covariance matrix. Defaults to 1e-3.
    dtype : torch.dtype, optional
        Data type of the model parameters. Defaults to torch.float64.
    device : torch.device, optional
        Device on which the model parameters should be allocated. Defaults to CUDA
        when available, otherwise CPU.

    Attributes
    ----------
    prior : Tensor
        priors of the mixture components
    means : Tensor
        mean values of the mixture components
    variance : Tensor
        Stored isotropic or diagonal covariance parameters.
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
        device = self.device
        # Class Gaussian has self.covariance_type, self._var_type is for internal use
        self._var_type = covariance_type
        self._shared = shared
        self._pi_factor = D * to.log(to.tensor([2 * math.pi], device=device))
        self.reg_covar = to.tensor(reg_covar, dtype=dtype, device=device)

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
        elif type(init_variance) is str:
            self.variance = init_variance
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

    def _allocate(self, X: Tensor, batch_size: int = None) -> None:
        """Allocate the temporary squared-data buffer for the selected batch size."""
        _N = X.shape[0] if batch_size is None else batch_size
        self._X_2 = to.zeros(_N, self.D, dtype=self.dtype, device=self.device)

    def _initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        C, D = self.C, self.D
        Models._initialize(self, X, rng=rng, verbose=verbose)

        if type(self.variance) is str:
            assert self.variance in (
                "data_variance",
                "random",
            ), f"Initialization method '{self.variance}' for variance unknown."
            kwargs = dict(
                X=X,
                C=C,
                covariance_type=self.covariance_type,
                shared=self.shared,
                verbose=verbose,
            )
            if self.variance == "data_variance":
                init_variance = data_variance(**kwargs)
            elif self.variance == "random":
                init_variance = random_variance(
                    **kwargs,
                    reg_covar=self.reg_covar,
                    rng=rng,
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
        indices_to_discard = []

        to.log(self.prior, out=self.log_prior)
        to.div(1, self.variance, out=self._prec)
        if not to.isfinite(self._prec).all():
            indices_to_discard += [to.where(to.isfinite(self._prec) == False)[0]]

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

        return indices_to_discard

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
        if self.shared:
            self._X_2_sum += X_2.sum(dim=0)
        else:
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
        self._X_2_sum[:] = 0.0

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
        self.variance[:] = variance[:, None]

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
        self._X_2_sum[:] = 0.0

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
            Tensor of shape ``(C, D, D)``.

        Notes
        -----
        Constructing full matrices may use substantial memory for large models;
        use ``variance`` directly when possible.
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
            "_means_prec",
            "_means_2_prec",
            "_log_det",
        ]
        if not self.shared:
            C_in_pos_0.append("_variance_new")
        overwrite_C_in_pos_0(
            self.__dict__, C_in_pos_0, overwrite, overwrite_with, new_end
        )
