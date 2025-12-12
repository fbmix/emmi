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

from emmi.utils.init_params import uniform, data_variance, random_variance


class MFA(Models):
    """
    Mixture of Factor Analyzer.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    H : int
        Dimensionality of the factors.
    flat_prior : bool, optional
        Whether to use a flat prior for the mixture components. Defaults to False.
    init_prior : Tensor or np.ndarray, optional
        Initial values for the priors of the mixture components. Defaults to None.
    init_means : Tensor, np.ndarray or None, optional
        Initial values for the means of the mixture components. Defaults to None.
    init_A : Tensor, np.ndarray or None, optional
        Initial values for the factor loading matrix A. Defaults to None.
    init_variance : Tensor, np.ndarray or None, optional
        Initial values for the variance of the mixture components. Defaults to None.
    shared : bool, optional
        Whether the factor loading matrix A is shared among components. Defaults to False.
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
    A : Tensor
        factor loading matrices
    pjc : Tensor
        matrix containing log-joints or posteriors
    var_type : str
        the used covariance type
    """

    def __init__(
        self,
        C: int,
        D: int,
        H: int,
        shared: bool = False,
        flat_prior: bool = False,
        init_prior: Tensor | npt.NDArray | str = "flat",
        init_means: Tensor | npt.NDArray | str = "kmeanspp",
        init_A: Tensor | npt.NDArray | str = "uniform",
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

        self.H = H
        self._pi_factor = self.D * to.log(
            to.tensor([2 * math.pi], dtype=dtype, device=device)
        )
        self.shared = shared
        self.reg_covar = to.tensor(reg_covar, dtype=dtype, device=device)

        self._init |= {"variance": init_variance} if type(init_variance) is str else {}
        self._init |= {"A": init_A} if type(init_A) is str else {}

        if type(init_A) in (Tensor, np.ndarray):
            init_A = to.from_numpy(init_A) if isinstance(init_A, np.ndarray) else init_A
            assert init_A.shape == (C, D, H)
            self.A = init_A.to(dtype=dtype, device=device)
        else:
            self.A = to.full((C, D, H), 1.0, dtype=dtype, device=device)

        if type(init_variance) in (Tensor, np.ndarray):
            self._check_variance(
                init_variance, self.covariance_type, self.shared, C, D, self.reg_covar, dtype, device
            )
        else:
            self.variance = to.full((C, D), 1.0, dtype=dtype, device=device)

        self._prec = to.zeros(C, D, dtype=dtype, device=device)
        self._means_prec = to.zeros(C, D, dtype=dtype, device=device)
        self._means_2_prec = to.zeros(C, dtype=dtype, device=device)

        self._U = to.zeros(C, D, H, dtype=dtype, device=device)
        self._V = to.zeros(C, D, H, dtype=dtype, device=device)

        self._U_reshape = to.zeros(D, C, H, dtype=dtype, device=device)
        self._V_reshape = to.zeros(D, C, H, dtype=dtype, device=device)

        self._LMat = to.zeros(C, H, H, dtype=dtype, device=device)
        self._LM = to.zeros(C, H, H, dtype=dtype, device=device)
        self._log_det = to.zeros(C, dtype=dtype, device=device)

        self._EE = to.zeros(C, H + 1, H + 1, dtype=dtype, device=device)
        self._YE = to.zeros(D, C, H + 1, dtype=dtype, device=device)
        self._AM = to.zeros(C, H + 1, D, dtype=dtype, device=device)

        self._means_U = to.zeros(1, C, H, dtype=dtype, device=device)
        self._means_V = to.zeros(1, C, H, dtype=dtype, device=device)

        self._eye = to.eye(H, dtype=dtype, device=device)

        self._X_2 = None
        self._TU = None
        self._TV = None
        self._T1 = None
        self._T2 = None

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
        C, D, H = self._C_act, self.D, self.H
        dtype, device = self.dtype, self.device

        _N = X.shape[0] if batch_size is None else batch_size

        self._X_2 = to.zeros(_N, D, dtype=dtype, device=device)

        self._TU = to.zeros(_N, C, H, dtype=dtype, device=device)
        self._TV = to.zeros(_N, C, H, dtype=dtype, device=device)

        self._T1 = to.ones(C, _N, H + 1, dtype=self.dtype, device=device)
        self._T2 = to.ones(_N, C, H + 1, dtype=self.dtype, device=device)

        Models._allocate(self, X, batch_size, save_pjc, verbose)

    def initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        C, D = self.C, self.D
        rng = np.random.default_rng(rng)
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

        if "A" in self._init:
            assert self._init["A"] in (
                "uniform",
            ), f"Initialization method '{self._init['A']}' for A unknown."
            self.A[:] = uniform(self.C, self.D, self.H, rng=rng, verbose=verbose)
            self._init.pop("A")

    def _auxiliary(self) -> None:
        """
        Perform auxiliary computations.

        Returns
        -------
        None
        """
        H = self.H

        to.log(self.prior, out=self.log_prior)
        to.div(1.0, self.variance, out=self._prec)
        if not to.isfinite(self._prec).all():
            indices = to.where(to.isfinite(self._prec) == False)[0].unique()
            self.discard(indices)

        to.mul(
            self._prec[:, :, None],
            self.A,
            out=self._U,
        )  # requires no memory

        to.matmul(self.A.transpose(1, 2), self._U, out=self._LM)  # No  memory
        self._LM += self._eye.view(1, H, H)

        try:
            to.linalg.cholesky(self._LM, out=self._LMat)
        except to._C._LinAlgError:
            indices = to.where(to.isfinite(self._LMat) == False)[0].unique()
            self.discard(indices)

        aux_CH = self._means_U.view(
            self._C_act, H
        )  # reuse self._means_U as auxiliary variable to reduce memory allocation
        aux_CD = (
            self._means_prec
        )  # reuse self._means_prec as auxiliary variable to reduce memory allocation

        to.log(to.diagonal(self._LMat, dim1=1, dim2=2), out=aux_CH)
        self._log_det[:] = aux_CH.sum(dim=1)
        self._log_det *= 2.0
        to.log(self.variance, out=aux_CD)
        self._log_det += aux_CD.sum(dim=1)

        to.cholesky_inverse(self._LMat, upper=False, out=self._LM)
        to.matmul(self._U, self._LM.transpose(1, 2), out=self._V)

        self._U_reshape[:] = self._U.transpose(0, 1)
        self._V_reshape[:] = self._V.transpose(0, 1)

        to.matmul(self.means[:, None, :], self._U, out=self._means_U.transpose(0, 1))
        to.matmul(self.means[:, None, :], self._V, out=self._means_V.transpose(0, 1))

        aux_CD = (
            self._means_prec
        )  # reuse self._means_prec as auxiliary variable to reduce memory allocation
        to.pow(self.means, 2, out=aux_CD)
        to.div(aux_CD, self.variance, out=aux_CD)
        self._means_2_prec = aux_CD.sum(dim=1)

        to.div(self.means, self.variance, out=self._means_prec)
        self._means_prec *= -2

    def _E_step_ljs(
        self, X: Tensor, pjc: Tensor, start: int | None = None, end: int | None = None
    ) -> None:
        """
        Calculates the log-joint probabilities for the E-step (for one batch).

        Parameters
        ----------
        X : Tensor
            Input data.
        pjc : Tensor
            Log-joint probabilities.
        start : int or None, optional
            Start index for the batch. Defaults to None.
        end : int or None, optional
            End index for the batch. Defaults to None.

        Returns
        -------
        None
        """
        (N, D), H = X.shape, self.H

        X_2, TU, TV = self._X_2[:N], self._TU[:N], self._TV[:N]

        to.matmul(
            X,
            self._means_prec.transpose(0, 1),
            out=pjc,
        )
        pjc += self._means_2_prec[None, :]

        to.pow(X, 2, out=X_2)
        to.addmm(pjc, X_2, self._prec.transpose(0, 1), out=pjc)

        to.matmul(
            X,
            self._U_reshape.view(D, -1),
            out=TU.view(N, -1),
        )
        TU -= self._means_U
        to.matmul(
            X,
            self._V_reshape.view(D, -1),
            out=TV.view(N, -1),
        )
        TV -= self._means_V
        TU *= TV

        to.addmv(
            pjc.view(-1),
            TU.view(-1, H),
            to.ones(H, dtype=self.dtype, device=self.device),
            alpha=-1,
            out=pjc.view(-1),
        )  # pjc -= TU.sum(dim=2)

        pjc += self._log_det[None, :]
        pjc += self._pi_factor
        pjc *= -0.5
        pjc += self.log_prior[None, :]

    def _M_step_update(self, X: Tensor, pjc: Tensor) -> None:
        """
        Perform the M-step parameter updates (partially for one batch).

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
        (N, D), H = X.shape, self.H

        aux_CD = (
            self._means_new
        )  # reuse self.means_new as auxiliary variable to reduce memory allocation

        T1, T2, TV, X_2 = self._T1[:, :N], self._T2[:N], self._TV[:N], self._X_2[:N]

        self._prior_new += to.sum(pjc, dim=0)

        # to.pow(X, 2, out=X_2) #already calculated in E-Step
        to.addmm(aux_CD, pjc.T, X_2, out=aux_CD)

        T1[:, :, :H] = TV.transpose(0, 1)
        T2[:, :, :H] = TV
        T2 *= pjc[:, :, None]

        to.baddbmm(self._EE, T2.permute(1, 2, 0), T1, out=self._EE)
        to.addmm(
            self._YE.view(D, -1),
            X.transpose(0, 1),
            T2.view(N, -1),
            out=self._YE.view(D, -1),
        )
        T1[:, :, -1] = 1.0
        T2[:, :, -1] = 1.0

        #  (C x D x H+1) @ (C x H+1 x H+1) = (C x D x H+1)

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
        H = self.H

        self.prior, self._prior_new = self._prior_new, self.prior

        if not self.shared and (self.reg_covar == 0.0) and (self.prior < (H + 2)).any():
            self.discard(to.where((self.prior) < (H + 2))[0])

        to.addcmul(
            self._EE[:, :H, :H],
            self.prior[:, None, None],
            self._LM,
            out=self._EE[:, :H, :H],
        )

        try:
            to.inverse(self._EE, out=self._EE)
        except to._C._LinAlgError:
            indices = to.where(to.isfinite(self._EE) == False)[0].unique()
            self.discard(indices)

        to.matmul(self._YE.transpose(0, 1), self._EE, out=self._AM.transpose(1, 2))

        aux_CDH = self._YE.transpose(
            0, 1
        )  # reuse self.YE as auxiliary variable to reduce memory allocation

        to.mul(
            self._AM.transpose(1, 2),
            self._YE.transpose(0, 1),
            out=aux_CDH,
        )

        aux_CD = (
            self._means_new
        )  # reuse self.prec as auxiliary variable to reduce memory allocation

        aux_CD -= aux_CDH.sum(axis=2)

        if self.shared:
            self.variance[:] = aux_CD.sum(axis=0)
            self.variance /= N
        else:
            self.variance[:] = aux_CD
            self.variance /= self.prior[:, None]

        to.maximum(self.variance, to.tensor(0.0, dtype=self.dtype), out=self.variance)
        self.means[:] = self._AM.transpose(1, 2)[:, :, -1]
        self.A[:] = self._AM.transpose(1, 2)[:, :, :H]
        to.maximum(self.variance, self.reg_covar, out=self.variance)
        self.prior /= N

        self._EE[:] = 0.0
        self._YE[:] = 0.0
        self._prior_new[:] = 0.0
        self._means_new[:] = 0.0

        Models._M_step_finalize(self, N)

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

        z = to.normal(
            mean=to.zeros(N, self.H, device=self.device, dtype=self.dtype),
            std=1.0,
            **rng_kwargs,
        )
        W = (self.A[hidden_states] @ z[:, :, None]).squeeze() + self.means[
            hidden_states
        ]
        return (
            to.normal(W, self.variance[hidden_states].sqrt(), **rng_kwargs)
            if add_noise
            else W
        )

    @property
    def covariances(self) -> Tensor:
        """
        Compute the covariance matrices of the model.

        This method returns the covariance matrices. For each component the covariance is computed as:

            .. math::
                \\Sigma_c = A_c A_c^T + D_c

        Returns
        -------
        Tensor
            Tensor of shape `(C, D, D)` representing the covariance matrices of the model.

        Notes
        -----
        - This method is intended for convenience and should only be used when the number of components `C` and the data dimensionality `D` are small to medium-sized.
        - Storing full covariance matrices can be expensive for large `C` and `D`. In this case it is recommended to directly work with `variance` and/or `A`.
        """
        covar = to.diag_embed(self.variance)
        to.baddbmm(covar, self.A, self.A.transpose(1, 2), out=covar)
        return covar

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
            "_means_prec",
            "_means_2_prec",
            "A",
            "_U",
            "_V",
            "_LMat",
            "_LM",
            "_log_det",
            "_EE",
            "_AM",
            "_prec",
            "_T1",
        ]
        if not self.shared:
            C_in_pos_0 += ["variance"]
        # U_reshape, V_reshape, YE , TV and T2 are not contiguous in memory regarding C
        C_in_pos_1 = [
            "_U_reshape",
            "_V_reshape",
            "_YE",
            "_means_U",
            "_means_V",
            "_TV",
            "_T2",
        ]
        self.overwrite_C_in_pos_0(C_in_pos_0, overwrite, overwrite_with, new_end)
        self.overwrite_C_in_pos_1(C_in_pos_1, overwrite, overwrite_with, new_end)

        # _TU has to be contiguous in memory regarding C
        self._TU[:, overwrite] = self._TU[:, overwrite_with]
        self._TU = self._TU[:, :new_end].contiguous()

    def get_num_params(self) -> int:
        """
        The number of trainable parameters.

        Returns
        -------
        int
            The total number of trainable parameters.
        """
        #  For each component the number of trainable parameters is:
        # - Mean: D
        # - Diagonal variance: D
        # - Factor loading: D*H
        # Additionally we have
        # - Priors: C-1

        C, D, H = self.A.shape
        return C * (D * (H + 2) + 1) - 1
