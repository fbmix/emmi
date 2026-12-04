# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations
import torch as to
import numpy as np

import numpy.typing as npt
from abc import ABCMeta, abstractmethod
from torch import Tensor

import warnings
import pandas as pd

from emmi.utils.init_params import flat, afkmc2, kmeanspp, random_data
from emmi.utils.utils import get_discard_indices, overwrite_C_in_pos_0
from emmi.utils.sanity import check_array

from ..em.EM import EM


class Models:
    """
    Base class for mixture models.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    flat_prior : bool, optional
        Whether to use a flat prior for the mixture components. Defaults to False.
    init_prior : Tensor, np.ndarray or str, optional
        Initial component probabilities, or an initializer name. Defaults to
        ``"flat"``.
    init_means : Tensor, np.ndarray or str, optional
        Initial component means, or an initializer name. Defaults to
        ``"kmeanspp"``.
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
    active : int
        Number of components that have not been discarded.
    """

    __metaclass__ = ABCMeta

    def __init__(
        self,
        C: int,
        D: int,
        flat_prior: bool = False,
        init_prior: Tensor | npt.NDArray | str = "flat",
        init_means: Tensor | npt.NDArray | str = "kmeanspp",
        dtype: to.dtype = to.float64,
        device: to.device = None,
    ):
        self.C = C
        self._C_act = C
        self.D = D
        self.flat_prior = flat_prior
        if device is None:
            device = to.device("cuda" if to.cuda.is_available() else "cpu")
        self.device = device
        self.eps = to.tensor([to.finfo(dtype).eps], dtype=dtype, device=device)
        self.dtype = dtype

        if type(init_means) in (Tensor, np.ndarray):
            init_means = check_array(
                init_means, name="init_means", shape=(C, D), dtype=self.dtype
            )
            self.means = init_means.to(dtype=dtype, device=device)
        elif type(init_means) is str:
            self.means = init_means
        else:
            self.means = to.rand((C, D), dtype=dtype, device=device)

        if type(init_prior) in (Tensor, np.ndarray):
            init_prior = check_array(
                init_prior, name="init_prior", shape=(C,), dtype=self.dtype
            )
            self.prior = init_prior.to(dtype=dtype, device=device)
        elif type(init_prior) is str:
            self.prior = init_prior
        else:
            self.prior = to.full((C,), 1.0 / C, dtype=dtype, device=device)

        self._means_new = to.zeros((C, D), dtype=dtype, device=device)
        self._prior_new = to.zeros(C, dtype=dtype, device=device)
        self.log_prior = to.zeros(C, dtype=dtype, device=device)

        self.em = None

    def _allocate(self, X: Tensor, batch_size: int = None) -> None:
        """Allocate subclass-specific buffers for the data or batch size."""
        pass

    def _initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        if type(self.prior) is str:
            assert self.prior in (
                "flat",
            ), f"Initialization method '{self.prior}' for prior unknown."
            self.prior = flat(self.C, dtype=self.dtype, verbose=verbose).to(
                device=self.device
            )

        if type(self.means) is str:
            init_functions = {
                "kmeanspp": kmeanspp,
                "afkmc2": afkmc2,
                "random": random_data,
            }
            assert (
                self.means in init_functions.keys()
            ), f"Initialization method '{self.means}' for means unknown."

            self.means = init_functions[self.means](
                X, self.C, rng=rng, verbose=verbose
            ).to(dtype=self.dtype, device=self.device)

    @abstractmethod
    def _precompute_batch(self, X: Tensor) -> float:
        """
        Abstract method to precompute objective correction based on a batch.

        Parameters
        ----------
        X : Tensor
            The input data.

        Returns
        -------
        0.0
        """
        return 0.0

    @abstractmethod
    def _auxiliary(self) -> None:
        """
        Abstract method to perform auxiliary computations.

        Returns
        -------
        None
        """
        pass

    @abstractmethod
    def _E_step_ljs(self, X: Tensor) -> None:
        """
        Abstract method to calculate log-joint probabilities in the E-step.

        Parameters
        ----------
        X : Tensor
            Input data.

        Returns
        -------
        None
        """
        pass

    @abstractmethod
    def _M_step_update(self, X: Tensor) -> None:
        """
        Abstract method for the M-step of the EM algorithm.

        This method is responsible for updating the model parameters based on the posteriors.

        Parameters
        ----------
        X : Tensor
            Input data.

        Returns
        -------
        None
        """
        pass

    def _M_step_finalize(self, N: int, indices_to_discard: list = []) -> None:
        """
        Finalize the M-step of the EM algorithm.

        This method is responsible for finalizing the M-step of the EM algorithm,
        performing additional operations based on the number of data points.

        Parameters
        ----------
        N : int
            The number of data points.

        Returns
        -------
        None
        """
        if self.flat_prior:
            self._P_flat()
        return indices_to_discard

    def _P_flat(self) -> None:
        """
        Set the prior probabilities uniformly.

        Returns
        -------
        None
        """
        self.prior[:] = 1 / self._C_act

    def fit(
        self,
        X: Tensor | npt.NDArray,
        em=None,
        eps: float = 1.0e-4,
        limit: int | None = 1000,
        batch_size: int | None = None,
        save_pjc: bool = True,
        use_pretrainer: bool = False,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> tuple[float, pd.DataFrame]:
        """
        Fit the model to the input data.

        Parameters
        ----------
        X : Tensor or np.ndarray
            Input data.a
        em : EM or None, optional
            EM instance to use. If omitted, a compatible stored instance is
            reused or a new one is created.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        rng : np.random.Generator, int or None, optional
            Generator or seed for initialization. Defaults to None.
        batch_size : int or None, optional
            Size of mini-batches for training. Defaults to None, which uses the entire dataset.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        use_pretrainer : bool, optional
            Whether to initialize the model using an isotropic pretraining fit.
            Defaults to False.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed for initialization. Defaults to None, which uses a random seed.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Returns
        -------
        objective : float
            the final objective value.
        log : pd.DataFrame
            a DataFrame with training history.
        """
        if em is None and self.em is not None:
            warnings.warn(
                "An existing EM instance is being reused. If you are fitting on a new dataset, set self.em = None first.",
                UserWarning,
                stacklevel=2,
            )
        self.em = em or self.em
        self.em = (
            None if self.em is not None and self.em._C_act != self._C_act else self.em
        )

        if use_pretrainer:
            self._pretrainer(
                X=X,
                eps=eps,
                limit=limit,
                batch_size=batch_size,
                rng=rng,
                verbose=verbose,
            )
        if self.em is None:
            self.em = EM(
                X=X,
                C=self._C_act,
                batch_size=batch_size,
                save_pjc=save_pjc,
                dtype=self.dtype,
                device=self.device,
            )
        return self.em.fit(model=self, eps=eps, limit=limit, rng=rng, verbose=verbose)

    @abstractmethod
    def _pretrainer(
        self,
        X: Tensor,
        eps: float = 1.0e-4,
        limit: int | None = 1000,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Abstract method to pretrain the model.

        Parameters
        ----------
        X : Tensor
            Input data.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Returns
        -------
        None
        """
        pass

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

        overwrite, overwrite_with, new_end = get_discard_indices(indices, self._C_act)
        self._C_act = new_end

        C_in_pos_0 = ["prior", "_prior_new", "log_prior", "means", "_means_new"]
        overwrite_C_in_pos_0(
            self.__dict__, C_in_pos_0, overwrite, overwrite_with, new_end
        )
        return overwrite, overwrite_with

    @property
    def active(self) -> int:
        """
        The number of active components.

        Returns
        -------
        int
            The number of active components.
        """
        return self._C_act

    def ll(
        self,
        X: Tensor,
        batch_size: int | None = None,
        save_pjc: bool = True,
        verbose: bool = False,
    ) -> float:
        """
        Calculate the log-likelihood per data point of the model given the input data.

        Parameters
        ----------
        X : Tensor
            Input data.
        batch_size : int or None, optional
            Size of mini-batches for computation. Defaults to None.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        verbose : bool, optional
            Whether to print messages. Defaults to False.

        Returns
        -------
        float
            The log-likelihood of the model.
        """
        return -self.nll(X=X, batch_size=batch_size, save_pjc=save_pjc, verbose=verbose)

    def nll(
        self,
        X: Tensor,
        batch_size: int | None = None,
        save_pjc: bool = True,
        verbose: bool = False,
    ) -> float:
        """
        Calculate the negative log-likelihood per data point of the model given the input data.

        Parameters
        ----------
        X : Tensor
            Input data.
        batch_size : int or None, optional
            Size of mini-batches for computation. Defaults to None.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        verbose : bool, optional
            Whether to print messages. Defaults to False.

        Returns
        -------
        float
            The negative log-likelihood of the model.
        """
        em = EM(
            X=X,
            C=self._C_act,
            batch_size=batch_size,
            save_pjc=save_pjc,
            dtype=self.dtype,
            device=self.device,
        )
        return em.nll(model=self)

    def log_prob(
        self,
        X: Tensor,
        batch_size: int | None = None,
        save_pjc: bool = False,
        verbose: bool = False,
    ) -> Tensor:
        """
        Compute the log marginal data probability ``log p(x)`` for each observation.

        Parameters
        ----------
        X : Tensor
            Input data.
        batch_size : int or None, optional
            Size of mini-batches for computation. If None, the entire dataset `X` is processed
            at once. Smaller batch sizes may reduce memory usage, but increase computation time.
            Defaults to None.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        verbose : bool
            If True, enables verbose output. Defaults to False.

        Returns
        -------
        log_probabilities : Tensor
            A tensor containing the computed log marginal probabilities for each instance in `X`.

        Notes
        -----
        This function is currently only implemented for models where the objective correction is zero.

        """
        em = EM(
            X=X,
            C=self._C_act,
            batch_size=batch_size,
            save_pjc=save_pjc,
            dtype=self.dtype,
            device=self.device,
        )
        return em.log_prob(model=self, verbose=verbose)

    def marginal_probabilities(
        self,
        X: Tensor,
        batch_size: int | None = None,
        save_pjc: bool = False,
        verbose: bool = False,
    ) -> Tensor:
        """
        Compute the marginal data probability ``p(x)`` for each observation.

        Parameters
        ----------
        X : Tensor
            Input data.
        batch_size : int or None, optional
            Size of mini-batches for computation. If None, the entire dataset `X` is processed
            at once. Smaller batch sizes may reduce memory usage, but increase computation time.
            Defaults to None.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        verbose : bool
            If True, enables verbose output. Defaults to False.

        Returns
        -------
        probabilities : Tensor
            A tensor containing the computed marginal probabilities for each instance in `X`.

        Notes
        -----
        This function is currently only implemented for models where the objective correction is zero.

        """
        em = EM(
            X=X,
            C=self._C_act,
            batch_size=batch_size,
            save_pjc=save_pjc,
            dtype=self.dtype,
            device=self.device,
        )
        return em.marginal_probabilities(model=self, verbose=verbose)

    def topk_posterior(
        self,
        X: Tensor,
        k: int,
        beta: float = 1.0,
        batch_size: int | None = None,
        save_pjc: bool = False,
        verbose: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """
        Compute normalized posterior probabilities for the top-k components.

        Parameters
        ----------
        X : Tensor
            Input data.
        k : int
            Number of components to return per observation.
        beta : float, optional
            Inverse temperature applied to log-joint scores before normalization. Defaults to 1.0.
        batch_size : int or None, optional
            Size of mini-batches for computation. Defaults to None.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        verbose : bool, optional
            Whether to print messages. Defaults to False.

        Returns
        -------
        values : Tensor
            Posterior probabilities with shape ``(N, k)``.
        indices : Tensor
            Corresponding component indices with shape ``(N, k)``.
        """
        em = EM(
            X=X,
            C=self._C_act,
            batch_size=batch_size,
            save_pjc=save_pjc,
            dtype=self.dtype,
            device=self.device,
        )
        return em.topk_posterior(model=self, k=k, beta=beta, verbose=verbose)

    @abstractmethod
    def generate_data(
        self, N: int, C: int = None, add_noise: bool = True, seed: int = None
    ) -> Tensor:
        """
        Abstract method to generate synthetic data using the model.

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
        pass
