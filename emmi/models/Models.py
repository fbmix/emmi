# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg 
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations
import torch as to
import numpy as np

import numpy.typing as npt
from abc import ABCMeta, abstractmethod
from torch import Tensor

# from torch.utils.data import DataLoader, Dataset
import time
import math
import h5py
import pandas as pd
import itertools as it
from pathlib import Path


from emmi.utils.commons import format_with_prefix, format_time, profiler
from emmi.utils.init_params import flat, afkmc2, kmeanspp, random_data


class DataLoader:
    """
    DataLoader for batching datasets.

    This class provides an iterator over the data set, dividing it into mini-batches
    of a specified size.

    Parameters
    ----------
    X : Tensor
        The input data.
    batch_size : int, optional
        The batch size. If the total size of the dataset is not a multiple of the batch size,
        the last batch will be smaller. Defaults to 1.
    device : torch.device, optional
        The device on which the computations will be performed. Defaults to CPU.
        Currently, only CPU is supported.
    """

    def __init__(
        self,
        X: Tensor,
        pjc: Tensor,
        batch_size: int = 1,
        dtype: to.dtype = to.float64,
        device: to.device = None,
    ) -> None:
        N = X.shape[0]
        C = pjc.shape[1]

        self.N = N
        self.X = X
        self.pjc = pjc
        self.pjc_gpu = (
            to.zeros(batch_size, C, dtype=dtype, device=device)
            if pjc.shape[0] == N and device.type == "cuda"
            else None
        )

        self.device = device
        batch_size = N if batch_size > N else batch_size

        self.nbatches = N // batch_size
        fit = N % batch_size == 0
        if not fit:
            self.nbatches += 1

        self.start = [n * batch_size for n in range(self.nbatches)]
        self.end = [n * batch_size for n in range(1, self.nbatches + 1)]
        if not fit:
            self.end[-1] = N

        assert len(self.start) == self.nbatches
        assert len(self.end) == self.nbatches

    def __iter__(self):
        """
        Iterate over mini-batches of data.

        Yields
        -------
        Tensor
            mini-batches of data
        int
            start index
        int
            end index
        int
            number of elements.
        """
        pjc = self.pjc
        for n in range(self.nbatches):
            batch = self.X[self.start[n] : self.end[n]]
            if self.pjc.shape[0] == self.N:
                pjc = (
                    self.pjc[self.start[n] : self.end[n]]
                    if self.device.type == "cpu"
                    else self.pjc_gpu
                )
            pjc = pjc[: self.end[n] - self.start[n]]
            yield batch.to(self.device), pjc

            if self.pjc.shape[0] == self.N:
                self.pjc[self.start[n] : self.end[n]] = pjc.to(to.device("cpu"))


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
    init_prior : Tensor or np.ndarray, optional
        Initial values for the priors of the mixture components. Defaults to None.
    init_means : Tensor or np.ndarray, optional
        Initial values for the means of the mixture components. Defaults to None.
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
    pjc : Tensor
        matrix containing log-joints or posteriors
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
        self.eps = to.tensor([to.finfo(dtype).eps], dtype=dtype, device=device)
        self.dtype = dtype
        self.device = device if device is not None else to.device("cpu")
        self._objective_correction = 0.0

        self._init = {
            param: init
            for param, init in zip(
                ["prior", "means"],
                [init_prior, init_means],
            )
            if type(init) is str
        }

        if type(init_means) in (Tensor, np.ndarray):
            init_means = (
                to.from_numpy(init_means)
                if isinstance(init_means, np.ndarray)
                else init_means
            )
            assert init_means.shape == (C, D)
            self.means = init_means.to(dtype=dtype, device=device)
        else:
            self.means = to.rand((C, D), dtype=dtype, device=device)

        if type(init_prior) in (Tensor, np.ndarray):
            init_prior = (
                to.from_numpy(init_prior)
                if isinstance(init_prior, np.ndarray)
                else init_prior
            )
            assert init_prior.shape == (C,)
            self.prior = init_prior.to(dtype=dtype, device=device)
        else:
            self.prior = to.full((C,), 1.0 / C, dtype=dtype, device=device)

        self._means_new = to.zeros((C, D), dtype=dtype, device=device)
        self._prior_new = to.zeros(C, dtype=dtype, device=device)
        self.log_prior = to.zeros(C, dtype=dtype, device=device)

        self.pjc = None
        self._dl = None
        self._lim = None
        self._temp = None

        self._log = []

    def get_memory(self, verbose: bool = False) -> None:
        """
        Calculate the memory usage of all tensors in the object.

        Parameters
        ----------
        verbose : bool, optional
            Whether to print the memory usage. Defaults to False.

        Returns
        -------
        float
            memory usage in bytes
        """
        memory = 0.0
        for name, item in self.__dict__.items():
            if isinstance(item, Tensor):
                memory += math.prod(item.shape) * item.element_size()
        if verbose:
            print(f"Memory required: {format_with_prefix(memory, 'b', base=1024)}")
        return memory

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
        pjc_device = (
            to.device("cpu") if save_pjc and batch_size is not None else self.device
        )
        _N = X.shape[0] if save_pjc else batch_size
        allocate_pjc = (
            self.pjc is None
            or self.pjc.shape != (_N, self.C)
            or self.pjc.device != pjc_device
        )
        self.pjc = (
            to.zeros(
                _N,
                self._C_act,
                dtype=self.dtype,
                device=pjc_device,
            )
            if allocate_pjc
            else self.pjc
        )
        self._dl = (
            DataLoader(X, self.pjc, batch_size, self.dtype, self.device)
            if batch_size is not None
            else None
        )
        self._lim = to.zeros(_N, 1, dtype=self.dtype, device=self.device)
        self._idx = to.zeros(_N, 1, dtype=int, device=self.device)
        self.get_memory(verbose)

    def initialize(
        self,
        X: Tensor,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        if "prior" in self._init.keys():
            assert self._init["prior"] in (
                "flat",
            ), f"Initialization method '{self._init['prior']}' for prior unknown."
            self.prior[:] = flat(self.C, dtype=self.prior.dtype, verbose=verbose)
            self._init.pop("prior")

        if "means" in self._init.keys():
            init_functions = {
                "kmeanspp": kmeanspp,
                "afkmc2": afkmc2,
                "random": random_data,
            }
            assert (
                self._init["means"] in init_functions.keys()
            ), f"Initialization method '{self._init['means']}' for means unknown."

            self.means[:] = init_functions[self._init["means"]](
                X, self.C, rng=rng, verbose=verbose
            )

            self._init.pop("means")

    @abstractmethod
    def _precompute_batch(self, X: Tensor) -> float:
        """
        Abstract method to precompute objective correction based on a btach.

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

    def _E_step_normalize(
        self, pjc: Tensor, beta: float = 1.0, return_props: bool = False
    ) -> float:
        """
        Iterates over the log-joint distributions and transforms them into posteriors.

        Parameters
        ----------
        pjc : Tensor
            log-joint distributions.

        Returns
        -------
        float
            the training objective
        """
        N = pjc.shape[0]
        lim = self._lim[:N]
        idx = self._idx[:N]

        pjc *= beta
        to.max(pjc, dim=1, keepdim=True, out=(lim, idx))
        pjc -= lim
        to.exp(pjc, out=pjc)
        sum = pjc.sum(dim=1, keepdim=True)
        pjc /= sum
        if return_props:
            return (sum * to.exp(lim)).flatten()
        to.log(sum, out=sum)
        to.add(sum, lim, out=sum)
        return sum.sum()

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

    def _M_step_finalize(self, N: int) -> None:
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

    def _P_flat(self) -> None:
        """
        Set the prior probabilities uniformly.

        Returns
        -------
        None
        """
        self.prior[:] = 1 / self._C_act

    def _precompute(
        self,
        X: Tensor,
    ) -> None:
        """
        Iterate over batches to precompute the objective correction for the E-step.

        Parameters
        ----------
        X : Tensor
            Input data.

        Returns
        -------
        None
        """
        if self._dl is None:
            self._objective_correction = self._precompute_batch(X)
        else:
            self._objective_correction = 0.0
            for batch, _ in self._dl:
                self._objective_correction += self._precompute_batch(batch)

    def _EM_step_batch(
        self,
        X: Tensor,
        pjc,
        beta: float = 1.0,
        fit: bool = True,
    ):
        self._E_step_ljs(X, pjc)
        objective = self._E_step_normalize(pjc, beta)
        if fit:
            self._M_step_update(X, pjc)
        return objective

    def EM_step(
        self,
        X: Tensor,
        beta: float = 1.0,
        fit: bool = True,
    ) -> float:
        """
        Perform one iteration of the EM algorithm.

        Parameters
        ----------
        X : Tensor
            Input data.
        fit : bool, optional
            Whether to fit the model to the input data (M-step). Defaults to True.

        Returns
        -------
        float
            The training objective.
        """
        N = X.shape[0]
        self._auxiliary()

        if self._dl is None:
            objective = self._EM_step_batch(X, self.pjc, fit=fit, beta=beta)
        else:
            objective = 0.0
            for batch, pjc in self._dl:
                objective += self._EM_step_batch(batch, pjc, fit=fit, beta=beta)
        if fit:
            self._M_step_finalize(N)
        objective += self._objective_correction
        return -objective.item() / N

    def fit(
        self,
        X: Tensor | npt.NDArray,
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
            Input data.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        batch_size : int or None, optional
            Size of mini-batches for training. Defaults to None, which uses the entire dataset.
        save_pjc : bool, optional
            Whether to save the full log-joint/posteriors matrix. Defaults to True.
        use_pretrainer : bool, optional
            Whether to use pretraining. Defaults to False.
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
        assert (
            isinstance(limit, int) or limit is None
        ), "Limit has to be an integer or None"
        assert isinstance(eps, float), "Eps has to be a float value"

        if use_pretrainer:
            self.pretrainer(
                X=X,
                eps=eps,
                limit=limit,
                batch_size=batch_size,
                rng=rng,
                verbose=verbose,
            )

        for _ in self._fit(
            X=X,
            eps=eps,
            limit=limit,
            batch_size=batch_size,
            save_pjc=save_pjc,
            rng=rng,
            verbose=verbose,
        ):
            pass
        return self.objective, self.log

    @abstractmethod
    def pretrainer(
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

    def _fit(
        self,
        X: Tensor | npt.NDArray,
        limit: int | None = 1000,
        eps: float = 1.0e-4,
        batch_size: int | None = None,
        save_pjc: bool = True,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> GeneratorExit:
        """
        This method fits the model to the input data using the EM algorithm and
        yields the result for each iteration and is internally used by the '.fit()' method.
        It can also serve as an interface for accessing the fitting process between iterations.

        Parameters
        ----------
        X : Tensor or np.ndarray
            Input data.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        batch_size : int or None, optional
            Size of mini-batches for training. Defaults to None, which uses the entire dataset.
        save_pjc : bool, optional
            Whether to save the final projection matrix. Defaults to True.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed for initialization. Defaults to None, which uses a random seed.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Yields
        -------
        self
            The object after each iteration.
        """
        assert (
            isinstance(limit, int) or limit is None
        ), "Limit has to be an integer or None"
        assert isinstance(eps, float), "Eps has to be a float value"

        X = (
            to.from_numpy(X).to(dtype=self.dtype)
            if isinstance(X, np.ndarray)
            else X.to(dtype=self.dtype)
        )
        N = X.shape[0]

        batch_size = None if batch_size is None or batch_size >= N else batch_size
        save_pjc = True if batch_size is None else save_pjc

        if batch_size is None:
            X = X.to(device=self.device)

        self._allocate(X, batch_size, save_pjc, verbose=verbose)
        self.initialize(X=X, rng=rng, verbose=verbose)
        self._precompute(X=X)

        i = 0
        while limit is None or i != limit:
            active = self.active

            tic = time.monotonic()
            self.objective = self.EM_step(
                X=X,
                fit=True,
            )
            dt = time.monotonic() - tic

            # show progress
            if verbose:
                self._message(i, dt, active)

            self._log.append(
                {
                    "i": i,
                    "active": self.active,
                    "objective": self.objective,
                    "eval": N * self._C_act,
                    "time": dt,
                }
            )

            # check for increasing lower bound
            if i > 0:
                if (
                    self.objective > self._objective_last
                    and not np.isclose(self.objective, self._objective_last)
                    and verbose
                ):
                    print(
                        f"Increasing objective (from {self._objective_last:<10.5f} to {self.objective:<10.5f})!",
                        flush=True,
                        end="\n\n",
                    )
            yield self
            # convergence criterion
            if i > 0:
                if eps is not None and self._stop(eps):
                    break

            self._objective_last = self.objective
            i += 1

        if eps > 0.0 and i == limit:
            print("Warning: Max. Iterations reached. Model did not converge.")

        self.objective = self.EM_step(X=X, fit=False)

    def _stop(self, e: float) -> bool:
        """
        Checks if the algorithm should stop based on the relative change of the training objective.

        Parameters
        ----------
        e : float
            Convergence threshold.

        Returns
        -------
        bool
            True if the relative change in the objective is less than the threshold, False otherwise.
        """
        return abs(self.objective / self._objective_last - 1) < e

    @property
    def log(self) -> pd.DataFrame:
        """
        The training history as a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            The training history.
        """
        return pd.DataFrame(self._log)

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

        indices = indices.tolist() if isinstance(indices, Tensor) else indices
        # calculates indices that need to be overwritten and which indices to overwrite them
        new_end = self._C_act - len(indices)
        if new_end < 1:
            raise RuntimeError("Refuse to remove last component!")

        overwrite = list(it.takewhile(lambda i: i < new_end, indices))
        overwrite_with = list(
            set(range(new_end, self._C_act)) - set(indices[len(overwrite) :])
        )
        self._C_act = new_end

        if self.pjc is not None:
            self.pjc[:, overwrite] = self.pjc[:, overwrite_with]
            self.pjc = self.pjc[:, :new_end].contiguous()

        if self._dl is not None:
            self._dl.pjc = self.pjc
            if self._dl.pjc_gpu is not None:
                self._dl.pjc_gpu[:, overwrite] = self._dl.pjc_gpu[:, overwrite_with]
                self._dl.pjc_gpu = self._dl.pjc_gpu[:, :new_end].contiguous()

        C_in_pos_0 = ["prior", "_prior_new", "log_prior", "means", "_means_new"]
        self.overwrite_C_in_pos_0(C_in_pos_0, overwrite, overwrite_with, new_end)

        return overwrite, overwrite_with

    def overwrite_C_in_pos_0(self, parameters, overwrite, overwrite_with, new_end):
        for name in parameters:
            parameter = self.__dict__[name]
            parameter[overwrite] = parameter[overwrite_with]
            self.__dict__[name] = parameter[:new_end]

    def overwrite_C_in_pos_1(self, parameters, overwrite, overwrite_with, new_end):
        for name in parameters:
            parameter = self.__dict__[name]
            parameter[:, overwrite] = parameter[:, overwrite_with]
            self.__dict__[name] = parameter[:, :new_end]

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
        verbose : bool, optional
            Whether to print messages. Defaults to False.

        Returns
        -------
        float
            The negative log-likelihood of the model.
        """
        X = (
            to.from_numpy(X).to(dtype=self.dtype)
            if isinstance(X, np.ndarray)
            else X.to(dtype=self.dtype)
        )
        N = X.shape[0]

        assert self.means is not None, "The Means have to be initialized!"

        batch_size = None if batch_size is None or batch_size >= N else batch_size
        save_pjc = True if batch_size is None else save_pjc

        if batch_size is None:
            X = X.to(device=self.device)

        self._allocate(X, batch_size, save_pjc, verbose=verbose)
        self._precompute(X=X)
        return self.EM_step(X=X, fit=False)

    def marginal_probabilities(
        self,
        X: Tensor,
        batch_size: int | None = None,
        save_pjc: bool = False,
        verbose: bool = False,
    ) -> Tensor:
        """
        Computes marginal probabilities p(x) for the input data `X`.

        This function calculates the marginal probabilities for each data point in `X`.

        Parameters
        ----------
        X : Tensor
            Input data.
        batch_size : int or None, optional
            Size of mini-batches for computation. If None, the entire dataset `X` is processed
            at once. Smaller batch sizes may reduce memory usage, but increase computation time.
            Defaults to None.
        save_pjc : bool
            If True, saves total `NxC` the pjc matrix on the CPU. Defaults to False.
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
        X = (
            to.from_numpy(X).to(dtype=self.dtype)
            if isinstance(X, np.ndarray)
            else X.to(dtype=self.dtype)
        )
        N = X.shape[0]
        beta = 1.0  # TODO: maybe pass as argument

        assert self.means is not None, "The Means have to be initialized!"

        batch_size = None if batch_size is None or batch_size >= N else batch_size
        save_pjc = True if batch_size is None else save_pjc

        if batch_size is None:
            X = X.to(device=self.device)

        self._allocate(X, batch_size, save_pjc, verbose=verbose)
        self._precompute(X=X)

        assert (
            self._objective_correction == 0.0
        ), "The function `marginal_probabilities()` is currently implemented only for models with an objective correction of zero."
        self._auxiliary()

        if self._dl is None:
            self._E_step_ljs(X, self.pjc)
            probabilities = self._E_step_normalize(
                self.pjc, beta=beta, return_props=True
            )
        else:
            probabilities = to.zeros(N, dtype=self.dtype)
            for i, (batch, pjc) in enumerate(self._dl):
                start, end = self._dl.start[i], self._dl.end[i]
                self._E_step_ljs(batch, pjc)
                probabilities[start:end] = self._E_step_normalize(
                    pjc, beta=beta, return_props=True
                ).cpu()
        return probabilities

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
        pass

    def _message(self, i, dt, active):
        msg = f"Iteration {i+1} \n\t"
        msg += f"Objective: {self.objective:<10.4f}\t"
        msg += f"Time: {format_time(dt)}\t"
        msg += f"Active Components: {self.active}/{self.C}\n"
        msg += (
            f"\tDiscarded {active - self.active} component(s)!\n"
            if active != self.active
            else ""
        )
        print(msg, flush=True)
