# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

from collections.abc import Iterator

import torch as to
import numpy as np

import numpy.typing as npt
from abc import ABCMeta, abstractmethod
from torch import Tensor

import time
import pandas as pd


from emmi.utils.commons import _get_memory, format_time, profiler
from emmi.utils.utils import get_discard_indices
from emmi.utils.sanity import check_array


class EM:
    """
    Run expectation-maximization for a mixture model on a fixed dataset.

    Parameters
    ----------
    X : Tensor or np.ndarray
        Input data.
    C : int
        Number of components.
    batch_size : int, optional
        Batch size. If None or greater than the dataset size,
        batching is disabled.
    save_pjc : bool, optional
        Whether to store posterior probabilities for the complete dataset.
        When batching is disabled, they are always stored.
    dtype : torch.dtype, optional
        Data type of the model parameters.
    device : torch.device, optional
        Device on which computations are performed. Defaults to CUDA when available,
        otherwise to the input tensor's device.
    verbose : bool, optional
        Whether to display memory information.

    Attributes
    ----------
    X : Tensor
        Validated input data. When batching is disabled, it is stored on
        ``device``; otherwise, batches are moved to ``device`` as needed.
    C : int
        Initial number of mixture components.
    N : int
        Number of data in ``X``.
    dtype : torch.dtype
        Data type used for posterior and objective computations.
    device : torch.device
        Device used for computations.
    batch_size : int or None
        Number of data per batch, or ``None`` when batching is disabled.
    save_pjc : bool
        Whether posterior values are stored for the complete dataset. This is
        always ``True`` when batching is disabled.
    pjc : Tensor
        Matrix containing log-joints or posterior probabilities, with one column per
        currently active component. It contains all data when
        ``save_pjc`` is true, and only the current batch otherwise.
    objective : float
        Latest training objective, set after an iteration has been run.
    log : pandas.DataFrame
        Training history, with iteration, active-component count, objective,
        evaluation count, and elapsed time columns.
    """

    __metaclass__ = ABCMeta

    def __init__(
        self,
        X: Tensor | npt.NDArray,
        C: int,
        batch_size: int | None = None,
        save_pjc: bool = True,
        dtype: to.dtype = to.float64,
        device: to.device | None = None,
        verbose: bool = False,
    ):
        self.C = C
        self._C_act = C
        self.dtype = dtype

        self.X = check_array(X, name="X", shape=[None, None], check_C=C, dtype=dtype)
        self.N = self.X.shape[0]
        if device is None:
            device = to.device("cuda") if to.cuda.is_available() else self.X.device
        self.device = device

        if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
            raise ValueError("batch_size must be a positive integer or None")

        # Disable batching if the complete dataset fits into one batch.
        if batch_size is None or batch_size >= self.N:
            batch_size = None

        # Without batching, pjc is always stored completely.
        if batch_size is None:
            save_pjc = True

        self.batch_size = batch_size
        self.save_pjc = save_pjc

        # Move the complete dataset to the target device only when
        # batching is disabled.
        if batch_size is None:
            self.X = self.X.to(device=self.device)

        # Allocate pjc either for the complete dataset or only
        # for the current batch.
        pjc_size = self.N if save_pjc else batch_size

        pjc_device = (
            to.device("cpu") if save_pjc and batch_size is not None else self.device
        )

        self.pjc = to.zeros(
            pjc_size,
            C,
            dtype=self.dtype,
            device=pjc_device,
        )

        # Allocate temporary GPU buffer if pjc is stored on the CPU.
        self._pjc_gpu = None

        if save_pjc and batch_size is not None and self.device.type == "cuda":
            self._pjc_gpu = to.empty(
                batch_size,
                C,
                dtype=self.dtype,
                device=self.device,
            )

        self._lim = to.zeros(
            pjc_size,
            1,
            dtype=self.dtype,
            device=self.device,
        )

        self._idx = to.zeros(
            pjc_size,
            1,
            dtype=to.int64,
            device=self.device,
        )

        if verbose:
            _get_memory(self)
        self._log = []

    def _get_batch_range(self, n: int) -> tuple[int, int]:
        """Return the start and end indices of a batch."""
        if self.batch_size is None:
            return 0, self.N

        start = n * self.batch_size
        end = min(start + self.batch_size, self.N)
        return start, end

    def _iter_batches(self):
        """
        Iterate over mini-batches of data and pjc.

        Yields
        ------
        Tensor
            Mini-batch of data.
        Tensor
            Corresponding pjc values.
        """

        # No batching: return the complete dataset.
        if self.batch_size is None:
            yield self.X, self.pjc
            return

        for start in range(0, self.N, self.batch_size):
            end = min(start + self.batch_size, self.N)
            batch_size = end - start

            batch = self.X[start:end].to(self.device)

            if self.save_pjc:
                if self.device.type == "cpu":
                    pjc = self.pjc[start:end]
                else:
                    pjc = self._pjc_gpu[:batch_size]

                    pjc.copy_(
                        self.pjc[start:end],
                        non_blocking=True,
                    )

                yield batch, pjc

                # Copy updated pjc values back to CPU.
                if self.device.type == "cuda":
                    self.pjc[start:end].copy_(pjc.cpu())

            else:
                yield batch, self.pjc[:batch_size]

    def _E_step_normalize(
        self, pjc: Tensor, beta: float = 1.0, return_log_probs: bool = False
    ) -> Tensor:
        """Normalize log-joint scores in place and return their objective or log-marginals."""
        N = pjc.shape[0]
        lim = self._lim[:N]
        idx = self._idx[:N]

        pjc *= beta
        to.max(pjc, dim=1, keepdim=True, out=(lim, idx))
        pjc -= lim
        to.exp(pjc, out=pjc)
        sum = pjc.sum(dim=1, keepdim=True)
        pjc /= sum
        to.log(sum, out=sum)
        to.add(sum, lim, out=sum)
        if return_log_probs:
            return sum.flatten()
        return sum.sum()

    def _precompute(
        self,
        model,
    ) -> None:
        """Accumulate the model's objective correction over all data batches."""
        self._objective_correction = 0.0
        for batch, _ in self._iter_batches():
            self._objective_correction += model._precompute_batch(batch)

    def _E_step_batch_topk(
        self,
        X: Tensor,
        model,
        k: int,
        pjc,
        beta: float = 1.0,
    ):
        model._E_step_ljs(X, pjc)
        topk_pjc, indices = to.topk(pjc, k=k, sorted=False)
        self._E_step_normalize(topk_pjc, beta)
        return topk_pjc, indices

    def _EM_step_batch(
        self,
        X: Tensor,
        model,
        pjc,
        beta: float = 1.0,
        fit: bool = True,
    ):
        model._E_step_ljs(X, pjc)
        objective = self._E_step_normalize(pjc, beta)
        if fit:
            model._M_step_update(X, pjc)
        return objective

    def _EM_step(
        self,
        model,
        beta: float = 1.0,
        fit: bool = True,
    ) -> float:
        """
        Perform one iteration of the EM algorithm.

        Parameters
        ----------
        model : Models
            Model whose parameters are updated.
        beta : float, optional
            Inverse temperature applied to log-joint scores before posterior normalization.
            Defaults to 1.0.
        fit : bool, optional
            If true, update the model parameters after computing posteriors.
            Defaults to True.

        Returns
        -------
        float
            The training objective.
        """
        N = self.N
        indices_to_discard = model._auxiliary()
        if indices_to_discard:
            self._discard(model, indices_to_discard)

        objective = 0.0
        for batch, pjc in self._iter_batches():
            objective += self._EM_step_batch(batch, model, pjc, fit=fit, beta=beta)

        if fit:
            indices_to_discard = model._M_step_finalize(N)
            if indices_to_discard:
                self._discard(model, indices_to_discard)

        objective += self._objective_correction
        return -objective.item() / N

    def fit(
        self,
        model,
        eps: float = 1.0e-4,
        limit: int | None = 1000,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> tuple[float, pd.DataFrame]:
        """
        Fit the model to the input data.

        Parameters
        ----------
        model : Models
            The model to be fitted.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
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
        for _ in self.fit_iter(
            model=model, limit=limit, eps=eps, rng=rng, verbose=verbose
        ):
            pass
        return self.objective, self.log

    def fit_iter(
        self,
        model,
        limit: int | None = 1000,
        eps: float = 1.0e-4,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> Iterator[EM]:
        """
        This method fits the model to the input data using the EM algorithm and
        yields the result for each iteration and is internally used by the '.fit()' method.
        It can also serve as an interface for accessing the fitting process between iterations.

        Parameters
        ----------
        model : Models
            The model to be fitted.
        limit : int or None, optional
            Maximum number of iterations. None means no limit. Defaults to 1000.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed for initialization. Defaults to None.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Yields
        ------
        self
            The object after each iteration.
        """
        assert (
            isinstance(limit, int) or limit is None
        ), "Limit has to be an integer or None"
        assert limit is None or limit >= 0, "Limit has to be non-negative"
        assert isinstance(eps, float), "Eps has to be a float value"
        assert eps >= 0.0, "Eps has to be non-negative"

        model._initialize(X=self.X, rng=rng, verbose=verbose)
        model._allocate(X=self.X, batch_size=self.batch_size)
        if verbose:
            _get_memory(self, model)

        self._precompute(model=model)

        i = 0
        while limit is None or i != limit:
            active = model.active

            tic = time.monotonic()
            self.objective = self._EM_step(
                model=model,
                fit=True,
            )
            dt = time.monotonic() - tic

            # show progress
            if verbose:
                self._message(model, i, dt, active)

            self._log.append(
                {
                    "i": i,
                    "active": model.active,
                    "objective": self.objective,
                    "eval": self.N * model._C_act,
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

        self.objective = self._EM_step(model=model, fit=False)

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

    def _message(self, model, i, dt, active):
        """
        Prints a message about the current iteration, objective value, time taken, and active components.
        """
        msg = f"Iteration {i+1} \n\t"
        msg += f"Objective: {self.objective:<10.4f}\t"
        msg += f"Time: {format_time(dt)}\t"
        msg += f"Active Components: {model.active}/{model.C}\n"
        msg += (
            f"\tDiscarded {active - model.active} component(s)!\n"
            if active != model.active
            else ""
        )
        print(msg, flush=True)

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

    def _discard(self, model: Models, indices: list[Tensor]) -> None:
        """
        Remove components and shrink the corresponding posterior buffers.

        Parameters
        ----------
        model : Models
            Model from which the components are removed.
        indices : list[Tensor]
            List of component-index tensors to remove.

        Notes
        -----
        This mutates both this EM instance and ``model``.
        """
        indices = to.cat(indices).unique()
        overwrite, overwrite_with, new_end = get_discard_indices(indices, self._C_act)
        self._C_act = new_end

        if self.pjc is not None:
            self.pjc[:, overwrite] = self.pjc[:, overwrite_with]
            self.pjc = self.pjc[:, :new_end].contiguous()

        if self._pjc_gpu is not None:
            self._pjc_gpu[:, overwrite] = self._pjc_gpu[:, overwrite_with]
            self._pjc_gpu = self._pjc_gpu[:, :new_end].contiguous()

        model.discard(indices)

    def ll(self, model: Models) -> float:
        """
        Calculate the log-likelihood per data point of the model given the input data.

        Parameters
        ----------
        model : Models
            The model for which the log-likelihood is calculated.

        Returns
        -------
        float
            The log-likelihood of the model.
        """
        return -self.nll(model=model)

    def nll(self, model: Models) -> float:
        """
        Calculate the negative log-likelihood per data point of the model given the input data.

        Parameters
        ----------
        model : Models
            Initialized model to evaluate.

        Returns
        -------
        float
            The negative log-likelihood of the model.
        """
        assert model.means is not None, "The Means have to be initialized!"

        model._allocate(X=self.X, batch_size=self.batch_size)
        self._precompute(model=model)
        return self._EM_step(model=model, fit=False)

    def log_prob(self, model: Models, verbose: bool = False) -> Tensor:
        """
        Compute the log marginal data probability ``log p(x)`` for every observation.

        Parameters
        ----------
        model : Models
            Initialized model used to compute component log-joint scores.
        verbose : bool, optional
            If true, print progress or memory information where supported.
            Defaults to False.

        Returns
        -------
        log_probabilities : Tensor
            A tensor containing the computed log marginal probabilities for each instance in `X`.

        Notes
        -----
        This function is currently only implemented for models where the objective correction is zero.

        """
        beta = 1.0  # TODO: maybe pass as argument
        assert model.means is not None, "The Means have to be initialized!"

        model._allocate(X=self.X, batch_size=self.batch_size)
        self._precompute(model=model)

        assert (
            self._objective_correction == 0.0
        ), "The function `log_prob()` is currently implemented only for models with an objective correction of zero."
        model._auxiliary()

        log_probabilities = to.zeros(self.N, dtype=self.dtype)
        for i, (batch, pjc) in enumerate(self._iter_batches()):
            start, end = self._get_batch_range(i)

            model._E_step_ljs(batch, pjc)

            log_probabilities[start:end] = self._E_step_normalize(
                pjc, beta=beta, return_log_probs=True
            ).cpu()

        return log_probabilities

    def marginal_probabilities(self, model: Models, verbose: bool = False) -> Tensor:
        """
        Compute the marginal data probability ``p(x)`` for every observation.

        Parameters
        ----------
        model : Models
            Initialized model used to compute component log-joint scores.
        verbose : bool, optional
            If true, print progress or memory information where supported.
            Defaults to False.

        Returns
        -------
        probabilities : Tensor
            A tensor containing the computed marginal probabilities for each instance in `X`.

        Notes
        -----
        This function is currently only implemented for models where the objective correction is zero.

        """
        probabilities = self.log_prob(model=model, verbose=verbose)
        to.exp(probabilities, out=probabilities)
        return probabilities

    def topk_posterior(
        self, model: Models, k: int, beta: float = 1.0, verbose: bool = False
    ) -> tuple[Tensor, Tensor]:
        """
        Return normalized posterior probabilities for each observation's top-k components.

        Parameters
        ----------
        model : Models
            Initialized model used to compute component log-joint scores.
        k : int
            Number of components to return per observation. Must be between one
            and the number of active components, inclusive.
        beta : float, optional
            Scale applied to log-joint scores before normalization. Defaults to 1.0.
        verbose : bool, optional
            Whether to print messages. Defaults to False.

        Returns
        -------
        values : Tensor
            Posterior probabilities of shape ``(N, k)``.
        indices : Tensor
            Component indices corresponding to ``values``, of shape ``(N, k)``.
        """
        assert isinstance(k, int), "k has to be an integer"
        assert 0 < k <= model.active, (
            f"k has to be between 1 and the number of active components "
            f"({model.active}), but got {k}"
        )
        assert model.means is not None, "The Means have to be initialized!"

        model._allocate(X=self.X, batch_size=self.batch_size)
        self._precompute(model=model)

        model._auxiliary()

        values = to.empty((self.N, k), dtype=self.dtype, device=self.device)
        indices = to.empty((self.N, k), dtype=to.long, device=self.device)

        for n, (batch, pjc) in enumerate(self._iter_batches()):
            start, end = self._get_batch_range(n)

            values[start:end], indices[start:end] = self._E_step_batch_topk(
                batch, model, k, pjc, beta=beta
            )

        return (values, indices)
