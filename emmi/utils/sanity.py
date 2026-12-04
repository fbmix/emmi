# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0
from __future__ import annotations
import numpy as np
import numpy.typing as npt

import torch as to
from torch import Tensor

REAL_DTYPES = (
    to.uint8,
    to.int8,
    to.int16,
    to.int32,
    to.int64,
    to.float16,
    to.float32,
    to.float64,
    to.bfloat16,
)


def check_array(
    array: Tensor | npt.NDArray,
    shape: tuple[int | None, ...] | None = None,
    check_C: int | None = None,
    dtype: to.dtype | None = None,
    name: str = "X",
) -> Tensor:
    """
    Validates input data and converts it to a PyTorch tensor.

    Ensures that the input is a valid NumPy array or PyTorch tensor
    containing finite real numeric values. Optionally checks the expected
    shape and the minimum size of the first dimension.

    Parameters
    ----------
    array : Tensor or npt.NDArray
        Input data of arbitrary dimensionality.
    shape : tuple[int | None, ...] or None, optional
        Expected shape of the input. Dimensions specified as ``None``
        are not checked. If ``None``, no shape validation is performed.
    check_C : int or None, optional
        Minimum required size of the first dimension.
        If ``None``, no minimum size check is performed.
        Defaults to ``None``.
    dtype : torch.dtype or None, optional
        Desired data type of the output tensor. If ``None``,
        the original data type is preserved.
    name : str, optional
        Name of the input data, used in error messages.
        Defaults to ``"X"``.

    Returns
    -------
    Tensor
        Validated input data as a PyTorch tensor with the requested
        data type. Existing tensors retain their original device.
    """

    if not isinstance(array, (np.ndarray, Tensor)):
        raise TypeError(f"{name} must be a NumPy array or PyTorch tensor")

    # Convert NumPy array to tensor.
    if isinstance(array, np.ndarray):
        array = to.from_numpy(array)

    if array.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")

    if array.dtype not in REAL_DTYPES:
        raise TypeError(f"{name} must contain real numeric values")

    if not to.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")

    # Check shape.
    if shape is not None:
        if array.ndim != len(shape):
            raise ValueError(
                f"Invalid number of dimensions for {name}: "
                f"expected {len(shape)}, got {array.ndim}"
            )

        for i, (x, s) in enumerate(zip(array.shape, shape)):
            if s is not None and x != s:
                raise ValueError(
                    f"Invalid shape for {name} at dimension {i}: "
                    f"expected {s}, got {x}"
                )

    # Check minimum size of the first dimension.
    if check_C:
        if array.shape[0] < check_C:
            raise ValueError(
                f"Invalid size for {name} at dimension 0: "
                f"expected at least {check_C}, got {array.shape[0]}"
            )

    dtype = dtype or array.dtype
    return array.to(dtype=dtype)
