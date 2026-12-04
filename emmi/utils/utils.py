# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

from torch import Tensor
import itertools as it


def overwrite_C_in_pos_0(dict, parameters, overwrite, overwrite_with, new_end):
    """Replace removed component entries and resize parameters along axis zero."""
    for name in parameters:
        parameter = dict[name]
        parameter[overwrite] = parameter[overwrite_with]
        dict[name] = parameter[:new_end]


def overwrite_C_in_pos_1(dict, parameters, overwrite, overwrite_with, new_end):
    """Replace removed component entries and resize parameters along axis one."""
    for name in parameters:
        parameter = dict[name]
        parameter[:, overwrite] = parameter[:, overwrite_with]
        dict[name] = parameter[:, :new_end]


def get_discard_indices(
    indices: list | Tensor,
    C_act: int,
) -> tuple[list[int], list[int], int]:
    """Return component-remapping indices and the new active component count.

    Raises ``RuntimeError`` if removing the requested indices would leave no
    active component.
    """
    indices = indices.tolist() if isinstance(indices, Tensor) else indices
    new_end = C_act - len(indices)

    if new_end < 1:
        raise RuntimeError("Refuse to remove last component!")

    overwrite = list(it.takewhile(lambda i: i < new_end, indices))
    overwrite_with = list(set(range(new_end, C_act)) - set(indices[len(overwrite) :]))

    return overwrite, overwrite_with, new_end
