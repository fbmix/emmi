# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import h5py
import numpy as np
import torch as to
from pathlib import Path

import emmi

# all parameter are expected to be tensors
_all_parameter_names = [
    "prior",
    "means",
    "variance",
    "A",
]
_all_attribute_names = ["covariance_type", "distance", "shared"]


def save_params(
    model,
    path: str | Path = "model.h5",
    verbose: bool = False,
) -> None:
    """
    Save supported model parameters and metadata to an HDF5 file.

    Parameters
    ----------
    model :
        Model whose tensor parameters and supported metadata are saved.
    path : str or Path, optional
        Destination path. The suffix is replaced with ``.h5``. Defaults to
        ``"model.h5"``.
    overwrite : bool, optional
        Whether to overwrite an existing file. Otherwise an unused numbered
        filename is selected. Defaults to False.
    verbose : bool, optional
        Whether to print verbose messages. Defaults to False.

    Returns
    -------
    None
    """
    path = Path(path).with_suffix(".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path

    # model parameters
    params = {}
    for param_name in _all_parameter_names:
        if hasattr(model, param_name):
            params[param_name] = getattr(model, param_name).detach().cpu().numpy()

    # class name and other meta data
    model_name = type(model).__name__
    attributes = {"model": model_name}
    for attribute_name in _all_attribute_names:
        if hasattr(model, attribute_name):
            attributes[attribute_name] = getattr(model, attribute_name)

    # adjust shape of variance for GMMs
    covariance_type = attributes.get("covariance_type", None)
    if attributes.get("shared", False) and covariance_type in ("diagonal", "mfa"):
        params["variance"] = params["variance"][0, :]
    if covariance_type in ("isotropic",):
        params["variance"] = (
            np.array([params["variance"][0, 0]])
            if attributes.get("shared", False)
            else params["variance"][:, 0]
        )
    if covariance_type in ("diagonaltied", "mfatied"):
        params["variance"] = params["variance"][0, :]

    # save as h5
    with h5py.File(file, "w") as f:
        for key, value in params.items():
            f.create_dataset(key, data=value, compression="gzip")
        for key, value in attributes.items():
            f.attrs[key] = str(value)

    if verbose:
        print(f"Model parameters are stored in '{file}'", flush=True)


def load_params(
    path: str | Path = "model.h5",
    C: int | slice | list[int] = slice(None),
    verbose: bool = False,
    **kwargs,
):
    """
    Load model parameters from an HDF5 file and construct a model.

    By default, the model is loaded to the CPU. To use a different device, specify the device
    as a keyword argument.

    Parameters
    ----------
    path : str or Path, optional
        Path to the file containing the model parameters. Defaults to "model.h5".
    C : int, slice or List[int], optional
        Component index, slice, or list of component indices to load. An
        integer selects one component. Defaults to all components.
    verbose : bool, optional
        Whether to print verbose messages. Defaults to False.
    **kwargs
        Additional keyword arguments passed to the model constructor. These can
        include options such as ``device`` and ``dtype``.

    Returns
    -------
    Models
        Constructed model containing the selected saved parameters. This
        loader has primarily been tested with Gaussian models.
    """
    path = Path(path)
    if isinstance(C, int):
        C = [C]

    params = {}
    with h5py.File(path, "r") as f:
        # class name and other meta data
        attributes = {}
        for key in f.attrs.keys():
            attributes[f"{key}"] = f.attrs[key]

        # model parameters
        keys = (key for key in f.keys() if key in _all_parameter_names)
        shared_attribute = f.attrs.get("shared", False)
        shared = (
            shared_attribute
            if isinstance(shared_attribute, (bool, np.bool_))
            else str(shared_attribute).lower() == "true"
        )
        for key in keys:
            if (key == "variance" and shared) or f[key].shape == (1,):
                params[f"init_{key}"] = f[key][()]
            else:
                params[f"init_{key}"] = f[key][C]

    model_name = attributes.pop("model", "Gaussian")
    if "shared" in attributes:
        attributes["shared"] = shared
    # use mfa as default model for now
    if model_name == "Gaussian" and "covariance_type" not in attributes:
        attributes["covariance_type"] = "mfa"

    Model = getattr(emmi, model_name)

    params["init_prior"] /= params["init_prior"].sum()  # fix prior

    mask = params["init_prior"] != 0.0
    if not mask.all():
        for key, item in params.items():
            if item.shape != (1,) and not (
                key == "init_variance" and attributes.get("shared", False)
            ):
                params[key] = item[mask]

    C, D = params["init_means"].shape  # all models have means (so far)
    params |= {"C": C, "D": D}

    if "init_A" in params:
        params["H"] = params["init_A"].shape[2]

    params |= attributes
    params |= kwargs
    model = Model(**params)

    if verbose:
        print(
            f"Model parameters of '{model_name}' successfully loaded from '{path}'",
            flush=True,
        )

        if not mask.all():
            print(
                f"Found zero(s) in priors. Discarded {mask.shape[0] - C} component(s)!",
                flush=True,
            )
    return model
