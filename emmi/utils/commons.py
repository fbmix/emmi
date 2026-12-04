# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import contextlib
import time
import math
from torch import Tensor

from torch.profiler import profile, record_function, ProfilerActivity


@contextlib.contextmanager
def timer(msg: str = "Time taken:"):
    """
    Measure the runtime of functions or code snippets.

    This function can be used as either a decorator or a context manager to time the execution
    of code blocks, providing the elapsed time in seconds.

    Parameters
    ----------
    msg : str, optional
        Message to be printed together with the elapsed time, by default "Time taken:"

    Examples
    --------
    Using as a decorator or context manager:

    .. code-block:: python

        @timer("Function runtime:")
        def example_function():
            # function code
            pass

        with timer("Code block runtime:"):
            # code block
            pass
    """
    tic = time.monotonic()
    try:
        yield
    finally:
        toc = time.monotonic()
        print(f"{msg} {toc - tic} s")


@contextlib.contextmanager
def profiler():
    """
    Profile CPU runtime and memory for a code block with the PyTorch profiler.

    The profiler prints the ten highest self-memory entries when the block exits,
    then invokes Python's ``breakpoint()``.

    Examples
    --------
    Using as a decorator or context manager:

    .. code-block:: python

        @profiler()
        def example_function():
            # function code
            pass

        with profiler():
            # code block
            pass
    """
    try:
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
        ) as prof:
            yield
    finally:
        print(prof.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=10))
        breakpoint()


def format_with_prefix(num: float, unit: str = "", base: float = 1000.0) -> str:
    """
    Format a number using an SI-style magnitude prefix.

    Parameters
    ----------
    num : float
        Value to format.
    unit : str, optional
        Unit suffix appended to the formatted value. Defaults to an empty string.
    base : float, optional
        Scaling base used to select prefixes. Use 1024 for binary byte scaling;
        defaults to 1000.

    Returns
    -------
        str
            Formatted value with one decimal place and a magnitude prefix when
            applicable.
    """
    if abs(num) < 1:
        for prefix in ["", "m", "µ", "n", "p", "f", "a", "z", "y", "r"]:
            if abs(num) >= 1:
                return f"{num:3.1f}{prefix}{unit}"
            num *= base
        return f"{num:f}q{unit}"
    else:
        for prefix in ["", "K", "M", "G", "T", "P", "E", "Z"]:
            if abs(num) <= base:
                return f"{num:3.1f}{prefix}{unit}"
            num /= base
    return f"{num:.1f}Y{unit}"


def format_time(seconds: float) -> str:
    """
    Format a duration as days, hours, minutes, seconds, or a prefixed fraction.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
        str
            Human-readable duration. Durations below one second use a magnitude
            prefix; larger durations are shown in the largest applicable units.
    """
    s = int(seconds)
    d = s // (3600 * 24)
    h = s // 3600 % 24
    m = s % 3600 // 60
    s = s % 3600 % 60
    if d > 0:
        return f"{d:2d}d {h:2d}H"
    elif h > 0:
        return f"{h:2d}h {m:2d}m"
    elif m > 0:
        return f"{m:2d}m {s:2d}s"
    return format_with_prefix(seconds, unit="s")


def _get_memory(*args) -> None:
    """
    Prints the combined storage size all tensors in all given objects.

    Parameters
    ----------
    *args : object
        Objects whose direct attributes are inspected for tensors.

    Returns
    -------
    None
    """
    memory = 0.0
    for obj in args:
        for _, item in obj.__dict__.items():
            if isinstance(item, Tensor):
                memory += math.prod(item.shape) * item.element_size()
    print(f"Memory required: {format_with_prefix(memory, 'b', base=1024)}")
