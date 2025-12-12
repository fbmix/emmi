# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg 
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import contextlib
import time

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
    Profile the runtime and memory usage of functions or code snippets using the PyTorch profiler.

    This function can be used as either a decorator or a context manager to provide detailed
    profiling information, including CPU activity and memory usage.

    Parameters
    ----------
    None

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
    Converts a number into a more human readable form, e.g., 1000000 becomes 1M

    Parameters
    ----------
        num: float
            the number of bytes
        unit: str, default = ""
            display of the unit
        base: float, default = 1000.0
            value to determine the prefix, use e.g. base=1024 for bytes

    Returns
    ----------
        a string
            converted number as a string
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
    Converts a time span in seconds into a more human readable form,
    e.g., 100s becomes '1m 40s' or 5.36*1e-6s becomes '5.4µs'.

    Parameters
    ----------
        seconds: float
            the time in seconds

    Returns
    ----------
        a string
            string displaying the seconds nicely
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
