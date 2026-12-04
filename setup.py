# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0

# pip install .
# pip install -e .
from setuptools import setup, find_packages

setup(
    name="emmi",
    version="1.0",
    packages=find_packages(),
    zip_safe=False,
    install_requires=[
        "cuda-python",
        "torch>=2.3.0",  # +cu118",
        "numpy",
        "scikit-learn",
        "pandas",
        "h5py",
    ],
    extras_require={
        "test": ["pytest"],
    },
)
