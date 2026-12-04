[![docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://emmi-docs.readthedocs.io/)
[![License: AFL-3.0](https://img.shields.io/badge/License-AFL--3.0-yellow.svg)](LICENSE)

# EMMI

**Efficient Mixture Model Implementations (EMMI)** is a [PyTorch](https://pytorch.org/) package for Expectation Maximization of mixture models. Refer to the [related publications](#related-publications) for more details. To get started, check out the [documentation](https://emmi-docs.readthedocs.io/) and explore the provided [example](#run-the-demo).

## Installation

### Requirements

Ensure the following requirements are met for installation:

- [Python 3](https://www.python.org/) (version 3.9 or higher)

Please note that the code has only been tested on Linux distributions.

### Setup

1. **Clone the Repository**

    ```bash
    git clone git@github.com:fbmix/emmi.git
    cd emmi/
    ```

2. **Install Python Packages**

    We recommend using [Anaconda](https://www.anaconda.com/) to manage the installation and create a new environment for the project:

    ```bash
    conda create -n emmi "python>=3.9,<3.15"
    conda activate emmi
    ```

    Next, install the **EMMI** package and its dependencies:

    ```bash
    pip install .
    ```

    > **NOTE:**
    > By default, this will install PyTorch with the newest version of [CUDA](https://developer.nvidia.com/cuda-toolkit). If you require an older version of CUDA, first install PyTorch with the specific version of CUDA you need, then install the **EMMI** package. For more details, refer to the [PyTorch documentation](https://pytorch.org/get-started/locally/).

## Run the Demo

After [installation](#installation), you will be able to run **EMMI**. Therefore, check out our [examples](./examples/README.md).
The demo fits different types of Gaussian mixture models (including mixtures of factor analyzers) to a [dataset of hand-written digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Final training objectives for each optimization run are reported.

## Run Tests

The integration and unit tests require additional dependencies, which can be installed with:

```bash
pip install .[test]
```

Once the dependencies are installed, run the test suite with:

```bash
pytest
```

## Types of Gaussian Mixtures

The table below provides an overview of the supported types. **Flexibility** indicates how expressive each component’s covariance structure is, while **variance** describes the corresponding variance or covariance parameterization.
The **sklearn** column shows the corresponding `covariance_type` used in scikit-learn's [GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html) class.

| `covariance_type` | `shared` | flexibility | variance                                                             | description                                                                  | [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)     |
|:-----------------:|:--------:|:-----------:|:--------------------------------------------------------------------:|------------------------------------------------------------------------------|:-----------:|
| `"isotropic"`       | `True`  |  lowest  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\sigma" title="shared scalar variance" />                                                             | all components share the same scalar variance                                | -           |
| `"isotropic"`       | `False` |  low  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\sigma_c" title="scalar variance" />                                                           | each component has its own scalar variance                                   | `spherical` |
| `"diagonal"`        | `True`  |  mid-low  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{D}" title="shared diagonal variance" />                                                     | all components share the same diagonal covariance matrix                     | -           |
| `"diagonal"`        | `False` |  mid-high  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{D}_c" title="diagonal variance" />                                                   | each component has its own diagonal covariance matrix                        | `diag`      |
| `"mfa"`             | `True`  |  high  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{\Lambda}_c\boldsymbol{\Lambda}_c^T&plus;\boldsymbol{D}" title="mixture of factor analyser (shared diagonal)" />   | each component has a low-rank + diagonal covariance matrix (shared diagonal) | -           |
| `"mfa"`             | `False` |  very high  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{\Lambda}_c\boldsymbol{\Lambda}_c^T&plus;\boldsymbol{D}_c" title="mixture of factor analyser" /> | each component has its own low-rank + diagonal covariance matrix             | -           |
| `"full"`            | `True`  |  high  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{\Sigma}" title="shared full covariance" />                                                | all components share the same general covariance matrix                      | `tied`      |
| `"full"`            | `False` |  max  | <img src="https://latex.codecogs.com/png.image?\dpi{110}\color{RoyalBlue}\boldsymbol{\Sigma}_c" title="full covariance" />                                              | each component has its own general covariance matrix                         | `full`      |

## Related Publications

If you use this work, please cite the following paper:

S. Salwig*, T. Kahlke*, F. Hirschberger, D. Forster, and J. Lücke.
"Sublinear Variational Optimization of Gaussian Mixture Models with Millions to Billions of Parameters".
*[Journal of Machine Learning Research, 27(167):1−70](https://jmlr.org/papers/v27/25-0639.html)* (2026).
*joint first authorship.

```bibtex
@article{SalwigKahlkeEtAl2026,
  author  = {Sebastian Salwig and Till Kahlke and Florian Hirschberger and Dennis Forster and J{{\"o}}rg L{{\"u}}cke},
  title   = {Sublinear Variational Optimization of Gaussian Mixture Models with Millions to Billions of Parameters},
  journal = {Journal of Machine Learning Research},
  year    = {2026},
  volume  = {27},
  number  = {167},
  pages   = {1--70},
  url     = {http://jmlr.org/papers/v27/25-0639.html}
  note    = {Sebastian Salwig and Till Kahlke share first authorship on this work.}
}
```
