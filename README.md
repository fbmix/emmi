# EMMI

**Efficient Mixture Model Implementations (EMMI)** is a [PyTorch](https://pytorch.org/) package for Expectation Maximization of mixture models. Refer to the [related publications](#related-publications) for more details. To get started, check out the documentation (**TODO**) and explore the provided [example](#run-the-demo).

## Installation

### Requirements

Ensure the following requirements are met for installation:

- [Python 3](https://www.python.org/) (version 3.9 or higher)

Please note that the code has only been tested on Linux distributions.

### Setup

1. **Clone the Repository**

    ```bash
    git clone git@gitlab.uni-oldenburg.de:ml-oldb/expectation-maximization-for-mixture-models/full-em.git emmi
    cd emmi/
    ```

2. **Install Python Packages**

    We recommend using [Anaconda](https://www.anaconda.com/) to manage the installation and create a new environment for the project:

    ```bash
    conda create -n emmi python=3.9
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
The demo script fits various mixture models to a [dataset of digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and reports the final training objectives of the trained models.

## Related Publications

TODO
