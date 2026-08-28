# OperatorSpreadingLMG

<!-- [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21337091-blue.svg)](https://doi.org/10.5281/zenodo.21337091) -->

OperatorSpreadingLMG is the software used for the numerical computations presented in the article:

> <i>Non-ergodic operator-growth dynamics in fully-connected quantum spin models</i>, De Ro, N., Piroli, L., and Lerose, A. (2026). [[preprint](https://arxiv.org/abs/)]

**Please cite this article if you use (a part of) this software for a publication.**

In this work, we study the dynamics of operators in (periodically kicked) spin models with full permutation invariance. We focus on the paradigmatic fully-connected quantum Ising model, also known as the Lipkin-Meshkov-Glick (LMG) model, and show that its operator dynamics can be mapped onto an effective problem of interacting bosons. As observed in previous studies, we find rapid growth of operator complexity, a phenomenon commonly associated with quantum many-body chaos and information scrambling. We address the complementary question of ergodicity of long-time operator dynamics. Exploiting the effective bosonic mapping and the resulting reduction in the dimensionality of the operator space, we perform a detailed analysis of the time evolution of the full counting statistics of operator support size (Pauli weight probability distribution) for large systems and long times. By analyzing the Ruelle-Pollicott spectrum of a truncated operator propagator, we provide evidence for an approximately conserved operator with finite average support.

&nbsp;

<p float="left">
  <img src="https://github.com/nicolasdero/OperatorSpreadingLMG/blob/main/probability_animation.gif?raw=true" height="400" />
</p>

&nbsp;

## General information

OperatorSpreadingLMG provides Python classes implementing the numerical tools required to study operator dynamics in spin models with full permutation invariance. The three classes are implemented in the [`OperatorSpreadingToolbox`](./OperatorSpreadingToolbox) folder. Some functions and methods rely on the [QuSpin](https://github.com/QuSpin/QuSpin) package, which makes certain structures and operations more convenient to work with.

The first class, `OpGrowthHilbert`, is defined in the Python module [`OpGrowthHilbert.py`](./OperatorSpreadingToolbox/OpGrowthHilbert.py) and contains tools for evolving operators in the full Hilbert space of general spin models with full permutation invariance. Further optimization of this class may be possible, although this was not a priority for the present study.

The class `OpGrowthOTSS` is defined in [`OpGrowthOTSS.py`](./OperatorSpreadingToolbox/OpGrowthOTSS.py) and serves as the main class of this project. It contains the methods used to analyze operator dynamics in the Operatorial Totally Symmetric Subspace (OTSS). The methods for computing the numerical dynamics have been optimized to the best of our knowledge. 

Finally, the class `OpGrowthClassical` is defined in [`OpGrowthClassical.py`](./OperatorSpreadingToolbox/OpGrowthClassical.py) and provides tools for analyzing the dynamics of the classical map for states.

Most examples and numerical simulations are provided in the [`project notebook`](./project_notebook.ipynb), which guides the user through the main results presented in this study. This notebook is intended as a pedagogical guide to using the codebase and partially reproducing key findings, rather than an exact replication of the original paper. It can be evaluated in a reasonable amount of time.

The repository has the following structure:

```text
OperatorSpreadingLMG/
├── OperatorSpreadingToolbox/    Python source
├── project_notebook.ipynb       Main project notebook 
├── animation_notebook.ipynb     Animation notebook
├── environment.yml              Conda environment
├── probability_animation.gif    Animation for the README file
├── LICENSE
└── README.md
```

## Installation

To install the software, first clone the repository using the method of your choice. For example, using HTTPS:

    git clone https://github.com/nicolasdero/OperatorSpreadingLMG.git
    cd OperatorSpreadingLMG

Then create the Conda environment:

    conda env create -f environment.yml

## macOS

QuSpin requires the OpenMP runtime library on macOS. If you encounter an error such as 

    Library not loaded: .../libomp/lib/libomp.dylib
    
install `libomp` using Homebrew:

    brew install libomp

On Apple Silicon Macs, make sure you are using the Apple Silicon version of Homebrew (typically installed under `/opt/homebrew`). To verify the processor architecture from the Terminal, use the command:

    uname -m

which should return `arm64` on an Apple Silicon Mac. For more information about `OpenMP` and `QuSpin`, visit the corresponding [QuSpin documentation](https://quspin.github.io/QuSpin/tutorials/parallelization.html).

## Running the notebooks

After installation, activate the environment and start `jupyter-notebook`:

    conda activate OperatorSpreadingLMG
    jupyter-notebook

You can then run the [`project notebook`](./project_notebook.ipynb).

## Tested environment

The code has been tested with Python 3.12.14 on macOS 26.5.1.

## Contributing

Any comments, suggestions, or feedback are welcome. Please feel free to reach out with any questions or remarks regarding the code, or to raise an issue.

## License

This project is distributed under the [MIT License](./LICENSE).
