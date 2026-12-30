
# JANC V3a

[English](README.md) | [简体中文](README.zh-CN.md)

JANC V3a is a compact CUDA/JAX implementation of a three-dimensional reacting Euler solver. It advances a 9-species, 19-step hydrogen-air mechanism on one NVIDIA GPU through two CUDA kernels per TVD-RK3 stage.

The repository contains the V3a source implementation and the GPU memory-efficiency analysis skill used to derive lower bounds, measure capacity and throughput, and document the optimization path.

## Highlights

- MUSCL reconstruction with a minmod limiter
- HLLC face fluxes and periodic indexing
- Point-implicit GS5 chemistry with five Gauss-Seidel sweeps
- NASA7 thermodynamics and Halley temperature inversion
- Three-stage TVD-RK3 time integration
- JAX FFI entry points backed by native CUDA kernels
- In-place stage-state reuse after the stencil kernel completes
- A regression check against the archived FP32 reference output

## Repository layout

~~~text
.
├── src/
│   ├── convection.cuh
│   ├── chemistry.cuh
│   ├── thermo.cuh
│   ├── mechanism.cuh
│   ├── kernels.cu
│   ├── ffi.cc
│   └── launch.h
├── v3a.py
├── check.py
├── reference.csv
├── Makefile
├── README.md
├── README.zh-CN.md
└── skills/
    └── gpu-memory-efficiency-analyzer/
~~~

## Requirements

- Linux x86-64
- NVIDIA GPU with a compatible driver
- CUDA Toolkit 12.x with nvcc on PATH
- CUDA-compatible C++17 compiler
- GNU Make
- Python 3.11
- JAX, jaxlib and jax-cuda12-plugin 0.6.2
- NumPy 1.26.4

The Makefile targets the local GPU with arch=native and disables FMA contraction with --fmad=false. Rebuild with make -B after changing the GPU architecture or the JAX environment.

## Build and regression check

Run the following commands from the repository root on the target GPU host:

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "jax[cuda12]==0.6.2" "numpy==1.26.4"
make
python check.py
~~~

A successful check prints:

~~~text
V3a regression passed
~~~

The check advances an 8 x 16 x 24 periodic grid by one complete step, verifies that the input arrays remain unchanged, and compares all 14 output fields against reference.csv with rtol 2e-5 and atol 2e-7.

## Python API

The public entry point is step(u, t).

- u has shape (13, nx, ny, nz)
- t has shape (1, nx, ny, nz)
- both arrays use float32
- every spatial dimension is a positive multiple of eight
- only interior cells are supplied
- periodic indexing is applied inside the CUDA kernels

The function returns the updated conserved variables and temperature. The source fixes the numerical scheme, grid spacing and time step. It does not adapt the time step for new initial conditions.

## Kernel sequence

Each TVD-RK3 stage launches two kernels.

1. conv_residual performs periodic neighbor reads, MUSCL reconstruction, HLLC flux evaluation and flux divergence.
2. stage_chem_rk3_thermo performs the local GS5 chemistry solve, RK weighted update and NASA7 plus Halley temperature inversion.

The first stage preserves the initial state and writes a separate intermediate state. Stages two and three reuse that state in place after the convection kernel has finished reading neighboring cells. The only full-grid work array between the two kernels is the 13-channel convective residual.

## Paper source

The skill uses manuscript/elsarticle_submission/main_5p_2col.tex as its authoritative paper source.

## Memory-efficiency skill

The skill is available at:

~~~text
skills/gpu-memory-efficiency-analyzer/
~~~

Its landing documentation is:

~~~text
skills/gpu-memory-efficiency-analyzer/README.md
~~~

The skill follows the latest JANC memory-efficiency paper, derives module and full-step lower bounds, runs capacity and Roofline measurements, and documents the V0 to V3a optimization path.

## Reproducibility notes

The embedded mechanism and thermodynamic coefficients are part of this repository. No external JANC checkout or reaction database is required to build the V3a example.

The repository is intended for private research use. Generated shared objects and object files are ignored by .gitignore and should not be committed.
