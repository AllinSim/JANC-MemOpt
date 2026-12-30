JAX_INCLUDE := $(shell python -c "from jax import ffi; print(ffi.include_dir())")

v3a_cuda.so: src/kernels.cu src/ffi.cc src/launch.h $(wildcard src/*.cuh)
	nvcc -O3 -std=c++17 -arch=native --fmad=false -Xcompiler=-fPIC -shared -I"$(JAX_INCLUDE)" src/kernels.cu src/ffi.cc -o $@
