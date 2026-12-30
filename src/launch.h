#pragma once

#include <cuda_runtime_api.h>

cudaError_t launch_convection(cudaStream_t stream, const float* u, const float* t, float* residual,
                              int nx, int ny, int nz);

cudaError_t launch_stage(cudaStream_t stream, const float* initial, const float* current,
                         const float* temperature, const float* residual, float* out_u,
                         float* out_t, long long cells, int stage);
