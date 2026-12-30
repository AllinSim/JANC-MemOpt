#include <cstdio>
#include "launch.h"
#include "mechanism.cuh"
#include "thermo.cuh"
#include "convection.cuh"
#include "chemistry.cuh"

extern "C" __global__ void stage_chem_rk3_thermo(const float* initial, const float* current,
                                                 const float* temperature, const float* residual,
                                                 float* out_u, float* out_t, long long cells,
                                                 int stage) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr float dt = 1e-11f;
    const float previous = temperature[cell];
    float increment[8];
    gs5(current + cell, cells, previous, dt, increment);

    const float w0 = stage == 2 ? 0.75f : 1.0f / 3.0f;
    const float w = stage == 2 ? 0.25f : 2.0f / 3.0f;
    float next[13];
#pragma unroll
    for (int k = 0; k < 13; ++k) {
        const long long i = k * cells + cell;
        const float rhs = dt * residual[i] + (k >= 5 ? increment[k - 5] : 0.0f);
        next[k] = stage == 1 ? initial[i] + rhs : w0 * initial[i] + w * (current[i] + rhs);
    }
    const float next_t = halley7(next, previous);
#pragma unroll
    for (int k = 0; k < 13; ++k) out_u[k * cells + cell] = next[k];
    out_t[cell] = next_t;
}

cudaError_t launch_convection(cudaStream_t stream, const float* u, const float* t, float* residual,
                              int nx, int ny, int nz) {
    const Grid grid{static_cast<long long>(nx) * ny * nz, nx, ny, nz};
    const dim3 blocks(nz / TILE_Z, ny / TILE_Y, nx / TILE_X);
    const dim3 threads(TILE_Z, TILE_Y, TILE_X);
    conv_residual<<<blocks, threads, 0, stream>>>(u, t, residual, grid);
    return cudaGetLastError();
}

cudaError_t launch_stage(cudaStream_t stream, const float* initial, const float* current,
                         const float* temperature, const float* residual, float* out_u,
                         float* out_t, long long cells, int stage) {
    stage_chem_rk3_thermo<<<cells / 128, 128, 0, stream>>>(initial, current, temperature, residual,
                                                           out_u, out_t, cells, stage);
    return cudaGetLastError();
}
