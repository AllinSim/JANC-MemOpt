__device__ __forceinline__ float minimum(float a, float b) {
    return isnan(a) || isnan(b) ? a + b : fminf(a, b);
}

__device__ __forceinline__ float maximum(float a, float b) {
    return isnan(a) || isnan(b) ? a + b : fmaxf(a, b);
}

template <int N> __device__ __forceinline__ float polynomial(const float (&c)[N], float t) {
    float p = c[0];
#pragma unroll
    for (int i = 1; i < N; ++i) p = p * t + c[i];
    return p;
}

__device__ __forceinline__ float gas_constant(const float* y) {
    float r = 0, total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r += y[i] * gas_constants[i];
        total += y[i];
    }
    return r + (1 - total) * gas_constants[8];
}

__device__ __forceinline__ void mixture(float t, const float* y, float& cp, float& h) {
    cp = h = 0;
    float total = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const float mass = i == 8 ? 1 - total : y[i];
        if (i < 8) total += mass;
        cp += mass * polynomial(t < 1000 ? cp_cold[i] : cp_hot[i], t);
        h += mass * polynomial(t < 1000 ? enthalpy_cold[i] : enthalpy_hot[i], t);
    }
}

__device__ unsigned long long unconverged = 0;

__device__ __forceinline__ float halley7(const float* u, float guess) {
    const float rho = u[0];
    const float vx = u[1] / rho, vy = u[2] / rho, vz = u[3] / rho;
    const float energy = u[4] / rho - 0.5f * (vx * vx + vy * vy + vz * vz);
    const float invalid = __int_as_float(0x7fffffff);
    if (!isfinite(energy) || !isfinite(guess)) return invalid;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[i] = u[5 + i] / rho;
        if (!isfinite(y[i])) return invalid;
    }
    const float r = gas_constant(y);
    if (!isfinite(r) || r <= 0) return invalid;
    float t = fmaxf(guess, 100.0f);
    float lower = 50, upper = __int_as_float(0x7f800000);
    float h[6], cp[5];
    bool cold = false;
    for (int it = 0; it <= 7; ++it) {
        if (it == 0 || cold != (t < 1000)) {
            cold = t < 1000;
            for (int j = 0; j < 6; ++j) h[j] = 0;
            for (int j = 0; j < 5; ++j) cp[j] = 0;
            float total = 0;
            for (int i = 0; i < 9; ++i) {
                const float mass = i == 8 ? 1 - total : y[i];
                if (i < 8) total += mass;
                for (int j = 0; j < 6; ++j)
                    h[j] += mass * (cold ? enthalpy_cold[i][j] : enthalpy_hot[i][j]);
                for (int j = 0; j < 5; ++j) cp[j] += mass * (cold ? cp_cold[i][j] : cp_hot[i][j]);
            }
        }
        const float cv = polynomial(cp, t) - r;
        const float residual = polynomial(h, t) - r * t - energy;
        if (!isfinite(residual) || !isfinite(cv) || cv <= 0) return invalid;
        if (fabsf(residual) <= cv * (5e-4f + 5e-7f * fabsf(t)) || it == 7) break;
        if (residual > 0)
            upper = t;
        else
            lower = t;
        const float dcp = ((4 * cp[0] * t + 3 * cp[1]) * t + 2 * cp[2]) * t + cp[3];
        const float denom = 2 * cv * cv - residual * dcp;
        const float delta =
            isfinite(denom) && denom > 0.1f * cv * cv ? -2 * residual * cv / denom : -residual / cv;
        float next = t + delta;
        if (!isfinite(next) || next < lower || next > upper)
            next = isfinite(upper) ? lower + (upper - lower) * 0.5f : 2 * t;
        if (!isfinite(next) || next < 50) return invalid;
        t = next;
    }
    float capacity, heat;
    mixture(t, y, capacity, heat);
    const float cv = capacity - r;
    const float residual = heat - r * t - energy;
    if (!isfinite(residual) || !isfinite(cv) || cv <= 0 || !isfinite(capacity / cv)) return invalid;
    if (fabsf(residual) > cv * (0.01f + 2e-6f * fabsf(t)) && atomicAdd(&unconverged, 1ULL) == 0)
        printf("Halley7 residual exceeds tolerance\n");
    return t;
}
