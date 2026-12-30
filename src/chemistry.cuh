__device__ __forceinline__ void gs5(const float* state, long long cells, float temperature,
                                    float dt, float* increment) {
    const float rho = state[0];
    const float t = maximum(temperature, 50.0f);
    float y[8], x[9], clipped[8], log_x[8], gibbs[8], total = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        y[k] = state[(5 + k) * cells] / rho;
        total += y[k];
        x[k] = rho * y[k] / scaled_masses[k];
        clipped[k] = maximum(x[k], 1e-30f);
        log_x[k] = logf(clipped[k]);
        const auto& h = t < 1000 ? gibbs_h_cold[k] : gibbs_h_hot[k];
        const auto& s = t < 1000 ? gibbs_s_cold[k] : gibbs_s_hot[k];
        gibbs[k] = polynomial(s, t) + h[4] * logf(t) - polynomial(h, t) / t;
    }
    x[8] = rho * (1 - total) / scaled_masses[8];

    float source[8] = {}, jac[8][8] = {};
#pragma unroll 1
    for (int r = 0; r < 19; ++r) {
        float collider = 0, forward_log = 0, reverse_log = 0, dg = 0;
#pragma unroll
        for (int k = 0; k < 9; ++k) collider += colliders[r][k] * x[k];
        collider = third_body[r] * collider + (1 - third_body[r]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            forward_log += reactants[r][k] * log_x[k];
            reverse_log += products[r][k] * log_x[k];
            dg += (products[r][k] - reactants[r][k]) * gibbs[k];
        }
        const float rate = prefactor[r] * powf(t, exponent[r]) * expf(-activation_temp[r] / t);
        const float forward = rate * expf(minimum(forward_log, 80.0f));
        const float eq = expf(minimum(maximum(dg, -80.0f), 80.0f));
        const float reverse = rate / (eq * powf(101325.0f / t, mole_change[r]) + 1e-30f) *
                              expf(minimum(reverse_log, 80.0f));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float nu = products[r][k] - reactants[r][k];
            source[k] += nu * collider * (forward - reverse);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                jac[k][n] += nu * (forward - reverse) * (colliders[r][n] / scaled_masses[n]) +
                             (1.0f / (scaled_masses[n] * clipped[n])) * nu * collider *
                                 (reactants[r][n] * forward - products[r][n] * reverse);
            }
        }
    }

    float inverse[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        source[k] *= scaled_masses[k];
#pragma unroll
        for (int n = 0; n < 8; ++n)
            jac[k][n] = (k == n ? 1.0f / dt : 0.0f) - jac[k][n] * scaled_masses[k];
        inverse[k] = 1.0f / (jac[k][k] + 1e-16f);
        increment[k] = source[k] * inverse[k];
    }
#pragma unroll
    for (int sweep = 0; sweep < 5; ++sweep) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dot = 0;
#pragma unroll
            for (int n = 0; n < 8; ++n) dot += jac[k][n] * increment[n];
            increment[k] = (source[k] - (dot - jac[k][k] * increment[k])) * inverse[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float change = minimum(maximum(increment[k], -1e10f), 1e10f);
        increment[k] = rho * minimum(maximum(change / rho, -y[k]), 1 - y[k]);
    }
}
