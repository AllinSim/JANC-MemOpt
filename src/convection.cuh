__device__ __forceinline__ float sign(float x) { return x > 0 ? 1.0f : (x < 0 ? -1.0f : x); }

__device__ __forceinline__ float minmod(float a, float b) {
    return sign(a) * maximum(0, minimum(a * sign(b), b * sign(a)));
}

__device__ __forceinline__ float primitive(const float* u, const float* t, long long cell,
                                           int channel, long long cells) {
    const float rho = u[cell];
    if (channel == 0) return rho;
    if (channel == 4) {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = __fdividef(u[(5 + k) * cells + cell], rho);
        return rho * gas_constant(y) * t[cell];
    }
    return __fdividef(u[channel * cells + cell], rho);
}

struct FaceState {
    float energy, sound;
};

__device__ __forceinline__ FaceState face_state(const float* q) {
    const float rho = q[0], p = q[4];
    const float r = gas_constant(q + 5);
    float cp, h;
    mixture(__fdividef(p, rho * r), q + 5, cp, h);
    const float gamma = __fdividef(cp, cp - r);
    const float speed2 = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    return {rho * h - p + 0.5f * rho * speed2, sqrtf(__fdividef(gamma * p, rho))};
}

template <int Axis>
__device__ __forceinline__ void hllc(const float* left, const float* right, float* flux) {
    const FaceState l = face_state(left), r = face_state(right);
    const float vl = left[Axis + 1], vr = right[Axis + 1];
    const float sl = minimum(vl - l.sound, vr - r.sound);
    const float sr = maximum(vl + l.sound, vr + r.sound);
    const float sm =
        __fdividef(right[4] - left[4] + left[0] * vl * (sl - vl) - right[0] * vr * (sr - vr),
                   left[0] * (sl - vl) - right[0] * (sr - vr));
    const bool use_right = (sm <= 0 && sr >= 0) || (!(sl <= 0 && sm >= 0) && !(sl >= 0));
    const bool star = (sm <= 0 && sr >= 0) || (sl <= 0 && sm >= 0);
    const float rho = use_right ? right[0] : left[0];
    const float p = use_right ? right[4] : left[4];
    const float energy = use_right ? r.energy : l.energy;
    const float vn = use_right ? vr : vl;
    const float speed = use_right ? sr : sl;
    const float mass = rho * vn;
    const float star_rho = __fdividef(rho * (speed - vn), speed - sm);
    flux[0] = mass;
    flux[4] = vn * (energy + p);
    if (star) {
        flux[0] += speed * (star_rho - rho);
        const float specific =
            __fdividef(energy, rho) + (sm - vn) * (sm + __fdividef(p, rho * (speed - vn)));
        flux[4] += speed * (star_rho * specific - energy);
    }
#pragma unroll
    for (int i = 1; i <= 3; ++i) {
        const float v = use_right ? right[i] : left[i];
        flux[i] = i == Axis + 1 ? rho * (vn * vn) + p : rho * vn * v;
        if (star) flux[i] += speed * (star_rho * (i == Axis + 1 ? sm : v) - rho * v);
    }
#pragma unroll
    for (int i = 5; i < 13; ++i) {
        const float y = use_right ? right[i] : left[i];
        flux[i] = mass * y;
        if (star) flux[i] += speed * (star_rho * y - rho * y);
    }
}

constexpr int TILE_X = 4, TILE_Y = 4, TILE_Z = 8;
constexpr int TILE_LANES = TILE_X * TILE_Y * TILE_Z;

struct Grid {
    long long cells;
    int nx, ny, nz;
};

template <int Axis>
__device__ __forceinline__ long long periodic_index(int x, int y, int z, int offset,
                                                    const Grid& grid) {
    int coordinate = Axis == 0 ? x : Axis == 1 ? y : z;
    int extent = Axis == 0 ? grid.nx : Axis == 1 ? grid.ny : grid.nz;
    coordinate += offset;
    if (coordinate < 0) coordinate += extent;
    if (coordinate >= extent) coordinate -= extent;
    if constexpr (Axis == 0) x = coordinate;
    if constexpr (Axis == 1) y = coordinate;
    if constexpr (Axis == 2) z = coordinate;
    return (static_cast<long long>(x) * grid.ny + y) * grid.nz + z;
}

template <int Axis>
__device__ __forceinline__ void flux_at(const float* u, const float* t, int x, int y, int z,
                                        int offset, const Grid& grid, float* flux) {
    const long long c = periodic_index<Axis>(x, y, z, offset, grid);
    const long long p = periodic_index<Axis>(x, y, z, offset + 1, grid);
    const long long minus = periodic_index<Axis>(x, y, z, offset - 1, grid);
    const long long plus2 = periodic_index<Axis>(x, y, z, offset + 2, grid);
    float left[13], right[13];
#pragma unroll
    for (int v = 0; v < 13; ++v) {
        const float l = primitive(u, t, c, v, grid.cells);
        const float r = primitive(u, t, p, v, grid.cells);
        const float m = primitive(u, t, minus, v, grid.cells);
        const float p2 = primitive(u, t, plus2, v, grid.cells);
        const float lm = l - m, lp = r - l, rp = p2 - r;
        left[v] = l + 0.25f * ((2.0f / 3.0f) * minmod(lm, lp) + (4.0f / 3.0f) * minmod(lp, lm));
        right[v] = r - 0.25f * ((2.0f / 3.0f) * minmod(rp, lp) + (4.0f / 3.0f) * minmod(lp, rp));
    }
    hllc<Axis>(left, right, flux);
}

template <int Axis>
__device__ __forceinline__ void accumulate(const float* u, const float* t, int x, int y, int z,
                                           int lane, const Grid& grid, float* scratch,
                                           float* residual) {
    float high[13], low[13];
    flux_at<Axis>(u, t, x, y, z, 0, grid, high);
    const int coordinate = Axis == 0 ? threadIdx.z : Axis == 1 ? threadIdx.y : threadIdx.x;
    constexpr int stride = Axis == 0 ? TILE_Y * TILE_Z : Axis == 1 ? TILE_Z : 1;
#pragma unroll
    for (int c = 0; c < 13; ++c) scratch[c * TILE_LANES + lane] = high[c];
    __syncthreads();
    if (coordinate == 0) {
        flux_at<Axis>(u, t, x, y, z, -1, grid, low);
    } else {
#pragma unroll
        for (int c = 0; c < 13; ++c) low[c] = scratch[c * TILE_LANES + lane - stride];
    }
#pragma unroll
    for (int c = 0; c < 13; ++c) {
        const float delta = scratch[c * TILE_LANES + lane] - low[c];
        const float directional = delta / 3e-5f;
        if constexpr (Axis == 0)
            residual[c] = directional;
        else
            residual[c] += directional;
    }
    __syncthreads();
}

extern "C" __global__ void conv_residual(const float* u, const float* t, float* out, Grid grid) {
    const int x = blockIdx.z * TILE_X + threadIdx.z;
    const int y = blockIdx.y * TILE_Y + threadIdx.y;
    const int z = blockIdx.x * TILE_Z + threadIdx.x;
    const int lane = (threadIdx.z * TILE_Y + threadIdx.y) * TILE_Z + threadIdx.x;
    __shared__ float scratch[13 * TILE_LANES];
    float divergence[13];
    accumulate<0>(u, t, x, y, z, lane, grid, scratch, divergence);
    accumulate<1>(u, t, x, y, z, lane, grid, scratch, divergence);
    accumulate<2>(u, t, x, y, z, lane, grid, scratch, divergence);
    const long long cell = (static_cast<long long>(x) * grid.ny + y) * grid.nz + z;
#pragma unroll
    for (int c = 0; c < 13; ++c) out[c * grid.cells + cell] = -divergence[c];
}
