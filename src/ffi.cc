#include <cstdint>

#include "launch.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Field = ffi::BufferR4<ffi::F32>;
using Output = ffi::Result<Field>;

static bool compatible(Field field, Field state, int channels) {
    const auto dims = field.dimensions();
    const auto shape = state.dimensions();
    return dims[0] == channels && dims[1] == shape[1] && dims[2] == shape[2] && dims[3] == shape[3];
}

static bool valid_grid(Field state) {
    const auto d = state.dimensions();
    if (d[0] != 13 || d[1] > 4 * 65535 || d[2] > 4 * 65535 || d[3] > INT32_MAX) return false;
    for (int i = 1; i <= 3; ++i)
        if (d[i] < 8 || d[i] % 8) return false;
    return d[1] * d[2] <= (128LL * INT32_MAX) / d[3];
}

static bool overlaps(Field a, Field b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.typed_data());
    const auto y = reinterpret_cast<std::uintptr_t>(b.typed_data());
    return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

static ffi::Error check(cudaError_t error) {
    if (error != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(error));
    return ffi::Error::Success();
}

static ffi::Error convection(cudaStream_t stream, Field u, Field t, Output residual) {
    if (!valid_grid(u) || !compatible(t, u, 1) || !compatible(*residual, u, 13) ||
        overlaps(*residual, u) || overlaps(*residual, t))
        return ffi::Error::InvalidArgument("Invalid convection buffers");
    const auto dims = u.dimensions();
    return check(launch_convection(stream, u.typed_data(), t.typed_data(), residual->typed_data(),
                                   dims[1], dims[2], dims[3]));
}

static ffi::Error advance(cudaStream_t stream, Field initial, Field u, Field t, Field residual,
                          Output next_u, Output next_t, std::int32_t stage) {
    if (stage < 1 || stage > 3 || !valid_grid(u) || !compatible(initial, u, 13) ||
        !compatible(t, u, 1) || !compatible(residual, u, 13) || !compatible(*next_u, u, 13) ||
        !compatible(*next_t, u, 1))
        return ffi::Error::InvalidArgument("Invalid RK stage or field shape");
    if (overlaps(*next_u, initial) || overlaps(*next_t, initial) || overlaps(*next_u, residual) ||
        overlaps(*next_t, residual) || overlaps(*next_u, *next_t) || overlaps(*next_u, t) ||
        overlaps(*next_t, u))
        return ffi::Error::InvalidArgument("RK output overlaps a protected field");
    if (stage == 1) {
        if (overlaps(*next_u, u) || overlaps(*next_t, t))
            return ffi::Error::InvalidArgument("Stage one requires separate outputs");
    } else if (next_u->typed_data() != u.typed_data() || next_t->typed_data() != t.typed_data()) {
        return ffi::Error::InvalidArgument("Stages two and three require in-place updates");
    }
    return check(launch_stage(stream, initial.typed_data(), u.typed_data(), t.typed_data(),
                              residual.typed_data(), next_u->typed_data(), next_t->typed_data(),
                              t.element_count(), stage));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(v3a_convection, convection,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Field>()
                                  .Arg<Field>()
                                  .Ret<Field>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(v3a_advance, advance,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Field>()
                                  .Arg<Field>()
                                  .Arg<Field>()
                                  .Arg<Field>()
                                  .Ret<Field>()
                                  .Ret<Field>()
                                  .Attr<std::int32_t>("stage"));
