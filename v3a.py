import ctypes
from pathlib import Path

import jax
import numpy as np
from jax import ffi

_library = ctypes.CDLL(str(Path(__file__).resolve().with_name("v3a_cuda.so")))
for _name in ("v3a_convection", "v3a_advance"):
    ffi.register_ffi_target(_name, ffi.pycapsule(getattr(_library, _name)), platform="CUDA")


@jax.jit
def step(u, t):
    if u.ndim != 4 or u.shape[0] != 13 or t.shape != (1, *u.shape[1:]):
        raise ValueError("Expected U[13,nx,ny,nz] and T[1,nx,ny,nz]")
    if u.dtype != np.float32 or t.dtype != np.float32:
        raise TypeError("U and T must be float32")
    if any(n < 8 or n % 8 for n in u.shape[1:]):
        raise ValueError("All grid dimensions must be positive multiples of eight")

    state = jax.ShapeDtypeStruct(u.shape, u.dtype)
    temperature = jax.ShapeDtypeStruct(t.shape, t.dtype)
    convection = ffi.ffi_call("v3a_convection", state)
    initial = u
    for stage in (1, 2, 3):
        residual = convection(u, t)
        advance = ffi.ffi_call(
            "v3a_advance",
            (state, temperature),
            input_output_aliases={1: 0, 2: 1} if stage > 1 else None,
        )
        u, t = advance(initial, u, t, residual, stage=np.int32(stage))
    return u, t
