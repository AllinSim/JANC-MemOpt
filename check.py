from pathlib import Path

import jax
import numpy as np

from v3a import step


def check():
    data = np.loadtxt(Path(__file__).with_name("reference.csv"), delimiter=",", dtype=np.float32)
    x, y, z = np.indices((8, 16, 24))
    phase = (x + 2 * y + 3 * z) % 8
    initial, expected = (table.T[:, phase] for table in np.split(data, 2))
    u, t = jax.device_put((initial[:13], initial[13:]))
    next_u, next_t = step(u, t)
    actual = np.concatenate((next_u, next_t))
    np.testing.assert_array_equal(u, initial[:13])
    np.testing.assert_array_equal(t, initial[13:])
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7, equal_nan=False)
    print("V3a regression passed")


if __name__ == "__main__":
    check()
