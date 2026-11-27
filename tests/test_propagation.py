import numpy as np
from vpstm.propagation import height_slices, intensity_slices, propagate, propagate_region


def test_complex_boundary_and_height_sampling():
    potential = np.full((8, 6, 6), 5.0)
    boundary = np.ones((6, 6), dtype=complex) * (1.0 + 0.2j)
    values, meta = propagate(boundary, potential, -1.0, [0.5, 0.5, 0.5], tolerance=1e-7)
    assert values.dtype.kind == "c"
    assert np.allclose(values[0], boundary)
    assert meta["relative_residual"] < 1e-5
    sampled = height_slices(values, np.arange(8) * 0.5, [0.5, 1.0])
    assert sampled.shape == (2, 6, 6)
    intens = intensity_slices(values, np.arange(8) * 0.5, [0.5, 1.0])
    assert np.allclose(intens, np.abs(sampled) ** 2)


def test_corrugated_propagate_region_preserves_boundary():
    nz, ny, nx = 10, 6, 6
    potential = np.full((nz, ny, nx), 5.0)
    fixed = np.zeros((nz, ny, nx), dtype=bool)
    fixed[0] = True
    fixed[1, :3, :] = True  # corrugated step
    fixed[-1] = True
    known = np.zeros((nz, ny, nx), dtype=np.complex128)
    known[0] = 1.0 + 0.5j
    known[1, :3, :] = 0.6 + 0.3j

    psi, meta = propagate_region(known, fixed, potential, -0.5, [0.5, 0.5, 0.5], tolerance=1e-7)
    assert psi.dtype.kind == "c"
    assert np.allclose(psi[0], known[0])
    assert np.allclose(psi[1, :3, :], known[1, :3, :])
    assert np.allclose(psi[-1], 0.0)
    assert meta["relative_residual"] < 1e-5
    assert meta["vacuum_grid_points"] == int((~fixed[1:-1]).sum())
