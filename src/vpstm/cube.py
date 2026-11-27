"""Lightweight Gaussian/CP2K Cube I/O and VP input-assembly helpers."""
from pathlib import Path
import numpy as np
from .fields import ANG_TO_BOHR, EV_TO_HA

BOHR_TO_ANG = 1.0 / ANG_TO_BOHR
HA_TO_EV = 1.0 / EV_TO_HA

# Default nonlocal GTH pseudopotential projector exclusion radii (cutoff 1e-6, Angstrom)
DEFAULT_GTH_EXCLUSION_RADII_A = {
    1: 0.00,   # H
    6: 0.84,   # C
    7: 0.71,   # N
    8: 0.65,   # O
    16: 1.15,  # S
    35: 1.79,  # Br
    79: 1.99,  # Au
}


def read_cube(path):
    """Read an orthogonal Gaussian/CP2K .cube file into Angstrom coordinates and a (nz, ny, nx) array.

    Note: CP2K Cube files store values in (x, y, z) C-order (z fastest); this reader
    transposes to (nz, ny, nx) to match ``vpstm.propagation`` conventions.
    Values are returned in native Cube units (e.g., Hartree for potentials,
    bohr^-3 for electron density, bohr^-3/2 for orbitals).
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        comment1 = f.readline().strip()
        comment2 = f.readline().strip()
        tok = f.readline().split()
        natoms = int(tok[0])
        origin_bohr = np.array([float(tok[1]), float(tok[2]), float(tok[3])], dtype=float)

        counts = []
        voxels_bohr = []
        for _ in range(3):
            t = f.readline().split()
            n_i = int(t[0])
            vec = np.array([float(t[1]), float(t[2]), float(t[3])], dtype=float)
            # Negative n_i in Cube specification means units are Angstrom instead of Bohr
            if n_i < 0:
                n_i = abs(n_i)
                vec = vec * ANG_TO_BOHR
            counts.append(n_i)
            voxels_bohr.append(vec)
        nx, ny, nz = counts
        voxels_bohr = np.array(voxels_bohr, dtype=float)
        if not np.allclose(voxels_bohr - np.diag(np.diag(voxels_bohr)), 0.0, atol=1e-6):
            raise ValueError(f"Non-orthogonal Cube grid in {path} is not supported by read_cube().")

        atoms = []
        for _ in range(abs(natoms)):
            t = f.readline().split()
            z_num = int(t[0])
            pos_A = np.array([float(t[2]), float(t[3]), float(t[4])], dtype=float) * BOHR_TO_ANG
            atoms.append((z_num, pos_A))

        raw = np.fromstring(f.read(), sep=" ", dtype=float)

    expected = nx * ny * nz
    if raw.size != expected:
        raise ValueError(f"Cube {path} has {raw.size} values, expected {expected} ({nx}x{ny}x{nz}).")

    # Cube order is (nx, ny, nz) -> transpose to (nz, ny, nx)
    data_zyx = raw.reshape((nx, ny, nz)).transpose(2, 1, 0).copy()
    origin_A = origin_bohr * BOHR_TO_ANG
    dx_A, dy_A, dz_A = np.diag(voxels_bohr) * BOHR_TO_ANG
    spacing_A = np.array([dz_A, dy_A, dx_A], dtype=float)
    z_grid_A = origin_A[2] + np.arange(nz, dtype=float) * dz_A

    return {
        "comment": f"{comment1} | {comment2}".strip(" |"),
        "atoms": atoms,
        "origin_A": origin_A,
        "spacing_A": spacing_A,  # (dz, dy, dx) in Angstrom
        "z_grid_A": z_grid_A,
        "data": data_zyx,        # shape (nz, ny, nx)
    }


def assemble_total_potential_eV(hartree_cube, xc_cube, local_pp_cube=None, units="hartree"):
    """Assemble total local effective potential U_eff (in eV) from matched CP2K Cube files.

    Parameters
    ----------
    hartree_cube : str | Path
        Hartree potential Cube (e.g., CP2K ``V_HARTREE_CUBE``).
    xc_cube : str | Path
        Local exchange-correlation potential Cube (e.g., CP2K ``NATIVE_XC_CUBE``).
    local_pp_cube : str | Path | None
        Optional local pseudopotential / external potential Cube if exported separately.
        Note that CP2K's ``V_HARTREE_CUBE`` already combines electrostatic Hartree and
        local GTH core potentials in GPW calculations; only pass ``local_pp_cube`` if
        your code exports them separately.
    units : {"hartree", "eV"}
        Units of the input Cube files (CP2K default is ``"hartree"``).

    Returns
    -------
    potential_eV : np.ndarray, shape (nz, ny, nx)
    spacing_A : np.ndarray, shape (3,)  # (dz, dy, dx)
    z_grid_A : np.ndarray, shape (nz,)
    """
    h = read_cube(hartree_cube)
    xc = read_cube(xc_cube)
    if h["data"].shape != xc["data"].shape:
        raise ValueError(f"Grid shape mismatch: Hartree {h['data'].shape} vs XC {xc['data'].shape}")
    if not np.allclose(h["spacing_A"], xc["spacing_A"], atol=1e-5):
        raise ValueError("Grid spacing mismatch between Hartree and XC Cube files.")
    total = h["data"] + xc["data"]
    if local_pp_cube is not None:
        pp = read_cube(local_pp_cube)
        if pp["data"].shape != total.shape:
            raise ValueError(f"Grid shape mismatch: local_pp {pp['data'].shape} vs {total.shape}")
        total = total + pp["data"]
    if units.lower() == "hartree":
        total = total * HA_TO_EV
    elif units.lower() != "ev":
        raise ValueError(f"Unsupported units {units!r}; use 'hartree' or 'eV'.")
    return total, h["spacing_A"], h["z_grid_A"]


def build_source_mask(
    density_bohr3,
    origin_A,
    spacing_A,
    rho_threshold=0.01,
    atoms=None,
    exclusion_radii_A=None,
    fill_below=True,
):
    """Build a 3D boolean source mask for corrugated-boundary VP (``propagate_region``).

    Marks points inside the electron-density contour ``density >= rho_threshold`` unioned
    with spherical exclusion zones around nuclei (enclosing nonlocal GTH projectors),
    and optionally fills all grid points below the upper source envelope (``fill_below=True``)
    so the upper envelope defines the corrugated Dirichlet boundary ``z_0(x, y)``.
    Both bottom (``z[0]``) and top (``z[-1]``) faces are marked fixed as required by
    ``propagate_region``.
    """
    rho = np.asarray(density_bohr3, dtype=float)
    if rho.ndim != 3:
        raise ValueError("density_bohr3 must have shape (nz, ny, nx)")
    nz, ny, nx = rho.shape
    dz, dy, dx = np.asarray(spacing_A, dtype=float)
    ox, oy, oz = np.asarray(origin_A, dtype=float)

    mask = rho >= float(rho_threshold)
    if atoms:
        radii = dict(DEFAULT_GTH_EXCLUSION_RADII_A)
        if exclusion_radii_A:
            radii.update(exclusion_radii_A)
        z = oz + np.arange(nz) * dz
        y = oy + np.arange(ny) * dy
        x = ox + np.arange(nx) * dx
        lx, ly = nx * dx, ny * dy
        for z_num, pos in atoms:
            r_cut = float(radii.get(z_num, 0.0))
            if r_cut <= 0.0:
                continue
            dx_arr = x - pos[0]
            dx_arr -= lx * np.round(dx_arr / lx)
            dy_arr = y - pos[1]
            dy_arr -= ly * np.round(dy_arr / ly)
            dz_arr = z - pos[2]
            dist2 = dz_arr[:, None, None] ** 2 + dy_arr[None, :, None] ** 2 + dx_arr[None, None, :] ** 2
            mask |= dist2 <= r_cut ** 2

    if fill_below:
        # Fill everything below the highest source voxel at each (y, x) column
        has_src = mask.any(axis=0)
        # Highest True index along z
        top_idx = (nz - 1) - np.argmax(mask[::-1], axis=0)
        z_idx = np.arange(nz)[:, None, None]
        mask = np.where(has_src[None, :, :], z_idx <= top_idx[None, :, :], False)

    mask[0, :, :] = True
    mask[-1, :, :] = True
    return mask
