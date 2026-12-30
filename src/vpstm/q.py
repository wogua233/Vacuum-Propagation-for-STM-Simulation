"""Source-plane descriptor Q for pre-screening AVTA contrast distortion.

F, Fz, Fzz are DFT orbital values and their first two surface-normal (z)
derivatives evaluated on a horizontal source plane z_0 close to the molecule.
A, Az, Azz are the corresponding atom-centered vacuum-tail approximation (AVTA)
values and z-derivatives on the same plane.

Practical screening guideline from the 270-orbital benchmark (Figure 2, SI S3):
  - Q <  0.5: routine AVTA is generally reliable (90.8% retain NCC >= 0.90).
  - Q >= 0.5: explicit real-space vacuum propagation (VP) is recommended
              (55.4% fall below NCC = 0.90, 6x higher risk; rises further above Q = 1.0).
"""
import numpy as np

KIN = 3.80998212  # hbar^2 / (2 m_e) in eV * A^2
Q_THRESHOLD = 0.5
HARMONIC_ORDER = ("s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2_y2")


def classify_q(q_value, threshold=Q_THRESHOLD):
    """Return a practical screening recommendation for a computed Q value."""
    return "vp_recommended" if float(q_value) >= float(threshold) else "avta_acceptable"


def normalized_jet(F, Fz, Fzz, w, reg):
    """Compute mean-normalized intensity J and its first two z-derivatives on z_0."""
    I = np.einsum("n,pn->p", w, abs(F) ** 2)
    D = 2.0 * np.einsum("n,pn->p", w, (F.conj() * Fz).real)
    DD = 2.0 * np.einsum("n,pn->p", w, abs(Fz) ** 2 + (F.conj() * Fzz).real)
    mean = float(reg @ I)
    if mean <= 1e-250:
        raise ValueError("Source intensity vanishes")
    J = I / mean
    Jz = (D - (reg @ D) * J) / mean
    Jzz = (DD - (reg @ DD) * J - 2.0 * (reg @ D) * Jz) / mean
    return J, Jz, Jzz


def score(
    F,
    Fz,
    Fzz,
    A,
    Az,
    Azz,
    weights,
    region,
    energies,
    vacuum_reference,
    distance,
    length=None,
    attenuate=True,
):
    """Evaluate the dimensionless near-molecular descriptor Q (Eq. 2 of main text).

    Parameters
    ----------
    F, Fz, Fzz : array_like, shape (n_point, n_state)
        DFT orbital values and 1st/2nd z-derivatives on reference plane z_0.
    A, Az, Azz : array_like, shape (n_point, n_state)
        AVTA orbital values and 1st/2nd z-derivatives on the same points.
    weights : array_like, shape (n_state,)
        Nonnegative initial spectral weights w_n.
    region : array_like, shape (n_point,)
        Nonnegative spatial quadrature weights over sampling domain Omega
        (normalized internally to sum to 1).
    energies : array_like, shape (n_state,)
        Eigenenergies E_n in eV.
    vacuum_reference : float
        Vacuum level V_vac in eV (must exceed E_n for active states when attenuate=True).
    distance : float
        Vertical gap d = z_obs - z_0 in Angstrom (e.g., 2.75 A for z_0=3.25 A, z_obs=6.00 A).
    length : float | None
        Extrapolation length l in Angstrom; defaults to distance / 2.
    attenuate : bool
        If True, apply energy-dependent visibility factor exp[-2 d (kappa_n - kappa_min)].

    Returns
    -------
    q_value : float
    detail : dict
        Contains source/slope/curvature/residual arrays, normalized shapes,
        effective weights, length_A, region_norm, and component_rms breakdown.
    """
    if distance < 0:
        raise ValueError("Observation below the source plane")
    F = np.asarray(F)
    Fz = np.asarray(Fz)
    Fzz = np.asarray(Fzz)
    A = np.asarray(A)
    Az = np.asarray(Az)
    Azz = np.asarray(Azz)
    reg = np.asarray(region, dtype=float)
    if np.any(reg < 0) or reg.sum() <= 0:
        raise ValueError("Region weights must be nonnegative with positive sum")
    reg = reg / reg.sum()
    w = np.asarray(weights, dtype=float).copy()
    if attenuate:
        barrier = float(vacuum_reference) - np.asarray(energies, dtype=float)
        if np.any(barrier[w > 0] <= 0):
            raise ValueError("Open mode (E_n >= V_vac); scalar evanescent visibility is inapplicable")
        k = np.sqrt(np.maximum(barrier, 0.0) / KIN)
        active = w > 0
        if np.any(active):
            w *= np.exp(-2.0 * distance * (k - k[active].min()))
    J, Jz, Jzz = normalized_jet(F, Fz, Fzz, w, reg)
    K, Kz, Kzz = normalized_jet(A, Az, Azz, w, reg)
    L = distance / 2.0 if length is None else float(length)
    src = J - K
    slp = L * (Jz - Kz)
    crv = 0.5 * L * L * (Jzz - Kzz)
    residual = src + slp + crv
    j_norm = float(np.sqrt(reg @ (J ** 2)))
    val = float(np.sqrt(reg @ (residual ** 2)) / j_norm)
    component_rms = {
        name: float(np.sqrt(reg @ (arr ** 2)) / j_norm)
        for name, arr in (("source", src), ("slope", slp), ("curvature", crv), ("residual", residual))
    }
    return val, dict(
        source=src,
        slope=slp,
        curvature=crv,
        residual=residual,
        native_shape=J,
        reduced_shape=K,
        weights=w,
        region=reg,
        length_A=float(L),
        component_rms=component_rms,
    )


def evaluate_plane_derivatives(psi_3d, z_index, dz_A, mask_2d=None):
    """Extract (F, Fz, Fzz) on slice ``z_index`` from a 3D orbital grid (nz, ny, nx).

    Uses second-order central finite differences along axis 0 (z).
    Returns arrays of shape ``(n_point,)`` (flattened over ``mask_2d`` if provided,
    otherwise all ``ny * nx`` grid points).
    """
    psi = np.asarray(psi_3d)
    if psi.ndim != 3:
        raise ValueError("psi_3d must have shape (nz, ny, nx)")
    if not (1 <= z_index <= psi.shape[0] - 2):
        raise ValueError("z_index must satisfy 1 <= z_index <= nz - 2 for central differences")
    dz = float(dz_A)
    if dz <= 0:
        raise ValueError("dz_A must be positive")
    f0 = psi[z_index]
    fz = (psi[z_index + 1] - psi[z_index - 1]) / (2.0 * dz)
    fzz = (psi[z_index + 1] - 2.0 * f0 + psi[z_index - 1]) / (dz * dz)
    if mask_2d is not None:
        m = np.asarray(mask_2d, dtype=bool)
        return f0[m].ravel(), fz[m].ravel(), fzz[m].ravel()
    return f0.ravel(), fz.ravel(), fzz.ravel()


def harmonics(dr):
    """Real Cartesian spherical harmonics Y_mu and their 1st/2nd z-derivatives.

    Channel order (``HARMONIC_ORDER``):
    s, py, pz, px, dxy, dyz, dz2, dxz, dx2_y2.
    """
    R = np.linalg.norm(dr, axis=-1)
    ir = 1.0 / R
    u = dr / R[..., None]
    x, y, z = [u[..., k] for k in range(3)]
    Y = np.stack(
        [
            np.ones_like(x),
            1.7320508 * y,
            1.7320508 * z,
            1.7320508 * x,
            3.8729833 * x * y,
            3.8729833 * y * z,
            1.1180300 * (3.0 * z * z - 1.0),
            3.8729833 * x * z,
            3.8729833 / 2.0 * (x * x - y * y),
        ],
        axis=-1,
    )
    Yz = (
        np.stack(
            [
                np.zeros_like(x),
                -1.7320508 * y * z,
                1.7320508 * (1.0 - z * z),
                -1.7320508 * x * z,
                -2.0 * 3.8729833 * x * y * z,
                3.8729833 * y * (1.0 - 2.0 * z * z),
                6.0 * 1.1180300 * z * (1.0 - z * z),
                3.8729833 * x * (1.0 - 2.0 * z * z),
                -3.8729833 * z * (x * x - y * y),
            ],
            axis=-1,
        )
        * ir[..., None]
    )
    Yzz = (
        np.stack(
            [
                np.zeros_like(x),
                1.7320508 * y * (3.0 * z * z - 1.0),
                -3.0 * 1.7320508 * z * (1.0 - z * z),
                1.7320508 * x * (3.0 * z * z - 1.0),
                2.0 * 3.8729833 * x * y * (4.0 * z * z - 1.0),
                2.0 * 3.8729833 * y * z * (4.0 * z * z - 3.0),
                6.0 * 1.1180300 * (1.0 - z * z) * (1.0 - 4.0 * z * z),
                2.0 * 3.8729833 * x * z * (4.0 * z * z - 3.0),
                3.8729833 * (x * x - y * y) * (4.0 * z * z - 1.0),
            ],
            axis=-1,
        )
        * ir[..., None] ** 2
    )
    return R, z, Y, Yz, Yzz


def ansatz_jet(points, centres, C, k):
    """Evaluate analytical AVTA wavefunctions A and 1st/2nd z-derivatives Az, Azz.

    Parameters
    ----------
    points : array_like, shape (n_point, 3)
        Evaluation coordinates (x, y, z) on z_0 in Angstrom.
    centres : array_like, shape (n_atom, 3)
        Nuclear coordinates in Angstrom.
    C : array_like, shape (n_atom, 9, n_state)
        Projected atomic-orbital coefficients ordered as ``HARMONIC_ORDER``.
    k : float
        Isotropic AVTA decay constant kappa_V in Angstrom^-1
        (for tip work function Phi = 5.0 eV at V = 0 V, k ~= 1.1456 A^-1).
    """
    points = np.asarray(points, dtype=float)
    centres = np.asarray(centres, dtype=float)
    C = np.asarray(C)
    dr = points[:, None] - centres[None]
    R, z, Y, Yz, Yzz = harmonics(dr)
    decay = np.exp(-k * R)
    angular = np.einsum("pal,aln->pan", Y, C)
    dz = np.einsum("pal,aln->pan", Yz, C)
    dzz = np.einsum("pal,aln->pan", Yzz, C)
    A = np.einsum("pa,pan->pn", decay, angular)
    Az = np.einsum("pa,pan->pn", decay, dz - k * z[:, :, None] * angular)
    Azz = np.einsum(
        "pa,pan->pn",
        decay,
        dzz - 2.0 * k * z[:, :, None] * dz + (k * k * z * z - k * (1.0 - z * z) / R)[:, :, None] * angular,
    )
    return A, Az, Azz


def effective_kappas(energies, vacuum_reference, source_norm, transverse_norm, weights, cluster_tolerance_eV=1e-5):
    """One scalar normal decay per energy subspace, including transverse kinetic energy.

    Degenerate-state trace averages make the rate invariant to basis rotation
    within that energy subspace. No transverse Fourier transfer is performed.
    """
    E = np.asarray(energies)
    S = np.asarray(source_norm)
    G = np.asarray(transverse_norm)
    w = np.asarray(weights)
    order = np.argsort(E)
    q = np.zeros_like(E, float)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and E[order[stop]] - E[order[start]] <= cluster_tolerance_eV:
            stop += 1
        idx = order[start:stop]
        den = float(w[idx] @ S[idx])
        value = float(w[idx] @ G[idx]) / max(den, 1e-280)
        q[idx] = max(value, 0.0)
        start = stop
    return np.sqrt(np.maximum((vacuum_reference - E) / KIN, 0.0) + q), q
