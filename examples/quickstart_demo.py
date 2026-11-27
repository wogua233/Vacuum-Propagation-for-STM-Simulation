"""1-minute runnable quickstart demo for vpstm (Q screening + real-space VP).

Generates self-contained synthetic data under ``examples/demo_data/`` so users can
immediately test both the Python API and CLI configs:
  1. Low-Q case (AVTA closely matches near-molecular orbital -> Q <= 0.74)
  2. High-Q case (near-molecular amplitude & decay-slope mismatch -> Q > 0.74)
  3. Real-space vacuum propagation (planar ``vp`` and corrugated ``vp_region``)

Run:
    python examples/quickstart_demo.py
    vpstm examples/q_config.yaml
    vpstm examples/vp_config.yaml
    vpstm examples/vp_region_config.yaml
"""
import argparse
from pathlib import Path
import numpy as np
import vpstm

DEMO_DIR = Path(__file__).resolve().parent / "demo_data"


def build_demo_data(out_dir: Path = DEMO_DIR):
    """Create ready-to-run synthetic Q and VP input files in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Synthetic Q-screening dataset (two-atom p_z molecular orbital on z_0 = 3.25 A) ---
    # Two heavy atoms at (-1.2, 0, 0) and (+1.2, 0, 0) A
    centres = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=float)
    gx = np.linspace(-2.5, 2.5, 21)
    gy = np.linspace(-1.5, 1.5, 13)
    XX, YY = np.meshgrid(gx, gy)
    z0 = 3.25
    points = np.column_stack([XX.ravel(), YY.ravel(), np.full(XX.size, z0)])

    # Equal-weight heavy-atom sampling domain Omega (1.0 A disks around atom 0 and atom 1)
    d0 = np.hypot(points[:, 0] - centres[0, 0], points[:, 1] - centres[0, 1]) <= 1.0
    d1 = np.hypot(points[:, 0] - centres[1, 0], points[:, 1] - centres[1, 1]) <= 1.0
    region = np.zeros(len(points), dtype=float)
    region[d0] += 0.5 / max(d0.sum(), 1)
    region[d1] += 0.5 / max(d1.sum(), 1)

    # AVTA coefficients in HARMONIC_ORDER: index 2 is p_z
    C_avta = np.zeros((2, 9, 1), dtype=float)
    C_avta[0, 2, 0] = 1.0    # +p_z on atom 0
    C_avta[1, 2, 0] = -1.0   # -p_z on atom 1
    kappa_avta = 1.1456  # Phi_tip = 5.0 eV at V = 0 V (in A^-1)
    A, Az, Azz = vpstm.ansatz_jet(points, centres, C_avta, k=kappa_avta)

    # (a) Low-Q "DFT" orbital: nearly matches AVTA
    C_low = C_avta.copy()
    C_low[1, 2, 0] = -0.95
    F_low, Fz_low, Fzz_low = vpstm.ansatz_jet(points, centres, C_low, k=1.12)

    # (b) High-Q "DFT" orbital: similar pattern on z_0, but distinct decay rates across the two sites
    C0 = np.zeros((2, 9, 1))
    C0[0, 2, 0] = 1.0
    C1 = np.zeros((2, 9, 1))
    C1[1, 2, 0] = -0.05
    F0, Fz0, Fzz0 = vpstm.ansatz_jet(points, centres, C0, k=1.60)
    F1, Fz1, Fzz1 = vpstm.ansatz_jet(points, centres, C1, k=0.70)
    F_high, Fz_high, Fzz_high = F0 + F1, Fz0 + Fz1, Fzz0 + Fzz1

    weights = np.array([1.0], dtype=float)
    energies = np.array([-0.15], dtype=float)

    np.savez_compressed(
        out_dir / "source_jet_low_q.npz",
        F=F_low, Fz=Fz_low, Fzz=Fzz_low,
        A=A, Az=Az, Azz=Azz,
        weights=weights, region=region, energies=energies,
    )
    # Default source_jet.npz uses the high-Q case to illustrate a VP-recommended flag
    np.savez_compressed(
        out_dir / "source_jet.npz",
        F=F_high, Fz=Fz_high, Fzz=Fzz_high,
        A=A, Az=Az, Azz=Azz,
        weights=weights, region=region, energies=energies,
    )

    # --- 2. Synthetic 3D VP grid (periodic xy, z from 2.0 to 12.0 A) ---
    dz = dy = dx = 0.25
    nz, ny, nx = 41, 24, 24
    z_grid = 2.0 + np.arange(nz) * dz
    y_grid = (np.arange(ny) - ny / 2.0) * dy
    x_grid = (np.arange(nx) - nx / 2.0) * dx
    Y2, X2 = np.meshgrid(y_grid, x_grid, indexing="ij")

    # Anti-phase two-lobe source wavefunction (signed!)
    boundary = (
        np.exp(-((X2 + 1.2) ** 2 + Y2 ** 2) / (2 * 0.55 ** 2))
        - 0.75 * np.exp(-((X2 - 1.2) ** 2 + Y2 ** 2) / (2 * 0.90 ** 2))
    ).astype(np.complex128)

    # Smoothly varying vacuum barrier approaching 5.0 eV
    Z3 = z_grid[:, None, None]
    potential_eV = 5.0 - 0.8 * np.exp(-0.5 * (Z3 - 2.0)) * np.ones((1, ny, nx))

    # Corrugated source boundary for mode: vp_region
    z_surface = 2.5 + 0.5 * np.exp(-(X2 ** 2 + Y2 ** 2) / (2 * 1.2 ** 2))
    fixed = Z3 <= z_surface[None, :, :]
    fixed[0, :, :] = True
    fixed[-1, :, :] = True
    known = boundary[None, :, :] * np.exp(-1.1 * np.maximum(Z3 - 2.0, 0.0))

    np.save(out_dir / "boundary.npy", boundary)
    np.save(out_dir / "known.npy", known)
    np.save(out_dir / "fixed.npy", fixed)
    np.save(out_dir / "total_potential_eV.npy", potential_eV)
    np.save(out_dir / "z_grid_A.npy", z_grid)
    return out_dir


def main():
    p = argparse.ArgumentParser(description="Prepare and run the vpstm 1-minute quickstart demo.")
    p.add_argument("--prepare-only", action="store_true", help="Only write examples/demo_data/* without solving.")
    args = p.parse_args()

    out_dir = build_demo_data()
    print(f"[1/3] Synthetic demo inputs written to: {out_dir}")
    if args.prepare_only:
        return

    print("\n[2/3] Running Q pre-screening (threshold Q = 0.74):")
    for label, fname in [("Low-Q example ", "source_jet_low_q.npz"), ("High-Q example", "source_jet.npz")]:
        d = np.load(out_dir / fname)
        q_val, detail = vpstm.q_score(
            d["F"], d["Fz"], d["Fzz"], d["A"], d["Az"], d["Azz"],
            d["weights"], d["region"], d["energies"],
            vacuum_reference=5.0, distance=2.75, length=1.375,
        )
        rec = vpstm.classify_q(q_val)
        c = detail["component_rms"]
        print(
            f"  {label}: Q = {q_val:.3f} -> {rec} "
            f"(source={c['source']:.3f}, slope={c['slope']:.3f}, curvature={c['curvature']:.3f})"
        )

    print("\n[3/3] Running real-space VP propagation:")
    try:
        b = np.load(out_dir / "boundary.npy")
        u = np.load(out_dir / "total_potential_eV.npy")
        z = np.load(out_dir / "z_grid_A.npy")
        psi, meta = vpstm.propagate(b, u, energy_eV=-0.15, spacing_A=[0.25, 0.25, 0.25], tolerance=1e-8)
        maps = vpstm.intensity_slices(psi, z, [4.0, 6.0, 8.0])
        print(
            f"  Planar VP converged in {meta['iterations']} iterations "
            f"(res={meta['relative_residual']:.2e}), output maps shape={maps.shape}"
        )

        known = np.load(out_dir / "known.npy")
        fixed = np.load(out_dir / "fixed.npy")
        psi_r, meta_r = vpstm.propagate_region(
            known, fixed, u, energy_eV=-0.15, spacing_A=[0.25, 0.25, 0.25], tolerance=1e-8
        )
        maps_r = vpstm.intensity_slices(psi_r, z, [4.0, 6.0, 8.0])
        print(
            f"  Corrugated VP converged in {meta_r['iterations']} iterations "
            f"(res={meta_r['relative_residual']:.2e}), output maps shape={maps_r.shape}"
        )
    except ModuleNotFoundError as exc:
        print(f"  Skipped VP solve (missing dependency: {exc}). Install scipy to run VP propagation.")

    print("\nYou can now run the CLI directly:")
    print("  vpstm examples/q_config.yaml")
    print("  vpstm examples/vp_config.yaml")
    print("  vpstm examples/vp_region_config.yaml")


if __name__ == "__main__":
    main()
