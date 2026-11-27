"""Template script: prepare vpstm inputs from CP2K Cube files.

This script illustrates how to bridge CP2K 2024.2 Cube outputs (with the
NATIVE_XC_CUBE patch in ``cp2k_patch/``) into the portable NumPy arrays consumed
by ``vpstm`` for corrugated-boundary VP (``mode: vp_region``) and Q screening.

Adapt the file paths and parameters below to your CP2K calculation.
"""
from pathlib import Path
import numpy as np
import vpstm


def prepare_vp_from_cp2k_cubes(
    hartree_cube: str,
    xc_cube: str,
    density_cube: str,
    orbital_cube: str,
    out_dir: str,
    rho_threshold: float = 0.01,
    z_top_A: float = None,
):
    """Assemble ``total_potential_eV.npy``, ``known.npy``, ``fixed.npy``, and ``z_grid_A.npy``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Assemble U_eff = V_Hartree(+local GTH) + V_XC in eV on the common Cartesian grid
    potential_eV, spacing_A, z_grid_A = vpstm.assemble_total_potential_eV(
        hartree_cube, xc_cube, units="hartree"
    )
    rho = vpstm.read_cube(density_cube)
    orb = vpstm.read_cube(orbital_cube)

    if rho["data"].shape != potential_eV.shape or orb["data"].shape != potential_eV.shape:
        raise ValueError("All CP2K Cube files must share the exact same grid shape and stride.")

    # Optional: crop upper slab to z <= z_top_A (keeping z_top_A well above tip heights)
    if z_top_A is not None:
        keep = z_grid_A <= float(z_top_A)
        potential_eV = potential_eV[keep]
        z_grid_A = z_grid_A[keep]
        rho_data = rho["data"][keep]
        orb_data = orb["data"][keep]
    else:
        rho_data = rho["data"]
        orb_data = orb["data"]

    # 2. Build corrugated source mask: (rho >= rho_th) U (GTH nonlocal projector spheres)
    fixed = vpstm.build_source_mask(
        rho_data,
        origin_A=rho["origin_A"],
        spacing_A=spacing_A,
        rho_threshold=rho_threshold,
        atoms=rho["atoms"],
        fill_below=True,
    )

    # 3. Save portable arrays for `vpstm` (mode: vp_region)
    np.save(out / "total_potential_eV.npy", potential_eV)
    np.save(out / "known.npy", orb_data.astype(np.complex128))
    np.save(out / "fixed.npy", fixed)
    np.save(out / "z_grid_A.npy", z_grid_A)
    print(f"Saved VP inputs to {out} (grid={potential_eV.shape}, spacing_A={spacing_A.tolist()})")


if __name__ == "__main__":
    print("This is a template script. Edit the paths below to point to your CP2K Cube files:")
    print(
        "  prepare_vp_from_cp2k_cubes(\n"
        "      hartree_cube='project-v_hartree-1_0.cube',\n"
        "      xc_cube='project-v_xc_alpha-1_0.cube',\n"
        "      density_cube='project-ELECTRON_DENSITY-1_0.cube',\n"
        "      orbital_cube='project-WFN_00059_1-1_0.cube',\n"
        "      out_dir='vp_inputs',\n"
        "      rho_threshold=0.01,\n"
        "      z_top_A=22.0,\n"
        "  )"
    )
