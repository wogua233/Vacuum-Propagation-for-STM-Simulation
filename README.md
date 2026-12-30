<p align="center">
  <b>English</b> | <a href="README_ZH.md">简体中文</a>
</p>

# `vpstm`: Source-Plane $Q$ Screening and Real-Space Vacuum Propagation for STM/STS

<p align="center">
  <img src="docs/assets/toc.png" alt="AVTA vs. real-space vacuum propagation (VP) across tunneling heights" width="680">
</p>

`vpstm` implements the two workflows introduced in our molecular STM/STS vacuum-propagation study:

1. **$Q$ pre-screening (`mode: q`)** — evaluates the dimensionless source-plane descriptor $Q$ on a horizontal source plane $z_0$ prior to full 3D propagation to flag when the atom-centered vacuum-tail approximation (AVTA) risks distorting submolecular contrast.
2. **Real-space vacuum propagation (`mode: vp` and `mode: vp_region`)** — solves the stationary 3D Schrödinger equation for signed DFT orbitals across the local effective vacuum potential $U_{\mathrm{eff}}(\mathbf{r})$ from either a planar (`vp`) or corrugated (`vp_region`) source boundary.

### Practical Screening Strategy (270-Orbital Benchmark, Spearman $r_s = 0.76$, ROC–AUC $= 0.83$)

| Descriptor range | Risk of contrast distortion ($\mathrm{NCC} < 0.90$, mismatch $> 0.45$) | Recommended workflow |
|---|---:|---|
| $Q < 0.5$ | 9.2% (90.8% retain $\mathrm{NCC} \ge 0.90$) | Routine AVTA is generally reliable |
| $0.5 \le Q \le 1.0$ | 51.3% (median $\mathrm{NCC} = 0.899$) | Explicit real-space VP (`vp` / `vp_region`) |
| $Q > 1.0$ | 60.7% (high risk; median $\mathrm{NCC} = 0.820$) | Explicit real-space VP (`vp` / `vp_region`) |

Using routine AVTA for $Q < 0.5$ and switching to explicit VP whenever $Q \ge 0.5$ (where the distortion rate jumps 6-fold to 55.4%) captures 86.5% of distorted orbitals while sparing 48.5% of orbitals from full 3D propagation.

---

## Installation

Requires Python $\ge 3.8$ with `numpy`, `scipy`, and `pyyaml`.

```bash
git clone https://github.com/wogua233/Vacuum-Propagation-for-STM-Simulation.git
cd Vacuum-Propagation-for-STM-Simulation
python -m pip install -e .
```

Optional extras for plotting or running tests:

```bash
python -m pip install -e ".[plot,dev]"
```

---

## 1-Minute Quick Start (No External Data Needed)

Run the self-contained demo script to generate synthetic inputs in `examples/demo_data/`, evaluate both a low-$Q$ and high-$Q$ example, and run planar + corrugated VP:

```bash
python examples/quickstart_demo.py
```

Then try the YAML command-line interface directly on the generated demo files:

```bash
vpstm examples/q_config.yaml          # Q pre-screening -> q_result.json
vpstm examples/vp_config.yaml         # Planar-boundary VP -> vp_result.npz
vpstm examples/vp_region_config.yaml  # Corrugated-boundary VP -> vp_region_result.npz
```

For a detailed step-by-step walkthrough (including how to go from CP2K `.cube` outputs to constant-height STM/$dI/dV$ maps), see **[docs/TUTORIAL.md](docs/TUTORIAL.md)**.

---

## Workflows and CLI Modes

`vpstm` uses portable NumPy arrays (`.npy` / `.npz`) as its solver boundary interface so that propagation stays cleanly decoupled from DFT-code version quirks.

| CLI `mode` | Required inputs | Key outputs |
|---|---|---|
| `q` | `source_npz` containing `F, Fz, Fzz, A, Az, Azz, weights, region, energies` | `q_result.json` (`Q`, `threshold`, `recommendation`, weighted `components`) |
| `vp` | `boundary_npy` `(ny,nx)`, `potential_npy` `(nz,ny,nx)`, `z_npy` `(nz,)` | `vp_result.npz` (`heights_A`, complex `psi`, `intensity = |psi|^2`) + metadata JSON |
| `vp_region` | `known_npy` `(nz,ny,nx)`, `fixed_npy` `(nz,ny,nx)`, `potential_npy`, `z_npy` | `vp_region_result.npz` (`heights_A`, `psi`, `intensity`) + metadata JSON |

### Python API Highlights

```python
import vpstm

# 1. Evaluate Q and get screening recommendation (default threshold = 0.5)
q_val, detail = vpstm.q_score(
    F, Fz, Fzz, A, Az, Azz,
    weights, region, energies,
    vacuum_reference=5.0,
    distance=2.75,   # d = z_obs - z_0 in Angstrom (e.g., 6.00 - 3.25)
    length=1.375,    # default: distance / 2
)
print(q_val, vpstm.classify_q(q_val))  # 'avta_acceptable' or 'vp_recommended'

# 2. Evaluate analytical AVTA jet on z_0 (9 Cartesian harmonics: vpstm.HARMONIC_ORDER)
A, Az, Azz = vpstm.ansatz_jet(points_A, atom_centres_A, ao_coeffs, k=1.1456)

# 3. Read CP2K Cube files and build corrugated VP inputs
U_eff_eV, spacing_A, z_grid_A = vpstm.assemble_total_potential_eV(
    "v_hartree.cube", "v_xc_alpha.cube", units="hartree"
)
rho = vpstm.read_cube("electron_density.cube")
fixed = vpstm.build_source_mask(
    rho["data"], rho["origin_A"], spacing_A, rho_threshold=0.01, atoms=rho["atoms"]
)
psi, meta = vpstm.propagate_region(known_psi, fixed, U_eff_eV, energy_eV=-0.15, spacing_A=spacing_A)
maps = vpstm.intensity_slices(psi, z_grid_A, heights=[4.0, 6.0, 8.0])
```

See [examples/prepare_from_cp2k.py](examples/prepare_from_cp2k.py) for a complete CP2K Cube preparation template.

---

## Preparing CP2K Effective Potentials (`NATIVE_XC_CUBE`)

Real-space VP requires the **signed DFT wavefunction** and the **total local effective potential** $U_{\mathrm{eff}}(\mathbf{r}) = V_H(\mathbf{r}) + V_{\mathrm{GTH,loc}}(\mathbf{r}) + V_{xc}^{\sigma}(\mathbf{r})$ on the same Cartesian grid.

Because stock CP2K 2024.2 does not export the final-density local GGA/LDA exchange–correlation potential Cube independently of ZMP, this repository includes a minimal, auditable patch (`cp2k_patch/NATIVE_XC_CUBE.patch`) and step-by-step build instructions in **[cp2k_patch/NATIVE_XC_CUBE.md](cp2k_patch/NATIVE_XC_CUBE.md)**:

1. Copy the CP2K 2024.2 source tree and apply `patch -p1 < /path/to/vpstm/cp2k_patch/NATIVE_XC_CUBE.patch`.
2. Rebuild CP2K (e.g., `make -j24 ARCH=local VERSION=psmp`).
3. Add `&NATIVE_XC_CUBE ON` under `&DFT/&PRINT` in your GPW/PBE input to export the spin-resolved local XC potential in Hartree.
4. Combine Hartree + local XC Cubes in eV via `vpstm.assemble_total_potential_eV(...)`.

---

## Units and Data Conventions

- **Lengths**: Ångström (`Å`); **Energies & potentials**: electronvolts (`eV`).
- **3D grid axis order**: `(nz, ny, nx)` with `spacing_A = [dz, dy, dx]` (`read_cube` handles CP2K's `(x, y, z)` transpose automatically).
- **Important**: In `mode: q`, `distance_A` is the vertical gap $d = z_{\mathrm{obs}} - z_0$ between the reference plane and observation plane (e.g., `2.75 Å` for $z_0 = 3.25\text{ Å}$ and $z_{\mathrm{obs}} = 6.00\text{ Å}$), **not** the total height above the molecule.
- **Complex wavefunctions**: Both `q_score` and `propagate` / `propagate_region` preserve complex phases and coherent interference. Never construct a VP boundary from $|\psi|$ or electron density alone.

---

## Running Tests

```bash
pytest
```

## License and Citation

Released under the MIT License (see [LICENSE](LICENSE)). If you use `vpstm` in published research, please cite the accompanying manuscript (citation details to be added upon publication).
