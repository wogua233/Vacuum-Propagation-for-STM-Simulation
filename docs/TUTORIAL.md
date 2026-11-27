<p align="center">
  <b>English</b> | <a href="TUTORIAL_ZH.md">简体中文</a>
</p>

# Step-by-Step Tutorial: Using `vpstm` for Molecular STM Simulations

This guide walks computational chemists and scanning-probe researchers through the complete workflow:

1. **Lesson 1**: Run the 60-second synthetic demo and interpret $Q$.
2. **Lesson 2**: Pre-screen your own DFT orbital with $Q$ before investing in 3D propagation.
3. **Lesson 3**: Run planar (`vp`) or corrugated-boundary (`vp_region`) real-space VP from CP2K Cube files and plot constant-height STM/$dI/dV$ maps.
4. **Common Pitfalls & FAQ**.

---

## Lesson 1: 60-Second Quick Start

Install `vpstm` in editable mode and run the bundled demo script:

```bash
python -m pip install -e .
python examples/quickstart_demo.py
```

The script generates synthetic files under `examples/demo_data/` and prints:
- A **low-$Q$ orbital** ($Q \le 0.74 \to$ `avta_acceptable`), where AVTA closely tracks the near-molecular orbital shape and decay slope.
- A **high-$Q$ orbital** ($Q > 0.74 \to$ `vp_recommended`), where differential decay across two atomic sites causes near-molecular slope/curvature mismatch.
- Converged planar (`propagate`) and corrugated-boundary (`propagate_region`) 3D VP solutions.

You can then inspect how the YAML CLI works:

```bash
vpstm examples/q_config.yaml
cat q_result.json
```

In `q_result.json`, look at:
- `"Q"`: overall dimensionless descriptor (Eq. 2 of the main text).
- `"recommendation"`: `"avta_acceptable"` ($Q \le 0.74$) or `"vp_recommended"` ($Q > 0.74$).
- `"components"`: region-weighted RMS breakdown of the three Taylor terms normalized by $\|J_{\mathrm{DFT}}\|_\Omega$:
  - `source`: near-molecular pattern mismatch $\Delta J$ on $z_0$;
  - `slope`: first-derivative mismatch $l\,\partial_z\Delta J$;
  - `curvature`: second-derivative mismatch $\frac{1}{2}l^2\,\partial_z^2\Delta J$.

---

## Lesson 2: Running $Q$ Pre-Screening on Your Own Molecule

### Conceptual checklist (SI Section S2)
1. **Choose a near-molecular reference plane $z_0$**: close enough to the molecule that your localized DFT basis (e.g., TZV2P-MOLOPT-GTH) is still accurate, yet outside the nuclear core/projector region (in the Figure 2 benchmark: $z_0 = z_{\mathrm{target}} + 3.25\text{ Å}$).
2. **Define the vertical gap $d$**: $d = z_{\mathrm{obs}} - z_0$ (e.g., for $z_{\mathrm{obs}} = z_{\mathrm{target}} + 6.00\text{ Å}$, set `distance_A = 2.75` and `length_A = 1.375`).
3. **Define the sampling domain $\Omega$ (`region`)**: place a $1.00\text{ Å}$ disk above the target atom (total weight `0.5`) and the union of $1.00\text{ Å}$ disks above all remaining heavy atoms (total weight `0.5`).
4. **Evaluate DFT jet (`F, Fz, Fzz`) and AVTA jet (`A, Az, Azz`) on the exact same points**:
   - From a 3D DFT orbital Cube (`psi_3d` of shape `(nz, ny, nx)`), use:
     ```python
     F, Fz, Fzz = vpstm.evaluate_plane_derivatives(psi_3d, z_index=iz0, dz_A=dz, mask_2d=omega_mask)
     # Reshape to (n_point, n_state) for single state:
     F, Fz, Fzz = F[:, None], Fz[:, None], Fzz[:, None]
     ```
   - For the AVTA analytical jet on the same `(n_point, 3)` coordinates (`points_A`), supply projected AO coefficients `C` of shape `(n_atom, 9, n_state)` ordered as `vpstm.HARMONIC_ORDER`:
     ```python
     # ('s', 'py', 'pz', 'px', 'dxy', 'dyz', 'dz2', 'dxz', 'dx2_y2')
     A, Az, Azz = vpstm.ansatz_jet(points_A, atom_centres_A, C, k=1.1456)
     ```
     Here $k = \kappa_V = \sqrt{2(\Phi_{\mathrm{tip}} - \gamma eV)/E_h}$ converted to $\text{Å}^{-1}$ (for $\Phi_{\mathrm{tip}} = 5.0\text{ eV}$ at $V = 0\text{ V}$, $k = 1.1456\text{ Å}^{-1}$).
5. **Compute $Q$**:
   ```python
   q_val, detail = vpstm.q_score(
       F, Fz, Fzz, A, Az, Azz,
       weights=[1.0], region=region, energies=[E_mo_eV],
       vacuum_reference=V_vac_eV, distance=2.75,
   )
   ```

If $Q > 0.74$, proceed to Lesson 3 for explicit real-space VP.

---

## Lesson 3: Real-Space Vacuum Propagation (VP) from CP2K

### Step 1: Export matched CP2K Cubes
Follow [cp2k_patch/NATIVE_XC_CUBE.md](../cp2k_patch/NATIVE_XC_CUBE.md) to enable `&NATIVE_XC_CUBE ON`, and export on the **same grid stride**:
- Hartree + local pseudopotential Cube (`V_HARTREE_CUBE`),
- Spin-resolved native local XC Cube (`NATIVE_XC_CUBE`),
- Total electron density Cube (`E_DENSITY_CUBE`),
- Signed molecular orbital Cubes (`MO_CUBES`).

### Step 2: Assemble VP inputs
Use the template in [examples/prepare_from_cp2k.py](../examples/prepare_from_cp2k.py):

```python
import vpstm

U_eff_eV, spacing_A, z_grid_A = vpstm.assemble_total_potential_eV(
    "project-v_hartree-1_0.cube",
    "project-v_xc_alpha-1_0.cube",
    units="hartree",
)
rho = vpstm.read_cube("project-ELECTRON_DENSITY-1_0.cube")
orb = vpstm.read_cube("project-WFN_00059_1-1_0.cube")

fixed = vpstm.build_source_mask(
    rho["data"],
    origin_A=rho["origin_A"],
    spacing_A=spacing_A,
    rho_threshold=0.01,     # e / bohr^3 (SI Section S1.3)
    atoms=rho["atoms"],     # applies default GTH projector radii
    fill_below=True,
)
```

### Step 3: Solve & extract constant-height STM maps

```python
psi_3d, meta = vpstm.propagate_region(
    known=orb["data"],
    fixed=fixed,
    potential_eV=U_eff_eV,
    energy_eV=E_mo_eV,
    spacing_A=spacing_A,
    tolerance=1e-8,
)
print(meta)  # Check solver ('cg'/'gmres'), iterations, relative_residual

heights_A = [12.0, 14.5, 16.0]
maps = vpstm.intensity_slices(psi_3d, z_grid_A, heights=heights_A)
```

For multi-state constant-height $dI/dV$ maps, propagate each eigenstate $n$ independently (preserving complex phases within each eigenstate), compute $|\psi_n(\mathbf{r})|^2$, and sum incoherently with spectral weights $w_n(V)$:

```python
didv_map = sum(w_n * np.abs(psi_n_slice) ** 2 for w_n, psi_n_slice in zip(weights, slices))
```

### Step 4: Plot (optional, requires `matplotlib`)

```python
import matplotlib.pyplot as plt

plt.imshow(maps[1], origin="lower", cmap="inferno")
plt.axis("off")
plt.savefig("vp_map_14p5A.png", dpi=300, bbox_inches="tight")
```

---

## Common Pitfalls & FAQ

1. **Why did `distance_A` give an unexpectedly huge $Q$?**
   Check that `distance_A` is $d = z_{\mathrm{obs}} - z_0$ (vertical gap from the reference plane to the tip), **not** the distance from the nuclei to the tip.
2. **My potential Cube is in Hartree—does `vpstm` convert automatically?**
   `vpstm.assemble_total_potential_eV(..., units="hartree")` converts Hartree $\to$ eV automatically (`1 Ha = 27.211386 eV`). If you load `.npy` files directly in `propagate()` / `propagate_region()`, ensure `potential_eV` and `energy_eV` are both in **eV** and referenced to the **same energy zero** (e.g., CP2K's raw Kohn–Sham energy zero).
3. **Why does `propagate()` raise `Requires a forbidden interior unless allow_allowed=True`?**
   If your planar boundary sits too close to the nuclei where $U_{\mathrm{eff}} \le E_n$, either move the source boundary outward using `build_source_mask` + `propagate_region` (recommended), or pass `allow_allowed=True` if small locally allowed pockets are intentional.
4. **How high should the top zero-Dirichlet plane $z_{\mathrm{top}}$ be?**
   Place $z_{\mathrm{top}}$ at least $4\text{–}6\text{ Å}$ above your highest observation height (e.g., $z_{\mathrm{top}} = 22\text{ Å}$ for $14.5\text{ Å}$ maps) and verify that shifting $z_{\mathrm{top}}$ upward leaves your target-height maps unchanged.
5. **Can I pass $|\psi|$ or electron density as the source boundary?**
   No. Coherent destructive interference across the vacuum gap depends critically on the **sign/phase** of each orbital lobe (see Figures 3–4 of the manuscript). Always supply signed (real or complex) wavefunctions.
