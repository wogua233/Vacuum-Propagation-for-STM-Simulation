<p align="center">
  <a href="TUTORIAL.md">English</a> | <b>简体中文</b>
</p>

# `vpstm` 分步使用教程：面向分子 STM 模拟的 $Q$ 筛查与实空间真空传播

本教程面向计算化学与扫描探针显微学研究者，完整演示以下流程：

1. **第一课**：60 秒运行内置演示并读懂 $Q$ 输出。
2. **第二课**：在开展三维传播前，对自己的 DFT 轨道做 $Q$ 预筛查。
3. **第三课**：从 CP2K `.cube` 文件组装输入，运行平面（`vp`）或起伏边界（`vp_region`）实空间 VP 并绘制恒高 STM/$dI/dV$ 图像。
4. **常见坑与 FAQ**。

---

## 第一课：60 秒快速体验

以可编辑模式安装 `vpstm` 并运行内置演示脚本：

```bash
python -m pip install -e .
python examples/quickstart_demo.py
```

脚本会在 `examples/demo_data/` 下生成合成演示数据，并输出：
- **低 $Q$ 示例**（$Q \le 0.74 \to$ `avta_acceptable`）：AVTA 与近分子轨道形状及衰减斜率高度吻合。
- **高 $Q$ 示例**（$Q > 0.74 \to$ `vp_recommended`）：尽管 $z_0$ 面图样接近，但两位点衰减斜率与曲率差异显著，触发 VP 预警。
- **平面（`propagate`）与起伏边界（`propagate_region`）**三维 VP 收敛结果。

接着体验命令行模式：

```bash
vpstm examples/q_config.yaml
cat q_result.json
```

`q_result.json` 的关键字段含义：
- `"Q"`：无量纲近分子描述符（对应正文式 2）。
- `"recommendation"`：实用建议——`"avta_acceptable"`（$Q \le 0.74$）或 `"vp_recommended"`（$Q > 0.74$）。
- `"components"`：按采样区域加权并除以 $\|J_{\mathrm{DFT}}\|_\Omega$ 归一化后的三项 Taylor 展开分量 RMS：
  - `source`：$z_0$ 面上的近分子图样偏差 $\Delta J$；
  - `slope`：一阶法向导数偏差 $l\,\partial_z\Delta J$；
  - `curvature`：二阶法向导数偏差 $\frac{1}{2}l^2\,\partial_z^2\Delta J$。

---

## 第二课：对自己的 DFT 分子运行 $Q$ 预筛查

### 操作核对清单（对应 SI 第 S2 节）
1. **选择近分子参考面 $z_0$**：既靠近分子使局域基组 DFT 仍准确，又位于原子核与非局域投影子区域之外（图 2 基准中为目标原子上方 $3.25\text{ Å}$）。
2. **设定垂直间距 $d$**：$d = z_{\mathrm{obs}} - z_0$（例如观测面在 $6.00\text{ Å}$ 时，`distance_A = 2.75`，`length_A = 1.375`）。
3. **构造采样域 $\Omega$（`region`）**：目标原子上方半径 $1.00\text{ Å}$ 圆盘占总权重 `0.5`，其余所有重原子上方半径 $1.00\text{ Å}$ 圆盘并集占总权重 `0.5`。
4. **在完全相同的采样点上计算 DFT 与 AVTA 值及其导数**：
   - 若有三维 DFT 轨道网格 `psi_3d`（形状 `(nz, ny, nx)`），可用一行提取 `F, Fz, Fzz`：
     ```python
     F, Fz, Fzz = vpstm.evaluate_plane_derivatives(psi_3d, z_index=iz0, dz_A=dz, mask_2d=omega_mask)
     # 单态时扩展为 (n_point, n_state)：
     F, Fz, Fzz = F[:, None], Fz[:, None], Fzz[:, None]
     ```
   - 在相同 `(n_point, 3)` 坐标 `points_A` 上计算解析 AVTA，传入形状为 `(n_atom, 9, n_state)` 的投影原子轨道系数 `C`（9 个通道顺序必须匹配 `vpstm.HARMONIC_ORDER`）：
     ```python
     # ('s', 'py', 'pz', 'px', 'dxy', 'dyz', 'dz2', 'dxz', 'dx2_y2')
     A, Az, Azz = vpstm.ansatz_jet(points_A, atom_centres_A, C, k=1.1456)
     ```
     其中 $k = \kappa_V = \sqrt{2(\Phi_{\mathrm{tip}} - \gamma eV)/E_h}$ 换算为 $\text{Å}^{-1}$（$\Phi_{\mathrm{tip}} = 5.0\text{ eV}$、零偏压下 $k = 1.1456\text{ Å}^{-1}$）。
5. **计算 $Q$**：
   ```python
   q_val, detail = vpstm.q_score(
       F, Fz, Fzz, A, Az, Azz,
       weights=[1.0], region=region, energies=[E_mo_eV],
       vacuum_reference=V_vac_eV, distance=2.75,
   )
   ```

若 $Q > 0.74$，进入第三课执行显式实空间 VP。

---

## 第三课：从 CP2K 输出运行实空间真空传播（VP）

### 第 1 步：导出网格一致的 CP2K Cube 文件
按 [cp2k_patch/NATIVE_XC_CUBE.md](../cp2k_patch/NATIVE_XC_CUBE.md) 启用 `&NATIVE_XC_CUBE ON`，并在**相同网格与步长**下导出：
- Hartree + 局域赝势 Cube（`V_HARTREE_CUBE`），
- 自旋分辨局域 XC 势 Cube（`NATIVE_XC_CUBE`），
- 总电子密度 Cube（`E_DENSITY_CUBE`），
- 带符号分子轨道 Cube（`MO_CUBES`）。

### 第 2 步：组装 VP 输入数组
参考模板 [examples/prepare_from_cp2k.py](../examples/prepare_from_cp2k.py)：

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
    rho_threshold=0.01,     # 单位 e / bohr^3（见 SI S1.3）
    atoms=rho["atoms"],     # 自动套用默认 GTH 非局域投影子排除半径
    fill_below=True,
)
```

### 第 3 步：求解并提取恒高 STM 切片

```python
psi_3d, meta = vpstm.propagate_region(
    known=orb["data"],
    fixed=fixed,
    potential_eV=U_eff_eV,
    energy_eV=E_mo_eV,
    spacing_A=spacing_A,
    tolerance=1e-8,
)
print(meta)  # 查看求解器（cg/gmres）、迭代步数与相对残差

heights_A = [12.0, 14.5, 16.0]
maps = vpstm.intensity_slices(psi_3d, z_grid_A, heights=heights_A)
```

多态恒高 $dI/dV$ 图像：对每个本征态 $n$ 分别传播（保留单态内部的复数相位），取 $|\psi_n(\mathbf{r})|^2$ 后按谱权重 $w_n(V)$ 非相干叠加：

```python
didv_map = sum(w_n * np.abs(psi_n_slice) ** 2 for w_n, psi_n_slice in zip(weights, slices))
```

### 第 4 步：出图（可选，需安装 `matplotlib`）

```python
import matplotlib.pyplot as plt

plt.imshow(maps[1], origin="lower", cmap="inferno")
plt.axis("off")
plt.savefig("vp_map_14p5A.png", dpi=300, bbox_inches="tight")
```

---

## 常见坑与 FAQ

1. **为什么算出的 $Q$ 异常偏大？**
   请检查 `distance_A` 填的是 $d = z_{\mathrm{obs}} - z_0$（参考面到针尖的间距），而不是针尖到分子核平面的总高度。
2. **CP2K 导出的势能 Cube 单位是 Hartree，需要自己换算吗？**
   调用 `vpstm.assemble_total_potential_eV(..., units="hartree")` 会自动将 Hartree 换算为 eV（`1 Ha = 27.211386 eV`）。若直接加载 `.npy` 文件，请确认 `potential_eV` 与 `energy_eV` 均为 **eV** 且共享**同一能量零点**。
3. **为什么 `propagate()` 报错 `Requires a forbidden interior unless allow_allowed=True`？**
   若平面源边界离原子核过近导致局部出现 $U_{\mathrm{eff}} \le E_n$，推荐使用 `build_source_mask` + `propagate_region` 自动绕开近核区；若确认仅存在极小局部允许区，可显式设置 `allow_allowed=True`。
4. **顶面零边界 $z_{\mathrm{top}}$ 应设多高？**
   建议至少高于最高观测平面 $4\text{–}6\text{ Å}$（例如成像在 $14.5\text{ Å}$ 时取 $z_{\mathrm{top}} = 22\text{ Å}$），并检验继续抬高 $z_{\mathrm{top}}$ 时目标高度图像保持不变。
5. **能直接传 $|\psi|$ 或电子密度作为 VP 源边界吗？**
   **不能。** 跨越真空隙的相消干涉高度依赖各轨道波瓣的**正负符号与相位**（见正文图 3–4），必须始终提供带符号（实或复）波函数。
