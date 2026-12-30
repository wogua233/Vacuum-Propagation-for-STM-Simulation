<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

# `vpstm`：面向分子 STM/STS 模拟的源面 $Q$ 预筛查与实空间真空传播工具包

<p align="center">
  <img src="docs/assets/toc.png" alt="不同隧穿高度下 AVTA 与实空间真空传播（VP）对比示意图" width="680">
</p>

`vpstm` 实现了我们分子 STM/STS 真空传播研究中的两套核心工作流：

1. **$Q$ 预筛查（`mode: q`）**——在执行完整三维传播前，在水平源面 $z_0$ 上计算无量纲源面描述符 $Q$，快速预警原子中心真空尾部近似（AVTA）是否可能引起亚分子对比度失真。
2. **实空间真空传播（`mode: vp` 与 `mode: vp_region`）**——从平面（`vp`）或起伏（`vp_region`）源边界出发，在局域有效真空势 $U_{\mathrm{eff}}(\mathbf{r})$ 中求解带符号 DFT 轨道的三维定态薛定谔方程。

### 实用筛查策略（270 轨道基准集，Spearman $r_s = 0.76$，ROC–AUC $= 0.83$）

| 描述符区间 | 显著对比度失真风险（$\mathrm{NCC} < 0.90$，失配度 $> 0.45$） | 建议模拟方法 |
|---|---:|---|
| $Q < 0.5$ | 9.2%（90.8% 保持 $\mathrm{NCC} \ge 0.90$） | 常规 AVTA 通常可靠 |
| $0.5 \le Q \le 1.0$ | 51.3%（中位 $\mathrm{NCC} = 0.899$） | 建议启用显式实空间 VP（`vp` / `vp_region`） |
| $Q > 1.0$ | 60.7%（高风险；中位 $\mathrm{NCC} = 0.820$） | 强烈建议启用显式实空间 VP（`vp` / `vp_region`） |

采用 $Q < 0.5$ 用 AVTA、$Q \ge 0.5$（失真率骤增 6 倍至 55.4%）启用显式 VP 的简明策略，即可拦截 86.5% 的显著失真轨道，同时为 48.5% 的轨道省去完整三维传播计算。

---

## 安装

需要 Python $\ge 3.8$ 以及 `numpy`、`scipy`、`pyyaml`。

```bash
git clone https://github.com/wogua233/Vacuum-Propagation-for-STM-Simulation.git
cd Vacuum-Propagation-for-STM-Simulation
python -m pip install -e .
```

如需绘图或运行单元测试，可安装可选依赖：

```bash
python -m pip install -e ".[plot,dev]"
```

---

## 1 分钟快速上手（无需外部数据）

运行内置的自包含演示脚本，自动在 `examples/demo_data/` 下生成合成样例，对比低 $Q$ 与高 $Q$ 示例并跑通平面与起伏边界 VP 求解：

```bash
python examples/quickstart_demo.py
```

随后即可直接体验 YAML 命令行界面：

```bash
vpstm examples/q_config.yaml          # Q 预筛查 -> q_result.json
vpstm examples/vp_config.yaml         # 平面源边界 VP -> vp_result.npz
vpstm examples/vp_region_config.yaml  # 起伏源边界 VP -> vp_region_result.npz
```

完整的分步使用指南（包含如何从 CP2K `.cube` 文件生成输入数组并绘制恒高 STM/$dI/dV$ 图像），请查看 **[docs/TUTORIAL_ZH.md](docs/TUTORIAL_ZH.md)**。

---

## 工作流与命令行模式

`vpstm` 采用跨平台通用的 NumPy 数组（`.npy` / `.npz`）作为求解器接口，使真空传播求解与特定 DFT 软件版本的输出格式保持解耦。

| CLI `mode` | 必需输入 | 主要输出 |
|---|---|---|
| `q` | 含 `F, Fz, Fzz, A, Az, Azz, weights, region, energies` 的 `source_npz` | `q_result.json`（`Q`、`threshold`、`recommendation`、加权分量 `components`） |
| `vp` | `boundary_npy` `(ny,nx)`、`potential_npy` `(nz,ny,nx)`、`z_npy` `(nz,)` | `vp_result.npz`（`heights_A`、复数 `psi`、`intensity = |psi|^2`）与元数据 JSON |
| `vp_region` | `known_npy` `(nz,ny,nx)`、`fixed_npy` `(nz,ny,nx)`、`potential_npy`、`z_npy` | `vp_region_result.npz`（`heights_A`、`psi`、`intensity`）与元数据 JSON |

### Python API 示例

```python
import vpstm

# 1. 计算 Q 并获取方法建议（默认阈值 0.5）
q_val, detail = vpstm.q_score(
    F, Fz, Fzz, A, Az, Azz,
    weights, region, energies,
    vacuum_reference=5.0,
    distance=2.75,   # d = z_obs - z_0（单位 Å，例如 6.00 - 3.25）
    length=1.375,    # 默认值为 distance / 2
)
print(q_val, vpstm.classify_q(q_val))  # 'avta_acceptable' 或 'vp_recommended'

# 2. 在 z_0 面上计算解析 AVTA 值与导数（9 个实笛卡尔球谐顺序见 vpstm.HARMONIC_ORDER）
A, Az, Azz = vpstm.ansatz_jet(points_A, atom_centres_A, ao_coeffs, k=1.1456)

# 3. 读取 CP2K Cube 文件并构造起伏源边界 VP 输入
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

完整的 CP2K Cube 数据准备脚本模板见 [examples/prepare_from_cp2k.py](examples/prepare_from_cp2k.py)。

---

## 准备 CP2K 局域有效势（`NATIVE_XC_CUBE` 补丁）

实空间 VP 需要同一笛卡尔网格上的**带符号 DFT 波函数**与**总局域有效势** $U_{\mathrm{eff}}(\mathbf{r}) = V_H(\mathbf{r}) + V_{\mathrm{GTH,loc}}(\mathbf{r}) + V_{xc}^{\sigma}(\mathbf{r})$。

由于原生 CP2K 2024.2 未提供独立于 ZMP 的收敛密度局域 GGA/LDA 交换关联势导出选项，本仓库提供了极简、可审计的源码补丁 `cp2k_patch/NATIVE_XC_CUBE.patch` 及编译说明 **[cp2k_patch/NATIVE_XC_CUBE.md](cp2k_patch/NATIVE_XC_CUBE.md)**：

1. 拷贝 CP2K 2024.2 源码并执行 `patch -p1 < /path/to/vpstm/cp2k_patch/NATIVE_XC_CUBE.patch`。
2. 重新编译 CP2K（例如 `make -j24 ARCH=local VERSION=psmp`）。
3. 在 GPW/PBE 输入文件的 `&DFT/&PRINT` 下加入 `&NATIVE_XC_CUBE ON`，导出自旋分辨的局域 XC 势 Cube（单位 Hartree）。
4. 使用 `vpstm.assemble_total_potential_eV(...)` 将 Hartree 与局域 XC 势合并并自动换算为 eV。

---

## 单位与数据约定

- **长度单位**：埃（`Å`）；**能量与势能单位**：电子伏特（`eV`）。
- **三维网格轴序**：`(nz, ny, nx)`，对应 `spacing_A = [dz, dy, dx]`（`read_cube` 会自动将 CP2K 的 `(x, y, z)` 顺序转置为 `(z, y, x)`）。
- **重要提醒**：在 `mode: q` 中，`distance_A` 指参考面到观测面的垂直间距 $d = z_{\mathrm{obs}} - z_0$（例如 $z_0 = 3.25\text{ Å}$、$z_{\mathrm{obs}} = 6.00\text{ Å}$ 时应填 `2.75`），**不是**观测面距分子的总高度。
- **复数与带符号波函数**：`q_score`、`propagate` 与 `propagate_region` 均完整保留复数相位与相干干涉。切勿用 $|\psi|$ 或电子密度代替带符号波函数作为 VP 边界。

---

## 运行单元测试

```bash
pytest
```

## 开源协议与引用

本项目采用 MIT 协议开源（见 [LICENSE](LICENSE)）。若在学术工作中使用 `vpstm`，请引用随附论文（正式发表后补充引用信息）。
