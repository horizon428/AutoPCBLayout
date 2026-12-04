<div align="center">

# ⚡ AutoPCB Compiler

**AI 原生、Rust + GPU 加速的物理级 PCB 编译器**

*像编译代码一样编译电路板：从原理图/未布局板卡出发，全自动完成语义分析、GPU 布局、推挤布线、SI/热/DRC 验证与一键制板导出。*

[![Rust](https://img.shields.io/badge/Rust-2021%20%7C%20unsafe__code%3Dforbid-orange?logo=rust)](https://www.rust-lang.org/)
[![GPU](https://img.shields.io/badge/GPU-wgpu%20(Vulkan%2FDX12%2FMetal)-blue?logo=vulkan)](https://wgpu.rs/)
[![EDA](https://img.shields.io/badge/EDA-KiCad%208%2F9%20%2B%20嘉立创EDA专业版-10b981)](https://www.kicad.org/)
[![MCP](https://img.shields.io/badge/AI%20Agent-MCP%20Server%20(JSON--RPC%202.0)-8b5cf6)](https://modelcontextprotocol.io/)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-yellow)](LICENSE-MIT)

[English](README.md) · [简体中文](README_CN.md) · [产品与技术白皮书](docs/whitepaper_v1.md) · [参与贡献](CONTRIBUTING.md)

</div>

---

## 🎯 为什么做 AutoPCB Compiler？

软件工程师有 `rustc` 和 `LLVM`，几秒就能把高级代码编译成经过严格校验的机器码；而硬件工程师在面对一块 200 个元器件、上百个网络的板卡时，至今仍要手工摆器件、拉飞线、改 DRC 耗时数天。

传统自动布线器（Autorouter）在真实嵌入式板卡上表现糟糕，根本原因在于**布局、信号完整性（SI）、热/压降与布线彼此割裂**。**AutoPCB Compiler** 用 **100% 安全 Rust（`#![forbid(unsafe_code)]`）+ 跨平台 GPU（`wgpu` WGSL）** 从零构建了一套**闭环物理编译引擎**：

- **🧠 电路语义理解（`autopcb-semantic`）**：自动识别元器件角色（MCU / 射频模组 / 天线 / 晶振 / 电源芯片 / SIM 卡 / USB），结合原理图坐标与网表聚类功能组块，自动锁定**中心枢纽 IC**，生成 **P0–P3 信号完整性优先级与 5 档线宽规则**（`0.50 / 0.35 / 0.25 / 0.20 / 0.15 mm`）。
- **🚀 GPU 64 种群中心枢纽布局（`autopcb-place`）**：在 GPU（Vulkan/DX12/Metal）上并行演化 64 个力导向种群，将主控枢纽定位于板中轴并自动优选 4 朝向，按精确焊盘方位将外围组块向外扇区投射；内置阻容行列对齐打包器（**88.0% 齐整度**）、圆角板框/RF 净空/背面插件脚精确避让，以及 `< 2 ms` 同尺寸 SMD 成对交换消交叉算法。
- **🔀 闭环推挤与正/反向 SI 梯度协同优化（`autopcb-route`）**：
  - 5 档物理线宽 45° PathFinder 协商布线（`0.50 mm` RF 50Ω 与大电流主干、`0.35 mm` 逻辑供电、`0.25 mm` 差分、`0.20 mm` 时钟/总线、`0.15 mm` 信号 + QFN 0.40 mm 密脚自动颈缩）。
  - **拓扑级走线推挤（Push-and-Shove）** + **方向记忆减拐与 45° 拉直规整**。
  - **元器件级联推挤（深度 ≤ 3）** + **正/反向 SI 梯度闭环优化**：每轮微调/推挤后 `< 1 ms` 测算整板 SI 能量变化方向（$\Delta E < 0$ 正向推进；$\Delta E \ge 0$ 自动回滚并反向/正交纠偏或垂直推开阻塞走廊）。
  - 自动生成避开 RF 净空区的 **双面 GND 铺铜** 与 **GND 缝合过孔**。
- **🔬 GPU/CPU 一致性物理验证（`autopcb-verify`, `autopcb-backend-wgpu`）**：1 nm 定点（`Nm(i64)`）空间哈希 DRC + 2.5D 耦合多重网格热/压降 FVM 求解 + 50Ω CPWG 阻抗与参考平面跨分割检测。
- **🤖 原生面向 AI Agent 与工程师（`autopcb-cli`）**：命令行工具、标准 stdio **MCP Server（5 个工具）**、一键 **嘉立创制板/贴片包**（Gerber X2 + Excellon + BOM/CPL），以及零依赖离线 **HTML5 Canvas Review Studio v0.5**。

---

## 📊 真实 168 器件商业物联网板卡实测（对比资深人工参考版）

在一块真实 **50×90 mm 双层 NB-IoT + RP2040 门磁物联网板卡**（168 器件、569 焊盘、105 网络、0.40 mm 间距 QFN-56 主控、LCC-40 无线模组、板载天线净空、SIM 卡座、USB-C、20P 并行总线、CR2477 电池座）上，单卡 **GTX 1060 6GB（Vulkan）全自动无人干预** 实测成绩：

| 核心工程指标 | AutoPCB M2.0 | **AutoPCB M2.3（闭环推挤 + SI 梯度版）** | 资深人工参考版 |
| :--- | :---: | :---: | :---: |
| **端到端编译耗时** | 26.4 s | **71.2 s** *（含 5 轮闭环 SI 迭代 + 制板包）* | 2–3 天 |
| **器件重叠 / 越界** | 0 / 0 | **0 / 0** *（圆角板框 + RF 净空 + 插件脚精确避让）* | 0 / 0 |
| **阻容行列对齐率** | 87.0% | **88.0%** | 83.3% |
| **非地网引脚级 HPWL** | 2443.1 mm | **1995.0 mm** *（距资深人工仅差 3.9%）* | 1919.2 mm |
| **真实 45° 铜线总长** | 2501.9 mm | **2307.3 mm** *（比人工短 26.9%）* | 3158.2 mm |
| **全板平均绕行比** | 1.12x | **1.029x** *（几乎贴近理论最短直连）* | ~1.25x |
| **物理线宽分层** | 单一细线 | **5 档真分层（0.50 / 0.35 / 0.25 / 0.20 / 0.15 mm）** | 多档分层 |
| **P0 关键网过孔控制** | 无分级 | **14 条 RF/差分/晶振/QSPI 网仅用 4 过孔** | 顶层直连为主 |
| **P1 电源主干布通率** | — | **97.3%（110/113）** | 100% |
| **走线规整段数** | 2,267 段 | **1,834 段（-19.1%，规整减拐 105 处）** | — |
| **M0 物理验证风险数** | 424 项 | **49 项（骤降 88.4%）** | 0 项 |

> **坦诚的当前状态（v0.1.0-alpha）**：目前我们在布局齐整度、关键高速/射频距离和真实铜线长度上已超越人工参考版，且 0.40 mm 密脚双层板无人干预布通率达 **89.7%**、DRC 风险压缩至 49 处局部 `0.117–0.125 mm` 极微间距。**攻克最后 10% 密脚扇出与 0-DRC 一键签核，正是我们向开源社区发起的下一阶段冲刺！**

---

## 🚀 快速上手

```bash
git clone https://github.com/<your-username>/AutoPCBLayout.git
cd AutoPCBLayout

# 运行全工作区 25 项单元与 GPU/CPU 一致性测试
cargo test --workspace

# 编译 Release 版本
cargo build -p autopcb-cli --release

# 对内置示例板执行端到端编译（布局 -> 闭环推挤布线 -> 铺铜/缝合孔 -> 验证 -> 制板包 + 可视化审阅端）
cargo run -p autopcb-cli --release -- compile benchmarks/samples/stm32_esp32_industrial_2l.kicad_pcb \
  --profile jlcpcb_2l --export-fab --out-dir out/demo

# 浏览器直接打开 out/demo/review_studio.html 即可交互式查看！
```

### 接入 AI Agent（MCP Server）
```bash
cargo run -p autopcb-cli --release -- mcp-serve
```

---

## 🤝 欢迎加入开源共建！

无论你是 **Rust 系统/图形开发者**、**EDA/优化算法研究者**、**资深硬件/PCB 工程师**，还是 **AI Agent 爱好者**，这里都有极具挑战且立竿见影的方向等你认领：

- 🔥 **M2.4（急需共建）**：布线后几何微偏推离器（清零最后 0.002–0.01 mm 间距，实现 0-DRC 投板签核）与 0.40 mm QFN/BGA 100% 扇出逃逸
- 🔥 **M3（核心算法）**：真实耦合差分对布线（90Ω USB / 100Ω 以太网）与等长蛇形绕线（DDR / QSPI / SDIO）
- 🌍 **M4（多层板）**：4 层 / 6 层板电源地平面分配与盲埋孔支持
- 🧪 **OpenPCB-Bench**：欢迎贡献开源 KiCad / 嘉立创 EDA 板卡作为公开压测基准！

详细协作指南请见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 📄 开源协议

采用双协议授权：[MIT License](LICENSE-MIT) 或 [Apache License 2.0](LICENSE-APACHE)，可任选其一。
