# AutoPCB Compiler — M1 阶段代码级技术架构详设（v1.0）

> **阶段定位**：M1（电路语义自动识别 + GPU 64 种群物理感知自动布局 + 轻量可视化审阅端 v0.1）  
> **上位基线**：[whitepaper_v1.md](./whitepaper_v1.md) · [m0_architecture_spec.md](./m0_architecture_spec.md)  
> **一号真实靶机**：`ProPrj_PCBForAutoLayout_2026-12-04.epro2`（50×90 mm 圆角双层板、168 器件、569 焊盘、105 网络、130 颗 LCSC 料号，含 RP2040 主控、NB-IoT 模组 `U11` + 天线 `E1` + SIM 卡座 `CARD1`、Type-C USB 差分接口、CR2477 电池座 `BT1`、12MHz 晶振、IMU/磁力计/红外/防拆传感器，单面器件总面积占板面积 69.6%）。

---

## 一、新增 Crate 与依赖拓扑（保持严格无环）

```text
crates/
├── autopcb-semantic/   # [L3.5] 电路子拓扑识别、器件角色分类、功能模块聚类与隐式布局约束推导
├── autopcb-place/      # [L4]   GPU 64 种群物理感知布局引擎（wgpu 并行演化 + 0 重叠合法化 + 焊盘同步）
└── autopcb-cli/        # [L5]   新增 `autopcb place`、`autopcb analyze` 与自包含交互审阅端 HTML 导出
```

依赖关系：`autopcb-semantic -> autopcb-ir, autopcb-geom`；`autopcb-place -> autopcb-semantic, autopcb-compute, autopcb-ir, autopcb-geom, wgpu, rayon, bytemuck`。

---

## 二、电路语义自动识别与聚类引擎（`autopcb-semantic`）

不依赖外部云端 LLM 即可对 95%+ 工业/嵌入式板卡实现毫秒级确定性语义理解，同时保留 LLM 扩展口（JSON 序列化 `SemanticAnalysis`）：

### 2.1 器件角色自动分类（`ComponentRole`）
综合 `designator` 前缀、`value`、`footprint_name`、`lcsc_part`、引脚数与连接网络特征，将每个器件归类为：
- `Mcu`（如 `RP2040`、`STM32*`、`GD32*`、`ESP32*`，高引脚数 IC）
- `RfModule`（如 `MODULE_MC907`、`ESP32-WROOM`、`LoRa`、`4G`/`NB` 通信模组）
- `Antenna`（如 `E1: BW3GRSNX32`、`ANT*`、IPEX/SMA 天线座）
- `SimCard`（如 `CARD1: SIM*`，与 `USIM_*` 网络相连）
- `EdgeConnector`（`USB*` Type-C/Micro-USB、`J*`/`CN*`/`P*` 对外接插件）
- `BatteryHolder`（`BT*` 如 `CR2477`，大面积可优先背置或板边放置）
- `MountingHole`（`LS*`/`H*`/`MH*` 螺丝安装孔）
- `Crystal`（`Y*`/`X*`，如 `12MHZ` 晶振）
- `PowerIc` / `Inductor` / `BulkCap`（电源管理芯片、`L*` 电感、大容量电解/钽电容）
- `DecouplingCap`（连接 `GND` + 电源轨的 0402/0603 小电容）
- `SensorOrSwitch`（`SW*`、`S*`、`LED*`/红外接收、IMU/磁力计）
- `Memory`（`W25Q*` Flash / EEPROM）
- `GeneralIc` / `Passive`

### 2.2 隐式物理布局约束自动推导（`PlacementConstraints`）
1. **边缘硬/软锚定（Edge Anchors）**：
   - `Antenna`（`E1`）：强制贴紧板卡短边/长边边缘并自动生成向外辐射净空区；
   - `EdgeConnector`（`USB1` Type-C）：优先贴紧与天线相对的板边，降低 USB 噪声对射频干扰；
   - `MountingHole`（`LS2~LS5`）：自动锚定至板框四角安全缩进处。
2. **强耦合亲和对（Affinity Pairs，高线长权重）**：
   - `RfModule ↔ Antenna`（权重 12×）
   - `Crystal ↔ Mcu`、`Memory(W25Q) ↔ Mcu`（权重 10×）
   - `DecouplingCap ↔ 最近邻电源引脚 IC`（权重 8×）
   - `SimCard ↔ RfModule`、`USB ↔ Mcu`（权重 6×）
3. **EMC / 热排斥对（Repulsion Pairs）**：
   - `PowerIc / Inductor ↔ Crystal / Antenna / Analog Sensor`（最小隔离距目标 ≥ 8 mm）。
4. **双面布局智能决策（针对高密度单面 > 55% 场景）**：
   - 当全部器件 courtyard 总面积占单面有效面积 > 55%（如一号靶机达到 **69.6%**）且允许双面贴装时，自动将大面积背置友好器件（`BatteryHolder BT1`、`SimCard CARD1`、部分去耦电容/测试点）分配至 `Bottom` 面，立刻将双面各自填充率压降至 **~35%~45%**，为 M2 自动布线预留充裕通道！同时支持 `--single-side` 强制全单面紧凑装箱对比。

---

## 三、GPU 64 种群物理感知自动布局引擎（`autopcb-place`）

### 3.1 三阶段混合求解架构

```mermaid
flowchart LR
    S0["1. 语义角色锚定与 64 种群多样化播种<br/>(天线/USB/安装孔/双面分区探索)"]
    S1["2. wgpu GPU 64 种群并行物理力场演化<br/>(64 候选 × N 器件同时在显存中并行评估<br/>HPWL + 重叠惩罚 + 越界 + EMC 排斥 + 边缘吸引)"]
    S2["3. Top-K 确定性 0 重叠合法化与旋转寻优<br/>(精确 AABB 分离 + 板框内投影 + 0/90/180/270° 旋转降线长 + 0.1mm 网格对齐)"]
    S3["4. 焊盘世界坐标同步 & 帕累托多方案交付<br/>(回写 CanonicalBoard + 输出 Review Studio HTML)"]
    S0 --> S1 --> S2 --> S3
```

### 3.2 GPU 64 种群并行代价评估与梯度推进（`place_step.wgsl`）
- **显存数据结构**：
  - `pops[64 * N]`：每个候选种群中每个器件的 `(cx, cy, hw, hh, side, fixed_mask, role_flags)`；
  - `nets` 压缩邻接表（剔除超大全局地网 `GND` 防止塌缩，保留加权信号/电源/差分/亲和超边）；
- **GPU 并行粒度**：每个工作组处理多个 `(pop_id, comp_id)`，一次 Dispatch 同时计算 64 套方案的：
  1. **加权线长吸引力（Weighted HPWL / Quadratic Wirelength Gradient）**；
  2. **同面器件 Courtyard 软重叠排斥力**（随退火步数从弱到强平滑增大，避免早期锁死）；
  3. **板框内推力 & 边缘器件贴边引力**；
  4. **EMC/热敏感对排斥力**；
- 在 GTX 1060 6GB 上，64 种群 × 168 器件 × 200 轮物理退火演化总耗时仅需 **~100~300 ms**！

### 3.3 确定性 0 重叠合法化器（Zero-Overlap Legalizer）
在筛选出 GPU 演化总代价最优的 Top-K 候选后，在 Rust CPU 上执行确定性合法化：
1. **大器件优先固定顺序（Macro-First Legalization）**：按面积降序依次将大模块（`BT1`、`U11`、`E1`、`CARD1`、`USB1`、`U10`）投影至板内无重叠位置；
2. **多轮最小位移分离 + 局部网格螺旋搜索（Spiral Search）**：确保 **100% 器件严格位于板框有效安全区内** 且 **任意同面两器件 courtyard 重叠面积 = 0.000 mm²**（预留可配置装配间隙如 `0.35 mm`）；
3. **4 向正交旋转微调（0°/90°/180°/270°）**：在不引入新重叠前提下选择使连接飞线最短的朝向；
4. **焊盘世界坐标全量同步**：同步更新 `Component.origin/rotation/side` 以及其所有 `Pad.position/rotation/copper_layers`，保证输出 `.kicad_pcb`、Gerber 与 M0 DRC 完全自洽！

---

## 四、轻量交互式可视化审阅端 v0.1（Zero-Dependency HTML5 Review Studio）

为了让你能**立刻用浏览器直接肉眼检查 168 器件自动布局成果**，M1 同步交付单文件自包含交互审阅端（`autopcb place ... --html review_studio.html`）：
- 内嵌完整板框、Top/Bottom 器件封装轮廓与焊盘、按功能聚类着色的模块标签、半透明飞线网（Ratsnest）、五维体检评分卡与风险高亮标记；
- 支持鼠标滚轮缩放/拖拽平移、Top/Bottom/飞线/功能分区/风险热区一键图层开关、点击任意器件高亮其全部互联网络与 LCSC 料号。
