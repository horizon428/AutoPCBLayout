# AutoPCB Compiler — M0 阶段代码级技术架构详设（v1.0）

> **阶段定位**：M0（内核与验证器闭环 · Verifier First）  
> **上位基线**：[whitepaper_v1.md](./whitepaper_v1.md)  
> **核心目标**：在不引入复杂自动布局布线之前，率先跑通 **Rust 确定性定点几何底座 → KiCad 8/9 & 立创 `.epro` 双向无损读写 → 零开销 `ComputeBackend` 路由层（`wgpu` + `CPU-SIMD` + `CUDA` 预留）→ GPU 精确 DRC/DFM + 2.5D 电热耦合验证 → 标准化体检报告与 Gerber 一键出厂导出** 的完整闭环，建立“算得准、算得快、读写无损”的工程地基。

---

## 一、Cargo Workspace 结构与依赖拓扑

整个 M0 工程采用严格的**无环分层 Rust Cargo Workspace**，保证核心几何与 IR 零外部运行时依赖、计算后端完全可插拔、IO 适配器与物理求解器彻底解耦。

### 1.1 目录与 Crate 划分

```text
AutoPCBLayout/
├── Cargo.toml                         # Workspace 清单与统一版本锁定
├── docs/
│   ├── whitepaper_v1.md               # 产品与技术白皮书 v1.0
│   └── m0_architecture_spec.md        # 本文档
├── crates/
│   ├── autopcb-geom/                  # [L0] 纯确定性定点整数几何内核 (i64 nm, 无 I/O, 无 GPU)
│   ├── autopcb-ir/                    # [L1] Canonical Board IR, Intent IR, SoA 视图, 评分报告 Schema
│   ├── autopcb-io/                    # [L2] KiCad 8/9, 立创 .epro 双向读写 + Gerber X2/Excellon/BOM/CPL 导出
│   ├── autopcb-compute/               # [L2] ComputeBackend Trait, ComputeRouter, GPU POD 对齐结构
│   ├── autopcb-backend-cpu/           # [L3] Rayon CPU-SIMD 精确参考后端 (兜底 + GPU 黄金真值校验基准)
│   ├── autopcb-backend-wgpu/          # [L3] 默认跨平台 GPU 后端 (wgpu + WGSL DRC & 2.5D 电热求解器)
│   ├── autopcb-backend-cuda/          # [L3] CUDA Turbo 预留骨架 (feature = "cuda", cudarc Trait 绑定)
│   ├── autopcb-verify/                # [L4] 验证管线编排: DRC/DFM + 电热 + CPWG/回流跨分割 + 五维打分归因
│   └── autopcb-cli/                   # [L5] Headless CLI + MCP Server (JSON-RPC 2.0)
└── benchmarks/
    ├── corpus_manifest.toml           # 30 块开源 STM32/ESP32 2/4 层基准板清单与预期指标
    └── golden_cases/                  # 精确解析解验证算例 (直条铜皮压降/温升、极限间距 DRC 等)
```

### 1.2 依赖拓扑图（严禁反向或循环依赖）

```mermaid
flowchart BT
    GEOM["autopcb-geom<br/>(i64 nm 定点几何)"]
    IR["autopcb-ir<br/>(Canonical IR + SoA + Schema)"]
    IO["autopcb-io<br/>(KiCad / .epro / Gerber)"]
    COMP["autopcb-compute<br/>(ComputeBackend Trait + Router)"]
    CPU["autopcb-backend-cpu<br/>(Rayon 真值参考后端)"]
    WGPU["autopcb-backend-wgpu<br/>(WGSL 默认跨平台后端)"]
    CUDA["autopcb-backend-cuda<br/>(feature-gated 预留)"]
    VER["autopcb-verify<br/>(验证管线 + 五维评分)"]
    CLI["autopcb-cli<br/>(CLI + MCP Server)"]

    IR --> GEOM
    IO --> IR
    COMP --> IR
    CPU --> COMP
    WGPU --> COMP
    CUDA --> COMP
    VER --> COMP
    VER --> IR
    CLI --> VER
    CLI --> IO
    CLI --> CPU
    CLI --> WGPU
    CLI -. "optional feature" .-> CUDA
```

### 1.3 核心第三方 Crate 选型原则

坚持**纯 Rust、零 C++ 复杂工具链编译坑、确定性强**的选型标准：

| 领域 | 选型 Crate | 选型理由 |
| :--- | :--- | :--- |
| 句柄与内存池 | `slotmap` | 强类型代际索引（`new_key_type!`），避免悬垂指针且底层为连续 `Vec` |
| 整数多边形布尔/偏置 | `i_overlay` / `i_float` | 纯 Rust 整数扫描线布尔与偏置算法，确定性强、性能优于 C++ Clipper2 且无 FFI |
| 解析器（S-Expr） | `winnow` | 现代零拷贝 Rust 解析组合子，高速流式解析 KiCad S-Expression 并保留源码位置 |
| `.epro` 压缩与 JSON | `zip` + `serde` + `serde_json` | 零依赖解压立创 `.epro` 并流式反序列化 NDJSON |
| GPU 与内存对齐 | `wgpu` + `bytemuck` + `pollster` | 跨平台 Vulkan/DX12/Metal 无头计算；`bytemuck` 编译期强制检查 POD 零拷贝安全 |
| CPU 并行兜底 | `rayon` | 数据并行迭代器，用于 CPU 参考后端与制造包并行生成 |
| Schema 与哈希 | `schemars` + `blake3` | 自动生成 AI 友好的 JSON Schema；`blake3` 用于板卡状态与脏区快速指纹 |
| CLI 与日志 | `clap` + `tracing` + `thiserror` | 标准 CLI 解析、分阶段耗时 Flamegraph 级埋点、结构化错误码 |

---

## 二、L0：确定性定点几何内核（`autopcb-geom`）

### 2.1 坐标约定与定点单位

- **唯一内部单位**：`Nm(i64)`，1 单位 = $1\text{ nm} = 10^{-6}\text{ mm}$。
  - `1 mm = 1_000_000 nm`（精确整数）；
  - `1 mil = 25_400 nm`（精确整数）；
  - `0.1 mil = 2_540 nm`（精确整数）。
- **防溢出运算**：所有距离平方、叉积、点积内部提升至 `i128` 计算，对于 $10\text{ m} \times 10\text{ m}$ 级别的电路板也绝不溢出。
- **唯一内部坐标系**：右手笛卡尔坐标系（**原点左下角，X 向右，Y 向上，角度逆时针为正，单位微度 `MicroDeg(i32)`**，其中 $360^\circ = 360\_000\_000$）。
  - KiCad 与立创 EDA 的 Y 轴向下特性**严格限制在 `autopcb-io` 边界做镜像转换**，内核永不出现双坐标系混用。

### 2.2 核心几何图元代码定义

```rust
// crates/autopcb-geom/src/lib.rs

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Nm(pub i64);

impl Nm {
    pub const ZERO: Self = Self(0);
    pub const fn from_mm(mm: i64) -> Self { Self(mm * 1_000_000) }
    pub const fn from_um(um: i64) -> Self { Self(um * 1_000) }
    pub const fn from_mil_tenths(tenths: i64) -> Self { Self(tenths * 2_540) }
    pub fn from_mm_f64(mm: f64) -> Self { Self((mm * 1_000_000.0).round() as i64) }
    pub fn to_mm_f64(self) -> f64 { self.0 as f64 / 1_000_000.0 }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Point2 {
    pub x: Nm,
    pub y: Nm,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BBox2 {
    pub min: Point2,
    pub max: Point2,
}

/// 焊盘与异形铜图元一等公民（绝不简化为纯矩形）
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PadShape {
    Circle { diameter: Nm },
    Rect { width: Nm, height: Nm },
    RoundRect { width: Nm, height: Nm, corner_radius: Nm },
    Oval { width: Nm, height: Nm },
    CustomPolygon { outline: Vec<Point2> },
}

/// 钻孔与槽孔规格（涵盖 NPTH/PTH 椭圆形槽孔）
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DrillSpec {
    pub diameter: Nm,
    /// 若为 Some，表示沿局部 X 轴拉长的槽孔总长度（length > diameter）
    pub slot_length: Option<Nm>,
    pub plated: bool,
    pub offset: Point2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolygonWithHoles {
    pub outer: Vec<Point2>,       // 逆时针 (CCW)
    pub holes: Vec<Vec<Point2>>,  // 顺时针 (CW)
}
```

### 2.3 精确几何原语（M0 必备）
- `dist_sq_point_segment(p, a, b) -> u128` & `dist_sq_segment_segment(a0, a1, b0, b1) -> u128`（全 `i128` 精确计算，DRC 窄相黄金基准）。
- `arc_to_polyline(center, radius, start, sweep, max_chord_err: Nm) -> Vec<Point2>`（最大弓高误差默认 `5_000 nm` = 5μm，用于将圆弧无损降维至 GPU 线段或铜皮边界）。
- `polygon_offset` & `polygon_boolean`（封装 `i_overlay`，支持阻焊开窗膨胀、孤岛检测、铜皮与板边裁剪）。

---

## 三、L1：Canonical Board IR、SoA 视图与报告 Schema（`autopcb-ir`）

系统采用 **“双视图数据模型”**：
1. **逻辑实体视图（`CanonicalBoard`）**：基于 `SlotMap` 强类型句柄，承载完整电气连接、结构边界、EDA 私有扩展字段与约束意图，面向 IO 读写与未来 M1/M2 编辑。
2. **扁平 SoA 视图（`SoABoardView`）**：由 `CanonicalBoard` 按需“编译”生成的只读连续数组，带 `board_hash`（BLAKE3）与 4mm×4mm 脏瓦片掩码，专供 GPU/CPU 批量计算零拷贝消费。

### 3.1 `CanonicalBoard` 核心数据结构

```rust
// crates/autopcb-ir/src/board.rs
use slotmap::{new_key_type, SlotMap};
use autopcb_geom::{Nm, Point2, BBox2, PadShape, DrillSpec, PolygonWithHoles};

new_key_type! {
    pub struct NetId;
    pub struct ComponentId;
    pub struct PadId;
    pub struct TrackId;
    pub struct ViaId;
    pub struct ZoneId;
    pub struct KeepoutId;
}

/// 32 位层掩码（支持最多 32 铜层，V1 常规使用 bit 0..3）
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CopperLayerMask(pub u32);

#[derive(Clone, Debug)]
pub struct Stackup {
    pub layers: Vec<StackupLayer>,
    pub total_thickness: Nm,
}

#[derive(Clone, Debug)]
pub struct StackupLayer {
    pub index: u8,                     // 0 = Top(F.Cu), N-1 = Bottom(B.Cu)
    pub name: String,
    pub kind: LayerKind,               // Copper | Core | Prepreg | SolderMask
    pub thickness: Nm,                 // 1oz = 35_000 nm, 2oz = 70_000 nm
    pub epsilon_r: f32,                // FR-4 ~ 4.4..4.6
    pub thermal_conductivity: f32,     // Cu: 385.0 W/(m·K), FR-4: 0.35 W/(m·K)
    pub electrical_conductivity: f32,  // Cu@20C: 5.8e7 S/m
}

#[derive(Clone, Debug)]
pub struct CanonicalBoard {
    pub metadata: BoardMetadata,
    pub stackup: Stackup,
    /// 板框与内部机械挖空（如隔离槽、安装大孔）
    pub outline: PolygonWithHoles,
    pub nets: SlotMap<NetId, Net>,
    pub components: SlotMap<ComponentId, Component>,
    pub pads: SlotMap<PadId, Pad>,
    pub tracks: SlotMap<TrackId, Track>,
    pub vias: SlotMap<ViaId, Via>,
    pub zones: SlotMap<ZoneId, CopperZone>,
    pub keepouts: SlotMap<KeepoutId, KeepoutRegion>,
    pub silkscreen: Vec<SilkscreenItem>,
    pub intent: CircuitIntentIR,
    /// 保留 KiCad / .epro 私有字段，保障 Round-Trip 无损回写
    pub vendor_extensions: VendorExtensionStore,
}

#[derive(Clone, Debug)]
pub struct Component {
    pub designator: String,            // "U1", "R12", "MOD1"
    pub value: String,                 // "STM32F407VET6", "ESP32-WROOM-32E"
    pub footprint_name: String,
    pub lcsc_part: Option<String>,     // 立创 .epro 直提 "Cxxxxx"，用于功耗与约束查表
    pub side: BoardSide,               // Top | Bottom
    pub origin: Point2,
    pub rotation_udeg: i32,
    pub pads: Vec<PadId>,
    pub courtyard: BBox2,
    pub power_dissipation_mw: Option<f32>, // 热源功耗（mW），优先由 Intent/器件库注入
}

#[derive(Clone, Debug)]
pub struct Pad {
    pub component: ComponentId,
    pub number: String,
    pub net: Option<NetId>,
    pub position: Point2,              // 世界坐标（已应用器件平移与旋转）
    pub rotation_udeg: i32,
    pub shape: PadShape,
    pub drill: Option<DrillSpec>,
    pub copper_layers: CopperLayerMask,
    pub solder_mask_margin: Nm,
}

#[derive(Clone, Debug)]
pub struct Track {
    pub net: Option<NetId>,
    pub layer: u8,
    pub width: Nm,
    pub geometry: TrackGeometry,       // Line { p0, p1 } | Arc { center, radius, start, sweep }
}

#[derive(Clone, Debug)]
pub struct Via {
    pub net: Option<NetId>,
    pub position: Point2,
    pub outer_diameter: Nm,
    pub drill_diameter: Nm,
    pub start_layer: u8,
    pub end_layer: u8,
    pub plating_thickness: Nm,         // 默认 25_000 nm (25μm) 用于电热圆筒截面积计算
}
```

### 3.2 `CircuitIntentIR` 与 `FabProfile`（M0 最小完备集）

```rust
// crates/autopcb-ir/src/intent.rs

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct CircuitIntentIR {
    pub power_rails: Vec<PowerRailConstraint>,
    pub diff_pairs: Vec<DiffPairConstraint>,
    pub rf_modules: Vec<RfModuleConstraint>,
    pub thermal_sources: Vec<ThermalSourceSpec>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct PowerRailConstraint {
    pub net_name: String,
    pub voltage_v: f32,                // ≤ 24.0
    pub max_current_a: f32,            // ≤ 5.0
    pub max_ir_drop_mv: f32,           // 默认如 100.0 mV
    pub max_temp_rise_c: f32,          // 默认如 25.0 °C
    pub source_pins: Vec<PinRef>,      // 电流注入端（如 24V 接插件或 DCDC 输出电感）
    pub sink_pins: Vec<PinRef>,        // 电流吸收端（如负载/驱动芯片）
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct RfModuleConstraint {
    pub designator: String,            // 如 "U_WIFI"
    pub module_model: String,          // 如 "ESP32-WROOM-32E"
    pub antenna_keepout_poly: Vec<[f64; 2]>, // mm 坐标，强制禁铜/禁走线
    pub feed_net_name: Option<String>, // 若外接 IPEX/SMA，要求 50Ω CPWG
    pub target_impedance_ohm: f32,     // 默认 50.0
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct FabProfile {
    pub name: String,                  // "jlcpcb_2l_standard" | "jlcpcb_4l_jlc04161h"
    pub min_trace_width_nm: i64,       // 127_000 (5 mil)
    pub min_clearance_nm: i64,         // 127_000 (5 mil)
    pub min_via_drill_nm: i64,         // 300_000 (0.3 mm)
    pub min_via_annular_ring_nm: i64,  // 130_000 (0.13 mm)
    pub min_hole_to_copper_nm: i64,    // 254_000 (0.254 mm)
    pub min_edge_clearance_nm: i64,    // 300_000 (0.3 mm)
    pub min_solder_mask_bridge_nm: i64,// 100_000 (0.1 mm)
    pub forbid_silkscreen_on_pad: bool,
}
```

---

## 四、L2：双 P0 EDA 适配器与制造包导出（`autopcb-io`）

### 4.1 统一 IO Trait 设计

```rust
pub trait BoardImporter: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn detect(&self, path: &Path) -> bool;
    fn import(&self, path: &Path) -> Result<CanonicalBoard, IoError>;
}

pub trait BoardExporter: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn export(&self, board: &CanonicalBoard, out_path: &Path) -> Result<(), IoError>;
}
```

### 4.2 P0 适配器 1：KiCad 8/9 双向无损读写（`autopcb-io/src/kicad`）
- **解析器架构**：基于 `winnow` 构建两层解析：
  1. `SExpr` 通用树（保留原子 Token、字符串、注释及顺序）；
  2. 强类型提取器：将 `(kicad_pcb (version ...) (layers ...) (net ...) (footprint ...) (segment ...) (arc ...) (via ...) (zone ...) (gr_line ...))` 映射到 `CanonicalBoard`。
- **关键工程细节**：
  - **三点圆弧还原**：KiCad `arc` 用 `(start x y) (mid x y) (end x y)` 表示，解析时通过 `i128` 外心公式精确还原圆心、半径与扫描角。
  - **焊盘全局变换**：KiCad 封装内焊盘为局部坐标 + 封装旋转角，解析器统一将 `Pad.position` 变换为板级世界坐标，同时缓存局部坐标供无损写回。
  - **无损回写策略**：在 `VendorExtensionStore` 中保存原始 `SExpr` 骨架与节点 UUID（`(uuid "...")`）；导出 `.kicad_pcb` 时按 UUID 仅替换修改过的图元，未动过的标注、图纸框、3D 模型路径 100% 原样保留。

### 4.3 P0 适配器 2：立创 EDA 专业版 `.epro` 双向读写（`autopcb-io/src/epro`）
- **`.epro` 文件结构解剖**：本质为标准 ZIP 包：
  - `project.json`：工程元信息、原理图与 PCB 文件索引；
  - `PCB/<uuid>.epcb`：按行存储的 JSON Array 记录（NDJSON 风格），核心记录头包括 `["HEAD", ...]`、`["LAYER", ...]`、`["NET", ...]`、`["COMPONENT", ...]`、`["PAD", ...]`、`["LINE", ...]`、`["ARC", ...]`、`["VIA", ...]`、`["POUR", ...]`、`["POLY", ...]`、`["ATTR", ...]`；
  - `FOOTPRINT/<uuid>.efoo` / `DEVICE/*.json`：器件封装与 **LCSC 料号（`Supplier Part: Cxxxxx`）**。
- **关键工程细节**：
  - **单位与坐标系校准**：立创专业版 `.epcb` 内部坐标以 `mil`（或 `10mil` 历史版本，由 `HEAD` 单元字段声明）浮点存储，解析时按声明系数精确换算为 `Nm(i64)` 并统一翻转 Y 轴至内部右手系。
  - **铜皮与铺铜孔洞**：直接解析 `POUR` 的边界多边形与已填充结果，若存在未填充铺铜则由 `autopcb-geom` 的 `i_overlay` 引擎按规则实时重建。
  - **LCSC 料号红利提取**：解析 `COMPONENT` 的 `ATTR` 时自动抽取 `LCSC Part`、`Manufacturer Part` 和 `Package` 填入 `Component.lcsc_part`，为 M0 功率源自动识别与 M1 电路语义理解铺路。

### 4.4 一键出厂制造包导出器（`autopcb-io/src/fab`）
- **Gerber X2 生成**：
  - 格式头：`%FSLAX46Y46*%`（公制毫米，前 4 位整数后 6 位小数 = 精确到 **1 nm**，与内部 `Nm(i64)` 零舍入无损对接！）；
  - 标准 Aperture 宏（`%AM...*%`）精确描述圆角矩形、椭圆形、异形焊盘；
  - X2 属性标签（`%TF.FileFunction,Copper,L1,Top*%`、`%TF.Part,Single*%`）兼容嘉立创、华秋、PCBWay 自动审单系统。
- **Excellon 钻孔文件**：分别输出 `PTH.drl`（金属化孔）与 `NPTH.drl`（非金属化孔），槽孔采用 `G85` 指令标准输出。
- **SMT 贴片 BOM & CPL**：默认按嘉立创 SMT 表头规范输出 `bom_jlcpcb.csv`（含 `LCSC Part #`）与 `cpl_jlcpcb.csv`。

---

## 五、L2/L3：零开销粗粒度异构计算路由层（`autopcb-compute`）

### 5.1 路由层核心 Trait 定义

路由粒度严格锁定在**完整求解 Pass** 层面，单次调用耗时在毫秒级，Rust 动态分发（`&dyn ComputeBackend`）开销 < 10 纳秒，运行时开销等价于 **0%**。

```rust
// crates/autopcb-compute/src/lib.rs

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Wgpu,      // V1 默认：Vulkan / DX12 / Metal
    Cuda,      // V2/Turbo 可选：NVIDIA 专享
    CpuSimd,   // 兜底、CI 自动化测试、GPU 算子真值校验基准
}

#[derive(Clone, Debug)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub device_name: String,
    pub vram_bytes: u64,
    pub max_storage_buffer_bytes: u64,
    pub supports_f32_atomics: bool,
}

/// GPU 侧驻留的已上传板卡句柄（支持增量脏区更新，避免重复拷贝）
pub struct BoardHandle(pub u64);

pub trait ComputeBackend: Send + Sync {
    fn capabilities(&self) -> &BackendCapabilities;

    /// 将 SoA 扁平几何视图上传/同步至设备内存
    fn upload_board(&self, soa: &SoABoardView) -> Result<BoardHandle, ComputeError>;
    fn release_board(&self, handle: BoardHandle);

    /// M0 原语 1：全板精确 DRC / DFM 检查（两阶段宽相+窄相）
    fn run_drc(
        &self,
        handle: BoardHandle,
        profile: &FabProfile,
    ) -> Result<Vec<RawDrcViolation>, ComputeError>;

    /// M0 原语 2：2.5D 直流压降 (IR-Drop) 与稳态热传导双向耦合求解
    fn solve_thermal_irdrop(
        &self,
        handle: BoardHandle,
        config: &ThermalIrDropConfig,
    ) -> Result<ThermalIrDropResult, ComputeError>;

    /// 预留给 M1/M2 的扩展原语（M0 默认返回 Unimplemented 或基础实现）
    fn build_sdf_cost_map(
        &self,
        handle: BoardHandle,
        resolution_nm: i64,
    ) -> Result<GridField2D, ComputeError>;
}
```

### 5.2 运行时能力路由器（`ComputeRouter`）

```rust
pub struct ComputeRouter {
    wgpu: Option<Arc<dyn ComputeBackend>>,
    cuda: Option<Arc<dyn ComputeBackend>>,
    cpu: Arc<dyn ComputeBackend>,
    policy: RoutingPolicy,
}

#[derive(Clone, Debug)]
pub enum RoutingPolicy {
    /// 自动路由：极小板卡(<200图元)走 CPU 免启动开销；常规走 Wgpu；若启用 CUDA 且超大规模走 CUDA
    Auto,
    Force(BackendKind),
    /// 双跑校验模式（CI 专用）：同时跑 GPU 与 CPU-SIMD，自动断言误差在阈值内
    VerifyAgainstCpu { max_relative_err: f32 },
}
```

> [!TIP]
> **`VerifyAgainstCpu` 双跑模式是 M0 最强的质量利器**：每一个 WGSL Compute Shader 在 CI 中都会与 `autopcb-backend-cpu` 跑同一份输入板卡，DRC 违例集合要求 **100% 精确一致**，2.5D 电热场节点值要求最大相对误差 **< 1e-4**，彻底杜绝 GPU Shader 隐蔽越界或同步竞态 Bug。

### 5.3 GPU 零拷贝 `std430` 对齐数据结构（杜绝 `vec3` 陷阱）

WGSL `storage` buffer 严格要求 16 字节对齐。在 `autopcb-compute/src/gpu_types.rs` 中全部采用 `bytemuck::Pod` + 显式填充，确保 Rust 与 WGSL 结构体字节级完全吻合：

```rust
/// 统一用于 GPU 碰撞/光栅化的扁平图元（固定 48 字节，16 字节严格对齐）
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPrimitive {
    /// 相对板框左下角原点的坐标（单位：0.1 μm，i32 可覆盖 ±214 米，精度 100nm！）
    pub p0_x: i32,
    pub p0_y: i32,
    pub p1_x: i32,
    pub p1_y: i32,
    pub half_width: i32,   // 半径或半宽（0.1 μm）
    pub extra_param: i32,  // 圆角半径 / 槽孔半长 / 钻孔半径
    pub layer_mask: u32,   // 所在铜层位掩码
    pub net_id: u32,       // 0 = 无网络，1..N = 压缩连续 Net 索引
    pub kind_flags: u32,   // bit 0..3: 0=Segment, 1=CirclePad, 2=RectPad, 3=RoundRect, 4=Via, 5=Hole
    pub entity_index: u32, // 回溯映射到 CanonicalBoard 实体 ID
    pub rot_cos_q15: i32,  // 旋转角定点余弦 (Q1.15)
    pub rot_sin_q15: i32,  // 旋转角定点正弦 (Q1.15)
}
```

> **为什么 GPU 侧用 `0.1 μm (i32)` 而 CPU 侧用 `1 nm (i64)`？**  
> WGSL 标准尚不支持原生 `i64` 原子/算术指令。以板框左下角为局部原点偏移后，`0.1 μm` 精度的 `i32` 可覆盖高达 ±214 米范围，且精度比 PCB 制造极限（~10 μm）仍高出 **100 倍**，完美绕开 WGSL 无 64 位整数的限制，同时将显存带宽减半！

---

## 六、L3：M0 两大 GPU 核心求解器算法详设（`autopcb-backend-wgpu`）

### 6.1 求解器 1：GPU 两阶段精确 DRC / DFM 引擎

针对 2/4 层 PCB 图元分布特点，采用 **两级空间哈希（常规图元 2mm 均匀网格 + 超大铜皮/板框大对象直检表）**，全流程 5 个 WGSL Compute Pass 在单次 `CommandEncoder` 中流水线提交，无中间回读 CPU：

```mermaid
flowchart LR
    P1["Pass 1: Cell Count<br/>每图元按膨胀 BBox<br/>原子累加落入网格计数"]
    P2["Pass 2: Prefix Sum<br/>GPU Blelloch Scan<br/>生成紧凑偏移数组"]
    P3["Pass 3: Scatter<br/>将图元索引写入<br/>平坦 Grid Entries 缓冲"]
    P4["Pass 4: Narrow-Phase DRC<br/>每图元仅查自身所占网格<br/>精确距离判定 + 规则矩阵"]
    P5["Pass 5: Dedup & Readback<br/>固定规则 id_a < id_b 去重<br/>仅回读违例列表 (几 KB)"]
    P1 --> P2 --> P3 --> P4 --> P5
```

- **避免重复上报的数学技巧**：在 Pass 4 中，仅当 `idx_a < idx_b` 且两图元交集 BBox 的最小网格坐标 `(min_gx, min_gy)` 等于当前线程网格 `(gx, gy)` 时才输出违例——无需任何哈希去重表即实现**零重复精确报告**！
- **M0 必检 DRC / DFM 规则集（8 大硬项）**：
  1. 同层异网铜间距（Track/Pad/Via/Zone 两两精确距离 < `min_clearance`）
  2. 最小线宽校验（Track width < `min_trace_width`）
  3. 过孔/焊盘最小钻孔与孔环宽度（Annular Ring < `min_via_annular_ring`）
  4. 钻孔/槽孔到异网铜间距（< `min_hole_to_copper`）
  5. 铜皮/走线/焊盘到板边及内部挖空安全距（< `min_edge_clearance`）
  6. 阻焊桥最小宽度（相邻焊盘阻焊开窗间距 < `min_solder_mask_bridge`）
  7. 丝印压焊盘/压钻孔检测（Silkscreen-to-SolderMask Overlap）
  8. **成品无线模组净空区合规性**（`RfAntenna` 区域内严禁任何铜层图元侵入）

### 6.2 求解器 2：GPU 2.5D 电热双向耦合 FVM 求解器

针对 V1 的 **24V / 5A 大电流与功率器件温升验证**，构建基于正交有限体积法（Finite Volume Method）的 **2.5D 层叠体网格求解器**。

#### 物理离散模型
- **网格划分**：将板卡外接矩形划分为 $N_x \times N_y \times N_{\text{layers}}$ 网格，默认分辨率 $\Delta x = \Delta y = 0.2\text{ mm}$（100×100mm 双层板仅 $500 \times 500 \times 2 = 500,000$ 单元，单 `f32` 场仅占 **2 MB 显存**）。
- **GPU 光栅化建网（Rasterize Pass）**：
  - 将每层走线、焊盘、已填充铜皮直接光栅化到各层网格，生成 `net_id_grid[x,y,l]` 与铜有效导通截面系数 `cu_fill[x,y,l]`。
  - 将所有过孔映射至垂直相邻层间的连接导电导 $G_{\text{via}}$ 与热导 $K_{\text{via}}$（按镀铜空心圆柱截面积计算：$A_{\text{via}} = \pi \cdot t_{\text{plate}} \cdot (D_{\text{drill}} - t_{\text{plate}})$）。
- **电域方程（每个大电流电源/地网络独立建立连通图求解）**：
  $$\sum_{j \in \mathcal{N}(i)} G_{ij}(T_i, T_j)\,(V_i - V_j) = I_{\text{inj}, i}$$
  - 平面相邻铜单元电导：$G_{\text{horiz}} = \sigma(T) \cdot t_{\text{Cu}}$（正方形网格 $\Delta x = \Delta y$ 恰好抵消！）。
  - 温度耦合电导率：$\sigma(T) = \frac{\sigma_{20^\circ\text{C}}}{1 + 0.00393 \cdot (T - 20)}$。
  - 边界条件：源引脚设为 Dirichlet 电压边界 $V = V_{\text{src}}$，负载引脚注入电流 $-I_{\text{load}}$（Neumann 边界）。
- **热域方程（全板所有铜层 + FR-4 介质层联合求解）**：
  $$\sum_{j \in \mathcal{N}_{\text{horiz}}(i)} K_{\text{horiz}, ij}(T_i - T_j) + \sum_{k \in \mathcal{N}_{\text{vert}}(i)} K_{\text{vert}, ik}(T_i - T_k) + h_{\text{eff}} \Delta x \Delta y (T_i - T_{\text{amb}}) = P_{\text{joule}, i} + P_{\text{comp}, i}$$
  - 层间 FR-4 垂直热导：$K_{\text{FR4}} = k_{\text{FR4}} \frac{\Delta x \Delta y}{d_{\text{core}}}$（遇过孔则并联加上 $K_{\text{via}}$）。
  - 顶/底层表面自然对流 + 辐射等效系数：$h_{\text{eff}} \approx 12.5\text{ W/(m}^2\cdot\text{K)}$（可由用户配置风冷参数）。
  - 焦耳热源：$P_{\text{joule}, i} = \frac{1}{2} \sum_{j} G_{ij} (V_i - V_j)^2$；器件热源 $P_{\text{comp}, i}$ 均匀分布到该器件焊盘及底部散热焊盘覆盖的网格单元。

#### GPU 加速数值算法：Geometric Multigrid V-Cycle（解决收敛慢的核心）
单纯 Jacobi/Gauss-Seidel 在 50 万网格上需要数万次迭代；采用 **4 层几何多重网格 V-Cycle（500×500 → 250×250 → 125×125 → 62×62）**，每层使用 **Red-Black Gauss-Seidel（红黑棋盘格并行平滑）**，最粗层（62×62 = 3844 单元）仅需少量迭代即可精确求解：
- **收敛速度**：单次电域或热域求解仅需 **12~20 个 V-Cycle** 即可使相对残差 $< 10^{-5}$。
- **电-热双向外循环**：电域求 $V$ → 计算 $P_{\text{joule}}$ → 热域求 $T$ → 更新 $\sigma(T)$，外循环 **3 次**即完全收敛（温升变化 < 0.05℃）。
- **性能预期**：RTX 4080/4090 上 50 万单元总耗时 **30 ~ 80 ms**，中端集显/Apple M3 上 **< 250 ms**。

---

## 七、L4/L5：验证编排、五维评分与 AI 接口（`autopcb-verify` & `autopcb-cli`）

### 7.1 准静态高速/无线与回流检查（M0 CPU 轻量精确模块）
- **50Ω CPWG 共面波导校验**：对标注为成品模组 RF 馈线的线段，提取其宽度 $W$、两侧到地铜皮间隙 $G$ 及板厚 $H$、$\varepsilon_r$，用椭圆积分解析公式计算特征阻抗 $Z_0$，若偏离 $50\Omega \pm 10\%$ 或两侧缺少接地缝合过孔，生成带具体修正宽度的风险项。
- **USB/CAN/RS-485 差分对检查**：自动配对并计算线长差 $\Delta L$、线间距一致性与平行耦合度。
- **回流路径跨分割检查（Return Path Discontinuity）**：对每一条高速/差分线段，沿线每 `0.2 mm` 采样点向下/向上投影到参考地层铜皮掩码，检测是否存在未覆铜缝隙并累计跨分割总长度。

### 7.2 标准化 AI 友好体检报告 Schema（`review_report.json`）

```json
{
  "schema_version": "1.0.0",
  "board_hash": "blake3:8f4e2a...",
  "fab_profile": "jlcpcb_2l_standard",
  "fab_gate_passed": false,
  "overall_score": 78,
  "dimension_scores": {
    "power_and_thermal": 84,
    "emc_and_return_path": 65,
    "si_and_rf": 92,
    "dfm_margin": 88,
    "layout_craft": 76
  },
  "physics_summary": {
    "max_temp_c": 61.4,
    "ambient_temp_c": 25.0,
    "worst_ir_drop": { "net": "+24V_IN", "drop_mv": 68.5, "current_a": 4.8 }
  },
  "risk_items": [
    {
      "id": "RISK-001",
      "severity": "high",
      "category": "emc_and_return_path",
      "score_impact": -18,
      "location_mm": [42.5, 18.2],
      "bbox_mm": [40.1, 16.8, 44.9, 19.6],
      "affected_entities": ["track:124", "track:125", "net:USB_DP", "net:USB_DM"],
      "summary_zh": "USB 差分对下方参考地被电源线截断（跨分割 4.2mm），可能引起通信丢包或辐射超标。",
      "suggested_actions": [
        { "action_id": "reroute_power_detour", "label_zh": "微调底部电源走线绕开差分对投影区", "est_score_gain": 15 },
        { "action_id": "upgrade_4l", "label_zh": "切换为标准 4 层板（预计打样 +¥30，获得完整地平面）", "est_score_gain": 22 }
      ]
    }
  ],
  "overlays": {
    "thermal_grid_bin": "overlays/thermal_f32.bin",
    "ir_drop_grid_bin": "overlays/irdrop_f32.bin",
    "grid_meta": { "origin_mm": [0.0, 0.0], "step_mm": 0.2, "nx": 500, "ny": 500, "layers": 2 }
  }
}
```

### 7.3 CLI 与 MCP Server（M0 首批工具集）

- **Headless CLI 命令**：
  - `autopcb inspect <input.kicad_pcb|input.epro>` — 输出板卡摘要、层叠、器件/网络统计及 LCSC 料号清单；
  - `autopcb verify <input> --intent intent.json --profile jlcpcb_2l --backend auto --out ./report/` — 执行全套验证，输出 `review_report.json` 与热/压降切片；
  - `autopcb convert <input> --to <output.kicad_pcb|output.epro>` — 验证双 P0 格式双向转换无损度；
  - `autopcb export-fab <input> --out ./fab_bundle.zip` — 一键输出 Gerber X2 + Excellon + BOM + CPL；
  - `autopcb mcp-serve` — 启动标准 stdio MCP Server。
- **M0 MCP Tools**：`inspect_board`、`verify_board`、`export_fab_bundle`。

---

## 八、黄金测试体系与 M0 分阶段实施排期

### 8.1 四层质量门禁（Test Pyramid）
1. **L1 解析解黄金算例（`benchmarks/golden_cases/`）**：
   - *单直条 1oz 铜皮（100mm × 2mm，5A 恒流）*：校验解析理论压降与理论温升（对比 IPC-2152 曲线，误差须 < 5%）；
   - *双层过孔串联电阻*：校验 0.3mm 镀铜孔电热阻解析值（误差 < 2%）；
   - *极限 DRC 图形*：0.126mm（必报错）vs 0.127mm（必通过）边界精确到 `100 nm`。
2. **L2 双 P0 Round-Trip 回归**：对 KiCad 与 `.epro` 测试板执行 `Import → Export → Re-Import`，断言所有焊盘坐标、网络拓扑、走线几何 `BLAKE3` 哈希一致。
3. **L3 CPU-SIMD vs `wgpu` 一致性断言**：CI 强制开启 `VerifyAgainstCpu` 模式，确保 GPU 计算结果零漂移。
4. **L4 30 块真实开源板语料库验证**：收集 30 块真实开源 STM32/ESP32/电机驱动/工控 2 层与 4 层板（涵盖 KiCad 与立创开源硬件平台），对照 KiCad 原生 DRC 核验漏报率 = **0%**、误报率 < **1%**，单板总验证耗时稳定 **< 2 秒**。

### 8.2 M0 分 Sprint 实施计划（预计 5 个开发周期）

| Sprint | 目标模块 | 核心交付与验收节点 |
| :--- | :--- | :--- |
| **Sprint 1** | `autopcb-geom` + `autopcb-ir` | 完成 `Nm(i64)` 定点几何库、精确距离原语、`i_overlay` 集成、`CanonicalBoard` 与 `SoABoardView` 转换及单元测试 |
| **Sprint 2** | `autopcb-io`（KiCad + `.epro` + Gerber） | 跑通 KiCad 8/9 双向解析、立创 `.epro` 解析（含 LCSC 料号提取）与 Gerber X2/Excellon 导出，通过 Round-Trip 测试 |
| **Sprint 3** | `autopcb-compute` + `backend-cpu` + `backend-wgpu` (DRC) | 完成 `ComputeBackend` 路由层与 `CUDA` Feature 骨架；实现 CPU 参考 DRC 与 WGSL 5-Pass 空间哈希 DRC，双跑 100% 一致 |
| **Sprint 4** | `backend-wgpu`（2.5D 电热 FVM 多重网格） | 实现 GPU 光栅化建网 + 4 层 V-Cycle 红黑平滑电热双向耦合求解器，通过直条铜皮与过孔解析解误差 < 5% 验收 |
| **Sprint 5** | `autopcb-verify` + `autopcb-cli` + 30 板基准测试 | 完成 CPWG/差分/跨分割检查、五维评分与中文归因、CLI + MCP Server，在 30 块开源板语料库上完成性能与精度压测封版 |
