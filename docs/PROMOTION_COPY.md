# 📣 AutoPCB Compiler 多平台开源推广文案包

> 使用说明：发布前将所有 `<YOUR_GITHUB_URL>` 替换为你的真实仓库地址，并强烈建议配 **2–3 张 `review_studio.html` 实拍截图/录屏 GIF**（展示 168 器件从一团飞线 → 71 秒编译成 5 档线宽 45° 规整走线 + 放大 QFN/无线模组焊盘细节），转化率会提升 **5–10 倍**！

---

## 0. GitHub 仓库主页元数据（直接复制到 Repo Settings）

- **Description（一句话简介）**：
  `AI-native, Rust + GPU (wgpu) physical PCB compiler — end-to-end semantic placement, push-and-shove multi-width routing, SI co-optimization, DRC/thermal verification & MCP server for KiCad and EasyEDA Pro.`
- **Topics（推荐标签）**：
  `pcb` `eda` `kicad` `easyeda` `rust` `wgpu` `autorouter` `placement` `hardware` `mcp` `signal-integrity` `gpu-computing`

---

## 1. Hacker News (`Show HN`) — 极客/开源硬核开发者首选

**Title:**
> Show HN: AutoPCB – An AI-native, Rust + GPU (wgpu) physical PCB compiler for KiCad & EasyEDA Pro

**Body:**
Hi HN,

Software engineers have `rustc` and `LLVM` to compile high-level intent into verified machine code in seconds. Hardware engineers still drag 200+ footprints and route hundreds of tracks manually for days — and most existing autorouters fail on real embedded boards because placement, signal integrity, thermal/IR-drop, and routing live in disconnected silos.

I've been building **AutoPCB Compiler** — an open-source (MIT/Apache-2.0), 100% safe Rust (`#![forbid(unsafe_code)]`) + cross-platform GPU (`wgpu` WGSL) physical PCB compiler:

`<YOUR_GITHUB_URL>`

**What it actually does today (12 crates, headless CLI + MCP Server):**
- **Semantic Analyzer (`autopcb-semantic`)**: Infers component roles (MCU, RF module, antenna, crystal, power IC, SIM, USB), clusters functional blocks from schematics/netlists, identifies the central Hub IC, and assigns P0–P3 SI priority + 5 trace-width tiers (`0.50 / 0.35 / 0.25 / 0.20 / 0.15 mm`).
- **GPU 64-Population Hub-Centric Placer (`autopcb-place`)**: Evolves 64 parallel populations on GPU, places/orients the Hub IC near board center, projects functional blocks along exact pin faces, packs SMD passives into collinear rows/cols, and runs `<2 ms` all-pairs same-size component swaps to untangle crossings.
- **Closed-Loop Push-and-Shove + Bidirectional SI Co-Optimizer (`autopcb-route`)**: Multi-width 45° PathFinder router + topological trace Push-and-Shove + 45° bend-minimized glossing + cascaded component Push-and-Shove (depth ≤ 3). Each round evaluates a `<1 ms` whole-board SI energy model (completion, detour, via inductance, bends, parallel crosstalk) to decide Forward+ vs Reverse/Orthogonal adjustments.
- **GPU/CPU Parity Verifier (`autopcb-verify`, `autopcb-backend-wgpu`)**: 1 nm fixed-point DRC + 2.5D Multigrid thermal/IR-drop FVM + 50Ω CPWG impedance + single-file HTML5 Canvas Review Studio + JLCPCB Gerber/BOM/CPL ZIP export.

**Real-world 168-component NB-IoT + RP2040 2-layer board benchmark (GTX 1060 6GB, zero manual edits, 71 s):**
- 0 overlaps / 0 outline OOB, **88.0%** SMD row/col alignment (vs 83.3% human reference)
- Non-GND Pin-HPWL: **1995 mm** (vs 1919 mm human reference — within 3.9%)
- Routed 45° copper: **2307 mm** (26.9% shorter than human's 3158 mm), **1.029x** avg detour ratio
- **89.7%** unattended completion (P1 power trunks **97.3%**, P0 critical RF/clk/diff using only 4 vias across 14 nets)
- M0 DRC risks reduced from 424 → **49** localized `0.117–0.125 mm` margins

**Honest gaps & where we'd love collaborators:**
We're at v0.1.0-alpha. Closing the final ~10% dense `0.40 mm` QFN-56 fanout, building a sub-grid post-route geometry legalizer for guaranteed 0-DRC sign-off, and adding coupled differential-pair / 4-layer routing are our immediate milestones. Would love feedback from PCB engineers, Rust/GPU devs, and EDA researchers!

---

## 2. X / Twitter 首发 Thread（4 条连发，适合带截图+GIF）

**Tweet 1 (Hook + 实测对比图):**
> Software has LLVM. Hardware still drags 200 footprints by hand for days.
>
> Today I'm open-sourcing **AutoPCB Compiler** — an AI-native, 100% safe Rust + GPU (`wgpu`) physical PCB compiler for KiCad & EasyEDA Pro.
>
> On a real 168-component IoT board (RP2040 QFN-56 + NB-IoT + RF antenna): **71 seconds**, 0 overlaps, **88% SMD alignment**, **1.029x** detour, 5-tier trace widths (`0.50→0.15 mm`).
>
> GitHub: `<YOUR_GITHUB_URL>` 🧵👇

**Tweet 2 (核心算法揭秘):**
> Why do classic autorouters look like spaghetti? Because placement & routing don't talk to each other.
>
> AutoPCB runs a **closed-loop SI co-optimization cycle**:
> 1️⃣ GPU 64-pop Hub-centric pin-sector placement + `<2 ms` all-pairs swap
> 2️⃣ Multi-width 45° PathFinder + topological **Trace & Component Push-and-Shove**
> 3️⃣ `<1 ms` whole-board SI model (bends, vias, crosstalk) → Forward+ / Reverse gradient step!

**Tweet 3 (MCP + Review Studio 截图):**
> Built for BOTH human hardware engineers and AI Agents:
> - Native **MCP Server** (5 JSON-RPC tools) so Claude/Cursor/Antigravity can inspect, place, route, verify & export Gerbers autonomously
> - Zero-dependency **HTML5 Canvas Review Studio v0.5**
> - Exact 1 nm fixed-point GPU/CPU parity DRC + 2.5D Thermal/IR-drop FVM

**Tweet 4 (招募贡献者 CTA):**
> We're honest about v0.1.0-alpha: 89.7% unattended completion & 49 tiny `0.125mm` DRC spots left on a brutal 2-layer 0.40mm-pitch QFN board.
>
> Help us hit **100% + 0-DRC + 4-layer + Diff Pairs**!
> Looking for:
> 🦀 Rust / WGSL GPU devs
> 🔌 Hardware & PCB engineers (contribute open boards to OpenPCB-Bench!)
> 🧠 EDA / optimization researchers
>
> ⭐ Star & jump in: `<YOUR_GITHUB_URL>`

---

## 3. Reddit (`r/PrintedCircuitBoard` & `r/rust`)

**Title (`r/PrintedCircuitBoard`):**
> I open-sourced AutoPCB: a Rust + GPU physical PCB compiler (KiCad & EasyEDA Pro) — benchmarked head-to-head against a human-routed 168-component RP2040 + NB-IoT 2-layer board

**Title (`r/rust`):**
> AutoPCB Compiler: 12-crate `#![forbid(unsafe_code)]` Rust + wgpu (WGSL) physical PCB compiler (GPU placement, push-and-shove routing, 2.5D thermal FVM, MCP server)

*(正文可直接复用 Show HN 的精简版，在 `r/PrintedCircuitBoard` 重点强调“不吹牛、诚实展示 89.7% 通率与 49 处 0.125mm 间隙，邀请老硬件工程师来挑刺并贡献测试板”；在 `r/rust` 重点强调 `#![forbid(unsafe_code)]`、1nm `Nm(i64)` 定点几何、`wgpu` 5-Pass Spatial Hash DRC + Multigrid FVM 与零堆分配 A\*！)*

---

## 4. 知乎深度技术长文 / 问答（吸引国内顶尖 EDA 算法、Rust 与资深硬件工程师）

**标题建议：**
> **我用纯 Rust + GPU 写了一个开源“物理级 PCB 编译器”：168 器件双层物联网板 71 秒全自动布局布线，真刀真枪硬刚资深工程师人工版**

**正文核心框架：**
1. **痛点共鸣**：为什么 2026 年了，写代码有编译器和 AI，画 PCB 却还在手动拖 200 个 0402？传统自动布线器为什么拉出“盘丝洞”？因为它们只把器件当矩形方块、把布线当迷宫，不懂原理图功能块、不懂中心枢纽引脚朝向、不懂 5 档线宽与 SI 优先级。
2. **硬核架构拆解（开源 12 个 Rust Crate，全仓 `#![forbid(unsafe_code)]`）**：
   - **语义与优先级引擎**：直接解析 KiCad 8/9 与嘉立创 EDA 专业版（`.epro/.epro2` 含 `SCH_PAGE` 原理图坐标），自动识别中心枢纽 MCU、聚拢功能组块、划分 `P0(RF/差分/晶振)` 到 `P3` 四级优先级和 `0.50/0.35/0.25/0.20/0.15 mm` 五档线宽。
   - **GPU 64 种群 + 中心枢纽引脚扇区布图 + 同尺寸成对交换**：先定锚主控居中对准外设，外围组块沿引脚法向放射状展开，再用 `<2 ms` 同尺寸 SMD 成对交换瞬间消除绕回交叉，阻容行列对齐率做到 **88.0%**。
   - **闭环器件/走线推挤 + 正/反向 SI 梯度循环**：每轮同时进行元器件级联推挤与拓扑级走线推挤+45°拉直规整，`<1 ms` 测算整板 SI 能量（通率、绕行比、过孔、拐点、平行串扰），变优就正向推进、变差就自动回滚并反向/正交纠偏。
   - **GPU/CPU 一致性物理验证 + 原生 MCP Server**：1 nm 定点 DRC + 2.5D 多重网格热/压降 + 嘉立创一键 Gerber/BOM/CPL 包 + 浏览器即开的 Review Studio v0.5。
3. **不吹不黑的真实 168 器件商业板卡实测表**（贴出 README_CN 中的对比表格与 `review_studio.html` 实拍大图，坦诚展示当前的 `89.7%` 通率与 `49` 处 `0.125 mm` 局部间距）。
4. **开源招募（MIT / Apache-2.0 双协议）**：
   - 急需 **Rust/WGSL 开发者**、**EDA/优化算法同好**、**资深硬件工程师（哪怕只提 Issue 吐槽布局工艺、贡献一块开源 KiCad/立创板卡进压测集都是巨大贡献！）**。
   - 附上 GitHub 链接：`<YOUR_GITHUB_URL>`，求 Star & PR！

---

## 5. V2EX / 掘金 / 嘉立创开源硬件社区发帖文案

**标题：**
> [开源] AutoPCB Compiler：纯 Rust + GPU 加速的 PCB 自动布局布线编译器（支持 KiCad & 嘉立创 EDA 专业版 .epro2 + MCP Server）

**正文（短平快、重数据、重体验）：**
折腾了一个硬核开源项目 **AutoPCB Compiler**，目标做成硬件界的 “LLVM”：直接读取 KiCad `.kicad_pcb` 或嘉立创 EDA 专业版 `.epro2`，一条命令全自动完成 **语义分块 → GPU 64种群中心枢纽布局 → 5档线宽推挤布线与SI闭环优化 → 双面GND铺铜/缝合孔 → 热/DRC验证 → 导出嘉立创制板ZIP + 离线HTML5审阅页**。

实测一块 168 器件（RP2040 QFN-56 + NB-IoT 模组 + 天线净空 + USB-C）的双层物联网板，GTX 1060 上 **71 秒**跑完：
- 0 重叠 / 0 越界，阻容行列对齐率 **88.0%**（人工参考版 83.3%）
- 引脚级 HPWL **1995 mm**（距资深人工 1919 mm 仅差 3.9%）
- 真实 45° 铜线 **2307 mm**（比人工短 26.9%），平均绕行比 **1.029x**，5 档线宽清晰分层（`0.50/0.35/0.25/0.20/0.15 mm`）
- 无人干预布通 **89.7%**（P1 电源主干 97.3%，P0 射频/差分/晶振 14 网仅 4 过孔），DRC 风险压缩至 49 处极微间距

目前是 `v0.1.0-alpha`，代码 100% safe Rust（`#![forbid(unsafe_code)]`），内置 MCP Server 可直接挂给 AI Agent 用。
**非常欢迎社区大佬加入共建**：无论是帮你自己的板子跑压测提 Issue、攻克最后 10% 密脚逃逸 & 0-DRC 清零，还是加 4 层板 / 耦合差分对布线，都欢迎来玩！
仓库地址：`<YOUR_GITHUB_URL>`

---

## 6. 小红书 / B站动态 / 公众号短爆款文案（强视觉冲击）

**标题（三选一）：**
1. `画一块168器件的物联网PCB要3天？我用Rust+GPU写了个开源编译器，71秒全自动搞定！`
2. `硬件人的终极梦想：开源AI+GPU全自动PCB布局布线引擎，支持立创EDA和KiCad！`
3. `开源了！纯Rust+显卡跑PCB自动布局布线，实测走线比人工还短27%`

**正文：**
画过 PCB 的都懂，面对 168 个器件、0.4mm 间距 QFN 主控、射频天线和上百条飞线，手工摆器件+拉线动辄熬两三个通宵😭
传统自动布线器拉出来全是乱麻根本没法打板。

所以我从零用 **Rust + GPU** 写了一套开源的 **AutoPCB 物理编译器**（MIT/Apache-2.0 协议），直接支持 **嘉立创 EDA 专业版 (.epro2)** 和 **KiCad 8/9**：
✅ 自动读懂电路：识别 MCU 中心枢纽、射频净空、晶振、电源主干
✅ 显卡 64 种群并行布局：阻容行列对齐率 **88%**，0 重叠 0 越界
✅ 5 档粗细线宽自动分层：`0.50mm` 电源/射频粗干线 + `0.35mm` 逻辑供电 + `0.25mm` USB 差分 + `0.20mm` 总线 + `0.15mm` 密脚扇出
✅ 元器件+走线双向推挤 + 45° 拉直规整：实测比资深工程师手画版**少用 27% 铜线**，绕行比仅 **1.029x**！
✅ 一键出 **嘉立创 Gerber/BOM/贴片包** + 浏览器离线交互审阅 + **AI Agent MCP 接口**

⚠️ 坦白说现在还是 v0.1.0，复杂双层密脚板布通率 89.7%、还剩最后 49 处 0.002mm 级微调距离需要清零——
**所以决定彻底开源！** 欢迎硬件工程师、Rust/GPU 玩家、EDA 算法大神一起来把这个项目打磨到 100% 0-DRC 一键打板！

🔗 GitHub 搜索 / 仓库链接：`<YOUR_GITHUB_URL>`
（评论区欢迎甩出你最头疼的开源板卡，我们来拿它压测！🔥）
`#PCB设计 #开源硬件 #Rust #嘉立创EDA #KiCad #嵌入式开发 #AI硬件 #硬核科技`
