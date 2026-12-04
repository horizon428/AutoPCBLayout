# Contributing to AutoPCB Compiler

Thank you for your interest in **AutoPCB Compiler**! We are building an open, deterministic, GPU-accelerated PCB compiler in 100% safe Rust — and we welcome contributors from **Rust/Systems**, **GPU/WGSL**, **EDA/Algorithms**, **Hardware/PCB Engineering**, and **Web UI**.

---

## 🛠️ Engineering Principles

1. **Zero `unsafe` Rust**: The entire workspace enforces `#![forbid(unsafe_code)]` and `cargo clippy --workspace --all-targets -- -D warnings`.
2. **Deterministic Physics**: Core coordinates use fixed-point nanometers (`Nm(i64)`) and exact `i128` distance math — the same input board must produce reproducible, verifiable layouts.
3. **Generalizable Algorithms Only**: Never hardcode specific component designators (like `U10` or `BT1`) or board dimensions; every heuristic must derive from electrical topology, pin geometry, and physical rules.
4. **CPU/GPU Exact Parity**: Every WGSL GPU compute shader in `autopcb-backend-wgpu` must be verified against the Rayon CPU reference in `autopcb-backend-cpu`.

---

## 🔥 High-Impact Open Tracks (Pick One & Jump In!)

### Track 1: Routing & Physical Legality (`crates/autopcb-route`)
- **Post-Route Geometry Legalizer (M2.4)**: Sub-grid (`10–50 µm`) micro-shoving of track vertices and vias to resolve the final `0.117–0.125 mm` spacing margins to strict `≥ 0.127 mm` JLCPCB 2L 0-DRC sign-off.
- **Fine-Pitch QFN/BGA Fanout Escape**: Dedicated escape router for `0.40 mm`-pitch QFN and `0.50 mm`-pitch BGA footprints to raise dense 2-layer completion from `89.7%` to `100%`.
- **Coupled Differential Pair & Length Matching (M3)**: True parallel-coupled 90Ω/100Ω diff-pair routing + trombone/accordion skew matching for USB / QSPI / Ethernet / DDR.

### Track 2: Placement & Multi-Layer Stackups (`crates/autopcb-place`, `crates/autopcb-semantic`)
- **4-Layer / 6-Layer Stackup Support**: Ground/power plane assignment, reference-plane return-path continuity, and multi-layer via transitions.
- **Thermal-Aware Placement**: Coupling `autopcb-backend-wgpu`'s 2.5D thermal FVM directly into the 64-population GPU placement loop to spread hot Power ICs & MOSFETs.

### Track 3: EDA Format Adapters & Open Benchmarks (`crates/autopcb-io`, `benchmarks/`)
- **KiCad `.kicad_sch` Schematic Coordinate Parser**: Extract schematic block locality directly from KiCad schematics (just like our `.epro2` `SCH_PAGE` parser!).
- **Altium / ODB++ / IPC-2581 Import & Export**.
- **OpenPCB-Bench**: Contribute open-source hardware boards (ESP32, RP2040, STM32, BLDC drivers, Linux SOM carriers) with MIT/CERN-OHL licenses for automated regression benchmarks!

### Track 4: Review Studio UI (`crates/autopcb-cli/src/review_html.rs`)
- Net highlight-on-click, layer opacity sliders, interactive measurement ruler, and 3D WebGL board preview inside our single-file zero-dependency HTML studio.

---

## 💻 Local Development Workflow

```bash
# 1. Check formatting & lints (must pass with 0 warnings)
cargo clippy --workspace --all-targets -- -D warnings

# 2. Run all unit + GPU/CPU parity tests
cargo test --workspace

# 3. Smoke-test full end-to-end compilation on the sample board
cargo run -p autopcb-cli --release -- compile benchmarks/samples/stm32_esp32_industrial_2l.kicad_pcb \
  --profile jlcpcb_2l --export-fab --out-dir out/smoke_test
```

### Pull Request Guidelines
- Keep PRs focused on one module or clear benchmark improvement.
- Include before/after benchmark numbers (HPWL, completion %, wire length, DRC risks, runtime) when modifying `autopcb-place` or `autopcb-route`.
- Never commit private commercial `.PcbDoc`, `.SchDoc`, `.epro2`, or `out/` files.

Let's make automated hardware layout as fast and reliable as compiling software! ⚡
