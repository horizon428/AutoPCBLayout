# AutoPCB Compiler — M2 Architecture Spec: Multi-Stage Physics-Aware Auto-Router & Place/Route Co-Optimization (`autopcb-route`)

## 1. Objective
Close the loop from **Schematic/Placement (`M1.8`)** → **Fab-Ready Routed PCB (`M2`)** → **Physical Verification (`M0`)** → **One-Click Gerber X2 + BOM/CPL Export**, incorporating **Route-Driven Placement Co-Optimization** (布线反推布局微调) benchmarked against human-routed reference boards (`DoorSensorV1.0`: `3158.2 mm` copper on `50×90 mm` 2L).

## 2. Pipeline Architecture

```
Placed CanonicalBoard (from M1.8)
   │
   ▼
[Stage 0] Netclass & Physics Rule Extraction
   ├─ RF 50-Ohm Feedlines (top-only, 0 vias, 0.35-0.40 mm)
   ├─ Differential Pairs (USB_P / USB_N, 0.20 mm priority)
   ├─ High-Speed Clock / QSPI (Y1, W25Q16, minimal vias)
   ├─ Power Rails (+3.3V, VBUS, VLIBAT, VSYS: 0.30-0.35 mm)
   ├─ Standard Signals (0.16-0.20 mm, fine QFN escape 0.15 mm)
   └─ Global GND (Dual-Side GND Pour + Stitching Vias)
   │
   ▼
[Stage 1] 0.20 mm Fine-Grid 2L PathFinder Negotiated Congestion A* Router
   ├─ Exact rotated-pad, drill-hole, rounded-outline, and RF-keepout rasterization
   ├─ 8-direction 45-degree octilinear routing + orthogonal layer bias (F.Cu H / B.Cu V)
   ├─ 1-cell trace halo & 2-cell via halo guaranteeing JLCPCB 2L DRC margins by construction
   ├─ Steiner-tree multi-pin sharing + iterative rip-up & reroute (PathFinder hist/pres costs)
   └─ Collinear 45-degree segment merging
   │
   ▼
[Stage 2] Route-Driven Placement Co-Optimization Loop (up to 3 closed-loop rounds)
   ├─ Identify unrouted nets, conflicted corridors, and high-detour nets (>1.65x Manhattan)
   ├─ Action A: Route-guided 180°/90° component spin to untangle pad crossovers
   ├─ Action B: Congestion-driven local micro-shove (±0.4..1.4 mm) to widen choked corridors
   └─ Strictly preserves 0 courtyard overlap, 0 opposite-side TH-pin collision, 0 polygon OOB
   │
   ▼
[Stage 3] Dual-Side GND Copper Pour & Return-Path Stitching Vias + M0 Closed-Loop DRC
   ├─ F.Cu & B.Cu GND CopperZones clipped clear of RF_ANTENNA_KEEPOUT_*
   ├─ Safe GND stitching vias (0.60/0.30 mm) beside SMD GND pads & perimeter grid
   └─ Full M0 GPU/CPU DRC + 2.5D Thermal/IR + SI/RF verification + Review Studio v0.3 HTML
```

## 3. CLI & MCP Surface
- `autopcb route <input> [--out-dir <dir>] [--co-opt] [--verify] [--export-fab]`
- `autopcb compile <input> [--out-dir <dir>] [--profile jlcpcb_2l]`: End-to-end **Place (M1.8) → Co-Opt Route (M2) → Verify (M0) → Export Fab ZIP + Review Studio v0.3** in a single unattended command!
- MCP Server: adds `compile_board` tool (5 tools total).
