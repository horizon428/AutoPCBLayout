---
name: pcb-highspeed-physics
description: >-
  Distilled high-speed PCB layout, Signal Integrity (SI), Power Integrity (PI/PDN),
  Electromagnetic Compatibility (EMC/EMI), and JLCPCB DFM knowledge base synthesized
  via the book-to-skill methodology from Howard Johnson's "High-Speed Signal Propagation:
  Advanced Black Magic", Hall/Hall/McCall's "High-Speed Digital System Design",
  Freescale AN2321, JLCPCB 2026 Process Capabilities, and General PCB Layout Rules.
  Load specific chapter files on demand when designing physics models, cost functions,
  routing constraints, placement objectives, or DRC/SI/EMC verification rules.
---

# High-Speed PCB Physics, EMC & DFM Skill

> **Source Corpus (Distilled via `book-to-skill` progressive-disclosure methodology)**
> 1. **Howard Johnson & Martin Graham** — *High-Speed Signal Propagation: Advanced Black Magic* (798 pp.)
> 2. **Stephen H. Hall, Garrett W. Hall, James A. McCall** — *High-Speed Digital System Design* (327 pp.)
> 3. **Freescale / NXP AN2321** — *Designing for Board Level Electromagnetic Compatibility* (36 pp.)
> 4. **JLCPCB (嘉立创) Official Process Capability Table** (2026 specs)
> 5. **General PCB Layout & Mechanical Assembly Rules** (《细述PCB板布局布线基本规则》)

---

## Core Mental Models (Always Active)

1. **Rise Time ($T_r$), Not Clock Frequency, Governs Physics**
   - Knee frequency $f_{\text{knee}} \approx 0.5 / T_{10\text{–}90\%}$ (Johnson §1.1) or $0.35 / T_r$ (Hall §6.3).
   - A trace becomes a distributed transmission line when one-way delay $\text{TD} \ge T_r / 6$ (or length $L \ge \frac{1}{10} T_r v$ for conservative lumped limit; Johnson §3.4 / Hall §2.3).
2. **Inductance Is Strictly a Loop Property — Return Current Matters Equally to Signal Copper**
   - Never treat a trace or via as having standalone "partial inductance" (Johnson §5.5.1).
   - High-frequency return current follows the path of **least inductance**, distributed Lorentzian-style directly beneath the trace: $I(D) = \frac{I_0}{\pi H} \frac{1}{1 + (D/H)^2}$ — **79.5% flows within $\pm 3H$** (Hall §4.2).
   - Any impedance or slot in the return path hurts the signal identically to a series impedance in the signal trace (Johnson §2.13, Hall §6.1).
3. **Pre-Layout Solution Space Beats Blind `Route → Simulate → Fix`**
   - Hall Ch. 9 proves iterative blind routing-and-fixing explodes in complexity. Instead, derive **quantitative pre-layout constraints** (layer stackup, trace width/spacing, max stub, max parallel run, topology template, PDN cap budget) from physics *before* committing copper, then verify worst-case nets.
4. **Separate Real Physics from Folklore (Debunked Myths)**
   - **90° bends** do *not* meaningfully degrade digital signals below 2 Gbps (Johnson §5.3.1.5); never sacrifice return continuity or add vias just to avoid a bend.
   - **Differential pairs do NOT require tight coupling** (Johnson §6.3, §6.10.2–6.10.3); loose coupling ($S \ge 4H$ or $0.5\text{ mm}$) is easier to fabricate, immune to obstacle-breakup impedance spikes, and equally effective for EMI/ground bounce.
   - **Split ground planes & star grounding fail above 30 MHz** (Hall §10.4); use a single solid reference plane with clean functional partitioning instead of cutting slots.
5. **DFM Manufacturability Is a Hard Feasibility Boundary, Not a Soft Preference**
   - Physical geometry must satisfy real fabrication tolerances (JLCPCB 2L/4L+/HDI trace/space, drill/OD annular ring, solder mask bridge, V-cut/milled edge clearance, thermal/assembly symmetry) before any SI optimization is valid.

---

## On-Demand Module Routing (Load Only What You Need)

| Design Task / Engine Module | Load Reference File |
|---|---|
| Transmission line $Z_0$, loss regions, reflections, neck-down, stubs, termination placement, via $\pi$/excess-$L/C$ models | [chapters/01_transmission_lines_and_si.md](./chapters/01_transmission_lines_and_si.md) |
| NEXT/FEXT crosstalk, SLEM 3-line worst case, $3W$/$4H$ spacing, differential pairs, skew budget ($T_r/20$), pair breakup | [chapters/02_crosstalk_and_differential.md](./chapters/02_crosstalk_and_differential.md) |
| Return-current $\pm 3H$ corridor, reference-plane splits, interplane transition vias/caps, PDN $C_{\min}/L_{\max}/L_{\text{plane}}$, anti-resonance, DM/CM EMI, crystal/ESD | [chapters/03_return_path_pdn_emc.md](./chapters/03_return_path_pdn_emc.md) |
| Clock distribution, stripline vs. microstrip velocity, serpentine $3H$ & switchback $T_r/3$ rules, balanced-T vs. daisy-chain, Pre-Layout Solution Space | [chapters/04_clock_timing_and_methodology.md](./chapters/04_clock_timing_and_methodology.md) |
| JLCPCB 2026 fabrication limits (2L/4L+/HDI), mechanical keepouts, SMD/TH clearances, assembly orientation & thermal balance | [chapters/05_dfm_jlcpcb_and_mechanical.md](./chapters/05_dfm_jlcpcb_and_mechanical.md) |
| Quick formula & quantitative threshold lookup | [cheatsheet.md](./cheatsheet.md) |

---

## High-Priority Anti-Patterns (Must Reject in Compilers & Reviews)

| Anti-Pattern | Physical Consequence | Required Rule / Mitigation |
|---|---|---|
| High-speed trace crossing a plane split / void | Slotline loop inductance $L \approx 5D\ln(D/W)\text{ nH}$, up to 15% crosstalk 35 mm away, massive CM EMI | Hard keepout over plane voids within $\pm 3H$ corridor (Hall §6.1) |
| Signal via changing reference plane without nearby return path | Return current loops to nearest stitching via/cap, spiking $L_{\text{via}}$ and cavity noise | Co-place GND stitching via (same-net planes) or decoupling cap (PWR↔GND) within $\le 2\text{ mm}$ (Johnson §5.5.5) |
| Long dangling via stub on high-speed inner-layer trace | Quarter-wave zero resonance at $f_{\text{res}} = c / (4 L_{\text{stub}}\sqrt{\varepsilon_r})$ | Keep stub delay $t_{\text{stub}} < T_r/6$, or use backdrill/blind via / outer-to-outer routing (Johnson §5.5.3) |
| Tightly coupled serpentines ($S < 3H$) or long switchbacks ($t_{\text{sw}} > T_r/3$) | Self-NEXT advances arrival by up to $4\times\text{NEXT}$ or creates precursor/postcursor plateaus | Enforce serpentine spacing $S \ge 3H\text{–}4H$, never serpentine critical clocks unnecessarily (Johnson §12.8.4–12.8.5, Hall §4.5) |
| Unbalanced T-branch / star topology on fast clocks or buses | Unconstrained internal resonance between branches | Use point-to-point, Balanced-T ($L_1=L_2$, $Z_{02}=2Z_{01}$), or uniformly spaced Daisy-Chain Fly-By (Johnson §12.9–12.10, Hall §4.8) |
| Mixing microstrip and stripline layers inside a delay-matched bus/pair | Propagation velocity differs by ~15–20% ($\varepsilon_{\text{eff,ms}} < \varepsilon_r$) | Route matched bus/pair on identical layer type or match **flight time** ($\text{ps}$), not geometric mm (Johnson §12.4) |
| Placing series terminator far from driver or shunt terminator far from receiver | Stub inductance $L_{\text{stub}}$ reflects pulse $\propto (L_{\text{stub}}+L_s)/(Z_0 T_r)$ | Keep termination stub delay $t_{\text{stub}} \ll T_r/3$ (typically $< 3\text{–}5\text{ mm}$ for fast logic; Johnson §5.3.1.8–5.3.1.9) |
| Routing high-speed/clock nets near board edges or I/O connectors | Edge fringing & cable common-mode antenna radiation ($E_{\text{cm}} \propto \ell I F / r$) | Center high-speed hub ICs; keep clocks $\ge 20H$ / away from board perimeter and external I/O traces (Hall §10.4–10.5) |
