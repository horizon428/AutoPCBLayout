# Chapter 4: Clock Distribution, Timing & Pre-Layout Methodology

> Sources: Howard Johnson Ch. 12; Hall/Hall/McCall Ch. 4.5, 4.8, Ch. 8, Ch. 9.

## 1. Clock Skew, Timing Equations & Velocity Matching
- **Common-Clock vs. Source-Synchronous Timing** (Hall Ch. 8, Johnson §12.2):
  - Setup margin depends on clock period $T_{\text{clk}}$ (slowing clock fixes setup, **never fixes hold!**).
  - Hold margin depends directly on flight-time minimum minus clock skew — excessive clock skew breaks hold permanently at any frequency.
  - Clock receiver threshold uncertainty: $t_{\text{unc}} = T_{10\text{–}90\%} \frac{V_{IH} - V_{IL}}{\Delta V}$ (Johnson §12.6) — overly slow clock edges *increase* skew uncertainty!
- **Stripline vs. Microstrip Delay Mismatch** (Johnson §12.4):
  - Microstrip sees mixed air/FR-4 ($\varepsilon_e \approx 3.1\text{–}3.4$, faster propagation $\sim 16\text{–}18\text{ cm/ns}$).
  - Stripline sees pure FR-4 ($\varepsilon_r \approx 4.2\text{–}4.5$, slower propagation $\sim 14\text{–}15\text{ cm/ns}$).
  - **Rule**: Never mix microstrip and stripline within a length-matched bus/clock tree unless matching **propagation delay (ps)** rather than geometric length (mm).

## 2. Serpentine / Meander Delay Lines (Johnson §12.8.4–12.8.5, Hall §4.5)
- Tightly folded serpentines suffer **self-NEXT** and **self-FEXT** between adjacent parallel legs:
  - **Short coupled switchbacks** (round-trip delay $t_{\text{sw}} \ll T_r / 3$): Self-NEXT **advances edge arrival** — effective delay drops by up to **$4 \times \text{NEXT}$** (e.g., 10% NEXT cuts delay by ~25%!).
  - **Long coupled switchbacks** ($t_{\text{sw}} \ge T_r / 3$): Produces severe **precursor/postcursor plateaus** and FEXT echo pulses that destroy monotonic edges!
- **Quantitative Rules**:
  1. Maintain leg-to-leg spacing $S \ge 3H\text{–}4H$ (decouples self-NEXT).
  2. Keep individual switchback leg length $L_p$ short ($2 L_p / v < T_r / 3$).
  3. Prefer **stretched, low-density meanders** over tightly packed trombones; avoid serpentines on critical clocks altogether when placement symmetry can achieve natural length match.

## 3. Multi-Load Clock & Bus Topologies (Johnson §12.9–12.10, Hall §4.8)
- **Unbalanced T / Star (Anti-Pattern)**: Creates unconstrained internal resonance between unequal branches ("hairball network", Johnson §12.9.1).
- **Balanced-T Topology** (Hall §4.8):
  - Trunk impedance $Z_{01}$, two symmetric branches of equal length $L_1 = L_2$ with impedance $Z_{02} = 2 Z_{01}$ (so parallel combo $Z_{02} \parallel Z_{02} = Z_{01}$ → zero branch-point reflection!).
- **Daisy-Chain / Fly-By Topology** (Johnson §12.10):
  - Route one continuous line past all loads with **uniform load spacing** whose inter-load delay $\Delta t \ll T_r$, ultra-short tap stubs ($t_{\text{stub}} < T_r / 6$), and **end-terminate** at the **loaded impedance** $Z_{\text{loaded}} = Z_0 \sqrt{C_{\text{line}}/(C_{\text{line}} + C_{\text{load}})}$, NOT raw $Z_0$!

## 4. Structured Pre-Layout Design Space Exploration (Hall Ch. 9)
Hall et al. explicitly reject the traditional blind `Layout → Route → Simulate → Fix` loop as non-convergent. Their proven methodology maps directly to an automated PCB compiler:
1. **Paper / Analytical Pre-Check**: Compute $f_{\text{knee}}$, critical lengths, $Z_0$, loss budget, and PDN $C_{\min}/L_{\max}$ from stackup & netlist.
2. **Topology & Sensitivity Ranking**: Rank parameters by sensitivity across PVT corners (driver strength, $Z_0 \pm 10\%$, $\varepsilon_r$, $C_{\text{load}}$, length, spacing).
3. **Three-Phase Constraint Synthesis**:
   - *Phase 1 (SLEM / Single-Net)*: Derive trace width, min/max length, stub cap, and termination placement radius.
   - *Phase 2 (Coupled / Bus)*: Derive min spacing $S$, max parallel run $X_{\max}$, layer assignments, and skew tolerances.
   - *Phase 3 (PDN + Return)*: Derive decoupling placement radii, stitching via cadence, and plane keepouts.
4. **First-Pass-Right Compiled Layout + Worst-Case Net Audit**: Enforce synthesized quantitative constraints *inside* placement and routing; post-layout verify only the extracted worst-case nets rather than blindly iterating the entire board.
