# Chapter 3: Return Paths, PDN & Board-Level EMC/EMI

> Sources: Hall/Hall/McCall Ch. 4.2, Ch. 6, Ch. 10; Howard Johnson §2.13, §5.5.5, §12.12, §13.9; Freescale AN2321.

## 1. Return Current Distribution & Reference Plane Continuity
- **Lorentzian Return Current Density** (Hall §4.2):
  $$I(D) = \frac{I_0}{\pi H} \frac{1}{1 + (D/H)^2}$$
  - **79.5%** of return current flows within $D \in [-3H, +3H]$ directly beneath the trace; **90%** within $\pm 6.3H$.
- **Slot / Split Plane Hazard** (Hall §6.1):
  - Crossing a gap of length $D$ and width $W$ forces return current around the slot:
    $$L_{\text{slot}} \approx 5 D \ln(D/W)\text{ nH} \quad (\text{inches})$$
  - Excites slotline mode → couples up to **15% crosstalk** to unrelated traces up to 35 mm away and turns the slot into a $\lambda/2$ slot antenna!
  - **Anti-Pattern**: Never split GND planes or use star grounds above 30 MHz (Hall §10.4). Partition analog/digital/RF by **spatial placement zones** over a continuous solid GND plane.
- **Reference Plane Layer Transitions** (Johnson §5.5.5.1, Hall §6.2):
  - Switching between two **same-net planes** (GND1 ↔ GND2): place a **ground stitching via** immediately adjacent to the signal via.
  - Switching between **different-net planes** (GND ↔ PWR): return current must cross via a **local decoupling capacitor** (or close plane-pair capacitance). Minimize distance from signal via to bypass cap.

## 2. Power Distribution Network (PDN) & SSN/SSO (Hall §6.3–6.4, §10.3; AN2321)
- **Target Local Decoupling Equations** (Hall §6.3):
  - Transient knee frequency: $F_{\text{tran}} = 0.35 / T_r$.
  - Minimum local capacitance: $C_{\min} = \frac{\Delta I}{2\pi F_{\text{tran}} \Delta V}$.
  - Maximum allowable loop inductance: $L_{\max} = \frac{\Delta V}{2\pi F_{\text{tran}} \Delta I_{\text{sum}}}$.
  - Plane spreading inductance between cap & IC pin: $L_{\text{plane}} \approx 31.9\,\frac{D H}{W}\text{ nH}$ (inches).
- **Parallel Anti-Resonance Pole** (Hall §10.3):
  - $F_{\text{parallel}} = F_{\text{series}}\sqrt{1 + \frac{n C_1}{C_{\text{planes}}}}$.
  - Mixing arbitrary cap values without checking ESL/ESR creates impedance peaks (anti-resonance) between adjacent SRFs! AN2321 recommends spacing parallel decoupling values by ~2 decades (e.g., `0.1 µF + 1 nF`) with low-ESL short/wide traces & via-in-pad/adjacent vias.
- **Simultaneous Switching Noise (SSN / Ground Bounce)**:
  - $V_{\text{SSN}} = N L_{\text{tot}} \frac{dI}{dt}$. Mitigate by minimizing IC power/GND via inductance, maximizing power/GND pin ratio ($\ge 1:1$ on connectors/BGAs), and centering critical signals on low-inductance package pins (Hall §5.5).
- **PLL / Clock Power Filtering** (Johnson §12.12): Use multi-stage cascaded RC/LC/ferrite filters; remember a filter works by tying local `VCC` and local `GND` tightly together (eliminating differential noise between them).
- **Board Cavity Resonance** (Johnson §13.9): Check plane round-trip delay vs. clock period to avoid standing waves in `PWR/GND` parallel plates.

## 3. Board-Level Radiated EMI & EMC Hardening (Hall Ch. 10, AN2321)
- **Two Radiation Mechanisms**:
  1. **Differential-Mode (Loop Antenna)**: $E_{\text{dm}} \propto \frac{I A F^2}{r}$ → minimize current loop area $A$ (tight signal-to-return height $H$, compact DC-DC switching loop!).
  2. **Common-Mode (Monopole/Dipole Cables)**: $E_{\text{cm}} \propto \frac{\ell I F}{r}$ → usually dominates FCC/CE failures! Solid GND plane attenuates CM by $\approx 10 h/\lambda$.
- **Critical Board-Level EMC Placement & Routing Rules** (Hall §10.4–10.5, AN2321):
  - **Center High-Speed Hub ICs**: Keep MCU/CPU/clocks away from board edges and I/O connector zones.
  - **Protect Cable-Exit Traces**: Strictly prevent crosstalk from clocks/switching rails onto traces exiting to external cables (USB, UART, power headers) — cables turn millivolt noise into radiated EMI!
  - **ESD / TVS Placement**: Place TVS/ESD diodes immediately at connector entry pads (before any series resistor or branch) with ultra-low-inductance via directly to GND plane.
  - **Crystal / Oscillator Quarantine**: Place crystal & load caps immediately beside MCU pins, surround with grounded guard ring, **zero traces routed underneath** on adjacent layers.
  - **No Floating Metal**: Ground all copper pours/islands, heatsinks, and connector shields directly to chassis/GND with periodic vias ($\le \lambda/20$ spacing); remove dead/floating copper islands.
  - **4-Layer Stackup Ordering** (AN2321): Place highest-speed/clock signals on the layer directly adjacent to the solid **GND** plane, lower-speed signals adjacent to the **PWR** plane.
