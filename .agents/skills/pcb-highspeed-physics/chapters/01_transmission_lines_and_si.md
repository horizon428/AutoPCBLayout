# Chapter 1: Transmission Lines, Loss Regions, Reflections & Vias

> Sources: Howard Johnson Ch. 1–3, 5; Hall/Hall/McCall Ch. 2, 4, 5.

## 1. Six Performance Regions of a PCB Trace (Johnson Ch. 3)
As signal bandwidth increases, a trace transitions through ordered physical regimes:
1. **Lumped-Element Region** ($\omega < \omega_{\text{LE}}$): Trace length $L \ll L_{\text{crit}} = \frac{0.25}{R_{\text{DC}}}\sqrt{L/C}$ and $L < \frac{v T_r}{6\text{–}10}$. Modeled by single $\pi$-network; **no termination needed** unless reactive source/load resonates.
2. **RC (Diffusive) Region** (only if $L > L_{\text{crit}}$, typical on-chip or ultra-thin traces): Speed $\propto 1/L^2$; Elmore delay $\tau = \frac{1}{2} R C$.
3. **LC (Constant-Loss) Region** ($\omega > R_{\text{DC}}/L$): $Z_0 \approx \sqrt{L/C}$; flat attenuation; **high-Q resonance hazard** if unterminated! Solved by source, load, or both-ends termination.
4. **Skin-Effect Region** ($\omega > \omega_s = \omega_0 (R_{\text{DC}}/R_0)^2$, ~27 MHz on typical PCB): Attenuation in dB $\propto \sqrt{f}$; step response has fast rise + long tail; risetime $\propto L^2$; doubling trace width cuts skin-effect risetime by $4\times$. Proximity effect adds **25–50%** extra AC resistance on trace + similar on return plane.
5. **Dielectric-Loss Region** ($\omega > \omega_d \approx 500\text{ MHz}$ on FR-4): Attenuation in dB $\propto f \cdot \tan\delta$; risetime $\propto L$. Ignorable on FR-4 for $T_r \ge 500\text{ ps}$ and $L \le 25\text{ cm}$ (10 in.) (Johnson §5.1.3).
6. **Waveguide Dispersion Region** ($\omega > \pi v_0 / b$): On FR-4 at 10 Gbps, microstrip height $H \le 0.5\text{ mm}$ (20 mil) avoids significant dispersion (Johnson §3.9, §5.1.5.1).

## 2. Reflections, Discontinuities & Termination Placement
- **Reflection Coefficient**: $\Gamma = \frac{Z_t - Z_0}{Z_t + Z_0}$. Both-ends termination gives strongest reflection immunity (Johnson §5.3.1.1).
- **Lumped Capacitive Load / Dense Pads** (Johnson §5.3.1.7, Hall §5.4):
  - Isolated pad/load reflection: $\Gamma_C \approx -\frac{Z_0 C}{2 T_r}$.
  - Equally spaced loads (spacing delay $\ll T_r$) lower effective impedance & slow propagation:
    $$Z_{\text{loaded}} = Z_0 \sqrt{\frac{C_{\text{line}}}{C_{\text{line}} + C_{\text{load}}}}$$
  - **Compensations**: smaller package (0402/0201 vs 1206), narrower trace in loaded region, or plane cutout under large pads.
- **Short Impedance Mismatch / BGA-QFN Neck-Down** (Johnson §6.10.3, Eq. 6.23):
  $$\Gamma \approx \frac{t_d}{2 T_r}\left(\frac{Z_2}{Z_0} - \frac{Z_0}{Z_2}\right), \quad \text{valid for } \frac{t_d}{T_r} < \frac{1}{6}$$
  Gives an exact upper bound on allowable neck-down length $L_{\text{neck}}$ given target $|\Gamma_{\max}|$!
- **Termination Placement Distance** (Johnson §5.3.1.8–5.3.1.9):
  - Series terminator $R_s = Z_0 - Z_{\text{driver}}$ stub adds series $L_{\text{stub}}$, producing reflected pulse $\propto \frac{L_{\text{stub}} + L_s}{Z_0 T_r}$. Keep $t_{\text{stub}} \ll T_r/3$ (place adjacent to driver pin!).
  - End terminator stub acts as unterminated tail; keep $t_{\text{stub}} \ll T_r/3$ (place immediately at/after receiver pin!).
- **90° Bends** (Johnson §5.3.1.5, Hall §4.7): Excess bend capacitance $C_{\text{bend}} \approx C_{11} w$ is negligible below 2 Gbps; chamfer to 45° for cleanliness & etching yield, but never add vias or route detours solely to eliminate a bend.

## 3. Three-Echelon Via Model & Stubs (Johnson §5.5, Hall §5.1)
1. **None**: Ignore via when $t_v = \sqrt{L_v C_v} \ll T_r/10$ and both $\Gamma_C, \Gamma_L$ are negligible.
2. **First-Order Excess-$C$ / Excess-$L$** (valid for $T_r \ge 3 t_v$):
   - Via impedance $Z_v = \sqrt{L_v / C_v}$. Opposite reflection polarities of $L_v$ and $C_v$ **partially cancel**!
   - If $Z_v < Z_0$: $C_{\text{excess}} = C_v - L_v / Z_0^2$.
   - If $Z_v > Z_0$: $L_{\text{excess}} = L_v - C_v Z_0^2$.
   - Approximate parasitics (inches): $C_v \approx \frac{1.41 \varepsilon_r D_1 T}{D_2 - D_1}\text{ pF}$, $L_v \approx 5.08 h[\ln(4h/d)+1]\text{ nH}$.
3. **$\pi$-Model & Dangling Via Resonance** (Johnson §5.5.3):
   - Unused barrel stub below/above signal transition resonates at $\lambda/4$: $f_{\text{res}} = \frac{c}{4 L_{\text{stub}}\sqrt{\varepsilon_r}}$.
   - Rule: Keep stub length so $f_{\text{res}} > 2 f_{\text{knee}}$ (or $t_{\text{stub}} < T_r/6$), else use blind/buried vias, backdrill, or outer-layer transition.
- **Via Cavity Crosstalk** (Johnson §5.5.5.2): Vias passing through the same stripline cavity couple inductively ($V_{\text{xtalk}} = L_M dI/dt$); separate high-speed signal vias and interleave GND return vias.
