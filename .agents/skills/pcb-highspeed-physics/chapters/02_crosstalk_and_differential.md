# Chapter 2: Crosstalk & Differential Signaling

> Sources: Howard Johnson Ch. 5.3.2, Ch. 6; Hall/Hall/McCall Ch. 3.

## 1. Coupled Transmission Line Physics & Crosstalk (Hall Ch. 3, Johnson §5.3.2)
- Coupled traces are governed by $[L]$ and $[C]$ matrices with mutual terms $L_m = L_{12}, C_m = C_{12}$.
- **NEXT (Near-End / Backward Crosstalk)**:
  - Coefficient $K_b = \frac{1}{4}\left(\frac{L_m}{L} + \frac{C_m}{C}\right)$.
  - Grows linearly with parallel length $X$ until **saturation at $\text{TD}_{\text{par}} = T_r / 2$**; beyond that, pulse flattens and widens to duration $2\,\text{TD}_{\text{par}} + T_r$.
- **FEXT (Far-End / Forward Crosstalk)**:
  - Coefficient $K_f \propto \frac{X\sqrt{LC}}{2 T_r}\left(\frac{C_m}{C} - \frac{L_m}{L}\right)$; pulse duration equals $T_r$.
  - **Crucial Layer Rule**: In homogeneous **stripline**, $L_m/L \approx C_m/C \implies \text{FEXT} \approx 0$! In inhomogeneous **microstrip** (air + FR-4), FEXT grows unbounded with parallel length $X$ and edge rate $1/T_r$.
- **Odd/Even Mode Impedance & Velocity Swing (SLEM — Hall §3.4)**:
  - $Z_{\text{odd}} = \sqrt{\frac{L_{11}-L_{12}}{C_{11}+C_{12}}}$ (opposite switching), $Z_{\text{even}} = \sqrt{\frac{L_{11}+L_{12}}{C_{11}-C_{12}}}$ (in-phase switching).
  - Switching patterns shift both $Z_0$ and propagation delay (causing data-dependent jitter/ISI!).
  - **SLEM (Single-Line Equivalent Model)**: For 3-line worst-case analysis when $S/H > 1$, replace full coupled simulation with $Z_{\text{odd}}$ (both neighbors opposite) and $Z_{\text{even}}$ (both neighbors in-phase) to bracket timing & reflection corners in $\mathcal{O}(1)$ time.
- **Crosstalk Decay Scaling**: Coupling drops roughly as $\propto \frac{1}{1 + (S/H)^2}$ (inverse square of separation-to-height ratio).
  - **Rule of Thumb**: $S \ge 3H$ (or $3W$ center-to-center for 50 $\Omega$ microstrip) keeps crosstalk $< 2\text{–}3\%$; $S \ge 4H$ keeps impedance perturbation $< 6\%$ (Johnson §6.10.2).

## 2. Eight Quantitative Crosstalk Reduction Knobs (Hall §3.6)
1. Increase edge-to-edge trace spacing $S$ (strongest lever: $\sim (H/S)^2$).
2. Decrease dielectric height $H$ to reference plane.
3. Route critical/long parallel buses on **stripline** layers (eliminates FEXT & velocity swing).
4. Route adjacent signal layers **orthogonally** (prevents broadside coupling).
5. Minimize parallel run length $X$ (especially keep $X < v T_r / 2$ to stay below NEXT saturation).
6. Use differential signaling for high-noise / connector-crossing links.
7. Slow driver slew rate ($T_r$) where timing margin permits.
8. Relieve component placement congestion before routing.

## 3. Differential Signaling Principles (Johnson Ch. 6)
- **Impedance Relations**:
  - $Z_{\text{diff}} = 2 Z_{\text{odd}} < 2 Z_0$ (coupling reduces $Z_{\text{odd}}$).
  - $Z_{\text{cm}} = \frac{1}{2} Z_{\text{even}} > \frac{1}{2} Z_0$.
- **Loose vs. Tight Coupling Myth** (Johnson §6.3, §6.10.2–6.10.3, §6.11.3, §6.11.6):
  - Differential pairs **do not need tight coupling** to cancel ground bounce, reject external RFI, or cut EMI.
  - Tight coupling requires skinnier traces (higher skin-effect loss!), tight fab tolerances, and causes impedance spikes when split around vias/pads ($\Gamma \approx \frac{t_d}{2 T_r}(Z_2/Z_{\text{diff}} - Z_{\text{diff}}/Z_2)$).
  - For EMI, spacing closer than `0.5 mm` (`20 mil`) yields negligible benefit (Johnson §6.11.3).
  - At $S \ge 4H$, coupling shifts impedance by only ~6% — traces route smoothly as matched $50\,\Omega$ single-ended tracks ($Z_{\text{diff}} \approx 100\,\Omega$).
- **Intra-Pair Skew & Phase Matching** (Johnson §6.10.2, §6.11.10–6.11.12):
  - **Budget**: Match pair delay within $\Delta t \le T_r / 20$ → limits differential-to-common-mode conversion to $< 2.5\%$ of single-ended amplitude.
  - **Where to Compensate**: Compensate bend skew **locally near the bend** (a pair starting and ending in the same compass direction automatically balances left/right turns); chamfering corners does *not* remove skew.
- **Avoid Broadside-Coupled Stripline** unless density forces it (Johnson §6.10.4): endpoint via asymmetry creates built-in skew.
- **Termination**: Long differential links need both differential termination ($R_{\text{diff}} = Z_{\text{diff}}$) and common-mode termination (Pi or T network, Hall §3.5 / Johnson §6.11.9) to prevent common-mode resonance.
