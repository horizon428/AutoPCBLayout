# High-Speed PCB Physics & DFM Quick Cheatsheet

## 1. Fundamental Signal & Transmission Line Formulas
| Metric | Formula | Source |
|---|---|---|
| Knee frequency | $f_{\text{knee}} \approx 0.5 / T_{10\text{–}90\%}$ (conservative); $F_{\text{tran}} = 0.35 / T_r$ (PDN) | Johnson §1.1, Hall §6.3 |
| Critical distributed length | $L_{\text{crit}} \approx T_r \cdot v / 6$ (or $T_r \cdot v / 10$ conservative) | Hall §2.3, Johnson §3.4 |
| Effective microstrip $\varepsilon_e$ | $\varepsilon_e = \frac{\varepsilon_r + 1}{2} + \frac{\varepsilon_r - 1}{2}\left(1 + \frac{12H}{W}\right)^{-1/2}$ | Hall Eq. 2.7 |
| Propagation velocity & delay | $v = c / \sqrt{\varepsilon_e}$, $\text{TD} = \sqrt{LC} = L_{\text{len}} / v$ | Johnson §2.3, Hall §2.2 |
| Lossless impedance | $Z_0 = \sqrt{L/C}$ | Johnson §2.3 |
| Capacitively loaded impedance | $Z_{\text{loaded}} = Z_0 \sqrt{\frac{C_{\text{line}}}{C_{\text{line}} + C_{\text{load}}}}$, $\text{TD}_{\text{loaded}} = \text{TD}_0 \sqrt{1 + \frac{C_{\text{load}}}{C_{\text{line}}}}$ | Johnson Eq. 5.25, Hall §5.4 |
| Isolated capacitive load reflection | $\Gamma_C \approx -\frac{Z_0 C}{2 T_r}$ | Johnson Eq. 5.26 |
| Short mismatch / neck-down / pair breakup | $\Gamma \approx \frac{t_d}{2 T_r}\left(\frac{Z_2}{Z_0} - \frac{Z_0}{Z_2}\right)$ (valid for $t_d / T_r < 1/6$) | Johnson Eq. 6.23 |
| Skin depth | $\delta = \sqrt{\frac{\rho}{\pi f \mu}}$ ($\approx 6.6\,\mu\text{m}$ at 100 MHz, $2.1\,\mu\text{m}$ at 1 GHz in Cu) | Hall §4.1, Johnson §2.6 |
| Series termination resistor | $R_s = Z_0 - Z_{\text{driver}}$; place with $t_{\text{stub}} \ll T_r / 3$ | Hall §2.5, Johnson §5.3.1.8 |

## 2. Vias, Stubs & Crosstalk
| Metric | Formula / Threshold | Source |
|---|---|---|
| Via shunt capacitance (approx) | $C_{\text{via}} \approx \frac{1.41\,\varepsilon_r\,D_1\,T}{D_2 - D_1}\text{ pF}$ (inches) | Hall §5.1 |
| Via series inductance (approx) | $L_{\text{via}} \approx 5.08\,h\left[\ln(4h/d) + 1\right]\text{ nH}$ (inches) | Hall §5.1 |
| Via characteristic impedance | $Z_v = \sqrt{L_v / C_v}$; $C_{\text{excess}} = C_v - L_v/Z_0^2$ or $L_{\text{excess}} = L_v - C_v Z_0^2$ | Johnson Eq. 5.30–5.32 |
| Dangling via $\lambda/4$ resonance | $f_{\text{res}} = \frac{c}{4\,L_{\text{stub}}\sqrt{\varepsilon_r}}$ | Johnson §5.5.3 |
| NEXT saturation threshold | Parallel delay $\text{TD}_{\text{par}} \ge T_r / 2$; $K_b = \frac{1}{4}\left(\frac{L_m}{L} + \frac{C_m}{C}\right)$ | Hall §3.2, Johnson §5.3.2.4 |
| FEXT (microstrip only!) | $V_{\text{far}} \propto \frac{X\sqrt{LC}}{2 T_r}\left(\frac{C_m}{C} - \frac{L_m}{L}\right)$; near zero in homogeneous stripline | Hall §3.2, Johnson §5.3.2.5 |
| Odd / Even impedance | $Z_{\text{odd}} = \sqrt{\frac{L_{11}-L_{12}}{C_{11}+C_{12}}}$, $Z_{\text{even}} = \sqrt{\frac{L_{11}+L_{12}}{C_{11}-C_{12}}}$, $Z_{\text{diff}} = 2 Z_{\text{odd}}$ | Hall §3.4, Johnson §6.9 |
| Differential intra-pair skew limit | $\Delta t_{\text{skew}} \le T_r / 20$ (limits diff-to-CM conversion $< 2.5\%$) | Johnson §6.10.2 |
| Serpentine safe geometry | Parallel spacing $S \ge 3H\text{–}4H$; each switchback round-trip $t_{\text{sw}} \ll T_r / 3$ | Johnson §12.8.4–12.8.5, Hall §4.5 |

## 3. Return Paths, PDN & EMI
| Metric | Formula / Threshold | Source |
|---|---|---|
| Return current lateral distribution | $I(D) = \frac{I_0}{\pi H}\frac{1}{1+(D/H)^2}$ → **79.5% within $\pm 3H$** | Hall §4.2 |
| Plane slot inductance | $L_{\text{slot}} \approx 5 D \ln(D/W)\text{ nH}$ (inches) | Hall §6.1 |
| Local decoupling capacitance min | $C_{\min} = \frac{\Delta I}{2\pi F_{\text{tran}} \Delta V}$ | Hall §6.3 |
| Local PDN inductance max | $L_{\max} = \frac{\Delta V}{2\pi F_{\text{tran}} \Delta I_{\text{sum}}}$ | Hall §6.3 |
| Plane spreading inductance | $L_{\text{plane}} \approx 31.9\,\frac{D H}{W}\text{ nH}$ (inches) | Hall §6.3 |
| Simultaneous switching noise (SSN) | $V_{\text{SSN}} = N L_{\text{tot}} \frac{dI}{dt}$ | Hall §6.4 |
| Differential-mode radiation | $E_{\text{dm}} \propto \frac{I A F^2}{r}$ (minimize loop area $A$) | Hall §10.1 |
| Common-mode radiation | $E_{\text{cm}} \propto \frac{\ell I F}{r}$ (ground plane attenuates by $\approx 10 h / \lambda$) | Hall §10.1 |
| Decoupling parallel anti-resonance | $F_{\text{parallel}} = F_{\text{series}}\sqrt{1 + n C_1 / C_{\text{planes}}}$ | Hall §10.3 |

## 4. JLCPCB 2026 DFM Hard Limits (1 oz Cu Reference)
| Parameter | 2-Layer (Min / Rec) | 4+ Layer (Min / Rec) |
|---|---|---|
| Trace width / space | `0.10 / 0.10 mm` (`0.127 mm` rec) | `0.09 / 0.09 mm` (`0.10 mm` rec) |
| Via drill / OD | `0.15 / 0.25 mm` (`0.20 / 0.35 mm` rec) | `0.15 / 0.25 mm` (`0.20 / 0.35 mm` rec) |
| Via-to-via hole edge | `≥ 0.20 mm` (same/diff net) | `≥ 0.20 mm` |
| PTH annular ring / hole-to-hole | `0.18 mm` min (`0.25 mm` rec) / `≥ 0.45 mm` | `0.18 mm` min (`0.25 mm` rec) / `≥ 0.45 mm` |
| Pad-to-trace clearance | `≥ 0.10 mm` (`0.127 mm` rec) | `≥ 0.09 mm` (`0.10 mm` rec) |
| Copper-to-edge (milled / V-cut) | `≥ 0.20 mm` / `≥ 0.40 mm` | `≥ 0.20 mm` / `≥ 0.40 mm` |
| Solder mask bridge | `≥ 0.13 mm` (1 oz) / `≥ 0.20 mm` (2 oz) | `≥ 0.13 mm` (1 oz) |
| Silkscreen height / stroke / pad gap | `≥ 1.0 mm` / `≥ 0.10 mm` / `≥ 0.15 mm` | `≥ 1.0 mm` / `≥ 0.10 mm` / `≥ 0.15 mm` |
