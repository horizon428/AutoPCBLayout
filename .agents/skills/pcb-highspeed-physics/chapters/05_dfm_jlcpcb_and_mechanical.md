# Chapter 5: JLCPCB 2026 DFM & Mechanical Assembly Rules

> Sources: JLCPCB (嘉立创) Official Process Capability Table (2026); General PCB Layout & Mechanical Assembly Rules (《细述PCB板布局布线基本规则》).

## 1. JLCPCB 2026 Process Limits (Hard Feasibility Constraints)
- **Copper Trace Width / Spacing (1 oz Cu)**:
  - 1–2 Layer: min `0.10 / 0.10 mm` (4/4 mil); recommended standard `0.127 / 0.127 mm` (5/5 mil).
  - 4+ Layer: min `0.09 / 0.09 mm` (3.5/3.5 mil); recommended `0.10 / 0.10 mm`.
  - 2 oz Cu: min `0.15 / 0.15 mm` (6/6 mil).
- **Vias & Plated Through-Holes (PTH)**:
  - Mechanical via drill: min `0.15 mm` (4L+ / paid 2L), standard free `0.30 mm` (2L) / `0.20 mm` (4L+).
  - Via OD: min `drill + 0.10 mm` (`0.25 mm` for `0.15 mm` drill; standard `0.58 mm` for `0.30 mm` drill gives `0.140 mm` annular ring $\ge 0.130\text{ mm}$ safe margin).
  - Via-to-via hole-wall spacing: `≥ 0.20 mm` (both same-net and diff-net).
  - PTH annular ring: `≥ 0.18 mm` min, `≥ 0.25 mm` recommended; PTH-to-PTH hole-wall `≥ 0.45 mm`.
  - Via-in-pad: avoid unless resin-plugged + capped (`POFV`, standard free on 6L+ at JLCPCB; paid on 2L/4L).
- **Pads, BGA, Solder Mask & Silkscreen**:
  - Pad-to-trace clearance: `≥ 0.10 mm` (2L) / `≥ 0.09 mm` (4L+).
  - BGA minimum pad diameter: `≥ 0.20 mm`.
  - Solder mask bridge (green oil): `≥ 0.13 mm` (1 oz Cu) / `≥ 0.20 mm` (2 oz Cu) — critical for fine-pitch QFN/QFP pins to prevent solder bridging!
  - Silkscreen: min height `1.0 mm`, stroke width `0.10 mm`, clearance to exposed pad `≥ 0.15 mm`.
- **Board Edge & Panelization Clearances**:
  - Milled/routed board edge to copper/trace: `≥ 0.20 mm` (`0.30 mm` recommended); pad to edge `≥ 0.30 mm`.
  - V-cut edge to copper: `≥ 0.40 mm` (`0.50 mm` recommended).
- **HDI / High-Speed Special Processes**:
  - Backdrilling supported on multilayer boards (stub residual `~0.15–0.25 mm`); laser microvias (`0.10 mm` drill / `0.20 mm` pad) on HDI stackups.

## 2. Mechanical, Thermal & Assembly Layout Rules
- **Mounting Holes & Hardware Clearances**:
  - Non-plated / unmounted hole keepout: `≥ 1.27 mm` from copper/components.
  - M2.5 screw head keepout: `≥ 3.5 mm` diameter; M3 screw head keepout: `≥ 4.0 mm` diameter (or metal washer OD + `0.5 mm`).
  - Metal shield cans / stiffeners: `≥ 2.0 mm` clearance from exposed component pads.
- **Component-to-Component Assembly Clearances**:
  - SMD-to-SMD: courtyard clearance `≥ 0.25–0.30 mm` (0402/0603) for pick-and-place & rework.
  - SMD-to-Through-Hole (TH): `≥ 2.0 mm` (prevents wave/selective solder interference and mechanical shadowing).
  - Tall/heavy components: avoid shadowing small SMDs during reflow; avoid placing fragile ceramic capacitors near board edges or snap-off tabs (flex-cracking!).
- **Orientation, Polarity & Thermal Balance**:
  - Align polarized components (diodes, tantalum/electrolytic caps, IC Pin-1) to at most **2 orthogonal orientations** (prefer uniform single orientation) to minimize AOI inspection errors and assembly defects.
  - Distribute high-power heat sources (LDOs, Buck converters, MOSFETs) evenly rather than clustering on one edge; align heat sinks with airflow and add thermal stitching via arrays under exposed thermal pads (`EPAD`).
  - No vias directly under horizontal axial/radial TH components (short-circuit risk against component body) and no routing directly underneath crystals or high-impedance analog sensors.
