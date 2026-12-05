//! M3-T1 Pre-Layout Analytical Physics Compiler (`physics.rs`).
//!
//! Synthesizes quantitative, stackup-aware physical routing & placement constraints in `< 1 ms`
//! before any copper is committed, implementing:
//! - Hall/Hall/McCall Ch. 9: Pre-Layout Solution Space methodology
//! - Howard Johnson Ch. 1/3/5/6/12: Knee frequency (`0.5 / Tr`), 6 transmission performance regions,
//!   microstrip/stripline impedance & velocity inversion, Eq. 6.23 neck-down/breakup reflection
//!   bounds, §5.3.1.8 termination stub limits, §5.5.3 dangling via quarter-wave resonance,
//!   §6.10.2 `Tr/20` differential skew limits, and adaptive loose-coupling defaults.
//! - Hall Ch. 3/4/6/10 & Freescale AN2321: `±3H` Lorentzian return-current corridors, 2L CPWG vs.
//!   4L+ solid reference plane adaptive regimes, PDN local `L_max`/`D_max` bounds, and external
//!   cable-exit Common-Mode EMI firewall tagging.

use crate::{ComponentRole, ComponentSemantics, NetClassRule, PriorityTier};
use autopcb_ir::{
    CanonicalBoard, ComponentId, DiffCouplingMode, LayerKind, NetId, SignalPhysicsSpec, Stackup,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

const C_MM_PER_NS: f64 = 299.792_458; // Speed of light in vacuum (mm/ns)

/// Adaptive board stackup physics regime detected from `Stackup::copper_layer_count()`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackupRegime {
    /// 2-layer board: reserve continuous opposite-layer GND return corridors under P0 nets
    /// and apply CPWG-aware impedance/guard heuristics.
    TwoLayerCpwg,
    /// 4+ layer board: solid internal reference planes with strict `±3H` void keepouts,
    /// microstrip vs. stripline velocity tracking, and companion return vias.
    MultiLayerReference,
}

/// Howard Johnson Ch. 3 transmission-line performance region at the signal's knee frequency.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerformanceRegion {
    Lumped,
    LcConstantLoss,
    SkinEffect,
    DielectricLoss,
}

/// Analytical electromagnetic properties compiled for a single copper layer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerPhysics {
    pub copper_index: u8,
    pub name: String,
    pub is_stripline: bool,
    /// Distance `H` from this copper layer to its nearest reference plane (mm).
    pub ref_height_mm: f32,
    /// Copper plating thickness `t` (mm).
    pub copper_thickness_mm: f32,
    /// Adjacent substrate relative permittivity.
    pub epsilon_r: f32,
    /// Effective permittivity (`epsilon_e` for microstrip, `epsilon_r` for homogeneous stripline).
    pub epsilon_eff: f32,
    /// Propagation velocity `v = c / sqrt(epsilon_eff)` in `mm/ns`.
    pub velocity_mm_per_ns: f32,
    /// Per-unit propagation delay in `ps/mm`.
    pub delay_ps_per_mm: f32,
    /// Solved nominal 50-Ohm single-ended trace width (mm) under this layer's stackup.
    pub nominal_50ohm_width_mm: f32,
}

/// Compiled quantitative physical constraint pack for one electrical net.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NetPhysicsProfile {
    /// 10%–90% edge risetime `Tr` (ns).
    pub risetime_ns: f32,
    /// Howard Johnson knee frequency `f_knee = 0.5 / Tr` (GHz).
    pub knee_freq_ghz: f32,
    /// Critical transmission-line length `L_crit = v * Tr / 6` (mm).
    pub critical_len_mm: f32,
    /// Expected transmission-line performance region at `f_knee`.
    pub region: PerformanceRegion,
    /// Target single-ended impedance `Z0` (Ohms).
    pub target_z0_ohm: f32,
    /// Optional differential impedance `Z_diff` (Ohms) for differential pair members.
    pub target_diff_z0_ohm: Option<f32>,
    /// Differential coupling preference (defaults to Howard Johnson's `Adaptive`).
    pub diff_coupling: DiffCouplingMode,
    /// Analytical target width clamped to manufacturable bounds (um).
    pub solved_width_um: i64,
    /// Nominal propagation velocity on primary outer layer (mm/ns).
    pub velocity_mm_per_ns: f32,
    /// Maximum allowable fine-pitch neck-down / pair-breakup length (mm) via Howard Johnson Eq. 6.23.
    pub max_neckdown_mm: f32,
    /// Maximum allowable series/end termination stub length `v * Tr / 3` (mm; Johnson §5.3.1.8).
    pub max_term_stub_mm: f32,
    /// Maximum differential intra-pair skew `Tr / 20` (ps; Johnson §6.10.2) — `0.0` if non-diff.
    pub max_skew_ps: f32,
    /// Equivalent geometric intra-pair skew budget on outer layer (mm).
    pub max_skew_mm: f32,
    /// EMI/Crosstalk aggressor emission strength (`0.0..5.0`).
    pub aggressor_strength: f32,
    /// EMI/Crosstalk victim susceptibility (`0.0..5.0`).
    pub victim_sensitivity: f32,
    /// True if this net touches an external connector/cable (Hall §10.5 CM EMI firewall!).
    pub is_cable_exit: bool,
    /// True if this net requires an unbroken opposite-layer/adjacent-plane `±3H` return corridor.
    pub protect_return_corridor: bool,
    /// Half-width of protected return corridor (`mm`, Hall §4.2 `±3H` bounded for 2L routability).
    pub return_corridor_half_width_mm: f32,
    /// Recommended edge-to-edge crosstalk clearance to strong aggressors (mm).
    pub required_spacing_mm: f32,
    /// Optional max decoupling capacitor distance `D_max` (mm) for power rails (Hall §6.3).
    pub max_decap_dist_mm: Option<f32>,
}

/// Complete Pre-Layout Physics Constraint Pack compiled from `CanonicalBoard` + `Stackup` + `intent`.
#[derive(Clone, Debug, Default)]
pub struct CompiledPhysicsPack {
    pub regime: Option<StackupRegime>,
    pub ref_dielectric_h_mm: f32,
    pub layers: Vec<LayerPhysics>,
    pub net_profiles: HashMap<NetId, NetPhysicsProfile>,
    pub cable_exit_nets: HashSet<NetId>,
    /// Quarter-wave stub resonance frequency (GHz) for a worst-case full-board through-via stub.
    pub full_board_via_stub_res_ghz: f32,
}

impl CompiledPhysicsPack {
    pub fn regime_or_default(&self) -> StackupRegime {
        self.regime.unwrap_or(StackupRegime::TwoLayerCpwg)
    }
}

/// Closed-form Hammerstad-Jensen microstrip characteristic impedance `Z0(W, H, t, er)`.
pub fn microstrip_z0(w_mm: f64, h_mm: f64, t_mm: f64, er: f64) -> (f64, f64) {
    let w = w_mm.max(0.05);
    let h = h_mm.max(0.05);
    let t = t_mm.max(0.005);
    // Effective width correction for finite copper thickness
    let u = w / h;
    let delta_u = if u >= 1.0 / (2.0 * std::f64::consts::PI) {
        (t / (std::f64::consts::PI * h)) * (1.0 + (2.0 * h / t).ln())
    } else {
        (t / (std::f64::consts::PI * h)) * (1.0 + (4.0 * std::f64::consts::PI * w / t).ln())
    };
    let u_eff = (u + delta_u).max(0.02);
    // Hall Eq. 2.7 effective permittivity
    let er_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 12.0 / u_eff).powf(-0.5);
    let z0 = if u_eff <= 1.0 {
        (60.0 / er_eff.sqrt()) * (8.0 / u_eff + 0.25 * u_eff).ln()
    } else {
        (120.0 * std::f64::consts::PI / er_eff.sqrt())
            / (u_eff + 1.393 + 0.667 * (u_eff + 1.444).ln())
    };
    (z0, er_eff)
}

/// Closed-form symmetric stripline characteristic impedance `Z0(W, b, t, er)` where `b = 2H`.
pub fn stripline_z0(w_mm: f64, b_mm: f64, t_mm: f64, er: f64) -> f64 {
    let w = w_mm.max(0.05);
    let b = b_mm.max(0.15);
    let t = t_mm.max(0.005);
    let arg = (4.0 * b) / (std::f64::consts::PI * (0.67 * (0.8 * w + t)).max(0.02));
    (60.0 / er.sqrt()) * arg.max(1.05).ln()
}

/// Solves trace width `W (mm)` for a target `Z0` via 28-step monotonic bisection (`< 1 us`).
pub fn solve_width_for_z0(
    target_z0: f64,
    h_mm: f64,
    t_mm: f64,
    er: f64,
    is_stripline: bool,
) -> f64 {
    let mut lo = 0.08f64;
    let mut hi = 4.50f64;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let z = if is_stripline {
            stripline_z0(mid, 2.0 * h_mm, t_mm, er)
        } else {
            microstrip_z0(mid, h_mm, t_mm, er).0
        };
        if z > target_z0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Howard Johnson Eq. 6.23: maximum short mismatch / neck-down length `L_max (mm)`
/// keeping reflection coefficient `|Gamma| <= max_gamma` (`t_d / Tr < 1/6` validity cap).
pub fn johnson_eq623_max_neckdown_mm(
    z0_ohm: f64,
    z_neck_ohm: f64,
    risetime_ns: f64,
    velocity_mm_per_ns: f64,
    max_gamma: f64,
) -> f64 {
    let ratio = (z_neck_ohm / z0_ohm.max(1.0)).max(0.2);
    let mismatch = (ratio - 1.0 / ratio).abs();
    let validity_cap_mm = (risetime_ns / 6.0) * velocity_mm_per_ns;
    if mismatch < 1e-4 {
        return validity_cap_mm.clamp(1.0, 25.0);
    }
    let td_max_ns = (2.0 * max_gamma * risetime_ns) / mismatch;
    (td_max_ns * velocity_mm_per_ns)
        .min(validity_cap_mm)
        .clamp(0.45, 25.0)
}

/// Compiles per-layer electromagnetic parameters from `Stackup`.
pub fn compile_stackup_physics(stackup: &Stackup) -> (StackupRegime, f32, Vec<LayerPhysics>, f32) {
    let cu_count = stackup.copper_layer_count();
    let regime = if cu_count >= 4 {
        StackupRegime::MultiLayerReference
    } else {
        StackupRegime::TwoLayerCpwg
    };

    let mut layers = Vec::new();
    let mut primary_h_mm = 0.21f32;
    let mut avg_er = 4.4f64;

    for (idx, sl) in stackup.layers.iter().enumerate() {
        let Some(cu_idx) = sl.copper_index else {
            continue;
        };
        let is_outer = cu_idx == 0 || cu_idx + 1 == cu_count;
        let is_stripline = !is_outer && cu_count >= 4;

        // Nearest adjacent dielectric thickness & permittivity
        let mut h_mm = 0.21f64;
        let mut er = Stackup::FR4_EPSILON_R as f64;
        if idx > 0 && stackup.layers[idx - 1].kind != LayerKind::Copper {
            h_mm = stackup.layers[idx - 1].thickness.to_mm_f64();
            er = stackup.layers[idx - 1].epsilon_r as f64;
        }
        if idx + 1 < stackup.layers.len() && stackup.layers[idx + 1].kind != LayerKind::Copper {
            let h_next = stackup.layers[idx + 1].thickness.to_mm_f64();
            let er_next = stackup.layers[idx + 1].epsilon_r as f64;
            if idx == 0 || h_next < h_mm {
                h_mm = h_next;
                er = er_next;
            }
        }
        // On 2L 1.6mm boards, Core H ≈ 1.53 mm; use actual H for microstrip and record it.
        h_mm = h_mm.clamp(0.08, 2.0);
        let t_mm = sl.thickness.to_mm_f64().clamp(0.015, 0.14);
        if cu_idx == 0 {
            primary_h_mm = h_mm as f32;
            avg_er = er;
        }

        let w50 = solve_width_for_z0(50.0, h_mm, t_mm, er, is_stripline);
        let er_eff = if is_stripline {
            er
        } else {
            microstrip_z0(w50.min(0.60), h_mm, t_mm, er).1
        };
        let v_mm_ns = C_MM_PER_NS / er_eff.sqrt();
        let delay_ps_mm = 1000.0 / v_mm_ns;

        layers.push(LayerPhysics {
            copper_index: cu_idx,
            name: sl.name.clone(),
            is_stripline,
            ref_height_mm: h_mm as f32,
            copper_thickness_mm: t_mm as f32,
            epsilon_r: er as f32,
            epsilon_eff: er_eff as f32,
            velocity_mm_per_ns: v_mm_ns as f32,
            delay_ps_per_mm: delay_ps_mm as f32,
            nominal_50ohm_width_mm: w50 as f32,
        });
    }

    let board_thk_mm = stackup.total_thickness.to_mm_f64().max(0.4);
    // Howard Johnson §5.5.3 quarter-wave stub resonance: f_res = c / (4 * L_stub * sqrt(er))
    let stub_res_ghz = (C_MM_PER_NS / (4.0 * board_thk_mm * avg_er.sqrt())) as f32;

    (regime, primary_h_mm, layers, stub_res_ghz)
}

/// Runs the Pre-Layout Analytical Physics Compiler over all nets, integrating stackup physics,
/// semantic net/component roles, and optional AI/user `CircuitIntentIR::signal_specs` overrides.
#[allow(clippy::too_many_arguments)]
pub fn compile_board_physics(
    board: &CanonicalBoard,
    components: &HashMap<ComponentId, ComponentSemantics>,
    net_comps: &HashMap<NetId, Vec<ComponentId>>,
    net_rules: &mut HashMap<NetId, NetClassRule>,
    global_gnd_nets: &HashSet<NetId>,
    power_nets: &HashSet<NetId>,
) -> CompiledPhysicsPack {
    let (regime, ref_h_mm, layers, stub_res_ghz) = compile_stackup_physics(&board.stackup);
    let top_layer = layers.first();
    let v_outer = top_layer.map(|l| l.velocity_mm_per_ns).unwrap_or(165.0) as f64;
    let t_outer = top_layer.map(|l| l.copper_thickness_mm).unwrap_or(0.035) as f64;
    let er_outer = top_layer.map(|l| l.epsilon_r).unwrap_or(4.5) as f64;
    let w50_outer_mm = top_layer.map(|l| l.nominal_50ohm_width_mm).unwrap_or(0.35) as f64;

    // Map explicit AI/user overrides from `board.intent`
    let mut spec_by_name: HashMap<String, &SignalPhysicsSpec> = HashMap::new();
    for sp in &board.intent.signal_specs {
        spec_by_name.insert(sp.net_name.to_ascii_uppercase(), sp);
    }
    let mut diff_z_by_name: HashMap<String, (f32, f32)> = HashMap::new();
    for dp in &board.intent.diff_pairs {
        diff_z_by_name.insert(
            dp.pos_net.to_ascii_uppercase(),
            (dp.target_diff_impedance_ohm, dp.max_skew_mm),
        );
        diff_z_by_name.insert(
            dp.neg_net.to_ascii_uppercase(),
            (dp.target_diff_impedance_ohm, dp.max_skew_mm),
        );
    }
    let mut rf_z_by_name: HashMap<String, f32> = HashMap::new();
    for rf in &board.intent.rf_modules {
        if let Some(ref feed) = rf.feed_net_name {
            rf_z_by_name.insert(feed.to_ascii_uppercase(), rf.target_impedance_ohm);
        }
    }

    // Identify external cable-exit nets (touching external connectors — Hall §10.5 CM EMI firewall!)
    let mut cable_exit_nets = HashSet::new();
    for (&nid, cids) in net_comps {
        if global_gnd_nets.contains(&nid) {
            continue;
        }
        let touches_ext = cids.iter().any(|cid| {
            components.get(cid).is_some_and(|cs| {
                matches!(
                    cs.role,
                    ComponentRole::EdgeConnector | ComponentRole::RfJack | ComponentRole::SimCard
                )
            })
        });
        if touches_ext {
            cable_exit_nets.insert(nid);
        }
    }

    let mut net_profiles = HashMap::with_capacity(board.nets.len());
    for (nid, net) in &board.nets {
        if global_gnd_nets.contains(&nid) {
            continue;
        }
        let u = net.name.to_ascii_uppercase();
        let rule = net_rules.get(&nid).copied().unwrap_or(NetClassRule {
            tier: PriorityTier::P3Standard,
            width_um: 150,
            top_only_preferred: false,
            si_weight: 1.0,
        });
        let cids = net_comps.get(&nid);
        let touches_rf_ant = cids.is_some_and(|v| {
            v.iter().any(|c| {
                components.get(c).is_some_and(|cs| {
                    matches!(cs.role, ComponentRole::Antenna | ComponentRole::RfJack)
                })
            })
        });
        let touches_crystal = cids.is_some_and(|v| {
            v.iter()
                .any(|c| components.get(c).is_some_and(|cs| cs.role == ComponentRole::Crystal))
        });
        let touches_inductor = cids.is_some_and(|v| {
            v.iter()
                .any(|c| components.get(c).is_some_and(|cs| cs.role == ComponentRole::Inductor))
        });

        let is_usb_diff = u.contains("USB") && (u.contains("DP") || u.contains("DM") || u.contains("D+") || u.contains("D-") || u.ends_with("_P") || u.ends_with("_N"));
        let is_diff = is_usb_diff || diff_z_by_name.contains_key(&u);
        let is_rf = touches_rf_ant || rf_z_by_name.contains_key(&u) || u.starts_with("RF_");
        let is_clk = touches_crystal || u.contains("CLK") || u.contains("XIN") || u.contains("XOUT") || u.contains("XTAL") || u.contains("SCLK");
        let is_qspi = u.contains("QSPI") || u.contains("SDIO") || u.contains("SPI");
        let is_sw = touches_inductor && !power_nets.contains(&nid) || u.contains("_SW") || u == "SW" || u.contains("LX");
        let is_analog = u.contains("ADC") || u.contains("AIN") || u.contains("SENS") || u.contains("MIC") || u.contains("VREF");
        let is_pwr = power_nets.contains(&nid);

        // 1. Infer default edge risetime Tr (ns), target Z0, aggressor & victim weights
        let (
            mut risetime_ns,
            mut target_z0,
            target_diff_z0,
            mut agg_str,
            mut vic_sens,
            mut protect_ret,
        ) = if is_rf {
            (0.18f32, rf_z_by_name.get(&u).copied().unwrap_or(50.0), None, 4.5f32, 5.0f32, true)
        } else if is_diff {
            let dz = diff_z_by_name
                .get(&u)
                .map(|x| x.0)
                .unwrap_or(if is_usb_diff { 90.0 } else { 100.0 });
            (0.50, dz * 0.55, Some(dz), 3.2, 4.5, true)
        } else if is_clk {
            (0.80, 50.0, None, 5.0, 4.8, true)
        } else if is_qspi {
            // On 4L+ protect return corridor; on 2L reserve opposite-layer corridor strictly for
            // RF/Diff/Clock so QSPI 6-wire fanout around QFN doesn't choke bottom-layer routing!
            let protect_qspi = regime == StackupRegime::MultiLayerReference;
            (1.20, 50.0, None, 3.5, 3.2, protect_qspi)
        } else if is_sw {
            (1.50, 50.0, None, 5.0, 1.0, false)
        } else if is_analog {
            (10.0, 50.0, None, 0.3, 4.8, true)
        } else if is_pwr {
            (8.0, 50.0, None, 1.2, 1.2, false)
        } else if rule.tier == PriorityTier::P2BusInterface {
            (2.50, 50.0, None, 2.0, 2.2, false)
        } else {
            (6.00, 50.0, None, 0.6, 0.8, false)
        };

        let mut is_cable_exit = cable_exit_nets.contains(&nid);
        let mut max_refl_pct = 5.0f32;
        let mut diff_coupling = DiffCouplingMode::Adaptive;

        // Apply explicit AI/user overrides from `intent.json`
        if let Some(sp) = spec_by_name.get(&u) {
            if let Some(tr) = sp.risetime_ns {
                risetime_ns = tr.clamp(0.03, 100.0);
            }
            if let Some(z0) = sp.target_z0_ohm {
                target_z0 = z0.clamp(20.0, 150.0);
            }
            if let Some(rp) = sp.max_reflection_pct {
                max_refl_pct = rp.clamp(1.0, 25.0);
            }
            if let Some(cm) = sp.coupling_mode {
                diff_coupling = cm;
            }
            if let Some(ce) = sp.is_cable_exit {
                is_cable_exit = ce;
                if ce {
                    cable_exit_nets.insert(nid);
                } else {
                    cable_exit_nets.remove(&nid);
                }
            }
            if let Some(a) = sp.aggressor_strength {
                agg_str = a.clamp(0.0, 5.0);
            }
            if let Some(v) = sp.victim_sensitivity {
                vic_sens = v.clamp(0.0, 5.0);
            }
            if risetime_ns <= 1.2 {
                protect_ret = true;
            }
        }

        // Hall §10.5 Common-Mode EMI Firewall: any net exiting via an external connector becomes a
        // high-sensitivity victim so clocks/Buck-SW never couple noise onto external cables!
        if is_cable_exit && !is_pwr {
            vic_sens = vic_sens.max(3.5);
        }

        // 2. Compute Howard Johnson fundamental metrics
        let knee_freq_ghz = 0.5 / risetime_ns.max(0.02);
        let critical_len_mm = (v_outer as f32) * risetime_ns / 6.0;
        let region = if knee_freq_ghz >= 0.50 {
            PerformanceRegion::DielectricLoss
        } else if knee_freq_ghz >= 0.03 {
            PerformanceRegion::SkinEffect
        } else if critical_len_mm < 150.0 {
            PerformanceRegion::LcConstantLoss
        } else {
            PerformanceRegion::Lumped
        };

        // 3. Analytical width resolution respecting 2L CPWG vs 4L+ microstrip/stripline regime
        let solved_width_um: i64 = match regime {
            StackupRegime::MultiLayerReference => {
                if is_rf || is_diff || (rule.tier == PriorityTier::P0CriticalSiRf && !is_pwr) {
                    let z_target = if is_diff {
                        // Howard Johnson loose/adaptive default: single-ended track near Z_diff/2
                        let dz = target_diff_z0.unwrap_or(90.0) as f64;
                        match diff_coupling {
                            DiffCouplingMode::Tight => dz * 0.58,
                            DiffCouplingMode::Adaptive => dz * 0.53,
                            DiffCouplingMode::Loose => dz * 0.50,
                        }
                    } else {
                        target_z0 as f64
                    };
                    let w_mm = solve_width_for_z0(z_target, ref_h_mm as f64, t_outer, er_outer, false);
                    ((w_mm * 1000.0).round() as i64).clamp(120, 550)
                } else {
                    rule.width_um
                }
            }
            StackupRegime::TwoLayerCpwg => {
                // On 2L 1.6mm FR-4, pure microstrip 50-Ohm would be ~2.9 mm (unroutable!),
                // so CPWG (coplanar waveguide with side GND) uses compact 0.50mm RF / 0.25mm diff!
                if is_rf {
                    ((w50_outer_mm * 1000.0).round() as i64).clamp(450, 550)
                } else if is_diff {
                    250
                } else {
                    rule.width_um
                }
            }
        };

        // Keep `net_rules` synchronized with analytical width so downstream router uses it seamlessly
        if let Some(nr) = net_rules.get_mut(&nid) {
            nr.width_um = solved_width_um;
        }

        // 4. Howard Johnson Eq. 6.23 neck-down reflection length bound (when escaping fine-pitch QFN/BGA at 150 um)
        let neck_w_mm = 0.15f64;
        let z_neck = if regime == StackupRegime::MultiLayerReference {
            microstrip_z0(neck_w_mm, ref_h_mm as f64, t_outer, er_outer).0
        } else {
            // Effective 2L CPWG neck-down impedance estimate (~1.25x nominal)
            target_z0 as f64 * 1.25
        };
        let max_neckdown_mm = johnson_eq623_max_neckdown_mm(
            target_z0 as f64,
            z_neck,
            risetime_ns as f64,
            v_outer,
            (max_refl_pct / 100.0) as f64,
        ) as f32;

        // 5. Series/end termination stub max length (Johnson §5.3.1.8: t_stub < Tr / 3)
        let max_term_stub_mm = ((v_outer as f32) * risetime_ns / 3.0).clamp(1.5, 35.0);

        // 6. Differential intra-pair skew budget (Johnson §6.10.2: Tr / 20 -> < 2.5% diff-to-CM conversion)
        let (max_skew_ps, max_skew_mm) = if is_diff {
            let ps = (risetime_ns * 1000.0) / 20.0;
            let phys_mm = (ps / 1000.0) * (v_outer as f32);
            let mm = diff_z_by_name
                .get(&u)
                .map(|x| x.1.min(phys_mm))
                .unwrap_or(phys_mm);
            (ps, mm)
        } else {
            (0.0, 0.0)
        };

        // 7. Return-corridor half-width (Hall §4.2: ±3H captures 79.5% of return current;
        //    on 2L 1.6mm boards cap at 0.80 mm to preserve practical bottom-layer routability!)
        let return_corridor_half_width_mm = match regime {
            StackupRegime::MultiLayerReference => (3.0 * ref_h_mm).clamp(0.40, 1.20),
            StackupRegime::TwoLayerCpwg => 0.70,
        };

        // 8. Required crosstalk spacing (3W / 3H scaling)
        let w_mm = solved_width_um as f32 / 1000.0;
        let required_spacing_mm = if agg_str >= 3.5 || vic_sens >= 4.0 {
            (3.0 * w_mm).clamp(0.40, 0.90)
        } else if agg_str >= 2.0 || vic_sens >= 2.5 {
            (2.0 * w_mm).clamp(0.25, 0.55)
        } else {
            0.15
        };

        // 9. Power rail local decoupling distance budget (Hall §6.3: L_plane ≈ 31.9 * D * H / W nH)
        let max_decap_dist_mm = if is_pwr {
            let f_tran_ghz = 0.35 / risetime_ns.max(0.5);
            // Assume 50mV ripple / 0.25A transient per local IC pin -> L_max ≈ 0.05 / (2*pi*f*0.25) nH
            let l_max_nh = (0.05 / (2.0 * std::f32::consts::PI * f_tran_ghz * 0.25)).clamp(1.2, 8.0);
            // Invert L_plane = 31.9 * D * H / W with effective plane width W ≈ 6mm, cap to practical 2..6mm
            let h_eff = ref_h_mm.min(0.45);
            let d_in = (l_max_nh * (6.0 / 25.4)) / (31.9 * (h_eff / 25.4).max(0.004));
            Some((d_in * 25.4).clamp(2.2, 6.5))
        } else {
            None
        };

        net_profiles.insert(
            nid,
            NetPhysicsProfile {
                risetime_ns,
                knee_freq_ghz,
                critical_len_mm,
                region,
                target_z0_ohm: target_z0,
                target_diff_z0_ohm: target_diff_z0,
                diff_coupling,
                solved_width_um,
                velocity_mm_per_ns: v_outer as f32,
                max_neckdown_mm,
                max_term_stub_mm,
                max_skew_ps,
                max_skew_mm,
                aggressor_strength: agg_str,
                victim_sensitivity: vic_sens,
                is_cable_exit,
                protect_return_corridor: protect_ret,
                return_corridor_half_width_mm,
                required_spacing_mm,
                max_decap_dist_mm,
            },
        );
    }

    CompiledPhysicsPack {
        regime: Some(regime),
        ref_dielectric_h_mm: ref_h_mm,
        layers,
        net_profiles,
        cable_exit_nets,
        full_board_via_stub_res_ghz: stub_res_ghz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_layer_50ohm_microstrip_solves_accurately() {
        // JLCPCB JLC04161H: H = 0.210 mm, t = 0.035 mm, er = 4.4 -> 50-Ohm microstrip ≈ 0.35..0.41 mm
        let w = solve_width_for_z0(50.0, 0.210, 0.035, 4.4, false);
        assert!(w > 0.30 && w < 0.44, "unexpected 50-ohm width: {w} mm");
        let (z, er_eff) = microstrip_z0(w, 0.210, 0.035, 4.4);
        assert!((z - 50.0).abs() < 0.25, "Z0 mismatch: {z}");
        assert!(er_eff > 3.0 && er_eff < 3.7);
    }

    #[test]
    fn johnson_eq623_neckdown_scales_with_risetime() {
        let fast = johnson_eq623_max_neckdown_mm(50.0, 65.0, 0.20, 165.0, 0.05);
        let slow = johnson_eq623_max_neckdown_mm(50.0, 65.0, 1.00, 165.0, 0.05);
        assert!(slow > fast * 4.0, "fast={fast}, slow={slow}");
        assert!((0.45..8.0).contains(&fast));
    }

    #[test]
    fn stackup_regime_switches_between_2l_and_4l() {
        let (r2, _, l2, _) = compile_stackup_physics(&Stackup::jlcpcb_2l_1_6mm_1oz());
        let (r4, _, l4, _) = compile_stackup_physics(&Stackup::jlcpcb_4l_jlc04161h());
        assert_eq!(r2, StackupRegime::TwoLayerCpwg);
        assert_eq!(r4, StackupRegime::MultiLayerReference);
        assert_eq!(l2.len(), 2);
        assert_eq!(l4.len(), 4);
        assert!(!l4[0].is_stripline);
        assert!(l4[1].is_stripline);
        // Microstrip must be faster than stripline (Johnson §12.4)!
        assert!(l4[0].velocity_mm_per_ns > l4[1].velocity_mm_per_ns + 10.0);
    }
}
