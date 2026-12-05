use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Reference to a specific component pad (e.g. `U1` pin `3`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct PinRef {
    pub designator: String,
    pub pad_number: String,
}

/// Structured high-level electrical, thermal, RF, and safety intent for a PCB.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CircuitIntentIR {
    pub ambient_temp_c: Option<f32>,
    #[serde(default)]
    pub power_rails: Vec<PowerRailConstraint>,
    #[serde(default)]
    pub diff_pairs: Vec<DiffPairConstraint>,
    #[serde(default)]
    pub rf_modules: Vec<RfModuleConstraint>,
    #[serde(default)]
    pub thermal_sources: Vec<ThermalSourceSpec>,
    /// Optional per-net high-speed physics overrides (risetime, target Z0, coupling mode, EMI role).
    /// Any net omitted here receives automatic analytical defaults from the Pre-Layout Physics Compiler.
    #[serde(default)]
    pub signal_specs: Vec<SignalPhysicsSpec>,
}

/// Differential pair coupling strategy (Howard Johnson Ch. 6: Adaptive loose-preferred default).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DiffCouplingMode {
    /// Howard Johnson recommended default: prefer loose coupling (`S >= 3H..4H`) where space allows
    /// to cut skin-effect loss & breakup reflections; tighten smoothly only in dense bottlenecks.
    #[default]
    Adaptive,
    /// Strictly prefer loosely coupled pairs (`Z_diff ≈ 2 * Z_0`).
    Loose,
    /// Tightly coupled pairs for extreme routing density (requires width recalculation & breakup guard).
    Tight,
}

/// Optional AI/user per-net high-speed physics override for the Pre-Layout Constraint Compiler.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SignalPhysicsSpec {
    pub net_name: String,
    /// 10%–90% signal edge risetime in nanoseconds (governs f_knee = 0.5 / Tr and L_crit).
    #[serde(default)]
    pub risetime_ns: Option<f32>,
    /// Target single-ended characteristic impedance in Ohms (e.g. 50.0).
    #[serde(default)]
    pub target_z0_ohm: Option<f32>,
    /// Maximum allowable lumped/neck-down reflection coefficient in percent (default 5.0%).
    #[serde(default)]
    pub max_reflection_pct: Option<f32>,
    /// Differential coupling strategy override.
    #[serde(default)]
    pub coupling_mode: Option<DiffCouplingMode>,
    /// Explicit override for whether this net exits the board via an external cable/connector (CM EMI firewall).
    #[serde(default)]
    pub is_cable_exit: Option<bool>,
    /// Optional aggressor strength override (`0.0..5.0`).
    #[serde(default)]
    pub aggressor_strength: Option<f32>,
    /// Optional victim sensitivity override (`0.0..5.0`).
    #[serde(default)]
    pub victim_sensitivity: Option<f32>,
}

/// Power / high-current net specification (V1 target: up to 24V / 5A).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PowerRailConstraint {
    pub net_name: String,
    pub voltage_v: f32,
    pub max_current_a: f32,
    pub max_ir_drop_mv: f32,
    pub max_temp_rise_c: f32,
    pub source_pins: Vec<PinRef>,
    pub sink_pins: Vec<PinRef>,
}

/// Differential pair routing & verification target (USB 90 Ohm, CAN/RS-485 120 Ohm).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiffPairConstraint {
    pub name: String,
    pub pos_net: String,
    pub neg_net: String,
    pub target_diff_impedance_ohm: f32,
    pub max_skew_mm: f32,
    pub require_continuous_ref_plane: bool,
}

/// Pre-certified RF module constraint (V1 scope: ESP32/BLE/Wi-Fi/LoRa modules + IPEX/SMA 50 Ohm CPWG).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RfModuleConstraint {
    pub designator: String,
    pub module_model: String,
    /// Board-coordinate keepout polygon in mm where copper and routing are forbidden.
    pub antenna_keepout_poly_mm: Vec<[f64; 2]>,
    /// Optional 50 Ohm CPWG feed net (e.g., to external IPEX/SMA connector).
    pub feed_net_name: Option<String>,
    pub target_impedance_ohm: f32,
}

/// Explicit component heat source for 2.5D thermal simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThermalSourceSpec {
    pub designator: String,
    pub power_dissipation_mw: f32,
    pub max_junction_or_case_temp_c: Option<f32>,
}
