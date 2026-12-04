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
    pub power_rails: Vec<PowerRailConstraint>,
    pub diff_pairs: Vec<DiffPairConstraint>,
    pub rf_modules: Vec<RfModuleConstraint>,
    pub thermal_sources: Vec<ThermalSourceSpec>,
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
