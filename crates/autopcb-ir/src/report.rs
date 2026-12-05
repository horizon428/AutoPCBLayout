use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};

/// Standardized AI-friendly & Review-Studio-ready board health report (`review_report.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReviewReport {
    pub schema_version: String,
    pub board_hash: String,
    pub fab_profile: String,
    pub fab_gate_passed: bool,
    pub overall_score: u8,
    pub dimension_scores: DimensionScores,
    pub physics_summary: PhysicsSummary,
    pub risk_items: Vec<RiskItem>,
    pub overlays: Option<OverlayFiles>,
}

impl ReviewReport {
    pub const CURRENT_SCHEMA_VERSION: &'static str = "1.0.0";

    /// Generates the machine-readable JSON Schema for upstream AI Agents & MCP clients.
    pub fn json_schema_pretty() -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&schema_for!(Self))
    }
}

/// Five-axis PCB health radar scores (0..=100 each).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DimensionScores {
    pub power_and_thermal: u8,
    pub emc_and_return_path: u8,
    pub si_and_rf: u8,
    pub dfm_margin: u8,
    pub layout_craft: u8,
}

/// Headline physical simulation telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PhysicsSummary {
    pub max_temp_c: f32,
    pub ambient_temp_c: f32,
    pub worst_ir_drop: Option<WorstIrDrop>,
    pub drc_violation_count: u32,
    /// M3-T3 Frequency-Domain PDN & Board-Level EMC summary (Hall §6.3/§10.3 + Johnson §13.9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdn_emc: Option<PdnEmcSummary>,
}

/// Compact frequency-domain PDN impedance & board-level EMC telemetry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PdnEmcSummary {
    /// Fundamental parallel-plate board cavity resonance frequency `f_10` in MHz (Johnson §13.9).
    pub cavity_f10_mhz: f32,
    /// Secondary board cavity resonance frequency `f_01` in MHz.
    pub cavity_f01_mhz: f32,
    /// Worst-case power rail peak impedance `|Z_PDN(f)|` across 100 kHz – 1 GHz (Ohms).
    pub worst_pdn_peak_ohm: f32,
    /// Frequency (MHz) of the worst PDN parallel anti-resonance peak (Hall §10.3).
    pub worst_pdn_peak_freq_mhz: f32,
    /// Name of the power rail with the highest AC impedance peak.
    pub worst_pdn_rail: Option<String>,
    /// Number of power rails analyzed in frequency domain.
    pub power_rails_analyzed: u32,
    /// Maximum DC-DC switching current loop area `A` in `mm^2` (Hall §10.1 DM radiation).
    pub max_switching_loop_area_mm2: f32,
    /// Average GND stitching via spacing estimate (mm).
    pub avg_gnd_via_pitch_mm: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorstIrDrop {
    pub net: String,
    pub drop_mv: f32,
    pub current_a: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RiskSeverity {
    Critical,
    High,
    Medium,
    Low,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RiskCategory {
    PowerAndThermal,
    EmcAndReturnPath,
    SiAndRf,
    DfmMargin,
    LayoutCraft,
}

/// Actionable, localized risk annotation shown to humans and consumed by AI Agents.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RiskItem {
    pub id: String,
    pub severity: RiskSeverity,
    pub category: RiskCategory,
    pub score_impact: i16,
    pub location_mm: [f64; 2],
    /// `[min_x, min_y, max_x, max_y]` in mm for camera focus & highlight overlay.
    pub bbox_mm: [f64; 4],
    pub affected_entities: Vec<String>,
    pub summary_zh: String,
    pub suggested_actions: Vec<SuggestedAction>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SuggestedAction {
    pub action_id: String,
    pub label_zh: String,
    pub est_score_gain: u8,
}

/// References to binary 2D/2.5D heatmap overlays for Lightweight Review Studio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OverlayFiles {
    pub thermal_grid_bin: Option<String>,
    pub ir_drop_grid_bin: Option<String>,
    pub grid_meta: GridMeta,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GridMeta {
    pub origin_mm: [f64; 2],
    pub step_mm: f64,
    pub nx: u32,
    pub ny: u32,
    pub layers: u8,
}
