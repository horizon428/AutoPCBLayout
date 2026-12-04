use crate::ids::LayerKind;
use autopcb_geom::Nm;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Complete PCB physical stackup specification (top-to-bottom order).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Stackup {
    pub name: String,
    pub layers: Vec<StackupLayer>,
    pub total_thickness: Nm,
}

/// A single copper or dielectric layer in the stackup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StackupLayer {
    /// Copper layer index (`Some(0)` = Top/F.Cu, `Some(N-1)` = Bottom/B.Cu); `None` for dielectrics.
    pub copper_index: Option<u8>,
    pub name: String,
    pub kind: LayerKind,
    /// Thickness in nanometers (1 oz Cu ≈ 35_000 nm, 2 oz Cu ≈ 70_000 nm).
    pub thickness: Nm,
    /// Relative permittivity (FR-4 ≈ 4.4..4.6; 1.0 for copper).
    pub epsilon_r: f32,
    /// Thermal conductivity in `W/(m·K)` (Cu ≈ 385.0, FR-4 ≈ 0.35).
    pub thermal_conductivity: f32,
    /// Electrical conductivity at 20 deg C in `S/m` (Cu ≈ 5.8e7, dielectric = 0.0).
    pub electrical_conductivity: f32,
}

impl Stackup {
    pub const CU_THERMAL_K: f32 = 385.0;
    pub const CU_SIGMA_20C: f32 = 5.8e7;
    pub const FR4_THERMAL_K: f32 = 0.35;
    pub const FR4_EPSILON_R: f32 = 4.5;

    /// Standard 2-layer 1.6mm FR-4, 1 oz copper (JLCPCB / Huaqiu standard).
    pub fn jlcpcb_2l_1_6mm_1oz() -> Self {
        Self {
            name: "JLCPCB-2L-1.6mm-1oz".to_string(),
            total_thickness: Nm::from_um(1_600),
            layers: vec![
                StackupLayer {
                    copper_index: Some(0),
                    name: "F.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(35),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
                StackupLayer {
                    copper_index: None,
                    name: "Core".to_string(),
                    kind: LayerKind::Core,
                    thickness: Nm::from_um(1_530),
                    epsilon_r: Self::FR4_EPSILON_R,
                    thermal_conductivity: Self::FR4_THERMAL_K,
                    electrical_conductivity: 0.0,
                },
                StackupLayer {
                    copper_index: Some(1),
                    name: "B.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(35),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
            ],
        }
    }

    /// Standard 4-layer 1.6mm FR-4 (JLCPCB JLC04161H-7628: 1oz outer, 0.5oz inner).
    pub fn jlcpcb_4l_jlc04161h() -> Self {
        Self {
            name: "JLC04161H-7628".to_string(),
            total_thickness: Nm::from_um(1_600),
            layers: vec![
                StackupLayer {
                    copper_index: Some(0),
                    name: "F.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(35),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
                StackupLayer {
                    copper_index: None,
                    name: "Prepreg 7628".to_string(),
                    kind: LayerKind::Prepreg,
                    thickness: Nm::from_um(210),
                    epsilon_r: 4.4,
                    thermal_conductivity: Self::FR4_THERMAL_K,
                    electrical_conductivity: 0.0,
                },
                StackupLayer {
                    copper_index: Some(1),
                    name: "In1.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(17),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
                StackupLayer {
                    copper_index: None,
                    name: "Core".to_string(),
                    kind: LayerKind::Core,
                    thickness: Nm::from_um(1_065),
                    epsilon_r: Self::FR4_EPSILON_R,
                    thermal_conductivity: Self::FR4_THERMAL_K,
                    electrical_conductivity: 0.0,
                },
                StackupLayer {
                    copper_index: Some(2),
                    name: "In2.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(17),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
                StackupLayer {
                    copper_index: None,
                    name: "Prepreg 7628".to_string(),
                    kind: LayerKind::Prepreg,
                    thickness: Nm::from_um(210),
                    epsilon_r: 4.4,
                    thermal_conductivity: Self::FR4_THERMAL_K,
                    electrical_conductivity: 0.0,
                },
                StackupLayer {
                    copper_index: Some(3),
                    name: "B.Cu".to_string(),
                    kind: LayerKind::Copper,
                    thickness: Nm::from_um(35),
                    epsilon_r: 1.0,
                    thermal_conductivity: Self::CU_THERMAL_K,
                    electrical_conductivity: Self::CU_SIGMA_20C,
                },
            ],
        }
    }

    pub fn copper_layer_count(&self) -> u8 {
        self.layers
            .iter()
            .filter(|l| l.kind == LayerKind::Copper)
            .count() as u8
    }

    pub fn copper_layer(&self, copper_index: u8) -> Option<&StackupLayer> {
        self.layers
            .iter()
            .find(|l| l.copper_index == Some(copper_index))
    }
}
