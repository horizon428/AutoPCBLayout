use autopcb_geom::Nm;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Manufacturing capability profile for a PCB fabrication house & process tier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FabProfile {
    pub name: String,
    pub vendor: String,
    pub layer_count: u8,
    pub min_trace_width: Nm,
    pub min_clearance: Nm,
    pub min_via_drill: Nm,
    pub min_via_diameter: Nm,
    pub min_via_annular_ring: Nm,
    pub min_hole_to_copper: Nm,
    pub min_edge_clearance: Nm,
    pub min_solder_mask_bridge: Nm,
    pub forbid_silkscreen_on_pad: bool,
}

impl FabProfile {
    /// JLCPCB 2-layer standard economical profile (5 mil trace/space, 0.3mm/0.6mm via).
    pub fn jlcpcb_2l_standard() -> Self {
        Self {
            name: "jlcpcb_2l_standard".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 2,
            min_trace_width: Nm::from_mil(5),       // 127_000 nm
            min_clearance: Nm::from_mil(5),         // 127_000 nm
            min_via_drill: Nm::from_um(300),        // 0.30 mm
            min_via_diameter: Nm::from_um(560),     // 0.56 mm (0.13mm annular ring)
            min_via_annular_ring: Nm::from_um(130), // 0.13 mm
            min_hole_to_copper: Nm::from_mil(10),   // 254_000 nm
            min_edge_clearance: Nm::from_um(300),   // 0.30 mm
            min_solder_mask_bridge: Nm::from_um(100),
            forbid_silkscreen_on_pad: true,
        }
    }

    /// JLCPCB 4-layer standard economical profile (3.5 mil capable, safe default 4 mil).
    pub fn jlcpcb_4l_standard() -> Self {
        Self {
            name: "jlcpcb_4l_standard".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 4,
            min_trace_width: Nm::from_mil(4),       // 101_600 nm
            min_clearance: Nm::from_mil(4),         // 101_600 nm
            min_via_drill: Nm::from_um(300),        // 0.30 mm
            min_via_diameter: Nm::from_um(560),     // 0.56 mm
            min_via_annular_ring: Nm::from_um(130), // 0.13 mm
            min_hole_to_copper: Nm::from_mil(10),   // 254_000 nm
            min_edge_clearance: Nm::from_um(300),   // 0.30 mm
            min_solder_mask_bridge: Nm::from_um(100),
            forbid_silkscreen_on_pad: true,
        }
    }

    /// Huaqiu (华秋) 2-layer standard economical profile (5 mil / 0.3mm via).
    pub fn huaqiu_2l_standard() -> Self {
        Self {
            name: "huaqiu_2l_standard".to_string(),
            vendor: "Huaqiu".to_string(),
            layer_count: 2,
            min_trace_width: Nm::from_mil(5),
            min_clearance: Nm::from_mil(5),
            min_via_drill: Nm::from_um(300),
            min_via_diameter: Nm::from_um(600),
            min_via_annular_ring: Nm::from_um(150),
            min_hole_to_copper: Nm::from_um(250),
            min_edge_clearance: Nm::from_um(300),
            min_solder_mask_bridge: Nm::from_um(100),
            forbid_silkscreen_on_pad: true,
        }
    }
}
