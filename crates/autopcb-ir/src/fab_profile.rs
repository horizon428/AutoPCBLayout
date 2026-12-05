use autopcb_geom::Nm;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Manufacturing capability profile for a PCB fabrication house & process tier.
/// Calibrated to JLCPCB 2026 official process capabilities (1 oz Cu baseline).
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
    /// Minimum via-to-via hole-wall spacing (JLCPCB 2026: `>= 0.20 mm`).
    #[serde(default = "default_via_hole_spacing")]
    pub min_via_hole_spacing: Nm,
    /// Minimum copper-to-V-cut panelization edge clearance (JLCPCB 2026: `>= 0.40 mm`).
    #[serde(default = "default_vcut_edge_clearance")]
    pub min_vcut_edge_clearance: Nm,
    /// Minimum silkscreen-to-exposed-pad clearance (JLCPCB 2026: `>= 0.15 mm`).
    #[serde(default = "default_silk_pad_clearance")]
    pub min_silkscreen_to_pad: Nm,
}

const fn default_via_hole_spacing() -> Nm {
    Nm::from_um(200)
}
const fn default_vcut_edge_clearance() -> Nm {
    Nm::from_um(400)
}
const fn default_silk_pad_clearance() -> Nm {
    Nm::from_um(150)
}

impl FabProfile {
    /// JLCPCB 2026 2-layer standard economical profile (5 mil safe default, 0.30/0.56 mm via, 0.13 mm solder mask bridge).
    pub fn jlcpcb_2l_standard() -> Self {
        Self {
            name: "jlcpcb_2l_standard".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 2,
            min_trace_width: Nm::from_mil(5),       // 127_000 nm (5 mil safe default)
            min_clearance: Nm::from_mil(5),         // 127_000 nm
            min_via_drill: Nm::from_um(300),        // 0.30 mm free standard drill
            min_via_diameter: Nm::from_um(560),     // 0.56 mm (0.13mm annular ring)
            min_via_annular_ring: Nm::from_um(130), // 0.13 mm
            min_hole_to_copper: Nm::from_mil(10),   // 254_000 nm
            min_edge_clearance: Nm::from_um(300),   // 0.30 mm milled rec (0.20 mm abs min)
            min_solder_mask_bridge: Nm::from_um(130), // JLCPCB 2026 1oz green oil bridge
            forbid_silkscreen_on_pad: true,
            min_via_hole_spacing: Nm::from_um(200),
            min_vcut_edge_clearance: Nm::from_um(400),
            min_silkscreen_to_pad: Nm::from_um(150),
        }
    }

    /// JLCPCB 2026 2-layer 1oz tight process limit (`0.10/0.10 mm` = 4/4 mil, `0.20/0.35 mm` via).
    pub fn jlcpcb_2l_4mil() -> Self {
        Self {
            name: "jlcpcb_2l_4mil".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 2,
            min_trace_width: Nm::from_um(100),      // 0.10 mm (4 mil)
            min_clearance: Nm::from_um(100),        // 0.10 mm (4 mil)
            min_via_drill: Nm::from_um(200),        // 0.20 mm
            min_via_diameter: Nm::from_um(350),     // 0.35 mm (0.075 mm ring)
            min_via_annular_ring: Nm::from_um(75),
            min_hole_to_copper: Nm::from_um(200),   // 0.20 mm
            min_edge_clearance: Nm::from_um(200),   // 0.20 mm milled min
            min_solder_mask_bridge: Nm::from_um(130),
            forbid_silkscreen_on_pad: true,
            min_via_hole_spacing: Nm::from_um(200),
            min_vcut_edge_clearance: Nm::from_um(400),
            min_silkscreen_to_pad: Nm::from_um(150),
        }
    }

    /// JLCPCB 2026 4-layer+ standard profile (`0.09 mm` capable / `0.10 mm` safe default, free `0.20/0.35 mm` via!).
    pub fn jlcpcb_4l_standard() -> Self {
        Self {
            name: "jlcpcb_4l_standard".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 4,
            min_trace_width: Nm::from_um(100),      // 0.10 mm rec (0.09 mm abs min on 4L+)
            min_clearance: Nm::from_um(100),        // 0.10 mm rec (0.09 mm abs min on 4L+)
            min_via_drill: Nm::from_um(200),        // 0.20 mm free standard on 4L+
            min_via_diameter: Nm::from_um(350),     // 0.35 mm (0.075 mm ring, JLCPCB 4L+ spec)
            min_via_annular_ring: Nm::from_um(75),
            min_hole_to_copper: Nm::from_um(200),   // 0.20 mm
            min_edge_clearance: Nm::from_um(250),   // 0.25 mm rec
            min_solder_mask_bridge: Nm::from_um(130),
            forbid_silkscreen_on_pad: true,
            min_via_hole_spacing: Nm::from_um(200),
            min_vcut_edge_clearance: Nm::from_um(400),
            min_silkscreen_to_pad: Nm::from_um(150),
        }
    }

    /// JLCPCB 2026 HDI multilayer profile (`0.09/0.09 mm` trace/space, `0.10/0.20 mm` laser microvia + POFV).
    pub fn jlcpcb_hdi() -> Self {
        Self {
            name: "jlcpcb_hdi".to_string(),
            vendor: "JLCPCB".to_string(),
            layer_count: 6,
            min_trace_width: Nm::from_um(90),       // 3.5 mil
            min_clearance: Nm::from_um(90),         // 3.5 mil
            min_via_drill: Nm::from_um(100),        // 0.10 mm laser microvia
            min_via_diameter: Nm::from_um(200),     // 0.20 mm microvia pad
            min_via_annular_ring: Nm::from_um(50),
            min_hole_to_copper: Nm::from_um(180),
            min_edge_clearance: Nm::from_um(200),
            min_solder_mask_bridge: Nm::from_um(100),
            forbid_silkscreen_on_pad: true,
            min_via_hole_spacing: Nm::from_um(150),
            min_vcut_edge_clearance: Nm::from_um(400),
            min_silkscreen_to_pad: Nm::from_um(150),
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
            min_solder_mask_bridge: Nm::from_um(130),
            forbid_silkscreen_on_pad: true,
            min_via_hole_spacing: Nm::from_um(200),
            min_vcut_edge_clearance: Nm::from_um(400),
            min_silkscreen_to_pad: Nm::from_um(150),
        }
    }
}
