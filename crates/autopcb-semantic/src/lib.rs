//! Deterministic circuit semantic analysis: classifies component roles, clusters functional
//! sub-circuits, compiles pre-layout high-speed physics constraints, and derives implicit
//! placement/routing rules directly from `CanonicalBoard`.

pub mod physics;

use autopcb_geom::{BBox2, Nm, Point2};
use autopcb_ir::{CanonicalBoard, Component, ComponentId, NetId};
pub use physics::{
    compile_board_physics, compile_stackup_physics, johnson_eq623_max_neckdown_mm, microstrip_z0,
    solve_width_for_z0, stripline_z0, CompiledPhysicsPack, LayerPhysics, NetPhysicsProfile,
    PerformanceRegion, StackupRegime,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Functional role inferred for a PCB component.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
    Mcu,
    RfModule,
    Antenna,
    RfJack,
    SimCard,
    EdgeConnector,
    BatteryHolder,
    MountingHole,
    Crystal,
    PowerIc,
    Inductor,
    BulkCap,
    DecouplingCap,
    Memory,
    SensorOrSwitch,
    GeneralIc,
    Passive,
}

/// Spatial boundary preference derived from component role.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgePreference {
    None,
    CornerAnchor,
    RequiredEdge,
    RfEdgeWithKeepout,
    PreferredEdge,
}

/// Functional module zone classification (for clustering & Review Studio color coding).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionalDomain {
    McuCore,
    RfAndCellular,
    PowerAndBattery,
    UsbAndInterface,
    SensorsAndUi,
    Mechanical,
}

impl FunctionalDomain {
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::McuCore => "主控核心区",
            Self::RfAndCellular => "无线射频与天线区",
            Self::PowerAndBattery => "电源与电池区",
            Self::UsbAndInterface => "USB与对外接口区",
            Self::SensorsAndUi => "传感与人机交互区",
            Self::Mechanical => "机械安装定位",
        }
    }

    pub const fn color_hex(self) -> &'static str {
        match self {
            Self::McuCore => "#3b82f6",
            Self::RfAndCellular => "#a855f7",
            Self::PowerAndBattery => "#ef4444",
            Self::UsbAndInterface => "#10b981",
            Self::SensorsAndUi => "#f59e0b",
            Self::Mechanical => "#64748b",
        }
    }
}

/// Per-component semantic profile produced by `analyze_board`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentSemantics {
    #[serde(skip)]
    pub id: ComponentId,
    pub designator: String,
    pub role: ComponentRole,
    pub domain: FunctionalDomain,
    pub edge_pref: EdgePreference,
    /// True if this part is a good candidate for Bottom-side placement under high board density.
    pub bottom_side_friendly: bool,
    /// True if this component has through-hole drills (`pad.drill.is_some()`).
    pub has_th_pads: bool,
    /// True if this component has copper pads on BOTH Top and Bottom layers (e.g. double-sided finger connector).
    pub has_both_copper_sides: bool,
    /// True if bulky mechanical / TH body part should mount on Bottom under dense boards to preserve single-side SMT reflow on Top.
    pub prefer_bottom_mech: bool,
    /// True if this component has through-hole drills or copper pads on BOTH Top and Bottom layers.
    pub occupies_both_sides: bool,
    /// Tightly coupled parent IC / anchor (e.g., Crystal/Flash/DecouplingCap -> MCU, RF match -> RF Module).
    #[serde(skip)]
    pub parent_ic: Option<ComponentId>,
    /// Functional block / room ID assigned by Schematic + Netlist clustering.
    pub block_id: Option<usize>,
    pub body_width_mm: f64,
    pub body_height_mm: f64,
    pub area_mm2: f64,
    pub pin_count: usize,
}

/// Weighted attraction between strongly coupled components (e.g., Crystal <-> MCU, Antenna <-> RF Module).
#[derive(Clone, Debug)]
pub struct AffinityConstraint {
    pub comp_a: ComponentId,
    pub comp_b: ComponentId,
    pub weight: f32,
    pub reason: &'static str,
}

/// EMC / thermal separation repulsion between noisy/hot parts and sensitive parts.
#[derive(Clone, Debug)]
pub struct RepulsionConstraint {
    pub comp_a: ComponentId,
    pub comp_b: ComponentId,
    pub min_dist_mm: f32,
    pub weight: f32,
}

/// Signal-integrity & physical layout/routing priority tier (P0 highest -> P3 standard).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorityTier {
    /// RF 50-Ohm feedlines, USB/CAN diff pairs, crystals, QSPI flash.
    P0CriticalSiRf,
    /// High-current battery/VBUS/Buck switch trunks & regulated power rails.
    P1PowerTrunk,
    /// Multi-line buses, USIM, I2C, UART, SWD debug interfaces.
    P2BusInterface,
    /// General digital control, buttons, LEDs, slow sensors.
    P3Standard,
}

/// Physics-driven routing & SI rule derived per electrical net.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct NetClassRule {
    pub tier: PriorityTier,
    /// Target nominal trace width in micrometers (e.g., 500 um power/RF, 350 um logic rail, 250 um diff, 200 um signal).
    pub width_um: i64,
    /// True if top-layer-only routing (0 vias) is strongly preferred (RF feedlines, crystal clock).
    pub top_only_preferred: bool,
    /// Relative placement & SI optimization weight (`1.0`..`5.0`).
    pub si_weight: f32,
}

/// Cohesive functional sub-circuit block / room derived from Schematic proximity + Netlist topology.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionalBlock {
    pub id: usize,
    pub name: String,
    pub domain: FunctionalDomain,
    pub priority_tier: PriorityTier,
    #[serde(skip)]
    pub anchor: ComponentId,
    #[serde(skip)]
    pub members: Vec<ComponentId>,
    pub member_designators: Vec<String>,
    pub total_area_mm2: f64,
}

/// Complete semantic analysis result consumed by `autopcb-place`, `autopcb-route`, and `autopcb-cli`.
#[derive(Clone, Debug)]
pub struct SemanticAnalysis {
    pub components: HashMap<ComponentId, ComponentSemantics>,
    pub ordered_ids: Vec<ComponentId>,
    /// Central highest-connectivity active IC hub (typically the primary MCU, e.g. RP2040/STM32).
    pub hub_component: Option<ComponentId>,
    pub blocks: Vec<FunctionalBlock>,
    pub net_rules: HashMap<NetId, NetClassRule>,
    /// M3-T1 Pre-Layout Analytical Physics Constraint Pack (Hall Ch. 9 + Johnson Ch. 3/5/6/12).
    pub physics: CompiledPhysicsPack,
    pub affinities: Vec<AffinityConstraint>,
    pub repulsions: Vec<RepulsionConstraint>,
    pub global_gnd_nets: HashSet<NetId>,
    pub power_nets: HashSet<NetId>,
    pub board_area_mm2: f64,
    pub total_component_area_mm2: f64,
    pub single_side_utilization: f64,
    pub recommend_dual_side: bool,
}

/// Computes effective local unrotated courtyard box for a component (falls back to pad envelope + 0.3mm).
pub fn component_body_bbox(board: &CanonicalBoard, comp: &Component) -> BBox2 {
    if let Some(c) = comp.courtyard {
        if c.width().0 > 0 && c.height().0 > 0 {
            return c;
        }
    }
    let mut acc: Option<BBox2> = None;
    for &pid in &comp.pads {
        if let Some(pad) = board.pads.get(pid) {
            let local_pos = (pad.position - comp.origin).rotate(-comp.rotation);
            let local_rot = pad.rotation - comp.rotation;
            let pb = pad.shape.world_bbox(local_pos, local_rot);
            acc = Some(match acc {
                Some(prev) => prev.union(pb),
                None => pb,
            });
        }
    }
    acc.map(|b| b.expand(Nm::from_um(200)))
        .unwrap_or_else(|| BBox2::from_points(Point2::from_mm(-1.0, -1.0), Point2::from_mm(1.0, 1.0)))
}

/// Runs deterministic circuit topology recognition, role classification, and implicit constraint derivation.
pub fn analyze_board(board: &CanonicalBoard) -> SemanticAnalysis {
    // 1. Identify GND & Power nets
    let mut global_gnd_nets = HashSet::new();
    let mut power_nets = HashSet::new();
    for (nid, net) in &board.nets {
        let u = net.name.to_ascii_uppercase();
        if u == "GND" || u == "AGND" || u == "DGND" || u == "PGND" || u.ends_with("_GND") {
            global_gnd_nets.insert(nid);
        } else if !u.contains("SCL")
            && !u.contains("SDA")
            && !u.contains("TXD")
            && !u.contains("RXD")
            && !u.contains("UART")
            && !u.contains("INT")
            && !u.contains("GPIO")
            && !u.contains("SWD")
            && !u.contains("CLK")
            && !u.contains("RST")
            && !u.contains("ADC")
            && !u.contains("PWM")
            && (u.starts_with('+')
                || u.contains("VCC")
                || u.contains("VDD")
                || u.contains("VBUS")
                || u.contains("VBAT")
                || u.contains("VLIBAT")
                || u.contains("CRBAT")
                || u.contains("VSYS")
                || u.contains("3V3")
                || u.contains("3.3V")
                || u.contains("1.8V")
                || u.contains("1.1V")
                || u.contains("5V")
                || u.contains("24V")
                || u.contains("PWR"))
        {
            power_nets.insert(nid);
        }
    }

    // Build net -> connected components adjacency
    let mut net_comps: HashMap<NetId, Vec<ComponentId>> = HashMap::new();
    let mut comp_nets: HashMap<ComponentId, HashSet<NetId>> = HashMap::new();
    for (cid, comp) in &board.components {
        let entry = comp_nets.entry(cid).or_default();
        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                if let Some(nid) = pad.net {
                    if entry.insert(nid) {
                        net_comps.entry(nid).or_default().push(cid);
                    }
                }
            }
        }
    }

    // 2. Deterministic ordering of components by designator
    let mut ordered_ids: Vec<ComponentId> = board.components.keys().collect();
    ordered_ids.sort_by(|a, b| board.components[*a].designator.cmp(&board.components[*b].designator));

    // 3. Classify every component's role, functional domain, edge preference, and area
    let mut components: HashMap<ComponentId, ComponentSemantics> = HashMap::new();
    let mut total_comp_area = 0.0_f64;

    for &cid in &ordered_ids {
        let comp = &board.components[cid];
        let body = component_body_bbox(board, comp);
        let w_mm = body.width().to_mm_f64().max(0.6);
        let h_mm = body.height().to_mm_f64().max(0.6);
        let area_mm2 = w_mm * h_mm;
        total_comp_area += area_mm2;

        let nets_of_comp = comp_nets.get(&cid);
        let role = classify_role(comp, board, nets_of_comp, &global_gnd_nets, &power_nets, area_mm2);
        let domain = classify_domain(role, comp, board, nets_of_comp);
        let edge_pref = match role {
            ComponentRole::MountingHole => EdgePreference::CornerAnchor,
            ComponentRole::Antenna => EdgePreference::RfEdgeWithKeepout,
            ComponentRole::EdgeConnector => EdgePreference::RequiredEdge,
            ComponentRole::RfModule
            | ComponentRole::RfJack
            | ComponentRole::SimCard
            | ComponentRole::SensorOrSwitch => EdgePreference::PreferredEdge,
            _ => EdgePreference::None,
        };
        let num_layers = board.stackup.copper_layer_count().max(2);
        let top_bit = 1u32;
        let bot_bit = 1u32 << (num_layers - 1);
        let mut has_th_drill = false;
        let mut has_top_copper = false;
        let mut has_bot_copper = false;
        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                if pad.drill.is_some() {
                    has_th_drill = true;
                }
                if (pad.copper_layers.0 & top_bit) != 0 {
                    has_top_copper = true;
                }
                if (pad.copper_layers.0 & bot_bit) != 0 {
                    has_bot_copper = true;
                }
            }
        }
        let has_both_copper_sides = !has_th_drill && has_top_copper && has_bot_copper;
        let occupies_both_sides =
            has_th_drill || (has_top_copper && has_bot_copper) || role == ComponentRole::MountingHole;

        let aspect = (w_mm.max(h_mm)) / (w_mm.min(h_mm).max(0.5));
        let has_bat_net = nets_of_comp.is_some_and(|ns| {
            ns.iter().any(|&nid| {
                let u = board.net_name(Some(nid)).to_ascii_uppercase();
                u.contains("BAT")
            })
        });
        // Learned from single-side SMT reflow economy: bulky TH / mechanical body parts mount cleanly
        // on Bottom so ~95% of SMDs stay on Top (and Top SMDs can safely populate behind TH plastic bodies
        // while avoiding only their actual TH drill pins!).
        let max_dim = w_mm.max(h_mm);
        let prefer_bottom_mech = role == ComponentRole::BatteryHolder
            || (role == ComponentRole::SensorOrSwitch && has_th_drill && max_dim >= 14.0 && aspect >= 2.5)
            || (role == ComponentRole::EdgeConnector
                && comp.pads.len() <= 4
                && !has_both_copper_sides
                && has_bat_net
                && !comp.designator.to_ascii_uppercase().starts_with("USB"));

        let bottom_side_friendly = !has_both_copper_sides
            && (prefer_bottom_mech
                || (!has_th_drill
                    && matches!(
                        role,
                        ComponentRole::SimCard
                            | ComponentRole::DecouplingCap
                            | ComponentRole::Passive
                    )));

        components.insert(
            cid,
            ComponentSemantics {
                id: cid,
                designator: comp.designator.clone(),
                role,
                domain,
                edge_pref,
                bottom_side_friendly,
                has_th_pads: has_th_drill,
                has_both_copper_sides,
                prefer_bottom_mech,
                occupies_both_sides,
                parent_ic: None,
                block_id: None,
                body_width_mm: w_mm,
                body_height_mm: h_mm,
                area_mm2,
                pin_count: comp.pads.len(),
            },
        );
    }

    // 4. Derive implicit high-weight Affinity pairs (1-hop & 2-hop chains) + parent_ic bindings
    let mut affinities = Vec::new();
    let mut repulsions = Vec::new();

    for (nid, cids) in &net_comps {
        if global_gnd_nets.contains(nid) || cids.len() < 2 || cids.len() > 16 {
            continue;
        }
        let is_pwr = power_nets.contains(nid);
        for i in 0..cids.len() {
            for j in (i + 1)..cids.len() {
                let a = cids[i];
                let b = cids[j];
                let ra = components[&a].role;
                let rb = components[&b].role;

                let (weight, reason) = match (ra, rb) {
                    (ComponentRole::Antenna, ComponentRole::RfModule)
                    | (ComponentRole::RfModule, ComponentRole::Antenna) => (18.0, "rf_antenna_feed"),
                    (ComponentRole::RfJack, ComponentRole::Antenna | ComponentRole::RfModule)
                    | (ComponentRole::Antenna | ComponentRole::RfModule, ComponentRole::RfJack) => {
                        (14.0, "rf_coax_feed")
                    }
                    (ComponentRole::Crystal, ComponentRole::Mcu)
                    | (ComponentRole::Mcu, ComponentRole::Crystal) => (18.0, "crystal_to_mcu"),
                    (ComponentRole::Memory, ComponentRole::Mcu)
                    | (ComponentRole::Mcu, ComponentRole::Memory) => (12.0, "qspi_flash_to_mcu"),
                    (ComponentRole::SimCard, ComponentRole::RfModule)
                    | (ComponentRole::RfModule, ComponentRole::SimCard) => (10.0, "usim_to_rf"),
                    (ComponentRole::EdgeConnector, ComponentRole::Mcu)
                    | (ComponentRole::Mcu, ComponentRole::EdgeConnector) => (6.0, "usb_io_to_mcu"),
                    (ComponentRole::Inductor, ComponentRole::PowerIc)
                    | (ComponentRole::PowerIc, ComponentRole::Inductor) => (12.0, "buck_switching_loop"),
                    _ if is_pwr => continue,
                    _ => continue,
                };
                affinities.push(AffinityConstraint {
                    comp_a: a,
                    comp_b: b,
                    weight,
                    reason,
                });
            }
        }
    }

    // 4b. Full Multi-Hop RF Feed-Chain BFS Discovery (RfModule <-> Pi-Matching Passives/Inductors <-> RfJack <-> Antenna)
    // Ensures EVERY leg (including unnamed schematic nets like NETC37_1 / NETC37_2 / NETC38_1 / NETC38_2) and EVERY
    // matching/test component (C37/C38/L3..L8/JP1/E1) gets supreme placement & routing priority to minimize RF length!
    let mut rf_chain_nets: HashSet<NetId> = HashSet::new();
    let mut rf_chain_comps: HashSet<ComponentId> = HashSet::new();
    {
        let mut queue: std::collections::VecDeque<ComponentId> = std::collections::VecDeque::new();
        for &cid in &ordered_ids {
            if matches!(
                components[&cid].role,
                ComponentRole::Antenna | ComponentRole::RfJack
            ) {
                rf_chain_comps.insert(cid);
                queue.push_back(cid);
            }
        }
        // Also seed from any net explicitly named RF_* or ANT*
        for (&nid, cids) in &net_comps {
            if global_gnd_nets.contains(&nid) || power_nets.contains(&nid) {
                continue;
            }
            let u = board.net_name(Some(nid)).to_ascii_uppercase();
            if u.contains("RF_") || u.contains("ANT") {
                rf_chain_nets.insert(nid);
                for &c in cids {
                    if rf_chain_comps.insert(c) {
                        queue.push_back(c);
                    }
                }
            }
        }
        while let Some(cid) = queue.pop_front() {
            let role = components[&cid].role;
            // Stop expanding past active RfModule / Mcu / GeneralIc (they are chain endpoints)
            if matches!(
                role,
                ComponentRole::RfModule | ComponentRole::Mcu | ComponentRole::GeneralIc
            ) {
                continue;
            }
            let Some(ns) = comp_nets.get(&cid) else {
                continue;
            };
            for &nid in ns {
                if global_gnd_nets.contains(&nid) || power_nets.contains(&nid) {
                    continue;
                }
                let Some(peers) = net_comps.get(&nid) else {
                    continue;
                };
                if peers.len() > 8 {
                    continue;
                }
                rf_chain_nets.insert(nid);
                for &p in peers {
                    if p == cid {
                        continue;
                    }
                    let pr = components[&p].role;
                    let is_rf_node = matches!(
                        pr,
                        ComponentRole::RfModule
                            | ComponentRole::Antenna
                            | ComponentRole::RfJack
                            | ComponentRole::Inductor
                    ) || (matches!(pr, ComponentRole::Passive | ComponentRole::DecouplingCap)
                        && components[&p].pin_count <= 2);
                    if is_rf_node && rf_chain_comps.insert(p) {
                        queue.push_back(p);
                    }
                }
            }
        }
        // Also collect any 2-pin shunt passives/inductors hanging off an already-discovered RF net (e.g. L8, L4, L6, L7, L3, L5)
        let snapshot_nets: Vec<NetId> = rf_chain_nets.iter().copied().collect();
        for nid in snapshot_nets {
            if let Some(peers) = net_comps.get(&nid) {
                if peers.len() <= 8 {
                    for &p in peers {
                        let pr = components[&p].role;
                        if matches!(
                            pr,
                            ComponentRole::Inductor
                                | ComponentRole::Passive
                                | ComponentRole::DecouplingCap
                                | ComponentRole::RfJack
                                | ComponentRole::Antenna
                                | ComponentRole::RfModule
                        ) {
                            rf_chain_comps.insert(p);
                        }
                    }
                }
            }
        }
    }

    let rf_modules: Vec<ComponentId> = ordered_ids
        .iter()
        .copied()
        .filter(|id| components[id].role == ComponentRole::RfModule)
        .collect();
    let rf_antennas: Vec<ComponentId> = ordered_ids
        .iter()
        .copied()
        .filter(|id| components[id].role == ComponentRole::Antenna)
        .collect();

    // Supreme placement attraction weights for the ENTIRE RF chain!
    for &rf in &rf_modules {
        for &ant in &rf_antennas {
            affinities.push(AffinityConstraint {
                comp_a: rf,
                comp_b: ant,
                weight: 75.0,
                reason: "rf_full_chain_module_to_antenna",
            });
        }
    }
    for &nid in &rf_chain_nets {
        if let Some(peers) = net_comps.get(&nid) {
            if peers.len() >= 2 && peers.len() <= 8 {
                for i in 0..peers.len() {
                    for j in (i + 1)..peers.len() {
                        affinities.push(AffinityConstraint {
                            comp_a: peers[i],
                            comp_b: peers[j],
                            weight: 55.0,
                            reason: "rf_full_chain_segment",
                        });
                    }
                }
            }
        }
    }
    // Pull every RF matching passive & RF test jack directly between RfModule and Antenna!
    let primary_rf_mod = rf_modules.first().copied();
    let primary_rf_ant = rf_antennas.first().copied();
    for &cid in &rf_chain_comps {
        let role = components[&cid].role;
        if matches!(
            role,
            ComponentRole::Passive
                | ComponentRole::DecouplingCap
                | ComponentRole::Inductor
                | ComponentRole::RfJack
        ) {
            if let Some(c_mut) = components.get_mut(&cid) {
                c_mut.domain = FunctionalDomain::RfAndCellular;
                if let Some(rf) = primary_rf_mod {
                    c_mut.parent_ic = Some(rf);
                }
            }
            if let Some(rf) = primary_rf_mod {
                affinities.push(AffinityConstraint {
                    comp_a: cid,
                    comp_b: rf,
                    weight: 45.0,
                    reason: "rf_chain_to_module",
                });
            }
            if let Some(ant) = primary_rf_ant {
                affinities.push(AffinityConstraint {
                    comp_a: cid,
                    comp_b: ant,
                    weight: 48.0,
                    reason: "rf_chain_to_antenna",
                });
            }
        }
    }

    // 4b-bis. 2-hop crystal load cap / series resistor binding
    for &cid in &ordered_ids {
        let cs = &components[&cid];
        if cs.role != ComponentRole::Passive || cs.pin_count != 2 || rf_chain_comps.contains(&cid) {
            continue;
        }
        let Some(ns) = comp_nets.get(&cid) else {
            continue;
        };
        let sig_nets: Vec<NetId> = ns
            .iter()
            .copied()
            .filter(|n| !global_gnd_nets.contains(n) && !power_nets.contains(n))
            .collect();
        if sig_nets.is_empty() {
            continue;
        }
        let mut neighbors: HashSet<ComponentId> = HashSet::new();
        for nid in &sig_nets {
            if let Some(peers) = net_comps.get(nid) {
                if peers.len() <= 6 {
                    for &p in peers {
                        if p != cid {
                            neighbors.insert(p);
                        }
                    }
                }
            }
        }
        if let Some(xtal) = neighbors
            .iter()
            .copied()
            .find(|p| components[p].role == ComponentRole::Crystal)
        {
            affinities.push(AffinityConstraint {
                comp_a: cid,
                comp_b: xtal,
                weight: 14.0,
                reason: "crystal_load_or_series",
            });
            if let Some(mcu) = neighbors
                .iter()
                .copied()
                .find(|p| components[p].role == ComponentRole::Mcu)
            {
                affinities.push(AffinityConstraint {
                    comp_a: xtal,
                    comp_b: mcu,
                    weight: 18.0,
                    reason: "crystal_2hop_to_mcu",
                });
            }
            if let Some(c_mut) = components.get_mut(&cid) {
                c_mut.parent_ic = Some(xtal);
                c_mut.domain = FunctionalDomain::McuCore;
            }
        }
    }

    // 4c. Bind parent_ic for Crystals, Memory, RfJacks, Inductors, and load-balanced DecouplingCaps!
    let primary_mcu = ordered_ids
        .iter()
        .copied()
        .find(|id| components[id].role == ComponentRole::Mcu);
    let primary_rf = ordered_ids
        .iter()
        .copied()
        .find(|id| components[id].role == ComponentRole::RfModule);

    // Direct bindings for Crystal, Memory, RfJack, Inductor
    let mut direct_bindings: Vec<(ComponentId, ComponentId, f32, &'static str)> = Vec::new();
    for &cid in &ordered_ids {
        let role = components[&cid].role;
        let find_peer = |pred: fn(ComponentRole) -> bool| -> Option<ComponentId> {
            let ns = comp_nets.get(&cid)?;
            for nid in ns {
                if global_gnd_nets.contains(nid) || power_nets.contains(nid) {
                    continue;
                }
                if let Some(peers) = net_comps.get(nid) {
                    if let Some(&p) = peers.iter().find(|&&p| p != cid && pred(components[&p].role)) {
                        return Some(p);
                    }
                }
            }
            None
        };
        match role {
            ComponentRole::Crystal => {
                if let Some(mcu) = find_peer(|r| r == ComponentRole::Mcu).or(primary_mcu) {
                    direct_bindings.push((cid, mcu, 18.0, "crystal_parent_mcu"));
                }
            }
            ComponentRole::Memory => {
                if let Some(mcu) = find_peer(|r| r == ComponentRole::Mcu).or(primary_mcu) {
                    direct_bindings.push((cid, mcu, 12.0, "memory_parent_mcu"));
                }
            }
            ComponentRole::RfJack => {
                if let Some(rf) = find_peer(|r| matches!(r, ComponentRole::Antenna | ComponentRole::RfModule))
                    .or(primary_rf)
                {
                    direct_bindings.push((cid, rf, 14.0, "rf_jack_parent"));
                }
            }
            ComponentRole::Inductor => {
                if let Some(pwr) = find_peer(|r| r == ComponentRole::PowerIc) {
                    direct_bindings.push((cid, pwr, 12.0, "inductor_parent_power"));
                }
            }
            _ => {}
        }
    }
    for (child, parent, w, reason) in direct_bindings {
        if let Some(c_mut) = components.get_mut(&child) {
            c_mut.parent_ic = Some(parent);
        }
        affinities.push(AffinityConstraint {
            comp_a: child,
            comp_b: parent,
            weight: w,
            reason,
        });
    }

    // Power-rail DecouplingCap -> IC proportional host assignment (prevents decoupling caps drifting 30mm+!)
    let mut ic_decap_load: HashMap<ComponentId, usize> = HashMap::new();
    let mut decap_bindings: Vec<(ComponentId, ComponentId)> = Vec::new();
    for &cid in &ordered_ids {
        if components[&cid].role != ComponentRole::DecouplingCap {
            continue;
        }
        let Some(ns) = comp_nets.get(&cid) else {
            continue;
        };
        // Prefer the most specific (lowest fanout) power rail connected to this cap (e.g. +1.1V over +3.3V)
        let mut pwr_rails: Vec<(usize, NetId)> = ns
            .iter()
            .copied()
            .filter(|n| power_nets.contains(n))
            .map(|n| (net_comps.get(&n).map(Vec::len).unwrap_or(999), n))
            .collect();
        pwr_rails.sort_by_key(|&(deg, _)| deg);

        let mut best_host: Option<ComponentId> = None;
        for (_, rail) in pwr_rails {
            let Some(peers) = net_comps.get(&rail) else {
                continue;
            };
            let mut host_ics: Vec<ComponentId> = peers
                .iter()
                .copied()
                .filter(|&p| {
                    p != cid
                        && matches!(
                            components[&p].role,
                            ComponentRole::Mcu
                                | ComponentRole::RfModule
                                | ComponentRole::PowerIc
                                | ComponentRole::GeneralIc
                                | ComponentRole::Memory
                        )
                })
                .collect();
            if host_ics.is_empty() {
                continue;
            }
            // Pick IC with lowest (assigned_decaps / target_quota) ratio, prioritizing MCU & RFModule!
            host_ics.sort_by(|&a, &b| {
                let quota = |id: ComponentId| -> f64 {
                    let cs = &components[&id];
                    match cs.role {
                        ComponentRole::Mcu => (cs.pin_count as f64 / 6.0).max(4.0),
                        ComponentRole::RfModule => (cs.pin_count as f64 / 7.0).max(3.0),
                        ComponentRole::PowerIc => 2.5,
                        _ => 1.0,
                    }
                };
                let ra = (*ic_decap_load.get(&a).unwrap_or(&0) as f64) / quota(a);
                let rb = (*ic_decap_load.get(&b).unwrap_or(&0) as f64) / quota(b);
                ra.total_cmp(&rb)
                    .then_with(|| components[&a].designator.cmp(&components[&b].designator))
            });
            best_host = Some(host_ics[0]);
            break;
        }
        if let Some(host) = best_host {
            *ic_decap_load.entry(host).or_insert(0) += 1;
            decap_bindings.push((cid, host));
        }
    }
    for (cap, host) in decap_bindings {
        let host_domain = components[&host].domain;
        if let Some(c_mut) = components.get_mut(&cap) {
            c_mut.parent_ic = Some(host);
            c_mut.domain = host_domain;
        }
        affinities.push(AffinityConstraint {
            comp_a: cap,
            comp_b: host,
            weight: 10.0,
            reason: "decoupling_cap_host_bound",
        });
    }

    // 4d. High-fanout parallel bus pairs (e.g., P1 <-> P2 sharing >= 4 non-GND nets!)
    let mut shared_sig_counts: HashMap<(ComponentId, ComponentId), usize> = HashMap::new();
    for (nid, cids) in &net_comps {
        if global_gnd_nets.contains(nid) || power_nets.contains(nid) || cids.len() < 2 || cids.len() > 8 {
            continue;
        }
        for i in 0..cids.len() {
            for j in (i + 1)..cids.len() {
                let (a, b) = if cids[i] < cids[j] {
                    (cids[i], cids[j])
                } else {
                    (cids[j], cids[i])
                };
                *shared_sig_counts.entry((a, b)).or_insert(0) += 1;
            }
        }
    }
    for (&(a, b), &cnt) in &shared_sig_counts {
        if cnt >= 4 {
            affinities.push(AffinityConstraint {
                comp_a: a,
                comp_b: b,
                weight: (12.0 + cnt as f32 * 1.5).min(28.0),
                reason: "parallel_bus_pair",
            });
        }
    }

    // 4d-bis. M3-T3 DC-DC Switching Loop Tight-Coupling (Hall §10.1 DM loop area minimization + AN2321):
    // Weld PowerIc <-> Power Inductor <-> SW catch diode / local bypass caps into a compact low-di/dt cluster!
    for &l_id in &ordered_ids {
        if components[&l_id].role != ComponentRole::Inductor {
            continue;
        }
        let l_comp = &board.components[l_id];
        let l_fp = l_comp.footprint_name.to_ascii_uppercase();
        let l_val = l_comp.value.to_ascii_uppercase();
        // Exclude tiny 0201/0402 RF matching inductors (nH range) — only tighten true power inductors!
        if l_fp.contains("0402") || l_fp.contains("0201") || l_val.contains("NH") {
            continue;
        }
        let Some(l_nets) = comp_nets.get(&l_id) else {
            continue;
        };
        let mut loop_peers: Vec<ComponentId> = Vec::new();
        for &nid in l_nets {
            if global_gnd_nets.contains(&nid) {
                continue;
            }
            if let Some(cids) = net_comps.get(&nid) {
                if cids.len() > 6 {
                    continue;
                }
                for &peer in cids {
                    if peer == l_id || loop_peers.contains(&peer) {
                        continue;
                    }
                    let role = components[&peer].role;
                    let p_des = board.components[peer].designator.to_ascii_uppercase();
                    let p_fp = board.components[peer].footprint_name.to_ascii_uppercase();
                    let is_catch_diode = p_des.starts_with('D')
                        && !p_des.starts_with("DS")
                        && !p_fp.contains("LED");
                    if matches!(
                        role,
                        ComponentRole::PowerIc
                            | ComponentRole::DecouplingCap
                            | ComponentRole::BulkCap
                    ) || is_catch_diode
                    {
                        loop_peers.push(peer);
                    }
                }
            }
        }
        for &peer in &loop_peers {
            let w = if components[&peer].role == ComponentRole::PowerIc {
                14.0
            } else {
                10.0
            };
            affinities.push(AffinityConstraint {
                comp_a: l_id,
                comp_b: peer,
                weight: w,
                reason: "dcdc_switching_loop",
            });
        }
        // Close the triangle: PowerIc <-> SW catch diode / local bypass caps
        for i in 0..loop_peers.len() {
            for j in (i + 1)..loop_peers.len() {
                if components[&loop_peers[i]].role == ComponentRole::PowerIc
                    || components[&loop_peers[j]].role == ComponentRole::PowerIc
                {
                    affinities.push(AffinityConstraint {
                        comp_a: loop_peers[i],
                        comp_b: loop_peers[j],
                        weight: 8.0,
                        reason: "dcdc_switching_loop",
                    });
                }
            }
        }
    }

    // 4d-ter. M3-T3 ESD / TVS Connector-Entry Welding (Freescale AN2321: Connector -> TVS -> IC):
    // Keep genuine TVS/ESD protection arrays immediately adjacent to external I/O connector pads!
    for &cid in &ordered_ids {
        let comp = &board.components[cid];
        let des = comp.designator.to_ascii_uppercase();
        let val = comp.value.to_ascii_uppercase();
        let is_esd_diode = des.starts_with("TVS")
            || des.starts_with("ESD")
            || val.contains("TVS")
            || val.contains("ESD")
            || val.contains("PESD")
            || val.contains("USBLC")
            || val.contains("SMF")
            || val.contains("SR05")
            || val.contains("SRV05")
            || val.contains("PRTR")
            || val.contains("TPD")
            || val.contains("RCLAMP")
            || val.contains("LESD");
        if !is_esd_diode {
            continue;
        }
        let Some(d_nets) = comp_nets.get(&cid) else {
            continue;
        };
        for &nid in d_nets {
            if global_gnd_nets.contains(&nid) {
                continue;
            }
            if let Some(cids) = net_comps.get(&nid) {
                if cids.len() > 6 {
                    continue;
                }
                for &peer in cids {
                    if peer == cid {
                        continue;
                    }
                    if matches!(
                        components[&peer].role,
                        ComponentRole::EdgeConnector | ComponentRole::SimCard | ComponentRole::RfJack
                    ) {
                        affinities.push(AffinityConstraint {
                            comp_a: cid,
                            comp_b: peer,
                            weight: 14.0,
                            reason: "esd_connector_entry",
                        });
                    }
                }
            }
        }
    }

    // 4e. Schematic spatial locality affinities (from `.epro2` SCH_PAGE / `.kicad_sch` coordinates!)
    let mut sch_pts: HashMap<ComponentId, (f64, f64)> = HashMap::new();
    let mut sch_min_x = f64::MAX;
    let mut sch_max_x = f64::MIN;
    let mut sch_min_y = f64::MAX;
    let mut sch_max_y = f64::MIN;
    for &cid in &ordered_ids {
        if let Some(&[sx, sy]) = board
            .metadata
            .schematic_positions
            .get(&board.components[cid].designator)
        {
            let fx = sx as f64 / 1000.0;
            let fy = sy as f64 / 1000.0;
            sch_pts.insert(cid, (fx, fy));
            sch_min_x = sch_min_x.min(fx);
            sch_max_x = sch_max_x.max(fx);
            sch_min_y = sch_min_y.min(fy);
            sch_max_y = sch_max_y.max(fy);
        }
    }
    let sch_diag = if sch_pts.len() >= 4 {
        (sch_max_x - sch_min_x).hypot(sch_max_y - sch_min_y).max(1.0)
    } else {
        1.0
    };
    if sch_pts.len() >= 4 {
        let local_thresh = sch_diag * 0.065;
        for &a in &ordered_ids {
            let Some(&(ax, ay)) = sch_pts.get(&a) else {
                continue;
            };
            if components[&a].role == ComponentRole::MountingHole {
                continue;
            }
            // Only couple each component to its Top-3 nearest schematic neighbors (prevents dense
            // all-pairs cliques from drowning out real electrical signal nets!)
            let mut near: Vec<(f64, ComponentId)> = ordered_ids
                .iter()
                .copied()
                .filter(|&b| b != a && components[&b].role != ComponentRole::MountingHole)
                .filter_map(|b| {
                    let &(bx, by) = sch_pts.get(&b)?;
                    let d = (ax - bx).hypot(ay - by);
                    (d <= local_thresh).then_some((d, b))
                })
                .collect();
            near.sort_by(|x, y| x.0.total_cmp(&y.0));
            for (d, b) in near.into_iter().take(3) {
                if a < b {
                    let w = (3.5 * (1.0 - d / local_thresh) as f32).max(1.0);
                    affinities.push(AffinityConstraint {
                        comp_a: a,
                        comp_b: b,
                        weight: w,
                        reason: "schematic_knn_block",
                    });
                }
            }
        }
    }

    // 4f. Build Hierarchical Functional Blocks (`FunctionalBlock` Rooms) from Schematic + Netlist!
    let blocks = build_functional_blocks(
        &ordered_ids,
        &mut components,
        &affinities,
        &net_comps,
        &global_gnd_nets,
        &power_nets,
        &sch_pts,
        sch_diag,
    );

    // EMC & Thermal repulsion: separate Power/Inductor/Battery from Antenna/Crystal
    let noisy_or_hot: Vec<ComponentId> = ordered_ids
        .iter()
        .copied()
        .filter(|id| {
            matches!(
                components[id].role,
                ComponentRole::PowerIc | ComponentRole::Inductor | ComponentRole::BatteryHolder
            )
        })
        .collect();
    let sensitive: Vec<ComponentId> = ordered_ids
        .iter()
        .copied()
        .filter(|id| matches!(components[id].role, ComponentRole::Antenna | ComponentRole::Crystal))
        .collect();
    for &n_id in &noisy_or_hot {
        for &s_id in &sensitive {
            if n_id != s_id {
                repulsions.push(RepulsionConstraint {
                    comp_a: n_id,
                    comp_b: s_id,
                    min_dist_mm: 10.0,
                    weight: 4.0,
                });
            }
        }
    }

    // 5. Identify the central Hub IC (highest unique non-GND signal net degree among active ICs, prioritizing MCU)
    let hub_component = ordered_ids
        .iter()
        .copied()
        .filter(|id| {
            matches!(
                components[id].role,
                ComponentRole::Mcu | ComponentRole::RfModule | ComponentRole::GeneralIc
            )
        })
        .max_by_key(|id| {
            let sig_deg = comp_nets
                .get(id)
                .map(|ns| {
                    ns.iter()
                        .filter(|n| !global_gnd_nets.contains(n) && !power_nets.contains(n))
                        .count()
                })
                .unwrap_or(0);
            let mcu_bonus = usize::from(components[id].role == ComponentRole::Mcu) * 1000;
            mcu_bonus + sig_deg
        });

    // 6. Derive physics-driven per-net PriorityTier & multi-width routing rules (P0..P3)
    let mut net_rules = classify_net_rules(
        board,
        &components,
        &net_comps,
        &global_gnd_nets,
        &power_nets,
        &rf_chain_nets,
    );

    // 7. Compile M3-T1 Pre-Layout Analytical Physics Constraint Pack (Hall Ch. 9 + Johnson Ch. 3/5/6/12)
    let physics = compile_board_physics(
        board,
        &components,
        &net_comps,
        &mut net_rules,
        &global_gnd_nets,
        &power_nets,
    );

    let board_area_mm2 = board
        .board_bbox()
        .map(|b| b.width().to_mm_f64() * b.height().to_mm_f64())
        .unwrap_or(4500.0)
        .max(100.0);
    let single_side_utilization = total_comp_area / board_area_mm2;
    let recommend_dual_side = single_side_utilization > 0.55;

    SemanticAnalysis {
        components,
        ordered_ids,
        hub_component,
        blocks,
        net_rules,
        physics,
        affinities,
        repulsions,
        global_gnd_nets,
        power_nets,
        board_area_mm2,
        total_component_area_mm2: total_comp_area,
        single_side_utilization,
        recommend_dual_side,
    }
}

fn classify_net_rules(
    board: &CanonicalBoard,
    components: &HashMap<ComponentId, ComponentSemantics>,
    net_comps: &HashMap<NetId, Vec<ComponentId>>,
    global_gnd_nets: &HashSet<NetId>,
    power_nets: &HashSet<NetId>,
    rf_chain_nets: &HashSet<NetId>,
) -> HashMap<NetId, NetClassRule> {
    let mut diff_names: HashSet<String> = HashSet::new();
    for dp in &board.intent.diff_pairs {
        diff_names.insert(dp.pos_net.to_ascii_uppercase());
        diff_names.insert(dp.neg_net.to_ascii_uppercase());
    }

    let mut rules = HashMap::new();
    for (&nid, cids) in net_comps {
        if global_gnd_nets.contains(&nid) {
            continue;
        }
        let u = board.net_name(Some(nid)).to_ascii_uppercase();
        let touches_role = |r: ComponentRole| cids.iter().any(|c| components[c].role == r);

        let is_pwr_net = power_nets.contains(&nid);
        let is_rf = !is_pwr_net
            && (rf_chain_nets.contains(&nid)
                || touches_role(ComponentRole::Antenna)
                || touches_role(ComponentRole::RfJack)
                || u.contains("RF_")
                || u.contains("ANT"));
        let is_diff = !is_pwr_net
            && (diff_names.contains(&u)
                || u == "USB_P"
                || u == "USB_N"
                || u == "USB-P"
                || u == "USB-N"
                || u.contains("CAN_H")
                || u.contains("CAN_L"));
        let is_crystal = !is_pwr_net
            && (touches_role(ComponentRole::Crystal) || u.contains("XIN") || u.contains("XOUT"));
        let is_qspi = !is_pwr_net
            && (touches_role(ComponentRole::Memory) || u.starts_with("QSPI") || u.contains("SCLK"));
        let is_buck_sw = touches_role(ComponentRole::PowerIc) && touches_role(ComponentRole::Inductor);
        let is_high_current_pwr = u.contains("VBUS")
            || u.contains("VBAT")
            || u.contains("VLIBAT")
            || u.contains("CRBAT")
            || u.contains("VSYS")
            || u.contains("VIN")
            || u.contains("+5V")
            || u == "5V"
            || u.contains("12V")
            || u.contains("24V");
        let is_bus = !is_pwr_net
            && (u.starts_with("USIM")
                || u.starts_with("GPIO")
                || u.contains("SCL")
                || u.contains("SDA")
                || u.contains("TXD")
                || u.contains("RXD")
                || u.contains("SWD")
                || u.contains("SWCLK")
                || u.contains("SPI"));

        let rule = if is_rf {
            NetClassRule {
                tier: PriorityTier::P0CriticalSiRf,
                width_um: 500,
                top_only_preferred: true,
                si_weight: 16.0,
            }
        } else if is_diff {
            NetClassRule {
                tier: PriorityTier::P0CriticalSiRf,
                width_um: 250,
                top_only_preferred: false,
                si_weight: 4.5,
            }
        } else if is_crystal {
            NetClassRule {
                tier: PriorityTier::P0CriticalSiRf,
                width_um: 200,
                top_only_preferred: true,
                si_weight: 4.5,
            }
        } else if is_qspi {
            NetClassRule {
                tier: PriorityTier::P0CriticalSiRf,
                width_um: 200,
                top_only_preferred: false,
                si_weight: 4.0,
            }
        } else if is_buck_sw || is_high_current_pwr {
            NetClassRule {
                tier: PriorityTier::P1PowerTrunk,
                width_um: 500,
                top_only_preferred: false,
                si_weight: 3.5,
            }
        } else if is_pwr_net {
            NetClassRule {
                tier: PriorityTier::P1PowerTrunk,
                width_um: 350,
                top_only_preferred: false,
                si_weight: 2.8,
            }
        } else if is_bus {
            NetClassRule {
                tier: PriorityTier::P2BusInterface,
                width_um: 200,
                top_only_preferred: false,
                si_weight: 2.0,
            }
        } else {
            NetClassRule {
                tier: PriorityTier::P3Standard,
                width_um: 150,
                top_only_preferred: false,
                si_weight: 1.0,
            }
        };
        rules.insert(nid, rule);
    }
    rules
}

#[allow(clippy::too_many_arguments)]
fn build_functional_blocks(
    ordered_ids: &[ComponentId],
    components: &mut HashMap<ComponentId, ComponentSemantics>,
    affinities: &[AffinityConstraint],
    net_comps: &HashMap<NetId, Vec<ComponentId>>,
    global_gnd_nets: &HashSet<NetId>,
    power_nets: &HashSet<NetId>,
    sch_pts: &HashMap<ComponentId, (f64, f64)>,
    sch_diag: f64,
) -> Vec<FunctionalBlock> {
    // 1. Build symmetric pairwise cohesion map (Netlist + Semantic Affinity + Schematic Proximity)
    let mut pair_w: HashMap<(ComponentId, ComponentId), f32> = HashMap::new();
    let mut add_w = |a: ComponentId, b: ComponentId, w: f32| {
        if a == b {
            return;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        *pair_w.entry(key).or_insert(0.0) += w;
    };

    for (nid, cids) in net_comps {
        if global_gnd_nets.contains(nid) || cids.len() < 2 || cids.len() > 10 {
            continue;
        }
        let base = if power_nets.contains(nid) { 2.0f32 } else { 10.0f32 };
        let w = base / (cids.len() as f32 - 1.0);
        for i in 0..cids.len() {
            for j in (i + 1)..cids.len() {
                add_w(cids[i], cids[j], w);
            }
        }
    }
    for aff in affinities {
        add_w(aff.comp_a, aff.comp_b, aff.weight);
    }

    // 2. Select active block anchors (top-side SMD active ICs, transistors, MCUs, RF modules, power ICs, edge connectors)
    let is_standalone = |cs: &ComponentSemantics| -> bool {
        matches!(
            cs.role,
            ComponentRole::MountingHole | ComponentRole::Antenna | ComponentRole::BatteryHolder
        ) || cs.prefer_bottom_mech
    };
    let is_anchor_role = |cs: &ComponentSemantics| -> bool {
        !is_standalone(cs)
            && matches!(
                cs.role,
                ComponentRole::Mcu
                    | ComponentRole::RfModule
                    | ComponentRole::PowerIc
                    | ComponentRole::GeneralIc
                    | ComponentRole::EdgeConnector
                    | ComponentRole::SimCard
                    | ComponentRole::SensorOrSwitch
            )
    };

    let mut anchors: Vec<ComponentId> = ordered_ids
        .iter()
        .copied()
        .filter(|id| is_anchor_role(&components[id]))
        .collect();
    // Sort anchors by priority (MCU/RF/Power first, then descending area)
    anchors.sort_by(|&a, &b| {
        let prio = |r: ComponentRole| -> u8 {
            match r {
                ComponentRole::Mcu => 0,
                ComponentRole::RfModule => 1,
                ComponentRole::PowerIc => 2,
                ComponentRole::EdgeConnector | ComponentRole::SimCard => 3,
                ComponentRole::GeneralIc => 4,
                _ => 5,
            }
        };
        prio(components[&a].role)
            .cmp(&prio(components[&b].role))
            .then_with(|| components[&b].area_mm2.total_cmp(&components[&a].area_mm2))
    });

    // Merge tiny/strongly-coupled secondary anchors (e.g., LED1+Q2, or internal header P2 into edge-flush P1)
    // into their strongest neighbor anchor — NEVER merge a board-edge connector (`P1`, `USB1`, `CARD1`) into an internal IC!
    let mut anchor_merged_into: HashMap<ComponentId, ComponentId> = HashMap::new();
    let mut kept_anchors: Vec<ComponentId> = Vec::new();
    for &cand in &anchors {
        let cs = &components[&cand];
        let is_edge_anchor = matches!(cs.role, ComponentRole::SimCard)
            || (cs.role == ComponentRole::EdgeConnector && cs.has_both_copper_sides)
            || cs.designator.to_ascii_uppercase().starts_with("USB")
            || cs.designator.to_ascii_uppercase().starts_with("CN");
        let mergeable = !is_edge_anchor
            && matches!(
                cs.role,
                ComponentRole::SensorOrSwitch | ComponentRole::GeneralIc | ComponentRole::EdgeConnector
            )
            && cs.area_mm2 < 50.0;
        let mut merged_target: Option<ComponentId> = None;
        if mergeable {
            let mut best_w = 14.0f32;
            for &existing in &kept_anchors {
                if components[&existing].domain != cs.domain
                    && !matches!(cs.role, ComponentRole::EdgeConnector)
                {
                    continue;
                }
                let key = if cand < existing { (cand, existing) } else { (existing, cand) };
                let mut w = *pair_w.get(&key).unwrap_or(&0.0);
                // Prefer welding an internal bus header (`P2`) to its companion edge connector (`P1`) over MCU!
                if cs.role == ComponentRole::EdgeConnector
                    && components[&existing].role == ComponentRole::EdgeConnector
                {
                    w *= 2.0;
                }
                if w > best_w {
                    best_w = w;
                    merged_target = Some(existing);
                }
            }
        }
        if let Some(target) = merged_target {
            anchor_merged_into.insert(cand, target);
        } else {
            kept_anchors.push(cand);
        }
    }

    let mut block_members: HashMap<ComponentId, Vec<ComponentId>> = kept_anchors
        .iter()
        .map(|&a| (a, vec![a]))
        .collect();
    for (&child, &target) in &anchor_merged_into {
        if let Some(m) = block_members.get_mut(&target) {
            m.push(child);
        }
    }

    // 3. Assign every remaining non-standalone component (Passives, Decaps, Crystals, Memory, Inductors, RfJacks)
    //    to the anchor block with highest combined cohesion (parent_ic + signal nets + schematic proximity)!
    let assigned_set: HashSet<ComponentId> = block_members
        .values()
        .flat_map(|v| v.iter().copied())
        .collect();

    for &cid in ordered_ids {
        if assigned_set.contains(&cid) || is_standalone(&components[&cid]) {
            continue;
        }
        // Direct parent_ic takes top priority if its block exists
        if let Some(pid) = components[&cid].parent_ic {
            let root = *anchor_merged_into.get(&pid).unwrap_or(&pid);
            if let Some(m) = block_members.get_mut(&root) {
                if m.len() < 22 {
                    m.push(cid);
                    continue;
                }
            }
        }
        let mut best_anchor: Option<(f32, ComponentId)> = None;
        for &anc in &kept_anchors {
            let cur_len = block_members[&anc].len();
            if cur_len >= 20 {
                continue;
            }
            // Sum cohesion to anchor + any already-merged sub-anchors of this block
            let mut score = 0.0f32;
            for &member in &block_members[&anc] {
                let key = if cid < member { (cid, member) } else { (member, cid) };
                score += *pair_w.get(&key).unwrap_or(&0.0);
            }
            // Bonus from schematic proximity to anchor
            if let (Some(&(cx, cy)), Some(&(ax, ay))) = (sch_pts.get(&cid), sch_pts.get(&anc)) {
                let d_norm = (cx - ax).hypot(cy - ay) / sch_diag;
                if d_norm < 0.12 {
                    score += (10.0 * (1.0 - d_norm / 0.12)) as f32;
                }
            }
            // Slight load-balancing damping so one block doesn't swallow the whole board
            score /= 1.0 + 0.06 * cur_len as f32;
            if score > 0.5 && best_anchor.map(|b| score > b.0).unwrap_or(true) {
                best_anchor = Some((score, anc));
            }
        }
        if let Some((_, anc)) = best_anchor {
            block_members.get_mut(&anc).unwrap().push(cid);
        }
    }

    // 4. Finalize FunctionalBlock structs (only keep blocks with >= 2 components as packed rooms)
    let mut blocks = Vec::new();
    for anc in kept_anchors {
        let members = block_members.remove(&anc).unwrap_or_default();
        if members.len() < 2 {
            continue;
        }
        let bid = blocks.len();
        let total_area_mm2: f64 = members.iter().map(|id| components[id].area_mm2).sum();
        let member_designators: Vec<String> = members
            .iter()
            .map(|id| components[id].designator.clone())
            .collect();
        let domain = components[&anc].domain;
        let priority_tier = match components[&anc].role {
            ComponentRole::Mcu | ComponentRole::RfModule => PriorityTier::P0CriticalSiRf,
            ComponentRole::PowerIc => PriorityTier::P1PowerTrunk,
            ComponentRole::EdgeConnector | ComponentRole::SimCard => PriorityTier::P2BusInterface,
            _ => PriorityTier::P3Standard,
        };
        let name = format!("BLK_{}", components[&anc].designator);
        for &m in &members {
            if let Some(c_mut) = components.get_mut(&m) {
                c_mut.block_id = Some(bid);
            }
        }
        blocks.push(FunctionalBlock {
            id: bid,
            name,
            domain,
            priority_tier,
            anchor: anc,
            members,
            member_designators,
            total_area_mm2,
        });
    }
    blocks
}

fn classify_role(
    comp: &Component,
    board: &CanonicalBoard,
    nets: Option<&HashSet<NetId>>,
    gnd_nets: &HashSet<NetId>,
    pwr_nets: &HashSet<NetId>,
    area_mm2: f64,
) -> ComponentRole {
    let des = comp.designator.to_ascii_uppercase();
    let val = comp.value.to_ascii_uppercase();
    let fp = comp.footprint_name.to_ascii_uppercase();
    let combined = format!("{des} {val} {fp}");

    // Distinguish Buzzer (LS1/BUZ/BELL) from Mounting Holes (LS2..LS5 / MH* / LuoSiKong)
    if val.contains("BELL") || val.contains("BUZZ") || fp.contains("BUZ-") || fp.contains("SPEAKER") {
        return ComponentRole::SensorOrSwitch;
    }
    if des.starts_with("MH")
        || fp.contains("LUOSIKONG")
        || fp.contains("MOUNTING")
        || val.contains("LUOSIKONG")
        || (des.starts_with("LS") && comp.pads.len() <= 1)
    {
        return ComponentRole::MountingHole;
    }
    if des.starts_with("BT") || fp.contains("BAT-") || val.contains("CR24") || val.contains("CR20") {
        return ComponentRole::BatteryHolder;
    }
    if val.contains("ANTENNA") || des.starts_with("ANT") || (des.starts_with('E') && fp.contains("BW3G")) {
        return ComponentRole::Antenna;
    }
    if fp.contains("RF-SMD") || fp.contains("IPEX") || fp.contains("U.FL") || fp.contains("SMA") {
        return ComponentRole::RfJack;
    }
    if des.starts_with("CARD") || fp.contains("SIM-") || val.contains("SIM") {
        return ComponentRole::SimCard;
    }
    if fp.contains("MODULE") || val.contains("MODULE") || val.contains("ESP32") || val.contains("MC907") || val.contains("NB") || val.contains("LORA") {
        return ComponentRole::RfModule;
    }
    // 0402/0603 solder-bridge jumpers (e.g. J2 = 0603_Switch) are passives, not board-edge connectors
    if (fp.contains("0402") || fp.contains("0603")) && comp.pads.len() <= 2 && des.starts_with('J') {
        return ComponentRole::Passive;
    }
    if des.starts_with("USB")
        || fp.contains("USB")
        || fp.contains("TYPE-C")
        || des.starts_with("CN")
        || des.starts_with('J')
        || des.starts_with('P') && !des.starts_with("PD")
    {
        return ComponentRole::EdgeConnector;
    }
    if des.starts_with('Y') || val.contains("MHZ") || val.contains("KHZ") || fp.contains("3225") {
        return ComponentRole::Crystal;
    }
    if val.contains("RP2040") || val.contains("STM32") || val.contains("GD32") || val.contains("NRF52") || (des.starts_with('U') && comp.pads.len() >= 32) {
        return ComponentRole::Mcu;
    }
    if val.contains("W25Q") || val.contains("AT24") || val.contains("FLASH") || val.contains("EEPROM") {
        return ComponentRole::Memory;
    }
    if des.starts_with('L') && !des.starts_with("LED") && !des.starts_with("LS") {
        return ComponentRole::Inductor;
    }
    if des.starts_with("SW") || des.starts_with('S') || des.starts_with("LED") || fp.contains("SENSOR") || val.contains("IRM-") {
        return ComponentRole::SensorOrSwitch;
    }
    if des.starts_with('C') && !des.starts_with("CN") && !des.starts_with("CARD") {
        if area_mm2 >= 20.0 || val.contains("POL") || fp.contains("BD6.3") {
            return ComponentRole::BulkCap;
        }
        // 2-pin cap bridging GND and a power rail => DecouplingCap
        if let Some(ns) = nets {
            let has_gnd = ns.iter().any(|n| gnd_nets.contains(n));
            let has_pwr = ns.iter().any(|n| pwr_nets.contains(n));
            if has_gnd && has_pwr {
                return ComponentRole::DecouplingCap;
            }
        }
        return ComponentRole::Passive;
    }
    // Active discrete transistors (Q* / SOT-23) serve as functional sub-circuit anchors (e.g., LED/buzzer drivers)
    if (des.starts_with('Q') || fp.contains("SOT-23")) && comp.pads.len() >= 3 {
        return ComponentRole::GeneralIc;
    }
    if des.starts_with('U') {
        if combined.contains("TPS") || combined.contains("LDO") || combined.contains("MP") || combined.contains("AMS1117") || combined.contains("BUCK") || combined.contains("REG") {
            return ComponentRole::PowerIc;
        }
        // Check if most non-GND nets are power nets
        if let Some(ns) = nets {
            let pwr_cnt = ns.iter().filter(|n| pwr_nets.contains(n)).count();
            if pwr_cnt >= 2 && comp.pads.len() <= 10 {
                return ComponentRole::PowerIc;
            }
        }
        let _ = board;
        return ComponentRole::GeneralIc;
    }
    ComponentRole::Passive
}

fn classify_domain(
    role: ComponentRole,
    comp: &Component,
    board: &CanonicalBoard,
    nets: Option<&HashSet<NetId>>,
) -> FunctionalDomain {
    match role {
        ComponentRole::MountingHole => FunctionalDomain::Mechanical,
        ComponentRole::RfModule
        | ComponentRole::Antenna
        | ComponentRole::RfJack
        | ComponentRole::SimCard => FunctionalDomain::RfAndCellular,
        ComponentRole::Mcu | ComponentRole::Crystal | ComponentRole::Memory => {
            FunctionalDomain::McuCore
        }
        ComponentRole::BatteryHolder | ComponentRole::PowerIc | ComponentRole::Inductor | ComponentRole::BulkCap => {
            FunctionalDomain::PowerAndBattery
        }
        ComponentRole::EdgeConnector => FunctionalDomain::UsbAndInterface,
        ComponentRole::SensorOrSwitch => FunctionalDomain::SensorsAndUi,
        _ => {
            // Infer domain from connected net names for passives & general ICs
            if let Some(ns) = nets {
                for &nid in ns {
                    let name = board.net_name(Some(nid)).to_ascii_uppercase();
                    if name.contains("USIM") || name.contains("NB") || name.contains("RF") || name.contains("ANT") {
                        return FunctionalDomain::RfAndCellular;
                    }
                    if name.contains("USB") || name.contains("VBUS") {
                        return FunctionalDomain::UsbAndInterface;
                    }
                    if name.contains("IMU") || name.contains("MAG") || name.contains("IR") || name.contains("REED") || name.contains("TAMPER") || name.contains("BELL") || name.contains("LED") {
                        return FunctionalDomain::SensorsAndUi;
                    }
                }
            }
            let _ = comp;
            FunctionalDomain::McuCore
        }
    }
}
