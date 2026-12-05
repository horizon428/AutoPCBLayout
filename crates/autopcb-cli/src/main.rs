mod mcp;
mod review_html;

use autopcb_backend_cpu::CpuSimdBackend;
use autopcb_backend_cuda::CudaTurboBackend;
use autopcb_backend_wgpu::WgpuBackend;
use autopcb_compute::{BackendKind, ComputeBackend, ComputeRouter, RoutingPolicy};
use autopcb_io::{import_auto, BoardExporter, EproAdapter, FabBundle, KiCadAdapter};
use autopcb_ir::{CanonicalBoard, CircuitIntentIR, FabProfile, ReviewReport};
use autopcb_place::{auto_place_board, auto_place_two_level_block_aggregate, PlaceConfig};
use autopcb_route::{
    co_optimize_board, co_optimize_from_pareto_seeds, route_board, CoOptConfig, RouteConfig,
};
use autopcb_semantic::analyze_board;
use autopcb_verify::{verify_board, VerifyOptions};
use clap::{Parser, Subcommand, ValueEnum};
use review_html::render_review_studio_html;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "autopcb",
    version,
    about = "AI-native, Rust + GPU physical PCB compiler & verifier (M0+M1)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum BackendArg {
    Auto,
    Wgpu,
    Cpu,
    Verify,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Inspect a KiCad 8/9 (.kicad_pcb) or EasyEDA Pro (.epro/.epro2) board and print JSON summary.
    Inspect {
        /// Path to `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
    },
    /// Run M1 circuit semantic recognition & functional clustering analysis.
    Analyze {
        /// Path to `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
    },
    /// Run M1 GPU 64-population physics-aware automatic placement + Lightweight Review Studio HTML.
    Place {
        /// Path to `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
        /// Output directory for `placed.kicad_pcb`, `placement_report.json`, and `review_studio.html`.
        #[arg(long, default_value = "out/placed")]
        out_dir: PathBuf,
        /// Force single-side (Top-only) placement.
        #[arg(long, conflicts_with = "dual_side")]
        single_side: bool,
        /// Force dual-side (Top+Bottom) placement even when single-side utilization <= 55%.
        #[arg(long, conflicts_with = "single_side")]
        dual_side: bool,
        /// Parallel GPU evolution population count.
        #[arg(long, default_value_t = 96)]
        pop: u32,
        /// Annealed physics evolution iterations.
        #[arg(long, default_value_t = 26_000)]
        iters: u32,
        /// Force CPU Rayon fallback instead of wgpu GPU evolution.
        #[arg(long)]
        cpu_only: bool,
        /// Run M0 physical verification (DRC + 2.5D Thermal/IR + SI) on the placed board.
        #[arg(long)]
        verify: bool,
        /// Manufacturing profile used when `--verify` is set (`jlcpcb_2l`, `jlcpcb_4l`, `huaqiu_2l`).
        #[arg(long, default_value = "jlcpcb_2l")]
        profile: String,
        /// Stop immediately after `02_place_legacy_gpu` + Two-Level Core Recognition + Pin-Direction Intra-Block Push-and-Shove Aggregation (skip ePlace/routing).
        #[arg(long)]
        stop_at_block_agg: bool,
    },
    /// Run M2 PathFinder 45° auto-routing (+ optional Place/Route Co-Optimization & GND Pour/Stitching).
    Route {
        /// Path to already-placed `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
        /// Output directory for `routed.kicad_pcb`, `route_report.json`, and `review_studio.html`.
        #[arg(long, default_value = "out/routed")]
        out_dir: PathBuf,
        /// Enable closed-loop Route-Driven Placement Co-Optimization (spins + local micro-shoves).
        #[arg(long, default_value_t = true)]
        co_opt: bool,
        /// Run M0 physical verification on the routed board.
        #[arg(long)]
        verify: bool,
        /// Export one-click manufacturing ZIP bundle (`fab_bundle.zip`).
        #[arg(long)]
        export_fab: bool,
        /// Manufacturing profile used when `--verify` is set (`jlcpcb_2l`, `jlcpcb_4l`, `huaqiu_2l`).
        #[arg(long, default_value = "jlcpcb_2l")]
        profile: String,
    },
    /// End-to-end unattended PCB compilation: M1.8 Hierarchical Block Placement -> M2 Co-Opt Auto-Routing -> M0 Physical Verification -> Review Studio + Fab ZIP.
    Compile {
        /// Path to `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
        /// Output directory for `compiled.kicad_pcb`, reports, `review_studio.html`, and optional `fab_bundle.zip`.
        #[arg(long, default_value = "out/compiled")]
        out_dir: PathBuf,
        /// Manufacturing profile (`jlcpcb_2l`, `jlcpcb_4l`, `huaqiu_2l`).
        #[arg(long, default_value = "jlcpcb_2l")]
        profile: String,
        /// Also export one-click manufacturing ZIP bundle (`fab_bundle.zip`).
        #[arg(long)]
        export_fab: bool,
        /// Parallel GPU placement population count.
        #[arg(long, default_value_t = 96)]
        place_pop: u32,
        /// GPU annealed physics placement iterations.
        #[arg(long, default_value_t = 26_000)]
        place_iters: u32,
        /// Maximum closed-loop bidirectional SI co-optimization rounds.
        #[arg(long, default_value_t = 1000)]
        co_opt_rounds: u32,
        /// Consecutive non-improving rounds before co-opt early stopping.
        #[arg(long, default_value_t = 36)]
        co_opt_patience: u32,
        /// Dump ordered intermediate CanonicalBoard JSON snapshots (`out_dir/stages/01..10.json`) for visual before/after inspection.
        #[arg(long)]
        dump_stages: bool,
    },
    /// Run full M0 verification (GPU/CPU DRC, 2.5D thermal/IR-drop, SI/RF CPWG & split-plane).
    Verify {
        /// Path to `.kicad_pcb`, `.epro`, or `.epro2` file.
        input: PathBuf,
        /// Optional path to `intent.json` (`CircuitIntentIR`).
        #[arg(long)]
        intent: Option<PathBuf>,
        /// Manufacturing profile: `jlcpcb_2l`, `jlcpcb_4l`, `huaqiu_2l`.
        #[arg(long, default_value = "jlcpcb_2l")]
        profile: String,
        /// Compute backend policy.
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        /// 2.5D thermal/IR-drop grid spacing in millimeters.
        #[arg(long, default_value_t = 0.5)]
        grid_step_mm: f64,
        /// Output directory for `review_report.json`, `review_studio.html`, and binary heatmap overlays.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Convert losslessly between KiCad 8/9 (`.kicad_pcb`) and EasyEDA Pro (`.epro`/`.epro2`).
    Convert {
        input: PathBuf,
        #[arg(long)]
        to: PathBuf,
    },
    /// Export one-click manufacturing ZIP bundle (Gerber X2 + Excellon + JLCPCB BOM/CPL).
    ExportFab {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Emit machine-readable JSON Schema for `ReviewReport`.
    Schema {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Start standard stdio JSON-RPC 2.0 MCP Server for AI Agents.
    McpServe,
}

pub fn parse_profile(name: &str) -> Result<FabProfile, String> {
    match name.to_ascii_lowercase().as_str() {
        "jlcpcb_2l" | "jlcpcb_2l_standard" => Ok(FabProfile::jlcpcb_2l_standard()),
        "jlcpcb_4l" | "jlcpcb_4l_standard" => Ok(FabProfile::jlcpcb_4l_standard()),
        "huaqiu_2l" | "huaqiu_2l_standard" => Ok(FabProfile::huaqiu_2l_standard()),
        other => Err(format!(
            "unknown fab profile '{other}'; expected one of: jlcpcb_2l, jlcpcb_4l, huaqiu_2l"
        )),
    }
}

pub fn build_router(arg: BackendArg) -> ComputeRouter {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuSimdBackend::new());
    let wgpu: Option<Arc<dyn ComputeBackend>> = match arg {
        BackendArg::Cpu => None,
        _ => WgpuBackend::new_blocking()
            .ok()
            .map(|b| Arc::new(b) as Arc<dyn ComputeBackend>),
    };
    let cuda: Option<Arc<dyn ComputeBackend>> = CudaTurboBackend::try_new()
        .ok()
        .map(|b| Arc::new(b) as Arc<dyn ComputeBackend>);

    let policy = match arg {
        BackendArg::Auto => RoutingPolicy::Auto,
        BackendArg::Wgpu => RoutingPolicy::Force(BackendKind::Wgpu),
        BackendArg::Cpu => RoutingPolicy::Force(BackendKind::CpuSimd),
        BackendArg::Verify => RoutingPolicy::VerifyAgainstCpu {
            max_relative_err: 1e-3,
        },
    };
    ComputeRouter::new(cpu, wgpu, cuda, policy)
}

pub fn inspect_board_json(board: &CanonicalBoard) -> Value {
    let bbox = board.board_bbox();
    let (w_mm, h_mm) = bbox
        .map(|b| (b.width().to_mm_f64(), b.height().to_mm_f64()))
        .unwrap_or((0.0, 0.0));
    let mut lcsc_parts: Vec<Value> = board
        .components
        .values()
        .filter_map(|c| {
            c.lcsc_part.as_ref().map(|p| {
                json!({
                    "designator": c.designator,
                    "value": c.value,
                    "footprint": c.footprint_name,
                    "lcsc_part": p
                })
            })
        })
        .collect();
    lcsc_parts.sort_by(|a, b| a["designator"].as_str().cmp(&b["designator"].as_str()));

    json!({
        "title": board.metadata.title,
        "source_format": board.metadata.source_format,
        "fingerprint": board.compute_fingerprint(),
        "stackup": board.stackup.name,
        "copper_layers": board.stackup.copper_layer_count(),
        "size_mm": [w_mm, h_mm],
        "counts": {
            "nets": board.nets.len(),
            "components": board.components.len(),
            "pads": board.pads.len(),
            "tracks": board.tracks.len(),
            "vias": board.vias.len(),
            "zones": board.zones.len(),
            "keepouts": board.keepouts.len()
        },
        "lcsc_parts": lcsc_parts
    })
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Inspect { input } => {
            let board = import_auto(&input)?;
            println!("{}", serde_json::to_string_pretty(&inspect_board_json(&board))?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Analyze { input } => {
            let board = import_auto(&input)?;
            let sem = analyze_board(&board);
            let comps: Vec<Value> = sem
                .ordered_ids
                .iter()
                .map(|id| serde_json::to_value(&sem.components[id]).unwrap_or(Value::Null))
                .collect();
            let out = json!({
                "title": board.metadata.title,
                "board_area_mm2": sem.board_area_mm2,
                "total_component_area_mm2": sem.total_component_area_mm2,
                "single_side_utilization_pct": sem.single_side_utilization * 100.0,
                "recommend_dual_side": sem.recommend_dual_side,
                "affinity_count": sem.affinities.len(),
                "repulsion_count": sem.repulsions.len(),
                "global_gnd_net_count": sem.global_gnd_nets.len(),
                "power_net_count": sem.power_nets.len(),
                "components": comps,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Place {
            input,
            out_dir,
            single_side,
            dual_side,
            pop,
            iters,
            cpu_only,
            verify,
            profile,
            stop_at_block_agg,
        } => {
            let board = import_auto(&input)?;
            let allow_dual_side = if single_side {
                Some(false)
            } else if dual_side {
                Some(true)
            } else {
                None
            };
            let cfg = PlaceConfig {
                population_count: pop,
                iterations: iters,
                allow_dual_side,
                prefer_gpu: !cpu_only,
                ..PlaceConfig::default()
            };

            if stop_at_block_agg {
                let (legacy_board, agg_board, agg_report) =
                    auto_place_two_level_block_aggregate(&board, cfg)?;
                fs::create_dir_all(&out_dir)?;

                let kicad_path = out_dir.join("block_aggregated.kicad_pcb");
                let epro_path = out_dir.join("block_aggregated.epro");
                KiCadAdapter.export(&agg_board, &kicad_path)?;
                EproAdapter.export(&agg_board, &epro_path)?;
                fs::write(
                    out_dir.join("02_legacy_before.json"),
                    serde_json::to_string(&legacy_board)?,
                )?;
                fs::write(
                    out_dir.join("02b_block_aggregated.json"),
                    serde_json::to_string(&agg_board)?,
                )?;
                let rep_path = out_dir.join("block_agg_report.json");
                fs::write(&rep_path, serde_json::to_string_pretty(&agg_report)?)?;

                eprintln!(
                    "Two-Level Super-Block Aggregation complete (STOPPED before ePlace/Routing) | Board Core: {} ({} nets) | Blocks: {} (rigid={}) | Aggregated: {} (pin-aligned={}, intra-shove={}, inter-block-shove={}) | Pin-HPWL: {:.1} -> {:.1} mm | Intra-Block HPWL: {:.1} -> {:.1} mm | Overlaps={}",
                    agg_report.board_core_designator,
                    agg_report.board_core_signal_nets,
                    agg_report.functional_block_count,
                    agg_report.rigid_superblocks_placed,
                    agg_report.total_members_aggregated,
                    agg_report.total_pin_aligned,
                    agg_report.total_intra_shove_displacements,
                    agg_report.total_inter_block_shoves,
                    agg_report.before_pin_hpwl_mm,
                    agg_report.after_pin_hpwl_mm,
                    agg_report.before_intra_block_hpwl_mm,
                    agg_report.after_intra_block_hpwl_mm,
                    agg_report.overlap_count,
                );
                println!("{}", serde_json::to_string_pretty(&agg_report)?);
                return Ok(ExitCode::SUCCESS);
            }

            let placed = auto_place_board(&board, cfg)?;
            fs::create_dir_all(&out_dir)?;

            let kicad_path = out_dir.join("placed.kicad_pcb");
            KiCadAdapter.export(&placed.board, &kicad_path)?;

            let report_path = out_dir.join("placement_report.json");
            fs::write(&report_path, serde_json::to_string_pretty(&placed.report)?)?;

            let mut verify_report: Option<ReviewReport> = None;
            if verify {
                let fab_profile = parse_profile(&profile)?;
                let router = build_router(if cpu_only {
                    BackendArg::Cpu
                } else {
                    BackendArg::Auto
                });
                let vres = verify_board(
                    &placed.board,
                    &fab_profile,
                    &router,
                    VerifyOptions {
                        thermal_grid_step_nm: 500_000,
                        enable_thermal_irdrop: true,
                        include_overlay_paths: false,
                    },
                )?;
                fs::write(
                    out_dir.join("review_report.json"),
                    serde_json::to_string_pretty(&vres.report)?,
                )?;
                verify_report = Some(vres.report);
            }

            let html = render_review_studio_html(
                &placed.board,
                &placed.semantics,
                Some(&placed.report),
                None,
                verify_report.as_ref(),
            )?;
            let html_path = out_dir.join("review_studio.html");
            fs::write(&html_path, html)?;

            eprintln!(
                "Placed {} components ({} blocks, Top={}/Bot={}) on {:.1}x{:.1}mm board in {:.1} ms via {} (pop={}): overlaps={}, poly_oob={}, edge_flush={}/{}, Align={:.1}%, PinHPWL={:.1}mm, Top={:.1}% / Bot={:.1}%",
                placed.report.component_count,
                placed.report.functional_block_count,
                placed.report.top_component_count,
                placed.report.bottom_component_count,
                placed.report.board_size_mm[0],
                placed.report.board_size_mm[1],
                placed.report.elapsed_ms,
                placed.report.backend_used,
                placed.report.population_count,
                placed.report.overlap_count,
                placed.report.polygon_oob_count,
                placed.report.edge_connectors_flushed,
                placed.report.edge_connectors_total,
                placed.report.passive_alignment_pct,
                placed.report.pin_hpwl_mm,
                placed.report.top_utilization_pct,
                placed.report.bottom_utilization_pct,
            );
            if let Some(vr) = &verify_report {
                eprintln!(
                    "Post-placement M0 Verify -> score={}/100, fab_gate={}, risks={}",
                    vr.overall_score,
                    vr.fab_gate_passed,
                    vr.risk_items.len()
                );
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "placed_kicad_pcb": kicad_path.display().to_string(),
                    "placement_report": report_path.display().to_string(),
                    "review_studio_html": html_path.display().to_string(),
                    "report": placed.report,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Route {
            input,
            out_dir,
            co_opt,
            verify,
            export_fab,
            profile,
        } => {
            let board = import_auto(&input)?;
            fs::create_dir_all(&out_dir)?;

            let (routed_board, semantics, co_report) = if co_opt {
                let res = co_optimize_board(&board, RouteConfig::default(), CoOptConfig::default())?;
                (res.board, res.semantics, res.report)
            } else {
                let res = route_board(&board, RouteConfig::default())?;
                let wrap = autopcb_route::CoOptReport {
                    initial_completion_pct: res.report.completion_pct,
                    final_completion_pct: res.report.completion_pct,
                    initial_wire_length_mm: res.report.total_wire_length_mm,
                    final_wire_length_mm: res.report.total_wire_length_mm,
                    initial_vias: res.report.total_vias,
                    final_vias: res.report.total_vias,
                    initial_si_score: 0.0,
                    final_si_score: 0.0,
                    initial_si_energy: 0.0,
                    final_si_energy: 0.0,
                    total_components_spun: 0,
                    total_components_nudged: 0,
                    total_components_shoved: 0,
                    total_traces_shoved: res.report.traces_shoved,
                    total_traces_glossed: res.report.traces_glossed,
                    total_bends_removed: res.report.bends_removed,
                    qd_archive: None,
                    gnn_surrogate: None,
                    rounds: vec![],
                    final_si: autopcb_route::BoardSiMetrics::default(),
                    final_route: res.report,
                };
                (res.board, res.semantics, wrap)
            };

            let kicad_path = out_dir.join("routed.kicad_pcb");
            KiCadAdapter.export(&routed_board, &kicad_path)?;
            let rep_path = out_dir.join("route_report.json");
            fs::write(&rep_path, serde_json::to_string_pretty(&co_report)?)?;

            let mut verify_report: Option<ReviewReport> = None;
            if verify {
                let fab_profile = parse_profile(&profile)?;
                let router = build_router(BackendArg::Auto);
                let vres = verify_board(
                    &routed_board,
                    &fab_profile,
                    &router,
                    VerifyOptions {
                        thermal_grid_step_nm: 500_000,
                        enable_thermal_irdrop: true,
                        include_overlay_paths: false,
                    },
                )?;
                fs::write(
                    out_dir.join("review_report.json"),
                    serde_json::to_string_pretty(&vres.report)?,
                )?;
                verify_report = Some(vres.report);
            }
            if export_fab {
                let bundle = FabBundle::generate(&routed_board)?;
                bundle.write_zip(&out_dir.join("fab_bundle.zip"))?;
            }

            let html = render_review_studio_html(
                &routed_board,
                &semantics,
                None,
                Some(&co_report),
                verify_report.as_ref(),
            )?;
            let html_path = out_dir.join("review_studio.html");
            fs::write(&html_path, html)?;

            let fr = &co_report.final_route;
            eprintln!(
                "Routed {}/{} nets ({:.1}% conns, conflicts={}) in {:.1} ms: wire={:.1}mm, vias={}+{}stitch, zones={}, co_opt(spin={}, nudge={})",
                fr.fully_routed_nets,
                fr.total_signal_nets,
                fr.completion_pct,
                fr.conflict_cells,
                fr.elapsed_ms,
                fr.total_wire_length_mm,
                fr.total_vias,
                fr.gnd_stitching_vias,
                fr.gnd_pour_zones,
                co_report.total_components_spun,
                co_report.total_components_nudged,
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "routed_kicad_pcb": kicad_path.display().to_string(),
                    "route_report": rep_path.display().to_string(),
                    "review_studio_html": html_path.display().to_string(),
                    "co_opt_report": co_report,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Compile {
            input,
            out_dir,
            profile,
            export_fab,
            place_pop,
            place_iters,
            co_opt_rounds,
            co_opt_patience,
            dump_stages,
        } => {
            let t0 = Instant::now();
            let board = import_auto(&input)?;
            fs::create_dir_all(&out_dir)?;
            let stages_dir = out_dir.join("stages");
            if dump_stages {
                fs::create_dir_all(&stages_dir)?;
                fs::write(
                    stages_dir.join("01_input_raw.json"),
                    serde_json::to_string(&board)?,
                )?;
            }

            // Stage 1: M1.8 Hierarchical Functional-Block GPU Placement
            let place_cfg = PlaceConfig {
                population_count: place_pop,
                iterations: place_iters,
                ..PlaceConfig::default()
            };
            let placed = auto_place_board(&board, place_cfg)?;
            fs::write(
                out_dir.join("placement_report.json"),
                serde_json::to_string_pretty(&placed.report)?,
            )?;
            if dump_stages {
                if let Some(ref leg_b) = placed.legacy_best_board {
                    fs::write(
                        stages_dir.join("02_place_legacy_gpu.json"),
                        serde_json::to_string(leg_b)?,
                    )?;
                }
                fs::write(
                    stages_dir.join("03_place_eplace_primary.json"),
                    serde_json::to_string(&placed.board)?,
                )?;
            }

            // Stage 2: M2 PathFinder 45° Auto-Routing + M6-1/M6-2 Multi-Seed QD + GNN-RLS Co-Opt
            let co_cfg = CoOptConfig {
                max_rounds: co_opt_rounds,
                patience: co_opt_patience,
                capture_stage_snapshots: dump_stages,
                ..CoOptConfig::default()
            };
            let routed = if placed.pareto_boards.len() > 1 {
                co_optimize_from_pareto_seeds(&placed.pareto_boards, RouteConfig::default(), co_cfg)?
            } else {
                co_optimize_board(&placed.board, RouteConfig::default(), co_cfg)?
            };
            fs::write(
                out_dir.join("route_report.json"),
                serde_json::to_string_pretty(&routed.report)?,
            )?;
            if dump_stages {
                for (name, snap) in &routed.stage_snapshots {
                    fs::write(
                        stages_dir.join(format!("{name}.json")),
                        serde_json::to_string(snap)?,
                    )?;
                }
            }

            // Stage 3: M0 GPU/CPU Physical Verification
            let fab_profile = parse_profile(&profile)?;
            let router = build_router(BackendArg::Auto);
            let vres = verify_board(
                &routed.board,
                &fab_profile,
                &router,
                VerifyOptions {
                    thermal_grid_step_nm: 500_000,
                    enable_thermal_irdrop: true,
                    include_overlay_paths: false,
                },
            )?;
            fs::write(
                out_dir.join("review_report.json"),
                serde_json::to_string_pretty(&vres.report)?,
            )?;
            if dump_stages {
                fs::write(
                    stages_dir.join("10_final_verified.json"),
                    serde_json::to_string(&routed.board)?,
                )?;
            }

            let kicad_path = out_dir.join("compiled.kicad_pcb");
            let epro_path = out_dir.join("compiled.epro");
            KiCadAdapter.export(&routed.board, &kicad_path)?;
            EproAdapter.export(&routed.board, &epro_path)?;
            if export_fab {
                let bundle = FabBundle::generate(&routed.board)?;
                bundle.write_zip(&out_dir.join("fab_bundle.zip"))?;
            }

            let html = render_review_studio_html(
                &routed.board,
                &routed.semantics,
                Some(&placed.report),
                Some(&routed.report),
                Some(&vres.report),
            )?;
            let html_path = out_dir.join("review_studio.html");
            fs::write(&html_path, html)?;

            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let fr = &routed.report.final_route;
            eprintln!(
                "Compiled '{}' end-to-end in {:.1} ms | Place: Top={}/Bot={}, Align={:.1}% | Route: {:.1}% ({}/{} nets, conflicts={}, crossings={}, wire={:.1}mm, vias={}+{}stitch, SI={:.1}->{:.1}, shove comp={}/trace={}, gloss={}/-{}bends, legalize nudge={}/trim={}) | M0 Verify: {}/100 (fab_gate={}, risks={})",
                board.metadata.title,
                total_ms,
                placed.report.top_component_count,
                placed.report.bottom_component_count,
                placed.report.passive_alignment_pct,
                fr.completion_pct,
                fr.fully_routed_nets,
                fr.total_signal_nets,
                fr.conflict_cells,
                fr.same_layer_crossings,
                fr.total_wire_length_mm,
                fr.total_vias,
                fr.gnd_stitching_vias,
                routed.report.initial_si_score,
                routed.report.final_si_score,
                routed.report.total_components_shoved,
                fr.traces_shoved,
                fr.traces_glossed,
                fr.bends_removed,
                fr.copper_legalized_nudges,
                fr.copper_legalized_trims,
                vres.report.overall_score,
                vres.report.fab_gate_passed,
                vres.report.risk_items.len(),
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "compiled_kicad_pcb": kicad_path.display().to_string(),
                    "compiled_epro": epro_path.display().to_string(),
                    "review_studio_html": html_path.display().to_string(),
                    "elapsed_ms": total_ms,
                    "placement": placed.report,
                    "routing": routed.report,
                    "verify_score": vres.report.overall_score,
                    "fab_gate_passed": vres.report.fab_gate_passed,
                    "verify_risks": vres.report.risk_items.len(),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Verify {
            input,
            intent,
            profile,
            backend,
            grid_step_mm,
            out,
        } => {
            let t0 = Instant::now();
            let mut board = import_auto(&input)?;
            if let Some(intent_path) = intent {
                let text = fs::read_to_string(intent_path)?;
                board.intent = serde_json::from_str::<CircuitIntentIR>(&text)?;
            }
            let fab_profile = parse_profile(&profile)?;
            let router = build_router(backend);

            let res = verify_board(
                &board,
                &fab_profile,
                &router,
                VerifyOptions {
                    thermal_grid_step_nm: (grid_step_mm * 1_000_000.0).round() as i64,
                    enable_thermal_irdrop: true,
                    include_overlay_paths: out.is_some(),
                },
            )?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let report_json = serde_json::to_string_pretty(&res.report)?;
            if let Some(out_dir) = out {
                fs::create_dir_all(&out_dir)?;
                fs::write(out_dir.join("review_report.json"), &report_json)?;
                let sem = analyze_board(&board);
                let html = render_review_studio_html(&board, &sem, None, None, Some(&res.report))?;
                fs::write(out_dir.join("review_studio.html"), html)?;
                if let Some(tr) = &res.thermal_result {
                    let ov_dir = out_dir.join("overlays");
                    fs::create_dir_all(&ov_dir)?;
                    fs::write(
                        ov_dir.join("thermal_f32.bin"),
                        bytemuck::cast_slice(&tr.temp_field_c.values),
                    )?;
                    fs::write(
                        ov_dir.join("irdrop_f32.bin"),
                        bytemuck::cast_slice(&tr.voltage_field_v.values),
                    )?;
                }
                eprintln!(
                    "Verified '{}' in {:.1} ms (DRC={:?}, Thermal={:?}) -> score={}/100, fab_gate={}, risks={} [report + studio written to {}]",
                    board.metadata.title,
                    elapsed_ms,
                    res.drc_backend,
                    res.thermal_backend,
                    res.report.overall_score,
                    res.report.fab_gate_passed,
                    res.report.risk_items.len(),
                    out_dir.display()
                );
            } else {
                println!("{report_json}");
            }

            if res.report.fab_gate_passed {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }
        Commands::Convert { input, to } => {
            let board = import_auto(&input)?;
            let ext = to
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "kicad_pcb" => KiCadAdapter.export(&board, &to)?,
                "epro" => EproAdapter.export(&board, &to)?,
                _ => {
                    return Err(format!(
                        "unsupported export extension '.{ext}'; expected .kicad_pcb or .epro"
                    )
                    .into())
                }
            }
            println!(
                "Converted {} -> {} (fingerprint={})",
                input.display(),
                to.display(),
                board.compute_fingerprint()
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::ExportFab { input, out } => {
            let board = import_auto(&input)?;
            let bundle = FabBundle::generate(&board)?;
            bundle.write_zip(&out)?;
            println!(
                "Exported {} manufacturing files to {}",
                bundle.files.len(),
                out.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Schema { out } => {
            let schema = ReviewReport::json_schema_pretty()?;
            if let Some(p) = out {
                fs::write(&p, schema)?;
                println!("Wrote ReviewReport JSON Schema to {}", p.display());
            } else {
                println!("{schema}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::McpServe => {
            mcp::run_stdio_mcp_server()?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::mcp::handle_mcp_request;
    use serde_json::json;

    #[test]
    fn mcp_jsonrpc_lifecycle_initialize_and_list_tools() {
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        });
        let init_resp = handle_mcp_request(&init_req).expect("init response");
        assert_eq!(init_resp["result"]["serverInfo"]["name"], "autopcb-compiler");

        let list_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        });
        let list_resp = handle_mcp_request(&list_req).expect("tools/list response");
        let tools = list_resp["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 6);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "analyze_board",
                "inspect_board",
                "place_board",
                "compile_board",
                "verify_board",
                "export_fab_bundle"
            ]
        );
    }
}
