use crate::review_html::render_review_studio_html;
use crate::{build_router, inspect_board_json, parse_profile, BackendArg};
use autopcb_io::{import_auto, BoardExporter, EproAdapter, FabBundle, KiCadAdapter};
use autopcb_ir::{CircuitIntentIR, ReviewReport};
use autopcb_place::{auto_place_board, PlaceConfig};
use autopcb_route::{
    co_optimize_board, co_optimize_from_pareto_seeds, CoOptConfig, RouteConfig,
};
use autopcb_semantic::{analyze_board, PriorityTier};
use autopcb_verify::{verify_board, VerifyOptions};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

/// Runs a standard stdio line-delimited JSON-RPC 2.0 MCP Server exposing 6 AI-native,
/// token-optimized tools:
/// - `analyze_board` (compact `< 350 token` semantic & SI blueprint)
/// - `inspect_board`
/// - `place_board`
/// - `compile_board` (supports inline declarative `intent` JSON + dual KiCad/EasyEDA export)
/// - `verify_board` (deduplicated risk clusters in compact mode)
/// - `export_fab_bundle`
pub fn run_stdio_mcp_server() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(stdout, "{err}")?;
                stdout.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle_mcp_request(&req) {
            writeln!(stdout, "{resp}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Pure request handler (easily unit-tested without spawning stdio pipes).
pub fn handle_mcp_request(req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");

    // Notifications (no `id`) receive no response per JSON-RPC 2.0 spec.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id_val = id.unwrap();

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "autopcb-compiler",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": {
                    "tools": {}
                }
            }
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": {
                "tools": [
                    {
                        "name": "analyze_board",
                        "description": "AI-native ultra-low-token (~300 tokens) circuit semantic blueprint: identifies Hub IC, functional blocks, P0-P3 SI priority nets, trace-width rules, and dual-side recommendation in 1 call instead of 100+ legacy EDA queries.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string", "description": "Path to .kicad_pcb, .epro, or .epro2 file" }
                            },
                            "required": ["input_path"]
                        }
                    },
                    {
                        "name": "inspect_board",
                        "description": "Inspect a KiCad 8/9 (.kicad_pcb) or EasyEDA Pro (.epro/.epro2) PCB and return compact layer stackup, component/net counts, LCSC parts, and deterministic BLAKE3 fingerprint.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string", "description": "Path to .kicad_pcb, .epro, or .epro2 file" },
                                "compact": { "type": "boolean", "default": true }
                            },
                            "required": ["input_path"]
                        }
                    },
                    {
                        "name": "place_board",
                        "description": "Run GPU 64-population hub-centric functional-block placement, export both placed.kicad_pcb & placed.epro plus review_studio.html, and return compact placement KPIs.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "out_dir": { "type": "string" },
                                "allow_dual_side": { "type": "boolean" },
                                "population_count": { "type": "integer", "default": 64 },
                                "compact": { "type": "boolean", "default": true }
                            },
                            "required": ["input_path", "out_dir"]
                        }
                    },
                    {
                        "name": "compile_board",
                        "description": "Single-call unattended PCB compilation (saves >98% tokens vs iterative EDA tool calls): Semantic Analysis -> GPU 64-Pop Placement -> Closed-Loop Push-and-Shove SI Routing + 0-DRC Copper Legalizer -> GPU/CPU Verify -> KiCad + EasyEDA Pro + JLCPCB Fab ZIP + Review Studio HTML.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "out_dir": { "type": "string" },
                                "profile": { "type": "string", "enum": ["jlcpcb_2l", "jlcpcb_4l", "huaqiu_2l"], "default": "jlcpcb_2l" },
                                "export_fab": { "type": "boolean", "default": true },
                                "intent": { "type": "object", "description": "Optional inline declarative CircuitIntentIR overrides (diff_pairs, high_current_nets, rf_50ohm_nets)" },
                                "compact": { "type": "boolean", "default": true }
                            },
                            "required": ["input_path", "out_dir"]
                        }
                    },
                    {
                        "name": "verify_board",
                        "description": "Run GPU/CPU parity DRC, 2.5D coupled thermal/IR-drop, and CPWG/return-plane SI verification. Returns deduplicated risk clusters in compact mode (saving 90%+ tokens vs raw violation dumps).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "intent_path": { "type": "string" },
                                "profile": { "type": "string", "enum": ["jlcpcb_2l", "jlcpcb_4l", "huaqiu_2l"], "default": "jlcpcb_2l" },
                                "backend": { "type": "string", "enum": ["auto", "wgpu", "cpu", "verify"], "default": "auto" },
                                "grid_step_mm": { "type": "number", "default": 0.5 },
                                "compact": { "type": "boolean", "default": true }
                            },
                            "required": ["input_path"]
                        }
                    },
                    {
                        "name": "export_fab_bundle",
                        "description": "Export a ready-to-manufacture ZIP bundle (Gerber X2 1nm, Excellon PTH/NPTH drills + G85 slots, JLCPCB BOM & CPL CSV).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "out_zip_path": { "type": "string" }
                            },
                            "required": ["input_path", "out_zip_path"]
                        }
                    }
                ]
            }
        })),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(Value::Null);
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(Value::Null);
            let compact = args.get("compact").and_then(Value::as_bool).unwrap_or(true);

            match dispatch_tool(tool_name, &args, compact) {
                Ok((mut payload, legacy_calls_equiv)) => {
                    let serialized = if compact {
                        serde_json::to_string(&payload).unwrap_or_default()
                    } else {
                        serde_json::to_string_pretty(&payload).unwrap_or_default()
                    };
                    let est_tokens = (serialized.len() / 4).max(1);
                    let legacy_est_tokens = legacy_calls_equiv * 380;
                    let savings_pct = if legacy_est_tokens > est_tokens {
                        ((1.0 - est_tokens as f64 / legacy_est_tokens as f64) * 1000.0).round() / 10.0
                    } else {
                        0.0
                    };
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert(
                            "ai_token_metrics".into(),
                            json!({
                                "est_tokens": est_tokens,
                                "legacy_eda_equiv_calls": legacy_calls_equiv,
                                "est_token_savings_pct": savings_pct
                            }),
                        );
                    }
                    let final_text = if compact {
                        serde_json::to_string(&payload).unwrap_or_default()
                    } else {
                        serde_json::to_string_pretty(&payload).unwrap_or_default()
                    };
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "content": [
                                { "type": "text", "text": final_text }
                            ],
                            "isError": false
                        }
                    }))
                }
                Err(msg) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "error": { "code": -32601, "message": format!("Method not found: {other}") }
        })),
    }
}

fn dispatch_tool(name: &str, args: &Value, compact: bool) -> Result<(Value, usize), String> {
    match name {
        "analyze_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            let sem = analyze_board(&board);
            let hub = sem
                .hub_component
                .map(|cid| board.components[cid].designator.clone());
            let mut p0_nets = Vec::new();
            let mut p1_nets = Vec::new();
            for (&nid, rule) in &sem.net_rules {
                let n = board.net_name(Some(nid)).to_string();
                match rule.tier {
                    PriorityTier::P0CriticalSiRf => p0_nets.push(format!("{n}({}um)", rule.width_um)),
                    PriorityTier::P1PowerTrunk => p1_nets.push(format!("{n}({}um)", rule.width_um)),
                    _ => {}
                }
            }
            p0_nets.sort();
            p1_nets.sort();
            let top_blocks: Vec<String> = sem
                .blocks
                .iter()
                .take(10)
                .map(|b| format!("{}({}pcs,{:.0}mm2)", b.name, b.members.len(), b.total_area_mm2))
                .collect();
            let legacy_equiv = board.components.len() + board.nets.len() + 20;
            let protected_corridor_nets = sem
                .physics
                .net_profiles
                .values()
                .filter(|p| p.protect_return_corridor)
                .count();
            Ok((
                json!({
                    "title": board.metadata.title,
                    "components": board.components.len(),
                    "pads": board.pads.len(),
                    "nets": board.nets.len(),
                    "hub_ic": hub,
                    "blocks_total": sem.blocks.len(),
                    "top_blocks": top_blocks,
                    "p0_critical_nets": p0_nets,
                    "p1_power_nets": p1_nets,
                    "physics_compiler": {
                        "stackup_regime": sem.physics.regime_or_default(),
                        "ref_dielectric_h_mm": (sem.physics.ref_dielectric_h_mm * 1000.0).round() / 1000.0,
                        "protected_corridor_nets": protected_corridor_nets,
                        "cable_exit_emi_firewall_nets": sem.physics.cable_exit_nets.len(),
                        "via_stub_res_ghz": (sem.physics.full_board_via_stub_res_ghz * 100.0).round() / 100.0,
                    },
                    "recommend_dual_side": sem.recommend_dual_side,
                    "single_side_util_pct": (sem.single_side_utilization * 1000.0).round() / 10.0,
                }),
                legacy_equiv,
            ))
        }
        "inspect_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            let legacy_equiv = board.components.len() + 10;
            Ok((inspect_board_json(&board), legacy_equiv))
        }
        "place_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let out_dir = Path::new(
                args.get("out_dir")
                    .and_then(Value::as_str)
                    .ok_or("missing required argument: out_dir")?,
            );
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            let cfg = PlaceConfig {
                population_count: args
                    .get("population_count")
                    .and_then(Value::as_u64)
                    .unwrap_or(64) as u32,
                allow_dual_side: args.get("allow_dual_side").and_then(Value::as_bool),
                ..PlaceConfig::default()
            };
            let res = auto_place_board(&board, cfg).map_err(|e| e.to_string())?;
            std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
            let kicad_path = out_dir.join("placed.kicad_pcb");
            let epro_path = out_dir.join("placed.epro");
            KiCadAdapter
                .export(&res.board, &kicad_path)
                .map_err(|e| e.to_string())?;
            EproAdapter
                .export(&res.board, &epro_path)
                .map_err(|e| e.to_string())?;
            let html = render_review_studio_html(&res.board, &res.semantics, Some(&res.report), None, None)
                .map_err(|e| e.to_string())?;
            let html_path = out_dir.join("review_studio.html");
            std::fs::write(&html_path, html).map_err(|e| e.to_string())?;
            let legacy_equiv = board.components.len() * 3;
            let payload = if compact {
                json!({
                    "placed_kicad_pcb": kicad_path.display().to_string(),
                    "placed_epro": epro_path.display().to_string(),
                    "review_studio_html": html_path.display().to_string(),
                    "backend": res.report.backend_used,
                    "elapsed_ms": res.report.elapsed_ms.round(),
                    "top_bot": [res.report.top_component_count, res.report.bottom_component_count],
                    "overlaps_oob": [res.report.overlap_count, res.report.polygon_oob_count],
                    "pin_hpwl_mm": (res.report.pin_hpwl_mm * 10.0).round() / 10.0,
                    "align_pct": (res.report.passive_alignment_pct * 10.0).round() / 10.0,
                })
            } else {
                json!({
                    "placed_kicad_pcb": kicad_path.display().to_string(),
                    "placed_epro": epro_path.display().to_string(),
                    "review_studio_html": html_path.display().to_string(),
                    "report": res.report
                })
            };
            Ok((payload, legacy_equiv))
        }
        "compile_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let out_dir = Path::new(
                args.get("out_dir")
                    .and_then(Value::as_str)
                    .ok_or("missing required argument: out_dir")?,
            );
            let profile_name = args
                .get("profile")
                .and_then(Value::as_str)
                .unwrap_or("jlcpcb_2l");
            let export_fab = args.get("export_fab").and_then(Value::as_bool).unwrap_or(true);
            let profile = parse_profile(profile_name)?;
            let mut board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            // Optional inline declarative CircuitIntentIR injection!
            if let Some(intent_val) = args.get("intent") {
                if intent_val.is_object() {
                    if let Ok(intent) = serde_json::from_value::<CircuitIntentIR>(intent_val.clone()) {
                        board.intent = intent;
                    }
                }
            }
            let placed =
                auto_place_board(&board, PlaceConfig::default()).map_err(|e| e.to_string())?;
            let routed = if placed.pareto_boards.len() > 1 {
                co_optimize_from_pareto_seeds(
                    &placed.pareto_boards,
                    RouteConfig::default(),
                    CoOptConfig::default(),
                )
            } else {
                co_optimize_board(
                    &placed.board,
                    RouteConfig::default(),
                    CoOptConfig::default(),
                )
            }
            .map_err(|e| e.to_string())?;
            let router = build_router(BackendArg::Auto);
            let vres = verify_board(
                &routed.board,
                &profile,
                &router,
                VerifyOptions {
                    thermal_grid_step_nm: 500_000,
                    enable_thermal_irdrop: true,
                    include_overlay_paths: false,
                },
            )
            .map_err(|e| e.to_string())?;
            std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
            let kicad_path = out_dir.join("compiled.kicad_pcb");
            let epro_path = out_dir.join("compiled.epro");
            KiCadAdapter
                .export(&routed.board, &kicad_path)
                .map_err(|e| e.to_string())?;
            EproAdapter
                .export(&routed.board, &epro_path)
                .map_err(|e| e.to_string())?;
            let fab_zip_path = if export_fab {
                let zp = out_dir.join("fab_bundle.zip");
                let bundle = FabBundle::generate(&routed.board).map_err(|e| e.to_string())?;
                bundle.write_zip(&zp).map_err(|e| e.to_string())?;
                Some(zp.display().to_string())
            } else {
                None
            };
            let _ = std::fs::write(
                out_dir.join("review_report.json"),
                serde_json::to_string_pretty(&vres.report).unwrap_or_default(),
            );
            let _ = std::fs::write(
                out_dir.join("route_report.json"),
                serde_json::to_string_pretty(&routed.report).unwrap_or_default(),
            );
            let html = render_review_studio_html(
                &routed.board,
                &routed.semantics,
                Some(&placed.report),
                Some(&routed.report),
                Some(&vres.report),
            )
            .map_err(|e| e.to_string())?;
            let html_path = out_dir.join("review_studio.html");
            std::fs::write(&html_path, html).map_err(|e| e.to_string())?;

            // Legacy iterative EDA equivalent: ~3 calls per component + ~4 calls per routed connection + verify
            let legacy_equiv =
                board.components.len() * 3 + routed.report.final_route.total_connections * 4 + 25;

            let payload = if compact {
                let fr = &routed.report.final_route;
                json!({
                    "outputs": {
                        "kicad_pcb": kicad_path.display().to_string(),
                        "easyeda_epro": epro_path.display().to_string(),
                        "fab_zip": fab_zip_path,
                        "review_studio_html": html_path.display().to_string(),
                    },
                    "placement": {
                        "top_bot": [placed.report.top_component_count, placed.report.bottom_component_count],
                        "overlaps_oob": [placed.report.overlap_count, placed.report.polygon_oob_count],
                        "pin_hpwl_mm": (placed.report.pin_hpwl_mm * 10.0).round() / 10.0,
                        "align_pct": (placed.report.passive_alignment_pct * 10.0).round() / 10.0,
                    },
                    "routing": {
                        "completion_pct": (fr.completion_pct * 10.0).round() / 10.0,
                        "routed_conns": [fr.routed_connections, fr.total_connections],
                        "conflicts": fr.conflict_cells,
                        "wire_mm": (fr.total_wire_length_mm * 10.0).round() / 10.0,
                        "vias_stitch": [fr.total_vias, fr.gnd_stitching_vias],
                        "detour_ratio": (fr.avg_detour_ratio * 1000.0).round() / 1000.0,
                        "si_score": [(routed.report.initial_si_score * 10.0).round() / 10.0, (routed.report.final_si_score * 10.0).round() / 10.0],
                        "shove_gloss": {
                            "comp_shoved": routed.report.total_components_shoved,
                            "trace_shoved": fr.traces_shoved,
                            "bends_removed": fr.bends_removed,
                        }
                    },
                    "verify": summarize_verify_compact(&vres.report),
                })
            } else {
                json!({
                    "compiled_kicad_pcb": kicad_path.display().to_string(),
                    "compiled_epro": epro_path.display().to_string(),
                    "fab_bundle_zip": fab_zip_path,
                    "review_studio_html": html_path.display().to_string(),
                    "placement": placed.report,
                    "routing": routed.report,
                    "verify": vres.report,
                })
            };
            Ok((payload, legacy_equiv))
        }
        "verify_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let mut board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            if let Some(ip) = args.get("intent_path").and_then(Value::as_str) {
                let text = std::fs::read_to_string(ip).map_err(|e| e.to_string())?;
                let intent: CircuitIntentIR =
                    serde_json::from_str(&text).map_err(|e| e.to_string())?;
                board.intent = intent;
            }
            let profile_name = args
                .get("profile")
                .and_then(Value::as_str)
                .unwrap_or("jlcpcb_2l");
            let profile = parse_profile(profile_name)?;
            let backend_str = args
                .get("backend")
                .and_then(Value::as_str)
                .unwrap_or("auto");
            let backend_arg = match backend_str {
                "wgpu" => BackendArg::Wgpu,
                "cpu" => BackendArg::Cpu,
                "verify" => BackendArg::Verify,
                _ => BackendArg::Auto,
            };
            let grid_mm = args
                .get("grid_step_mm")
                .and_then(Value::as_f64)
                .unwrap_or(0.5);

            let router = build_router(backend_arg);
            let out = verify_board(
                &board,
                &profile,
                &router,
                VerifyOptions {
                    thermal_grid_step_nm: (grid_mm * 1_000_000.0).round() as i64,
                    enable_thermal_irdrop: true,
                    include_overlay_paths: false,
                },
            )
            .map_err(|e| e.to_string())?;

            let legacy_equiv = 30;
            let payload = if compact {
                json!({
                    "drc_backend": format!("{:?}", out.drc_backend),
                    "thermal_backend": out.thermal_backend.map(|b| format!("{b:?}")),
                    "verify": summarize_verify_compact(&out.report),
                })
            } else {
                json!({
                    "drc_backend": format!("{:?}", out.drc_backend),
                    "thermal_backend": out.thermal_backend.map(|b| format!("{b:?}")),
                    "report": out.report
                })
            };
            Ok((payload, legacy_equiv))
        }
        "export_fab_bundle" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let out_zip = args
                .get("out_zip_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: out_zip_path")?;
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            let bundle = FabBundle::generate(&board).map_err(|e| e.to_string())?;
            bundle.write_zip(Path::new(out_zip)).map_err(|e| e.to_string())?;
            Ok((
                json!({
                    "status": "ok",
                    "out_zip_path": out_zip,
                    "file_count": bundle.files.len(),
                    "files": bundle.files.keys().collect::<Vec<_>>()
                }),
                12,
            ))
        }
        unknown => Err(format!("unknown MCP tool: {unknown}")),
    }
}

/// Compresses a potentially 400-item `ReviewReport` into a `< 180 token` actionable digest
/// grouped by `(severity, category)` + Top-5 representative samples.
fn summarize_verify_compact(report: &ReviewReport) -> Value {
    let mut grouped: BTreeMap<String, usize> = BTreeMap::new();
    for r in &report.risk_items {
        let key = format!("{:?}/{:?}", r.severity, r.category);
        *grouped.entry(key).or_insert(0) += 1;
    }
    let top_samples: Vec<String> = report
        .risk_items
        .iter()
        .take(5)
        .map(|r| format!("[{:?}/{:?}] {}", r.severity, r.category, r.summary_zh))
        .collect();
    json!({
        "fab_gate_passed": report.fab_gate_passed,
        "overall_score": report.overall_score,
        "scores": report.dimension_scores,
        "pdn_emc": report.physics_summary.pdn_emc,
        "total_risks": report.risk_items.len(),
        "by_category": grouped,
        "top_samples": top_samples,
    })
}
