use crate::review_html::render_review_studio_html;
use crate::{build_router, inspect_board_json, parse_profile, BackendArg};
use autopcb_io::{import_auto, BoardExporter, FabBundle, KiCadAdapter};
use autopcb_ir::CircuitIntentIR;
use autopcb_place::{auto_place_board, PlaceConfig};
use autopcb_route::{co_optimize_board, CoOptConfig, RouteConfig};
use autopcb_verify::{verify_board, VerifyOptions};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

/// Runs a standard stdio line-delimited JSON-RPC 2.0 MCP Server exposing M0+M1 tools:
/// - `inspect_board`
/// - `place_board`
/// - `verify_board`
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
                        "name": "inspect_board",
                        "description": "Inspect a KiCad 8/9 (.kicad_pcb) or EasyEDA Pro (.epro/.epro2) PCB and return layer stackup, component/net counts, LCSC parts, and deterministic BLAKE3 fingerprint.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string", "description": "Absolute path to .kicad_pcb, .epro, or .epro2 file" }
                            },
                            "required": ["input_path"]
                        }
                    },
                    {
                        "name": "place_board",
                        "description": "Run M1 circuit semantic recognition + GPU 64-population physics-aware automatic placement, write placed.kicad_pcb and interactive review_studio.html, and return PlacementReport JSON.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "out_dir": { "type": "string" },
                                "allow_dual_side": { "type": "boolean" },
                                "population_count": { "type": "integer", "default": 64 }
                            },
                            "required": ["input_path", "out_dir"]
                        }
                    },
                    {
                        "name": "compile_board",
                        "description": "End-to-end unattended PCB compilation: M1.8 Hierarchical Block Placement -> M2 PathFinder 45° Auto-Routing + Place/Route Co-Optimization + GND Pour/Stitching -> M0 Verification + Review Studio HTML.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "out_dir": { "type": "string" },
                                "profile": { "type": "string", "enum": ["jlcpcb_2l", "jlcpcb_4l", "huaqiu_2l"], "default": "jlcpcb_2l" }
                            },
                            "required": ["input_path", "out_dir"]
                        }
                    },
                    {
                        "name": "verify_board",
                        "description": "Run full M0 GPU/CPU DRC, 2.5D coupled thermal/IR-drop, CPWG/return-plane SI checks, and return a 5-axis ReviewReport JSON with actionable Chinese diagnostics.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "input_path": { "type": "string" },
                                "intent_path": { "type": "string" },
                                "profile": { "type": "string", "enum": ["jlcpcb_2l", "jlcpcb_4l", "huaqiu_2l"], "default": "jlcpcb_2l" },
                                "backend": { "type": "string", "enum": ["auto", "wgpu", "cpu", "verify"], "default": "auto" },
                                "grid_step_mm": { "type": "number", "default": 0.5 }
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

            match dispatch_tool(tool_name, &args) {
                Ok(payload) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [
                            { "type": "text", "text": serde_json::to_string_pretty(&payload).unwrap_or_default() }
                        ],
                        "isError": false
                    }
                })),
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

fn dispatch_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "inspect_board" => {
            let path = args
                .get("input_path")
                .and_then(Value::as_str)
                .ok_or("missing required argument: input_path")?;
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            Ok(inspect_board_json(&board))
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
            KiCadAdapter
                .export(&res.board, &kicad_path)
                .map_err(|e| e.to_string())?;
            let html = render_review_studio_html(&res.board, &res.semantics, Some(&res.report), None, None)
                .map_err(|e| e.to_string())?;
            let html_path = out_dir.join("review_studio.html");
            std::fs::write(&html_path, html).map_err(|e| e.to_string())?;
            Ok(json!({
                "placed_kicad_pcb": kicad_path.display().to_string(),
                "review_studio_html": html_path.display().to_string(),
                "report": res.report
            }))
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
            let profile = parse_profile(profile_name)?;
            let board = import_auto(Path::new(path)).map_err(|e| e.to_string())?;
            let placed =
                auto_place_board(&board, PlaceConfig::default()).map_err(|e| e.to_string())?;
            let routed = co_optimize_board(
                &placed.board,
                RouteConfig::default(),
                CoOptConfig::default(),
            )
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
            KiCadAdapter
                .export(&routed.board, &kicad_path)
                .map_err(|e| e.to_string())?;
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
            Ok(json!({
                "compiled_kicad_pcb": kicad_path.display().to_string(),
                "review_studio_html": html_path.display().to_string(),
                "placement": placed.report,
                "routing": routed.report,
                "verify_score": vres.report.overall_score,
                "verify_risks": vres.report.risk_items.len()
            }))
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

            Ok(json!({
                "drc_backend": format!("{:?}", out.drc_backend),
                "thermal_backend": out.thermal_backend.map(|b| format!("{b:?}")),
                "report": out.report
            }))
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
            Ok(json!({
                "status": "ok",
                "out_zip_path": out_zip,
                "file_count": bundle.files.len(),
                "files": bundle.files.keys().collect::<Vec<_>>()
            }))
        }
        unknown => Err(format!("unknown MCP tool: {unknown}")),
    }
}
