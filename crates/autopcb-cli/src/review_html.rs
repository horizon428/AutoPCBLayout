//! Self-contained, zero-dependency HTML5 Canvas Lightweight Review Studio v0.1 generator.
//! Produces a single offline `.html` file visualizing board outline, Top/Bottom components
//! colored by `FunctionalDomain`, pads, tracks, ratsnest airwires, Placement telemetry,
//! and M0 5-axis `ReviewReport` risk markers with pan/zoom and click-to-inspect.

use autopcb_geom::{arc_to_polyline, Nm, PadShape};
use autopcb_ir::{BoardSide, CanonicalBoard, ReviewReport, TrackGeometry};
use autopcb_place::PlacementReport;
use autopcb_route::CoOptReport;
use autopcb_semantic::{component_body_bbox, SemanticAnalysis};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// Renders an interactive single-file Review Studio HTML page.
pub fn render_review_studio_html(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    placement: Option<&PlacementReport>,
    routing: Option<&CoOptReport>,
    verify: Option<&ReviewReport>,
) -> Result<String, serde_json::Error> {
    let payload = build_studio_payload(board, semantics, placement, routing, verify);
    let json_data = serde_json::to_string(&payload)?;
    // Escape `</script>` defensively inside inline JSON script tag
    let safe_json = json_data.replace("</", "<\\/");
    Ok(STUDIO_HTML_TEMPLATE.replace("__AUTOPCB_PAYLOAD_JSON__", &safe_json))
}

fn build_studio_payload(
    board: &CanonicalBoard,
    semantics: &SemanticAnalysis,
    placement: Option<&PlacementReport>,
    routing: Option<&CoOptReport>,
    verify: Option<&ReviewReport>,
) -> Value {
    let bbox = board.board_bbox();
    let (min_x, min_y, max_x, max_y) = bbox
        .map(|b| {
            (
                b.min.x.to_mm_f64(),
                b.min.y.to_mm_f64(),
                b.max.x.to_mm_f64(),
                b.max.y.to_mm_f64(),
            )
        })
        .unwrap_or((0.0, 0.0, 100.0, 100.0));

    let outline: Vec<[f64; 2]> = board
        .outline
        .outer
        .iter()
        .map(|p| [round3(p.x.to_mm_f64()), round3(p.y.to_mm_f64())])
        .collect();

    let mut components = Vec::with_capacity(board.components.len());
    let mut comp_centers: HashMap<autopcb_ir::ComponentId, [f64; 2]> =
        HashMap::with_capacity(board.components.len());

    for &cid in &semantics.ordered_ids {
        let comp = &board.components[cid];
        let cs = &semantics.components[&cid];
        let local_bb = component_body_bbox(board, comp);
        let local_center = local_bb.center();
        let world_center = comp.origin + local_center.rotate(comp.rotation);
        let [cx, cy] = world_center.to_mm();
        comp_centers.insert(cid, [cx, cy]);

        let rot_deg = (comp.rotation.0 as f64 / 1_000_000.0).rem_euclid(360.0);
        // Effective world bbox dimensions for 90/270-degree rotated components
        let swapped = ((rot_deg - 90.0).abs() < 45.0) || ((rot_deg - 270.0).abs() < 45.0);
        let (raw_w, raw_h) = (local_bb.width().to_mm_f64(), local_bb.height().to_mm_f64());
        let (w_mm, h_mm) = if swapped { (raw_h, raw_w) } else { (raw_w, raw_h) };

        let mut net_names: Vec<String> = Vec::new();
        let mut seen_nets = HashSet::new();
        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                if let Some(nid) = pad.net {
                    if seen_nets.insert(nid) {
                        net_names.push(board.net_name(Some(nid)).to_string());
                    }
                }
            }
        }
        net_names.sort();

        components.push(json!({
            "designator": comp.designator,
            "value": comp.value,
            "footprint": comp.footprint_name,
            "lcsc": comp.lcsc_part,
            "side": match comp.side { BoardSide::Top => "top", BoardSide::Bottom => "bottom" },
            "x": round3(cx),
            "y": round3(cy),
            "w": round3(w_mm),
            "h": round3(h_mm),
            "rot": round3(rot_deg),
            "role": cs.role,
            "domain": cs.domain,
            "domain_zh": cs.domain.label_zh(),
            "color": cs.domain.color_hex(),
            "pins": comp.pads.len(),
            "nets": net_names,
        }));
    }

    let mut pads = Vec::with_capacity(board.pads.len());
    for pad in board.pads.values() {
        let [px, py] = pad.position.to_mm();
        let (pw, ph, is_circle) = match &pad.shape {
            PadShape::Circle { diameter } => {
                let d = diameter.to_mm_f64();
                (d, d, true)
            }
            PadShape::Rect { width, height }
            | PadShape::Oval { width, height }
            | PadShape::RoundRect { width, height, .. } => {
                (width.to_mm_f64(), height.to_mm_f64(), false)
            }
            PadShape::CustomPolygon { .. } => {
                let bb = pad.shape.world_bbox(pad.position, pad.rotation);
                (bb.width().to_mm_f64(), bb.height().to_mm_f64(), false)
            }
        };
        let is_th = pad.drill.is_some();
        let side = if is_th {
            "th"
        } else if pad.copper_layers.contains(0) {
            "top"
        } else {
            "bottom"
        };
        let pad_rot_deg = (pad.rotation.0 as f64 / 1_000_000.0).rem_euclid(360.0);
        pads.push(json!({
            "x": round3(px),
            "y": round3(py),
            "w": round3(pw),
            "h": round3(ph),
            "rot": round3(pad_rot_deg),
            "circle": is_circle,
            "side": side,
            "drill": pad.drill.map(|d| round3(d.diameter.to_mm_f64())).unwrap_or(0.0),
        }));
    }

    let mut tracks = Vec::with_capacity(board.tracks.len());
    for tr in board.tracks.values() {
        let w = round3(tr.width.to_mm_f64());
        match tr.geometry {
            TrackGeometry::Line(seg) => {
                let [x1, y1] = seg.p0.to_mm();
                let [x2, y2] = seg.p1.to_mm();
                tracks.push(json!({
                    "x1": round3(x1),
                    "y1": round3(y1),
                    "x2": round3(x2),
                    "y2": round3(y2),
                    "w": w,
                    "layer": tr.layer,
                }));
            }
            TrackGeometry::Arc(arc) => {
                if let Ok(pts) = arc_to_polyline(arc, Nm::from_um(50)) {
                    for pair in pts.windows(2) {
                        let [x1, y1] = pair[0].to_mm();
                        let [x2, y2] = pair[1].to_mm();
                        tracks.push(json!({
                            "x1": round3(x1),
                            "y1": round3(y1),
                            "x2": round3(x2),
                            "y2": round3(y2),
                            "w": w,
                            "layer": tr.layer,
                        }));
                    }
                }
            }
        }
    }

    // Build Prim-MST ratsnest per non-GND net so airwires stay visually clean
    let mut net_to_pts: HashMap<autopcb_ir::NetId, Vec<[f64; 2]>> = HashMap::new();
    for &cid in &semantics.ordered_ids {
        let comp = &board.components[cid];
        let mut seen = HashSet::new();
        for &pid in &comp.pads {
            if let Some(pad) = board.pads.get(pid) {
                if let Some(nid) = pad.net {
                    if !semantics.global_gnd_nets.contains(&nid) && seen.insert(nid) {
                        net_to_pts
                            .entry(nid)
                            .or_default()
                            .push(pad.position.to_mm());
                    }
                }
            }
        }
    }

    let mut ratsnest: Vec<[f64; 4]> = Vec::new();
    for (nid, pts) in net_to_pts {
        if pts.len() < 2 || pts.len() > 24 {
            continue;
        }
        let _ = nid;
        // Prim MST on component-pad points
        let m = pts.len();
        let mut in_tree = vec![false; m];
        in_tree[0] = true;
        for _ in 1..m {
            let mut best = (0usize, 0usize, f64::MAX);
            for i in 0..m {
                if !in_tree[i] {
                    continue;
                }
                for j in 0..m {
                    if in_tree[j] {
                        continue;
                    }
                    let d = (pts[i][0] - pts[j][0]).hypot(pts[i][1] - pts[j][1]);
                    if d < best.2 {
                        best = (i, j, d);
                    }
                }
            }
            in_tree[best.1] = true;
            ratsnest.push([
                round3(pts[best.0][0]),
                round3(pts[best.0][1]),
                round3(pts[best.1][0]),
                round3(pts[best.1][1]),
            ]);
        }
    }

    let keepouts: Vec<Value> = board
        .keepouts
        .values()
        .map(|k| {
            let pts: Vec<[f64; 2]> = k
                .polygon
                .outer
                .iter()
                .map(|p| [round3(p.x.to_mm_f64()), round3(p.y.to_mm_f64())])
                .collect();
            json!({
                "name": k.name,
                "kind": format!("{:?}", k.kind),
                "points": pts,
            })
        })
        .collect();

    let vias: Vec<Value> = board
        .vias
        .values()
        .map(|v| {
            let [vx, vy] = v.position.to_mm();
            json!({
                "x": round3(vx),
                "y": round3(vy),
                "od": round3(v.outer_diameter.to_mm_f64()),
                "drill": round3(v.drill_diameter.to_mm_f64()),
            })
        })
        .collect();

    let zones: Vec<Value> = board
        .zones
        .values()
        .map(|z| {
            let pts: Vec<[f64; 2]> = z
                .outline
                .outer
                .iter()
                .map(|p| [round3(p.x.to_mm_f64()), round3(p.y.to_mm_f64())])
                .collect();
            json!({
                "layer": z.layer,
                "net": board.net_name(z.net),
                "points": pts,
            })
        })
        .collect();

    let hub_designator = semantics
        .hub_component
        .map(|cid| board.components[cid].designator.clone());

    json!({
        "title": board.metadata.title,
        "source_format": board.metadata.source_format,
        "fingerprint": board.compute_fingerprint(),
        "hub_designator": hub_designator,
        "bbox": [round3(min_x), round3(min_y), round3(max_x), round3(max_y)],
        "outline": outline,
        "keepouts": keepouts,
        "zones": zones,
        "components": components,
        "pads": pads,
        "tracks": tracks,
        "vias": vias,
        "ratsnest": ratsnest,
        "placement": placement,
        "routing": routing,
        "verify": verify,
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

const STUDIO_HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AutoPCB Review Studio v0.5</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #10b981;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    overflow: hidden;
  }
  .app { display: grid; grid-template-rows: 52px 1fr; height: 100vh; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .badge {
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: rgba(56,189,248,0.16); color: var(--accent); border: 1px solid rgba(56,189,248,0.35);
  }
  .badge.ok { background: rgba(16,185,129,0.16); color: var(--ok); border-color: rgba(16,185,129,0.4); }
  .badge.err { background: rgba(239,68,68,0.16); color: var(--err); border-color: rgba(239,68,68,0.4); }
  .toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: rgba(56,189,248,0.22); border-color: var(--accent); color: #fff; }
  .main { display: grid; grid-template-columns: 290px 1fr 320px; min-height: 0; }
  aside {
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
  }
  aside.right { border-right: none; border-left: 1px solid var(--border); }
  .card {
    background: rgba(30,41,59,0.55); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px;
  }
  .card h3 {
    margin: 0 0 8px 0; font-size: 12px; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--muted);
  }
  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kpi { background: rgba(15,23,42,0.7); border-radius: 6px; padding: 8px; border: 1px solid rgba(51,65,85,0.6); }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 16px; font-weight: 700; margin-top: 2px; }
  .val.ok { color: var(--ok); }
  .val.warn { color: var(--warn); }
  .val.err { color: var(--err); }
  .legend-row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; padding: 3px 0; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 6px; }
  .canvas-wrap { position: relative; background: #070d19; overflow: hidden; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: absolute; left: 12px; bottom: 12px;
    background: rgba(15,23,42,0.85); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 11px; color: var(--muted);
    pointer-events: none; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  input.search {
    width: 100%; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); font-size: 12px; outline: none;
  }
  input.search:focus { border-color: var(--accent); }
  .list { max-height: 210px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; margin-top: 6px; }
  .item {
    padding: 6px 8px; border-radius: 5px; background: rgba(15,23,42,0.7);
    border: 1px solid transparent; cursor: pointer; font-size: 12px;
  }
  .item:hover { border-color: var(--accent); }
  .item.selected { border-color: var(--accent); background: rgba(56,189,248,0.14); }
  .item .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .risk-item { border-left: 3px solid var(--err); }
  .risk-item.warning { border-left-color: var(--warn); }
  .kv { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; padding: 3px 0; border-bottom: 1px dashed rgba(51,65,85,0.5); }
  .kv span:first-child { color: var(--muted); }
  .kv span:last-child { text-align: right; word-break: break-all; }
  .score-bar { height: 6px; border-radius: 3px; background: #0f172a; overflow: hidden; margin-top: 3px; }
  .score-fill { height: 100%; background: var(--ok); }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span>AutoPCB Review Studio</span>
      <span class="badge">v0.3</span>
      <span id="hdr-title" style="color:var(--muted);font-weight:500;"></span>
      <span id="hdr-gate" class="badge"></span>
    </div>
    <div class="toolbar">
      <button class="btn active" data-toggle="top">Top 正面</button>
      <button class="btn active" data-toggle="bottom">Bottom 背面</button>
      <button class="btn active" data-toggle="pads">焊盘 Pads</button>
      <button class="btn active" data-toggle="ratsnest">飞线 Ratsnest</button>
      <button class="btn active" data-toggle="labels">丝印位号</button>
      <button class="btn active" data-toggle="keepouts">RF净空区</button>
      <button class="btn active" data-toggle="risks">风险标尺</button>
      <button class="btn" id="btn-fit">适应窗口</button>
    </div>
  </header>

  <div class="main">
    <aside class="left">
      <div class="card">
        <h3>布局物理指标 (M1 GPU 64种群)</h3>
        <div id="placement-kpis" class="kpi-grid"></div>
        <div id="placement-meta" style="font-size:11px;color:var(--muted);margin-top:8px;"></div>
      </div>

      <div class="card">
        <h3>电路语义功能区</h3>
        <div id="domain-legend"></div>
      </div>

      <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:180px;">
        <h3>器件检索 (<span id="comp-total">0</span>)</h3>
        <input id="search-input" class="search" placeholder="输入位号 / 型号 / LCSC 编号..." />
        <div id="comp-list" class="list" style="flex:1;max-height:none;"></div>
      </div>
    </aside>

    <div class="canvas-wrap">
      <canvas id="pcb-canvas"></canvas>
      <div class="hud" id="hud">滚轮缩放 · 拖拽平移 · 点击器件查看详情</div>
    </div>

    <aside class="right">
      <div class="card">
        <h3>当前选中器件</h3>
        <div id="inspector"><div style="font-size:12px;color:var(--muted);">点击画布或左侧列表中的器件查看详情</div></div>
      </div>

      <div class="card">
        <h3>M0 物理体检评分</h3>
        <div id="verify-summary"><div style="font-size:12px;color:var(--muted);">未附带 M0 体检报告（运行 autopcb place --verify 生成）</div></div>
      </div>

      <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:160px;">
        <h3>风险清单 (<span id="risk-total">0</span>)</h3>
        <div id="risk-list" class="list" style="flex:1;max-height:none;"></div>
      </div>
    </aside>
  </div>
</div>

<script id="autopcb-data" type="application/json">__AUTOPCB_PAYLOAD_JSON__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById('autopcb-data').textContent);
  const canvas = document.getElementById('pcb-canvas');
  const ctx = canvas.getContext('2d');
  const hud = document.getElementById('hud');

  const state = {
    layers: { top: true, bottom: true, pads: true, ratsnest: true, labels: true, keepouts: true, risks: true },
    scale: 10,
    offsetX: 0,
    offsetY: 0,
    dragging: false,
    dragStart: [0, 0],
    selectedComp: null,
    focusRisk: null,
    mouseMm: [0, 0],
  };

  document.getElementById('hdr-title').textContent =
    `${data.title} (${(data.bbox[2]-data.bbox[0]).toFixed(1)} × ${(data.bbox[3]-data.bbox[1]).toFixed(1)} mm)`;
  const gateEl = document.getElementById('hdr-gate');
  if (data.verify) {
    gateEl.textContent = data.verify.fab_gate_passed
      ? `可投板 · ${data.verify.overall_score}/100`
      : `需处理阻断项 · ${data.verify.overall_score}/100`;
    gateEl.classList.add(data.verify.fab_gate_passed ? 'ok' : 'err');
  } else if (data.placement) {
    const ok = data.placement.overlap_count === 0 && data.placement.out_of_bounds_count === 0;
    gateEl.textContent = ok ? '0 重叠 · 0 越界' : '存在布局冲突';
    gateEl.classList.add(ok ? 'ok' : 'err');
  } else {
    gateEl.style.display = 'none';
  }

  // Render Placement & Routing KPIs
  const kpiWrap = document.getElementById('placement-kpis');
  const p = data.placement;
  const r = data.routing;
  if (r && r.final_route) {
    const fr = r.final_route;
    const siScore = (r.final_si_score ?? 0);
    const kpis = [
      ['自动布通率', `${fr.completion_pct.toFixed(1)}%`, fr.completion_pct >= 92 ? 'ok' : 'warn'],
      ['整板 SI 模型分', `${siScore.toFixed(1)}/100`, siScore >= 82 ? 'ok' : 'warn'],
      ['布线冲突 / 过孔', `${fr.conflict_cells} / ${fr.total_vias}+${fr.gnd_stitching_vias}`, fr.conflict_cells === 0 ? 'ok' : 'err'],
      ['真实铜线总长', `${fr.total_wire_length_mm.toFixed(0)} mm`, ''],
      ['器件推挤(旋/挪/级联)', `${r.total_components_spun} / ${r.total_components_nudged} / ${r.total_components_shoved ?? 0}`, 'ok'],
      ['走线推挤 / 规整减拐', `${fr.traces_shoved ?? 0} / -${fr.bends_removed ?? 0}拐`, 'ok'],
    ];
    kpiWrap.innerHTML = kpis.map(([l, v, cls]) =>
      `<div class="kpi"><div class="lbl">${l}</div><div class="val ${cls}">${v}</div></div>`
    ).join('');
    const hubTxt = data.hub_designator ? `中心枢纽 ${data.hub_designator} · ` : '';
    const wTxt = (fr.width_tier_stats && fr.width_tier_stats.length)
      ? '\n线宽分层: ' + fr.width_tier_stats.map(w => `${w.label}(${w.track_count}段/${w.total_len_mm.toFixed(0)}mm)`).join(' | ')
      : '';
    const pTxt = (fr.priority_tier_stats && fr.priority_tier_stats.length)
      ? '\n优先级通率: ' + fr.priority_tier_stats.map(s => `${s.tier.split('_')[0]} ${s.routed_connections}/${s.total_connections}(${s.total_vias}孔)`).join(' · ')
      : '';
    const rTxt = (r.rounds && r.rounds.length > 1)
      ? '\n闭环SI迭代: ' + r.rounds.map(rd =>
          `R${rd.round}[${(rd.direction_action || 'Base').slice(0, 7)}] SI=${(rd.si_score ?? 0).toFixed(1)} E=${(rd.si_energy ?? 0).toFixed(0)}(${rd.accepted ? '✓' : '↩'})`
        ).join(' → ')
      : '';
    document.getElementById('placement-meta').style.whiteSpace = 'pre-line';
    document.getElementById('placement-meta').textContent =
      `${hubTxt}M2.3 闭环推挤布线 ${fr.elapsed_ms.toFixed(0)}ms · ${fr.total_track_segments}段45°走线 · 绕行比 ${fr.avg_detour_ratio.toFixed(2)}x · 串扰能 ${(r.final_si?.crosstalk_energy ?? 0).toFixed(1)}${wTxt}${pTxt}${rTxt}`;
  } else if (p) {
    const kpis = [
      ['器件重叠 / 越界', `${p.overlap_count} / ${p.polygon_oob_count ?? p.out_of_bounds_count}`, (p.overlap_count === 0 && (p.polygon_oob_count ?? p.out_of_bounds_count) === 0) ? 'ok' : 'err'],
      ['阻容行列对齐率', `${(p.passive_alignment_pct ?? 0).toFixed(1)}%`, (p.passive_alignment_pct ?? 0) >= 70 ? 'ok' : 'warn'],
      ['引脚级线长', `${(p.pin_hpwl_mm ?? p.total_hpwl_mm).toFixed(0)} mm`, ''],
      ['外设板边贴合', `${p.edge_connectors_flushed ?? 0}/${p.edge_connectors_total ?? 0}`, (p.edge_connectors_flushed === p.edge_connectors_total) ? 'ok' : 'warn'],
      ['正/背器件数', `${p.top_component_count ?? '-'} / ${p.bottom_component_count ?? '-'}`, ''],
      ['正/背占用率', `${p.top_utilization_pct.toFixed(0)}% / ${p.bottom_utilization_pct.toFixed(0)}%`, ''],
    ];
    kpiWrap.innerHTML = kpis.map(([l, v, cls]) =>
      `<div class="kpi"><div class="lbl">${l}</div><div class="val ${cls}">${v}</div></div>`
    ).join('');
    document.getElementById('placement-meta').textContent =
      `引擎: ${p.backend_used} · ${p.elapsed_ms.toFixed(0)}ms · ${p.functional_block_count ?? 0}个功能组块 · RF净空区 ${p.rf_keepout_count ?? 0} 个`;
  } else {
    kpiWrap.innerHTML = `<div class="kpi"><div class="lbl">器件数</div><div class="val">${data.components.length}</div></div>
      <div class="kpi"><div class="lbl">焊盘数</div><div class="val">${data.pads.length}</div></div>`;
  }

  // Domain Legend
  const domainMap = new Map();
  for (const c of data.components) {
    const cur = domainMap.get(c.domain_zh) || { color: c.color, count: 0 };
    cur.count++;
    domainMap.set(c.domain_zh, cur);
  }
  document.getElementById('domain-legend').innerHTML = [...domainMap.entries()]
    .sort((a, b) => b[1].count - a[1].count)
    .map(([label, info]) =>
      `<div class="legend-row"><span><span class="swatch" style="background:${info.color}"></span>${label}</span><b>${info.count}</b></div>`
    ).join('');

  // Verify Summary & Risk List
  if (data.verify) {
    const sc = data.verify.dimension_scores || {};
    const axes = [
      ['制造良率 DFM', sc.dfm_margin ?? 0],
      ['热与压降 Thermal', sc.power_and_thermal ?? 0],
      ['信号/射频 SI/RF', sc.si_and_rf ?? 0],
      ['EMC与回流 EMC', sc.emc_and_return_path ?? 0],
      ['布局布线工艺 Craft', sc.layout_craft ?? 0],
    ];
    document.getElementById('verify-summary').innerHTML = axes.map(([name, val]) => `
      <div style="margin-bottom:7px;">
        <div style="display:flex;justify-content:space-between;font-size:12px;">
          <span>${name}</span><b>${val}/100</b>
        </div>
        <div class="score-bar"><div class="score-fill" style="width:${val}%;background:${val>=80?'var(--ok)':val>=60?'var(--warn)':'var(--err)'}"></div></div>
      </div>`).join('');

    const risks = data.verify.risk_items || [];
    document.getElementById('risk-total').textContent = risks.length;
    const riskList = document.getElementById('risk-list');
    if (risks.length === 0) {
      riskList.innerHTML = '<div style="font-size:12px;color:var(--ok);">未发现物理违规或制造阻断项。</div>';
    } else {
      riskList.innerHTML = risks.map((r, idx) => `
        <div class="item risk-item ${r.severity === 'warning' ? 'warning' : ''}" data-risk="${idx}">
          <div><b>[${r.id}]</b> ${r.category} (${r.severity})</div>
          <div class="sub">${r.summary_zh}</div>
          ${r.location_mm ? `<div class="sub">坐标: (${r.location_mm[0].toFixed(2)}, ${r.location_mm[1].toFixed(2)}) mm</div>` : ''}
        </div>`).join('');
      riskList.querySelectorAll('[data-risk]').forEach(el => {
        el.addEventListener('click', () => {
          const r = risks[Number(el.dataset.risk)];
          if (r && r.location_mm) {
            state.focusRisk = r;
            centerOn(r.location_mm[0], r.location_mm[1], Math.max(state.scale, 18));
            draw();
          }
        });
      });
    }
  }

  // Component List + Search
  const compListEl = document.getElementById('comp-list');
  document.getElementById('comp-total').textContent = data.components.length;
  function renderCompList(filter = '') {
    const q = filter.trim().toLowerCase();
    const filtered = data.components.filter(c =>
      !q ||
      c.designator.toLowerCase().includes(q) ||
      (c.value || '').toLowerCase().includes(q) ||
      (c.lcsc || '').toLowerCase().includes(q) ||
      c.domain_zh.toLowerCase().includes(q)
    );
    compListEl.innerHTML = filtered.map(c => `
      <div class="item ${state.selectedComp === c ? 'selected' : ''}" data-des="${c.designator}">
        <div style="display:flex;justify-content:space-between;">
          <span><span class="swatch" style="background:${c.color}"></span><b>${c.designator}</b></span>
          <span style="font-size:11px;color:${c.side==='top'?'#38bdf8':'#f472b6'}">${c.side==='top'?'TOP':'BOT'}</span>
        </div>
        <div class="sub">${c.value || c.footprint}${c.lcsc ? ' · ' + c.lcsc : ''}</div>
      </div>`).join('');
    compListEl.querySelectorAll('[data-des]').forEach(el => {
      el.addEventListener('click', () => {
        const comp = data.components.find(c => c.designator === el.dataset.des);
        if (comp) {
          selectComponent(comp);
          centerOn(comp.x, comp.y, Math.max(state.scale, 14));
          draw();
        }
      });
    });
  }
  document.getElementById('search-input').addEventListener('input', e => renderCompList(e.target.value));
  renderCompList();

  function selectComponent(c) {
    state.selectedComp = c;
    renderCompList(document.getElementById('search-input').value);
    const ins = document.getElementById('inspector');
    if (!c) {
      ins.innerHTML = '<div style="font-size:12px;color:var(--muted);">点击画布或左侧列表中的器件查看详情</div>';
      return;
    }
    ins.innerHTML = `
      <div class="kv"><span>位号 Designator</span><b>${c.designator}</b></div>
      <div class="kv"><span>规格 Value</span><span>${c.value || '-'}</span></div>
      <div class="kv"><span>封装 Footprint</span><span>${c.footprint || '-'}</span></div>
      <div class="kv"><span>立创编号 LCSC</span><span>${c.lcsc || '-'}</span></div>
      <div class="kv"><span>功能区 Domain</span><span><span class="swatch" style="background:${c.color}"></span>${c.domain_zh}</span></div>
      <div class="kv"><span>识别角色 Role</span><span>${c.role}</span></div>
      <div class="kv"><span>贴装面 Side</span><span>${c.side === 'top' ? 'Top 正面' : 'Bottom 背面'}</span></div>
      <div class="kv"><span>中心坐标 (mm)</span><span>(${c.x.toFixed(2)}, ${c.y.toFixed(2)})</span></div>
      <div class="kv"><span>占板尺寸 (mm)</span><span>${c.w.toFixed(2)} × ${c.h.toFixed(2)}</span></div>
      <div class="kv"><span>旋转角 / 引脚</span><span>${c.rot.toFixed(0)}° / ${c.pins} pins</span></div>
      <div style="margin-top:6px;font-size:11px;color:var(--muted);">连接网络 (${c.nets.length}): ${c.nets.slice(0, 12).join(', ')}${c.nets.length > 12 ? ' ...' : ''}</div>
    `;
  }

  // Coordinate transforms (PCB Y-up -> Canvas Y-down)
  function w2s(wx, wy) {
    return [wx * state.scale + state.offsetX, -wy * state.scale + state.offsetY];
  }
  function s2w(sx, sy) {
    return [(sx - state.offsetX) / state.scale, -(sy - state.offsetY) / state.scale];
  }
  function centerOn(wx, wy, newScale) {
    if (newScale) state.scale = newScale;
    const r = canvas.getBoundingClientRect();
    state.offsetX = r.width / 2 - wx * state.scale;
    state.offsetY = r.height / 2 + wy * state.scale;
  }
  function fitBoard() {
    const r = canvas.getBoundingClientRect();
    const [minX, minY, maxX, maxY] = data.bbox;
    const bw = Math.max(1, maxX - minX);
    const bh = Math.max(1, maxY - minY);
    state.scale = Math.min((r.width - 70) / bw, (r.height - 70) / bh);
    centerOn((minX + maxX) / 2, (minY + maxY) / 2);
    draw();
  }

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.floor(r.width * dpr));
    canvas.height = Math.max(1, Math.floor(r.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  function draw() {
    const r = canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, r.width, r.height);

    // 1. Subtle 5mm Grid
    const [x0, y1] = s2w(0, 0);
    const [x1, y0] = s2w(r.width, r.height);
    const step = state.scale > 18 ? 1 : state.scale > 6 ? 5 : 10;
    ctx.strokeStyle = 'rgba(51,65,85,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = Math.floor(x0 / step) * step; gx <= x1; gx += step) {
      const [sx] = w2s(gx, 0);
      ctx.moveTo(sx, 0); ctx.lineTo(sx, r.height);
    }
    for (let gy = Math.floor(y0 / step) * step; gy <= y1; gy += step) {
      const [, sy] = w2s(0, gy);
      ctx.moveTo(0, sy); ctx.lineTo(r.width, sy);
    }
    ctx.stroke();

    // 2. Board Outline
    if (data.outline.length >= 3) {
      ctx.beginPath();
      data.outline.forEach(([x, y], i) => {
        const [sx, sy] = w2s(x, y);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fillStyle = 'rgba(6, 78, 59, 0.42)';
      ctx.fill();
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // 2b. RF Antenna & Copper Keepout Zones
    if (state.layers.keepouts && data.keepouts && data.keepouts.length) {
      for (const ko of data.keepouts) {
        if (!ko.points || ko.points.length < 3) continue;
        ctx.save();
        ctx.beginPath();
        ko.points.forEach(([x, y], i) => {
          const [sx, sy] = w2s(x, y);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.fillStyle = 'rgba(168, 85, 247, 0.18)';
        ctx.fill();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = '#c084fc';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.setLineDash([]);
        const [lx, ly] = w2s(ko.points[0][0] + 0.8, ko.points[0][1] + 1.2);
        ctx.fillStyle = '#d8b4fe';
        ctx.font = '600 10px ui-monospace, monospace';
        ctx.fillText('RF KEEPOUT', lx, ly);
        ctx.restore();
      }
    }

    // 3. Ratsnest airwires
    if (state.layers.ratsnest && data.ratsnest.length) {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const [ax, ay, bx, by] of data.ratsnest) {
        const [sx1, sy1] = w2s(ax, ay);
        const [sx2, sy2] = w2s(bx, by);
        ctx.moveTo(sx1, sy1); ctx.lineTo(sx2, sy2);
      }
      ctx.stroke();
    }

    // 3b. Copper Pour Zones
    if (data.zones && data.zones.length) {
      for (const z of data.zones) {
        if (z.layer === 0 && !state.layers.top) continue;
        if (z.layer !== 0 && !state.layers.bottom) continue;
        if (!z.points || z.points.length < 3) continue;
        ctx.save();
        ctx.beginPath();
        z.points.forEach(([x, y], i) => {
          const [sx, sy] = w2s(x, y);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.fillStyle = z.layer === 0 ? 'rgba(239, 68, 68, 0.08)' : 'rgba(59, 130, 246, 0.08)';
        ctx.fill();
        ctx.strokeStyle = z.layer === 0 ? 'rgba(239, 68, 68, 0.35)' : 'rgba(59, 130, 246, 0.35)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      }
    }

    // 4. Tracks (draw Bottom first, then Top, respecting layer toggles)
    const drawTracksLayer = (isTop) => {
      for (const t of data.tracks) {
        if ((t.layer === 0) !== isTop) continue;
        const [sx1, sy1] = w2s(t.x1, t.y1);
        const [sx2, sy2] = w2s(t.x2, t.y2);
        const isWide = t.w >= 0.34;
        ctx.strokeStyle = isTop
          ? (isWide ? '#fb7185' : '#ef4444')
          : (isWide ? '#60a5fa' : '#3b82f6');
        ctx.lineWidth = Math.max(1.1, t.w * state.scale);
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(sx1, sy1); ctx.lineTo(sx2, sy2);
        ctx.stroke();
      }
    };
    if (state.layers.bottom) drawTracksLayer(false);
    if (state.layers.top) drawTracksLayer(true);

    // 5. Components (draw Bottom first with dashed outline, then Top solid)
    const drawSide = (sideName) => {
      for (const c of data.components) {
        if (c.side !== sideName) continue;
        const [sx, sy] = w2s(c.x, c.y);
        const pw = Math.max(2, c.w * state.scale);
        const ph = Math.max(2, c.h * state.scale);
        const selected = state.selectedComp === c;

        ctx.save();
        ctx.translate(sx, sy);
        ctx.fillStyle = hexAlpha(c.color, sideName === 'top' ? 0.28 : 0.16);
        ctx.strokeStyle = selected ? '#ffffff' : c.color;
        ctx.lineWidth = selected ? 2.5 : (sideName === 'top' ? 1.4 : 1.1);
        if (sideName === 'bottom') ctx.setLineDash([4, 3]);
        ctx.fillRect(-pw / 2, -ph / 2, pw, ph);
        ctx.strokeRect(-pw / 2, -ph / 2, pw, ph);
        ctx.setLineDash([]);

        if (state.layers.labels && pw > 14 && ph > 9) {
          ctx.fillStyle = sideName === 'top' ? '#f8fafc' : '#cbd5e1';
          const fontSize = Math.max(8, Math.min(12, Math.min(pw * 0.28, ph * 0.55)));
          ctx.font = `600 ${fontSize}px ui-monospace, monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(c.designator, 0, 0);
        }
        ctx.restore();
      }
    };
    if (state.layers.bottom) drawSide('bottom');
    if (state.layers.top) drawSide('top');

    // 6. Pads (with exact world rotation!)
    if (state.layers.pads) {
      for (const p of data.pads) {
        if (p.side === 'top' && !state.layers.top) continue;
        if (p.side === 'bottom' && !state.layers.bottom) continue;
        const [sx, sy] = w2s(p.x, p.y);
        const pw = Math.max(1.2, p.w * state.scale);
        const ph = Math.max(1.2, p.h * state.scale);
        ctx.fillStyle = p.side === 'th' ? '#fbbf24' : p.side === 'top' ? '#f87171' : '#60a5fa';
        if (p.circle) {
          ctx.beginPath();
          ctx.arc(sx, sy, pw / 2, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.save();
          ctx.translate(sx, sy);
          if (p.rot) ctx.rotate(-p.rot * Math.PI / 180);
          ctx.fillRect(-pw / 2, -ph / 2, pw, ph);
          ctx.restore();
        }
        if (p.drill > 0) {
          ctx.fillStyle = '#070d19';
          ctx.beginPath();
          ctx.arc(sx, sy, Math.max(0.8, p.drill * state.scale / 2), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 6b. Vias
    if (state.layers.pads && data.vias && data.vias.length) {
      for (const v of data.vias) {
        const [sx, sy] = w2s(v.x, v.y);
        const od = Math.max(2.0, v.od * state.scale);
        const dr = Math.max(0.9, v.drill * state.scale);
        ctx.fillStyle = '#eab308';
        ctx.beginPath();
        ctx.arc(sx, sy, od / 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#070d19';
        ctx.beginPath();
        ctx.arc(sx, sy, dr / 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 7. Verification Risk Markers
    if (state.layers.risks && data.verify && data.verify.risk_items) {
      for (const risk of data.verify.risk_items) {
        if (!risk.location_mm) continue;
        const [sx, sy] = w2s(risk.location_mm[0], risk.location_mm[1]);
        const isFocus = state.focusRisk === risk;
        ctx.strokeStyle = risk.severity === 'warning' ? '#f59e0b' : '#ef4444';
        ctx.lineWidth = isFocus ? 3 : 2;
        ctx.beginPath();
        ctx.arc(sx, sy, isFocus ? 14 : 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(sx - 5, sy); ctx.lineTo(sx + 5, sy);
        ctx.moveTo(sx, sy - 5); ctx.lineTo(sx, sy + 5);
        ctx.stroke();
      }
    }

    hud.textContent = `X: ${state.mouseMm[0].toFixed(2)} mm | Y: ${state.mouseMm[1].toFixed(2)} mm | 缩放: ${state.scale.toFixed(1)} px/mm`;
  }

  function hexAlpha(hex, a) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${a})`;
  }

  // Interaction
  document.querySelectorAll('[data-toggle]').forEach(btn => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.toggle;
      state.layers[key] = !state.layers[key];
      btn.classList.toggle('active', state.layers[key]);
      draw();
    });
  });
  document.getElementById('btn-fit').addEventListener('click', fitBoard);

  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left;
    const my = e.clientY - r.top;
    const [wx, wy] = s2w(mx, my);
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    state.scale = Math.max(1.5, Math.min(120, state.scale * factor));
    state.offsetX = mx - wx * state.scale;
    state.offsetY = my + wy * state.scale;
    draw();
  }, { passive: false });

  let moved = false;
  canvas.addEventListener('mousedown', e => {
    state.dragging = true;
    moved = false;
    state.dragStart = [e.clientX - state.offsetX, e.clientY - state.offsetY];
  });
  window.addEventListener('mousemove', e => {
    const r = canvas.getBoundingClientRect();
    state.mouseMm = s2w(e.clientX - r.left, e.clientY - r.top);
    if (state.dragging) {
      moved = true;
      state.offsetX = e.clientX - state.dragStart[0];
      state.offsetY = e.clientY - state.dragStart[1];
    }
    draw();
  });
  window.addEventListener('mouseup', e => {
    if (!state.dragging) return;
    state.dragging = false;
    if (!moved) {
      const r = canvas.getBoundingClientRect();
      const [wx, wy] = s2w(e.clientX - r.left, e.clientY - r.top);
      // Hit test visible components (Top priority over Bottom)
      let hit = null;
      for (const side of ['top', 'bottom']) {
        if (!state.layers[side]) continue;
        for (const c of data.components) {
          if (c.side !== side) continue;
          if (Math.abs(wx - c.x) <= c.w / 2 && Math.abs(wy - c.y) <= c.h / 2) {
            hit = c; break;
          }
        }
        if (hit) break;
      }
      selectComponent(hit);
      draw();
    }
  });

  window.addEventListener('resize', resize);
  resize();
  fitBoard();
})();
</script>
</body>
</html>
"##;
