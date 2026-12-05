//! M4-4 (Phase 4): WGSL GPU Parallel 2-Layer Wavefront Router & Reachability Accelerator (`gpu_wavefront.rs`).
//!
//! Runs a persistent `wgpu` Compute Shader (Vulkan / DX12 / Metal) executing double-buffered
//! parallel 8-connected + via-transition Lee-Moore / Bellman-Ford wavefront relaxation over
//! batches of independent 2-layer routing queries simultaneously.
//!
//! Used for:
//! 1. High-throughput GPU batch reachability & congestion-aware shortest-path solving on consumer GPUs
//! 2. Exact CPU-vs-WGPU parity verification (`#![forbid(unsafe_code)]`, deterministic fixed-point costs)
//! 3. Zero-overhead device/pipeline caching via `OnceLock` across hundreds of co-optimization rounds.

use crate::grid::{GridPt, RoutingGrid, OWNER_FREE};
use bytemuck::{Pod, Zeroable};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

const INF_COST: u32 = 0x3FFF_FFFF;

/// Single 2-layer wavefront routing query uploaded to GPU.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuWaveQuery {
    pub start_x: u32,
    pub start_y: u32,
    pub start_layer: u32,
    pub goal_x: u32,
    pub goal_y: u32,
    pub goal_layer: u32,
    pub net_dense: i32,
    /// Bit 0: top_only (`1` = forbid vias).
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct WaveUniforms {
    nx: u32,
    ny: u32,
    layers: u32,
    batch_size: u32,
    via_cost_x10: u32,
    pres_cost_x10: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Output of a single GPU/CPU wavefront query.
#[derive(Clone, Debug)]
pub struct WavefrontResult {
    pub reachable: bool,
    pub cost_x10: u32,
    pub path: Option<Vec<GridPt>>,
}

struct GpuWavefrontCtx {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    adapter_name: String,
    submit_lock: Mutex<()>,
}

static GPU_WAVE_CTX: OnceLock<Option<GpuWavefrontCtx>> = OnceLock::new();

fn get_gpu_ctx() -> Option<&'static GpuWavefrontCtx> {
    GPU_WAVE_CTX
        .get_or_init(|| init_gpu_ctx().ok())
        .as_ref()
}

/// Returns the active GPU adapter name if the WGSL wavefront engine initialized cleanly.
pub fn gpu_wavefront_adapter_name() -> Option<&'static str> {
    get_gpu_ctx().map(|c| c.adapter_name.as_str())
}

fn init_gpu_ctx() -> Result<GpuWavefrontCtx, String> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "no wgpu adapter".to_string())?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("autopcb-wavefront-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wavefront_route.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WAVEFRONT_WGSL.into()),
        });

        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wavefront_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),  // queries
                storage(2, true),  // static_owner
                storage(3, true),  // via_blocked_owner
                storage(4, true),  // dyn_occ_u32
                storage(5, true),  // hist_cost_x10_u32
                storage(6, true),  // dist_in
                storage(7, false), // dist_out
                storage(8, false), // parent_out
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wavefront_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wavefront_relax"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("wavefront_relax"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(GpuWavefrontCtx {
            device,
            queue,
            pipeline,
            bgl,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            submit_lock: Mutex::new(()),
        })
    })
}

/// Runs a batch of 2-layer wavefront shortest-path queries on the GPU (falling back transparently
/// to exact CPU wavefront if no GPU adapter is available).
///
/// Automatically chunks batches so GPU memory stays bounded (`<= 32 MB` per batch) and submits
/// relaxation passes in TDR-safe chunks (`<= 64` passes per submission).
pub fn solve_wavefront_batch_gpu(
    grid: &RoutingGrid,
    queries: &[GpuWaveQuery],
    via_cost_x10: u32,
    pres_cost_x10: u32,
    max_wave_steps: u32,
    reconstruct_paths: bool,
) -> (Vec<WavefrontResult>, bool) {
    if queries.is_empty() {
        return (Vec::new(), false);
    }
    let Some(ctx) = get_gpu_ctx() else {
        return (
            solve_wavefront_batch_cpu(grid, queries, via_cost_x10, pres_cost_x10, max_wave_steps, reconstruct_paths),
            false,
        );
    };

    let _gpu_guard = ctx.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
    let plane = grid.nx * grid.ny;
    let cells_per_query = grid.layers * plane;
    // Keep per-batch GPU buffer <= ~16 MB and workgroup X <= 65535 (exact 2D dispatch: X=local, Y=batch)
    let max_batch = (4_000_000 / cells_per_query.max(1)).clamp(1, 32);

    // Pack grid arrays ONCE for all batches
    let dyn_occ_u32: Vec<u32> = grid.dyn_occ.iter().map(|&v| v as u32).collect();
    let hist_x10_u32: Vec<u32> = grid
        .hist_cost
        .iter()
        .map(|&h| (h.max(0.0) * 10.0).round() as u32)
        .collect();

    let static_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wf_static_owner"),
        contents: bytemuck::cast_slice(&grid.static_owner),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let via_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wf_via_blocked"),
        contents: bytemuck::cast_slice(&grid.via_blocked_owner),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let occ_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wf_dyn_occ"),
        contents: bytemuck::cast_slice(&dyn_occ_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hist_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wf_hist_cost"),
        contents: bytemuck::cast_slice(&hist_x10_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mut all_results = Vec::with_capacity(queries.len());
    for chunk in queries.chunks(max_batch) {
        let b = chunk.len();
        let total_elems = b * cells_per_query;
        let byte_len = (total_elems * std::mem::size_of::<u32>()) as u64;

        let mut init_dist = vec![INF_COST; total_elems];
        let mut init_parent = vec![u32::MAX; total_elems];
        for (bi, q) in chunk.iter().enumerate() {
            let start_local = (q.start_layer as usize * grid.ny + q.start_y as usize) * grid.nx
                + q.start_x as usize;
            let s_idx = bi * cells_per_query + start_local;
            if s_idx < total_elems {
                init_dist[s_idx] = 0;
                init_parent[s_idx] = start_local as u32;
            }
        }

        let uni = WaveUniforms {
            nx: grid.nx as u32,
            ny: grid.ny as u32,
            layers: grid.layers as u32,
            batch_size: b as u32,
            via_cost_x10,
            pres_cost_x10,
            _pad0: 0,
            _pad1: 0,
        };
        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_uniforms"),
            contents: bytemuck::bytes_of(&uni),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let q_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_queries"),
            contents: bytemuck::cast_slice(chunk),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dist_a = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_dist_a"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let dist_b = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_dist_b"),
            contents: bytemuck::cast_slice(&init_dist),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let parent_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wf_parent"),
            contents: bytemuck::cast_slice(&init_parent),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let mk_bg = |d_in: &wgpu::Buffer, d_out: &wgpu::Buffer| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wf_bg"),
                layout: &ctx.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: q_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: static_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: via_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: occ_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: d_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: d_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: parent_buf.as_entire_binding() },
                ],
            })
        };
        let bg_ab = mk_bg(&dist_a, &dist_b);
        let bg_ba = mk_bg(&dist_b, &dist_a);

        let wg_x = (cells_per_query as u32).div_ceil(64).max(1);
        let wg_y = b as u32;
        let steps = max_wave_steps.max(1);
        const CHUNK_STEPS: u32 = 48;
        let mut ping = true;
        let mut rem = steps;
        while rem > 0 {
            let take = rem.min(CHUNK_STEPS);
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wf_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wf_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.pipeline);
                for _ in 0..take {
                    pass.set_bind_group(0, if ping { &bg_ab } else { &bg_ba }, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                    ping = !ping;
                }
            }
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::Maintain::Wait);
            rem -= take;
        }

        // Read back final distances (and parents if path reconstruction is requested)
        let final_dist_buf = if ping { &dist_a } else { &dist_b };
        let rb_dist = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wf_rb_dist"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_parent = if reconstruct_paths {
            Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wf_rb_parent"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wf_copy_enc"),
        });
        enc.copy_buffer_to_buffer(final_dist_buf, 0, &rb_dist, 0, byte_len);
        if let Some(ref rbp) = rb_parent {
            enc.copy_buffer_to_buffer(&parent_buf, 0, rbp, 0, byte_len);
        }
        ctx.queue.submit(Some(enc.finish()));

        let dist_vec = readback_u32(&ctx.device, &rb_dist);
        let parent_vec = rb_parent.as_ref().map(|rbp| readback_u32(&ctx.device, rbp));

        for (bi, q) in chunk.iter().enumerate() {
            let base = bi * cells_per_query;
            let goal_local =
                (q.goal_layer as usize * grid.ny + q.goal_y as usize) * grid.nx + q.goal_x as usize;
            let start_local =
                (q.start_layer as usize * grid.ny + q.start_y as usize) * grid.nx + q.start_x as usize;
            let cost = dist_vec[base + goal_local];
            if cost >= INF_COST {
                all_results.push(WavefrontResult {
                    reachable: false,
                    cost_x10: INF_COST,
                    path: None,
                });
            } else {
                let path = parent_vec.as_ref().and_then(|pvec| {
                    reconstruct_wave_path(
                        &pvec[base..base + cells_per_query],
                        start_local,
                        goal_local,
                        grid.nx,
                        grid.ny,
                        max_wave_steps as usize + 4,
                    )
                });
                all_results.push(WavefrontResult {
                    reachable: true,
                    cost_x10: cost,
                    path,
                });
            }
        }
    }

    (all_results, true)
}

fn readback_u32(device: &wgpu::Device, buf: &wgpu::Buffer) -> Vec<u32> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    let _ = rx.recv();
    let mapped = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
    drop(mapped);
    buf.unmap();
    out
}

/// Exact CPU parity implementation of the 2-layer parallel Bellman-Ford / Lee-Moore wavefront solver.
pub fn solve_wavefront_batch_cpu(
    grid: &RoutingGrid,
    queries: &[GpuWaveQuery],
    via_cost_x10: u32,
    pres_cost_x10: u32,
    max_wave_steps: u32,
    reconstruct_paths: bool,
) -> Vec<WavefrontResult> {
    let nx = grid.nx;
    let ny = grid.ny;
    let layers = grid.layers;
    let total = layers * ny * nx;
    let mut results = Vec::with_capacity(queries.len());

    const DIRS: [(i32, i32, u32); 8] = [
        (1, 0, 10),
        (-1, 0, 10),
        (0, 1, 10),
        (0, -1, 10),
        (1, 1, 14),
        (1, -1, 14),
        (-1, 1, 14),
        (-1, -1, 14),
    ];

    for q in queries {
        let start_local =
            (q.start_layer as usize * ny + q.start_y as usize) * nx + q.start_x as usize;
        let goal_local =
            (q.goal_layer as usize * ny + q.goal_y as usize) * nx + q.goal_x as usize;
        let top_only = (q.flags & 1) != 0;

        let mut d_in = vec![INF_COST; total];
        let mut d_out = vec![INF_COST; total];
        let mut parent = vec![u32::MAX; total];
        d_in[start_local] = 0;
        parent[start_local] = start_local as u32;

        for _ in 0..max_wave_steps {
            let mut changed = false;
            for l in 0..layers {
                for y in 0..ny {
                    for x in 0..nx {
                        let c = (l * ny + y) * nx + x;
                        let st = grid.static_owner[c];
                        let is_endpoint = c == start_local || c == goal_local;
                        if !is_endpoint && st != OWNER_FREE && st != q.net_dense {
                            d_out[c] = INF_COST;
                            continue;
                        }
                        if top_only && l != 0 && !is_endpoint {
                            d_out[c] = INF_COST;
                            continue;
                        }
                        let mut best = d_in[c];
                        let mut best_p = parent[c];
                        let cell_pen = (grid.dyn_occ[c] as u32) * pres_cost_x10
                            + (grid.hist_cost[c].max(0.0) * 10.0).round() as u32;

                        for &(dx, dy, step_c) in &DIRS {
                            let px = x as i32 + dx;
                            let py = y as i32 + dy;
                            if px < 0 || px >= nx as i32 || py < 0 || py >= ny as i32 {
                                continue;
                            }
                            let nb = (l * ny + py as usize) * nx + px as usize;
                            let nd = d_in[nb];
                            if nd < INF_COST {
                                let cand = nd.saturating_add(step_c).saturating_add(cell_pen);
                                if cand < best {
                                    best = cand;
                                    best_p = nb as u32;
                                }
                            }
                        }

                        if !top_only && layers > 1 {
                            let vb = grid.via_blocked_owner[y * nx + x];
                            if vb == OWNER_FREE || vb == q.net_dense {
                                let ol = 1 - l;
                                let nb = (ol * ny + y) * nx + x;
                                let nd = d_in[nb];
                                if nd < INF_COST {
                                    let cand = nd.saturating_add(via_cost_x10).saturating_add(cell_pen);
                                    if cand < best {
                                        best = cand;
                                        best_p = nb as u32;
                                    }
                                }
                            }
                        }
                        if best < d_in[c] {
                            changed = true;
                        }
                        d_out[c] = best;
                        parent[c] = best_p;
                    }
                }
            }
            std::mem::swap(&mut d_in, &mut d_out);
            if !changed {
                break;
            }
        }

        let cost = d_in[goal_local];
        if cost >= INF_COST {
            results.push(WavefrontResult {
                reachable: false,
                cost_x10: INF_COST,
                path: None,
            });
        } else {
            let path = if reconstruct_paths {
                reconstruct_wave_path(&parent, start_local, goal_local, nx, ny, max_wave_steps as usize + 4)
            } else {
                None
            };
            results.push(WavefrontResult {
                reachable: true,
                cost_x10: cost,
                path,
            });
        }
    }
    results
}

fn reconstruct_wave_path(
    parent: &[u32],
    start_local: usize,
    goal_local: usize,
    nx: usize,
    ny: usize,
    max_len: usize,
) -> Option<Vec<GridPt>> {
    let plane = nx * ny;
    let mut rev = Vec::new();
    let mut cur = goal_local;
    for _ in 0..=max_len {
        let l = (cur / plane) as u8;
        let rem = cur % plane;
        let y = (rem / nx) as u16;
        let x = (rem % nx) as u16;
        rev.push(GridPt { x, y, layer: l });
        if cur == start_local {
            rev.reverse();
            return Some(rev);
        }
        let p = parent[cur] as usize;
        if p >= parent.len() || p == cur {
            return None;
        }
        cur = p;
    }
    None
}

const WAVEFRONT_WGSL: &str = r#"
struct WaveUniforms {
    nx: u32,
    ny: u32,
    layers: u32,
    batch_size: u32,
    via_cost_x10: u32,
    pres_cost_x10: u32,
    _pad0: u32,
    _pad1: u32,
};

struct GpuWaveQuery {
    start_x: u32,
    start_y: u32,
    start_layer: u32,
    goal_x: u32,
    goal_y: u32,
    goal_layer: u32,
    net_dense: i32,
    flags: u32,
};

@group(0) @binding(0) var<uniform> uni: WaveUniforms;
@group(0) @binding(1) var<storage, read> queries: array<GpuWaveQuery>;
@group(0) @binding(2) var<storage, read> static_owner: array<i32>;
@group(0) @binding(3) var<storage, read> via_blocked: array<i32>;
@group(0) @binding(4) var<storage, read> dyn_occ: array<u32>;
@group(0) @binding(5) var<storage, read> hist_x10: array<u32>;
@group(0) @binding(6) var<storage, read> dist_in: array<u32>;
@group(0) @binding(7) var<storage, read_write> dist_out: array<u32>;
@group(0) @binding(8) var<storage, read_write> parent_out: array<u32>;

const INF_COST: u32 = 1073741823u;

@compute @workgroup_size(64)
fn wavefront_relax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let plane = uni.nx * uni.ny;
    let cells_per_q = uni.layers * plane;
    let local = gid.x;
    let bi = gid.y;
    if (local >= cells_per_q || bi >= uni.batch_size) {
        return;
    }

    let base = bi * cells_per_q;
    let idx = base + local;
    let l = local / plane;
    let rem = local - l * plane;
    let y = rem / uni.nx;
    let x = rem - y * uni.nx;

    let q = queries[bi];
    let start_local = (q.start_layer * uni.ny + q.start_y) * uni.nx + q.start_x;
    let goal_local = (q.goal_layer * uni.ny + q.goal_y) * uni.nx + q.goal_x;
    let is_ep = (local == start_local) || (local == goal_local);
    let top_only = (q.flags & 1u) != 0u;

    let st = static_owner[local];
    if (!is_ep && st != -1 && st != q.net_dense) {
        dist_out[idx] = INF_COST;
        return;
    }
    if (top_only && l != 0u && !is_ep) {
        dist_out[idx] = INF_COST;
        return;
    }

    var best: u32 = dist_in[idx];
    var best_p: u32 = parent_out[idx];
    let cell_pen: u32 = dyn_occ[local] * uni.pres_cost_x10 + hist_x10[local];

    let dxs = array<i32, 8>(1, -1, 0, 0, 1, 1, -1, -1);
    let dys = array<i32, 8>(0, 0, 1, -1, 1, -1, 1, -1);
    let dcs = array<u32, 8>(10u, 10u, 10u, 10u, 14u, 14u, 14u, 14u);

    for (var d: u32 = 0u; d < 8u; d = d + 1u) {
        let px = i32(x) + dxs[d];
        let py = i32(y) + dys[d];
        if (px < 0 || px >= i32(uni.nx) || py < 0 || py >= i32(uni.ny)) {
            continue;
        }
        let nb_local = (l * uni.ny + u32(py)) * uni.nx + u32(px);
        let nd = dist_in[base + nb_local];
        if (nd < INF_COST) {
            let cand = nd + dcs[d] + cell_pen;
            if (cand < best) {
                best = cand;
                best_p = nb_local;
            }
        }
    }

    if (!top_only && uni.layers > 1u) {
        let vb = via_blocked[y * uni.nx + x];
        if (vb == -1 || vb == q.net_dense) {
            let ol = 1u - l;
            let nb_local = (ol * uni.ny + y) * uni.nx + x;
            let nd = dist_in[base + nb_local];
            if (nd < INF_COST) {
                let cand = nd + uni.via_cost_x10 + cell_pen;
                if (cand < best) {
                    best = cand;
                    best_p = nb_local;
                }
            }
        }
    }

    dist_out[idx] = best;
    if (best < dist_in[idx]) {
        parent_out[idx] = best_p;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_geom::Point2;
    use std::collections::HashMap;

    #[test]
    fn gpu_and_cpu_wavefront_achieve_exact_2layer_via_bridge_parity() {
        let nx = 32;
        let ny = 32;
        let layers = 2;
        let total = layers * ny * nx;
        let mut static_owner = vec![OWNER_FREE; total];
        // Build a solid wall across x = 16 on Top layer (layer 0), forcing a via hop to Bottom layer!
        for y in 0..ny {
            static_owner[y * nx + 16] = -2; // OWNER_HARD_BLOCK
        }
        let grid = RoutingGrid {
            nx,
            ny,
            layers,
            step_mm: 0.2,
            origin_nm: Point2::from_mm(0.0, 0.0),
            static_owner,
            via_blocked_owner: vec![OWNER_FREE; ny * nx],
            dyn_occ: vec![0; total],
            dyn_single_net: vec![OWNER_FREE; total],
            dyn_hw_um: vec![0; total],
            dyn_wide_occ: vec![0; total],
            dyn_sig_halo: vec![0; total],
            dyn_via_halo: vec![0; ny * nx],
            hist_cost: vec![0.0; total],
            net_to_dense: HashMap::new(),
            dense_to_net: Vec::new(),
        };

        let queries = vec![
            // Query 0: must drop via, cross x=16 on layer 1, and come back up to layer 0!
            GpuWaveQuery {
                start_x: 4,
                start_y: 16,
                start_layer: 0,
                goal_x: 28,
                goal_y: 16,
                goal_layer: 0,
                net_dense: 0,
                flags: 0,
            },
            // Query 1: top_only = 1 -> strictly blocked by wall at x=16 -> unreachable!
            GpuWaveQuery {
                start_x: 4,
                start_y: 16,
                start_layer: 0,
                goal_x: 28,
                goal_y: 16,
                goal_layer: 0,
                net_dense: 0,
                flags: 1,
            },
        ];

        let cpu_res = solve_wavefront_batch_cpu(&grid, &queries, 180, 16, 48, true);
        let (gpu_res, used_gpu) = solve_wavefront_batch_gpu(&grid, &queries, 180, 16, 48, true);

        assert!(cpu_res[0].reachable);
        assert!(!cpu_res[1].reachable);
        // Exact analytical cost: 24 horizontal steps * 10 + 2 vias * 180 = 240 + 360 = 600!
        assert_eq!(cpu_res[0].cost_x10, 600);
        assert_eq!(gpu_res[0].reachable, cpu_res[0].reachable);
        assert_eq!(gpu_res[0].cost_x10, cpu_res[0].cost_x10);
        assert_eq!(gpu_res[1].reachable, cpu_res[1].reachable);
        let path = gpu_res[0].path.as_ref().expect("valid reconstructed 2L path");
        assert!(path.iter().any(|p| p.layer == 1), "must hop to Bottom layer to cross wall");
        eprintln!(
            "  [gpu_wavefront parity] used_gpu={} adapter={:?} cost_x10={} path_len={}",
            used_gpu,
            gpu_wavefront_adapter_name(),
            gpu_res[0].cost_x10,
            path.len()
        );
    }
}
