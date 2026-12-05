use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

const PLACE_STEP_WGSL: &str = include_str!("shaders/place_step.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PlaceParams {
    pub pop_count: u32,
    pub comp_count: u32,
    pub board_w: f32,
    pub board_h: f32,

    pub edge_margin: f32,
    pub gap_mm: f32,
    pub step_size: f32,
    pub overlap_weight: f32,

    pub wire_weight: f32,
    pub edge_weight: f32,
    pub damping: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuCompState {
    pub x: f32,
    pub y: f32,
    pub hw: f32,
    pub hh: f32,

    pub vx: f32,
    pub vy: f32,
    /// bit 0: side (0=Top, 1=Bottom); bit 1: fixed; bits 2..4: edge_pref (1=Top, 2=Bot, 3=Any)
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuPlaceEdge {
    pub other_comp: u32,
    pub weight: f32,
    pub min_dist: f32,
    pub is_repel: u32,
}

/// Runs 64-population physics-aware placement evolution on GPU (`wgpu`) if available,
/// falling back seamlessly to Rayon CPU with identical physics equations.
#[allow(clippy::too_many_arguments)]
pub fn evolve_populations(
    initial_states: &[GpuCompState],
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
    pop_count: u32,
    comp_count: u32,
    board_w: f32,
    board_h: f32,
    edge_margin: f32,
    gap_mm: f32,
    iterations: u32,
    prefer_gpu: bool,
) -> (Vec<GpuCompState>, String) {
    if prefer_gpu {
        if let Ok((states, device_name)) = evolve_on_wgpu(
            initial_states,
            edge_offsets,
            edges,
            pop_count,
            comp_count,
            board_w,
            board_h,
            edge_margin,
            gap_mm,
            iterations,
        ) {
            return (states, format!("wgpu ({device_name})"));
        }
    }
    let states = evolve_on_cpu(
        initial_states,
        edge_offsets,
        edges,
        pop_count,
        comp_count,
        board_w,
        board_h,
        edge_margin,
        gap_mm,
        iterations,
    );
    (states, "CPU-SIMD (Rayon)".to_string())
}

#[allow(clippy::too_many_arguments)]
fn annealed_params(
    iter: u32,
    total_iters: u32,
    pop_count: u32,
    comp_count: u32,
    board_w: f32,
    board_h: f32,
    edge_margin: f32,
    gap_mm: f32,
) -> PlaceParams {
    let t = (iter as f32) / (total_iters.max(1) as f32);
    // Annealing schedule: wirelength dominates early; overlap separation ramps strongly in mid/late!
    // Scale step size smoothly for ultra-deep schedules (e.g. 26,000 iterations) to avoid late oscillation.
    let deep_damp = (260.0 / (total_iters.max(260) as f32)).powf(0.32).clamp(0.18, 1.0);
    let overlap_weight = 0.25 + 18.0 * t * t;
    let wire_weight = 1.6 * (1.0 - 0.55 * t);
    let step_size = 0.35 * deep_damp * (1.0 - 0.80 * t).max(0.05);
    let damping = 0.68 * (1.0 - 0.35 * t);
    PlaceParams {
        pop_count,
        comp_count,
        board_w,
        board_h,
        edge_margin,
        gap_mm,
        step_size,
        overlap_weight,
        wire_weight,
        edge_weight: 0.9,
        damping,
        _pad: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn evolve_on_wgpu(
    initial_states: &[GpuCompState],
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
    pop_count: u32,
    comp_count: u32,
    board_w: f32,
    board_h: f32,
    edge_margin: f32,
    gap_mm: f32,
    iterations: u32,
) -> Result<(Vec<GpuCompState>, String), String> {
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
            .ok_or("no GPU adapter")?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("autopcb-place-wgpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default().using_resolution(limits),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("place_step.wgsl"),
            source: wgpu::ShaderSource::Wgsl(PLACE_STEP_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("place_bgl"),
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
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("place_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("place_step"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("place_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("states_a"),
            contents: bytemuck::cast_slice(initial_states),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("states_b"),
            size: std::mem::size_of_val(initial_states) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let dummy_edge = [GpuPlaceEdge::zeroed()];
        let edge_slice = if edges.is_empty() { &dummy_edge } else { edges };
        let offsets_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("edge_offsets"),
            contents: bytemuck::cast_slice(edge_offsets),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let edges_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("edges"),
            contents: bytemuck::cast_slice(edge_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let total = pop_count * comp_count;
        let wg = total.div_ceil(64).max(1);

        // Adaptive annealing stages: fine 48-stage temperature schedule for ultra-deep runs (>= 4000 iters)
        let stages: u32 = if iterations >= 4000 {
            48
        } else if iterations >= 1000 {
            24
        } else {
            12
        };
        let iters_per_stage = iterations.div_ceil(stages).max(1);
        let total_dispatches = stages * iters_per_stage;
        let mut stage_bgs_ab = Vec::with_capacity(stages as usize);
        let mut stage_bgs_ba = Vec::with_capacity(stages as usize);
        for s in 0..stages {
            let p = annealed_params(
                s * iters_per_stage,
                total_dispatches,
                pop_count,
                comp_count,
                board_w,
                board_h,
                edge_margin,
                gap_mm,
            );
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("place_params"),
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg_ab = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_ab"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: offsets_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: edges_buf.as_entire_binding() },
                ],
            });
            let bg_ba = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_ba"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: offsets_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: edges_buf.as_entire_binding() },
                ],
            });
            stage_bgs_ab.push(bg_ab);
            stage_bgs_ba.push(bg_ba);
        }

        let byte_len = std::mem::size_of_val(initial_states) as u64;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("place_rb"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Submit in TDR-safe chunks (<= 250 dispatches per submission) so 26,000+ iterations
        // run smoothly on consumer Windows GPUs without ever triggering the 2s Vulkan TDR timeout!
        const CHUNK_ITERS: u32 = 250;
        let mut ping = true;
        let mut remaining_total = total_dispatches;
        let mut stage_idx = 0usize;
        let mut stage_rem = iters_per_stage;
        while remaining_total > 0 {
            let chunk_budget = remaining_total.min(CHUNK_ITERS);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("place_evo_encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("place_evo_chunk"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                let mut done_in_chunk = 0u32;
                while done_in_chunk < chunk_budget && stage_idx < stages as usize {
                    let take = (chunk_budget - done_in_chunk).min(stage_rem);
                    for _ in 0..take {
                        if ping {
                            pass.set_bind_group(0, &stage_bgs_ab[stage_idx], &[]);
                        } else {
                            pass.set_bind_group(0, &stage_bgs_ba[stage_idx], &[]);
                        }
                        pass.dispatch_workgroups(wg, 1, 1);
                        ping = !ping;
                    }
                    done_in_chunk += take;
                    stage_rem -= take;
                    if stage_rem == 0 {
                        stage_idx += 1;
                        stage_rem = iters_per_stage;
                    }
                }
            }
            remaining_total -= chunk_budget;
            if remaining_total == 0 {
                let final_buf = if ping { &buf_a } else { &buf_b };
                encoder.copy_buffer_to_buffer(final_buf, 0, &readback, 0, byte_len);
            }
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::Maintain::Wait);
        }

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("recv: {e}"))?
            .map_err(|e| format!("map: {e}"))?;
        let mapped = slice.get_mapped_range();
        let out = bytemuck::cast_slice::<u8, GpuCompState>(&mapped).to_vec();
        drop(mapped);
        readback.unmap();

        Ok((out, format!("{} ({:?})", info.name, info.backend)))
    })
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn evolve_on_cpu(
    initial_states: &[GpuCompState],
    edge_offsets: &[u32],
    edges: &[GpuPlaceEdge],
    pop_count: u32,
    comp_count: u32,
    board_w: f32,
    board_h: f32,
    edge_margin: f32,
    gap_mm: f32,
    iterations: u32,
) -> Vec<GpuCompState> {
    let mut cur = initial_states.to_vec();
    let mut next = cur.clone();
    let cc = comp_count as usize;

    for iter in 0..iterations {
        let p = annealed_params(
            iter,
            iterations,
            pop_count,
            comp_count,
            board_w,
            board_h,
            edge_margin,
            gap_mm,
        );

        next.par_chunks_mut(cc).enumerate().for_each(|(pop, out_pop)| {
            let in_pop = &cur[pop * cc..(pop + 1) * cc];
            for ci in 0..cc {
                let mut st = in_pop[ci];
                if (st.flags & 2) != 0 {
                    out_pop[ci] = st;
                    continue;
                }
                let my_side = st.flags & 1;
                let my_both = (st.flags & 32) != 0;
                let mut fx = 0.0f32;
                let mut fy = 0.0f32;

                for &edge in &edges[(edge_offsets[ci] as usize)..(edge_offsets[ci + 1] as usize)] {
                    let other = in_pop[edge.other_comp as usize];
                    let dx = other.x - st.x;
                    let dy = other.y - st.y;
                    let dist = (dx * dx + dy * dy + 0.04).sqrt();
                    if edge.is_repel == 0 {
                        let pull = p.wire_weight * edge.weight / dist.max(2.0);
                        fx += dx * pull;
                        fy += dy * pull;
                    } else if dist < edge.min_dist {
                        let push = edge.weight * (edge.min_dist - dist) / dist.max(0.5);
                        fx -= dx * push;
                        fy -= dy * push;
                    }
                }

                for (cj, other) in in_pop.iter().enumerate() {
                    let other_both = (other.flags & 32) != 0;
                    if cj == ci || (!my_both && !other_both && (other.flags & 1) != my_side) {
                        continue;
                    }
                    let dx = st.x - other.x;
                    let dy = st.y - other.y;
                    let ox = st.hw + other.hw + p.gap_mm - dx.abs();
                    let oy = st.hh + other.hh + p.gap_mm - dy.abs();
                    if ox > 0.0 && oy > 0.0 {
                        if ox < oy {
                            let sgn = if dx < 0.0 || (dx == 0.0 && ci < cj) { -1.0 } else { 1.0 };
                            fx += sgn * ox * p.overlap_weight;
                        } else {
                            let sgn = if dy < 0.0 || (dy == 0.0 && ci < cj) { -1.0 } else { 1.0 };
                            fy += sgn * oy * p.overlap_weight;
                        }
                    }
                }

                let edge_pref = (st.flags >> 2) & 7;
                let min_x = p.edge_margin + st.hw;
                let max_x = (p.board_w - p.edge_margin - st.hw).max(min_x);
                let min_y = p.edge_margin + st.hh;
                let max_y = (p.board_h - p.edge_margin - st.hh).max(min_y);

                if edge_pref == 1 {
                    fy += (max_y - st.y) * p.edge_weight * 2.5;
                } else if edge_pref == 2 {
                    fy += (min_y - st.y) * p.edge_weight * 2.0;
                } else if edge_pref == 3 {
                    let dl = st.x - min_x;
                    let dr = max_x - st.x;
                    let db = st.y - min_y;
                    let dt = max_y - st.y;
                    let dm = dl.min(dr).min(db).min(dt);
                    if (dm - dl).abs() < 1e-5 { fx -= dl * p.edge_weight; }
                    else if (dm - dr).abs() < 1e-5 { fx += dr * p.edge_weight; }
                    else if (dm - db).abs() < 1e-5 { fy -= db * p.edge_weight; }
                    else { fy += dt * p.edge_weight; }
                }

                let f_mag = (fx * fx + fy * fy).sqrt();
                if f_mag > 15.0 {
                    fx *= 15.0 / f_mag;
                    fy *= 15.0 / f_mag;
                }
                st.vx = st.vx * p.damping + fx * p.step_size;
                st.vy = st.vy * p.damping + fy * p.step_size;
                let v_mag = (st.vx * st.vx + st.vy * st.vy).sqrt();
                if v_mag > 4.0 {
                    st.vx *= 4.0 / v_mag;
                    st.vy *= 4.0 / v_mag;
                }
                st.x = (st.x + st.vx).clamp(min_x, max_x);
                st.y = (st.y + st.vy).clamp(min_y, max_y);
                out_pop[ci] = st;
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}
