use autopcb_backend_cpu::thermal::{
    build_electrical_stencil, build_multigrid_hierarchy, build_thermal_mesh, build_thermal_stencil,
    compute_joule_heat, solve_electrical_pcg, StencilLevel,
};
use autopcb_compute::{
    ComputeError, GridField2D, PackedBoardData, ThermalIrDropConfig, ThermalIrDropResult,
};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const THERMAL_SMOOTH_WGSL: &str = include_str!("shaders/thermal_smooth.wgsl");
const THERMAL_RESTRICT_WGSL: &str = include_str!("shaders/thermal_restrict.wgsl");
const THERMAL_PROLONG_WGSL: &str = include_str!("shaders/thermal_prolong.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SmoothParams {
    nx: u32,
    ny: u32,
    layers: u32,
    parity: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TransferParams {
    fine_nx: u32,
    fine_ny: u32,
    coarse_nx: u32,
    coarse_ny: u32,
    layers: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Precompiled WGSL compute pipelines for 2.5D Thermal Geometric Multigrid V-Cycle.
#[derive(Debug)]
pub struct ThermalGpuPipelines {
    smooth_bgl: wgpu::BindGroupLayout,
    pipe_smooth: wgpu::ComputePipeline,
    restrict_bgl: wgpu::BindGroupLayout,
    pipe_restrict: wgpu::ComputePipeline,
    prolong_bgl: wgpu::BindGroupLayout,
    pipe_prolong: wgpu::ComputePipeline,
    pipe_zero: wgpu::ComputePipeline,
}

impl ThermalGpuPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let smooth_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal_smooth.wgsl"),
            source: wgpu::ShaderSource::Wgsl(THERMAL_SMOOTH_WGSL.into()),
        });
        let restrict_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal_restrict.wgsl"),
            source: wgpu::ShaderSource::Wgsl(THERMAL_RESTRICT_WGSL.into()),
        });
        let prolong_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal_prolong.wgsl"),
            source: wgpu::ShaderSource::Wgsl(THERMAL_PROLONG_WGSL.into()),
        });

        let smooth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal_smooth_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
            ],
        });
        let smooth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal_smooth_pl"),
            bind_group_layouts: &[&smooth_bgl],
            push_constant_ranges: &[],
        });
        let pipe_smooth = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rbgs_smooth"),
            layout: Some(&smooth_pl),
            module: &smooth_mod,
            entry_point: Some("rbgs_smooth"),
            compilation_options: Default::default(),
            cache: None,
        });

        let restrict_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal_restrict_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, false),
            ],
        });
        let restrict_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal_restrict_pl"),
            bind_group_layouts: &[&restrict_bgl],
            push_constant_ranges: &[],
        });
        let pipe_restrict = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("restrict_residual"),
            layout: Some(&restrict_pl),
            module: &restrict_mod,
            entry_point: Some("restrict_residual"),
            compilation_options: Default::default(),
            cache: None,
        });

        let prolong_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal_prolong_bgl"),
            entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        });
        let prolong_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal_prolong_pl"),
            bind_group_layouts: &[&prolong_bgl],
            push_constant_ranges: &[],
        });
        let pipe_prolong = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("prolongate_add"),
            layout: Some(&prolong_pl),
            module: &prolong_mod,
            entry_point: Some("prolongate_add"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipe_zero = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zero_field"),
            layout: Some(&prolong_pl),
            module: &prolong_mod,
            entry_point: Some("zero_field"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            smooth_bgl,
            pipe_smooth,
            restrict_bgl,
            pipe_restrict,
            prolong_bgl,
            pipe_prolong,
            pipe_zero,
        }
    }
}

struct GpuMgLevel {
    cell_count: u32,
    kx: wgpu::Buffer,
    ky: wgpu::Buffer,
    kz: wgpu::Buffer,
    g_extra: wgpu::Buffer,
    rhs: wgpu::Buffer,
    x: wgpu::Buffer,
    bg_smooth_red: wgpu::BindGroup,
    bg_smooth_black: wgpu::BindGroup,
    bg_zero_x: wgpu::BindGroup,
}

struct GpuMgTransfer {
    coarse_cells: u32,
    fine_cells: u32,
    bg_restrict: wgpu::BindGroup,
    bg_prolong: wgpu::BindGroup,
}

fn upload_f32_storage(
    device: &wgpu::Device,
    label: &str,
    data: &[f32],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let fallback = [0.0f32];
    let slice = if data.is_empty() { &fallback } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
    })
}

fn build_gpu_mg_hierarchy(
    device: &wgpu::Device,
    pipes: &ThermalGpuPipelines,
    levels: &[StencilLevel],
) -> (Vec<GpuMgLevel>, Vec<GpuMgTransfer>) {
    let mut gpu_levels = Vec::with_capacity(levels.len());
    for (idx, lvl) in levels.iter().enumerate() {
        let cell_count = lvl.cell_count() as u32;
        let kx = upload_f32_storage(device, "mg_kx", &lvl.kx, wgpu::BufferUsages::empty());
        let ky = upload_f32_storage(device, "mg_ky", &lvl.ky, wgpu::BufferUsages::empty());
        let kz = upload_f32_storage(device, "mg_kz", &lvl.kz, wgpu::BufferUsages::empty());
        let g_extra = upload_f32_storage(
            device,
            "mg_g_extra",
            &lvl.g_diag_extra,
            wgpu::BufferUsages::empty(),
        );
        let rhs_usage = if idx == 0 {
            wgpu::BufferUsages::COPY_DST
        } else {
            wgpu::BufferUsages::empty()
        };
        let x_usage = if idx == 0 {
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST
        } else {
            wgpu::BufferUsages::empty()
        };
        let rhs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mg_rhs"),
            size: (cell_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | rhs_usage,
            mapped_at_creation: false,
        });
        let x = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mg_x"),
            size: (cell_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | x_usage,
            mapped_at_creation: false,
        });

        let p_red = SmoothParams {
            nx: lvl.nx as u32,
            ny: lvl.ny as u32,
            layers: lvl.layers as u32,
            parity: 0,
        };
        let p_blk = SmoothParams { parity: 1, ..p_red };
        let u_red = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mg_smooth_red"),
            contents: bytemuck::bytes_of(&p_red),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let u_blk = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mg_smooth_blk"),
            contents: bytemuck::bytes_of(&p_blk),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let make_smooth_bg = |u: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mg_smooth_bg"),
                layout: &pipes.smooth_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: kx.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ky.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: kz.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: g_extra.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: rhs.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: x.as_entire_binding() },
                ],
            })
        };

        let bg_smooth_red = make_smooth_bg(&u_red);
        let bg_smooth_black = make_smooth_bg(&u_blk);

        // Zero-fill bind group for `x` (binding 1 unused by `zero_field`, bound to `rhs`).
        let z_params = TransferParams {
            fine_nx: lvl.nx as u32,
            fine_ny: lvl.ny as u32,
            coarse_nx: lvl.nx as u32,
            coarse_ny: lvl.ny as u32,
            layers: lvl.layers as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let u_zero = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mg_zero_params"),
            contents: bytemuck::bytes_of(&z_params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_zero_x = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mg_zero_bg"),
            layout: &pipes.prolong_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_zero.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: rhs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x.as_entire_binding() },
            ],
        });

        gpu_levels.push(GpuMgLevel {
            cell_count,
            kx,
            ky,
            kz,
            g_extra,
            rhs,
            x,
            bg_smooth_red,
            bg_smooth_black,
            bg_zero_x,
        });
    }

    let mut transfers = Vec::with_capacity(levels.len().saturating_sub(1));
    for i in 0..levels.len().saturating_sub(1) {
        let f = &levels[i];
        let c = &levels[i + 1];
        let tp = TransferParams {
            fine_nx: f.nx as u32,
            fine_ny: f.ny as u32,
            coarse_nx: c.nx as u32,
            coarse_ny: c.ny as u32,
            layers: f.layers as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let u_tp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mg_transfer_params"),
            contents: bytemuck::bytes_of(&tp),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg_restrict = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mg_restrict_bg"),
            layout: &pipes.restrict_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_tp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gpu_levels[i].kx.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gpu_levels[i].ky.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gpu_levels[i].kz.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: gpu_levels[i].g_extra.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: gpu_levels[i].rhs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: gpu_levels[i].x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: gpu_levels[i + 1].rhs.as_entire_binding() },
            ],
        });

        let bg_prolong = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mg_prolong_bg"),
            layout: &pipes.prolong_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_tp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gpu_levels[i + 1].x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: gpu_levels[i].x.as_entire_binding() },
            ],
        });

        transfers.push(GpuMgTransfer {
            coarse_cells: gpu_levels[i + 1].cell_count,
            fine_cells: gpu_levels[i].cell_count,
            bg_restrict,
            bg_prolong,
        });
    }

    (gpu_levels, transfers)
}

fn encode_smooth<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    pipes: &'a ThermalGpuPipelines,
    lvl: &'a GpuMgLevel,
    sweeps: u32,
) {
    let wg = lvl.cell_count.div_ceil(64).max(1);
    pass.set_pipeline(&pipes.pipe_smooth);
    for _ in 0..sweeps {
        pass.set_bind_group(0, &lvl.bg_smooth_red, &[]);
        pass.dispatch_workgroups(wg, 1, 1);
        pass.set_bind_group(0, &lvl.bg_smooth_black, &[]);
        pass.dispatch_workgroups(wg, 1, 1);
    }
}

fn encode_v_cycle<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    pipes: &'a ThermalGpuPipelines,
    levels: &'a [GpuMgLevel],
    transfers: &'a [GpuMgTransfer],
    lvl: usize,
) {
    if lvl + 1 == levels.len() {
        encode_smooth(pass, pipes, &levels[lvl], 60);
        return;
    }

    // Pre-smooth
    encode_smooth(pass, pipes, &levels[lvl], 3);

    // Restrict residual to coarse level
    let tr = &transfers[lvl];
    pass.set_pipeline(&pipes.pipe_restrict);
    pass.set_bind_group(0, &tr.bg_restrict, &[]);
    pass.dispatch_workgroups(tr.coarse_cells.div_ceil(64).max(1), 1, 1);

    // Zero coarse error guess on GPU
    pass.set_pipeline(&pipes.pipe_zero);
    pass.set_bind_group(0, &levels[lvl + 1].bg_zero_x, &[]);
    pass.dispatch_workgroups(tr.coarse_cells.div_ceil(64).max(1), 1, 1);

    // Recurse
    encode_v_cycle(pass, pipes, levels, transfers, lvl + 1);

    // Prolongate & add coarse correction
    pass.set_pipeline(&pipes.pipe_prolong);
    pass.set_bind_group(0, &tr.bg_prolong, &[]);
    pass.dispatch_workgroups(tr.fine_cells.div_ceil(64).max(1), 1, 1);

    // Post-smooth
    encode_smooth(pass, pipes, &levels[lvl], 3);
}

/// Runs bidirectional coupled 2.5D DC IR-Drop + GPU 5-Level Multigrid V-Cycle Thermal FVM.
pub fn solve_wgpu_thermal_irdrop(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipes: &ThermalGpuPipelines,
    data: &PackedBoardData,
    config: &ThermalIrDropConfig,
) -> Result<ThermalIrDropResult, ComputeError> {
    let mesh = build_thermal_mesh(data, config)?;
    let n = mesh.cell_count();

    let thermal_fine = build_thermal_stencil(&mesh, config.convection_h_w_m2k);
    let thermal_levels = build_multigrid_hierarchy(thermal_fine, 5);
    let (gpu_levels, gpu_transfers) = build_gpu_mg_hierarchy(device, pipes, &thermal_levels);

    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("thermal_rb"),
        size: (n as u64) * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut theta_c = vec![0.0f32; n];
    let mut u_v = vec![0.0f32; n];
    let mut total_joule_w = 0.0f32;

    let has_elec = !config.excitations.is_empty();
    let max_outer = if has_elec {
        config.max_outer_iters.max(1)
    } else {
        1
    };
    let mut outer_done = 0u32;

    for outer in 0..max_outer {
        outer_done = outer + 1;

        let p_joule = if has_elec {
            let elec_stencil = build_electrical_stencil(
                &mesh,
                &theta_c,
                config.ambient_temp_c,
                config.copper_temp_coeff,
            );
            solve_electrical_pcg(
                &elec_stencil,
                &mesh.dirichlet_mask,
                &mesh.dirichlet_u,
                &mesh.current_inj,
                &mut u_v,
                config.residual_tol,
            );
            let (pj, jw) = compute_joule_heat(&elec_stencil, &u_v);
            total_joule_w = jw;
            pj
        } else {
            vec![0.0f32; n]
        };

        let mut rhs_thermal = vec![0.0f32; n];
        for i in 0..n {
            rhs_thermal[i] = p_joule[i] + mesh.comp_power_w[i];
        }

        // Upload thermal RHS & warm-start temperature rise to Level 0, then execute all 24 V-Cycles on GPU in 1 submission!
        queue.write_buffer(&gpu_levels[0].rhs, 0, bytemuck::cast_slice(&rhs_thermal));
        if outer == 0 {
            queue.write_buffer(&gpu_levels[0].x, 0, bytemuck::cast_slice(&theta_c));
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("thermal_mg_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("thermal_mg_24_vcycles"),
                timestamp_writes: None,
            });
            for _ in 0..24 {
                encode_v_cycle(&mut pass, pipes, &gpu_levels, &gpu_transfers, 0);
            }
        }
        encoder.copy_buffer_to_buffer(&gpu_levels[0].x, 0, &readback_buf, 0, (n as u64) * 4);
        queue.submit(Some(encoder.finish()));

        let prev_max_theta = theta_c.iter().copied().fold(0.0f32, f32::max);
        theta_c = read_f32_vec_blocking(device, &readback_buf, n)?;
        let new_max_theta = theta_c.iter().copied().fold(0.0f32, f32::max);

        if outer > 0 && (new_max_theta - prev_max_theta).abs() < 0.02 {
            break;
        }
    }

    let mut max_temp_c = config.ambient_temp_c;
    let mut temp_values = vec![0.0f32; n];
    let mut volt_values = vec![0.0f32; n];
    let mut min_u = 0.0f32;
    let mut max_u = 0.0f32;
    let mut total_conv_w = 0.0f64;

    for i in 0..n {
        let t = config.ambient_temp_c + theta_c[i];
        temp_values[i] = t;
        if t > max_temp_c {
            max_temp_c = t;
        }
        total_conv_w += (thermal_levels[0].g_diag_extra[i] as f64) * (theta_c[i] as f64);

        if mesh.cu_frac[i] > 1e-4
            && (mesh.active_elec_net == 0 || mesh.cell_net[i] == mesh.active_elec_net)
        {
            let ui = u_v[i];
            volt_values[i] = mesh.v_ref + ui;
            if ui < min_u {
                min_u = ui;
            }
            if ui > max_u {
                max_u = ui;
            }
        }
    }

    let max_ir_drop_mv = if has_elec {
        (max_u - min_u) * 1000.0
    } else {
        0.0
    };

    Ok(ThermalIrDropResult {
        temp_field_c: GridField2D {
            origin: mesh.origin,
            step_nm: mesh.step_nm,
            nx: mesh.nx as u32,
            ny: mesh.ny as u32,
            layers: mesh.layers as u8,
            values: temp_values,
        },
        voltage_field_v: GridField2D {
            origin: mesh.origin,
            step_nm: mesh.step_nm,
            nx: mesh.nx as u32,
            ny: mesh.ny as u32,
            layers: mesh.layers as u8,
            values: volt_values,
        },
        max_temp_c,
        max_ir_drop_mv,
        total_joule_power_w: total_joule_w,
        total_convected_power_w: total_conv_w as f32,
        outer_iterations: outer_done,
    })
}

fn read_f32_vec_blocking(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<f32>, ComputeError> {
    let slice = buf.slice(..(count as u64) * 4);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| ComputeError::GpuExecution(format!("thermal map channel error: {e}")))?
        .map_err(|e| ComputeError::GpuExecution(format!("thermal map error: {e}")))?;
    let mapped = slice.get_mapped_range();
    let vec = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    buf.unmap();
    Ok(vec)
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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
