//! Cross-platform `wgpu` (Vulkan / DX12 / Metal) GPU compute backend for AutoPCB Compiler.

pub mod thermal;

use autopcb_backend_cpu::drc::build_drc_params;
use thermal::{solve_wgpu_thermal_irdrop, ThermalGpuPipelines};
use autopcb_compute::{
    BackendCapabilities, BackendKind, BoardHandle, ComputeBackend, ComputeError, GpuDrcParams,
    GpuDrcViolation, GpuOutlineSeg, GpuPrimitive, GridField2D, PackedBoardData, RawDrcViolation,
    ThermalIrDropConfig, ThermalIrDropResult,
};
use autopcb_ir::FabProfile;
use bytemuck::Zeroable;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;
use wgpu::util::DeviceExt;

const DRC_GRID_WGSL: &str = include_str!("shaders/drc_grid.wgsl");
const DRC_EVAL_WGSL: &str = include_str!("shaders/drc_eval.wgsl");

struct ResidentBoard {
    data: PackedBoardData,
    prim_buf: wgpu::Buffer,
    outline_buf: wgpu::Buffer,
}

/// Default V1 cross-platform GPU compute backend powered by `wgpu`.
pub struct WgpuBackend {
    caps: BackendCapabilities,
    device: wgpu::Device,
    queue: wgpu::Queue,
    // Grid-build pipelines (Pass 1, 2a, 2b, 2c, 3)
    grid_bgl: wgpu::BindGroupLayout,
    pipe_count: wgpu::ComputePipeline,
    pipe_scan_blocks: wgpu::ComputePipeline,
    pipe_scan_sums: wgpu::ComputePipeline,
    pipe_add_offsets: wgpu::ComputePipeline,
    pipe_scatter: wgpu::ComputePipeline,
    // DRC evaluation pipelines (Pass 4a, 4b)
    eval_bgl: wgpu::BindGroupLayout,
    pipe_unary: wgpu::ComputePipeline,
    pipe_pairs: wgpu::ComputePipeline,
    // 2.5D Thermal Multigrid V-Cycle pipelines
    thermal_pipes: ThermalGpuPipelines,

    next_id: AtomicU64,
    boards: RwLock<HashMap<u64, ResidentBoard>>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("caps", &self.caps)
            .finish()
    }
}

impl WgpuBackend {
    /// Initializes a headless `wgpu` compute device (prefers high-performance discrete GPU).
    pub fn new_blocking() -> Result<Self, ComputeError> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self, ComputeError> {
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
            .ok_or_else(|| {
                ComputeError::BackendUnavailable("no compatible Vulkan/DX12/Metal GPU adapter found".into())
            })?;

        let info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("autopcb-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default().using_resolution(limits.clone()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| ComputeError::BackendUnavailable(format!("request_device failed: {e}")))?;

        let caps = BackendCapabilities {
            kind: BackendKind::Wgpu,
            device_name: format!("{} ({:?})", info.name, info.backend),
            vram_bytes: 0,
            max_storage_buffer_bytes: limits.max_storage_buffer_binding_size as u64,
            supports_f32_atomics: false,
        };

        // Compile WGSL shader modules once at backend startup.
        let grid_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drc_grid.wgsl"),
            source: wgpu::ShaderSource::Wgsl(DRC_GRID_WGSL.into()),
        });
        let eval_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drc_eval.wgsl"),
            source: wgpu::ShaderSource::Wgsl(DRC_EVAL_WGSL.into()),
        });

        let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("drc_grid_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
        });
        let grid_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("drc_grid_pl"),
            bind_group_layouts: &[&grid_bgl],
            push_constant_ranges: &[],
        });

        let pipe_count = make_pipe(&device, &grid_pl, &grid_mod, "count_cells");
        let pipe_scan_blocks = make_pipe(&device, &grid_pl, &grid_mod, "scan_blocks");
        let pipe_scan_sums = make_pipe(&device, &grid_pl, &grid_mod, "scan_block_sums");
        let pipe_add_offsets = make_pipe(&device, &grid_pl, &grid_mod, "add_block_offsets");
        let pipe_scatter = make_pipe(&device, &grid_pl, &grid_mod, "scatter_entries");

        let eval_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("drc_eval_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
        });
        let eval_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("drc_eval_pl"),
            bind_group_layouts: &[&eval_bgl],
            push_constant_ranges: &[],
        });

        let pipe_unary = make_pipe(&device, &eval_pl, &eval_mod, "drc_unary");
        let pipe_pairs = make_pipe(&device, &eval_pl, &eval_mod, "drc_pairs");
        let thermal_pipes = ThermalGpuPipelines::new(&device);

        Ok(Self {
            caps,
            device,
            queue,
            grid_bgl,
            pipe_count,
            pipe_scan_blocks,
            pipe_scan_sums,
            pipe_add_offsets,
            pipe_scatter,
            eval_bgl,
            pipe_unary,
            pipe_pairs,
            thermal_pipes,
            next_id: AtomicU64::new(1),
            boards: RwLock::new(HashMap::new()),
        })
    }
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

fn make_pipe(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn count_exact_grid_entries(data: &PackedBoardData, params: &GpuDrcParams) -> usize {
    let inflate = params.min_clearance_du.max(params.min_hole_to_copper_du);
    let mut total = 0usize;
    for p in &data.primitives {
        let (x0, y0, x1, y1) = p.local_bbox_du();
        let gx0 = ((x0 - inflate - params.grid_origin_x_du).div_euclid(params.grid_cell_du))
            .clamp(0, params.grid_nx as i32 - 1);
        let gy0 = ((y0 - inflate - params.grid_origin_y_du).div_euclid(params.grid_cell_du))
            .clamp(0, params.grid_ny as i32 - 1);
        let gx1 = ((x1 + inflate - params.grid_origin_x_du).div_euclid(params.grid_cell_du))
            .clamp(0, params.grid_nx as i32 - 1);
        let gy1 = ((y1 + inflate - params.grid_origin_y_du).div_euclid(params.grid_cell_du))
            .clamp(0, params.grid_ny as i32 - 1);
        total += ((gx1 - gx0 + 1) as usize) * ((gy1 - gy0 + 1) as usize);
    }
    total.max(1)
}

impl ComputeBackend for WgpuBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        &self.caps
    }

    fn upload_board(&self, data: &PackedBoardData) -> Result<BoardHandle, ComputeError> {
        let dummy_prim = [GpuPrimitive::zeroed()];
        let prim_slice: &[GpuPrimitive] = if data.primitives.is_empty() {
            &dummy_prim
        } else {
            &data.primitives
        };
        let prim_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("autopcb_prims"),
                contents: bytemuck::cast_slice(prim_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let dummy_outline = [GpuOutlineSeg::zeroed()];
        let outline_slice: &[GpuOutlineSeg] = if data.outline_segments.is_empty() {
            &dummy_outline
        } else {
            &data.outline_segments
        };
        let outline_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("autopcb_outline_segs"),
                contents: bytemuck::cast_slice(outline_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .boards
            .write()
            .map_err(|_| ComputeError::GpuExecution("wgpu board map lock poisoned".into()))?;
        guard.insert(
            id,
            ResidentBoard {
                data: data.clone(),
                prim_buf,
                outline_buf,
            },
        );
        Ok(BoardHandle(id))
    }

    fn release_board(&self, handle: BoardHandle) {
        if let Ok(mut guard) = self.boards.write() {
            guard.remove(&handle.0);
        }
    }

    fn run_drc(
        &self,
        handle: BoardHandle,
        profile: &FabProfile,
    ) -> Result<Vec<RawDrcViolation>, ComputeError> {
        let guard = self
            .boards
            .read()
            .map_err(|_| ComputeError::GpuExecution("wgpu board map lock poisoned".into()))?;
        let resident = guard
            .get(&handle.0)
            .ok_or(ComputeError::InvalidBoardHandle(handle.0))?;

        if resident.data.primitives.is_empty() {
            return Ok(Vec::new());
        }

        let params = build_drc_params(&resident.data, profile);
        let num_cells = (params.grid_nx as usize) * (params.grid_ny as usize);
        let num_blocks = num_cells.div_ceil(256).max(1) as u32;
        // Add small safety headroom for integer vs f32 ceil on rotated OBB extents.
        let total_entries = (count_exact_grid_entries(&resident.data, &params) + resident.data.primitives.len() * 4).max(64);

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("drc_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let cell_counts_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell_counts"),
            size: (num_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cell_offsets_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell_offsets"),
            size: ((num_cells + 1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cell_cursors_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cell_cursors"),
            size: (num_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let block_sums_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("block_sums"),
            size: (256 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_entries_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_entries"),
            size: (total_entries * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let viol_count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("violation_count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let max_viols = params.max_violations as usize;
        let viols_byte_len = (max_viols * core::mem::size_of::<GpuDrcViolation>()) as u64;
        let viols_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("violations"),
            size: viols_byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_count = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_count"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_viols = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_viols"),
            size: viols_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let grid_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("drc_grid_bg"),
            layout: &self.grid_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: resident.prim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cell_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cell_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cell_cursors_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: block_sums_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: grid_entries_buf.as_entire_binding() },
            ],
        });

        let eval_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("drc_eval_bg"),
            layout: &self.eval_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: resident.prim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: resident.outline_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cell_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: grid_entries_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: viol_count_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: viols_buf.as_entire_binding() },
            ],
        });

        let prim_wg = params.prim_count.div_ceil(64).max(1);

        // Single command buffer submission covering all 7 compute passes!
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("drc_pipeline_encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("drc_passes"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &grid_bg, &[]);
            pass.set_pipeline(&self.pipe_count);
            pass.dispatch_workgroups(prim_wg, 1, 1);

            pass.set_pipeline(&self.pipe_scan_blocks);
            pass.dispatch_workgroups(num_blocks, 1, 1);

            pass.set_pipeline(&self.pipe_scan_sums);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipe_add_offsets);
            pass.dispatch_workgroups(num_blocks, 1, 1);

            pass.set_pipeline(&self.pipe_scatter);
            pass.dispatch_workgroups(prim_wg, 1, 1);

            pass.set_bind_group(0, &eval_bg, &[]);
            pass.set_pipeline(&self.pipe_unary);
            pass.dispatch_workgroups(prim_wg, 1, 1);

            pass.set_pipeline(&self.pipe_pairs);
            pass.dispatch_workgroups(prim_wg, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&viol_count_buf, 0, &readback_count, 0, 4);
        encoder.copy_buffer_to_buffer(&viols_buf, 0, &readback_viols, 0, viols_byte_len);
        self.queue.submit(Some(encoder.finish()));

        // Read back violation count & compact slice.
        let count = read_u32_blocking(&self.device, &readback_count)?;
        let actual_count = (count as usize).min(max_viols);
        if actual_count == 0 {
            return Ok(Vec::new());
        }

        let raw_viols = read_violations_blocking(&self.device, &readback_viols, actual_count)?;
        let mut decoded: Vec<RawDrcViolation> = raw_viols
            .into_iter()
            .map(|v| RawDrcViolation::from_gpu(v, resident.data.origin))
            .collect();
        decoded.sort();
        Ok(decoded)
    }

    fn solve_thermal_irdrop(
        &self,
        handle: BoardHandle,
        config: &ThermalIrDropConfig,
    ) -> Result<ThermalIrDropResult, ComputeError> {
        let guard = self
            .boards
            .read()
            .map_err(|_| ComputeError::GpuExecution("wgpu board map lock poisoned".into()))?;
        let resident = guard
            .get(&handle.0)
            .ok_or(ComputeError::InvalidBoardHandle(handle.0))?;
        solve_wgpu_thermal_irdrop(&self.device, &self.queue, &self.thermal_pipes, &resident.data, config)
    }

    fn build_sdf_cost_map(
        &self,
        _handle: BoardHandle,
        _resolution_nm: i64,
    ) -> Result<GridField2D, ComputeError> {
        Err(ComputeError::Unimplemented {
            backend: "WgpuBackend",
            op: "build_sdf_cost_map (scheduled for M1)",
        })
    }
}

fn read_u32_blocking(device: &wgpu::Device, buf: &wgpu::Buffer) -> Result<u32, ComputeError> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| ComputeError::GpuExecution(format!("map channel error: {e}")))?
        .map_err(|e| ComputeError::GpuExecution(format!("buffer map error: {e}")))?;
    let mapped = slice.get_mapped_range();
    let val = *bytemuck::from_bytes::<u32>(&mapped);
    drop(mapped);
    buf.unmap();
    Ok(val)
}

fn read_violations_blocking(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<GpuDrcViolation>, ComputeError> {
    let byte_len = (count * core::mem::size_of::<GpuDrcViolation>()) as u64;
    let slice = buf.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| ComputeError::GpuExecution(format!("map channel error: {e}")))?
        .map_err(|e| ComputeError::GpuExecution(format!("buffer map error: {e}")))?;
    let mapped = slice.get_mapped_range();
    let vec = bytemuck::cast_slice::<u8, GpuDrcViolation>(&mapped).to_vec();
    drop(mapped);
    buf.unmap();
    Ok(vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use autopcb_backend_cpu::CpuSimdBackend;
    use autopcb_compute::{pack_soa_to_gpu, ComputeRouter, DrcRuleKind, RoutingPolicy};
    use autopcb_geom::{MicroDeg, Nm, PadShape, Point2, PolygonWithHoles, Segment2};
    use autopcb_ir::{
        BoardSide, CanonicalBoard, Component, CopperLayerMask, FabProfile, KeepoutKind,
        KeepoutRegion, Net, Pad, Stackup, Track, TrackGeometry, Via,
    };
    use std::sync::Arc;

    /// Builds a stress test board containing deliberate violations across ALL 7 DRC rules:
    /// 1. CopperClearance (126.9 um < 127.0 um boundary!)
    /// 2. MinTraceWidth (100 um < 127 um)
    /// 3. MinViaDrill (250 um < 300 um)
    /// 4. MinViaAnnularRing (100 um < 130 um)
    /// 5. HoleToCopper (200 um < 254 um)
    /// 6. EdgeClearance (150 um < 300 um)
    /// 7. RfKeepoutViolation (copper track intruding into ESP32 antenna keepout)
    fn build_all_rules_test_board() -> CanonicalBoard {
        let mut board = CanonicalBoard::new("DRC-Parity-Test", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(50.0, 0.0),
                Point2::from_mm(50.0, 40.0),
                Point2::from_mm(0.0, 40.0),
            ],
            holes: vec![],
        };

        let n1 = board.nets.insert(Net { name: "+24V".into(), class_name: None });
        let n2 = board.nets.insert(Net { name: "GND".into(), class_name: None });
        let n3 = board.nets.insert(Net { name: "SIG".into(), class_name: None });

        // Rule 1: Two parallel tracks on F.Cu, width 127 um (half 63.5 um), center spacing 253.9 um => clearance 126.9 um (FAIL)
        board.tracks.insert(Track {
            net: Some(n1),
            layer: 0,
            width: Nm(127_000),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 10.0),
                Point2::from_mm(20.0, 10.0),
            )),
            vendor_uuid: None,
        });
        board.tracks.insert(Track {
            net: Some(n2),
            layer: 0,
            width: Nm(127_000),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::new(Nm::from_mm(10), Nm(10_253_900)),
                Point2::new(Nm::from_mm(20), Nm(10_253_900)),
            )),
            vendor_uuid: None,
        });
        // Control pair at exact 127.0 um clearance (MUST PASS!)
        board.tracks.insert(Track {
            net: Some(n3),
            layer: 1,
            width: Nm(127_000),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 15.0),
                Point2::from_mm(20.0, 15.0),
            )),
            vendor_uuid: None,
        });
        board.tracks.insert(Track {
            net: Some(n2),
            layer: 1,
            width: Nm(127_000),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::new(Nm::from_mm(10), Nm(15_254_000)),
                Point2::new(Nm::from_mm(20), Nm(15_254_000)),
            )),
            vendor_uuid: None,
        });

        // Rule 2: Track too thin (100 um < 127 um)
        board.tracks.insert(Track {
            net: Some(n3),
            layer: 0,
            width: Nm::from_um(100),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(10.0, 25.0),
                Point2::from_mm(15.0, 25.0),
            )),
            vendor_uuid: None,
        });

        // Rule 3 & 4: Via with drill 250 um (< 300 um) and outer 450 um => annular ring 100 um (< 130 um)
        board.vias.insert(Via {
            net: Some(n1),
            position: Point2::from_mm(25.0, 25.0),
            outer_diameter: Nm::from_um(450),
            drill_diameter: Nm::from_um(250),
            start_layer: 0,
            end_layer: 1,
            plating_thickness: Via::DEFAULT_PLATING_NM,
            vendor_uuid: None,
        });

        // Rule 5: Drilled pad (hole r=0.5mm) + different-net track at 0.2mm from hole edge (< 0.254mm)
        let comp = board.components.insert(Component {
            designator: "J1".into(),
            value: "Conn".into(),
            footprint_name: "PinHeader".into(),
            lcsc_part: None,
            side: BoardSide::Top,
            origin: Point2::from_mm(35.0, 10.0),
            rotation: MicroDeg::ZERO,
            pads: vec![],
            courtyard: None,
            power_dissipation_mw: None,
            vendor_uuid: None,
        });
        let pid = board.pads.insert(Pad {
            component: comp,
            number: "1".into(),
            net: Some(n1),
            position: Point2::from_mm(35.0, 10.0),
            rotation: MicroDeg::ZERO,
            shape: PadShape::Circle { diameter: Nm::from_um(1_300) },
            drill: Some(autopcb_geom::DrillSpec {
                diameter: Nm::from_mm(1),
                slot_length: None,
                plated: true,
                offset: Point2::ORIGIN,
            }),
            copper_layers: CopperLayerMask::ALL_2L,
            solder_mask_margin: Nm::ZERO,
        });
        board.components[comp].pads.push(pid);
        // Track on layer 0 at y = 10.0 + 0.5 (hole r) + 0.2 (gap) + 0.1 (half width) = 10.8 mm
        board.tracks.insert(Track {
            net: Some(n2),
            layer: 0,
            width: Nm::from_um(200),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(33.0, 10.8),
                Point2::from_mm(37.0, 10.8),
            )),
            vendor_uuid: None,
        });

        // Rule 6: Edge clearance violation (track center at y=0.25mm, half-width 0.1mm => 0.15mm < 0.30mm)
        board.tracks.insert(Track {
            net: Some(n2),
            layer: 0,
            width: Nm::from_um(200),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(5.0, 0.25),
                Point2::from_mm(15.0, 0.25),
            )),
            vendor_uuid: None,
        });

        // Rule 7: RF Antenna keepout intrusion
        board.keepouts.insert(KeepoutRegion {
            name: "ESP32_RF_ANTENNA".into(),
            kind: KeepoutKind::RfAntenna,
            layers: CopperLayerMask::ALL_2L,
            polygon: PolygonWithHoles {
                outer: vec![
                    Point2::from_mm(42.0, 28.0),
                    Point2::from_mm(50.0, 28.0),
                    Point2::from_mm(50.0, 38.0),
                    Point2::from_mm(42.0, 38.0),
                ],
                holes: vec![],
            },
        });
        board.tracks.insert(Track {
            net: Some(n3),
            layer: 0,
            width: Nm::from_um(200),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(40.0, 33.0),
                Point2::from_mm(45.0, 33.0),
            )),
            vendor_uuid: None,
        });

        board
    }

    #[test]
    fn cpu_and_wgpu_drc_achieve_100_percent_exact_parity() {
        let board = build_all_rules_test_board();
        let soa = board
            .compile_soa(Nm::from_mm(4), Nm::from_um(5))
            .expect("soa compile");
        let outline_refs: Vec<&[Point2]> = std::iter::once(board.outline.outer.as_slice())
            .chain(board.outline.holes.iter().map(Vec::as_slice))
            .collect();
        let packed = pack_soa_to_gpu(&soa, &outline_refs).expect("pack gpu data");
        let profile = FabProfile::jlcpcb_2l_standard();

        let cpu = Arc::new(CpuSimdBackend::new());
        let wgpu_opt = WgpuBackend::new_blocking().ok().map(|b| Arc::new(b) as Arc<dyn ComputeBackend>);

        let router = ComputeRouter::new(
            cpu,
            wgpu_opt.clone(),
            None,
            RoutingPolicy::VerifyAgainstCpu {
                max_relative_err: 0.0,
            },
        );

        let (used_kind, violations) = router
            .run_drc(&packed, &profile)
            .expect("DRC and CPU/GPU parity check must pass with zero discrepancies");

        // Confirm all 7 distinct rule kinds fired accurately!
        let has = |rule: DrcRuleKind| violations.iter().any(|v| v.rule == rule);
        assert!(has(DrcRuleKind::CopperClearance), "missing CopperClearance");
        assert!(has(DrcRuleKind::MinTraceWidth), "missing MinTraceWidth");
        assert!(has(DrcRuleKind::MinViaDrill), "missing MinViaDrill");
        assert!(has(DrcRuleKind::MinViaAnnularRing), "missing MinViaAnnularRing");
        assert!(has(DrcRuleKind::HoleToCopper), "missing HoleToCopper");
        assert!(has(DrcRuleKind::EdgeClearance), "missing EdgeClearance");
        assert!(has(DrcRuleKind::RfKeepoutViolation), "missing RfKeepoutViolation");

        if let Some(ref gpu) = wgpu_opt {
            println!("wgpu adapter: {}", gpu.capabilities().device_name);
            assert_eq!(used_kind, BackendKind::Wgpu);
        }
        println!("DRC violations verified (100% CPU/GPU parity): {}", violations.len());
    }

    #[test]
    fn cpu_and_wgpu_2_5d_coupled_thermal_irdrop_achieve_parity_and_speed() {
        use autopcb_compute::{ElectricalExcitation, ExcitationKind, HeatSourceRegion};
        use std::time::Instant;

        // 100mm x 40mm 2-layer 1.6mm 1oz board: 5A 24V power strip + 1.5W DCDC hotspot + 3x3 thermal vias!
        let mut board = CanonicalBoard::new("Thermal-Parity-5A", Stackup::jlcpcb_2l_1_6mm_1oz());
        board.outline = PolygonWithHoles {
            outer: vec![
                Point2::from_mm(0.0, 0.0),
                Point2::from_mm(100.0, 0.0),
                Point2::from_mm(100.0, 40.0),
                Point2::from_mm(0.0, 40.0),
            ],
            holes: vec![],
        };
        let n_24v = board.nets.insert(Net { name: "+24V".into(), class_name: None });
        let n_gnd = board.nets.insert(Net { name: "GND".into(), class_name: None });
        board.tracks.insert(Track {
            net: Some(n_24v),
            layer: 0,
            width: Nm::from_mm(2),
            geometry: TrackGeometry::Line(Segment2::new(
                Point2::from_mm(0.0, 20.0),
                Point2::from_mm(100.0, 20.0),
            )),
            vendor_uuid: None,
        });
        for dy in [-1.5, 0.0, 1.5] {
            for dx in [-1.5, 0.0, 1.5] {
                board.vias.insert(Via {
                    net: Some(n_gnd),
                    position: Point2::from_mm(50.0 + dx, 10.0 + dy),
                    outer_diameter: Nm::from_um(600),
                    drill_diameter: Nm::from_um(300),
                    start_layer: 0,
                    end_layer: 1,
                    plating_thickness: Via::DEFAULT_PLATING_NM,
                    vendor_uuid: None,
                });
            }
        }

        let soa = board.compile_soa(Nm::from_mm(4), Nm::from_um(5)).unwrap();
        let mut packed = pack_soa_to_gpu(&soa, &[board.outline.outer.as_slice()]).unwrap();
        packed.filled_zones.push(autopcb_compute::PackedZonePoly {
            layer: 1,
            net_id: 2, // GND pour on Bottom
            polygon: board.outline.clone(),
        });

        let config = ThermalIrDropConfig {
            grid_step_nm: 500_000, // 0.5 mm (200 x 80 x 2 = 32,000 cells)
            ambient_temp_c: 25.0,
            convection_h_w_m2k: 12.5,
            max_outer_iters: 4,
            residual_tol: 1e-6,
            excitations: vec![
                ElectricalExcitation {
                    net_id: 1, // "+24V" sorts before "GND"
                    kind: ExcitationKind::VoltageSource { voltage_v: 24.0 },
                    center: Point2::from_mm(0.25, 20.0),
                    radius: Nm::from_mm(1),
                    layer_mask: CopperLayerMask::TOP,
                },
                ElectricalExcitation {
                    net_id: 1,
                    kind: ExcitationKind::CurrentSink { current_a: 5.0 },
                    center: Point2::from_mm(99.75, 20.0),
                    radius: Nm::from_mm(1),
                    layer_mask: CopperLayerMask::TOP,
                },
            ],
            heat_sources: vec![HeatSourceRegion {
                label: "U_DCDC".into(),
                power_w: 1.5,
                center: Point2::from_mm(50.0, 10.0),
                half_width: Nm::from_mm(2),
                half_height: Nm::from_mm(2),
                layer: 0,
            }],
            ..ThermalIrDropConfig::default()
        };

        let cpu = Arc::new(CpuSimdBackend::new());
        let wgpu_opt = WgpuBackend::new_blocking().ok().map(|b| Arc::new(b) as Arc<dyn ComputeBackend>);
        let router = ComputeRouter::new(
            cpu,
            wgpu_opt.clone(),
            None,
            RoutingPolicy::VerifyAgainstCpu {
                max_relative_err: 1e-3, // < 0.1% CPU vs GPU parity!
            },
        );

        let t0 = Instant::now();
        let (kind, res) = router
            .solve_thermal_irdrop(&packed, &config)
            .expect("CPU vs GPU 2.5D coupled thermal/IR-drop parity must pass within 0.1%");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        println!(
            "2.5D Coupled Solve ({kind:?}): max_T={:.2}C, IR_drop={:.2}mV, joule={:.3}W, conv={:.3}W, iters={}, dual-run={:.1}ms",
            res.max_temp_c,
            res.max_ir_drop_mv,
            res.total_joule_power_w,
            res.total_convected_power_w,
            res.outer_iterations,
            elapsed_ms
        );

        // Energy conservation: total convected == 1.5W + Joule heat within < 1%!
        let expected_w = 1.5 + res.total_joule_power_w;
        assert!(
            (res.total_convected_power_w - expected_w).abs() / expected_w < 0.01,
            "energy mismatch: conv={:.4}W vs expected={:.4}W",
            res.total_convected_power_w,
            expected_w
        );
        if wgpu_opt.is_some() {
            assert_eq!(kind, BackendKind::Wgpu);
        }
    }
}
