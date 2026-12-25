// Added to GPUI 0.3.0 by Alkaline: WGPU backend for `ShaderSurface`.

use anyhow::{Context, Result};
use gpui::{PaintSurface, ShaderContent, ShaderSurface, ShaderSurfaceFrame, WeakShaderSurface};
use gpui_util::ResultExt;

const IMAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const PLACEMENT_SIZE: u64 = 32;

/// GPU state for all application-provided [`ShaderSurface`]s rendered by `WgpuRenderer`.
pub(crate) struct ShaderSurfaces {
    surface_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    image_bgl: wgpu::BindGroupLayout,
    window_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// `None` for surfaces whose WGSL shaders could not be compiled.
    opened: Vec<(WeakShaderSurface, Option<OpenedSurface>)>,
}

struct OpenedSurface {
    image_pipeline: wgpu::RenderPipeline,
    window_pipeline: wgpu::RenderPipeline,
    image_placement: wgpu::Buffer,
    window_placement: wgpu::Buffer,
    params: Option<wgpu::Buffer>,
    params_len: usize,
    image_bind_group: Option<wgpu::BindGroup>,
    window_bind_group: Option<wgpu::BindGroup>,
    /// Allocated only while the surface is present in the scene.
    target: Option<ImageTarget>,
}

struct ImageTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: [u32; 2],
    frame: u64,
}

impl ShaderSurfaces {
    pub(crate) fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let image_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_surface_image_bgl"),
            entries: &[uniform_entry(0), uniform_entry(1)],
        });
        let window_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_surface_window_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shader_surface_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Self {
            surface_format,
            depth_format,
            image_bgl,
            window_bgl,
            sampler,
            opened: Vec::new(),
        }
    }

    /// Update the target swapchain format; drops cached window pipelines if it changed.
    pub(crate) fn set_surface_format(&mut self, surface_format: wgpu::TextureFormat) {
        if self.surface_format != surface_format {
            self.surface_format = surface_format;
            self.opened.clear();
        }
    }

    /// Render offscreen `image` passes for surfaces with a new frame, and drop
    /// offscreen textures for surfaces no longer in the scene.
    pub(crate) fn draw_images(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surfaces: &[PaintSurface],
    ) {
        self.opened.retain_mut(|(weak, opened)| {
            if let Some(opened) = opened
                && !surfaces.iter().any(|surface| {
                    matches!(&surface.content, ShaderContent::Surface(shader) if weak.is(shader))
                })
            {
                opened.target = None;
                opened.window_bind_group = None;
            }
            weak.is_alive()
        });

        for PaintSurface { content, .. } in surfaces {
            let ShaderContent::Surface(shader) = content else {
                continue;
            };
            let ix = match self.opened.iter().position(|(weak, _)| weak.is(shader)) {
                Some(ix) => ix,
                None => {
                    let opened = OpenedSurface::new(
                        device,
                        self.surface_format,
                        self.depth_format,
                        &self.image_bgl,
                        &self.window_bgl,
                        shader,
                    )
                    .context("Creating wgpu pipelines for a ShaderSurface")
                    .log_err();
                    if opened.is_none() {
                        shader.mark_unusable();
                    }
                    self.opened.push((shader.downgrade(), opened));
                    self.opened.len() - 1
                }
            };
            let entry = &mut self.opened[ix].1;
            if let Some(opened) = entry {
                let drawn = shader
                    .with_frame(|frame| {
                        opened.draw_image(
                            device,
                            queue,
                            encoder,
                            &self.image_bgl,
                            &self.window_bgl,
                            &self.sampler,
                            frame,
                        )
                    })
                    .context("Drawing offscreen image of a ShaderSurface")
                    .log_err();
                if drawn.is_none() {
                    shader.mark_unusable();
                    *entry = None;
                }
            }
        }
    }

    /// Composite one `ShaderSurface` into the main render pass at its current z-depth.
    /// Returns `true` if a draw was recorded (caller should restore scissor & group 0).
    pub(crate) fn draw_on_window<'pass>(
        &'pass self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'pass>,
        surface: &PaintSurface,
        viewport_width: u32,
        viewport_height: u32,
    ) -> bool {
        let ShaderContent::Surface(shader) = &surface.content else {
            return false;
        };
        let Some((_, Some(opened))) = self.opened.iter().find(|(weak, _)| weak.is(shader)) else {
            return false;
        };
        let Some(window_bg) = &opened.window_bind_group else {
            return false;
        };
        let visible = surface.bounds.intersect(&surface.content_mask.bounds);
        let left = (visible.left().as_f32().round().max(0.) as u32).min(viewport_width);
        let top = (visible.top().as_f32().round().max(0.) as u32).min(viewport_height);
        let right = (visible.right().as_f32().round().max(0.) as u32).min(viewport_width);
        let bottom = (visible.bottom().as_f32().round().max(0.) as u32).min(viewport_height);
        if right <= left || bottom <= top {
            return false;
        }

        let placement: [f32; 8] = [
            surface.bounds.left().as_f32(),
            surface.bounds.top().as_f32(),
            surface.bounds.size.width.as_f32(),
            surface.bounds.size.height.as_f32(),
            surface.opacity,
            0.0,
            0.0,
            0.0,
        ];
        queue.write_buffer(&opened.window_placement, 0, bytemuck::bytes_of(&placement));

        pass.set_scissor_rect(left, top, right - left, bottom - top);
        pass.set_pipeline(&opened.window_pipeline);
        pass.set_bind_group(0, window_bg, &[]);
        pass.draw(0..3, 0..1);
        true
    }
}

impl OpenedSurface {
    fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        image_bgl: &wgpu::BindGroupLayout,
        window_bgl: &wgpu::BindGroupLayout,
        shader: &ShaderSurface,
    ) -> Result<Self> {
        let program = shader.program();
        anyhow::ensure!(
            !program.vertex.is_empty(),
            "ShaderSurface WGSL program is empty"
        );
        let source = std::str::from_utf8(program.vertex)
            .context("ShaderSurface WGSL program is not valid UTF-8")?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_surface_wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let image_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_surface_image_layout"),
            bind_group_layouts: &[Some(image_bgl)],
            immediate_size: 0,
        });
        let image_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shader_surface_image_pipeline"),
            layout: Some(&image_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("pixel"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: IMAGE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let window_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_surface_window_layout"),
            bind_group_layouts: &[Some(window_bgl)],
            immediate_size: 0,
        });
        let window_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shader_surface_window_pipeline"),
            layout: Some(&window_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("window"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let make_placement = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: PLACEMENT_SIZE,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        Ok(Self {
            image_pipeline,
            window_pipeline,
            image_placement: make_placement("shader_surface_image_placement"),
            window_placement: make_placement("shader_surface_window_placement"),
            params: None,
            params_len: 0,
            image_bind_group: None,
            window_bind_group: None,
            target: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        image_bgl: &wgpu::BindGroupLayout,
        window_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: &ShaderSurfaceFrame,
    ) -> Result<()> {
        if frame.number == 0 {
            return Ok(());
        }
        let width = u32::try_from(frame.image_size.width.0).unwrap_or(0);
        let height = u32::try_from(frame.image_size.height.0).unwrap_or(0);
        if width == 0 || height == 0 {
            return Ok(());
        }
        let size = [width, height];
        if let Some(target) = &self.target
            && target.frame == frame.number
            && target.size == size
        {
            return Ok(());
        }

        anyhow::ensure!(
            !frame.params.is_empty() && frame.params.len().is_multiple_of(16),
            "ShaderSurface params length {} must be a non-zero multiple of 16",
            frame.params.len()
        );

        let mut rebuild_bgs = false;
        if self.params.is_none() || self.params_len != frame.params.len() {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shader_surface_params"),
                size: frame.params.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.params = Some(buf);
            self.params_len = frame.params.len();
            rebuild_bgs = true;
        }
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shader_surface_image_target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: IMAGE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.target = Some(ImageTarget {
                _texture: texture,
                view,
                size,
                frame: 0,
            });
            rebuild_bgs = true;
        }

        let params_buf = self.params.as_ref().context("params buffer missing")?;
        let target = self.target.as_mut().context("image target missing")?;

        if rebuild_bgs || self.image_bind_group.is_none() || self.window_bind_group.is_none() {
            self.image_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shader_surface_image_bg"),
                layout: image_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.image_placement.as_entire_binding(),
                    },
                ],
            }));
            self.window_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shader_surface_window_bg"),
                layout: window_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.window_placement.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            }));
        }

        queue.write_buffer(params_buf, 0, &frame.params);
        let placement: [f32; 8] = [0.0, 0.0, width as f32, height as f32, 1.0, 0.0, 0.0, 0.0];
        queue.write_buffer(&self.image_placement, 0, bytemuck::bytes_of(&placement));

        let image_bg = self
            .image_bind_group
            .as_ref()
            .context("image bind group missing")?;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shader_surface_image_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_pipeline(&self.image_pipeline);
            pass.set_bind_group(0, image_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        target.frame = frame.number;
        Ok(())
    }
}
