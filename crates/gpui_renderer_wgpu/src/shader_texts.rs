// Added to GPUI 0.3.0 by Alkaline: WGPU backend for `ShaderText`.

use std::{mem::size_of, ops::Range};

use anyhow::{Context, Result};
use gpui::{PaintSurface, ShaderContent, ShaderTextGlyph, ShaderTextPlacement, ShaderTextProgram};
use gpui_util::ResultExt;

use crate::WgpuAtlas;

/// Each glyph is one instance, with the fields of [`ShaderTextGlyph`] in order.
const GLYPH: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    0 => Float32x2, 1 => Float32x2, 2 => Sint32x2, 3 => Uint32, 4 => Uint32,
    5 => Float32x4, 6 => Float32x4
];

/// Draws the [`ShaderText`](gpui::ShaderText)s in the scenes of a `WgpuRenderer`.
pub(crate) struct ShaderTexts {
    surface_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    /// `None` for ones that don't work.
    programs: Vec<(ShaderTextProgram, Option<wgpu::RenderPipeline>)>,
    uniforms: Option<wgpu::Buffer>,
    glyphs: Option<wgpu::Buffer>,
    /// What to draw for each of the scene's surfaces that's text.
    ready: Vec<Option<Ready>>,
}

struct Ready {
    program: usize,
    /// The glyphs in each texture.
    draws: Vec<(wgpu::BindGroup, Range<u32>)>,
}

impl ShaderTexts {
    pub(crate) fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_text_layout"),
            entries: &[
                uniform(0),
                uniform(1),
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
            ],
        });
        Self {
            surface_format,
            depth_format,
            layout,
            programs: Vec::new(),
            uniforms: None,
            glyphs: None,
            ready: Vec::new(),
        }
    }

    /// Update the target swapchain format; drops pipelines made for another one.
    pub(crate) fn set_surface_format(&mut self, surface_format: wgpu::TextureFormat) {
        if self.surface_format != surface_format {
            self.surface_format = surface_format;
            self.programs.clear();
        }
    }

    /// Hands the glyphs and current parameters of a scene to the graphics card.
    /// `placement` has everything but what depends on the text.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &WgpuAtlas,
        surfaces: &[PaintSurface],
        placement: ShaderTextPlacement,
    ) {
        self.ready.clear();
        let alignment = device.limits().min_uniform_buffer_offset_alignment as usize;
        let mut uniforms: Vec<u8> = Vec::new();
        let mut all_glyphs: Vec<u8> = Vec::new();
        // For each text: where its parameters, placement and glyphs start.
        let mut places = Vec::new();
        for surface in surfaces {
            let ShaderContent::Text { text, glyphs, .. } = &surface.content else {
                continue;
            };
            let clip = surface.bounds.intersect(&surface.content_mask.bounds);
            let placement = ShaderTextPlacement {
                opacity: surface.opacity,
                first_glyph: 0,
                clip: [clip.left(), clip.top(), clip.right(), clip.bottom()]
                    .map(|side| side.as_f32()),
                ..placement
            };
            let params = text.with_params(|params| {
                let start = uniforms.len();
                uniforms.extend_from_slice(params);
                start..uniforms.len()
            });
            uniforms.resize(uniforms.len().next_multiple_of(alignment), 0);
            let placed_at = uniforms.len();
            uniforms.extend_from_slice(as_bytes(&[placement]));
            uniforms.resize(uniforms.len().next_multiple_of(alignment), 0);
            places.push((
                params,
                placed_at,
                all_glyphs.len() / size_of::<ShaderTextGlyph>(),
            ));
            all_glyphs.extend_from_slice(as_bytes(glyphs));
        }
        if places.is_empty() {
            return;
        }
        let uniform = wgpu::BufferUsages::UNIFORM;
        write(device, queue, &mut self.uniforms, uniform, &uniforms);
        let vertex = wgpu::BufferUsages::VERTEX;
        write(device, queue, &mut self.glyphs, vertex, &all_glyphs);

        let mut places = places.into_iter();
        for surface in surfaces {
            let ShaderContent::Text { text, textures, .. } = &surface.content else {
                self.ready.push(None);
                continue;
            };
            let Some((params, placed_at, first)) = places.next() else {
                break;
            };
            let program = self.program(device, text.program());
            let Some((program, uniforms)) = program.zip(self.uniforms.as_ref()) else {
                self.ready.push(None);
                continue;
            };
            let part = |start: usize, len: usize| {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: uniforms,
                    offset: start as u64,
                    size: wgpu::BufferSize::new(len as u64),
                })
            };
            let draws = textures
                .iter()
                .filter_map(|(texture, glyphs)| {
                    let texture = atlas.get_texture_info(*texture)?;
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("shader_text_bind_group"),
                        layout: &self.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: part(params.start, params.len()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: part(placed_at, size_of::<ShaderTextPlacement>()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&texture.view),
                            },
                        ],
                    });
                    let first = first as u32;
                    Some((group, first + glyphs.start..first + glyphs.end))
                })
                .collect();
            self.ready.push(Some(Ready { program, draws }));
        }
    }

    /// Where the pipeline for `program` is, if it works.
    fn program(&mut self, device: &wgpu::Device, program: &ShaderTextProgram) -> Option<usize> {
        // They're never freed, so their address tells them apart.
        let same = |other: &ShaderTextProgram| std::ptr::eq(other.vertex, program.vertex);
        let ix = match self.programs.iter().position(|(other, _)| same(other)) {
            Some(ix) => ix,
            None => {
                let created = self
                    .create_pipeline(device, program)
                    .context("Creating the shaders of a text")
                    .log_err();
                self.programs.push((*program, created));
                self.programs.len() - 1
            }
        };
        self.programs[ix].1.is_some().then_some(ix)
    }

    fn create_pipeline(
        &self,
        device: &wgpu::Device,
        program: &ShaderTextProgram,
    ) -> Result<wgpu::RenderPipeline> {
        let source = std::str::from_utf8(program.vertex).context("not WGSL")?;
        anyhow::ensure!(!source.is_empty(), "there are none");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader_text_wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shader_text_pipeline_layout"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        Ok(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shader_text_pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<ShaderTextGlyph>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &GLYPH,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("pixel"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }),
        )
    }

    /// Draws the text that `surface` is, number `ix` of the scene that was
    /// uploaded. Returns whether it drew anything, in which case the caller has
    /// to restore the scissor and the first bind group.
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        ix: usize,
        surface: &PaintSurface,
        viewport: (u32, u32),
    ) -> bool {
        let Some(Some(ready)) = self.ready.get(ix) else {
            return false;
        };
        let (Some((_, Some(pipeline))), Some(glyphs)) =
            (self.programs.get(ready.program), &self.glyphs)
        else {
            return false;
        };
        let clip = surface.bounds.intersect(&surface.content_mask.bounds);
        let within = |at: f32, most: u32| (at.round().max(0.) as u32).min(most);
        let left = within(clip.left().as_f32(), viewport.0);
        let top = within(clip.top().as_f32(), viewport.1);
        let right = within(clip.right().as_f32(), viewport.0);
        let bottom = within(clip.bottom().as_f32(), viewport.1);
        if right <= left || bottom <= top {
            return false;
        }
        pass.set_scissor_rect(left, top, right - left, bottom - top);
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, glyphs.slice(..));
        for (group, glyphs) in &ready.draws {
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..4, glyphs.clone());
        }
        true
    }
}

/// Puts `bytes` in `buffer`, or in a larger one if they don't fit.
fn write(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &mut Option<wgpu::Buffer>,
    usage: wgpu::BufferUsages,
    bytes: &[u8],
) {
    let needed = bytes.len() as u64;
    let buffer = match buffer {
        Some(buffer) if buffer.size() >= needed => buffer,
        _ => buffer.insert(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shader_text_buffer"),
            size: needed.next_power_of_two().max(1024),
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })),
    };
    queue.write_buffer(buffer, 0, bytes);
}

/// The types that shaders are given are all numbers of 4 bytes, without gaps.
trait ForShaders: Copy {}
impl ForShaders for ShaderTextGlyph {}
impl ForShaders for ShaderTextPlacement {}

fn as_bytes<T: ForShaders>(values: &[T]) -> &[u8] {
    // SAFETY: see `ForShaders`. The slice covers exactly these values.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::{borrow::Cow, sync::Arc};

    use gpui::{
        AtlasKey, Bounds, ContentMask, DevicePixels, PlatformHeadlessRenderer, RenderGlyphParams,
        ScaledPixels, Scene, ShaderText, point, px, size,
    };

    use super::*;
    use crate::WgpuHeadlessRenderer;

    const PROGRAM: ShaderTextProgram = ShaderTextProgram {
        vertex: br"
            struct Params { color: vec4<f32>, shift: vec4<f32> }
            struct Placement { window_size: vec2<f32>, opacity: f32, first_glyph: u32 }
            @group(0) @binding(0) var<uniform> params: Params;
            @group(0) @binding(1) var<uniform> placement: Placement;
            @group(0) @binding(2) var tiles: texture_2d<f32>;

            struct Corner {
                @builtin(position) at: vec4<f32>,
                @location(0) local: vec2<f32>,
                @location(1) @interpolate(flat) tile: vec2<i32>,
            }

            @vertex fn vertex(
                @builtin(vertex_index) id: u32,
                @location(0) origin: vec2<f32>,
                @location(1) size: vec2<f32>,
                @location(2) tile: vec2<i32>,
            ) -> Corner {
                let local = vec2<f32>(f32(id & 1u), f32(id >> 1u)) * size;
                let at = (origin + local + params.shift.xy) / placement.window_size;
                let place = at * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
                return Corner(vec4<f32>(place, 0.0, 1.0), local, tile);
            }

            @fragment fn pixel(corner: Corner) -> @location(0) vec4<f32> {
                let level = textureLoad(tiles, corner.tile + vec2<i32>(corner.local), 0).r;
                return vec4<f32>(params.color.rgb, level * placement.opacity);
            }
        ",
        pixel: &[],
    };

    fn params(color: [f32; 4], shift: f32) -> Vec<u8> {
        let values = [color, [shift, 0., 0., 0.]];
        values
            .as_flattened()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }

    fn area(left: f32, right: f32) -> Bounds<ScaledPixels> {
        let at = |x, y| point(ScaledPixels::from(x), ScaledPixels::from(y));
        Bounds::from_corners(at(left, 0.), at(right, 32.))
    }

    /// A solid letter of 8 by 8 at 4, 4, seen up to `clip`.
    fn letter(
        renderer: &WgpuHeadlessRenderer,
        text: &ShaderText,
        clip: f32,
    ) -> Result<PaintSurface> {
        let key = AtlasKey::from(RenderGlyphParams {
            font_id: gpui::FontId(0),
            glyph_id: gpui::GlyphId(0),
            font_size: px(8.),
            subpixel_variant: Default::default(),
            scale_factor: 1.,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        });
        let side = DevicePixels(8);
        let tile = renderer
            .sprite_atlas()
            .get_or_insert_with(key, &mut || {
                Ok(Some((size(side, side), Cow::Owned(vec![255; 64]))))
            })?
            .context("no tile")?;
        let glyph = ShaderTextGlyph {
            origin: [4., 4.],
            size: [8., 8.],
            tile: [tile.bounds.origin.x.0, tile.bounds.origin.y.0],
            ..Default::default()
        };
        Ok(PaintSurface {
            order: 0,
            bounds: area(0., 32.),
            content_mask: ContentMask {
                bounds: area(0., clip),
            },
            content: ShaderContent::Text {
                text: text.clone(),
                glyphs: Arc::new([glyph]),
                textures: Arc::new([(tile.texture_id, 0..1)]),
            },
            opacity: 1.,
        })
    }

    #[test]
    fn each_text_is_drawn_with_its_own_parameters() -> Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let red = ShaderText::new(PROGRAM, &params([1., 0., 0., 1.], 0.));
        let blue = ShaderText::new(PROGRAM, &params([0., 0., 1., 1.], 16.));
        let mut scene = Scene::default();
        for text in [&red, &blue] {
            let surface = letter(&renderer, text, 32.)?;
            scene.insert_primitive(surface);
        }
        scene.finish();
        let side = size(DevicePixels(32), DevicePixels(32));
        let lit =
            |image: &image::RgbaImage, x, channel: usize| image.get_pixel(x, 8).0[channel] > 250;

        let image = renderer.render_scene_to_image(&scene, side)?;
        assert!(lit(&image, 8, 0) && !lit(&image, 8, 2));
        assert!(lit(&image, 24, 2) && !lit(&image, 24, 0));
        assert!(!lit(&image, 16, 0) && !lit(&image, 16, 2));

        // The same scene again, with one of them moved.
        red.set_params(&params([1., 0., 0., 1.], 9.));
        let image = renderer.render_scene_to_image(&scene, side)?;
        assert!(!lit(&image, 8, 0) && lit(&image, 16, 0));
        Ok(())
    }

    #[test]
    fn text_is_cut_off_where_its_mask_ends() -> Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let text = ShaderText::new(PROGRAM, &params([1., 0., 0., 1.], 0.));
        let mut scene = Scene::default();
        scene.insert_primitive(letter(&renderer, &text, 8.)?);
        scene.finish();
        let side = size(DevicePixels(32), DevicePixels(32));
        let image = renderer.render_scene_to_image(&scene, side)?;
        assert!(image.get_pixel(7, 8).0[0] > 250);
        assert!(image.get_pixel(8, 8).0[0] < 5);
        Ok(())
    }
}
