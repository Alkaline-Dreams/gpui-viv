use std::slice;

use anyhow::{Context, Result};
use gpui::{PaintSurface, ShaderContent, ShaderTextGlyph, ShaderTextPlacement, ShaderTextProgram};
use gpui_util::ResultExt;
use windows::Win32::Graphics::{
    Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
    Direct3D11::{
        D3D11_DEPTH_WRITE_MASK_ZERO, ID3D11BlendState, ID3D11Buffer, ID3D11DepthStencilState,
        ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader, ID3D11VertexShader,
    },
};

use crate::{
    directx_atlas::DirectXAtlas,
    directx_renderer::{
        StructuredBuffer, create_blend_state_for_subpixel_rendering, create_depth_stencil_state,
        create_fragment_shader, create_vertex_shader, update_buffer,
    },
    shader_surfaces::create_constants,
};

/// What's needed to draw text with the shaders of applications.
#[derive(Default)]
pub(crate) struct ShaderTexts {
    /// `None` for ones that don't work.
    programs: Vec<(ShaderTextProgram, Option<Program>)>,
    shared: Option<Shared>,
    /// Where the glyphs of each of the scene's surfaces start.
    first_glyphs: Vec<u32>,
}

struct Program {
    vertex: ID3D11VertexShader,
    pixel: ID3D11PixelShader,
}

struct Shared {
    glyphs: StructuredBuffer<ShaderTextGlyph>,
    placement: Option<ID3D11Buffer>,
    params: Option<ID3D11Buffer>,
    params_len: usize,
    blend: ID3D11BlendState,
    depth_stencil: ID3D11DepthStencilState,
}

impl Shared {
    fn new(device: &ID3D11Device) -> Result<Self> {
        Ok(Self {
            glyphs: StructuredBuffer::new(device, "shader_text_glyphs", 128)?,
            placement: create_constants(device, size_of::<ShaderTextPlacement>())?,
            params: None,
            params_len: 0,
            blend: create_blend_state_for_subpixel_rendering(device)?,
            depth_stencil: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
        })
    }
}

impl ShaderTexts {
    /// Forget everything, because its device is gone.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Hands the glyphs of a new scene to the graphics card.
    pub(crate) fn upload(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        surfaces: &[PaintSurface],
    ) -> Result<()> {
        let mut all = Vec::new();
        self.first_glyphs.clear();
        for surface in surfaces {
            self.first_glyphs.push(all.len() as u32);
            if let ShaderContent::Text { glyphs, .. } = &surface.content {
                all.extend_from_slice(glyphs);
            }
        }
        if all.is_empty() {
            return Ok(());
        }
        let shared = match &mut self.shared {
            Some(shared) => shared,
            None => self.shared.insert(Shared::new(device)?),
        };
        shared.glyphs.write(device, context, &all)
    }

    fn program(&mut self, device: &ID3D11Device, program: &ShaderTextProgram) -> Option<&Program> {
        // They're never freed, so their address tells them apart.
        let same = |other: &ShaderTextProgram| {
            std::ptr::eq(other.vertex, program.vertex) && std::ptr::eq(other.pixel, program.pixel)
        };
        let ix = match self.programs.iter().position(|(other, _)| same(other)) {
            Some(ix) => ix,
            None => {
                let created = (|| {
                    anyhow::Ok(Program {
                        vertex: create_vertex_shader(device, program.vertex)?,
                        pixel: create_fragment_shader(device, program.pixel)?,
                    })
                })();
                let created = created.context("Creating the shaders of a text").log_err();
                self.programs.push((*program, created));
                self.programs.len() - 1
            }
        };
        self.programs[ix].1.as_ref()
    }

    /// Draws the text that `surface` is, number `ix` of the scene that was
    /// uploaded. `placement` has everything but what depends on the text.
    /// Changes the constant buffers, which the caller has to restore.
    pub(crate) fn draw(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        atlas: &DirectXAtlas,
        ix: usize,
        surface: &PaintSurface,
        placement: ShaderTextPlacement,
    ) -> Result<()> {
        let ShaderContent::Text { text, textures, .. } = &surface.content else {
            return Ok(());
        };
        let first = *self.first_glyphs.get(ix).context("glyphs not uploaded")?;
        let Some(Program { vertex, pixel }) = self.program(device, text.program()) else {
            return Ok(());
        };
        let (vertex, pixel) = (vertex.clone(), pixel.clone());
        let Some(shared) = &mut self.shared else {
            return Ok(());
        };
        text.with_params(|params| {
            if shared.params_len < params.len() {
                shared.params = create_constants(device, params.len())?;
                shared.params_len = params.len();
            }
            match &shared.params {
                Some(buffer) => update_buffer(context, buffer, params),
                None => Ok(()),
            }
        })?;
        let clip = surface.bounds.intersect(&surface.content_mask.bounds);
        let buffer = shared.placement.as_ref().context("no placement")?;
        let constants = [shared.params.clone(), shared.placement.clone()];
        // SAFETY: plain Direct3D calls, with slices of locals and fields.
        unsafe {
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            context.VSSetShader(&vertex, None);
            context.PSSetShader(&pixel, None);
            context.VSSetConstantBuffers(0, Some(&constants));
            context.PSSetConstantBuffers(0, Some(&constants));
            context.VSSetShaderResources(1, Some(slice::from_ref(&shared.glyphs.view)));
            context.PSSetShaderResources(1, Some(slice::from_ref(&shared.glyphs.view)));
            context.OMSetBlendState(&shared.blend, None, u32::MAX);
            context.OMSetDepthStencilState(&shared.depth_stencil, 0);
        }
        for (texture, glyphs) in textures.iter() {
            let Some(texture) = atlas.get_texture_view(*texture) else {
                continue;
            };
            let placement = ShaderTextPlacement {
                opacity: surface.opacity,
                first_glyph: first + glyphs.start,
                clip: [clip.left(), clip.top(), clip.right(), clip.bottom()]
                    .map(|side| side.as_f32()),
                ..placement
            };
            update_buffer(context, buffer, &[placement])?;
            // SAFETY: as above.
            unsafe {
                context.PSSetShaderResources(0, Some(&texture));
                context.DrawInstanced(4, glyphs.len() as u32, 0, 0);
                context.PSSetShaderResources(0, Some(&[None]));
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "test-support"))]
mod tests {
    use std::sync::Arc;

    use gpui::{
        AtlasTextureId, AtlasTextureKind, ContentMask, DevicePixels, Scene, ShaderText,
        WindowBackgroundAppearance, size,
    };
    use windows::core::s;

    use super::*;
    use crate::shader_surfaces::tests::{Canvas, area, compile};

    const SOURCE: &str = "
        cbuffer Params : register(b0) { float4 color; float2 shift; };
        cbuffer Placement : register(b1) {
            float2 window_size; float opacity; uint first_glyph; float4 clip;
        };
        struct Glyph { float2 origin; float2 size; int2 tile; uint2 kind; float4 data[2]; };
        Texture2D<float4> tiles : register(t0);
        StructuredBuffer<Glyph> glyphs : register(t1);
        struct Corner {
            float4 at : SV_Position;
            float2 local : LOCAL;
            nointerpolation uint glyph : GLYPH;
            float4 clipped : SV_ClipDistance;
        };
        Corner vertex(uint id : SV_VertexID, uint n : SV_InstanceID) {
            Glyph glyph = glyphs[first_glyph + n];
            Corner corner;
            corner.glyph = first_glyph + n;
            corner.local = float2(id & 1, id >> 1) * glyph.size;
            float2 at = glyph.origin + corner.local + shift;
            corner.at = float4(at / window_size * float2(2, -2) + float2(-1, 1), 0, 1);
            corner.clipped = float4(at - clip.xy, clip.zw - at);
            return corner;
        }
        struct Pixel { float4 color : SV_Target0; float4 alpha : SV_Target1; };
        Pixel pixel(Corner corner) {
            Glyph glyph = glyphs[corner.glyph];
            float there = tiles.Load(int3(glyph.tile + (int2)corner.local, 0)).r;
            Pixel pixel;
            pixel.color = float4(color.rgb, 1);
            pixel.alpha = there * color.a * opacity * glyph.data[0].x;
            return pixel;
        }";

    const WHITE: [u8; 4] = [255; 4];

    fn bytes(params: [f32; 8]) -> Vec<u8> {
        params.iter().flat_map(|p| p.to_ne_bytes()).collect()
    }

    /// A 4 by 4 tile that is solid, but for its first column.
    fn tile(canvas: &Canvas) -> gpui::AtlasTile {
        let key = gpui::RenderSvgParams {
            path: "test".into(),
            size: size(DevicePixels(4), DevicePixels(4)),
        };
        let rows: Vec<u8> = [0, 255, 255, 255].repeat(4);
        canvas
            .renderer
            .sprite_atlas()
            .get_or_insert_with(key.into(), &mut || {
                Ok(Some((
                    size(DevicePixels(4), DevicePixels(4)),
                    rows.clone().into(),
                )))
            })
            .unwrap()
            .unwrap()
    }

    /// Two glyphs of `tile`, at 8 and 20, the second half as opaque.
    fn scene(text: &ShaderText, tile: gpui::AtlasTile, clip: f32) -> Scene {
        let glyph = |at: f32, strength: f32| ShaderTextGlyph {
            origin: [at, 8.],
            size: [4., 4.],
            tile: [tile.bounds.origin.x.0, tile.bounds.origin.y.0],
            data: [strength, 0., 0., 0., 0., 0., 0., 0.],
            ..Default::default()
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: area(0., 64.),
            content_mask: ContentMask {
                bounds: area(0., clip),
            },
            content: ShaderContent::Text {
                text: text.clone(),
                glyphs: Arc::new([glyph(8., 1.), glyph(20., 0.5)]),
                textures: Arc::new([(tile.texture_id, 0..2)]),
            },
            opacity: 1.,
        });
        scene.finish();
        scene
    }

    fn program() -> ShaderTextProgram {
        ShaderTextProgram {
            vertex: compile(SOURCE, s!("vertex"), s!("vs_4_1")),
            pixel: compile(SOURCE, s!("pixel"), s!("ps_4_1")),
        }
    }

    #[test]
    fn glyphs_move_with_the_parameters_alone() {
        let mut canvas = Canvas::new();
        let tile = tile(&canvas);
        let text = ShaderText::new(program(), &bytes([1., 0., 0., 1., 0., 0., 0., 0.]));
        let scene = scene(&text, tile, 64.);
        let image = canvas.draw(&scene);
        assert_eq!(image.get_pixel(9, 9).0, [255, 0, 0, 255]);
        assert_eq!(image.get_pixel(8, 9).0, WHITE);
        assert_eq!(image.get_pixel(12, 9).0, WHITE);
        assert!((127..=128).contains(&image.get_pixel(22, 9).0[1]));

        text.set_params(&bytes([0., 0., 1., 1., 0., 10., 0., 0.]));
        let image = canvas.draw(&scene);
        assert_eq!(image.get_pixel(9, 9).0, WHITE);
        assert_eq!(image.get_pixel(9, 19).0, [0, 0, 255, 255]);
    }

    #[test]
    fn stays_inside_its_clip() {
        let mut canvas = Canvas::new();
        let tile = tile(&canvas);
        let text = ShaderText::new(program(), &bytes([0., 0., 0., 1., 0., 0., 0., 0.]));
        let image = canvas.draw(&scene(&text, tile, 10.));
        assert_eq!(image.get_pixel(9, 9).0, [0, 0, 0, 255]);
        assert_eq!(image.get_pixel(10, 9).0, WHITE);
        assert_eq!(image.get_pixel(22, 9).0, WHITE);
    }

    #[test]
    fn skips_missing_textures_and_broken_shaders() {
        let mut canvas = Canvas::new();
        let mut tile = tile(&canvas);
        let broken = ShaderTextProgram {
            vertex: b"not a shader",
            pixel: b"",
        };
        let params = bytes([0., 0., 0., 1., 0., 0., 0., 0.]);
        let image = canvas.draw(&scene(&ShaderText::new(broken, &params), tile, 64.));
        assert_eq!(image.get_pixel(9, 9).0, WHITE);
        tile.texture_id = AtlasTextureId {
            index: 90,
            kind: AtlasTextureKind::Monochrome,
        };
        let image = canvas
            .renderer
            .render_to_image(
                &scene(&ShaderText::new(program(), &params), tile, 64.),
                WindowBackgroundAppearance::Opaque,
            )
            .unwrap();
        assert_eq!(image.get_pixel(9, 9).0, WHITE);
    }
}
