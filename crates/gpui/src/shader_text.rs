use std::{ops::Range, sync::Arc};

use parking_lot::Mutex;

use crate::{AtlasTextureId, FontId, GlyphId, Pixels, Point, ShaderSurface};

/// The compiled Direct3D shaders of a [`ShaderText`], for shader model 4.1.
/// Each glyph is drawn as a triangle strip of 4 vertices.
///
/// Both are given:
/// - `b0`: the parameters from [`ShaderText::set_params`].
/// - `b1`: a [`ShaderTextPlacement`].
/// - `t0`: the texture that has the glyphs' tiles.
/// - `t1`: a `StructuredBuffer` of all [`ShaderTextGlyph`]s in the window. Those
///   of this text start at [`ShaderTextPlacement::first_glyph`].
///
/// The vertex shader gets `SV_VertexID` and `SV_InstanceID`. It has to leave out
/// what's outside of [`ShaderTextPlacement::clip`], for example with
/// `SV_ClipDistance`.
///
/// The pixel shader returns a color as `SV_Target0`, and as `SV_Target1` how
/// opaque each of its channels is.
///
/// For WGPU, `vertex` is WGSL with the entry points `vertex` and `pixel` instead,
/// and `pixel` is empty. Group 0 has the parameters as binding 0, the placement
/// as binding 1 and the texture as binding 2. The fields of the glyph are the
/// vertex shader's locations 0 to 6, with the first and last four of `data` as
/// one each. What's outside of the clip is left out already, `first_glyph` is
/// always zero, and the pixel shader returns one color that isn't premultiplied.
#[derive(Clone, Copy, Debug)]
pub struct ShaderTextProgram {
    /// The vertex shader.
    pub vertex: &'static [u8],
    /// The pixel shader.
    pub pixel: &'static [u8],
}

/// What the shaders of a [`ShaderText`] have to know about the window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ShaderTextPlacement {
    /// The size of the window, in pixels.
    pub window_size: [f32; 2],
    /// How opaque the text's element is.
    pub opacity: f32,
    /// The index of the text's first glyph.
    pub first_glyph: u32,
    /// The left, top, right and bottom of what can be seen, in pixels.
    pub clip: [f32; 4],
    /// How the system wants glyphs corrected, as GPUI's own text is.
    pub gamma_ratios: [f32; 4],
    /// The same, for [`AtlasTextureKind::Monochrome`](crate::AtlasTextureKind).
    pub grayscale_enhanced_contrast: f32,
    /// The same, for [`AtlasTextureKind::Subpixel`](crate::AtlasTextureKind).
    pub subpixel_enhanced_contrast: f32,
    /// Whether the screen's subpixels are the other way around.
    pub is_bgr: u32,
    /// Always zero.
    pub unused: u32,
}

/// A glyph, as the shaders of a [`ShaderText`] are given it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ShaderTextGlyph {
    /// Its place on the window, in whole pixels.
    pub origin: [f32; 2],
    /// Its size, which is also that of its tile.
    pub size: [f32; 2],
    /// Where in the texture its tile starts.
    pub tile: [i32; 2],
    /// The [`AtlasTextureKind`](crate::AtlasTextureKind).
    pub kind: u32,
    /// Always zero.
    pub unused: u32,
    /// The application's own.
    pub data: [f32; 8],
}

/// A glyph to paint with [`Window::paint_shader_text`](crate::Window::paint_shader_text).
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs)]
pub struct ShaderTextRun {
    /// Where its baseline starts.
    pub origin: Point<Pixels>,
    pub font_id: FontId,
    pub glyph_id: GlyphId,
    pub font_size: Pixels,
    pub is_emoji: bool,
    /// For the shaders.
    pub data: [f32; 8],
}

/// Text that an application's own shaders draw, to paint with
/// [`Window::paint_shader_text`](crate::Window::paint_shader_text). Its glyphs
/// stay on the graphics card, so it can move or change its color without being
/// laid out or painted again: change the parameters and call
/// [`Window::present_again`](crate::Window::present_again).
///
/// Clones refer to the same text.
#[derive(Clone, Debug)]
pub struct ShaderText(Arc<ShaderTextState>);

#[derive(Debug)]
struct ShaderTextState {
    program: ShaderTextProgram,
    params: Mutex<Vec<u8>>,
}

impl ShaderText {
    /// Makes text that these shaders draw. The shaders themselves are shared, so
    /// this costs little.
    pub fn new(program: ShaderTextProgram, params: &[u8]) -> Self {
        Self(Arc::new(ShaderTextState {
            program,
            params: Mutex::new(params.to_vec()),
        }))
    }

    /// Changes the parameters from the next time the window is presented. A
    /// multiple of 16 bytes.
    pub fn set_params(&self, params: &[u8]) {
        let mut current = self.0.params.lock();
        current.clear();
        current.extend_from_slice(params);
    }

    /// The shaders, for a renderer.
    pub fn program(&self) -> &ShaderTextProgram {
        &self.0.program
    }

    /// Looks at the current parameters, for a renderer.
    pub fn with_params<R>(&self, read: impl FnOnce(&[u8]) -> R) -> R {
        read(&self.0.params.lock())
    }
}

/// What an application's shaders draw.
#[derive(Clone, Debug)]
pub enum ShaderContent {
    /// See [`ShaderSurface`].
    Surface(ShaderSurface),
    /// See [`ShaderText`].
    Text {
        /// What draws it.
        text: ShaderText,
        /// Its glyphs, those of each texture together.
        glyphs: Arc<[ShaderTextGlyph]>,
        /// The textures, and which of the glyphs are in each.
        textures: Arc<[(AtlasTextureId, Range<u32>)]>,
    },
}
