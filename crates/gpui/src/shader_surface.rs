use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, Ordering},
};

use parking_lot::Mutex;

use crate::{DevicePixels, Size};

/// The compiled Direct3D shaders of a [`ShaderSurface`], for shader model 4.0 or
/// 4.1. It's drawn in two steps: `image` draws an image of any size, and only
/// when there is a new frame. `window` then draws that on the window at full
/// size, every time the window is presented.
///
/// Both are given:
/// - `b0`: the parameters from [`ShaderSurface::set_frame`].
/// - `b1`: a [`ShaderSurfacePlacement`].
///
/// And `window` is also given:
/// - `t0`: what `image` drew.
/// - `s0`: a sampler that blends smoothly and stops at the edges.
///
/// `SV_Position` counts in pixels of the image for `image`, and in pixels of the
/// whole window for `window`. `window` returns straight alpha.
#[derive(Clone, Copy, Debug)]
pub struct ShaderSurfaceProgram {
    /// A vertex shader that is given nothing but `SV_VertexID`, from 0 to 2, and
    /// returns one triangle that covers all of clip space.
    pub vertex: &'static [u8],
    /// The pixel shader that draws the image.
    pub image: &'static [u8],
    /// The pixel shader that draws the image on the window.
    pub window: &'static [u8],
}

/// Where a [`ShaderSurface`] is shown, as its shaders are given it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ShaderSurfacePlacement {
    /// The top left corner on the window, in pixels. Zero for the image.
    pub origin: [f32; 2],
    /// How big it is on the window, in pixels. For the image, how big that is.
    pub size: [f32; 2],
    /// How opaque its element is.
    pub opacity: f32,
    /// Always zero.
    pub unused: [f32; 3],
}

/// Something that an application's own shaders draw, to paint with
/// [`Window::paint_shader_surface`](crate::Window::paint_shader_surface).
///
/// Giving it a new frame and calling [`Window::present_again`](crate::Window::present_again)
/// shows it without drawing any views. Clones refer to the same surface.
#[derive(Clone, Debug)]
pub struct ShaderSurface(Arc<ShaderSurfaceState>);

#[derive(Debug)]
struct ShaderSurfaceState {
    program: ShaderSurfaceProgram,
    frame: Mutex<ShaderSurfaceFrame>,
    unusable: AtomicBool,
}

/// What a [`ShaderSurface`] looks like at one moment.
#[derive(Debug, Default)]
pub struct ShaderSurfaceFrame {
    /// The contents of the shaders' `b0`.
    pub params: Vec<u8>,
    /// The size of the image.
    pub image_size: Size<DevicePixels>,
    /// Counts the frames, from 1. Zero before the first.
    pub number: u64,
}

impl ShaderSurface {
    /// Makes a surface that these shaders draw. It shows nothing until it has a
    /// first frame.
    pub fn new(program: ShaderSurfaceProgram) -> Self {
        Self(Arc::new(ShaderSurfaceState {
            program,
            frame: Mutex::default(),
            unusable: AtomicBool::new(false),
        }))
    }

    /// Changes what it looks like from the next time the window is presented.
    /// `params` has to be as long every time, and a multiple of 16 bytes.
    ///
    /// If the graphics card is still busy with the last frame by then, that one
    /// stays for longer, so that slow shaders don't pile up.
    pub fn set_frame(&self, params: &[u8], image_size: Size<DevicePixels>) {
        let mut frame = self.0.frame.lock();
        frame.params.clear();
        frame.params.extend_from_slice(params);
        frame.image_size = image_size;
        frame.number += 1;
    }

    /// Whether its shaders work, or haven't been tried.
    pub fn is_usable(&self) -> bool {
        !self.0.unusable.load(Ordering::Relaxed)
    }

    /// The shaders, for a renderer.
    pub fn program(&self) -> &ShaderSurfaceProgram {
        &self.0.program
    }

    /// Looks at the current frame, for a renderer.
    pub fn with_frame<R>(&self, read: impl FnOnce(&ShaderSurfaceFrame) -> R) -> R {
        read(&self.0.frame.lock())
    }

    /// Called by a renderer that can't use the shaders.
    pub fn mark_unusable(&self) {
        self.0.unusable.store(true, Ordering::Relaxed);
    }

    /// Refers to it without keeping it alive.
    pub fn downgrade(&self) -> WeakShaderSurface {
        WeakShaderSurface(Arc::downgrade(&self.0))
    }
}

/// Refers to a [`ShaderSurface`] without keeping it alive.
#[derive(Clone, Debug)]
pub struct WeakShaderSurface(Weak<ShaderSurfaceState>);

impl WeakShaderSurface {
    /// Whether this refers to that surface.
    pub fn is(&self, surface: &ShaderSurface) -> bool {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(&surface.0))
    }

    /// Whether the surface still exists.
    pub fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}
