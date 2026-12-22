use std::slice;

use anyhow::{Context, Result};
use gpui::{
    PaintSurface, ShaderContent, ShaderSurface, ShaderSurfaceFrame, ShaderSurfacePlacement,
    WeakShaderSurface,
};
use gpui_util::ResultExt;
use windows::Win32::{
    Foundation::S_OK,
    Graphics::{
        Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        Direct3D11::{
            D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET,
            D3D11_BIND_SHADER_RESOURCE, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE,
            D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_TEXTURE2D_DESC,
            D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_VIEWPORT, ID3D11BlendState,
            ID3D11Buffer, ID3D11DepthStencilState, ID3D11Device, ID3D11DeviceContext,
            ID3D11PixelShader, ID3D11Query, ID3D11RenderTargetView, ID3D11SamplerState,
            ID3D11ShaderResourceView, ID3D11VertexShader,
        },
        Dxgi::Common::{DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_SAMPLE_DESC},
    },
};

use crate::directx_renderer::{
    create_blend_state, create_depth_stencil_state, create_fragment_shader,
    create_opaque_blend_state, create_vertex_shader, update_buffer,
};

/// What's needed to draw each of the shader surfaces that applications made.
#[derive(Default)]
pub(crate) struct ShaderSurfaces {
    /// `None` for ones whose shaders don't work.
    opened: Vec<(WeakShaderSurface, Option<OpenedSurface>)>,
}

struct OpenedSurface {
    vertex: ID3D11VertexShader,
    image: ID3D11PixelShader,
    window: ID3D11PixelShader,
    image_blend: ID3D11BlendState,
    window_blend: ID3D11BlendState,
    depth_stencil: ID3D11DepthStencilState,
    placement: Option<ID3D11Buffer>,
    params: Option<ID3D11Buffer>,
    params_len: usize,
    /// Only while it's on the window.
    target: Option<ImageTarget>,
    /// Tells when the graphics card is done with the last image.
    done: ID3D11Query,
}

struct ImageTarget {
    render: Option<ID3D11RenderTargetView>,
    read: Option<ID3D11ShaderResourceView>,
    size: [i32; 2],
    /// The number of the frame that's in it.
    frame: u64,
}

impl ShaderSurfaces {
    /// Forget all of them, because their device is gone.
    pub(crate) fn clear(&mut self) {
        self.opened.clear();
    }

    /// Draws the images that have a new frame, and frees those of surfaces that
    /// aren't shown. Leaves its own render target set.
    pub(crate) fn draw_images(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        surfaces: &[PaintSurface],
    ) {
        self.opened.retain_mut(|(weak, opened)| {
            if let Some(opened) = opened
                && !surfaces.iter().any(|surface| {
                    matches!(&surface.content, ShaderContent::Surface(shader) if weak.is(shader))
                })
            {
                opened.target = None;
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
                    let opened = OpenedSurface::new(device, shader)
                        .context("Creating the shaders of a surface");
                    let opened = Self::keep_if_ok(device, shader, opened);
                    self.opened.push((shader.downgrade(), opened));
                    self.opened.len() - 1
                }
            };
            let entry = &mut self.opened[ix].1;
            if let Some(opened) = entry {
                let drawn = shader
                    .with_frame(|frame| opened.draw_image(device, context, frame))
                    .context("Drawing the image of a shader surface");
                if Self::keep_if_ok(device, shader, drawn).is_none() {
                    *entry = None;
                }
            }
        }
    }

    fn keep_if_ok<T>(device: &ID3D11Device, shader: &ShaderSurface, of: Result<T>) -> Option<T> {
        let of = of.log_err();
        // If the device was lost, it's tried again on the next one.
        // SAFETY: a plain query of a live device.
        if of.is_none() && unsafe { device.GetDeviceRemovedReason() }.is_ok() {
            shader.mark_unusable();
        }
        of
    }

    /// Draws one on the window. Changes the viewport and the pixel shader's
    /// constant buffers, which the caller has to restore.
    pub(crate) fn draw_on_window(
        &self,
        context: &ID3D11DeviceContext,
        sampler: &Option<ID3D11SamplerState>,
        surface: &PaintSurface,
        window: D3D11_VIEWPORT,
        depth: f32,
    ) -> Result<()> {
        let ShaderContent::Surface(shader) = &surface.content else {
            return Ok(());
        };
        let mut opened = self.opened.iter();
        let opened = opened.find(|(weak, _)| weak.is(shader));
        let Some((_, Some(opened))) = opened else {
            return Ok(());
        };
        let Some(target) = &opened.target else {
            return Ok(());
        };
        let visible = surface.bounds.intersect(&surface.content_mask.bounds);
        let [left, top] = [visible.left(), visible.top()].map(|at| at.as_f32().round().max(0.));
        let right = visible.right().as_f32().round().min(window.Width);
        let bottom = visible.bottom().as_f32().round().min(window.Height);
        if right <= left || bottom <= top {
            return Ok(());
        }
        opened.place(
            context,
            ShaderSurfacePlacement {
                origin: [
                    surface.bounds.left().as_f32(),
                    surface.bounds.top().as_f32(),
                ],
                size: [
                    surface.bounds.size.width.as_f32(),
                    surface.bounds.size.height.as_f32(),
                ],
                opacity: surface.opacity,
                ..Default::default()
            },
        )?;
        let viewport = D3D11_VIEWPORT {
            TopLeftX: left,
            TopLeftY: top,
            Width: right - left,
            Height: bottom - top,
            MinDepth: depth,
            MaxDepth: depth,
        };
        opened.set_pipeline(context, &opened.window, &opened.window_blend);
        // SAFETY: plain Direct3D calls, with slices of locals and fields.
        unsafe {
            context.RSSetViewports(Some(&[viewport]));
            context.PSSetSamplers(0, Some(slice::from_ref(sampler)));
            context.PSSetShaderResources(0, Some(slice::from_ref(&target.read)));
            context.Draw(3, 0);
            context.PSSetShaderResources(0, Some(&[None]));
        }
        Ok(())
    }
}

impl OpenedSurface {
    fn new(device: &ID3D11Device, shader: &ShaderSurface) -> Result<Self> {
        let program = shader.program();
        let desc = D3D11_QUERY_DESC {
            Query: D3D11_QUERY_EVENT,
            MiscFlags: 0,
        };
        let mut done = None;
        // SAFETY: the pointers are to locals that outlive the call.
        unsafe { device.CreateQuery(&desc, Some(&mut done))? };
        Ok(Self {
            vertex: create_vertex_shader(device, program.vertex)?,
            image: create_fragment_shader(device, program.image)?,
            window: create_fragment_shader(device, program.window)?,
            image_blend: create_opaque_blend_state(device)?,
            window_blend: create_blend_state(device)?,
            depth_stencil: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
            placement: create_constants(device, size_of::<ShaderSurfacePlacement>())?,
            params: None,
            params_len: 0,
            target: None,
            done: done.context("no query")?,
        })
    }

    fn draw_image(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        frame: &ShaderSurfaceFrame,
    ) -> Result<()> {
        if frame.number == 0 {
            return Ok(());
        }
        let size @ [width, height] = [frame.image_size.width.0, frame.image_size.height.0];
        match &self.target {
            Some(target) if target.frame == frame.number => return Ok(()),
            // Let the graphics card finish the last one first.
            // SAFETY: with nothing to fill in, it only says whether it's done.
            Some(target)
                if target.size == size
                    && unsafe {
                        (windows::core::Interface::vtable(context).GetData)(
                            windows::core::Interface::as_raw(context),
                            windows::core::Interface::as_raw(&self.done),
                            std::ptr::null_mut(),
                            0,
                            D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
                        )
                    } != S_OK =>
            {
                return Ok(());
            }
            Some(target) if target.size == size => {}
            _ => {
                // Free the old one before making another.
                self.target = None;
                self.target = Some(ImageTarget::new(device, size)?);
            }
        }
        if self.params.is_none() {
            self.params = create_constants(device, frame.params.len())?;
            self.params_len = frame.params.len();
        }
        anyhow::ensure!(
            self.params_len == frame.params.len(),
            "the parameters are {} bytes, after {}",
            frame.params.len(),
            self.params_len
        );
        let params = self.params.as_ref().context("no parameters")?;
        update_buffer(context, params, &frame.params)?;
        let [w, h] = size.map(|side| side as f32);
        self.place(
            context,
            ShaderSurfacePlacement {
                size: [w, h],
                opacity: 1.,
                ..Default::default()
            },
        )?;
        self.set_pipeline(context, &self.image, &self.image_blend);
        let target = self.target.as_mut().context("no image")?;
        let viewport = D3D11_VIEWPORT {
            Width: width as f32,
            Height: height as f32,
            MaxDepth: 1.,
            ..Default::default()
        };
        // SAFETY: plain Direct3D calls, with slices of locals and fields.
        unsafe {
            context.OMSetRenderTargets(Some(slice::from_ref(&target.render)), None);
            context.RSSetViewports(Some(&[viewport]));
            context.Draw(3, 0);
            context.OMSetRenderTargets(None, None);
            context.End(&self.done);
        }
        target.frame = frame.number;
        Ok(())
    }

    fn place(
        &self,
        context: &ID3D11DeviceContext,
        placement: ShaderSurfacePlacement,
    ) -> Result<()> {
        let buffer = self.placement.as_ref().context("no placement")?;
        update_buffer(context, buffer, &[placement])
    }

    fn set_pipeline(
        &self,
        context: &ID3D11DeviceContext,
        pixel: &ID3D11PixelShader,
        blend: &ID3D11BlendState,
    ) {
        // SAFETY: plain Direct3D calls, with slices of locals and fields.
        unsafe {
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            context.VSSetShader(&self.vertex, None);
            context.PSSetShader(pixel, None);
            context.PSSetConstantBuffers(0, Some(&[self.params.clone(), self.placement.clone()]));
            context.OMSetBlendState(blend, None, u32::MAX);
            context.OMSetDepthStencilState(&self.depth_stencil, 0);
        }
    }
}

impl ImageTarget {
    fn new(device: &ID3D11Device, size: [i32; 2]) -> Result<Self> {
        let [width, height] = size.map(|side| u32::try_from(side).unwrap_or(0));
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            // Finer steps than the window has, and no bigger.
            Format: DXGI_FORMAT_R10G10B10A2_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let (mut texture, mut render, mut read) = (None, None, None);
        // SAFETY: the pointers are to locals that outlive each call.
        unsafe {
            device
                .CreateTexture2D(&desc, None, Some(&mut texture))
                .with_context(|| format!("an image of {width} by {height}"))?;
            let texture: windows::Win32::Graphics::Direct3D11::ID3D11Texture2D =
                texture.context("no texture")?;
            device.CreateRenderTargetView(&texture, None, Some(&mut render))?;
            device.CreateShaderResourceView(&texture, None, Some(&mut read))?;
        }
        Ok(Self {
            render,
            read,
            size,
            frame: 0,
        })
    }
}

pub(crate) fn create_constants(device: &ID3D11Device, len: usize) -> Result<Option<ID3D11Buffer>> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: u32::try_from(len)?,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    // SAFETY: the pointers are to locals that outlive the call.
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }
        .with_context(|| format!("a constant buffer of {len} bytes"))?;
    Ok(buffer)
}

#[cfg(all(test, feature = "test-support"))]
pub(crate) mod tests {
    use gpui::{
        Bounds, ContentMask, DevicePixels, ScaledPixels, Scene, ShaderSurfaceProgram,
        WindowBackgroundAppearance, point, size,
    };
    use windows::{
        Win32::{
            Foundation::HWND,
            Graphics::Direct3D::Fxc::D3DCompile,
            UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPED,
            },
        },
        core::{PCSTR, s, w},
    };

    use super::*;
    use crate::{D3D11Renderer, D3D11Session, FontRenderingParams};

    const SOURCE: &str = "
        cbuffer Params : register(b0) { float4 color; };
        cbuffer Placement : register(b1) { float2 origin; float2 extent; float opacity; };
        Texture2D<float4> drawn : register(t0);
        SamplerState smooth : register(s0);
        float4 vertex(uint id : SV_VertexID) : SV_Position {
            return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1);
        }
        // Black on the left, the color on the right.
        float4 image(float4 at : SV_Position) : SV_Target {
            return at.x < extent.x / 2 ? float4(0, 0, 0, 1) : color;
        }
        float4 window(float4 at : SV_Position) : SV_Target {
            float2 uv = (at.xy - origin) / extent;
            return float4(drawn.Sample(smooth, uv).rgb, opacity);
        }";

    pub(crate) fn compile(source: &str, entry: PCSTR, target: PCSTR) -> &'static [u8] {
        let mut code = None;
        // SAFETY: the source is passed with its length, and the code owns as
        // many bytes as it says for as long as it's borrowed.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                None,
                None,
                None,
                entry,
                target,
                0,
                0,
                &mut code,
                None,
            )
            .unwrap();
            let code = code.unwrap();
            let bytes = slice::from_raw_parts(code.GetBufferPointer().cast(), code.GetBufferSize());
            bytes.to_vec().leak()
        }
    }

    fn surface() -> ShaderSurface {
        ShaderSurface::new(ShaderSurfaceProgram {
            vertex: compile(SOURCE, s!("vertex"), s!("vs_4_0")),
            image: compile(SOURCE, s!("image"), s!("ps_4_0")),
            window: compile(SOURCE, s!("window"), s!("ps_4_0")),
        })
    }

    fn show(surface: &ShaderSurface, color: [f32; 4], side: i32) {
        let params: Vec<u8> = color.iter().flat_map(|c| c.to_ne_bytes()).collect();
        surface.set_frame(&params, size(DevicePixels(side), DevicePixels(side)));
    }

    /// A window that is never shown, and its renderer.
    pub(crate) struct Canvas {
        window: HWND,
        pub(crate) renderer: D3D11Renderer,
    }

    impl Canvas {
        pub(crate) fn new() -> Self {
            // SAFETY: a system window class and no pointers of ours.
            let window = unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    None,
                    WS_OVERLAPPED,
                    0,
                    0,
                    64,
                    64,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .unwrap();
            let font = FontRenderingParams {
                gamma_ratios: [0.; 4],
                grayscale_enhanced_contrast: 0.,
                subpixel_enhanced_contrast: 0.,
                is_bgr: false,
            };
            let mut renderer = D3D11Session::new(true)
                .unwrap()
                .create_renderer(window, font)
                .unwrap();
            renderer.resize(size(DevicePixels(64), DevicePixels(64)));
            Self { window, renderer }
        }

        pub(crate) fn draw(&mut self, scene: &Scene) -> image::RgbaImage {
            self.renderer
                .render_to_image(scene, WindowBackgroundAppearance::Opaque)
                .unwrap()
        }
    }

    impl Drop for Canvas {
        fn drop(&mut self) {
            // SAFETY: it was made by `new` on this thread.
            unsafe { DestroyWindow(self.window) }.log_err();
        }
    }

    pub(crate) fn area(at: f32, side: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels::from(at), ScaledPixels::from(at)),
            size(ScaledPixels::from(side), ScaledPixels::from(side)),
        )
    }

    /// The surface in the middle of a white window, without its last 8 rows and
    /// columns.
    fn scene(surface: &ShaderSurface, opacity: f32) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds: area(16., 32.),
            content_mask: ContentMask {
                bounds: area(0., 40.),
            },
            content: ShaderContent::Surface(surface.clone()),
            opacity,
        });
        scene.finish();
        scene
    }

    const WHITE: [u8; 4] = [255; 4];
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    #[test]
    fn draws_new_frames_of_the_same_scene() {
        let surface = surface();
        let mut canvas = Canvas::new();
        let scene = scene(&surface, 1.);
        // Nothing yet.
        assert_eq!(canvas.draw(&scene).get_pixel(32, 32).0, WHITE);
        for (color, side) in [
            ([1., 0., 0., 1.], 8),
            ([0., 0., 1., 1.], 8),
            ([0., 1., 0., 1.], 20),
        ] {
            show(&surface, color, side);
            let image = canvas.draw(&scene);
            let expected = color.map(|c| (c * 255.) as u8);
            assert_eq!(image.get_pixel(17, 17).0, BLACK);
            for at in [36, 39] {
                assert_eq!(image.get_pixel(at, at).0, expected);
            }
            for at in [15, 40] {
                assert_eq!(image.get_pixel(at, at).0, WHITE);
            }
        }
        assert!(surface.is_usable());
    }

    #[test]
    fn follows_the_opacity_of_its_element() {
        let surface = surface();
        show(&surface, [0., 0., 0., 1.], 8);
        let image = Canvas::new().draw(&scene(&surface, 0.5));
        assert!((127..=128).contains(&image.get_pixel(32, 32).0[0]));
    }

    #[test]
    fn says_when_shaders_do_not_work() {
        let surface = ShaderSurface::new(ShaderSurfaceProgram {
            vertex: b"not a shader",
            image: b"",
            window: b"",
        });
        show(&surface, [0.; 4], 8);
        assert!(surface.is_usable());
        let image = Canvas::new().draw(&scene(&surface, 1.));
        assert_eq!(image.get_pixel(32, 32).0, WHITE);
        assert!(!surface.is_usable());
    }

    #[test]
    fn frees_what_is_not_shown() {
        let devices = crate::DirectXDevices::new().unwrap();
        let mut surfaces = ShaderSurfaces::default();
        let surface = surface();
        show(&surface, [0.; 4], 8);
        let shown = scene(&surface, 1.);
        let mut draw = |scene: &Scene| {
            surfaces.draw_images(&devices.device, &devices.device_context, &scene.surfaces);
            let mut opened = surfaces.opened.iter();
            opened
                .next()
                .map(|(_, opened)| opened.as_ref().unwrap().target.is_some())
        };
        assert_eq!(draw(&shown), Some(true));
        assert_eq!(draw(&Scene::default()), Some(false));
        assert_eq!(draw(&shown), Some(true));
        drop((shown, surface));
        assert_eq!(draw(&Scene::default()), None);
    }
}
