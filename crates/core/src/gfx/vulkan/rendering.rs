//! What each pass renders into, without render pass objects or framebuffers.
//!
//! Every graphics pass opens a rendering instance with dynamic rendering, which
//! replaces three things this module now owns between them: each pass's
//! `RenderPass`, its `Framebuffer`, and the positional clear list that had to
//! match the framebuffer's attachment order.
//!
//! Two consequences shape what is here. Load and store ops are decided at record
//! time, so a pass that keeps what its target held differs from one that clears
//! it by a field rather than by a render pass object. And attachment layouts are
//! stated per
//! attachment, so the read-only prepass depth that `oit.rs`, `refraction.rs` and
//! the one-sample forward pass borrow is one field rather than three hand-built
//! `RenderPassCreateInfo`s.
//!
//! A depth target whose format has a stencil is attached as both the depth and
//! the stencil attachment, one view in one layout: without
//! `separateDepthStencilLayouts` the two must agree, and the layout is the one
//! the graph's access names — `Access::StencilAttachment`'s when the depth is
//! read-only and the stencil written.
//!
//! [`VK_KHR_dynamic_rendering`]: https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_dynamic_rendering.html

use glam::Vec3;
use vulkano::format::Format;
use vulkano::image::ImageAspects;
use vulkano::pipeline::graphics::subpass::PipelineRenderingCreateInfo;

use super::frame::{FrameIds, PassBody};
use crate::gfx::images::ImageTable;
use crate::gfx::rhi::{
    ColorAttachment, DepthAttachment, LoadOp, RenderTargets, StencilAttachment, StoreOp,
    TextureViewId,
};

/// The formats a pipeline will be used with.
///
/// The whole of what a pipeline needs to know about its target. Each pass module
/// builds its own from the format constants it already declares, so a format
/// still has exactly one definition. A depth format with a stencil is the
/// stencil attachment's too, as `begin_pass` attaches it.
pub(super) fn pipeline_info(
    color: &[Format],
    depth: Option<Format>,
) -> PipelineRenderingCreateInfo {
    PipelineRenderingCreateInfo {
        color_attachment_formats: color.iter().copied().map(Some).collect(),
        depth_attachment_format: depth,
        stencil_attachment_format: depth
            .filter(|format| format.aspects().intersects(ImageAspects::STENCIL)),
        ..Default::default()
    }
}

/// A colour attachment that is cleared, drawn into, and kept.
fn cleared(target: TextureViewId, clear: [f32; 4]) -> ColorAttachment {
    ColorAttachment {
        target,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear,
        resolve: None,
    }
}

/// A colour attachment whose previous contents do not matter and which is
/// entirely rewritten — the swapchain image, and the target of a full-screen
/// pass whose fragment shader writes its output on every path.
fn overwritten(target: TextureViewId) -> ColorAttachment {
    ColorAttachment {
        target,
        load: LoadOp::DontCare,
        store: StoreOp::Store,
        clear: [0.0; 4],
        resolve: None,
    }
}

/// A deferred target whose draws write every pixel a later pass reads, and
/// no other: the sky's are left undefined, and every reader of this target
/// is stencil-tested off them. `overwritten`'s ops, kept apart because what
/// makes them safe is the stencil and not the shader.
fn written_where_read(target: TextureViewId) -> ColorAttachment {
    overwritten(target)
}

/// A colour attachment drawn over what an earlier pass left in it.
fn drawn_over(target: TextureViewId) -> ColorAttachment {
    ColorAttachment {
        target,
        load: LoadOp::Load,
        store: StoreOp::Store,
        clear: [0.0; 4],
        resolve: None,
    }
}

/// A multisampled colour attachment that is cleared, drawn into, resolved into
/// `resolve`, and then discarded.
///
/// `DontCare` on the multisampled image is the point of it: nothing reads the
/// samples after the resolve, so on a tiler they never reach memory at all, and
/// the image carries `TRANSIENT_ATTACHMENT` for that reason.
fn resolved(target: TextureViewId, resolve: TextureViewId, clear: [f32; 4]) -> ColorAttachment {
    ColorAttachment {
        target,
        load: LoadOp::Clear,
        store: StoreOp::DontCare,
        clear,
        resolve: Some(resolve),
    }
}

/// A depth attachment this pass rasterises for itself: cleared to far, tested
/// and written, and discarded at the end because nothing samples it.
fn depth_scratch(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        target,
        load: LoadOp::Clear,
        store: StoreOp::DontCare,
        clear: crate::gfx::depth::CLEAR,
        read_only: false,
        stencil: None,
    }
}

/// A depth attachment that is cleared, written, and kept for later passes to
/// sample — the geometry prepass's. `clear` is the
/// far plane in that map's own convention, which a camera and a shadow map do
/// not share; see [`crate::gfx::depth`].
fn depth_written(target: TextureViewId, clear: f32) -> DepthAttachment {
    DepthAttachment {
        target,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear,
        read_only: false,
        stencil: None,
    }
}

/// The G-buffer's depth: every texel written by a full-screen draw and kept,
/// with its stencil cleared to zero (the sky's shading model) and kept beside
/// it.
fn depth_stencil_written(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        stencil: Some(StencilAttachment {
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: 0,
            read_only: false,
        }),
        ..depth_overwritten(target)
    }
}

/// A depth attachment every pixel of which a full-screen draw writes, and
/// which is kept.
fn depth_overwritten(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        load: LoadOp::DontCare,
        ..depth_written(target, crate::gfx::depth::CLEAR)
    }
}

/// A depth attachment drawn into over what a pass before wrote, and kept: the
/// basepass's after the deferred prepass.
fn depth_drawn_over(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        load: LoadOp::Load,
        ..depth_written(target, crate::gfx::depth::CLEAR)
    }
}

/// A depth attachment drawn into over what it already holds, and kept: a shadow
/// atlas, most of whose tiles a frame leaves as they were.
fn depth_kept(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        target,
        load: LoadOp::Load,
        store: StoreOp::Store,
        clear: crate::gfx::depth::SHADOW_CLEAR,
        read_only: false,
        stencil: None,
    }
}

/// The geometry prepass's depth, borrowed by a later pass that tests against it
/// and never writes it.
///
/// Stored rather than `DontCare`: nothing was written, and `DontCare` would
/// license a driver to leave the depth undefined for the passes that read it
/// afterwards — which is most of them.
fn depth_borrowed(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        target,
        load: LoadOp::Load,
        store: StoreOp::Store,
        clear: 0.0,
        read_only: true,
        stencil: None,
    }
}

/// A stencil a pass clears, marks and tests for itself, its depth unused.
fn stencil_scratch(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        target,
        load: LoadOp::DontCare,
        store: StoreOp::DontCare,
        clear: crate::gfx::depth::CLEAR,
        read_only: false,
        stencil: Some(StencilAttachment {
            load: LoadOp::Clear,
            store: StoreOp::DontCare,
            clear: 0,
            read_only: false,
        }),
    }
}

/// The G-buffer's depth borrowed read-only with its stencil written: kept
/// for every later reader of either.
fn depth_stencil_marked(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        stencil: Some(StencilAttachment {
            load: LoadOp::Load,
            store: StoreOp::Store,
            clear: 0,
            read_only: false,
        }),
        ..depth_borrowed(target)
    }
}

/// The G-buffer's depth and stencil borrowed for a stencil test alone.
fn depth_stencil_borrowed(target: TextureViewId) -> DepthAttachment {
    DepthAttachment {
        stencil: Some(StencilAttachment {
            load: LoadOp::Load,
            store: StoreOp::Store,
            clear: 0,
            read_only: true,
        }),
        ..depth_borrowed(target)
    }
}

/// What one graphics pass renders into, or `None` for a compute pass or one
/// recorded outside the executor.
///
/// Replaces `PassFramebuffers::build` and `clear_values` together: an attachment
/// carries its own clear, so there is no positional list to keep in step with a
/// framebuffer, and no telling four forward shapes apart by counting
/// attachments.
pub(super) fn rendering_info(
    ids: &FrameIds,
    images: &ImageTable,
    swapchain: TextureViewId,
    body: PassBody,
    background: Vec3,
    skybox: bool,
) -> Option<RenderTargets> {
    let color_only = |attachment: ColorAttachment| RenderTargets {
        colors: vec![attachment],
        depth: None,
    };

    Some(match body {
        // Flat +Z in the normal buffer, no motion in the velocity buffer, far in
        // depth. Zero velocity is what the sky and any unrasterised pixel are
        // left with, and the resolve reads that as "reproject with the camera
        // alone" rather than as a stationary surface.
        //
        // A black `f0` at zero roughness in the material target, so a pixel
        // nothing rasterised reflects nothing rather than mirroring the sky at
        // whatever the previous contents implied.
        PassBody::GeometryPrepass => {
            let prepass = ids.prepass.expect("prepass without its resources");
            RenderTargets {
                colors: vec![
                    cleared(images.texture(prepass.normal), [0.5, 0.5, 1.0, 0.0]),
                    cleared(images.texture(prepass.velocity), [0.0; 4]),
                    cleared(images.texture(prepass.material), [0.0; 4]),
                ],
                depth: Some(depth_written(
                    images.texture(prepass.depth),
                    crate::gfx::depth::CLEAR,
                )),
            }
        }
        // The prepass's clears for the two targets it shares, and zero for the
        // rest: zero is the sky in every field of the albedo, surface and
        // emissive targets, and the resolve decodes it to the black `f0` at
        // zero roughness the prepass clears its material to. Those four are
        // read on the sky's pixels: the velocity and the normal by every
        // screen-space pass, the albedo and the surface by the resolve and the
        // stencil, which is what makes them the sky's.
        //
        // The second normal is not cleared: the basepass writes it wherever it
        // writes the surface target, and only the lighting, stencil tested to
        // those pixels, and the decals, which discard the sky by its depth
        // first, read it. Nor is the emissive in a frame that does not
        // diffuse, for the same reason with the composite as a reader too;
        // one that does blurs it across the silhouette and masks its taps by
        // the zero radius the sky clears to.
        //
        // The emissive is not the basepass's at all, but flagged content's
        // (`vulkan::gbuffer`), which leaves every other surface's unwritten:
        // so whichever of the flagged node and the lighting attaches it first
        // clears it to zero, the emission and the radius of every surface
        // that has neither, in every frame.
        //
        // At two samples these are the two-sample targets, cleared alike:
        // the multisampled resolve copies the velocity's and the normal's
        // clears on, and the stencil reads the surface's sample by sample.
        // Depth alone, cleared to far, for the basepass to draw over.
        PassBody::DeferredPrepass => RenderTargets {
            colors: Vec::new(),
            depth: Some(depth_written(
                images.texture(
                    ids.drawn_gbuffer()
                        .expect("a prepass without its depth")
                        .depth,
                ),
                crate::gfx::depth::CLEAR,
            )),
        },
        // The velocity cleared for the basepass, which then loads it, and the
        // depth as the basepass would take it.
        PassBody::DeferredPrepassMotion => {
            let gbuffer = ids
                .drawn_gbuffer()
                .expect("a motion prepass without its G-buffer");
            let depth = images.texture(gbuffer.depth);
            RenderTargets {
                colors: vec![cleared(images.texture(gbuffer.velocity), [0.0; 4])],
                depth: Some(if ids.deferred_prepass {
                    depth_drawn_over(depth)
                } else {
                    depth_written(depth, crate::gfx::depth::CLEAR)
                }),
            }
        }
        PassBody::Basepass => {
            let gbuffer = ids
                .drawn_gbuffer()
                .expect("a basepass without its G-buffer");
            let depth = images.texture(gbuffer.depth);
            let velocity = images.texture(gbuffer.velocity);
            let mut colors = Vec::with_capacity(5);
            colors.extend([
                if ids.deferred_flagged {
                    drawn_over(velocity)
                } else {
                    cleared(velocity, [0.0; 4])
                },
                cleared(images.texture(gbuffer.normal), [0.5, 0.5, 1.0, 0.0]),
                cleared(images.texture(gbuffer.albedo), [0.0; 4]),
                cleared(images.texture(gbuffer.surface), [0.0; 4]),
            ]);
            if ids.deferred_decals {
                colors.push(written_where_read(images.texture(gbuffer.dual_normal)));
            }
            RenderTargets {
                colors,
                depth: Some(if ids.deferred_prepass || ids.deferred_flagged {
                    depth_drawn_over(depth)
                } else {
                    depth_written(depth, crate::gfx::depth::CLEAR)
                }),
            }
        }
        // Over what the basepass left, but the emissive, cleared as above, and
        // the second normal where the basepass did not attach it, cleared to
        // a normal facing the camera: the kind in its alpha is then never a
        // direction, whatever reads an unflagged pixel of it.
        PassBody::BasepassFlagged => {
            let gbuffer = ids
                .drawn_gbuffer()
                .expect("flagged content without its G-buffer");
            RenderTargets {
                colors: vec![
                    drawn_over(images.texture(gbuffer.velocity)),
                    drawn_over(images.texture(gbuffer.normal)),
                    drawn_over(images.texture(gbuffer.albedo)),
                    drawn_over(images.texture(gbuffer.surface)),
                    cleared(images.texture(gbuffer.emissive), [0.0; 4]),
                    if ids.deferred_decals {
                        drawn_over(images.texture(gbuffer.dual_normal))
                    } else {
                        cleared(images.texture(gbuffer.dual_normal), [0.5, 0.5, 1.0, 0.0])
                    },
                ],
                depth: Some(depth_drawn_over(images.texture(gbuffer.depth))),
            }
        }
        // Blended over what the basepass wrote, and kept for the resolve and
        // the lighting.
        PassBody::DeferredDecals => {
            let gbuffer = ids
                .drawn_gbuffer()
                .expect("the decals without their G-buffer");
            RenderTargets {
                colors: vec![
                    drawn_over(images.texture(gbuffer.albedo)),
                    drawn_over(images.texture(gbuffer.normal)),
                ],
                depth: None,
            }
        }
        // Cut into what the basepass wrote where a decal covers enough of it,
        // and kept elsewhere.
        PassBody::DeferredDecalIds => {
            let gbuffer = ids
                .drawn_gbuffer()
                .expect("the decals without their G-buffer");
            RenderTargets {
                colors: vec![
                    drawn_over(images.texture(gbuffer.surface)),
                    drawn_over(images.texture(gbuffer.dual_normal)),
                ],
                depth: None,
            }
        }
        // One triangle over every target and the depth, which
        // `deferred_msaa_resolve.frag` writes on every path.
        PassBody::DeferredMsaaResolve => {
            let prepass = ids.prepass.expect("a resolve without the prepass");
            let gbuffer = ids.gbuffer.expect("a resolve without its G-buffer");
            let edges = gbuffer
                .msaa
                .expect("the multisampled resolve without its samples")
                .edges;
            let colors = [gbuffer.velocity, gbuffer.normal, prepass.material, edges]
                .into_iter()
                .chain(gbuffer.detail_depth)
                .map(|target| overwritten(images.texture(target)))
                .collect();
            RenderTargets {
                colors,
                depth: Some(depth_overwritten(images.texture(prepass.depth))),
            }
        }
        // Every sample's depth written by the copy, and the stencil cleared
        // beside it, as the resolve leaves them at one sample.
        PassBody::DeferredSampleDepth => RenderTargets {
            colors: Vec::new(),
            depth: Some(depth_stencil_written(
                images.texture(
                    ids.gbuffer
                        .expect("the sample depth without its G-buffer")
                        .depth,
                ),
            )),
        },
        // One triangle over both targets, which `deferred_resolve.frag` writes
        // on every path.
        PassBody::DeferredResolve => {
            let prepass = ids
                .prepass
                .expect("a resolve without the prepass it writes");
            let gbuffer = ids.gbuffer.expect("a resolve without its G-buffer");
            let mut colors = vec![overwritten(images.texture(prepass.material))];
            if let Some(detail) = gbuffer.detail_depth {
                colors.push(overwritten(images.texture(detail)));
            }
            RenderTargets {
                colors,
                depth: Some(depth_stencil_written(images.texture(gbuffer.depth))),
            }
        }
        // The G-buffer's depth with its stencil written under it, kept for the
        // lighting and the composite that test it.
        PassBody::DeferredStencil => {
            let gbuffer = ids.gbuffer.expect("the stencil without its G-buffer");
            RenderTargets {
                colors: Vec::new(),
                depth: Some(depth_stencil_marked(images.texture(gbuffer.depth))),
            }
        }
        // Not cleared: the first draw writes both channels of every surface
        // pixel, unblended, and the mark and the sun's draws that read it are
        // stencil-tested to those. The stencil is attached as the lighting's
        // is, which is how the graph declares it. At two samples the mask's
        // draws write every pixel between them, and test a stencil of their
        // own that the first clears and marks the edges in.
        PassBody::DeferredShadowMask => {
            let gbuffer = ids.gbuffer.expect("the shadow mask without its G-buffer");
            let mask = images.texture(
                ids.shadow_mask
                    .expect("a shadow mask pass without its mask"),
            );
            match ids.shadow_mask_stencil {
                Some(stencil) => RenderTargets {
                    colors: vec![overwritten(mask)],
                    depth: Some(stencil_scratch(images.texture(stencil))),
                },
                None => RenderTargets {
                    colors: vec![written_where_read(mask)],
                    depth: Some(depth_stencil_marked(images.texture(gbuffer.depth))),
                },
            }
        }
        // The diffuse light onto the emissive flagged content left, or onto
        // zero where none was drawn. The specular
        // is not cleared: each model's ambient draw writes it unblended over
        // that model's pixels, every frame, before anything adds to it, and
        // the composite reads it only where the stencil has a model. The
        // light volumes count into the stencil and leave it as they found it.
        PassBody::DeferredLighting => {
            let gbuffer = ids.gbuffer.expect("the lighting without its G-buffer");
            let specular = ids
                .deferred_specular
                .expect("the lighting without its specular target");
            RenderTargets {
                colors: vec![
                    if ids.deferred_flagged {
                        drawn_over(images.texture(gbuffer.emissive))
                    } else {
                        cleared(images.texture(gbuffer.emissive), [0.0; 4])
                    },
                    written_where_read(images.texture(specular)),
                ],
                depth: Some(depth_stencil_marked(images.texture(gbuffer.depth))),
            }
        }
        // Cleared to the background the forward pass clears to, which is what
        // a frame with no sky to draw shows there: the stencil keeps the sum
        // off those pixels. Not cleared when the skybox draws, since its
        // triangle then writes every pixel the stencil keeps the sum off,
        // and the two leave none between them. Sample by sample, in a frame
        // drawn at two, but for the repeated samples neither writes, which
        // the lit frame's resolve never reads.
        PassBody::DeferredComposite => {
            let gbuffer = ids.gbuffer.expect("the composite without its G-buffer");
            let color = images.texture(gbuffer.msaa.map_or(ids.hdr_color, |msaa| msaa.lit));
            RenderTargets {
                colors: vec![if skybox {
                    overwritten(color)
                } else {
                    cleared(color, [background.x, background.y, background.z, 1.0])
                }],
                depth: Some(depth_stencil_borrowed(images.texture(gbuffer.depth))),
            }
        }
        // Over the composite, which the stencil keeps the sky off.
        PassBody::DeferredSky => {
            let gbuffer = ids.gbuffer.expect("the sky without its G-buffer");
            let color = gbuffer.msaa.map_or(ids.hdr_color, |msaa| msaa.lit);
            RenderTargets {
                colors: vec![drawn_over(images.texture(color))],
                depth: Some(depth_stencil_borrowed(images.texture(gbuffer.depth))),
            }
        }
        // Every pixel written by the one triangle that averages the samples.
        PassBody::DeferredLitResolve => color_only(overwritten(images.texture(ids.hdr_color))),
        // Not cleared: each of these three is one triangle over its whole
        // target, drawn by a fragment shader that writes its output before
        // every `return` and never discards, so a clear is traffic the draw
        // then overwrites. `a_target_left_uncleared_is_written_everywhere`
        // holds the half of that a compiler can see.
        PassBody::SsaoResolve => {
            let ssao = ids.ssao.expect("SSAO pass without SSAO resources");
            color_only(overwritten(images.texture(ssao.raw_ao)))
        }
        PassBody::SsaoBlur => {
            let ssao = ids.ssao.expect("SSAO pass without SSAO resources");
            color_only(overwritten(images.texture(ssao.ao)))
        }
        PassBody::ReactiveMask => color_only(overwritten(
            images.texture(
                ids.vendor_resolve
                    .and_then(|vendor| vendor.reactive)
                    .expect("a reactive mask pass without its mask"),
            ),
        )),
        PassBody::ContactShadows => color_only(overwritten(
            images.texture(
                ids.contact_shadows
                    .expect("contact shadow pass without its mask"),
            ),
        )),
        // Four render passes and four framebuffers, now two independent
        // questions: does this frame resolve, and does it diffuse.
        //
        // The diffusible clear is the feature's mask — the skybox and debug
        // lines write nothing to that attachment, and a zero radius is exactly
        // "nothing scattered here".
        PassBody::Forward => {
            let color = [background.x, background.y, background.z, 1.0];
            let diffusible = [0.0; 4];
            let sss = ids.subsurface;
            match ids.msaa {
                Some(msaa) => {
                    let mut colors = vec![resolved(
                        images.texture(msaa.hdr),
                        images.texture(ids.hdr_color),
                        color,
                    )];
                    if let Some(sss) = sss {
                        colors.push(resolved(
                            images.texture(
                                sss.msaa_diffusible
                                    .expect("a multisampled frame resolves its diffusible"),
                            ),
                            images.texture(sss.diffusible),
                            diffusible,
                        ));
                    }
                    RenderTargets {
                        colors,
                        depth: Some(depth_scratch(images.texture(msaa.depth))),
                    }
                }
                // One sample: no resolve, so `hdr_color` is the colour
                // attachment itself and is stored; and the depth is the
                // prepass's, borrowed for the `EQUAL` test.
                None => {
                    let mut colors = vec![cleared(images.texture(ids.hdr_color), color)];
                    if let Some(sss) = sss {
                        colors.push(cleared(images.texture(sss.diffusible), diffusible));
                    }
                    RenderTargets {
                        colors,
                        depth: Some(depth_borrowed(
                            images.texture(
                                ids.prepass
                                    .expect("a one-sample forward pass borrows the prepass depth")
                                    .depth,
                            ),
                        )),
                    }
                }
            }
        }
        // Nothing accumulated, and everything revealed. The second is the one
        // that matters: revealage is a running *product* of `1 - alpha`, so a
        // clear of zero would hide the opaque frame everywhere rather than
        // nowhere.
        PassBody::OitAccumulate => {
            let oit = ids
                .transparency
                .expect("transparency pass without its targets");
            let prepass = ids
                .prepass
                .expect("the graph scheduled transparency with no prepass");
            RenderTargets {
                colors: vec![
                    cleared(images.texture(oit.accum), [0.0; 4]),
                    cleared(images.texture(oit.reveal), [1.0, 0.0, 0.0, 0.0]),
                ],
                depth: Some(depth_borrowed(images.texture(prepass.depth))),
            }
        }
        // Nothing covered, so nothing replaced: the composite reads this as the
        // frame's own colour showing through in full. Zero rather than one is
        // what makes it an `over` of nothing instead of a black wall.
        PassBody::RefractionDraw => {
            let refraction = ids.refraction.expect("refraction pass without its targets");
            let prepass = ids
                .prepass
                .expect("the graph scheduled refraction with no prepass");
            RenderTargets {
                colors: vec![cleared(images.texture(refraction.accum), [0.0; 4])],
                depth: Some(depth_borrowed(images.texture(prepass.depth))),
            }
        }
        // Loaded rather than cleared, both of them: a view the frame does not
        // touch is sampled from the texels it already has, and
        // `ShadowPass::record` clears the tiles it redraws.
        PassBody::ShadowStatic => RenderTargets {
            colors: Vec::new(),
            depth: Some(depth_kept(
                images.texture(
                    ids.shadow_static
                        .expect("the cached shadow pass without its atlas"),
                ),
            )),
        },
        PassBody::Shadows => RenderTargets {
            colors: Vec::new(),
            depth: Some(depth_kept(images.texture(
                ids.shadow_atlas.expect("the shadow pass without its atlas"),
            ))),
        },
        // The acquired swapchain image, every pixel of which the tonemap writes.
        PassBody::Tonemap | PassBody::RayDebug => color_only(overwritten(swapchain)),
        // Cleared to "nothing outlined".
        PassBody::OutlineMask => color_only(cleared(
            images.texture(
                ids.outline_mask
                    .expect("an outline mask pass without its mask"),
            ),
            [0.0; 4],
        )),
        // The tonemapped frame, which the game's UI, the outline and the
        // handles are drawn over.
        PassBody::Ui | PassBody::Outline | PassBody::Gizmo => color_only(drawn_over(swapchain)),
        // Over the frame and behind its depth, or on a cleared one with none;
        // and its screenshot twin the same, into the screenshot.
        PassBody::Wireframe | PassBody::ScreenshotWireframe => {
            let (mode, depth) = ids.wireframe.expect("a wireframe pass without its mode");
            let target = match body {
                PassBody::Wireframe => swapchain,
                _ => images.texture(ids.screenshot.expect("a screenshot pass without its image")),
            };
            let color = match mode {
                super::wireframe::Wireframe::OverShaded => drawn_over(target),
                super::wireframe::Wireframe::Alone => cleared(target, super::wireframe::BACKGROUND),
            };
            RenderTargets {
                colors: vec![color],
                depth: match depth {
                    Some(super::frame::EdgeDepth::Attached(depth)) => {
                        Some(depth_borrowed(images.texture(depth)))
                    }
                    Some(super::frame::EdgeDepth::Sampled(_)) | None => None,
                },
            }
        }
        // Cleared to nothing drawn, which the resolve reads as no coverage, and
        // a depth of its own that nothing samples.
        PassBody::MaterialPreview => {
            let ids = ids
                .material_preview
                .expect("a material preview pass without its targets");
            RenderTargets {
                colors: vec![cleared(images.texture(ids.hdr), [0.0; 4])],
                depth: Some(depth_scratch(images.texture(ids.depth))),
            }
        }
        // Every pixel written, as the tonemap writes the window's.
        PassBody::Screenshot => color_only(overwritten(
            images.texture(ids.screenshot.expect("a screenshot pass without its image")),
        )),
        // Over that, as each twin draws over the window's.
        PassBody::ScreenshotUi | PassBody::ScreenshotOutline | PassBody::ScreenshotGizmo => {
            color_only(drawn_over(images.texture(
                ids.screenshot.expect("a screenshot pass without its image"),
            )))
        }
        // Every pixel written by the full-screen resolve.
        PassBody::MaterialPreviewResolve => color_only(overwritten(
            images.texture(
                ids.material_preview
                    .expect("a material preview resolve without its output")
                    .output,
            ),
        )),
        // Dispatches.
        PassBody::OcclusionHiz
        | PassBody::SsrHiz
        | PassBody::SsrSource
        | PassBody::SsrTrace
        | PassBody::SsrResolve
        | PassBody::FogLight
        | PassBody::FogScatter
        | PassBody::FogIntegrate
        | PassBody::SubsurfaceBlurHorizontal
        | PassBody::SubsurfaceBlurVertical
        | PassBody::SubsurfaceComposite
        | PassBody::OitComposite
        | PassBody::DeferredSeparate
        | PassBody::SmaaEdges
        | PassBody::SmaaWeights
        | PassBody::SmaaBlend
        | PassBody::TssmaaResolve
        | PassBody::RefractionScene
        | PassBody::RefractionComposite
        | PassBody::TaaResolve
        | PassBody::VendorResolve
        | PassBody::DofPrefilter
        | PassBody::DofTileMax
        | PassBody::DofGather
        | PassBody::DofComposite
        | PassBody::MotionBlurTileMax
        | PassBody::MotionBlurNeighbourMax
        | PassBody::MotionBlurGather
        | PassBody::MotionBlurPack
        | PassBody::MotionBlurDisplayGather
        | PassBody::MotionBlurSmooth
        | PassBody::LuminanceHistogram
        | PassBody::LuminanceAverage
        | PassBody::UpscalerExposure
        | PassBody::BloomPrefilter
        | PassBody::BloomDownsample(_)
        | PassBody::BloomUpsample(_)
        | PassBody::ObjectRows
        | PassBody::Skin
        | PassBody::CullReset
        | PassBody::Cull
        | PassBody::RayMeshes
        | PassBody::RayScene
        | PassBody::PathTrace
        | PassBody::GiTrace
        | PassBody::GiCacheCompact
        | PassBody::GiUpdate
        | PassBody::GiCacheShade
        | PassBody::GiGather
        | PassBody::GiGatherTemporal
        | PassBody::GiGatherBlur { .. }
        | PassBody::GiGatherUpscale => return None,
    })
}

#[cfg(all(test, feature = "shader-compiler"))]
mod tests {
    use crate::gfx::shaders::ShaderId;
    use crate::gfx::surface::discards;

    /// A target that is not cleared keeps whatever the last frame left in it
    /// wherever its pass does not write. A full-screen fragment shader stops
    /// writing in one way a compiler can see, and this is it; a `return` that
    /// leaves the output unset is the other, and only reading the shader finds
    /// that one.
    #[test]
    fn a_target_left_uncleared_is_written_everywhere() {
        // The cutout prepass is how this knows the scan sees a discard at all.
        assert!(discards(ShaderId::PrepassFragMasked.blob().spirv) > 0);
        for shader in [
            ShaderId::SsaoFrag,
            ShaderId::SsaoBlurFrag,
            ShaderId::ContactShadowsFrag,
            ShaderId::DeferredMsaaResolveFrag,
            ShaderId::DeferredMsaaResolveFragDetail,
            ShaderId::DeferredResolveFrag,
            ShaderId::DeferredResolveFragDetail,
            ShaderId::DeferredLightFrag,
            ShaderId::DeferredLightFragClearCoat,
            ShaderId::DeferredLightFragSheen,
            ShaderId::DeferredLightFragAnisotropy,
            ShaderId::DeferredLightFragSubsurface,
            ShaderId::DeferredLightFragMsaa,
            ShaderId::DeferredLightFragClearCoatMsaa,
            ShaderId::DeferredLightFragSheenMsaa,
            ShaderId::DeferredLightFragAnisotropyMsaa,
            ShaderId::DeferredLightFragSubsurfaceMsaa,
            ShaderId::DeferredLightFragShadowMask,
            ShaderId::DeferredLightFragShadowMaskMsaa,
            ShaderId::DeferredCompositeFrag,
            ShaderId::DeferredCompositeFragMsaa,
            ShaderId::DeferredCompositeFragMsaaEdges,
            ShaderId::DeferredLitResolveFrag,
            ShaderId::SkyboxFrag,
        ] {
            let blob = shader.blob();
            assert_eq!(
                discards(blob.spirv),
                0,
                "{} discards, and its target is not cleared: either it stops, or \
                 `rendering_info` clears that target again",
                blob.name
            );
        }
    }
}
