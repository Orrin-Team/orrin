//! The capture set both GPU backends are held to: every built-in scene and
//! every A/B pair, with the reasoning for each beside it.

use glam::Vec3;
use orrin_core::capture::{CameraMotion, CaptureSettings, Floor};
use orrin_core::scene::entities::SceneChoice;
use orrin_core::scene::{
    Camera, FogSettings, GiDebugView, GiGatherResolution, RayDebugView, RenderPath,
    ShadowDebugView, ToneCurve, Upscaling,
};

/// The warm-up of every capture the irradiance volumes light, of the half of
/// each pair they do not, and of the path-traced reference they are held
/// against. A probe averages its first fifteen updates before it keeps a fixed
/// share of its history, a grid is updated one frame in six, and a cell's
/// light reaches the probes an update after it is first used; and the
/// exposure takes longer than any of that to come down to a room lit by one
/// lamp, so a pair taken at two warm-ups is a pair at two exposures.
const GI_FRAMES: u32 = 768;

/// The camera carried sideways on the last four warm-up frames, so the
/// history the last frame reads moved as it did.
const TURN: CameraMotion = CameraMotion {
    step: Vec3::new(0.5, 0.0, 0.0),
    frames: 4,
};

/// The rig's own view, its target brought in to between the front sphere row
/// and what stands behind it, turning round it: the spheres and the ground
/// and cubes behind them slide apart at nearly one speed, some six pixels a
/// frame between them, which the reference's change of speed cannot see.
fn turning() -> CaptureSettings {
    CaptureSettings {
        render_path: RenderPath::Deferred,
        camera: Some(Camera {
            position: Vec3::new(0.0, 12.0, 22.0),
            target: Vec3::new(0.0, 5.5, 10.1),
            ..Camera::default()
        }),
        camera_motion: Some(TURN),
        ..CaptureSettings::default()
    }
}

/// [`turning`] four times as fast, so what is near the camera travels tens of
/// pixels a frame and a 180° shutter streaks it ten and more.
fn sweeping(motion_blur: bool) -> CaptureSettings {
    CaptureSettings {
        camera_motion: Some(CameraMotion {
            step: Vec3::new(2.0, 0.0, 0.0),
            frames: 4,
        }),
        motion_blur,
        ..turning()
    }
}

/// Where both fog captures stand, shared so the pair differs in one field.
///
/// Low, and looking *along* the sun rather than across it: the demo's sun points
/// down and away from `+x`/`+z`, so a ray from here has `dot(L, dir)` near 0.75
/// and the Henyey-Greenstein term at `g = 0.7` is several times its isotropic
/// value. A camera facing the other way would see the same medium at a fraction
/// of the brightness — which is the anisotropy working, and the reason a fog
/// capture cannot be taken from wherever the scene shot happens to stand.
fn fog_camera() -> Camera {
    Camera {
        position: Vec3::new(-20.0, 1.0, -4.0),
        target: Vec3::new(-11.0, 4.5, 4.0),
        ..Camera::default()
    }
}

/// The fog captures' shared settings: one medium, camera and shadows, so
/// every pair differs in the volume or the render path alone.
fn fog_capture(volumetric: bool) -> CaptureSettings {
    CaptureSettings {
        shadows: true,
        fog: Some(FogSettings {
            density: 0.04,
            height_falloff: 0.08,
            volumetric,
            ..FogSettings::default()
        }),
        camera: Some(fog_camera()),
        ..CaptureSettings::default()
    }
}

/// The reflection captures' shared settings: one camera and warm-up, so the
/// three differ in the floor alone.
fn reflective_floor(floor: Floor) -> CaptureSettings {
    CaptureSettings {
        ssr: true,
        frames: 64,
        floor: Some(floor),
        camera: Some(Camera {
            position: Vec3::new(12.5, 1.6, 12.5),
            target: Vec3::new(0.0, 0.2, 0.0),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// A reflection capture from `position` toward `target`, at an extent no
/// power of two divides.
fn reflection_view(floor: Option<Floor>, position: Vec3, target: Vec3) -> CaptureSettings {
    CaptureSettings {
        extent: [1389, 803],
        ssr: true,
        frames: 64,
        floor,
        camera: Some(Camera {
            position,
            target,
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// Where the `sun-penumbra` captures stand.
fn sun_penumbra() -> CaptureSettings {
    CaptureSettings {
        extent: [1920, 1080],
        shadows: true,
        camera: Some(Camera {
            position: Vec3::new(-2.0, 1.2, 12.5),
            target: Vec3::new(-3.5, -0.5, 8.5),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// The upscaling set's shared settings, so the five differ in the mode alone:
/// close on the leaf cards, whose cut-out edges are the thinnest in the rig,
/// the decals at their feet, and the rows of checkered cubes behind them, whose
/// texture is finer than a pixel at the back of the grid. 1080p, and long
/// enough for the three-times mode's accumulation to fill: an output pixel
/// there is sampled closely about one frame in nine.
fn upscaled(upscaling: Upscaling) -> CaptureSettings {
    CaptureSettings {
        extent: [1920, 1080],
        frames: 192,
        upscaling,
        camera: Some(Camera {
            position: Vec3::new(-16.5, 3.2, 15.5),
            target: Vec3::new(-10.5, 0.4, 5.5),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// Close on the rig's row of optional lobes, along the scene camera's own
/// bearing so each sphere is lit from the side `scene.png` shows it, with
/// every light's shadow on: the transmitted lobe reads the far face's.
fn lobe_row(render_path: RenderPath) -> CaptureSettings {
    CaptureSettings {
        extent: [2560, 1080],
        shadows: true,
        punctual_shadows: true,
        render_path,
        camera: Some(Camera {
            position: Vec3::new(0.0, 7.0, 20.5),
            target: Vec3::new(0.0, 6.0, 13.0),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// From inside the blue lamp's reach, by the rig's corner, toward the red lamp
/// across the grid, whose reach it is outside of.
fn light_volumes(render_path: RenderPath) -> CaptureSettings {
    CaptureSettings {
        shadows: true,
        punctual_shadows: true,
        render_path,
        camera: Some(Camera {
            position: Vec3::new(5.5, 1.8, 6.5),
            target: Vec3::new(-4.0, 0.5, -4.0),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// From the middle of the grid down into the red lamp's pool, with the lamp in
/// the second light channel alone and every other cube in the first alone.
fn restricted_lamp(render_path: RenderPath) -> CaptureSettings {
    CaptureSettings {
        restricted_lamp: true,
        camera: Some(Camera {
            position: Vec3::new(0.0, 2.5, 0.0),
            target: Vec3::new(-5.0, 0.0, -5.0),
            ..Camera::default()
        }),
        ..light_volumes(render_path)
    }
}

/// `deferred-zoom-shadow-edges`.
fn zoom_shadow_edges() -> CaptureSettings {
    CaptureSettings {
        shadows: true,
        punctual_shadows: true,
        render_path: RenderPath::Deferred,
        camera: Some(Camera {
            position: Vec3::new(-4.0, 1.6, 5.2),
            target: Vec3::new(-4.0, -0.5, 3.9),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// `settings` with the leaf cards glowing.
fn glowing(settings: CaptureSettings) -> CaptureSettings {
    CaptureSettings {
        glowing_leaves: true,
        ..settings
    }
}

/// `settings` with the deferred path's G-buffer at two samples.
fn two_samples(settings: CaptureSettings) -> CaptureSettings {
    CaptureSettings {
        deferred: orrin_core::scene::DeferredSettings {
            msaa: true,
            ..settings.deferred
        },
        ..settings
    }
}

/// `settings` at two samples, each tone-mapped apart and resolved by SMAA S2x
/// in place of the temporal resolve, whatever `taa` asks.
fn separated(settings: CaptureSettings) -> CaptureSettings {
    let settings = two_samples(settings);
    CaptureSettings {
        deferred: orrin_core::scene::DeferredSettings {
            resolve: orrin_core::scene::DeferredResolve::Smaa,
            ..settings.deferred
        },
        ..settings
    }
}

/// `settings` displayed through the Gran Turismo curve in place of ACES.
fn gran_turismo(settings: CaptureSettings) -> CaptureSettings {
    CaptureSettings {
        tone_curve: Some(ToneCurve::GranTurismo),
        ..settings
    }
}

/// `restricted-lamp` two stops brighter, so the red lamp's pool and the sky
/// reach the curves' shoulders.
fn bright_lamp(curve: ToneCurve) -> CaptureSettings {
    CaptureSettings {
        tone_curve: Some(curve),
        exposure_compensation: 2.0,
        ..restricted_lamp(RenderPath::ForwardPlus)
    }
}

/// `settings` resolved by SMAA 4x: S2x over a two-phase jitter, each frame
/// blended with the last.
fn four_x(settings: CaptureSettings) -> CaptureSettings {
    let settings = separated(settings);
    CaptureSettings {
        deferred: orrin_core::scene::DeferredSettings {
            resolve: orrin_core::scene::DeferredResolve::Smaa4x,
            ..settings.deferred
        },
        ..settings
    }
}

/// Through the middle pane of the rig's three, close, at the cubes and the
/// sphere rows behind it: silhouettes under blended glass.
fn zoom_glass() -> CaptureSettings {
    CaptureSettings {
        render_path: RenderPath::Deferred,
        camera: Some(Camera {
            position: Vec3::new(1.5, 2.2, 11.0),
            target: Vec3::new(-0.5, 1.2, 3.0),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// Down onto the brushed sphere of the lobe row from four metres, the lens's
/// focus, through a long lens, so the cube grid fifteen metres behind it is a
/// few pixels out of focus: the default lens at the scene's own field of view
/// blurs less than a pixel anywhere in the rig.
fn zoom_dof() -> CaptureSettings {
    CaptureSettings {
        render_path: RenderPath::Deferred,
        dof: true,
        camera: Some(Camera {
            position: Vec3::new(-2.9, 8.0, 16.5),
            target: Vec3::new(-2.9, 6.0, 13.0),
            fov_y: 20f32.to_radians(),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// Close on a stand of leaf cards from below, so their edges cross the sky,
/// with the temporal resolve off; the forward one at its four samples.
fn foliage_cutouts(render_path: RenderPath) -> CaptureSettings {
    CaptureSettings {
        camera: Some(Camera {
            position: Vec3::new(-13.5, 1.2, 10.0),
            target: Vec3::new(-10.6, 2.6, 6.0),
            ..Camera::default()
        }),
        render_path,
        taa: false,
        msaa: render_path == RenderPath::ForwardPlus,
        ..CaptureSettings::default()
    }
}

/// Close on the parallax wall and nearly face on, under a sun turned to travel
/// almost along it, down and across: about 72 degrees off its normal, so a
/// block's upper and side edges would shadow the joints below and beside them.
/// The wall's decal is taken off as `zoom-parallax` takes it off.
fn parallax_raking(render_path: RenderPath, detail_depth: bool) -> CaptureSettings {
    CaptureSettings {
        shadows: true,
        decals: false,
        render_path,
        deferred: orrin_core::scene::DeferredSettings {
            detail_depth,
            ..CaptureSettings::default().deferred
        },
        sun_direction: Some(Vec3::new(-0.64, -0.77, -0.04)),
        camera: Some(Camera {
            position: Vec3::new(1.04, 0.85, -11.72),
            target: Vec3::new(0.0, 0.6, -13.0),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// Into the rooms scene's closed room, toward the thin wall, and into the
/// room lit by its panel, from a corner; and down onto the red block on its
/// white sheet in the courtyard, from the sunlit side.
const LEAK: ([f32; 3], [f32; 3]) = ([5.2, 1.5, 2.2], [0.0, 1.3, -0.6]);
const EMISSIVE: ([f32; 3], [f32; 3]) = ([14.6, 1.6, 2.4], [9.5, 1.0, -1.5]);
const BLOCK: ([f32; 3], [f32; 3]) = ([-2.6, 1.2, 1.5], [-0.85, 0.1, 0.0]);

/// Thick enough air indoors that what it scatters is most of the picture.
fn room_fog() -> FogSettings {
    FogSettings {
        density: 0.15,
        height_falloff: 0.0,
        volumetric: true,
        // The froxels' depth spent on the room rather than on the hundred
        // metres outside it.
        distance: 16.0,
        ..FogSettings::default()
    }
}

/// A rooms capture from `view`, the volumes on or off, with the sun's
/// shadows: the courtyard's light has to stop at the thin wall for the leak
/// to mean anything.
fn rooms((position, target): ([f32; 3], [f32; 3]), gi: bool) -> CaptureSettings {
    CaptureSettings {
        scene: SceneChoice::Rooms,
        shadows: true,
        punctual_shadows: true,
        gi,
        frames: GI_FRAMES,
        camera: Some(Camera {
            position: Vec3::from(position),
            target: Vec3::from(target),
            ..Camera::default()
        }),
        ..CaptureSettings::default()
    }
}

/// A rooms capture lit by the volumes and the final gather over them.
fn gathered(view: ([f32; 3], [f32; 3])) -> CaptureSettings {
    CaptureSettings {
        gi_gather: Some(GiGatherResolution::Half),
        ..rooms(view, true)
    }
}

/// Every capture, by the name its file carries.
pub fn captures() -> Vec<(&'static str, CaptureSettings)> {
    #[cfg_attr(not(any(feature = "fsr", feature = "dlss")), allow(unused_mut))]
    let mut captures = vec![
        ("scene", CaptureSettings::default()),
        // Through the Gran Turismo curve, held against `scene.png` from the
        // same build at the same exposure: darker through the midtones, about
        // 0.6 of a stop at mid-grey, which is the two curves and not a fault,
        // with the specular highlights and the white cubes clipping much as
        // they did.
        ("scene-gt", gran_turismo(CaptureSettings::default())),
        // The scene through the deferred path, held against `scene.png`: lit
        // from the G-buffer a shading model at a time, composited with the
        // forward pass's fog, and the sky drawn after it over the pixels no
        // surface wrote. The pair should match everywhere — the sky, the haze
        // on the far walls, the exposure both are metered at, and the coat,
        // sheen, brushed and scattering spheres and the leaf cards, each lit
        // by its own model from its material's constants and the scattering
        // ones diffused. Only a lobe map would differ, and no object in the
        // rig carries one (`vulkan::deferred` says what the ID-based lighting
        // drops). A surface brighter or darker is the lighting's arithmetic, a speckle
        // or hole is a pixel no model's stencil caught, and a fringe of sky
        // round a silhouette is the sky's stencil test. Glass and the blended
        // queue draw after the sky as they do after the forward pass.
        (
            "deferred",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // The same at two samples, every sample lit and the two averaged:
        // against `deferred.png` the inside of every surface should match to
        // a bit or two, and a silhouette steps through three levels where one
        // sample has two.
        (
            "deferred-msaa",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                deferred: orrin_core::scene::DeferredSettings {
                    msaa: true,
                    ..CaptureSettings::default().deferred
                },
                ..CaptureSettings::default()
            },
        ),
        // That pair with the temporal resolve off, so what the two differ in
        // is the samples alone, not the history they were averaged into.
        // Both scenes with every material's emission, coat and anisotropy
        // taken off, so the deferred frame has no flagged content and its
        // lighting clears the emissive target: against each other, they
        // should differ as `scene.png` and `deferred.png` do, less the neon
        // and the lobes.
        (
            "plain-materials",
            CaptureSettings {
                plain_materials: true,
                ..CaptureSettings::default()
            },
        ),
        (
            "deferred-plain-materials",
            CaptureSettings {
                plain_materials: true,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // And with the decals off too: a deferred frame with neither, whose
        // second normal nothing writes or reads.
        (
            "plain-materials-no-decals",
            CaptureSettings {
                plain_materials: true,
                decals: false,
                ..CaptureSettings::default()
            },
        ),
        (
            "deferred-plain-materials-no-decals",
            CaptureSettings {
                plain_materials: true,
                decals: false,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        (
            "deferred-taa-off",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                taa: false,
                ..CaptureSettings::default()
            },
        ),
        (
            "deferred-msaa-taa-off",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                taa: false,
                deferred: orrin_core::scene::DeferredSettings {
                    msaa: true,
                    ..CaptureSettings::default().deferred
                },
                ..CaptureSettings::default()
            },
        ),
        // `deferred-msaa-taa-off` with every pixel whose two samples are
        // different surfaces painted magenta: the pixels whose two samples
        // need lighting apart, and no others.
        (
            "deferred-msaa-edges",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                taa: false,
                deferred: orrin_core::scene::DeferredSettings {
                    msaa: true,
                    ..CaptureSettings::default().deferred
                },
                deferred_edges_view: true,
                ..CaptureSettings::default()
            },
        ),
        // `deferred-msaa-taa-off` resolved by SMAA S2x, each sample
        // tone-mapped apart and blended along the edges SMAA finds in it, the
        // temporal resolve off because SMAA replaces it although `taa` asks for
        // it. Held against that, `deferred-taa-off`, `msaa.png` and
        // `scene.png`: silhouettes smoother than the plain two samples, nearer
        // forward's four, with no history to ghost; texture inside a surface as
        // sharp as the average's.
        (
            "deferred-smaa-s2x",
            separated(CaptureSettings {
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            }),
        ),
        // `deferred-smaa-s2x` over time, SMAA 4x: the last two of the warm-up's
        // frames, one at each of the two jitters, blended, nothing moving.
        // Held against that, `msaa.png` and `scene.png`: each silhouette
        // resolved from four positions, smoother than S2x's two and near
        // forward's four, with texture as sharp as S2x's rather than the
        // temporal resolve's.
        (
            "deferred-smaa-4x",
            four_x(CaptureSettings {
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            }),
        ),
        // The two of them on the last frame of a turn, the front spheres
        // sliding one way over the ground and cubes behind them as those
        // slide the other. Held against each other: on what each sphere
        // uncovers, 4x shows what S2x shows, with no echo of the sphere that
        // was there a frame ago but for a pixel or two at its old edge;
        // everywhere else, 4x's edges.
        ("deferred-smaa-4x-moving", four_x(turning())),
        ("deferred-smaa-s2x-moving", separated(turning())),
        // `deferred-smaa-4x` through the Gran Turismo curve, which the
        // separation applies to each sample: the same edges as that, and the
        // same tonal shift as `scene-gt` against `scene`. An edge that steps
        // as it did before the separation is a sample displayed through ACES.
        (
            "deferred-smaa-4x-gt",
            gran_turismo(four_x(CaptureSettings {
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            })),
        ),
        // Its first sample's edges, red on a pixel's left and green on its
        // top, over its colour dimmed: every silhouette outlined, the bright
        // sky's and the shadowed ground's alike, and the textures' insides
        // mostly dark.
        (
            "deferred-smaa-edges",
            CaptureSettings {
                smaa_view: orrin_core::gfx::vulkan::SmaaView::Edges,
                ..separated(CaptureSettings {
                    render_path: RenderPath::Deferred,
                    ..CaptureSettings::default()
                })
            },
        ),
        // And its blending weights: red for the horizontal edges' areas, green
        // for the vertical ones', bright along a silhouette's long runs.
        (
            "deferred-smaa-weights",
            CaptureSettings {
                smaa_view: orrin_core::gfx::vulkan::SmaaView::Weights,
                ..separated(CaptureSettings {
                    render_path: RenderPath::Deferred,
                    ..CaptureSettings::default()
                })
            },
        ),
        // The lens over the deferred frame, averaged and resolved by SMAA, on
        // a sphere in focus against the cube grid defocused behind it: the
        // grid's silhouettes are as soft in the second as in the first, each
        // sample's difference from its pixel blurred as the pixel was rather
        // than left as a sharp fringe over the blur, and the sphere's rim,
        // in focus, has SMAA's edge.
        (
            "deferred-msaa-zoom-dof-taa-off",
            two_samples(CaptureSettings {
                taa: false,
                ..zoom_dof()
            }),
        ),
        ("deferred-smaa-zoom-dof", separated(zoom_dof())),
        // The shutter over it. Nothing moves in a capture, so the gather keeps
        // every pixel's own colour and this is `deferred-smaa-s2x` to the bit:
        // what it proves is that a still frame's shutter leaves the samples
        // alone.
        (
            "deferred-smaa-motion-blur",
            separated(CaptureSettings {
                render_path: RenderPath::Deferred,
                motion_blur: true,
                ..CaptureSettings::default()
            }),
        ),
        // The shutter on the last frame of a fast turn, after SMAA 4x, held
        // against the same turn with it closed: near surfaces streaked along
        // the turn with no grain, what lies past the shutter's depth limit and
        // the sky as sharp as in the second, and a streaked silhouette
        // smearing over what is sharp behind it.
        (
            "deferred-smaa-4x-motion-blur-moving",
            four_x(sweeping(true)),
        ),
        ("deferred-smaa-4x-sweeping", four_x(sweeping(false))),
        // The same turn through the averaged frame and the temporal resolve,
        // where the shutter is the HDR chain's gather: every surface and the
        // sky streaked, dithered along each streak.
        (
            "deferred-msaa-motion-blur-moving",
            two_samples(sweeping(true)),
        ),
        // Silhouettes seen through blended glass, averaged and resolved by
        // SMAA: the second's edges under the pane step as much less as the
        // glass lets through, so no edge there is brighter or darker than the
        // pane over its neighbours, and the pane's own outline, which is no
        // geometric edge, is still found by colour.
        (
            "deferred-msaa-zoom-glass-taa-off",
            two_samples(CaptureSettings {
                taa: false,
                ..zoom_glass()
            }),
        ),
        ("deferred-smaa-zoom-glass", separated(zoom_glass())),
        // Five figures posed partway between their walk and their run, each
        // casting onto the ground, and the same five in their bind pose: the
        // second draws through the static path, so the pair is the skin pass,
        // and the shadows say the shadow pass reads the pose too. The figure in
        // the middle carries a block on its top joint.
        (
            "animation",
            CaptureSettings {
                scene: SceneChoice::Animation,
                shadows: true,
                ..CaptureSettings::default()
            },
        ),
        (
            "animation-bind-pose",
            CaptureSettings {
                scene: SceneChoice::Animation,
                shadows: true,
                bind_pose: true,
                ..CaptureSettings::default()
            },
        ),
        // The posed figures through the deferred path, against `animation.png`,
        // which it should match throughout, sky and exposure included: the
        // basepass reads the skinned arena and last frame's pose as the prepass
        // does, so a figure missing, or one smeared, is the basepass drawing
        // the bind pose or writing the wrong motion. The figures' shadows on
        // the ground are the deferred lighting's sun lookup.
        (
            "deferred-animation",
            CaptureSettings {
                scene: SceneChoice::Animation,
                shadows: true,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // The editor's two wireframe draw modes over the same frame: edges
        // hidden by the scene's depth, and every edge alone. Against
        // `scene.png`, the first shows which surfaces are which triangles and
        // that an edge sits on its own face rather than behind or in front of it.
        (
            "shaded-wireframe",
            CaptureSettings {
                wireframe: Some(orrin_core::gfx::vulkan::wireframe::Wireframe::OverShaded),
                ..CaptureSettings::default()
            },
        ),
        (
            "wireframe",
            CaptureSettings {
                wireframe: Some(orrin_core::gfx::vulkan::wireframe::Wireframe::Alone),
                ..CaptureSettings::default()
            },
        ),
        (
            "no-refraction",
            CaptureSettings {
                refraction: false,
                ..CaptureSettings::default()
            },
        ),
        (
            "opaque-only",
            CaptureSettings {
                transparency: false,
                refraction: false,
                ..CaptureSettings::default()
            },
        ),
        // The diffusion off, everything else as it ships. Scattering is still on
        // in both — `subsurface_wrap` widens to cover the missing passes — so the
        // difference between this and `scene.png` is what the two blurs and the
        // composite actually buy, on the marble and wax spheres in the lobe row.
        // It is also the shape that exercises the *other* forward render pass, so
        // a break in either variant shows up as one of the two files being wrong.
        (
            "no-subsurface-diffusion",
            CaptureSettings {
                subsurface: false,
                ..CaptureSettings::default()
            },
        ),
        // The same frame with nothing stamped on it. A decal is applied before
        // shading, so in `scene.png` it is indistinguishable from a surface that
        // was always that colour — which is the point of the technique and the
        // reason it cannot be checked by looking at one image. The difference
        // between this file and that one is every decal in the scene, and
        // nothing else: no pass is added or removed, no target is reallocated,
        // and the barrier plan is byte for byte the same.
        (
            "no-decals",
            CaptureSettings {
                decals: false,
                ..CaptureSettings::default()
            },
        ),
        // The same through the deferred path, against `deferred.png`: there
        // the decals are a node of their own, which this frame does not
        // declare, so the difference is every decal and that node. Its
        // basepass writes the draft's four targets, without the second
        // normal only the decals read of an unflagged surface.
        (
            "deferred-no-decals",
            CaptureSettings {
                decals: false,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // Close on the ground decals and the foliage behind them, because both
        // features live in the pixels and neither survives the demo camera's
        // distance. Three things are legible only from here. The crater's rim is
        // shaded by the sun and the point lights rather than painted, so it has
        // a lit side and a dark one. The decal stops where the ground turns up
        // into the cubes standing in it, which is the angle fade. And the leaf
        // cards' edges are resolved across the four MSAA samples the frame was
        // already paying for — against the sky they are a gradient, where a hard
        // alpha test would give the same silhouette in four steps.
        (
            "zoom-decals-foliage",
            CaptureSettings {
                camera: Some(Camera {
                    position: Vec3::new(-16.5, 3.2, 15.5),
                    target: Vec3::new(-10.5, 0.4, 5.5),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
        // The same through the deferred path, against `zoom-decals-foliage.png`,
        // where the decals are boxes blended into the G-buffer after the
        // basepass (`vulkan::gbuffer`). The crater's colour, its rim lit on one
        // side and dark on the other, and the highlight across it should match;
        // a decal edge that is ragged or haloed is the box test or the texture's
        // gradients from the depth, and a stamp running up a cube, or a bright
        // line on the ground along its foot, is the angle fade, which is taken
        // from the basepass's normal in the second normal here. The leaf cards
        // are one sample, so their edges are harder than forward's.
        (
            "deferred-zoom-decals-foliage",
            CaptureSettings {
                camera: Some(Camera {
                    position: Vec3::new(-16.5, 3.2, 15.5),
                    target: Vec3::new(-10.5, 0.4, 5.5),
                    ..Camera::default()
                }),
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // The same with every decal naming a clear-coated material, against
        // `deferred-zoom-decals-foliage.png`, from which it differs in that
        // alone: where a crater covers half or more, the ground becomes the
        // coat, so the sky's sharp reflection lies over the stamp and stops at
        // a hard edge. A reflection that fades with the stamp's alpha is the
        // id blended; a coat that is black or speckled is its second normal
        // left unwritten.
        (
            "deferred-zoom-decal-material",
            CaptureSettings {
                camera: Some(Camera {
                    position: Vec3::new(-16.5, 3.2, 15.5),
                    target: Vec3::new(-10.5, 0.4, 5.5),
                    ..Camera::default()
                }),
                render_path: RenderPath::Deferred,
                decal_material: true,
                ..CaptureSettings::default()
            },
        ),
        // Both at two samples, against their single-sample twins. Each decal
        // is tested a sample at a time, so where a cube or a leaf stands over
        // a crater the ground's sample beside the silhouette is stamped as the
        // ground round it is: a bright or bare line along that edge is a
        // sample the box test kept to the other's answer. The leaf cards spend
        // their two samples on their coverage, so their edges step through
        // three levels where one sample had two.
        (
            "deferred-msaa-zoom-decals-foliage",
            two_samples(CaptureSettings {
                camera: Some(Camera {
                    position: Vec3::new(-16.5, 3.2, 15.5),
                    target: Vec3::new(-10.5, 0.4, 5.5),
                    ..Camera::default()
                }),
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            }),
        ),
        (
            "deferred-msaa-zoom-decal-material",
            two_samples(CaptureSettings {
                camera: Some(Camera {
                    position: Vec3::new(-16.5, 3.2, 15.5),
                    target: Vec3::new(-10.5, 0.4, 5.5),
                    ..Camera::default()
                }),
                render_path: RenderPath::Deferred,
                decal_material: true,
                ..CaptureSettings::default()
            }),
        ),
        // Close on the leaf cards against the sky with the temporal resolve
        // off, so a cutout's edge is the samples alone: forward's four spent
        // by alpha to coverage, the deferred path's one cut by its test, and
        // its two spent by coverage as forward spends four.
        (
            "zoom-foliage-cutouts",
            foliage_cutouts(RenderPath::ForwardPlus),
        ),
        (
            "deferred-zoom-foliage-cutouts",
            foliage_cutouts(RenderPath::Deferred),
        ),
        (
            "deferred-msaa-zoom-foliage-cutouts",
            two_samples(foliage_cutouts(RenderPath::Deferred)),
        ),
        // The same cards glowing green, so they are emissive cutouts, which
        // the deferred path draws after the rest of the G-buffer rather than
        // among it: against the forward one, the cards and their edges should
        // differ as the plain three do, and by nothing more.
        (
            "zoom-foliage-cutouts-glowing",
            glowing(foliage_cutouts(RenderPath::ForwardPlus)),
        ),
        (
            "deferred-zoom-foliage-cutouts-glowing",
            glowing(foliage_cutouts(RenderPath::Deferred)),
        ),
        (
            "deferred-msaa-zoom-foliage-cutouts-glowing",
            glowing(two_samples(foliage_cutouts(RenderPath::Deferred))),
        ),
        // The only place the cutout's *caster* pipeline is visible. A leaf card
        // is a quad, so with the plain depth-only pipeline it casts the shadow of
        // a rectangle — the single most obvious way foliage goes wrong, and one
        // that no other capture here can show, because every other capture has
        // the cascades switched off. Look at the ground beneath the stand: leaves
        // and stems, with sky between them.
        (
            "zoom-foliage-shadow",
            CaptureSettings {
                shadows: true,
                camera: Some(Camera {
                    // Steeply down onto the open ground the stand throws its
                    // shadow across, with the cards themselves still in frame:
                    // the point is the pair, not either alone.
                    position: Vec3::new(-13.5, 7.5, 11.0),
                    target: Vec3::new(-12.0, 0.0, 1.5),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
        // Every light's shadow at once, from the rig's own camera: the sun's
        // cascades across the grid and the three lamps' and the spot's atlas
        // tiles under it. The whole-frame check that a shadow lands where its
        // caster stands, for each kind of light.
        (
            "shadows",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                ..CaptureSettings::default()
            },
        ),
        // Every light's shadow through the deferred path, against
        // `shadows.png`, which it should match throughout: the
        // lighting reconstructs each pixel's position from the resolved depth,
        // so a shadow that moved, swam or lost its soft edge is that position
        // or the plane the sun's search measures from, and a lamp's shadow
        // missing is its atlas lookup.
        (
            "deferred-shadows",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // The same lights from two metres above a gap between four cubes, where
        // a centimetre of floor is three pixels and the filter is what is on
        // screen: the width of each penumbra, whether its edge shows the map's
        // texels, and whether a cube's shadow stays attached at its foot.
        (
            "zoom-shadow-edges",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                camera: Some(Camera {
                    position: Vec3::new(-4.0, 1.6, 5.2),
                    target: Vec3::new(-4.0, -0.5, 3.9),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
        // The same edges through the deferred path, against
        // `zoom-shadow-edges.png`, which it should match: close enough that a
        // penumbra's width, a cube's contact and a lamp's falloff are each many
        // pixels, so a reconstructed position or plane that is off shows as an
        // edge that moved or widened. No sky is in frame, so the exposure is
        // the floor's in both.
        ("deferred-zoom-shadow-edges", zoom_shadow_edges()),
        // The same at two samples, against `deferred-zoom-shadow-edges.png`:
        // the same penumbrae, every lamp's shadow looked up per sample, and
        // each cube's silhouette over the floor smooth, each sample in its own
        // sun shadow.
        (
            "deferred-msaa-zoom-shadow-edges",
            two_samples(zoom_shadow_edges()),
        ),
        // The lobe row from a few metres, through each path: left to right the
        // clear coat, the velvet's sheen, the brushed metal's stretched
        // highlight, the two glass spheres, and the marble and the wax, which
        // scatter. The deferred one lights each opaque sphere by its own
        // shading model from the material's constants, so the pair should
        // match on all five; none of them has a lobe map for the ID-based
        // lighting to drop. The glass draws after both paths' opaque light.
        ("zoom-lobes", lobe_row(RenderPath::ForwardPlus)),
        ("deferred-zoom-lobes", lobe_row(RenderPath::Deferred)),
        // At two samples, each sphere lit a sample at a time by its own model:
        // against `deferred-zoom-lobes.png` the same inside and smoother
        // round, the marble and the wax diffused as there. A scattering
        // sphere flatter or harder at its terminator is the wrap and the
        // blur applied together or neither; a dark or bright rim round it is
        // a silhouette sample that took the diffusion of the other.
        (
            "deferred-msaa-zoom-lobes",
            two_samples(lobe_row(RenderPath::Deferred)),
        ),
        // That pair with the temporal resolve off, so the silhouettes are the
        // samples alone.
        (
            "deferred-zoom-lobes-taa-off",
            CaptureSettings {
                taa: false,
                ..lobe_row(RenderPath::Deferred)
            },
        ),
        (
            "deferred-msaa-zoom-lobes-taa-off",
            two_samples(CaptureSettings {
                taa: false,
                ..lobe_row(RenderPath::Deferred)
            }),
        ),
        // Resolved by SMAA, against that: the cube grid's silhouettes
        // refracted through the crystal and the frosted spheres carry no
        // sample of their own, since the refraction covers them, and SMAA
        // smooths them by colour as it does the opaque spheres' rims.
        (
            "deferred-smaa-zoom-lobes",
            separated(lobe_row(RenderPath::Deferred)),
        ),
        // Each lamp through a stencil volume of its own in the deferred one,
        // held against the forward one, which it should match: the camera
        // stands inside the blue lamp's reach, so that lamp's volume is cut by
        // the near plane, and looks at the red lamp's pool and the cubes'
        // shadows in it from outside its reach, with the green lamp's and the
        // spot's edges in frame. The blue light on the floor at the bottom of
        // the frame vanishing is the camera-inside case counted wrongly; a
        // pool cut off by a hard-edged disc or rectangle where forward fades
        // out is a volume or a scissor that clips the light's reach; a lamp
        // missing everywhere is its faces' counts swapped.
        ("light-volumes", light_volumes(RenderPath::ForwardPlus)),
        (
            "deferred-light-volumes",
            light_volumes(RenderPath::Deferred),
        ),
        // The volumes counted a sample at a time, against
        // `deferred-light-volumes.png`: the same pools, and a cube's edge in
        // one smooth where a sample in front and one behind it are counted
        // apart. A dark or bright seam along an edge is a sample the stencil
        // counted as the other's.
        (
            "deferred-msaa-light-volumes",
            two_samples(light_volumes(RenderPath::Deferred)),
        ),
        // The red lamp lighting only the objects in its one channel: the floor
        // and every other cube in its pool take its light, and the cubes
        // between them only the other lamps', the sun's and the sky's, with
        // no red on them and none of their shadow in the red pool. The
        // deferred one tests the channel in the lamp's stencil volume, so a
        // red cube there is a pixel the volume counted that it should not
        // have, and a pool missing is one it discarded.
        ("restricted-lamp", restricted_lamp(RenderPath::ForwardPlus)),
        (
            "deferred-restricted-lamp",
            restricted_lamp(RenderPath::Deferred),
        ),
        // The channel read per sample by the lamp's volume, against
        // `deferred-restricted-lamp.png`: a cube outside the lamp's channel
        // against the red floor keeps no red on its own sample of an edge.
        (
            "deferred-msaa-restricted-lamp",
            two_samples(restricted_lamp(RenderPath::Deferred)),
        ),
        // `restricted-lamp` two stops over, through each curve: ACES's
        // per-channel shoulder bleaches the green floor and the red lamp's
        // pool on it to cream and the sky to grey-white, and pales the red
        // checks; the Gran Turismo curve's hue preservation keeps the floor
        // green, the pool yellow and the sky blue.
        ("restricted-lamp-bright", bright_lamp(ToneCurve::Aces)),
        (
            "restricted-lamp-bright-gt",
            bright_lamp(ToneCurve::GranTurismo),
        ),
        // And the sun in the lamp's channel too, so the cubes in the other
        // take only the sky and the other lamps, and cast no sun shadow. The
        // deferred one tests the sun's channel in its shadow mask, so a sunlit
        // face on one of those cubes is a pixel the mask let through.
        (
            "restricted-sun",
            CaptureSettings {
                restricted_sun: true,
                ..restricted_lamp(RenderPath::ForwardPlus)
            },
        ),
        (
            "deferred-restricted-sun",
            CaptureSettings {
                restricted_sun: true,
                ..restricted_lamp(RenderPath::Deferred)
            },
        ),
        // The sun alone from twenty metres up and back, over the sphere rows:
        // the distance an editor camera sits at, where a shadow's edge is read
        // from the sun's third view and its texels are several pixels each.
        // What to look for is the outline of each sphere's shadow on the
        // ground, which is an ellipse and should look like one.
        (
            "mid-shadow-edges",
            CaptureSettings {
                extent: [1920, 1080],
                shadows: true,
                camera: Some(Camera {
                    position: Vec3::new(1.0, 17.0, 22.0),
                    target: Vec3::new(0.0, -0.5, 10.5),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
        // The sun's penumbra following the distance to what casts it, from a
        // metre above the ground between the cube grid and the sphere rows:
        // the cubes stand on the ground and the spheres hang three and six
        // metres over it, so one frame holds an edge at its caster's foot and
        // edges a long way under theirs. The three differ in the sun's angle
        // alone. At zero every edge is one width; at the sun's own half degree
        // the spheres' are softer than the cubes'; at two degrees, a hazy sky,
        // a cube's shadow visibly widens from its foot to its far corner.
        (
            "sun-penumbra-off",
            CaptureSettings {
                sun_angle: Some(0.0),
                ..sun_penumbra()
            },
        ),
        ("sun-penumbra", sun_penumbra()),
        (
            "sun-penumbra-wide",
            CaptureSettings {
                sun_angle: Some(2.0),
                ..sun_penumbra()
            },
        ),
        // The three ways of looking at the shadows rather than at the scene, from
        // the `shadows` capture's own camera so each reads against it: the atlas
        // in the corner, each surface by how a shadow texel compares with its
        // pixel, and each by what the last frame did to the view it reads —
        // which in a scene standing still is nothing, so the whole frame is grey.
        (
            "shadow-debug-atlas",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                shadow_debug: ShadowDebugView::Atlas,
                ..CaptureSettings::default()
            },
        ),
        (
            "shadow-debug-density",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                shadow_debug: ShadowDebugView::TexelDensity,
                ..CaptureSettings::default()
            },
        ),
        // The density view through the deferred path, against its partner:
        // the composite tints each pixel as the forward pass does, from the
        // footprint of its quad of the depth rather than of its triangle, so
        // the two should differ only along silhouettes.
        (
            "deferred-shadow-debug-density",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                shadow_debug: ShadowDebugView::TexelDensity,
                render_path: RenderPath::Deferred,
                ..CaptureSettings::default()
            },
        ),
        // The traced scene in place of the frame, from the rig's own camera so
        // each reads against `scene.png`: what stands in the acceleration
        // structures and where, as one colour per instance, as the distance a
        // ray travels, and as each hit triangle's own normal. A mesh missing
        // from the first is one that was never built or never instanced; a
        // normal that disagrees with the shaded frame is a hit resolved to the
        // wrong triangle.
        (
            "ray-debug-instance",
            CaptureSettings {
                ray_debug: RayDebugView::Instance,
                ..CaptureSettings::default()
            },
        ),
        (
            "ray-debug-distance",
            CaptureSettings {
                ray_debug: RayDebugView::HitDistance,
                ..CaptureSettings::default()
            },
        ),
        (
            "ray-debug-normal",
            CaptureSettings {
                ray_debug: RayDebugView::GeometricNormal,
                ..CaptureSettings::default()
            },
        ),
        // The reference: the rig path traced from its own camera, every bounce
        // followed, summed over this many frames. What `scene.png` is held
        // against once light bounces in the frame too; until then the
        // difference between the two is the bounce light the frame does not
        // have, beside everything a traced ray does not see — nothing blended
        // or refractive, no air, a material's standard reading. Its noise is
        // what is left of one path per pixel per frame after this many.
        (
            "path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                frames: 768,
                ..CaptureSettings::default()
            },
        ),
        // The irradiance volumes off and on over the rig, from its own camera
        // and with the same long warm-up, so the pair differs in the volumes
        // alone: the ground and the cubes' undersides lit by what bounced
        // off each other rather than by the whole sky, and the floor's
        // colour on the cubes. The third is the volumes alone, on white.
        (
            "gi-rig-off",
            CaptureSettings {
                frames: GI_FRAMES,
                ..CaptureSettings::default()
            },
        ),
        (
            "gi-rig",
            CaptureSettings {
                gi: true,
                frames: GI_FRAMES,
                ..CaptureSettings::default()
            },
        ),
        (
            "gi-rig-irradiance",
            CaptureSettings {
                gi: true,
                gi_debug: GiDebugView::Irradiance,
                frames: GI_FRAMES,
                ..CaptureSettings::default()
            },
        ),
        // The closed room behind the ten-centimetre wall, lit by one small
        // lamp, with the sunlit courtyard on the wall's other side. Off, the
        // sky's diffuse light fills the room as if it had no roof; on, what
        // is left is the lamp and its bounce — and any light on the near face
        // of the thin wall that the courtyard puts there is the leak the
        // probes' visibility exists to stop. The reference is the room as it
        // is, every bounce followed, at the exposure of the frame lit by the
        // volumes.
        ("gi-leak-off", rooms(LEAK, false)),
        ("gi-leak", rooms(LEAK, true)),
        // The room lit by the volumes through the deferred path, against
        // `gi-leak.png`, which it should match: the lamp, its shadows and the
        // bounce read from the probes, lit from the G-buffer. A wall that lost
        // its bounce or took the sky's is the deferred ambient term.
        (
            "deferred-gi-leak",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                ..rooms(LEAK, true)
            },
        ),
        (
            "gi-leak-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..rooms(LEAK, true)
            },
        ),
        // The final gather over the volumes, in the room the lamp lights, and
        // the reference at the exposure of that frame: a frame the gather
        // lights is metered apart from one the volumes light.
        ("gi-leak-gather", gathered(LEAK)),
        (
            "gi-leak-gather-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..gathered(LEAK)
            },
        ),
        // The red block on its white sheet, in the sky's light: off, the
        // volumes, the volumes with the final gather over them, and the
        // reference. The probes are a metre apart, so the second shows the
        // sheet lit as if the block were not there; the gather and the
        // reference darken the sheet round the block's foot and tint it red
        // beside the block's faces. The fifth is the gather at a quarter of
        // the frame each way, against the third.
        ("gi-block-off", rooms(BLOCK, false)),
        ("gi-block", rooms(BLOCK, true)),
        ("gi-block-gather", gathered(BLOCK)),
        (
            "gi-block-gather-quarter",
            CaptureSettings {
                gi_gather: Some(GiGatherResolution::Quarter),
                ..rooms(BLOCK, true)
            },
        ),
        (
            "gi-block-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..rooms(BLOCK, true)
            },
        ),
        (
            "gi-block-gather-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..gathered(BLOCK)
            },
        ),
        // The room with no light but its glowing ceiling panel, between a red
        // wall and a green one. Off, the sky lights it through its roof; on,
        // the panel does, and the walls bleed their colour onto the floor.
        ("gi-emissive-off", rooms(EMISSIVE, false)),
        ("gi-emissive", rooms(EMISSIVE, true)),
        // The final gather over the volumes. Light leaves the panel only by
        // what bounced, and a ray from the floor that meets the panel reads
        // what it emits, where the probes a metre apart average it over the
        // room.
        ("gi-emissive-gather", gathered(EMISSIVE)),
        // The screen-space occlusion off under the volumes, for the corners:
        // the probes are a metre apart and see none of a corner's last half
        // metre, which is the occlusion's to darken, so the pair should
        // differ there and not across the walls.
        (
            "gi-emissive-no-ssao",
            CaptureSettings {
                ssao: false,
                ..rooms(EMISSIVE, true)
            },
        ),
        // The same room filled with marched air. Off, the air scatters the
        // scene's flat ambient whatever is round it; on, it scatters what the
        // volumes hold — bright under the panel, dim in the corners, and
        // tinted by the wall it is near.
        (
            "gi-emissive-fog-off",
            CaptureSettings {
                fog: Some(room_fog()),
                ..rooms(EMISSIVE, false)
            },
        ),
        (
            "gi-emissive-fog",
            CaptureSettings {
                fog: Some(room_fog()),
                ..rooms(EMISSIVE, true)
            },
        ),
        (
            "gi-emissive-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..rooms(EMISSIVE, true)
            },
        ),
        (
            "gi-emissive-gather-path-traced",
            CaptureSettings {
                ray_debug: RayDebugView::PathTraced,
                ..gathered(EMISSIVE)
            },
        ),
        (
            "shadow-debug-cache",
            CaptureSettings {
                shadows: true,
                punctual_shadows: true,
                shadow_debug: ShadowDebugView::CacheState,
                ..CaptureSettings::default()
            },
        ),
        // The two masonry walls, close and at a glancing angle, which is the one
        // vantage point where parallax occlusion mapping is legible: the left
        // wall marches the height field and the right one has the same albedo,
        // the same normals and no field to march. So this is an A/B inside a
        // single frame — same light, same exposure, same mip level — and the
        // difference between the two halves is the whole feature. Mortar that
        // sits behind its blocks on the left and level with them on the right,
        // and courses that stay parallel on the right while the left's shift
        // against each other with depth.
        (
            "zoom-parallax",
            CaptureSettings {
                // The scene's third decal is on this wall, deliberately — a
                // decal projected onto a marched height field is the sharpest
                // check that the prepass and the forward pass agree about where
                // a surface *is*. It is taken back out here, because this
                // capture's whole claim is that the only difference between the
                // upper panel and the lower one is the height map, and a mark
                // straddling the seam between them is a second variable. Each
                // capture isolates one feature; that is what the switches are
                // for.
                decals: false,
                camera: Some(Camera {
                    position: Vec3::new(3.76, 1.5, -12.99),
                    target: Vec3::new(0.0, 1.5, -13.0),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
        // The parallax wall under a raking sun, forward and deferred, and
        // deferred again with the detail depth off. Forward and the last
        // should match; the first deferred one is the difference: the joints
        // shadowed under the blocks' lit edges by the contact shadows, and
        // darkened a little by the occlusion, where the other two shade them
        // as lit as the faces. An edge of shadow that crawls across a block's
        // face, or a fringe where the wall meets the ground, is the imprint
        // misplaced.
        (
            "parallax-raking",
            parallax_raking(RenderPath::ForwardPlus, true),
        ),
        (
            "deferred-parallax-raking",
            parallax_raking(RenderPath::Deferred, true),
        ),
        (
            "deferred-parallax-raking-flat",
            parallax_raking(RenderPath::Deferred, false),
        ),
        // The froxel fog, and the same medium integrated analytically — the pair
        // is the capture, not either file. Both carry identical density,
        // falloff and albedo, so everything that differs between them is what
        // marching the volume buys: shafts where the cutout stand and the cubes
        // block the sun, and air that darkens inside their shadows. The analytic
        // one has no shadow term at all and cannot — past the froxels there is
        // no map deep enough to ask — so it is the same haze at a uniform
        // brightness.
        //
        // Shadows on in both, and that is not optional here: with no cascades
        // fitted the scatter pass's visibility is a constant 1.0 and the two
        // files would be near enough identical, which would make the A/B look
        // like the feature does nothing.
        //
        // The sun is low and the camera looks across it rather than along it, so
        // the anisotropy is doing visible work: at `g = 0.7` the air on the sun
        // side of the frame is several times brighter than the air away from it,
        // and that gradient is the phase function rather than the density.
        ("fog-volumetric", fog_capture(true)),
        ("fog-analytic", fog_capture(false)),
        // Both through the deferred path, each against its forward partner,
        // which it should match throughout: the composite fogs
        // each opaque pixel out of the same volume and the same analytic tail
        // at the position its depth gives back, and the sky fogs itself after
        // it. A surface hazier or clearer than its partner is that position; a
        // seam along the skyline is the sky and the composite disagreeing.
        (
            "deferred-fog-volumetric",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                ..fog_capture(true)
            },
        ),
        (
            "deferred-fog-analytic",
            CaptureSettings {
                render_path: RenderPath::Deferred,
                ..fog_capture(false)
            },
        ),
        // The optional passes, each switched on alone over the rig scene: the
        // frame's own A/B is `scene.png`, and what each of these adds to it is
        // all that differs.
        (
            "ssr",
            CaptureSettings {
                ssr: true,
                ..CaptureSettings::default()
            },
        ),
        // The rig's floor refinished, seen low and across a corner toward the
        // cube grid, so the reflections of the cubes fill the lower half: a mirror, where what a capture shows is how sharp a
        // reflected edge is; glossy, where it is how fine the remaining grain
        // is; and a floor whose roughness ramps across the regimes the trace
        // switches between, where it is whether the switch shows.
        //
        // Sixty-four frames, not the usual dozen. The reflection keeps a
        // history of up to 32 frames, and a capture taken before it settles is
        // a picture of the warm-up rather than of the reflection.
        ("ssr-mirror", reflective_floor(Floor::Mirror)),
        ("ssr-glossy", reflective_floor(Floor::Glossy)),
        ("ssr-ramp", reflective_floor(Floor::RoughnessRamp)),
        // Three more, each where the reflection is hardest to get right, and at
        // an extent no power of two divides: a viewport is whatever size the
        // window is, and a pyramid level whose cells do not tile the frame is
        // what a reflection's edge shows first. From high and steep over the
        // cube grid, where every reflection ends against its own cube; from
        // above the floating spheres, where the screen holds the top of each
        // and the mirror wants the underside; and close along the sphere row,
        // whose smoother spheres show whether a reflection ever settles.
        (
            "ssr-steep",
            reflection_view(
                Some(Floor::Mirror),
                Vec3::new(6.0, 5.5, 10.0),
                Vec3::new(2.0, 0.0, 3.0),
            ),
        ),
        (
            "ssr-spheres-above",
            reflection_view(
                Some(Floor::Mirror),
                Vec3::new(1.5, 9.0, 18.0),
                Vec3::new(0.0, 0.0, 12.5),
            ),
        ),
        (
            "ssr-sphere-row",
            reflection_view(None, Vec3::new(2.0, 1.6, 6.0), Vec3::new(0.0, 1.5, 14.0)),
        ),
        // Three of the mirrors again with nothing traced, so each pair differs
        // in exactly what the traced ray adds: the part of a reflection whose
        // ray left the frame or passed behind what is in it. Low across the
        // floor, the reflected cubes run off the frame's edge; steep over the
        // grid, each cube's reflection ends where the screen stops holding the
        // cube; above the spheres, the mirror wants their undersides, which no
        // pixel shows. A device that cannot trace draws both halves alike.
        (
            "ssr-mirror-screen",
            CaptureSettings {
                ray_tracing: false,
                ..reflective_floor(Floor::Mirror)
            },
        ),
        (
            "ssr-steep-screen",
            CaptureSettings {
                ray_tracing: false,
                ..reflection_view(
                    Some(Floor::Mirror),
                    Vec3::new(6.0, 5.5, 10.0),
                    Vec3::new(2.0, 0.0, 3.0),
                )
            },
        ),
        (
            "ssr-spheres-above-screen",
            CaptureSettings {
                ray_tracing: false,
                ..reflection_view(
                    Some(Floor::Mirror),
                    Vec3::new(1.5, 9.0, 18.0),
                    Vec3::new(0.0, 0.0, 12.5),
                )
            },
        ),
        // The sweep's spheres as rough metal, from below and beside the row:
        // the lower half of each reflects the ground and the glowing cubes,
        // which few of its rays reach.
        (
            "ssr-rough-metal",
            CaptureSettings {
                rough_metal_sweep: true,
                ..reflection_view(None, Vec3::new(-6.0, 1.2, 9.5), Vec3::new(0.0, 3.0, 13.0))
            },
        ),
        (
            "dof",
            CaptureSettings {
                dof: true,
                ..CaptureSettings::default()
            },
        ),
        (
            "motion-blur",
            CaptureSettings {
                motion_blur: true,
                ..CaptureSettings::default()
            },
        ),
        // The scene rendered below the output and the temporal resolve bringing
        // it up, at each mode and at native, from one camera at one extent: what
        // each pair differs in is the upscaling alone. Look at the leaf cards'
        // edges for stair-steps, the far cubes' checker for moire, and the
        // decals for softness against `upscale-native`.
        ("upscale-native", upscaled(Upscaling::Native)),
        ("upscale-quality", upscaled(Upscaling::Quality)),
        ("upscale-balanced", upscaled(Upscaling::Balanced)),
        ("upscale-performance", upscaled(Upscaling::Performance)),
        (
            "upscale-ultra-performance",
            upscaled(Upscaling::UltraPerformance),
        ),
        // Four samples instead of the temporal resolve: the other forward render
        // pass shape, with a resolve attachment and a depth that is scratch
        // rather than borrowed.
        (
            "msaa",
            CaptureSettings {
                taa: false,
                msaa: true,
                ..CaptureSettings::default()
            },
        ),
        // The courtyard, from the camera it is composed for: low sun through the
        // gateway, everything in frame backlit, and the air marched so the beam
        // has an edge. Shadows are not optional in either showcase capture — the
        // scatter pass's visibility is a constant 1.0 with no cascades fitted,
        // and a shaft is the shape of an occluder.
        //
        // `fog` is left `None`, unlike the pair above: this scene describes its
        // own medium and the capture is of the scene, not of a comparison.
        (
            "showcase",
            CaptureSettings {
                scene: SceneChoice::Showcase,
                shadows: true,
                ..CaptureSettings::default()
            },
        ),
        // The same courtyard from the one place the sun is behind the camera,
        // looking along the brick pier's lit face. Contre-jour is what makes the
        // shafts and the transmitted lobe legible and it is exactly wrong for
        // surface detail, so the two cameras split that: this is where the
        // parallax march, the decal sitting in it, and the flagstones' relief are
        // readable, and it is deliberately not a prettier version of the first.
        (
            "showcase-materials",
            CaptureSettings {
                scene: SceneChoice::Showcase,
                shadows: true,
                camera: Some(Camera {
                    // Two metres off the pier's face and four along it, which is
                    // 62° from its normal — the same obliquity the rig's
                    // `zoom-parallax` stands at, and for the same reason. It is
                    // not a matter of "as grazing as possible": past about 73°
                    // the march deliberately fades the field back to flat,
                    // because displacement without a silhouette shears the
                    // courses into diagonal smears. Standing closer to the wall
                    // photographs that fade instead of the relief.
                    position: Vec3::new(-0.8, 1.9, -7.0),
                    target: Vec3::new(1.28, 1.7, -3.0),
                    fov_y: 45f32.to_radians(),
                    ..Camera::default()
                }),
                ..CaptureSettings::default()
            },
        ),
    ];
    // The upscaling set again through AMD FSR, each named to pair with the
    // engine's own in ICAT, its native-AA mode against `upscale-native`, and
    // FSR's debug view over the quality mode: the motion it was handed top
    // left, and where it judged its history stale top right. Skipped where
    // FSR does not run.
    #[cfg(feature = "fsr")]
    {
        use orrin_core::scene::Upscaler;
        let fsr = |upscaling| CaptureSettings {
            upscaler: Upscaler::Fsr,
            ..upscaled(upscaling)
        };
        captures.extend([
            ("upscale-fsr-native", fsr(Upscaling::Native)),
            ("upscale-fsr-quality", fsr(Upscaling::Quality)),
            ("upscale-fsr-balanced", fsr(Upscaling::Balanced)),
            ("upscale-fsr-performance", fsr(Upscaling::Performance)),
            (
                "upscale-fsr-ultra-performance",
                fsr(Upscaling::UltraPerformance),
            ),
            (
                "upscale-fsr-debug-view",
                CaptureSettings {
                    upscaler_debug_view: true,
                    ..fsr(Upscaling::Quality)
                },
            ),
        ]);
    }
    // And through NVIDIA DLSS, its native mode being DLAA. Skipped where DLSS
    // does not run, which is anywhere without an RTX GPU.
    #[cfg(feature = "dlss")]
    {
        use orrin_core::scene::Upscaler;
        let dlss = |upscaling| CaptureSettings {
            upscaler: Upscaler::Dlss,
            ..upscaled(upscaling)
        };
        captures.extend([
            ("upscale-dlss-native", dlss(Upscaling::Native)),
            ("upscale-dlss-quality", dlss(Upscaling::Quality)),
            ("upscale-dlss-balanced", dlss(Upscaling::Balanced)),
            ("upscale-dlss-performance", dlss(Upscaling::Performance)),
            (
                "upscale-dlss-ultra-performance",
                dlss(Upscaling::UltraPerformance),
            ),
        ]);
    }
    captures
}
