//! The engine with no window: the world, the script host, the watchers and
//! the frame, driven by a host that owns everything with a window in it.
//!
//! Two hosts drive it. `App` is winit's player: an exported game, or a project
//! played straight from the engine. The editor crate is the other, and owns
//! the editor's UI and its fly camera. Each owns its window and its renderer's
//! surface; this owns what a frame does to the world, so both run the same
//! frame rather than two copies of it that drift.
//!
//! # A frame is six stages, in this order
//!
//! A host calls them in order, once each, and does its own work between them at
//! the points that work belongs:
//!
//! 1. [`begin_frame`](Runtime::begin_frame) — the clock, the watchers, input
//!    resolved into actions, a scene that finished loading, and whether game
//!    code runs this frame. The host's own devices (an agent's playtest) are
//!    fed in through its closure, before the resolve.
//! 2. [`simulate`](Runtime::simulate) — spin, physics, the game's UI events,
//!    a script reload and the script tick, tweens, the console drain. The host
//!    grabs the cursor before it and reports a reload after it.
//! 3. [`settle`](Runtime::settle) — transforms propagated again, after the
//!    host's editor and camera have written theirs.
//! 4. [`prepare`](Runtime::prepare) — the camera followed, audio, render
//!    settings, assets serviced, the game's UI laid out.
//! 5. [`render`](Runtime::render) — extraction and submission, with the
//!    editor's marks when the host is the editor.
//! 6. [`end_frame`](Runtime::end_frame) — GPU timings filed, one-frame state
//!    swept, the profiler's frame closed.
//!
//! The order between stages is the frame's, not a convenience: every comment
//! inside them says what it has to come after. A host that skips one breaks
//! the frame rather than shortening it.
//!
//! # Drop order
//!
//! `world` is declared before `scripting`, so scripts are destroyed while
//! CoreCLR is still alive, and `stories`, whose worlds hold scripts too, after
//! it as it always was. A host holds its renderer, and the editor its session,
//! in fields declared before its `Runtime`, so they go first.

use std::path::PathBuf;
use std::time::Instant;

use orrin_ecs::World;
use orrin_registry::Registry;

use crate::gfx::vulkan::VulkanRenderer;
use crate::gfx::{RenderBackend, SceneLighting};
use crate::profile::Profiler;
use crate::profile_scope;
use crate::scene::entities::{SceneChoice, StressSpec, spawn_stress_scene};
use crate::scene::{
    Actions, AmbientLight, BloomSettings, Camera, ContactShadowSettings, Culling, DebugLine,
    DebugLines, DecalSettings, DofSettings, EnvironmentSettings, FogSettings, GameScreen,
    HdrSettings, InputState, LogBuffer, LogLevel, MotionBlurSettings, PresentSettings,
    RefractionSettings, ShadowSettings, SsaoSettings, SsrSettings, SubsurfaceSettings, TaaSettings,
    Time, TransparencySettings, UiCanvas,
};
use crate::stats::FrameStats;
use crate::systems;
use crate::systems::FrameGeometry;

pub struct Runtime {
    pub world: World,
    /// Not a world resource: it has to survive the world being cleared, and a
    /// scene load needs it before there is a world to read it out of.
    pub registry: Registry,
    /// Timestamp of the previous rendered frame; `None` until the first frame
    /// establishes a baseline. Delta is `now - last_instant`, never a
    /// difference of two large "seconds since start" floats (which quantizes).
    last_instant: Option<Instant>,
    /// This frame's renderables and the draw orders over them. Kept on the
    /// runtime so its `Vec`s keep their capacity across frames instead of
    /// reallocating.
    geometry: FrameGeometry,
    lighting: SceneLighting,
    /// This frame's decals. Kept alongside `lighting` for the same reason it is
    /// a field rather than a local: extraction refills it every frame and the
    /// allocation is reused.
    decals: Vec<crate::gfx::DecalInstance>,
    /// This frame's debug lines, copied out of the `DebugLines` resource so the
    /// renderer borrow doesn't overlap the world borrow.
    debug_lines: Vec<DebugLine>,
    /// The game's UI laid out, with the glyph cache it is laid out from.
    ui: crate::gfx::ui::Painter,
    /// The log stream's end for the console panel, drained once a frame.
    console: crate::logging::ConsoleQueue,
    #[cfg(feature = "scripting")]
    scripting: Option<crate::scripting::Scripting>,
    /// Rebuild-on-save. `None` when the project's layout gave nothing to watch
    /// — see `BuildWatcher::for_game_assembly`.
    #[cfg(feature = "scripting")]
    build_watcher: Option<crate::build_watcher::BuildWatcher>,
    /// The open story's world. Beside `scripting` rather than in the editor
    /// because building one runs game code.
    #[cfg(feature = "scripting")]
    stories: crate::storybook::StoryRunner,
    /// Reload-on-save for the project's binding file. `None` without a project,
    /// without the file, or in a build with no `notify`.
    #[cfg(feature = "scripting")]
    input_watcher: Option<crate::scene::input::ConfigWatcher>,
    /// Rescan-on-save for the prefab index. `None` without an assets
    /// directory.
    prefab_watcher: Option<crate::scene::prefab::Watcher>,
    /// The gamepad backend. `None` when the machine has no gamepad subsystem
    /// to open, which is a session on keyboard and mouse rather than a failure.
    gamepads: Option<crate::scene::input::Gamepads>,
    /// The Orrin project this run was launched inside, if any. `None` means
    /// the engine is running standalone on its built-in demo scene — and, for
    /// the editor, that there is nowhere to keep themes or a layout.
    project: Option<orrin_project::Project>,
    /// Which built-in scene this run opens, from `ORRIN_SCENE`.
    scene: SceneChoice,
    /// An exported game, which plays from its pack and watches nothing, rather
    /// than the editor or a project played from its sources.
    shipped: bool,
    /// Extra profiling load from `ORRIN_STRESS`; `None` for a normal run.
    stress: Option<StressSpec>,
    /// The floor the log stream was installed with, for the run banner.
    log_floor: LogLevel,
}

/// What [`Runtime::begin_frame`] decided about this frame, for the stages after
/// it and the host between them.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The real interval, for everything of the editor's — the fly camera, the
    /// storybook — and for the renderer.
    pub delta: f32,
    /// What the simulation advances by.
    pub game_delta: f32,
    /// Whether game code runs this frame. Asked once: it consumes a paused
    /// game's step.
    pub simulate: bool,
    /// A scene that was loading on its own thread landed this frame, so a host
    /// with a camera of its own should take the scene's.
    pub scene_landed: bool,
    /// `Time::frame_count` as of the resolve, which the warnings and the
    /// console's lines are filed under.
    index: u64,
}

/// A script reload that was asked for this frame, and how it went.
#[derive(Clone, Debug)]
pub struct ScriptReload {
    pub swapped: bool,
    pub message: String,
}

impl Runtime {
    /// The engine before any window or device exists: the registry, the
    /// default resources, the audio device, the input bindings and the prefab
    /// index.
    pub fn new(
        project: Option<orrin_project::Project>,
        shipped: bool,
        console: crate::logging::ConsoleQueue,
        gamepads: Option<crate::scene::input::Gamepads>,
        log_floor: LogLevel,
    ) -> Self {
        let mut runtime = Self {
            world: World::default(),
            registry: Registry::new(),
            last_instant: None,
            geometry: FrameGeometry::default(),
            lighting: SceneLighting::default(),
            decals: Vec::new(),
            debug_lines: Vec::new(),
            ui: crate::gfx::ui::Painter::new(),
            console,
            #[cfg(feature = "scripting")]
            scripting: None,
            #[cfg(feature = "scripting")]
            build_watcher: None,
            #[cfg(feature = "scripting")]
            stories: crate::storybook::StoryRunner::default(),
            #[cfg(feature = "scripting")]
            input_watcher: None,
            prefab_watcher: None,
            gamepads,
            project,
            scene: SceneChoice::from_env(),
            shipped,
            stress: StressSpec::from_env().filter(|spec| !spec.is_empty()),
            log_floor,
        };

        crate::scene::register_components(&mut runtime.registry);
        Self::install_default_resources(&mut runtime.world);
        // Here rather than in `install_default_resources` for the gamepads'
        // reason, though it returns at once: the device opens on a thread of
        // its own, and a test world has no business making a sound.
        runtime
            .world
            .resource_mut::<crate::audio::Audio>()
            .open_device();
        runtime.load_input_config();
        runtime.load_prefabs();
        runtime
    }

    pub fn project(&self) -> Option<&orrin_project::Project> {
        self.project.as_ref()
    }

    pub fn shipped(&self) -> bool {
        self.shipped
    }

    /// Every world resource the engine starts with, before any window or device
    /// exists.
    ///
    /// Split out of [`new`](Runtime::new) so the cold-start guard
    /// (`tests/cold_start.rs`) measures the list the engine actually installs
    /// rather than a copy of it — a resource added here and not there would
    /// otherwise be invisible to the very benchmark meant to catch startup
    /// creep.
    pub fn install_default_resources(world: &mut World) {
        world.insert_resource(Camera::default());
        world.insert_resource(crate::scene::ActiveCamera::default());
        world.insert_resource(Time::new());
        world.insert_resource(AmbientLight::default());
        world.insert_resource(SsaoSettings::default());
        world.insert_resource(SsrSettings::default());
        world.insert_resource(crate::scene::RayTracingSettings::default());
        world.insert_resource(crate::scene::GiSettings::default());
        world.insert_resource(crate::scene::RenderPath::default());
        world.insert_resource(crate::scene::DeferredSettings::default());
        world.insert_resource(SubsurfaceSettings::default());
        world.insert_resource(TransparencySettings::default());
        world.insert_resource(DecalSettings::default());
        world.insert_resource(RefractionSettings::default());
        world.insert_resource(ShadowSettings::default());
        world.insert_resource(ContactShadowSettings::default());
        world.insert_resource(HdrSettings::default());
        world.insert_resource(BloomSettings::default());
        world.insert_resource(TaaSettings::default());
        world.insert_resource(crate::scene::UpscalerStatus::default());
        world.insert_resource(MotionBlurSettings::default());
        world.insert_resource(DofSettings::default());
        world.insert_resource(FogSettings::default());
        world.insert_resource(crate::scene::animation::Animation::default());
        world.insert_resource(crate::scene::animation::AnimationLibrary::default());
        // `ORRIN_HDRI` names an environment relative to the assets directory,
        // the same env-var-over-default shape the scripts directory and entry
        // type resolve by. It exists because nothing persists the choice yet:
        // a scene file cannot name an environment until resources are part of
        // what a scene saves, and until then this is how a run gets one without
        // a click.
        let hdri = std::env::var("ORRIN_HDRI").unwrap_or_default();
        world.insert_resource(EnvironmentSettings {
            reload_requested: !hdri.trim().is_empty(),
            hdri,
            ..Default::default()
        });
        world.insert_resource(PresentSettings::default());
        world.insert_resource(crate::scene::Play::default());
        world.insert_resource(crate::scene::LoadedScenes::default());
        world.insert_resource(FrameStats::new());
        world.insert_resource(Profiler::default());
        world.insert_resource(InputState::new());
        world.insert_resource(crate::scene::CursorLock::default());
        world.insert_resource(Actions::new());
        world.insert_resource(crate::physics::CollisionState::default());
        world.insert_resource(crate::physics::PhysicsState::default());
        world.insert_resource(crate::audio::Audio::default());
        world.insert_resource(LogBuffer::default());
        world.insert_resource(DebugLines::default());
        world.insert_resource(UiCanvas::default());
        world.insert_resource(crate::ui::UiTree::default());
        world.insert_resource(crate::ui::events::UiPointer::default());
        world.insert_resource(crate::ui::events::UiEvents::default());
        world.insert_resource(crate::ui::tween::UiTweens::default());
        world.insert_resource(crate::ui::story::Storybook::default());
        world.insert_resource(Culling::default());
        // Empty until `load_prefabs` scans the project: the scan reads the disk,
        // and its cost belongs to the run rather than to the cold-start gate.
        world.insert_resource(crate::scene::Prefabs::default());
        // Inserted whether or not a watcher ever starts: the Scripts panel reads
        // it either way, and `Off` is how it explains itself.
        #[cfg(feature = "scripting")]
        world.insert_resource(crate::build_watcher::BuildStatus::default());
        #[cfg(feature = "scripting")]
        world.insert_resource(crate::scripting::ScriptTimings::default());
    }

    /// Read the project's `input.toml`, if it has one.
    ///
    /// A project without the file is normal and silent: bindings are optional,
    /// and an unbound action already reports itself the first time a script
    /// asks for one. A file that exists and does not parse is loud but not
    /// fatal — the session runs with nothing bound rather than refusing to
    /// start, because the fix is a text edit away and the editor is where it
    /// will be made.
    fn load_input_config(&mut self) {
        let Some(root) = self.project.as_ref().map(|project| project.root()) else {
            return;
        };
        let path = root.join(crate::scene::input::config::FILE_NAME);
        if !path.exists() {
            return;
        }
        match crate::scene::input::config::load(&path) {
            Ok(specs) => self.world.resource_mut::<Actions>().apply(specs),
            Err(error) => tracing::error!("{error}"),
        }

        // Watched even when the first read failed: the file is on disk, and
        // fixing it is exactly the save the watcher exists to notice.
        #[cfg(feature = "scripting")]
        if !self.shipped {
            self.input_watcher = match crate::scene::input::ConfigWatcher::new(&path) {
                Ok(watcher) => Some(watcher),
                Err(error) => {
                    tracing::warn!("{error}");
                    None
                }
            };
        }
    }

    /// Index the prefabs under the assets directory — the project's, or
    /// `assets/` beside the working directory without one, as the environment
    /// map resolves.
    ///
    /// A prefab that cannot be indexed is named and left out; the rest load.
    fn load_prefabs(&mut self) {
        let dir = self
            .project
            .as_ref()
            .map_or_else(|| PathBuf::from("assets"), |project| project.assets_dir());
        let (prefabs, issues) = crate::scene::Prefabs::scan(&dir);
        for issue in issues {
            tracing::warn!("{issue}");
        }
        let count = prefabs.iter().count();
        if count > 0 {
            tracing::info!("{count} prefab(s) under {}", dir.display());
        }
        self.world.insert_resource(prefabs);

        if dir.is_dir() && !self.shipped {
            self.prefab_watcher = match crate::scene::prefab::Watcher::new(&dir) {
                Ok(watcher) => Some(watcher),
                Err(error) => {
                    tracing::warn!("{error}");
                    None
                }
            };
        }
    }

    /// Index and start importing the project's assets, and reimport them as
    /// they change.
    ///
    /// Only for a project: the engine's own `assets/` holds the demo's
    /// environment and the fetched Sponza, which the demo loads by path, and
    /// indexing it would write a sidecar beside every file in a directory the
    /// engine does not own. Opened once the renderer exists and before the
    /// scene is built: the device decides what format every texture is imported
    /// in, and the scene is the first thing to ask for one.
    pub fn open_asset_database(&mut self, target: crate::asset_db::Target) {
        let Some(project) = &self.project else {
            return;
        };
        let dir = project.assets_dir();
        let (mut db, issues) = if self.shipped {
            crate::asset_db::AssetDatabase::open_packed(&dir, target)
        } else {
            crate::asset_db::AssetDatabase::open_for(
                &dir,
                crate::asset_db::cache_dir(Some(project)),
                target,
            )
        };
        for issue in issues {
            tracing::warn!("{issue}");
        }
        if dir.is_dir()
            && !self.shipped
            && let Err(error) = db.watch()
        {
            tracing::warn!("{error}; asset changes will need the browser's rescan button");
        }
        let count = db.iter().count();
        if count > 0 {
            tracing::info!("{count} asset(s) under {}", dir.display());
        }
        self.world.insert_resource(db);
    }

    /// What the editor opens with: the built-in scene `ORRIN_SCENE` names, then
    /// the stress load if one was asked for.
    pub fn open_scene(&mut self, renderer: &mut VulkanRenderer) {
        self.scene.begin(&mut self.world, renderer);
        self.open_stress();
    }

    /// What the player opens with: a project's start scene and its persistent
    /// scene beside it, exported or not, or with no project the built-in scene
    /// `ORRIN_SCENE` names; then the stress load if one was asked for.
    pub fn open_game(&mut self, renderer: &mut VulkanRenderer) {
        if self.project.is_some() {
            crate::scene::entities::install_library(&mut self.world, renderer);
            self.open_start_scene();
        } else {
            self.scene.begin(&mut self.world, renderer);
        }
        self.open_stress();
    }

    fn open_stress(&mut self) {
        if let Some(spec) = self.stress {
            spawn_stress_scene(&mut self.world, &spec);
        }
    }

    /// A project's start scene, and its persistent scene beside it, in place
    /// of the built-in demo.
    fn open_start_scene(&mut self) {
        let Some(project) = &self.project else {
            return;
        };
        let start = project.start_scene();
        let persistent = project.persistent_scene();
        let issues = crate::scene::loaded::open_start(
            &mut self.world,
            &self.registry,
            start.as_deref(),
            persistent.as_deref(),
        );
        for issue in issues {
            tracing::error!("{issue}");
        }
    }

    /// Boot the script host and attach the project's entry Behaviour, and
    /// return the scripts' source directory, which the console's script
    /// attributions open. `None` is a session with scripting off, which has
    /// already said why.
    ///
    /// Two assemblies, resolved separately because they have different owners:
    /// the *bindings* (`Orrin.dll`) belong to the engine and stay in the
    /// default load context forever, while the *game* assembly belongs to the
    /// project and is what a hot reload swaps. Each follows env > manifest >
    /// built-in default, with its own env override.
    #[cfg(feature = "scripting")]
    pub fn boot_scripting(&mut self) -> Option<PathBuf> {
        use crate::build_watcher::{BuildStatus, BuildWatcher};
        use crate::scripting::{GameAssemblies, Scripting};

        let GameAssemblies {
            bindings_dir,
            game_dll,
            entry,
            scripts_dir,
        } = match GameAssemblies::locate(self.project.as_ref()) {
            Ok(found) => found,
            Err(reason) => {
                tracing::warn!("scripting disabled: {reason}");
                return None;
            }
        };

        let scripting = Scripting::boot(&bindings_dir, &game_dll)?;

        // The game assembly's half of `register_components`, run at the same
        // point in the load as the engine's own — before anything can attach a
        // Behaviour, so the first scene to be saved already knows about them.
        scripting.register_components(&mut self.registry);

        // One entry Behaviour; it finds or spawns everything else itself
        // through the script API.
        let entity = self
            .world
            .spawn_entity()
            .with(crate::scene::Name::new("Script Entry"))
            .id();
        scripting.attach(&mut self.world, entity, &entry);

        // Stress scripts are just the entry Behaviour again: one more dispatch
        // target each tick, through the identical attach path, so the load is
        // representative rather than a special case.
        let stress_scripts = self.stress.map_or(0, |spec| spec.scripts);
        for index in 0..stress_scripts {
            let entity = self
                .world
                .spawn_entity()
                .with(crate::scene::Name::new(format!("Stress Script {index}")))
                .id();
            scripting.attach(&mut self.world, entity, &entry);
        }
        if stress_scripts > 0 {
            tracing::info!("stress load added — {stress_scripts} scripted entities");
        }

        let watcher = match BuildWatcher::for_game_assembly(&game_dll, Some(&bindings_dir)) {
            _ if self.shipped => None,
            Ok(watcher) => Some(watcher),
            Err(reason) => {
                tracing::warn!("rebuild-on-save is off: {reason}");
                self.world.resource_mut::<BuildStatus>().disable(reason);
                None
            }
        };

        self.stories.refresh(&self.world, &scripting);
        self.scripting = Some(scripting);
        self.build_watcher = watcher;
        Some(scripts_dir)
    }

    /// The open story's runner, whose window belongs to the host.
    #[cfg(feature = "scripting")]
    pub fn stories(&mut self) -> &mut crate::storybook::StoryRunner {
        &mut self.stories
    }

    /// The world beside the story runner, for a host deciding from the world
    /// which story's window to show.
    #[cfg(feature = "scripting")]
    pub fn world_and_stories(&mut self) -> (&World, &mut crate::storybook::StoryRunner) {
        (&self.world, &mut self.stories)
    }

    /// Run the open story a frame and lay it out with `painter`, for the host
    /// to draw in the story's window. Nothing without a script host, since a
    /// story is game code.
    #[cfg(feature = "scripting")]
    pub fn update_story(
        &mut self,
        renderer: &mut VulkanRenderer,
        painter: &mut crate::gfx::ui::Painter,
        delta: f32,
    ) {
        let Some(scripting) = &self.scripting else {
            return;
        };
        profile_scope!("story");
        self.stories
            .update(&mut self.world, scripting, &self.registry, delta);
        self.stories.paint(&mut self.world, |story| {
            crate::gfx::ui::paint(story, renderer, painter)
        });
    }

    /// Stage 1: the clock, the watchers, this frame's input resolved into
    /// actions, and whether game code runs. `feed_input` is the host's own
    /// devices, landing where the window's events have: before the resolve.
    pub fn begin_frame(
        &mut self,
        renderer: &mut VulkanRenderer,
        feed_input: impl FnOnce(&mut World),
    ) -> Frame {
        // First frame gets a zero delta — its "interval" would otherwise
        // be the whole startup (Vulkan init + scene build + CoreCLR boot,
        // 1–3 s with scripting), spiking every Spin and the first script
        // OnUpdate. Later deltas are clamped so a hitch (breakpoint,
        // window drag) can't teleport the sim on the frame after.
        const MAX_DELTA: f32 = 0.25;
        let now = Instant::now();
        let delta = match self.last_instant.replace(now) {
            Some(prev) => (now - prev).as_secs_f32().min(MAX_DELTA),
            None => 0.0,
        };
        // `delta` stays the real frame for everything of the editor's —
        // the fly camera, the storybook — and for the renderer;
        // `game_delta` is what the simulation advances by.
        let game_delta = crate::scene::advance_time(&self.world, delta);
        self.world.resource_mut::<FrameStats>().record(delta);

        // Before the resolve, so a binding saved this frame is the one
        // the frame runs on. `Actions::apply` seeds the previous frame
        // from the current one, so the swap itself fires no edges.
        #[cfg(feature = "scripting")]
        if let Some(watcher) = &mut self.input_watcher {
            profile_scope!("input watcher");
            watcher.service(&self.world);
        }

        // Before anything reads the scene, so a prefab saved this frame
        // is what the frame draws.
        if let Some(watcher) = &mut self.prefab_watcher
            && watcher.due()
        {
            profile_scope!("prefab rescan");
            for issue in crate::scene::prefab::rescan(&mut self.world, &self.registry) {
                tracing::warn!("{issue}");
            }
        }

        feed_input(&mut self.world);

        // Pads are polled, so their frame starts here — before the
        // resolve that reads them, and gated on focus so a stick held
        // in a background window drives nothing.
        if let Some(gamepads) = &mut self.gamepads {
            profile_scope!("gamepads");
            let mut input = self.world.resource_mut::<InputState>();
            let focused = input.focused();
            gamepads.pump(&mut input, focused);
        }

        // Actions resolve here and nowhere else: after this frame's
        // events have landed, before anything reads an action. Not
        // gated on an event arriving or on scripts running, because an
        // action's edges are derived by comparing this frame against
        // the last one — a frame that skipped the resolve would leave
        // the previous frame's press standing for a second frame.
        {
            profile_scope!("input actions");
            let input = self.world.resource::<InputState>();
            self.world.resource_mut::<Actions>().resolve(&input);
        }
        // Drained into a local first: the `Actions` borrow a `for` over
        // the call would hold lives to the end of the loop, and the
        // resources here are one `RefCell` each.
        let index = self.world.resource::<Time>().frame_count();
        let warnings = self.world.resource_mut::<Actions>().take_warnings();
        if !warnings.is_empty() {
            let mut log = self.world.resource_mut::<LogBuffer>();
            for warning in warnings {
                log.push(LogLevel::Warning, warning, index);
            }
        }

        // A scene still loading on its own thread lands on the first frame
        // after it is ready; until then the loop keeps presenting.
        let scene_landed = crate::scene::entities::finish_pending_scene(&mut self.world, renderer);

        // Asked once, here: it consumes a paused game's step. Edit mode
        // runs no game code — see `scene::play`.
        let simulate = self.world.resource_mut::<crate::scene::Play>().advance();

        Frame {
            delta,
            game_delta,
            simulate,
            scene_landed,
            index,
        }
    }

    /// Stage 2: everything game code does this frame, and a script reload if
    /// one was asked for — by the host (`reload_requested`) or by a green
    /// rebuild. `editor_sets_screen` is a host drawing an editor that may be
    /// previewing a resolution, so the game's screen is what the editor last
    /// set rather than the window.
    pub fn simulate(
        &mut self,
        frame: &Frame,
        extent: [u32; 2],
        editor_sets_screen: bool,
        #[cfg_attr(not(feature = "scripting"), allow(unused_variables))] reload_requested: bool,
    ) -> Option<ScriptReload> {
        let simulate = frame.simulate;
        let game_delta = frame.game_delta;

        if simulate {
            profile_scope!("spin");
            systems::spin(&self.world, game_delta);
        }

        // Collision reads world transforms, so they have to be current
        // as of the last thing that wrote a local one — `spin`.
        {
            profile_scope!("propagate");
            crate::scene::propagate_transforms(&mut self.world);
        }

        // After the transform-mutating systems and before the script
        // tick, so the events scripts receive match the positions
        // they'll read this frame. Through the script host when there
        // is one, which dispatches OnFixedUpdate between the steps.
        if simulate {
            profile_scope!("physics");
            #[cfg(feature = "scripting")]
            match &self.scripting {
                Some(scripting) => {
                    scripting.run_physics(&mut self.world, &self.registry, game_delta)
                }
                None => crate::physics::run(&mut self.world, game_delta),
            }
            #[cfg(not(feature = "scripting"))]
            crate::physics::run(&mut self.world, game_delta);
        }

        // The UI is immediate: what this tick draws replaces the last
        // tick's. A paused game ticks nothing and keeps its UI on
        // screen; edit mode runs no game code and shows none.
        //
        // The game's screen is the window, unless the editor is drawn
        // and previewing a resolution — then it is whatever the editor
        // set last time it drew (see `editor::preview`).
        if !editor_sets_screen || self.world.get_resource::<GameScreen>().is_none() {
            self.world.insert_resource(GameScreen::window(extent));
        }
        if simulate {
            let size = self.world.resource::<GameScreen>().size;
            let size = size.map(|side| side.round() as u32);
            self.world.resource_mut::<UiCanvas>().begin(size);
        } else if !self.world.resource::<crate::scene::Play>().is_live() {
            self.world.resource_mut::<UiCanvas>().clear();
        }
        // Against what the last frame drew, which is what the player
        // pointed at. Edit mode has no pointer state, so a button does
        // not come back from Stop still lit.
        if simulate {
            profile_scope!("ui events");
            crate::ui::events::update(&mut self.world);
            crate::scene::entities::spawn_from_clicks(&mut self.world);
        } else if !self.world.resource::<crate::scene::Play>().is_live() {
            self.world
                .resource_mut::<crate::ui::events::UiPointer>()
                .reset();
            self.world
                .resource_mut::<crate::ui::events::UiEvents>()
                .clear();
        }

        // A reload requested from the editor last frame lands here:
        // before the tick, after physics, with no dispatch window
        // open and no world borrow held — the only point in the frame
        // where managed objects may be destroyed and re-created.
        #[cfg(feature = "scripting")]
        let reload = {
            let mut reload_requested = reload_requested;
            let mut report = None;
            // A green rebuild raises the button's own request rather
            // than reloading itself, so both routes converge on the one
            // safe point below and a failed build never reaches it.
            if let Some(watcher) = &mut self.build_watcher {
                profile_scope!("build watcher");
                reload_requested |= watcher.service(&self.world);
            }
            if let Some(scripting) = &self.scripting {
                if reload_requested {
                    profile_scope!("script reload");
                    self.stories.close();
                    let outcome = scripting.reload(&mut self.world);
                    let frame = self.world.resource::<Time>().frame_count();
                    self.world.resource_mut::<LogBuffer>().push(
                        outcome.level(),
                        outcome.to_string(),
                        frame,
                    );
                    let swapped =
                        matches!(outcome, crate::scripting::ReloadOutcome::Swapped { .. });
                    report = Some(ScriptReload {
                        swapped,
                        message: outcome.to_string(),
                    });
                    // Only a swap that happened means the session is
                    // running what was built; a rejected one leaves the
                    // compiled code still ahead of the live code.
                    if swapped {
                        // Only after a swap that actually happened: a
                        // rejected reload leaves the previous assembly
                        // live, and its registry entries with it.
                        self.registry.clear_game();
                        scripting.register_components(&mut self.registry);
                        self.world
                            .resource_mut::<crate::build_watcher::BuildStatus>()
                            .reloaded();
                    }
                    // A rejected build rebuilds the story it closed
                    // from the code still running.
                    self.stories.refresh(&self.world, scripting);
                }
                scripting.attach_pending(&mut self.world, &self.registry);
                if simulate {
                    profile_scope!("script tick");
                    scripting.tick(&mut self.world, &self.registry, game_delta);
                }
            } else if reload_requested {
                report = Some(ScriptReload {
                    swapped: false,
                    message: "no scripts are running in this session, so there is nothing to \
                              reload"
                        .to_owned(),
                });
            }
            report
        };
        #[cfg(not(feature = "scripting"))]
        let reload = None;

        // After the tick, so a time or a weight a script set is the pose
        // this frame draws. Evaluated in edit mode too, without advancing,
        // so the editor shows the pose at the authored time.
        {
            profile_scope!("animation");
            let live = self.world.resource::<crate::scene::Play>().is_live();
            if live
                && let Some(mut animation) = self
                    .world
                    .get_resource_mut::<crate::scene::animation::Animation>()
            {
                animation.stop_preview();
            }
            // Edit mode advances nothing but a preview, which runs on the
            // real clock rather than a game time that stands still.
            let dt = if simulate { game_delta } else { frame.delta };
            crate::scene::animation::animate(&self.world, dt, simulate);
            if !simulate
                && !live
                && let Some(mut animation) = self
                    .world
                    .get_resource_mut::<crate::scene::animation::Animation>()
            {
                animation.clear_events();
            }
        }

        // After the tick, so a tween started in it moves this frame,
        // and before the layout, which draws where it moved to. A
        // paused game's tweens hold; a stopped one's are gone with the
        // scene they were driving.
        if simulate {
            profile_scope!("tweens");
            crate::ui::tween::advance(&self.world, game_delta);
        } else if !self.world.resource::<crate::scene::Play>().is_live() {
            self.world
                .resource_mut::<crate::ui::tween::UiTweens>()
                .clear();
        }

        // Everything the stream has heard since the last frame, this
        // frame's script tick included, into the buffer the console
        // is about to draw.
        self.console
            .drain_into(&mut self.world.resource_mut::<LogBuffer>(), frame.index);

        reload
    }

    /// Stage 3, after the host's editor and camera: transforms propagated
    /// again.
    pub fn settle(&mut self) {
        // A second pass, because the physics write-back, the script tick,
        // and the editor have all written local transforms since the
        // first one. Extraction reads world transforms, so without this
        // the frame would draw everything one frame behind.
        profile_scope!("propagate");
        crate::scene::propagate_transforms(&mut self.world);
        // Every frame rather than with the editor's UI, whose
        // rebuilds are spaced out: a child spawned under something
        // hidden must not draw in between.
        crate::scene::editor_hidden::refresh(&mut self.world);
    }

    /// Stage 4: the camera followed, audio, render settings, assets and the
    /// game's UI, against the window the frame is about to fill.
    pub fn prepare(&mut self, renderer: &mut VulkanRenderer) {
        // After the propagation, so the view is where its camera is this
        // frame. Edit mode keeps the editor's fly camera — see
        // `scene::camera`.
        if self.world.resource::<crate::scene::Play>().is_live() {
            crate::scene::follow_active_camera(&self.world);
        }
        // After the camera follows, so the listener is where the frame
        // is drawn from, and every emitter where it is drawn.
        {
            profile_scope!("audio");
            crate::audio::update(&self.world);
        }

        // After the editor and the script tick, either of which can load
        // a scene or edit its settings, and before anything reads them.
        {
            profile_scope!("render settings");
            crate::scene::render_settings::sync(&mut self.world);
        }

        // After everything that can issue an asset handle — a scene the
        // editor loaded, a mesh dropped in the inspector, the script
        // tick — and before extraction, so no pending handle reaches a
        // draw and a reimported asset draws from this frame on.
        {
            profile_scope!("assets");
            crate::asset_db::service(&self.world, renderer);
        }
        // After the service, so a skinned mesh that landed this frame is
        // skinned this frame, and before extraction, which draws each animated
        // entity's span in place of its mesh.
        {
            profile_scope!("skinning");
            crate::scene::animation::sync_skinning(&self.world, renderer);
        }
        // After the service, with the backend in hand, for the same
        // reason: an image the tick drew first gets its slot here. The
        // retained trees are resolved first, every frame and in edit
        // mode too, against the window the frame is about to fill.
        {
            profile_scope!("ui");
            crate::ui::update(&mut self.world, renderer.extent());
            crate::gfx::ui::paint(&self.world, renderer, &mut self.ui);
        }
    }

    /// Stage 5: extract the world and submit the frame, with the editor's
    /// marks over it when the host hands them.
    pub fn render(
        &mut self,
        renderer: &mut VulkanRenderer,
        overlay: Option<&crate::gfx::vulkan::OverlayFrame>,
    ) {
        {
            profile_scope!("extract");
            // The frustum has to be the one this frame draws with, so
            // the aspect comes from the swapchain the pass will use.
            let extent = renderer.extent();
            let aspect = extent[0] as f32 / extent[1].max(1) as f32;
            systems::extract_lighting(&self.world, &mut self.lighting);
            // Beside the lighting and for the same reason: a decal is
            // scene data two existing passes read, not a queue.
            systems::extract_decals(&self.world, aspect, &mut self.decals);
            systems::extract_geometry(&self.world, aspect, &mut self.geometry);
            // Copy this frame's debug lines out (they're Copy) so the render
            // borrow below doesn't overlap the world borrow.
            self.debug_lines.clear();
            self.debug_lines
                .extend_from_slice(self.world.resource::<DebugLines>().lines());
        }
        let camera = *self.world.resource::<Camera>();
        let ssao = *self.world.resource::<SsaoSettings>();
        let contact_shadows = *self.world.resource::<ContactShadowSettings>();
        let ssr = *self.world.resource::<SsrSettings>();
        let subsurface = *self.world.resource::<SubsurfaceSettings>();
        let transparency = *self.world.resource::<TransparencySettings>();
        let refraction = *self.world.resource::<RefractionSettings>();
        let taa = *self.world.resource::<TaaSettings>();
        let motion_blur = *self.world.resource::<MotionBlurSettings>();
        let dof = *self.world.resource::<DofSettings>();
        let shadow_settings = *self.world.resource::<ShadowSettings>();
        let bloom = *self.world.resource::<BloomSettings>();
        let hdr = *self.world.resource::<HdrSettings>();
        let environment = self.world.resource::<EnvironmentSettings>().clone();
        let fog = *self.world.resource::<FogSettings>();
        if environment.reload_requested {
            self.world
                .resource_mut::<EnvironmentSettings>()
                .reload_requested = false;
            load_environment(renderer, self.project.as_ref(), &environment.hdri);
        }
        // Between the editor's pass and this frame's recording, so a
        // material dragged in the inspector draws changed this frame.
        crate::scene::apply_material_edits(&mut self.world, renderer);
        // Stamped into this frame's GPU queries so the readback, some
        // frames later, can file its spans against the right frame.
        let profiler_frame = self.world.resource::<Profiler>().frame_index();
        let dt = self.world.resource::<Time>().unscaled_delta_time();

        // Asked for every frame rather than only on a change: the renderer
        // compares against what it applied and recreates the swapchain
        // only when the two differ, so this is a comparison and not a
        // teardown.
        renderer.set_present(*self.world.resource::<PresentSettings>());
        renderer.set_ray_tracing(*self.world.resource::<crate::scene::RayTracingSettings>());
        renderer.set_gi(*self.world.resource::<crate::scene::GiSettings>());
        renderer.set_render_path(*self.world.resource::<crate::scene::RenderPath>());
        renderer.set_deferred(*self.world.resource::<crate::scene::DeferredSettings>());

        profile_scope!("render submit");
        renderer.render_with_overlay(
            self.geometry.visible(),
            self.geometry.transparent(),
            self.geometry.refractive(),
            &self.decals,
            &self.lighting,
            &camera,
            &ssao,
            &contact_shadows,
            &ssr,
            &subsurface,
            &transparency,
            &refraction,
            &taa,
            &motion_blur,
            &dof,
            &bloom,
            &hdr,
            &environment,
            &fog,
            dt,
            &self.debug_lines,
            profiler_frame,
            // Either half is reason enough to hand them over: the sun
            // and the punctual lights are independent, and a scene
            // with cascades off and a lamp casting is an ordinary
            // thing to want.
            (shadow_settings.enabled || shadow_settings.punctual_enabled)
                .then_some(&shadow_settings),
            Some(self.ui.frame()),
            overlay,
        );
    }

    /// Stage 6: what the frame measured filed, and one-frame state swept.
    pub fn end_frame(&mut self, renderer: &mut VulkanRenderer) {
        // Before `gpu_frame_ms`, which reads the whole-frame pair this
        // drain refreshes.
        renderer.drain_gpu_spans(&mut self.world.resource_mut::<Profiler>());

        let gpu_ms = renderer.gpu_frame_ms();
        let (vram_used, vram_total) = renderer.gpu_memory();
        let traced = renderer.traced_scene_bytes();
        let mut stats = self.world.resource_mut::<FrameStats>();
        stats.set_gpu_stats(gpu_ms, vram_used, vram_total);
        stats.set_traced_scene_bytes(traced);
        drop(stats);
        // Its strings are shared, so this copies counts, not text.
        *self.world.resource_mut::<crate::scene::UpscalerStatus>() =
            renderer.upscaler_status().clone();

        // Expire debug lines now that this frame has drawn them: a
        // one-frame line (expiry == its spawn time) is dropped, a timed
        // one survives until its lifetime elapses.
        let now = self.world.resource::<Time>().elapsed_time();
        self.world.resource_mut::<DebugLines>().sweep(now);

        // Clear the one-frame pressed/released edges now that scripts
        // have observed them during the tick above.
        self.world.resource_mut::<InputState>().end_frame();
        #[cfg(feature = "scripting")]
        self.stories.end_frame();

        // Last, so every scope guard above has dropped and this frame's
        // CPU spans are complete. Its GPU spans arrive later and are
        // filed against this frame by index.
        self.world.resource_mut::<Profiler>().end_frame();
    }

    /// Print what this run measures with, once, at startup.
    ///
    /// Every one of these changes a frame-time number without changing a pixel, so a
    /// figure quoted without them is not reproducible: a debug build with validation
    /// on and a release build with it off differ by more than most of the work in the
    /// renderer. The banner exists so a pasted log is a complete description of the
    /// run it came from.
    pub fn print_run_banner(&self, renderer: &VulkanRenderer, validating: bool) {
        let world = &self.world;
        let present = renderer
            .applied_present()
            .unwrap_or_else(|| "offscreen".to_string());
        let extent = renderer.extent();

        let banner = format!(
            "run config: {} build | {} | debug assertions {} | validation {} | threads {} | \
             log {} | present {} | {}x{} | MSAA {} | GPU pass timings {} | scene {}",
            if cfg!(debug_assertions) {
                "unoptimised"
            } else {
                "optimised"
            },
            renderer.device_label(),
            on_off(cfg!(debug_assertions)),
            // Whether the layer is on, not whether it was asked for: a machine
            // without the SDK, or a Metal run, has none.
            on_off(validating),
            crate::threads::count(),
            self.log_floor.tag().to_ascii_lowercase(),
            present,
            extent[0],
            extent[1],
            // What the frame actually rasterises at, not the constant it *would*
            // use: MSAA is off by default now, and a banner quoting `Sample4` on a
            // one-sample run would misdescribe the number beside it.
            if world.resource::<TaaSettings>().msaa {
                format!("{:?}", crate::gfx::vulkan::MSAA_SAMPLES)
            } else {
                "off".to_string()
            },
            on_off(crate::profile::is_enabled() && crate::profile::gpu_passes_enabled()),
            self.scene.label(),
        );
        tracing::info!("{banner}");
        world.resource_mut::<FrameStats>().set_run_banner(banner);
    }
}

fn on_off(value: bool) -> &'static str {
    if value { "on" } else { "off" }
}

/// Bake the environment from `hdri`, and report what happened in one line.
///
/// The path resolves against the project's assets directory, or `assets/`
/// beside the working directory when there is no project — the same
/// manifest-else-built-in-default shape the scripts directory resolves by.
///
/// A failure changes nothing: the session keeps the environment it already had,
/// the way a rejected script build keeps the code it had. That matters more
/// here than it looks, because the alternative to "keep the old sky" is "no sky
/// and black metals" for a typo in a filename.
fn load_environment(
    renderer: &mut VulkanRenderer,
    project: Option<&orrin_project::Project>,
    hdri: &str,
) {
    let hdri = hdri.trim();
    if hdri.is_empty() {
        tracing::warn!("no environment file named; give a path relative to the assets directory");
        return;
    }

    let assets_dir =
        project.map_or_else(|| PathBuf::from("assets"), |project| project.assets_dir());

    match crate::scene::sky_pixels(&assets_dir, hdri) {
        Ok((pixels, width, height)) => {
            renderer.load_environment(&pixels, width, height);
            tracing::info!("environment baked from `{hdri}` ({width}x{height})");
        }
        Err(error) => tracing::error!("{error}"),
    }
}
