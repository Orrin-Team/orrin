//! The editor with no UI toolkit: what is selected, the undo history and the
//! play fork (`EditorState`), the user's settings and prefs, the remote, and
//! every request a control can raise. The GPUI editor (`crates/orrin-editor`)
//! draws it, and the rules of what Play, Undo or a remote request does live
//! here rather than in that view, so a second view would edit the scene
//! through the same model.
//!
//! What a view owns is what is drawn: its toolkit's context, its layout, its
//! fonts and icons and its previews' textures. A request whose answer is a
//! place on screen — reveal an asset, show the import panel — is left on
//! `state` for the view to take; everything else is served here.
//!
//! A view calls [`update`](EditorSession::update) after its UI pass has written
//! to `state` and [`sync`](EditorSession::sync) after it has settled its
//! settings, once a pass each. `pointer_down` is the view's answer to whether
//! a drag may be in progress: prefs are written once the pointer lets go,
//! rather than on every frame a value is dragged through.

use orrin_ecs::World;
use orrin_registry::Registry;

use super::prefs::{Prefs, PrefsFile};
use super::state::EditorState;
use super::{export, remote, settings, source};

pub struct EditorSession {
    pub state: EditorState,
    pub(super) prefs: Prefs,
    pub(super) prefs_file: PrefsFile,
    pub settings: settings::SettingsStore,
    /// Kept between frames for its allocations.
    outline: Vec<(glam::Vec3, glam::Vec3)>,
    /// The remote, while it listens.
    remote: Option<remote::Remote>,
    /// The project's editor directory, where the remote's file goes, and the
    /// name it greets a client with. `None` with no project open.
    remote_home: Option<(std::path::PathBuf, String)>,
    /// Whether the view has offered this editor a remote at all, which a test
    /// or a harness driving a session never does.
    remote_offered: bool,
    /// Whether the remote should be listening, as last decided.
    remote_wanted: bool,
}

/// The last chance to keep what a session changed: a drag in the final two
/// seconds would otherwise be thrown away on exit.
impl Drop for EditorSession {
    fn drop(&mut self) {
        self.settings.flush();
        self.state.autosave.wait();
    }
}

/// Run `orrin export` on the open project, from File → Export game.
fn start_export(state: &mut EditorState, platform: orrin_project::export::Platform) {
    let (Some(root), Some(name)) = (state.project_root.clone(), state.project_name.clone()) else {
        return;
    };
    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
    let started = export::find_cli(
        std::env::var_os(export::CLI_ENV),
        beside.as_deref(),
        std::env::var_os("PATH"),
    )
    .and_then(|cli| {
        let blender = state.settings.blender.path.as_deref();
        state.export.start(&cli, &root, &name, platform, blender)
    });
    match started {
        Ok(()) => tracing::info!("export: {name} for {}", export::label(platform)),
        Err(error) => tracing::error!("export: {error}"),
    }
}

impl EditorSession {
    pub fn new(
        project: Option<&orrin_project::Project>,
        scripts_dir: Option<std::path::PathBuf>,
        settings: settings::SettingsStore,
        backend: crate::gfx::BackendChoice,
    ) -> Self {
        let prefs_file = PrefsFile::new(project.map(|project| project.editor_dir()));
        let prefs = prefs_file.load();
        let mut state = EditorState::new(project);
        if let Some(project) = project {
            state.agent_folders = orrin_remote::permissions::Folders::load(&project.editor_dir());
            let assets = project.assets_dir();
            let assets = assets.strip_prefix(project.root()).unwrap_or(&assets);
            state.agent_assets =
                orrin_remote::permissions::normalise(&assets.to_string_lossy()).unwrap_or_default();
        }
        state.script_files = source::ScriptFiles::new(scripts_dir);
        state.environment = settings::Environment::of_process();
        state.settings_file = settings.file();
        state.backend = backend;
        if let Some(steps) = prefs.snap {
            state.snap_steps = steps;
        }
        if let Some(preview) = prefs.preview {
            state.preview = preview;
        }
        if let Some(view) = prefs.assets {
            state.assets_view = view;
        }
        if let Some(options) = prefs.console {
            state.console = options;
        }
        state.seed_closed_rows(&prefs.collapsed);

        Self {
            state,
            prefs,
            prefs_file,
            settings,
            outline: Vec::new(),
            remote: None,
            remote_home: project.map(|project| (project.editor_dir(), project.name().to_owned())),
            remote_offered: false,
            remote_wanted: false,
        }
    }

    /// Let the remote listen while Settings ▸ Agents or `ORRIN_REMOTE` says
    /// it should, from now on. The windowed editor's alone, for the reason
    /// `SettingsStore::drive_blender` is.
    pub fn offer_remote(&mut self) {
        self.remote_offered = true;
        self.sync_remote();
        // A remote that started has written its own file over any stale one.
        // Otherwise one a killed editor left is cleared here, off the frame's
        // thread, since telling whether it is stale means connecting to it.
        if self.remote.is_none()
            && let Some((dir, _)) = &self.remote_home
        {
            let dir = dir.clone();
            let swept = std::thread::Builder::new()
                .name("orrin-remote-sweep".to_owned())
                .spawn(move || {
                    if let Some(removed) = orrin_remote::client::sweep(&dir) {
                        tracing::info!("{removed}");
                    }
                });
            if let Err(error) = swept {
                tracing::warn!("could not look for a stale remote file: {error}");
            }
        }
    }

    /// Write the folder rules Settings ▸ Agents changed, once the pointer
    /// lets go. They are read at every request, so the next one is governed.
    fn save_agent_folders(&mut self, pointer_down: bool) {
        if !self.state.agent_folders_changed || pointer_down {
            return;
        }
        self.state.agent_folders_changed = false;
        let (Some((dir, _)), Ok(folders)) = (&self.remote_home, &self.state.agent_folders) else {
            return;
        };
        if let Err(error) = folders.save(dir) {
            tracing::error!("{error}");
        }
    }

    /// Stop the remote now and take its file back, for a way out that will
    /// not reach the session's `Drop`.
    pub fn stop_remote(&mut self) {
        if self.remote.take().is_some() {
            tracing::info!("the remote stopped listening");
        }
        self.state.remote_peers.clear();
    }

    /// What the remote is doing, while it listens.
    pub fn remote_status(&self) -> Option<remote::RemoteStatus> {
        self.remote.as_ref().map(remote::Remote::status)
    }

    /// Answer what an agent asked since the last frame. See `remote`. Returns
    /// whether it raised a command, which the view's next pass carries out.
    pub fn serve_remote(&mut self, world: &mut World, registry: &Registry) -> bool {
        self.remote
            .as_mut()
            .is_some_and(|remote| remote.serve(world, registry, &mut self.state))
    }

    /// This frame of an agent's playtest, fed before the actions resolve; with
    /// no remote, any sequence it left is dropped and let go of.
    pub fn feed_game_input(&mut self, world: &mut World, extent: [u32; 2]) {
        if self.remote.is_none() {
            self.state.game_input.cancel();
        }
        self.state.game_input.feed(world, extent);
    }

    /// What screenshot the remote wants the next frame to draw too, if any.
    /// A check of an `Option` with the remote off.
    pub fn take_screenshot_request(&mut self) -> Option<crate::gfx::vulkan::frame::ShotView> {
        self.remote.as_mut()?.wants_screenshot()
    }

    /// The screenshot the renderer was asked for, read back in `readback`.
    pub fn screenshot_taken(
        &mut self,
        taken: Result<(Vec<u8>, [u32; 2]), String>,
        readback: std::time::Duration,
    ) {
        if let Some(remote) = &mut self.remote {
            remote.screenshot_taken(taken, readback);
        }
    }

    /// A script reload landed, for the remote waiting on it.
    pub fn script_reloaded(&mut self, swapped: bool, message: String) {
        self.state.script_reloaded(swapped, message);
    }

    /// Start or stop the remote when what is wanted changed; otherwise
    /// refresh what the settings page shows of it, which is one atomic load.
    fn sync_remote(&mut self) {
        if !self.remote_offered {
            return;
        }
        let want = self.state.environment.remote();
        let want = want.unwrap_or(self.state.settings.agents.remote);
        if want == self.remote_wanted {
            if let Some(remote) = &self.remote {
                if let Some(Ok(status)) = &mut self.state.remote {
                    *status = remote.status();
                }
                let state = &mut self.state;
                remote.peers(&mut state.remote_peers_seen, &mut state.remote_peers);
                if let Some(id) = state.remote_disconnect.take() {
                    remote.disconnect(id);
                }
            }
            return;
        }
        self.remote_wanted = want;
        self.stop_remote();
        // A new remote counts its changes from zero; this makes its first
        // count one the list has not seen.
        self.state.remote_peers_seen = u64::MAX;
        self.state.remote = want.then(|| {
            let Some((dir, name)) = &self.remote_home else {
                return Err("the remote needs a project open: its port and token are \
                            written to the project's .orrin/remote"
                    .to_owned());
            };
            let started = remote::Remote::start(dir, name).inspect_err(|error| {
                tracing::warn!("{error}");
            })?;
            let status = started.status();
            tracing::info!(
                "the remote is listening on 127.0.0.1:{} for agents, found through {}",
                status.port,
                orrin_remote::discovery::path(dir).display()
            );
            self.remote = Some(started);
            Ok(status)
        });
    }

    /// Carry out what the view's pass asked of the scene, and keep what it
    /// changed: the edits, the autosave, an export or a source file opened,
    /// and the prefs.
    pub fn update(&mut self, world: &mut World, registry: &Registry, pointer_down: bool) {
        let Self {
            state,
            prefs,
            prefs_file,
            ..
        } = self;
        state.apply(world, registry);
        state.autosave(world, registry, std::time::Instant::now());
        if let Some(platform) = state.take_export_request() {
            start_export(state, platform);
        }
        if let Some((file, line)) = state.take_open_source_request() {
            source::open(
                &file,
                line,
                &state.settings.scripting.editor,
                &state.environment,
            );
        }
        for (level, line) in state.export.service() {
            if level >= crate::scene::LogLevel::Error {
                tracing::error!("{line}");
            } else {
                tracing::info!("{line}");
            }
        }
        match state.addon.service() {
            Some(Ok(done)) => tracing::info!("{done}"),
            Some(Err(failed)) => tracing::error!("{failed}"),
            None => {}
        }

        // Kept once the pointer lets go, rather than on every frame a step is
        // dragged through.
        let steps = state.snap_steps;
        if prefs.snap.unwrap_or_default() != steps && !pointer_down {
            prefs.snap = Some(steps);
            prefs_file.save(prefs);
        }
        let view = super::state::AssetView {
            kind: None,
            ..state.assets_view
        };
        if prefs.assets.unwrap_or_default() != view {
            prefs.assets = Some(view);
            prefs_file.save(prefs);
        }
        if prefs.console.unwrap_or_default() != state.console {
            prefs.console = Some(state.console);
            prefs_file.save(prefs);
        }
        // Kept once a typed size has stopped being dragged.
        if prefs.preview.unwrap_or_default() != state.preview && !pointer_down {
            prefs.preview = Some(state.preview);
            prefs_file.save(prefs);
        }
        // Kept once the pointer lets go, as the snap steps are.
        if !pointer_down && let Some(closed) = state.closed_rows_to_save(world) {
            prefs.collapsed = closed;
            prefs_file.save(prefs);
        }
    }

    /// After the view has settled its settings: the remote started or stopped
    /// to match them, and the agents' folder rules kept.
    pub fn sync(&mut self, pointer_down: bool) {
        self.sync_remote();
        self.save_agent_folders(pointer_down);
    }

    /// Outline colliders into this frame's debug lines: the selection's
    /// always, as Unity does, and every one while the viewport toggle is on.
    /// Every frame rather than when the UI redraws, which it does only when
    /// something changed, because a debug line lasts one frame.
    pub fn outline_colliders(&mut self, world: &World) {
        const SOLID: [f32; 4] = [0.45, 0.95, 0.55, 1.0];
        const TRIGGER: [f32; 4] = [0.95, 0.75, 0.3, 1.0];
        let all = self.state.show_colliders;
        let selection = &self.state.selection;
        if !all && selection.is_empty() {
            return;
        }
        let meshes = world.get_resource::<crate::scene::MeshBounds>();
        let Some(mut lines) = world.get_resource_mut::<crate::scene::DebugLines>() else {
            return;
        };
        let now = world
            .get_resource::<crate::scene::Time>()
            .map_or(0.0, |time| time.elapsed_time());
        let outline = &mut self.outline;
        world
            .query::<(&crate::scene::WorldTransform, &crate::scene::Collider)>()
            .for_each(|entity, (transform, collider)| {
                if (!all && !selection.contains(entity))
                    || crate::scene::editor_hidden::is_hidden(world, entity)
                {
                    return;
                }
                let geometry = collider
                    .shape
                    .uses_mesh()
                    .then(|| world.get::<crate::scene::MeshHandle>(entity))
                    .flatten()
                    .and_then(|handle| meshes.as_ref()?.geometry(*handle).cloned());
                outline.clear();
                crate::physics::outline::outline(
                    collider.shape,
                    transform.0,
                    geometry.as_deref(),
                    outline,
                );
                let color = if collider.is_trigger { TRIGGER } else { SOLID };
                for &(from, to) in outline.iter() {
                    lines.push(from, to, color, now, 0.0);
                }
            });
    }

    /// Draw the skeleton of every selected animated entity, as it is posed this
    /// frame: a line from each joint to its parent, through the line pass. A
    /// debug line lasts one frame, so like the colliders this is every frame.
    pub fn outline_skeletons(&self, world: &World) {
        const BONE: [f32; 4] = [0.95, 0.85, 0.35, 1.0];
        let selection = &self.state.selection;
        if selection.is_empty() {
            return;
        }
        let Some(animation) = world.get_resource::<crate::scene::animation::Animation>() else {
            return;
        };
        let Some(mut lines) = world.get_resource_mut::<crate::scene::DebugLines>() else {
            return;
        };
        let now = world
            .get_resource::<crate::scene::Time>()
            .map_or(0.0, |time| time.elapsed_time());
        for &entity in selection.entities() {
            let (Some((rig, joints)), Some(model)) = (
                animation.joints(entity),
                world.get::<crate::scene::WorldTransform>(entity),
            ) else {
                continue;
            };
            let at = |joint: usize| model.0.transform_point3(joints[joint].translation.into());
            for joint in 0..rig.joint_count() {
                if let Some(parent) = rig.parent(joint as u16) {
                    lines.push(at(usize::from(parent)), at(joint), BONE, now, 0.0);
                }
            }
        }
    }

    /// How the user likes the fly camera, for the controller the host owns.
    pub fn fly_camera(&self) -> crate::camera_controller::FlyCamera {
        self.state.settings.viewport
    }

    /// The centre of the selection, the point `F` frames, which the camera
    /// controller orbits.
    pub fn selection_centre(&self, world: &World) -> Option<glam::Vec3> {
        super::state::selection_sphere(world, self.state.selection.entities())
            .map(|(centre, _)| centre)
    }

    /// Whether the editor moved the camera since the last call — see
    /// `EditorState::take_camera_moved`.
    pub fn take_camera_moved(&mut self) -> bool {
        self.state.take_camera_moved()
    }

    /// Whether the user asked to restart Orrin since the last call; see
    /// `EditorState::request_restart`.
    pub fn take_restart_request(&mut self) -> bool {
        self.state.take_restart_request()
    }

    /// The window's close button: whether it may close now, or must wait on
    /// the question about the scene's unsaved work, which the next UI pass
    /// asks. See `EditorState::request_close`.
    pub fn close_requested(&mut self) -> bool {
        self.state.request_close()
    }

    /// Whether the user answered that question with a way out since the
    /// last call.
    pub fn take_quit_request(&mut self) -> bool {
        self.state.take_quit_request()
    }

    /// Whether the user asked for a script reload since the last call. Drained
    /// by the host at the start of the script phase — see
    /// `EditorState::script_reload_request`.
    #[cfg(feature = "scripting")]
    pub fn take_script_reload_request(&mut self) -> bool {
        self.state.take_script_reload_request()
    }
}
