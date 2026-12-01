use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use glam::Vec3;

use orrin_ecs::{Entity, World};
use orrin_registry::{AssetId, EntityId, Registry, Resolve};

use super::autosave::Autosave;
use super::gizmo::{Drag, Handle};
use super::selection::Selection;
use crate::asset_db::material::MaterialFile;
use crate::asset_db::{AssetDatabase, AssetKind};
use crate::scene::edit::{EditError, History, SceneEditor};
use crate::scene::prefab::Place;
use crate::scene::{
    self, Assets, LoadedScenes, LogBuffer, LogLevel, MaterialHandle, MeshHandle, Name, Play,
    PlayState, Prefabs, Time, Transform, entities,
};

/// Where the editor's Save/Load buttons read and write until a scene is
/// opened, or saved as another file, from the File menu or the Scenes tab.
/// Relative to the process's working directory.
pub const DEFAULT_SCENE_PATH: &str = "scene.orrin";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SceneRequest {
    Save,
    /// Replaces the current contents: every live entity is despawned first.
    Load,
    /// Load the scene's autosave in its place, as unsaved work.
    Recover,
}

/// What the transform gizmo edits. Select has no handles; the rest do (see
/// `editor::gizmo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GizmoMode {
    Select,
    Move,
    Rotate,
    Scale,
}

/// Whether gizmo axes follow the entity or the scene.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GizmoSpace {
    Local,
    World,
}

/// What a move drag quantises to when snapping, in metres.
pub const MOVE_SNAP: f32 = 0.25;

/// What a rotate drag quantises to when snapping, in degrees.
pub const ROTATE_SNAP: f32 = 15.0;

/// What a scale drag quantises its factor to when snapping.
pub const SCALE_SNAP: f32 = 0.1;

/// How the asset browser shows a folder. The user's to set from the
/// browser's bar, and remembered with their other preferences.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AssetView {
    pub layout: AssetLayout,
    pub sort: AssetSort,
    pub descending: bool,
    /// Only assets of this kind; `None` lists every kind. A filter for the
    /// session, so not remembered.
    #[serde(skip)]
    pub kind: Option<crate::asset_db::AssetKind>,
}

/// Rows with a small picture, or tiles with a large one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AssetLayout {
    #[default]
    List,
    Grid,
}

/// What a folder's assets are ordered by. Folders always come first, by name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AssetSort {
    #[default]
    Name,
    /// By extension, then name: every texture together, every mesh together.
    Type,
    /// The source file's size.
    Size,
    /// When the source file was last written.
    Modified,
}

/// What each tool snaps to. The user's to set from the snap button's menu,
/// and remembered with their other preferences.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SnapSteps {
    /// Metres.
    pub translate: f32,
    /// Degrees.
    pub rotate: f32,
    /// A plain ratio.
    pub scale: f32,
}

impl Default for SnapSteps {
    fn default() -> Self {
        Self {
            translate: MOVE_SNAP,
            rotate: ROTATE_SNAP,
            scale: SCALE_SNAP,
        }
    }
}

/// The colour each kind of viewport icon is drawn in: its marker, its badge,
/// a camera's wireframe and a selected one's reach. The user's to set from
/// View ▸ Icon colours, and remembered with their other preferences. sRGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct IconTints {
    pub light: [u8; 3],
    pub sound: [u8; 3],
    pub listener: [u8; 3],
    pub camera: [u8; 3],
    pub empty: [u8; 3],
}

impl Default for IconTints {
    fn default() -> Self {
        Self {
            light: [0xE2, 0xB6, 0x55],
            sound: [0xF0, 0x9A, 0x5E],
            listener: [0xD8, 0x8C, 0xEC],
            camera: [0x6C, 0xC4, 0xB8],
            empty: [220, 222, 228],
        }
    }
}

impl IconTints {
    pub fn of(&self, marker: super::pick::Marker) -> super::flat::Colour {
        use super::pick::Marker;
        let [r, g, b] = match marker {
            Marker::Light(_) => self.light,
            Marker::Audio { .. } => self.sound,
            Marker::Listener => self.listener,
            Marker::Empty => self.empty,
        };
        super::flat::Colour::from_rgb(r, g, b)
    }

    pub fn camera(&self) -> super::flat::Colour {
        let [r, g, b] = self.camera;
        super::flat::Colour::from_rgb(r, g, b)
    }
}

/// Which log levels the console shows: one bit per [`LogLevel`], all set to
/// begin with.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LevelFilter(u8);

impl Default for LevelFilter {
    fn default() -> Self {
        Self(u8::MAX)
    }
}

impl LevelFilter {
    pub fn shows(self, level: LogLevel) -> bool {
        self.0 & (1 << level as u8) != 0
    }

    pub fn set(&mut self, level: LogLevel, shown: bool) {
        if shown {
            self.0 |= 1 << level as u8;
        } else {
            self.0 &= !(1 << level as u8);
        }
    }
}

/// The console's two view choices, kept with the project's editor preferences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ConsoleOptions {
    /// Draw a run of the same message as one row with a count.
    pub collapse: bool,
    /// Empty the log when Play starts, so what it shows is that run's.
    pub clear_on_play: bool,
}

/// Which hierarchy rows the user closed, under each scene's file, by entity
/// id. Open is the default, so only what was closed is kept, and it is kept
/// with the project's editor preferences, so a scene reopens as it was left —
/// after a reload or a restart. An entity with no id yet has nothing that
/// outlives the session, and the hierarchy keeps its row's state for the
/// session alone.
#[derive(Default)]
pub struct ClosedRows {
    scenes: std::collections::HashMap<String, std::collections::HashSet<EntityId>>,
    /// Changed since the preferences last took a copy.
    changed: bool,
}

/// What becomes of unsaved work when another scene is opened over it, or the
/// window is closed on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenChoice {
    SaveFirst,
    Discard,
    Cancel,
}

/// What can be done to a prefab instance as a whole, from the tree's menu or
/// the inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefabAction {
    /// Write the instance back into its prefab.
    Apply,
    /// Throw away everything it overrides.
    Revert,
    /// Make it plain entities.
    Unpack,
    /// Point at its prefab in the asset browser.
    Reveal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpawnKind {
    Folder,
    Cube,
    Sphere,
    Plane,
    PointLight,
    SpotLight,
    DirectionalLight,
    Camera,
    Ui(crate::ui::create::UiKind),
}

impl SpawnKind {
    /// What the new entity is called.
    pub fn name(self) -> &'static str {
        match self {
            SpawnKind::Folder => "Folder",
            SpawnKind::Cube => "Cube",
            SpawnKind::Sphere => "Sphere",
            SpawnKind::Plane => "Plane",
            SpawnKind::PointLight => "Point Light",
            SpawnKind::SpotLight => "Spot Light",
            SpawnKind::DirectionalLight => "Directional Light",
            SpawnKind::Camera => "Camera",
            SpawnKind::Ui(kind) => kind.name(),
        }
    }
}

/// Spawn/despawn are *requested* by the panels during UI building and applied
/// by `apply` afterwards, so we never mutate the entity set while a panel is
/// iterating it.
pub struct EditorState {
    pub selection: Selection,
    pub scene_path: String,
    /// The project's persistent scene, loaded beside the scene while it plays.
    pub persistent_scene: Option<PathBuf>,
    /// What the top bar calls this session. Not the window title and not a
    /// path — just the name, so a run says which project it is inside. `None`
    /// outside a project, where the bar shows the scene file alone rather
    /// than a placeholder.
    pub project_name: Option<String>,
    /// The project's directory, which File → Export game hands the CLI.
    pub project_root: Option<PathBuf>,
    /// The export File → Export game started, and how the last one ended.
    pub export: super::export::Export,
    export_request: Option<orrin_project::export::Platform>,
    /// The hierarchy's search box. Lives here rather than in the panel so it
    /// survives the frame, and so a filtered tree stays filtered.
    pub hierarchy_query: String,
    /// The console's level toggles. Here for the reason the search box is.
    pub console_levels: LevelFilter,
    pub console_query: String,
    /// Where the console's script attributions lead.
    pub script_files: super::source::ScriptFiles,
    /// The console's toggles.
    pub console: ConsoleOptions,
    /// The inspector's property filter. Kept across selections, the way a
    /// search in a property panel usually is: looking for one field on several
    /// entities is the case it exists for.
    pub inspector_query: String,
    /// The Environment tab's filter, the inspector's kind over its settings.
    pub environment_query: String,
    /// The asset browser's filter, kept for the reason the others are.
    pub assets_query: String,
    /// The Scene Manager's filter over the project's scenes.
    pub scenes_query: String,
    /// The Scenes tab asks for a new scene's name below its filter: its plus
    /// and File ▸ New scene… both ask.
    pub naming_scene: bool,
    /// The hierarchy rows closed, kept across sessions.
    closed_rows: ClosedRows,
    pub assets_view: AssetView,
    /// The asset the browser marks, and the Import tab shows: the last one
    /// clicked there, or the prefab "Show in Assets" pointed at.
    pub revealed_asset: Option<AssetId>,
    /// The pointer was over the asset browser last frame, so Delete there is
    /// the browser's marked assets rather than the scene's selection.
    pub assets_hovered: bool,
    /// File ▸ Import… asked for the asset browser's file dialog: the
    /// browser's to take, since what is picked goes into the folder it has
    /// open.
    pub pick_files: bool,
    pub gizmo_mode: GizmoMode,
    pub gizmo_space: GizmoSpace,
    pub snap: bool,
    pub snap_steps: SnapSteps,
    /// Whether dragging one scale axis moves all three by the same ratio.
    pub scale_linked: bool,
    /// The frame-time readout floating in the viewport's corner.
    pub show_stats: bool,
    /// Every collider's outline, rather than only the selection's.
    pub show_colliders: bool,
    /// How the user likes the editor, in every project. Edited here by any
    /// panel; `SettingsStore::settle_model` applies and keeps a change. See
    /// `editor::settings`.
    pub settings: super::settings::Settings,
    /// What the environment overrides of `settings` for this run.
    pub environment: super::settings::Environment,
    /// Where `settings` is kept; `None` when there is no user directory and
    /// nothing is saved.
    pub settings_file: Option<PathBuf>,
    /// `settings.startup` as this run began with it, which a change there is
    /// waiting on a restart to differ from.
    pub started_with: super::settings::Startup,
    /// What this run draws through.
    pub backend: crate::gfx::BackendChoice,
    /// Why the live link is not listening, as `SettingsStore` last heard it.
    pub link_error: Option<String>,
    /// The remote as Settings ▸ Agents shows it: `None` while it is off, and
    /// why it is not listening when it should be.
    pub remote: Option<Result<super::remote::RemoteStatus, String>>,
    /// Who is connected to the remote, refreshed only when that changes.
    pub remote_peers: Vec<super::remote::RemotePeer>,
    /// The remote's change count `remote_peers` was last refreshed at.
    pub remote_peers_seen: u64,
    /// A connection Settings ▸ Agents asked to close.
    pub remote_disconnect: Option<u64>,
    /// The remote's virtual input device: an agent's playtest.
    pub game_input: super::remote::GameInput,
    /// The project's folder rules for agents, or why the file did not read —
    /// which refuses every folder until it is fixed. See Settings ▸ Agents.
    pub agent_folders: Result<orrin_remote::permissions::Folders, String>,
    /// The assets folder relative to the project root, as a folder rule names
    /// it, for the asset index's paths and the folder presets.
    pub agent_assets: String,
    /// The folder rules changed on the page and are not yet written.
    pub agent_folders_changed: bool,
    /// How many times [`apply`](Self::apply) has run: the remote waits on it
    /// to see a request it raised carried out.
    applied: u64,
    /// How many script reloads have landed, and how the last one went:
    /// whether it swapped, and what the console was told.
    reloads: (u64, Option<(bool, String)>),
    /// Settings ▸ Blender's Install add-on, running or as it last ended.
    pub addon: super::blender::Install,
    /// How the viewport draws the scene: shaded, or as its edges. `None` is
    /// shaded, which is what the renderer is handed too.
    pub wireframe: Option<crate::gfx::vulkan::wireframe::Wireframe>,
    /// What each view showing the renderer's material sphere asks of it this
    /// frame.
    pub material_previews: crate::gfx::vulkan::material_preview::Subjects,
    /// The handle being dragged, and the primary selection it was grabbed
    /// under. Dropped when the button is released or the primary changes.
    pub gizmo_drag: Option<(Entity, Drag)>,
    /// The handle under the pointer, or being dragged: drawn lit, and what
    /// keeps a click on a handle from also selecting what is behind it.
    pub gizmo_hot: Option<Handle>,
    /// What the pointer is over in the scene, picked as a click would pick
    /// it: outlined, so the click's result is known before it is made.
    pub hovered: Option<Entity>,
    /// Where a drag on the scene began, while it is drawing a selection
    /// rectangle.
    pub marquee: Option<glam::Vec2>,
    /// This frame's outlined meshes, for the renderer. Swapped into the
    /// overlay frame rather than copied, as the strokes are.
    pub outline: Vec<crate::gfx::vulkan::OutlineItem>,
    /// This frame's handles, for the renderer. Swapped into the overlay frame
    /// rather than copied.
    pub gizmo_strokes: Vec<crate::gfx::vulkan::GizmoVertex>,
    /// UI mode: clicks in the scene pick UI elements, and the selected one
    /// gets the rect tool instead of the transform gizmo.
    pub ui_mode: bool,
    /// The resolution the viewport shows the game's UI at.
    pub preview: super::preview::Preview,
    /// A drag of the rect tool, while the button is held.
    pub rect_drag: Option<super::rect_tool::RectDrag>,
    /// The part of the rect tool under the pointer, or being dragged.
    pub rect_hot: Option<super::rect_tool::Grip>,
    /// Every scene edit the panels make goes through this, by way of the
    /// requests below; see `scene::edit`. While the game plays it is a
    /// history of the fork, thrown away with it, and the scene's waits in
    /// [`Fork`].
    pub history: History,
    /// Component values the panels edited on detached copies this frame,
    /// applied by `apply` as part of the open gesture.
    edits: Vec<Edit>,
    /// Material assets the inspector edited this frame, the same way.
    material_edits: Vec<(AssetId, MaterialFile)>,
    /// Whether the pointer is down or a field has focus — while it is, the
    /// open gesture stays open. Set by the panels once a frame's widgets
    /// have run.
    holding: bool,
    /// Whether a field held the keyboard when the last frame ended. A toolkit
    /// that lets go of it on Escape before the editor runs leaves this the
    /// only record, on that frame, that the key was a field's.
    typing: bool,
    undo_request: bool,
    redo_request: bool,
    /// Not an edit: the camera is the editor's, not the scene's, so framing
    /// writes it directly rather than through the pipeline.
    frame_request: bool,
    camera_moved: bool,
    remove_request: Vec<(Entity, orrin_registry::ComponentId)>,
    /// Overrides to give back to the prefab: entity, component, path.
    revert_request: Vec<(
        Entity,
        orrin_registry::ComponentId,
        orrin_registry::FieldPath,
    )>,
    spawn_request: Option<SpawnKind>,
    /// Give the scene a Render Settings entity, holding what it is drawn with.
    render_settings_request: bool,
    /// Write a new scene file under this name and open it. Serviced by
    /// `apply` with the other scene requests, for the reason they are.
    new_scene_request: Option<String>,
    /// A scene asked to be opened over unsaved work, the open one when it is
    /// to be read again, waiting for the user to say what happens to that work.
    pending_open: Option<String>,
    /// Save the open scene, then open this one — the save-first answer to
    /// `pending_open`.
    open_after_save: Option<String>,
    /// Assets and folders, relative to the assets directory, waiting for the
    /// user to confirm they should be deleted: one question for all of them.
    pending_delete: Vec<String>,
    /// Those the user confirmed. Serviced by `apply`, after the panels, since a
    /// deleted prefab rescans the index the asset browser draws from.
    delete_request: Vec<String>,
    despawn_request: Vec<Entity>,
    /// Registered components to add, each at its default. Deferred like the
    /// rest: the inspector is mid-way through drawing that entity's
    /// components when the menu is clicked.
    add_request: Vec<(Entity, orrin_registry::ComponentId)>,
    /// Copy the selection's trees beside them.
    duplicate_request: bool,
    /// Take the selection's trees into `clipboard`.
    copy_request: bool,
    /// Spawn what `clipboard` holds beside the primary selection.
    paste_request: bool,
    /// What Copy took, for Paste: the session's rather than the scene's, so
    /// it outlives opening another scene.
    clipboard: Option<scene::prefab::Copied>,
    /// Edit the primary selection's name in its row: the hierarchy's to take.
    rename_request: bool,
    hide_requests: Vec<Entity>,
    /// `(child, new parent)`, with `None` meaning "detach to a root". Requested
    /// rather than applied inline for the same reason as the two above: the
    /// hierarchy panel is iterating a snapshot of the tree while it builds, and
    /// a reparent reshapes exactly that.
    reparent_request: Vec<(Entity, Option<Entity>)>,
    /// A prefab to place under an entity, or at the top level for `None`.
    /// Requested for the reason a reparent is: it reshapes the tree the
    /// hierarchy is iterating.
    instantiate_request: Option<(AssetId, Option<Entity>, Option<Vec3>)>,
    /// A whole-instance action, on the instance this entity is part of.
    prefab_request: Option<(PrefabAction, Entity)>,
    /// Not serviced by `apply`: bringing the asset browser forward is the
    /// view's, which drains it after its UI pass.
    reveal_request: bool,
    /// Bring the Import tab forward: the view's, like `reveal_request`.
    import_request: bool,
    /// Serviced by `apply`, because a rescan replaces the index the asset
    /// browser is drawing from.
    rescan_request: bool,
    /// Save the selection as a new prefab. Deferred because it can give the
    /// selection a new root, which reshapes the tree.
    save_prefab_request: bool,
    /// Not serviced by `apply` either: restyling has to happen between frames,
    /// so the editor drains it after the UI pass rather than during it.
    theme_request: Option<String>,
    /// Serviced by `apply` for the same reason spawn/despawn are: loading
    /// despawns every entity, and a `ScriptComponent`'s `Drop` tears down a
    /// managed object, which may only happen outside a dispatch window.
    scene_request: Option<SceneRequest>,
    /// Unlike the two above, this one is *not* serviced by `apply`: a script
    /// reload destroys and re-creates managed objects, which may only happen at
    /// the start of the frame's script phase, outside any dispatch window. The
    /// app drains it there.
    #[cfg(feature = "scripting")]
    script_reload_request: bool,
    /// A script and line to show in the user's editor. Drained after the UI
    /// pass like `theme_request`, so a panel only ever asks.
    open_source_request: Option<(PathBuf, u32)>,
    /// Serviced by `apply`: Stop despawns the fork, for the reason a load is
    /// deferred.
    transport_request: Option<Transport>,
    /// Drained by the app after the UI pass, which closes the window and
    /// starts the program again once the event loop has returned.
    restart_request: bool,
    /// Save the scene, then raise `restart_request` if that worked.
    restart_after_save: bool,
    /// The window was asked to close over unsaved work, and waits for the
    /// user to say what happens to that work.
    pending_close: bool,
    /// Save the scene, then raise `quit_request` if that worked: the
    /// save-first answer to `pending_close`.
    quit_after_save: bool,
    /// Drained by the app after the UI pass, which closes the window.
    quit_request: bool,
    /// What Stop goes back to. `Some` exactly while the game is live.
    fork: Option<Fork>,
    pub autosave: Autosave,
}

/// One component value a panel edited on a detached copy.
struct Edit {
    entity: Entity,
    component: orrin_registry::ComponentId,
    value: orrin_registry::Value,
    /// Whether the rest of the selection takes the same change; see
    /// `editor::spread`.
    spread: bool,
}

/// How many edits, additions and removals had been asked for at a moment in
/// a frame, so the ones asked for after it can be told apart.
#[derive(Clone, Copy)]
pub struct Posted {
    edits: usize,
    adds: usize,
    removes: usize,
}

/// A press of one of the transport's buttons.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Transport {
    PlayStop,
    Pause,
    Step,
}

/// The scene as it was when Play was pressed, and the edit-mode state that
/// belongs to it rather than to the fork.
///
/// The scene is held as its document — what a save would write — because
/// that is the one form of it the engine already knows how to put back
/// exactly, scripts and prefab instances included: Stop is a load of it.
struct Fork {
    document: orrin_registry::SceneDocument,
    camera: scene::Camera,
    history: History,
    /// What was selected when Play was pressed, by identity: the scene comes
    /// back in new slots.
    selection: Vec<EntityId>,
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            selection: Selection::default(),
            scene_path: DEFAULT_SCENE_PATH.to_owned(),
            persistent_scene: None,
            project_name: None,
            project_root: None,
            export: super::export::Export::default(),
            export_request: None,
            hierarchy_query: String::new(),
            console_levels: LevelFilter::default(),
            console_query: String::new(),
            script_files: Default::default(),
            console: Default::default(),
            inspector_query: String::new(),
            environment_query: String::new(),
            assets_query: String::new(),
            scenes_query: String::new(),
            naming_scene: false,
            closed_rows: ClosedRows::default(),
            assets_view: AssetView::default(),
            revealed_asset: None,
            assets_hovered: false,
            pick_files: false,
            gizmo_mode: GizmoMode::Select,
            gizmo_space: GizmoSpace::World,
            snap: false,
            snap_steps: SnapSteps::default(),
            scale_linked: false,
            show_stats: false,
            show_colliders: false,
            settings: Default::default(),
            environment: Default::default(),
            settings_file: None,
            started_with: Default::default(),
            backend: crate::gfx::BackendChoice::DEFAULT,
            link_error: None,
            remote: None,
            remote_peers: Vec::new(),
            remote_peers_seen: 0,
            remote_disconnect: None,
            game_input: Default::default(),
            agent_folders: Ok(orrin_remote::permissions::Folders::default()),
            agent_assets: String::new(),
            agent_folders_changed: false,
            applied: 0,
            reloads: (0, None),
            addon: Default::default(),
            wireframe: None,
            material_previews: Default::default(),
            gizmo_drag: None,
            gizmo_hot: None,
            hovered: None,
            marquee: None,
            gizmo_strokes: Vec::new(),
            ui_mode: false,
            preview: Default::default(),
            rect_drag: None,
            rect_hot: None,
            outline: Vec::new(),
            history: History::default(),
            edits: Vec::new(),
            material_edits: Vec::new(),
            holding: false,
            typing: false,
            undo_request: false,
            redo_request: false,
            frame_request: false,
            camera_moved: false,
            remove_request: Vec::new(),
            revert_request: Vec::new(),
            spawn_request: None,
            render_settings_request: false,
            new_scene_request: None,
            pending_open: None,
            open_after_save: None,
            pending_delete: Vec::new(),
            delete_request: Vec::new(),
            despawn_request: Vec::new(),
            add_request: Vec::new(),
            duplicate_request: false,
            copy_request: false,
            paste_request: false,
            clipboard: None,
            rename_request: false,
            hide_requests: Vec::new(),
            reparent_request: Vec::new(),
            instantiate_request: None,
            prefab_request: None,
            reveal_request: false,
            import_request: false,
            rescan_request: false,
            save_prefab_request: false,
            theme_request: None,
            scene_request: None,
            #[cfg(feature = "scripting")]
            script_reload_request: false,
            open_source_request: None,
            transport_request: None,
            restart_request: false,
            restart_after_save: false,
            pending_close: false,
            quit_after_save: false,
            quit_request: false,
            fork: None,
            autosave: Autosave::new(PathBuf::from(".orrin/autosave"), Instant::now()),
        }
    }
}

impl EditorState {
    pub fn new(project: Option<&orrin_project::Project>) -> Self {
        Self {
            project_name: project.map(|project| project.name().to_owned()),
            project_root: project.map(|project| project.root().to_path_buf()),
            persistent_scene: project.and_then(|project| project.persistent_scene()),
            autosave: Autosave::new(
                project
                    .map_or_else(|| PathBuf::from(".orrin"), |p| p.editor_dir())
                    .join("autosave"),
                Instant::now(),
            ),
            ..Self::default()
        }
    }

    /// Export the project for `platform`, from File → Export game.
    pub fn request_export(&mut self, platform: orrin_project::export::Platform) {
        self.export_request = Some(platform);
    }

    pub fn take_export_request(&mut self) -> Option<orrin_project::export::Platform> {
        self.export_request.take()
    }

    /// Play from edit mode; Stop from play.
    pub fn request_play(&mut self) {
        self.transport_request = Some(Transport::PlayStop);
    }

    /// Pause a playing game, or resume a paused one.
    pub fn request_pause(&mut self) {
        self.transport_request = Some(Transport::Pause);
    }

    /// One frame of a live game, leaving it paused.
    pub fn request_step(&mut self) {
        self.transport_request = Some(Transport::Step);
    }

    /// Whether the game is live: the world is the fork.
    pub fn playing(&self) -> bool {
        self.fork.is_some()
    }

    /// Whether the scene has changes its file does not, the fork's aside.
    pub fn scene_dirty(&self) -> bool {
        self.fork
            .as_ref()
            .map_or(&self.history, |fork| &fork.history)
            .is_dirty()
    }

    /// Write a copy of unsaved work if one is owed, and report the last one
    /// that finished. See `editor::autosave`.
    pub fn autosave(&mut self, world: &mut World, registry: &Registry, now: Instant) {
        match self.autosave.finished() {
            Some(Ok(path)) => log(
                world,
                LogLevel::Info,
                format!("autosaved to {}", path.display()),
            ),
            Some(Err(error)) => log(world, LogLevel::Warning, error),
            None => {}
        }
        let version = self.history.version();
        if self.playing()
            || self.holding
            || !self.history.is_dirty()
            || !self.autosave.due(now, version)
        {
            return;
        }
        let document = scene::to_document(world, registry);
        let path = self.autosave.path(&self.scene_path);
        self.autosave.write(document, path, version, now);
    }

    pub fn request_spawn(&mut self, kind: SpawnKind) {
        self.spawn_request = Some(kind);
    }

    pub fn request_add_render_settings(&mut self) {
        self.render_settings_request = true;
    }

    /// Write a new scene called `name` beside the project's others, and open it.
    pub fn request_new_scene(&mut self, name: impl Into<String>) {
        self.new_scene_request = Some(name.into());
    }

    /// Open `path`, or, over unsaved work, ask first: see
    /// [`pending_open`](Self::pending_open).
    pub fn request_open_scene_checked(&mut self, path: impl Into<String>) {
        if self.scene_dirty() {
            self.pending_open = Some(path.into());
        } else {
            self.request_open_scene(path);
        }
    }

    /// Read the open scene's file again, or, over unsaved work, ask first.
    pub fn request_reload_checked(&mut self) {
        self.request_open_scene_checked(self.scene_path.clone());
    }

    /// Whether the scene waiting on an answer is the open one read again.
    pub fn pending_is_reload(&self) -> bool {
        self.pending_open.as_deref() == Some(self.scene_path.as_str())
    }

    /// Ask to delete the asset or folder at `rel`, relative to the assets
    /// directory. Nothing happens until [`resolve_delete`](Self::resolve_delete).
    pub fn request_delete_asset(&mut self, rel: impl Into<String>) {
        self.pending_delete = vec![rel.into()];
    }

    /// [`request_delete_asset`](Self::request_delete_asset) for several at
    /// once, asked about together.
    pub fn request_delete_assets(&mut self, rels: Vec<String>) {
        self.pending_delete = rels;
    }

    /// What is waiting to be confirmed for deletion.
    pub fn pending_delete(&self) -> Option<&[String]> {
        (!self.pending_delete.is_empty()).then_some(self.pending_delete.as_slice())
    }

    pub fn resolve_delete(&mut self, confirmed: bool) {
        let pending = std::mem::take(&mut self.pending_delete);
        if confirmed {
            self.delete_request = pending;
        }
    }

    /// The scene waiting on an answer about the open one's unsaved work.
    pub fn pending_open(&self) -> Option<&str> {
        self.pending_open.as_deref()
    }

    pub fn resolve_open(&mut self, choice: OpenChoice) {
        let Some(path) = self.pending_open.take() else {
            return;
        };
        match choice {
            OpenChoice::SaveFirst => self.open_after_save = Some(path),
            OpenChoice::Discard => self.request_open_scene(path),
            OpenChoice::Cancel => {}
        }
    }

    /// Make `path` the scene file and load it.
    pub fn request_open_scene(&mut self, path: impl Into<String>) {
        self.scene_path = plain(path.into());
        self.scene_request = Some(SceneRequest::Load);
    }

    pub fn request_scene(&mut self, request: SceneRequest) {
        self.scene_request = Some(request);
    }

    pub fn request_despawn(&mut self, entity: Entity) {
        self.despawn_request.push(entity);
    }

    pub fn request_despawn_selection(&mut self) {
        self.despawn_request
            .extend_from_slice(self.selection.entities());
    }

    pub fn request_reparent(&mut self, child: Entity, parent: Option<Entity>) {
        self.reparent_request.push((child, parent));
    }

    pub fn request_save_prefab(&mut self) {
        self.save_prefab_request = true;
    }

    pub fn request_instantiate(&mut self, prefab: AssetId, parent: Option<Entity>) {
        self.instantiate_request = Some((prefab, parent, None));
    }

    /// Place a prefab at the top level, standing at `at`.
    pub fn request_instantiate_at(&mut self, prefab: AssetId, at: Vec3) {
        self.instantiate_request = Some((prefab, None, Some(at)));
    }

    pub fn request_prefab_action(&mut self, action: PrefabAction, entity: Entity) {
        self.prefab_request = Some((action, entity));
    }

    /// Point the asset browser at `id`, and bring it forward.
    pub fn reveal_asset(&mut self, id: AssetId) {
        self.revealed_asset = Some(id);
        self.reveal_request = true;
    }

    pub fn take_reveal_request(&mut self) -> bool {
        std::mem::take(&mut self.reveal_request)
    }

    pub fn request_import_page(&mut self) {
        self.import_request = true;
    }

    pub fn take_import_request(&mut self) -> bool {
        std::mem::take(&mut self.import_request)
    }

    pub fn request_prefab_rescan(&mut self) {
        self.rescan_request = true;
    }

    /// Give `component` the value a panel edited a detached copy of.
    pub fn edit(
        &mut self,
        entity: Entity,
        component: orrin_registry::ComponentId,
        value: orrin_registry::Value,
    ) {
        self.edits.push(Edit {
            entity,
            component,
            value,
            spread: false,
        });
    }

    /// Where the edits, additions and removals asked for so far end.
    pub fn posted(&self) -> Posted {
        Posted {
            edits: self.edits.len(),
            adds: self.add_request.len(),
            removes: self.remove_request.len(),
        }
    }

    /// Make every edit, addition and removal asked for on the primary
    /// selection since `from` reach the rest of the selection too, as part of
    /// the same step: an edit as the change it made (see `editor::spread`),
    /// an addition or removal on each entity it applies to.
    pub fn spread(&mut self, from: Posted) {
        let Some(primary) = self.selection.primary() else {
            return;
        };
        for edit in &mut self.edits[from.edits..] {
            edit.spread |= edit.entity == primary;
        }
        let others: Vec<Entity> = self
            .selection
            .entities()
            .iter()
            .copied()
            .filter(|&entity| entity != primary)
            .collect();
        for (requests, from) in [
            (&mut self.add_request, from.adds),
            (&mut self.remove_request, from.removes),
        ] {
            let asked: Vec<orrin_registry::ComponentId> = requests[from..]
                .iter()
                .filter(|(entity, _)| *entity == primary)
                .map(|(_, id)| id.clone())
                .collect();
            for id in asked {
                requests.extend(others.iter().map(|&other| (other, id.clone())));
            }
        }
    }

    /// Copy every selected tree beside itself; see `scene::prefab::copy`.
    pub fn request_duplicate(&mut self) {
        self.duplicate_request = true;
    }

    pub fn request_copy(&mut self) {
        self.copy_request = true;
    }

    pub fn request_paste(&mut self) {
        self.paste_request = true;
    }

    /// Whether Copy has taken anything for Paste to put back.
    pub fn can_paste(&self) -> bool {
        self.clipboard
            .as_ref()
            .is_some_and(|copied| !copied.is_empty())
    }

    /// Edit the primary selection's name in the hierarchy.
    pub fn request_rename(&mut self) {
        self.rename_request = true;
    }

    pub fn take_rename_request(&mut self) -> bool {
        std::mem::take(&mut self.rename_request)
    }

    /// Give material asset `id` the parameters and slots of `file`, saved to
    /// its file when the gesture ends.
    pub fn edit_material(&mut self, id: AssetId, file: MaterialFile) {
        self.material_edits.push((id, file));
    }

    /// The increment a drag of the current tool snaps to: when the toggle is
    /// on, or while `held` (Ctrl) is down.
    pub fn snap_step(&self, held: bool) -> Option<f32> {
        if !(self.snap || held) {
            return None;
        }
        match self.gizmo_mode {
            GizmoMode::Move => Some(self.snap_steps.translate),
            GizmoMode::Rotate => Some(self.snap_steps.rotate),
            GizmoMode::Scale => Some(self.snap_steps.scale),
            GizmoMode::Select => None,
        }
    }

    /// Keep the open gesture open through this frame, or let it close.
    pub fn hold(&mut self, holding: bool) {
        self.holding = holding;
    }

    /// Record whether a field holds the keyboard as this frame ends.
    pub fn set_typing(&mut self, typing: bool) {
        self.typing = typing;
    }

    /// Whether a field held the keyboard when the last frame ended.
    pub fn was_typing(&self) -> bool {
        self.typing
    }

    /// Point the camera at the selection, near enough to fill the view.
    pub fn request_frame(&mut self) {
        self.frame_request = true;
    }

    /// Whether the editor moved the camera since the last call. The app
    /// drains it to bring the fly camera's own heading in line, which would
    /// otherwise turn the view straight back.
    pub fn take_camera_moved(&mut self) -> bool {
        std::mem::take(&mut self.camera_moved)
    }

    pub fn request_undo(&mut self) {
        self.undo_request = true;
    }

    pub fn request_redo(&mut self) {
        self.redo_request = true;
    }

    pub fn request_remove_component(&mut self, entity: Entity, id: orrin_registry::ComponentId) {
        self.remove_request.push((entity, id));
    }

    pub fn request_revert(
        &mut self,
        entity: Entity,
        component: orrin_registry::ComponentId,
        path: orrin_registry::FieldPath,
    ) {
        self.revert_request.push((entity, component, path));
    }

    /// Hide `entity` and what is under it from the editor's view, or show it
    /// again. See `scene::editor_hidden`.
    pub fn request_toggle_hidden(&mut self, entity: Entity) {
        self.hide_requests.push(entity);
    }

    pub fn request_add_component(&mut self, entity: Entity, id: orrin_registry::ComponentId) {
        self.add_request.push((entity, id));
    }

    pub fn request_theme(&mut self, name: impl Into<String>) {
        self.theme_request = Some(name.into());
    }

    pub fn take_theme_request(&mut self) -> Option<String> {
        self.theme_request.take()
    }

    #[cfg(feature = "scripting")]
    pub fn request_script_reload(&mut self) {
        self.script_reload_request = true;
    }

    #[cfg(feature = "scripting")]
    pub fn take_script_reload_request(&mut self) -> bool {
        std::mem::take(&mut self.script_reload_request)
    }

    pub fn request_open_source(&mut self, file: PathBuf, line: u32) {
        self.open_source_request = Some((file, line));
    }

    pub fn take_open_source_request(&mut self) -> Option<(PathBuf, u32)> {
        self.open_source_request.take()
    }

    /// Close Orrin and start it again, saving the scene first when it has
    /// unsaved work.
    pub fn request_restart(&mut self) {
        if self.scene_dirty() {
            self.restart_after_save = true;
        } else {
            self.restart_request = true;
        }
    }

    pub fn take_restart_request(&mut self) -> bool {
        std::mem::take(&mut self.restart_request)
    }

    /// Whether the window may close now. Over unsaved work it may not: the
    /// question is put instead, and a close asked for again while it is up
    /// leaves it up rather than answering it.
    pub fn request_close(&mut self) -> bool {
        if !self.scene_dirty() {
            return true;
        }
        self.pending_close = true;
        false
    }

    /// The hierarchy rows closed in the open scene, by entity id.
    pub fn closed_rows(&self) -> Option<&std::collections::HashSet<EntityId>> {
        self.closed_rows.scenes.get(&self.scene_key())
    }

    pub fn set_row_open(&mut self, id: EntityId, open: bool) {
        let key = self.scene_key();
        let rows = &mut self.closed_rows;
        let closed = rows.scenes.entry(key).or_default();
        let changed = if open {
            closed.remove(&id)
        } else {
            closed.insert(id)
        };
        rows.changed |= changed;
    }

    /// Start from what an earlier session kept; see [`ClosedRows`].
    pub fn seed_closed_rows(&mut self, saved: &BTreeMap<String, Vec<String>>) {
        self.closed_rows.scenes = saved
            .iter()
            .map(|(scene, ids)| {
                let ids = ids.iter().filter_map(|id| id.parse().ok()).collect();
                (scene.clone(), ids)
            })
            .collect();
    }

    /// Every scene's closed rows as the preferences keep them, when they
    /// changed since last asked; the open scene's are first cut to the ids
    /// still in `world`, so the list never outgrows the scenes it describes.
    pub fn closed_rows_to_save(&mut self, world: &World) -> Option<BTreeMap<String, Vec<String>>> {
        if !std::mem::take(&mut self.closed_rows.changed) {
            return None;
        }
        let key = self.scene_key();
        if let Some(closed) = self.closed_rows.scenes.get_mut(&key) {
            let mut alive = std::collections::HashSet::new();
            world.query::<&EntityId>().for_each(|_, id| {
                alive.insert(*id);
            });
            closed.retain(|id| alive.contains(id));
        }
        self.closed_rows
            .scenes
            .retain(|_, closed| !closed.is_empty());
        Some(
            self.closed_rows
                .scenes
                .iter()
                .map(|(scene, ids)| {
                    let mut ids: Vec<String> = ids.iter().map(EntityId::to_string).collect();
                    ids.sort_unstable();
                    (scene.clone(), ids)
                })
                .collect(),
        )
    }

    /// The open scene's file as the preferences name it: relative to the
    /// project when it is inside it, so the name does not change with how
    /// the file was reached.
    fn scene_key(&self) -> String {
        let path = std::path::Path::new(&self.scene_path);
        self.project_root
            .as_deref()
            .and_then(|root| path.strip_prefix(root).ok())
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    /// Whether a close is waiting on an answer about the scene's unsaved work.
    pub fn pending_close(&self) -> bool {
        self.pending_close
    }

    pub fn resolve_close(&mut self, choice: OpenChoice) {
        if !std::mem::take(&mut self.pending_close) {
            return;
        }
        match choice {
            OpenChoice::SaveFirst => self.quit_after_save = true,
            OpenChoice::Discard => self.quit_request = true,
            OpenChoice::Cancel => {}
        }
    }

    /// Whether the session should end now; drained by the app after the UI
    /// pass, as a restart is.
    pub fn take_quit_request(&mut self) -> bool {
        std::mem::take(&mut self.quit_request)
    }

    pub fn apply(&mut self, world: &mut World, registry: &Registry) {
        self.apply_edits(world, registry);
        // Not through the edit pipeline: what the editor shows is not the
        // scene, so it is neither undone nor left unsaved.
        for entity in std::mem::take(&mut self.hide_requests) {
            if !world.is_alive(entity) {
                continue;
            }
            let id = scene::edit::ensure_id(world, entity);
            if world.get_resource::<scene::EditorHidden>().is_none() {
                world.insert_resource(scene::EditorHidden::default());
            }
            world.resource_mut::<scene::EditorHidden>().toggle(id);
        }
        if let Some((action, entity)) = self.prefab_request.take()
            && world.is_alive(entity)
        {
            self.prefab_action(world, registry, action, entity);
        }
        if std::mem::take(&mut self.save_prefab_request) {
            self.save_prefab(world, registry);
        }
        if std::mem::take(&mut self.frame_request)
            && let Some(camera) = framed(world, self.selection.entities())
        {
            *world.resource_mut::<scene::Camera>() = camera;
            self.camera_moved = true;
        }
        // Not an edit: the prefabs changed on disk, and their instances follow.
        if std::mem::take(&mut self.rescan_request) {
            for issue in scene::prefab::rescan(world, registry) {
                log(world, LogLevel::Warning, issue);
            }
        }
        if let Some(request) = self.transport_request.take() {
            self.transport(world, registry, request);
        }
        if let Some(name) = self.new_scene_request.take() {
            let (level, message) = if self.playing() {
                (
                    LogLevel::Warning,
                    "new scene: the game is playing; Stop it first".to_owned(),
                )
            } else {
                self.new_scene(world, registry, &name)
            };
            log(world, level, message);
        }
        for rel in std::mem::take(&mut self.delete_request) {
            self.delete_asset(world, &rel);
        }
        if let Some(request) = self.scene_request.take() {
            let (level, message) = self.scene(world, registry, request);
            log(world, level, message);
        }
        if std::mem::take(&mut self.restart_after_save) {
            let (level, message) = self.scene(world, registry, SceneRequest::Save);
            let saved = level != LogLevel::Error && !self.playing();
            log(world, level, message);
            if saved {
                self.restart_request = true;
            } else {
                log(
                    world,
                    LogLevel::Warning,
                    "restart cancelled: the scene was not saved".to_owned(),
                );
            }
        }
        if std::mem::take(&mut self.quit_after_save) {
            let (level, message) = self.scene(world, registry, SceneRequest::Save);
            let saved = level != LogLevel::Error && !self.playing();
            log(world, level, message);
            if saved {
                self.quit_request = true;
            } else {
                log(
                    world,
                    LogLevel::Warning,
                    "quit cancelled: the scene was not saved".to_owned(),
                );
            }
        }
        if let Some(path) = self.open_after_save.take() {
            let (level, message) = self.scene(world, registry, SceneRequest::Save);
            let saved = level != LogLevel::Error;
            log(world, level, message);
            if saved {
                self.scene_path = path;
                let (level, message) = self.scene(world, registry, SceneRequest::Load);
                log(world, level, message);
            }
        }
        self.applied += 1;
    }

    /// How many times [`apply`](Self::apply) has run.
    pub fn applied(&self) -> u64 {
        self.applied
    }

    /// A script reload landed: whether it swapped, and what it said.
    pub fn script_reloaded(&mut self, swapped: bool, message: String) {
        self.reloads = (self.reloads.0 + 1, Some((swapped, message)));
    }

    /// How many script reloads have landed, and the last one's outcome.
    pub fn reloads(&self) -> (u64, Option<&(bool, String)>) {
        (self.reloads.0, self.reloads.1.as_ref())
    }

    fn scene(
        &mut self,
        world: &mut World,
        registry: &Registry,
        request: SceneRequest,
    ) -> (LogLevel, String) {
        match request {
            _ if self.playing() => (
                LogLevel::Warning,
                format!(
                    "the game is playing: Stop it first, or the game's state would \
                         replace {}",
                    self.scene_path
                ),
            ),
            SceneRequest::Save => {
                SceneEditor::new(world, registry, &mut self.history).commit();
                let saved = save_scene(world, registry, &self.scene_path);
                if saved.0 != LogLevel::Error {
                    self.history.mark_saved();
                    self.autosave
                        .saved(&self.scene_path, self.history.version());
                }
                saved
            }
            SceneRequest::Recover => {
                self.selection.clear();
                let path = self.autosave.path(&self.scene_path);
                let loaded = load_scene(world, registry, &path.to_string_lossy());
                if loaded.0 != LogLevel::Error {
                    self.history.clear_unsaved();
                    self.opened(world);
                }
                loaded
            }
            SceneRequest::Load => {
                self.selection.clear();
                let loaded = load_scene(world, registry, &self.scene_path);
                if loaded.0 != LogLevel::Error {
                    self.history.clear();
                    self.opened(world);
                }
                loaded
            }
        }
    }

    /// What the panels asked of the scene this frame, through the edit
    /// pipeline.
    fn apply_edits(&mut self, world: &mut World, registry: &Registry) {
        // Not an edit: what is copied is the session's, and the scene keeps
        // only the ids a copy gave it.
        self.selection.retain_alive(world);
        if std::mem::take(&mut self.copy_request)
            && let Some(copied) = scene::prefab::copy(world, registry, self.selection.entities())
        {
            self.clipboard = Some(copied);
        }
        let duplicate = std::mem::take(&mut self.duplicate_request)
            .then(|| scene::prefab::copy(world, registry, self.selection.entities()))
            .flatten();
        let paste_under = std::mem::take(&mut self.paste_request).then(|| {
            self.selection
                .primary()
                .and_then(|primary| scene::persist::live_parent(world, primary))
        });
        let mut editor = SceneEditor::new(world, registry, &mut self.history);
        let mut failed: Vec<(LogLevel, String)> = Vec::new();
        let fail = |error: EditError| (LogLevel::Error, error.to_string());

        let others: Vec<Entity> = self
            .selection
            .entities()
            .iter()
            .copied()
            .filter(|&entity| Some(entity) != self.selection.primary())
            .collect();
        for edit in self.edits.drain(..) {
            let before = (edit.spread && !others.is_empty())
                .then(|| {
                    scene::persist::read_component(
                        editor.world(),
                        registry,
                        edit.entity,
                        &edit.component,
                    )
                })
                .flatten();
            let Edit {
                entity,
                component,
                value,
                ..
            } = edit;
            if let Some(before) = before {
                for &other in &others {
                    let theirs =
                        scene::persist::read_component(editor.world(), registry, other, &component);
                    if let Some(theirs) = theirs {
                        let spread = super::spread::spread(&before, &value, &theirs);
                        failed.extend(editor.set(other, &component, spread).err().map(fail));
                    }
                }
            }
            failed.extend(editor.set(entity, &component, value).err().map(fail));
        }
        for (id, file) in self.material_edits.drain(..) {
            failed.extend(editor.set_material(id, file).err().map(fail));
        }
        if !self.holding {
            failed.extend(editor.try_commit().err().map(fail));
        }
        if std::mem::take(&mut self.undo_request) {
            failed.extend(editor.undo().err().map(fail));
        }
        if std::mem::take(&mut self.redo_request) {
            failed.extend(editor.redo().err().map(fail));
        }

        if let Some(kind) = self.spawn_request.take() {
            let label = format!("Create {}", kind.name());
            let selected = self.selection.primary();
            let spawned = editor.replace(label, &[], |world, _| {
                let spawned = spawn(world, kind, selected);
                let root = spawned.map(|(_, root)| root);
                (
                    spawned.map(|(entity, _)| entity),
                    root.into_iter().collect(),
                )
            });
            if let Some(entity) = spawned {
                self.selection.set(entity);
            }
        }
        if std::mem::take(&mut self.render_settings_request)
            && scene::render_settings::source(editor.world()).is_none()
        {
            let settings = scene::render_settings::capture(editor.world());
            let entity = editor.replace("Add render settings", &[], |world, _| {
                let entity = world.spawn();
                world.insert(entity, Name::new("Render Settings"));
                world.insert(entity, settings);
                (entity, vec![entity])
            });
            self.selection.set(entity);
        }
        if !self.despawn_request.is_empty() {
            let doomed = std::mem::take(&mut self.despawn_request);
            failed.extend(editor.despawn(&doomed).err().map(fail));
        }
        let adds: Vec<(Entity, orrin_registry::ComponentId)> =
            std::mem::take(&mut self.add_request)
                .into_iter()
                .filter(|(entity, id)| {
                    editor.world().is_alive(*entity)
                        && registry
                            .get(id)
                            .is_some_and(|vtable| !vtable.has(editor.world(), *entity))
                })
                .collect();
        let mut add_all = |editor: &mut SceneEditor| {
            for (entity, id) in &adds {
                let default = registry.get(id).expect("filtered above").default();
                failed.extend(editor.add_component(*entity, id, default).err().map(fail));
            }
        };
        match &adds[..] {
            [] => {}
            [_] => add_all(&mut editor),
            [(_, id), ..] => {
                let label = format!(
                    "Add {} to {} entities",
                    component_name(registry, id),
                    adds.len()
                );
                editor.batch(label, add_all);
            }
        }
        // A removal spread over the selection reaches only what has one.
        let removes: Vec<(Entity, orrin_registry::ComponentId)> =
            std::mem::take(&mut self.remove_request)
                .into_iter()
                .filter(|(entity, id)| {
                    editor.world().is_alive(*entity)
                        && scene::persist::read_component(editor.world(), registry, *entity, id)
                            .is_some()
                })
                .collect();
        let mut remove_all = |editor: &mut SceneEditor| {
            for (entity, id) in &removes {
                failed.extend(editor.remove_component(*entity, id).err().map(fail));
            }
        };
        match &removes[..] {
            [] => {}
            [_] => remove_all(&mut editor),
            [(_, id), ..] => {
                let label = format!(
                    "Remove {} from {} entities",
                    component_name(registry, id),
                    removes.len()
                );
                editor.batch(label, remove_all);
            }
        }
        for (entity, component, path) in std::mem::take(&mut self.revert_request) {
            let reverted =
                editor.changed("Revert override", entity, &component, |world, registry| {
                    scene::prefab::revert(world, registry, entity, &component, &path)
                });
            if let Err(error) = reverted {
                let message = format!(
                    "reverting {component} on entity {}: {error}",
                    entity.index()
                );
                failed.push((LogLevel::Error, message));
            }
        }

        let moves = std::mem::take(&mut self.reparent_request);
        // One dragged along with an ancestor that is also moving keeps its
        // place under that ancestor, as a file does in a moved folder.
        let moves: Vec<(Entity, Option<Entity>)> = moves
            .iter()
            .copied()
            .filter(|&(child, _)| {
                !moves
                    .iter()
                    .any(|&(other, _)| other != child && is_under(editor.world(), child, other))
            })
            .collect();
        let mut reparent_all = |editor: &mut SceneEditor| {
            for &(child, parent) in &moves {
                // `keep_world`: a drag in the tree changes who owns an object,
                // not where it is. Without it, dropping something onto a
                // distant parent would fling it across the scene.
                if let Err(error) = editor.reparent(child, parent, true) {
                    failed.push((LogLevel::Warning, error.to_string()));
                }
            }
        };
        match moves.len() {
            0 => {}
            1 => reparent_all(&mut editor),
            n => editor.batch(format!("Reparent {n} entities"), reparent_all),
        }

        if let Some((asset, parent, at)) = self.instantiate_request.take() {
            let name = mesh_name(editor.world(), asset)
                .or_else(|| {
                    let prefabs = editor.world().get_resource::<Prefabs>()?;
                    prefabs.get(asset).map(|p| p.name().to_owned())
                })
                .unwrap_or_else(|| asset.to_string());
            let placed =
                editor.replace(format!("Place {name}"), &[], |world, registry| match place(
                    world, registry, asset, parent, at, None,
                ) {
                    Ok(root) => (Ok(root), vec![root]),
                    Err(error) => (Err(error), Vec::new()),
                });
            match placed {
                Ok(root) => self.selection.set(root),
                Err(error) => failed.push((LogLevel::Error, error)),
            }
        }

        let pastes = [
            duplicate
                .as_ref()
                .map(|copied| ("Duplicate", copied, Place::Beside)),
            paste_under
                .zip(self.clipboard.as_ref())
                .map(|(parent, copied)| ("Paste", copied, Place::Under(parent))),
        ];
        for (verb, copied, place) in pastes.into_iter().flatten() {
            let (copies, issues) = editor.replace(
                format!("{verb} {}", copied.label()),
                &[],
                |world, registry| {
                    let (roots, issues) = scene::prefab::paste(world, registry, copied, place);
                    ((roots.clone(), issues), roots)
                },
            );
            failed.extend(
                issues
                    .into_iter()
                    .map(|issue| (LogLevel::Warning, issue.to_string())),
            );
            if let Some((first, rest)) = copies.split_first() {
                self.selection.set(*first);
                for &copy in rest {
                    self.selection.toggle(copy);
                }
            }
        }

        for (level, message) in failed {
            log(editor.world(), level, message);
        }
        self.selection.retain_alive(editor.world());
    }
}

/// The camera turned on `selection` from where it already looks, and backed
/// off until the sphere around the selection's bounds fits the view — or
/// `None` when nothing selected has a place.
///
/// A mesh is measured by its bounds and anything else by its origin, given a
/// half-metre of room so a lone light is not framed from a hair's breadth.
fn framed(world: &World, selection: &[Entity]) -> Option<scene::Camera> {
    let camera = *world.get_resource::<scene::Camera>()?;
    let (centre, radius) = selection_sphere(world, selection)?;
    let heading = (camera.target - camera.position).normalize();
    // The sphere's tangent at the edge of the vertical field of view, and a
    // little more, so the selection is not drawn touching the frame.
    let distance = radius / (camera.fov_y * 0.5).sin() * 1.15;
    Some(scene::Camera {
        position: centre - heading * distance,
        target: centre,
        ..camera
    })
}

/// The centre of `selection` and the radius round it that [`framed`] fits
/// the view to; what the editor camera orbits.
pub(super) fn selection_sphere(world: &World, selection: &[Entity]) -> Option<(Vec3, f32)> {
    let meshes = world.get_resource::<scene::MeshBounds>();
    let mut bounds = crate::geom::Aabb::EMPTY;
    for &entity in selection {
        let Some(model) = world.get::<scene::WorldTransform>(entity).map(|w| w.0) else {
            continue;
        };
        let measured = meshes
            .as_ref()
            .zip(world.get::<scene::MeshHandle>(entity))
            .and_then(|(meshes, mesh)| meshes.get(*mesh))
            .filter(|bounds| bounds.is_valid());
        let piece = measured.map_or_else(
            || {
                let at = glam::Vec3A::from(model.w_axis.truncate());
                crate::geom::Aabb { min: at, max: at }
            },
            |bounds| bounds.transformed(&model),
        );
        bounds = bounds.union(&piece);
    }
    if !bounds.is_valid() {
        return None;
    }
    let centre = Vec3::from(bounds.center());
    Some((centre, bounds.half_extents().length().max(0.5)))
}

/// Spawn an instance of prefab `asset`, or an entity drawing it when it is a
/// mesh, under `parent` when there is one and standing at `at` when that is
/// given.
///
/// The mesh case lives here rather than in `scene::prefab`, because a script's
/// `Prefab.Instantiate` reaches that too and places only prefabs.
pub(super) fn place(
    world: &mut World,
    registry: &Registry,
    asset: AssetId,
    parent: Option<Entity>,
    at: Option<Vec3>,
    id: Option<EntityId>,
) -> Result<Entity, String> {
    let root = match mesh_name(world, asset) {
        Some(name) => {
            let root = spawn_mesh_asset(world, asset, name)?;
            if let Some(id) = id {
                world.insert(root, id);
            }
            root
        }
        None => {
            // Not `unwrap_or_default`: a default `EntityId` is the nil one,
            // and every instance would share it.
            let id = match id {
                Some(id) => id,
                None => EntityId::new(),
            };
            let (root, issues) = scene::prefab::instantiate_as(world, registry, asset, id)?;
            for issue in issues {
                log(world, LogLevel::Warning, issue.to_string());
            }
            root
        }
    };
    // Not `keep_world`: a prefab sits where it was authored to, relative to
    // whatever it was dropped on.
    if let Some(parent) = parent
        && let Err(error) = scene::reparent(world, root, Some(parent), false)
    {
        log(world, LogLevel::Warning, error.to_string());
    }
    if let Some(at) = at {
        let mut local = world
            .get::<scene::LocalTransform>(root)
            .map(|local| *local)
            .unwrap_or_default();
        local.translation = at;
        world.insert(root, local);
    }
    Ok(root)
}

/// The file stem of `asset` when the project imports it as a mesh.
fn mesh_name(world: &World, asset: AssetId) -> Option<String> {
    let db = world.get_resource::<AssetDatabase>()?;
    let entry = db
        .get(asset)
        .filter(|entry| entry.kind == AssetKind::Mesh)?;
    Some(entry.name().to_owned())
}

/// An entity called `name` drawing mesh `asset` with a spawned cube's
/// material. The handle comes from the Mesh slot's own resolution, so a mesh
/// still importing, or one that failed, draws here as it would there.
fn spawn_mesh_asset(world: &mut World, asset: AssetId, name: String) -> Result<Entity, String> {
    let material =
        default_material(world).ok_or_else(|| format!("no material to draw `{name}` with"))?;
    let mesh = MeshHandle::from_value(world, &orrin_registry::Value::Asset(asset))
        .map_err(|error| format!("placing `{name}`: {error}"))?;
    Ok(entities::spawn_mesh(
        world,
        name,
        Transform::default(),
        mesh,
        material,
    ))
}

impl EditorState {
    /// Revert and unpack are edits to this scene and can be undone. Apply is
    /// not: it writes the prefab's file, and every other instance follows.
    fn prefab_action(
        &mut self,
        world: &mut World,
        registry: &Registry,
        action: PrefabAction,
        entity: Entity,
    ) {
        let Some((root, prefab)) = scene::prefab::instance_of(world, entity) else {
            log(
                world,
                LogLevel::Warning,
                "that entity is not part of a prefab instance".to_owned(),
            );
            return;
        };
        let path = world
            .get_resource::<Prefabs>()
            .and_then(|prefabs| prefabs.get(prefab).map(|p| p.path.clone()))
            .unwrap_or_else(|| prefab.to_string());
        let outcome = match action {
            PrefabAction::Apply => {
                scene::prefab::apply(world, registry, entity).map(|issues| (issues, "applied to"))
            }
            PrefabAction::Revert => SceneEditor::new(world, registry, &mut self.history)
                .replace("Revert to prefab", &[root], |world, registry| {
                    let reverted = scene::prefab::revert_all(world, registry, entity);
                    (reverted, vec![root])
                })
                .map(|issues| (issues, "reverted to")),
            PrefabAction::Unpack => {
                SceneEditor::new(world, registry, &mut self.history).replace(
                    "Unpack prefab",
                    &[root],
                    |world, _| (scene::prefab::unpack(world, entity), vec![root]),
                );
                Ok((Vec::new(), "unpacked from"))
            }
            PrefabAction::Reveal => {
                self.revealed_asset = Some(prefab);
                self.reveal_request = true;
                return;
            }
        };
        match outcome {
            Ok((issues, done)) => {
                for issue in issues {
                    log(world, LogLevel::Warning, issue);
                }
                log(world, LogLevel::Info, format!("{done} {path}"));
            }
            Err(error) => log(world, LogLevel::Error, error),
        }
    }

    fn transport(&mut self, world: &mut World, registry: &Registry, request: Transport) {
        if world.get_resource::<Play>().is_none() {
            world.insert_resource(Play::default());
        }
        match request {
            Transport::PlayStop if self.playing() => self.stop(world, registry),
            Transport::PlayStop => {
                if self.console.clear_on_play
                    && let Some(mut log) = world.get_resource_mut::<LogBuffer>()
                {
                    log.clear();
                }
                // The gesture is the scene's, so it is closed into the scene's
                // history rather than carried into the fork's.
                SceneEditor::new(world, registry, &mut self.history).commit();
                // After the document, which is what gives an entity its id.
                let document = scene::to_document(world, registry);
                let selection = self.selected_ids(world);
                self.fork = Some(Fork {
                    document,
                    camera: *world.resource::<scene::Camera>(),
                    history: std::mem::take(&mut self.history),
                    selection,
                });
                // The scene is the game's while it runs: see `editor::viewport`.
                self.release_scene();
                world.resource_mut::<Play>().set(PlayState::Playing);
                self.load_persistent(world, registry);
            }
            Transport::Pause => {
                let mut play = world.resource_mut::<Play>();
                match play.state() {
                    PlayState::Playing => play.set(PlayState::Paused),
                    PlayState::Paused => play.set(PlayState::Playing),
                    PlayState::Editing => {}
                }
            }
            Transport::Step => world.resource_mut::<Play>().step(),
        }
    }

    fn selected_ids(&self, world: &World) -> Vec<EntityId> {
        self.selection
            .entities()
            .iter()
            .filter_map(|&entity| world.get::<EntityId>(entity).map(|id| *id))
            .collect()
    }

    /// Let go of everything the editor holds in the scene: the selection and
    /// any pointer gesture over it.
    fn release_scene(&mut self) {
        self.selection.clear();
        self.gizmo_drag = None;
        self.gizmo_hot = None;
        self.hovered = None;
        self.marquee = None;
    }

    /// Throw the fork away and put the scene back, with the camera and the
    /// selection Play cleared. The selection is carried by identity, since
    /// every entity comes back in a new slot.
    fn stop(&mut self, world: &mut World, registry: &Registry) {
        let Some(fork) = self.fork.take() else {
            return;
        };
        let selected = fork.selection;
        self.release_scene();

        for issue in replace_scene(world, registry, &fork.document) {
            log(world, LogLevel::Warning, issue.to_string());
        }
        *world.resource_mut::<scene::Camera>() = fork.camera;
        self.camera_moved = true;
        self.history = fork.history;
        self.opened(world);
        // Contacts between entities that no longer exist would arrive as exits
        // on the first frame of the next play.
        if world
            .get_resource::<crate::physics::CollisionState>()
            .is_some()
        {
            world.insert_resource(crate::physics::CollisionState::default());
        }
        // And bodies whose velocities belong to the session that just ended.
        if world
            .get_resource::<crate::physics::PhysicsState>()
            .is_some()
        {
            crate::physics::reset(world);
        }
        world.resource_mut::<Play>().set(PlayState::Editing);

        let by_id: std::collections::HashMap<EntityId, Entity> = world
            .entities()
            .filter_map(|entity| world.get::<EntityId>(entity).map(|id| (*id, entity)))
            .collect();
        for id in selected {
            if let Some(&entity) = by_id.get(&id) {
                self.selection.toggle(entity);
            }
        }
    }

    /// Write a scene called `name` under the assets directory's `scenes/`,
    /// holding render settings that name a sky and a sun, and open it in place
    /// of this one.
    ///
    /// Written before it is opened, so the file exists from the moment it is
    /// listed and a crash before the first save loses nothing but the name.
    fn new_scene(
        &mut self,
        world: &mut World,
        registry: &Registry,
        name: &str,
    ) -> (LogLevel, String) {
        let path = match new_scene_path(world, name) {
            Ok(path) => path,
            Err(problem) => return (LogLevel::Error, format!("new scene: {problem}")),
        };
        let dir = path.parent().unwrap_or(&path).to_owned();

        let mut render = scene::RenderSettings::default();
        render.environment.hdri = entities::BUILT_IN_SKY.to_owned();
        let mut fresh = World::new();
        let settings = fresh.spawn();
        fresh.insert(settings, Name::new("Render Settings"));
        fresh.insert(settings, render);
        entities::spawn_built_in_sun(&mut fresh);
        let text = scene::save(&mut fresh, registry);
        if let Err(error) = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, text))
        {
            return (
                LogLevel::Error,
                format!("new scene: could not write {}: {error}", path.display()),
            );
        }

        self.scene_path = plain(path.to_string_lossy().into_owned());
        self.selection.clear();
        let loaded = load_scene(world, registry, &self.scene_path);
        if loaded.0 != LogLevel::Error {
            self.history.clear();
            self.opened(world);
        }
        loaded
    }

    /// Delete what the user confirmed, unless it is or holds the open scene:
    /// that is what the editor is showing and would save straight back.
    fn delete_asset(&mut self, world: &mut World, rel: &str) {
        let Some(dir) = world
            .get_resource::<crate::asset_db::AssetDatabase>()
            .map(|db| db.dir().to_owned())
        else {
            let message = format!("could not delete {rel}: there is no asset database");
            log(world, LogLevel::Error, message);
            return;
        };
        let target = std::fs::canonicalize(dir.join(rel)).ok();
        let open = std::fs::canonicalize(&self.scene_path).ok();
        if let (Some(target), Some(open)) = (target, open)
            && open.starts_with(&target)
        {
            let message =
                format!("could not delete {rel}: it holds the open scene; open another first");
            log(world, LogLevel::Error, message);
            return;
        }
        let deleted = world
            .resource_mut::<crate::asset_db::AssetDatabase>()
            .delete(rel);
        match deleted {
            Ok(count) => {
                // A folder may hold prefabs, and the prefab index is by path.
                let kind = crate::asset_db::AssetKind::of_path(rel);
                if kind.is_none_or(|kind| kind == crate::asset_db::AssetKind::Prefab) {
                    self.rescan_request = true;
                }
                let gone = self.revealed_asset.is_some_and(|id| {
                    world
                        .resource::<crate::asset_db::AssetDatabase>()
                        .iter()
                        .all(|entry| entry.id != id)
                });
                if gone {
                    self.revealed_asset = None;
                }
                let what = match count {
                    1 => String::new(),
                    n => format!(" and the {n} assets in it"),
                };
                log(world, LogLevel::Info, format!("deleted {rel}{what}"));
            }
            Err(error) => log(world, LogLevel::Error, error),
        }
    }

    /// The scene file is what is loaded now, and it alone.
    fn opened(&self, world: &mut World) {
        let path = std::path::Path::new(&self.scene_path);
        let asset = scene::loaded::asset_at(world, path);
        let name = scene::loaded::name_of(&self.scene_path);
        if world.get_resource::<LoadedScenes>().is_none() {
            world.insert_resource(LoadedScenes::default());
        }
        world.resource_mut::<LoadedScenes>().reset(name, asset);
    }

    /// Load the project's persistent scene beside the one just forked, as a
    /// game's start would — unless that is the scene being played.
    fn load_persistent(&self, world: &mut World, registry: &Registry) {
        let Some(path) = &self.persistent_scene else {
            return;
        };
        if same_file(path, std::path::Path::new(&self.scene_path)) {
            return;
        }
        let shown = path.display();
        let document = match std::fs::read_to_string(path) {
            Ok(text) => match orrin_registry::parse(&text) {
                Ok(document) => document,
                Err(error) => {
                    log(
                        world,
                        LogLevel::Error,
                        format!("persistent scene {shown}: {error}"),
                    );
                    return;
                }
            },
            Err(error) => {
                log(
                    world,
                    LogLevel::Error,
                    format!(
                        "persistent scene {shown}: could not read it: {error}; check \
                         `[scenes] persistent` in orrin.toml"
                    ),
                );
                return;
            }
        };
        if world.get_resource::<LoadedScenes>().is_none() {
            world.insert_resource(LoadedScenes::default());
        }
        let asset = scene::loaded::asset_at(world, path);
        let name = scene::loaded::name_of(&path.to_string_lossy());
        let handle = world.resource_mut::<LoadedScenes>().reserve();
        let issues =
            scene::loaded::load_additive(world, registry, handle, &document, name, asset, true);
        for issue in issues {
            log(world, LogLevel::Warning, issue.to_string());
        }
    }

    /// Save the selection as a prefab in the assets directory, named after the
    /// entity when there is one and `Group` when there are several, and select
    /// the instance it became.
    ///
    /// Undoing it gives the selection back as it was; the file stays written.
    fn save_prefab(&mut self, world: &mut World, registry: &Registry) {
        self.selection.retain_alive(world);
        let selection = self.selection.entities().to_vec();
        let name = match selection[..] {
            [] => return,
            [one] => world
                .get::<Name>(one)
                .map_or_else(|| "Prefab".to_owned(), |name| name.0.clone()),
            _ => "Group".to_owned(),
        };
        let Some(dir) = world
            .get_resource::<Prefabs>()
            .and_then(|prefabs| prefabs.dir().map(std::path::Path::to_owned))
        else {
            log(
                world,
                LogLevel::Error,
                "there is no assets directory to save a prefab into".to_owned(),
            );
            return;
        };
        let rel = scene::prefab::unused_path(&dir, &name);
        let label = format!("Save {name} as prefab");
        let created = SceneEditor::new(world, registry, &mut self.history).replace(
            label,
            &selection,
            |world, registry| match scene::prefab::create(world, registry, &selection, &rel) {
                Ok((root, _)) => (Ok(root), vec![root]),
                Err(error) => (Err(error), selection.clone()),
            },
        );
        match created {
            Ok(root) => {
                self.selection.set(root);
                log(world, LogLevel::Info, format!("saved {rel}"));
            }
            Err(error) => log(world, LogLevel::Error, error),
        }
    }
}

/// Where a new scene called `name` would be written, or why it cannot be.
///
/// One rule for the Scene Manager's field, which shows the problem as the name
/// is typed, and for the request, which checks again in case the disk changed
/// in between.
pub fn new_scene_path(world: &World, name: &str) -> Result<PathBuf, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("give it a name".to_owned());
    }
    if name.starts_with('.')
        || name
            .chars()
            .any(|c| matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return Err(format!(
            "`{name}` is not a file name; leave out slashes and punctuation"
        ));
    }
    let path = assets_dir(world)
        .join("scenes")
        .join(format!("{name}.{}", scene::loaded::EXTENSION));
    if path.exists() {
        return Err(format!(
            "`{name}` already exists; open it from the list instead"
        ));
    }
    Ok(path)
}

/// Where the project's assets are: the database's directory, or `assets/`
/// beside the working directory without one, as prefabs resolve.
pub(super) fn assets_dir(world: &World) -> PathBuf {
    if let Some(db) = world.get_resource::<crate::asset_db::AssetDatabase>() {
        return db.dir().to_owned();
    }
    world
        .get_resource::<Prefabs>()
        .and_then(|prefabs| prefabs.dir().map(std::path::Path::to_owned))
        .unwrap_or_else(|| PathBuf::from("assets"))
}

/// `path` without the extended-length prefix Windows puts on a canonicalised
/// path. It is still the same file, but `\\?\` is noise anywhere a person
/// reads it, and the scene path is shown in the File menu and the Scene
/// Manager.
pub fn plain(path: String) -> String {
    match path.strip_prefix(r"\\?\") {
        Some(rest) if rest.starts_with("UNC\\") => format!(r"\\{}", &rest[4..]),
        Some(rest) => rest.to_owned(),
        None => path,
    }
}

/// Whether two paths name one file, however each is spelled.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// What a component is called in a step's label.
fn component_name(registry: &Registry, id: &orrin_registry::ComponentId) -> String {
    registry
        .get(id)
        .map_or_else(|| id.to_string(), |vtable| vtable.name.to_string())
}

/// Whether `ancestor` is above `entity` in the tree.
fn is_under(world: &World, entity: Entity, ancestor: Entity) -> bool {
    let mut cursor = entity;
    // Bounded: a cycle the hierarchy has not broken yet would otherwise spin.
    for _ in 0..4096 {
        match world
            .get::<scene::Parent>(cursor)
            .map(|parent| parent.get())
        {
            Some(parent) if parent == ancestor => return true,
            Some(parent) => cursor = parent,
            None => return false,
        }
    }
    false
}

fn save_scene(world: &mut World, registry: &Registry, path: &str) -> (LogLevel, String) {
    let text = scene::save(world, registry);
    let entities = world.entities().count();
    match std::fs::write(path, &text) {
        Ok(()) => (
            LogLevel::Info,
            format!("saved {entities} entities to {path}"),
        ),
        Err(e) => (LogLevel::Error, format!("could not write {path}: {e}")),
    }
}

fn load_scene(world: &mut World, registry: &Registry, path: &str) -> (LogLevel, String) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => return (LogLevel::Error, format!("could not read {path}: {e}")),
    };

    // Parsed before anything is despawned, so a malformed file costs nothing.
    let document = match orrin_registry::parse(&text) {
        Ok(document) => document,
        Err(e) => return (LogLevel::Error, format!("{path}: {e}")),
    };

    let issues = replace_scene(world, registry, &document);
    let count = document.entities.len();
    for issue in &issues {
        log(world, LogLevel::Warning, issue.to_string());
    }
    match issues.len() {
        0 => (
            LogLevel::Info,
            format!("loaded {count} entities from {path}"),
        ),
        n => (
            LogLevel::Warning,
            format!("loaded {count} entities from {path}; {n} component(s) kept but not applied"),
        ),
    }
}

/// Every live entity despawned, and `document`'s spawned in their place.
fn replace_scene(
    world: &mut World,
    registry: &Registry,
    document: &orrin_registry::SceneDocument,
) -> Vec<scene::LoadIssue> {
    let existing: Vec<Entity> = world.entities().collect();
    for entity in existing {
        world.despawn(entity);
    }
    scene::instantiate(document, world, registry)
}

fn log(world: &World, level: LogLevel, message: String) {
    let frame = world
        .get_resource::<Time>()
        .map_or(0, |time| time.frame_count());
    if let Some(mut buffer) = world.get_resource_mut::<LogBuffer>() {
        buffer.push(level, message, frame);
    }
}

/// Spawn `kind`, returning what to select and the root of what was spawned —
/// which for UI can be a canvas made to hold it.
fn spawn(world: &mut World, kind: SpawnKind, selected: Option<Entity>) -> Option<(Entity, Entity)> {
    if let SpawnKind::Ui(kind) = kind {
        let created = crate::ui::create::create(world, kind, selected);
        return Some((created.element, created.root));
    }
    spawn_object(world, kind).map(|entity| (entity, entity))
}

fn spawn_object(world: &mut World, kind: SpawnKind) -> Option<Entity> {
    match kind {
        SpawnKind::Ui(_) => None,
        // No transform, which is what makes it a folder: see `Folder`.
        SpawnKind::Folder => {
            let folder = world.spawn();
            world.insert(folder, Name::new(kind.name()));
            world.insert(folder, scene::Folder::default());
            Some(folder)
        }
        SpawnKind::Cube | SpawnKind::Sphere | SpawnKind::Plane => {
            let mesh_name = match kind {
                SpawnKind::Cube => "cube",
                SpawnKind::Sphere => "sphere",
                _ => "plane",
            };
            // Copy the handles out before mutating the world (drops the borrows).
            let mesh = world.resource::<Assets>().mesh(mesh_name)?;
            let material = default_material(world)?;
            Some(entities::spawn_mesh(
                world,
                kind.name(),
                Transform::default(),
                mesh,
                material,
            ))
        }
        // Physical fixtures, matching `Light::default`: a bright shop light and an
        // overcast sun. Both are large numbers and neither is arbitrary — a light
        // spawned at the old unitless 8.0 would now be an 8 lumen indicator lamp,
        // which is a feature that looks broken rather than a light that looks dim.
        SpawnKind::PointLight | SpawnKind::SpotLight => {
            let (fixture, rotation) = match kind {
                // Pointing down, so a new spot lights the floor under it.
                SpawnKind::SpotLight => (
                    scene::Light::default_spot(),
                    glam::Quat::from_rotation_arc(Vec3::NEG_Z, Vec3::NEG_Y),
                ),
                _ => (scene::Light::default_point(), glam::Quat::IDENTITY),
            };
            let light = world.spawn();
            world.insert(light, Name::new(kind.name()));
            world.insert(
                light,
                scene::LocalTransform::from(Transform {
                    translation: Vec3::new(0.0, 3.0, 0.0),
                    rotation,
                    ..Default::default()
                }),
            );
            world.insert(light, fixture);
            Some(light)
        }
        SpawnKind::DirectionalLight => Some(entities::spawn_directional_light(
            world,
            kind.name(),
            Vec3::new(-0.4, -1.0, -0.6),
            Vec3::ONE,
            20_000.0,
        )),
        // Where the editor is looking, so it opens on what the author framed.
        SpawnKind::Camera => {
            let view = *world.get_resource::<scene::Camera>()?;
            Some(entities::spawn_camera(
                world,
                kind.name(),
                view.position,
                view.rotation(),
            ))
        }
    }
}

/// "clay" if present, else whatever the registry has first.
fn default_material(world: &World) -> Option<MaterialHandle> {
    let assets = world.resource::<Assets>();
    assets
        .material("clay")
        .or_else(|| assets.materials().next().map(|(_, h)| h))
}

/// What the editor does to the scene, driven through the requests a view
/// raises and the `apply` it runs after its UI pass, with no view at all.
#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    use orrin_ecs::{Entity, World};
    use orrin_registry::Registry;

    use super::{EditorState, OpenChoice, SceneRequest};
    use crate::editor::autosave::{Autosave, INTERVAL};
    use crate::scene::{LocalTransform, LogBuffer, LogLevel, Name, Play, PlayState};

    struct Editor {
        world: World,
        registry: Registry,
        state: EditorState,
    }

    impl Editor {
        fn new() -> Self {
            let mut world = World::default();
            crate::runtime::Runtime::install_default_resources(&mut world);
            let mut registry = Registry::new();
            crate::scene::register_components(&mut registry);
            Self {
                world,
                registry,
                state: EditorState::default(),
            }
        }

        /// A scene entity as the editor expects one: named, with a transform.
        fn spawn(&mut self, name: &str) -> Entity {
            let entity = self.world.spawn();
            self.world.insert(entity, Name(name.to_owned()));
            self.world.insert(entity, LocalTransform::default());
            entity
        }

        fn apply(&mut self) {
            self.state.apply(&mut self.world, &self.registry);
        }

        fn named(&self, name: &str) -> Option<Entity> {
            self.world
                .entities()
                .find(|&entity| self.world.get::<Name>(entity).is_some_and(|n| n.0 == name))
        }

        /// Spawn `name`, then delete it as the Delete key does: one undo step.
        fn delete(&mut self, name: &str) {
            let entity = self.spawn(name);
            self.state.selection.set(entity);
            self.state.request_despawn_selection();
            self.apply();
            assert!(self.named(name).is_none());
        }

        fn play_state(&self) -> PlayState {
            self.world.resource::<Play>().state()
        }

        fn toggle_play(&mut self) {
            self.state.request_play();
            self.apply();
        }

        fn save(&mut self) -> String {
            crate::scene::save(&mut self.world, &self.registry)
        }

        fn logged(&self) -> Vec<String> {
            self.world
                .resource::<LogBuffer>()
                .iter()
                .map(|entry| entry.message.clone())
                .collect()
        }

        fn with_database(&mut self, dir: &crate::asset_db::tests::Dir) {
            let (db, _) =
                crate::asset_db::AssetDatabase::open(dir.path(), dir.path().join(".cache"));
            self.world.insert_resource(db);
        }

        fn autosave_at(&mut self, at: Instant) {
            self.state.autosave(&mut self.world, &self.registry, at);
            self.state.autosave.wait();
        }
    }

    /// A scene file under `dir` holding one entity called `entity`.
    fn scene_file(dir: &crate::asset_db::tests::Dir, rel: &str, entity: &str) -> PathBuf {
        let mut source = World::new();
        let one = source.spawn();
        source.insert(one, Name::new(entity));
        let text = crate::scene::save(&mut source, &Editor::new().registry);
        dir.write(rel, text.as_bytes())
    }

    #[test]
    fn undo_and_redo_step_through_a_delete() {
        let mut editor = Editor::new();
        editor.delete("Ground plane");
        let mut step = |undo: bool| {
            if undo {
                editor.state.request_undo();
            } else {
                editor.state.request_redo();
            }
            editor.apply();
            editor.named("Ground plane").is_some()
        };
        assert!(step(true), "undone");
        assert!(!step(false), "redone");
        assert!(step(true), "undone again");
    }

    #[test]
    fn adding_and_removing_a_component_can_be_undone() {
        let mut editor = Editor::new();
        let entity = editor.spawn("Cube");
        editor
            .state
            .request_add_component(entity, crate::scene::registry::TAG);
        editor.apply();
        editor
            .state
            .request_remove_component(entity, crate::scene::registry::TRANSFORM);
        editor.apply();
        assert!(editor.world.has::<crate::scene::Tag>(entity));
        assert!(!editor.world.has::<LocalTransform>(entity));

        editor.state.request_undo();
        editor.apply();
        assert!(editor.world.has::<LocalTransform>(entity));
        editor.state.request_undo();
        editor.apply();
        assert!(!editor.world.has::<crate::scene::Tag>(entity));
    }

    fn all_named(world: &World, name: &str) -> Vec<Entity> {
        world
            .entities()
            .filter(|&entity| world.get::<Name>(entity).is_some_and(|n| n.0 == name))
            .collect()
    }

    fn parent_of(world: &World, entity: Entity) -> Option<Entity> {
        world
            .get::<crate::scene::Parent>(entity)
            .map(|parent| parent.get())
    }

    fn children_named(world: &World, parent: Entity, name: &str) -> Vec<Entity> {
        all_named(world, name)
            .into_iter()
            .filter(|&child| parent_of(world, child) == Some(parent))
            .collect()
    }

    fn under(editor: &mut Editor, child: Entity, parent: Entity) {
        crate::scene::reparent(&mut editor.world, child, Some(parent), false).unwrap();
    }

    /// A duplicate is the whole subtree again, beside the original, selected,
    /// and all of it one step to undo.
    #[test]
    fn a_duplicate_is_the_subtree_beside_the_original_in_one_step() {
        let mut editor = Editor::new();
        let room = editor.spawn("Room");
        let lamp = editor.spawn("Lamp");
        let bulb = editor.spawn("Bulb");
        under(&mut editor, lamp, room);
        under(&mut editor, bulb, lamp);
        // A copy names the parent it goes beside by id, as every entity a
        // scene file loaded has one.
        crate::scene::edit::ensure_id(&mut editor.world, room);
        editor.state.selection.set(lamp);

        editor.state.request_duplicate();
        editor.apply();

        let lamps = children_named(&editor.world, room, "Lamp");
        assert_eq!(lamps.len(), 2, "a second lamp under the room");
        let copy = *lamps.iter().find(|&&l| l != lamp).unwrap();
        assert_eq!(children_named(&editor.world, copy, "Bulb").len(), 1);
        assert_eq!(editor.state.selection.entities(), [copy]);

        editor.state.request_undo();
        editor.apply();
        assert_eq!(all_named(&editor.world, "Lamp"), [lamp]);
        assert_eq!(all_named(&editor.world, "Bulb"), [bulb]);
        assert_eq!(editor.state.history.undo_label(), None, "one step");
    }

    /// Paste goes beside the primary selection, under its parent, and at the
    /// top level when nothing is selected; each paste is one step.
    #[test]
    fn paste_lands_under_the_primary_selections_parent() {
        let mut editor = Editor::new();
        let room = editor.spawn("Room");
        let chair = editor.spawn("Chair");
        under(&mut editor, chair, room);
        let porch = editor.spawn("Porch");
        editor.state.selection.set(chair);
        editor.state.request_copy();
        editor.apply();
        assert_eq!(
            all_named(&editor.world, "Chair").len(),
            1,
            "a copy is no edit"
        );

        let paste = |editor: &mut Editor| {
            editor.state.request_paste();
            editor.apply();
        };
        editor.state.selection.set(porch);
        paste(&mut editor);
        let top: Vec<_> = all_named(&editor.world, "Chair")
            .into_iter()
            .filter(|&c| parent_of(&editor.world, c).is_none())
            .collect();
        assert_eq!(top.len(), 1, "beside the porch, at the top level");
        assert_eq!(editor.state.selection.entities(), top.as_slice());

        editor.state.selection.set(chair);
        paste(&mut editor);
        assert_eq!(children_named(&editor.world, room, "Chair").len(), 2);

        editor.state.selection.clear();
        paste(&mut editor);
        assert_eq!(all_named(&editor.world, "Chair").len(), 4);

        for _ in 0..3 {
            editor.state.request_undo();
            editor.apply();
        }
        assert_eq!(all_named(&editor.world, "Chair"), [chair]);
        assert_eq!(editor.state.history.undo_label(), None);
    }

    /// The clipboard is the session's, not the scene's.
    #[test]
    fn the_clipboard_outlives_opening_another_scene() {
        let dir = crate::asset_db::tests::Dir::new("state-clipboard");
        let other = scene_file(&dir, "other.orrin", "Gate");
        let mut editor = Editor::new();
        let chair = editor.spawn("Chair");
        editor.state.selection.set(chair);
        editor.state.request_copy();
        editor.apply();

        editor.state.request_open_scene(other.to_string_lossy());
        editor.apply();
        assert!(editor.named("Gate").is_some());
        assert!(editor.named("Chair").is_none());

        editor.state.request_paste();
        editor.apply();
        assert_eq!(all_named(&editor.world, "Chair").len(), 1);
    }

    /// Play forks the scene and Stop throws the fork away: whatever the game
    /// did to the world — moved, despawned, spawned — the scene after Stop is
    /// the one a save before Play would have written.
    #[test]
    fn stop_puts_the_scene_back_as_it_was_before_play() {
        let mut editor = Editor::new();
        let crate_ = editor.spawn("Crate");
        let lamp = editor.spawn("Lamp");
        let before = editor.save();

        editor.toggle_play();
        assert_eq!(editor.play_state(), PlayState::Playing);
        // What a script does: straight at the world, around the pipeline.
        editor
            .world
            .get_mut::<LocalTransform>(crate_)
            .unwrap()
            .0
            .translation
            .x = 9.0;
        editor.world.despawn(lamp);
        editor.spawn("Bullet");

        editor.toggle_play();
        assert_eq!(editor.play_state(), PlayState::Editing);
        assert_eq!(editor.save(), before);
        assert!(editor.named("Bullet").is_none());
    }

    /// The history is the scene's, and the fork is not the scene: an edit made
    /// while playing is gone with the fork, and undo after Stop undoes what it
    /// undid before Play.
    #[test]
    fn edits_while_playing_leave_the_history_alone() {
        let mut editor = Editor::new();
        editor.spawn("Keep");
        editor.delete("Old crate");
        let label = editor.state.history.undo_label().map(str::to_owned);
        assert!(label.is_some());

        editor.toggle_play();
        let keep = editor.named("Keep").unwrap();
        editor.state.selection.set(keep);
        editor.state.request_despawn_selection();
        editor.apply();
        assert!(editor.named("Keep").is_none());
        editor.toggle_play();

        assert!(editor.named("Keep").is_some());
        assert_eq!(editor.state.history.undo_label().map(str::to_owned), label);
        assert!(
            editor.state.history.is_dirty(),
            "the delete is still unsaved"
        );
    }

    /// Play is the game starting, so the project's persistent scene loads
    /// beside the scene being played, and goes with the fork on Stop.
    #[test]
    fn play_loads_the_persistent_scene_beside_the_scene() {
        use crate::scene::{InScene, LoadedScenes};

        let dir = crate::asset_db::tests::Dir::new("state-play-persistent");
        let mut editor = Editor::new();
        editor.spawn("Hub");
        editor.state.persistent_scene = Some(scene_file(&dir, "persistent.orrin", "Music"));

        editor.toggle_play();
        let music = editor.named("Music").expect("the persistent scene loaded");
        assert!(editor.world.get::<InScene>(music).is_some());
        assert!(editor.named("Hub").is_some());
        let persistent: Vec<String> = editor
            .world
            .resource::<LoadedScenes>()
            .iter()
            .filter(|scene| scene.persistent)
            .map(|scene| scene.name.clone())
            .collect();
        assert_eq!(persistent, ["persistent"]);

        editor.toggle_play();
        assert!(editor.named("Music").is_none());
        assert_eq!(editor.world.resource::<LoadedScenes>().iter().count(), 1);
    }

    /// Playing the persistent scene itself must not load a second copy of it
    /// beside the first.
    #[test]
    fn playing_the_persistent_scene_loads_it_once() {
        let dir = crate::asset_db::tests::Dir::new("state-play-persistent-itself");
        let mut editor = Editor::new();
        let path = scene_file(&dir, "persistent.orrin", "Music");
        editor.state.request_open_scene(path.to_string_lossy());
        editor.apply();
        editor.state.persistent_scene = Some(path);

        editor.toggle_play();
        let copies = editor
            .world
            .entities()
            .filter(|&e| editor.world.get::<Name>(e).is_some_and(|n| n.0 == "Music"))
            .count();
        assert_eq!(copies, 1);
    }

    /// Saving the fork would write the game's state over the scene. A save
    /// while playing says why it did nothing instead.
    #[test]
    fn saving_while_playing_writes_nothing_and_says_so() {
        let dir = crate::asset_db::tests::Dir::new("state-play-save");
        let path = dir.path().join("level.orrin");
        let mut editor = Editor::new();
        editor.spawn("Crate");
        editor.state.scene_path = path.to_string_lossy().into_owned();

        editor.toggle_play();
        editor.state.request_scene(SceneRequest::Save);
        editor.apply();

        assert!(!path.exists());
        let warned = editor
            .world
            .resource::<LogBuffer>()
            .iter()
            .any(|entry| entry.level == LogLevel::Warning && entry.message.contains("Stop"));
        assert!(warned, "{:?}", editor.logged());
    }

    /// Pause holds the fork where it is; Step lets one frame through and stays
    /// paused.
    #[test]
    fn pause_and_step_hold_the_game() {
        let mut editor = Editor::new();
        editor.toggle_play();
        editor.state.request_pause();
        editor.apply();
        assert_eq!(editor.play_state(), PlayState::Paused);

        editor.state.request_step();
        editor.apply();
        let mut play = editor.world.resource_mut::<Play>();
        assert!(play.advance());
        assert!(!play.advance());
        assert_eq!(play.state(), PlayState::Paused);
    }

    #[test]
    fn clear_on_play_empties_the_log_before_the_game_starts() {
        let had = |editor: &Editor| editor.logged().iter().any(|m| m == "from edit mode");
        for clear in [false, true] {
            let mut editor = Editor::new();
            editor.state.console.clear_on_play = clear;
            editor.world.resource_mut::<LogBuffer>().push(
                LogLevel::Info,
                "from edit mode".to_owned(),
                0,
            );
            editor.toggle_play();
            assert!(editor.state.playing());
            assert_eq!(had(&editor), !clear, "clear on play {clear}");
        }
    }

    /// Opening another scene over unsaved work waits for an answer, and the
    /// save-first one saves the work before the switch.
    #[test]
    fn opening_a_scene_over_unsaved_changes_asks_first() {
        let dir = crate::asset_db::tests::Dir::new("state-open-guard");
        let castle = scene_file(&dir, "levels/castle.orrin", "Gate");
        let mut editor = Editor::new();
        editor.with_database(&dir);
        editor.state.scene_path = dir.path().join("hub.orrin").to_string_lossy().into_owned();
        editor.delete("Old crate");
        editor.spawn("Keep");
        assert!(editor.state.scene_dirty());

        editor
            .state
            .request_open_scene_checked(castle.to_string_lossy());
        editor.apply();
        assert!(editor.named("Keep").is_some(), "nothing was opened yet");
        assert!(editor.state.pending_open().is_some());

        editor.state.resolve_open(OpenChoice::SaveFirst);
        editor.apply();
        assert!(editor.named("Gate").is_some(), "{:?}", editor.logged());
        let saved = std::fs::read_to_string(dir.path().join("hub.orrin")).unwrap();
        assert!(
            saved.contains("Keep"),
            "the work was saved before the switch"
        );
        assert!(!editor.state.scene_dirty());
    }

    /// Closing asks only over unsaved work, a second close is not an answer,
    /// and saving first is what lets the session end.
    #[test]
    fn closing_over_unsaved_work_asks_and_a_second_close_does_not_answer() {
        let dir = crate::asset_db::tests::Dir::new("state-close");
        let hub = scene_file(&dir, "hub.orrin", "Gate");
        let mut editor = Editor::new();
        editor.state.request_open_scene(hub.to_string_lossy());
        editor.apply();
        assert!(editor.state.request_close(), "a saved scene closes at once");

        editor.delete("Old crate");
        editor.spawn("Keep");
        assert!(!editor.state.request_close(), "unsaved work is asked about");
        assert!(
            !editor.state.request_close(),
            "a second close is not an answer"
        );
        editor.apply();
        assert!(!editor.state.take_quit_request());

        editor.state.resolve_close(OpenChoice::SaveFirst);
        editor.apply();
        assert!(editor.state.take_quit_request(), "{:?}", editor.logged());
        let saved = std::fs::read_to_string(&hub).unwrap();
        assert!(saved.contains("Keep"), "the work was saved before quitting");
    }

    /// A new scene is a file at once, holding the settings a scene needs to
    /// be drawn and a sun to see it by, and it is what the editor has open.
    #[test]
    fn a_new_scene_is_written_with_render_settings_and_opened() {
        let dir = crate::asset_db::tests::Dir::new("state-new-scene");
        let mut editor = Editor::new();
        editor.with_database(&dir);
        editor.spawn("Old crate");

        editor.state.request_new_scene("Level 2");
        editor.apply();

        let file = dir.path().join("scenes").join("Level 2.orrin");
        assert!(file.is_file(), "{:?}", editor.logged());
        assert!(editor.named("Old crate").is_none());
        let settings = editor.named("Render Settings").expect("settings entity");
        assert!(
            editor
                .world
                .get::<crate::scene::RenderSettings>(settings)
                .is_some()
        );
        assert!(editor.named("Sun").is_some());
        assert!(std::path::Path::new(&editor.state.scene_path).ends_with("scenes/Level 2.orrin"));
        assert!(!editor.state.scene_dirty());
    }

    /// The copy is the scene file a save would have written, byte for byte, so
    /// recovering it loses nothing a save would have kept.
    #[test]
    fn an_autosave_is_what_a_save_would_write() {
        let dir = crate::asset_db::tests::Dir::new("state-autosave");
        let start = Instant::now();
        let mut editor = Editor::new();
        editor.state.autosave = Autosave::new(dir.path().to_owned(), start);
        editor.spawn("Keep");
        editor.delete("Crate");

        editor.autosave_at(start + INTERVAL);

        let path = editor.state.autosave.path(&editor.state.scene_path);
        let copy = std::fs::read_to_string(&path).expect("an autosave");
        assert_eq!(copy, editor.save());
    }

    /// The fork is not the scene, and nothing in edit mode changes while it
    /// runs, so play mode is never copied.
    #[test]
    fn nothing_is_autosaved_while_playing() {
        let dir = crate::asset_db::tests::Dir::new("state-autosave-playing");
        let start = Instant::now();
        let mut editor = Editor::new();
        editor.state.autosave = Autosave::new(dir.path().to_owned(), start);
        editor.delete("Crate");
        editor.toggle_play();

        editor.autosave_at(start + INTERVAL);

        assert!(
            !editor
                .state
                .autosave
                .path(&editor.state.scene_path)
                .exists()
        );
    }

    /// A recovered copy is unsaved work, not the scene file: it opens dirty,
    /// for Save to put back where it belongs.
    #[test]
    fn recovering_an_autosave_opens_it_unsaved() {
        let dir = crate::asset_db::tests::Dir::new("state-autosave-recover");
        let start = Instant::now();
        let mut editor = Editor::new();
        editor.state.autosave = Autosave::new(dir.path().to_owned(), start);
        editor.spawn("Keep");
        editor.delete("Crate");
        editor.autosave_at(start + INTERVAL);
        editor.spawn("Later");

        editor.state.request_scene(SceneRequest::Recover);
        editor.apply();

        assert!(editor.named("Keep").is_some());
        assert!(editor.named("Later").is_none());
        assert!(editor.state.history.is_dirty());
    }
}
