//! The editor's commands as GPUI actions: their keys, the macOS menu bar, and
//! what each raises.
//!
//! Every command raises the same `EditorState::request_*` the remote raises, so
//! Play still forks the scene and Undo still steps the history whether a key, a
//! menu or an agent asked.
//!
//! Two contexts. `Workspace` is the window, for chords that mean the same
//! wherever the keyboard is: save, undo, play. `Scene` is carried by the
//! viewport and the scene tree alone, for everything that acts on the
//! selection and every bare key — a single letter bound window-wide would be
//! taken from a text field before the field saw it. Q, W, E and R are not
//! bindings at all: they are also the fly camera's while it looks, so the
//! viewport reads them itself and picks a tool only when it is not looking.

use gpui_kit::{App, KeyBinding, Menu, MenuItem, actions};

actions!(
    orrin,
    [
        Quit,
        Save,
        Undo,
        Redo,
        Delete,
        Duplicate,
        Copy,
        Paste,
        Frame,
        SelectAll,
        SelectNone,
        Play,
        Pause,
        Step,
        ReloadScripts,
        Rename,
        OpenScene,
        SaveSceneAs,
        OpenPalette,
        ClosePalette,
        OpenSettings,
        CloseSettings,
        SaveShader,
        ResetLayout,
        ShowScene,
        ShowInspector,
        ShowRender,
        ShowConsole,
        ShowProfiler,
        ShowAssets,
        ShowShader,
        ShowAnimation,
        ShowScenes,
        ShowScripts,
        NewScene,
        ReloadScene,
        RecoverAutosave,
        ImportFiles,
        ExportMac,
        ExportLinux,
        ExportWindows,
        SavePrefab,
        CreateFolder,
        CreateCube,
        CreateSphere,
        CreatePlane,
        CreatePointLight,
        CreateSpotLight,
        CreateDirectionalLight,
        CreateCamera,
        SelectTool,
        MoveTool,
        RotateTool,
        ScaleTool,
    ]
);

/// A shortcut on the platform's command key: Cmd on macOS, Ctrl elsewhere,
/// where Super belongs to the desktop. GPUI's `secondary-` says the same but
/// is resolved only by a keymap parsed for an OS, which `KeyBinding::new` is
/// not.
macro_rules! cmd {
    ($keys:literal) => {
        if cfg!(target_os = "macos") {
            concat!("cmd-", $keys)
        } else {
            concat!("ctrl-", $keys)
        }
    };
}

const CONTEXT: &str = "Workspace";
const SCENE: &str = "Scene";

pub fn install(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new(cmd!("q"), Quit, None),
        KeyBinding::new(cmd!("s"), Save, Some(CONTEXT)),
        KeyBinding::new(cmd!("shift-s"), SaveSceneAs, Some(CONTEXT)),
        KeyBinding::new(cmd!("o"), OpenScene, Some(CONTEXT)),
        KeyBinding::new(cmd!("k"), OpenPalette, Some(CONTEXT)),
        KeyBinding::new("escape", ClosePalette, Some("Palette")),
        KeyBinding::new(cmd!(","), OpenSettings, Some(CONTEXT)),
        KeyBinding::new("escape", CloseSettings, Some("Settings")),
        KeyBinding::new(cmd!("s"), SaveShader, Some("ShaderEditor")),
        KeyBinding::new("ctrl-space", ShowAssets, Some(CONTEXT)),
        KeyBinding::new(cmd!("z"), Undo, Some(CONTEXT)),
        KeyBinding::new(cmd!("shift-z"), Redo, Some(CONTEXT)),
        KeyBinding::new("backspace", Delete, Some(SCENE)),
        KeyBinding::new("delete", Delete, Some(SCENE)),
        KeyBinding::new(cmd!("d"), Duplicate, Some(SCENE)),
        KeyBinding::new(cmd!("c"), Copy, Some(SCENE)),
        KeyBinding::new(cmd!("v"), Paste, Some(SCENE)),
        KeyBinding::new("f", Frame, Some(SCENE)),
        // The number row, as the egui editor bound the tools
        // (`editor::commands`), beside the viewport's own Q W E R.
        KeyBinding::new("1", SelectTool, Some(SCENE)),
        KeyBinding::new("2", MoveTool, Some(SCENE)),
        KeyBinding::new("3", RotateTool, Some(SCENE)),
        KeyBinding::new("4", ScaleTool, Some(SCENE)),
        KeyBinding::new(cmd!("a"), SelectAll, Some(SCENE)),
        KeyBinding::new("escape", SelectNone, Some(SCENE)),
        KeyBinding::new(cmd!("p"), Play, Some(CONTEXT)),
        KeyBinding::new(cmd!("shift-p"), Pause, Some(CONTEXT)),
        KeyBinding::new(cmd!("alt-p"), Step, Some(CONTEXT)),
        KeyBinding::new(cmd!("r"), ReloadScripts, Some(CONTEXT)),
        KeyBinding::new("enter", Rename, Some(SCENE)),
        KeyBinding::new("f2", Rename, Some(SCENE)),
    ]);
    // macOS gives the app a menu of its own name; elsewhere there is none,
    // and what it holds goes where a desktop app keeps it: Settings at the end
    // of Edit, Quit at the end of File.
    let mac = cfg!(target_os = "macos");
    let app = mac.then(|| {
        Menu::new("Orrin").items([
            MenuItem::action("Settings…", OpenSettings),
            MenuItem::separator(),
            MenuItem::action("Quit Orrin", Quit),
        ])
    });
    let quit = (!mac).then(|| [MenuItem::separator(), MenuItem::action("Quit", Quit)]);
    let settings = (!mac).then(|| {
        [
            MenuItem::separator(),
            MenuItem::action("Settings…", OpenSettings),
        ]
    });
    cx.set_menus(
        app.into_iter().chain([
            Menu::new("File").items(
                [
                    MenuItem::action("New scene…", NewScene),
                    MenuItem::action("Open scene…", OpenScene),
                    MenuItem::separator(),
                    MenuItem::action("Save scene", Save),
                    MenuItem::action("Save scene as…", SaveSceneAs),
                    MenuItem::action("Reload scene", ReloadScene),
                    MenuItem::action("Recover autosave", RecoverAutosave),
                    MenuItem::separator(),
                    MenuItem::action("Import files…", ImportFiles),
                    MenuItem::submenu(Menu::new("Export game").items([
                        MenuItem::action("macOS", ExportMac),
                        MenuItem::action("Linux", ExportLinux),
                        MenuItem::action("Windows", ExportWindows),
                    ])),
                ]
                .into_iter()
                .chain(quit.into_iter().flatten()),
            ),
            Menu::new("Edit").items(
                [
                    MenuItem::action("Undo", Undo),
                    MenuItem::action("Redo", Redo),
                    MenuItem::separator(),
                    MenuItem::action("Copy", Copy),
                    MenuItem::action("Paste", Paste),
                    MenuItem::action("Duplicate", Duplicate),
                    MenuItem::action("Rename", Rename),
                    MenuItem::action("Delete", Delete),
                    MenuItem::separator(),
                    MenuItem::action("Select all", SelectAll),
                    MenuItem::action("Select none", SelectNone),
                    MenuItem::separator(),
                    MenuItem::action("Save as prefab", SavePrefab),
                ]
                .into_iter()
                .chain(settings.into_iter().flatten()),
            ),
            // Unity's GameObject menu.
            Menu::new("Entity").items([
                MenuItem::action("Folder", CreateFolder),
                MenuItem::separator(),
                MenuItem::action("Cube", CreateCube),
                MenuItem::action("Sphere", CreateSphere),
                MenuItem::action("Plane", CreatePlane),
                MenuItem::separator(),
                MenuItem::action("Point light", CreatePointLight),
                MenuItem::action("Spot light", CreateSpotLight),
                MenuItem::action("Directional light", CreateDirectionalLight),
                MenuItem::separator(),
                MenuItem::action("Camera", CreateCamera),
            ]),
            Menu::new("Game").items([
                MenuItem::action("Play", Play),
                MenuItem::action("Pause", Pause),
                MenuItem::action("Step", Step),
                MenuItem::separator(),
                MenuItem::action("Reload scripts", ReloadScripts),
            ]),
            Menu::new("View").items([
                MenuItem::action("Command palette", OpenPalette),
                MenuItem::action("Frame selection", Frame),
                MenuItem::separator(),
                MenuItem::action("Scene", ShowScene),
                MenuItem::action("Inspector", ShowInspector),
                MenuItem::action("Render", ShowRender),
                MenuItem::action("Console", ShowConsole),
                MenuItem::action("Profiler", ShowProfiler),
                MenuItem::action("Assets", ShowAssets),
                MenuItem::action("Shader", ShowShader),
                MenuItem::action("Animation", ShowAnimation),
                MenuItem::action("Scenes", ShowScenes),
                MenuItem::action("Scripts", ShowScripts),
                MenuItem::separator(),
                MenuItem::action("Reset layout", ResetLayout),
            ]),
        ]),
    );
    // Only macOS has a menu bar of the system's to show these in; elsewhere
    // the title bar draws them, from what gpui-component's `AppMenuBar` reads.
    if !cfg!(target_os = "macos") {
        let menus = cx.get_menus().unwrap_or_default();
        gpui_kit::component::GlobalState::global_mut(cx).set_app_menus(menus);
    }
}

/// The key context the workspace's root carries.
pub fn context() -> &'static str {
    CONTEXT
}

/// The key context of the viewport and the scene tree.
pub fn scene() -> &'static str {
    SCENE
}
