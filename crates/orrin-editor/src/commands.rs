//! The editor's commands as GPUI actions: their keys, the macOS menu bar, and
//! what each raises.
//!
//! Every command raises the same `EditorState::request_*` its egui button and
//! the remote raise, so Play still forks the scene and Undo still steps the
//! history whichever editor or agent asked. Bindings live in the `Workspace`
//! context; a text field binds its own editing keys deeper, and the deeper
//! binding wins, so Backspace in the filter edits the filter rather than
//! deleting the selection.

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
    ]
);

const CONTEXT: &str = "Workspace";

pub fn install(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("cmd-q", Quit, None),
        KeyBinding::new("cmd-s", Save, Some(CONTEXT)),
        KeyBinding::new("cmd-z", Undo, Some(CONTEXT)),
        KeyBinding::new("cmd-shift-z", Redo, Some(CONTEXT)),
        KeyBinding::new("backspace", Delete, Some(CONTEXT)),
        KeyBinding::new("delete", Delete, Some(CONTEXT)),
        KeyBinding::new("cmd-d", Duplicate, Some(CONTEXT)),
        KeyBinding::new("cmd-c", Copy, Some(CONTEXT)),
        KeyBinding::new("cmd-v", Paste, Some(CONTEXT)),
        KeyBinding::new("f", Frame, Some(CONTEXT)),
        KeyBinding::new("cmd-a", SelectAll, Some(CONTEXT)),
        KeyBinding::new("escape", SelectNone, Some(CONTEXT)),
        KeyBinding::new("cmd-p", Play, Some(CONTEXT)),
        KeyBinding::new("cmd-shift-p", Pause, Some(CONTEXT)),
        KeyBinding::new("cmd-alt-p", Step, Some(CONTEXT)),
        KeyBinding::new("cmd-r", ReloadScripts, Some(CONTEXT)),
    ]);
    cx.on_action(|_: &Quit, cx| cx.quit());
    cx.set_menus([
        Menu::new("Orrin").items([MenuItem::action("Quit Orrin", Quit)]),
        Menu::new("File").items([MenuItem::action("Save scene", Save)]),
        Menu::new("Edit").items([
            MenuItem::action("Undo", Undo),
            MenuItem::action("Redo", Redo),
            MenuItem::separator(),
            MenuItem::action("Copy", Copy),
            MenuItem::action("Paste", Paste),
            MenuItem::action("Duplicate", Duplicate),
            MenuItem::action("Delete", Delete),
            MenuItem::separator(),
            MenuItem::action("Select all", SelectAll),
            MenuItem::action("Select none", SelectNone),
        ]),
        Menu::new("Game").items([
            MenuItem::action("Play", Play),
            MenuItem::action("Pause", Pause),
            MenuItem::action("Step", Step),
            MenuItem::separator(),
            MenuItem::action("Reload scripts", ReloadScripts),
        ]),
        Menu::new("View").items([MenuItem::action("Frame selection", Frame)]),
    ]);
}

/// The key context the workspace's root carries.
pub fn context() -> &'static str {
    CONTEXT
}
