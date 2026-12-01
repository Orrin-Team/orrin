//! The editor with no UI toolkit: [`session::EditorSession`] and the state,
//! settings, tools and remote it holds. The GPUI editor (`crates/orrin-editor`)
//! draws it; nothing in this module draws anything.

mod autosave;
pub mod blender;
pub mod catalog;
mod chord;
mod commands;
pub mod export;
pub mod flat;
mod gizmo;
pub mod kind;
pub mod pick;
mod prefs;
pub mod preview;
mod rect_tool;
mod remote;
pub mod selection;
pub mod session;
pub mod settings;
pub(crate) mod source;
mod spread;
pub mod state;
pub mod viewport;
