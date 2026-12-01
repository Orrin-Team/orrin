//! The editor's panels, each a body the workspace places. A panel reads and
//! writes the shared `EditorSession` and keeps only what is its own to draw.

pub mod assets;
pub mod clip_events;
pub mod console;
pub mod graph;
pub mod hierarchy;
pub mod import;
pub mod inspector;
pub mod palette;
pub mod popout;
pub mod profiler;
pub mod scenes;
pub mod scripts;
pub mod settings;
pub mod shader;
pub mod tools;
pub mod unsaved;
