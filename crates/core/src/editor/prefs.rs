//! Editor preferences: where the user left this project's tools, as opposed to
//! what the project is. Lives at `<project>/.orrin/editor.ron`, which is why
//! none of it belongs in `orrin.toml` — a manifest is checked in and shared, a
//! preference is not. How the user likes Orrin in every project, the theme
//! among it, is `settings` in their own directory instead.
//!
//! RON, as every file the editor has written here since there was one. A field
//! a newer or an older editor wrote and this one does not know is skipped, so
//! one file serves every build: the egui editor's dock layout, which no editor
//! reads now, is ignored rather than failing the file, and dropped on the next
//! save.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

const FILE: &str = "editor.ron";

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    /// Read from a file an older editor wrote, to seed the user's settings on
    /// their first run, and never written again: the theme and the icon
    /// colours follow the person rather than the project.
    #[serde(skip_serializing)]
    pub theme: Option<String>,
    /// What the gizmo snaps to; `None` until the user first changes it.
    pub snap: Option<super::state::SnapSteps>,
    /// How the asset browser lays out and orders a folder; `None` until the
    /// user first changes it.
    pub assets: Option<super::state::AssetView>,
    /// The resolution the viewport previews; `None` until the user first
    /// picks one.
    pub preview: Option<super::preview::Preview>,
    /// The console's collapse and clear-on-play toggles; `None` until the
    /// user first changes one.
    pub console: Option<super::state::ConsoleOptions>,
    /// Seeding only, as `theme` is.
    #[serde(skip_serializing)]
    pub icons: Option<super::state::IconTints>,
    /// The hierarchy rows the user closed, by entity id under each scene's
    /// file; every other row is open. See `state::ClosedRows`.
    pub collapsed: BTreeMap<String, Vec<String>>,
}

/// Where preferences are read and written, or `None` when the session has no
/// project — running the built-in demo from the repo root must not scatter an
/// `.orrin/` directory into whatever the working directory happens to be.
pub struct PrefsFile {
    dir: Option<PathBuf>,
}

impl PrefsFile {
    pub fn new(editor_dir: Option<PathBuf>) -> Self {
        Self { dir: editor_dir }
    }

    fn path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|dir| dir.join(FILE))
    }

    /// A missing file is the first run and yields defaults; a *malformed* one is
    /// named on stderr and then also yields defaults, because refusing to open
    /// the editor over a stale preference would be the worse failure.
    pub fn load(&self) -> Prefs {
        let Some(path) = self.path() else {
            return Prefs::default();
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Prefs::default();
        };
        match ron::from_str::<Prefs>(&text) {
            Ok(prefs) => prefs,
            Err(e) => {
                tracing::warn!("ignoring {} — {e}", path.display());
                Prefs::default()
            }
        }
    }

    pub fn save(&self, prefs: &Prefs) {
        let (Some(dir), Some(path)) = (self.dir.as_ref(), self.path()) else {
            return;
        };
        if let Err(e) = std::fs::create_dir_all(dir) {
            tracing::error!("cannot create {}: {e}", dir.display());
            return;
        }
        let prefs = &Prefs {
            theme: None,
            snap: prefs.snap,
            assets: prefs.assets,
            preview: prefs.preview,
            console: prefs.console,
            icons: None,
            collapsed: prefs.collapsed.clone(),
        };
        let text = match ron::ser::to_string_pretty(prefs, ron::ser::PrettyConfig::default()) {
            Ok(text) => text,
            Err(e) => {
                tracing::error!("cannot serialise editor preferences: {e}");
                return;
            }
        };
        if let Err(e) = std::fs::write(&path, text) {
            tracing::error!("cannot write {}: {e}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("orrin-prefs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The egui editor's dock layout, as one it wrote: no editor reads it now,
    /// and the file around it still loads, its theme and snap steps with it.
    const EGUI_LAYOUT: &str = r#"(surfaces:[Main((nodes:[Horizontal(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),fraction:0.1875,fully_collapsed:false,collapsed_leaf_count:0),Leaf(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),viewport:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),tabs:[Hierarchy,Scenes],active:(0),scroll:0.0,collapsed:false),Horizontal(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),fraction:0.6923,fully_collapsed:false,collapsed_leaf_count:0),Empty,Empty,Vertical(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),fraction:0.7043,fully_collapsed:false,collapsed_leaf_count:0),Leaf(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),viewport:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),tabs:[Inspector,Environment,Import],active:(0),scroll:0.0,collapsed:false),Empty,Empty,Empty,Empty,Empty,Leaf(rect:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),viewport:(min:(x:inf,y:inf),max:(x:-inf,y:-inf)),tabs:[Console,Assets,Performance,Scripts,Storybook],active:(0),scroll:0.0,collapsed:false),Empty,Empty],focused_node:Some((12)),collapsed:false,collapsed_leaf_count:0))],focused_surface:None,translations:(tab_context_menu:(close_button:"Close",eject_button:"Eject"),leaf:(close_button_disabled_tooltip:"This leaf contains non-closable tabs.",close_all_button:"Close window",close_all_button_menu_hint:"Right click to close this window.",close_all_button_modifier_hint:"Press modifier keys (Shift by default) to close this window.",close_all_button_modifier_menu_hint:"Press modifier keys (Shift by default) or right click to close this window.",close_all_button_disabled_tooltip:"This window contains non-closable tabs.",minimize_button:"Minimize window",minimize_button_menu_hint:"Right click to minimize this window.",minimize_button_modifier_hint:"Press modifier keys (Shift by default) to minimize this window.",minimize_button_modifier_menu_hint:"Press modifier keys (Shift by default) or right click to minimize this window.")))"#;

    #[test]
    fn a_file_holding_the_egui_editors_layout_still_loads() {
        let dir = scratch("egui-layout");
        std::fs::write(
            dir.join(FILE),
            format!(
                "(theme: Some(\"Void\"), layout: Some({EGUI_LAYOUT}), \
                 snap: Some((translate: 0.5, rotate: 45.0, scale: 0.2)), layout_version: 2)"
            ),
        )
        .unwrap();

        let file = PrefsFile::new(Some(dir.clone()));
        let prefs = file.load();
        assert_eq!(prefs.theme.as_deref(), Some("Void"));
        assert_eq!(prefs.snap.unwrap().translate, 0.5);

        file.save(&prefs);
        let text = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert!(!text.contains("layout"), "{text}");
        assert_eq!(file.load().snap, prefs.snap);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Both moved to the user's settings: an old file's are read once, to seed
    /// them, and a project's file never holds them again.
    #[test]
    fn the_theme_and_icons_are_read_from_an_old_file_but_never_written() {
        let dir = scratch("icon-tints");
        std::fs::write(
            dir.join(FILE),
            "(theme: Some(\"Void\"), icons: Some((listener: (10, 200, 90))))",
        )
        .unwrap();
        let file = PrefsFile::new(Some(dir.clone()));
        let prefs = file.load();
        assert_eq!(prefs.theme.as_deref(), Some("Void"));
        assert_eq!(prefs.icons.unwrap().listener, [10, 200, 90]);

        file.save(&prefs);
        let text = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert!(!text.contains("theme") && !text.contains("icons"), "{text}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A file that names only some kinds, as one written before a kind
    /// existed would, keeps the default for the rest.
    #[test]
    fn a_kind_missing_from_the_saved_tints_keeps_its_default() {
        let dir = scratch("icon-tints-partial");
        std::fs::write(dir.join(FILE), "(icons: Some((light: (1, 2, 3))))").unwrap();
        let tints = PrefsFile::new(Some(dir.clone())).load().icons.unwrap();
        assert_eq!(tints.light, [1, 2, 3]);
        assert_eq!(
            tints.listener,
            super::super::state::IconTints::default().listener
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
