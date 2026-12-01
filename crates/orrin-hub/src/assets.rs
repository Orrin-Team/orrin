//! The icons the hub draws, embedded beside the component library's own.
//! Only what is listed is compiled in; a name used and not listed draws
//! nothing, which is the first thing to check when an icon is blank.

use std::borrow::Cow;

use gpui_kit::assets::icon_assets;
use gpui_kit::{AssetSource, Result, SharedString};

icon_assets!(
    HubIcons,
    [
        GraduationCap,
        GitBranch,
        Lightbulb,
        Terminal,
        Box,
        X,
        MessageCircle,
    ]
);

/// The component library's default icons, then the hub's. The default source
/// answers a path it lacks with an error rather than `None`, so either falls
/// through to the hub's.
pub struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        match gpui_kit::assets::Assets.load(path) {
            Ok(Some(found)) => Ok(Some(found)),
            _ => HubIcons.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut all = gpui_kit::assets::Assets.list(path)?;
        all.extend(HubIcons.list(path)?);
        Ok(all)
    }
}
