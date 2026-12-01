//! The icons the editor draws, embedded beside the component library's own.
//! Only what is listed is compiled in; a name used and not listed draws
//! nothing, which is the first thing to check when an icon is blank.

use std::borrow::Cow;

use gpui_kit::assets::icon_assets;
use gpui_kit::{AssetSource, Result, SharedString};

icon_assets!(
    EditorIcons,
    [
        StepForward,
        Box,
        Lightbulb,
        Video,
        CircleDot,
        FileCode,
        LayoutTemplate,
        Image,
        Type,
        MousePointerClick,
        ScrollText,
        Trash,
        Package,
        Palette,
        Clapperboard,
        AudioLines,
        File,
        MousePointer2,
        Move3d,
        Rotate3d,
        Scale3d,
        Globe,
        Magnet,
        Lock,
        LockOpen,
        Link,
        Unlink,
        Tag,
        RefreshCw,
        SlidersHorizontal,
        Circle,
        Volume2,
        Ear,
        Scan,
        Blend,
        Square,
        Layers,
        TextCursorInput,
        Frame,
        SquareRoundCorner,
        PenLine,
        SquareDashed,
        Flashlight,
        Sun,
        ListCollapse,
        CirclePause,
        Save,
        FolderOpen,
        Pencil,
        Minus,
        Workflow,
        PersonStanding,
        Bone,
    ]
);

/// The component library's default icons, then the editor's. The default
/// source answers a path it lacks with an error rather than `None`, so either
/// falls through to the editor's.
pub struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        match gpui_kit::assets::Assets.load(path) {
            Ok(Some(found)) => Ok(Some(found)),
            _ => EditorIcons.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut all = gpui_kit::assets::Assets.list(path)?;
        all.extend(EditorIcons.list(path)?);
        Ok(all)
    }
}
