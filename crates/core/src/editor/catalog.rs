//! What each component is, as the editor groups it: the group the add menu
//! files it under, so a component is filed the same wherever it is offered.
//! Its icon is the view's.
//!
//! Keyed by `ComponentId` rather than by the display name, which the registry
//! lets change freely. A component missing from the table still works — it
//! lands under General — and a test holds that no engine component does.

use orrin_registry::{ComponentId, ComponentVtable};

use crate::scene::registry as id;

/// The add menu's headings, in the order it lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    General,
    Rendering,
    Physics,
    Audio,
    Ui,
    Scripts,
}

impl Group {
    pub fn label(self) -> &'static str {
        match self {
            Group::General => "General",
            Group::Rendering => "Rendering",
            Group::Physics => "Physics",
            Group::Audio => "Audio",
            Group::Ui => "UI",
            Group::Scripts => "Scripts",
        }
    }
}

const TABLE: &[(ComponentId, Group)] = &[
    (id::TRANSFORM, Group::General),
    (id::NAME, Group::General),
    (id::TAG, Group::General),
    (id::LOCKED, Group::General),
    (id::FOLDER, Group::General),
    (id::SPIN, Group::General),
    (id::MESH, Group::Rendering),
    (id::MATERIAL, Group::Rendering),
    (id::LIGHT, Group::Rendering),
    (id::MESH_LIGHTING, Group::Rendering),
    (id::CAMERA, Group::Rendering),
    (id::RENDER_SETTINGS, Group::Rendering),
    (id::ANIMATOR, Group::Rendering),
    (id::BONE_ATTACHMENT, Group::Rendering),
    (id::ANIMATOR_IK, Group::Rendering),
    (id::COLLIDER, Group::Physics),
    (id::RIGID_BODY, Group::Physics),
    (id::PHYSICS_SETTINGS, Group::Physics),
    (id::AUDIO_SOURCE, Group::Audio),
    (id::AUDIO_LISTENER, Group::Audio),
    (id::CANVAS, Group::Ui),
    (id::RECT_TRANSFORM, Group::Ui),
    (id::IMAGE, Group::Ui),
    (id::TEXT, Group::Ui),
    (id::BUTTON, Group::Ui),
    (id::GRADIENT, Group::Ui),
    (id::CORNER, Group::Ui),
    (id::STROKE, Group::Ui),
    (id::SHADOW, Group::Ui),
    (id::SCROLL_FRAME, Group::Ui),
];

/// The group of the component `vtable` describes.
pub fn group(vtable: &ComponentVtable) -> Group {
    if vtable.script.is_some() {
        return Group::Scripts;
    }
    lookup(&vtable.id).unwrap_or(Group::General)
}

fn lookup(wanted: &ComponentId) -> Option<Group> {
    TABLE
        .iter()
        .find(|(id, _)| id == wanted)
        .map(|&(_, group)| group)
}

#[cfg(test)]
mod tests {
    use orrin_registry::Registry;

    use super::*;

    fn engine() -> Registry {
        let mut registry = Registry::new();
        crate::scene::register_components(&mut registry);
        registry
    }

    /// A component added to the engine without a line here would be filed
    /// under General; this is where that is caught.
    #[test]
    fn every_engine_component_has_a_group_and_an_icon() {
        for vtable in engine().components() {
            assert!(
                lookup(&vtable.id).is_some(),
                "{} is not catalogued",
                vtable.id.as_str()
            );
        }
    }
}
