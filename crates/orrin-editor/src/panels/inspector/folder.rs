//! A folder's tint as the egui editor drew it: a switch, since most folders
//! have none, and the colour beside it while it is on. The generic rows could
//! not offer it at all — a folder with no tint writes no field.

use gpui_kit::component::h_flex;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{AnyElement, Context, IntoElement, ParentElement, Styled, div};
use orrin_core::editor::kind::from_srgb_bytes;
use orrin_core::scene::Folder;
use orrin_core::scene::registry::FOLDER;
use orrin_registry::Reflect as _;

use super::hinted;
use super::widgets::{check, colour};
use crate::workspace::Workspace;

/// What switching the tint on starts from: the asset browser's blue.
const FIRST_TINT: [u8; 3] = [0x4f, 0x8e, 0xe8];

pub(super) fn drawn_here(id: &orrin_registry::ComponentId) -> bool {
    *id == FOLDER
}

fn post(workspace: &mut Workspace, entity: orrin_ecs::Entity, folder: Folder) {
    super::all(&mut workspace.session.state, |state| {
        state.edit(entity, FOLDER, folder.to_value())
    });
}

pub(super) fn rows(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    let folder = *workspace.runtime.world.get::<Folder>(entity)?;
    let switch = check(
        "folder-tint",
        folder.tint.is_some(),
        move |workspace, on| {
            let tint = on.then(|| from_srgb_bytes(FIRST_TINT));
            post(workspace, entity, Folder { tint });
        },
        cx,
    );
    let editor = h_flex()
        .w_full()
        .gap_2()
        .items_center()
        .child(switch)
        .when_some(folder.tint, |this, tint| {
            this.child(div().flex_1().child(colour(
                workspace.inspector.colour.as_ref(),
                "folder-colour",
                tint.to_array(),
                super::picker::Space::Srgb,
                move |workspace, rgb| {
                    post(
                        workspace,
                        entity,
                        Folder {
                            tint: Some(rgb.into()),
                        },
                    )
                },
                cx,
            )))
        })
        .into_any_element();
    Some(vec![hinted(
        "Tint",
        "The colour its icon is drawn in, in the hierarchy",
        editor,
    )])
}
