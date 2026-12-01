//! Which prefab the entity came from and what it holds differently, each with
//! a way back: Unity's prefab header, above the component cards. Shown on
//! every member of an instance, not only its root, because an override
//! belongs to the entity it is on. The same comparison marks, in the prefab
//! colour, the title of every card whose component it overrides.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Sizable, h_flex};
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};
use orrin_core::editor::state::PrefabAction;
use orrin_core::scene::Prefabs;
use orrin_core::scene::prefab::{self, MemberOverrides};
use orrin_core::scene::registry::{MATERIAL, MESH, PARENT, TRANSFORM};
use orrin_registry::{ComponentId, FieldPath};

use super::row;
use crate::theme;
use crate::workspace::Workspace;

/// The fold key of the prefab card.
const PREFAB_CARD: ComponentId = ComponentId::new("orrin.editor.prefab_card");

/// How `entity` differs from its prefab, or nothing when it is no member of an
/// instance.
pub(super) fn overrides(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
) -> Option<MemberOverrides> {
    prefab::member_overrides(
        &workspace.runtime.world,
        &workspace.runtime.registry,
        entity,
    )
}

/// The components whose cards are marked overridden. Where an instance's root
/// stands is its own, not an override worth marking.
pub(super) fn marked(overrides: &MemberOverrides, entity: orrin_ecs::Entity) -> Vec<ComponentId> {
    overrides
        .fields
        .iter()
        .filter(|o| !(overrides.root == entity && o.component == TRANSFORM))
        .map(|o| o.component.clone())
        .collect()
}

/// The prefab card, or nothing when a search leaves none of it.
pub(super) fn card(
    workspace: &Workspace,
    entity: orrin_ecs::Entity,
    overrides: &MemberOverrides,
    query: &str,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let world = &workspace.runtime.world;
    let (name, path) = world
        .get_resource::<Prefabs>()
        .and_then(|prefabs| {
            let prefab = prefabs.get(overrides.prefab)?;
            Some((prefab.name().to_owned(), prefab.path.clone()))
        })
        .unwrap_or_else(|| (overrides.prefab.to_string(), String::new()));
    // The reserved ids have no vtable to name them.
    let registry = &workspace.runtime.registry;
    let named = |id: &ComponentId| match id {
        id if *id == PARENT => "Parent".to_owned(),
        id if *id == MESH => "Mesh".to_owned(),
        id if *id == MATERIAL => "Material".to_owned(),
        id => registry
            .get(id)
            .map_or_else(|| id.to_string(), |vtable| vtable.name.to_string()),
    };
    let mut changes: Vec<(String, String, ComponentId, FieldPath)> = overrides
        .fields
        .iter()
        .map(|o| {
            let what = if o.path.is_empty() {
                "added".to_owned()
            } else {
                o.path.to_string()
            };
            (
                named(&o.component),
                what,
                o.component.clone(),
                o.path.clone(),
            )
        })
        .collect();
    changes.extend(overrides.removed.iter().map(|component| {
        (
            named(component),
            "removed".to_owned(),
            component.clone(),
            FieldPath::empty(),
        )
    }));

    let whole = query.is_empty() || "prefab".contains(query);
    let shows = |label: &str| whole || label.to_lowercase().contains(query);
    if !shows("Source") && !changes.iter().any(|(label, ..)| shows(label)) {
        return None;
    }

    let mut rows = Vec::new();
    if shows("Source") {
        let path = SharedString::from(path);
        rows.push(row(
            "Source".into(),
            0,
            div()
                .id("prefab-source")
                .truncate()
                .text_color(theme::text())
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(path.clone()).build(window, cx)
                })
                .child(SharedString::from(name))
                .into_any_element(),
        ));
    }
    let actions = [
        (
            "Apply",
            "Write this instance into the prefab, for every instance",
            PrefabAction::Apply,
        ),
        (
            "Revert all",
            "Give back everything this instance overrides",
            PrefabAction::Revert,
        ),
        (
            "Unpack",
            "Make this instance plain entities",
            PrefabAction::Unpack,
        ),
        ("Select", "Show the prefab in Assets", PrefabAction::Reveal),
    ];
    rows.push(row(
        "".into(),
        0,
        h_flex()
            .flex_wrap()
            .gap_1()
            .children(actions.into_iter().map(|(label, hint, action)| {
                Button::new(SharedString::from(format!("prefab:{label}")))
                    .label(label)
                    .ghost()
                    .xsmall()
                    .tooltip(hint)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.session.state.request_prefab_action(action, entity);
                        cx.notify();
                    }))
            }))
            .into_any_element(),
    ));
    if changes.is_empty() {
        rows.push(
            div()
                .px_3()
                .pb_1()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child("Matches the prefab")
                .into_any_element(),
        );
    }
    for (ix, (label, what, component, path)) in changes.into_iter().enumerate() {
        if !shows(&label) {
            continue;
        }
        let revert = Button::new(SharedString::from(format!("prefab-revert:{ix}")))
            .icon(IconName::Undo2)
            .ghost()
            .xsmall()
            .tooltip("Revert to the prefab's value")
            .on_click(cx.listener(move |this, _, _, cx| {
                this.session
                    .state
                    .request_revert(entity, component.clone(), path.clone());
                cx.notify();
            }));
        rows.push(row(
            label.into(),
            0,
            h_flex()
                .w_full()
                .gap_1()
                .items_center()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(theme::prefab())
                        .child(SharedString::from(what)),
                )
                .child(revert)
                .into_any_element(),
        ));
    }
    Some(super::material::card(
        "Prefab",
        IconName::Package,
        PREFAB_CARD,
        workspace,
        rows,
        cx,
    ))
}
