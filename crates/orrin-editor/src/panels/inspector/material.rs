//! What an entity draws, as Unity's Mesh Renderer and its material editor
//! show it, carried over from the egui inspector.
//!
//! **Mesh renderer.** The mesh and the material are Unity's object fields: a
//! thumbnail, the asset's name and a line about it, a click that opens a
//! searchable list of everything that fits with each one's picture, and a drop
//! target for a tile dragged from the asset browser. Picking is an undoable
//! edit of the component, posted as the asset's id, the form a scene file
//! holds it in.
//!
//! **Material.** The material the entity draws with, edited in place under
//! the renderer's own sphere. A material is shared by every entity that draws
//! with it, so an edit here changes all of them, which is what editing a
//! material means. A material asset is edited through `edit_material`, so it
//! is undone with the scene's edits and saved to its `.omat` as each gesture
//! ends; its texture maps, its surface shader and that shader's parameters are
//! its file's. An engine or model material has no file: its edit goes to the
//! world-side copy for this session only, and the card says so.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Icon, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, ClickEvent, Context, FontWeight, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};
use orrin_core::asset_db::material::{MaterialFile, ShaderValue};
use orrin_core::asset_db::{AssetDatabase, AssetKind};
use orrin_core::gfx::Material;
use orrin_core::gfx::surface::ParamKind;
use orrin_core::scene::registry::{MATERIAL, MESH};
use orrin_core::scene::{AssetPreviews, Assets, MaterialHandle, MeshHandle};
use orrin_registry::{AssetId, ComponentId, Value};

use super::{row, widgets};
use crate::panels::assets::AssetDrag;
use crate::previews::{self, Picture};
use crate::theme;
use crate::workspace::Workspace;

/// The sphere's side, in points.
const SPHERE: f32 = 150.;

/// The texture maps a material asset offers, by label and by the name its
/// file gives the slot.
const MAPS: [(&str, &str); 5] = [
    ("Albedo map", "albedo"),
    ("Normal map", "normal"),
    ("Metal/rough map", "metallic_roughness"),
    ("Emission map", "emissive"),
    ("Height map", "height"),
];

/// What a slot does with the asset picked for it.
pub(super) type Pick<I = AssetId> = Rc<dyn Fn(&mut Workspace, Option<I>)>;
/// What a slot's list offers, made only when the list opens.
pub(super) type Choices<I = AssetId> = Box<dyn FnOnce(&mut Workspace) -> Vec<Choice<I>>>;

/// A slot's list, while it is open.
pub struct Picking {
    key: String,
    search: gpui_kit::Entity<InputState>,
}

/// One thing a slot can hold: an asset, or for an entity slot an entity.
pub(super) struct Choice<I = AssetId> {
    pub(super) id: Option<I>,
    pub(super) name: String,
    pub(super) picture: Option<Picture>,
}

/// Who owns a material's values, and so where an edit of them goes.
#[derive(Clone, Copy)]
enum Owner {
    File(AssetId),
    Session(MaterialHandle),
}

/// Whether the component is drawn by this module rather than the generic
/// field list.
pub(super) fn drawn_here(id: &ComponentId) -> bool {
    *id == MESH || *id == MATERIAL
}

/// The Mesh renderer and Material cards for `entity`, in that order; nothing
/// when it draws nothing.
pub(super) fn cards(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    query: &str,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let mut cards = Vec::new();
    let world = &workspace.runtime.world;
    let mesh = world.get::<MeshHandle>(entity).map(|handle| *handle);
    let material = world.get::<MaterialHandle>(entity).map(|handle| *handle);
    if mesh.is_none() && material.is_none() {
        workspace.inspector_sphere.put_away();
        return cards;
    }
    let shows = |label: &str| {
        query.is_empty() || "mesh renderer".contains(query) || label.to_lowercase().contains(query)
    };
    let mut rows = Vec::new();
    if let Some(handle) = mesh.filter(|_| shows("Mesh")) {
        rows.extend(mesh_slot(workspace, entity, handle, window, cx));
    }
    if let Some(handle) = material.filter(|_| shows("Material")) {
        rows.extend(material_slot(workspace, entity, handle, window, cx));
    }
    if !rows.is_empty() {
        cards.push(card(
            "Mesh renderer",
            IconName::Box,
            MESH,
            workspace,
            rows,
            cx,
        ));
    }
    match material {
        Some(handle) if query.is_empty() || "material".contains(query) => {
            cards.push(material_card(
                workspace,
                handle,
                Sphere::Inspector,
                window,
                cx,
            ));
        }
        _ => workspace.inspector_sphere.put_away(),
    }
    cards
}

/// A card that folds, under the same fold memory as every other.
pub(super) fn card(
    title: &'static str,
    icon: IconName,
    key: ComponentId,
    workspace: &Workspace,
    rows: Vec<AnyElement>,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let folded = workspace.inspector.folded.contains(&key);
    let fold = cx.listener(move |this: &mut Workspace, _: &ClickEvent, _, cx| {
        if !this.inspector.folded.remove(&key) {
            this.inspector.folded.insert(key.clone());
        }
        cx.notify();
    });
    v_flex()
        .border_t_1()
        .border_color(theme::hairline())
        .pb_1()
        .child(
            h_flex()
                .id(title)
                .h(px(28.))
                .pl_2()
                .pr_2()
                .gap_1p5()
                .items_center()
                .cursor_pointer()
                .on_click(fold)
                .child(
                    Icon::new(if folded {
                        IconName::ChevronRight
                    } else {
                        IconName::ChevronDown
                    })
                    .xsmall()
                    .text_color(theme::faint()),
                )
                .child(Icon::new(icon).xsmall().text_color(theme::muted()))
                .child(
                    div()
                        .text_color(theme::text())
                        .font_weight(FontWeight::MEDIUM)
                        .child(title),
                ),
        )
        .when(!folded, |this| this.children(rows))
        .into_any_element()
}

fn mesh_slot(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    handle: MeshHandle,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let world = &workspace.runtime.world;
    let assets = world.resource::<Assets>();
    let db = world.get_resource::<AssetDatabase>();
    let imported = db.as_ref().and_then(|db| db.mesh_id(handle));
    let name = imported
        .and_then(|id| Some(db.as_ref()?.get(id)?.name().to_owned()))
        .or_else(|| assets.mesh_name(handle).map(str::to_owned))
        .unwrap_or_else(|| "—".to_owned());
    let current = imported.or_else(|| assets.mesh_id(handle));
    let mut engine: Vec<(String, MeshHandle)> = assets
        .meshes()
        .map(|(name, handle)| (name.to_owned(), handle))
        .collect();
    engine.sort_by(|a, b| a.0.cmp(&b.0));
    let mut project: Vec<(String, AssetId)> = db
        .iter()
        .flat_map(|db| db.iter())
        .filter(|entry| entry.kind == AssetKind::Mesh)
        .map(|entry| (entry.path.clone(), entry.id))
        .collect();
    project.sort();
    let engine: Vec<(String, MeshHandle, Option<AssetId>)> = engine
        .into_iter()
        .map(|(name, handle)| {
            let id = assets.mesh_id(handle);
            (name, handle, id)
        })
        .collect();
    drop(assets);
    drop(db);
    let subtitle = previews::mesh_summary(&workspace.runtime.world, handle).unwrap_or_default();
    let picture = workspace.previews.mesh(&workspace.runtime.world, handle);
    let choices = move |workspace: &mut Workspace| -> Vec<Choice> {
        let mut choices: Vec<Choice> = engine
            .iter()
            .map(|(name, handle, id)| Choice {
                id: *id,
                name: name.clone(),
                picture: workspace.previews.mesh(&workspace.runtime.world, *handle),
            })
            .collect();
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        choices.extend(project.iter().map(|(path, id)| Choice {
            id: Some(*id),
            name: path.clone(),
            picture: db.as_ref().and_then(|db| workspace.previews.asset(db, *id)),
        }));
        choices
    };
    let pick: Pick = Rc::new(move |workspace, id| {
        if let Some(id) = id {
            super::all(&mut workspace.session.state, |state| {
                state.edit(entity, MESH, Value::Asset(id))
            });
        }
    });
    slot(
        workspace,
        "mesh",
        "Mesh",
        Slot {
            picture,
            icon: IconName::Box,
            name,
            subtitle,
            current,
            accepts: AssetKind::Mesh,
            large: true,
            clearable: false,
            trailing: None,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    )
}

fn material_slot(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    handle: MaterialHandle,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let world = &workspace.runtime.world;
    let assets = world.resource::<Assets>();
    let db = world.get_resource::<AssetDatabase>();
    let imported = db.as_ref().and_then(|db| db.material_id(handle));
    let name = imported
        .and_then(|id| Some(db.as_ref()?.get(id)?.name().to_owned()))
        .or_else(|| assets.material_name(handle).map(str::to_owned))
        .unwrap_or_else(|| "—".to_owned());
    let current = imported.or_else(|| assets.material_id(handle));
    let mut engine: Vec<(String, MaterialHandle, Option<AssetId>)> = assets
        .materials()
        .map(|(name, handle)| (name.to_owned(), handle, assets.material_id(handle)))
        .collect();
    engine.sort_by(|a, b| a.0.cmp(&b.0));
    let mut project: Vec<(String, AssetId)> = db
        .iter()
        .flat_map(|db| db.iter())
        .filter(|entry| entry.kind == AssetKind::Material)
        .map(|entry| (entry.path.clone(), entry.id))
        .collect();
    project.sort();
    drop(assets);
    drop(db);
    let subtitle = previews::material_summary(&workspace.runtime.world, handle).unwrap_or_default();
    let picture = workspace
        .previews
        .material(&workspace.runtime.world, handle);
    let choices = move |workspace: &mut Workspace| -> Vec<Choice> {
        let mut choices: Vec<Choice> = engine
            .iter()
            .map(|(name, handle, id)| Choice {
                id: *id,
                name: name.clone(),
                picture: workspace
                    .previews
                    .material(&workspace.runtime.world, *handle),
            })
            .collect();
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        choices.extend(project.iter().map(|(path, id)| Choice {
            id: Some(*id),
            name: path.clone(),
            picture: db.as_ref().and_then(|db| workspace.previews.asset(db, *id)),
        }));
        choices
    };
    let pick: Pick = Rc::new(move |workspace, id| {
        if let Some(id) = id {
            super::all(&mut workspace.session.state, |state| {
                state.edit(entity, MATERIAL, Value::Asset(id))
            });
        }
    });
    slot(
        workspace,
        "material",
        "Material",
        Slot {
            picture,
            icon: IconName::Palette,
            name,
            subtitle,
            current,
            accepts: AssetKind::Material,
            large: true,
            clearable: false,
            trailing: None,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    )
}

/// What a slot shows of what it holds.
pub(super) struct Slot {
    pub(super) picture: Option<Picture>,
    pub(super) icon: IconName,
    pub(super) name: String,
    pub(super) subtitle: String,
    pub(super) current: Option<AssetId>,
    pub(super) accepts: AssetKind,
    /// The Mesh renderer's two-line field, rather than a map's one.
    pub(super) large: bool,
    pub(super) clearable: bool,
    /// A control after the field, on the same row.
    pub(super) trailing: Option<AnyElement>,
}

/// A slot's row, and under it its list while it is open.
#[allow(clippy::too_many_arguments)]
pub(super) fn slot(
    workspace: &mut Workspace,
    key: &str,
    label: impl Into<SharedString>,
    shown: Slot,
    choices: Choices,
    pick: Pick,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let open = listing(workspace, key);
    let thumb = if shown.large { 32. } else { 18. };
    let accepts = shown.accepts;
    let field = h_flex()
        .id(SharedString::from(format!("slot:{key}")))
        .flex_1()
        .min_w_0()
        .h(px(if shown.large { 40. } else { 22. }))
        .px_1()
        .gap_2()
        .items_center()
        .rounded(px(4.))
        .bg(theme::raised())
        .border_1()
        .border_color(if open {
            theme::accent()
        } else {
            gpui_kit::transparent_black()
        })
        .hover(|this| this.bg(theme::pressed()))
        .cursor_pointer()
        .child(
            div()
                .size(px(thumb))
                .flex_none()
                .rounded(px(3.))
                .overflow_hidden()
                .flex()
                .items_center()
                .justify_center()
                .bg(theme::chrome())
                .map(|this| match shown.picture.clone() {
                    Some(picture) => this.child(gpui_kit::img(picture).size_full()),
                    None => this.child(
                        Icon::new(shown.icon)
                            .size(px(thumb * 0.6))
                            .text_color(theme::faint()),
                    ),
                }),
        )
        .child(
            v_flex()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .truncate()
                        .text_color(theme::text())
                        .child(SharedString::from(shown.name.clone())),
                )
                .when(shown.large && !shown.subtitle.is_empty(), |this| {
                    this.child(
                        div()
                            .truncate()
                            .text_size(px(11.))
                            .text_color(theme::faint())
                            .child(SharedString::from(shown.subtitle.clone())),
                    )
                }),
        )
        .child(
            Icon::new(IconName::ChevronDown)
                .xsmall()
                .text_color(theme::faint()),
        )
        // Unity's object field takes a tile dropped on it.
        .drag_over::<AssetDrag>(move |this, dragged, _, _| {
            if dragged.kind == accepts {
                this.border_color(theme::accent()).bg(theme::selection())
            } else {
                this
            }
        })
        .on_drop({
            let pick = pick.clone();
            cx.listener(move |this, dragged: &AssetDrag, _, cx| {
                if dragged.kind == accepts {
                    pick(this, Some(dragged.id));
                    cx.notify();
                }
            })
        })
        .on_click({
            let key = key.to_owned();
            cx.listener(move |this, _: &ClickEvent, window, cx| {
                toggle_list(this, &key, window, cx);
            })
        });
    let clear = shown.clearable && shown.current.is_some();
    let field = h_flex()
        .flex_1()
        .min_w_0()
        .gap_1()
        .child(field)
        .when(clear, |this| {
            let pick = pick.clone();
            this.child(
                Button::new(SharedString::from(format!("clear:{key}")))
                    .icon(IconName::Close)
                    .ghost()
                    .xsmall()
                    .tooltip("Empty this slot")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        pick(this, None);
                        cx.notify();
                    })),
            )
        })
        .children(shown.trailing);
    // The list floats from under the field, so it is laid out right after it.
    let list = open.then(|| list(workspace, key, shown.current, choices, pick, window, cx));
    vec![row(
        label.into(),
        0,
        v_flex()
            .w_full()
            .child(field)
            .children(list)
            .into_any_element(),
    )]
}

/// Whether `key`'s list is the one open.
pub(super) fn listing(workspace: &Workspace, key: &str) -> bool {
    workspace
        .inspector
        .picking
        .as_ref()
        .is_some_and(|picking| picking.key == key)
}

/// Open `key`'s list, or close it when it is the one open.
pub(super) fn toggle_list(
    this: &mut Workspace,
    key: &str,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    if listing(this, key) {
        this.inspector.picking = None;
    } else if this.inspector.closed.just(key) {
        // The press on this trigger is what just put its list away.
    } else {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search"));
        search.update(cx, |search, cx| search.focus(window, cx));
        cx.subscribe(&search, |_, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        this.inspector.picking = Some(Picking {
            key: key.to_owned(),
            search,
        });
    }
    cx.notify();
}

/// A slot's searchable list, with each choice's picture.
pub(super) fn list<I: Copy + PartialEq + 'static>(
    workspace: &mut Workspace,
    key: &str,
    current: Option<I>,
    choices: Choices<I>,
    pick: Pick<I>,
    _: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let Some(search) = workspace
        .inspector
        .picking
        .as_ref()
        .map(|picking| picking.search.clone())
    else {
        return div().into_any_element();
    };
    let query = search.read(cx).value().trim().to_lowercase();
    let mut choices = choices(workspace);
    choices.retain(|choice| query.is_empty() || choice.name.to_lowercase().contains(&query));
    let total = choices.len();
    choices.truncate(60);
    let rows = choices.into_iter().enumerate().map(|(ix, choice)| {
        let chosen = choice.id.is_some() && choice.id == current;
        let pick = pick.clone();
        let id = choice.id;
        h_flex()
            .id(SharedString::from(format!("choice:{key}:{ix}")))
            .h(px(28.))
            .px_1()
            .gap_2()
            .items_center()
            .rounded(px(4.))
            .when(chosen, |this| this.bg(theme::selection()))
            .when(!chosen, |this| this.hover(|this| this.bg(theme::raised())))
            .child(
                div()
                    .size(px(22.))
                    .flex_none()
                    .rounded(px(3.))
                    .overflow_hidden()
                    .bg(theme::chrome())
                    .children(
                        choice
                            .picture
                            .map(|picture| gpui_kit::img(picture).size_full()),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .child(SharedString::from(choice.name)),
            )
            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                pick(this, id);
                this.inspector.picking = None;
                this.focus_root(window, cx);
                cx.notify();
            }))
    });
    let content = v_flex()
        .gap_1()
        .child(Input::new(&search).small().cleanable(true))
        .child(
            div()
                .id(SharedString::from(format!("choices:{key}")))
                .max_h(px(300.))
                .overflow_y_scroll()
                .child(v_flex().gap_px().children(rows)),
        )
        .when(total > 60, |this| {
            this.child(
                div()
                    .px_1()
                    .text_size(px(11.))
                    .text_color(theme::faint())
                    .child(SharedString::from(format!(
                        "{} more — narrow the search",
                        total - 60
                    ))),
            )
        })
        .into_any_element();
    let key = key.to_owned();
    crate::panels::popout::popout(
        px(300.),
        content,
        move |this, window, cx| {
            if this.inspector.picking.take().is_some() {
                this.inspector.closed.record(&key);
                this.focus_root(window, cx);
            }
        },
        cx,
    )
}

/// Which view's sphere a material card draws on: the renderer keeps one per
/// view, so the inspector and an asset's page can each show a material.
#[derive(Clone, Copy)]
pub(in crate::panels) enum Sphere {
    Inspector,
    Browser,
}

impl Sphere {
    /// What sets this view's fields apart from the other's, where both show
    /// one material.
    fn key(self) -> &'static str {
        match self {
            Sphere::Inspector => "inspector",
            Sphere::Browser => "browser",
        }
    }

    fn of(self, workspace: &mut Workspace) -> &mut crate::sphere::Sphere {
        match self {
            Sphere::Inspector => &mut workspace.inspector_sphere,
            Sphere::Browser => &mut workspace.browser_sphere,
        }
    }
}

/// The material, its sphere and everything a material is: the inspector's
/// card, and an asset page's for a material asset, so a material can be edited
/// before anything draws with it.
pub(in crate::panels) fn material_card(
    workspace: &mut Workspace,
    handle: MaterialHandle,
    on: Sphere,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let world = &workspace.runtime.world;
    let file = world.get_resource::<AssetDatabase>().and_then(|db| {
        let id = db.material_id(handle)?;
        Some((id, db.material_file(id)?.clone()))
    });
    let session = world.get_resource::<AssetPreviews>().and_then(|kept| {
        kept.material(handle)
            .map(|kept| (kept.material, kept.textured, kept.blend))
    });
    let (material, owner) = match &file {
        Some((id, file)) => (file.material, Owner::File(*id)),
        None => match session {
            Some((material, ..)) => (material, Owner::Session(handle)),
            None => return div().into_any_element(),
        },
    };
    let textured = match &file {
        Some((_, file)) => file.textures.albedo.is_some(),
        None => session.is_some_and(|(_, textured, _)| textured),
    };
    on.of(workspace).show(Some(handle));
    let sphere = match on {
        Sphere::Inspector => workspace.inspector_sphere.element(
            "inspector-sphere",
            SPHERE,
            |workspace| Some(&mut workspace.inspector_sphere),
            cx,
        ),
        Sphere::Browser => workspace.browser_sphere.element(
            "browser-sphere",
            SPHERE,
            |workspace| Some(&mut workspace.browser_sphere),
            cx,
        ),
    };

    let mut rows = vec![
        div()
            .flex()
            .justify_center()
            .py_2()
            .child(sphere)
            .into_any_element(),
    ];
    if matches!(owner, Owner::Session(_)) {
        rows.push(
            div()
                .px_3()
                .pb_1()
                .text_size(px(11.))
                .text_color(theme::warning())
                .child("No material file holds this one, so edits last this session only")
                .into_any_element(),
        );
    }
    rows.push(row(
        "Base colour".into(),
        0,
        div()
            .id("base-colour")
            .when(textured, |this| {
                this.tooltip(|window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new("Multiplied by the albedo map")
                        .build(window, cx)
                })
            })
            .child(widgets::colour(
                workspace.inspector.colour.as_ref(),
                &format!("{}:base", on.key()),
                material.base_color.to_array(),
                super::picker::Space::Linear,
                move |workspace, rgb| change(workspace, owner, |m| m.base_color = rgb.into()),
                cx,
            ))
            .into_any_element(),
    ));
    rows.push(row(
        "Metallic".into(),
        0,
        widgets::slider(
            "metallic",
            material.metallic,
            (0., 1.),
            false,
            "",
            move |workspace, v| change(workspace, owner, |m| m.metallic = v),
            cx,
        ),
    ));
    rows.push(row(
        "Roughness".into(),
        0,
        widgets::slider(
            "roughness",
            material.roughness,
            (0., 1.),
            false,
            "",
            move |workspace, v| change(workspace, owner, |m| m.roughness = v),
            cx,
        ),
    ));
    rows.push(row(
        "Emission".into(),
        0,
        emission(
            workspace.inspector.colour.as_ref(),
            &format!("{}:emission", on.key()),
            material.emissive,
            owner,
            cx,
        ),
    ));
    rows.push(row(
        "Blend".into(),
        0,
        div()
            .text_color(theme::muted())
            .child(previews::blend_name(material.blend))
            .into_any_element(),
    ));
    if let Some((id, file)) = file {
        for (label, slot_name) in MAPS {
            let held = file
                .textures
                .slots()
                .into_iter()
                .find(|(name, _)| *name == slot_name);
            let held = held.and_then(|(_, texture)| texture);
            rows.extend(texture_slot(
                workspace, id, label, slot_name, held, window, cx,
            ));
        }
        rows.extend(shader_rows(workspace, id, &file, on, window, cx));
    }
    card(
        "Material",
        IconName::Palette,
        MATERIAL_CARD,
        workspace,
        rows,
        cx,
    )
}

/// The fold key of the material card, apart from the Mesh renderer's.
const MATERIAL_CARD: ComponentId = ComponentId::new("orrin.editor.material_card");

/// Change the material `owner` holds, through the edit pipeline for a file and
/// the world-side copy for an engine material.
fn change(workspace: &mut Workspace, owner: Owner, edit: impl FnOnce(&mut Material)) {
    match owner {
        Owner::File(id) => change_file(workspace, id, |file| edit(&mut file.material)),
        Owner::Session(handle) => {
            if let Some(mut kept) = workspace.runtime.world.get_resource_mut::<AssetPreviews>() {
                kept.edit_material(handle, edit);
            }
        }
    }
}

fn change_file(workspace: &mut Workspace, id: AssetId, edit: impl FnOnce(&mut MaterialFile)) {
    let Some(mut file) = workspace
        .runtime
        .world
        .get_resource::<AssetDatabase>()
        .and_then(|db| db.material_file(id).cloned())
    else {
        return;
    };
    edit(&mut file);
    workspace.session.state.edit_material(id, file);
}

/// Emission as a hue and a luminance, the two things a person adjusts, rather
/// than three unbounded channels.
fn emission(
    open: Option<&super::picker::Picking>,
    key: &str,
    emissive: glam::Vec3,
    owner: Owner,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let nits = emissive.max_element();
    let tint = if nits > 0. {
        (emissive / nits).to_array()
    } else {
        [1.; 3]
    };
    h_flex()
        .w_full()
        .gap_1()
        .child(super::picker::swatch(
            open,
            key,
            tint,
            super::picker::Space::Linear,
            move |workspace, picked| {
                change(workspace, owner, |m| {
                    // The tint is the brightest channel's share; the
                    // luminance stays where it was.
                    let peak = picked.into_iter().fold(0., f32::max);
                    m.emissive = if peak > 0. {
                        glam::Vec3::from(picked) / peak * nits.max(1.)
                    } else {
                        glam::Vec3::ZERO
                    };
                });
            },
            cx,
        ))
        .child(widgets::number(
            "emission",
            nits,
            (nits * 0.01).max(1.),
            (0., 50_000.),
            None,
            move |workspace, reached| {
                change(workspace, owner, |m| {
                    m.emissive = glam::Vec3::from(tint) * reached
                });
            },
            cx,
        ))
        .child(
            div()
                .flex_none()
                .text_size(px(11.))
                .text_color(theme::faint())
                .child("nt"),
        )
        .into_any_element()
}

/// One texture map of a material asset.
fn texture_slot(
    workspace: &mut Workspace,
    material: AssetId,
    label: &'static str,
    slot_name: &'static str,
    held: Option<AssetId>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let (name, picture) = {
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        let name = held
            .and_then(|id| Some(db.as_ref()?.get(id)?.name().to_owned()))
            .unwrap_or_else(|| "None".to_owned());
        let picture = held.and_then(|id| workspace.previews.asset(db.as_ref()?, id));
        (name, picture)
    };
    let pick: Pick = Rc::new(move |workspace, id| {
        change_file(workspace, material, |file| {
            if let Some(texture) = file.texture_mut(slot_name) {
                *texture = id;
            }
        });
    });
    slot(
        workspace,
        &format!("map:{slot_name}"),
        label,
        Slot {
            picture,
            icon: IconName::Image,
            name,
            subtitle: String::new(),
            current: held,
            accepts: AssetKind::Texture,
            large: false,
            clearable: true,
            trailing: None,
        },
        Box::new(textures),
        pick,
        window,
        cx,
    )
}

/// Every texture in the project, with its picture.
fn textures(workspace: &mut Workspace) -> Vec<Choice> {
    let db = workspace.runtime.world.get_resource::<AssetDatabase>();
    let Some(db) = db.as_ref() else {
        return Vec::new();
    };
    let mut found: Vec<(String, AssetId)> = db
        .iter()
        .filter(|entry| entry.kind == AssetKind::Texture)
        .map(|entry| (entry.path.clone(), entry.id))
        .collect();
    found.sort();
    let mut choices = vec![Choice {
        id: None,
        name: "None".to_owned(),
        picture: None,
    }];
    choices.extend(found.into_iter().map(|(name, id)| Choice {
        picture: workspace.previews.asset(db, id),
        id: Some(id),
        name,
    }));
    choices
}

/// The surface shader a material asset draws through, and its parameters.
fn shader_rows(
    workspace: &mut Workspace,
    material: AssetId,
    file: &MaterialFile,
    on: Sphere,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let (name, shaders, params) = {
        let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
            return Vec::new();
        };
        let name = file
            .shader
            .and_then(|id| Some(db.get(id)?.name().to_owned()))
            .unwrap_or_else(|| "Standard".to_owned());
        let mut shaders: Vec<(String, AssetId)> = db
            .iter()
            .filter(|entry| entry.kind == AssetKind::Shader)
            .map(|entry| (entry.path.clone(), entry.id))
            .collect();
        shaders.sort();
        let params = file
            .shader
            .and_then(|id| db.shader_params(id))
            .map(|table| {
                table
                    .params
                    .iter()
                    .map(|param| (param.name.clone(), param.kind))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        (name, shaders, params)
    };
    let choices = move |_: &mut Workspace| -> Vec<Choice> {
        let mut choices = vec![Choice {
            id: None,
            name: "Standard".to_owned(),
            picture: None,
        }];
        choices.extend(shaders.into_iter().map(|(name, id)| Choice {
            id: Some(id),
            name,
            picture: None,
        }));
        choices
    };
    let pick: Pick = Rc::new(move |workspace, id| {
        change_file(workspace, material, |file| file.shader = id);
    });
    let current = file.shader;
    let mut rows = slot(
        workspace,
        "shader",
        "Shader",
        Slot {
            picture: None,
            icon: IconName::FileCode,
            name: name.clone(),
            subtitle: String::new(),
            current,
            accepts: AssetKind::Shader,
            large: false,
            clearable: false,
            trailing: None,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    );
    if let Some(shader) = current {
        rows.push(row(
            "".into(),
            0,
            Button::new("edit-shader")
                .label("Edit shader")
                .icon(IconName::FileCode)
                .ghost()
                .xsmall()
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.open_shader(shader, name.clone().into(), window, cx);
                }))
                .into_any_element(),
        ));
    }
    for (param, kind) in params {
        let set = file
            .shader_values
            .iter()
            .find(|(name, _)| *name == param)
            .map(|(_, value)| *value);
        rows.extend(param_row(
            workspace,
            (material, on),
            param,
            kind,
            set,
            window,
            cx,
        ));
    }
    rows
}

/// Set or reset one of a material's shader values, keeping the list sorted.
fn set_param(file: &mut MaterialFile, name: &str, value: Option<ShaderValue>) {
    file.shader_values.retain(|(held, _)| held != name);
    if let Some(value) = value {
        let at = file
            .shader_values
            .partition_point(|(held, _)| held.as_str() < name);
        file.shader_values.insert(at, (name.to_owned(), value));
    }
}

/// One shader parameter: its value, set or the shader's default, and a way
/// back to the default when set.
fn param_row(
    workspace: &mut Workspace,
    (material, on): (AssetId, Sphere),
    name: String,
    kind: ParamKind,
    set: Option<ShaderValue>,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let label: SharedString = name.clone().into();
    let floats = |values: &[f32]| -> Vec<f32> { values.to_vec() };
    let current: Vec<f32> = match (kind, set) {
        (ParamKind::Float { .. }, Some(ShaderValue::Float(v))) => vec![v],
        (ParamKind::Float { default, .. }, _) => vec![default],
        (ParamKind::Vec2 { .. }, Some(ShaderValue::Vec2(v))) => floats(&v),
        (ParamKind::Vec2 { default }, _) => floats(&default),
        (ParamKind::Vec3 { .. }, Some(ShaderValue::Vec3(v))) => floats(&v),
        (ParamKind::Vec3 { default }, _) => floats(&default),
        (ParamKind::Vec4 { .. } | ParamKind::Color { .. }, Some(ShaderValue::Vec4(v))) => {
            floats(&v)
        }
        (ParamKind::Vec4 { default } | ParamKind::Color { default }, _) => floats(&default),
        (ParamKind::Texture { .. }, _) => Vec::new(),
    };
    let reset = set.is_some().then(|| {
        let name = name.clone();
        Button::new(SharedString::from(format!("reset:{name}")))
            .icon(IconName::Undo2)
            .ghost()
            .xsmall()
            .tooltip("Back to the shader's default")
            .on_click(cx.listener(move |this, _, _, cx| {
                change_file(this, material, |file| set_param(file, &name, None));
                cx.notify();
            }))
    });
    let value_of = move |values: &[f32]| -> ShaderValue {
        match values.len() {
            1 => ShaderValue::Float(values[0]),
            2 => ShaderValue::Vec2([values[0], values[1]]),
            3 => ShaderValue::Vec3([values[0], values[1], values[2]]),
            _ => ShaderValue::Vec4([values[0], values[1], values[2], values[3]]),
        }
    };
    let editor = match kind {
        ParamKind::Texture { .. } => {
            let held = match set {
                Some(ShaderValue::Texture(id)) => Some(id),
                _ => None,
            };
            let param = name.clone();
            let (shown, picture) = {
                let db = workspace.runtime.world.get_resource::<AssetDatabase>();
                let shown = held
                    .and_then(|id| Some(db.as_ref()?.get(id)?.name().to_owned()))
                    .unwrap_or_else(|| "Default".to_owned());
                let picture = held.and_then(|id| workspace.previews.asset(db.as_ref()?, id));
                (shown, picture)
            };
            let pick: Pick = Rc::new(move |workspace, id| {
                change_file(workspace, material, |file| {
                    set_param(file, &param, id.map(ShaderValue::Texture));
                });
            });
            return slot(
                workspace,
                &format!("param:{name}"),
                name.clone(),
                Slot {
                    picture,
                    icon: IconName::Image,
                    name: shown,
                    subtitle: String::new(),
                    current: held,
                    accepts: AssetKind::Texture,
                    large: false,
                    clearable: true,
                    trailing: None,
                },
                Box::new(textures),
                pick,
                window,
                cx,
            );
        }
        ParamKind::Float {
            range: Some([min, max]),
            ..
        } => {
            let param = name.clone();
            widgets::slider(
                &format!("param:{name}"),
                current[0],
                (min, max),
                false,
                "",
                move |workspace, reached| {
                    change_file(workspace, material, |file| {
                        set_param(file, &param, Some(ShaderValue::Float(reached)));
                    });
                },
                cx,
            )
        }
        _ => {
            let count = current.len();
            let swatch_of = matches!(kind, ParamKind::Color { .. }).then(|| {
                let (param, values) = (name.clone(), current.clone());
                super::picker::swatch(
                    workspace.inspector.colour.as_ref(),
                    &format!("{}:param:{name}", on.key()),
                    [current[0], current[1], current[2]],
                    super::picker::Space::Linear,
                    move |workspace, picked| {
                        let mut next = values.clone();
                        next[..3].copy_from_slice(&picked);
                        let value = value_of(&next);
                        change_file(workspace, material, |file| {
                            set_param(file, &param, Some(value));
                        });
                    },
                    cx,
                )
            });
            let fields: Vec<AnyElement> = (0..count)
                .map(|channel| {
                    let (param, values) = (name.clone(), current.clone());
                    widgets::number(
                        &format!("param:{name}:{channel}"),
                        current[channel],
                        0.01,
                        (f32::MIN, f32::MAX),
                        (count > 1).then(|| theme::axis(channel.min(2))),
                        move |workspace, reached| {
                            let mut next = values.clone();
                            next[channel] = reached;
                            let value = value_of(&next);
                            change_file(workspace, material, |file| {
                                set_param(file, &param, Some(value));
                            });
                        },
                        cx,
                    )
                })
                .collect();
            h_flex()
                .flex_1()
                .gap_1()
                .children(swatch_of)
                .children(fields)
                .into_any_element()
        }
    };
    vec![row(
        label,
        0,
        h_flex()
            .flex_1()
            .gap_1()
            .child(editor)
            .children(reset)
            .into_any_element(),
    )]
}
