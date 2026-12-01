//! An animator's layers as clips to choose and a moment to stand at. The
//! generic rows could show a layer's clip only as a string, which says nothing
//! of what its asset carries, so this reads the asset's clip list and offers
//! it, and scrubs the time across the clip's length: in edit mode that time is
//! the pose the viewport draws, so dragging it is how a pose is looked at.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Sizable, h_flex};
use gpui_kit::{
    AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};
use orrin_core::scene::animation::AnimationLibrary;
use orrin_core::scene::registry::ANIMATOR;
use orrin_core::scene::{Animator, AnimatorLayer, MeshHandle};
use orrin_registry::{AssetId, Reflect as _, Resolve as _, Value};

use super::material::{Choice, Pick, Slot, slot};
use super::widgets::{check, number, slider};
use super::{hinted, row};
use crate::workspace::Workspace;

pub(super) fn drawn_here(id: &orrin_registry::ComponentId) -> bool {
    *id == ANIMATOR
}

fn post(workspace: &mut Workspace, entity: orrin_ecs::Entity, animator: Animator) {
    super::all(&mut workspace.session.state, |state| {
        state.edit(entity, ANIMATOR, animator.to_value())
    });
}

/// The mesh asset `entity` draws, which a new layer plays its clips from.
fn own_mesh(world: &orrin_ecs::World, entity: orrin_ecs::Entity) -> Option<AssetId> {
    let handle = *world.get::<MeshHandle>(entity)?;
    match handle.to_value(world)? {
        Value::Asset(id) => Some(id),
        _ => None,
    }
}

/// Each clip `source` carries, by name, with its length.
fn clips_of(world: &orrin_ecs::World, source: AssetId) -> Vec<(String, f32)> {
    world
        .get_resource::<AnimationLibrary>()
        .map(|library| {
            library
                .clips(source)
                .iter()
                .map(|clip| (clip.name.clone(), clip.duration))
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    let animator = workspace.runtime.world.get::<Animator>(entity)?.clone();
    let own = own_mesh(&workspace.runtime.world, entity);
    let mut rows = graph_rows(workspace, entity, &animator, window, cx);
    let flagged = animator.clone();
    rows.push(super::hinted(
        "Root motion",
        "The skeleton's root carries the entity: its travel and turn move this transform, \
         and the mesh stays on it",
        check(
            "animator-root-motion",
            animator.root_motion,
            move |workspace, on| {
                post(
                    workspace,
                    entity,
                    Animator {
                        root_motion: on,
                        ..flagged.clone()
                    },
                );
            },
            cx,
        ),
    ));
    if !animator.graph.is_nil() {
        rows.push(
            div()
                .text_color(crate::theme::faint())
                .text_size(gpui_kit::px(11.))
                .child("The graph plays in place of the layers below.")
                .into_any_element(),
        );
    }

    for (index, layer) in animator.layers.iter().enumerate() {
        let clips = clips_of(&workspace.runtime.world, layer.source);
        let duration = clips
            .iter()
            .find(|(name, _)| *name == layer.clip)
            .map(|(_, duration)| *duration);
        let edit = {
            let animator = animator.clone();
            move |change: Rc<dyn Fn(&mut AnimatorLayer)>| {
                let mut next = animator.clone();
                change(&mut next.layers[index]);
                next
            }
        };
        let set = {
            let edit = edit.clone();
            move |change: fn(&mut AnimatorLayer, f32)| {
                let edit = edit.clone();
                move |workspace: &mut Workspace, value: f32| {
                    let next = edit(Rc::new(move |layer: &mut AnimatorLayer| {
                        change(layer, value)
                    }));
                    post(workspace, entity, next);
                }
            }
        };

        let remove = {
            let animator = animator.clone();
            Button::new(SharedString::from(format!("animator-remove-{index}")))
                .icon(IconName::Close)
                .ghost()
                .xsmall()
                .tooltip("Remove this layer")
                .on_click(cx.listener(move |this, _, _, cx| {
                    let mut next = animator.clone();
                    next.layers.remove(index);
                    post(this, entity, next);
                    cx.notify();
                }))
        };
        rows.push(row(
            SharedString::from(format!("Layer {}", index + 1)),
            0,
            h_flex()
                .w_full()
                .justify_end()
                .child(remove)
                .into_any_element(),
        ));

        rows.extend(source_rows(
            workspace,
            entity,
            index,
            layer.source,
            &animator,
            window,
            cx,
        ));

        let shown = if layer.clip.is_empty() {
            "No clip".to_owned()
        } else if duration.is_none() {
            format!("{} (missing)", layer.clip)
        } else {
            layer.clip.clone()
        };
        let picker = {
            let edit = edit.clone();
            let weak = cx.entity().downgrade();
            let current = layer.clip.clone();
            Button::new(SharedString::from(format!("animator-clip-{index}")))
                .label(shown)
                .xsmall()
                .w_full()
                .dropdown_caret(true)
                .dropdown_menu(move |mut menu, _, _| {
                    for (name, _) in &clips {
                        let (edit, weak, name) = (edit.clone(), weak.clone(), name.clone());
                        menu = menu.item(
                            PopupMenuItem::new(SharedString::from(name.clone()))
                                .checked(name == current)
                                .on_click(move |_, _, cx| {
                                    let name = name.clone();
                                    let next = edit(Rc::new(move |layer: &mut AnimatorLayer| {
                                        layer.clip = name.clone();
                                        layer.time = 0.0;
                                    }));
                                    let _ = weak.update(cx, |this, cx| {
                                        post(this, entity, next);
                                        cx.notify();
                                    });
                                }),
                        );
                    }
                    menu
                })
                .into_any_element()
        };
        rows.push(hinted(
            "Clip",
            "Which of the asset's clips this layer plays",
            picker,
        ));

        rows.push(hinted(
            "Time",
            "Seconds into the clip. The game advances it; in edit mode the viewport shows this \
             moment",
            match duration {
                Some(duration) if duration > 0.0 => slider(
                    &format!("animator-time-{index}"),
                    layer.time,
                    (0.0, duration),
                    false,
                    " s",
                    set(|layer, value| layer.time = value),
                    cx,
                ),
                _ => number(
                    &format!("animator-time-{index}"),
                    layer.time,
                    0.01,
                    (0.0, f32::MAX),
                    None,
                    set(|layer, value| layer.time = value),
                    cx,
                ),
            },
        ));
        rows.push(hinted(
            "Weight",
            "How much of the pose this layer is. Layers are averaged by weight, and the rest \
             pose makes up what they leave",
            slider(
                &format!("animator-weight-{index}"),
                layer.weight,
                (0.0, 1.0),
                false,
                "",
                set(|layer, value| layer.weight = value),
                cx,
            ),
        ));
        rows.push(hinted(
            "Speed",
            "A multiple of the clip's own pace",
            number(
                &format!("animator-speed-{index}"),
                layer.speed,
                0.01,
                (-10.0, 10.0),
                None,
                set(|layer, value| layer.speed = value),
                cx,
            ),
        ));
        rows.push(row(
            "Loop".into(),
            0,
            check(
                &format!("animator-loop-{index}"),
                layer.looping,
                {
                    let edit = edit.clone();
                    move |workspace, on| {
                        let next =
                            edit(Rc::new(move |layer: &mut AnimatorLayer| layer.looping = on));
                        post(workspace, entity, next);
                    }
                },
                cx,
            ),
        ));
    }

    let add = {
        let animator = animator.clone();
        let first = own.and_then(|own| {
            clips_of(&workspace.runtime.world, own)
                .into_iter()
                .next()
                .map(|(clip, _)| (own, clip))
        });
        Button::new("animator-add")
            .label("Add layer")
            .icon(IconName::Plus)
            .xsmall()
            .on_click(cx.listener(move |this, _, _, cx| {
                let mut next = animator.clone();
                let (source, clip) = first
                    .clone()
                    .unwrap_or((own.unwrap_or(AssetId::NIL), String::new()));
                next.layers.push(AnimatorLayer {
                    source,
                    clip,
                    weight: if next.layers.is_empty() { 1.0 } else { 0.0 },
                    ..AnimatorLayer::default()
                });
                post(this, entity, next);
                cx.notify();
            }))
    };
    rows.push(div().w_full().child(add).into_any_element());
    Some(rows)
}

/// The animation graph the animator runs, if any: a slot listing the
/// project's graphs, and beside it a button that opens it on the canvas.
fn graph_rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    animator: &Animator,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let current = (!animator.graph.is_nil()).then_some(animator.graph);
    let graphs: Vec<(String, AssetId)> = {
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        let mut graphs: Vec<(String, AssetId)> = db
            .iter()
            .flat_map(|db| db.iter())
            .filter(|entry| entry.kind == AssetKind::AnimGraph)
            .map(|entry| (entry.path.clone(), entry.id))
            .collect();
        graphs.sort();
        graphs
    };
    let name = current.map_or_else(
        || "No graph: plays its layers".to_owned(),
        |id| super::asset_label(&workspace.runtime.world, id),
    );
    let open = current.map(|id| {
        let title: SharedString = name.rsplit('/').next().unwrap_or(&name).to_owned().into();
        Button::new("animator-graph-open")
            .icon(IconName::Workflow)
            .ghost()
            .xsmall()
            .tooltip("Edit the graph")
            .on_click(cx.listener(move |this, _, window, cx| {
                this.open_graph(id, title.clone(), window, cx);
            }))
            .into_any_element()
    });
    let choices = move |_: &mut Workspace| -> Vec<Choice> {
        graphs
            .into_iter()
            .map(|(name, id)| Choice {
                id: Some(id),
                name,
                picture: None,
            })
            .collect()
    };
    let animator = animator.clone();
    let pick: Pick = Rc::new(move |workspace, id| {
        let mut next = animator.clone();
        next.graph = id.unwrap_or(AssetId::NIL);
        post(workspace, entity, next);
    });
    slot(
        workspace,
        "animator-graph",
        "Graph",
        Slot {
            picture: None,
            icon: IconName::Workflow,
            name,
            subtitle: String::new(),
            current,
            accepts: AssetKind::AnimGraph,
            large: false,
            clearable: true,
            trailing: open,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    )
}

/// The asset a layer's clips come from: a slot listing the project's meshes,
/// which takes one dropped from the asset browser. Changing it keeps the clip
/// name, so a library with the same clip names swaps in place.
#[allow(clippy::too_many_arguments)]
fn source_rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    index: usize,
    source: AssetId,
    animator: &Animator,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let current = (!source.is_nil()).then_some(source);
    let meshes: Vec<(String, AssetId)> = {
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        let mut meshes: Vec<(String, AssetId)> = db
            .iter()
            .flat_map(|db| db.iter())
            .filter(|entry| entry.kind == AssetKind::Mesh)
            .map(|entry| (entry.path.clone(), entry.id))
            .collect();
        meshes.sort();
        meshes
    };
    let name = current.map_or_else(
        || "No asset".to_owned(),
        |id| super::asset_label(&workspace.runtime.world, id),
    );
    let choices = move |_: &mut Workspace| -> Vec<Choice> {
        meshes
            .into_iter()
            .map(|(name, id)| Choice {
                id: Some(id),
                name,
                picture: None,
            })
            .collect()
    };
    let animator = animator.clone();
    let pick: Pick = Rc::new(move |workspace, id| {
        let mut next = animator.clone();
        next.layers[index].source = id.unwrap_or(AssetId::NIL);
        post(workspace, entity, next);
    });
    slot(
        workspace,
        &format!("animator-source-{index}"),
        "Clips from",
        Slot {
            picture: None,
            icon: IconName::Box,
            name,
            subtitle: String::new(),
            current,
            accepts: AssetKind::Mesh,
            large: false,
            clearable: false,
            trailing: None,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    )
}
