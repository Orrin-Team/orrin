//! A mesh's clip events, on its asset page under the import settings: each
//! clip the file carries, and the events marked on it, as Unity lists them
//! on a model's Animation tab.
//!
//! An event is written to the mesh's sidecar when a field is left or Enter is
//! pressed, through `AssetDatabase::set_clip_events`, which keeps the list
//! sorted by clip and time and imports nothing. The fields are rebuilt after
//! every write, since a time edited past its neighbour moves the row.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::{
    AnyElement, AppContext, Context, Entity, FontWeight, IntoElement, ParentElement, SharedString,
    Styled, Window, div, px,
};
use orrin_core::asset_db::AssetDatabase;
use orrin_core::scene::animation::{AnimationLibrary, ClipEvent};
use orrin_registry::AssetId;

use crate::theme;
use crate::workspace::Workspace;

/// The name and time fields of each event of the asset shown, by its place in
/// the sidecar's list.
pub struct Fields {
    asset: AssetId,
    rows: Vec<(Entity<InputState>, Entity<InputState>)>,
}

/// The section, or nothing for a mesh with no clips and no events.
pub fn render(
    workspace: &mut Workspace,
    id: AssetId,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let world = &workspace.runtime.world;
    let mut clips: Vec<(String, Option<f32>)> = world
        .get_resource::<AnimationLibrary>()
        .map(|library| {
            library
                .clips(id)
                .iter()
                .map(|clip| (clip.name.clone(), Some(clip.duration)))
                .collect()
        })
        .unwrap_or_default();
    let events = world
        .get_resource::<AssetDatabase>()
        .map(|db| db.clip_events(id).to_vec())
        .unwrap_or_default();
    // An event on a clip the file no longer has is listed under that name, so
    // it can be moved or removed rather than kept unseen.
    for event in &events {
        if !clips.iter().any(|(clip, _)| *clip == event.clip) {
            clips.push((event.clip.clone(), None));
        }
    }
    if clips.is_empty() {
        return None;
    }

    let stale = workspace
        .clip_event_fields
        .as_ref()
        .is_none_or(|fields| fields.asset != id || fields.rows.len() != events.len());
    if stale {
        let rows = events
            .iter()
            .enumerate()
            .map(|(index, event)| {
                (
                    field(id, index, Edit::Name, event.name.clone(), window, cx),
                    field(id, index, Edit::Time, format!("{}", event.time), window, cx),
                )
            })
            .collect();
        workspace.clip_event_fields = Some(Fields { asset: id, rows });
    }
    let rows = workspace
        .clip_event_fields
        .as_ref()
        .map(|fields| fields.rows.clone())
        .unwrap_or_default();

    let mut section = v_flex().child(
        div()
            .px_3()
            .pt_3()
            .pb_1()
            .border_t_1()
            .border_color(theme::hairline())
            .text_color(theme::muted())
            .font_weight(FontWeight::MEDIUM)
            .child("Clip events"),
    );
    for (clip, duration) in clips {
        let length = match duration {
            Some(duration) => format!("{duration:.2} s"),
            None => "not in this file".to_owned(),
        };
        let added = clip.clone();
        section = section.child(
            h_flex()
                .px_3()
                .pt_1p5()
                .gap_2()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_color(theme::text())
                        .child(SharedString::from(clip.clone())),
                )
                .child(
                    div()
                        .text_color(theme::faint())
                        .child(SharedString::from(length)),
                )
                .child(
                    Button::new(SharedString::from(format!("clip-event-add:{clip}")))
                        .icon(gpui_kit::assets::IconName::Plus)
                        .ghost()
                        .xsmall()
                        .tooltip("Mark an event on this clip")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            change(this, id, |events| {
                                events.push(ClipEvent {
                                    clip: added.clone(),
                                    time: 0.0,
                                    name: "event".to_owned(),
                                });
                            });
                            cx.notify();
                        })),
                ),
        );
        for (index, event) in events.iter().enumerate() {
            if event.clip != clip {
                continue;
            }
            let Some((name, time)) = rows.get(index) else {
                continue;
            };
            section = section.child(
                h_flex()
                    .pl_5()
                    .pr_3()
                    .pt_1()
                    .gap_1()
                    .child(div().flex_1().min_w_0().child(Input::new(name).xsmall()))
                    .child(
                        div()
                            .w(px(64.))
                            .child(Input::new(time).xsmall().suffix(div().child("s"))),
                    )
                    .child(
                        Button::new(SharedString::from(format!("clip-event-remove:{index}")))
                            .icon(gpui_kit::assets::IconName::Close)
                            .ghost()
                            .xsmall()
                            .tooltip("Remove this event")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                change(this, id, |events| {
                                    if index < events.len() {
                                        events.remove(index);
                                    }
                                });
                                cx.notify();
                            })),
                    ),
            );
        }
    }
    Some(section.pb_2().into_any_element())
}

#[derive(Clone, Copy)]
enum Edit {
    Name,
    Time,
}

/// One event's field, written back when it is left or Enter is pressed.
fn field(
    id: AssetId,
    index: usize,
    edit: Edit,
    value: String,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Entity<InputState> {
    let field = cx.new(|cx| InputState::new(window, cx).default_value(value));
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let typed = field.read(cx).value().trim().to_owned();
            change(this, id, |events| {
                let Some(event) = events.get_mut(index) else {
                    return;
                };
                match edit {
                    Edit::Name if !typed.is_empty() => event.name = typed,
                    Edit::Time => {
                        if let Ok(time) = typed.parse::<f32>()
                            && time.is_finite()
                        {
                            event.time = time.max(0.0);
                        }
                    }
                    Edit::Name => {}
                }
            });
            cx.notify();
        },
    )
    .detach();
    field
}

/// Apply `edit` to `id`'s events and write them, if that changed anything.
fn change(workspace: &mut Workspace, id: AssetId, edit: impl FnOnce(&mut Vec<ClipEvent>)) {
    let Some(mut db) = workspace.runtime.world.get_resource_mut::<AssetDatabase>() else {
        return;
    };
    let before = db.clip_events(id).to_vec();
    let mut events = before.clone();
    edit(&mut events);
    if events == before {
        return;
    }
    if let Err(error) = db.set_clip_events(id, events) {
        tracing::error!("{error}");
    }
    drop(db);
    workspace.clip_event_fields = None;
}
