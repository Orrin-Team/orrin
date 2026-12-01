//! Cmd+,: how this person likes Orrin, in every project — a dialog, as
//! Godot's Editor Settings and Unity's Preferences are, since it is visited
//! rarely and should hold no space while it is not.
//!
//! The fields are drawn from the settings' own serialised shape rather than by
//! hand: a switch for a flag, a field for a number or a word. An edit is
//! written back into `EditorState::settings` only if the whole struct still
//! reads, so nothing typed can leave the file unreadable; the session's settle
//! applies and keeps it as it does every other change. Appearance is not here
//! (the editor has one look) and neither are the keys, which want an editor of
//! their own.

use std::collections::HashMap;

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, ClickEvent, Context, Entity, FontWeight, InteractiveElement,
    IntoElement, MouseButton, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, px,
};
use serde_json::Value as Json;

use crate::theme;
use crate::workspace::Workspace;

const CATEGORIES: [(&str, &str, Option<&str>); 7] = [
    ("Viewport", "viewport", None),
    ("Saving", "saving", None),
    ("Display", "display", None),
    ("Scripting", "scripting", None),
    ("Blender", "blender", None),
    ("Agents", "agents", None),
    (
        "Startup",
        "startup",
        Some("These take effect the next time Orrin starts."),
    ),
];

#[derive(Default)]
pub struct SettingsDialog {
    category: usize,
    /// Text fields by their path, made the first time each is drawn.
    fields: HashMap<String, Entity<InputState>>,
}

pub fn render(
    workspace: &mut Workspace,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<AnyElement> {
    let json = serde_json::to_value(&workspace.session.state.settings).ok()?;
    let dialog = workspace.settings_dialog.as_mut()?;
    let (_, key, note) = CATEGORIES[dialog.category];
    let group = json.get(key).cloned().unwrap_or(Json::Null);

    let nav = v_flex()
        .h_full()
        .w(px(160.))
        .flex_none()
        .p_2()
        .gap_0p5()
        .border_r_1()
        .border_color(theme::hairline())
        .children(CATEGORIES.iter().enumerate().map(|(ix, (label, ..))| {
            let active = ix == dialog.category;
            div()
                .id(("settings-category", ix))
                .h(theme::ROW)
                .px_2()
                .flex()
                .items_center()
                .rounded(px(4.))
                .text_color(if active {
                    theme::text()
                } else {
                    theme::muted()
                })
                .when(active, |this| this.bg(theme::raised()))
                .when(!active, |this| this.hover(|this| this.bg(theme::raised())))
                .child(*label)
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    if let Some(dialog) = &mut this.settings_dialog {
                        dialog.category = ix;
                    }
                    cx.notify();
                }))
        }));

    let mut rows = Vec::new();
    if let Some(note) = note {
        rows.push(
            div()
                .pb_2()
                .text_color(theme::faint())
                .child(note)
                .into_any_element(),
        );
    }
    let mut fields = Fields {
        made: &mut dialog.fields,
        window,
    };
    collect_rows(
        &mut rows,
        &group,
        &mut vec![key.to_owned()],
        &mut fields,
        cx,
    );

    Some(
        div()
            .id("settings-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::rgba(0x0000_0080))
            .occlude()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| close(this, window, cx)),
            )
            .child(
                h_flex()
                    .id("settings")
                    .items_start()
                    .key_context("Settings")
                    .w(px(720.))
                    .h(px(460.))
                    .rounded(px(10.))
                    .bg(theme::popover())
                    .border_1()
                    .border_color(theme::hairline())
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_action(cx.listener(
                        |this, _: &crate::commands::CloseSettings, window, cx| {
                            close(this, window, cx);
                        },
                    ))
                    .child(nav)
                    .child(
                        div()
                            .id("settings-fields")
                            .flex_1()
                            .h_full()
                            .p_4()
                            .overflow_y_scroll()
                            .child(v_flex().gap_1().children(rows)),
                    ),
            )
            .into_any_element(),
    )
}

pub fn open(workspace: &mut Workspace, cx: &mut Context<Workspace>) {
    workspace.settings_dialog = Some(SettingsDialog::default());
    cx.notify();
}

fn close(workspace: &mut Workspace, window: &mut Window, cx: &mut Context<Workspace>) {
    if workspace.settings_dialog.take().is_some() {
        workspace.focus_root(window, cx);
        cx.notify();
    }
}

/// The dialog's text fields, and the window to make a new one in.
struct Fields<'a> {
    made: &'a mut HashMap<String, Entity<InputState>>,
    window: &'a mut Window,
}

fn collect_rows(
    rows: &mut Vec<AnyElement>,
    value: &Json,
    path: &mut Vec<String>,
    fields: &mut Fields,
    cx: &mut Context<Workspace>,
) {
    let Json::Object(members) = value else {
        return;
    };
    for (name, member) in members {
        path.push(name.clone());
        match member {
            Json::Object(_) => {
                rows.push(
                    div()
                        .pt_2()
                        .text_color(theme::muted())
                        .font_weight(FontWeight::MEDIUM)
                        .child(pretty(name))
                        .into_any_element(),
                );
                collect_rows(rows, member, path, fields, cx);
            }
            _ => rows.push(row(pretty(name), editor(member, path.clone(), fields, cx))),
        }
        path.pop();
    }
}

fn row(label: SharedString, editor: AnyElement) -> AnyElement {
    h_flex()
        .h(px(28.))
        .gap_3()
        .items_center()
        .child(
            div()
                .w(px(200.))
                .flex_none()
                .truncate()
                .text_color(theme::muted())
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(editor))
        .into_any_element()
}

fn editor(
    value: &Json,
    path: Vec<String>,
    fields: &mut Fields,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    match value {
        Json::Bool(on) => {
            let on = *on;
            div()
                .id(SharedString::from(path.join(".")))
                .w(px(30.))
                .h(px(18.))
                .p(px(2.))
                .rounded(px(9.))
                .bg(if on {
                    theme::accent()
                } else {
                    theme::pressed()
                })
                .flex()
                .when(on, |this| this.justify_end())
                .child(div().size(px(14.)).rounded(px(7.)).bg(theme::text()))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    write(this, &path, Json::Bool(!on));
                    cx.notify();
                }))
                .into_any_element()
        }
        Json::Number(_) | Json::String(_) | Json::Null => text_field(value, path, fields, cx),
        Json::Array(items) => div()
            .text_color(theme::faint())
            .child(format!("{} entries", items.len()))
            .into_any_element(),
        Json::Object(_) => div().into_any_element(),
    }
}

fn text_field(
    value: &Json,
    path: Vec<String>,
    fields: &mut Fields,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let key = path.join(".");
    if let Some(field) = fields.made.get(&key) {
        return Input::new(field).small().into_any_element();
    }
    let shown = match value {
        Json::String(text) => text.clone(),
        Json::Null => String::new(),
        other => other.to_string(),
    };
    let was_number = value.is_number();
    let window = &mut *fields.window;
    let field = cx.new(|cx| {
        InputState::new(window, cx)
            .default_value(shown)
            .placeholder("Default")
    });
    cx.subscribe(
        &field,
        move |this: &mut Workspace, field, event: &InputEvent, cx| {
            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                return;
            }
            let typed = field.read(cx).value().trim().to_owned();
            let value = if typed.is_empty() {
                Json::Null
            } else if was_number {
                match typed.parse::<serde_json::Number>() {
                    Ok(number) => Json::Number(number),
                    Err(_) => return,
                }
            } else {
                typed
                    .parse::<serde_json::Number>()
                    .map(Json::Number)
                    .unwrap_or(Json::String(typed))
            };
            write(this, &path, value);
            cx.notify();
        },
    )
    .detach();
    fields.made.insert(key, field.clone());
    Input::new(&field).small().into_any_element()
}

/// Write `value` at `path` into the settings, if the whole still reads.
fn write(workspace: &mut Workspace, path: &[String], value: Json) {
    let settings = &mut workspace.session.state.settings;
    let Ok(mut json) = serde_json::to_value(&*settings) else {
        return;
    };
    let mut at = &mut json;
    for step in path {
        let Some(next) = at.get_mut(step) else {
            return;
        };
        at = next;
    }
    *at = value;
    if let Ok(read) = serde_json::from_value(json) {
        *settings = read;
    }
}

fn pretty(name: &str) -> SharedString {
    let spaced = name.replace('_', " ");
    let mut chars = spaced.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()).into(),
        None => SharedString::default(),
    }
}
