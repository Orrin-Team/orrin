//! A surface shader's text, edited in place under the viewport, as Godot
//! edits a shader in its bottom panel, with the last save's errors at their
//! lines beneath it.
//!
//! The rules are the egui Shader tab's (`editor::panels::shader`): the text is
//! the tab's until it is saved, a save writes the file through
//! `AssetDatabase::write_shader`, which queues the import, and the errors
//! describe the last save rather than the screen, which the list says once the
//! text has moved on. Cmd+S saves the shader rather than the scene while the
//! code has the keys.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Editor, EditorState};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, Context, Entity, InteractiveElement, IntoElement, ParentElement,
    SharedString, Styled, Window, div, px,
};
use orrin_core::asset_db::AssetDatabase;
use orrin_registry::AssetId;

use crate::theme;
use crate::workspace::Workspace;

pub struct ShaderDoc {
    id: AssetId,
    name: SharedString,
    editor: Entity<EditorState>,
    /// The text as last saved, which the errors describe.
    saved: String,
}

/// Open shader `id` from the asset database, replacing any open one.
pub fn open(
    workspace: &mut Workspace,
    id: AssetId,
    name: SharedString,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) {
    let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
        return;
    };
    let text = match db.shader_source(id) {
        Ok(text) => text,
        Err(error) => {
            tracing::error!("{error}");
            return;
        }
    };
    drop(db);
    let initial = text.clone();
    let editor = cx.new(|cx| EditorState::new(window, cx).default_value(initial));
    workspace.shader = Some(ShaderDoc {
        id,
        name,
        editor,
        saved: text,
    });
    cx.notify();
}

/// Write the open shader to its file, which queues its import.
pub fn save(workspace: &mut Workspace, cx: &mut Context<Workspace>) {
    let Some(doc) = &mut workspace.shader else {
        return;
    };
    let text = doc.editor.read(cx).value().to_string();
    let Some(mut db) = workspace.runtime.world.get_resource_mut::<AssetDatabase>() else {
        return;
    };
    match db.write_shader(doc.id, &text) {
        Ok(()) => doc.saved = text,
        Err(error) => tracing::error!("{error}"),
    }
    cx.notify();
}

pub fn render(workspace: &Workspace, tabs: AnyElement, cx: &mut Context<Workspace>) -> AnyElement {
    let header = h_flex()
        .h(px(34.))
        .flex_none()
        .px_3()
        .gap_3()
        .items_center();
    let Some(doc) = &workspace.shader else {
        return v_flex()
            .size_full()
            .child(header.child(div().flex_1().child(tabs)))
            .child(
                div()
                    .px_3()
                    .text_color(theme::faint())
                    .child("Double-click a shader in Assets to edit it here"),
            )
            .into_any_element();
    };
    let dirty = doc.editor.read(cx).value().as_ref() != doc.saved.as_str();
    let errors: Vec<(Option<u32>, String)> = workspace
        .runtime
        .world
        .get_resource::<AssetDatabase>()
        .map(|db| {
            db.shader_errors(doc.id)
                .iter()
                .map(|error| (error.line, error.message.clone()))
                .collect()
        })
        .unwrap_or_default();
    let status: (gpui_kit::Hsla, String) = if dirty {
        (theme::muted(), "Unsaved".to_owned())
    } else if errors.is_empty() {
        (theme::success(), "Compiled".to_owned())
    } else {
        (
            theme::danger(),
            format!(
                "{} error{}",
                errors.len(),
                if errors.len() == 1 { "" } else { "s" }
            ),
        )
    };

    let header = header
        .child(div().flex_1().child(tabs))
        .child(div().text_color(theme::text()).child(doc.name.clone()))
        .child(
            h_flex()
                .gap_1p5()
                .items_center()
                .text_color(theme::muted())
                .child(div().size(px(6.)).rounded_full().bg(status.0))
                .child(status.1),
        )
        .child(
            Button::new("save-shader")
                .label("Save")
                .ghost()
                .xsmall()
                .on_click(cx.listener(|this, _, _, cx| save(this, cx))),
        );

    let list = v_flex()
        .px_3()
        .pb_2()
        .when(dirty && !errors.is_empty(), |this| {
            this.child(
                div()
                    .text_color(theme::faint())
                    .child("From the last save; the text has changed since"),
            )
        })
        .children(errors.into_iter().map(|(line, message)| {
            h_flex()
                .gap_2()
                .child(
                    div()
                        .w(px(52.))
                        .flex_none()
                        .font_family(theme::MONO)
                        .text_size(px(11.))
                        .text_color(theme::faint())
                        .child(line.map_or_else(String::new, |line| format!("line {line}"))),
                )
                .child(
                    div()
                        .flex_1()
                        .text_color(theme::danger())
                        .child(SharedString::from(message)),
                )
        }));

    v_flex()
        .id("shader-editor")
        .key_context("ShaderEditor")
        .size_full()
        .on_action(cx.listener(|this, _: &crate::commands::SaveShader, _, cx| save(this, cx)))
        .child(header)
        .child(
            div()
                .flex_1()
                .min_h_0()
                .px_2()
                .child(Editor::new(&doc.editor).h_full()),
        )
        .child(list)
        .into_any_element()
}
