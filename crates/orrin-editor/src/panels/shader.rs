//! A surface shader's text, edited in place under the viewport, as Godot
//! edits a shader in its bottom panel, with the last save's errors at their
//! lines beneath it and, beside the code, the shader on the renderer's own
//! material sphere and the parameters it declares.
//!
//! The sphere is `material_preview`'s, drawn by the frame through the shader's
//! twin, so a save shows its result without leaving the panel. It is drawn on
//! a material that uses the shader — the first, or the one picked — else on
//! the database's own material at the shader's defaults. The renderer keeps the
//! picture on the GPU; the frame reads it back at most twice a second, and at
//! once after a drag or a change of material, which is what a 320² image
//! costs to show in GPUI.
//!
//! The last save's errors are Godot's: each is underlined at its line in the
//! code, and a click on one in the list puts the cursor there.
//!
//! The text is the tab's until it is saved; a save writes the file through
//! `AssetDatabase::write_shader`, which queues the import, and the errors
//! describe the last save rather than the screen, which the list says once the
//! text has moved on. Cmd+S saves the shader rather than the scene while the
//! code has the keys.

use gpui_kit::base::input::{Diagnostic, DiagnosticSeverity};
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Editor, EditorState, Position};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_kit::component::{Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, Context, Entity, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, ParentElement, SharedString, StatefulInteractiveElement,
    Styled, Window, div, px,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};
use orrin_core::gfx::surface::ParamKind;
use orrin_core::gfx::vulkan::material_preview::{self, Orbit, Subject, Viewer};
use orrin_registry::AssetId;

use crate::theme;
use crate::workspace::Workspace;

pub struct ShaderDoc {
    id: AssetId,
    name: SharedString,
    editor: Entity<EditorState>,
    /// The text as last saved, which the errors describe.
    saved: String,
    /// Which material the sphere is drawn as: `None` for the shader's
    /// defaults, else a material that uses it.
    on: Option<Option<AssetId>>,
    pub(crate) orbit: Orbit,
    /// Where a drag on the sphere last was.
    dragging: Option<gpui_kit::Point<gpui_kit::Pixels>>,
    /// The material the panel chose to draw the sphere as, `None` for the
    /// shader's defaults; the frame looks its handle up again each time,
    /// because a handle is handed out pending and bound by a later update.
    chosen: Option<AssetId>,
    /// What the frame asks the renderer to draw.
    pub(crate) subject: Option<Subject>,
    pub(crate) picture: Option<std::sync::Arc<gpui_kit::RenderImage>>,
    /// When the picture was last read, and a read wanted sooner.
    pub(crate) read_at: Option<std::time::Instant>,
    pub(crate) read_now: bool,
    /// The errors the code is marked with, so it is marked again only when
    /// they change.
    marked: Vec<(Option<u32>, String)>,
}

impl ShaderDoc {
    /// What the sphere is drawn as this frame.
    pub fn resolve(&mut self, world: &orrin_ecs::World) {
        let Some(mut db) = world.get_resource_mut::<AssetDatabase>() else {
            self.subject = None;
            return;
        };
        let material = match self.chosen {
            Some(material) => db.material(material).ok(),
            None => db.shader_preview_material(self.id).ok(),
        };
        let subject = material.map(|material| Subject {
            material,
            orbit: self.orbit,
        });
        if subject != self.subject {
            self.read_now = true;
        }
        self.subject = subject;
    }

    /// Read the sphere back if it is due, as a GPUI image.
    pub fn refresh_picture(
        &mut self,
        renderer: &mut orrin_core::gfx::vulkan::VulkanRenderer,
    ) -> bool {
        let due = self.read_now
            || self
                .read_at
                .is_none_or(|at| at.elapsed() >= std::time::Duration::from_millis(500));
        if self.subject.is_none() || !due {
            return false;
        }
        let Some(mut rgba) = renderer.read_material_preview(Viewer::Shader) else {
            return false;
        };
        self.read_now = false;
        self.read_at = Some(std::time::Instant::now());
        // GPUI draws BGRA.
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
        let side = material_preview::SIZE;
        let Some(buffer) = image::RgbaImage::from_raw(side, side, rgba) else {
            return false;
        };
        self.picture = Some(std::sync::Arc::new(gpui_kit::RenderImage::new(vec![
            image::Frame::new(buffer),
        ])));
        true
    }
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
        on: None,
        chosen: None,
        orbit: Orbit::default(),
        dragging: None,
        subject: None,
        picture: None,
        read_at: None,
        read_now: true,
        marked: Vec::new(),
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

/// Underline each error at its line, as Godot marks a shader's errors.
fn mark(
    editor: &Entity<EditorState>,
    errors: &[(Option<u32>, String)],
    cx: &mut Context<Workspace>,
) {
    editor.update(cx, |editor, cx| {
        let text = editor.value().to_string();
        let Some(set) = editor.diagnostics_mut() else {
            return;
        };
        set.clear();
        for (line, message) in errors {
            let Some(line) = line.map(|line| line.saturating_sub(1)) else {
                continue;
            };
            let length = text.lines().nth(line as usize).map_or(0, |row| row.len()) as u32;
            set.push(
                Diagnostic::new(
                    Position::new(line, 0)..Position::new(line, length.max(1)),
                    message.clone(),
                )
                .with_severity(DiagnosticSeverity::Error),
            );
        }
        cx.notify();
    });
}

/// The project's materials that draw through shader `id`.
fn users(db: &AssetDatabase, id: AssetId) -> Vec<(AssetId, String)> {
    db.iter()
        .filter(|entry| entry.kind == AssetKind::Material)
        .filter(|entry| {
            db.material_file(entry.id)
                .is_some_and(|file| file.shader == Some(id))
        })
        .map(|entry| (entry.id, entry.name().to_owned()))
        .collect()
}

/// A parameter's type and default, as a line.
fn describe(kind: &ParamKind) -> String {
    let list = |values: &[f32]| {
        let values: Vec<String> = values.iter().map(f32::to_string).collect();
        format!("({})", values.join(", "))
    };
    let default = match kind {
        ParamKind::Float { default, .. } => default.to_string(),
        ParamKind::Vec2 { default } => list(default),
        ParamKind::Vec3 { default } => list(default),
        ParamKind::Vec4 { default } | ParamKind::Color { default } => list(default),
        ParamKind::Texture { default, .. } => format!("{default:?}").to_lowercase(),
    };
    format!("{} = {default}", kind.type_name())
}

/// The sphere, the material it is drawn as and the shader's parameters.
fn side(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let Some(doc) = &workspace.shader else {
        return div().into_any_element();
    };
    let (id, on) = (doc.id, doc.on);
    let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
        return div().into_any_element();
    };
    let users = users(&db, id);
    let chosen = match on {
        Some(Some(material)) if users.iter().any(|(m, _)| *m == material) => Some(material),
        Some(_) => None,
        None => users.first().map(|(material, _)| *material),
    };
    let params: Vec<(String, String, Option<[f32; 4]>)> = db
        .shader_params(id)
        .map(|table| {
            table
                .params
                .iter()
                .map(|param| {
                    let swatch = match param.kind {
                        ParamKind::Color { default } => Some(default),
                        _ => None,
                    };
                    (param.name.clone(), describe(&param.kind), swatch)
                })
                .collect()
        })
        .unwrap_or_default();
    let compiled = db.shader_params(id).is_some();
    drop(db);
    if let Some(doc) = &mut workspace.shader {
        doc.chosen = chosen;
    }
    let picture = workspace
        .shader
        .as_ref()
        .and_then(|doc| doc.picture.clone());

    let shown = chosen
        .and_then(|material| users.iter().find(|(m, _)| *m == material))
        .map_or("The shader's defaults".to_owned(), |(_, name)| name.clone());
    let weak = cx.entity().downgrade();
    let picker = Button::new("preview-on")
        .label(shown)
        .ghost()
        .xsmall()
        .dropdown_caret(true)
        .dropdown_menu(move |mut menu, _, _| {
            let pick = |label: String, on: Option<AssetId>| {
                let weak = weak.clone();
                PopupMenuItem::new(label).on_click(move |_, _, cx| {
                    let _ = weak.update(cx, |this, cx| {
                        if let Some(doc) = &mut this.shader {
                            doc.on = Some(on);
                        }
                        cx.notify();
                    });
                })
            };
            menu = menu.item(pick("The shader's defaults".to_owned(), None));
            for (material, name) in &users {
                menu = menu.item(pick(name.clone(), Some(*material)));
            }
            menu
        });

    let sphere = div()
        .id("shader-sphere")
        .size(px(SPHERE))
        .flex_none()
        .rounded(px(6.))
        .bg(theme::chrome())
        .cursor_grab()
        .overflow_hidden()
        .map(|this| match picture {
            Some(picture) => this.child(gpui_kit::img(picture).size_full()),
            None => this.flex().items_center().justify_center().child(
                div()
                    .text_size(px(11.))
                    .text_color(theme::faint())
                    .child("Drawing…"),
            ),
        })
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, event: &MouseDownEvent, _, _| {
                if let Some(doc) = &mut this.shader {
                    doc.dragging = Some(event.position);
                }
            }),
        )
        .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
            let Some(doc) = &mut this.shader else {
                return;
            };
            let (Some(from), true) = (
                doc.dragging,
                event.pressed_button == Some(MouseButton::Left),
            ) else {
                doc.dragging = None;
                return;
            };
            let delta = event.position - from;
            doc.dragging = Some(event.position);
            doc.orbit = doc.orbit.dragged([f32::from(delta.x), f32::from(delta.y)]);
            doc.read_now = true;
            cx.notify();
        }));

    v_flex()
        .id("shader-side")
        .w(px(SIDE))
        .flex_none()
        .h_full()
        .overflow_y_scroll()
        .border_l_1()
        .border_color(theme::hairline())
        .p_2()
        .gap_2()
        .items_center()
        .child(sphere)
        .child(picker)
        .child(
            v_flex()
                .w_full()
                .gap_0p5()
                .child(
                    div()
                        .text_color(theme::faint())
                        .font_weight(gpui_kit::FontWeight::MEDIUM)
                        .child("Parameters"),
                )
                .when(!compiled, |this| {
                    this.child(
                        div()
                            .text_color(theme::faint())
                            .child("Listed once the shader has compiled"),
                    )
                })
                .when(compiled && params.is_empty(), |this| {
                    this.child(div().text_color(theme::faint()).child("None declared"))
                })
                .children(params.into_iter().map(|(name, described, swatch)| {
                    h_flex()
                        .h(theme::ROW)
                        .gap_2()
                        .items_center()
                        .child(
                            div()
                                .w(px(64.))
                                .flex_none()
                                .truncate()
                                .text_color(theme::muted())
                                .child(SharedString::from(name)),
                        )
                        .children(swatch.map(|rgba| {
                            div()
                                .size(px(12.))
                                .flex_none()
                                .rounded(px(3.))
                                .border_1()
                                .border_color(theme::hairline())
                                .bg(gpui_kit::Rgba {
                                    r: rgba[0].clamp(0., 1.),
                                    g: rgba[1].clamp(0., 1.),
                                    b: rgba[2].clamp(0., 1.),
                                    a: 1.,
                                })
                        }))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .font_family(theme::MONO)
                                .text_size(px(11.))
                                .text_color(theme::text())
                                .child(SharedString::from(described)),
                        )
                })),
        )
        .into_any_element()
}

const SPHERE: f32 = 160.;
const SIDE: f32 = 236.;

pub fn render(workspace: &mut Workspace, cx: &mut Context<Workspace>) -> AnyElement {
    let side = side(workspace, cx);
    let tabs = div().into_any_element();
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
    let editor = doc.editor.clone();
    if let Some(doc) = &mut workspace.shader
        && doc.marked != errors
    {
        doc.marked = errors.clone();
        mark(&editor, &errors, cx);
    }
    let Some(doc) = &workspace.shader else {
        return div().into_any_element();
    };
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
        .children(errors.into_iter().enumerate().map(|(ix, (line, message))| {
            let editor = editor.clone();
            h_flex()
                .id(("shader-error", ix))
                .gap_2()
                .rounded(px(3.))
                .when(line.is_some(), |this| {
                    this.cursor_pointer()
                        .hover(|this| this.bg(theme::raised()))
                        .on_click(move |_, window, cx| {
                            let Some(line) = line else { return };
                            editor.update(cx, |editor, cx| {
                                editor.set_cursor_position(
                                    Position::new(line.saturating_sub(1), 0),
                                    window,
                                    cx,
                                );
                            });
                        })
                })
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
            h_flex()
                .flex_1()
                .min_h_0()
                .items_start()
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .child(
                            div()
                                .flex_1()
                                .min_h_0()
                                .px_2()
                                .child(Editor::new(&doc.editor).h_full()),
                        )
                        .child(list),
                )
                .child(side),
        )
        .into_any_element()
}
