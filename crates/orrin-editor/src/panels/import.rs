//! An asset's import settings, in the inspector when the asset is what was
//! last clicked, as Unity shows them there when an asset is selected in its
//! Project window, rather than in a panel of their own.
//!
//! A change applies at once through `AssetDatabase::set_settings`, which
//! writes the sidecar and queues the reimport, and which refuses settings that
//! do not fit the asset or a scale that is not positive before writing
//! anything.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::{
    AnyElement, AppContext, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled,
    Window, div, px,
};
use orrin_core::asset_db::{AssetDatabase, MeshSettings, Settings, TextureSettings, Usage};
use orrin_registry::AssetId;

use crate::theme;
use crate::workspace::Workspace;

/// The largest side a texture is imported at; 0 keeps the source's own.
const SIZES: [u32; 7] = [0, 256, 512, 1024, 2048, 4096, 8192];

pub fn render(
    workspace: &mut Workspace,
    id: AssetId,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> AnyElement {
    let Some(db) = workspace.runtime.world.get_resource::<AssetDatabase>() else {
        return div().into_any_element();
    };
    let Some(entry) = db.get(id) else {
        return div()
            .px_3()
            .text_color(theme::faint())
            .child("This asset is gone")
            .into_any_element();
    };
    let path: SharedString = entry.path.clone().into();
    let kind = format!("{:?}", entry.kind);
    let settings = entry.settings;
    drop(db);

    let mut body = v_flex()
        .px_3()
        .gap_1()
        .child(
            div()
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .truncate()
                .child(path),
        )
        .child(div().pb_2().text_color(theme::faint()).child(kind));

    match settings {
        Settings::Texture(texture) => {
            let usage = |label: &'static str, of: Usage| {
                Button::new(label)
                    .label(label)
                    .ghost()
                    .xsmall()
                    .selected(texture.usage == of)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        apply(
                            this,
                            id,
                            Settings::Texture(TextureSettings {
                                usage: of,
                                ..texture
                            }),
                        );
                        cx.notify();
                    }))
            };
            body = body
                .child(row(
                    "Usage",
                    h_flex()
                        .gap_1()
                        .child(usage("Colour", Usage::Color))
                        .child(usage("Normal", Usage::Normal))
                        .child(usage("Data", Usage::Data))
                        .into_any_element(),
                ))
                .child(row(
                    "Compress",
                    h_flex()
                        .child(
                            Button::new("compress")
                                .label(if texture.compress { "On" } else { "Off" })
                                .ghost()
                                .xsmall()
                                .selected(texture.compress)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    apply(
                                        this,
                                        id,
                                        Settings::Texture(TextureSettings {
                                            compress: !texture.compress,
                                            ..texture
                                        }),
                                    );
                                    cx.notify();
                                })),
                        )
                        .into_any_element(),
                ))
                .child(row(
                    "Max size",
                    h_flex()
                        .flex_wrap()
                        .gap_1()
                        .children(SIZES.map(|size| {
                            Button::new(SharedString::from(format!("size-{size}")))
                                .label(if size == 0 {
                                    "Original".to_owned()
                                } else {
                                    size.to_string()
                                })
                                .ghost()
                                .xsmall()
                                .selected(texture.max_size == size)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    apply(
                                        this,
                                        id,
                                        Settings::Texture(TextureSettings {
                                            max_size: size,
                                            ..texture
                                        }),
                                    );
                                    cx.notify();
                                }))
                        }))
                        .into_any_element(),
                ));
        }
        Settings::Mesh(mesh) => {
            let field = match &workspace.import_field {
                Some((of, field)) if *of == id => field.clone(),
                _ => {
                    let field = cx.new(|cx| {
                        InputState::new(window, cx).default_value(mesh.scale.to_string())
                    });
                    cx.subscribe(
                        &field,
                        move |this: &mut Workspace, field, event: &InputEvent, cx| {
                            if !matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                                return;
                            }
                            let Ok(scale) = field.read(cx).value().trim().parse::<f32>() else {
                                return;
                            };
                            apply(this, id, Settings::Mesh(MeshSettings { scale }));
                            cx.notify();
                        },
                    )
                    .detach();
                    workspace.import_field = Some((id, field.clone()));
                    field
                }
            };
            body = body.child(row("Scale", Input::new(&field).xsmall().into_any_element()));
        }
        Settings::None => {
            body = body.child(
                div()
                    .text_color(theme::faint())
                    .child("Read as it is; there is nothing to set"),
            );
        }
    }

    body.child(
        div().pt_3().child(
            Button::new("reimport")
                .label("Reimport")
                .ghost()
                .small()
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(mut db) = this.runtime.world.get_resource_mut::<AssetDatabase>()
                        && let Err(error) = db.reimport(id)
                    {
                        tracing::error!("{error}");
                    }
                    cx.notify();
                })),
        ),
    )
    .into_any_element()
}

fn apply(workspace: &mut Workspace, id: AssetId, settings: Settings) {
    if let Some(mut db) = workspace.runtime.world.get_resource_mut::<AssetDatabase>()
        && let Err(error) = db.set_settings(id, settings)
    {
        tracing::error!("{error}");
    }
}

fn row(label: &'static str, editor: AnyElement) -> AnyElement {
    h_flex()
        .h(px(28.))
        .gap_2()
        .items_center()
        .child(
            div()
                .w(px(80.))
                .flex_none()
                .text_color(theme::muted())
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(editor))
        .into_any_element()
}
