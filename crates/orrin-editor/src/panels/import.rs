//! An asset's page, in the inspector when the asset is what was last clicked,
//! as Unity shows it there when an asset is selected in its Project window:
//! its picture, what it is and how its last import went, its import settings,
//! and for a material asset the material itself, edited with the inspector's
//! own card on a sphere of its own — so a material can be edited before
//! anything draws with it.
//!
//! A change applies at once through `AssetDatabase::set_settings`, which
//! writes the sidecar and queues the reimport, and which refuses settings that
//! do not fit the asset or a scale that is not positive before writing
//! anything.

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::{Selectable, Sizable, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled,
    Window, div, px,
};
use gpui_kit::{InteractiveElement as _, StatefulInteractiveElement as _};
use orrin_core::asset_db::{
    AssetDatabase, AssetKind, Entry, MeshSettings, Settings, Status, TextureSettings, Usage,
};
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
    let settings = entry.settings;
    let kind = entry.kind;
    let (folder, file) = entry
        .path
        .rsplit_once('/')
        .map_or((String::new(), entry.path.clone()), |(folder, file)| {
            (folder.to_owned(), file.to_owned())
        });
    let facts = facts(entry);
    drop(db);

    // A material is pictured by the renderer's sphere; anything else by its
    // import's thumbnail.
    let material = (kind == AssetKind::Material)
        .then(|| {
            let mut db = workspace
                .runtime
                .world
                .get_resource_mut::<AssetDatabase>()?;
            db.material(id).ok()
        })
        .flatten();
    if material.is_none() {
        workspace.browser_sphere.put_away();
    }
    let picture = match material {
        Some(_) => None,
        None => {
            let db = workspace.runtime.world.get_resource::<AssetDatabase>();
            db.and_then(|db| workspace.previews.asset(&db, id))
        }
    };

    let overview = v_flex()
        .px_3()
        .pt_2()
        .gap_1()
        .when(material.is_none(), |this| {
            this.child(
                div().flex().justify_center().pb_2().child(
                    div()
                        .size(px(PICTURE))
                        .rounded(px(6.))
                        .overflow_hidden()
                        .bg(theme::chrome())
                        .flex()
                        .items_center()
                        .justify_center()
                        .map(|this| match picture {
                            Some(picture) => this.child(gpui_kit::img(picture).size_full()),
                            None => this.child(
                                gpui_kit::component::Icon::new(icon_of(kind))
                                    .size(px(48.))
                                    .text_color(theme::faint()),
                            ),
                        }),
                ),
            )
        })
        .child(
            div()
                .text_size(px(15.))
                .text_color(theme::text())
                .font_weight(FontWeight::MEDIUM)
                .truncate()
                .child(SharedString::from(file)),
        )
        .when(!folder.is_empty(), |this| {
            this.child(
                div()
                    .text_color(theme::faint())
                    .truncate()
                    .child(SharedString::from(folder)),
            )
        });
    let mut body =
        v_flex()
            .id("asset-page")
            .size_full()
            .overflow_y_scroll()
            .child(overview)
            .child(v_flex().pt_1().pb_2().children(facts.into_iter().map(
                |(label, value, tone)| {
                    row(
                        label,
                        div()
                            .text_color(tone)
                            .child(SharedString::from(value))
                            .into_any_element(),
                    )
                },
            )))
            .children(material.map(|handle| {
                crate::panels::inspector::material_card(
                    workspace,
                    handle,
                    crate::panels::inspector::Sphere::Browser,
                    window,
                    cx,
                )
            }))
            .child(
                div()
                    .px_3()
                    .pt_2()
                    .pb_1()
                    .border_t_1()
                    .border_color(theme::hairline())
                    .text_color(theme::muted())
                    .font_weight(FontWeight::MEDIUM)
                    .child("Import settings"),
            );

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
            body = body
                .child(row("Scale", Input::new(&field).xsmall().into_any_element()))
                .children(crate::panels::clip_events::render(
                    workspace, id, window, cx,
                ));
        }
        Settings::None => {
            body = body.child(
                div()
                    .px_3()
                    .text_color(theme::faint())
                    .child("Read as it is; there is nothing to set"),
            );
        }
    }

    body.child(
        div().px_3().pt_3().pb_3().child(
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

/// The inspector's own row, so the page lines up with every card.
fn row(label: &'static str, editor: AnyElement) -> AnyElement {
    crate::panels::inspector::row(label.into(), 0, editor)
}

/// The picture's side: twice a browser tile's, as far as a thumbnail
/// stretches before it reads as blurred rather than large.
const PICTURE: f32 = 128.;

fn icon_of(kind: AssetKind) -> gpui_kit::assets::IconName {
    use gpui_kit::assets::IconName;
    match kind {
        AssetKind::Texture => IconName::Image,
        AssetKind::Mesh => IconName::Box,
        AssetKind::Prefab => IconName::Package,
        AssetKind::Material => IconName::Palette,
        AssetKind::Scene => IconName::Clapperboard,
        AssetKind::Font => IconName::Type,
        AssetKind::Audio => IconName::AudioLines,
        AssetKind::Shader => IconName::FileCode,
        AssetKind::AnimGraph => IconName::Workflow,
        _ => IconName::File,
    }
}

/// What the database knows of the asset, as the egui editor's Import tab
/// listed it: its kind, id, how its last import went, its source file and
/// what the import made.
fn facts(entry: &Entry) -> Vec<(&'static str, String, gpui_kit::Hsla)> {
    use orrin_core::asset_db::cache::Summary;
    let mut facts = vec![
        ("Kind", title(entry.kind.label()), theme::text()),
        ("Id", entry.id.to_string(), theme::muted()),
    ];
    let (status, tone) = match &entry.status {
        Status::Failed(message) => (message.clone(), theme::danger()),
        Status::Queued => ("Importing…".to_owned(), theme::warning()),
        Status::Imported { cached: true, .. } => {
            ("Imported, found in the cache".to_owned(), theme::text())
        }
        Status::Imported { .. } => ("Imported".to_owned(), theme::text()),
        Status::Indexed => ("Read as it is".to_owned(), theme::text()),
    };
    facts.push(("Status", status, tone));
    let mut source = size(entry.bytes);
    if let Some(age) = entry.modified.and_then(ago) {
        source.push_str(&format!(" · changed {age}"));
    }
    facts.push(("Source", source, theme::text()));
    if let Some(summary) = entry.summary {
        let made = match summary {
            Summary::Texture {
                format,
                width,
                height,
                levels,
                bytes,
            } => format!(
                "{} · {width} × {height} · {levels} {} · {}",
                format.label(),
                if levels == 1 { "level" } else { "levels" },
                size(bytes)
            ),
            Summary::Mesh {
                vertices,
                triangles,
                bytes,
            } => format!(
                "{vertices} vertices · {triangles} triangles · {}",
                size(bytes)
            ),
        };
        facts.push(("Imported as", made, theme::text()));
    }
    facts
}

fn title(label: &str) -> String {
    let mut chars = label.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// A byte count the way a file explorer gives one.
fn size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// How long ago `time` was, to the largest whole unit; `None` for a time in
/// the future, which a clock set back can give.
fn ago(time: std::time::SystemTime) -> Option<String> {
    let seconds = time.elapsed().ok()?.as_secs();
    let (count, unit) = match seconds {
        0..60 => return Some("just now".to_owned()),
        60..3_600 => (seconds / 60, "minute"),
        3_600..86_400 => (seconds / 3_600, "hour"),
        _ => (seconds / 86_400, "day"),
    };
    let plural = if count == 1 { "" } else { "s" };
    Some(format!("{count} {unit}{plural} ago"))
}
