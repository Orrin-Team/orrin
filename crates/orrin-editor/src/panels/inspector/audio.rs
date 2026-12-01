//! An audio source as the egui editor drew it, for its clip above all: the
//! generic row could only show an `AssetId`, which does not say what kind of
//! asset it names, so only a section that can see the database can offer the
//! project's sounds and refuse anything else. The clip is an asset slot with
//! a button beside it that auditions it; the distances and the rolloff are
//! shown only while the source is spatial, since nothing else reads them.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{Selectable, Sizable};
use gpui_kit::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Window, div,
};
use orrin_core::asset_db::{AssetDatabase, AssetKind};
use orrin_core::audio::Audio;
use orrin_core::scene::registry::AUDIO_SOURCE;
use orrin_core::scene::{AudioSource, Rolloff};
use orrin_registry::{AssetId, Reflect as _};

use super::material::{Choice, Pick, Slot, slot};
use super::widgets::{check, choice, number, slider, suffixed};
use super::{hinted, row};
use crate::workspace::Workspace;

pub(super) fn drawn_here(id: &orrin_registry::ComponentId) -> bool {
    *id == AUDIO_SOURCE
}

fn post(workspace: &mut Workspace, entity: orrin_ecs::Entity, source: AudioSource) {
    super::all(&mut workspace.session.state, |state| {
        state.edit(entity, AUDIO_SOURCE, source.to_value())
    });
}

pub(super) fn rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Option<Vec<AnyElement>> {
    let source = *workspace.runtime.world.get::<AudioSource>(entity)?;
    let edit = move |change: fn(&mut AudioSource, f32)| {
        move |workspace: &mut Workspace, value: f32| {
            let mut next = source;
            change(&mut next, value);
            post(workspace, entity, next);
        }
    };
    let switch = |key: &'static str, on: bool, change: fn(&mut AudioSource, bool), cx: &mut _| {
        check(
            key,
            on,
            move |workspace, on| {
                let mut next = source;
                change(&mut next, on);
                post(workspace, entity, next);
            },
            cx,
        )
    };
    let mut rows = clip_rows(workspace, entity, source, window, cx);
    rows.push(hinted(
        "Volume",
        "A linear gain, not decibels: 0.5 is half the amplitude",
        slider(
            "volume",
            source.volume,
            (0., 1.),
            false,
            "",
            edit(|s, v| s.volume = v.max(0.)),
            cx,
        ),
    ));
    rows.push(row(
        "Loop".into(),
        0,
        switch("loop", source.looping, |s, on| s.looping = on, cx),
    ));
    rows.push(hinted(
        "Play on start",
        "Starts when the game does, or when it appears in one",
        switch(
            "play-on-start",
            source.play_on_start,
            |s, on| s.play_on_start = on,
            cx,
        ),
    ));
    rows.push(hinted(
        "Spatial",
        "Heard from where it stands, rather than in both ears alike",
        switch("spatial", source.spatial, |s, on| s.spatial = on, cx),
    ));
    if source.spatial {
        rows.push(hinted(
            "Min distance",
            "Inside it the source plays at its full volume",
            suffixed(
                number(
                    "min-distance",
                    source.min_distance,
                    0.1,
                    (0., f32::MAX),
                    None,
                    edit(|s, v| s.min_distance = v),
                    cx,
                ),
                "m",
            ),
        ));
        rows.push(hinted(
            "Max distance",
            "Past it the source gets no quieter",
            suffixed(
                number(
                    "max-distance",
                    source.max_distance,
                    0.1,
                    (0., f32::MAX),
                    None,
                    edit(|s, v| s.max_distance = v),
                    cx,
                ),
                "m",
            ),
        ));
        rows.push(hinted(
            "Rolloff",
            "Inverse halves with every doubling of distance; linear falls to silence at the \
             max distance",
            choice(
                "rolloff",
                source.rolloff,
                &[(Rolloff::Inverse, "Inverse"), (Rolloff::Linear, "Linear")],
                move |workspace, rolloff| {
                    let mut next = source;
                    next.rolloff = rolloff;
                    post(workspace, entity, next);
                },
                cx,
            ),
        ));
    }
    Some(rows)
}

/// Whether `id` is a sound in the project, and if not, why not by name.
fn is_sound(world: &orrin_ecs::World, id: AssetId) -> Result<(), String> {
    match world.get_resource::<AssetDatabase>() {
        Some(db) => db.audio_file(id).map(drop),
        None => Err("there is no project to find a sound in".to_owned()),
    }
}

/// The clip: a slot naming the sound, which opens a list of the project's
/// sounds and takes one dropped from the asset browser, and beside it a
/// button that auditions it.
fn clip_rows(
    workspace: &mut Workspace,
    entity: orrin_ecs::Entity,
    source: AudioSource,
    window: &mut Window,
    cx: &mut Context<Workspace>,
) -> Vec<AnyElement> {
    let current = (!source.clip.is_nil()).then_some(source.clip);
    let (sounds, name, subtitle, about) = {
        let db = workspace.runtime.world.get_resource::<AssetDatabase>();
        let mut sounds: Vec<(String, AssetId)> = db
            .iter()
            .flat_map(|db| db.iter())
            .filter(|entry| entry.kind == AssetKind::Audio)
            .map(|entry| (entry.path.clone(), entry.id))
            .collect();
        sounds.sort();
        // A missing sound keeps its id on hover: it is the only clue to what
        // the scene was pointing at.
        let (name, subtitle, about) = match current {
            None => ("No sound".to_owned(), String::new(), None),
            Some(id) => match db.as_ref().and_then(|db| db.get(id)) {
                Some(entry) => {
                    let (folder, file) = entry.path.rsplit_once('/').unwrap_or(("", &entry.path));
                    (file.to_owned(), folder.to_owned(), Some(entry.path.clone()))
                }
                None => (
                    "Missing sound".to_owned(),
                    "Not in the project".to_owned(),
                    Some(id.to_string()),
                ),
            },
        };
        (sounds, name, subtitle, about)
    };
    let previewing = workspace
        .runtime
        .world
        .get_resource::<Audio>()
        .and_then(|audio| audio.previewing());
    let audition = current.map(|id| {
        let playing = previewing == Some(id);
        Button::new("clip-preview")
            .icon(if playing {
                IconName::Square
            } else {
                IconName::Play
            })
            .ghost()
            .xsmall()
            .selected(playing)
            .tooltip(if playing {
                "Stop the preview"
            } else {
                "Preview the sound"
            })
            .on_click(cx.listener(move |this, _, _, cx| {
                if let Some(mut audio) = this.runtime.world.get_resource_mut::<Audio>() {
                    if audio.previewing() == Some(id) {
                        audio.stop_preview();
                    } else {
                        audio.preview(id);
                    }
                }
                cx.notify();
            }))
            .into_any_element()
    });
    let choices = move |_: &mut Workspace| -> Vec<Choice> {
        sounds
            .into_iter()
            .map(|(name, id)| Choice {
                id: Some(id),
                name,
                picture: None,
            })
            .collect()
    };
    let pick: Pick = Rc::new(move |workspace, id| {
        let clip = match id {
            None => AssetId::NIL,
            Some(id) => match is_sound(&workspace.runtime.world, id) {
                Ok(()) => id,
                Err(error) => {
                    tracing::warn!("Audio Source clip: {error}");
                    return;
                }
            },
        };
        let mut next = source;
        next.clip = clip;
        post(workspace, entity, next);
    });
    let mut rows = slot(
        workspace,
        "clip",
        "Clip",
        Slot {
            picture: None,
            icon: IconName::AudioLines,
            name,
            subtitle,
            current,
            accepts: AssetKind::Audio,
            large: true,
            clearable: true,
            trailing: audition,
        },
        Box::new(choices),
        pick,
        window,
        cx,
    );
    if let Some(about) = about {
        let about = SharedString::from(about);
        let field = rows.remove(0);
        rows.insert(
            0,
            div()
                .id("clip-about")
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(about.clone()).build(window, cx)
                })
                .child(field)
                .into_any_element(),
        );
    }
    rows
}
