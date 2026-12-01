//! The hub's one window: a table of projects, the dialog that makes a new
//! one, and the activity panel that shows whatever the CLI is doing for them.
//!
//! Every action is an `orrin` command run as a [`Task`]. One task runs at a
//! time — a second export while the first is compiling would fight over the
//! same cargo lock — so the controls that would start another are disabled
//! with the reason beside them rather than queued.
//!
//! The layout is Unity Hub's and Godot's Project Manager's: a narrow column of
//! pages, and a projects page that is one sortable table, a project a row,
//! with creating and adding above it on the right. A row opens its project
//! when clicked anywhere but on one of its controls, as in both. GPUI offers a
//! press to every hitbox under the pointer, innermost first, so each control
//! sits in a [`guarded`] cell that ends the press there; without it the row
//! would open the project as its star was clicked.
//!
//! GPUI draws only when something calls `notify`, so a running task is polled
//! by a timer that lives as long as the task runs, and the window redraws when
//! a poll saw output or an ending. An idle hub does no work at all.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Disableable, Icon, Sizable, TitleBar, h_flex, v_flex};
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, ClipboardItem, Context, Div, Entity, FontWeight, Image, ImageFormat,
    MouseButton, PathPromptOptions, Pixels, SharedString, Subscription, TestSupportExt as _,
    UniformListScrollHandle, Window, actions, div, img, px, uniform_list,
};
use orrin_project::export::Platform;

use crate::recents::{self, Details, Recent, Recents, Sort};
use crate::task::{Kind, State, Task};
use crate::theme;

const DOCS: &str = "https://orrinengine.com/docs/getting-started/";
const ROADMAP: &str = "https://orrinengine.com/roadmap/";
const GITHUB: &str = "https://github.com/Orrin-Team/orrin";
const DISCORD: &str = "https://discord.gg/sY8YBGFmRy";

const LOGO: &[u8] = include_bytes!("../../core/assets/logo.svg");

/// Why a control that would start a task is off.
const WAIT: &str = "Wait for the current task to finish";

/// How stale a row's disk-read details may get before they are read again.
const REFRESH: Duration = Duration::from_secs(3);
/// How often a running task is asked for output and whether it has ended.
const POLL: Duration = Duration::from_millis(100);

/// One project row: a name over its path, as Unity Hub lists them.
const ROW_HEIGHT: Pixels = px(56.);
const STAR_W: Pixels = px(36.);
const GIT_W: Pixels = px(32.);
const PLATFORM_W: Pixels = px(140.);
const VERSION_W: Pixels = px(120.);
const MODIFIED_W: Pixels = px(120.);
const MORE_W: Pixels = px(40.);

actions!(hub, [CloseDialog]);

/// Escape closes the new-project dialog, as clicking outside it does.
pub fn bind(cx: &mut App) {
    cx.bind_keys([gpui_kit::KeyBinding::new(
        "escape",
        CloseDialog,
        Some("NewProject"),
    )]);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Projects,
    Learn,
}

/// The new-project dialog, while it is open.
struct Draft {
    name: Entity<InputState>,
    location: PathBuf,
    open_after: bool,
    _events: Subscription,
}

/// A line at the top of the page: what just happened, or what went wrong.
struct Notice {
    text: String,
    error: bool,
}

pub struct Hub {
    page: Page,
    cli: Result<PathBuf, String>,
    recents: Recents,
    recents_file: Option<PathBuf>,
    /// Every remembered project with what its row reads off the disk.
    rows: Vec<(Recent, Details)>,
    rows_read: Option<Instant>,
    /// `rows` as the table shows them: filtered and sorted, for the list to
    /// draw by index.
    shown: Vec<(Recent, Details)>,
    search: Entity<InputState>,
    sort: Sort,
    ascending: bool,
    platform_filter: Option<Platform>,
    draft: Option<Draft>,
    task: Option<Task>,
    /// Whether the poll timer is running; it stops itself with the task.
    watching: bool,
    /// `Task::received` at the last poll, so a poll that heard nothing new
    /// does not redraw.
    heard: usize,
    show_output: bool,
    /// `Task::received` when the output last scrolled to its foot.
    followed: usize,
    output: UniformListScrollHandle,
    notice: Option<Notice>,
    logo: Arc<Image>,
}

impl Hub {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search"));
        cx.subscribe(&search, |_, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify();
            }
        })
        .detach();
        // Coming back from the editor is when a row's modified time moved.
        cx.observe_window_activation(window, |this, _, cx| {
            this.rows_read = None;
            cx.notify();
        })
        .detach();
        // GPUI ends the process on quit without dropping the views, so the
        // task's own `Drop`, which stops an export or a build the user has
        // walked away from, has to be run here.
        cx.on_app_quit(|this, _| {
            this.task = None;
            async {}
        })
        .detach();

        let recents_file = recents::file();
        let recents = recents_file
            .as_deref()
            .map(Recents::load)
            .unwrap_or_default();
        Self {
            page: Page::Projects,
            cli: find_cli(),
            recents,
            recents_file,
            rows: Vec::new(),
            rows_read: None,
            shown: Vec::new(),
            search,
            sort: Sort::Modified,
            ascending: false,
            platform_filter: None,
            draft: None,
            task: None,
            watching: false,
            heard: 0,
            show_output: false,
            followed: 0,
            output: UniformListScrollHandle::new(),
            notice: None,
            logo: Arc::new(Image::from_bytes(ImageFormat::Svg, LOGO.to_vec())),
        }
    }

    /// Write the list, and read every row again on the next draw.
    fn save_recents(&mut self) {
        self.rows_read = None;
        if let Some(file) = &self.recents_file
            && let Err(error) = self.recents.save(file)
        {
            self.notice = Some(Notice {
                text: format!("Could not remember your projects: {error}"),
                error: true,
            });
        }
    }

    fn refresh_rows(&mut self) {
        if self.rows_read.is_some_and(|at| at.elapsed() < REFRESH) {
            return;
        }
        self.rows = self
            .recents
            .projects
            .iter()
            .map(|recent| (recent.clone(), Details::of(recent)))
            .collect();
        self.rows_read = Some(Instant::now());
    }

    fn busy(&self) -> bool {
        self.task
            .as_ref()
            .is_some_and(|task| task.state == State::Running)
    }

    /// Start `orrin args…` as the current task.
    fn run(&mut self, args: Vec<OsString>, title: String, kind: Kind, cx: &mut Context<Self>) {
        let cli = match &self.cli {
            Ok(cli) => cli.clone(),
            Err(error) => {
                self.notice = Some(Notice {
                    text: error.clone(),
                    error: true,
                });
                return;
            }
        };
        self.notice = None;
        self.show_output = matches!(kind, Kind::Build);
        self.followed = 0;
        self.heard = 0;
        self.task = Some(Task::spawn(&cli, &args, title, kind));
        self.watch(cx);
        cx.notify();
    }

    fn watch(&mut self, cx: &mut Context<Self>) {
        if self.watching {
            return;
        }
        self.watching = true;
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(POLL).await;
                match this.update(cx, |hub, cx| hub.poll(cx)) {
                    Ok(true) => {}
                    _ => break,
                }
            }
        })
        .detach();
    }

    /// One look at the running task. Returns whether to keep looking.
    fn poll(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(task) = &mut self.task else {
            self.watching = false;
            return false;
        };
        let ended = task.poll();
        let grew = task.received() != self.heard;
        self.heard = task.received();
        if ended {
            self.finished(cx);
        }
        if ended || grew {
            cx.notify();
        }
        self.watching = self.busy();
        self.watching
    }

    fn name_of(&self, dir: &Path) -> String {
        Recent {
            path: dir.to_path_buf(),
            ..Default::default()
        }
        .name()
    }

    fn open_in_editor(&mut self, dir: &Path, cx: &mut Context<Self>) {
        self.recents.touch(dir, recents::now());
        self.save_recents();
        let name = self.name_of(dir);
        self.run(
            vec!["run".into(), "--project".into(), dir.into()],
            format!("Opening {name} in the editor"),
            Kind::Edit,
            cx,
        );
    }

    fn export(&mut self, dir: &Path, platform: Platform, cx: &mut Context<Self>) {
        let name = self.name_of(dir);
        let out = dir.join("exports").join(format!("{name}-{platform}"));
        self.run(
            vec![
                "export".into(),
                "--project".into(),
                dir.into(),
                "--platform".into(),
                platform.name().into(),
            ],
            format!("Exporting {name} for {}", platform_label(platform)),
            Kind::Export { platform, out },
            cx,
        );
    }

    fn build(&mut self, dir: &Path, cx: &mut Context<Self>) {
        let name = self.name_of(dir);
        self.run(
            vec!["build".into(), "--project".into(), dir.into()],
            format!("Building {name}'s scripts"),
            Kind::Build,
            cx,
        );
    }

    /// Open the dialog. Its field is made here, with the window the click
    /// came through: an `InputState` needs its own window, and one reached
    /// for through a window handle from inside a render silently fails.
    fn new_draft(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = cx.new(|cx| InputState::new(window, cx).placeholder("space-shooter"));
        let events = cx.subscribe_in(
            &name,
            window,
            |this, _, event: &InputEvent, _, cx| match event {
                InputEvent::Change => cx.notify(),
                InputEvent::PressEnter { .. } => this.create(cx),
                _ => {}
            },
        );
        name.update(cx, |state, cx| state.focus(window, cx));
        self.draft = Some(Draft {
            name,
            location: default_location(&self.recents),
            open_after: true,
            _events: events,
        });
        cx.notify();
    }

    /// The system's folder picker, then `then` with the folder picked, if one
    /// was.
    fn pick_folder(
        &mut self,
        prompt: &'static str,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, PathBuf, &mut Context<Self>) + 'static,
    ) {
        let picked = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some(prompt.into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else {
                return;
            };
            let Some(dir) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(cx, |hub, cx| {
                then(hub, dir, cx);
                cx.notify();
            });
        })
        .detach();
    }

    /// A folder picked to add: the project it is in, remembered and listed, or
    /// a notice saying why it is not one.
    fn add_from_disk(&mut self, cx: &mut Context<Self>) {
        self.pick_folder("Add", cx, |hub, dir, _| hub.add(&dir));
    }

    fn add(&mut self, dir: &Path) {
        match orrin_project::Project::locate(dir) {
            Ok(Some(project)) => {
                let root = project.root().to_path_buf();
                self.recents.touch(&root, recents::now());
                self.save_recents();
                self.notice = Some(Notice {
                    text: format!("Added {}.", project.name()),
                    error: false,
                });
            }
            Ok(None) => {
                self.notice = Some(Notice {
                    text: format!(
                        "{} is not an Orrin project: there is no orrin.toml in it or above it. \
                         Pick a project folder, or create a new project.",
                        dir.display()
                    ),
                    error: true,
                })
            }
            Err(error) => {
                self.notice = Some(Notice {
                    text: format!("That project's orrin.toml does not load: {error}"),
                    error: true,
                })
            }
        }
    }

    /// Run `orrin new` on the dialog's answers, if the CLI would take them.
    fn create(&mut self, cx: &mut Context<Self>) {
        let Some(draft) = &self.draft else {
            return;
        };
        let name = draft.name.read(cx).value().trim().to_owned();
        let dir = draft.location.join(&name);
        if name_problem(&name, &dir).is_some() {
            return;
        }
        let Some(draft) = self.draft.take() else {
            return;
        };
        self.run(
            vec![
                "new".into(),
                name.clone().into(),
                "--path".into(),
                draft.location.into(),
            ],
            format!("Creating {name}"),
            Kind::Create {
                dir,
                open_after: draft.open_after,
            },
            cx,
        );
    }

    /// React to the task ending: remember a new project, open it if asked.
    fn finished(&mut self, cx: &mut Context<Self>) {
        let Some(task) = &self.task else {
            return;
        };
        let (state, kind) = (task.state, task.kind.clone());
        match (state, kind) {
            (State::Done, Kind::Create { dir, open_after }) => {
                self.recents.touch(&dir, recents::now());
                self.save_recents();
                if open_after {
                    self.open_in_editor(&dir, cx);
                } else {
                    self.notice = Some(Notice {
                        text: format!("Created {}.", dir.display()),
                        error: false,
                    });
                    self.task = None;
                }
            }
            (State::Failed, Kind::Create { .. }) => {
                let reason = task
                    .last_line()
                    .map(|line| line.trim_start_matches("orrin: ").to_owned())
                    .unwrap_or_else(|| "orrin new failed".to_owned());
                self.notice = Some(Notice {
                    text: format!("Could not create the project: {reason}"),
                    error: true,
                });
                self.task = None;
            }
            (State::Done, Kind::Export { .. }) => self.rows_read = None,
            (State::Failed, _) => self.show_output = true,
            _ => {}
        }
    }

    fn apply(&mut self, dir: PathBuf, action: Action, cx: &mut Context<Self>) {
        match action {
            Action::Open => self.open_in_editor(&dir, cx),
            Action::Build => self.build(&dir, cx),
            Action::Export(platform) => self.export(&dir, platform, cx),
            Action::Reveal => reveal(&dir),
            Action::CopyPath => {
                cx.write_to_clipboard(ClipboardItem::new_string(dir.display().to_string()))
            }
            Action::Favourite => {
                self.recents.toggle_favourite(&dir);
                self.save_recents();
            }
            Action::Target(platform) => {
                self.recents.set_platform(&dir, platform);
                self.save_recents();
            }
            Action::Forget => {
                self.recents.forget(&dir);
                self.save_recents();
            }
        }
        cx.notify();
    }
}

impl Render for Hub {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.refresh_rows();
        let page = match self.page {
            Page::Projects => self.projects(cx),
            Page::Learn => learn(),
        };
        v_flex()
            .relative()
            .size_full()
            .bg(theme::chrome())
            .text_color(theme::text())
            .child(self.title_bar(cx))
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_stretch()
                    .px_3()
                    .pb_3()
                    .gap_3()
                    .child(self.sidebar(cx))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap_3()
                            .child(panel().flex_1().min_h_0().child(page))
                            .children(self.activity(cx)),
                    ),
            )
            .children(self.dialog(cx))
    }
}

impl Hub {
    fn title_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let icon_button = |id: &'static str, icon: IconName, tip: &'static str| {
            Button::new(id).icon(icon).ghost().small().tooltip(tip)
        };
        TitleBar::new()
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(img(self.logo.clone()).size(px(18.)))
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(13.5))
                            .child("Orrin Hub"),
                    ),
            )
            .child(
                h_flex()
                    .pr_2()
                    .gap_1()
                    .child(
                        icon_button("learn", IconName::GraduationCap, "Learn").on_click(
                            cx.listener(|this, _, _, cx| {
                                this.page = Page::Learn;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(
                        icon_button("github", IconName::Github, "Orrin on GitHub")
                            .on_click(|_, _, cx| cx.open_url(GITHUB)),
                    ),
            )
    }

    fn sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let nav = |page: Page, icon: IconName, label: &'static str| {
            let selected = self.page == page;
            h_flex()
                .id(label)
                .h(px(32.))
                .px_2()
                .gap_2()
                .items_center()
                .rounded(px(6.))
                .cursor_pointer()
                .map(|this| {
                    if selected {
                        this.bg(theme::raised()).text_color(theme::text())
                    } else {
                        this.text_color(theme::muted())
                            .hover(|this| this.bg(theme::raised()).text_color(theme::text()))
                    }
                })
                .child(Icon::new(icon).small())
                .child(label)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.page = page;
                    cx.notify();
                }))
        };
        let link = |label: &'static str, url: &'static str| {
            div()
                .id(label)
                .cursor_pointer()
                .text_color(theme::muted())
                .hover(|this| this.text_color(theme::text()))
                .child(label)
                .on_click(move |_, _, cx| cx.open_url(url))
        };
        let version = match &self.cli {
            Ok(_) => div()
                .id("version")
                .text_color(theme::faint())
                .child(format!("Orrin {}", env!("CARGO_PKG_VERSION"))),
            Err(error) => {
                let error = SharedString::from(error.clone());
                div()
                    .id("version")
                    .text_color(theme::warning())
                    .child("The orrin CLI was not found")
                    .tooltip(move |window, cx| Tooltip::new(error.clone()).build(window, cx))
            }
        };
        v_flex()
            .w(px(220.))
            .flex_none()
            .child(
                panel()
                    .p_2()
                    .gap_1()
                    .child(nav(Page::Projects, IconName::Folder, "Projects"))
                    .child(nav(Page::Learn, IconName::Lightbulb, "Learn")),
            )
            .child(div().flex_1())
            .child(
                v_flex()
                    .px_2()
                    .gap_1()
                    .text_size(px(12.))
                    .child(
                        h_flex()
                            .gap_3()
                            .child(link("Docs", DOCS))
                            .child(link("Discord", DISCORD)),
                    )
                    .child(version),
            )
    }

    fn notice(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let notice = self.notice.as_ref()?;
        let (colour, icon) = if notice.error {
            (theme::danger(), IconName::TriangleAlert)
        } else {
            (theme::success(), IconName::CircleCheck)
        };
        Some(
            h_flex()
                .mx_5()
                .mb_3()
                .px_3()
                .py_2()
                .gap_2()
                .items_center()
                .rounded(px(6.))
                .bg(colour.opacity(0.1))
                .child(Icon::new(icon).small().text_color(colour))
                .child(div().flex_1().min_w_0().child(notice.text.clone()))
                .child(
                    Button::new("dismiss-notice")
                        .icon(IconName::X)
                        .ghost()
                        .xsmall()
                        .tooltip("Dismiss")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.notice = None;
                            cx.notify();
                        })),
                )
                .into_any_element(),
        )
    }

    fn projects(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let busy = self.busy();
        let filter_label = match self.platform_filter {
            Some(platform) => platform_label(platform),
            None => "Platform",
        };
        let weak = cx.weak_entity();
        let current = self.platform_filter;
        let filter = Button::new("platform-filter")
            .label(filter_label)
            .ghost()
            .dropdown_caret(true)
            .dropdown_menu(move |menu, _, _| {
                let pick = |label: &'static str, platform: Option<Platform>| {
                    let weak = weak.clone();
                    PopupMenuItem::new(label)
                        .checked(platform == current)
                        .on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |this, cx| {
                                this.platform_filter = platform;
                                cx.notify();
                            });
                        })
                };
                let mut menu = menu.item(pick("All platforms", None));
                for platform in Platform::ALL {
                    menu = menu.item(pick(platform_label(platform), Some(platform)));
                }
                menu
            });
        let weak = cx.weak_entity();
        let add = Button::new("add")
            .label("Add")
            .ghost()
            .dropdown_caret(true)
            .dropdown_menu(move |menu, _, _| {
                let weak = weak.clone();
                menu.item(
                    PopupMenuItem::new("Add project from disk…").on_click(move |_, _, cx| {
                        let _ = weak.update(cx, |this, cx| this.add_from_disk(cx));
                    }),
                )
            });
        let new = new_project_button("new-project", busy, cx);

        let header = h_flex()
            .px_5()
            .pt_4()
            .pb_3()
            .gap_2()
            .items_center()
            .child(
                div()
                    .text_size(px(20.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Projects"),
            )
            .child(div().flex_1())
            .child(filter)
            .child(
                div()
                    .w(px(240.))
                    .child(Input::new(&self.search).prefix(Icon::new(IconName::Search).small())),
            )
            .child(add)
            .child(new);

        let body = if self.recents.projects.is_empty() {
            self.empty_state(busy, cx)
        } else {
            self.table(busy, cx)
        };
        v_flex()
            .size_full()
            .child(header)
            .children(self.notice(cx))
            .child(body)
            .into_any_element()
    }

    fn table(&mut self, busy: bool, cx: &mut Context<Self>) -> AnyElement {
        let search = self.search.read(cx).value();
        self.shown = recents::order(
            &self.rows,
            self.sort,
            self.ascending,
            &search,
            self.platform_filter,
        )
        .into_iter()
        .cloned()
        .collect();

        let sortable = |label: &'static str, by: Sort, width: Option<Pixels>| {
            let arrow = (self.sort == by).then(|| {
                Icon::new(if self.ascending {
                    IconName::ArrowUp
                } else {
                    IconName::ArrowDown
                })
                .xsmall()
            });
            h_flex()
                .id(label)
                .gap_1()
                .items_center()
                .cursor_pointer()
                .hover(|this| this.text_color(theme::text()))
                .map(|this| match width {
                    Some(width) => this.w(width).flex_none(),
                    None => this.flex_1().min_w_0(),
                })
                .child(label)
                .children(arrow)
                .on_click(cx.listener(move |this, _, _, cx| {
                    if this.sort == by {
                        this.ascending = !this.ascending;
                    } else {
                        this.sort = by;
                        this.ascending = by == Sort::Name;
                    }
                    cx.notify();
                }))
        };
        let fixed = |label: &'static str, width: Pixels| div().w(width).flex_none().child(label);
        let header = h_flex()
            .mx_2()
            .px_3()
            .h(px(32.))
            .items_center()
            .flex_none()
            .text_size(px(12.))
            .text_color(theme::muted())
            .border_b_1()
            .border_color(theme::hairline())
            .child(
                div()
                    .id("favourites")
                    .w(STAR_W)
                    .flex_none()
                    .child(
                        Icon::new(IconName::Star)
                            .xsmall()
                            .text_color(theme::faint()),
                    )
                    .tooltip(|window, cx| {
                        Tooltip::new("Favourites, listed first").build(window, cx)
                    }),
            )
            .child(div().w(GIT_W).flex_none())
            .child(sortable("Name", Sort::Name, None))
            // Over the label of the button below it, not the button's edge.
            .child(fixed("Platform", PLATFORM_W).pl_2())
            .child(fixed("Editor version", VERSION_W))
            .child(sortable("Modified", Sort::Modified, Some(MODIFIED_W)))
            .child(div().w(MORE_W).flex_none());

        let count = self.shown.len();
        let list = if count == 0 {
            div()
                .pt_6()
                .flex()
                .justify_center()
                .text_color(theme::muted())
                .child("No project matches.")
                .into_any_element()
        } else {
            uniform_list(
                "projects",
                count,
                cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                    let now = recents::now();
                    let mut rows = Vec::with_capacity(range.len());
                    for ix in range {
                        let Some(row) = this.shown.get(ix) else {
                            continue;
                        };
                        let weak = cx.weak_entity();
                        let dir = row.0.path.clone();
                        let on: OnAction = Rc::new(move |action, _, cx| {
                            let dir = dir.clone();
                            let _ = weak.update(cx, |this, cx| this.apply(dir, action, cx));
                        });
                        rows.push(project_row(ix, row, now, busy, on));
                    }
                    rows
                }),
            )
            .flex_1()
            .px_2()
            .pt_1()
            .into_any_element()
        };
        v_flex()
            .flex_1()
            .min_h_0()
            .pb_2()
            .child(header)
            .child(list)
            .into_any_element()
    }

    fn empty_state(&self, busy: bool, cx: &mut Context<Self>) -> AnyElement {
        v_flex()
            .flex_1()
            .pt(px(64.))
            .gap_2()
            .items_center()
            .child(img(self.logo.clone()).size(px(52.)))
            .child(
                div()
                    .pt_3()
                    .text_size(px(20.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Make your first game"),
            )
            .child(div().text_color(theme::muted()).child(
                "A project holds your scenes, your assets and the C# that brings them to life.",
            ))
            .child(
                div()
                    .pt_3()
                    .child(new_project_button("first-project", busy, cx)),
            )
            .child(
                Button::new("add-existing")
                    .label("or add an existing project")
                    .link()
                    .on_click(cx.listener(|this, _, _, cx| this.add_from_disk(cx))),
            )
            .into_any_element()
    }

    fn dialog(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let draft = self.draft.as_ref()?;
        let name = draft.name.read(cx).value().trim().to_owned();
        let folder = draft.location.join(&name);
        let problem = name_problem(&name, &folder);
        let hint = match &problem {
            Some(problem) if !name.is_empty() => {
                div().text_color(theme::danger()).child(problem.clone())
            }
            // Room for the line, so the dialog does not jump as one appears.
            Some(_) => div().child("\u{00a0}"),
            None => div()
                .text_color(theme::muted())
                .child(format!("Creates {}", tilde(&folder))),
        };
        let label = |text: &'static str| div().pt_3().pb_1().text_color(theme::muted()).child(text);
        let close = |this: &mut Self, cx: &mut Context<Self>| {
            this.draft = None;
            cx.notify();
        };
        let card =
            v_flex()
                .id("new-project-dialog")
                .key_context("NewProject")
                .on_action(cx.listener(move |this, _: &CloseDialog, _, cx| close(this, cx)))
                .w(px(440.))
                .p_6()
                .rounded(px(8.))
                .bg(theme::popover())
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    div()
                        .text_size(px(18.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("New project"),
                )
                .child(div().pt_1().text_color(theme::muted()).child(
                    "A folder with a manifest, a C# project and a spinning cube to start from.",
                ))
                .child(label("Name"))
                .child(Input::new(&draft.name))
                .child(label("Location"))
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .font_family(theme::MONO)
                                .child(tilde(&draft.location)),
                        )
                        .child(
                            Button::new("change-location")
                                .label("Change…")
                                .outline()
                                .small()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_folder("Choose", cx, |hub, dir, _| {
                                        if let Some(draft) = &mut hub.draft {
                                            draft.location = dir;
                                        }
                                    })
                                })),
                        ),
                )
                .child(div().pt_2().text_size(px(12.)).child(hint))
                .child(
                    div().pt_3().child(
                        Checkbox::new("open-after")
                            .checked(draft.open_after)
                            .label("Open it in the editor when it is ready")
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                if let Some(draft) = &mut this.draft {
                                    draft.open_after = *checked;
                                }
                                cx.notify();
                            })),
                    ),
                )
                .child(
                    h_flex()
                        .pt_6()
                        .gap_2()
                        .justify_end()
                        .child(
                            Button::new("cancel-new")
                                .label("Cancel")
                                .ghost()
                                .on_click(cx.listener(move |this, _, _, cx| close(this, cx))),
                        )
                        .child(
                            Button::new("create")
                                .label("Create project")
                                .primary()
                                .disabled(problem.is_some())
                                .on_click(cx.listener(|this, _, _, cx| this.create(cx))),
                        ),
                );
        Some(
            div()
                .id("dialog-backdrop")
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .bg(gpui_kit::rgba(0x0000_0099))
                .occlude()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| close(this, cx)),
                )
                .child(card)
                .into_any_element(),
        )
    }

    fn activity(&mut self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let task = self.task.as_ref()?;
        let (mark, title, detail) = (
            status_mark(task.state),
            status_title(task),
            status_detail(task),
        );
        let running = task.state == State::Running;
        let step = task.step().filter(|_| running);
        let export = match (task.state, &task.kind) {
            (State::Done, Kind::Export { out, .. }) => Some(out.clone()),
            _ => None,
        };
        let cancellable = running && task.kind != Kind::Edit;
        let lines = task.line_count();
        let received = task.received();
        if self.show_output && received != self.followed {
            self.followed = received;
            if let Some(last) = lines.checked_sub(1) {
                self.output
                    .scroll_to_item(last, gpui_kit::ScrollStrategy::Bottom);
            }
        }

        let actions = h_flex()
            .gap_2()
            .items_center()
            .child(
                Button::new("toggle-output")
                    .label(if self.show_output {
                        "Hide output"
                    } else {
                        "Show output"
                    })
                    .ghost()
                    .small()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_output = !this.show_output;
                        this.followed = 0;
                        cx.notify();
                    })),
            )
            .children(export.map(|out| {
                Button::new("show-game")
                    .label("Show the game")
                    .icon(IconName::ExternalLink)
                    .primary()
                    .small()
                    .on_click(move |_, _, _| reveal(&out))
            }))
            .child(if running {
                Button::new("cancel-task")
                    .label("Cancel")
                    .outline()
                    .small()
                    .when(!cancellable, |this| this.invisible())
                    .on_click(cx.listener(|this, _, _, cx| {
                        if let Some(task) = &mut this.task {
                            task.cancel();
                        }
                        cx.notify();
                    }))
            } else {
                Button::new("dismiss-task")
                    .label("Dismiss")
                    .outline()
                    .small()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.task = None;
                        this.show_output = false;
                        cx.notify();
                    }))
            });

        let summary = v_flex()
            .flex_1()
            .min_w_0()
            .gap_0p5()
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(div().w(px(18.)).flex_none().child(mark))
                    .child(div().font_weight(FontWeight::MEDIUM).child(title)),
            )
            .when(!detail.is_empty(), |this| {
                this.child(
                    div()
                        .pl(px(26.))
                        .truncate()
                        .text_size(px(12.))
                        .text_color(theme::muted())
                        .child(detail),
                )
            });

        let output = self.show_output.then(|| {
            div()
                .h(px(200.))
                .rounded(px(6.))
                .bg(theme::chrome())
                .py_2()
                .font_family(theme::MONO)
                .text_size(px(11.5))
                .text_color(theme::muted())
                .child(
                    uniform_list(
                        "output",
                        lines,
                        cx.processor(|this, range: std::ops::Range<usize>, _, _| {
                            let Some(task) = &this.task else {
                                return Vec::new();
                            };
                            let start = range.start;
                            task.lines(range)
                                .into_iter()
                                .enumerate()
                                .map(|(offset, line)| {
                                    div()
                                        .id(("line", start + offset))
                                        .px_3()
                                        .whitespace_nowrap()
                                        .child(line)
                                        .into_any_element()
                                })
                                .collect::<Vec<AnyElement>>()
                        }),
                    )
                    .track_scroll(&self.output)
                    .size_full(),
                )
        });

        Some(
            panel()
                .flex_none()
                .px_4()
                .py_3()
                .gap_2()
                .child(
                    h_flex()
                        .gap_4()
                        .items_center()
                        .child(summary)
                        .child(actions),
                )
                .children(step.map(|step| {
                    Progress::new("task-progress")
                        .value((step.index as f32 - 0.5) / step.of as f32 * 100.)
                        .xsmall()
                }))
                .children(output)
                .into_any_element(),
        )
    }
}

/// "New project", off with the reason while a task runs.
fn new_project_button(id: &'static str, busy: bool, cx: &mut Context<Hub>) -> Button {
    Button::new(id)
        .label("New project")
        .icon(IconName::Plus)
        .primary()
        .disabled(busy)
        .when(busy, |this| this.tooltip(WAIT))
        .on_click(cx.listener(|this, _, window, cx| this.new_draft(window, cx)))
}

/// A raised region on the chrome: the sidebar's pages, the projects, the
/// activity. A fill and no outline, so regions read by space between them.
fn panel() -> Div {
    v_flex().bg(theme::surface()).rounded(px(8.))
}

fn learn() -> AnyElement {
    let card = |icon: IconName, title: &'static str, about: &'static str, url: &'static str| {
        h_flex()
            .id(title)
            .px_4()
            .py_3()
            .gap_4()
            .items_center()
            .rounded(px(6.))
            .cursor_pointer()
            .hover(|this| this.bg(theme::raised()))
            .child(
                Icon::new(icon)
                    .with_size(px(20.))
                    .text_color(theme::accent()),
            )
            .child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .gap_0p5()
                    .child(
                        div()
                            .text_size(px(14.))
                            .font_weight(FontWeight::MEDIUM)
                            .child(title),
                    )
                    .child(div().text_color(theme::muted()).child(about)),
            )
            .child(
                Icon::new(IconName::ExternalLink)
                    .small()
                    .text_color(theme::faint()),
            )
            .on_click(move |_, _, cx| cx.open_url(url))
    };
    v_flex()
        .px_5()
        .pt_4()
        .gap_1()
        .child(
            div()
                .text_size(px(20.))
                .font_weight(FontWeight::SEMIBOLD)
                .child("Learn"),
        )
        .child(
            div()
                .pb_4()
                .text_color(theme::muted())
                .child("Where to go next."),
        )
        .child(card(
            IconName::Lightbulb,
            "Getting started",
            "Make a project, write a Behaviour, and run it.",
            DOCS,
        ))
        .child(card(
            IconName::Globe,
            "Roadmap",
            "What is built, what is next, and what is not yet.",
            ROADMAP,
        ))
        .child(card(
            IconName::Terminal,
            "Source",
            "Read the engine, file an issue, or send a fix.",
            GITHUB,
        ))
        .child(card(
            IconName::MessageCircle,
            "Discord",
            "Ask questions and show what you made.",
            DISCORD,
        ))
        .into_any_element()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Action {
    Open,
    Build,
    Export(Platform),
    Reveal,
    CopyPath,
    Favourite,
    Target(Platform),
    Forget,
}

/// What a row reports a control was used for. The hub's applies it to the
/// row's project; a test's records it.
type OnAction = Rc<dyn Fn(Action, &mut Window, &mut App)>;

/// A row's control, in a cell that ends the press it receives: see the
/// module docs.
fn guarded(width: Pixels) -> Div {
    div()
        .w(width)
        .flex_none()
        .flex()
        .items_center()
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
}

/// One entry of a row's menu, as data, so a test can find an entry by what
/// it says.
enum Entry {
    Item {
        label: &'static str,
        icon: Option<IconName>,
        action: Action,
        /// Starts a task, so it is off while one runs.
        task: bool,
        danger: bool,
    },
    Label(&'static str),
    Separator,
}

fn row_menu(missing: bool) -> Vec<Entry> {
    let item = |label, icon, action, task| Entry::Item {
        label,
        icon,
        action,
        task,
        danger: false,
    };
    let mut entries = Vec::new();
    if !missing {
        entries.push(item(
            "Open in the editor",
            Some(IconName::Play),
            Action::Open,
            true,
        ));
        entries.push(Entry::Separator);
        entries.push(Entry::Label("Export a playable game"));
        for platform in Platform::ALL {
            entries.push(item(
                platform_label(platform),
                Some(IconName::Box),
                Action::Export(platform),
                true,
            ));
        }
        entries.push(Entry::Separator);
        entries.push(item(
            "Build scripts",
            Some(IconName::Terminal),
            Action::Build,
            true,
        ));
        entries.push(item(
            reveal_label(),
            Some(IconName::Folder),
            Action::Reveal,
            false,
        ));
        entries.push(item("Copy path", None, Action::CopyPath, false));
        entries.push(Entry::Separator);
    }
    entries.push(Entry::Item {
        label: "Remove from list",
        icon: None,
        action: Action::Forget,
        task: false,
        danger: true,
    });
    entries
}

fn build_row_menu(mut menu: PopupMenu, missing: bool, busy: bool, on: &OnAction) -> PopupMenu {
    menu = menu.min_w(px(220.));
    if busy && !missing {
        menu = menu.label(WAIT).separator();
    }
    for entry in row_menu(missing) {
        menu = match entry {
            Entry::Item {
                label,
                icon,
                action,
                task,
                danger,
            } => {
                let on = on.clone();
                let mut item = PopupMenuItem::new(label)
                    .disabled(task && busy)
                    .on_click(move |_, window, cx| on(action, window, cx));
                if let Some(icon) = icon {
                    item = item.icon(icon);
                }
                if danger {
                    item = item.danger();
                }
                menu.item(item)
            }
            Entry::Label(text) => menu.label(text),
            Entry::Separator => menu.separator(),
        };
    }
    menu
}

fn project_row(
    ix: usize,
    (recent, details): &(Recent, Details),
    now: u64,
    busy: bool,
    on: OnAction,
) -> AnyElement {
    let missing = details.missing;
    let opens = !missing && !busy;

    let star = {
        let on = on.clone();
        let favourite = recent.favourite;
        div()
            .id(("star", ix))
            .test_support()
            .size(px(28.))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(4.))
            .cursor_pointer()
            .hover(|this| this.bg(theme::pressed()))
            .child(
                Icon::new(if favourite {
                    IconName::StarFill
                } else {
                    IconName::Star
                })
                .small()
                .text_color(if favourite {
                    theme::warning()
                } else {
                    theme::faint()
                }),
            )
            .tooltip(move |window, cx| {
                Tooltip::new(if favourite {
                    "Remove from favourites"
                } else {
                    "Add to favourites"
                })
                .build(window, cx)
            })
            .on_click(move |_, window, cx| on(Action::Favourite, window, cx))
    };

    let git = details.git.then(|| {
        div()
            .id(("git", ix))
            .child(
                Icon::new(IconName::GitBranch)
                    .small()
                    .text_color(theme::muted()),
            )
            .tooltip(|window, cx| Tooltip::new("In a git repository").build(window, cx))
    });

    let name = v_flex()
        .id(("name", ix))
        .test_support()
        .flex_1()
        .min_w_0()
        .gap_0p5()
        .child(
            h_flex()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(px(13.5))
                        .text_color(if missing {
                            theme::faint()
                        } else {
                            theme::text()
                        })
                        .child(details.name.clone()),
                )
                .when(missing, |this| {
                    this.child(
                        div()
                            .flex_none()
                            .text_size(px(12.))
                            .text_color(theme::danger())
                            .child("Folder not found"),
                    )
                }),
        )
        .child(
            div()
                .truncate()
                .text_size(px(12.))
                .text_color(theme::muted())
                .child(tilde(&recent.path)),
        );

    let platform = (!missing).then(|| {
        let target = recent.target();
        let on = on.clone();
        Button::new(("platform", ix))
            .label(platform_label(target))
            .ghost()
            .small()
            .text_color(theme::muted())
            .dropdown_caret(true)
            .tooltip("What this project's Export builds for")
            .dropdown_menu(move |mut menu, _, _| {
                for platform in Platform::ALL {
                    let on = on.clone();
                    menu = menu.item(
                        PopupMenuItem::new(platform_label(platform))
                            .checked(platform == target)
                            .on_click(move |_, window, cx| {
                                on(Action::Target(platform), window, cx)
                            }),
                    );
                }
                menu
            })
    });

    let modified = details
        .modified
        .map_or_else(|| "—".to_owned(), |at| recents::ago(at, now));

    let more = {
        let on = on.clone();
        Button::new(("more", ix))
            .icon(IconName::Ellipsis)
            .ghost()
            .small()
            .tooltip("More")
            .dropdown_menu(move |menu, _, _| build_row_menu(menu, missing, busy, &on))
    };

    h_flex()
        .id(("row", ix))
        .w_full()
        .h(ROW_HEIGHT)
        .px_3()
        .items_center()
        .rounded(px(6.))
        .hover(|this| this.bg(theme::raised()))
        .when(opens, |this| this.cursor_pointer())
        .child(guarded(STAR_W).child(star))
        .child(div().w(GIT_W).flex_none().children(git))
        .child(name)
        .child(guarded(PLATFORM_W).children(platform))
        .child(
            div()
                .w(VERSION_W)
                .flex_none()
                .text_color(theme::muted())
                .when(!missing, |this| this.child(env!("CARGO_PKG_VERSION"))),
        )
        .child(
            div()
                .w(MODIFIED_W)
                .flex_none()
                .text_color(theme::muted())
                .when(!missing, |this| this.child(modified)),
        )
        .child(guarded(MORE_W).justify_end().child(more))
        .on_click(move |_, window, cx| {
            if opens {
                on(Action::Open, window, cx);
            }
        })
        .into_any_element()
}

fn status_mark(state: State) -> AnyElement {
    match state {
        State::Running => Spinner::new()
            .small()
            .color(theme::accent())
            .into_any_element(),
        State::Done => Icon::new(IconName::CircleCheck)
            .small()
            .text_color(theme::success())
            .into_any_element(),
        State::Failed => Icon::new(IconName::CircleX)
            .small()
            .text_color(theme::danger())
            .into_any_element(),
        State::Cancelled => Icon::new(IconName::CircleX)
            .small()
            .text_color(theme::faint())
            .into_any_element(),
    }
}

fn status_title(task: &Task) -> String {
    match (&task.kind, task.state) {
        (_, State::Running) => format!("{}…", task.title),
        (Kind::Edit, State::Done) => "The editor closed".to_owned(),
        (Kind::Export { platform, .. }, State::Done) => {
            format!("The {} build is ready", platform_label(*platform))
        }
        (_, State::Done) => format!("{} — done", task.title),
        (_, State::Failed) => format!("{} — failed", task.title),
        (_, State::Cancelled) => format!("{} — cancelled", task.title),
    }
}

fn status_detail(task: &Task) -> String {
    match (&task.kind, task.state) {
        (_, State::Running) => match task.step() {
            Some(step) => format!("Step {} of {}: {}", step.index, step.of, step.what),
            None if task.kind == Kind::Edit => {
                "The first launch compiles the engine, which takes a few minutes.".to_owned()
            }
            None => task.last_line().unwrap_or_default(),
        },
        (Kind::Export { out, .. }, State::Done) => tilde(out),
        (_, State::Failed) => task
            .last_line()
            .map(|line| line.trim_start_matches("orrin: ").to_owned())
            .unwrap_or_default(),
        _ => String::new(),
    }
}

fn platform_label(platform: Platform) -> &'static str {
    match platform {
        Platform::Mac => "macOS",
        Platform::Linux => "Linux",
        Platform::Windows => "Windows",
    }
}

/// Why `name` cannot be created at `folder`, or `None` when it can. The CLI
/// checks again and has the last word; this is so the button can say no
/// before it is pressed.
fn name_problem(name: &str, folder: &Path) -> Option<String> {
    if name.is_empty() {
        return Some("Give it a name.".to_owned());
    }
    if !name.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return Some("Start the name with a letter.".to_owned());
    }
    if let Some(bad) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '-' || *c == '_' || *c == ' '))
    {
        return Some(format!(
            "`{bad}` cannot be in a project name; use letters, digits, - and _."
        ));
    }
    if folder.exists() && std::fs::read_dir(folder).is_ok_and(|mut dir| dir.next().is_some()) {
        return Some(format!("There is already a folder called {name} there."));
    }
    None
}

/// Where a new project goes: beside the most recent one, else `~/Orrin`.
fn default_location(recents: &Recents) -> PathBuf {
    recents
        .projects
        .iter()
        .find(|recent| !recent.is_missing())
        .and_then(|recent| recent.path.parent().map(Path::to_path_buf))
        .or_else(|| home().map(|home| home.join("Orrin")))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

/// `path` with the home directory written as `~`, which is how people read it.
fn tilde(path: &Path) -> String {
    match home().and_then(|home| path.strip_prefix(home).ok().map(Path::to_path_buf)) {
        Some(rest) if !cfg!(windows) => format!("~/{}", rest.display()),
        _ => path.display().to_string(),
    }
}

fn reveal_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "Show in Finder"
    } else if cfg!(windows) {
        "Show in Explorer"
    } else {
        "Show in Files"
    }
}

fn reveal(path: &Path) {
    let mut command = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(windows) {
        std::process::Command::new("explorer")
    } else {
        std::process::Command::new("xdg-open")
    };
    let _ = command.arg(path).spawn();
}

/// The `orrin` CLI the hub drives: the one beside it, as an install lays them
/// out and as cargo builds them, else whatever `orrin` is on the PATH.
fn find_cli() -> Result<PathBuf, String> {
    let name = format!("orrin{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe()
        .ok()
        .map(|exe| exe.canonicalize().unwrap_or(exe))
        .and_then(|exe| exe.parent().map(|dir| dir.join(&name)))
        .filter(|cli| cli.is_file());
    if let Some(cli) = beside {
        return Ok(cli);
    }
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(&name))
            .find(|cli| cli.is_file())
    });
    on_path.ok_or_else(|| {
        "The hub runs everything through the `orrin` command, and it is not beside the hub or \
         on your PATH. Build it with `cargo build -p orrin-cli`."
            .to_owned()
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use gpui_kit::test::TestWindowExt;
    use gpui_kit::{Bounds, TestAppContext, WindowBounds, WindowOptions, point, size};

    use super::*;

    #[test]
    fn a_name_the_cli_would_refuse_is_refused_before_create_is_pressed() {
        let dir = tempfile::tempdir().unwrap();
        assert!(name_problem("", dir.path()).is_some());
        assert!(name_problem("1st", &dir.path().join("1st")).is_some());
        assert!(
            name_problem("a/b", &dir.path().join("a/b"))
                .unwrap()
                .contains('/')
        );
        assert_eq!(
            name_problem("space-shooter", &dir.path().join("space-shooter")),
            None
        );

        std::fs::create_dir_all(dir.path().join("taken")).unwrap();
        std::fs::write(dir.path().join("taken/file"), b"").unwrap();
        assert!(
            name_problem("taken", &dir.path().join("taken"))
                .unwrap()
                .contains("already")
        );
    }

    /// One project's row alone in a window, recording what it reports.
    struct OneRow {
        row: (Recent, Details),
        chosen: Rc<RefCell<Option<Action>>>,
    }

    impl Render for OneRow {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let chosen = self.chosen.clone();
            let on: OnAction = Rc::new(move |action, _, _| *chosen.borrow_mut() = Some(action));
            div()
                .size_full()
                .pt_4()
                .child(project_row(0, &self.row, 0, false, on))
        }
    }

    /// Where a click lands: a row's own element, or a numbered entry of the
    /// menu that is open.
    enum Click {
        On(gpui_kit::ElementId),
        Menu(usize),
    }

    /// Draw one project's row, click each target in turn through the window's
    /// own hit testing, and return the action the row reported.
    fn clicked_through(cx: &mut TestAppContext, steps: &[Click]) -> Option<Action> {
        let dir = tempfile::tempdir().unwrap();
        let row = (
            Recent {
                path: dir.path().to_path_buf(),
                platform: Some(Platform::Mac),
                ..Default::default()
            },
            Details {
                name: "game".to_owned(),
                missing: false,
                git: true,
                modified: Some(0),
            },
        );
        let chosen = Rc::new(RefCell::new(None));
        let handle = cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds {
                    origin: point(px(0.), px(0.)),
                    size: size(px(1100.), px(700.)),
                })),
                ..Default::default()
            };
            let chosen = chosen.clone();
            gpui_kit::open_window(options, cx, move |_, cx| cx.new(|_| OneRow { row, chosen }))
                .expect("a test window opens")
                .0
        });
        cx.update_window(handle, |_, window, cx| {
            window.render_frame(cx);
            for step in steps {
                match step {
                    Click::On(id) => window.click(id.clone(), cx),
                    Click::Menu(index) => window.within("popup-menu").click(*index, cx),
                }
            }
        })
        .unwrap();
        chosen.borrow_mut().take()
    }

    /// Where `label` sits in a row's menu, counted as the menu counts.
    fn menu_entry(label: &str) -> usize {
        row_menu(false)
            .iter()
            .position(|entry| matches!(entry, Entry::Item { label: l, .. } if *l == label))
            .unwrap_or_else(|| panic!("`{label}` is not in the row's menu"))
    }

    /// Every control on a row must receive its own click, and a click anywhere
    /// else on the row opens the project.
    #[gpui_kit::test]
    fn each_control_on_a_row_receives_its_click_and_the_rest_opens_it(cx: &mut TestAppContext) {
        let at = |name: &'static str| Click::On((name, 0usize).into());
        assert_eq!(clicked_through(cx, &[at("name")]), Some(Action::Open));
        assert_eq!(clicked_through(cx, &[at("star")]), Some(Action::Favourite));
        assert_eq!(
            clicked_through(cx, &[at("platform"), Click::Menu(2)]),
            Some(Action::Target(Platform::Windows))
        );
        assert_eq!(
            clicked_through(
                cx,
                &[at("more"), Click::Menu(menu_entry("Remove from list"))]
            ),
            Some(Action::Forget)
        );
        assert_eq!(
            clicked_through(cx, &[at("more"), Click::Menu(menu_entry("Linux"))]),
            Some(Action::Export(Platform::Linux))
        );
    }
}
