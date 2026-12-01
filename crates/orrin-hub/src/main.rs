//! Orrin Hub: create, open and export projects without a terminal.
//!
//! A window over the `orrin` CLI and nothing more — every button runs an
//! `orrin` command, so the hub can never do something the CLI does not, and
//! a user who outgrows it already knows the commands it was running.

mod app;
mod assets;
mod recents;
mod task;
mod theme;

use gpui_kit::component::TitleBar;
use gpui_kit::{
    AppContext, Bounds, KeyBinding, Menu, MenuItem, TitlebarOptions, WindowBounds, WindowOptions,
    actions, px, size,
};

actions!(hub, [Quit]);

fn main() {
    gpui_kit::application()
        .with_assets(assets::Assets)
        .run(|cx| {
            gpui_kit::init(cx);
            theme::apply(cx);
            app::bind(cx);

            cx.on_action(|_: &Quit, cx| cx.quit());
            cx.bind_keys([KeyBinding::new("cmd-q", Quit, None)]);
            cx.set_menus(
                [Menu::new("Orrin Hub").items([MenuItem::action("Quit Orrin Hub", Quit)])],
            );
            // A launcher is its one window: closing it is quitting, on macOS
            // too, where an app otherwise outlives its last window.
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();

            let bounds = Bounds::centered(None, size(px(1180.), px(720.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(860.), px(480.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Orrin Hub".into()),
                    ..TitleBar::title_bar_options()
                }),
                ..TitleBar::window_options()
            };
            gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| app::Hub::new(window, cx))
            })
            .expect("the hub's window opens");
            cx.activate(true);
        });
}
