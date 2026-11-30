//! The engine's own `NSView`, inserted directly below GPUI's in the same window.
//!
//! GPUI's `surface()` element composites only 8-bit 4:2:0 YUV video frames,
//! so the viewport is not drawn through GPUI at all. The window's GPUI layer is
//! transparent and the engine presents to a `CAMetalLayer` underneath it, with
//! its own drawable and its own pacing — the overlay arrangement the egui
//! editor has, where the middle of the window paints nothing. The panels cover
//! the edges of the engine's frame.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{NSAutoresizingMaskOptions, NSView, NSWindowOrderingMode};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

pub struct EngineView {
    view: Retained<NSView>,
}

impl EngineView {
    pub fn below(window: &gpui_kit::Window) -> Self {
        let handle = HasWindowHandle::window_handle(window).expect("GPUI's window has a handle");
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            unreachable!("a macOS window is an AppKit one");
        };
        let mtm = MainThreadMarker::new().expect("GPUI opens windows on the main thread");
        // SAFETY: GPUI's AppKit handle is its live native view, owned by the
        // window, which outlives this borrow.
        let gpui_view: &NSView = unsafe { handle.ns_view.cast::<NSView>().as_ref() };
        // SAFETY: on the main thread, against a view the window keeps alive.
        let content = unsafe { gpui_view.superview() }
            .expect("GPUI's view sits inside the window's content view");

        let view = NSView::initWithFrame(NSView::alloc(mtm), content.bounds());
        view.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        content.addSubview_positioned_relativeTo(
            &view,
            NSWindowOrderingMode::Below,
            Some(gpui_view),
        );
        Self { view }
    }

    pub fn ns_view(&self) -> NonNull<c_void> {
        NonNull::from(&*self.view).cast()
    }
}
