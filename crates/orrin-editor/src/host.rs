//! The engine's own `NSView`, inserted directly below GPUI's in the same window.
//!
//! GPUI's `surface()` element composites only 8-bit 4:2:0 YUV video frames,
//! so the viewport is not drawn through GPUI at all. The window's GPUI layer is
//! transparent and the engine presents to a `CAMetalLayer` underneath it, with
//! its own drawable and its own pacing, so the middle of the window paints
//! nothing. The engine's view is moved to wherever the viewport panel is laid
//! out, so the frame is exactly the viewport's size and its centre is the
//! camera's.
//!
//! Also the two things a look with the mouse needs that GPUI does not give:
//! raw motion, and a cursor held in place. GPUI reports where the pointer is,
//! which stops changing at the screen's edge and stands still once the cursor
//! is held, so motion is read from AppKit's own events, as winit reads it.

use std::cell::Cell;
use std::ptr::NonNull;
use std::rc::Rc;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{
    NSAutoresizingMaskOptions, NSEvent, NSEventMask, NSView, NSWindowOrderingMode,
};
use orrin_core::gfx::BackendChoice;
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::scene::PresentSettings;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

pub struct EngineView {
    view: Retained<NSView>,
}

impl EngineView {
    pub const BACKEND: BackendChoice = BackendChoice::Metal;

    /// The view under `window`. Validation is Vulkan's, which this does not
    /// draw through.
    pub fn below(window: &gpui_kit::Window, _validation: Option<bool>) -> Self {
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
        view.setAutoresizingMask(NSAutoresizingMaskOptions::empty());
        content.addSubview_positioned_relativeTo(
            &view,
            NSWindowOrderingMode::Below,
            Some(gpui_view),
        );
        Self { view }
    }

    /// A renderer presenting to this view, which must outlive it.
    pub fn renderer(
        &self,
        extent: [u32; 2],
        present: PresentSettings,
    ) -> Result<VulkanRenderer, String> {
        VulkanRenderer::windowed_metal(NonNull::from(&*self.view).cast(), extent, present)
    }

    pub fn validating(&self) -> bool {
        false
    }

    /// Lay the view over `frame`, given in the window's points from its top
    /// left as GPUI measures, or hide it when no viewport is on screen.
    pub fn place(
        &self,
        frame: Option<gpui_kit::Bounds<gpui_kit::Pixels>>,
        _: &mut gpui_kit::Window,
    ) {
        let Some(frame) = frame else {
            self.view.setHidden(true);
            return;
        };
        // SAFETY: on the main thread, against the view this owns.
        let Some(content) = (unsafe { self.view.superview() }) else {
            return;
        };
        // AppKit's content view counts up from the bottom.
        let height = content.bounds().size.height;
        let top = f64::from(f32::from(frame.origin.y));
        let tall = f64::from(f32::from(frame.size.height));
        let rect = objc2_foundation::NSRect::new(
            objc2_foundation::NSPoint::new(
                f64::from(f32::from(frame.origin.x)),
                height - top - tall,
            ),
            objc2_foundation::NSSize::new(f64::from(f32::from(frame.size.width)), tall),
        );
        self.view.setFrame(rect);
        self.view.setHidden(false);
    }
}

/// The mouse's raw motion since it was last taken, in the units AppKit
/// reports, which keep arriving while the cursor is held.
pub struct RawMotion {
    delta: Rc<Cell<(f64, f64)>>,
    monitor: Retained<AnyObject>,
}

impl RawMotion {
    pub fn install(_: &EngineView) -> Self {
        let delta = Rc::new(Cell::new((0.0, 0.0)));
        let sink = delta.clone();
        let block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
            // SAFETY: AppKit hands a monitor a live event for the duration of
            // the call.
            let event_ref = unsafe { event.as_ref() };
            let (x, y) = sink.get();
            sink.set((x + event_ref.deltaX(), y + event_ref.deltaY()));
            event.as_ptr()
        });
        let mask = NSEventMask::MouseMoved
            | NSEventMask::LeftMouseDragged
            | NSEventMask::RightMouseDragged
            | NSEventMask::OtherMouseDragged;
        // SAFETY: the block returns the event it was given, so AppKit still
        // dispatches it, and it lives until `removeMonitor` in `Drop`.
        let monitor =
            unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &block) }
                .expect("AppKit installs a local event monitor");
        Self { delta, monitor }
    }

    pub fn take(&self) -> (f32, f32) {
        let (x, y) = self.delta.replace((0.0, 0.0));
        (x as f32, y as f32)
    }
}

impl Drop for RawMotion {
    fn drop(&mut self) {
        // SAFETY: the monitor was returned by `addLocalMonitor…` and is
        // removed once.
        unsafe { NSEvent::removeMonitor(&self.monitor) };
    }
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGAssociateMouseAndMouseCursorPosition(connected: i32) -> i32;
    fn CGDisplayHideCursor(display: u32) -> i32;
    fn CGDisplayShowCursor(display: u32) -> i32;
    fn CGMainDisplayID() -> u32;
}

/// Hold the cursor where it is and hide it, or let it go. Hiding is counted by
/// the system, so a caller changes this only when it changes.
pub fn hold_cursor(_: &EngineView, held: bool) {
    // SAFETY: plain CoreGraphics calls with no pointers, from the main thread.
    unsafe {
        CGAssociateMouseAndMouseCursorPosition(i32::from(!held));
        if held {
            CGDisplayHideCursor(CGMainDisplayID());
        } else {
            CGDisplayShowCursor(CGMainDisplayID());
        }
    }
}
