//! The engine's own `wl_surface`, a subsurface placed directly below GPUI's.
//!
//! The Wayland half of what `host.rs` is on macOS, for the same reason: GPUI
//! cannot composite the engine's frame, so the window's GPUI surface is
//! transparent where the viewport is and the compositor shows the engine's
//! surface through it. The engine presents to that surface through Vulkan, with
//! its own swapchain and its own pacing (the subsurface is desynchronized), and
//! GPUI's popups still draw over it because it is below. It is sized with
//! `wp_viewport` in the window's logical pixels while its buffers are the
//! viewport's device pixels, which is how fractional scales stay sharp.
//!
//! Everything here is a request on GPUI's own connection, through a queue of
//! our own: GPUI reads the socket, and what lands on that queue is dispatched
//! once a frame. A position, which a subsurface takes from its parent's next
//! commit, is followed by a GPUI redraw so that commit comes.
//!
//! The look's raw motion is `zwp_relative_pointer_v1` and its held cursor is a
//! `zwp_pointer_constraints_v1` lock, both on a `wl_pointer` of our own on the
//! seat GPUI uses; the cursor is hidden only where `wp_cursor_shape_v1` can put
//! it back. X11 has no stacking below a parent, so the editor needs Wayland.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;

use orrin_core::gfx::BackendChoice;
use orrin_core::gfx::vulkan::VulkanRenderer;
use orrin_core::scene::PresentSettings;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use vulkano::instance::Instance;
use vulkano::instance::debug::DebugUtilsMessenger;
use vulkano::swapchain::Surface;
use wayland_backend::client::{Backend, ObjectId};
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_pointer::{self, WlPointer};
use wayland_client::protocol::wl_region::WlRegion;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::{self, WlSeat};
use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
use wayland_client::protocol::wl_subsurface::WlSubsurface;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::{
    Shape, WpCursorShapeDeviceV1,
};
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::{
    Lifetime, ZwpPointerConstraintsV1,
};
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::{
    self, ZwpRelativePointerV1,
};
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use wayland_protocols_plasma::appmenu::client::org_kde_kwin_appmenu::OrgKdeKwinAppmenu;
use wayland_protocols_plasma::appmenu::client::org_kde_kwin_appmenu_manager::OrgKdeKwinAppmenuManager;

pub struct EngineView {
    surface: WlSurface,
    subsurface: WlSubsurface,
    viewport: WpViewport,
    display: NonNull<c_void>,
    instance: Arc<Instance>,
    messenger: Option<DebugUtilsMessenger>,
    seat: Rc<RefCell<Seat>>,
}

impl EngineView {
    pub const BACKEND: BackendChoice = BackendChoice::Vulkan;

    /// The view under `window`, and the Vulkan instance it presents through,
    /// validating as `validation` (the user's saved choice) and the
    /// environment decide.
    pub fn below(window: &gpui_kit::Window, validation: Option<bool>) -> Self {
        Self::try_below(window, validation).unwrap_or_else(|reason| {
            tracing::error!("the editor cannot start: {reason}");
            std::process::exit(1);
        })
    }

    fn try_below(window: &gpui_kit::Window, validation: Option<bool>) -> Result<Self, String> {
        let handle = HasWindowHandle::window_handle(window).map_err(|err| err.to_string())?;
        let display = HasDisplayHandle::display_handle(window).map_err(|err| err.to_string())?;
        let (RawWindowHandle::Wayland(handle), RawDisplayHandle::Wayland(display)) =
            (handle.as_raw(), display.as_raw())
        else {
            return Err(
                "the editor needs a Wayland session on Linux; X11 cannot place the \
                        viewport under GPUI's window"
                    .into(),
            );
        };
        let display = display.display;

        // SAFETY: GPUI's display outlives every window it opened, and this
        // connection only borrows it: dropping it never closes the display.
        let backend = unsafe { Backend::from_foreign_display(display.as_ptr().cast()) };
        let conn = Connection::from_backend(backend);
        let (globals, mut queue) =
            registry_queue_init::<Seat>(&conn).map_err(|err| err.to_string())?;
        let qh = queue.handle();

        // SAFETY: GPUI's handle is its window's live `wl_surface`, which
        // outlives this view: the workspace that owns the view is the window's.
        let parent =
            unsafe { ObjectId::from_ptr(WlSurface::interface(), handle.surface.as_ptr().cast()) }
                .and_then(|id| WlSurface::from_id(&conn, id))
                .map_err(|_| "GPUI's surface is not a live wl_surface".to_string())?;

        let compositor: WlCompositor = bind(&globals, &qh, 4, "wl_compositor")?;
        let subcompositor: WlSubcompositor = bind(&globals, &qh, 1, "wl_subcompositor")?;
        let viewporter: WpViewporter = bind(&globals, &qh, 1, "wp_viewporter")?;

        let surface = compositor.create_surface(&qh, ());
        let none = compositor.create_region(&qh, ());
        surface.set_input_region(Some(&none));
        none.destroy();
        let viewport = viewporter.get_viewport(&surface, &qh, ());
        let subsurface = subcompositor.get_subsurface(&surface, &parent, &qh, ());
        subsurface.place_below(&parent);
        subsurface.set_desync();
        surface.commit();

        let seat: Option<WlSeat> = bind(&globals, &qh, 5, "wl_seat").ok();
        let mut state = Seat::default();
        queue.roundtrip(&mut state).map_err(|err| err.to_string())?;
        let pointer = seat
            .filter(|_| state.has_pointer)
            .map(|seat| seat.get_pointer(&qh, ()));
        let relative = pointer.as_ref().and_then(|pointer| {
            let manager: ZwpRelativePointerManagerV1 =
                bind(&globals, &qh, 1, "zwp_relative_pointer_manager_v1").ok()?;
            Some(manager.get_relative_pointer(pointer, &qh, ()))
        });
        let shape = pointer.as_ref().and_then(|pointer| {
            let manager: WpCursorShapeManagerV1 =
                bind(&globals, &qh, 1, "wp_cursor_shape_manager_v1").ok()?;
            Some(manager.get_pointer(pointer, &qh, ()))
        });
        let constraints = bind(&globals, &qh, 1, "zwp_pointer_constraints_v1").ok();
        let appmenus = bind(&globals, &qh, 2, "org_kde_kwin_appmenu_manager").ok();
        if relative.is_none() || constraints.is_none() {
            tracing::warn!(
                "this compositor has no relative pointer or pointer lock; \
                 a look in the viewport stops at the window's edge"
            );
        }
        conn.flush().map_err(|err| err.to_string())?;

        state.conn = Some(conn);
        state.queue = Some(queue);
        state.parent = Some(parent);
        state.pointer = pointer;
        state.relative = relative;
        state.shape = shape;
        state.constraints = constraints;
        state.appmenus = appmenus;

        let validate = orrin_core::app::validation_wanted(validation);
        let (instance, messenger) = orrin_core::app::create_vulkan_instance(window, validate);
        Ok(Self {
            surface,
            subsurface,
            viewport,
            display: display.cast(),
            instance,
            messenger,
            seat: Rc::new(RefCell::new(state)),
        })
    }

    /// A renderer presenting to this view, which must outlive it.
    pub fn renderer(
        &self,
        extent: [u32; 2],
        present: PresentSettings,
    ) -> Result<VulkanRenderer, String> {
        // SAFETY: both are live and outlive the surface: the display is
        // GPUI's, and the `wl_surface` is this view's, which the workspace
        // drops after its renderer.
        let surface = unsafe {
            Surface::from_wayland(
                self.instance.clone(),
                self.display.as_ptr().cast(),
                self.surface.id().as_ptr().cast(),
                None,
            )
        }
        .map_err(|err| err.to_string())?;
        Ok(VulkanRenderer::new(
            &self.instance,
            surface,
            extent,
            present,
        ))
    }

    pub fn validating(&self) -> bool {
        self.messenger.is_some()
    }

    /// Tell the compositor the window's menus are served at `path` by
    /// `service` on the session bus, or return false where it cannot be told.
    pub fn announce_menu(&self, service: &str, path: &str) -> bool {
        let mut seat = self.seat.borrow_mut();
        let (Some(manager), Some(parent), Some(queue)) =
            (&seat.appmenus, &seat.parent, &seat.queue)
        else {
            return false;
        };
        let appmenu = manager.create(parent, &queue.handle(), ());
        appmenu.set_address(service.to_owned(), path.to_owned());
        seat.appmenu = Some(appmenu);
        seat.flush();
        true
    }

    /// Lay the view over `frame`, given in the window's logical pixels from
    /// its top left as GPUI measures, or shrink it to a pixel under GPUI's
    /// corner when no viewport is on screen.
    pub fn place(
        &self,
        frame: Option<gpui_kit::Bounds<gpui_kit::Pixels>>,
        window: &mut gpui_kit::Window,
    ) {
        let (x, y, width, height) = match frame {
            Some(frame) => (
                f32::from(frame.origin.x).round() as i32,
                f32::from(frame.origin.y).round() as i32,
                (f32::from(frame.size.width).round() as i32).max(1),
                (f32::from(frame.size.height).round() as i32).max(1),
            ),
            None => (0, 0, 1, 1),
        };
        self.subsurface.set_position(x, y);
        self.viewport.set_destination(width, height);
        self.surface.commit();
        self.seat.borrow().flush();
        window.refresh();
    }
}

impl Drop for EngineView {
    fn drop(&mut self) {
        self.viewport.destroy();
        self.subsurface.destroy();
        self.surface.destroy();
        self.seat.borrow().flush();
    }
}

/// What the view's queue hears, and the pointer objects that hear it.
#[derive(Default)]
struct Seat {
    conn: Option<Connection>,
    queue: Option<EventQueue<Seat>>,
    parent: Option<WlSurface>,
    pointer: Option<WlPointer>,
    relative: Option<ZwpRelativePointerV1>,
    shape: Option<WpCursorShapeDeviceV1>,
    constraints: Option<ZwpPointerConstraintsV1>,
    lock: Option<ZwpLockedPointerV1>,
    appmenus: Option<OrgKdeKwinAppmenuManager>,
    appmenu: Option<OrgKdeKwinAppmenu>,
    has_pointer: bool,
    /// The latest `enter`'s, which setting the cursor has to name.
    entered: Option<u32>,
    motion: (f64, f64),
}

impl Seat {
    fn dispatch(&mut self) {
        let Some(mut queue) = self.queue.take() else {
            return;
        };
        if let Err(err) = queue.dispatch_pending(self) {
            tracing::warn!("the viewport's Wayland queue failed: {err}");
        }
        self.queue = Some(queue);
    }

    fn flush(&self) {
        if let Some(conn) = &self.conn {
            let _ = conn.flush();
        }
    }

    fn hold(&mut self, held: bool) {
        self.dispatch();
        let (Some(pointer), Some(parent), Some(queue)) = (&self.pointer, &self.parent, &self.queue)
        else {
            return;
        };
        if held {
            if let (Some(constraints), None) = (&self.constraints, &self.lock) {
                self.lock = Some(constraints.lock_pointer(
                    parent,
                    pointer,
                    None,
                    Lifetime::Persistent,
                    &queue.handle(),
                    (),
                ));
            }
            if let (Some(_), Some(serial)) = (&self.shape, self.entered) {
                pointer.set_cursor(serial, None, 0, 0);
            }
        } else {
            if let Some(lock) = self.lock.take() {
                lock.destroy();
            }
            if let (Some(shape), Some(serial)) = (&self.shape, self.entered) {
                shape.set_shape(serial, Shape::Default);
            }
        }
        self.flush();
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        if let Some(lock) = self.lock.take() {
            lock.destroy();
        }
        if let Some(appmenu) = self.appmenu.take() {
            appmenu.release();
        }
        if let Some(relative) = self.relative.take() {
            relative.destroy();
        }
        if let Some(shape) = self.shape.take() {
            shape.destroy();
        }
        if let Some(pointer) = self.pointer.take() {
            pointer.release();
        }
        self.flush();
    }
}

fn bind<I>(
    globals: &GlobalList,
    qh: &QueueHandle<Seat>,
    version: u32,
    name: &str,
) -> Result<I, String>
where
    I: Proxy + 'static,
    Seat: Dispatch<I, ()>,
{
    globals
        .bind(qh, 1..=version, ())
        .map_err(|_| format!("the compositor has no {name}"))
}

/// The mouse's raw motion since it was last taken, unaccelerated, as the winit
/// host reads it, and still arriving while the pointer is locked.
pub struct RawMotion {
    seat: Rc<RefCell<Seat>>,
}

impl RawMotion {
    pub fn install(view: &EngineView) -> Self {
        Self {
            seat: view.seat.clone(),
        }
    }

    pub fn take(&self) -> (f32, f32) {
        let mut seat = self.seat.borrow_mut();
        seat.dispatch();
        let (x, y) = std::mem::take(&mut seat.motion);
        (x as f32, y as f32)
    }
}

/// Lock the pointer where it is and hide it, or let it go.
pub fn hold_cursor(view: &EngineView, held: bool) {
    view.seat.borrow_mut().hold(held);
}

impl Dispatch<WlRegistry, GlobalListContents> for Seat {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSeat, ()> for Seat {
    fn event(
        state: &mut Self,
        _: &WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(capabilities),
        } = event
        {
            state.has_pointer = capabilities.contains(wl_seat::Capability::Pointer);
        }
    }
}

impl Dispatch<WlPointer, ()> for Seat {
    fn event(
        state: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Enter { serial, .. } = event {
            state.entered = Some(serial);
        }
    }
}

impl Dispatch<ZwpRelativePointerV1, ()> for Seat {
    fn event(
        state: &mut Self,
        _: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwp_relative_pointer_v1::Event::RelativeMotion {
            dx_unaccel,
            dy_unaccel,
            ..
        } = event
        {
            state.motion.0 += dx_unaccel;
            state.motion.1 += dy_unaccel;
        }
    }
}

delegate_noop!(Seat: WlCompositor);
delegate_noop!(Seat: WlSubcompositor);
delegate_noop!(Seat: WlSubsurface);
delegate_noop!(Seat: WlRegion);
delegate_noop!(Seat: WpViewporter);
delegate_noop!(Seat: WpViewport);
delegate_noop!(Seat: ZwpRelativePointerManagerV1);
delegate_noop!(Seat: ZwpPointerConstraintsV1);
delegate_noop!(Seat: WpCursorShapeManagerV1);
delegate_noop!(Seat: WpCursorShapeDeviceV1);
delegate_noop!(Seat: OrgKdeKwinAppmenuManager);
delegate_noop!(Seat: OrgKdeKwinAppmenu);
delegate_noop!(Seat: ignore WlSurface);
delegate_noop!(Seat: ignore ZwpLockedPointerV1);
