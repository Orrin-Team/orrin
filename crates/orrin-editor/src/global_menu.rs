//! The app's menus in Plasma's global menu, where macOS shows them in its menu
//! bar.
//!
//! The menus are served on the session bus as `com.canonical.dbusmenu`, the
//! protocol Plasma's Global Menu reads, and the window names where with
//! `org_kde_kwin_appmenu` (`host::EngineView::announce_menu`). They are exported
//! only when something shows them, which is when the AppMenu registrar has an
//! owner, as Qt decides it; otherwise the title bar draws them instead.
//!
//! The bus is served on zbus's own thread and knows the menus only as labels;
//! a click crosses back as an item's id, and the action is dispatched on
//! GPUI's thread to the window's focus, as a shortcut would be. The menus are
//! fixed once installed, so the layout's revision never moves.

use std::collections::HashMap;

use gpui_kit::{Action, App, OwnedMenu, OwnedMenuItem, Window};
use serde::Serialize;
use zvariant::{OwnedValue, Type, Value};

use crate::host::EngineView;

const PATH: &str = "/MenuBar";
const REGISTRAR: &str = "com.canonical.AppMenu.Registrar";

/// Kept for as long as the menus are to be served.
pub struct GlobalMenu {
    _bus: zbus::Connection,
}

/// The app's menus in the global menu, or `None` where nothing would show
/// them.
pub fn export(view: &EngineView, window: &mut Window, cx: &mut App) -> Option<GlobalMenu> {
    let menus = cx.get_menus().filter(|menus| !menus.is_empty())?;
    let mut tree = Tree::default();
    tree.items.push(Item::default());
    let roots = menus.iter().map(|menu| tree.add_menu(menu, cx)).collect();
    tree.items[0].children = Some(roots);

    let (clicks, heard) = async_channel::unbounded();
    let menu = DbusMenu {
        items: tree.items,
        clicks,
    };
    // Once, at startup, over a local socket; a bus that does not answer soon
    // leaves the menus in the title bar rather than holding up the window.
    let bus = cx
        .foreground_executor()
        .block_with_timeout(std::time::Duration::from_secs(1), serve(menu, view))
        .unwrap_or_else(|_| Err("the session bus did not answer".into()))
        .inspect_err(|reason| tracing::info!("menus in the title bar: {reason}"))
        .ok()?;

    let actions = tree.actions;
    window
        .spawn(cx, async move |cx| {
            while let Ok(id) = heard.recv().await {
                let Some(Some(action)) = actions.get(id as usize) else {
                    continue;
                };
                let action = action.boxed_clone();
                if cx
                    .update(|window, cx| window.dispatch_action(action, cx))
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
    Some(GlobalMenu { _bus: bus })
}

async fn serve(menu: DbusMenu, view: &EngineView) -> Result<zbus::Connection, String> {
    let bus = zbus::connection::Builder::session()
        .and_then(|builder| builder.serve_at(PATH, menu))
        .map_err(|err| err.to_string())?
        .build()
        .await
        .map_err(|err| err.to_string())?;
    let proxy = zbus::fdo::DBusProxy::new(&bus)
        .await
        .map_err(|err| err.to_string())?;
    let shown = proxy
        .name_has_owner(REGISTRAR.try_into().expect("a bus name"))
        .await
        .map_err(|err| err.to_string())?;
    if !shown {
        return Err("nothing on this desktop shows a global menu".into());
    }
    let service = bus
        .unique_name()
        .ok_or("the session bus gave no name")?
        .to_string();
    if !view.announce_menu(&service, PATH) {
        return Err("the compositor takes no window menus".into());
    }
    tracing::debug!("menus served to the global menu as {service}{PATH}");
    Ok(bus)
}

/// One entry of the menus, by its id: its index.
#[derive(Default)]
struct Item {
    label: String,
    disabled: bool,
    separator: bool,
    shortcut: Option<Vec<String>>,
    children: Option<Vec<i32>>,
}

#[derive(Default)]
struct Tree {
    items: Vec<Item>,
    /// The action each id runs, beside `items` since it stays on GPUI's thread.
    actions: Vec<Option<Box<dyn Action>>>,
}

impl Tree {
    fn push(&mut self, item: Item, action: Option<Box<dyn Action>>) -> i32 {
        self.actions.resize_with(self.items.len(), || None);
        self.items.push(item);
        self.actions.push(action);
        (self.items.len() - 1) as i32
    }

    fn add_menu(&mut self, menu: &OwnedMenu, cx: &App) -> i32 {
        let id = self.push(
            Item {
                label: menu.name.to_string(),
                disabled: menu.disabled,
                ..Item::default()
            },
            None,
        );
        let children = menu
            .items
            .iter()
            .filter_map(|item| match item {
                OwnedMenuItem::Separator => Some(self.push(
                    Item {
                        separator: true,
                        ..Item::default()
                    },
                    None,
                )),
                OwnedMenuItem::Submenu(menu) => Some(self.add_menu(menu, cx)),
                OwnedMenuItem::Action {
                    name,
                    action,
                    disabled,
                    ..
                } => Some(self.push(
                    Item {
                        label: name.clone(),
                        disabled: *disabled,
                        shortcut: shortcut(action.as_ref(), cx),
                        ..Item::default()
                    },
                    Some(action.boxed_clone()),
                )),
                OwnedMenuItem::SystemMenu(_) => None,
            })
            .collect();
        self.items[id as usize].children = Some(children);
        id
    }
}

/// The binding the keymap would pick for `action`, spelled as dbusmenu does:
/// modifier names, then the key.
fn shortcut(action: &dyn Action, cx: &App) -> Option<Vec<String>> {
    let keymap = cx.key_bindings();
    let keymap = keymap.borrow();
    let binding = keymap.bindings_for_action(action).next_back()?;
    let [keystroke] = binding.keystrokes() else {
        return None;
    };
    let modifiers = keystroke.modifiers();
    let mut keys: Vec<String> = [
        (modifiers.control, "Control"),
        (modifiers.alt, "Alt"),
        (modifiers.shift, "Shift"),
        (modifiers.platform, "Super"),
    ]
    .into_iter()
    .filter(|(held, _)| *held)
    .map(|(_, name)| name.to_owned())
    .collect();
    let mut key = keystroke.key().chars();
    let first = key.next()?;
    keys.push(first.to_uppercase().chain(key).collect());
    Some(keys)
}

fn owned<'a>(value: impl Into<Value<'a>>) -> OwnedValue {
    value
        .into()
        .try_to_owned()
        .expect("a menu's values hold no file descriptors")
}

/// One node of `GetLayout`'s reply: `(ia{sv}av)`, its children nested in
/// variants.
#[derive(Serialize, Type, Value, OwnedValue)]
struct Layout {
    id: i32,
    properties: HashMap<String, OwnedValue>,
    children: Vec<OwnedValue>,
}

struct DbusMenu {
    items: Vec<Item>,
    clicks: async_channel::Sender<i32>,
}

impl DbusMenu {
    fn properties(&self, id: i32, names: &[String]) -> HashMap<String, OwnedValue> {
        let Some(item) = self.items.get(id as usize) else {
            return HashMap::new();
        };
        let mut properties = HashMap::new();
        if item.separator {
            properties.insert("type".to_owned(), owned("separator"));
        } else if id != 0 {
            // dbusmenu reads `_` as the mnemonic's mark.
            properties.insert("label".to_owned(), owned(item.label.replace('_', "__")));
        }
        if item.disabled {
            properties.insert("enabled".to_owned(), owned(false));
        }
        if item.children.is_some() {
            properties.insert("children-display".to_owned(), owned("submenu"));
        }
        if let Some(keys) = &item.shortcut {
            properties.insert("shortcut".to_owned(), owned(vec![keys.clone()]));
        }
        if !names.is_empty() {
            properties.retain(|name, _| names.contains(name));
        }
        properties
    }

    fn layout(&self, id: i32, depth: i32, names: &[String]) -> Layout {
        let children = match self
            .items
            .get(id as usize)
            .and_then(|item| item.children.as_ref())
        {
            Some(children) if depth != 0 => children
                .iter()
                .map(|&child| {
                    OwnedValue::try_from(self.layout(child, depth - 1, names))
                        .expect("a layout holds no file descriptors")
                })
                .collect(),
            _ => Vec::new(),
        };
        Layout {
            id,
            properties: self.properties(id, names),
            children,
        }
    }

    fn click(&self, id: i32, event: &str) {
        if event == "clicked" {
            let _ = self.clicks.try_send(id);
        }
    }
}

#[zbus::interface(name = "com.canonical.dbusmenu")]
impl DbusMenu {
    fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> (u32, Layout) {
        (1, self.layout(parent_id, recursion_depth, &property_names))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        let ids = if ids.is_empty() {
            (0..self.items.len() as i32).collect()
        } else {
            ids
        };
        ids.into_iter()
            .map(|id| (id, self.properties(id, &property_names)))
            .collect()
    }

    fn get_property(&self, id: i32, name: String) -> zbus::fdo::Result<OwnedValue> {
        self.properties(id, std::slice::from_ref(&name))
            .remove(&name)
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("no {name} on {id}")))
    }

    fn event(&self, id: i32, event_id: String, _data: OwnedValue, _timestamp: u32) {
        self.click(id, &event_id);
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedValue, u32)>) -> Vec<i32> {
        for (id, event, ..) in &events {
            self.click(*id, event);
        }
        Vec::new()
    }

    fn about_to_show(&self, _id: i32) -> bool {
        false
    }

    fn about_to_show_group(&self, _ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        (Vec::new(), Vec::new())
    }

    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> &str {
        "ltr"
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "normal"
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }
}
