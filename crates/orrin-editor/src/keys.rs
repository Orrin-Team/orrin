//! GPUI's key names onto the engine's key codes (`scene::input::keys`).

use orrin_core::scene::input::keys::key_by_name;

/// The engine code for a GPUI keystroke's `key`, or `None` for one the engine
/// has no name for. GPUI names keys in lowercase and by their character, the
/// engine by Unity's spelling; the table below is only where the two differ.
pub fn engine_code(key: &str) -> Option<u32> {
    let name = match key {
        "0" => "Alpha0",
        "1" => "Alpha1",
        "2" => "Alpha2",
        "3" => "Alpha3",
        "4" => "Alpha4",
        "5" => "Alpha5",
        "6" => "Alpha6",
        "7" => "Alpha7",
        "8" => "Alpha8",
        "9" => "Alpha9",
        "left" => "LeftArrow",
        "right" => "RightArrow",
        "up" => "UpArrow",
        "down" => "DownArrow",
        "enter" => "Return",
        "-" => "Minus",
        "=" => "Equals",
        "[" => "LeftBracket",
        "]" => "RightBracket",
        "\\" => "Backslash",
        ";" => "Semicolon",
        "'" => "Quote",
        "," => "Comma",
        "." => "Period",
        "/" => "Slash",
        "`" => "BackQuote",
        "pageup" => "PageUp",
        "pagedown" => "PageDown",
        other => other,
    };
    key_by_name(name)
}

/// The engine codes the modifier keys arrive as, which GPUI reports as a
/// change of modifiers rather than as keys.
pub fn left_shift() -> u32 {
    key_by_name("LeftShift").expect("the key table names LeftShift")
}

/// Whether the platform's command key is held: Cmd on macOS, Ctrl elsewhere,
/// as the shortcuts in `commands` are bound.
pub fn command(modifiers: &gpui_kit::Modifiers) -> bool {
    if cfg!(target_os = "macos") {
        modifiers.platform
    } else {
        modifiers.control
    }
}
