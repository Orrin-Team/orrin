//! A key with the modifiers held for it, as `[keys]` in `settings.toml` writes
//! it: `Command+Shift+Z`.
//!
//! **The written form is frozen.** These chords were egui's `KeyboardShortcut`
//! until the egui editor went, and every file a user saved since writes a key
//! by egui's name for it. So [`Key`] is egui's key set, named exactly as egui
//! named it and read back with every spelling egui read, and the modifiers are
//! the four a saved chord could hold. A key renamed here silently drops every
//! binding to it.

/// The keys a chord can name: egui's set, in egui's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Key {
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    Escape,
    Tab,
    Backspace,
    Enter,
    Space,
    Insert,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    Copy,
    Cut,
    Paste,
    Colon,
    Comma,
    Backslash,
    Slash,
    Pipe,
    Questionmark,
    Exclamationmark,
    OpenBracket,
    CloseBracket,
    OpenCurlyBracket,
    CloseCurlyBracket,
    Backtick,
    Minus,
    Period,
    Plus,
    Equals,
    Semicolon,
    Quote,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    F13,
    F14,
    F15,
    F16,
    F17,
    F18,
    F19,
    F20,
    F21,
    F22,
    F23,
    F24,
    F25,
    F26,
    F27,
    F28,
    F29,
    F30,
    F31,
    F32,
    F33,
    F34,
    F35,
}

/// Each key with the name a settings file writes it by.
const NAMES: &[(Key, &str)] = &[
    (Key::ArrowDown, "Down"),
    (Key::ArrowLeft, "Left"),
    (Key::ArrowRight, "Right"),
    (Key::ArrowUp, "Up"),
    (Key::Escape, "Escape"),
    (Key::Tab, "Tab"),
    (Key::Backspace, "Backspace"),
    (Key::Enter, "Enter"),
    (Key::Space, "Space"),
    (Key::Insert, "Insert"),
    (Key::Delete, "Delete"),
    (Key::Home, "Home"),
    (Key::End, "End"),
    (Key::PageUp, "PageUp"),
    (Key::PageDown, "PageDown"),
    (Key::Copy, "Copy"),
    (Key::Cut, "Cut"),
    (Key::Paste, "Paste"),
    (Key::Colon, "Colon"),
    (Key::Comma, "Comma"),
    (Key::Backslash, "Backslash"),
    (Key::Slash, "Slash"),
    (Key::Pipe, "Pipe"),
    (Key::Questionmark, "Questionmark"),
    (Key::Exclamationmark, "Exclamationmark"),
    (Key::OpenBracket, "OpenBracket"),
    (Key::CloseBracket, "CloseBracket"),
    (Key::OpenCurlyBracket, "OpenCurlyBracket"),
    (Key::CloseCurlyBracket, "CloseCurlyBracket"),
    (Key::Backtick, "Backtick"),
    (Key::Minus, "Minus"),
    (Key::Period, "Period"),
    (Key::Plus, "Plus"),
    (Key::Equals, "Equals"),
    (Key::Semicolon, "Semicolon"),
    (Key::Quote, "Quote"),
    (Key::Num0, "0"),
    (Key::Num1, "1"),
    (Key::Num2, "2"),
    (Key::Num3, "3"),
    (Key::Num4, "4"),
    (Key::Num5, "5"),
    (Key::Num6, "6"),
    (Key::Num7, "7"),
    (Key::Num8, "8"),
    (Key::Num9, "9"),
    (Key::A, "A"),
    (Key::B, "B"),
    (Key::C, "C"),
    (Key::D, "D"),
    (Key::E, "E"),
    (Key::F, "F"),
    (Key::G, "G"),
    (Key::H, "H"),
    (Key::I, "I"),
    (Key::J, "J"),
    (Key::K, "K"),
    (Key::L, "L"),
    (Key::M, "M"),
    (Key::N, "N"),
    (Key::O, "O"),
    (Key::P, "P"),
    (Key::Q, "Q"),
    (Key::R, "R"),
    (Key::S, "S"),
    (Key::T, "T"),
    (Key::U, "U"),
    (Key::V, "V"),
    (Key::W, "W"),
    (Key::X, "X"),
    (Key::Y, "Y"),
    (Key::Z, "Z"),
    (Key::F1, "F1"),
    (Key::F2, "F2"),
    (Key::F3, "F3"),
    (Key::F4, "F4"),
    (Key::F5, "F5"),
    (Key::F6, "F6"),
    (Key::F7, "F7"),
    (Key::F8, "F8"),
    (Key::F9, "F9"),
    (Key::F10, "F10"),
    (Key::F11, "F11"),
    (Key::F12, "F12"),
    (Key::F13, "F13"),
    (Key::F14, "F14"),
    (Key::F15, "F15"),
    (Key::F16, "F16"),
    (Key::F17, "F17"),
    (Key::F18, "F18"),
    (Key::F19, "F19"),
    (Key::F20, "F20"),
    (Key::F21, "F21"),
    (Key::F22, "F22"),
    (Key::F23, "F23"),
    (Key::F24, "F24"),
    (Key::F25, "F25"),
    (Key::F26, "F26"),
    (Key::F27, "F27"),
    (Key::F28, "F28"),
    (Key::F29, "F29"),
    (Key::F30, "F30"),
    (Key::F31, "F31"),
    (Key::F32, "F32"),
    (Key::F33, "F33"),
    (Key::F34, "F34"),
    (Key::F35, "F35"),
];

impl Key {
    pub fn name(self) -> &'static str {
        NAMES[self as usize].1
    }

    /// The key `name` spells: its own name, or any other spelling egui read,
    /// symbols and single characters among them.
    pub fn from_name(name: &str) -> Option<Self> {
        let other = match name {
            "⏷" | "ArrowDown" => Self::ArrowDown,
            "⏴" | "ArrowLeft" => Self::ArrowLeft,
            "⏵" | "ArrowRight" => Self::ArrowRight,
            "⏶" | "ArrowUp" => Self::ArrowUp,
            "Esc" => Self::Escape,
            "Return" => Self::Enter,
            "Help" => Self::Insert,
            " " => Self::Space,
            ":" => Self::Colon,
            "," => Self::Comma,
            "-" | "−" => Self::Minus,
            "." => Self::Period,
            "+" => Self::Plus,
            "=" | "Equal" | "NumpadEqual" => Self::Equals,
            ";" => Self::Semicolon,
            "\\" => Self::Backslash,
            "/" => Self::Slash,
            "|" => Self::Pipe,
            "?" => Self::Questionmark,
            "!" => Self::Exclamationmark,
            "[" => Self::OpenBracket,
            "]" => Self::CloseBracket,
            "{" => Self::OpenCurlyBracket,
            "}" => Self::CloseCurlyBracket,
            "`" | "Backquote" | "Grave" => Self::Backtick,
            "'" => Self::Quote,
            _ => {
                let digit = name
                    .strip_prefix("Digit")
                    .or_else(|| name.strip_prefix("Numpad"))
                    .filter(|digit| digit.len() == 1 && digit.as_bytes()[0].is_ascii_digit());
                let letter = (name.len() == 1).then(|| name.to_ascii_uppercase());
                let wanted = digit.or(letter.as_deref()).unwrap_or(name);
                return NAMES
                    .iter()
                    .find(|(_, known)| *known == wanted)
                    .map(|&(key, _)| key);
            }
        };
        Some(other)
    }
}

/// Command is the platform's command key: Cmd on a Mac, Ctrl elsewhere. Ctrl
/// is a modifier of its own only on a Mac, where the two are different keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Modifiers {
    pub alt: bool,
    pub ctrl: bool,
    pub shift: bool,
    pub command: bool,
}

impl Modifiers {
    pub const NONE: Self = Self {
        alt: false,
        ctrl: false,
        shift: false,
        command: false,
    };
    pub const ALT: Self = Self {
        alt: true,
        ..Self::NONE
    };
    pub const CTRL: Self = Self {
        ctrl: true,
        ..Self::NONE
    };
    pub const SHIFT: Self = Self {
        shift: true,
        ..Self::NONE
    };
    pub const COMMAND: Self = Self {
        command: true,
        ..Self::NONE
    };

    pub const fn plus(self, other: Self) -> Self {
        Self {
            alt: self.alt | other.alt,
            ctrl: self.ctrl | other.ctrl,
            shift: self.shift | other.shift,
            command: self.command | other.command,
        }
    }

    /// Whether a press held with these is one of `pattern`: Shift and Alt the
    /// pattern does not name may be down too, Ctrl and Command may not.
    pub fn matches(self, pattern: Self) -> bool {
        if (pattern.alt && !self.alt) || (pattern.shift && !self.shift) {
            return false;
        }
        if !pattern.ctrl && !pattern.command {
            return !self.ctrl && !self.command;
        }
        (!pattern.ctrl || self.ctrl) && (!pattern.command || self.command)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Chord {
    pub modifiers: Modifiers,
    pub key: Key,
}

impl Chord {
    pub const fn new(modifiers: Modifiers, key: Key) -> Self {
        Self { modifiers, key }
    }
}

/// How a chord is written in the settings file: `Command+Shift+Z`. Command
/// rather than Ctrl or Cmd, because it is the platform's command key on each.
pub fn chord_text(chord: Chord) -> String {
    let Modifiers {
        alt,
        ctrl,
        shift,
        command,
    } = chord.modifiers;
    let mut text = String::new();
    for (held, name) in [
        (command, "Command"),
        (ctrl, "Ctrl"),
        (alt, "Alt"),
        (shift, "Shift"),
    ] {
        if held {
            text.push_str(name);
            text.push('+');
        }
    }
    text.push_str(chord.key.name());
    text
}

/// The reverse of [`chord_text`]. Ctrl reads as Command except on a Mac,
/// where they are two keys.
pub fn parse_chord(text: &str) -> Option<Chord> {
    let mut parts: Vec<&str> = text.split('+').map(str::trim).collect();
    let key = Key::from_name(parts.pop()?)?;
    let mut modifiers = Modifiers::NONE;
    for part in parts {
        modifiers = modifiers.plus(match part {
            "Command" | "Cmd" => Modifiers::COMMAND,
            "Ctrl" | "Control" if cfg!(target_os = "macos") => Modifiers::CTRL,
            "Ctrl" | "Control" => Modifiers::COMMAND,
            "Alt" | "Option" => Modifiers::ALT,
            "Shift" => Modifiers::SHIFT,
            _ => return None,
        });
    }
    Some(Chord::new(modifiers, key))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chords as the egui editor wrote them, which must read back as the same
    /// chord and be written out again byte for byte.
    #[test]
    fn a_chord_egui_wrote_reads_back_and_is_written_unchanged() {
        for text in [
            "Command+Shift+Z",
            "Command+Alt+P",
            "Command+Comma",
            "Alt+Shift+Down",
            "F2",
            "Delete",
            "Escape",
            "1",
            "Shift+Backtick",
            "Command+OpenCurlyBracket",
            "F35",
        ] {
            let chord = parse_chord(text).unwrap_or_else(|| panic!("{text} does not read"));
            assert_eq!(chord_text(chord), text);
        }
        #[cfg(target_os = "macos")]
        assert_eq!(chord_text(parse_chord("Ctrl+Alt+K").unwrap()), "Ctrl+Alt+K");
    }

    #[test]
    fn every_key_is_named_in_order_and_reads_back_by_its_name() {
        for (at, &(key, name)) in NAMES.iter().enumerate() {
            assert_eq!(key as usize, at, "{name}");
            assert_eq!(Key::from_name(name), Some(key), "{name}");
        }
        assert_eq!(NAMES.len(), Key::F35 as usize + 1);
        for (spelling, key) in [
            ("⏷", Key::ArrowDown),
            ("ArrowUp", Key::ArrowUp),
            ("Esc", Key::Escape),
            ("a", Key::A),
            ("Digit7", Key::Num7),
            ("Numpad0", Key::Num0),
            ("NumpadEqual", Key::Equals),
            ("−", Key::Minus),
        ] {
            assert_eq!(Key::from_name(spelling), Some(key), "{spelling}");
        }
        assert_eq!(Key::from_name("Hyper"), None);
        assert_eq!(Key::from_name("DigitA"), None);
        assert_eq!(
            Key::from_name("f1"),
            None,
            "egui's names are case-sensitive"
        );
    }
}
