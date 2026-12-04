import { platform } from "@tauri-apps/plugin-os";

// Display formatting for keyboard shortcuts, shared by the menus and Settings → Keybinds.
// Shortcut strings are stored the way the hotkey libraries (and Tauri accelerators) expect
// them, e.g. "cmd+shift+b", "alt+comma", "shift+arrowup"; this only changes how they look.

type ModifierName = "ctrl" | "alt" | "shift" | "meta";

const MODIFIER_ALIASES: Record<string, ModifierName> = {
    ctrl: "ctrl",
    control: "ctrl",
    alt: "alt",
    option: "alt",
    opt: "alt",
    shift: "shift",
    meta: "meta",
    cmd: "meta",
    command: "meta",
    super: "meta",
};

// macOS order: ⌃ ⌥ ⇧ ⌘
const MODIFIER_ORDER: ModifierName[] = ["ctrl", "alt", "shift", "meta"];

const MAC_MODIFIERS: Record<ModifierName, string> = {
    ctrl: "⌃",
    alt: "⌥",
    shift: "⇧",
    meta: "⌘",
};

const OTHER_MODIFIERS: Record<ModifierName, string> = {
    ctrl: "Ctrl",
    alt: "Alt",
    shift: "Shift",
    meta: "Meta",
};

const KEY_NAMES: Record<string, string> = {
    arrowright: "→",
    right: "→",
    arrowleft: "←",
    left: "←",
    arrowup: "↑",
    up: "↑",
    arrowdown: "↓",
    down: "↓",
    comma: ",",
    period: ".",
    slash: "/",
    minus: "-",
    equal: "=",
    plus: "+",
    space: "Space",
    enter: "Enter",
    return: "Enter",
    escape: "Esc",
    esc: "Esc",
    tab: "Tab",
    backspace: "Backspace",
    delete: "Delete",
    del: "Delete",
    pageup: "Page Up",
    pagedown: "Page Down",
    home: "Home",
    end: "End",
    insert: "Insert",
};

const MAC_KEY_NAMES: Record<string, string> = {
    enter: "↩",
    return: "↩",
    escape: "⎋",
    esc: "⎋",
    tab: "⇥",
    backspace: "⌫",
    delete: "⌦",
    del: "⌦",
    pageup: "⇞",
    pagedown: "⇟",
    home: "↖",
    end: "↘",
};

function isMac(): boolean {
    try {
        return platform() === "macos";
    } catch {
        return false;
    }
}

function formatKey(key: string, mac: boolean): string {
    const k = key.trim().toLowerCase();
    if (mac && MAC_KEY_NAMES[k]) return MAC_KEY_NAMES[k];
    if (KEY_NAMES[k]) return KEY_NAMES[k];
    if (/^f\d{1,2}$/.test(k)) return k.toUpperCase();
    if (k.length === 1) return k.toUpperCase();
    return k.charAt(0).toUpperCase() + k.slice(1);
}

/**
 * Split a shortcut such as "cmd+shift+t" into display parts:
 * ["⇧", "⌘", "T"] on macOS, ["Ctrl", "Shift", "T"] elsewhere.
 * "mod" means ⌘ on macOS and Ctrl elsewhere.
 */
export function shortcutParts(keys: string, mac: boolean = isMac()): string[] {
    const tokens = keys
        .split("+")
        .map((t) => t.trim().toLowerCase())
        .filter((t) => t !== "");
    const modifiers = new Set<ModifierName>();
    const rest: string[] = [];
    for (const token of tokens) {
        if (token === "mod") {
            modifiers.add(mac ? "meta" : "ctrl");
        } else if (MODIFIER_ALIASES[token]) {
            modifiers.add(MODIFIER_ALIASES[token]);
        } else {
            rest.push(token);
        }
    }
    const names = mac ? MAC_MODIFIERS : OTHER_MODIFIERS;
    return [
        ...MODIFIER_ORDER.filter((m) => modifiers.has(m)).map((m) => names[m]),
        ...rest.map((k) => formatKey(k, mac)),
    ];
}

/** Format a shortcut for display: "⌃⇧T" on macOS, "Ctrl+Shift+T" elsewhere. */
export function formatShortcut(keys: string, mac: boolean = isMac()): string {
    return shortcutParts(keys, mac).join(mac ? "" : "+");
}
