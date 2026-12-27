import { post } from "../backend";

export type DialogFilter = { name: string; extensions: string[] };
export interface OpenDialogOptions {
    title?: string;
    filters?: DialogFilter[];
    defaultPath?: string;
    multiple?: boolean;
    directory?: boolean;
    recursive?: boolean;
    canCreateDirectories?: boolean;
}
export interface SaveDialogOptions {
    title?: string;
    filters?: DialogFilter[];
    defaultPath?: string;
    canCreateDirectories?: boolean;
}

// Native dialogs are shown by the local backend (macOS `osascript`) so the app
// gets real filesystem paths. Falls back to a path prompt if that fails.
// biome-ignore lint: overloads mirror @tauri-apps/plugin-dialog
export async function open(options: OpenDialogOptions = {}): Promise<any> {
    try {
        return await post("/dialog/open", options);
    } catch (e) {
        console.warn("[kydnochess] native open dialog failed, falling back to prompt", e);
        const p = window.prompt(
            `${options.title ?? (options.directory ? "Choose a folder" : "Choose a file")} — enter an absolute path`,
            options.defaultPath ?? "",
        );
        if (!p) return null;
        return options.multiple ? [p] : p;
    }
}

export async function save(options: SaveDialogOptions = {}): Promise<string | null> {
    try {
        return await post<string | null>("/dialog/save", options);
    } catch (e) {
        console.warn("[kydnochess] native save dialog failed, falling back to prompt", e);
        return (
            window.prompt(
                `${options.title ?? "Save as"} — enter an absolute path`,
                options.defaultPath ?? "",
            ) || null
        );
    }
}

type MsgOpts = string | { title?: string; kind?: string; okLabel?: string; cancelLabel?: string };
const titled = (msg: string, opts?: MsgOpts) => {
    const title = typeof opts === "string" ? opts : opts?.title;
    return title ? `${title}\n\n${msg}` : msg;
};

export async function ask(msg: string, opts?: MsgOpts): Promise<boolean> {
    return window.confirm(titled(msg, opts));
}
export async function confirm(msg: string, opts?: MsgOpts): Promise<boolean> {
    return window.confirm(titled(msg, opts));
}
export async function message(msg: string, opts?: MsgOpts): Promise<string> {
    window.alert(titled(msg, opts));
    return "Ok";
}
