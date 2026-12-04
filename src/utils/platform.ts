/**
 * True when KydnoChess runs as a web page (Tauri APIs replaced by src/web/shims),
 * false in the Tauri desktop app and under Vitest. Set by vite.config.ts.
 */
export const IS_WEB: boolean = import.meta.env.VITE_IS_WEB === true;
